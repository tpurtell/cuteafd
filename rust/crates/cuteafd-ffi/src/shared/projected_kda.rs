//! Fully projected KDA recurrence and verify-by-replay commit. Projection formats
//! belong to the caller; this seam owns the convolution, state, normalization,
//! and replay ABI for GLM 5.3 Flash (`glmf*_stage_kda_projected_m*`) and
//! Ling-3.2-flash (`ling3*_kda_core_m*`, `ling3*_kda_commit_m*`).
use super::programs::{Program, ProgramSpec, Programs, Scalar};
use super::projected_buffers::validate_buffers;
use crate::CuteafdDeviceBuffer as Buffer;
use std::ffi::c_void;

#[derive(Debug, thiserror::Error)]
pub enum KdaError {
    #[error("invalid projected KDA: {0}")]
    Invalid(&'static str),
    #[error("projected KDA program: {0}")]
    Program(#[from] anyhow::Error),
}
type Result<T> = std::result::Result<T, KdaError>;

const POINTERS: &[&str] = &[
    "q",
    "k",
    "v",
    "decay",
    "gate",
    "beta",
    "conv_w",
    "a_log",
    "dt_bias",
    "o_norm",
    "conv_state",
    "state",
    "slots",
    "seq_first",
    "out",
    "replay",
    "scratch",
];
const ALIGNMENTS: [usize; 17] = [16, 16, 16, 16, 16, 16, 4, 4, 4, 16, 2, 16, 4, 4, 16, 16, 16];

const COMMIT_POINTERS: &[&str] = &["state", "conv_state", "replay", "tables"];
const COMMIT_ALIGNMENTS: [usize; 4] = [16, 2, 16, 4];

/// Family arithmetic profile for projected KDA core programs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    /// GLM 5.3 Flash low-rank projected KDA (`glmf_stage_kda_projected_m*` / `glmf2_stage_*`).
    GlmFlash,
    /// Ling-3.2-flash full-rank projected KDA (`ling3_kda_core_m*` / `ling32_kda_core_m*`).
    Ling3,
}

/// Recurrent KDA state storage precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateDtype {
    Float32,
    BFloat16,
}

impl StateDtype {
    pub const fn bytes(self) -> usize {
        match self {
            Self::Float32 => 4,
            Self::BFloat16 => 2,
        }
    }

    pub const fn manifest_dtype(self) -> &'static str {
        match self {
            Self::Float32 => "float32",
            Self::BFloat16 => "bfloat16",
        }
    }

    pub const fn name_suffix(self) -> &'static str {
        match self {
            Self::Float32 => "",
            Self::BFloat16 => "_bf16",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub profile: Profile,
    pub heads: usize,
    pub capacity: usize,
    pub decode: bool,
    pub scratch: usize,
    pub live_rows: bool,
    pub state_dtype: StateDtype,
    pub seq_ctas: usize,
    /// A prefill program that runs the chunked recurrence at every row count (`exact_row_cap`
    /// equals its capacity): one route per unit size, one sequence per launch.
    pub chunked_all_rows: bool,
}

impl Layout {
    pub fn width(self) -> usize {
        self.heads * 128
    }

    pub fn in_width(self) -> usize {
        let d = self.width();
        match self.profile {
            Profile::GlmFlash => 3 * d + 2 * 128 + self.heads,
            Profile::Ling3 => 4 * d + 128 + self.heads,
        }
    }

    pub fn conv_state_bytes(self, slots: usize) -> Option<usize> {
        slots.checked_mul(3 * 3 * self.width() * 2)
    }

    pub fn state_bytes(self, slots: usize) -> Option<usize> {
        slots.checked_mul(self.heads * 128 * 128 * self.state_dtype.bytes())
    }

    pub fn replay_bytes(self) -> usize {
        let rows = if self.decode {
            self.capacity.max(64)
        } else {
            64
        };
        kda_replay_bytes(self.heads, rows)
    }

    fn pointer_contract(self) -> Vec<(&'static str, String, &'static str)> {
        let h = self.heads;
        let d = self.width();
        let mut p = vec![("bfloat16", format!("[rows,{d}]"), "in"); 5];
        p.extend([
            ("bfloat16", format!("[rows,{h}]"), "in"),
            ("float32", format!("[{},4]", 3 * d), "in"),
            ("float32", format!("[{h}]"), "in"),
            ("float32", format!("[{d}]"), "in"),
            ("bfloat16", "[128]".into(), "in"),
            ("bfloat16", format!("[slots,3,{}]", 3 * d), "inout"),
            (
                self.state_dtype.manifest_dtype(),
                format!("[slots,{h},128,128]"),
                "inout",
            ),
            ("int32", "[rows]".into(), "in"),
            ("int32", "[rows]".into(), "in"),
            ("bfloat16", format!("[rows,{d}]"), "out"),
            ("float32", format!("[{}]", self.replay_bytes() / 4), "inout"),
            ("uint8", "[projected_kda_scratch_bytes]".into(), "scratch"),
        ]);
        p
    }
}

pub const fn kda_replay_bytes(heads: usize, replay_rows: usize) -> usize {
    replay_rows * heads * (3 * 128 * 4 + 4 + 3 * 128 * 2)
}

fn approx_eq(actual: Option<f64>, expected: f64) -> bool {
    actual.is_some_and(|v| (v - expected).abs() <= expected.abs() * 1e-6 + 1e-12)
}

fn layout(spec: &ProgramSpec) -> Result<Layout> {
    let (profile, suffix, heads) =
        if let Some(s) = spec.name.strip_prefix("glmf_stage_kda_projected_m") {
            (Profile::GlmFlash, s, 64)
        } else if let Some(s) = spec.name.strip_prefix("glmf2_stage_kda_projected_m") {
            (Profile::GlmFlash, s, 32)
        } else if let Some(s) = spec.name.strip_prefix("ling3_kda_core_m") {
            (Profile::Ling3, s, 64)
        } else if let Some(s) = spec.name.strip_prefix("ling32_kda_core_m") {
            (Profile::Ling3, s, 32)
        } else {
            return Err(KdaError::Invalid("unknown projected table"));
        };
    let (suffix, live_rows) = suffix
        .strip_suffix("_live")
        .map_or((suffix, false), |s| (s, true));
    let (suffix, state_dtype) = match profile {
        Profile::Ling3 => suffix
            .strip_suffix("_bf16")
            .map_or((suffix, StateDtype::Float32), |s| (s, StateDtype::BFloat16)),
        Profile::GlmFlash => (suffix, StateDtype::Float32),
    };
    let capacity: usize = suffix.parse().map_err(|_| KdaError::Invalid("capacity"))?;
    if !matches!(capacity, 64 | 128 | 4096) || spec.capacity_rows as usize != capacity {
        return Err(KdaError::Invalid("capacity disagrees with table"));
    }
    let decode = capacity <= 128;
    if live_rows && !decode {
        return Err(KdaError::Invalid("live_rows only applies to decode KDA"));
    }
    let g = &spec.geometry;
    let mut expected_pointers: Vec<&str> = POINTERS.to_vec();
    if live_rows {
        expected_pointers.push("live_rows_ptr");
    }
    if [
        ("hidden", 4096),
        ("kda_heads", heads),
        ("kda_head_dim", 128),
        ("conv_kernel", 4),
        ("max_rows", capacity),
    ]
    .iter()
    .any(|&(k, v)| g[k].as_u64() != Some(v as u64))
        || g["gate_lower_bound"].as_f64() != Some(-5.)
        || g["output_kind"].as_str() != Some("norm")
        || g["projected_inputs"].as_bool() != Some(true)
        || g["decode"].as_bool() != Some(decode)
        || g["live_rows"].as_bool().unwrap_or(false) != live_rows
        || g["replay_rows"].as_u64() != if capacity == 128 { Some(128) } else { None }
        || spec.scalar_kinds != b"ii"
        || spec
            .pointers
            .iter()
            .map(String::as_str)
            .ne(expected_pointers.iter().copied())
    {
        return Err(KdaError::Invalid("geometry, arithmetic or ABI"));
    }

    let seq_ctas = match profile {
        Profile::GlmFlash => {
            if g["norm_eps"].as_f64() != Some(1e-5)
                || !g["state_dtype"].is_null()
                || !g["state_rounding"].is_null()
                || !g["output_gate"].is_null()
                || !g["o_norm_dtype"].is_null()
                || !g["seq_ctas"].is_null()
            {
                return Err(KdaError::Invalid("geometry, arithmetic or ABI"));
            }
            1
        }
        Profile::Ling3 => {
            let state_ok = match state_dtype {
                StateDtype::Float32 => {
                    g["state_dtype"].is_null() && g["state_rounding"].is_null()
                }
                StateDtype::BFloat16 => {
                    g["state_dtype"].as_str() == Some("bfloat16")
                        && g["state_rounding"].as_str() == Some("window")
                }
            };
            let seq_ctas = if g["seq_ctas"].is_null() {
                1
            } else {
                let Some(v) = g["seq_ctas"].as_u64() else {
                    return Err(KdaError::Invalid("invalid seq_ctas"));
                };
                if !decode || !(2..=65535).contains(&v) {
                    return Err(KdaError::Invalid("invalid seq_ctas"));
                }
                v as usize
            };
            if !state_ok
                || g["family"].as_str() != Some("ling3")
                || !approx_eq(g["norm_eps"].as_f64(), 1e-6)
                || g["output_gate"].as_str() != Some("full_rank")
                || g["o_norm_dtype"].as_str() != Some("bfloat16")
                || g["round_qk"].as_bool() != Some(true)
                || g["kda_beta"].as_str() != Some("f32")
                || g["kda_conv_round"].as_str() != Some("bf16")
                || g["kda_gate"].as_str() != Some("lower_bound")
                || !approx_eq(g["kda_l2_eps"].as_f64(), 1e-6)
                || g["kda_qk_round"].as_str() != Some("bf16")
                || !approx_eq(g["kda_onorm_eps"].as_f64(), 1e-6)
                || g["kda_onorm_gate"].as_str() != Some("sigmoid")
            {
                return Err(KdaError::Invalid("Ling KDA geometry or L1b numerics"));
            }
            seq_ctas
        }
    };

    let scratch = spec
        .scratch
        .get("scratch")
        .and_then(|&v| usize::try_from(v).ok())
        .ok_or(KdaError::Invalid("missing scratch"))?;
    let align = |v: usize| v.div_ceil(1024) * 1024;
    let d = heads * 128;
    let p = match profile {
        Profile::GlmFlash => 3 * d + 2 * 128 + heads,
        Profile::Ling3 => 4 * d + 128 + heads,
    };
    // The pack aliases proj/fg in the original body; it needs no second prefix.
    let base = align(capacity * p * 2)
        + align(capacity * 2 * d * 2)
        + align(capacity * 3 * d * 2)
        + 2 * align(capacity * d * 2);
    // Prefill appends the exported chunked recurrence workspace. Its size is a
    // kernel contract, not a host reimplementation of the recurrence planner.
    if spec.scratch.len() != 1
        || scratch % 1024 != 0
        || (decode && scratch != base)
        || (!decode && scratch <= base)
    {
        return Err(KdaError::Invalid("scratch layout"));
    }
    // The chunked-at-every-size attestation and its exact row cap come together, prefill only.
    let chunked_all_rows = g["chunked_all_rows"].as_bool().unwrap_or(false);
    let cap = g["exact_row_cap"].as_u64();
    if g.get("chunked_all_rows").is_some_and(|v| !v.is_boolean())
        || (chunked_all_rows && (decode || cap != Some(capacity as u64)))
    {
        return Err(KdaError::Invalid("chunked_all_rows / exact_row_cap"));
    }
    Ok(Layout {
        profile,
        heads,
        capacity,
        decode,
        scratch,
        live_rows,
        state_dtype,
        seq_ctas,
        chunked_all_rows,
    })
}

/// Validate the complete metadata before binding or allocating workspaces.
pub fn validate_entry(spec: &ProgramSpec, entry: &serde_json::Value) -> Result<Layout> {
    let l = layout(spec)?;
    let scalars = entry["scalars"]
        .as_array()
        .ok_or(KdaError::Invalid("scalar metadata"))?;
    if entry["op"] != "kda_core"
        || scalars.len() != 2
        || scalars
            .iter()
            .zip(["rows", "spec"])
            .any(|(s, n)| s["name"] != n || s["type"] != "int32")
    {
        return Err(KdaError::Invalid("scalar ABI or operation"));
    }
    let pointers = entry["pointers"]
        .as_array()
        .ok_or(KdaError::Invalid("pointer metadata"))?;
    let mut expected_names: Vec<&str> = POINTERS.to_vec();
    let mut contract = l.pointer_contract();
    if l.live_rows {
        expected_names.push("live_rows_ptr");
        contract.push(("int32", "[1]".into(), "in"));
    }
    if pointers.len() != expected_names.len()
        || pointers.iter().zip(&expected_names).zip(contract).any(
            |((p, n), (dtype, shape, role))| {
                p["name"] != *n || p["dtype"] != dtype || p["shape"] != shape || p["role"] != role
            },
        )
    {
        return Err(KdaError::Invalid("pointer dtype, shape or access"));
    }
    Ok(l)
}

#[derive(Debug, Clone, Copy)]
pub struct Weights {
    pub convolution: Buffer,
    pub a_log: Buffer,
    pub dt_bias: Buffer,
    pub norm: Buffer,
}
#[derive(Debug, Clone, Copy)]
pub struct Batch {
    pub rows: usize,
    pub sequences: usize,
    pub state_slots: usize,
    pub speculative: bool,
    pub q: Buffer,
    pub k: Buffer,
    pub v: Buffer,
    pub decay: Buffer,
    pub gate: Buffer,
    pub beta: Buffer,
    pub conv_state: Buffer,
    pub state: Buffer,
    pub slots: Buffer,
    pub first: Buffer,
    pub output: Buffer,
    pub replay: Buffer,
    pub scratch: Buffer,
}

pub struct ProjectedKda<'a> {
    program: Program<'a>,
    pub layout: Layout,
}
impl<'a> ProjectedKda<'a> {
    /// Canonical exported program name for Ling-3.2-flash projected KDA core.
    pub fn ling3_program_name(
        heads: usize,
        capacity: usize,
        state_dtype: StateDtype,
        live_rows: bool,
    ) -> Result<String> {
        let prefix = match heads {
            64 => "ling3",
            32 => "ling32",
            _ => return Err(KdaError::Invalid("Ling KDA heads must be 64 or 32")),
        };
        if !matches!(capacity, 64 | 128 | 4096) {
            return Err(KdaError::Invalid("Ling KDA capacity must be 64, 128 or 4096"));
        }
        if live_rows && capacity > 128 {
            return Err(KdaError::Invalid("live_rows only applies to decode KDA"));
        }
        let live_suffix = if live_rows { "_live" } else { "" };
        Ok(format!(
            "{prefix}_kda_core_m{capacity}{}{live_suffix}",
            state_dtype.name_suffix()
        ))
    }

    pub fn bind(programs: &'a Programs<'a>, name: &str) -> Result<Self> {
        let layout = layout(programs.spec(name)?)?;
        let mut expected: Vec<&str> = POINTERS.to_vec();
        if layout.live_rows {
            expected.push("live_rows_ptr");
        }
        Ok(Self {
            program: programs.program(name, &expected)?,
            layout,
        })
    }

    /// # Safety
    /// Sequence slots/first offsets must describe valid, nonoverlapping sequences
    /// in the admitted states. Retain all allocations and stream until completion.
    pub unsafe fn launch(&self, w: Weights, b: Batch, stream: *mut c_void) -> Result<()> {
        if self.layout.live_rows {
            return Err(KdaError::Invalid("live_rows KDA program requires launch_live"));
        }
        let items = self.layout.operands(w, b)?;
        // SAFETY: extents/devices and disjoint writers are checked below; the
        // caller owns sequence metadata and queued-work/graph lifetimes.
        unsafe {
            self.program.launch(
                &items.map(|(b, _)| b.ptr),
                &[
                    Scalar::I32(b.rows as i32),
                    Scalar::I32(i32::from(b.speculative)),
                ],
                stream,
            )?;
        }
        Ok(())
    }

    /// Zero-waste `*live_rows_ptr` launch for `*_live` projected KDA programs.
    ///
    /// # Safety
    /// As [`Self::launch`], plus `live_rows_ptr` points to a live 4-byte aligned `u32`.
    pub unsafe fn launch_live(
        &self,
        w: Weights,
        b: Batch,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if !self.layout.live_rows {
            return unsafe { self.launch(w, b, stream) };
        }
        if live_rows_ptr.is_null() || live_rows_ptr as usize % 4 != 0 {
            return Err(KdaError::Invalid("invalid live_rows_ptr"));
        }
        let items = self.layout.operands(w, b)?;
        let mut ptrs: Vec<*mut c_void> = items.iter().map(|(b, _)| b.ptr).collect();
        ptrs.push(live_rows_ptr.cast_mut().cast());
        unsafe {
            self.program.launch(
                &ptrs,
                &[
                    Scalar::I32(b.rows as i32),
                    Scalar::I32(i32::from(b.speculative)),
                ],
                stream,
            )?;
        }
        Ok(())
    }
}

impl Layout {
    fn operands(self, w: Weights, b: Batch) -> Result<[(Buffer, usize); 17]> {
        if b.rows == 0
            || b.rows > self.capacity
            || b.sequences == 0
            || b.sequences > b.rows
            || b.sequences > b.state_slots
            || b.state_slots > i32::MAX as usize
            // The chunked recurrence holds one sequence's state per launch.
            || (!self.decode
                && (b.speculative || ((b.rows > 64 || self.chunked_all_rows) && b.sequences != 1)))
        {
            return Err(KdaError::Invalid("batch/replay geometry"));
        }
        let d = self.width();
        let items = [
            (b.q, b.rows * d * 2),
            (b.k, b.rows * d * 2),
            (b.v, b.rows * d * 2),
            (b.decay, b.rows * d * 2),
            (b.gate, b.rows * d * 2),
            (b.beta, b.rows * self.heads * 2),
            (w.convolution, 3 * d * 4 * 4),
            (w.a_log, self.heads * 4),
            (w.dt_bias, d * 4),
            (w.norm, 128 * 2),
            (
                b.conv_state,
                self.conv_state_bytes(b.state_slots)
                    .ok_or(KdaError::Invalid("conv slots overflow"))?,
            ),
            (
                b.state,
                self.state_bytes(b.state_slots)
                    .ok_or(KdaError::Invalid("state slots overflow"))?,
            ),
            (b.slots, b.rows * 4),
            (b.first, b.rows * 4),
            (b.output, b.rows * d * 2),
            (b.replay, self.replay_bytes()),
            (b.scratch, self.scratch),
        ];
        validate_buffers(&items, &ALIGNMENTS, &[10, 11, 14, 15, 16]).map_err(KdaError::Invalid)?;
        Ok(items)
    }
}

/// Speculative verify-by-replay commit layout for Ling-3.2-flash KDA (`ling3*_kda_commit_m{64,128}[_bf16]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommitLayout {
    pub heads: usize,
    pub replay_rows: usize,
    pub state_dtype: StateDtype,
}

impl CommitLayout {
    pub fn width(self) -> usize {
        self.heads * 128
    }

    pub fn replay_bytes(self) -> usize {
        kda_replay_bytes(self.heads, self.replay_rows)
    }

    pub fn state_pool_bytes(self, layers: usize, slots: usize) -> Option<usize> {
        layers
            .checked_mul(slots)?
            .checked_mul(self.heads * 128 * 128 * self.state_dtype.bytes())
    }

    pub fn conv_pool_bytes(self, layers: usize, slots: usize) -> Option<usize> {
        layers
            .checked_mul(slots)?
            .checked_mul(3 * 3 * self.width() * 2)
    }

    fn pointer_contract(self) -> Vec<(&'static str, String, &'static str)> {
        let h = self.heads;
        let d = self.width();
        vec![
            (
                self.state_dtype.manifest_dtype(),
                format!("[layers,slots,{h},128,128]"),
                "inout",
            ),
            ("bfloat16", format!("[layers,slots,3,{}]", 3 * d), "inout"),
            ("float32", format!("[layers,{}]", self.replay_bytes() / 4), "in"),
            ("int32", "[3,sequences]".into(), "in"),
        ]
    }

    fn operands(self, b: CommitBatch) -> Result<[(Buffer, usize); 4]> {
        if b.sequences == 0
            || b.layers == 0
            || b.slots == 0
            || b.sequences > b.slots
            || b.slots > i32::MAX as usize
            || b.sequences.checked_mul(b.layers).is_none_or(|z| z > 65535)
        {
            return Err(KdaError::Invalid("commit grid or pool geometry"));
        }
        let state_bytes = self
            .state_pool_bytes(b.layers, b.slots)
            .ok_or(KdaError::Invalid("commit state pool overflow"))?;
        let conv_bytes = self
            .conv_pool_bytes(b.layers, b.slots)
            .ok_or(KdaError::Invalid("commit conv pool overflow"))?;
        let replay_bytes = b
            .layers
            .checked_mul(self.replay_bytes())
            .ok_or(KdaError::Invalid("commit replay pool overflow"))?;
        let table_bytes = b
            .sequences
            .checked_mul(3 * 4)
            .ok_or(KdaError::Invalid("commit tables overflow"))?;
        let items = [
            (b.state, state_bytes),
            (b.conv_state, conv_bytes),
            (b.replay, replay_bytes),
            (b.tables, table_bytes),
        ];
        validate_buffers(&items, &COMMIT_ALIGNMENTS, &[0, 1]).map_err(KdaError::Invalid)?;
        Ok(items)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CommitBatch {
    pub sequences: usize,
    pub layers: usize,
    pub slots: usize,
    pub state: Buffer,
    pub conv_state: Buffer,
    pub replay: Buffer,
    pub tables: Buffer,
}

fn commit_layout(spec: &ProgramSpec) -> Result<CommitLayout> {
    let (suffix, heads) = if let Some(s) = spec.name.strip_prefix("ling3_kda_commit_m") {
        (s, 64)
    } else if let Some(s) = spec.name.strip_prefix("ling32_kda_commit_m") {
        (s, 32)
    } else {
        return Err(KdaError::Invalid("unknown KDA commit table"));
    };
    let (suffix, state_dtype) = suffix
        .strip_suffix("_bf16")
        .map_or((suffix, StateDtype::Float32), |s| (s, StateDtype::BFloat16));
    let replay_rows: usize = suffix
        .parse()
        .map_err(|_| KdaError::Invalid("commit replay_rows"))?;
    if !matches!(replay_rows, 64 | 128) || spec.capacity_rows as usize != replay_rows {
        return Err(KdaError::Invalid("commit replay_rows disagrees with table"));
    }
    let g = &spec.geometry;
    let channels = 3 * heads * 128;
    let replay_bytes = kda_replay_bytes(heads, replay_rows);
    let state_ok = match state_dtype {
        StateDtype::Float32 => g["state_dtype"].is_null() && g["state_rounding"].is_null(),
        StateDtype::BFloat16 => {
            g["state_dtype"].as_str() == Some("bfloat16")
                && g["state_rounding"].as_str() == Some("window")
        }
    };
    if !state_ok
        || g["family"].as_str() != Some("ling3")
        || g["heads"].as_u64() != Some(heads as u64)
        || g["channels"].as_u64() != Some(channels as u64)
        || g["replay_rows"].as_u64() != Some(replay_rows as u64)
        || g["replay_bytes"].as_u64() != Some(replay_bytes as u64)
        || spec.scalar_kinds != b"iii"
        || !spec.scratch.is_empty()
        || spec
            .pointers
            .iter()
            .map(String::as_str)
            .ne(COMMIT_POINTERS.iter().copied())
    {
        return Err(KdaError::Invalid("commit geometry or ABI"));
    }
    Ok(CommitLayout {
        heads,
        replay_rows,
        state_dtype,
    })
}

/// Validate complete Ling KDA commit manifest entry metadata before binding.
pub fn validate_commit_entry(spec: &ProgramSpec, entry: &serde_json::Value) -> Result<CommitLayout> {
    let l = commit_layout(spec)?;
    let scalars = entry["scalars"]
        .as_array()
        .ok_or(KdaError::Invalid("commit scalar metadata"))?;
    if entry["op"] != "kda_commit"
        || scalars.len() != 3
        || scalars
            .iter()
            .zip(["sequences", "layers", "slots"])
            .any(|(s, n)| s["name"] != n || s["type"] != "int32")
    {
        return Err(KdaError::Invalid("commit scalar ABI or operation"));
    }
    let pointers = entry["pointers"]
        .as_array()
        .ok_or(KdaError::Invalid("commit pointer metadata"))?;
    let contract = l.pointer_contract();
    if pointers.len() != COMMIT_POINTERS.len()
        || pointers.iter().zip(COMMIT_POINTERS).zip(contract).any(
            |((p, n), (dtype, shape, role))| {
                p["name"] != *n || p["dtype"] != dtype || p["shape"] != shape || p["role"] != role
            },
        )
    {
        return Err(KdaError::Invalid("commit pointer dtype, shape or access"));
    }
    Ok(l)
}

pub struct ProjectedKdaCommit<'a> {
    program: Program<'a>,
    pub layout: CommitLayout,
}

impl<'a> ProjectedKdaCommit<'a> {
    pub fn ling3_program_name(
        heads: usize,
        replay_rows: usize,
        state_dtype: StateDtype,
    ) -> Result<String> {
        let prefix = match heads {
            64 => "ling3",
            32 => "ling32",
            _ => return Err(KdaError::Invalid("Ling KDA heads must be 64 or 32")),
        };
        if !matches!(replay_rows, 64 | 128) {
            return Err(KdaError::Invalid("Ling KDA commit replay_rows must be 64 or 128"));
        }
        Ok(format!(
            "{prefix}_kda_commit_m{replay_rows}{}",
            state_dtype.name_suffix()
        ))
    }

    pub fn bind(programs: &'a Programs<'a>, name: &str) -> Result<Self> {
        let layout = commit_layout(programs.spec(name)?)?;
        Ok(Self {
            program: programs.program(name, COMMIT_POINTERS)?,
            layout,
        })
    }

    /// Replay accepted speculative rows across all contiguous KDA layer state pools.
    ///
    /// # Safety
    /// Tables `[3, sequences]` (`slot, first_row, accepted_rows`) must describe valid,
    /// non-overlapping sequences matching the preceding speculative KDA step. Retain all
    /// allocations and `stream` until execution completes.
    pub unsafe fn launch(&self, b: CommitBatch, stream: *mut c_void) -> Result<()> {
        let items = self.layout.operands(b)?;
        // SAFETY: validated pool extents, alignments, grid.z ceiling, and disjoint writers.
        unsafe {
            self.program.launch(
                &items.map(|(buf, _)| buf.ptr),
                &[
                    Scalar::I32(b.sequences as i32),
                    Scalar::I32(b.layers as i32),
                    Scalar::I32(b.slots as i32),
                ],
                stream,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn operand_data_contract_matches_runtime_tables() {
        let (spec, entry) = fixture(64, 128);
        let layout = validate_entry(&spec, &entry).unwrap();
        super::super::projected_buffers::assert_operand_contract(
            "projected_kda",
            POINTERS,
            layout.pointer_contract(),
            &ALIGNMENTS,
        );
    }

    #[test]
    fn packed_subrows_use_exported_operand_alignments() {
        for heads in [32, 64] {
            let (s, e) = fixture(heads, 128);
            let l = validate_entry(&s, &e).unwrap();
            let (mut w, mut b) = buffers(l);
            b.slots.ptr = b.slots.ptr.wrapping_byte_add(4);
            b.first.ptr = b.first.ptr.wrapping_byte_add(4);
            w.convolution.ptr = w.convolution.ptr.wrapping_byte_add(4);
            w.a_log.ptr = w.a_log.ptr.wrapping_byte_add(4);
            w.dt_bias.ptr = w.dt_bias.ptr.wrapping_byte_add(4);
            b.conv_state.ptr = b.conv_state.ptr.wrapping_byte_add(2);
            assert!(l.operands(w, b).is_ok());
            for index in 0..ALIGNMENTS.len() {
                let mut items = l.operands(w, b).unwrap();
                items[index].0.ptr = items[index].0.ptr.wrapping_byte_add(ALIGNMENTS[index] / 2);
                assert!(
                    validate_buffers(&items, &ALIGNMENTS, &[10, 11, 14, 15, 16]).is_err(),
                    "{} must retain alignment {}",
                    POINTERS[index],
                    ALIGNMENTS[index]
                );
            }
            let mut bad = b;
            bad.scratch.ptr = (usize::MAX - 15) as *mut c_void;
            assert!(l.operands(w, bad).is_err());
            let mut bad = b;
            bad.q.ptr = std::ptr::null_mut();
            assert!(l.operands(w, bad).is_err());
            let mut bad = b;
            bad.q.flags = 1;
            assert!(l.operands(w, bad).is_err());
        }
    }

    fn fixture(heads: usize, capacity: usize) -> (ProgramSpec, serde_json::Value) {
        let decode = capacity <= 128;
        let align = |v: usize| v.div_ceil(1024) * 1024;
        let d = heads * 128;
        let scratch = align(capacity * (3 * d + 256 + heads) * 2)
            + align(capacity * 4 * d)
            + align(capacity * 6 * d)
            + 2 * align(capacity * 2 * d)
            + if decode { 0 } else { 1024 };
        let l = Layout {
            profile: Profile::GlmFlash,
            heads,
            capacity,
            decode,
            scratch,
            live_rows: false,
            state_dtype: StateDtype::Float32,
            seq_ctas: 1,
            chunked_all_rows: false,
        };
        let spec = ProgramSpec {
            name: format!(
                "{}_stage_kda_projected_m{capacity}",
                if heads == 64 { "glmf" } else { "glmf2" }
            ),
            capacity_rows: capacity as u32,
            scalar_kinds: b"ii".to_vec(),
            pointers: POINTERS.iter().map(|s| s.to_string()).collect(),
            geometry: json!({"hidden":4096,"kda_heads":heads,"kda_head_dim":128,"conv_kernel":4,
                "max_rows":capacity,"gate_lower_bound":-5.,"norm_eps":1e-5,"output_kind":"norm",
                "projected_inputs":true,"decode":decode,"replay_rows":if capacity == 128 {Some(128)} else {None}}),
            scratch: [("scratch".into(), scratch as u64)].into(),
        };
        let pointers: Vec<_> = POINTERS
            .iter()
            .zip(l.pointer_contract())
            .map(|(name, (dtype, shape, role))| json!({"name":name,"dtype":dtype,"shape":shape,"role":role}))
            .collect();
        (
            spec,
            json!({"op":"kda_core","pointers":pointers,"scalars":[
            {"name":"rows","type":"int32"},{"name":"spec","type":"int32"}]}),
        )
    }

    fn ling3_fixture(
        heads: usize,
        capacity: usize,
        state_dtype: StateDtype,
        live_rows: bool,
        seq_ctas: usize,
    ) -> (ProgramSpec, serde_json::Value) {
        let decode = capacity <= 128;
        let align = |v: usize| v.div_ceil(1024) * 1024;
        let d = heads * 128;
        let p = 4 * d + 128 + heads;
        let scratch = align(capacity * p * 2)
            + align(capacity * 4 * d)
            + align(capacity * 6 * d)
            + 2 * align(capacity * 2 * d)
            + if decode { 0 } else { 73_924_608 };
        let l = Layout {
            profile: Profile::Ling3,
            heads,
            capacity,
            decode,
            scratch,
            live_rows,
            state_dtype,
            seq_ctas,
            chunked_all_rows: false,
        };
        let mut ptr_names: Vec<String> = POINTERS.iter().map(|s| s.to_string()).collect();
        let mut contract = l.pointer_contract();
        if live_rows {
            ptr_names.push("live_rows_ptr".into());
            contract.push(("int32", "[1]".into(), "in"));
        }
        let mut geom = json!({
            "family": "ling3",
            "hidden": 4096,
            "kda_heads": heads,
            "kda_head_dim": 128,
            "conv_kernel": 4,
            "gate_lower_bound": -5.0,
            "norm_eps": 1e-6,
            "output_gate": "full_rank",
            "o_norm_dtype": "bfloat16",
            "round_qk": true,
            "max_rows": capacity,
            "decode": decode,
            "output_kind": "norm",
            "projected_inputs": true,
            "kda_beta": "f32",
            "kda_conv_round": "bf16",
            "kda_gate": "lower_bound",
            "kda_l2_eps": 1e-6,
            "kda_qk_round": "bf16",
            "kda_onorm_eps": 1e-6,
            "kda_onorm_gate": "sigmoid",
        });
        if state_dtype == StateDtype::BFloat16 {
            geom["state_dtype"] = json!("bfloat16");
            geom["state_rounding"] = json!("window");
        }
        if capacity == 128 {
            geom["replay_rows"] = json!(128);
        }
        if live_rows {
            geom["live_rows"] = json!(true);
        }
        if seq_ctas > 1 {
            geom["seq_ctas"] = json!(seq_ctas);
        }
        let name = ProjectedKda::ling3_program_name(heads, capacity, state_dtype, live_rows).unwrap();
        let spec = ProgramSpec {
            name,
            capacity_rows: capacity as u32,
            scalar_kinds: b"ii".to_vec(),
            pointers: ptr_names.clone(),
            geometry: geom,
            scratch: [("scratch".into(), scratch as u64)].into(),
        };
        let pointers: Vec<_> = ptr_names
            .iter()
            .zip(contract)
            .map(|(n, (dtype, shape, role))| json!({"name":n,"dtype":dtype,"shape":shape,"role":role}))
            .collect();
        (
            spec,
            json!({"op":"kda_core","pointers":pointers,"scalars":[
                {"name":"rows","type":"int32"},{"name":"spec","type":"int32"}]}),
        )
    }

    fn ling3_commit_fixture(
        heads: usize,
        replay_rows: usize,
        state_dtype: StateDtype,
    ) -> (ProgramSpec, serde_json::Value) {
        let l = CommitLayout {
            heads,
            replay_rows,
            state_dtype,
        };
        let mut geom = json!({
            "family": "ling3",
            "heads": heads,
            "channels": 3 * heads * 128,
            "replay_rows": replay_rows,
            "replay_bytes": l.replay_bytes(),
        });
        if state_dtype == StateDtype::BFloat16 {
            geom["state_dtype"] = json!("bfloat16");
            geom["state_rounding"] = json!("window");
        }
        let name = ProjectedKdaCommit::ling3_program_name(heads, replay_rows, state_dtype).unwrap();
        let spec = ProgramSpec {
            name,
            capacity_rows: replay_rows as u32,
            scalar_kinds: b"iii".to_vec(),
            pointers: COMMIT_POINTERS.iter().map(|s| s.to_string()).collect(),
            geometry: geom,
            scratch: Default::default(),
        };
        let pointers: Vec<_> = COMMIT_POINTERS
            .iter()
            .zip(l.pointer_contract())
            .map(|(n, (dtype, shape, role))| json!({"name":n,"dtype":dtype,"shape":shape,"role":role}))
            .collect();
        (
            spec,
            json!({"op":"kda_commit","pointers":pointers,"scalars":[
                {"name":"sequences","type":"int32"},
                {"name":"layers","type":"int32"},
                {"name":"slots","type":"int32"}]}),
        )
    }

    #[test]
    fn tp_capacities_and_replay() {
        for h in [32, 64] {
            for c in [64, 128, 4096] {
                let (s, e) = fixture(h, c);
                let l = validate_entry(&s, &e).unwrap();
                assert_eq!(l.profile, Profile::GlmFlash);
                assert_eq!(l.heads, h);
                assert_eq!(
                    l.replay_bytes(),
                    (if c == 128 { 128 } else { 64 }) * h * 2308
                );
            }
        }
    }

    #[test]
    fn ling3_kda_core_all_profiles_states_live_and_seq_ctas() {
        for heads in [64, 32] {
            for state_dtype in [StateDtype::Float32, StateDtype::BFloat16] {
                for cap in [64, 128, 4096] {
                    let live_modes: &[bool] = if cap <= 128 { &[false, true] } else { &[false] };
                    let seq_modes: &[usize] = if cap <= 128 { &[1, 4, 8] } else { &[1] };
                    for &live_rows in live_modes {
                        for &seq_ctas in seq_modes {
                            let (spec, entry) =
                                ling3_fixture(heads, cap, state_dtype, live_rows, seq_ctas);
                            let l = validate_entry(&spec, &entry).unwrap();
                            assert_eq!(l.profile, Profile::Ling3);
                            assert_eq!(l.heads, heads);
                            assert_eq!(l.capacity, cap);
                            assert_eq!(l.state_dtype, state_dtype);
                            assert_eq!(l.live_rows, live_rows);
                            assert_eq!(l.seq_ctas, seq_ctas);
                            assert_eq!(l.in_width(), if heads == 64 { 32960 } else { 16544 });
                            // Verify exact scratch matches Milestone 1 & cuteafd-loader/src/families/ling3/cache.rs
                            if cap == 64 {
                                assert_eq!(
                                    l.scratch,
                                    if heads == 64 { 11_558_912 } else { 5_787_648 }
                                );
                            } else if cap == 128 {
                                assert_eq!(
                                    l.scratch,
                                    if heads == 64 { 23_117_824 } else { 11_575_296 }
                                );
                            }
                            let (w, mut b) = buffers(l);
                            // High-slot Big-PID (> 2^31 B) state buffer validates cleanly in 64-bit usize.
                            if heads == 64 && state_dtype == StateDtype::Float32 && cap == 128 {
                                b.state_slots = 600;
                                b.state.bytes = l.state_bytes(600).unwrap();
                                assert!(b.state.bytes > i32::MAX as usize);
                                b.conv_state.bytes = l.conv_state_bytes(600).unwrap();
                                assert!(l.operands(w, b).is_ok());
                            } else {
                                assert!(l.operands(w, b).is_ok());
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn ling3_kda_core_rejects_drift_and_invalid_manifests() {
        let (s, e) = ling3_fixture(64, 128, StateDtype::BFloat16, true, 4);
        for (key, value) in [
            ("family", json!("glmf")),
            ("hidden", json!(7168)),
            ("kda_heads", json!(32)),
            ("norm_eps", json!(1e-5)),
            ("output_gate", json!("low_rank")),
            ("o_norm_dtype", json!("float32")),
            ("round_qk", json!(false)),
            ("kda_qk_round", json!("f32")),
            ("kda_beta", json!("bf16")),
            ("kda_onorm_eps", json!(1e-5)),
            ("state_dtype", json!("float32")),
            ("state_rounding", json!("tile")),
            ("replay_rows", json!(64)),
            ("live_rows", json!(false)),
            ("seq_ctas", json!(0)),
            ("seq_ctas", json!(1)),
            ("seq_ctas", json!(70000)),
        ] {
            let mut bad = s.clone();
            bad.geometry[key] = value;
            assert!(validate_entry(&bad, &e).is_err(), "expected rejection for {key}");
        }
        // Prefill rejects live_rows and seq_ctas > 1.
        let (mut pre, pre_e) = ling3_fixture(64, 4096, StateDtype::Float32, false, 1);
        pre.geometry["seq_ctas"] = json!(4);
        assert!(validate_entry(&pre, &pre_e).is_err());
        let mut live_pre = ling3_fixture(64, 4096, StateDtype::Float32, false, 1).0;
        live_pre.name = "ling3_kda_core_m4096_live".into();
        assert!(validate_entry(&live_pre, &pre_e).is_err());
        // State dtype pointer mismatch (FP32 pointer declared for _bf16 program).
        let mut bad_e = e.clone();
        bad_e["pointers"][11]["dtype"] = json!("float32");
        assert!(validate_entry(&s, &bad_e).is_err());
        // Wrong capacity.
        let mut bad_cap = s.clone();
        bad_cap.capacity_rows = 64;
        assert!(validate_entry(&bad_cap, &e).is_err());
    }

    /// #1023: a prefill core that runs the chunked recurrence at every row count attests
    /// `exact_row_cap` equal to its capacity, and takes one sequence per launch at any width.
    #[test]
    fn ling3_kda_prefill_chunked_all_rows_attestation_and_single_sequence() {
        let (mut spec, entry) = ling3_fixture(64, 4096, StateDtype::Float32, false, 1);
        let default = validate_entry(&spec, &entry).unwrap();
        assert!(!default.chunked_all_rows);
        spec.geometry["chunked_all_rows"] = json!(true);
        spec.geometry["exact_row_cap"] = json!(4096);
        let fixed = validate_entry(&spec, &entry).unwrap();
        assert!(fixed.chunked_all_rows);
        let (w, mut b) = buffers(fixed);
        b.rows = 44;
        assert!(fixed.operands(w, b).is_ok());
        b.sequences = 2;
        assert!(fixed.operands(w, b).is_err(), "chunked recurrence is one sequence per launch");
        let (w, mut b) = buffers(default);
        b.rows = 44;
        b.sequences = 2;
        assert!(default.operands(w, b).is_ok(), "the default program keeps short multi-sequence units");
        for (cap, flag) in [(json!(64), json!(true)), (json!(null), json!(true)), (json!(4096), json!("yes"))] {
            let mut bad = spec.clone();
            bad.geometry["exact_row_cap"] = cap;
            bad.geometry["chunked_all_rows"] = flag;
            assert!(validate_entry(&bad, &entry).is_err());
        }
        // Decode cores keep the token-sequential recurrence.
        let (mut dec, dec_entry) = ling3_fixture(64, 128, StateDtype::Float32, false, 1);
        dec.geometry["chunked_all_rows"] = json!(true);
        dec.geometry["exact_row_cap"] = json!(128);
        assert!(validate_entry(&dec, &dec_entry).is_err());
    }

    #[test]
    fn ling3_kda_commit_contracts_and_grid_limits() {
        for heads in [64, 32] {
            for replay_rows in [64, 128] {
                for state_dtype in [StateDtype::Float32, StateDtype::BFloat16] {
                    let (spec, entry) = ling3_commit_fixture(heads, replay_rows, state_dtype);
                    let l = validate_commit_entry(&spec, &entry).unwrap();
                    assert_eq!((l.heads, l.replay_rows, l.state_dtype), (heads, replay_rows, state_dtype));

                    let layers = 63;
                    let slots = 144;
                    let state_bytes = l.state_pool_bytes(layers, slots).unwrap();
                    let conv_bytes = l.conv_pool_bytes(layers, slots).unwrap();
                    let replay_bytes = layers * l.replay_bytes();
                    if heads == 64 && state_dtype == StateDtype::Float32 {
                        // Exact 35.44 GiB TP1 FP32 state pool at C=64 + 80 marks!
                        assert_eq!(state_bytes, 38_050_725_888);
                    }
                    let b = CommitBatch {
                        sequences: 64,
                        layers,
                        slots,
                        state: Buffer { ptr: 0x10_0000_0000 as *mut c_void, bytes: state_bytes, device_id: 0, flags: 0 },
                        conv_state: Buffer { ptr: 0x30_0000_0000 as *mut c_void, bytes: conv_bytes, device_id: 0, flags: 0 },
                        replay: Buffer { ptr: 0x40_0000_0000 as *mut c_void, bytes: replay_bytes, device_id: 0, flags: 0 },
                        tables: Buffer { ptr: 0x50_0000_0000 as *mut c_void, bytes: 64 * 12, device_id: 0, flags: 0 },
                    };
                    assert!(l.operands(b).is_ok());

                    // Exceeding CUDA grid.z = 65535 fails closed.
                    let mut too_many = b;
                    too_many.sequences = 1041;
                    too_many.slots = 1041;
                    too_many.tables.bytes = 1041 * 12;
                    too_many.state.bytes = l.state_pool_bytes(layers, 1041).unwrap();
                    too_many.conv_state.bytes = l.conv_pool_bytes(layers, 1041).unwrap();
                    assert!(l.operands(too_many).is_err());

                    // Corrupt manifest fields fail closed.
                    let mut bad_s = spec.clone();
                    bad_s.geometry["replay_bytes"] = json!(1024);
                    assert!(validate_commit_entry(&bad_s, &entry).is_err());
                    let mut bad_s = spec.clone();
                    bad_s.scratch.insert("scratch".into(), 1024);
                    assert!(validate_commit_entry(&bad_s, &entry).is_err());
                    let mut bad_e = entry.clone();
                    bad_e["op"] = json!("kda_core");
                    assert!(validate_commit_entry(&spec, &bad_e).is_err());
                }
            }
        }
        assert!(ProjectedKdaCommit::ling3_program_name(48, 64, StateDtype::Float32).is_err());
        assert!(ProjectedKdaCommit::ling3_program_name(64, 32, StateDtype::Float32).is_err());
    }

    #[test]
    fn rejects_abi_and_arithmetic_drift() {
        let (s, e) = fixture(32, 128);
        for (key, value) in [
            ("hidden", json!(7168)),
            ("kda_heads", json!(64)),
            ("decode", json!(false)),
            ("replay_rows", json!(64)),
            ("state_dtype", json!("bfloat16")),
            ("output_gate", json!("full_rank")),
            ("projected_inputs", json!(false)),
            ("norm_eps", json!(1e-6)),
        ] {
            let mut bad = s.clone();
            bad.geometry[key] = value;
            assert!(validate_entry(&bad, &e).is_err(), "{key}");
        }
        let mut bad = s.clone();
        bad.scratch
            .insert("scratch".into(), s.scratch["scratch"] + 1024);
        assert!(validate_entry(&bad, &e).is_err());
        let mut bad = s.clone();
        bad.pointers.swap(3, 4);
        assert!(validate_entry(&bad, &e).is_err());
        for (key, value) in [
            ("dtype", json!("float32")),
            ("shape", json!("[rows,8192]")),
            ("role", json!("out")),
        ] {
            let mut bad = e.clone();
            bad["pointers"][0][key] = value;
            assert!(validate_entry(&s, &bad).is_err(), "{key}");
        }
        let mut bad = e;
        bad["scalars"][1]["name"] = json!("mode");
        assert!(validate_entry(&s, &bad).is_err());
    }
    /// Validate real TP1/TP2 exporter output without loading a GPU library.
    #[test]
    #[ignore = "requires the two exported Flash stage ABI listings"]
    fn exported_flash_native_stages_validate() {
        let paths = std::env::var_os("CUTEAFD_FLASH_STAGE_ABIS")
            .expect("CUTEAFD_FLASH_STAGE_ABIS: TP1 and TP2 manifest paths");
        let mut checked = std::collections::BTreeSet::new();
        for path in std::env::split_paths(&paths) {
            let listing: serde_json::Value =
                serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
            for entry in listing["programs"].as_array().unwrap() {
                let name = entry["name"].as_str().unwrap();
                if !name.contains("_kda_projected_")
                    && !name.contains("_absorb_fp8_")
                    && !name.contains("_values_fp8_")
                {
                    continue;
                }
                let spec = ProgramSpec {
                    name: name.into(),
                    pointers: entry["pointers"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|p| p["name"].as_str().unwrap().into())
                        .collect(),
                    scalar_kinds: entry["scalars"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|s| {
                            assert_eq!(s["type"], "int32");
                            b'i'
                        })
                        .collect(),
                    scratch: entry["scratch_bytes_at_capacity"]
                        .as_object()
                        .unwrap()
                        .iter()
                        .map(|(k, v)| (k.clone(), v.as_u64().unwrap()))
                        .collect(),
                    capacity_rows: entry["capacity_rows"].as_u64().unwrap().try_into().unwrap(),
                    geometry: entry["geometry"].clone(),
                };
                if name.contains("_kda_projected_") {
                    validate_entry(&spec, entry).unwrap_or_else(|e| panic!("{name}: {e}"));
                } else {
                    super::super::glm_stage::validate_entry(&spec, entry)
                        .unwrap_or_else(|e| panic!("{name}: {e}"));
                }
                assert!(
                    checked.insert(name.to_owned()),
                    "duplicate exported stage {name}"
                );
            }
        }
        let expected: std::collections::BTreeSet<_> = ["glmf_stage", "glmf2_stage"]
            .into_iter()
            .flat_map(|prefix| {
                ["kda_projected", "absorb_fp8", "values_fp8"]
                    .into_iter()
                    .flat_map(move |op| {
                        [64, 128, 4096]
                            .into_iter()
                            .map(move |rows| format!("{prefix}_{op}_m{rows}"))
                    })
            })
            .collect();
        assert_eq!(checked, expected);
    }

    fn buffers(l: Layout) -> (Weights, Batch) {
        let mut id = 0usize;
        let mut buffer = || {
            id += 1;
            Buffer {
                ptr: (id * 0x10_0000_0000) as *mut c_void,
                bytes: 0x4_0000_0000,
                device_id: 0,
                flags: 0,
            }
        };
        let w = Weights {
            convolution: buffer(),
            a_log: buffer(),
            dt_bias: buffer(),
            norm: buffer(),
        };
        let b = Batch {
            rows: 17,
            sequences: 1,
            state_slots: 2,
            speculative: false,
            q: buffer(),
            k: buffer(),
            v: buffer(),
            decay: buffer(),
            gate: buffer(),
            beta: buffer(),
            conv_state: buffer(),
            state: buffer(),
            slots: buffer(),
            first: buffer(),
            output: buffer(),
            replay: buffer(),
            scratch: Buffer {
                bytes: l.scratch,
                ..buffer()
            },
        };
        (w, b)
    }

    #[test]
    fn checks_extents_devices_aliases_and_prefill_sequences() {
        let (s, e) = fixture(64, 128);
        let l = validate_entry(&s, &e).unwrap();
        let (w, b) = buffers(l);
        assert!(l.operands(w, b).is_ok());
        let mut bad = b;
        bad.beta.bytes = 1;
        assert!(l.operands(w, bad).is_err());
        let mut bad = b;
        bad.state.device_id = 1;
        assert!(l.operands(w, bad).is_err());
        let mut bad = b;
        bad.output.ptr = b.q.ptr;
        assert!(l.operands(w, bad).is_err());
        let mut bad = b;
        bad.replay.bytes = l.replay_bytes() / 2;
        assert!(l.operands(w, bad).is_err());
        let mut bad = b;
        bad.state_slots = usize::MAX;
        assert!(l.operands(w, bad).is_err());
        let (s, e) = fixture(32, 4096);
        let l = validate_entry(&s, &e).unwrap();
        let (w, mut b) = buffers(l);
        b.rows = 65;
        b.sequences = 2;
        assert!(l.operands(w, b).is_err());
        b.sequences = 1;
        assert!(l.operands(w, b).is_ok());
        b.speculative = true;
        assert!(l.operands(w, b).is_err());
    }
}
