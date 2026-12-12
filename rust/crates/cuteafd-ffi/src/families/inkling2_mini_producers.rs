//! Inkling 2 Mini TP1 arithmetic producers, looped cross-pass controllers, and fused per-visit glue.
use crate::{inkling2::producers::Precision, programs::{Program, Programs, Scalar}, CuteafdDeviceBuffer as Buffer};
use anyhow::{ensure, Result};
use std::ffi::c_void;
use cuteafd_core::GqaRowServingLayout as Kv;

pub use crate::inkling2::producers::Precision as MiniPrecision;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Convolution { width: usize, dynamic: bool, precision: Precision },
    Clip { relative: bool, key: bool, global: bool, precision: Precision },
    Residual { queries: usize, max_candidates: usize, addend: bool },
    LoopPairNorm { slots: usize, broadcast_dest: bool },
    LoopBlendNorm { slots: usize, broadcast_dest: bool, broadcast_weight: bool },
    ControllerDown,
    ControllerUp,
    AttnInProjLocal,
    AttnInProjGlobal,
    Router,
    Gate { precision: Precision },
    Norm { value: bool, precision: Precision },
    KvPack { precision: Precision, format: Kv },
    // Dedicated Mini fused per-visit glue programs:
    FastNorm,
    ResidualNorm { queries: usize },
    LoopBlendNormFast { slots: usize, broadcast_dest: bool, broadcast_weight: bool },
    ResidualPairNorm,
    AttnCrossPairNorm { broadcast_dest: bool },
    AttnPrep { local: bool, fp8: bool, replay: bool },
    PostAttnConv { starts_block: bool, replay: bool },
    PostMlpConvResidual { replay: bool },
    FastRouter,
}

fn precision_suffix(p: Precision) -> &'static str {
    match p { Precision::Bf16 => "bf16", Precision::F32 => "f32" }
}

impl Op {
    pub fn name(self) -> Result<String> {
        Ok(format!("inkling2_mini_{}", match self {
            Self::Convolution { width, dynamic, precision } => {
                ensure!(matches!((width, dynamic), (2304, false) | (1024, false) | (1024, true)),
                    "Inkling 2 Mini convolution geometry unsupported");
                format!("conv_{}_h{width}_{}_v2", if dynamic { "dynamic" } else { "static" }, precision_suffix(precision))
            }
            Self::Clip { relative, key, global, precision } => {
                ensure!(!(relative && key) && !(key && global), "Inkling 2 Mini clip site unsupported");
                format!("clip_{}_{}_{}", if global { "global" } else { "local" },
                    if key { "k" } else if relative { "r" } else { "q" }, precision_suffix(precision))
            }
            Self::Residual { queries, max_candidates, addend } => {
                ensure!(matches!((queries, max_candidates), (1, 5) | (3, 5) | (4, 2)),
                    "Inkling 2 Mini residual geometry unsupported");
                format!("residual_q{queries}_c{max_candidates}_{}", if addend { "add" } else { "keep" })
            }
            Self::LoopPairNorm { slots, broadcast_dest } => {
                ensure!(matches!((slots, broadcast_dest), (1, false) | (3, true) | (3, false)),
                    "Inkling 2 Mini loop pair_norm geometry unsupported");
                format!("loop_pair_norm_s{slots}{}", if broadcast_dest { "_bcast" } else { "" })
            }
            Self::LoopBlendNorm { slots, broadcast_dest, broadcast_weight } => {
                ensure!(matches!((slots, broadcast_dest, broadcast_weight),
                    (1, false, false) | (3, true, true) | (3, false, false)),
                    "Inkling 2 Mini loop blend_norm geometry unsupported");
                format!("loop_blend_norm_s{slots}{}", if broadcast_dest { "_bcast" } else { "" })
            }
            Self::ControllerDown => "controller_down".into(),
            Self::ControllerUp => "controller_up".into(),
            Self::AttnInProjLocal => "attn_in_proj_local".into(),
            Self::AttnInProjGlobal => "attn_in_proj_global".into(),
            Self::Router => "router_e128_k8".into(),
            Self::Gate { precision } => format!("gate_h3072_{}", precision_suffix(precision)),
            Self::Norm { value, precision } => if value {
                format!("norm_v_h8_d128_{}", precision_suffix(precision))
            } else {
                format!("norm_h2304_{}", precision_suffix(precision))
            },
            Self::KvPack { precision, format } => format!("kv_pack_{}_{}_v2", format.program_tag(), precision_suffix(precision)),
            Self::FastNorm => "fast_norm_h2304_bf16".into(),
            Self::ResidualNorm { queries } => {
                ensure!(matches!(queries, 1 | 3), "Inkling 2 Mini residual_norm queries unsupported");
                format!("residual_norm_q{queries}_c5")
            }
            Self::LoopBlendNormFast { slots, broadcast_dest, broadcast_weight } => {
                ensure!(matches!((slots, broadcast_dest, broadcast_weight),
                    (1, false, false) | (3, true, true) | (3, false, false)),
                    "Inkling 2 Mini fast loop blend_norm geometry unsupported");
                format!("loop_blend_norm_fast_s{slots}{}", if broadcast_dest { "_bcast" } else { "" })
            }
            Self::ResidualPairNorm => "residual_pair_norm_s1".into(),
            Self::AttnCrossPairNorm { broadcast_dest } => {
                format!("attn_cross_pair_norm{}", if broadcast_dest { "_bcast" } else { "" })
            }
            Self::AttnPrep { local, fp8, replay } => {
                ensure!(!(local && fp8), "Inkling 2 Mini local attn_prep does not use fp8");
                format!("attn_prep_{}_{}_{}",
                    if local { "local" } else { "global" },
                    if fp8 { "fp8" } else { "bf16" },
                    if replay { "replay" } else { "strided" })
            }
            Self::PostAttnConv { starts_block, replay } => {
                format!("post_attn_conv_{}_{}",
                    if starts_block { "start" } else { "cont" },
                    if replay { "replay" } else { "strided" })
            }
            Self::PostMlpConvResidual { replay } => {
                format!("post_mlp_conv_residual_{}", if replay { "replay" } else { "strided" })
            }
            Self::FastRouter => "fast_router_e128_k8".into(),
        }))
    }

    fn pointers(self) -> &'static [&'static str] {
        match self {
            Self::Convolution { .. } => &["x", "weight", "dynamic", "history", "first", "slots", "out"],
            Self::Clip { .. } => &["x", "scale", "positions", "out"],
            Self::Residual { .. } => &["arena", "addend", "query", "out"],
            Self::LoopPairNorm { .. } => &["dest", "msg", "out"],
            Self::LoopBlendNorm { .. } | Self::LoopBlendNormFast { .. } => {
                &["dest", "msg", "forget_gain", "weight", "out"]
            }
            Self::ControllerDown => &["x", "w", "out", "partial"],
            Self::ControllerUp => &["x", "w", "out"],
            Self::Router | Self::FastRouter => &["logits", "bias", "ids", "weights"],
            Self::AttnInProjLocal => &[
                "xq", "xk", "xv",
                "wq", "wr", "wgate", "wsink", "wk", "wv",
                "out_q", "out_r", "out_gate", "out_sink", "out_k", "out_v",
            ],
            Self::AttnInProjGlobal => &[
                "xq", "xk", "xv",
                "wq", "wr", "wgate", "wsink", "wk", "wv", "wk_dyn", "wv_dyn",
                "out_q", "out_r", "out_gate", "out_sink", "out_k", "out_v", "out_k_dyn", "out_v_dyn",
            ],
            Self::Gate { .. } => &["x", "gate", "gamma", "out"],
            Self::Norm { .. } | Self::FastNorm => &["x", "weight", "out"],
            Self::KvPack { .. } => &["k", "v", "slots", "cache"],
            Self::ResidualNorm { .. } => &["arena", "query", "weight", "out"],
            Self::ResidualPairNorm => &["arena", "query", "msg", "mixed_out", "paired_out"],
            Self::AttnCrossPairNorm { .. } => {
                &["arena", "attn_query", "prev_arena", "cross_query", "dest_out", "msg_out", "paired_out"]
            }
            Self::AttnPrep { .. } => &[
                "q", "q_scale", "r", "r_scale", "positions", "q_out", "rel_input_out",
                "k_bf16", "k_weight", "k_dynamic", "k_history",
                "v_bf16", "v_weight", "v_dynamic", "v_history",
                "first", "conv_slots", "cache_slots", "cache", "k_replay", "v_replay",
            ],
            Self::PostAttnConv { .. } => &[
                "x_bf16", "weight", "history", "first", "slots", "partial", "arena", "out_base", "replay",
            ],
            Self::PostMlpConvResidual { .. } => &[
                "x_bf16", "weight", "history", "first", "slots", "base", "partial", "arena", "replay",
            ],
        }
    }
}

pub struct Producer<'a> {
    program: Program<'a>,
    live: Option<Program<'a>>,
    op: Op,
    rows: usize,
}

impl<'a> Producer<'a> {
    pub fn load(programs: &'a Programs<'a>, op: Op) -> Result<Self> {
        ensure!(!matches!(op, Op::KvPack { format, .. } if format.bms_layout().is_some()),
            "Inkling BMS writer requires the separate staging/launch-row ABI");
        let program = programs.program(&op.name()?, op.pointers())?;
        let spec = program.spec();
        let kinds: &[u8] = match op {
            Op::Residual { .. }
            | Op::ResidualNorm { .. }
            | Op::ResidualPairNorm
            | Op::AttnCrossPairNorm { .. } => b"iii",
            Op::Convolution { .. } => b"il",
            Op::AttnPrep { .. } => b"illl",
            Op::PostAttnConv { .. } | Op::PostMlpConvResidual { .. } => b"iiilll",
            _ => b"i",
        };
        let scratch_ok = if op == Op::ControllerDown {
            spec.scratch.len() == 1 && spec.scratch.get("partial") == Some(&(u64::from(spec.capacity_rows) * 8 * 64 * 4))
        } else { spec.scratch.is_empty() };
        ensure!(spec.capacity_rows > 0 && spec.capacity_rows <= 4096 && spec.scalar_kinds == kinds
            && scratch_ok, "Inkling 2 Mini producer export capacity/scalars/scratch differs");
        let g = &spec.geometry;
        let equal = |name: &str, expected: serde_json::Value| -> Result<()> {
            ensure!(g[name] == expected,
                "Inkling 2 Mini producer geometry {name} differs: actual={}, expected={expected}", g[name]);
            Ok(())
        };
        match op {
            Op::Convolution { width, dynamic, .. } => {
                equal("cache_abi", 2.into())?;
                equal("width", width.into())?; equal("taps", 4.into())?;
                equal("heads", if dynamic { (width / 128).into() } else { 1.into() })?;
                equal("dynamic", dynamic.into())?; equal("history", "newest_first".into())?;
            }
            Op::Clip { relative, key, global, .. } => {
                equal("heads", (if key { 8 } else { 24 }).into())?;
                equal("dim", if relative { 16.into() } else { 128.into() })?;
                equal("scaled", (!key).into())?;
                let threshold = if relative { 8. } else { 128f64.sqrt() * 2. };
                equal("threshold", threshold.into())?;
                equal("log_floor", if global { 8192.into() } else { 0.into() })?;
                equal("log_alpha", if global { 0.1.into() } else { 0.0.into() })?;
                equal("eps", 1e-6.into())?;
            }
            Op::Residual { queries, max_candidates, addend } => {
                equal("hidden", 2304.into())?; equal("queries", queries.into())?;
                equal("max_candidates", max_candidates.into())?;
                equal("normalize_values", true.into())?;
                equal("addend", addend.into())?; equal("eps", 1e-6.into())?;
            }
            Op::LoopPairNorm { slots, broadcast_dest } => {
                equal("hidden", 2304.into())?; equal("slots", slots.into())?;
                equal("broadcast_dest", broadcast_dest.into())?; equal("eps", 1e-6.into())?;
            }
            Op::LoopBlendNorm { slots, broadcast_dest, broadcast_weight }
            | Op::LoopBlendNormFast { slots, broadcast_dest, broadcast_weight } => {
                equal("hidden", 2304.into())?; equal("slots", slots.into())?;
                equal("broadcast_dest", broadcast_dest.into())?;
                equal("broadcast_weight", broadcast_weight.into())?;
                equal("eps", 1e-6.into())?;
            }
            Op::ControllerDown => {
                equal("width", 4608.into())?; equal("outputs", 64.into())?;
                equal("output_dtype", "torch.bfloat16".into())?;
                equal("reduction", "split8_ordered_k16_fold".into())?; equal("splits", 8.into())?;
            }
            Op::ControllerUp => {
                equal("width", 64.into())?; equal("outputs", 4608.into())?;
                equal("output_dtype", "torch.float32".into())?;
                equal("reduction", "ordered_k16".into())?;
            }
            Op::AttnInProjLocal => {
                equal("width", 2304.into())?;
                equal("small_row_max", 8.into())?;
                equal("global_dynamic", false.into())?;
                equal("outputs", serde_json::json!([3072, 384, 3072, 24, 1024, 1024]))?;
                equal("reduction", "ordered_k16".into())?;
            }
            Op::AttnInProjGlobal => {
                equal("width", 2304.into())?;
                equal("small_row_max", 8.into())?;
                equal("global_dynamic", true.into())?;
                equal("outputs", serde_json::json!([3072, 384, 3072, 24, 1024, 1024, 32, 32]))?;
                equal("reduction", "ordered_k16".into())?;
            }
            Op::Router | Op::FastRouter => {
                equal("experts", 128.into())?; equal("topk", 8.into())?; equal("route_scale", 8.0.into())?;
            }
            Op::Gate { .. } => {
                equal("width", 3072.into())?; equal("situ", false.into())?;
            }
            Op::Norm { value, precision } => {
                equal("width", if value { 128.into() } else { 2304.into() })?;
                equal("heads", if value { 8.into() } else { 1.into() })?;
                equal("weighted", (!value).into())?; equal("eps", 1e-6.into())?;
                equal("output_dtype", match precision {
                    Precision::Bf16 => "torch.bfloat16", Precision::F32 => "torch.float32"
                }.into())?;
            }
            Op::KvPack { precision, format } => {
                equal("cache_abi", 2.into())?;
                equal("kv_format", format.label().into())?;
                equal("record_bytes", format.record_bytes(8, 128).into())?;
                equal("scale_offset", (if format == Kv::Fp8 { 2048 } else { 0 }).into())?;
                equal("heads", 8.into())?; equal("dim", 128.into())?;
                equal("input_dtype", match precision {
                    Precision::Bf16 => "torch.bfloat16", Precision::F32 => "torch.float32"
                }.into())?;
            }
            Op::FastNorm => {
                equal("width", 2304.into())?; equal("eps", 1e-6.into())?;
                equal("output_dtype", "torch.bfloat16".into())?;
            }
            Op::ResidualNorm { queries } => {
                equal("hidden", 2304.into())?; equal("queries", queries.into())?;
                equal("max_candidates", 5.into())?; equal("eps", 1e-6.into())?;
                equal("output_dtype", "torch.bfloat16".into())?;
            }
            Op::ResidualPairNorm => {
                equal("hidden", 2304.into())?; equal("slots", 1.into())?;
                equal("max_candidates", 5.into())?; equal("eps", 1e-6.into())?;
            }
            Op::AttnCrossPairNorm { broadcast_dest } => {
                equal("hidden", 2304.into())?; equal("broadcast_dest", broadcast_dest.into())?;
                equal("max_candidates", 5.into())?; equal("eps", 1e-6.into())?;
            }
            Op::AttnPrep { local, fp8, replay } => {
                equal("local", local.into())?; equal("fp8", fp8.into())?; equal("replay", replay.into())?;
                equal("heads", 24.into())?; equal("kv_heads", 8.into())?; equal("head_dim", 128.into())?;
                equal("rel_dim", 16.into())?; equal("rel_padded", 64.into())?; equal("taps", 4.into())?;
            }
            Op::PostAttnConv { starts_block, replay } => {
                equal("hidden", 2304.into())?; equal("taps", 4.into())?;
                equal("starts_block", starts_block.into())?; equal("replay", replay.into())?;
            }
            Op::PostMlpConvResidual { replay } => {
                equal("hidden", 2304.into())?; equal("taps", 4.into())?; equal("replay", replay.into())?;
            }
        }
        let rows = spec.capacity_rows as usize;
        Ok(Self { program, live: None, op, rows })
    }

    /// The zero-waste `*_live` twin this producer launches inside a bucketed decode graph.
    pub fn live_name(&self) -> String { crate::live_program_name(&self.program.spec().name) }
    pub fn has_live(&self) -> bool { self.live.is_some() }

    /// Load and validate the `{exact}_live` twin (the exact ABI plus a trailing
    /// `live_rows_ptr`, the same scalars, scratch and geometry plus `live_rows: true`).
    pub fn bind_live(&mut self, programs: &'a Programs<'a>) -> Result<()> {
        if self.live.is_some() { return Ok(()); }
        let name = self.live_name();
        let spec = programs.spec_optional(&name)?
            .ok_or_else(|| anyhow::anyhow!("bucketed decode requires missing Inkling 2 Mini producer {name}"))?;
        crate::validate_live_twin(self.program.spec(), spec, &[])?;
        let mut pointers = self.op.pointers().to_vec();
        pointers.push(crate::LIVE_ROWS_POINTER);
        self.live = Some(programs.program(&name, &pointers)?);
        Ok(())
    }

    /// The bound twin for a bucketed launch; never the exact program.
    fn live_program(&self, live_rows_ptr: *const u32) -> Result<&Program<'a>> {
        let program = self.live.as_ref().ok_or_else(|| anyhow::anyhow!(
            "bucketed decode requires unbound Inkling 2 Mini producer {}", self.live_name()))?;
        ensure!(!live_rows_ptr.is_null() && (live_rows_ptr as usize).is_multiple_of(4),
            "Inkling 2 Mini producer live_rows_ptr is null or unaligned");
        Ok(program)
    }

    fn check_common(&self, buffers: &[Buffer], rows: usize) -> Result<()> {
        ensure!(rows > 0 && rows <= self.rows && buffers.len() == self.op.pointers().len()
            && buffers.iter().all(|b| !b.ptr.is_null() && b.device_id == buffers[0].device_id && b.flags == 0),
            "Inkling 2 Mini producer live rows/device/pointer count differs");
        Ok(())
    }

    /// # Safety
    /// Buffers in the named ABI order have the declared typed extents on the
    /// stream's device. Writers do not alias readers. Owners and stream survive queued work.
    pub unsafe fn launch(&self, buffers: &[Buffer], rows: usize, residual: Option<(usize, usize)>,
        stream: *mut c_void) -> Result<()> {
        let (pointers, scalars) = self.operands(buffers, rows, residual)?;
        // SAFETY: caller supplies typed extents/metadata/lifetimes; ABI and counts checked.
        unsafe { self.program.launch(&pointers, &scalars, stream)?; }
        Ok(())
    }

    /// Zero-waste form of [`Self::launch`] inside a bucketed decode graph: `rows` is the
    /// bucket (every scalar and route is the exact program's at that width) and
    /// `*live_rows_ptr` bounds the rows read and written. Requires [`Self::bind_live`];
    /// never falls back to the exact program.
    ///
    /// # Safety
    /// As [`Self::launch`], plus `live_rows_ptr` is a live 4-byte aligned device `u32`
    /// on the stream's device, uploaded before the launch and kept through every replay.
    pub unsafe fn launch_live(&self, buffers: &[Buffer], rows: usize, residual: Option<(usize, usize)>,
        live_rows_ptr: *const u32, stream: *mut c_void) -> Result<()> {
        let program = self.live_program(live_rows_ptr)?;
        let (mut pointers, scalars) = self.operands(buffers, rows, residual)?;
        pointers.push(live_rows_ptr.cast_mut().cast());
        // SAFETY: as `launch`, plus the caller's live header outlives every replay.
        unsafe { program.launch(&pointers, &scalars, stream)?; }
        Ok(())
    }

    fn operands(&self, buffers: &[Buffer], rows: usize, residual: Option<(usize, usize)>)
        -> Result<(Vec<*mut c_void>, Vec<Scalar>)> {
        self.check_common(buffers, rows)?;
        let required: Vec<usize> = match self.op {
            Op::ControllerDown => vec![rows * 4608 * 2, 64 * 4608 * 2, rows * 64 * 2, rows * 8 * 64 * 4],
            Op::ControllerUp => vec![rows * 64 * 2, 4608 * 64 * 2, rows * 4608 * 4],
            Op::AttnInProjLocal => vec![
                rows * 2304 * 2, rows * 2304 * 2, rows * 2304 * 2,
                3072 * 2304 * 2, 384 * 2304 * 2, 3072 * 2304 * 2, 24 * 2304 * 2, 1024 * 2304 * 2, 1024 * 2304 * 2,
                rows * 3072 * 2, rows * 384 * 2, rows * 3072 * 2, rows * 24 * 4, rows * 1024 * 2, rows * 1024 * 2,
            ],
            Op::AttnInProjGlobal => vec![
                rows * 2304 * 2, rows * 2304 * 2, rows * 2304 * 2,
                3072 * 2304 * 2, 384 * 2304 * 2, 3072 * 2304 * 2, 24 * 2304 * 2, 1024 * 2304 * 2, 1024 * 2304 * 2,
                32 * 2304 * 2, 32 * 2304 * 2,
                rows * 3072 * 2, rows * 384 * 2, rows * 3072 * 2, rows * 24 * 4, rows * 1024 * 2, rows * 1024 * 2,
                rows * 32 * 4, rows * 32 * 4,
            ],
            _ => vec![],
        };
        ensure!(buffers.iter().zip(required).all(|(b, size)| b.bytes >= size && b.ptr as usize % 16 == 0),
            "Inkling 2 Mini projection extent/alignment differs");
        let mut scalars = vec![Scalar::I32(rows as i32)];
        match (self.op, residual) {
            (
                Op::Residual { .. }
                | Op::ResidualNorm { .. }
                | Op::ResidualPairNorm
                | Op::AttnCrossPairNorm { .. },
                Some((arena_rows, candidates)),
            ) => {
                let max_c = match self.op {
                    Op::Residual { max_candidates, .. } => max_candidates,
                    _ => 5,
                };
                ensure!(arena_rows >= rows && arena_rows <= i32::MAX as usize
                    && (1..=max_c).contains(&candidates),
                    "Inkling 2 Mini residual arena/candidates differ");
                scalars.extend([Scalar::I32(arena_rows as i32), Scalar::I32(candidates as i32)]);
            }
            (Op::Convolution { width, .. }, Some((stride, slots))) => {
                ensure!(stride >= 3 * width && stride <= i64::MAX as usize && slots > 0
                    && buffers[3].bytes >= (slots - 1).checked_mul(stride)
                        .and_then(|n| n.checked_add(3 * width))
                        .and_then(|n| n.checked_mul(4)).unwrap_or(usize::MAX),
                    "Inkling 2 Mini convolution history stride/extent differs");
                scalars.push(Scalar::I64(stride as i64));
            }
            (Op::Convolution { width, precision, .. }, None) => {
                ensure!(buffers[3].bytes >= 3 * width * precision.bytes(), "Inkling 2 Mini history too short");
                scalars.push(Scalar::I64((3 * width) as i64));
            }
            (Op::AttnPrep { .. } | Op::PostAttnConv { .. } | Op::PostMlpConvResidual { .. }, _) => {
                anyhow::bail!("use dedicated launch helper for fused Mini conv producers");
            }
            (
                Op::Residual { .. }
                | Op::ResidualNorm { .. }
                | Op::ResidualPairNorm
                | Op::AttnCrossPairNorm { .. },
                None,
            ) | (_, Some(_)) => {
                anyhow::bail!("Inkling 2 Mini producer residual scalar ABI differs");
            }
            (_, None) => {}
        }
        Ok((buffers.iter().map(|b| b.ptr).collect(), scalars))
    }

    /// # Safety
    /// Buffers match `Op::AttnPrep` ABI extents and do not alias across readers/writers.
    pub unsafe fn launch_attn_prep(
        &self,
        buffers: &[Buffer],
        rows: usize,
        slot_stride: usize,
        lag_stride: usize,
        replay_stride: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        let (pointers, scalars) = self.attn_prep_operands(buffers, rows, slot_stride, lag_stride, replay_stride)?;
        // SAFETY: validated extents/strides/lifetimes on retained stream.
        unsafe { self.program.launch(&pointers, &scalars, stream)?; }
        Ok(())
    }

    /// Zero-waste [`Self::launch_attn_prep`] in a bucketed decode graph: `rows` is the bucket,
    /// `*live_rows_ptr` bounds the rows clipped, convolved, committed and packed (the last
    /// live row ends the last sequence). Requires [`Self::bind_live`]; never falls back.
    ///
    /// # Safety
    /// As [`Self::launch_attn_prep`], plus a live aligned device `u32` header kept through every replay.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_attn_prep_live(
        &self,
        buffers: &[Buffer],
        rows: usize,
        slot_stride: usize,
        lag_stride: usize,
        replay_stride: usize,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        let program = self.live_program(live_rows_ptr)?;
        let (mut pointers, scalars) = self.attn_prep_operands(buffers, rows, slot_stride, lag_stride, replay_stride)?;
        pointers.push(live_rows_ptr.cast_mut().cast());
        // SAFETY: as `launch_attn_prep`, plus the caller's live header outlives every replay.
        unsafe { program.launch(&pointers, &scalars, stream)?; }
        Ok(())
    }

    fn attn_prep_operands(&self, buffers: &[Buffer], rows: usize, slot_stride: usize, lag_stride: usize,
        replay_stride: usize) -> Result<(Vec<*mut c_void>, [Scalar; 4])> {
        let Op::AttnPrep { replay, .. } = self.op else {
            anyhow::bail!("launch_attn_prep requires Op::AttnPrep");
        };
        self.check_common(buffers, rows)?;
        ensure!(
            lag_stride >= 1024 && slot_stride >= 3 * lag_stride && (!replay || replay_stride >= 1024),
            "Inkling 2 Mini attn_prep strides differ"
        );
        let scalars = [
            Scalar::I32(rows as i32),
            Scalar::I64(slot_stride as i64),
            Scalar::I64(lag_stride as i64),
            Scalar::I64(replay_stride as i64),
        ];
        Ok((buffers.iter().map(|b| b.ptr).collect(), scalars))
    }

    /// # Safety
    /// Buffers match `Op::PostAttnConv` or `Op::PostMlpConvResidual` ABI extents and do not alias.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_post_conv(
        &self,
        buffers: &[Buffer],
        rows: usize,
        arena_rows: usize,
        mlp_cand_idx: usize,
        slot_stride: usize,
        lag_stride: usize,
        replay_stride: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        let (pointers, scalars) = self.post_conv_operands(buffers, rows, arena_rows, mlp_cand_idx, slot_stride,
            lag_stride, replay_stride)?;
        // SAFETY: validated extents/strides/lifetimes on retained stream.
        unsafe { self.program.launch(&pointers, &scalars, stream)?; }
        Ok(())
    }

    /// Zero-waste [`Self::launch_post_conv`] in a bucketed decode graph: `rows` is the bucket,
    /// `*live_rows_ptr` bounds the rows convolved, committed and written to the residual
    /// arena. Requires [`Self::bind_live`]; never falls back.
    ///
    /// # Safety
    /// As [`Self::launch_post_conv`], plus a live aligned device `u32` header kept through every replay.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_post_conv_live(
        &self,
        buffers: &[Buffer],
        rows: usize,
        arena_rows: usize,
        mlp_cand_idx: usize,
        slot_stride: usize,
        lag_stride: usize,
        replay_stride: usize,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        let program = self.live_program(live_rows_ptr)?;
        let (mut pointers, scalars) = self.post_conv_operands(buffers, rows, arena_rows, mlp_cand_idx, slot_stride,
            lag_stride, replay_stride)?;
        pointers.push(live_rows_ptr.cast_mut().cast());
        // SAFETY: as `launch_post_conv`, plus the caller's live header outlives every replay.
        unsafe { program.launch(&pointers, &scalars, stream)?; }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn post_conv_operands(&self, buffers: &[Buffer], rows: usize, arena_rows: usize, mlp_cand_idx: usize,
        slot_stride: usize, lag_stride: usize, replay_stride: usize) -> Result<(Vec<*mut c_void>, [Scalar; 6])> {
        let (starts_block, replay) = match self.op {
            Op::PostAttnConv { starts_block, replay } => (starts_block, replay),
            Op::PostMlpConvResidual { replay } => (false, replay),
            _ => anyhow::bail!("launch_post_conv requires Op::PostAttnConv or Op::PostMlpConvResidual"),
        };
        self.check_common(buffers, rows)?;
        ensure!(
            arena_rows >= rows
                && arena_rows <= i32::MAX as usize
                && mlp_cand_idx < 5
                && (!starts_block || mlp_cand_idx >= 1)
                && lag_stride >= 2304
                && slot_stride >= 3 * lag_stride
                && (!replay || replay_stride >= 2304),
            "Inkling 2 Mini post_conv arena/strides differ"
        );
        let scalars = [
            Scalar::I32(rows as i32),
            Scalar::I32(arena_rows as i32),
            Scalar::I32(mlp_cand_idx as i32),
            Scalar::I64(slot_stride as i64),
            Scalar::I64(lag_stride as i64),
            Scalar::I64(replay_stride as i64),
        ];
        Ok((buffers.iter().map(|b| b.ptr).collect(), scalars))
    }
}
