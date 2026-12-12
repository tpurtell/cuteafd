//! Family arithmetic producers; storage, streams and scheduling stay shared.
use crate::{programs::{Program, Programs, Scalar}, CuteafdDeviceBuffer as Buffer};
use anyhow::{ensure, Result};
use std::ffi::c_void;
use cuteafd_core::GqaRowServingLayout as Kv;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision { Bf16, F32 }
impl Precision {
    fn suffix(self) -> &'static str { match self { Self::Bf16 => "bf16", Self::F32 => "f32" } }
    pub fn bytes(self) -> usize { match self { Self::Bf16 => 2, Self::F32 => 4 } }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Convolution { width: usize, dynamic: bool, precision: Precision },
    Clip { relative: bool, key: bool, global: bool, precision: Precision },
    Residual { queries: usize, addend: bool },
    Router,
    Gate { situ: bool, precision: Precision },
    Norm { value: bool, precision: Precision },
    KvPack { precision: Precision, format: Kv },
}
impl Op {
    pub fn name(self) -> Result<String> {
        self.rank_name(1)
    }
    pub fn rank_name(self, parts: usize) -> Result<String> {
        ensure!(matches!(parts, 1 | 2), "Inkling producer head partition differs");
        let tp = if parts == 2 { "_tp2" } else { "" };
        Ok(format!("inkling2_{}", match self {
            Self::Convolution { width, dynamic, precision } => {
                ensure!(matches!((width, dynamic), (4608, false) | (1024, false) | (1024, true) | (512, false) | (512, true)),
                    "Inkling convolution geometry unsupported");
                format!("conv_{}_h{width}_{}_v2", if dynamic { "dynamic" } else { "static" }, precision.suffix())
            }
            Self::Clip { relative, key, global, precision } => {
                ensure!(!(relative && key) && !(key && global), "Inkling clip site unsupported");
                format!("clip_{}_{}_{}{tp}", if global { "global" } else { "local" },
                    if key { "k" } else if relative { "r" } else { "q" }, precision.suffix())
            }
            Self::Residual { queries, addend } => {
                ensure!(matches!(queries, 1 | 3), "Inkling residual query count unsupported");
                format!("residual_q{queries}_{}", if addend { "add" } else { "keep" })
            }
            Self::Router => "router_e384_k8".into(),
            Self::Gate { situ, precision } => format!("{}_h{}_{}", if situ { "situ" } else { "gate" },
                if situ { 2304 } else { 6144 / parts }, precision.suffix()),
            Self::Norm { value, precision } => if value {
                format!("norm_v_h{}_d128_{}", 8 / parts, precision.suffix())
            } else { format!("norm_h4608_{}", precision.suffix()) },
            Self::KvPack { precision, format } => format!("kv_pack_{}_{}_v2{tp}", format.program_tag(), precision.suffix()),
        }))
    }
    fn pointers(self) -> &'static [&'static str] {
        match self {
            Self::Convolution { .. } => &["x", "weight", "dynamic", "history", "first", "slots", "out"],
            Self::Clip { .. } => &["x", "scale", "positions", "out"],
            Self::Residual { .. } => &["arena", "addend", "query", "out"],
            Self::Router => &["logits", "bias", "ids", "weights"],
            Self::Gate { .. } => &["x", "gate", "gamma", "out"],
            Self::Norm { .. } => &["x", "weight", "out"],
            Self::KvPack { .. } => &["k", "v", "slots", "cache"],
        }
    }
}

pub struct Producer<'a> { program: Program<'a>, live: Option<Program<'a>>, op: Op, rows: usize }
impl<'a> Producer<'a> {
    pub fn load(programs: &'a Programs<'a>, op: Op) -> Result<Self> {
        Self::load_rank(programs, op, 1)
    }
    pub fn load_rank(programs: &'a Programs<'a>, op: Op, parts: usize) -> Result<Self> {
        ensure!(!matches!(op, Op::KvPack { format, .. } if format.bms_layout().is_some()),
            "Inkling BMS writer requires the separate staging/launch-row ABI");
        let program = programs.program(&op.rank_name(parts)?, op.pointers())?;
        let spec = program.spec();
        let kinds: &[u8] = if matches!(op, Op::Residual { .. }) { b"iii" } else if matches!(op, Op::Convolution { .. }) { b"il" } else { b"i" };
        ensure!(spec.capacity_rows > 0 && spec.capacity_rows <= 4096 && spec.scalar_kinds == kinds
            && spec.scratch.is_empty(), "Inkling producer export capacity/scalars/scratch differs");
        let g = &spec.geometry;
        let equal = |name: &str, expected: serde_json::Value| -> Result<()> {
            validate_geometry_value(&g[name], &expected, name)
        };
        match op {
            Op::Convolution { width, dynamic, .. } => {
                equal("cache_abi", 2.into())?;
                equal("width", width.into())?; equal("taps", 4.into())?;
                equal("heads", if dynamic { (width / 128).into() } else { 1.into() })?;
                equal("dynamic", dynamic.into())?; equal("history", "newest_first".into())?;
            }
            Op::Clip { relative, key, global, .. } => {
                equal("heads", (if key { 8 / parts } else { 48 / parts }).into())?;
                equal("dim", if relative { 16.into() } else { 128.into() })?;
                equal("scaled", (!key).into())?;
                let threshold = if relative { 8. } else { 128f64.sqrt()*2. };
                equal("threshold", threshold.into())?;
                equal("log_floor", if global { 128000.into() } else { 0.into() })?;
                equal("log_alpha", if global { 0.1.into() } else { 0.0.into() })?;
                equal("eps", 1e-6.into())?;
            }
            Op::Residual { queries, addend } => {
                equal("hidden", 4608.into())?; equal("queries", queries.into())?;
                equal("max_candidates", 9.into())?; equal("normalize_values", true.into())?;
                equal("addend", addend.into())?; equal("eps", 1e-6.into())?;
            }
            Op::Router => {
                equal("experts", 384.into())?; equal("topk", 8.into())?; equal("route_scale", 8.0.into())?;
            }
            Op::Gate { situ, .. } => {
                equal("width", if situ { 2304.into() } else { (6144 / parts).into() })?;
                equal("situ", situ.into())?; equal("gate_cap", 4.0.into())?; equal("up_cap", 25.0.into())?;
            }
            Op::Norm { value, precision } => {
                equal("width", if value { 128.into() } else { 4608.into() })?;
                equal("heads", if value { (8 / parts).into() } else { 1.into() })?;
                equal("weighted", (!value).into())?; equal("eps", 1e-6.into())?;
                equal("output_dtype", match precision { Precision::Bf16 => "torch.bfloat16", Precision::F32 => "torch.float32" }.into())?;
            }
            Op::KvPack { precision, format } => {
                equal("cache_abi", 2.into())?;
                equal("kv_format", format.label().into())?;
                equal("record_bytes", format.record_bytes(8 / parts, 128).into())?;
                equal("scale_offset", (if format == Kv::Fp8 { 2048 / parts } else { 0 }).into())?;
                equal("heads", (8 / parts).into())?; equal("dim", 128.into())?;
                equal("input_dtype", match precision { Precision::Bf16 => "torch.bfloat16", Precision::F32 => "torch.float32" }.into())?;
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
            .ok_or_else(|| anyhow::anyhow!("bucketed decode requires missing Inkling producer {name}"))?;
        crate::validate_live_twin(self.program.spec(), spec, &[])?;
        let mut pointers = self.op.pointers().to_vec();
        pointers.push(crate::LIVE_ROWS_POINTER);
        self.live = Some(programs.program(&name, &pointers)?);
        Ok(())
    }
    /// # Safety
    /// Buffers in the named ABI order have the declared typed extents on the
    /// stream's device. Writers do not alias readers. Stateful operations have
    /// valid sequence/slot metadata. Owners and stream survive queued work.
    /// Optional unread pointers may alias a valid supplied dummy allocation.
    pub unsafe fn launch(&self, buffers: &[Buffer], rows: usize, residual: Option<(usize, usize)>,
        stream: *mut c_void) -> Result<()> {
        let (pointers, scalars) = self.operands(buffers, rows, residual)?;
        // SAFETY: caller supplies typed extents/metadata/lifetimes. ABI and live
        // counts are checked above; program load completed before this call.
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
        let program = self.live.as_ref().ok_or_else(|| anyhow::anyhow!(
            "bucketed decode requires unbound Inkling producer {}", self.live_name()))?;
        ensure!(!live_rows_ptr.is_null() && (live_rows_ptr as usize).is_multiple_of(4),
            "Inkling producer live_rows_ptr is null or unaligned");
        let (mut pointers, scalars) = self.operands(buffers, rows, residual)?;
        pointers.push(live_rows_ptr.cast_mut().cast());
        // SAFETY: as `launch`, plus the caller's live header outlives every replay.
        unsafe { program.launch(&pointers, &scalars, stream)?; }
        Ok(())
    }
    fn operands(&self, buffers: &[Buffer], rows: usize, residual: Option<(usize, usize)>)
        -> Result<(Vec<*mut c_void>, Vec<Scalar>)> {
        ensure!(rows > 0 && rows <= self.rows && buffers.len() == self.op.pointers().len()
            && buffers.iter().all(|b| !b.ptr.is_null() && b.device_id == buffers[0].device_id && b.flags == 0),
            "Inkling producer live rows/device/pointer count differs");
        let mut scalars = vec![Scalar::I32(rows as i32)];
        match (self.op, residual) {
            (Op::Residual { .. }, Some((arena_rows, candidates))) => {
                ensure!(arena_rows >= rows && arena_rows <= i32::MAX as usize && (1..=9).contains(&candidates),
                    "Inkling residual arena/candidates differ");
                scalars.extend([Scalar::I32(arena_rows as i32), Scalar::I32(candidates as i32)]);
            }
            (Op::Convolution { width, .. }, Some((stride, slots))) => {
                ensure!(stride >= 3*width && stride <= i64::MAX as usize && slots > 0
                    && buffers[3].bytes >= (slots-1).checked_mul(stride).and_then(|n| n.checked_add(3*width))
                        .and_then(|n| n.checked_mul(4)).unwrap_or(usize::MAX),
                    "Inkling convolution history stride/extent differs");
                scalars.push(Scalar::I64(stride as i64));
            }
            (Op::Convolution { width, precision, .. }, None) => {
                ensure!(buffers[3].bytes >= 3*width*precision.bytes(), "Inkling history too short");
                scalars.push(Scalar::I64((3*width) as i64));
            }
            (Op::Residual { .. }, None) | (_, Some(_)) => anyhow::bail!("Inkling producer residual scalar ABI differs"),
            (_, None) => {}
        }
        Ok((buffers.iter().map(|buffer| buffer.ptr).collect(), scalars))
    }
}

fn validate_geometry_value(actual: &serde_json::Value, expected: &serde_json::Value, name: &str) -> Result<()> {
    ensure!(actual == expected, "Inkling producer geometry {name} differs: actual={actual}, expected={expected}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn serialized_clip_constants_roundtrip_exactly_and_reject_wrong_values() {
        let parsed: serde_json::Value = serde_json::from_str("22.627416997969522").unwrap();
        validate_geometry_value(&parsed, &serde_json::json!(128f64.sqrt()*2.), "threshold").unwrap();
        assert!(validate_geometry_value(&serde_json::json!(22.63), &parsed, "threshold").is_err());
        assert!(validate_geometry_value(&serde_json::json!("22.627416997969522"), &parsed, "threshold").is_err());
        assert!(validate_geometry_value(&serde_json::json!(48.0), &serde_json::json!(48), "heads").is_err());
    }
}
