//! Frozen `MagiMoeV1` C-ABI descriptor structs (`#[repr(C)]`) and strict pre-launch validator
//! matching `rfc-1605-magi2-afd-kernels.md` §2 and `exp/magi2/native/cuda/magi2_ops.h` byte-for-byte.

use crate::config::{
    DOWN_QWEIGHT_EXPERT_BYTES, DOWN_QWEIGHT_HEAD_BYTES, DOWN_SCALES_EXPERT_BYTES,
    DOWN_SCALES_HEAD_BYTES, EXPERTS_PER_HEAD, GATE_UP_QWEIGHT_EXPERT_BYTES,
    GATE_UP_QWEIGHT_HEAD_BYTES, GATE_UP_SCALES_EXPERT_BYTES, GATE_UP_SCALES_HEAD_BYTES,
    GLOBAL_GAIN, MOE_HEAD_DIM, MOE_LAYER_END, MOE_LAYER_START, NUM_MOE_HEADS,
    ROUTER_BIAS_HEAD_LAYER_BYTES, ROUTER_WEIGHT_HEAD_LAYER_BYTES, ROUTE_SCALE, TOP_K,
};
use thiserror::Error;

pub const MAGI_MOE_V1_ABI_VERSION: u32 = 1;
pub const MAGI_MOE_V1_DTYPE_BF16: u8 = 1;
pub const MAGI_MOE_WEIGHT_ALIGN: u64 = 256;
pub const MAGI_MOE_VEC_ALIGN: u64 = 16;
pub const MAGI_MOE_MAX_SPANS: usize = 2;
pub const MAGI_MOE_MAX_HEADS: usize = NUM_MOE_HEADS;
pub const MAGI_MOE_DEFAULT_FC2_D2: f32 = 1.0 / 32.0;

pub const MAGI_MOE_STATUS_OK: u32 = 0;
pub const MAGI_MOE_STATUS_NONFINITE_INPUT: u32 = 1;
pub const MAGI_MOE_STATUS_NONFINITE_ROUTE: u32 = 2;
pub const MAGI_MOE_STATUS_NONFINITE_OUTPUT: u32 = 3;
pub const MAGI_MOE_STATUS_INVALID_DESCRIPTOR: u32 = 4;
pub const MAGI_MOE_STATUS_SCRATCH_OVERFLOW: u32 = 5;
pub const MAGI_MOE_STATUS_POISONED_OUTPUT: u32 = 6;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum AbiError {
    #[error("unsupported MagiMoeV1 ABI version {0} (expected {MAGI_MOE_V1_ABI_VERSION})")]
    UnsupportedVersion(u32),
    #[error("unsupported MagiMoeV1 dtype code {0} (expected BF16={MAGI_MOE_V1_DTYPE_BF16})")]
    UnsupportedDtype(u8),
    #[error("non-zero reserved flags/field: {0}")]
    InvalidFlags(&'static str),
    #[error("invalid layer index {0} (expected {MOE_LAYER_START}..={MOE_LAYER_END})")]
    InvalidLayer(u16),
    #[error("invalid active_head_count {0} (expected 1..={MAGI_MOE_MAX_HEADS})")]
    InvalidHeadCount(u8),
    #[error("invalid span_count {0} (expected 1..={MAGI_MOE_MAX_SPANS})")]
    InvalidSpanCount(u8),
    #[error("invalid head ordering or range: {0}")]
    InvalidHeadOrder(String),
    #[error("head_mask mismatch: descriptor has 0x{actual:04x}, expected 0x{expected:04x}")]
    HeadMaskMismatch { actual: u16, expected: u16 },
    #[error("invalid scalar parameter {0}")]
    InvalidScalar(&'static str),
    #[error("pointer {name} (0x{ptr:016x}) is null or misaligned (require {align} B)")]
    BadAlignment {
        name: &'static str,
        ptr: u64,
        align: u64,
    },
    #[error("fixed weight stride mismatch on head {head} field {field}: got {got}, expected {expected}")]
    BadStride {
        head: u16,
        field: &'static str,
        got: u64,
        expected: u64,
    },
    #[error("row count {live_rows} exceeds admitted_row_capacity {admitted_capacity}")]
    RowCapacityExceeded {
        live_rows: u64,
        admitted_capacity: u32,
    },
    #[error("span {0} has zero live_rows")]
    EmptySpan(usize),
    #[error("scratch too small: provided {provided} B, required {required} B")]
    InsufficientScratch { provided: u64, required: u64 },
    #[error("checked u64 address arithmetic overflow in {0}")]
    AddressOverflow(&'static str),
    #[error("illegal memory overlap between {a} [0x{a_start:x}..0x{a_end:x}) and {b} [0x{b_start:x}..0x{b_end:x})")]
    BufferOverlap {
        a: String,
        a_start: u64,
        a_end: u64,
        b: String,
        b_start: u64,
        b_end: u64,
    },
    #[error("non-zero unused trailing slot in {0}")]
    DirtyUnusedSlot(&'static str),
}

/// Contiguous BF16 row span `[live_rows, active_head_count, 512]` from one RTX origin rank.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MagiMoeV1RowSpan {
    pub input_ptr: u64,
    pub output_ptr: u64,
    pub live_rows: u32,
    pub row_start: u32,
    pub origin_rank: u8,
    pub _pad: [u8; 7],
}

/// Per-head immutable NVFP4 plane bases (256 B aligned) and FP32 router bases (16 B aligned).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MagiMoeV1HeadRecord {
    pub w_gate_up_qweight_ptr: u64,
    pub w_gate_up_scales_ptr: u64,
    pub w_down_qweight_ptr: u64,
    pub w_down_scales_ptr: u64,
    pub router_weight_ptr: u64,
    pub router_bias_ptr: u64,
    pub gate_up_qweight_stride: u64,
    pub gate_up_scales_stride: u64,
    pub down_qweight_stride: u64,
    pub down_scales_stride: u64,
    pub global_head_id: u16,
    pub _pad: [u16; 3],
}

/// Device-written fault and telemetry status struct (16 B aligned, preallocated).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MagiMoeV1DeviceStatus {
    pub status_code: u32,
    pub fault_head: u16,
    pub fault_expert: u16,
    pub fault_row: u32,
    pub tiny_zero_blocks: u32,
    pub completed_seq: u64,
    pub _reserved: u64,
}

/// Frozen `MagiMoeV1` host-to-device launch descriptor.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MagiMoeV1Descriptor {
    pub abi_version: u32,
    pub layer_idx: u16,
    pub active_head_count: u8,
    pub span_count: u8,
    pub head_mask: u16,
    pub dtype_code: u8,
    pub flags: u8,
    pub admitted_row_capacity: u32,
    pub route_scale: f32,
    pub fc2_act_scale_d2: f32,
    pub weight_global_gain: f32,
    pub _reserved0: u32,
    pub scratch_ptr: u64,
    pub scratch_bytes: u64,
    pub status_ptr: u64,
    pub spans: [MagiMoeV1RowSpan; MAGI_MOE_MAX_SPANS],
    pub heads: [MagiMoeV1HeadRecord; MAGI_MOE_MAX_HEADS],
}

// Compile-time ABI size/alignment guards (cross-checked against `magi2_ops.h` C static_asserts!)
const _: () = assert!(std::mem::size_of::<MagiMoeV1RowSpan>() == 32);
const _: () = assert!(std::mem::align_of::<MagiMoeV1RowSpan>() == 8);
const _: () = assert!(std::mem::size_of::<MagiMoeV1HeadRecord>() == 88);
const _: () = assert!(std::mem::align_of::<MagiMoeV1HeadRecord>() == 8);
const _: () = assert!(std::mem::size_of::<MagiMoeV1DeviceStatus>() == 32);
const _: () = assert!(std::mem::align_of::<MagiMoeV1DeviceStatus>() == 8);
const _: () = assert!(std::mem::size_of::<MagiMoeV1Descriptor>() == 56 + 64 + 1408); // 1528 B
const _: () = assert!(std::mem::align_of::<MagiMoeV1Descriptor>() == 8);

impl Default for MagiMoeV1Descriptor {
    fn default() -> Self {
        Self {
            abi_version: MAGI_MOE_V1_ABI_VERSION,
            layer_idx: MOE_LAYER_START as u16,
            active_head_count: 0,
            span_count: 0,
            head_mask: 0,
            dtype_code: MAGI_MOE_V1_DTYPE_BF16,
            flags: 0,
            admitted_row_capacity: 0,
            route_scale: ROUTE_SCALE,
            fc2_act_scale_d2: MAGI_MOE_DEFAULT_FC2_D2,
            weight_global_gain: GLOBAL_GAIN as f32,
            _reserved0: 0,
            scratch_ptr: 0,
            scratch_bytes: 0,
            status_ptr: 0,
            spans: [MagiMoeV1RowSpan::default(); MAGI_MOE_MAX_SPANS],
            heads: [MagiMoeV1HeadRecord::default(); MAGI_MOE_MAX_HEADS],
        }
    }
}

impl MagiMoeV1HeadRecord {
    pub fn with_fixed_strides(
        global_head_id: u16,
        w_gate_up_qweight_ptr: u64,
        w_gate_up_scales_ptr: u64,
        w_down_qweight_ptr: u64,
        w_down_scales_ptr: u64,
        router_weight_ptr: u64,
        router_bias_ptr: u64,
    ) -> Self {
        Self {
            w_gate_up_qweight_ptr,
            w_gate_up_scales_ptr,
            w_down_qweight_ptr,
            w_down_scales_ptr,
            router_weight_ptr,
            router_bias_ptr,
            gate_up_qweight_stride: GATE_UP_QWEIGHT_EXPERT_BYTES,
            gate_up_scales_stride: GATE_UP_SCALES_EXPERT_BYTES,
            down_qweight_stride: DOWN_QWEIGHT_EXPERT_BYTES,
            down_scales_stride: DOWN_SCALES_EXPERT_BYTES,
            global_head_id,
            _pad: [0; 3],
        }
    }
}

/// Computes exact minimum device scratch bytes for `(admitted_rows, active_heads)` per Astra RFC §5:
/// - `U = admitted_rows * H`
/// - `P_route = 8 * U`
/// - `D = roundup128(P_route + 63 * 256 * H)` (covers every M64 tail worst-case)
/// - `1440 * D` (packed A4 input + hidden + scales)
/// - `1024 * P_route` (compact BF16 routed outputs)
/// - `4 * U` (input FP32 outer multipliers `d`)
/// - `18 * P_route` (route records: u16 id, f32 weight, u32 src, fwd, inv)
/// - histogram/scan + M64 task table overhead (`256 * H * 8 + (D / 64) * 32`, aligned to 256 B)
pub fn required_scratch_bytes(admitted_rows: u32, active_heads: u8) -> Result<u64, AbiError> {
    if admitted_rows == 0 {
        return Err(AbiError::RowCapacityExceeded {
            live_rows: 1,
            admitted_capacity: 0,
        });
    }
    if active_heads == 0 || active_heads as usize > MAGI_MOE_MAX_HEADS {
        return Err(AbiError::InvalidHeadCount(active_heads));
    }
    let b = admitted_rows as u64;
    let h = active_heads as u64;
    let u = b
        .checked_mul(h)
        .ok_or(AbiError::AddressOverflow("scratch U"))?;
    let p_route = u
        .checked_mul(TOP_K as u64)
        .ok_or(AbiError::AddressOverflow("scratch P_route"))?;
    let tail_pad = 63u64
        .checked_mul(EXPERTS_PER_HEAD as u64)
        .and_then(|v| v.checked_mul(h))
        .ok_or(AbiError::AddressOverflow("scratch tail_pad"))?;
    let d_raw = p_route
        .checked_add(tail_pad)
        .ok_or(AbiError::AddressOverflow("scratch D raw"))?;
    let d = d_raw
        .checked_add(127)
        .ok_or(AbiError::AddressOverflow("scratch D roundup"))?
        & !127u64;

    let packed_a_hidden = 1440u64
        .checked_mul(d)
        .ok_or(AbiError::AddressOverflow("scratch packed_a_hidden"))?;
    let routed_out = 1024u64
        .checked_mul(p_route)
        .ok_or(AbiError::AddressOverflow("scratch routed_out"))?;
    let outer_d = 4u64
        .checked_mul(u)
        .ok_or(AbiError::AddressOverflow("scratch outer_d"))?;
    let route_recs = 18u64
        .checked_mul(p_route)
        .ok_or(AbiError::AddressOverflow("scratch route_recs"))?;
    let hist_scan = (EXPERTS_PER_HEAD as u64)
        .checked_mul(h)
        .and_then(|v| v.checked_mul(16))
        .ok_or(AbiError::AddressOverflow("scratch hist_scan"))?;
    let task_table = (d / 64)
        .checked_mul(32)
        .ok_or(AbiError::AddressOverflow("scratch task_table"))?;

    let sum = packed_a_hidden
        .checked_add(routed_out)
        .and_then(|v| v.checked_add(outer_d))
        .and_then(|v| v.checked_add(route_recs))
        .and_then(|v| v.checked_add(hist_scan))
        .and_then(|v| v.checked_add(task_table))
        .ok_or(AbiError::AddressOverflow("scratch total"))?;
    // Align up to 256 B
    let aligned = sum
        .checked_add(MAGI_MOE_WEIGHT_ALIGN - 1)
        .ok_or(AbiError::AddressOverflow("scratch align"))?
        & !(MAGI_MOE_WEIGHT_ALIGN - 1);
    Ok(aligned)
}

#[derive(Debug, Clone)]
struct Range {
    name: String,
    start: u64,
    end: u64,
    writable: bool,
}

fn check_ptr(name: &'static str, ptr: u64, align: u64) -> Result<(), AbiError> {
    if ptr == 0 || (ptr & (align - 1)) != 0 {
        return Err(AbiError::BadAlignment { name, ptr, align });
    }
    Ok(())
}

fn make_range(
    name: impl Into<String>,
    start: u64,
    len: u64,
    writable: bool,
) -> Result<Range, AbiError> {
    let end = start
        .checked_add(len)
        .ok_or(AbiError::AddressOverflow("range end"))?;
    Ok(Range {
        name: name.into(),
        start,
        end,
        writable,
    })
}

impl MagiMoeV1Descriptor {
    /// Strict pre-launch validator rejecting invalid versions, dtypes, shapes, head coverage,
    /// alignment, fixed strides, address wraparound, illegal buffer overlap, insufficient scratch,
    /// or non-zero unused descriptor slots.
    pub fn validate(&self, expected_head_coverage: Option<u16>) -> Result<(), AbiError> {
        if self.abi_version != MAGI_MOE_V1_ABI_VERSION {
            return Err(AbiError::UnsupportedVersion(self.abi_version));
        }
        if self.dtype_code != MAGI_MOE_V1_DTYPE_BF16 {
            return Err(AbiError::UnsupportedDtype(self.dtype_code));
        }
        if self.flags != 0 {
            return Err(AbiError::InvalidFlags("flags"));
        }
        if self._reserved0 != 0 {
            return Err(AbiError::InvalidFlags("_reserved0"));
        }
        if !(MOE_LAYER_START as u16..=MOE_LAYER_END as u16).contains(&self.layer_idx) {
            return Err(AbiError::InvalidLayer(self.layer_idx));
        }
        if self.active_head_count == 0 || self.active_head_count as usize > MAGI_MOE_MAX_HEADS {
            return Err(AbiError::InvalidHeadCount(self.active_head_count));
        }
        if self.span_count == 0 || self.span_count as usize > MAGI_MOE_MAX_SPANS {
            return Err(AbiError::InvalidSpanCount(self.span_count));
        }
        if !self.route_scale.is_finite() || (self.route_scale - ROUTE_SCALE).abs() > 1e-5 {
            return Err(AbiError::InvalidScalar("route_scale"));
        }
        if !self.weight_global_gain.is_finite()
            || (self.weight_global_gain - GLOBAL_GAIN as f32).abs() > 1e-4
        {
            return Err(AbiError::InvalidScalar("weight_global_gain"));
        }
        if !self.fc2_act_scale_d2.is_finite() || self.fc2_act_scale_d2 <= 0.0 {
            return Err(AbiError::InvalidScalar("fc2_act_scale_d2"));
        }

        // Verify unused trailing span and head slots are strictly zeroed.
        for s in (self.span_count as usize)..MAGI_MOE_MAX_SPANS {
            if self.spans[s] != MagiMoeV1RowSpan::default() {
                return Err(AbiError::DirtyUnusedSlot("spans"));
            }
        }
        for h in (self.active_head_count as usize)..MAGI_MOE_MAX_HEADS {
            if self.heads[h] != MagiMoeV1HeadRecord::default() {
                return Err(AbiError::DirtyUnusedSlot("heads"));
            }
        }

        // Verify ascending head ids and exact head_mask match.
        let mut computed_mask = 0u16;
        let mut prev_head: Option<u16> = None;
        for i in 0..(self.active_head_count as usize) {
            let rec = &self.heads[i];
            if rec._pad != [0; 3] {
                return Err(AbiError::InvalidFlags("head._pad"));
            }
            if rec.global_head_id as usize >= MAGI_MOE_MAX_HEADS {
                return Err(AbiError::InvalidHeadOrder(format!(
                    "head[{i}] id {} >= {MAGI_MOE_MAX_HEADS}",
                    rec.global_head_id
                )));
            }
            if let Some(prev) = prev_head {
                if rec.global_head_id <= prev {
                    return Err(AbiError::InvalidHeadOrder(format!(
                        "heads not strictly ascending at index {i}: {prev} then {}",
                        rec.global_head_id
                    )));
                }
            }
            prev_head = Some(rec.global_head_id);
            computed_mask |= 1u16 << rec.global_head_id;
        }
        if self.head_mask != computed_mask {
            return Err(AbiError::HeadMaskMismatch {
                actual: self.head_mask,
                expected: computed_mask,
            });
        }
        if let Some(exp) = expected_head_coverage {
            if self.head_mask != exp {
                return Err(AbiError::HeadMaskMismatch {
                    actual: self.head_mask,
                    expected: exp,
                });
            }
        }

        // Verify scratch & status buffers.
        check_ptr("scratch_ptr", self.scratch_ptr, MAGI_MOE_WEIGHT_ALIGN)?;
        check_ptr("status_ptr", self.status_ptr, MAGI_MOE_VEC_ALIGN)?;
        let min_scratch =
            required_scratch_bytes(self.admitted_row_capacity, self.active_head_count)?;
        if self.scratch_bytes < min_scratch {
            return Err(AbiError::InsufficientScratch {
                provided: self.scratch_bytes,
                required: min_scratch,
            });
        }

        let mut ranges: Vec<Range> = Vec::with_capacity(
            2 + (self.span_count as usize) * 2 + (self.active_head_count as usize) * 6,
        );
        ranges.push(make_range(
            "scratch",
            self.scratch_ptr,
            self.scratch_bytes,
            true,
        )?);
        ranges.push(make_range(
            "status",
            self.status_ptr,
            std::mem::size_of::<MagiMoeV1DeviceStatus>() as u64,
            true,
        )?);

        // Verify row spans and total live rows <= admitted_row_capacity.
        let mut total_live_rows = 0u64;
        let row_bytes_per_live = (self.active_head_count as u64)
            .checked_mul(MOE_HEAD_DIM as u64)
            .and_then(|v| v.checked_mul(2)) // BF16 = 2 bytes
            .ok_or(AbiError::AddressOverflow("row_bytes_per_live"))?;

        for s in 0..(self.span_count as usize) {
            let span = &self.spans[s];
            if span._pad != [0; 7] {
                return Err(AbiError::InvalidFlags("span._pad"));
            }
            if span.live_rows == 0 {
                return Err(AbiError::EmptySpan(s));
            }
            total_live_rows = total_live_rows
                .checked_add(span.live_rows as u64)
                .ok_or(AbiError::AddressOverflow("total_live_rows"))?;
            check_ptr("span.input_ptr", span.input_ptr, MAGI_MOE_VEC_ALIGN)?;
            check_ptr("span.output_ptr", span.output_ptr, MAGI_MOE_VEC_ALIGN)?;
            let span_bytes = (span.live_rows as u64)
                .checked_mul(row_bytes_per_live)
                .ok_or(AbiError::AddressOverflow("span_bytes"))?;
            ranges.push(make_range(
                format!("span[{s}].input"),
                span.input_ptr,
                span_bytes,
                false,
            )?);
            ranges.push(make_range(
                format!("span[{s}].output"),
                span.output_ptr,
                span_bytes,
                true,
            )?);
        }
        if total_live_rows > self.admitted_row_capacity as u64 {
            return Err(AbiError::RowCapacityExceeded {
                live_rows: total_live_rows,
                admitted_capacity: self.admitted_row_capacity,
            });
        }

        // Verify every owned head record pointers, alignment, and fixed §1 strides.
        for i in 0..(self.active_head_count as usize) {
            let rec = &self.heads[i];
            let h = rec.global_head_id;
            check_ptr(
                "w_gate_up_qweight_ptr",
                rec.w_gate_up_qweight_ptr,
                MAGI_MOE_WEIGHT_ALIGN,
            )?;
            check_ptr(
                "w_gate_up_scales_ptr",
                rec.w_gate_up_scales_ptr,
                MAGI_MOE_WEIGHT_ALIGN,
            )?;
            check_ptr(
                "w_down_qweight_ptr",
                rec.w_down_qweight_ptr,
                MAGI_MOE_WEIGHT_ALIGN,
            )?;
            check_ptr(
                "w_down_scales_ptr",
                rec.w_down_scales_ptr,
                MAGI_MOE_WEIGHT_ALIGN,
            )?;
            check_ptr("router_weight_ptr", rec.router_weight_ptr, MAGI_MOE_VEC_ALIGN)?;
            check_ptr("router_bias_ptr", rec.router_bias_ptr, MAGI_MOE_VEC_ALIGN)?;

            if rec.gate_up_qweight_stride != GATE_UP_QWEIGHT_EXPERT_BYTES {
                return Err(AbiError::BadStride {
                    head: h,
                    field: "gate_up_qweight_stride",
                    got: rec.gate_up_qweight_stride,
                    expected: GATE_UP_QWEIGHT_EXPERT_BYTES,
                });
            }
            if rec.gate_up_scales_stride != GATE_UP_SCALES_EXPERT_BYTES {
                return Err(AbiError::BadStride {
                    head: h,
                    field: "gate_up_scales_stride",
                    got: rec.gate_up_scales_stride,
                    expected: GATE_UP_SCALES_EXPERT_BYTES,
                });
            }
            if rec.down_qweight_stride != DOWN_QWEIGHT_EXPERT_BYTES {
                return Err(AbiError::BadStride {
                    head: h,
                    field: "down_qweight_stride",
                    got: rec.down_qweight_stride,
                    expected: DOWN_QWEIGHT_EXPERT_BYTES,
                });
            }
            if rec.down_scales_stride != DOWN_SCALES_EXPERT_BYTES {
                return Err(AbiError::BadStride {
                    head: h,
                    field: "down_scales_stride",
                    got: rec.down_scales_stride,
                    expected: DOWN_SCALES_EXPERT_BYTES,
                });
            }

            ranges.push(make_range(
                format!("head[{h}].w_gate_up_qweight"),
                rec.w_gate_up_qweight_ptr,
                GATE_UP_QWEIGHT_HEAD_BYTES,
                false,
            )?);
            ranges.push(make_range(
                format!("head[{h}].w_gate_up_scales"),
                rec.w_gate_up_scales_ptr,
                GATE_UP_SCALES_HEAD_BYTES,
                false,
            )?);
            ranges.push(make_range(
                format!("head[{h}].w_down_qweight"),
                rec.w_down_qweight_ptr,
                DOWN_QWEIGHT_HEAD_BYTES,
                false,
            )?);
            ranges.push(make_range(
                format!("head[{h}].w_down_scales"),
                rec.w_down_scales_ptr,
                DOWN_SCALES_HEAD_BYTES,
                false,
            )?);
            ranges.push(make_range(
                format!("head[{h}].router_weight"),
                rec.router_weight_ptr,
                ROUTER_WEIGHT_HEAD_LAYER_BYTES,
                false,
            )?);
            ranges.push(make_range(
                format!("head[{h}].router_bias"),
                rec.router_bias_ptr,
                ROUTER_BIAS_HEAD_LAYER_BYTES,
                false,
            )?);
        }

        // Pairwise overlap check: forbid ANY overlap involving a writable buffer, and forbid
        // weight/router plane overlap with other weight/router planes (distinct heads must be disjoint).
        for i in 0..ranges.len() {
            for j in (i + 1)..ranges.len() {
                let a = &ranges[i];
                let b = &ranges[j];
                if a.start < b.end && b.start < a.end {
                    // Any overlap at all (writable or distinct planes/spans) is rejected fail-closed!
                    let _ = (a.writable, b.writable);
                    return Err(AbiError::BufferOverlap {
                        a: a.name.clone(),
                        a_start: a.start,
                        a_end: a.end,
                        b: b.name.clone(),
                        b_start: b.start,
                        b_end: b.end,
                    });
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_two_head_descriptor() -> MagiMoeV1Descriptor {
        let mut desc = MagiMoeV1Descriptor::default();
        desc.layer_idx = 2;
        desc.active_head_count = 2;
        desc.span_count = 2;
        desc.head_mask = 0b0000_0000_0000_0011; // heads 0, 1
        desc.admitted_row_capacity = 8192;

        let mut addr = 0x1_0000_0000u64;
        let alloc = |cursor: &mut u64, bytes: u64, align: u64| -> u64 {
            let aligned = (*cursor + align - 1) & !(align - 1);
            *cursor = aligned + bytes;
            aligned
        };

        let scratch_req = required_scratch_bytes(8192, 2).unwrap();
        desc.scratch_ptr = alloc(&mut addr, scratch_req, MAGI_MOE_WEIGHT_ALIGN);
        desc.scratch_bytes = scratch_req;
        desc.status_ptr = alloc(&mut addr, 32, MAGI_MOE_VEC_ALIGN);

        let span_bytes = 4096u64 * 2 * 512 * 2;
        for s in 0..2 {
            desc.spans[s] = MagiMoeV1RowSpan {
                input_ptr: alloc(&mut addr, span_bytes, MAGI_MOE_VEC_ALIGN),
                output_ptr: alloc(&mut addr, span_bytes, MAGI_MOE_VEC_ALIGN),
                live_rows: 4096,
                row_start: (s as u32) * 4096,
                origin_rank: s as u8,
                _pad: [0; 7],
            };
        }

        for h in 0..2u16 {
            desc.heads[h as usize] = MagiMoeV1HeadRecord::with_fixed_strides(
                h,
                alloc(&mut addr, GATE_UP_QWEIGHT_HEAD_BYTES, MAGI_MOE_WEIGHT_ALIGN),
                alloc(&mut addr, GATE_UP_SCALES_HEAD_BYTES, MAGI_MOE_WEIGHT_ALIGN),
                alloc(&mut addr, DOWN_QWEIGHT_HEAD_BYTES, MAGI_MOE_WEIGHT_ALIGN),
                alloc(&mut addr, DOWN_SCALES_HEAD_BYTES, MAGI_MOE_WEIGHT_ALIGN),
                alloc(&mut addr, ROUTER_WEIGHT_HEAD_LAYER_BYTES, MAGI_MOE_VEC_ALIGN),
                alloc(&mut addr, ROUTER_BIAS_HEAD_LAYER_BYTES, MAGI_MOE_VEC_ALIGN),
            );
        }
        desc
    }

    #[test]
    fn valid_descriptor_passes_and_scratch_matches_rfc_formula() {
        let desc = valid_two_head_descriptor();
        desc.validate(Some(0b11)).expect("valid descriptor must pass");
        // Check Astra RFC §5 high-water anchor: B=8192, H=4 -> ~709.22 MiB + tables
        let s4 = required_scratch_bytes(8192, 4).unwrap();
        let mib = (s4 as f64) / (1024.0 * 1024.0);
        assert!(mib > 709.0 && mib < 712.0, "got {mib:.2} MiB");
    }

    #[test]
    fn descriptor_rejects_overlap_misalignment_bad_order_and_capacity() {
        // Overlap input & output
        let mut d = valid_two_head_descriptor();
        d.spans[0].output_ptr = d.spans[0].input_ptr;
        assert!(matches!(d.validate(None), Err(AbiError::BufferOverlap { .. })));

        // Misaligned weight pointer (not 256 B aligned)
        let mut d = valid_two_head_descriptor();
        d.heads[0].w_gate_up_qweight_ptr += 16;
        assert!(matches!(d.validate(None), Err(AbiError::BadAlignment { .. })));

        // Non-ascending head ids
        let mut d = valid_two_head_descriptor();
        d.heads[0].global_head_id = 5;
        d.heads[1].global_head_id = 3;
        d.head_mask = (1 << 5) | (1 << 3);
        assert!(matches!(d.validate(None), Err(AbiError::InvalidHeadOrder(_))));

        // Exceeds admitted row capacity
        let mut d = valid_two_head_descriptor();
        d.spans[1].live_rows = 4097;
        assert!(matches!(
            d.validate(None),
            Err(AbiError::RowCapacityExceeded { .. })
        ));

        // Insufficient scratch
        let mut d = valid_two_head_descriptor();
        d.scratch_bytes -= 256;
        assert!(matches!(
            d.validate(None),
            Err(AbiError::InsufficientScratch { .. })
        ));

        // Wrong head coverage
        let d = valid_two_head_descriptor();
        assert!(matches!(
            d.validate(Some(0b1100)),
            Err(AbiError::HeadMaskMismatch { .. })
        ));
    }
}
