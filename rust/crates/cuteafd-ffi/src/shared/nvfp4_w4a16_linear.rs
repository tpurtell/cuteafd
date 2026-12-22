//! Shared dynamic-shape ModelOpt `W4A16_NVFP4` dense linear AOT bindings
//! (`nvfp4_w4a16_linear_bf16` and its zero-waste `nvfp4_w4a16_linear_bf16_live` twin).
//!
//! One compiled binary covers every `(rows, k, n, out_stride)` with `k % 128 == 0`,
//! `1 <= n <= 524_280`, and `out_stride >= n`, directly consuming raw safetensors
//! `weight` (`U8 [n, k/2]`), `weight_scale` (`F8_E4M3 [n, k/16]`), and `weight_scale_2`
//! (`F32 [1]`) with zero scratch memory and strict single-kernel row-count bitwise
//! invariance (`exact_row_cap == i32::MAX`).

use crate::{
    programs::{Program, ProgramSpec, Programs, Scalar},
    CuteafdDeviceBuffer,
};
use anyhow::ensure;
use std::ffi::c_void;
use thiserror::Error;

pub const BASE_NAME: &str = "nvfp4_w4a16_linear_bf16";
pub const LIVE_NAME: &str = "nvfp4_w4a16_linear_bf16_live";
pub const ABI_VERSION: u64 = 1;
pub const GROUP_SIZE: usize = 16;
pub const K_ALIGNMENT: usize = 128;
pub const MAX_N: usize = 524_280;

pub const POINTER_NAMES: [&str; 5] = ["x", "weight", "weight_scale", "weight_scale_2", "out"];
pub const LIVE_POINTER_NAMES: [&str; 6] = [
    "x",
    "weight",
    "weight_scale",
    "weight_scale_2",
    "out",
    crate::LIVE_ROWS_POINTER,
];

const POINTER_META: [(&str, &str, &str, &str); 5] = [
    ("x", "bfloat16", "[rows,k]", "in"),
    ("weight", "uint8", "[n,k/2]", "in"),
    ("weight_scale", "uint8", "[n,k/16]", "in"),
    ("weight_scale_2", "float32", "[1]", "in"),
    ("out", "bfloat16", "[rows,out_stride]", "out"),
];

const SCALAR_META: [(&str, &str); 4] = [
    ("rows", "int32"),
    ("k", "int32"),
    ("n", "int32"),
    ("out_stride", "int32"),
];

#[derive(Debug, Error)]
pub enum Nvfp4W4a16LinearError {
    #[error("NVFP4 W4A16 linear program {name} is missing or invalid: {reason}")]
    Contract { name: String, reason: String },
    #[error("NVFP4 W4A16 linear requires {requested} rows, exported capacity_rows={capacity}")]
    Capacity { requested: usize, capacity: usize },
    #[error("NVFP4 W4A16 linear invalid buffers, alignment, or shape arguments")]
    Arguments,
    #[error("NVFP4 W4A16 linear launch: {0}")]
    Launch(#[from] anyhow::Error),
}

type Result<T> = std::result::Result<T, Nvfp4W4a16LinearError>;

/// Preloaded dynamic-shape ModelOpt `W4A16_NVFP4` dense linear program and its
/// optional/bound zero-waste `*_live` twin for bucketed CUDA graphs.
pub struct Nvfp4W4a16Linear<'a> {
    program: Program<'a>,
    live: Option<Program<'a>>,
}

impl<'a> Nvfp4W4a16Linear<'a> {
    /// Validate and load `nvfp4_w4a16_linear_bf16`, plus `nvfp4_w4a16_linear_bf16_live`
    /// when exported by `programs` (failing closed if the live twin violates its ABI).
    pub fn load(programs: &'a Programs<'a>, max_rows: usize) -> Result<Self> {
        let mut loaded = Self::load_base_only(programs, max_rows)?;
        let live_name = crate::live_program_name(BASE_NAME);
        if let Some(live_spec) = programs
            .spec_optional(&live_name)
            .map_err(|e| contract(live_name.clone(), e.to_string()))?
        {
            crate::validate_live_twin(loaded.program.spec(), live_spec, &[])
                .map_err(|e| contract(live_name.clone(), e.to_string()))?;
            let twin = programs
                .program(&live_name, &LIVE_POINTER_NAMES)
                .map_err(|e| contract(live_name, e.to_string()))?;
            loaded.live = Some(twin);
        }
        Ok(loaded)
    }

    /// Validate and load only exact-row `nvfp4_w4a16_linear_bf16` without probing
    /// or loading its `*_live` twin.
    pub fn load_base_only(programs: &'a Programs<'a>, max_rows: usize) -> Result<Self> {
        let spec = programs
            .spec(BASE_NAME)
            .map_err(|e| contract(BASE_NAME.to_owned(), e.to_string()))?;
        validate_spec(spec, max_rows)?;
        let program = programs
            .program(BASE_NAME, &POINTER_NAMES)
            .map_err(|e| contract(BASE_NAME.to_owned(), e.to_string()))?;
        Ok(Self { program, live: None })
    }

    /// Validate and load `nvfp4_w4a16_linear_bf16_live` on demand (fail-closed if absent
    /// or mismatched).
    pub fn bind_live(&mut self, programs: &'a Programs<'a>) -> Result<()> {
        if self.live.is_some() {
            return Ok(());
        }
        let live_name = crate::live_program_name(BASE_NAME);
        let live_spec = programs
            .spec_optional(&live_name)
            .map_err(|e| contract(live_name.clone(), e.to_string()))?
            .ok_or_else(|| contract(live_name.clone(), "bucketed draft graph requires _live twin".into()))?;
        crate::validate_live_twin(self.program.spec(), live_spec, &[])
            .map_err(|e| contract(live_name.clone(), e.to_string()))?;
        let twin = programs
            .program(&live_name, &LIVE_POINTER_NAMES)
            .map_err(|e| contract(live_name, e.to_string()))?;
        self.live = Some(twin);
        Ok(())
    }

    pub fn has_live(&self) -> bool {
        self.live.is_some()
    }

    pub fn missing_live(&self) -> Vec<String> {
        if self.live.is_some() {
            Vec::new()
        } else {
            vec![crate::live_program_name(&self.program.spec().name)]
        }
    }

    pub fn program_name(&self) -> &str {
        &self.program.spec().name
    }

    pub fn live_program_name(&self) -> String {
        crate::live_program_name(&self.program.spec().name)
    }

    pub fn capacity_rows(&self) -> usize {
        self.program.spec().capacity_rows as usize
    }

    /// Launch exact-row `nvfp4_w4a16_linear_bf16` on raw device pointers.
    ///
    /// # Safety
    /// Device buffers hold BF16 `x [rows, k]` (16B aligned), packed U8 `weight [n, k/2]`
    /// (16B aligned), E4M3FN `weight_scale [n, k/16]` (8B aligned), FP32 `weight_scale_2 [1]`
    /// (4B aligned), and BF16 `out [rows, out_stride]` (natural 2B aligned), non-overlapping
    /// with `x`, on `stream`'s device, surviving all queued work on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        x: *const c_void,
        weight: *const c_void,
        weight_scale: *const c_void,
        weight_scale_2: *const c_void,
        out: *mut c_void,
        rows: usize,
        k: usize,
        n: usize,
        out_stride: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        validate_launch_args(
            self.program.spec(),
            x,
            weight,
            weight_scale,
            weight_scale_2,
            out,
            rows,
            k,
            n,
            out_stride,
        )?;
        // SAFETY: caller upholds device/lifetime contract; pointers, alignments, and scalars are validated above.
        unsafe {
            self.program.launch(
                &[
                    x.cast_mut(),
                    weight.cast_mut(),
                    weight_scale.cast_mut(),
                    weight_scale_2.cast_mut(),
                    out,
                ],
                &[
                    Scalar::I32(rows as i32),
                    Scalar::I32(k as i32),
                    Scalar::I32(n as i32),
                    Scalar::I32(out_stride as i32),
                ],
                stream,
            )?;
        }
        Ok(())
    }

    /// Extent-checked variant of [`Self::launch`].
    ///
    /// # Safety
    /// Buffers belong to `stream`'s device and survive all queued work on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_checked(
        &self,
        x: CuteafdDeviceBuffer,
        weight: CuteafdDeviceBuffer,
        weight_scale: CuteafdDeviceBuffer,
        weight_scale_2: CuteafdDeviceBuffer,
        out: CuteafdDeviceBuffer,
        rows: usize,
        k: usize,
        n: usize,
        out_stride: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        validate_buffer_extents(x, weight, weight_scale, weight_scale_2, out, rows, k, n, out_stride)?;
        // SAFETY: extents and device ids checked above; caller retains owners through stream completion.
        unsafe {
            self.launch(
                x.ptr,
                weight.ptr,
                weight_scale.ptr,
                weight_scale_2.ptr,
                out.ptr,
                rows,
                k,
                n,
                out_stride,
                stream,
            )
        }
    }

    /// Zero-waste variant for bucketed CUDA graphs: `rows` is the bucket capacity and
    /// `*live_rows_ptr` bounds computed/stored rows on device. A null `live_rows_ptr`
    /// dispatches [`Self::launch`]; a non-null pointer requires `nvfp4_w4a16_linear_bf16_live`
    /// and never silently falls back to the exact-row program.
    ///
    /// # Safety
    /// As [`Self::launch`], plus a non-null `live_rows_ptr` points to a live 4-byte-aligned
    /// device `u32 <= rows` on `stream`'s device surviving all queued/graphed replays.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_live(
        &self,
        x: *const c_void,
        weight: *const c_void,
        weight_scale: *const c_void,
        weight_scale_2: *const c_void,
        out: *mut c_void,
        rows: usize,
        k: usize,
        n: usize,
        out_stride: usize,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if live_rows_ptr.is_null() {
            // SAFETY: forwarded caller contract.
            return unsafe {
                self.launch(x, weight, weight_scale, weight_scale_2, out, rows, k, n, out_stride, stream)
            };
        }
        if live_rows_ptr as usize % 4 != 0 {
            return Err(Nvfp4W4a16LinearError::Arguments);
        }
        let program = self.live.as_ref().ok_or_else(|| {
            contract(
                self.live_program_name(),
                "bucketed draft graph requires its _live twin".into(),
            )
        })?;
        validate_launch_args(
            program.spec(),
            x,
            weight,
            weight_scale,
            weight_scale_2,
            out,
            rows,
            k,
            n,
            out_stride,
        )?;
        // SAFETY: as `launch`, plus caller keeps `live_rows_ptr` resident across replays.
        unsafe {
            program.launch(
                &[
                    x.cast_mut(),
                    weight.cast_mut(),
                    weight_scale.cast_mut(),
                    weight_scale_2.cast_mut(),
                    out,
                    live_rows_ptr.cast_mut().cast(),
                ],
                &[
                    Scalar::I32(rows as i32),
                    Scalar::I32(k as i32),
                    Scalar::I32(n as i32),
                    Scalar::I32(out_stride as i32),
                ],
                stream,
            )?;
        }
        Ok(())
    }

    /// Extent-checked variant of [`Self::launch_live`].
    ///
    /// # Safety
    /// As [`Self::launch_live`] and [`Self::launch_checked`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_live_checked(
        &self,
        x: CuteafdDeviceBuffer,
        weight: CuteafdDeviceBuffer,
        weight_scale: CuteafdDeviceBuffer,
        weight_scale_2: CuteafdDeviceBuffer,
        out: CuteafdDeviceBuffer,
        rows: usize,
        k: usize,
        n: usize,
        out_stride: usize,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        validate_buffer_extents(x, weight, weight_scale, weight_scale_2, out, rows, k, n, out_stride)?;
        // SAFETY: extents checked above; caller retains owners and `live_rows_ptr`.
        unsafe {
            self.launch_live(
                x.ptr,
                weight.ptr,
                weight_scale.ptr,
                weight_scale_2.ptr,
                out.ptr,
                rows,
                k,
                n,
                out_stride,
                live_rows_ptr,
                stream,
            )
        }
    }
}

fn contract(name: String, reason: String) -> Nvfp4W4a16LinearError {
    Nvfp4W4a16LinearError::Contract { name, reason }
}

fn require_rows(spec: &ProgramSpec, rows: usize) -> Result<()> {
    let capacity = spec.capacity_rows as usize;
    if rows == 0 || rows > capacity || rows > i32::MAX as usize {
        return Err(Nvfp4W4a16LinearError::Capacity { requested: rows, capacity });
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_launch_args(
    spec: &ProgramSpec,
    x: *const c_void,
    weight: *const c_void,
    weight_scale: *const c_void,
    weight_scale_2: *const c_void,
    out: *mut c_void,
    rows: usize,
    k: usize,
    n: usize,
    out_stride: usize,
) -> Result<()> {
    require_rows(spec, rows)?;
    if k == 0
        || k % K_ALIGNMENT != 0
        || k > i32::MAX as usize
        || n == 0
        || n > MAX_N
        || out_stride < n
        || out_stride > i32::MAX as usize
        || x.is_null()
        || x as usize % 16 != 0
        || weight.is_null()
        || weight as usize % 16 != 0
        || weight_scale.is_null()
        || weight_scale as usize % 8 != 0
        || weight_scale_2.is_null()
        || weight_scale_2 as usize % 4 != 0
        || out.is_null()
        // Natural BF16 alignment (2B) permits direct column-slice writes via `out_stride`.
        || out as usize % 2 != 0
    {
        return Err(Nvfp4W4a16LinearError::Arguments);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_buffer_extents(
    x: CuteafdDeviceBuffer,
    weight: CuteafdDeviceBuffer,
    weight_scale: CuteafdDeviceBuffer,
    weight_scale_2: CuteafdDeviceBuffer,
    out: CuteafdDeviceBuffer,
    rows: usize,
    k: usize,
    n: usize,
    out_stride: usize,
) -> Result<()> {
    if rows == 0 || k == 0 || k % K_ALIGNMENT != 0 || n == 0 || n > MAX_N || out_stride < n {
        return Err(Nvfp4W4a16LinearError::Arguments);
    }
    let dev = x.device_id;
    if dev < 0
        || [weight, weight_scale, weight_scale_2, out].iter().any(|b| b.device_id != dev)
    {
        return Err(Nvfp4W4a16LinearError::Arguments);
    }
    let x_bytes = rows
        .checked_mul(k)
        .and_then(|v| v.checked_mul(2))
        .ok_or(Nvfp4W4a16LinearError::Arguments)?;
    let w_bytes = n
        .checked_mul(k / 2)
        .ok_or(Nvfp4W4a16LinearError::Arguments)?;
    let s_bytes = n
        .checked_mul(k / GROUP_SIZE)
        .ok_or(Nvfp4W4a16LinearError::Arguments)?;
    let out_elems = (rows - 1)
        .checked_mul(out_stride)
        .and_then(|v| v.checked_add(n))
        .ok_or(Nvfp4W4a16LinearError::Arguments)?;
    let out_bytes = out_elems
        .checked_mul(2)
        .ok_or(Nvfp4W4a16LinearError::Arguments)?;
    if x.bytes < x_bytes
        || weight.bytes < w_bytes
        || weight_scale.bytes < s_bytes
        || weight_scale_2.bytes < 4
        || out.bytes < out_bytes
    {
        return Err(Nvfp4W4a16LinearError::Arguments);
    }
    Ok(())
}

/// Validate a cached [`ProgramSpec`] against the canonical `nvfp4_w4a16_linear_bf16` ABI.
pub fn validate_spec(spec: &ProgramSpec, max_rows: usize) -> Result<()> {
    validate_base_spec(spec).map_err(|reason| contract(spec.name.clone(), reason))?;
    require_rows(spec, max_rows)
}

fn validate_base_spec(spec: &ProgramSpec) -> std::result::Result<(), String> {
    let g = &spec.geometry;
    let tile_ok = g["tile_shape"]
        .as_array()
        .is_some_and(|arr| arr.len() == 2 && arr[0].as_u64() == Some(16) && arr[1].as_u64() == Some(8));
    if spec.name != BASE_NAME
        || spec.capacity_rows == 0
        || spec.capacity_rows > i32::MAX as u32
        || spec.scalar_kinds != b"iiii"
        || !spec.scratch.is_empty()
        || !spec.pointers.iter().map(String::as_str).eq(POINTER_NAMES)
        || g["abi_version"].as_u64() != Some(ABI_VERSION)
        || g["encoding"].as_str() != Some("nvfp4_w4a16")
        || g["group_size"].as_u64() != Some(GROUP_SIZE as u64)
        || g["k_alignment"].as_u64() != Some(K_ALIGNMENT as u64)
        || g["weight_layout"].as_str() != Some("row_major_e2m1_lo_hi")
        || g["scale_layout"].as_str() != Some("row_major_e4m3fn")
        || g["global_scale_kind"].as_str() != Some("multiplier")
        || g["output_dtype"].as_str() != Some("bf16")
        || g["warps"].as_u64() != Some(4)
        || !tile_ok
        || g["grid_order"].as_str() != Some("m_major_n_minor")
        || g["max_n"].as_u64() != Some(MAX_N as u64)
        || g["reduction"].as_str() != Some("strided_k128_w4_ordered_fold")
        || g["exact_row_cap"].as_u64() != Some(i32::MAX as u64)
        || !g.get("live_rows").is_none_or(|v| v == false)
    {
        return Err(
            "expected canonical nvfp4_w4a16_linear_bf16 ABI (5 pointers, 4 int32 scalars, zero scratch, exact_row_cap=i32::MAX)".into(),
        );
    }
    Ok(())
}

/// Validate one raw manifest entry (exact or `_live` twin) using the exact same
/// normalized-entry contract across `Programs::attach` and CPU-only placement.
pub(crate) fn validate_manifest_entry(spec: &ProgramSpec, entry: &serde_json::Value) -> anyhow::Result<()> {
    let exact = crate::programs::live_twin_exact_form(spec, entry)?;
    if exact.is_some() {
        ensure!(
            entry["pointers"].as_array().and_then(|p| p.last()).is_some_and(|p| {
                p["name"] == crate::LIVE_ROWS_POINTER
                    && p["dtype"] == "int32"
                    && p["shape"] == "[1]"
                    && p["role"] == "in"
            }),
            "{}: invalid nvfp4_w4a16_linear live_rows_ptr",
            spec.name
        );
    }
    let (spec, base) = exact.as_ref().map_or((spec, entry), |(s, e)| (s, e));
    validate_entry(spec, base)
}

/// Validate one normalized exact-row manifest entry (after `live_twin_exact_form`
/// strips any `_live` twin back to its exact form).
pub(crate) fn validate_entry(spec: &ProgramSpec, entry: &serde_json::Value) -> anyhow::Result<()> {
    validate_base_spec(spec).map_err(|reason| anyhow::anyhow!("{}: {reason}", spec.name))?;
    let pointers = entry["pointers"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("{}: missing pointers array", spec.name))?;
    ensure!(
        pointers.len() == POINTER_META.len()
            && pointers.iter().zip(POINTER_META).all(|(p, (name, dtype, shape, role))| {
                p["name"] == name && p["dtype"] == dtype && p["shape"] == shape && p["role"] == role
            }),
        "{}: pointer metadata differs from nvfp4_w4a16_linear_bf16 ABI",
        spec.name
    );
    let scalars = entry["scalars"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("{}: missing scalars array", spec.name))?;
    ensure!(
        scalars.len() == SCALAR_META.len()
            && scalars
                .iter()
                .zip(SCALAR_META)
                .all(|(s, (name, kind))| s["name"] == name && s["type"] == kind),
        "{}: scalar metadata differs from (rows, k, n, out_stride) int32 ABI",
        spec.name
    );
    let scratch = entry["scratch_bytes_at_capacity"]
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("{}: missing scratch_bytes_at_capacity", spec.name))?;
    ensure!(scratch.is_empty(), "{}: nvfp4_w4a16_linear must have zero scratch", spec.name);
    Ok(())
}

fn parse_manifest_entry(manifest: &serde_json::Value, target_name: &str) -> Result<(ProgramSpec, serde_json::Value)> {
    let invalid = |reason: &str| contract(target_name.to_owned(), reason.into());
    let entries = manifest["programs"].as_array().ok_or_else(|| invalid("program inventory"))?;
    let mut matches = entries.iter().filter(|p| p["name"].as_str() == Some(target_name));
    let entry = matches.next().ok_or_else(|| invalid("missing nvfp4_w4a16_linear program"))?;
    if matches.next().is_some() {
        return Err(invalid("duplicate nvfp4_w4a16_linear program"));
    }
    let pointers = entry["pointers"]
        .as_array()
        .ok_or_else(|| invalid("program pointers"))?
        .iter()
        .map(|p| {
            p["name"]
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| invalid("pointer name"))
        })
        .collect::<Result<Vec<_>>>()?;
    let scalars = entry["scalars"].as_array().ok_or_else(|| invalid("program scalars"))?;
    let mut scalar_kinds = Vec::with_capacity(scalars.len());
    for s in scalars {
        let kind = match s["type"].as_str() {
            Some("int32") => b'i',
            Some("int64") => b'l',
            Some("float32") => b'f',
            _ => return Err(invalid("unsupported scalar type")),
        };
        scalar_kinds.push(kind);
    }
    let scratch_obj = entry["scratch_bytes_at_capacity"]
        .as_object()
        .ok_or_else(|| invalid("program scratch"))?;
    let mut scratch = std::collections::HashMap::with_capacity(scratch_obj.len());
    for (k, v) in scratch_obj {
        let bytes = v.as_u64().ok_or_else(|| invalid("scratch bytes"))?;
        scratch.insert(k.clone(), bytes);
    }
    let capacity_rows = entry["capacity_rows"]
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| invalid("program capacity"))?;
    let spec = ProgramSpec {
        name: target_name.to_owned(),
        pointers,
        scalar_kinds,
        scratch,
        capacity_rows,
        geometry: entry["geometry"].clone(),
    };
    Ok((spec, entry.clone()))
}

/// Fail closed on the `nvfp4_w4a16_linear_bf16` ABI during CPU-only placement.
pub fn validate_package_geometry(manifest: &serde_json::Value, max_rows: usize) -> Result<String> {
    let (spec, entry) = parse_manifest_entry(manifest, BASE_NAME)?;
    validate_manifest_entry(&spec, &entry).map_err(|e| contract(BASE_NAME.to_owned(), e.to_string()))?;
    require_rows(&spec, max_rows)?;
    Ok(BASE_NAME.to_owned())
}

/// Fail closed on the `nvfp4_w4a16_linear_bf16_live` twin during CPU-only placement.
pub fn validate_package_live_twin(manifest: &serde_json::Value, max_rows: usize) -> Result<String> {
    let (base_spec, base_entry) = parse_manifest_entry(manifest, BASE_NAME)?;
    validate_manifest_entry(&base_spec, &base_entry).map_err(|e| contract(BASE_NAME.to_owned(), e.to_string()))?;
    require_rows(&base_spec, max_rows)?;
    let (live_spec, live_entry) = parse_manifest_entry(manifest, LIVE_NAME)?;
    validate_manifest_entry(&live_spec, &live_entry).map_err(|e| contract(LIVE_NAME.to_owned(), e.to_string()))?;
    crate::validate_live_twin(&base_spec, &live_spec, &[])
        .map_err(|e| contract(LIVE_NAME.to_owned(), e.to_string()))?;
    Ok(LIVE_NAME.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn real_sm120_manifest() -> serde_json::Value {
        serde_json::from_str(include_str!(
            "../../tests/fixtures/nvfp4_w4a16_linear_sm120.json"
        ))
        .expect("real SM120 nvfp4_w4a16_linear manifest fixture")
    }

    #[test]
    fn real_sm120_exported_manifest_passes_exact_and_live_validation() {
        let manifest = real_sm120_manifest();
        assert_eq!(validate_package_geometry(&manifest, 1).unwrap(), BASE_NAME);
        assert_eq!(validate_package_geometry(&manifest, 2048).unwrap(), BASE_NAME);
        assert_eq!(validate_package_geometry(&manifest, 4096).unwrap(), BASE_NAME);
        assert!(matches!(
            validate_package_geometry(&manifest, 0),
            Err(Nvfp4W4a16LinearError::Capacity { requested: 0, capacity: 4096 })
        ));
        assert!(matches!(
            validate_package_geometry(&manifest, 4097),
            Err(Nvfp4W4a16LinearError::Capacity { requested: 4097, capacity: 4096 })
        ));
        assert_eq!(validate_package_live_twin(&manifest, 4096).unwrap(), LIVE_NAME);
    }

    #[test]
    fn malformed_manifest_fields_fail_closed() {
        let manifest = real_sm120_manifest();
        // Pointer reorder / wrong dtype / wrong shape.
        let mut swapped = manifest.clone();
        swapped["programs"][0]["pointers"].as_array_mut().unwrap().swap(1, 2);
        assert!(validate_package_geometry(&swapped, 16).is_err());

        let mut bad_dtype = manifest.clone();
        bad_dtype["programs"][0]["pointers"][4]["dtype"] = serde_json::json!("float32");
        assert!(validate_package_geometry(&bad_dtype, 16).is_err());

        // Wrong scalar count or scalar type or name.
        let mut bad_scalar_type = manifest.clone();
        bad_scalar_type["programs"][0]["scalars"][3]["type"] = serde_json::json!("int64");
        assert!(validate_package_geometry(&bad_scalar_type, 16).is_err());

        let mut bad_scalar_name = manifest.clone();
        bad_scalar_name["programs"][0]["scalars"][3]["name"] = serde_json::json!("stride");
        assert!(validate_package_geometry(&bad_scalar_name, 16).is_err());

        // Non-zero scratch must fail closed.
        let mut with_scratch = manifest.clone();
        with_scratch["programs"][0]["scratch_bytes_at_capacity"] = serde_json::json!({"tmp": 256});
        assert!(validate_package_geometry(&with_scratch, 16).is_err());

        // Geometry contract tampering.
        for (field, bad) in [
            ("abi_version", serde_json::json!(2)),
            ("encoding", serde_json::json!("fp8")),
            ("group_size", serde_json::json!(32)),
            ("k_alignment", serde_json::json!(64)),
            ("global_scale_kind", serde_json::json!("reciprocal")),
            ("output_dtype", serde_json::json!("f32")),
            ("exact_row_cap", serde_json::json!(64)),
            ("tile_shape", serde_json::json!([32, 8])),
            ("max_n", serde_json::json!(65536)),
        ] {
            let mut mutated = manifest.clone();
            mutated["programs"][0]["geometry"][field] = bad;
            assert!(validate_package_geometry(&mutated, 16).is_err(), "expected failure for {field}");
        }

        // Duplicate program entry must fail closed.
        let mut dup = manifest.clone();
        let copy = dup["programs"][0].clone();
        dup["programs"].as_array_mut().unwrap().push(copy);
        assert!(validate_package_geometry(&dup, 16).is_err());

        // Live twin missing live_rows flag or trailing pointer must fail closed.
        let mut bad_live = manifest.clone();
        bad_live["programs"][1]["geometry"]["live_rows"] = serde_json::json!(false);
        assert!(validate_package_live_twin(&bad_live, 16).is_err());

        let mut bad_live_ptr = manifest.clone();
        bad_live_ptr["programs"][1]["pointers"].as_array_mut().unwrap().pop();
        assert!(validate_package_live_twin(&bad_live_ptr, 16).is_err());
    }

    #[test]
    fn natural_2b_output_alignment_and_strict_argument_bounds() {
        let manifest = real_sm120_manifest();
        let (spec, _) = parse_manifest_entry(&manifest, BASE_NAME).unwrap();
        let aligned16 = 256usize as *const c_void;
        let aligned8 = 264usize as *const c_void;
        let aligned4 = 260usize as *const c_void;
        // 2-byte aligned BF16 output slice (not 16-byte aligned!) MUST be accepted.
        let out_2b = 258usize as *mut c_void;
        assert!(validate_launch_args(&spec, aligned16, aligned16, aligned8, aligned4, out_2b, 16, 6656, 1024, 2048).is_ok());

        // 1-byte misaligned output MUST be rejected.
        let out_1b = 257usize as *mut c_void;
        assert!(matches!(
            validate_launch_args(&spec, aligned16, aligned16, aligned8, aligned4, out_1b, 16, 6656, 1024, 2048),
            Err(Nvfp4W4a16LinearError::Arguments)
        ));

        // Misaligned x / weight / weight_scale / weight_scale_2 MUST be rejected.
        assert!(validate_launch_args(&spec, aligned8, aligned16, aligned8, aligned4, out_2b, 16, 6656, 1024, 1024).is_err());
        assert!(validate_launch_args(&spec, aligned16, aligned8, aligned8, aligned4, out_2b, 16, 6656, 1024, 1024).is_err());
        assert!(validate_launch_args(&spec, aligned16, aligned16, aligned4, aligned4, out_2b, 16, 6656, 1024, 1024).is_err());
        assert!(validate_launch_args(&spec, aligned16, aligned16, aligned8, 258usize as *const c_void, out_2b, 16, 6656, 1024, 1024).is_err());

        // Invalid K alignment, N > MAX_N, out_stride < n, rows == 0 / > capacity.
        assert!(validate_launch_args(&spec, aligned16, aligned16, aligned8, aligned4, out_2b, 16, 192, 1024, 1024).is_err());
        assert!(validate_launch_args(&spec, aligned16, aligned16, aligned8, aligned4, out_2b, 16, 6656, MAX_N + 1, MAX_N + 1).is_err());
        assert!(validate_launch_args(&spec, aligned16, aligned16, aligned8, aligned4, out_2b, 16, 6656, 1024, 1023).is_err());
        assert!(validate_launch_args(&spec, aligned16, aligned16, aligned8, aligned4, out_2b, 0, 6656, 1024, 1024).is_err());
        assert!(validate_launch_args(&spec, aligned16, aligned16, aligned8, aligned4, out_2b, 4097, 6656, 1024, 1024).is_err());

        // Buffer extent checks support direct slice writes with out_stride > n.
        let buf = |ptr: usize, bytes: usize| CuteafdDeviceBuffer {
            ptr: ptr as *mut c_void,
            bytes,
            device_id: 0,
            flags: 0,
        };
        let x = buf(256, 16 * 6656 * 2);
        let w = buf(512, 1024 * (6656 / 2));
        let s = buf(768, 1024 * (6656 / 16));
        let s2 = buf(1024, 4);
        // Slice at col offset 1024 inside [16, 2048] buffer has ((16 - 1) * 2048 + 1024) * 2 bytes.
        let out_slice_ok = buf(258, ((16 - 1) * 2048 + 1024) * 2);
        assert!(validate_buffer_extents(x, w, s, s2, out_slice_ok, 16, 6656, 1024, 2048).is_ok());
        let out_slice_short = buf(258, ((16 - 1) * 2048 + 1024) * 2 - 2);
        assert!(validate_buffer_extents(x, w, s, s2, out_slice_short, 16, 6656, 1024, 2048).is_err());
    }

    #[test]
    fn programs_attach_and_load_validate_real_sm120_manifest() -> anyhow::Result<()> {
        let fixture = crate::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let manifest = real_sm120_manifest();
        let entries = manifest["programs"].as_array().unwrap();
        fixture.register_programs(&library, entries)?;
        let path = fixture.directory().join("nvfp4_w4a16_linear_sm120.json");
        std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
        let programs = library.programs()?.with_manifest(&path)?;

        let loaded = Nvfp4W4a16Linear::load(&programs, 2048)?;
        assert_eq!(loaded.program_name(), BASE_NAME);
        assert_eq!(loaded.live_program_name(), LIVE_NAME);
        assert_eq!(loaded.capacity_rows(), 4096);
        assert!(loaded.has_live());
        assert!(loaded.missing_live().is_empty());

        let mut base_only = Nvfp4W4a16Linear::load_base_only(&programs, 2048)?;
        assert!(!base_only.has_live());
        assert_eq!(base_only.missing_live(), vec![LIVE_NAME.to_owned()]);
        base_only.bind_live(&programs)?;
        assert!(base_only.has_live());

        // Malformed manifest entry must fail closed inside Programs::attach too.
        let mut bad = manifest.clone();
        bad["programs"][0]["geometry"]["exact_row_cap"] = serde_json::json!(64);
        let bad_path = fixture.directory().join("nvfp4_w4a16_linear_bad.json");
        std::fs::write(&bad_path, serde_json::to_vec(&bad)?)?;
        assert!(library.programs()?.with_manifest(&bad_path).is_err());

        let mut bad_live = manifest.clone();
        bad_live["programs"][1]["pointers"][5]["dtype"] = serde_json::json!("int64");
        let bad_live_path = fixture.directory().join("nvfp4_w4a16_linear_bad_live.json");
        std::fs::write(&bad_live_path, serde_json::to_vec(&bad_live)?)?;
        assert!(library.programs()?.with_manifest(&bad_live_path).is_err());

        // Regression (#4091 Finding #1): mutating ONLY the live entry (`programs[1]`) across
        // pointer dtype/shape/role on the first five pointers, scalar names, or live_rows_ptr
        // metadata must fail closed identically in CPU-only `validate_package_live_twin` AND
        // `Programs::attach`.
        let live_only_cases: [(&str, Box<dyn Fn(&mut serde_json::Value)>); 8] = [
            ("live_x_dtype", Box::new(|m| m["programs"][1]["pointers"][0]["dtype"] = serde_json::json!("float16"))),
            ("live_weight_shape", Box::new(|m| m["programs"][1]["pointers"][1]["shape"] = serde_json::json!("[n,k]"))),
            ("live_scale_role", Box::new(|m| m["programs"][1]["pointers"][2]["role"] = serde_json::json!("out"))),
            ("live_scale2_dtype", Box::new(|m| m["programs"][1]["pointers"][3]["dtype"] = serde_json::json!("bfloat16"))),
            ("live_out_role", Box::new(|m| m["programs"][1]["pointers"][4]["role"] = serde_json::json!("in"))),
            ("live_scalar_name", Box::new(|m| m["programs"][1]["scalars"][3]["name"] = serde_json::json!("stride"))),
            ("live_rows_ptr_shape", Box::new(|m| m["programs"][1]["pointers"][5]["shape"] = serde_json::json!("[rows]"))),
            ("live_rows_ptr_role", Box::new(|m| m["programs"][1]["pointers"][5]["role"] = serde_json::json!("out"))),
        ];
        for (label, mutate) in live_only_cases {
            let mut mutated = manifest.clone();
            mutate(&mut mutated);
            // Base entry is untouched and still passes base validation.
            assert!(validate_package_geometry(&mutated, 16).is_ok(), "{label}: base unexpectedly failed");
            // Both CPU-only placement and Programs::attach must reject the malformed live entry.
            assert!(
                validate_package_live_twin(&mutated, 16).is_err(),
                "{label}: validate_package_live_twin must reject malformed live entry"
            );
            let bad_path = fixture.directory().join(format!("nvfp4_w4a16_{label}.json"));
            std::fs::write(&bad_path, serde_json::to_vec(&mutated)?)?;
            assert!(
                library.programs()?.with_manifest(&bad_path).is_err(),
                "{label}: Programs::attach must reject malformed live entry"
            );
        }
        Ok(())
    }
}
