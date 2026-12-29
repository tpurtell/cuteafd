//! Native `#1405` packed `plain8` (`rot_in=128, rot_out=64`) linear program binding
//! (used by `kv_a_proj_with_mqa` on Ling-3.3 `[576, 4096]` and GLM-5.4 `[576, 6144]`).
//!
//! Matches SparkInfer `b12x/integration/cuteafd/fitq2_non128.py::compile_fitq2_plain8_rot64_{decode,prefill}_aot`
//! and `b12x/gemm/trellis_linear/_fitq2_non128.py`. Keeps weights natively packed in device memory
//! (`N64-major lane-order u8 tiles || f32 s_row[N]` + F16 `suh[K]` + F16 `svh[N]`) with zero BF16 weight cache.
use super::decode_step::LIVE_ROWS_POINTER;
use super::programs::{BoundProgram, ProgramSpec, Programs, Scalar};
use crate::CuteafdDeviceBuffer as Buffer;
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use std::ffi::c_void;

pub const FITQ2_PLAIN8_ABI_VERSION: u64 = 1;
pub const PLAIN8_ROT64_DECODE_MAX_ROWS_A16: usize = 129;
pub const PLAIN8_ROT64_DECODE_MAX_ROWS_A8: usize = 64;
const PREFILL_SK_MAX_ROWS: usize = 512;

const POINTERS_STANDALONE: &[&str] = &["x", "payload", "suh", "svh", "scratch", "output"];
const POINTERS_STANDALONE_LIVE: &[&str] =
    &["x", "payload", "suh", "svh", "scratch", "output", LIVE_ROWS_POINTER];
const POINTERS_PREROT: &[&str] = &["rotated", "payload", "svh", "scratch", "output"];
const POINTERS_PREROT_LIVE: &[&str] =
    &["rotated", "payload", "svh", "scratch", "output", LIVE_ROWS_POINTER];

/// Execution phase for a native `#1405` `plain8` `rot_out=64` program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fitq2Plain8Phase {
    Decode,
    Prefill,
}

impl Fitq2Plain8Phase {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Decode => "decode",
            Self::Prefill => "prefill",
        }
    }
}

/// Required geometry & precision contract for one native `#1405` `plain8` `rot_out=64` AOT export.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fitq2Plain8Rot64Spec {
    pub k: usize,
    pub n: usize,
    pub phase: Fitq2Plain8Phase,
    pub min_rows: usize,
    pub precision: &'static str,
    pub output_dtype: &'static str,
    pub prerotated: bool,
    pub live_rows: bool,
}

/// Canonical program export name for `spec`.
pub fn program_name(spec: Fitq2Plain8Rot64Spec) -> String {
    let pre_tag = if spec.prerotated { "_prerot" } else { "" };
    let dtype_tag = if spec.output_dtype == "f32" { "_f32" } else { "" };
    let live_tag = if spec.live_rows { "_live" } else { "" };
    format!(
        "fitq2_plain8_rot64_{}_k{}_n{}_{}{pre_tag}{dtype_tag}{live_tag}",
        spec.phase.as_str(),
        spec.k,
        spec.n,
        spec.precision
    )
}

/// Exact packed `#1405` payload bytes (`[N/64, K/16, 4, 256]` u8 tiles || FP32 `s_row[N]`).
pub fn payload_bytes(k: usize, n: usize) -> Result<usize> {
    ensure!(
        k > 0 && n > 0 && k % 128 == 0 && n % 64 == 0,
        "plain8 rot64 payload requires K%128==0 and N%64==0 (K={k}, N={n})"
    );
    k.checked_mul(n)
        .and_then(|tiles| n.checked_mul(4).and_then(|s| tiles.checked_add(s)))
        .context("plain8 rot64 payload bytes overflow")
}

fn decode_splits(k: usize, n: usize) -> (usize, usize) {
    if k % 512 == 0 && (n / 16).checked_mul(k / 512).is_some_and(|t| t <= 512) {
        (4, k / 512)
    } else {
        (8, k.div_ceil(1024))
    }
}

/// Exact SparkInfer `_fitq2_non128.py::plain8_rot64_{decode,prefill}_scratch_bytes`.
pub fn scratch_bytes(
    rows: usize,
    k: usize,
    n: usize,
    phase: Fitq2Plain8Phase,
    precision: &str,
    prerotated: bool,
) -> Result<usize> {
    let a8 = match precision {
        "a8" => true,
        "a16" => false,
        other => bail!("unsupported plain8 rot64 precision {other:?} (expected \"a8\" or \"a16\")"),
    };
    ensure!(
        !(a8 && prerotated),
        "plain8 rot64 prerotated=true is only supported for precision=\"a16\""
    );
    ensure!(
        rows > 0 && k > 0 && n > 0 && k % 128 == 0 && n % 64 == 0,
        "plain8 rot64 scratch requires positive K%128==0, N%64==0 (rows={rows}, K={k}, N={n})"
    );
    let align256 = |bytes: Option<usize>| -> Result<usize> {
        bytes
            .and_then(|b| b.checked_next_multiple_of(256))
            .context("plain8 rot64 scratch overflow")
    };
    let part_bytes = match phase {
        Fitq2Plain8Phase::Decode => {
            let cap = if a8 {
                PLAIN8_ROT64_DECODE_MAX_ROWS_A8
            } else {
                PLAIN8_ROT64_DECODE_MAX_ROWS_A16
            };
            ensure!(
                rows <= cap,
                "plain8 rot64 {precision} decode rows={rows} exceeds cap {cap}"
            );
            let (_, splits) = decode_splits(k, n);
            align256(
                rows.checked_mul(splits)
                    .and_then(|v| v.checked_mul(n))
                    .and_then(|v| v.checked_mul(4)),
            )?
        }
        Fitq2Plain8Phase::Prefill => {
            let sk_rows = rows.min(PREFILL_SK_MAX_ROWS);
            let n_kb128 = k / 128;
            let max_sk = if n_kb128 >= 4 {
                4usize
            } else if n_kb128 >= 2 {
                2usize
            } else {
                1usize
            };
            if max_sk > 1 {
                align256(
                    sk_rows
                        .checked_mul(max_sk)
                        .and_then(|v| v.checked_mul(n))
                        .and_then(|v| v.checked_mul(4)),
                )?
            } else {
                0
            }
        }
    };
    if a8 {
        let aq = align256(rows.checked_mul(k))?;
        let asc = align256(
            (k / 128)
                .checked_mul(rows)
                .and_then(|v| v.checked_mul(4)),
        )?;
        part_bytes
            .checked_add(aq)
            .and_then(|v| v.checked_add(asc))
            .context("plain8 rot64 a8 scratch overflow")
    } else {
        let rot = if prerotated {
            0
        } else {
            align256(rows.checked_mul(k).and_then(|v| v.checked_mul(2)))?
        };
        part_bytes
            .checked_add(rot)
            .context("plain8 rot64 a16 scratch overflow")
    }
}

fn expected_pointers(prerotated: bool, live_rows: bool) -> &'static [&'static str] {
    match (prerotated, live_rows) {
        (false, false) => POINTERS_STANDALONE,
        (false, true) => POINTERS_STANDALONE_LIVE,
        (true, false) => POINTERS_PREROT,
        (true, true) => POINTERS_PREROT_LIVE,
    }
}

/// Shared geometry predicate for both runtime binding (`Fitq2Plain8Rot64Program::load`)
/// and plan-time manifest gating (`validate_manifest_entry`).
pub fn geometry_matches_value(g: &Value, want: Fitq2Plain8Rot64Spec) -> bool {
    let live_ok = if want.live_rows {
        g.get("live_rows").and_then(Value::as_bool) == Some(true)
    } else {
        g.get("live_rows").is_none_or(|v| v == false)
    };
    g["kind"].as_str() == Some("plain8")
        && g["rot_in"].as_u64() == Some(128)
        && g["rot_out"].as_u64() == Some(64)
        && g["phase"].as_str() == Some(want.phase.as_str())
        && g["input_features"].as_u64() == Some(want.k as u64)
        && g["output_features"].as_u64() == Some(want.n as u64)
        && g["precision"].as_str() == Some(want.precision)
        && g["output_dtype"].as_str() == Some(want.output_dtype)
        && g["prerotated"].as_bool() == Some(want.prerotated)
        && live_ok
}

fn check_want(want: Fitq2Plain8Rot64Spec) -> Result<()> {
    ensure!(
        want.k > 0
            && want.n > 0
            && want.k % 128 == 0
            && want.n % 64 == 0
            && want.min_rows > 0
            && matches!(want.precision, "a16" | "a8")
            && matches!(want.output_dtype, "bf16" | "f32")
            && !(want.precision == "a8" && want.prerotated),
        "invalid requested plain8 rot64 spec {want:?}"
    );
    Ok(())
}

/// Fail-closed ABI & geometry validator for one `#1405` `plain8` `rot_out=64` `ProgramSpec`.
/// Returns `(compiled_max_rows, required_scratch_bytes, exact_row_cap)` on success.
pub fn validate_spec(spec: &ProgramSpec, want: Fitq2Plain8Rot64Spec) -> Result<(usize, usize, usize)> {
    check_want(want)?;
    let g = &spec.geometry;
    let name = &spec.name;
    ensure!(
        g["abi_version"].as_u64() == Some(FITQ2_PLAIN8_ABI_VERSION),
        "{name}: expected plain8 rot64 abi_version={FITQ2_PLAIN8_ABI_VERSION}, got {}",
        g["abi_version"]
    );
    ensure!(
        geometry_matches_value(g, want),
        "{name}: plain8 rot64 geometry {g} differs from expected {want:?}"
    );
    let max_rows = g["max_rows"]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .with_context(|| format!("{name}: missing or invalid geometry.max_rows"))?;
    ensure!(
        max_rows >= want.min_rows && spec.capacity_rows as usize == max_rows,
        "{name}: plain8 rot64 capacity_rows={} / max_rows={max_rows} does not cover required {} rows",
        spec.capacity_rows,
        want.min_rows
    );
    let expected_ptrs = expected_pointers(want.prerotated, want.live_rows);
    let actual_ptrs: Vec<&str> = spec.pointers.iter().map(String::as_str).collect();
    ensure!(
        actual_ptrs == expected_ptrs,
        "{name}: plain8 rot64 pointers {actual_ptrs:?} differ from expected {expected_ptrs:?}"
    );
    ensure!(
        spec.scalar_kinds == [b'i', b'i'],
        "{name}: plain8 rot64 scalars {:?} differ from [int32 rows, int32 cta_limit]",
        spec.scalar_kinds
    );
    let expected_scratch = scratch_bytes(
        max_rows,
        want.k,
        want.n,
        want.phase,
        want.precision,
        want.prerotated,
    )?;
    let manifest_scratch = spec
        .scratch
        .get("scratch")
        .copied()
        .with_context(|| format!("{name}: missing scratch_bytes_at_capacity.scratch"))?;
    ensure!(
        spec.scratch.len() == 1 && manifest_scratch == expected_scratch as u64,
        "{name}: manifest scratch {manifest_scratch} B differs from expected {expected_scratch} B"
    );
    let exact_row_cap = g
        .get("exact_row_cap")
        .and_then(Value::as_u64)
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(max_rows);
    Ok((max_rows, expected_scratch, exact_row_cap))
}

/// Fail-closed plan-time manifest validator against `PROGRAMS.json` JSON (`package["programs"]`).
/// Returns `(program_name, compiled_max_rows, required_scratch_bytes)` on success.
pub fn validate_manifest_entry(
    package: &Value,
    want: Fitq2Plain8Rot64Spec,
) -> Result<(String, usize, usize)> {
    check_want(want)?;
    let entries = package["programs"]
        .as_array()
        .context("PROGRAMS.json is missing its programs array")?;
    let canonical = program_name(want);
    let canonical_entries: Vec<&Value> = entries
        .iter()
        .filter(|e| e["name"].as_str() == Some(canonical.as_str()))
        .collect();
    let entry = match canonical_entries.as_slice() {
        [only] => *only,
        many if !many.is_empty() => {
            bail!(
                "duplicate canonical native #1405 plain8 rot64 program {canonical} ({} entries)",
                many.len()
            );
        }
        _ => {
            let geom_matches: Vec<&Value> = entries
                .iter()
                .filter(|e| geometry_matches_value(&e["geometry"], want))
                .collect();
            match geom_matches.as_slice() {
                [] => bail!(
                    "missing native #1405 FITQ 2.0 plain8 rot64 AOT program {canonical} \
                     (K={}, N={}, phase={}, precision={}, prerotated={}, live_rows={}, min_rows={}) \
                     in PROGRAMS.json; rebuild/export with --fitq2-non128",
                    want.k,
                    want.n,
                    want.phase.as_str(),
                    want.precision,
                    want.prerotated,
                    want.live_rows,
                    want.min_rows
                ),
                [only] => *only,
                many => {
                    let names: Vec<&str> = many
                        .iter()
                        .map(|e| e["name"].as_str().unwrap_or("<unnamed>"))
                        .collect();
                    bail!("ambiguous native #1405 plain8 rot64 programs for {canonical}: {names:?}");
                }
            }
        }
    };
    let name = entry["name"]
        .as_str()
        .context("plain8 rot64 manifest entry missing name")?
        .to_owned();
    let g = &entry["geometry"];
    ensure!(
        g["abi_version"].as_u64() == Some(FITQ2_PLAIN8_ABI_VERSION)
            && geometry_matches_value(g, want),
        "{name}: plain8 rot64 manifest geometry {g} differs from expected {want:?}"
    );
    let max_rows = g["max_rows"]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .with_context(|| format!("{name}: missing or invalid geometry.max_rows"))?;
    let cap = entry["capacity_rows"]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .with_context(|| format!("{name}: missing or invalid capacity_rows"))?;
    ensure!(
        max_rows >= want.min_rows && cap == max_rows,
        "{name}: plain8 rot64 capacity_rows={cap} / max_rows={max_rows} does not cover {} rows",
        want.min_rows
    );
    let expected_ptrs = expected_pointers(want.prerotated, want.live_rows);
    let actual_ptrs: Vec<&str> = entry["pointers"]
        .as_array()
        .with_context(|| format!("{name}: missing pointers"))?
        .iter()
        .map(|v| v["name"].as_str().unwrap_or(""))
        .collect();
    ensure!(
        actual_ptrs == expected_ptrs,
        "{name}: plain8 rot64 manifest pointers {actual_ptrs:?} differ from expected {expected_ptrs:?}"
    );
    let scalars: Vec<&str> = entry["scalars"]
        .as_array()
        .with_context(|| format!("{name}: missing scalars"))?
        .iter()
        .map(|v| v["type"].as_str().unwrap_or(""))
        .collect();
    ensure!(
        scalars == ["int32", "int32"],
        "{name}: plain8 rot64 manifest scalars {scalars:?} differ from [\"int32\", \"int32\"]"
    );
    let expected_scratch = scratch_bytes(
        max_rows,
        want.k,
        want.n,
        want.phase,
        want.precision,
        want.prerotated,
    )?;
    let scratch_obj = entry["scratch_bytes_at_capacity"]
        .as_object()
        .with_context(|| format!("{name}: missing scratch_bytes_at_capacity"))?;
    let manifest_scratch = scratch_obj
        .get("scratch")
        .and_then(Value::as_u64)
        .with_context(|| format!("{name}: missing scratch_bytes_at_capacity.scratch"))?;
    ensure!(
        scratch_obj.len() == 1 && manifest_scratch == expected_scratch as u64,
        "{name}: manifest scratch {manifest_scratch} B differs from expected {expected_scratch} B"
    );
    Ok((name, max_rows, expected_scratch))
}

fn resolve_fallback_name<'a>(
    names: impl IntoIterator<Item = &'a str>,
    mut lookup: impl FnMut(&'a str) -> Result<&'a ProgramSpec>,
    want: Fitq2Plain8Rot64Spec,
    canonical: &str,
) -> Result<String> {
    let mut matches = Vec::new();
    let mut unverified: Vec<(String, anyhow::Error)> = Vec::new();
    for name in names {
        match lookup(name) {
            Ok(spec) if geometry_matches_value(&spec.geometry, want) => {
                matches.push(name.to_owned());
            }
            Ok(_) => {}
            Err(err) => unverified.push((name.to_owned(), err)),
        }
    }
    matches.sort_unstable();
    if !unverified.is_empty() {
        let failed: Vec<&str> = unverified.iter().map(|(n, _)| n.as_str()).collect();
        let (first_name, first_err) = &unverified[0];
        bail!(
            "cannot resolve native #1405 FITQ 2.0 plain8 rot64 AOT program {canonical}: \
             {} unverified manifest entry lookup(s) ({failed:?}; matched={matches:?}); \
             first error on {first_name}: {first_err:#}",
            unverified.len()
        );
    }
    match matches.as_slice() {
        [] => bail!(
            "missing native #1405 FITQ 2.0 plain8 rot64 AOT program {canonical} \
             (K={}, N={}, phase={}, precision={}, prerotated={}, live_rows={}, min_rows={}) \
             in PROGRAMS.json; rebuild/export with --fitq2-non128",
            want.k,
            want.n,
            want.phase.as_str(),
            want.precision,
            want.prerotated,
            want.live_rows,
            want.min_rows
        ),
        [only] => Ok(only.clone()),
        many => bail!("ambiguous native #1405 plain8 rot64 programs for {want:?}: {many:?}"),
    }
}

/// Bound `#1405` native packed `plain8` (`rot_in=128, rot_out=64`) program ready for stream-ordered launches.
pub struct Fitq2Plain8Rot64Program<'a> {
    program: BoundProgram<'a>,
    spec: Fitq2Plain8Rot64Spec,
    max_rows: usize,
    exact_row_cap: usize,
    payload_bytes: usize,
    scratch_bytes: usize,
    ctas: i32,
}

impl<'a> Fitq2Plain8Rot64Program<'a> {
    /// Resolve, validate, and bind the native `#1405` `plain8` `rot_out=64` program matching `want`.
    /// Fails closed if absent, ambiguous, or ABI-mismatched.
    pub fn load(programs: &'a Programs<'a>, want: Fitq2Plain8Rot64Spec) -> Result<Self> {
        check_want(want)?;
        let canonical = program_name(want);
        let chosen = if programs.spec_optional(&canonical)?.is_some() {
            canonical
        } else {
            resolve_fallback_name(programs.names(), |n| programs.spec(n), want, &canonical)?
        };
        let spec = programs.spec(&chosen)?;
        let (max_rows, scratch_bytes, exact_row_cap) = validate_spec(spec, want)?;
        let ptrs = expected_pointers(want.prerotated, want.live_rows);
        let program = programs.bound(&chosen, ptrs)?;
        let ctas = programs
            .library()
            .sm_count()?
            .checked_mul(4)
            .and_then(|v| i32::try_from(v).ok())
            .filter(|&v| v > 0)
            .context("invalid runtime SM count for plain8 rot64 launch")?;
        Ok(Self {
            program,
            spec: want,
            max_rows,
            exact_row_cap,
            payload_bytes: payload_bytes(want.k, want.n)?,
            scratch_bytes,
            ctas,
        })
    }

    pub fn max_rows(&self) -> usize {
        self.max_rows
    }

    pub fn exact_row_cap(&self) -> usize {
        self.exact_row_cap
    }

    pub fn scratch_bytes(&self) -> usize {
        self.scratch_bytes
    }

    pub fn payload_bytes(&self) -> usize {
        self.payload_bytes
    }

    pub fn spec(&self) -> Fitq2Plain8Rot64Spec {
        self.spec
    }

    /// Launch `output[rows, N] = x[rows, K] @ W_plain8_rot64^T` on `stream`.
    ///
    /// Pass `suh = None` iff `spec.prerotated == true`, and `live_rows_ptr = Some(ptr)` iff
    /// `spec.live_rows == true`.
    ///
    /// # Safety
    /// All device buffers and `live_rows_ptr` (when present) must reside on the current CUDA
    /// device and remain live until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        x: Buffer,
        payload: Buffer,
        suh: Option<Buffer>,
        svh: Buffer,
        scratch: Buffer,
        output: Buffer,
        live_rows_ptr: Option<*mut c_void>,
        rows: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            rows > 0 && rows <= self.max_rows,
            "plain8 rot64 launch rows={rows} outside 1..={}",
            self.max_rows
        );
        let k = self.spec.k;
        let n = self.spec.n;
        let out_elem = if self.spec.output_dtype == "f32" { 4 } else { 2 };
        let device = x.device_id;
        let check = |label: &str, buf: Buffer, req: usize| -> Result<()> {
            ensure!(
                !buf.ptr.is_null()
                    && buf.device_id == device
                    && buf.bytes >= req
                    && (buf.ptr as usize) % 16 == 0,
                "plain8 rot64 {label}: invalid device buffer (ptr={:p}, bytes={}, req={req}, dev={}, want_dev={device})",
                buf.ptr,
                buf.bytes,
                buf.device_id
            );
            Ok(())
        };
        check("x", x, rows * k * 2)?;
        check("payload", payload, self.payload_bytes)?;
        check("svh", svh, n * 2)?;
        check("scratch", scratch, self.scratch_bytes)?;
        check("output", output, rows * n * out_elem)?;

        let mut ptrs = Vec::with_capacity(7);
        ptrs.push(x.ptr);
        ptrs.push(payload.ptr);
        match (self.spec.prerotated, suh) {
            (false, Some(suh_buf)) => {
                check("suh", suh_buf, k * 2)?;
                ptrs.push(suh_buf.ptr);
            }
            (true, None) => {}
            (false, None) => bail!("standalone plain8 rot64 program requires suh buffer"),
            (true, Some(_)) => bail!("prerotated plain8 rot64 program passed unexpected suh buffer"),
        }
        ptrs.push(svh.ptr);
        ptrs.push(scratch.ptr);
        ptrs.push(output.ptr);
        match (self.spec.live_rows, live_rows_ptr) {
            (true, Some(ptr)) => {
                ensure!(!ptr.is_null(), "plain8 rot64 live_rows_ptr is null");
                ptrs.push(ptr);
            }
            (false, None) => {}
            (true, None) => bail!("live_rows plain8 rot64 program requires live_rows_ptr"),
            (false, Some(_)) => bail!("exact plain8 rot64 program passed unexpected live_rows_ptr"),
        }
        let scalars = [Scalar::I32(i32::try_from(rows)?), Scalar::I32(self.ctas)];
        // SAFETY: all pointers, byte extents, 16-byte alignments, device match, and row bounds validated above.
        unsafe { self.program.launch(&ptrs, &scalars, stream) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn mock_spec(want: Fitq2Plain8Rot64Spec, max_rows: usize) -> ProgramSpec {
        let pointers = expected_pointers(want.prerotated, want.live_rows)
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        let scratch = scratch_bytes(
            max_rows,
            want.k,
            want.n,
            want.phase,
            want.precision,
            want.prerotated,
        )
        .unwrap();
        let mut geom = serde_json::json!({
            "abi_version": 1,
            "kind": "plain8",
            "rot_in": 128,
            "rot_out": 64,
            "phase": want.phase.as_str(),
            "precision": want.precision,
            "input_features": want.k,
            "output_features": want.n,
            "max_rows": max_rows,
            "output_dtype": want.output_dtype,
            "prerotated": want.prerotated,
            "exact_row_cap": max_rows,
        });
        if want.live_rows {
            geom["live_rows"] = serde_json::json!(true);
        }
        ProgramSpec {
            name: program_name(want),
            pointers,
            scalar_kinds: vec![b'i', b'i'],
            scratch: HashMap::from([("scratch".into(), scratch as u64)]),
            capacity_rows: max_rows as u32,
            geometry: geom,
        }
    }

    fn mock_manifest(specs: &[ProgramSpec]) -> Value {
        let programs: Vec<Value> = specs
            .iter()
            .map(|s| {
                serde_json::json!({
                    "name": s.name,
                    "capacity_rows": s.capacity_rows,
                    "geometry": s.geometry,
                    "pointers": s.pointers.iter().map(|p| serde_json::json!({"name": p})).collect::<Vec<_>>(),
                    "scalars": [
                        {"name": "rows", "type": "int32"},
                        {"name": "cta_limit", "type": "int32"},
                    ],
                    "scratch_bytes_at_capacity": s.scratch,
                })
            })
            .collect();
        serde_json::json!({ "schema": 1, "programs": programs })
    }

    #[test]
    fn validate_spec_and_manifest_cover_ling33_and_glm54_kva_and_fail_closed() -> Result<()> {
        for (k, n) in [(4096usize, 576usize), (6144, 576)] {
            let cases = [
                (Fitq2Plain8Phase::Decode, 128, "a16", false, false),
                (Fitq2Plain8Phase::Decode, 128, "a16", false, true),
                (Fitq2Plain8Phase::Decode, 128, "a16", true, true),
                (Fitq2Plain8Phase::Decode, 64, "a8", false, false),
                (Fitq2Plain8Phase::Decode, 64, "a8", false, true),
                (Fitq2Plain8Phase::Prefill, 4096, "a8", false, false),
                (Fitq2Plain8Phase::Prefill, 4096, "a16", false, false),
            ];
            for (phase, max_rows, precision, prerotated, live_rows) in cases {
                let want = Fitq2Plain8Rot64Spec {
                    k,
                    n,
                    phase,
                    min_rows: max_rows,
                    precision,
                    output_dtype: "bf16",
                    prerotated,
                    live_rows,
                };
                let good = mock_spec(want, max_rows);
                let (cap, sb, exact) = validate_spec(&good, want)?;
                assert_eq!((cap, exact), (max_rows, max_rows));
                assert_eq!(sb, scratch_bytes(max_rows, k, n, phase, precision, prerotated)?);

                // Manifest validator accepts exact match.
                let manifest = mock_manifest(&[good.clone()]);
                let (name, mcap, msb) = validate_manifest_entry(&manifest, want)?;
                assert_eq!((name, mcap, msb), (program_name(want), cap, sb));

                // Missing symbol fails closed naming the missing canonical program.
                let empty = serde_json::json!({ "schema": 1, "programs": [] });
                let err = format!("{:#}", validate_manifest_entry(&empty, want).unwrap_err());
                assert!(err.contains(&program_name(want)), "{err}");

                // ABI drift fails closed.
                let mut bad = good.clone();
                bad.geometry["abi_version"] = serde_json::json!(2);
                assert!(validate_spec(&bad, want).is_err());

                let mut bad = good.clone();
                bad.geometry["rot_out"] = serde_json::json!(128);
                assert!(validate_spec(&bad, want).is_err());

                let mut bad = good.clone();
                bad.scratch.insert("scratch".into(), (sb - 256) as u64);
                assert!(validate_spec(&bad, want).is_err());

                let mut bad = good.clone();
                bad.pointers.swap(0, 1);
                assert!(validate_spec(&bad, want).is_err());

                let taller = Fitq2Plain8Rot64Spec {
                    min_rows: max_rows + 1,
                    ..want
                };
                assert!(validate_spec(&good, taller).is_err());
            }
        }
        // a8 + prerotated=true fails closed.
        let invalid = Fitq2Plain8Rot64Spec {
            k: 4096,
            n: 576,
            phase: Fitq2Plain8Phase::Decode,
            min_rows: 64,
            precision: "a8",
            output_dtype: "bf16",
            prerotated: true,
            live_rows: false,
        };
        assert!(validate_manifest_entry(&serde_json::json!({ "programs": [] }), invalid).is_err());
        Ok(())
    }
}
