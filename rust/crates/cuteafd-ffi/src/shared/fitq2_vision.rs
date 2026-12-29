//! Native `#1405` packed `fq6` (`rot_in in {16, 128}, rot_out=1`) vision linear program binding.
//!
//! Matches SparkInfer `b12x/integration/cuteafd/fitq2_non128.py::compile_fitq2_fq6_vision_aot`
//! and `b12x/gemm/trellis_linear/_fitq2_non128.py`. Keeps weights natively packed in device
//! memory (`staged fq6 tiles || f32 s_row[N]` + F16 `suh[K]`) with zero BF16 weight cache.
use super::programs::{BoundProgram, ProgramSpec, Programs, Scalar};
use crate::CuteafdDeviceBuffer as Buffer;
use anyhow::{bail, ensure, Context, Result};
use std::ffi::c_void;

pub const FITQ2_VISION_ABI_VERSION: u64 = 1;
const POINTERS_BIAS: &[&str] = &["x", "suh", "payload", "bias", "scratch", "output"];
const POINTERS_NOBIAS: &[&str] = &["x", "suh", "payload", "scratch", "output"];

/// Required geometry & precision contract for one native `#1405` `fq6` vision linear export.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fitq2Fq6VisionSpec {
    pub k: usize,
    pub n: usize,
    pub rot_in: usize,
    pub min_rows: usize,
    pub precision: &'static str,
    pub has_bias: bool,
}

/// Canonical program export name for `spec` with explicit output dtype (`"bf16"` or `"f32"`).
pub fn program_name_with_dtype(spec: Fitq2Fq6VisionSpec, output_dtype: &str) -> String {
    let bias_tag = if spec.has_bias { "bias" } else { "nobias" };
    let dtype_tag = if output_dtype == "f32" { "_f32" } else { "" };
    format!(
        "fitq2_fq6_vision_k{}_n{}_r{}_{}{dtype_tag}_{bias_tag}",
        spec.k, spec.n, spec.rot_in, spec.precision
    )
}

/// Canonical program export name for `spec` (BF16 output).
pub fn program_name(spec: Fitq2Fq6VisionSpec) -> String {
    program_name_with_dtype(spec, "bf16")
}

/// Exact packed `#1405` payload bytes (`[K/16, N/16, 48]` u32 tiles + FP32 `s_row[N]`).
pub fn payload_bytes(k: usize, n: usize) -> Result<usize> {
    ensure!(
        k > 0 && n > 0 && k % 16 == 0 && n % 16 == 0,
        "fq6 vision payload requires 16-aligned geometry (K={k}, N={n})"
    );
    (k / 16)
        .checked_mul(n / 16)
        .and_then(|tiles| tiles.checked_mul(192))
        .and_then(|tiles| n.checked_mul(4).and_then(|s| tiles.checked_add(s)))
        .context("fq6 vision payload bytes overflow")
}

/// Exact SparkInfer `_fitq2_non128.py::fq6_vision_scratch_bytes`.
pub fn scratch_bytes(rows: usize, k: usize, n: usize, precision: &str) -> Result<usize> {
    let a8 = match precision {
        "a8" => true,
        "a16" => false,
        other => bail!("unsupported fq6 vision precision {other:?} (expected \"a8\" or \"a16\")"),
    };
    ensure!(
        rows > 0 && k > 0 && n > 0 && k % 16 == 0 && n % 16 == 0,
        "fq6 vision scratch requires positive 16-aligned geometry (rows={rows}, K={k}, N={n})"
    );
    let align256 = |bytes: Option<usize>| -> Result<usize> {
        bytes
            .and_then(|b| b.checked_next_multiple_of(256))
            .context("fq6 vision scratch overflow")
    };
    let k_pad128 = k.checked_next_multiple_of(128).context("k_pad128 overflow")?;
    let num_kb128 = k_pad128 / 128;
    let sk_rows = rows.min(256);
    let max_sk = if num_kb128 >= 4 {
        4usize
    } else if num_kb128 >= 2 {
        2usize
    } else {
        1usize
    };
    let part_bytes = if max_sk > 1 {
        align256(
            sk_rows
                .checked_mul(max_sk)
                .and_then(|v| v.checked_mul(n))
                .and_then(|v| v.checked_mul(4)),
        )?
    } else {
        0
    };
    if a8 {
        let xq = align256(rows.checked_mul(k_pad128))?;
        let xs = align256(num_kb128.checked_mul(rows).and_then(|v| v.checked_mul(4)))?;
        part_bytes
            .checked_add(xq)
            .and_then(|v| v.checked_add(xs))
            .context("fq6 vision a8 scratch overflow")
    } else {
        let k_pad64 = k.checked_next_multiple_of(64).context("k_pad64 overflow")?;
        let xrot = align256(rows.checked_mul(k_pad64).and_then(|v| v.checked_mul(2)))?;
        part_bytes
            .checked_add(xrot)
            .context("fq6 vision a16 scratch overflow")
    }
}

/// Fail-closed ABI & geometry validator for one `#1405` `fq6` vision `ProgramSpec` with explicit output dtype.
/// Returns `(compiled_max_rows, required_scratch_bytes)` on success.
pub fn validate_spec_with_dtype(
    spec: &ProgramSpec,
    want: Fitq2Fq6VisionSpec,
    output_dtype: &str,
) -> Result<(usize, usize)> {
    ensure!(
        matches!(want.rot_in, 16 | 128)
            && matches!(output_dtype, "bf16" | "f32")
            && want.k > 0
            && want.n > 0
            && want.k % want.rot_in == 0
            && want.n % 16 == 0
            && want.min_rows > 0,
        "invalid requested fq6 vision spec {want:?} (output_dtype={output_dtype:?})"
    );
    let g = &spec.geometry;
    let name = &spec.name;
    ensure!(
        g["abi_version"].as_u64() == Some(FITQ2_VISION_ABI_VERSION),
        "{name}: expected fq6 vision abi_version={FITQ2_VISION_ABI_VERSION}, got {}",
        g["abi_version"]
    );
    ensure!(
        geometry_matches_value_with_dtype(g, want, output_dtype),
        "{name}: fq6 vision geometry {g} differs from expected {want:?} (output_dtype={output_dtype})"
    );
    let max_rows = g["max_rows"]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .with_context(|| format!("{name}: missing or invalid geometry.max_rows"))?;
    ensure!(
        max_rows >= want.min_rows && spec.capacity_rows as usize == max_rows,
        "{name}: fq6 vision capacity_rows={} / max_rows={max_rows} does not cover required {} rows",
        spec.capacity_rows,
        want.min_rows
    );
    let expected_ptrs = if want.has_bias {
        POINTERS_BIAS
    } else {
        POINTERS_NOBIAS
    };
    let actual_ptrs: Vec<&str> = spec.pointers.iter().map(String::as_str).collect();
    ensure!(
        actual_ptrs == expected_ptrs,
        "{name}: fq6 vision pointers {actual_ptrs:?} differ from expected {expected_ptrs:?}"
    );
    ensure!(
        spec.scalar_kinds == [b'i', b'i'],
        "{name}: fq6 vision scalars {:?} differ from [int32 rows, int32 cta_limit]",
        spec.scalar_kinds
    );
    let expected_scratch = scratch_bytes(max_rows, want.k, want.n, want.precision)?;
    let manifest_scratch = spec
        .scratch
        .get("scratch")
        .copied()
        .with_context(|| format!("{name}: missing scratch_bytes_at_capacity.scratch"))?;
    ensure!(
        spec.scratch.len() == 1 && manifest_scratch == expected_scratch as u64,
        "{name}: manifest scratch {manifest_scratch} B differs from expected {expected_scratch} B"
    );
    Ok((max_rows, expected_scratch))
}

/// Fail-closed ABI & geometry validator for one `#1405` `fq6` vision `ProgramSpec` (BF16 output).
/// Returns `(compiled_max_rows, required_scratch_bytes)` on success.
pub fn validate_spec(spec: &ProgramSpec, want: Fitq2Fq6VisionSpec) -> Result<(usize, usize)> {
    validate_spec_with_dtype(spec, want, "bf16")
}

/// Shared geometry predicate with explicit output dtype (`"bf16"` or `"f32"`).
pub fn geometry_matches_value_with_dtype(
    g: &serde_json::Value,
    want: Fitq2Fq6VisionSpec,
    output_dtype: &str,
) -> bool {
    g["kind"].as_str() == Some("fq6")
        && g["rot_in"].as_u64() == Some(want.rot_in as u64)
        && g["rot_out"].as_u64() == Some(1)
        && g["input_features"].as_u64() == Some(want.k as u64)
        && g["output_features"].as_u64() == Some(want.n as u64)
        && g["precision"].as_str() == Some(want.precision)
        && g["output_dtype"].as_str() == Some(output_dtype)
        && g["has_bias"].as_bool() == Some(want.has_bias)
        && g.get("live_rows").is_none_or(|v| v == false)
}

/// Shared geometry predicate used by both runtime program resolution (`Fitq2Fq6VisionProgram::load`)
/// and plan-time manifest gating (`owners::require_fitq2_vision_programs`).
pub fn geometry_matches_value(g: &serde_json::Value, want: Fitq2Fq6VisionSpec) -> bool {
    geometry_matches_value_with_dtype(g, want, "bf16")
}

fn spec_matches_geometry(spec: &ProgramSpec, want: Fitq2Fq6VisionSpec) -> bool {
    geometry_matches_value(&spec.geometry, want)
}

/// Bound `#1405` native packed `fq6` vision linear program ready for stream-ordered launches.
pub struct Fitq2Fq6VisionProgram<'a> {
    program: BoundProgram<'a>,
    spec: Fitq2Fq6VisionSpec,
    max_rows: usize,
    payload_bytes: usize,
    scratch_bytes: usize,
    ctas: i32,
}

fn resolve_fallback_name<'a>(
    names: impl IntoIterator<Item = &'a str>,
    mut lookup: impl FnMut(&'a str) -> Result<&'a ProgramSpec>,
    want: Fitq2Fq6VisionSpec,
    canonical: &str,
) -> Result<String> {
    let mut matches = Vec::new();
    let mut unverified: Vec<(String, anyhow::Error)> = Vec::new();
    for name in names {
        match lookup(name) {
            Ok(spec) if spec_matches_geometry(spec, want) => {
                matches.push(name.to_owned());
            }
            Ok(_) => {}
            Err(err) => {
                // Unknown geometry: cannot rule this candidate in or out.
                unverified.push((name.to_owned(), err));
            }
        }
    }
    matches.sort_unstable();
    if !unverified.is_empty() {
        let failed_names: Vec<&str> = unverified.iter().map(|(n, _)| n.as_str()).collect();
        let (first_name, first_err) = &unverified[0];
        bail!(
            "cannot resolve native #1405 FITQ 2.0 fq6 vision AOT program {canonical} \
             (K={}, N={}, rot_in={}, precision={}, has_bias={}, min_rows={}): \
             {} unverified manifest entry lookup(s) ({failed_names:?}; matched={matches:?}); \
             first error on {first_name}: {first_err:#}",
            want.k,
            want.n,
            want.rot_in,
            want.precision,
            want.has_bias,
            want.min_rows,
            unverified.len()
        );
    }
    match matches.as_slice() {
        [] => bail!(
            "missing native #1405 FITQ 2.0 fq6 vision AOT program {canonical} \
             (K={}, N={}, rot_in={}, precision={}, has_bias={}, min_rows={}) in PROGRAMS.json; \
             rebuild/export native fq6 vision programs before serving FITQ 2.0 vision",
            want.k,
            want.n,
            want.rot_in,
            want.precision,
            want.has_bias,
            want.min_rows
        ),
        [only] => Ok(only.clone()),
        many => bail!("ambiguous native #1405 FITQ 2.0 fq6 vision programs for {want:?}: {many:?}"),
    }
}

impl<'a> Fitq2Fq6VisionProgram<'a> {
    /// Resolve and validate the native `#1405` `fq6` vision program matching `want` from `programs`.
    /// Fails closed if absent, ambiguous, or ABI-mismatched.
    pub fn load(programs: &'a Programs<'a>, want: Fitq2Fq6VisionSpec) -> Result<Self> {
        let canonical = program_name(want);
        let chosen_name = if programs.spec_optional(&canonical)?.is_some() {
            canonical
        } else {
            resolve_fallback_name(programs.names(), |name| programs.spec(name), want, &canonical)?
        };
        let spec = programs.spec(&chosen_name)?;
        let (max_rows, scratch_bytes) = validate_spec(spec, want)?;
        let expected_ptrs = if want.has_bias {
            POINTERS_BIAS
        } else {
            POINTERS_NOBIAS
        };
        let program = programs.bound(&chosen_name, expected_ptrs)?;
        let ctas = programs
            .library()
            .sm_count()?
            .checked_mul(4)
            .and_then(|v| i32::try_from(v).ok())
            .filter(|&v| v > 0)
            .context("invalid runtime SM count for fq6 vision launch")?;
        Ok(Self {
            program,
            spec: want,
            max_rows,
            payload_bytes: payload_bytes(want.k, want.n)?,
            scratch_bytes,
            ctas,
        })
    }

    pub fn max_rows(&self) -> usize {
        self.max_rows
    }

    pub fn scratch_bytes(&self) -> usize {
        self.scratch_bytes
    }

    pub fn payload_bytes(&self) -> usize {
        self.payload_bytes
    }

    pub fn spec(&self) -> Fitq2Fq6VisionSpec {
        self.spec
    }

    /// Launch `y[rows, N] = x[rows, K] @ W_fq6^T (+ bias)` on `stream`.
    ///
    /// # Safety
    /// All buffers must reside on the current CUDA device and remain live until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        x: Buffer,
        suh: Buffer,
        payload: Buffer,
        bias: Option<Buffer>,
        scratch: Buffer,
        output: Buffer,
        rows: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            rows > 0 && rows <= self.max_rows,
            "fq6 vision launch rows={rows} outside 1..={}",
            self.max_rows
        );
        let k = self.spec.k;
        let n = self.spec.n;
        let device = x.device_id;
        let check = |label: &str, buf: Buffer, req: usize| -> Result<()> {
            ensure!(
                !buf.ptr.is_null()
                    && buf.device_id == device
                    && buf.bytes >= req
                    && (buf.ptr as usize) % 16 == 0,
                "fq6 vision {label}: invalid device buffer (ptr={:p}, bytes={}, req={req}, dev={}, want_dev={device})",
                buf.ptr,
                buf.bytes,
                buf.device_id
            );
            Ok(())
        };
        check("x", x, rows * k * 2)?;
        check("suh", suh, k * 2)?;
        check("payload", payload, self.payload_bytes)?;
        check("scratch", scratch, self.scratch_bytes)?;
        check("output", output, rows * n * 2)?;
        let mut ptrs = Vec::with_capacity(6);
        ptrs.push(x.ptr);
        ptrs.push(suh.ptr);
        ptrs.push(payload.ptr);
        match (self.spec.has_bias, bias) {
            (true, Some(bias_buf)) => {
                check("bias", bias_buf, n * 2)?;
                ptrs.push(bias_buf.ptr);
            }
            (false, None) => {}
            (true, None) => bail!("fq6 vision program requires bias buffer"),
            (false, Some(_)) => bail!("fq6 vision no-bias program passed unexpected bias buffer"),
        }
        ptrs.push(scratch.ptr);
        ptrs.push(output.ptr);
        let scalars = [Scalar::I32(i32::try_from(rows)?), Scalar::I32(self.ctas)];
        // SAFETY: all pointers, byte extents, 16-byte alignments, device match, and row bounds validated above.
        unsafe { self.program.launch(&ptrs, &scalars, stream) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn mock_spec(want: Fitq2Fq6VisionSpec, max_rows: usize) -> ProgramSpec {
        let pointers = if want.has_bias {
            POINTERS_BIAS
        } else {
            POINTERS_NOBIAS
        }
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
        let scratch = scratch_bytes(max_rows, want.k, want.n, want.precision).unwrap();
        ProgramSpec {
            name: program_name(want),
            pointers,
            scalar_kinds: vec![b'i', b'i'],
            scratch: HashMap::from([("scratch".into(), scratch as u64)]),
            capacity_rows: max_rows as u32,
            geometry: serde_json::json!({
                "abi_version": 1,
                "kind": "fq6",
                "rot_in": want.rot_in,
                "rot_out": 1,
                "precision": want.precision,
                "input_features": want.k,
                "output_features": want.n,
                "max_rows": max_rows,
                "output_dtype": "bf16",
                "has_bias": want.has_bias,
            }),
        }
    }

    #[test]
    fn validate_spec_accepts_v41_shapes_and_rejects_abi_drift() -> Result<()> {
        for (k, n, max_rows, has_bias) in [
            (1024, 3072, 9216, true),
            (1024, 1024, 9216, true),
            (1024, 5632, 9216, false),
            (2816, 1024, 9216, false),
            (9216, 5120, 1024, true),
            (5120, 5120, 1024, true),
        ] {
            for precision in ["a8", "a16"] {
                let want = Fitq2Fq6VisionSpec {
                    k,
                    n,
                    rot_in: 128,
                    min_rows: max_rows,
                    precision,
                    has_bias,
                };
                let good = mock_spec(want, max_rows);
                let (cap, sb) = validate_spec(&good, want)?;
                assert_eq!(cap, max_rows);
                assert_eq!(sb, scratch_bytes(max_rows, k, n, precision)?);

                // Wrong abi_version fails closed.
                let mut bad = good.clone();
                bad.geometry["abi_version"] = serde_json::json!(2);
                assert!(validate_spec(&bad, want).is_err());

                // Wrong rot_out fails closed.
                let mut bad = good.clone();
                bad.geometry["rot_out"] = serde_json::json!(128);
                assert!(validate_spec(&bad, want).is_err());

                // Wrong scratch fails closed.
                let mut bad = good.clone();
                bad.scratch.insert("scratch".into(), (sb - 256) as u64);
                assert!(validate_spec(&bad, want).is_err());

                // Pointer order drift fails closed.
                let mut bad = good.clone();
                bad.pointers.swap(0, 1);
                assert!(validate_spec(&bad, want).is_err());

                // Bias mismatch fails closed.
                let flipped = Fitq2Fq6VisionSpec {
                    has_bias: !has_bias,
                    ..want
                };
                assert!(validate_spec(&good, flipped).is_err());

                // Capacity shortfall fails closed.
                let taller = Fitq2Fq6VisionSpec {
                    min_rows: max_rows + 1,
                    ..want
                };
                assert!(validate_spec(&good, taller).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn fallback_scan_fails_closed_on_unverified_candidates() -> Result<()> {
        let want = Fitq2Fq6VisionSpec {
            k: 1024,
            n: 3072,
            rot_in: 128,
            min_rows: 9216,
            precision: "a8",
            has_bias: true,
        };
        let canonical = program_name(want);
        let unrelated = mock_spec(
            Fitq2Fq6VisionSpec {
                k: 5120,
                n: 5120,
                ..want
            },
            1024,
        );
        // Missing match + broken candidate fails closed naming the failing candidate and error.
        let err = resolve_fallback_name(
            ["broken_vision_alias", "unrelated_program"],
            |name| match name {
                "broken_vision_alias" => {
                    Err(anyhow::anyhow!("unsupported SM count 120 in record ABI"))
                }
                _ => Ok(&unrelated),
            },
            want,
            &canonical,
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("broken_vision_alias"), "{msg}");
        assert!(msg.contains("unsupported SM count 120 in record ABI"), "{msg}");

        // Even when another candidate matches, an unverified lookup fails closed instead of
        // silently bypassing ambiguity checks.
        let matching = mock_spec(want, 9216);
        let err = resolve_fallback_name(
            ["broken_candidate", "valid_vision_alias"],
            |name| match name {
                "broken_candidate" => Err(anyhow::anyhow!("corrupt record ABI")),
                _ => Ok(&matching),
            },
            want,
            &canonical,
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("broken_candidate"), "{msg}");
        assert!(msg.contains("valid_vision_alias"), "{msg}");

        // When every candidate lookup succeeds and exactly one matches, fallback resolves cleanly.
        let chosen = resolve_fallback_name(
            ["unrelated_program", "valid_vision_alias"],
            |name| match name {
                "unrelated_program" => Ok(&unrelated),
                _ => Ok(&matching),
            },
            want,
            &canonical,
        )?;
        assert_eq!(chosen, "valid_vision_alias");
        Ok(())
    }

    #[test]
    fn validate_spec_with_f32_dtype_accepts_ling33_rot16_and_glm54_shapes() -> Result<()> {
        let shapes = [
            // Ling-3.3 qwen3_moe_vit + linear_proj (including rot_in=16 linear_fc2).
            (1152usize, 3456usize, 128usize, 4096usize),
            (1152, 1152, 128, 4096),
            (1152, 4304, 128, 4096),
            (4304, 1152, 16, 4096),
            (4608, 4096, 128, 4096),
            (4096, 4096, 128, 4096),
            // GLM-5.4 blocks + merger.
            (1024, 3072, 128, 4096),
            (1024, 4096, 128, 4096),
            (4096, 1024, 128, 4096),
            (6144, 6144, 128, 1024),
            (6144, 10240, 128, 1024),
            (10240, 6144, 128, 1024),
        ];
        for (k, n, rot_in, max_rows) in shapes {
            let want = Fitq2Fq6VisionSpec {
                k,
                n,
                rot_in,
                min_rows: max_rows,
                precision: "a8",
                has_bias: false,
            };
            let mut spec = mock_spec(want, max_rows);
            spec.name = program_name_with_dtype(want, "f32");
            spec.geometry["output_dtype"] = serde_json::json!("f32");
            let (cap, sb) = validate_spec_with_dtype(&spec, want, "f32")?;
            assert_eq!(cap, max_rows);
            assert_eq!(sb, scratch_bytes(max_rows, k, n, "a8")?);
            // BF16 validator rejects F32 output spec (fail-closed).
            assert!(validate_spec(&spec, want).is_err());
        }
        Ok(())
    }
}
