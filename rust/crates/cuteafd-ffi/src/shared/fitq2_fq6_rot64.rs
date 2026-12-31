//! Packed FITQ input-major fq6 with H128 ingress and H64 egress.
//! The payload is staged identically to the fq6 vision linear. Its F32 result
//! stays in scratch until the output butterfly and sign multiplication.
use super::{
    decode_step::LIVE_ROWS_POINTER,
    fitq2_vision,
    programs::{validate_typed_record_operands, BoundProgram, ProgramSpec, Programs, Scalar},
};
use crate::CuteafdDeviceBuffer as Buffer;
use anyhow::{ensure, Context, Result};
use serde_json::Value;
use std::ffi::c_void;

pub const DECODE_MAX_ROWS: usize = 448;
const POINTERS: &[&str] = &[
    "x",
    "payload",
    "suh",
    "svh",
    "scratch",
    "output",
    LIVE_ROWS_POINTER,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Decode,
    Prefill,
}

impl Phase {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Decode => "decode",
            Self::Prefill => "prefill",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fitq2Fq6Rot64Spec {
    pub k: usize,
    pub n: usize,
    pub phase: Phase,
    pub min_rows: usize,
    pub precision: &'static str,
    pub live_rows: bool,
}

impl Fitq2Fq6Rot64Spec {
    fn pointers(self) -> &'static [&'static str] {
        &POINTERS[..6 + usize::from(self.live_rows)]
    }
}

pub fn program_name(want: Fitq2Fq6Rot64Spec) -> String {
    let live = if want.live_rows { "_live" } else { "" };
    format!(
        "fitq2_fq6_rot64_{}_k{}_n{}_{}{live}",
        want.phase.as_str(),
        want.k,
        want.n,
        want.precision
    )
}

pub fn scratch_bytes(
    rows: usize,
    k: usize,
    n: usize,
    phase: Phase,
    precision: &str,
) -> Result<usize> {
    ensure!(
        k % 128 == 0
            && n % 64 == 0
            && k <= i32::MAX as usize
            && n <= i32::MAX as usize
            && rows <= i32::MAX as usize,
        "invalid fq6 H128/H64 geometry {rows}x{k}x{n}"
    );
    ensure!(
        phase != Phase::Decode || rows <= DECODE_MAX_ROWS,
        "invalid fq6 H64 decode mode"
    );
    let linear = fitq2_vision::scratch_bytes(rows, k, n, precision)?;
    // The adaptive prefill path caps split-K storage at 256 rows. Decode
    // keeps the same split count even for larger draft batches.
    let extra_rows = if phase == Phase::Decode && k >= 256 {
        rows.saturating_sub(256) * if k >= 512 { 4 } else { 2 }
    } else {
        0
    };
    (rows + extra_rows)
        .checked_mul(n)
        .and_then(|b| b.checked_mul(4))
        .and_then(|b| b.checked_add(linear))
        .context("fq6 H64 scratch overflow")
}

fn validate_geometry(g: &Value, rows: usize, want: Fitq2Fq6Rot64Spec) -> Result<usize> {
    ensure!(
        want.min_rows > 0
            && rows >= want.min_rows
            && g["abi_version"] == 1
            && g["kind"] == "fq6"
            && g["rot_in"] == 128
            && g["rot_out"] == 64
            && g["input_features"] == want.k
            && g["output_features"] == want.n
            && g["phase"] == want.phase.as_str()
            && g["precision"] == want.precision
            && g["max_rows"] == rows
            && g["exact_row_cap"] == rows
            && g["prerotated"] == false
            && g["output_dtype"] == "bf16"
            && g.get("live_rows")
                .map_or(!want.live_rows, |v| v == want.live_rows),
        "fq6 H64 geometry {g} differs from {want:?}"
    );
    scratch_bytes(rows, want.k, want.n, want.phase, want.precision)
}

pub fn validate_spec(spec: &ProgramSpec, want: Fitq2Fq6Rot64Spec) -> Result<(usize, usize)> {
    let rows = spec.capacity_rows as usize;
    let bytes = validate_geometry(&spec.geometry, rows, want)?;
    ensure!(
        spec.name == program_name(want)
            && spec.pointers == want.pointers()
            && spec.scalar_kinds == [b'i', b'i']
            && spec.scratch.len() == 1
            && spec.scratch.get("scratch") == Some(&(bytes as u64)),
        "{}: invalid fq6 H64 program ABI or scratch",
        spec.name
    );
    Ok((rows, bytes))
}

pub fn validate_manifest_entry(
    package: &Value,
    want: Fitq2Fq6Rot64Spec,
) -> Result<(String, usize, usize)> {
    let name = program_name(want);
    let mut matches = package["programs"]
        .as_array()
        .context("missing PROGRAMS.json programs")?
        .iter()
        .filter(|p| p["name"] == name);
    let entry = matches.next().with_context(|| format!("missing {name}"))?;
    ensure!(matches.next().is_none(), "duplicate {name}");
    let rows = usize::try_from(
        entry["capacity_rows"]
            .as_u64()
            .context("missing capacity_rows")?,
    )?;
    let bytes = validate_geometry(&entry["geometry"], rows, want)?;
    ensure!(
        entry["scratch_bytes_at_capacity"] == serde_json::json!({"scratch":bytes}),
        "{name}: invalid scratch"
    );
    let k = want.k;
    let n = want.n;
    let payload = fitq2_vision::payload_bytes(k, n)?;
    let ptrs: [(&str, &str, &str, &str); 7] = [
        ("x", "bfloat16", &format!("[rows,{k}]"), "in"),
        ("payload", "uint8", &format!("[{payload}]"), "in"),
        ("suh", "float16", &format!("[{k}]"), "in"),
        ("svh", "float16", &format!("[{n}]"), "in"),
        ("scratch", "uint8", &format!("[{bytes}]"), "scratch"),
        ("output", "bfloat16", &format!("[rows,{n}]"), "out"),
        (LIVE_ROWS_POINTER, "int32", "[1]", "in"),
    ];
    validate_typed_record_operands(
        &name,
        entry,
        &ptrs[..want.pointers().len()],
        &[("rows", "int32"), ("cta_limit", "int32")],
    )?;
    Ok((name, rows, bytes))
}

pub struct Fitq2Fq6Rot64Program<'a> {
    program: BoundProgram<'a>,
    spec: Fitq2Fq6Rot64Spec,
    max_rows: usize,
    scratch_bytes: usize,
    payload_bytes: usize,
    ctas: i32,
}

impl<'a> Fitq2Fq6Rot64Program<'a> {
    pub fn load(programs: &'a Programs<'a>, spec: Fitq2Fq6Rot64Spec) -> Result<Self> {
        let name = program_name(spec);
        let (max_rows, scratch_bytes) = validate_spec(programs.spec(&name)?, spec)?;
        let ctas = programs
            .library()
            .sm_count()?
            .checked_mul(4)
            .and_then(|v| i32::try_from(v).ok())
            .filter(|&v| v > 0)
            .context("invalid SM count")?;
        Ok(Self {
            program: programs.bound(&name, spec.pointers())?,
            spec,
            max_rows,
            scratch_bytes,
            payload_bytes: fitq2_vision::payload_bytes(spec.k, spec.n)?,
            ctas,
        })
    }

    pub fn scratch_bytes(&self) -> usize {
        self.scratch_bytes
    }
    pub fn max_rows(&self) -> usize {
        self.max_rows
    }

    /// # Safety
    /// All pointers must be valid on the current device and remain live through
    /// stream completion. Scratch and output must not overlap other operands.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        x: Buffer,
        payload: Buffer,
        suh: Buffer,
        svh: Buffer,
        scratch: Buffer,
        output: Buffer,
        live_rows_ptr: Option<*mut c_void>,
        rows: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            (1..=self.max_rows).contains(&rows),
            "invalid fq6 H64 rows {rows}"
        );
        let (k, n) = (self.spec.k, self.spec.n);
        for (label, b, need) in [
            ("x", x, rows * k * 2),
            ("payload", payload, self.payload_bytes),
            ("suh", suh, k * 2),
            ("svh", svh, n * 2),
            ("scratch", scratch, self.scratch_bytes),
            ("output", output, rows * n * 2),
        ] {
            ensure!(
                !b.ptr.is_null()
                    && b.ptr as usize % 16 == 0
                    && b.device_id == x.device_id
                    && b.bytes >= need,
                "invalid fq6 H64 {label} buffer, need {need} bytes"
            );
        }
        ensure!(
            live_rows_ptr.is_some() == self.spec.live_rows
                && live_rows_ptr.is_none_or(|p| !p.is_null() && p as usize % 4 == 0),
            "invalid fq6 H64 live_rows_ptr"
        );
        let ptrs = [
            x.ptr,
            payload.ptr,
            suh.ptr,
            svh.ptr,
            scratch.ptr,
            output.ptr,
            live_rows_ptr.unwrap_or_default(),
        ];
        let scalars = [Scalar::I32(i32::try_from(rows)?), Scalar::I32(self.ctas)];
        // SAFETY: checked extents and pointer ABI above. Caller guarantees lifetimes.
        unsafe {
            self.program
                .launch(&ptrs[..self.spec.pointers().len()], &scalars, stream)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn full_draft_capacity_keeps_four_partials_and_f32_egress() -> Result<()> {
        for rows in [1, 128, 256, 257, 448] {
            assert_eq!(
                scratch_bytes(rows, 3072, 576, Phase::Decode, "a16")?,
                rows * (3072 * 2 + (4 + 1) * 576 * 4)
            );
        }
        assert!(scratch_bytes(449, 3072, 576, Phase::Decode, "a16").is_err());
        assert!(scratch_bytes(449, 3072, 576, Phase::Decode, "a8").is_err());
        assert!(scratch_bytes(448, 3072, 560, Phase::Decode, "a16").is_err());
        assert_eq!(
            scratch_bytes(4096, 3072, 576, Phase::Prefill, "a8")?,
            4096 * (3072 + 24 * 4 + 576 * 4) + 256 * 4 * 576 * 4
        );
        Ok(())
    }

    #[test]
    fn decode_contract_rejects_wrong_rotation_live_form_and_short_workspace() -> Result<()> {
        let want = Fitq2Fq6Rot64Spec {
            k: 3072,
            n: 576,
            phase: Phase::Decode,
            min_rows: 448,
            precision: "a16",
            live_rows: true,
        };
        let mut spec = ProgramSpec {
            name: "fitq2_fq6_rot64_decode_k3072_n576_a16_live".into(),
            pointers: POINTERS.iter().map(|s| s.to_string()).collect(),
            scalar_kinds: vec![b'i', b'i'],
            scratch: [("scratch".into(), 7_913_472)].into(),
            capacity_rows: 448,
            geometry: json!({"abi_version":1,"kind":"fq6","rot_in":128,"rot_out":64,
                "input_features":3072,"output_features":576,"max_rows":448,"exact_row_cap":448,
                "phase":"decode","precision":"a16","output_dtype":"bf16","prerotated":false,"live_rows":true}),
        };
        validate_spec(&spec, want)?;
        spec.geometry["rot_out"] = json!(1);
        assert!(validate_spec(&spec, want).is_err());
        spec.geometry["rot_out"] = json!(64);
        spec.scratch.insert("scratch".into(), 7_913_471);
        assert!(validate_spec(&spec, want).is_err());
        spec.scratch.insert("scratch".into(), 7_913_472);
        spec.pointers.pop();
        assert!(validate_spec(&spec, want).is_err());
        Ok(())
    }

    #[test]
    fn exact_live_and_prefill_manifest_contracts() -> Result<()> {
        for (phase, precision, live_rows, capacity, bytes) in [
            (Phase::Decode, "a16", false, 448u32, 7_913_472u64),
            (Phase::Decode, "a16", true, 448, 7_913_472),
            (Phase::Decode, "a8", false, 448, 6_580_224),
            (Phase::Decode, "a8", true, 448, 6_580_224),
            (Phase::Prefill, "a16", false, 4096, 36_962_304),
            (Phase::Prefill, "a8", false, 4096, 24_772_608),
        ] {
            let want = Fitq2Fq6Rot64Spec {
                k: 3072,
                n: 576,
                phase,
                min_rows: capacity as usize,
                precision,
                live_rows,
            };
            let name = program_name(want);
            let mut geometry = json!({"abi_version":1,"kind":"fq6","rot_in":128,"rot_out":64,
                "input_features":3072,"output_features":576,"max_rows":capacity,"exact_row_cap":capacity,
                "phase":phase.as_str(),"precision":precision,"output_dtype":"bf16","prerotated":false});
            let scratch_shape = format!("[{bytes}]");
            let mut operands = vec![
                ("x", "bfloat16", "[rows,3072]", "in"),
                ("payload", "uint8", "[1329408]", "in"),
                ("suh", "float16", "[3072]", "in"),
                ("svh", "float16", "[576]", "in"),
                ("scratch", "uint8", scratch_shape.as_str(), "scratch"),
                ("output", "bfloat16", "[rows,576]", "out"),
            ];
            if live_rows {
                operands.push(("live_rows_ptr", "int32", "[1]", "in"));
                geometry["live_rows"] = json!(true);
            }
            let spec = ProgramSpec {
                name: name.clone(),
                pointers: operands.iter().map(|p| p.0.to_string()).collect(),
                scalar_kinds: vec![b'i', b'i'],
                scratch: [("scratch".into(), bytes)].into(),
                capacity_rows: capacity,
                geometry,
            };
            assert_eq!(
                validate_spec(&spec, want)?,
                (capacity as usize, bytes as usize)
            );
            let pointers: Vec<_> = operands
                .iter()
                .map(|(n, d, s, r)| json!({"name":n,"dtype":d,"shape":s,"role":r}))
                .collect();
            let entry = json!({"name":name,"capacity_rows":capacity,"geometry":spec.geometry,
                "scratch_bytes_at_capacity":spec.scratch,"pointers":pointers,
                "scalars":[{"name":"rows","type":"int32"},{"name":"cta_limit","type":"int32"}]});
            let package = json!({"programs":[entry]});
            assert_eq!(
                validate_manifest_entry(&package, want)?,
                (name, capacity as usize, bytes as usize)
            );
            assert!(validate_manifest_entry(&json!({"programs":[]}), want).is_err());
            assert!(validate_manifest_entry(&json!({"programs":[entry,entry]}), want).is_err());
            for (path, replacement) in [
                ("/pointers/0/dtype", json!("float16")),
                ("/pointers/1/shape", json!("[1769472]")),
                ("/pointers/4/role", json!("in")),
                ("/scratch_bytes_at_capacity/scratch", json!(bytes - 1)),
                ("/scalars/0/name", json!("cta_limit")),
                ("/geometry/rot_out", json!(1)),
            ] {
                let mut broken = package.clone();
                *broken["programs"][0].pointer_mut(path).unwrap() = replacement;
                assert!(validate_manifest_entry(&broken, want).is_err(), "{path}");
            }
        }
        Ok(())
    }
}
