//! Receipt-bound qwen4moe:fp8 expert programs. Each object has one static rank geometry.
use crate::programs::{Program, Programs, Scalar};
use anyhow::{ensure, Context, Result};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use serde_json::{json, Value};
use std::{collections::BTreeMap, ffi::c_void};

const PREFIX: &str = "qwen4moe_fp8_";
const POINTERS: [&str; 12] = [
    "x",
    "ids",
    "weights",
    "first_unit",
    "gate",
    "gate_scale",
    "up",
    "up_scale",
    "down",
    "down_scale",
    "out",
    "scratch",
];

/// The compact physical unit dimension comes from the selected rank object.
pub fn receipt_pointers(n: usize) -> Value {
    let weight = format!("[{n},128,2048]");
    let scale = format!("[{n},1,16]");
    json!([
        ["x", "bfloat16", "[rows,2048]", "in"],
        ["ids", "int32", "[rows,8]", "in"],
        ["weights", "bfloat16", "[rows,8]", "in"],
        ["first_unit", "int16", "[256]", "in"],
        ["gate", "float8_e4m3fn", weight, "in"],
        ["gate_scale", "float32", scale, "in"],
        ["up", "float8_e4m3fn", weight, "in"],
        ["up_scale", "float32", scale, "in"],
        ["down", "float8_e4m3fn", format!("[{n},2048,128]"), "in"],
        ["down_scale", "float32", format!("[{n},16,1]"), "in"],
        ["out", "bfloat16", "[rows,2048]", "out"],
        ["scratch", "uint8", "[scratch_bytes]", "scratch"]
    ])
}

fn manifest_pointers(n: usize) -> Value {
    let abi = receipt_pointers(n);
    Value::Array(
        abi.as_array().unwrap().iter().map(|p| json!({"name":p[0],"dtype":p[1],"shape":p[2],"role":p[3]})).collect(),
    )
}

fn digest(value: &str) -> Result<[u8; 32]> {
    ensure!(
        value.len() == 64 && value.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
        "expected canonical SHA-256"
    );
    let mut bytes = [0; 32];
    for (i, byte) in bytes.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&value[2 * i..2 * i + 2], 16)?;
    }
    Ok(bytes)
}

#[derive(Debug)]
pub struct Declaration {
    name: String,
    geometry: Value,
    capacity: u32,
    owned: usize,
    scratch: u64,
}

impl Declaration {
    /// Construct from a loader-verified physical object and its original receipt.
    pub fn from_receipt(
        arch: u32,
        geometry: &Value,
        receipt_sha: &str,
        object_sha: &str,
        scratch: u64,
    ) -> Result<Self> {
        let name = format!("{PREFIX}{}", URL_SAFE_NO_PAD.encode(digest(receipt_sha)?));
        digest(object_sha)?;
        let capacity = u32::try_from(geometry["max_rows"].as_u64().context("max_rows")?)?;
        let owned = usize::try_from(geometry["owned_units"].as_u64().context("owned_units")?)?;
        let units = geometry["units_per_expert"].as_u64().context("units_per_expert")? as usize;
        ensure!(
            matches!(arch, 120 | 121)
                && (1..=i32::MAX as u32).contains(&capacity)
                && (1..=1024).contains(&owned)
                && matches!(units, 1 | 2 | 4)
                && owned % units == 0
                && owned / units <= 256
                && geometry["recipe"] == "qwen4moe:fp8"
                && geometry["hidden"] == 2048
                && geometry["intermediate"] == 512
                && geometry["experts"] == 256
                && geometry["top_k"] == 8
                && geometry["tile_m"] == 16
                && geometry["unit_order"] == "ascending_expert_then_logical_unit"
                && geometry["activation"] == "dynamic_e4m3_f32_k128"
                && geometry["weight_scale"] == "f32_128x128"
                && geometry["wire"] == "bf16"
                && scratch > 0,
            "invalid Qwen4 MoE rank geometry"
        );
        let regions: BTreeMap<String, [u64; 2]> = serde_json::from_value(geometry["scratch_regions"].clone())?;
        let mut spans: Vec<_> = regions.into_values().collect();
        spans.sort_unstable();
        let mut end = 0;
        for [start, length] in spans {
            ensure!(length > 0 && start >= end, "overlapping or empty Qwen4 MoE scratch region");
            end = start.checked_add(length).context("Qwen4 MoE scratch region overflow")?;
        }
        ensure!(end == scratch, "Qwen4 MoE scratch differs from receipt regions");
        let geometry = json!({"arch":arch, "receipt_sha256":receipt_sha, "object_sha256":object_sha,
            "rank_geometry":geometry});
        Ok(Self { name, geometry, capacity, owned, scratch })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn record(&self) -> Value {
        json!({"name":self.name,"family":"qwen4moe","op":"routed_w8a8","geometry":self.geometry,
            "capacity_rows":self.capacity,"scratch_bytes_at_capacity":{"scratch":self.scratch},
            "pointers":manifest_pointers(self.owned),"scalars":[{"name":"rows","type":"int32"}]})
    }

    /// Check the linked table and its attached record before loading any module.
    pub fn bind<'a>(&self, programs: &'a Programs<'_>) -> Result<ExpertProgram<'a>> {
        let spec = programs.spec(&self.name)?;
        ensure!(
            spec.name == self.name
                && ["arch", "receipt_sha256", "object_sha256"].iter().all(|k| spec.geometry[*k] == self.geometry[*k])
                && self.geometry["rank_geometry"].as_object().is_some_and(|keys| keys
                    .iter()
                    .all(|(key, value)| spec.geometry["rank_geometry"].get(key) == Some(value)))
                && spec.capacity_rows == self.capacity
                && spec.scratch.len() == 1
                && spec.scratch.get("scratch") == Some(&self.scratch)
                && spec.scalar_kinds == b"i"
                && spec.pointers == POINTERS,
            "Qwen4 MoE receipt differs from the linked program"
        );
        Ok(ExpertProgram { program: programs.program(&self.name, &POINTERS)?, capacity: self.capacity })
    }
}

/// The one linked routed program compiled for a static rank geometry, with its scratch
/// extent. Table records were validated when the manifest was attached, and the binding
/// re-checks the selected record against its own receipt identity.
pub fn select<'a>(
    programs: &'a Programs<'_>,
    arch: u32,
    capacity: u32,
    units: usize,
    owned: usize,
) -> Result<(ExpertProgram<'a>, u64)> {
    let mut found = None;
    for name in programs.names().filter(|name| name.starts_with(PREFIX)) {
        let spec = programs.spec(name)?;
        let rank = &spec.geometry["rank_geometry"];
        if spec.geometry["arch"] == arch
            && rank["max_rows"] == capacity
            && rank["units_per_expert"] == units
            && rank["owned_units"] == owned
        {
            ensure!(found.replace(spec).is_none(), "ambiguous linked Qwen4 MoE rank geometry");
        }
    }
    let spec = found.with_context(|| {
        format!("no linked Qwen4 MoE program for SM{arch} capacity {capacity}, {units} units per expert, {owned} owned units")
    })?;
    let scratch = spec.scratch.get("scratch").copied().context("Qwen4 MoE scratch")?;
    let g = &spec.geometry;
    let declaration = Declaration::from_receipt(
        arch,
        &g["rank_geometry"],
        g["receipt_sha256"].as_str().context("Qwen4 MoE receipt identity")?,
        g["object_sha256"].as_str().context("Qwen4 MoE object identity")?,
        scratch,
    )?;
    Ok((declaration.bind(programs)?, scratch))
}

pub(crate) fn validate_record_entry(name: &str, entry: &Value) -> Result<()> {
    if !name.starts_with(PREFIX) {
        return Ok(());
    }
    let g = &entry["geometry"];
    let d = Declaration::from_receipt(
        u32::try_from(g["arch"].as_u64().context("Qwen4 MoE SM")?)?,
        &g["rank_geometry"],
        g["receipt_sha256"].as_str().context("Qwen4 MoE receipt identity")?,
        g["object_sha256"].as_str().context("Qwen4 MoE object identity")?,
        entry["scratch_bytes_at_capacity"]["scratch"].as_u64().context("Qwen4 MoE scratch")?,
    )?;
    let expected = d.record();
    for key in ["name", "family", "op", "capacity_rows", "scratch_bytes_at_capacity"] {
        ensure!(entry[key] == expected[key], "{name}: inconsistent Qwen4 MoE {key}");
    }
    let pointers = entry["pointers"].as_array().context("Qwen4 MoE pointers")?;
    ensure!(
        pointers.len() == POINTERS.len()
            && pointers.iter().zip(expected["pointers"].as_array().unwrap()).all(|(p, want)| [
                "name", "dtype", "shape", "role"
            ]
            .iter()
            .all(|key| p[*key] == want[*key])),
        "{name}: inconsistent Qwen4 MoE pointer ABI"
    );
    let scalars = entry["scalars"].as_array().context("Qwen4 MoE scalars")?;
    ensure!(
        scalars.len() == 1 && scalars[0]["name"] == "rows" && scalars[0]["type"] == "int32",
        "{name}: inconsistent Qwen4 MoE scalar ABI"
    );
    ensure!(entry.get("card_plans").is_none(), "{name}: expected one static geometry");
    Ok(())
}

pub struct ExpertProgram<'a> {
    program: Program<'a>,
    capacity: u32,
}

pub struct Operands {
    pub x: *const u16,
    pub ids: *const i32,
    pub weights: *const u16,
    pub first_unit: *const i16,
    pub gate: *const u8,
    pub gate_scale: *const f32,
    pub up: *const u8,
    pub up_scale: *const f32,
    pub down: *const u8,
    pub down_scale: *const f32,
    pub out: *mut u16,
    pub scratch: *mut u8,
}

impl ExpertProgram<'_> {
    /// # Safety
    /// All buffers must match the selected receipt's physical shapes and device, and remain live
    /// through completion on `stream`. X, gate/up/down, out and scratch require 16-byte alignment.
    /// Other operands require natural alignment. Supply the bound rank's first-unit lookup, valid
    /// global IDs or -1, exclusive output and scratch, and the receipt's full scratch extent.
    pub unsafe fn launch(&self, operands: &Operands, rows: i32, stream: *mut c_void) -> Result<()> {
        ensure!(rows > 0 && rows as u32 <= self.capacity, "Qwen4 MoE rows outside static capacity");
        let p = operands;
        let ptrs = [
            p.x.cast_mut().cast(),
            p.ids.cast_mut().cast(),
            p.weights.cast_mut().cast(),
            p.first_unit.cast_mut().cast(),
            p.gate.cast_mut().cast(),
            p.gate_scale.cast_mut().cast(),
            p.up.cast_mut().cast(),
            p.up_scale.cast_mut().cast(),
            p.down.cast_mut().cast(),
            p.down_scale.cast_mut().cast(),
            p.out.cast(),
            p.scratch.cast(),
        ];
        // SAFETY: the caller supplies the ordered device buffers and stream described above.
        unsafe { self.program.launch(&ptrs, &[Scalar::I32(rows)], stream) }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn published_glm_records_remain_byte_identical() {
        let mut published: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/glm_stage_programs_sm120.json")).unwrap();
        let records = published["programs"].as_array_mut().unwrap();
        assert!(!records.is_empty());
        for record in records {
            let original = serde_json::to_vec(record).unwrap();
            super::validate_record_entry(record["name"].as_str().unwrap(), record).unwrap();
            assert_eq!(original, serde_json::to_vec(record).unwrap());
        }
    }
}
