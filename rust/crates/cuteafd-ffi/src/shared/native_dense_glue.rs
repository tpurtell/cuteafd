//! Typed bindings for the native MXFP8 quantizer and split-gate SwiGLU
//! companions beside `native_dense`.
use super::programs::{Program, ProgramSpec, Programs, Scalar};
use std::ffi::c_void;

#[derive(Debug, thiserror::Error)]
#[error("invalid native dense companion: {0}")]
pub struct GlueError(String);

type Result<T> = std::result::Result<T, GlueError>;

fn invalid(message: impl Into<String>) -> GlueError {
    GlueError(message.into())
}

/// A companion program's kind (the manifest's `op`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Mx8QuantBf16 { features: u32 },
    SwigluSplit { inter: u32 },
}

impl Op {
    fn contract(self) -> (Vec<(&'static str, &'static str, String, &'static str)>, &'static [&'static str]) {
        match self {
            Op::Mx8QuantBf16 { .. } => (vec![
                ("rotated_inputs", "int64", "[1]".into(), "in"),
                ("records", "uint8", "[record_bytes]".into(), "out")], &["rows", "rotation_id", "cta_limit"]),
            Op::SwigluSplit { inter } => (vec![
                ("gate", "bfloat16", format!("[rows,{inter}]"), "in"),
                ("up", "bfloat16", format!("[rows,{inter}]"), "in"),
                ("hidden", "bfloat16", format!("[rows,{inter}]"), "out")], &["rows"]),
        }
    }
}

fn u32_of(g: &serde_json::Value, key: &str) -> Result<u32> {
    g[key].as_u64().and_then(|v| u32::try_from(v).ok()).filter(|&v| v > 0)
        .ok_or_else(|| invalid(format!("geometry.{key}")))
}

/// The companion kind of manifest entry `entry` (`op` and geometry), or None
/// when it is not a companion (linears validate in `native_dense`).
pub fn op_of(entry: &serde_json::Value) -> Result<Option<Op>> {
    let g = &entry["geometry"];
    Ok(Some(match entry["op"].as_str() {
        Some("dense_mxfp8_quant") => {
            let features = u32_of(g, "input_features")?;
            if features % 128 != 0 || u64::from(features / 32) * 256 > (i32::MAX as u64) / 8
                || g["max_rows"] != 4096 || g["abi_version"] != 2 {
                return Err(invalid("MX8 quant geometry"));
            }
            if g["input_dtype"] == "bf16" && g["rotation_count"] == 1 {
                Op::Mx8QuantBf16 { features }
            } else {
                return Err(invalid("MX8 quant input dtype/rotation geometry"));
            }
        }
        Some("swiglu_split") => Op::SwigluSplit { inter: u32_of(g, "inter")? },
        _ => return Ok(None),
    }))
}

/// Validate a companion entry's pointer and scalar ABI against its kind.
pub fn validate_entry(spec: &ProgramSpec, entry: &serde_json::Value) -> Result<Op> {
    let op = op_of(entry)?.ok_or_else(|| invalid(format!("{}: not a native dense companion", spec.name)))?;
    let (mut pointers, scalars) = op.contract();
    let live_rows = spec.name.ends_with("_live");
    if live_rows {
        if !matches!(op, Op::SwigluSplit { .. }) {
            return Err(invalid(format!("{}: live_rows is only supported for SwigluSplit companions", spec.name)));
        }
        if spec.geometry["live_rows"].as_bool() != Some(true) {
            return Err(invalid(format!("{}: missing geometry.live_rows: true", spec.name)));
        }
        pointers.push(("live_rows_ptr", "int32", "[1]".into(), "in"));
    } else if spec.geometry.as_object().is_some_and(|o| o.get("live_rows").is_some_and(|v| v != false)) {
        return Err(invalid(format!("{}: non-live companion sets geometry.live_rows", spec.name)));
    }
    let listed = entry["pointers"].as_array().ok_or_else(|| invalid("pointer metadata"))?;
    if listed.len() != pointers.len() || !listed.iter().zip(&pointers).all(|(p, (name, dtype, shape, role))|
        p["name"].as_str() == Some(name) && p["dtype"].as_str() == Some(dtype)
            && p["shape"].as_str() == Some(shape.as_str()) && p["role"].as_str() == Some(role))
        || !spec.pointers.iter().map(String::as_str).eq(pointers.iter().map(|p| p.0)) {
        return Err(invalid(format!("{}: pointer name/dtype/shape/role", spec.name)));
    }
    let listed = entry["scalars"].as_array().ok_or_else(|| invalid("scalar metadata"))?;
    if listed.len() != scalars.len() || !listed.iter().zip(scalars).all(|(s, n)|
        s["name"].as_str() == Some(n) && s["type"].as_str() == Some("int32"))
        || spec.scalar_kinds != vec![b'i'; scalars.len()] || !spec.scratch.values().all(|&b| b == 0) {
        return Err(invalid(format!("{}: scalar ABI or scratch", spec.name)));
    }
    if spec.capacity_rows != 4096 {
        return Err(invalid(format!("{}: row capacity", spec.name)));
    }
    Ok(op)
}

/// A bound companion program (runtime CTA budget queried at bind).
pub struct Companion<'a> {
    program: Program<'a>,
    pub op: Op,
    cta_limit: i32,
}

impl<'a> Companion<'a> {
    pub fn bind(programs: &'a Programs<'a>, name: &str, op: Op) -> Result<Self> {
        let spec = programs.spec(name).map_err(|e| invalid(e.to_string()))?;
        let names: Vec<&str> = op.contract().0.iter().map(|p| p.0).collect();
        if !spec.pointers.iter().map(String::as_str).eq(names.iter().copied()) {
            return Err(invalid(format!("{name}: bound with another kind")));
        }
        let cta_limit = programs.library().sm_count().map_err(|e| invalid(e.to_string()))?
            .checked_mul(4).and_then(|n| i32::try_from(n).ok()).filter(|&n| n > 0)
            .ok_or_else(|| invalid("runtime SM count"))?;
        let program = programs.program(name, &names).map_err(|e| invalid(e.to_string()))?;
        Ok(Self { program, op, cta_limit })
    }

    /// # Safety
    /// `pointers` are device buffers of the kind's contract (in its pointer
    /// order) on the bound device, live through stream completion; `rows` live rows.
    pub unsafe fn launch(&self, pointers: &[*mut c_void], rows: u32, _c0: u32, stream: *mut c_void) -> Result<()> {
        let (contract, scalar_names) = self.op.contract();
        if pointers.len() != contract.len() || pointers.iter().any(|p| p.is_null()) {
            return Err(invalid("companion storage"));
        }
        if rows == 0 || rows > 4096 {
            return Err(invalid("companion rows outside compiled capacity"));
        }
        let scalars: Vec<Scalar> = scalar_names.iter().map(|&name| Scalar::I32(match name {
            "rows" => rows as i32, "cta_limit" => self.cta_limit, _ => 0 })).collect();
        // SAFETY: the caller's contract; pointer order and scalar types are the validated ABI.
        unsafe { self.program.launch(pointers, &scalars, stream) }.map_err(|e| invalid(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn entry(op: &str, geometry: serde_json::Value, pointers: serde_json::Value, scalars: &[&str]) -> serde_json::Value {
        json!({"op": op, "geometry": geometry, "pointers": pointers,
            "scalars": scalars.iter().map(|n| json!({"name": n, "type": "int32"})).collect::<Vec<_>>()})
    }

    fn spec(name: &str, e: &serde_json::Value, capacity: u32) -> ProgramSpec {
        ProgramSpec { name: name.into(), pointers: e["pointers"].as_array().unwrap().iter()
            .map(|p| p["name"].as_str().unwrap().into()).collect(),
            scalar_kinds: vec![b'i'; e["scalars"].as_array().unwrap().len()], scratch: Default::default(),
            capacity_rows: capacity, geometry: e["geometry"].clone() }
    }

    #[test]
    fn native_bf16_mx8_quant_has_one_unrotated_input() {
        let quant = entry("dense_mxfp8_quant",
            json!({"input_features":6144,"input_dtype":"bf16","rotation_count":1,
                "max_rows":4096,"abi_version":2}),
            json!([{"name":"rotated_inputs","dtype":"int64","shape":"[1]","role":"in"},
                {"name":"records","dtype":"uint8","shape":"[record_bytes]","role":"out"}]),
            &["rows", "rotation_id", "cta_limit"]);
        for features in [512, 3072, 6144, 8192, 12288] {
            let mut candidate = quant.clone();
            candidate["geometry"]["input_features"] = json!(features);
            assert_eq!(validate_entry(&spec("q", &candidate, 4096), &candidate).unwrap(),
                Op::Mx8QuantBf16 { features });
        }
        for (field, value) in [("input_features", json!(129)), ("input_features", json!(33554432)),
            ("input_dtype", json!("f16")), ("rotation_count", json!(4)),
            ("max_rows", json!(64)), ("abi_version", json!(1)), ("abi_version", json!(null))] {
            let mut bad = quant.clone();
            bad["geometry"][field] = value;
            assert!(validate_entry(&spec("q", &bad, 4096), &bad).is_err(), "{field}");
        }
        for (pointer, field, value) in [(0, "shape", "[4]"), (1, "name", "partial"),
            (1, "dtype", "float32"), (1, "shape", "[0]"), (1, "role", "scratch")] {
            let mut bad = quant.clone();
            bad["pointers"][pointer][field] = json!(value);
            assert!(validate_entry(&spec("q", &quant, 4096), &bad).is_err(), "{pointer}/{field}");
        }
        let mut bad = spec("q", &quant, 4096);
        bad.pointers.swap(0, 1);
        assert!(validate_entry(&bad, &quant).is_err(), "pointer order");
        let mut bad = spec("q", &quant, 4096);
        bad.scalar_kinds[0] = b'l';
        assert!(validate_entry(&bad, &quant).is_err(), "scalar kind");
        let mut bad = spec("q", &quant, 4096);
        bad.scalar_kinds.pop();
        assert!(validate_entry(&bad, &quant).is_err(), "scalar count");
        let mut bad = quant.clone();
        bad["scalars"][1]["name"] = json!("c0");
        assert!(validate_entry(&spec("q", &bad, 4096), &bad).is_err(), "scalar name");
        let mut bad = quant.clone();
        bad["scalars"][0]["type"] = json!("int64");
        assert!(validate_entry(&spec("q", &bad, 4096), &bad).is_err(), "scalar type");
        let mut bad = spec("q", &quant, 4096);
        bad.scratch.insert("records".into(), 1);
        assert!(validate_entry(&bad, &quant).is_err(), "nonzero scratch");
        assert!(validate_entry(&spec("q", &quant, 64), &quant).is_err(), "capacity_rows");
        assert!(op_of(&json!({"op": "trellis_linear"})).unwrap().is_none());
    }
}
