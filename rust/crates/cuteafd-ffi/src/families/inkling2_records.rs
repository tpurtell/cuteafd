//! Raw compiler contracts for integer records and scaled FP8 rings on both Inkling targets.
use anyhow::{ensure, Context, Result};
use cuteafd_core::{BmsPageLayout, GqaBmsKvLayout, GqaRowIntKvLayout,
    KV_BMS_BLOCK_ROWS, KV_BMS_PAGE_VERSION, KV_BMS_SEAL_ROWS};
use serde_json::Value;

pub fn validate_entry(name: &str, entry: &Value) -> Result<()> {
    // A zero-waste `{exact}_live` twin (#650) keeps its exact program's whole integer record
    // contract plus one trailing `live_rows_ptr` and `geometry.live_rows == true`: validate it
    // as that exact program, never by parsing `_live` as part of the name. The pointer's dtype
    // and role are the shared twin contract (`validate_live_twin`, checked at bind).
    if let Some(exact) = name.strip_suffix("_live").filter(|_| name.starts_with("inkling2_")) {
        let mut base = entry.clone();
        let last = base["pointers"].as_array_mut().and_then(Vec::pop)
            .with_context(|| format!("{name}: live twin has no pointers"))?;
        ensure!(last["name"] == crate::LIVE_ROWS_POINTER, "{name}: live twin lacks its trailing live_rows_ptr");
        ensure!(base["geometry"].as_object_mut().and_then(|geometry| geometry.remove("live_rows"))
            == Some(Value::Bool(true)), "{name}: live twin geometry lacks live_rows: true");
        base["name"] = exact.into();
        return validate_entry(exact, &base).with_context(|| format!("{name}: live twin of {exact}"));
    }
    let (core, mini) = if let Some(op) = name.strip_prefix("inkling2_mini_") {
        (op, true)
    } else if let Some(op) = name.strip_prefix("inkling2_") {
        (op, false)
    } else {
        return Ok(());
    };
    let (core, parts) = core.strip_suffix("_tp2").map_or((core, 1), |op| (op, 2));
    if let Some(layout) = [GqaBmsKvLayout::I4mr, GqaBmsKvLayout::I8I4mr,
        GqaBmsKvLayout::I4m, GqaBmsKvLayout::I8I4m].into_iter().find(|layout| {
        let tag = layout.program_tag();
        core.strip_prefix("kv_pack_").is_some_and(|s| s.starts_with(&format!("{tag}_")))
        || ["global_attention_prefill_", "global_attention_decode_",
            "local_attention_prefill_", "local_attention_decode_"].iter().any(|prefix|
                core.strip_prefix(prefix).is_some_and(|s| s.starts_with(&format!("{tag}_"))))
        || ["bms_seal_kv_", "bms_seal_from_kv_"].iter().any(|prefix|
            core.strip_prefix(prefix) == Some(tag))
    }) {
        return validate_bms_entry(name, entry, core, mini, parts, layout);
    }
    let writer = core.starts_with("kv_pack_");
    let local = core.starts_with("local_attention_");
    let (tag, detail) = if let Some((tag, precision)) = core.strip_prefix("kv_pack_")
        .and_then(|s| s.strip_suffix("_v2")).and_then(|s| s.rsplit_once('_')) {
        (tag, precision)
    } else if let Some((route_tag, capacity)) = core.strip_prefix("global_attention_")
        .or_else(|| core.strip_prefix("local_attention_")).and_then(|s| s.split_once("_v2_m")) {
        let Some((_, tag)) = route_tag.split_once('_') else { return Ok(()); };
        (tag, capacity)
    } else {
        return Ok(());
    };
    let kv_heads = 8 / parts;
    let heads = if mini { 24 } else { 48 } / parts;
    // The existing FP8 packers serve both global pages and local rings.
    // Only local readers have the ring ABI. Global FP8 attention retains its own contract.
    let fp8 = tag == "fp8" && (writer || local);
    let (label, record, scale_offset) = if fp8 {
        let layout = cuteafd_core::GqaRowKvLayout::Fp8;
        ensure!(entry["name"] == name && (!mini || parts == 1),
            "{name}: FP8 export name or head partition differs");
        ("fp8", layout.record_bytes(kv_heads, 128), layout.payload_bytes(kv_heads, 128))
    } else if let Some(format) = GqaRowIntKvLayout::ALL.into_iter().find(|f| f.program_tag() == tag) {
        (format.label(), format.record_bytes(kv_heads, 128, 128), 0)
    } else {
        return Ok(());
    };
    let geometry = &entry["geometry"];
    ensure!(entry["family"] == if mini { "inkling2_mini" } else { "inkling2" }
        && geometry["cache_abi"] == 2 && geometry["kv_format"] == label
        && geometry["record_bytes"] == record && geometry["scale_offset"] == scale_offset,
        "{name}: cache family, format or byte layout differs");
    let query = format!("[rows,{heads},128]");
    let kv = format!("[rows,{kv_heads},128]");
    let cache = format!("[slots,{record}]");
    let page = format!("[pages*64,{record} bytes]");
    let step = format!("[rows,{record}]");
    let ring = format!("[rings*1088,{record}]");
    let relative = format!("[rows,{heads},1024]");
    let sinks = format!("[rows,{heads}]");
    let pointers: &[(&str, &str, &str, &str)] = if writer {
        let dtype = match detail { "f32" => "float32", "bf16" => "bfloat16", _ => anyhow::bail!("{name}: invalid pack precision") };
        ensure!(entry["op"] == "kv_pack" && entry["capacity_rows"] == 4096 && geometry["max_rows"] == 4096
            && geometry["heads"] == kv_heads && geometry["dim"] == 128 && geometry["input_dtype"] == format!("torch.{dtype}"),
            "{name}: pack geometry or precision differs");
        if fp8 {
            let params = &entry["params"];
            ensure!(params["input_dtype"] == dtype && params["kv_format"] == label && params["max_rows"] == 4096
                && entry["scratch_bytes_at_capacity"].as_object().is_some_and(|s| s.is_empty()),
                "{name}: FP8 pack parameters or scratch differ");
        }
        &[("k",dtype,&kv,"in"), ("v",dtype,&kv,"in"), ("slots","int64","[rows]","in"), ("cache","uint8",&cache,"inout")]
    } else {
        let capacity: usize = detail.parse().with_context(|| format!("{name}: invalid attention capacity suffix"))?;
        let prefill = core.contains("_attention_prefill_");
        ensure!(entry["op"] == "attention" && entry["capacity_rows"] == capacity && geometry["max_rows"] == capacity
            && geometry["kind"] == if local { "local" } else { "global" }
            && geometry["route"] == if prefill { "prefill" } else { "decode" }
            && geometry["heads"] == heads && geometry["kv_heads"] == kv_heads && geometry["head_dim"] == 128
            && geometry["page_rows"] == 64 && geometry["ring_rows"] == 1088,
            "{name}: attention geometry or capacity differs");
        if fp8 {
            let params = &entry["params"];
            let route = if prefill { "prefill" } else { "decode" };
            ensure!(core == format!("local_attention_{route}_fp8_v2_m{capacity}")
                && matches!((prefill, capacity), (true, 4096) | (false, 64 | 128))
                && params["kind"] == "local" && params["route"] == route
                && params["max_rows"] == capacity && params["kv_format"] == label
                && geometry["record_elems"] == scale_offset
                && geometry["window"] == 1024 && geometry["extent"] == 1024
                && geometry["sinks"] == "per_row_head" && geometry["max_splits"] == 1
                && geometry["split_chunk"] == 0 && geometry["runtime_sm_count"] == false
                && geometry["rows_per_cta"] == if !prefill { 1 } else if mini { 21 } else { 10 }
                && entry["scratch_bytes_at_capacity"] == serde_json::json!({"scratch": 1024}),
                "{name}: FP8 ring route, geometry or scratch differs");
        }
        if local {
            &[("q","bfloat16",&query,"in"), ("kv_step","uint8",&step,"in"), ("ring","uint8",&ring,"inout"),
              ("positions","int64","[rows]","in"), ("ring_slots","int64","[rows]","in"), ("seq_first","int32","[rows]","in"),
              ("tile_rows","int32","[tiles]","in"), ("rel","bfloat16",&relative,"in"), ("sinks","float32",&sinks,"in"),
              ("out","bfloat16",&query,"out"), ("scratch","uint8","[attention_scratch_bytes]","scratch")]
        } else {
            &[("q","bfloat16",&query,"in"), ("kv_cache","uint8",&page,"in"), ("positions","int64","[rows]","in"),
              ("page_table","int32","[tables,table_stride]","in"), ("table_indices","int32","[rows]","in"),
              ("seq_first","int32","[rows]","in"), ("tile_rows","int32","[tiles]","in"), ("rel","bfloat16",&relative,"in"),
              ("sinks","float32",&sinks,"in"), ("out","bfloat16",&query,"out"), ("scratch","uint8","[attention_scratch_bytes]","scratch")]
        }
    };
    let scalars: &[&str] = if writer { &["rows"] } else if local { &["rows","tiles"] } else { &["rows","table_stride","tiles"] };
    crate::programs::validate_integer_record_operands(name, entry, pointers, scalars)
}


/// Geometry shared by the native BMS writer, reader and both sealing routes.
/// The sealers are separate ABIs; they do not accept a packed seal list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BmsGeometry {
    pub page: BmsPageLayout,
    pub channels: usize,
    pub kv_heads: usize,
    pub heads: usize,
}

impl BmsGeometry {
    pub fn new(mini: bool, parts: usize, layout: GqaBmsKvLayout) -> Result<Self> {
        ensure!(parts == 1 || (!mini && parts == 2), "Inkling BMS requires Small head TP1/TP2 or Mini TP1");
        ensure!(matches!(layout, GqaBmsKvLayout::I4m | GqaBmsKvLayout::I8I4m),
            "Inkling BMS does not export rotated RHT formats");
        let kv_heads = 8 / parts;
        let heads = (if mini { 24 } else { 48 }) / parts;
        Ok(Self { page: BmsPageLayout::gqa_rows(layout, kv_heads, 128, 128, KV_BMS_SEAL_ROWS),
            channels: layout.channels(kv_heads, 128, 128), kv_heads, heads })
    }

    /// Two 128-row queues of 8 splits plus a half-stripe of 32 splits.
    /// The queue headers and panel decision round up to 9 KiB. Partial
    /// vectors and log-sum-exp values reuse the same slots across waves.
    pub fn prefill_scratch(self) -> usize {
        9 * 1024 + 4096 * self.heads * (128 * 4 + 4)
    }

    pub fn validate_split_prefill(geometry: &Value) -> Result<()> {
        ensure!(geometry["split_prefill"] == true && geometry["split_window_rows"] == 128
            && geometry["split_parallel_stripes"] == 2 && geometry["runtime_sm_count"] == true
            && geometry["max_splits"] == 32 && geometry["split_chunk"] == 512,
            "Inkling BMS split prefill plan differs");
        Ok(())
    }

    pub fn attention_scratch(self, route: &str, capacity: usize) -> Result<u64> {
        match (route, capacity) {
            ("decode", 64 | 128) => Ok((capacity * 32 * self.heads * (128 * 4 + 4)) as u64),
            ("prefill", 4096) => Ok(self.prefill_scratch() as u64),
            _ => anyhow::bail!("Inkling BMS reader scratch capacity differs"),
        }
    }

    pub fn validate(self, layout: GqaBmsKvLayout, geometry: &Value) -> Result<()> {
        ensure!(geometry["kv_format"] == layout.label() && geometry["kv_cache"] == layout.label()
            && geometry["bms_version"] == KV_BMS_PAGE_VERSION
            && geometry["kv_bms_page_version"] == KV_BMS_PAGE_VERSION
            && geometry["page_rows"] == self.page.rows && geometry["record_bytes"] == self.page.record
            && geometry["header_bytes"] == self.page.header && geometry["page_stride_bytes"] == self.page.stride()
            && geometry["staging_channels"] == self.channels && geometry["staging_row_bytes"] == 2*self.channels,
            "Inkling BMS format, physical page or staging geometry differs");
        Ok(())
    }
}

fn validate_bms_entry(name: &str, entry: &Value, core: &str, mini: bool, parts: usize,
    layout: GqaBmsKvLayout) -> Result<()> {
    let g = BmsGeometry::new(mini, parts, layout)?;
    let geometry = &entry["geometry"];
    ensure!(entry["family"] == if mini { "inkling2_mini" } else { "inkling2" },
        "{name}: BMS family differs");
    g.validate(layout, geometry)?;
    let tag = layout.program_tag();
    let cache = format!("[pages,{}]", g.page.stride());
    let kv = format!("[rows,{},128]", g.kv_heads);
    let q = format!("[rows,{},128]", g.heads);
    let rel = format!("[rows,{},1024]", g.heads);
    let sinks = format!("[rows,{}]", g.heads);
    let staging = format!("[staging_slots,64,{}]", g.channels);
    let launch = format!("[rows,{}]", g.channels);
    let pointers: Vec<(&str, &str, &str, &str)>;
    let scalars: &[(&str, &str)];
    if let Some(precision) = core.strip_prefix(&format!("kv_pack_{tag}_")).and_then(|s| s.strip_suffix("_v2")) {
        let dtype = match precision { "bf16" => "bfloat16", "f32" => "float32", _ => anyhow::bail!("{name}: unknown BMS writer precision") };
        ensure!(entry["op"] == "kv_pack" && entry["capacity_rows"] == 4096 && geometry["max_rows"] == 4096
            && geometry["cache_abi"] == 2 && geometry["scale_offset"] == 0
            && geometry["heads"] == g.kv_heads && geometry["dim"] == 128
            && geometry["input_dtype"] == format!("torch.{dtype}"),
            "{name}: BMS writer geometry or precision differs");
        pointers = vec![("k",dtype,&kv,"in"), ("v",dtype,&kv,"in"), ("slots","int64","[rows]","in"),
            ("cache","uint8",&cache,"inout"), ("staging","bfloat16",&staging,"inout"),
            ("staging_slots","int32","[rows]","in"), ("launch_rows","bfloat16",&launch,"out")];
        scalars = &[("rows","int32"), ("staging_slot_stride","int64"), ("launch_rows_stride","int64")];
    } else if let Some((route, capacity)) = core.strip_prefix("global_attention_")
        .and_then(|s| s.split_once(&format!("_{tag}_v2_m"))) {
        let capacity: usize = capacity.parse().context("Inkling BMS reader capacity")?;
        ensure!(match route { "prefill" => capacity == 4096, "decode" => matches!(capacity,64|128), _ => false },
            "{name}: unsupported BMS reader route/capacity");
        let decode = route == "decode";
        if !decode {
            BmsGeometry::validate_split_prefill(geometry)?;
            ensure!(entry["params"]["split_prefill"] == true, "{name}: missing split prefill parameter");
        }
        ensure!(entry["op"] == "attention" && entry["capacity_rows"] == capacity && geometry["max_rows"] == capacity
            && geometry["kind"] == "global" && geometry["route"] == route && geometry["cache_abi"] == 2
            && geometry["scale_offset"] == 0 && geometry["heads"] == g.heads
            && geometry["kv_heads"] == g.kv_heads && geometry["head_dim"] == 128
            && geometry["record_elems"] == 2*g.kv_heads*128 && geometry["ring_rows"] == 1088
            && geometry["extent"] == 1024 && geometry["window"] == 0 && geometry["sinks"] == "per_row_head"
            && geometry["runtime_sm_count"] == true
            && geometry["max_splits"] == 32
            && geometry["split_chunk"] == 512
            && geometry["rows_per_cta"] == if decode { 1 } else if mini { 21 } else { 10 },
            "{name}: BMS biased-sink reader geometry/capacity differs");
        let scratch = entry["scratch_bytes_at_capacity"].as_object().context("Inkling BMS reader scratch manifest")?;
        ensure!(scratch.len() == 1 && scratch.get("scratch").and_then(Value::as_u64) == Some(g.attention_scratch(route, capacity)?),
            "{name}: BMS reader scratch bytes differ from native split plan");
        pointers = vec![("q","bfloat16",&q,"in"), ("kv_cache","uint8",&cache,"in"), ("positions","int64","[rows]","in"),
            ("page_table","int32","[tables,table_stride]","in"), ("table_indices","int32","[rows]","in"),
            ("seq_first","int32","[rows]","in"), ("tile_rows","int32","[tiles]","in"), ("rel","bfloat16",&rel,"in"),
            ("sinks","float32",&sinks,"in"), ("out","bfloat16",&q,"out"), ("scratch","uint8","[attention_scratch_bytes]","scratch")];
        // The native table appends cudaDevAttr SM count for both split routes.
        scalars = &[("rows","int32"), ("table_stride","int32"), ("tiles","int32")];
    } else {
        let from_rows = core == format!("bms_seal_from_kv_{tag}");
        let (op, mode) = if from_rows { ("bms_seal_from_kv","launch_rows") } else { ("bms_seal_kv","staging") };
        ensure!(core == format!("{op}_{tag}"), "{name}: BMS is not a local/SWA record");
        ensure!(entry["op"] == op && geometry["mode"] == mode
            && geometry["block_rows"] == KV_BMS_BLOCK_ROWS && geometry["kv_heads"] == g.kv_heads
            && geometry["k_dim"] == 128 && geometry["v_dim"] == 128,
            "{name}: BMS seal mode or geometry differs");
        pointers = if from_rows {
            vec![("launch_rows","bfloat16",&launch,"in"), ("kv_cache","uint8",&cache,"inout"),
                ("token_starts","int32","[count]","in"), ("page_ids","int32","[count]","in")]
        } else {
            vec![("staging","bfloat16",&staging,"in"), ("kv_cache","uint8",&cache,"inout"),
                ("source_slots","int32","[count]","in"), ("page_ids","int32","[count]","in")]
        };
        scalars = if from_rows { &[("num_pages","int64"), ("count","int32")] }
            else { &[("staging_slot_stride","int64"), ("num_pages","int64"), ("count","int32")] };
    }
    ensure!(entry["pointers"].as_array().is_some_and(|v| v.len() == pointers.len()
        && v.iter().zip(pointers).all(|(p,(name,dtype,shape,role))|
            p["name"] == name && p["dtype"] == dtype && p["shape"] == shape && p["role"] == role)),
        "{name}: BMS pointer order, dtype, shape or role differs");
    ensure!(entry["scalars"].as_array().is_some_and(|v| v.len() == scalars.len()
        && v.iter().zip(scalars).all(|(s,&(name,kind))| s["name"] == name && s["type"] == kind)),
        "{name}: BMS scalar ABI differs");
    Ok(())
}

#[cfg(test)]
pub(crate) fn native_bms_reader_specs(family: &str) -> Vec<crate::programs::ProgramSpec> {
    let manifest: Value = serde_json::from_str(include_str!(
        "../../../cuteafd-loader/tests/fixtures/inkling2_bms_records.json")).unwrap();
    manifest["programs"].as_array().unwrap().iter()
        .filter(|e| e["family"] == family && e["op"] == "attention")
        .map(|e| crate::programs::ProgramSpec {
            name: e["name"].as_str().unwrap().to_owned(),
            pointers: e["pointers"].as_array().unwrap().iter()
                .map(|p| p["name"].as_str().unwrap().to_owned()).collect(),
            scalar_kinds: e["scalars"].as_array().unwrap().iter().map(|s| {
                assert_eq!(s["type"], "int32");
                b'i'
            }).collect(),
            capacity_rows: e["capacity_rows"].as_u64().unwrap() as u32,
            scratch: serde_json::from_value(e["scratch_bytes_at_capacity"].clone()).unwrap(),
            geometry: e["geometry"].clone(),
        }).collect()
}


#[cfg(test)]
mod live_twin_tests {
    use super::*;
    use serde_json::json;

    /// The exact local i8 decode reader record the validator accepts, and its `_live` twin.
    fn local_i8(mini: bool) -> (String, Value) {
        let (heads, family) = if mini { (24, "inkling2_mini") } else { (48, "inkling2") };
        let record = GqaRowIntKvLayout::I8.record_bytes(8, 128, 128);
        let query = format!("[rows,{heads},128]");
        let pointer = |name: &str, dtype: &str, shape: &str, role: &str|
            json!({"name": name, "dtype": dtype, "shape": shape, "role": role});
        let name = format!("{family}_local_attention_decode_{}_v2_m64", GqaRowIntKvLayout::I8.program_tag());
        (name.clone(), json!({"name": name, "family": family, "op": "attention", "capacity_rows": 64,
            "geometry": {"cache_abi": 2, "kv_format": "i8", "record_bytes": record, "scale_offset": 0,
                "max_rows": 64, "kind": "local", "route": "decode", "heads": heads, "kv_heads": 8, "head_dim": 128,
                "page_rows": 64, "ring_rows": 1088},
            "pointers": [pointer("q", "bfloat16", &query, "in"), pointer("kv_step", "uint8", &format!("[rows,{record}]"), "in"),
                pointer("ring", "uint8", &format!("[rings*1088,{record}]"), "inout"), pointer("positions", "int64", "[rows]", "in"),
                pointer("ring_slots", "int64", "[rows]", "in"), pointer("seq_first", "int32", "[rows]", "in"),
                pointer("tile_rows", "int32", "[tiles]", "in"), pointer("rel", "bfloat16", &format!("[rows,{heads},1024]"), "in"),
                pointer("sinks", "float32", &format!("[rows,{heads}]"), "in"), pointer("out", "bfloat16", &query, "out"),
                pointer("scratch", "uint8", "[attention_scratch_bytes]", "scratch")],
            "scalars": [{"name": "rows", "type": "int32"}, {"name": "tiles", "type": "int32"}]}))
    }

    fn live(exact: &Value) -> Value {
        let mut twin = exact.clone();
        twin["name"] = format!("{}_live", exact["name"].as_str().unwrap()).into();
        twin["pointers"].as_array_mut().unwrap()
            .push(json!({"name": "live_rows_ptr", "dtype": "int32", "shape": "[1]", "role": "in"}));
        twin["geometry"]["live_rows"] = true.into();
        twin
    }

    #[test]
    fn integer_live_twins_validate_as_their_exact_record_contract() {
        for mini in [false, true] {
            let (name, exact) = local_i8(mini);
            validate_entry(&name, &exact).unwrap();
            let twin = live(&exact);
            let twin_name = format!("{name}_live");
            validate_entry(&twin_name, &twin).unwrap();
            let mut no_flag = twin.clone();
            no_flag["geometry"].as_object_mut().unwrap().remove("live_rows");
            assert!(validate_entry(&twin_name, &no_flag).is_err());
            let mut no_pointer = twin.clone();
            no_pointer["pointers"].as_array_mut().unwrap().pop();
            assert!(validate_entry(&twin_name, &no_pointer).is_err());
            let mut wrong_record = twin.clone();
            wrong_record["geometry"]["record_bytes"] = 1.into();
            assert!(validate_entry(&twin_name, &wrong_record).is_err(), "the exact record contract still applies");
        }
    }
}
