//! Pin #54 integer and Design B BMS record ABI, shared by offline admission and native binding.
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    bms_rotates_k, BmsPageLayout, GqaBmsKvLayout, GqaRowIntKvLayout, KV_BMS_PAGE_VERSION,
    KV_BMS_SEAL_ROWS, RHT_LAYOUT_VERSION,
};
use serde_json::Value;

/// Program kind of a dense Qwen (`qwen35_` / `qwen38_`) Option (a) BMS symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenseQwenBmsProgram {
    Writer,
    Reader(u64),
    SealStaging,
    SealFromLaunchRows,
}

/// Parse Option (a) BMS symbols for dense Qwen (`qwen35_*` = 16 heads, `qwen38_*` = 24 heads).
/// Returns `(heads, layout, kind)` for unrotated BMS (`i4m` / `i8_i4m`) and private rotated
/// `i4mr` writers/readers (base `i4m` sealers are reused). Refuses `i8_i4mr`, rotated sealer
/// symbols, and unsupported reader capacities fail-closed, and returns `Ok(None)` for non-BMS.
pub fn bms_record_name(name: &str) -> Result<Option<(usize, GqaBmsKvLayout, DenseQwenBmsProgram)>> {
    let parse_seal_tag = crate::qwen4::parse_unrotated_bms_tag;
    let parse_rw_tag = crate::qwen4::parse_qwen_bms_tag;
    let (heads, op) = if let Some(op) = name.strip_prefix("qwen35_") {
        (16, op)
    } else if let Some(op) = name.strip_prefix("qwen38_") {
        (24, op)
    } else {
        return Ok(None);
    };
    if let Some(tag) = op.strip_prefix("bms_seal_from_kv_") {
        let bms = parse_seal_tag(name, tag)?
            .with_context(|| format!("{name}: unknown BMS launch-rows seal tag {tag}"))?;
        return Ok(Some((heads, bms, DenseQwenBmsProgram::SealFromLaunchRows)));
    }
    if let Some(tag) = op.strip_prefix("bms_seal_kv_") {
        let bms = parse_seal_tag(name, tag)?
            .with_context(|| format!("{name}: unknown BMS staging seal tag {tag}"))?;
        return Ok(Some((heads, bms, DenseQwenBmsProgram::SealStaging)));
    }
    if let Some(tag) = op.strip_prefix("attn_post_kv_") {
        let Some(bms) = parse_rw_tag(name, tag)? else { return Ok(None); };
        return Ok(Some((heads, bms, DenseQwenBmsProgram::Writer)));
    }
    if let Some(stem) = op.strip_prefix("full_gqa_kv_") {
        let Some((tag, suffix)) = stem.rsplit_once("_m") else { return Ok(None); };
        let Some(bms) = parse_rw_tag(name, tag)? else { return Ok(None); };
        let rows = suffix.parse::<u64>().with_context(|| format!("{name}: invalid BMS full reader capacity"))?;
        ensure!(suffix == rows.to_string() && matches!(rows, 64 | 4096),
            "{name}: BMS full reader supports only m64 and m4096 (got m{suffix})");
        return Ok(Some((heads, bms, DenseQwenBmsProgram::Reader(rows))));
    }
    Ok(None)
}

fn validate_bms_entry(name: &str, entry: &Value, heads: usize, bms: GqaBmsKvLayout, kind: DenseQwenBmsProgram) -> Result<()> {
    let family = if heads == 16 { "qwen35" } else { "qwen38" };
    ensure!(entry["family"] == family, "{name}: expected family {family}");
    let kv_heads = 4usize;
    let head_dim = 256usize;
    let page_layout = BmsPageLayout::gqa_rows(bms, kv_heads, head_dim, head_dim, KV_BMS_SEAL_ROWS);
    let channels = bms.channels(kv_heads, head_dim, head_dim);
    let staging_row_bytes = channels * 2;
    let page = format!("[pages,{}]", page_layout.stride());
    let staging = format!("[staging_slots,{KV_BMS_SEAL_ROWS},{channels}]");
    let launch_rows = format!("[rows,{channels}]");
    let query = format!("[rows,{heads},256]");
    let gate = format!("[rows,{}]", heads * 256);
    let projection = format!("[rows,{}]", 2 * (heads + kv_heads) * 256);
    let geometry = &entry["geometry"];
    match kind {
        DenseQwenBmsProgram::Writer => {
            ensure!(
                entry["op"] == "attn_post"
                    && entry["params"]["max_rows"] == 4096
                    && entry["params"]["kv_format"] == bms.label()
                    && entry["params"].get("route").is_none(),
                "{name}: BMS dense Qwen writer op or params differ"
            );
            ensure!(entry["capacity_rows"] == 4096
                && geometry["heads"] == heads
                && geometry["kv_heads"] == kv_heads
                && geometry["head_dim"] == head_dim
                && geometry["page_rows"] == KV_BMS_SEAL_ROWS
                && geometry["max_rows"] == 4096
                && geometry["kv_format"] == bms.label()
                && geometry["kv_cache"] == bms.label()
                && geometry["record_bytes"] == page_layout.record
                && geometry["header_bytes"] == page_layout.header
                && geometry["page_stride_bytes"] == page_layout.stride()
                && geometry["bms_version"] == KV_BMS_PAGE_VERSION
                && geometry["kv_bms_page_version"] == KV_BMS_PAGE_VERSION
                && geometry["staging_channels"] == channels
                && geometry["staging_row_bytes"] == staging_row_bytes
                && geometry.get("route").is_none()
                && geometry.get("live_rows").is_none(),
                "{name}: BMS dense Qwen writer geometry differs");
            if bms.rotated() {
                ensure!(
                    geometry["rht_layout_version"] == RHT_LAYOUT_VERSION
                        && geometry["base_layout"] == bms.unrotated_sealer_base().label(),
                    "{name}: rotated BMS dense Qwen writer missing rht_layout_version or base_layout"
                );
            } else {
                ensure!(
                    geometry.get("rht_layout_version").is_none(),
                    "{name}: unrotated BMS dense Qwen writer must not set rht_layout_version"
                );
            }
            let sign_shape = format!("[{}]", head_dim / 32);
            let mut operands: Vec<(&str, &str, &str, &str)> = vec![
                ("proj", "bfloat16", &projection, "in"), ("q_norm", "bfloat16", "[256]", "in"),
                ("k_norm", "bfloat16", "[256]", "in"), ("rope_positions", "int32", "[rows,3]", "in"),
                ("kv_slots", "int64", "[rows]", "in"), ("kv_cache", "uint8", &page, "inout"),
                ("query", "bfloat16", &query, "out"), ("gate", "bfloat16", &gate, "out"),
                ("staging", "bfloat16", &staging, "inout"),
                ("staging_slots", "int32", "[rows]", "in"),
                ("launch_rows", "bfloat16", &launch_rows, "out"),
            ];
            if bms.rotated() {
                if bms_rotates_k(bms) {
                    operands.push(("k_signs", "int32", &sign_shape, "in"));
                }
                operands.push(("v_signs", "int32", &sign_shape, "in"));
            }
            let scalars = &[
                ("rows", "int32"),
                ("staging_slot_stride", "int64"),
                ("launch_rows_stride", "int64"),
            ];
            crate::programs::validate_typed_record_operands(name, entry, &operands, scalars)
        }
        DenseQwenBmsProgram::Reader(rows) => {
            // Dense Qwen `full_gqa` exports omit `route` (unlike sparse `qwen4` `sparse_gqa`).
            ensure!(
                entry["op"] == "full_gqa"
                    && entry["params"]["max_rows"] == rows
                    && entry["params"]["kv_format"] == bms.label()
                    && entry["params"].get("route").is_none(),
                "{name}: BMS dense Qwen reader op or params differ"
            );
            ensure!(entry["capacity_rows"] == rows
                && geometry["heads"] == heads
                && geometry["kv_heads"] == kv_heads
                && geometry["head_dim"] == head_dim
                && geometry["page_rows"] == KV_BMS_SEAL_ROWS
                && geometry["max_rows"] == rows
                && geometry["kv_format"] == bms.label()
                && geometry["record_bytes"] == page_layout.record
                && geometry["header_bytes"] == page_layout.header
                && geometry["page_stride_bytes"] == page_layout.stride()
                && geometry["bms_version"] == KV_BMS_PAGE_VERSION
                && geometry.get("route").is_none()
                && geometry.get("live_rows").is_none(),
                "{name}: BMS dense Qwen reader geometry differs");
            if bms.rotated() {
                ensure!(
                    geometry["rht_layout_version"] == RHT_LAYOUT_VERSION
                        && geometry["base_layout"] == bms.unrotated_sealer_base().label()
                        && geometry["max_splits"] == 1
                        && entry["params"]["max_splits"] == 1
                        && entry["params"].get("split_chunk").is_none_or(|v| v == 0)
                        && geometry["split_chunk"] == 0
                        && geometry["per_row_splits"] == false,
                    "{name}: rotated BMS dense Qwen reader requires rht_layout_version=1, base_layout, and single-split params/geometry (max_splits=1)"
                );
            } else {
                ensure!(
                    geometry.get("rht_layout_version").is_none(),
                    "{name}: unrotated BMS dense Qwen reader must not set rht_layout_version"
                );
            }
            let sign_shape = format!("[{}]", head_dim / 32);
            let mut operands: Vec<(&str, &str, &str, &str)> = vec![
                ("query", "bfloat16", &query, "in"), ("kv_cache", "uint8", &page, "in"),
                ("positions", "int64", "[rows]", "in"), ("page_table", "int32", "[rows|1,table_stride]", "in"),
                ("out", "bfloat16", &query, "out"), ("scratch", "uint8", "[full_attention_scratch_bytes]", "scratch"),
            ];
            if bms.rotated() {
                operands.push(("v_signs", "int32", &sign_shape, "in"));
            }
            let scalars = &[("rows", "int32"), ("table_stride", "int32"), ("splits", "int32")];
            crate::programs::validate_typed_record_operands(name, entry, &operands, scalars)
        }
        DenseQwenBmsProgram::SealStaging | DenseQwenBmsProgram::SealFromLaunchRows => {
            let is_staging = kind == DenseQwenBmsProgram::SealStaging;
            let expected_cap = if is_staging { 64u64 } else { 4096u64 };
            let expected_op = if is_staging { "bms_seal" } else { "bms_seal_from" };
            let mode = if is_staging { "staging" } else { "launch_rows" };
            ensure!(
                entry["op"] == expected_op
                    && entry["capacity_rows"] == expected_cap
                    && entry["params"].get("max_rows").is_none_or(|v| v == expected_cap)
                    && entry["params"].get("kv_format").is_none_or(|v| v == bms.label())
                    && entry["params"].get("mode").is_none_or(|v| v == mode),
                "{name}: BMS dense Qwen seal op, capacity, or params differ"
            );
            crate::programs::validate_gqa_split_seal_entry(name, entry, kv_heads, head_dim, bms, is_staging)
        }
    }
}

pub fn validate_record_entry(name: &str, entry: &Value) -> Result<()> {
    if let Some((heads, bms, kind)) = bms_record_name(name)? {
        return validate_bms_entry(name, entry, heads, bms, kind);
    }
    let (heads, op) = if let Some(op) = name.strip_prefix("qwen35_") {
        (16, op)
    } else if let Some(op) = name.strip_prefix("qwen38_") {
        (24, op)
    } else {
        return Ok(());
    };
    let writer = op.starts_with("attn_post_kv_");
    let tag = if let Some(tag) = op.strip_prefix("attn_post_kv_") {
        tag
    } else if let Some((tag, _)) = op.strip_prefix("full_gqa_kv_").and_then(|op| op.rsplit_once("_m")) {
        tag
    } else {
        return Ok(());
    };
    let Some(format) = GqaRowIntKvLayout::ALL.into_iter().find(|layout| layout.program_tag() == tag)
        else { return Ok(()); };
    let row = format.record_bytes(4, 256, 256);
    let cache = format!("[record_slots,{row}]");
    let query = format!("[rows,{heads},256]");
    let gate = format!("[rows,{}]", heads * 256);
    let projection = format!("[rows,{}]", 2 * (heads + 4) * 256);
    let operands: &[(&str, &str, &str, &str)] = if writer {
        &[("proj", "bfloat16", &projection, "in"), ("q_norm", "bfloat16", "[256]", "in"),
          ("k_norm", "bfloat16", "[256]", "in"), ("rope_positions", "int32", "[rows,3]", "in"),
          ("kv_slots", "int64", "[rows]", "in"), ("kv_cache", "uint8", &cache, "inout"),
          ("query", "bfloat16", &query, "out"), ("gate", "bfloat16", &gate, "out")]
    } else {
        let live_name = name.ends_with("_live");
        let live_geom = entry["geometry"].get("live_rows").and_then(Value::as_bool).unwrap_or(false);
        ensure!(live_name == live_geom, "{name}: live_rows suffix/geometry mismatch");
        if live_name {
            &[("query", "bfloat16", &query, "in"), ("kv_cache", "uint8", &cache, "in"),
              ("positions", "int64", "[rows]", "in"), ("page_table", "int32", "[rows|1,table_stride]", "in"),
              ("out", "bfloat16", &query, "out"), ("scratch", "uint8", "[full_attention_scratch_bytes]", "scratch"),
              ("live_rows_ptr", "int32", "[1]", "in")]
        } else {
            &[("query", "bfloat16", &query, "in"), ("kv_cache", "uint8", &cache, "in"),
              ("positions", "int64", "[rows]", "in"), ("page_table", "int32", "[rows|1,table_stride]", "in"),
              ("out", "bfloat16", &query, "out"), ("scratch", "uint8", "[full_attention_scratch_bytes]", "scratch")]
        }
    };
    let scalars: &[&str] = if writer { &["rows"] } else { &["rows", "table_stride", "splits"] };
    crate::programs::validate_integer_record_operands(name, entry, operands, scalars)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn exported_dense_qwen_integer_operands_require_the_selected_native_abi() -> Result<()> {
        let manifest: Value = serde_json::from_str(include_str!("../../tests/fixtures/qwen_dense_integer_abi.json"))?;
        for entry in manifest["programs"].as_array().unwrap() {
            let name = entry["name"].as_str().unwrap();
            validate_record_entry(name, entry)?;
            let cache = entry["pointers"].as_array().unwrap().iter().position(|p| p["name"] == "kv_cache").unwrap();
            for (field, wrong) in [("dtype", "bfloat16"), ("shape", "[record_slots,4096]"), ("role", "out")] {
                let mut mutant = entry.clone();
                mutant["pointers"][cache][field] = wrong.into();
                assert!(validate_record_entry(name, &mutant).is_err(), "{name} {field}");
            }
            let mut mutant = entry.clone();
            mutant["scalars"][0]["name"] = "splits".into();
            assert!(validate_record_entry(name, &mutant).is_err(), "{name} scalar name");
        }
        Ok(())
    }

    #[test]
    fn dense_qwen_bms_entries_validate_exact_sparkinfer_abi() -> Result<()> {
        for (prefix, heads) in [("qwen35", 16usize), ("qwen38", 24usize)] {
            for bms in [GqaBmsKvLayout::I4m, GqaBmsKvLayout::I8I4m] {
                let page = BmsPageLayout::gqa_rows(bms, 4, 256, 256, 64);
                let c = bms.channels(4, 256, 256);
                let tag = bms.program_tag();
                let page_shape = format!("[pages,{}]", page.stride());
                let staging_shape = format!("[staging_slots,64,{c}]");
                let launch_shape = format!("[rows,{c}]");
                let proj = format!("[rows,{}]", 2 * (heads + 4) * 256);
                let query = format!("[rows,{heads},256]");
                let gate = format!("[rows,{}]", heads * 256);
                let writer = json!({
                    "family": prefix, "op": "attn_post",
                    "params": { "max_rows": 4096, "kv_format": bms.label() },
                    "capacity_rows": 4096,
                    "geometry": {
                        "heads": heads, "kv_heads": 4, "head_dim": 256, "page_rows": 64, "max_rows": 4096,
                        "kv_format": bms.label(), "kv_cache": bms.label(), "record_bytes": page.record,
                        "header_bytes": page.header, "page_stride_bytes": page.stride(),
                        "bms_version": 1, "kv_bms_page_version": 1,
                        "staging_channels": c, "staging_row_bytes": c * 2,
                    },
                    "pointers": [
                        {"name": "proj", "dtype": "bfloat16", "shape": proj, "role": "in"},
                        {"name": "q_norm", "dtype": "bfloat16", "shape": "[256]", "role": "in"},
                        {"name": "k_norm", "dtype": "bfloat16", "shape": "[256]", "role": "in"},
                        {"name": "rope_positions", "dtype": "int32", "shape": "[rows,3]", "role": "in"},
                        {"name": "kv_slots", "dtype": "int64", "shape": "[rows]", "role": "in"},
                        {"name": "kv_cache", "dtype": "uint8", "shape": page_shape, "role": "inout"},
                        {"name": "query", "dtype": "bfloat16", "shape": query, "role": "out"},
                        {"name": "gate", "dtype": "bfloat16", "shape": gate, "role": "out"},
                        {"name": "staging", "dtype": "bfloat16", "shape": staging_shape, "role": "inout"},
                        {"name": "staging_slots", "dtype": "int32", "shape": "[rows]", "role": "in"},
                        {"name": "launch_rows", "dtype": "bfloat16", "shape": launch_shape, "role": "out"},
                    ],
                    "scalars": [
                        {"name": "rows", "type": "int32"},
                        {"name": "staging_slot_stride", "type": "int64"},
                        {"name": "launch_rows_stride", "type": "int64"},
                    ]
                });
                let writer_name = format!("{prefix}_attn_post_kv_{tag}");
                validate_record_entry(&writer_name, &writer)?;
                for (field, wrong) in [("family", json!("qwen4")), ("op", json!("full_gqa"))] {
                    let mut mutant = writer.clone();
                    mutant[field] = wrong;
                    assert!(validate_record_entry(&writer_name, &mutant).is_err(), "{writer_name} {field}");
                }
                let mut wrong_fmt = writer.clone();
                wrong_fmt["params"]["kv_format"] = json!("fp8");
                assert!(validate_record_entry(&writer_name, &wrong_fmt).is_err());
                for rows in [64u64, 4096] {
                    let reader = json!({
                        "family": prefix, "op": "full_gqa",
                        "params": { "max_rows": rows, "max_splits": 1, "kv_format": bms.label() },
                        "capacity_rows": rows,
                        "geometry": {
                            "heads": heads, "kv_heads": 4, "head_dim": 256, "page_rows": 64, "max_rows": rows,
                            "kv_format": bms.label(), "record_bytes": page.record, "header_bytes": page.header,
                            "page_stride_bytes": page.stride(), "bms_version": 1,
                        },
                        "pointers": [
                            {"name": "query", "dtype": "bfloat16", "shape": query, "role": "in"},
                            {"name": "kv_cache", "dtype": "uint8", "shape": page_shape, "role": "in"},
                            {"name": "positions", "dtype": "int64", "shape": "[rows]", "role": "in"},
                            {"name": "page_table", "dtype": "int32", "shape": "[rows|1,table_stride]", "role": "in"},
                            {"name": "out", "dtype": "bfloat16", "shape": query, "role": "out"},
                            {"name": "scratch", "dtype": "uint8", "shape": "[full_attention_scratch_bytes]", "role": "scratch"},
                        ],
                        "scalars": [
                            {"name": "rows", "type": "int32"}, {"name": "table_stride", "type": "int32"},
                            {"name": "splits", "type": "int32"},
                        ]
                    });
                    let reader_name = format!("{prefix}_full_gqa_kv_{tag}_m{rows}");
                    validate_record_entry(&reader_name, &reader)?;
                    let mut wrong_op = reader.clone();
                    wrong_op["op"] = json!("sparse_gqa");
                    assert!(validate_record_entry(&reader_name, &wrong_op).is_err());
                    let mut bad_route = reader.clone();
                    bad_route["params"]["route"] = json!("decode");
                    assert!(validate_record_entry(&reader_name, &bad_route).is_err());
                }
                let seal_staging = json!({
                    "family": prefix, "op": "bms_seal",
                    "capacity_rows": 64,
                    "params": { "max_rows": 64, "kv_format": bms.label(), "mode": "staging" },
                    "geometry": {
                        "kv_heads": 4, "k_dim": 256, "v_dim": 256, "kv_format": bms.label(), "kv_cache": bms.label(),
                        "bms_version": 1, "kv_bms_page_version": 1, "page_rows": 64, "block_rows": 16,
                        "record_bytes": page.record, "header_bytes": page.header, "page_stride_bytes": page.stride(),
                        "staging_channels": c, "staging_row_bytes": c * 2, "mode": "staging",
                    },
                    "pointers": [
                        {"name": "staging", "dtype": "bfloat16", "shape": staging_shape, "role": "in"},
                        {"name": "kv_cache", "dtype": "uint8", "shape": page_shape, "role": "inout"},
                        {"name": "source_slots", "dtype": "int32", "shape": "[count]", "role": "in"},
                        {"name": "page_ids", "dtype": "int32", "shape": "[count]", "role": "in"},
                    ],
                    "scalars": [
                        {"name": "staging_slot_stride", "type": "int64"},
                        {"name": "num_pages", "type": "int64"},
                        {"name": "count", "type": "int32"},
                    ]
                });
                let seal_name = format!("{prefix}_bms_seal_kv_{tag}");
                validate_record_entry(&seal_name, &seal_staging)?;
                let mut wrong_seal_op = seal_staging.clone();
                wrong_seal_op["op"] = json!("bms_seal_from");
                assert!(validate_record_entry(&seal_name, &wrong_seal_op).is_err());
                let mut wrong_seal_cap = seal_staging.clone();
                wrong_seal_cap["capacity_rows"] = json!(128);
                assert!(validate_record_entry(&seal_name, &wrong_seal_cap).is_err());
                let mut wrong_seal_rows = seal_staging.clone();
                wrong_seal_rows["params"]["max_rows"] = json!(128);
                assert!(validate_record_entry(&seal_name, &wrong_seal_rows).is_err());
                let seal_from = json!({
                    "family": prefix, "op": "bms_seal_from",
                    "capacity_rows": 4096,
                    "params": { "max_rows": 4096, "kv_format": bms.label(), "mode": "launch_rows" },
                    "geometry": {
                        "kv_heads": 4, "k_dim": 256, "v_dim": 256, "kv_format": bms.label(), "kv_cache": bms.label(),
                        "bms_version": 1, "kv_bms_page_version": 1, "page_rows": 64, "block_rows": 16,
                        "record_bytes": page.record, "header_bytes": page.header, "page_stride_bytes": page.stride(),
                        "staging_channels": c, "staging_row_bytes": c * 2, "mode": "launch_rows",
                    },
                    "pointers": [
                        {"name": "launch_rows", "dtype": "bfloat16", "shape": launch_shape, "role": "in"},
                        {"name": "kv_cache", "dtype": "uint8", "shape": page_shape, "role": "inout"},
                        {"name": "token_starts", "dtype": "int32", "shape": "[count]", "role": "in"},
                        {"name": "page_ids", "dtype": "int32", "shape": "[count]", "role": "in"},
                    ],
                    "scalars": [
                        {"name": "num_pages", "type": "int64"},
                        {"name": "count", "type": "int32"},
                    ]
                });
                let seal_from_name = format!("{prefix}_bms_seal_from_kv_{tag}");
                validate_record_entry(&seal_from_name, &seal_from)?;
                let mut wrong_family = seal_from.clone();
                wrong_family["family"] = json!("qwen4");
                assert!(validate_record_entry(&seal_from_name, &wrong_family).is_err());
                let mut wrong_from_cap = seal_from.clone();
                wrong_from_cap["capacity_rows"] = json!(64);
                assert!(validate_record_entry(&seal_from_name, &wrong_from_cap).is_err());
                let mut wrong_from_rows = seal_from.clone();
                wrong_from_rows["params"]["max_rows"] = json!(64);
                assert!(validate_record_entry(&seal_from_name, &wrong_from_rows).is_err());
            }
        }
        for bad in [
            "qwen35_attn_post_kv_i8_i4mr", "qwen38_attn_post_kv_i8_i4mr",
            "qwen35_full_gqa_kv_i8_i4mr_m64", "qwen38_full_gqa_kv_i8_i4mr_m4096",
            "qwen35_bms_seal_kv_i4mr", "qwen38_bms_seal_from_kv_i4mr",
            "qwen38_full_gqa_kv_i4m_m128", "qwen38_full_gqa_kv_i4mr_m128",
        ] {
            assert!(bms_record_name(bad).is_err(), "{bad}");
        }
        Ok(())
    }

    #[test]
    fn dense_qwen_i4mr_entries_validate_s1_rht128_abi_and_fail_closed() -> Result<()> {
        for (prefix, heads) in [("qwen35", 16usize), ("qwen38", 24usize)] {
            let bms = GqaBmsKvLayout::I4mr;
            let page = BmsPageLayout::gqa_rows(bms, 4, 256, 256, 64);
            let c = bms.channels(4, 256, 256);
            let page_shape = format!("[pages,{}]", page.stride());
            let staging_shape = format!("[staging_slots,64,{c}]");
            let launch_shape = format!("[rows,{c}]");
            let proj = format!("[rows,{}]", 2 * (heads + 4) * 256);
            let query = format!("[rows,{heads},256]");
            let gate = format!("[rows,{}]", heads * 256);
            let writer_name = format!("{prefix}_attn_post_kv_i4mr");
            let writer = json!({
                "family": prefix, "op": "attn_post",
                "params": { "max_rows": 4096, "kv_format": "i4mr" },
                "capacity_rows": 4096,
                "geometry": {
                    "heads": heads, "kv_heads": 4, "head_dim": 256, "page_rows": 64, "max_rows": 4096,
                    "kv_format": "i4mr", "base_layout": "i4m", "kv_cache": "i4mr",
                    "record_bytes": page.record, "header_bytes": page.header,
                    "page_stride_bytes": page.stride(), "bms_version": 1, "kv_bms_page_version": 1,
                    "staging_channels": c, "staging_row_bytes": c * 2,
                    "rht_layout_version": RHT_LAYOUT_VERSION,
                },
                "pointers": [
                    {"name": "proj", "dtype": "bfloat16", "shape": proj, "role": "in"},
                    {"name": "q_norm", "dtype": "bfloat16", "shape": "[256]", "role": "in"},
                    {"name": "k_norm", "dtype": "bfloat16", "shape": "[256]", "role": "in"},
                    {"name": "rope_positions", "dtype": "int32", "shape": "[rows,3]", "role": "in"},
                    {"name": "kv_slots", "dtype": "int64", "shape": "[rows]", "role": "in"},
                    {"name": "kv_cache", "dtype": "uint8", "shape": page_shape, "role": "inout"},
                    {"name": "query", "dtype": "bfloat16", "shape": query, "role": "out"},
                    {"name": "gate", "dtype": "bfloat16", "shape": gate, "role": "out"},
                    {"name": "staging", "dtype": "bfloat16", "shape": staging_shape, "role": "inout"},
                    {"name": "staging_slots", "dtype": "int32", "shape": "[rows]", "role": "in"},
                    {"name": "launch_rows", "dtype": "bfloat16", "shape": launch_shape, "role": "out"},
                    {"name": "k_signs", "dtype": "int32", "shape": "[8]", "role": "in"},
                    {"name": "v_signs", "dtype": "int32", "shape": "[8]", "role": "in"},
                ],
                "scalars": [
                    {"name": "rows", "type": "int32"},
                    {"name": "staging_slot_stride", "type": "int64"},
                    {"name": "launch_rows_stride", "type": "int64"},
                ]
            });
            assert_eq!(bms_record_name(&writer_name)?, Some((heads, bms, DenseQwenBmsProgram::Writer)));
            validate_record_entry(&writer_name, &writer)?;
            let mut bad_ver = writer.clone();
            bad_ver["geometry"]["rht_layout_version"] = 0.into();
            assert!(validate_record_entry(&writer_name, &bad_ver).is_err());
            let mut bad_live = writer.clone();
            bad_live["geometry"]["live_rows"] = true.into();
            assert!(validate_record_entry(&writer_name, &bad_live).is_err());

            for rows in [64u64, 4096] {
                let reader_name = format!("{prefix}_full_gqa_kv_i4mr_m{rows}");
                let reader = json!({
                    "family": prefix, "op": "full_gqa",
                    "params": { "max_rows": rows, "max_splits": 1, "kv_format": "i4mr" },
                    "capacity_rows": rows,
                    "geometry": {
                        "heads": heads, "kv_heads": 4, "head_dim": 256, "page_rows": 64, "max_rows": rows,
                        "kv_format": "i4mr", "base_layout": "i4m",
                        "record_bytes": page.record, "header_bytes": page.header,
                        "page_stride_bytes": page.stride(), "bms_version": 1,
                        "rht_layout_version": RHT_LAYOUT_VERSION,
                        "max_splits": 1, "split_chunk": 0, "per_row_splits": false,
                    },
                    "pointers": [
                        {"name": "query", "dtype": "bfloat16", "shape": query, "role": "in"},
                        {"name": "kv_cache", "dtype": "uint8", "shape": page_shape, "role": "in"},
                        {"name": "positions", "dtype": "int64", "shape": "[rows]", "role": "in"},
                        {"name": "page_table", "dtype": "int32", "shape": "[rows|1,table_stride]", "role": "in"},
                        {"name": "out", "dtype": "bfloat16", "shape": query, "role": "out"},
                        {"name": "scratch", "dtype": "uint8", "shape": "[full_attention_scratch_bytes]", "role": "scratch"},
                        {"name": "v_signs", "dtype": "int32", "shape": "[8]", "role": "in"},
                    ],
                    "scalars": [
                        {"name": "rows", "type": "int32"}, {"name": "table_stride", "type": "int32"},
                        {"name": "splits", "type": "int32"},
                    ]
                });
                assert_eq!(bms_record_name(&reader_name)?, Some((heads, bms, DenseQwenBmsProgram::Reader(rows))));
                validate_record_entry(&reader_name, &reader)?;
                let mut bad_splits = reader.clone();
                bad_splits["geometry"]["max_splits"] = 32.into();
                assert!(validate_record_entry(&reader_name, &bad_splits).is_err());
                // I2 (#1438): params.max_splits must also equal 1 even when geometry claims single-split.
                let mut bad_param_splits = reader.clone();
                bad_param_splits["params"]["max_splits"] = 2.into();
                assert!(validate_record_entry(&reader_name, &bad_param_splits).is_err());
                let mut missing_param_splits = reader.clone();
                missing_param_splits["params"].as_object_mut().unwrap().remove("max_splits");
                assert!(validate_record_entry(&reader_name, &missing_param_splits).is_err());
                let mut bad_param_chunk = reader.clone();
                bad_param_chunk["params"]["split_chunk"] = 512.into();
                assert!(validate_record_entry(&reader_name, &bad_param_chunk).is_err());
                let mut bad_chunk = reader.clone();
                bad_chunk["geometry"]["split_chunk"] = 512.into();
                assert!(validate_record_entry(&reader_name, &bad_chunk).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn wide_decode_live_integer_reader_requires_trailing_live_rows_ptr_and_matching_geometry() -> Result<()> {
        let format = GqaRowIntKvLayout::I8I4;
        let row = format.record_bytes(4, 256, 256);
        let entry = json!({
            "geometry": { "kv_format": "i8:i4", "max_rows": 128, "live_rows": true },
            "pointers": [
                {"name": "query", "dtype": "bfloat16", "shape": "[rows,24,256]", "role": "in"},
                {"name": "kv_cache", "dtype": "uint8", "shape": format!("[record_slots,{row}]"), "role": "in"},
                {"name": "positions", "dtype": "int64", "shape": "[rows]", "role": "in"},
                {"name": "page_table", "dtype": "int32", "shape": "[rows|1,table_stride]", "role": "in"},
                {"name": "out", "dtype": "bfloat16", "shape": "[rows,24,256]", "role": "out"},
                {"name": "scratch", "dtype": "uint8", "shape": "[full_attention_scratch_bytes]", "role": "scratch"},
                {"name": "live_rows_ptr", "dtype": "int32", "shape": "[1]", "role": "in"}
            ],
            "scalars": [
                {"name": "rows", "type": "int32"},
                {"name": "table_stride", "type": "int32"},
                {"name": "splits", "type": "int32"}
            ]
        });
        let name = "qwen38_full_gqa_kv_i8_i4_m128_live";
        validate_record_entry(name, &entry)?;

        // Missing live_rows_ptr fails.
        let mut missing_ptr = entry.clone();
        missing_ptr["pointers"].as_array_mut().unwrap().pop();
        assert!(validate_record_entry(name, &missing_ptr).is_err());

        // Wrong live_rows_ptr dtype/shape/role/name fails.
        for (field, wrong) in [("name", "bad"), ("dtype", "int64"), ("shape", "[rows]"), ("role", "out")] {
            let mut bad_ptr = entry.clone();
            bad_ptr["pointers"][6][field] = wrong.into();
            assert!(validate_record_entry(name, &bad_ptr).is_err(), "{field}");
        }

        // Suffix/geometry mismatch fails in both directions.
        let mut missing_geom = entry.clone();
        missing_geom["geometry"].as_object_mut().unwrap().remove("live_rows");
        assert!(validate_record_entry(name, &missing_geom).is_err());
        let mut false_geom = entry.clone();
        false_geom["geometry"]["live_rows"] = false.into();
        assert!(validate_record_entry(name, &false_geom).is_err());
        assert!(validate_record_entry("qwen38_full_gqa_kv_i8_i4_m128", &entry).is_err());
        Ok(())
    }
}
