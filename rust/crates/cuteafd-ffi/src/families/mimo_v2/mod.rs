//! MiMo V2 (DFlash drafter and V-only RHT-128 BMS record ABI validation).
use anyhow::{bail, ensure, Result};
use cuteafd_core::{BmsPageLayout, GqaBmsKvLayout, KV_BMS_PAGE_VERSION, KV_BMS_SEAL_ROWS, RHT_LAYOUT_VERSION};
use serde_json::Value;

pub(crate) mod mimo_dflash;

const QK_HEAD_DIM: usize = 192;
const V_HEAD_DIM: usize = 128;
const RHT_BLOCK: usize = 128;

#[derive(Clone, Copy)]
struct MimoFamilyGeometry {
    prefix: &'static str,
    heads: usize,
    full_kv_heads: usize,
    qkv_k_stride: usize,
}

impl MimoFamilyGeometry {
    const fn qkv_width(self) -> usize {
        self.heads * QK_HEAD_DIM + self.full_kv_heads * (self.qkv_k_stride + V_HEAD_DIM)
    }

    fn from_prefix(prefix: &str) -> Option<Self> {
        match prefix {
            "mimo" => Some(Self { prefix: "mimo", heads: 64, full_kv_heads: 4, qkv_k_stride: 192 }),
            "mimof" => Some(Self { prefix: "mimof", heads: 64, full_kv_heads: 4, qkv_k_stride: 192 }),
            "mimo2" => Some(Self { prefix: "mimo2", heads: 32, full_kv_heads: 2, qkv_k_stride: 192 }),
            "mimof2" => Some(Self { prefix: "mimof2", heads: 32, full_kv_heads: 2, qkv_k_stride: 192 }),
            "mimop" => Some(Self { prefix: "mimop", heads: 128, full_kv_heads: 8, qkv_k_stride: 256 }),
            "mimop2" => Some(Self { prefix: "mimop2", heads: 64, full_kv_heads: 4, qkv_k_stride: 256 }),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MimoRhtProgram {
    FullQkvPost,
    FullDecode,
    FullPrefill,
}

fn parse_mimo_rht_name(name: &str) -> Result<Option<(MimoFamilyGeometry, MimoRhtProgram)>> {
    let Some((prefix, op)) = name.split_once('_') else { return Ok(None); };
    let Some(geom) = MimoFamilyGeometry::from_prefix(prefix) else { return Ok(None); };
    if !op.contains("i4mr") {
        return Ok(None);
    }
    if op.ends_with("_live") {
        bail!("{name}: MiMo rotated BMS i8:i4mr requires exact-row execution (live_rows=False)");
    }
    if op.starts_with("bms_seal") {
        bail!("{name}: MiMo rotated BMS i8:i4mr reuses unrotated i8:i4m sealers (no rotated sealer exports)");
    }
    if op.starts_with("swa_") {
        bail!("{name}: MiMo sliding-window attention never supports rotated BMS");
    }
    if !op.contains("i8_i4mr") {
        bail!("{name}: MiMo rotated BMS i4mr is permanently unsupported (k_dim=192 is not divisible by 128)");
    }
    match op {
        "full_qkv_post_kv_i8_i4mr" => Ok(Some((geom, MimoRhtProgram::FullQkvPost))),
        "full_attention_kv_i8_i4mr_decode_m64" => Ok(Some((geom, MimoRhtProgram::FullDecode))),
        "full_attention_kv_i8_i4mr_prefill_m4096" => Ok(Some((geom, MimoRhtProgram::FullPrefill))),
        _ => bail!("{name}: unsupported MiMo rotated BMS i8:i4mr program stem"),
    }
}

/// Validate SparkInfer S2 MiMo V-only RHT-128 (`i8:i4mr`) manifest entries (and fail closed on
/// forbidden rotated MiMo stems such as `i4mr`, rotated sealers, SWA rotated, fused producers,
/// or `*_live` twins). Unrotated MiMo entries return `Ok(())` without mutating legacy contracts.
pub(crate) fn validate_record_entry(name: &str, entry: &Value) -> Result<()> {
    let Some((geom, kind)) = parse_mimo_rht_name(name)? else { return Ok(()); };
    let layout = GqaBmsKvLayout::I8I4mr;
    let page = BmsPageLayout::gqa_rows(layout, geom.full_kv_heads, QK_HEAD_DIM, V_HEAD_DIM, KV_BMS_SEAL_ROWS);
    let channels = layout.channels(geom.full_kv_heads, QK_HEAD_DIM, V_HEAD_DIM);
    let page_shape = format!("[pages,{}]", page.stride());
    let g = &entry["geometry"];
    ensure!(entry["family"] == geom.prefix, "{name}: expected family {}", geom.prefix);
    ensure!(
        g["kind"] == "full"
            && g["heads"] == geom.heads
            && g["kv_heads"] == geom.full_kv_heads
            && g["page_rows"] == KV_BMS_SEAL_ROWS
            && g["kv"] == layout.label()
            && g["base_layout"] == layout.unrotated_sealer_base().label()
            && g["rht_layout_version"] == RHT_LAYOUT_VERSION
            && g["rht_block"] == RHT_BLOCK
            && g["kv_bms_page_version"] == KV_BMS_PAGE_VERSION
            && g["record_bytes"] == page.record
            && g["header_bytes"] == page.header
            && g["page_stride_bytes"] == page.stride()
            && g["staging_channels"] == channels
            && g["staging_row_bytes"] == channels * 2
            && g.get("live_rows").is_none_or(|live| live == false),
        "{name}: MiMo V-only RHT-128 geometry differs from S2 contract"
    );
    match kind {
        MimoRhtProgram::FullQkvPost => {
            ensure!(
                entry["op"] == "qkv_post"
                    && entry["capacity_rows"] == 4096
                    && g["max_rows"] == 4096
                    && g["qkv_width"] == geom.qkv_width()
                    && g["k_stride"] == geom.qkv_k_stride,
                "{name}: MiMo i8:i4mr qkv_post op, capacity, or QKV geometry differs"
            );
            let qkv_shape = format!("[rows,{}]", geom.qkv_width());
            let q_shape = format!("[rows,{},{}]", geom.heads, QK_HEAD_DIM);
            let staging_shape = format!("[staging_slots,{KV_BMS_SEAL_ROWS},{channels}]");
            let launch_rows_shape = format!("[rows,{channels}]");
            let operands: &[(&str, &str, &str, &str)] = &[
                ("qkv", "bfloat16", &qkv_shape, "in"),
                ("positions", "int64", "[rows]", "in"),
                ("cos_sin", "float32", "[P,64]", "in"),
                ("kv_slots", "int64", "[rows]", "in"),
                ("query", "bfloat16", &q_shape, "out"),
                ("kv_cache", "uint8", &page_shape, "inout"),
                ("staging", "bfloat16", &staging_shape, "inout"),
                ("staging_slots", "int32", "[rows]", "in"),
                ("launch_rows", "bfloat16", &launch_rows_shape, "out"),
                ("v_signs", "int32", "[4]", "in"),
            ];
            let scalars: &[(&str, &str)] = &[
                ("rows", "int32"),
                ("staging_slot_stride", "int64"),
                ("launch_rows_stride", "int64"),
            ];
            crate::programs::validate_typed_record_operands(name, entry, operands, scalars)
        }
        MimoRhtProgram::FullDecode | MimoRhtProgram::FullPrefill => {
            let is_decode = kind == MimoRhtProgram::FullDecode;
            let (route, rows) = if is_decode { ("decode", 64u64) } else { ("prefill", 4096u64) };
            ensure!(
                entry["op"] == "attention"
                    && entry["capacity_rows"] == rows
                    && g["route"] == route
                    && g["max_rows"] == rows
                    && g["inverse_fused"] == true
                    && (is_decode || g["max_splits"] == 1),
                "{name}: MiMo i8:i4mr full attention op, route, capacity, or inverse_fused differs"
            );
            let q_shape = format!("[rows,{},{}]", geom.heads, QK_HEAD_DIM);
            let out_shape = format!("[rows,{},{}]", geom.heads, V_HEAD_DIM);
            let operands: &[(&str, &str, &str, &str)] = &[
                ("q", "bfloat16", &q_shape, "in"),
                ("kv_cache", "uint8", &page_shape, "in"),
                ("positions", "int64", "[rows]", "in"),
                ("page_table", "int32", "[rows|1,table_stride]", "in"),
                ("out", "bfloat16", &out_shape, "out"),
                ("scratch", "uint8", "[attention_scratch_bytes]", "scratch"),
                ("v_signs", "int32", "[4]", "in"),
            ];
            let scalars: &[(&str, &str)] = if is_decode {
                &[("rows", "int32"), ("table_stride", "int32"), ("splits", "int32")]
            } else {
                &[("rows", "int32"), ("table_stride", "int32")]
            };
            crate::programs::validate_typed_record_operands(name, entry, operands, scalars)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn mimo_i8_i4mr_entries_validate_v_only_s2_abi_and_refuse_invalid_stems() -> Result<()> {
        for bad in [
            "mimo_full_qkv_post_kv_i4mr",
            "mimop_full_attention_kv_i4mr_decode_m64",
            "mimo_swa_qkv_post_kv_i8_i4mr",
            "mimof_swa_attention_kv_i8_i4mr_decode_m64",
            "mimo_bms_seal_kv_i8_i4mr",
            "mimop2_bms_seal_from_kv_i8_i4mr",
            "mimo_full_qkv_post_kv_i8_i4mr_live",
            "mimo_full_attention_kv_i8_i4mr_decode_m64_live",
            "mimo_full_attention_kv_i8_i4mr_decode_m128",
            "mimo_full_producer_kv_i8_i4mr",
        ] {
            assert!(validate_record_entry(bad, &json!({})).is_err(), "{bad} must fail closed");
        }
        // Unrotated MiMo programs pass untouched.
        for unrotated in [
            "mimo_full_qkv_post_kv_i8_i4m",
            "mimo_bms_seal_kv_i8_i4m",
            "mimop_full_attention_kvint8_decode_m64",
            "unrelated_i4mr_stem",
        ] {
            assert!(validate_record_entry(unrotated, &json!({})).is_ok(), "{unrotated}");
        }

        for prefix in ["mimo", "mimo2", "mimof", "mimof2", "mimop", "mimop2"] {
            let geom = MimoFamilyGeometry::from_prefix(prefix).unwrap();
            let layout = GqaBmsKvLayout::I8I4mr;
            let page = BmsPageLayout::gqa_rows(layout, geom.full_kv_heads, QK_HEAD_DIM, V_HEAD_DIM, KV_BMS_SEAL_ROWS);
            let channels = layout.channels(geom.full_kv_heads, QK_HEAD_DIM, V_HEAD_DIM);
            let page_shape = format!("[pages,{}]", page.stride());
            let common_geom = json!({
                "kind": "full",
                "heads": geom.heads,
                "kv_heads": geom.full_kv_heads,
                "page_rows": KV_BMS_SEAL_ROWS,
                "kv": "i8:i4mr",
                "base_layout": "i8:i4m",
                "rht_layout_version": RHT_LAYOUT_VERSION,
                "rht_block": RHT_BLOCK,
                "kv_bms_page_version": KV_BMS_PAGE_VERSION,
                "record_bytes": page.record,
                "header_bytes": page.header,
                "page_stride_bytes": page.stride(),
                "staging_channels": channels,
                "staging_row_bytes": channels * 2,
            });

            // 1. Writer: v_signs only (10 pointers, no k_signs).
            let mut writer_geom = common_geom.clone();
            writer_geom["max_rows"] = json!(4096);
            writer_geom["qkv_width"] = json!(geom.qkv_width());
            writer_geom["k_stride"] = json!(geom.qkv_k_stride);
            let writer_name = format!("{prefix}_full_qkv_post_kv_i8_i4mr");
            let writer_entry = json!({
                "name": writer_name,
                "family": prefix,
                "op": "qkv_post",
                "capacity_rows": 4096,
                "geometry": writer_geom,
                "pointers": [
                    {"name": "qkv", "dtype": "bfloat16", "shape": format!("[rows,{}]", geom.qkv_width()), "role": "in"},
                    {"name": "positions", "dtype": "int64", "shape": "[rows]", "role": "in"},
                    {"name": "cos_sin", "dtype": "float32", "shape": "[P,64]", "role": "in"},
                    {"name": "kv_slots", "dtype": "int64", "shape": "[rows]", "role": "in"},
                    {"name": "query", "dtype": "bfloat16", "shape": format!("[rows,{},192]", geom.heads), "role": "out"},
                    {"name": "kv_cache", "dtype": "uint8", "shape": page_shape, "role": "inout"},
                    {"name": "staging", "dtype": "bfloat16", "shape": format!("[staging_slots,64,{channels}]"), "role": "inout"},
                    {"name": "staging_slots", "dtype": "int32", "shape": "[rows]", "role": "in"},
                    {"name": "launch_rows", "dtype": "bfloat16", "shape": format!("[rows,{channels}]"), "role": "out"},
                    {"name": "v_signs", "dtype": "int32", "shape": "[4]", "role": "in"},
                ],
                "scalars": [
                    {"name": "rows", "type": "int32"},
                    {"name": "staging_slot_stride", "type": "int64"},
                    {"name": "launch_rows_stride", "type": "int64"},
                ],
            });
            validate_record_entry(&writer_name, &writer_entry)?;
            // Reject accidental k_signs operand, missing base_layout, or live_rows=true.
            let mut with_k_signs = writer_entry.clone();
            with_k_signs["pointers"].as_array_mut().unwrap().insert(
                9, json!({"name": "k_signs", "dtype": "int32", "shape": "[4]", "role": "in"}),
            );
            assert!(validate_record_entry(&writer_name, &with_k_signs).is_err());
            let mut live_writer = writer_entry.clone();
            live_writer["geometry"]["live_rows"] = json!(true);
            assert!(validate_record_entry(&writer_name, &live_writer).is_err());

            // 2. Decode & prefill readers: v_signs only (7 pointers, inverse_fused=true).
            for (route, rows, scalars) in [
                ("decode", 64u64, json!([{"name": "rows", "type": "int32"}, {"name": "table_stride", "type": "int32"}, {"name": "splits", "type": "int32"}])),
                ("prefill", 4096u64, json!([{"name": "rows", "type": "int32"}, {"name": "table_stride", "type": "int32"}])),
            ] {
                let mut reader_geom = common_geom.clone();
                reader_geom["route"] = json!(route);
                reader_geom["max_rows"] = json!(rows);
                reader_geom["inverse_fused"] = json!(true);
                reader_geom["max_splits"] = json!(if route == "decode" { 8 } else { 1 });
                let reader_name = format!("{prefix}_full_attention_kv_i8_i4mr_{route}_m{rows}");
                let reader_entry = json!({
                    "name": reader_name,
                    "family": prefix,
                    "op": "attention",
                    "capacity_rows": rows,
                    "geometry": reader_geom,
                    "pointers": [
                        {"name": "q", "dtype": "bfloat16", "shape": format!("[rows,{},192]", geom.heads), "role": "in"},
                        {"name": "kv_cache", "dtype": "uint8", "shape": page_shape, "role": "in"},
                        {"name": "positions", "dtype": "int64", "shape": "[rows]", "role": "in"},
                        {"name": "page_table", "dtype": "int32", "shape": "[rows|1,table_stride]", "role": "in"},
                        {"name": "out", "dtype": "bfloat16", "shape": format!("[rows,{},128]", geom.heads), "role": "out"},
                        {"name": "scratch", "dtype": "uint8", "shape": "[attention_scratch_bytes]", "role": "scratch"},
                        {"name": "v_signs", "dtype": "int32", "shape": "[4]", "role": "in"},
                    ],
                    "scalars": scalars,
                });
                validate_record_entry(&reader_name, &reader_entry)?;
                let mut no_inv = reader_entry.clone();
                no_inv["geometry"]["inverse_fused"] = json!(false);
                assert!(validate_record_entry(&reader_name, &no_inv).is_err());
                let mut wrong_base = reader_entry.clone();
                wrong_base["geometry"]["base_layout"] = json!("i4m");
                assert!(validate_record_entry(&reader_name, &wrong_base).is_err());
            }
        }
        Ok(())
    }
}
