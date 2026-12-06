//! Sparse Qwen target programs store whole pages of integer records.
use anyhow::{ensure, Context, Result};
use cuteafd_core::GqaRowIntKvLayout;
use serde_json::Value;

/// Parse only tagged sparse-Qwen target symbols. Untagged BF16 and the
/// published FP8 symbols continue through the original floating ABI checks.
pub fn integer_record_name(name: &str) -> Result<Option<(GqaRowIntKvLayout, Option<u64>)>> {
    let (tag, capacity) = if let Some(tag) = name.strip_prefix("qwen4_attn_post_kv_") {
        (tag, None)
    } else if let Some(stem) = name.strip_prefix("qwen4_sparse_gqa_kv_") {
        let (tag, suffix) = stem.rsplit_once("_m").with_context(|| format!("{name}: missing sparse reader capacity"))?;
        if tag == "fp8" { return Ok(None); }
        let rows = suffix.parse::<u64>().with_context(|| format!("{name}: invalid sparse reader capacity"))?;
        ensure!(suffix == rows.to_string() && matches!(rows, 64 | 128 | 4096),
            "{name}: unsupported sparse reader capacity {suffix}");
        (tag, Some(rows))
    } else {
        return Ok(None);
    };
    if matches!(tag, "fp8" | "fp8_live") { return Ok(None); }
    let layout = GqaRowIntKvLayout::ALL.into_iter().find(|layout| layout.program_tag() == tag)
        .with_context(|| format!("{name}: unknown sparse KV record tag {tag}"))?;
    Ok(Some((layout, capacity)))
}

pub fn validate_record_entry(name: &str, entry: &Value) -> Result<()> {
    let Some((format, reader_rows)) = integer_record_name(name)? else { return Ok(()); };
    // The runtime binds one 4096-row writer and prefill reader, and a 64- or
    // 128-row decode reader. Refuse candidate exports outside that inventory.
    let rows = reader_rows.unwrap_or(4096);
    let writer = reader_rows.is_none();
    ensure!(entry["params"]["max_rows"] == rows && entry["params"]["kv_format"] == format.label(),
        "{name}: compiled KV record parameters differ");
    let bytes = format.record_bytes(2, 256, 256);
    let geometry = &entry["geometry"];
    ensure!(entry["family"] == "qwen4" && geometry["kv_format"] == format.label()
        && geometry["record_bytes"] == bytes && geometry["heads"] == 24 && geometry["kv_heads"] == 2
        && geometry["head_dim"] == 256 && geometry["max_rows"] == rows && entry["capacity_rows"] == rows,
        "{name}: integer sparse KV geometry or capacity differs");
    let page = format!("[pages,{}]", 64 * bytes);
    let operands: &[(&str, &str, &str, &str)] = if writer {
        ensure!(entry["op"] == "attn_post" && geometry["page_rows"] == 64
            && geometry.get("route").is_none() && entry["params"].get("route").is_none(), "{name}: native writer layout differs");
        &[("proj","bfloat16","[rows,13952]","in"), ("q_norm","bfloat16","[256]","in"),
          ("k_norm","bfloat16","[256]","in"), ("iq_norm","bfloat16","[128]","in"), ("ik_norm","bfloat16","[128]","in"),
          ("rope_positions","int32","[rows,3]","in"), ("block_rope_positions","int32","[rows,3]","in"),
          ("kv_slots","int64","[rows]","in"), ("pool_slots","int64","[rows]","in"), ("kv_cache","uint8",&page,"inout"),
          ("token_keys","bfloat16","[record_slots,128]","inout"), ("index_cache","bfloat16","[pool_slots,128]","inout"),
          ("query","bfloat16","[rows,24,256]","out"), ("gate","bfloat16","[rows,6144]","out"),
          ("index_q","bfloat16","[rows,4,128]","out")]
    } else {
        let route = if rows == 4096 { "prefill" } else { "decode" };
        ensure!(entry["params"]["route"] == route && entry["op"] == "sparse_gqa" && geometry["width"] == 2112
            && geometry["route"] == route, "{name}: sparse reader route differs");
        &[("query","bfloat16","[rows,24,256]","in"), ("kv_cache","uint8",&page,"in"), ("positions","int64","[rows]","in"),
          ("page_table","int32","[rows|1,table_stride]","in"), ("indices","int32","[rows,2112]","in"),
          ("out","bfloat16","[rows,6144]","out"), ("scratch","uint8","[sparse_gqa_scratch_bytes]","scratch")]
    };
    let scalars: &[&str] = if writer { &["rows"] } else { &["rows", "table_width", "table_stride", "plan_rows"] };
    crate::programs::validate_integer_record_operands(name, entry, operands, scalars)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_live_float_programs_and_unexported_integer_twins_are_distinct() -> Result<()> {
        for name in ["qwen4_attn_post_live", "qwen4_sparse_gqa_m64_live", "qwen4_attn_post_kv_fp8_live",
            "qwen4_sparse_gqa_kv_fp8_m128_live"] {
            assert_eq!(integer_record_name(name)?, None);
        }
        for name in ["qwen4_attn_post_kv_i8_live", "qwen4_sparse_gqa_kv_i8_m64_live",
            "qwen4_sparse_gqa_kv_i8_i4_m128_live", "qwen4_attn_post_kv_i4_live"] {
            assert!(integer_record_name(name).is_err(), "{name}");
        }
        Ok(())
    }
}
