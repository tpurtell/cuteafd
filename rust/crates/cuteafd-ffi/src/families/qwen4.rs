//! Sparse Qwen target programs store whole pages of integer or Design B BMS records.
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{
    bms_rotates_k, BmsPageLayout, GqaBmsKvLayout, GqaRowIntKvLayout, KV_BMS_BLOCK_ROWS,
    KV_BMS_PAGE_VERSION, KV_BMS_SEAL_ROWS, RHT_LAYOUT_VERSION,
};
use serde_json::Value;

/// Program kind of a Qwen4 / Qwen4-MoE Option (a) BMS symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4BmsProgram {
    Writer,
    Reader(u64),
    SealStaging,
    SealFromLaunchRows,
}

pub(crate) fn parse_unrotated_bms_tag(name: &str, tag: &str) -> Result<Option<GqaBmsKvLayout>> {
    match tag {
        "i4m" => Ok(Some(GqaBmsKvLayout::I4m)),
        "i8_i4m" => Ok(Some(GqaBmsKvLayout::I8I4m)),
        "i4mr" | "i8_i4mr" => bail!("{name}: rotated BMS KV layout {tag} is not supported yet"),
        _ => Ok(None),
    }
}

/// Parse BMS writer/reader tags for Qwen4 / Qwen4-MoE / dense Qwen (#493 PR 1):
/// admits unrotated `i4m` / `i8_i4m` plus private rotated `i4mr`, and keeps `i8_i4mr` fail-closed.
/// Sealer exports MUST continue using [`parse_unrotated_bms_tag`] so rotated seal cubins are never
/// duplicated (base `i4m` sealers are reused strictly inside `SealOwner`).
pub(crate) fn parse_qwen_bms_tag(name: &str, tag: &str) -> Result<Option<GqaBmsKvLayout>> {
    match tag {
        "i4m" => Ok(Some(GqaBmsKvLayout::I4m)),
        "i8_i4m" => Ok(Some(GqaBmsKvLayout::I8I4m)),
        "i4mr" => Ok(Some(GqaBmsKvLayout::I4mr)),
        "i8_i4mr" => bail!("{name}: rotated BMS KV layout {tag} is not supported yet"),
        _ => Ok(None),
    }
}

/// Shared Option (a) GQA sealer geometry & operand ABI validation for `qwen4` / `qwen4moe`
/// (`kv_heads=2`) and dense Qwen (`qwen35` / `qwen38`, `kv_heads=4`), checked against the
/// canonical `cuteafd_core::bms_seal_abi` contract.
pub(crate) fn validate_gqa_split_seal_entry(
    name: &str,
    entry: &Value,
    kv_heads: usize,
    head_dim: usize,
    bms: GqaBmsKvLayout,
    is_staging: bool,
) -> Result<()> {
    let from_rows = !is_staging;
    ensure!(
        cuteafd_core::bms_seal_entry_matches(from_rows, entry),
        "{name}: BMS seal pointers, scalars or mode differ from shared GQA seal ABI"
    );
    let (pointers, scalars, mode) = cuteafd_core::bms_seal_abi(from_rows);
    let page_layout = BmsPageLayout::gqa_rows(bms, kv_heads, head_dim, head_dim, KV_BMS_SEAL_ROWS);
    let channels = bms.channels(kv_heads, head_dim, head_dim);
    let staging_row_bytes = channels * 2;
    let page = format!("[pages,{}]", page_layout.stride());
    let source_shape = if is_staging {
        format!("[staging_slots,{KV_BMS_SEAL_ROWS},{channels}]")
    } else {
        format!("[rows,{channels}]")
    };
    let geometry = &entry["geometry"];
    ensure!(
        geometry["kv_heads"] == kv_heads
            && geometry["k_dim"] == head_dim
            && geometry["v_dim"] == head_dim
            && geometry["kv_format"] == bms.label()
            && geometry["kv_cache"] == bms.label()
            && geometry["bms_version"] == KV_BMS_PAGE_VERSION
            && geometry["kv_bms_page_version"] == KV_BMS_PAGE_VERSION
            && geometry["page_rows"] == KV_BMS_SEAL_ROWS
            && geometry["block_rows"] == KV_BMS_BLOCK_ROWS
            && geometry["record_bytes"] == page_layout.record
            && geometry["header_bytes"] == page_layout.header
            && geometry["page_stride_bytes"] == page_layout.stride()
            && geometry["staging_channels"] == channels
            && geometry["staging_row_bytes"] == staging_row_bytes
            && geometry["mode"] == mode,
        "{name}: BMS seal geometry differs"
    );
    let operands: &[(&str, &str, &str, &str)] = &[
        (pointers[0], "bfloat16", &source_shape, "in"),
        (pointers[1], "uint8", &page, "inout"),
        (pointers[2], "int32", "[count]", "in"),
        (pointers[3], "int32", "[count]", "in"),
    ];
    crate::programs::validate_typed_record_operands(name, entry, operands, scalars)
}

/// Parse Option (a) BMS sparse-Qwen target symbols (`qwen4_*` and `qwen4moe_*`).
/// Returns `(is_moe, layout, kind)` when `name` is an admitted BMS symbol (`i4m` / `i8_i4m` for
/// writers, readers, and sealers; private `i4mr` for writers and readers only — base `i4m`
/// sealers are reused). Refuses `i8_i4mr`, rotated sealer symbols, and unsupported capacities
/// (e.g. `_m128` on BMS), and returns `Ok(None)` for non-BMS symbols.
pub fn bms_record_name(name: &str) -> Result<Option<(bool, GqaBmsKvLayout, Qwen4BmsProgram)>> {
    let (is_moe, op) = if let Some(op) = name.strip_prefix("qwen4_") {
        (false, op)
    } else if let Some(op) = name.strip_prefix("qwen4moe_") {
        (true, op)
    } else {
        return Ok(None);
    };
    if let Some(tag) = op.strip_prefix("bms_seal_from_kv_") {
        let bms = parse_unrotated_bms_tag(name, tag)?
            .with_context(|| format!("{name}: unknown BMS launch-rows seal tag {tag}"))?;
        return Ok(Some((is_moe, bms, Qwen4BmsProgram::SealFromLaunchRows)));
    }
    if let Some(tag) = op.strip_prefix("bms_seal_kv_") {
        let bms = parse_unrotated_bms_tag(name, tag)?
            .with_context(|| format!("{name}: unknown BMS staging seal tag {tag}"))?;
        return Ok(Some((is_moe, bms, Qwen4BmsProgram::SealStaging)));
    }
    if let Some(tag) = op.strip_prefix("attn_post_c_kv_") {
        let Some(bms) = parse_qwen_bms_tag(name, tag)? else { return Ok(None); };
        return Ok(Some((is_moe, bms, Qwen4BmsProgram::Writer)));
    }
    if let Some(stem) = op.strip_prefix("sparse_gqa_kv_") {
        let Some((tag, suffix)) = stem.rsplit_once("_m") else { return Ok(None); };
        let Some(bms) = parse_qwen_bms_tag(name, tag)? else { return Ok(None); };
        let rows = suffix.parse::<u64>().with_context(|| format!("{name}: invalid BMS sparse reader capacity"))?;
        ensure!(suffix == rows.to_string() && matches!(rows, 64 | 4096),
            "{name}: BMS sparse reader supports only m64 and m4096 (got m{suffix})");
        return Ok(Some((is_moe, bms, Qwen4BmsProgram::Reader(rows))));
    }
    Ok(None)
}

/// Parse only tagged K1 integer sparse-Qwen target symbols. Untagged BF16,
/// published FP8 symbols, and valid BMS symbols (`bms_record_name`) return `Ok(None)`.
pub fn integer_record_name(name: &str) -> Result<Option<(GqaRowIntKvLayout, Option<u64>)>> {
    if bms_record_name(name)?.is_some() {
        return Ok(None);
    }
    let (tag, capacity) = if let Some(tag) = name.strip_prefix("qwen4_attn_post_c_kv_") {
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

fn validate_bms_entry(name: &str, entry: &Value, is_moe: bool, bms: GqaBmsKvLayout, kind: Qwen4BmsProgram) -> Result<()> {
    let family = if is_moe { "qwen4moe" } else { "qwen4" };
    let suffix = name
        .strip_prefix(if is_moe { "qwen4moe_" } else { "qwen4_" })
        .unwrap_or_default();
    ensure!(entry["family"] == family, "{name}: expected family {family}");
    let heads: u64 = if is_moe { 16 } else { 24 };
    let kv_heads: usize = 2;
    let head_dim: usize = 256;
    let in_width = 2 * heads * 256 + 2 * (kv_heads as u64) * 256 + 4 * 128 + 128;
    let gate_width = heads * 256;
    let page_layout = BmsPageLayout::gqa_rows(bms, kv_heads, head_dim, head_dim, KV_BMS_SEAL_ROWS);
    let channels = bms.channels(kv_heads, head_dim, head_dim);
    let staging_row_bytes = channels * 2;
    let page = format!("[pages,{}]", page_layout.stride());
    let staging = format!("[staging_slots,{KV_BMS_SEAL_ROWS},{channels}]");
    let launch_rows = format!("[rows,{channels}]");
    let proj = format!("[rows,{in_width}]");
    let query = format!("[rows,{heads},256]");
    let gate = format!("[rows,{gate_width}]");
    let geometry = &entry["geometry"];
    match kind {
        Qwen4BmsProgram::Writer => {
            if is_moe {
                // `export_b12x_dsv4_aot.py:qwen4moe_work` records `op == suffix` and
                // `params == {"max_rows": capacity}` (optional `kv_format` must match if present).
                ensure!(
                    entry["op"] == suffix
                        && entry["params"]["max_rows"] == 4096
                        && entry["params"].get("kv_format").is_none_or(|v| v == bms.label())
                        && entry["params"].get("route").is_none(),
                    "{name}: BMS MoE writer op or params differ"
                );
            } else {
                ensure!(
                    entry["op"] == "attn_post_c"
                        && entry["params"]["max_rows"] == 4096
                        && entry["params"]["kv_format"] == bms.label()
                        && entry["params"].get("route").is_none(),
                    "{name}: BMS writer op or params differ"
                );
            }
            ensure!(entry["capacity_rows"] == 4096
                && geometry["kv_format"] == bms.label()
                && geometry["kv_cache"] == bms.label()
                && geometry["record_bytes"] == page_layout.record
                && geometry["header_bytes"] == page_layout.header
                && geometry["page_stride_bytes"] == page_layout.stride()
                && geometry["bms_version"] == KV_BMS_PAGE_VERSION
                && geometry["kv_bms_page_version"] == KV_BMS_PAGE_VERSION
                && geometry["staging_channels"] == channels
                && geometry["staging_row_bytes"] == staging_row_bytes
                && geometry["heads"] == heads
                && geometry["kv_heads"] == kv_heads
                && geometry["head_dim"] == head_dim
                && geometry["page_rows"] == KV_BMS_SEAL_ROWS
                && geometry["max_rows"] == 4096
                && geometry["tail_bytes"] == 784
                && geometry.get("route").is_none()
                && geometry.get("live_rows").is_none(),
                "{name}: BMS sparse writer geometry differs");
            if bms.rotated() {
                ensure!(
                    geometry["rht_layout_version"] == RHT_LAYOUT_VERSION
                        && geometry["base_layout"] == bms.unrotated_sealer_base().label(),
                    "{name}: rotated BMS sparse writer missing rht_layout_version or base_layout"
                );
            } else {
                ensure!(
                    geometry.get("rht_layout_version").is_none(),
                    "{name}: unrotated BMS sparse writer must not set rht_layout_version"
                );
            }
            let sign_shape = format!("[{}]", head_dim / 32);
            let mut operands: Vec<(&str, &str, &str, &str)> = vec![
                ("proj", "bfloat16", &proj, "in"), ("q_norm", "bfloat16", "[256]", "in"),
                ("k_norm", "bfloat16", "[256]", "in"), ("iq_norm", "bfloat16", "[128]", "in"),
                ("ik_norm", "bfloat16", "[128]", "in"), ("rope_positions", "int32", "[rows,3]", "in"),
                ("block_rope_positions", "int32", "[rows,3]", "in"), ("positions", "int64", "[rows]", "in"),
                ("kv_slots", "int64", "[rows]", "in"), ("pool_slots", "int64", "[rows]", "in"),
                ("state_slots", "int32", "[rows]", "in"), ("seq_first", "int32", "[rows]", "in"),
                ("kv_cache", "uint8", &page, "inout"), ("tails", "uint8", "[slots,784]", "inout"),
                ("replay", "bfloat16", "[replay_rows,128]", "out"),
                ("index_cache", "bfloat16", "[pool_slots,128]", "inout"),
                ("query", "bfloat16", &query, "out"), ("gate", "bfloat16", &gate, "out"),
                ("index_q", "bfloat16", "[rows,4,128]", "out"),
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
                ("spec", "int32"),
                ("staging_slot_stride", "int64"),
                ("launch_rows_stride", "int64"),
            ];
            crate::programs::validate_typed_record_operands(name, entry, &operands, scalars)
        }
        Qwen4BmsProgram::Reader(rows) => {
            let route = if rows == 4096 { "prefill" } else { "decode" };
            if is_moe {
                ensure!(
                    entry["op"] == suffix
                        && entry["params"]["max_rows"] == rows
                        && entry["params"].get("kv_format").is_none_or(|v| v == bms.label())
                        && entry["params"].get("route").is_none_or(|v| v == route),
                    "{name}: BMS MoE sparse reader op or params differ"
                );
            } else {
                ensure!(
                    entry["op"] == "sparse_gqa"
                        && entry["params"]["max_rows"] == rows
                        && entry["params"]["kv_format"] == bms.label()
                        && entry["params"]["route"] == route,
                    "{name}: BMS sparse reader op or params differ"
                );
            }
            ensure!(entry["capacity_rows"] == rows
                && geometry["kv_format"] == bms.label()
                && geometry["record_bytes"] == page_layout.record
                && geometry["header_bytes"] == page_layout.header
                && geometry["page_stride_bytes"] == page_layout.stride()
                && geometry["bms_version"] == KV_BMS_PAGE_VERSION
                && geometry["page_rows"] == KV_BMS_SEAL_ROWS
                && geometry["heads"] == heads
                && geometry["kv_heads"] == kv_heads
                && geometry["head_dim"] == head_dim
                && geometry["width"] == 2112
                && geometry["route"] == route
                && geometry["max_rows"] == rows
                && geometry.get("live_rows").is_none(),
                "{name}: BMS sparse reader geometry differs");
            if bms.rotated() {
                ensure!(
                    geometry["rht_layout_version"] == RHT_LAYOUT_VERSION
                        && geometry["base_layout"] == bms.unrotated_sealer_base().label()
                        && geometry["splits"] == 1
                        && geometry["inverse_fused"] == true,
                    "{name}: rotated BMS sparse reader missing rht_layout_version, base_layout, splits=1, or inverse_fused=true"
                );
            } else {
                ensure!(
                    geometry.get("rht_layout_version").is_none(),
                    "{name}: unrotated BMS sparse reader must not set rht_layout_version"
                );
            }
            let sign_shape = format!("[{}]", head_dim / 32);
            let mut operands: Vec<(&str, &str, &str, &str)> = vec![
                ("query", "bfloat16", &query, "in"), ("kv_cache", "uint8", &page, "in"),
                ("positions", "int64", "[rows]", "in"), ("page_table", "int32", "[rows|1,table_stride]", "in"),
                ("indices", "int32", "[rows,2112]", "in"), ("out", "bfloat16", &gate, "out"),
                ("scratch", "uint8", "[sparse_gqa_scratch_bytes]", "scratch"),
            ];
            if bms.rotated() {
                operands.push(("v_signs", "int32", &sign_shape, "in"));
            }
            let scalars = &[
                ("rows", "int32"), ("table_width", "int32"), ("table_stride", "int32"), ("plan_rows", "int32"),
            ];
            crate::programs::validate_typed_record_operands(name, entry, &operands, scalars)
        }
        Qwen4BmsProgram::SealStaging | Qwen4BmsProgram::SealFromLaunchRows => {
            let is_staging = kind == Qwen4BmsProgram::SealStaging;
            let expected_cap = if is_staging { 64u64 } else { 4096u64 };
            let mode = if is_staging { "staging" } else { "launch_rows" };
            let expected_op = if is_moe {
                suffix
            } else if is_staging {
                "bms_seal"
            } else {
                "bms_seal_from"
            };
            ensure!(entry["op"] == expected_op, "{name}: expected BMS seal op {expected_op}");
            ensure!(
                entry["capacity_rows"] == expected_cap
                    && entry["params"].get("kv_format").is_none_or(|v| v == bms.label())
                    && entry["params"].get("mode").is_none_or(|v| v == mode),
                "{name}: BMS seal capacity or params differ"
            );
            if is_moe {
                ensure!(
                    entry["params"]["max_rows"] == expected_cap,
                    "{name}: BMS MoE seal params.max_rows differs"
                );
            } else {
                ensure!(
                    entry["params"].get("max_rows").is_none_or(|v| v == expected_cap),
                    "{name}: BMS seal params.max_rows differs"
                );
            }
            validate_gqa_split_seal_entry(name, entry, kv_heads, head_dim, bms, is_staging)
        }
    }
}

pub fn validate_record_entry(name: &str, entry: &Value) -> Result<()> {
    if let Some((is_moe, bms, kind)) = bms_record_name(name)? {
        return validate_bms_entry(name, entry, is_moe, bms, kind);
    }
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
        ensure!(entry["op"] == "attn_post_c" && geometry["page_rows"] == 64 && geometry["tail_bytes"] == 784
            && geometry.get("route").is_none() && entry["params"].get("route").is_none(), "{name}: native writer layout differs");
        &[("proj","bfloat16","[rows,13952]","in"), ("q_norm","bfloat16","[256]","in"),
          ("k_norm","bfloat16","[256]","in"), ("iq_norm","bfloat16","[128]","in"), ("ik_norm","bfloat16","[128]","in"),
          ("rope_positions","int32","[rows,3]","in"), ("block_rope_positions","int32","[rows,3]","in"),
          ("positions","int64","[rows]","in"), ("kv_slots","int64","[rows]","in"), ("pool_slots","int64","[rows]","in"),
          ("state_slots","int32","[rows]","in"), ("seq_first","int32","[rows]","in"), ("kv_cache","uint8",&page,"inout"),
          ("tails","uint8","[slots,784]","inout"), ("replay","bfloat16","[replay_rows,128]","out"), ("index_cache","bfloat16","[pool_slots,128]","inout"),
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
    let scalars: &[&str] = if writer { &["rows", "spec"] } else { &["rows", "table_width", "table_stride", "plan_rows"] };
    crate::programs::validate_integer_record_operands(name, entry, operands, scalars)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_entries(is_moe: bool, bms: GqaBmsKvLayout) -> Vec<(String, Value)> {
        let prefix = if is_moe { "qwen4moe" } else { "qwen4" };
        let heads = if is_moe { 16 } else { 24 };
        let in_width = 2 * heads * 256 + 2 * 2 * 256 + 4 * 128 + 128;
        let gate_width = heads * 256;
        let page = BmsPageLayout::gqa_rows(bms, 2, 256, 256, 64);
        let c = bms.channels(2, 256, 256);
        let tag = bms.program_tag();
        let page_shape = format!("[pages,{}]", page.stride());
        let staging_shape = format!("[staging_slots,64,{c}]");
        let launch_shape = format!("[rows,{c}]");
        let writer_name = format!("{prefix}_attn_post_c_kv_{tag}");
        let writer = json!({
            "name": writer_name, "family": prefix,
            "op": if is_moe { format!("attn_post_c_kv_{tag}") } else { "attn_post_c".into() },
            "params": { "max_rows": 4096, "kv_format": bms.label() },
            "capacity_rows": 4096,
            "geometry": {
                "heads": heads, "kv_heads": 2, "head_dim": 256, "page_rows": 64, "max_rows": 4096, "tail_bytes": 784,
                "kv_format": bms.label(), "kv_cache": bms.label(), "record_bytes": page.record,
                "header_bytes": page.header, "page_stride_bytes": page.stride(),
                "bms_version": 1, "kv_bms_page_version": 1,
                "staging_channels": c, "staging_row_bytes": c * 2,
            },
            "pointers": [
                {"name": "proj", "dtype": "bfloat16", "shape": format!("[rows,{in_width}]"), "role": "in"},
                {"name": "q_norm", "dtype": "bfloat16", "shape": "[256]", "role": "in"},
                {"name": "k_norm", "dtype": "bfloat16", "shape": "[256]", "role": "in"},
                {"name": "iq_norm", "dtype": "bfloat16", "shape": "[128]", "role": "in"},
                {"name": "ik_norm", "dtype": "bfloat16", "shape": "[128]", "role": "in"},
                {"name": "rope_positions", "dtype": "int32", "shape": "[rows,3]", "role": "in"},
                {"name": "block_rope_positions", "dtype": "int32", "shape": "[rows,3]", "role": "in"},
                {"name": "positions", "dtype": "int64", "shape": "[rows]", "role": "in"},
                {"name": "kv_slots", "dtype": "int64", "shape": "[rows]", "role": "in"},
                {"name": "pool_slots", "dtype": "int64", "shape": "[rows]", "role": "in"},
                {"name": "state_slots", "dtype": "int32", "shape": "[rows]", "role": "in"},
                {"name": "seq_first", "dtype": "int32", "shape": "[rows]", "role": "in"},
                {"name": "kv_cache", "dtype": "uint8", "shape": page_shape, "role": "inout"},
                {"name": "tails", "dtype": "uint8", "shape": "[slots,784]", "role": "inout"},
                {"name": "replay", "dtype": "bfloat16", "shape": "[replay_rows,128]", "role": "out"},
                {"name": "index_cache", "dtype": "bfloat16", "shape": "[pool_slots,128]", "role": "inout"},
                {"name": "query", "dtype": "bfloat16", "shape": format!("[rows,{heads},256]"), "role": "out"},
                {"name": "gate", "dtype": "bfloat16", "shape": format!("[rows,{gate_width}]"), "role": "out"},
                {"name": "index_q", "dtype": "bfloat16", "shape": "[rows,4,128]", "role": "out"},
                {"name": "staging", "dtype": "bfloat16", "shape": staging_shape, "role": "inout"},
                {"name": "staging_slots", "dtype": "int32", "shape": "[rows]", "role": "in"},
                {"name": "launch_rows", "dtype": "bfloat16", "shape": launch_shape, "role": "out"},
            ],
            "scalars": [
                {"name": "rows", "type": "int32"},
                {"name": "spec", "type": "int32"},
                {"name": "staging_slot_stride", "type": "int64"},
                {"name": "launch_rows_stride", "type": "int64"},
            ]
        });
        let reader = |rows: u64, route: &str| {
            let rname = format!("{prefix}_sparse_gqa_kv_{tag}_m{rows}");
            (rname.clone(), json!({
                "name": rname, "family": prefix,
                "op": if is_moe { format!("sparse_gqa_kv_{tag}_m{rows}") } else { "sparse_gqa".into() },
                "params": { "max_rows": rows, "kv_format": bms.label(), "route": route },
                "capacity_rows": rows,
                "geometry": {
                    "heads": heads, "kv_heads": 2, "head_dim": 256, "page_rows": 64, "width": 2112,
                    "route": route, "max_rows": rows, "kv_format": bms.label(),
                    "record_bytes": page.record, "header_bytes": page.header,
                    "page_stride_bytes": page.stride(), "bms_version": 1,
                },
                "pointers": [
                    {"name": "query", "dtype": "bfloat16", "shape": format!("[rows,{heads},256]"), "role": "in"},
                    {"name": "kv_cache", "dtype": "uint8", "shape": page_shape, "role": "in"},
                    {"name": "positions", "dtype": "int64", "shape": "[rows]", "role": "in"},
                    {"name": "page_table", "dtype": "int32", "shape": "[rows|1,table_stride]", "role": "in"},
                    {"name": "indices", "dtype": "int32", "shape": "[rows,2112]", "role": "in"},
                    {"name": "out", "dtype": "bfloat16", "shape": format!("[rows,{gate_width}]"), "role": "out"},
                    {"name": "scratch", "dtype": "uint8", "shape": "[sparse_gqa_scratch_bytes]", "role": "scratch"},
                ],
                "scalars": [
                    {"name": "rows", "type": "int32"}, {"name": "table_width", "type": "int32"},
                    {"name": "table_stride", "type": "int32"}, {"name": "plan_rows", "type": "int32"},
                ]
            }))
        };
        let seal_staging_name = format!("{prefix}_bms_seal_kv_{tag}");
        let seal_staging = json!({
            "name": seal_staging_name, "family": prefix,
            "op": if is_moe { format!("bms_seal_kv_{tag}") } else { "bms_seal".into() },
            "params": { "max_rows": 64 },
            "capacity_rows": 64,
            "geometry": {
                "kv_heads": 2, "k_dim": 256, "v_dim": 256, "kv_format": bms.label(), "kv_cache": bms.label(),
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
        let seal_from_name = format!("{prefix}_bms_seal_from_kv_{tag}");
        let seal_from = json!({
            "name": seal_from_name, "family": prefix,
            "op": if is_moe { format!("bms_seal_from_kv_{tag}") } else { "bms_seal_from".into() },
            "params": { "max_rows": 4096 },
            "capacity_rows": 4096,
            "geometry": {
                "kv_heads": 2, "k_dim": 256, "v_dim": 256, "kv_format": bms.label(), "kv_cache": bms.label(),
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
        vec![
            (writer_name, writer),
            reader(64, "decode"),
            reader(4096, "prefill"),
            (seal_staging_name, seal_staging),
            (seal_from_name, seal_from),
        ]
    }

    #[test]
    fn qwen4_and_qwen4moe_bms_entries_validate_exact_sparkinfer_abi() -> Result<()> {
        for is_moe in [false, true] {
            for bms in [GqaBmsKvLayout::I4m, GqaBmsKvLayout::I8I4m] {
                for (name, entry) in sample_entries(is_moe, bms) {
                    assert!(integer_record_name(&name)?.is_none(), "{name}");
                    assert!(bms_record_name(&name)?.is_some(), "{name}");
                    validate_record_entry(&name, &entry)?;
                    // Mutating scalar type or page_stride_bytes fails closed.
                    let mut wrong_scalar = entry.clone();
                    wrong_scalar["scalars"][0]["type"] = "int64".into();
                    if wrong_scalar["scalars"][0]["type"] == entry["scalars"][0]["type"] {
                        wrong_scalar["scalars"][0]["type"] = "int32".into();
                    }
                    assert!(validate_record_entry(&name, &wrong_scalar).is_err(), "{name} scalar");
                    let mut wrong_stride = entry.clone();
                    wrong_stride["geometry"]["page_stride_bytes"] = 64.into();
                    assert!(validate_record_entry(&name, &wrong_stride).is_err(), "{name} stride");
                    // Mutating family, op, or params fails closed for both qwen4 and qwen4moe.
                    let mut wrong_family = entry.clone();
                    wrong_family["family"] = "other".into();
                    assert!(validate_record_entry(&name, &wrong_family).is_err(), "{name} family");
                    let mut wrong_op = entry.clone();
                    wrong_op["op"] = "wrong_op".into();
                    assert!(validate_record_entry(&name, &wrong_op).is_err(), "{name} op");
                    let mut wrong_cap = entry.clone();
                    wrong_cap["capacity_rows"] = 128.into();
                    assert!(validate_record_entry(&name, &wrong_cap).is_err(), "{name} capacity_rows");
                    if entry["params"].get("max_rows").is_some() {
                        let mut wrong_rows = entry.clone();
                        wrong_rows["params"]["max_rows"] = 128.into();
                        assert!(validate_record_entry(&name, &wrong_rows).is_err(), "{name} params.max_rows");
                    }
                    let mut wrong_fmt = entry.clone();
                    wrong_fmt["params"]["kv_format"] = "fp8".into();
                    assert!(validate_record_entry(&name, &wrong_fmt).is_err(), "{name} params.kv_format");
                    if is_moe {
                        // Exact qwen4moe_work shape (`params: {"max_rows": cap}` without kv_format/route) passes.
                        let mut minimal_moe = entry.clone();
                        minimal_moe["params"] = json!({"max_rows": entry["capacity_rows"]});
                        validate_record_entry(&name, &minimal_moe)?;
                        if name.contains("sparse_gqa") {
                            let mut wrong_route = entry.clone();
                            wrong_route["params"]["route"] = "bogus".into();
                            assert!(validate_record_entry(&name, &wrong_route).is_err(), "{name} params.route");
                        }
                    }
                }
            }
        }
        // Rotated `i8_i4mr`, rotated sealer symbols, and m128 BMS readers stay refused fail-closed.
        for bad in [
            "qwen4_attn_post_c_kv_i8_i4mr", "qwen4moe_attn_post_c_kv_i8_i4mr",
            "qwen4_sparse_gqa_kv_i8_i4mr_m64", "qwen4moe_sparse_gqa_kv_i8_i4mr_m4096",
            "qwen4_bms_seal_kv_i4mr", "qwen4moe_bms_seal_kv_i4mr",
            "qwen4_bms_seal_from_kv_i4mr", "qwen4moe_bms_seal_from_kv_i8_i4mr",
            "qwen4_sparse_gqa_kv_i4m_m128", "qwen4_sparse_gqa_kv_i4mr_m128",
            "qwen4moe_sparse_gqa_kv_i8_i4m_m128", "qwen4moe_sparse_gqa_kv_i4mr_m128",
        ] {
            assert!(bms_record_name(bad).is_err(), "{bad}");
        }
        Ok(())
    }

    #[test]
    fn qwen4_and_qwen4moe_i4mr_entries_validate_s1_rht128_abi_and_fail_closed() -> Result<()> {
        for is_moe in [false, true] {
            let prefix = if is_moe { "qwen4moe" } else { "qwen4" };
            let heads = if is_moe { 16 } else { 24 };
            let in_width = 2 * heads * 256 + 2 * 2 * 256 + 4 * 128 + 128;
            let gate_width = heads * 256;
            let bms = GqaBmsKvLayout::I4mr;
            let page = BmsPageLayout::gqa_rows(bms, 2, 256, 256, 64);
            let c = bms.channels(2, 256, 256);
            let page_shape = format!("[pages,{}]", page.stride());
            let staging_shape = format!("[staging_slots,64,{c}]");
            let launch_shape = format!("[rows,{c}]");
            let writer_name = format!("{prefix}_attn_post_c_kv_i4mr");
            let writer = json!({
                "name": writer_name, "family": prefix,
                "op": if is_moe { "attn_post_c_kv_i4mr" } else { "attn_post_c" },
                "params": { "max_rows": 4096, "kv_format": "i4mr" },
                "capacity_rows": 4096,
                "geometry": {
                    "heads": heads, "kv_heads": 2, "head_dim": 256, "page_rows": 64, "max_rows": 4096, "tail_bytes": 784,
                    "kv_format": "i4mr", "base_layout": "i4m", "kv_cache": "i4mr",
                    "record_bytes": page.record, "header_bytes": page.header,
                    "page_stride_bytes": page.stride(), "bms_version": 1, "kv_bms_page_version": 1,
                    "staging_channels": c, "staging_row_bytes": c * 2,
                    "rht_layout_version": RHT_LAYOUT_VERSION,
                },
                "pointers": [
                    {"name": "proj", "dtype": "bfloat16", "shape": format!("[rows,{in_width}]"), "role": "in"},
                    {"name": "q_norm", "dtype": "bfloat16", "shape": "[256]", "role": "in"},
                    {"name": "k_norm", "dtype": "bfloat16", "shape": "[256]", "role": "in"},
                    {"name": "iq_norm", "dtype": "bfloat16", "shape": "[128]", "role": "in"},
                    {"name": "ik_norm", "dtype": "bfloat16", "shape": "[128]", "role": "in"},
                    {"name": "rope_positions", "dtype": "int32", "shape": "[rows,3]", "role": "in"},
                    {"name": "block_rope_positions", "dtype": "int32", "shape": "[rows,3]", "role": "in"},
                    {"name": "positions", "dtype": "int64", "shape": "[rows]", "role": "in"},
                    {"name": "kv_slots", "dtype": "int64", "shape": "[rows]", "role": "in"},
                    {"name": "pool_slots", "dtype": "int64", "shape": "[rows]", "role": "in"},
                    {"name": "state_slots", "dtype": "int32", "shape": "[rows]", "role": "in"},
                    {"name": "seq_first", "dtype": "int32", "shape": "[rows]", "role": "in"},
                    {"name": "kv_cache", "dtype": "uint8", "shape": page_shape, "role": "inout"},
                    {"name": "tails", "dtype": "uint8", "shape": "[slots,784]", "role": "inout"},
                    {"name": "replay", "dtype": "bfloat16", "shape": "[replay_rows,128]", "role": "out"},
                    {"name": "index_cache", "dtype": "bfloat16", "shape": "[pool_slots,128]", "role": "inout"},
                    {"name": "query", "dtype": "bfloat16", "shape": format!("[rows,{heads},256]"), "role": "out"},
                    {"name": "gate", "dtype": "bfloat16", "shape": format!("[rows,{gate_width}]"), "role": "out"},
                    {"name": "index_q", "dtype": "bfloat16", "shape": "[rows,4,128]", "role": "out"},
                    {"name": "staging", "dtype": "bfloat16", "shape": staging_shape, "role": "inout"},
                    {"name": "staging_slots", "dtype": "int32", "shape": "[rows]", "role": "in"},
                    {"name": "launch_rows", "dtype": "bfloat16", "shape": launch_shape, "role": "out"},
                    {"name": "k_signs", "dtype": "int32", "shape": "[8]", "role": "in"},
                    {"name": "v_signs", "dtype": "int32", "shape": "[8]", "role": "in"},
                ],
                "scalars": [
                    {"name": "rows", "type": "int32"},
                    {"name": "spec", "type": "int32"},
                    {"name": "staging_slot_stride", "type": "int64"},
                    {"name": "launch_rows_stride", "type": "int64"},
                ]
            });
            assert_eq!(bms_record_name(&writer_name)?, Some((is_moe, bms, Qwen4BmsProgram::Writer)));
            validate_record_entry(&writer_name, &writer)?;
            // Fail closed on wrong rht_layout_version, live_rows, or missing sign pointer.
            let mut bad_ver = writer.clone();
            bad_ver["geometry"]["rht_layout_version"] = 2.into();
            assert!(validate_record_entry(&writer_name, &bad_ver).is_err());
            let mut bad_live = writer.clone();
            bad_live["geometry"]["live_rows"] = true.into();
            assert!(validate_record_entry(&writer_name, &bad_live).is_err());
            let mut missing_sign = writer.clone();
            missing_sign["pointers"].as_array_mut().unwrap().pop();
            assert!(validate_record_entry(&writer_name, &missing_sign).is_err());

            for (rows, route) in [(64u64, "decode"), (4096u64, "prefill")] {
                let reader_name = format!("{prefix}_sparse_gqa_kv_i4mr_m{rows}");
                let reader = json!({
                    "name": reader_name, "family": prefix,
                    "op": if is_moe { format!("sparse_gqa_kv_i4mr_m{rows}") } else { "sparse_gqa".into() },
                    "params": { "max_rows": rows, "kv_format": "i4mr", "route": route },
                    "capacity_rows": rows,
                    "geometry": {
                        "heads": heads, "kv_heads": 2, "head_dim": 256, "page_rows": 64, "width": 2112,
                        "route": route, "max_rows": rows, "kv_format": "i4mr", "base_layout": "i4m",
                        "record_bytes": page.record, "header_bytes": page.header,
                        "page_stride_bytes": page.stride(), "bms_version": 1,
                        "rht_layout_version": RHT_LAYOUT_VERSION,
                        "splits": 1, "inverse_fused": true,
                    },
                    "pointers": [
                        {"name": "query", "dtype": "bfloat16", "shape": format!("[rows,{heads},256]"), "role": "in"},
                        {"name": "kv_cache", "dtype": "uint8", "shape": page_shape, "role": "in"},
                        {"name": "positions", "dtype": "int64", "shape": "[rows]", "role": "in"},
                        {"name": "page_table", "dtype": "int32", "shape": "[rows|1,table_stride]", "role": "in"},
                        {"name": "indices", "dtype": "int32", "shape": "[rows,2112]", "role": "in"},
                        {"name": "out", "dtype": "bfloat16", "shape": format!("[rows,{gate_width}]"), "role": "out"},
                        {"name": "scratch", "dtype": "uint8", "shape": "[sparse_gqa_scratch_bytes]", "role": "scratch"},
                        {"name": "v_signs", "dtype": "int32", "shape": "[8]", "role": "in"},
                    ],
                    "scalars": [
                        {"name": "rows", "type": "int32"}, {"name": "table_width", "type": "int32"},
                        {"name": "table_stride", "type": "int32"}, {"name": "plan_rows", "type": "int32"},
                    ]
                });
                assert_eq!(bms_record_name(&reader_name)?, Some((is_moe, bms, Qwen4BmsProgram::Reader(rows))));
                validate_record_entry(&reader_name, &reader)?;
                let mut bad_splits = reader.clone();
                bad_splits["geometry"]["splits"] = 4.into();
                assert!(validate_record_entry(&reader_name, &bad_splits).is_err());
                let mut bad_unfused = reader.clone();
                bad_unfused["geometry"]["inverse_fused"] = false.into();
                assert!(validate_record_entry(&reader_name, &bad_unfused).is_err());
                let mut with_live = reader.clone();
                with_live["pointers"].as_array_mut().unwrap()
                    .push(json!({"name": "live_rows_ptr", "dtype": "int32", "shape": "[1]", "role": "in"}));
                assert!(validate_record_entry(&reader_name, &with_live).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn native_live_float_programs_and_unexported_integer_twins_are_distinct() -> Result<()> {
        for name in ["qwen4_attn_post_c_live", "qwen4_sparse_gqa_m64_live", "qwen4_attn_post_c_kv_fp8_live",
            "qwen4_sparse_gqa_kv_fp8_m128_live"] {
            assert_eq!(integer_record_name(name)?, None);
        }
        // Writer tags include the unsupported _live suffix. Reader names
        // are refused earlier because their capacity ends in _live.
        for (name, reason) in [
            ("qwen4_attn_post_c_kv_i8_live", "unknown sparse KV record tag i8_live"),
            ("qwen4_sparse_gqa_kv_i8_m64_live", "invalid sparse reader capacity"),
            ("qwen4_sparse_gqa_kv_i8_i4_m128_live", "invalid sparse reader capacity"),
            ("qwen4_attn_post_c_kv_i4_live", "unknown sparse KV record tag i4_live"),
        ] {
            let err = integer_record_name(name).expect_err(name);
            assert_eq!(err.to_string(), format!("{name}: {reason}"));
        }
        Ok(())
    }
}
