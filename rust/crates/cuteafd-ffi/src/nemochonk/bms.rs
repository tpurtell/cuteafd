use super::{FAMILY, MQA_HEAD_DIM, MQA_KV_HEADS, PAGE_SIZE, PREFILL_ROWS};

/// Writer-only package. MTP and the public DSA format inventory remain independent.
pub fn bms_writer_suffix(layout: cuteafd_core::GqaBmsKvLayout) -> String {
    format!("_{}_p{PAGE_SIZE}", layout.program_tag())
}

pub fn bms_writer_names(layout: cuteafd_core::GqaBmsKvLayout) -> [String; 3] {
    let suffix = bms_writer_suffix(layout);
    let [seal, direct] = cuteafd_core::bms_seal_names(FAMILY, &suffix);
    [format!("{FAMILY}_bms_open_pack{suffix}"), seal, direct]
}

pub const BMS_OPEN_POINTERS: &[&str] = &["k", "v", "kv_cache", "staging", "physical_slots", "staging_slots"];

/// Check metadata that is lost when the manifest is reduced to ProgramSpec.
/// The family binder checks native scalar kinds and geometry with SealOwner.
pub(crate) fn validate_bms_entry(name: &str, entry: &serde_json::Value) -> anyhow::Result<()> {
    use crate::programs::validate_typed_record_operands;
    use cuteafd_core::BmsPageLayout;

    if name.starts_with("nemochonk_sparse_mqa_i4m_") || name.starts_with("nemochonk_sparse_mqa_i8_i4m_") {
        return validate_reader(name, entry);
    }
    if !name.starts_with("nemochonk_bms_") {
        return Ok(());
    }
    let params = &entry["params"];
    use cuteafd_core::GqaBmsKvLayout::{I4m, I8I4m};
    let layout = [I4m, I8I4m]
        .into_iter()
        .find(|layout| params["kv_format"] == layout.label())
        .ok_or_else(|| anyhow::anyhow!("{name}: unsupported BMS writer layout"))?;
    let [open, seal, direct] = bms_writer_names(layout);
    let expected = match entry["op"].as_str() {
        Some("bms_open_pack") => &open,
        Some("bms_seal") => &seal,
        Some("bms_seal_from") => &direct,
        _ => anyhow::bail!("{name}: unexpected BMS operation"),
    };
    anyhow::ensure!(
        name == expected
            && entry["family"] == FAMILY
            && params["page_size"] == PAGE_SIZE
            && params["max_rows"] == PREFILL_ROWS
            && entry["capacity_rows"] == PREFILL_ROWS
            && entry.get("card_plans").is_none()
            && entry["geometry"].get("live_rows").is_none_or(|v| v == false)
            && entry["scratch_bytes_at_capacity"]
                .as_object()
                .is_some_and(|s| s.is_empty()),
        "{name}: invalid BMS writer descriptor"
    );
    let page = BmsPageLayout::gqa_rows(layout, MQA_KV_HEADS, MQA_HEAD_DIM, MQA_HEAD_DIM, PAGE_SIZE);
    let channels = layout.channels(MQA_KV_HEADS, MQA_HEAD_DIM, MQA_HEAD_DIM);
    let pool = format!("[pages,{}]", page.stride());
    let staging = format!("[staging_slots,{PAGE_SIZE},{channels}]");
    if name == open {
        let input = format!("[rows,{MQA_KV_HEADS},{MQA_HEAD_DIM}]");
        return validate_typed_record_operands(
            name,
            entry,
            &[
                ("k", "bfloat16", &input, "in"),
                ("v", "bfloat16", &input, "in"),
                ("kv_cache", "uint8", &pool, "inout"),
                ("staging", "bfloat16", &staging, "inout"),
                ("physical_slots", "int64", "[rows]", "in"),
                ("staging_slots", "int32", "[rows]", "in"),
            ],
            &[
                ("staging_slot_stride", "int64"),
                ("num_pages", "int64"),
                ("rows", "int32"),
            ],
        );
    }
    let from_rows = name == direct;
    let (ptrs, scalars, _) = cuteafd_core::bms_seal_abi(from_rows);
    let source = if from_rows {
        format!("[rows,{channels}]")
    } else {
        staging
    };
    validate_typed_record_operands(
        name,
        entry,
        &[
            (ptrs[0], "bfloat16", &source, "in"),
            (ptrs[1], "uint8", &pool, "inout"),
            (ptrs[2], "int32", "[count]", "in"),
            (ptrs[3], "int32", "[count]", "in"),
        ],
        scalars,
    )
}

fn validate_reader(name: &str, entry: &serde_json::Value) -> anyhow::Result<()> {
    use super::NemoChonkKvFormat;
    let format = if name.starts_with("nemochonk_sparse_mqa_i4m_") {
        NemoChonkKvFormat::I4m
    } else {
        NemoChonkKvFormat::I8I4m
    };
    let params = &entry["params"];
    let g = &entry["geometry"];
    let live = name.ends_with("_live");
    anyhow::ensure!(
        entry["family"] == FAMILY && entry["op"] == "sparse_mqa"
            && entry.get("card_plans").is_none()
            && params["kv_format"] == format.as_str()
            && g["tile_n"] == 64
            && ["kv_format", "num_q_heads", "mode", "max_rows", "page_size", "selection_mode",
                "topk", "num_splits"].iter().all(|&k| params[k] == g[k])
            && [params, g].iter().all(|v| v.get("live_rows").map_or(!live, |l| l == live)),
        "{name}: invalid BMS sparse reader descriptor"
    );
    let heads = g["num_q_heads"].as_u64().ok_or_else(|| anyhow::anyhow!("{name}: missing heads"))?;
    let rows = format!("[rows,{heads},{MQA_HEAD_DIM}]");
    let pool = format!("[num_cache_pages,{}]", format.page_bytes(PAGE_SIZE)?);
    let mut pointers = vec![
        ("query", "bfloat16", rows.as_str(), "in"),
        ("kv_cache", "uint8", &pool, "in"),
        ("block_table", "int32", "[table_batch,table_width]", "in"),
        ("request_ids", "int32", "[rows]", "in"),
        ("topk_indices", "int32", "[rows,topk_width]", "in"),
        ("cache_seqlens", "int32", "[rows]", "in"),
        ("output", "bfloat16", &rows, "out"),
        ("scratch", "uint8", "[nemochonk_sparse_mqa_scratch_bytes]", "scratch"),
    ];
    if live {
        pointers.push((crate::LIVE_ROWS_POINTER, "int32", "[1]", "in"));
    }
    crate::programs::validate_typed_record_operands(name, entry, &pointers, &[
        ("rows", "int32"), ("num_cache_pages", "int64"), ("table_batch", "int32"),
        ("table_width", "int32"), ("topk_width", "int32"), ("sm_scale", "float32"),
    ])
}
