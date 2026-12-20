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
pub(crate) fn validate_bms_writer(name: &str, entry: &serde_json::Value) -> anyhow::Result<()> {
    use crate::programs::validate_typed_record_operands;
    use cuteafd_core::BmsPageLayout;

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
