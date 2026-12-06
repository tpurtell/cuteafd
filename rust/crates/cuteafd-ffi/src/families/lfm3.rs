//! Fused SM120 LFM3 native program ABI contracts, shared by offline admission and runtime binding.
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{GqaRowServingLayout, PhysicalKvLayout};
use serde_json::Value;

pub const WIDTH: usize = 2048;
pub const HEAD_DIM: usize = 128;
pub const FULL_HEADS: usize = 16;
pub const FULL_KV_HEADS: usize = 4;
pub const INTERMEDIATE: usize = 7680;
pub const VOCAB_SIZE: usize = 128_000;
pub const MAX_SPLITS: usize = 32;
pub const PAGE_ROWS: usize = 64;
pub const SLIDING_WINDOW: usize = 256;
pub const NORM_EPS: f64 = 1e-5;

/// Packed Q | K | V | G projection output width on a rank of `world` (1 or 2).
pub const fn qkvg_width(world: usize) -> usize {
    let heads = FULL_HEADS / world;
    let kv_heads = FULL_KV_HEADS / world;
    (heads + 2 * kv_heads) * HEAD_DIM + heads
}

/// Exact scratch bytes required by `lfm3_tp{1,2}_full_gated_*` at `split_row_capacity`.
pub const fn full_attention_scratch_bytes(split_row_capacity: usize, heads: usize) -> usize {
    const fn align1024(n: usize) -> usize {
        (n + 1023) / 1024 * 1024
    }
    let records = split_row_capacity * heads;
    align1024(records * HEAD_DIM * 4) + align1024(records * 4)
}

/// Overflow-checked aligned UV + LSE scratch extent for `lfm3_tp{1,2}_full_gated_*`.
pub fn checked_full_attention_scratch_bytes(
    split_row_capacity: usize,
    heads: usize,
) -> Result<usize> {
    let align1024 = |n: usize| -> Result<usize> {
        n.checked_add(1023)
            .map(|v| (v / 1024) * 1024)
            .context("LFM3 full-attention scratch alignment overflow")
    };
    let records = split_row_capacity
        .checked_mul(heads)
        .context("LFM3 full-attention split-row record overflow")?;
    let uv = align1024(
        records
            .checked_mul(HEAD_DIM * 4)
            .context("LFM3 full-attention UV scratch overflow")?,
    )?;
    let lse = align1024(
        records
            .checked_mul(4)
            .context("LFM3 full-attention LSE scratch overflow")?,
    )?;
    uv.checked_add(lse)
        .context("LFM3 full-attention scratch total overflow")
}

fn validate_abi(
    name: &str,
    entry: &Value,
    pointers: &[(&str, &str, &str, &str)],
    scalars: &[(&str, &str)],
) -> Result<()> {
    let actual_ptrs = entry["pointers"]
        .as_array()
        .with_context(|| format!("{name}: missing pointer table"))?;
    ensure!(
        actual_ptrs.len() == pointers.len()
            && actual_ptrs
                .iter()
                .zip(pointers)
                .all(|(p, &(pname, dtype, shape, role))| {
                    p["name"] == pname
                        && p["dtype"] == dtype
                        && p["shape"] == shape
                        && p["role"] == role
                }),
        "{name}: pointer order, dtype, shape or role differs from fused LFM3 ABI"
    );
    let actual_scalars = entry["scalars"]
        .as_array()
        .with_context(|| format!("{name}: missing scalar table"))?;
    ensure!(
        actual_scalars.len() == scalars.len()
            && actual_scalars
                .iter()
                .zip(scalars)
                .all(|(s, &(sname, stype))| s["name"] == sname && s["type"] == stype),
        "{name}: scalar ABI differs from fused LFM3 contract"
    );
    Ok(())
}

fn ensure_no_scratch(name: &str, entry: &Value) -> Result<()> {
    if let Some(scratch) = entry.get("scratch_bytes_at_capacity") {
        let map = scratch
            .as_object()
            .with_context(|| format!("{name}: invalid scratch_bytes_at_capacity"))?;
        ensure!(map.is_empty(), "{name}: unexpected native scratch");
    }
    Ok(())
}

fn ensure_norm_geometry(name: &str, entry: &Value) -> Result<()> {
    let g = &entry["geometry"];
    ensure!(
        g["width"] == WIDTH
            && g["eps"].as_f64() == Some(NORM_EPS)
            && g["round_normalized_before_weight"] == true,
        "{name}: fused LFM3 norm geometry mismatch"
    );
    Ok(())
}

fn parse_layout(tag: &str, sliding: bool) -> Option<GqaRowServingLayout> {
    let layout = *GqaRowServingLayout::ALL
        .into_iter()
        .find(|layout| layout.program_tag() == tag)?;
    if sliding && !matches!(layout, GqaRowServingLayout::Bf16 | GqaRowServingLayout::Fp8 | GqaRowServingLayout::I8) {
        return None;
    }
    Some(layout)
}

fn cache_operand(layout: GqaRowServingLayout, kv_heads: usize) -> (&'static str, usize, usize) {
    let record_bytes = layout.record_bytes(kv_heads, HEAD_DIM);
    if layout == GqaRowServingLayout::Bf16 {
        ("bfloat16", 2 * kv_heads * HEAD_DIM, record_bytes)
    } else {
        ("uint8", record_bytes, record_bytes)
    }
}

fn validate_qkvg_post(
    name: &str,
    entry: &Value,
    world: usize,
    sliding: bool,
    layout: GqaRowServingLayout,
) -> Result<()> {
    let heads = FULL_HEADS / world;
    let kv_heads = FULL_KV_HEADS / world;
    let in_width = qkvg_width(world);
    let active_pairs = if sliding { 64 } else { 32 };
    let (cache_dtype, cache_width, record_bytes) = cache_operand(layout, kv_heads);
    let in_shape = format!("[rows,{in_width}]");
    let query_shape = format!("[rows,{heads},{HEAD_DIM}]");
    let cache_shape = format!("[slots,{cache_width}]");
    let gate_shape = format!("[rows,{heads}]");
    validate_abi(
        name,
        entry,
        &[
            ("qkvg", "bfloat16", &in_shape, "in"),
            ("q_weight", "bfloat16", "[128]", "in"),
            ("k_weight", "bfloat16", "[128]", "in"),
            ("cos", "bfloat16", "[positions,64]", "in"),
            ("sin", "bfloat16", "[positions,64]", "in"),
            ("positions", "int64", "[rows]", "in"),
            ("slots", "int64", "[rows]", "in"),
            ("query", "bfloat16", &query_shape, "out"),
            ("cache", cache_dtype, &cache_shape, "inout"),
            ("gate", "bfloat16", &gate_shape, "out"),
        ],
        &[("rows", "int32")],
    )?;
    let g = &entry["geometry"];
    ensure!(
        g["heads"] == heads
            && g["kv_heads"] == kv_heads
            && g["head_dim"] == HEAD_DIM
            && g["in_width"] == in_width
            && g["active_pairs"] == active_pairs
            && g["pair_stride"] == 64
            && g["eps"].as_f64() == Some(NORM_EPS)
            && g["round_normalized_before_weight"] == true
            && g["kv_format"] == layout.label()
            && g["record_bytes"] == record_bytes
            && g["with_gate"] == true,
        "{name}: fused qkvg_post geometry mismatch"
    );
    ensure_no_scratch(name, entry)
}

fn validate_full_gated(
    name: &str,
    entry: &Value,
    world: usize,
    layout: GqaRowServingLayout,
) -> Result<()> {
    let heads = FULL_HEADS / world;
    let kv_heads = FULL_KV_HEADS / world;
    let (cache_dtype, cache_width, record_bytes) = cache_operand(layout, kv_heads);
    let q_shape = format!("[rows,{heads},{HEAD_DIM}]");
    let cache_shape = format!("[page_slots,{cache_width}]");
    let gate_shape = format!("[rows,{heads}]");
    validate_abi(
        name,
        entry,
        &[
            ("q", "bfloat16", &q_shape, "in"),
            ("cache", cache_dtype, &cache_shape, "in"),
            ("positions", "int64", "[rows]", "in"),
            ("pages", "int32", "[rows|1,table_stride]", "in"),
            ("gate", "bfloat16", &gate_shape, "in"),
            ("out", "bfloat16", &q_shape, "out"),
            ("scratch", "uint8", "[attention_scratch_bytes]", "scratch"),
        ],
        &[("rows", "int32"), ("table_stride", "int32"), ("splits", "int32")],
    )?;
    let g = &entry["geometry"];
    let split_row_capacity = usize::try_from(
        g["split_row_capacity"]
            .as_u64()
            .with_context(|| format!("{name}: missing split_row_capacity"))?,
    )?;
    ensure!(
        g["heads"] == heads
            && g["kv_heads"] == kv_heads
            && g["head_dim"] == HEAD_DIM
            && g["kv_format"] == layout.label()
            && g["record_bytes"] == record_bytes
            && g["page_rows"] == PAGE_ROWS
            && g["window"] == 0
            && g["gated"] == true
            && g["max_splits"] == MAX_SPLITS
            && split_row_capacity >= MAX_SPLITS,
        "{name}: fused full_gated geometry mismatch"
    );
    if let Some(max_rows) = g["max_rows"].as_u64() {
        ensure!(
            split_row_capacity == (max_rows as usize).max(MAX_SPLITS),
            "{name}: split_row_capacity disagrees with max_rows"
        );
    }
    if let Some(scratch) = entry.get("scratch_bytes_at_capacity") {
        let map = scratch
            .as_object()
            .with_context(|| format!("{name}: invalid scratch_bytes_at_capacity"))?;
        let expected = checked_full_attention_scratch_bytes(split_row_capacity, heads)? as u64;
        ensure!(
            map.len() == 1 && map.get("scratch").and_then(Value::as_u64) == Some(expected),
            "{name}: expected scratch={expected}, found {scratch}"
        );
    }
    Ok(())
}

fn validate_swa_gated(
    name: &str,
    entry: &Value,
    world: usize,
    layout: GqaRowServingLayout,
) -> Result<()> {
    let heads = FULL_HEADS / world;
    let kv_heads = FULL_KV_HEADS / world;
    let (cache_dtype, cache_width, record_bytes) = cache_operand(layout, kv_heads);
    let q_shape = format!("[rows,{heads},{HEAD_DIM}]");
    let step_shape = format!("[rows,{cache_width}]");
    let ring_shape = format!("[slots*ring_rows,{cache_width}]");
    let gate_shape = format!("[rows,{heads}]");
    validate_abi(
        name,
        entry,
        &[
            ("q", "bfloat16", &q_shape, "in"),
            ("step", cache_dtype, &step_shape, "in"),
            ("ring", cache_dtype, &ring_shape, "inout"),
            ("positions", "int64", "[rows]", "in"),
            ("ring_slots", "int64", "[rows]", "in"),
            ("first", "int32", "[rows]", "in"),
            ("gate", "bfloat16", &gate_shape, "in"),
            ("out", "bfloat16", &q_shape, "out"),
        ],
        &[("rows", "int32"), ("ring_rows", "int32")],
    )?;
    let g = &entry["geometry"];
    ensure!(
        g["heads"] == heads
            && g["kv_heads"] == kv_heads
            && g["head_dim"] == HEAD_DIM
            && g["kv_format"] == layout.label()
            && g["record_bytes"] == record_bytes
            && g["page_rows"] == PAGE_ROWS
            && g["window"] == SLIDING_WINDOW
            && g["gated"] == true
            && g["runtime_ring_stride"] == true,
        "{name}: fused swa_gated geometry mismatch"
    );
    ensure_no_scratch(name, entry)
}

fn validate_linear(name: &str, entry: &Value, width: usize, outputs: usize) -> Result<()> {
    const ALLOWED: [(usize, usize); 8] = [
        (1024, 2048),
        (2048, 1544),
        (2048, 2048),
        (2048, 3072),
        (2048, 3088),
        (2048, 6144),
        (2048, 64_000),
        (2048, 128_000),
    ];
    ensure!(
        ALLOWED.contains(&(width, outputs)),
        "{name}: unsupported LFM3 linear projection shape ({width}, {outputs})"
    );
    let x_shape = format!("[rows,{width}]");
    let w_shape = format!("[{outputs},{width}]");
    let out_shape = format!("[rows,{outputs}]");
    validate_abi(
        name,
        entry,
        &[
            ("x", "bfloat16", &x_shape, "in"),
            ("w", "bfloat16", &w_shape, "in"),
            ("out", "bfloat16", &out_shape, "out"),
        ],
        &[("rows", "int32")],
    )?;
    let g = &entry["geometry"];
    ensure!(
        g["width"] == width && g["outputs"] == outputs && g["output_dtype"] == "torch.bfloat16",
        "{name}: LFM3 linear geometry mismatch"
    );
    ensure_no_scratch(name, entry)
}

/// Validate a manifest entry belonging to the fused SM120 LFM3 program set.
/// Non-LFM3 names are ignored; obsolete/unfused or malformed `lfm3_*` entries fail closed.
/// A zero-waste twin `lfm3_{name}_live` (#322) is its exact program's record plus a trailing
/// `live_rows_ptr` (`int32 [1] in`) and `live_rows: true` geometry; `rope_tables` runs only at
/// startup and has none.
pub fn validate_record_entry(name: &str, entry: &Value) -> Result<()> {
    let Some(stem) = name.strip_prefix("lfm3_") else {
        return Ok(());
    };
    if let Some(exact) = name.strip_suffix("_live") {
        ensure!(stem != "rope_tables_live", "{name}: LFM3 RoPE tables have no live twin");
        let mut base = entry.clone();
        // `get_mut`, not `IndexMut`: a non-object entry must be an error, not a panic.
        let pointers = base
            .get_mut("pointers")
            .and_then(Value::as_array_mut)
            .with_context(|| format!("{name}: missing pointer table"))?;
        let live = pointers
            .pop()
            .with_context(|| format!("{name}: missing {}", crate::LIVE_ROWS_POINTER))?;
        ensure!(
            live["name"] == crate::LIVE_ROWS_POINTER
                && live["dtype"] == "int32"
                && live["shape"] == "[1]"
                && live["role"] == "in",
            "{name}: the trailing pointer must be {} (int32 [1] in)",
            crate::LIVE_ROWS_POINTER
        );
        let geometry = base
            .get_mut("geometry")
            .and_then(Value::as_object_mut)
            .with_context(|| format!("{name}: geometry must be an object"))?;
        ensure!(
            geometry.remove("live_rows") == Some(Value::Bool(true)),
            "{name}: geometry lacks live_rows: true"
        );
        return validate_record_entry(exact, &base).with_context(|| format!("{name}: live twin of {exact}"));
    }
    match stem {
        "rope_tables" => {
            validate_abi(
                name,
                entry,
                &[
                    ("cos", "bfloat16", "[positions,64]", "out"),
                    ("sin", "bfloat16", "[positions,64]", "out"),
                ],
                &[
                    ("positions", "int32"),
                    ("theta", "float32"),
                    ("factor", "float32"),
                    ("original_max", "float32"),
                    ("low_factor", "float32"),
                    ("high_factor", "float32"),
                ],
            )?;
            let g = &entry["geometry"];
            ensure!(
                g["rotary_span"] == HEAD_DIM && g["llama3"] == false,
                "{name}: LFM3 rope_tables geometry mismatch"
            );
            ensure_no_scratch(name, entry)
        }
        "rms_norm" => {
            validate_abi(
                name,
                entry,
                &[
                    ("x", "bfloat16", "[rows,2048]", "in"),
                    ("weight", "bfloat16", "[2048]", "in"),
                    ("out", "bfloat16", "[rows,2048]", "out"),
                ],
                &[("rows", "int32")],
            )?;
            ensure_norm_geometry(name, entry)?;
            ensure_no_scratch(name, entry)
        }
        "post_norm_residual" => {
            validate_abi(
                name,
                entry,
                &[
                    ("hidden", "bfloat16", "[rows,2048]", "in"),
                    ("branch", "bfloat16", "[rows,2048]", "in"),
                    ("post_weight", "bfloat16", "[2048]", "in"),
                    ("hidden_out", "bfloat16", "[rows,2048]", "out"),
                ],
                &[("rows", "int32")],
            )?;
            ensure_norm_geometry(name, entry)?;
            ensure_no_scratch(name, entry)
        }
        "post_norm_residual_pre_norm" => {
            validate_abi(
                name,
                entry,
                &[
                    ("hidden", "bfloat16", "[rows,2048]", "in"),
                    ("branch", "bfloat16", "[rows,2048]", "in"),
                    ("post_weight", "bfloat16", "[2048]", "in"),
                    ("pre_weight", "bfloat16", "[2048]", "in"),
                    ("hidden_out", "bfloat16", "[rows,2048]", "out"),
                    ("norm_out", "bfloat16", "[rows,2048]", "out"),
                ],
                &[("rows", "int32")],
            )?;
            ensure_norm_geometry(name, entry)?;
            ensure_no_scratch(name, entry)
        }
        _ => {
            if let Some(rest) = stem.strip_prefix("linear_") {
                let (w, o) = rest
                    .split_once('_')
                    .with_context(|| format!("{name}: malformed linear dimensions"))?;
                let width: usize = w.parse().with_context(|| format!("{name}: invalid width"))?;
                let outputs: usize = o.parse().with_context(|| format!("{name}: invalid outputs"))?;
                return validate_linear(name, entry, width, outputs);
            }
            let (world, op) = if let Some(op) = stem.strip_prefix("tp1_") {
                (1usize, op)
            } else if let Some(op) = stem.strip_prefix("tp2_") {
                (2usize, op)
            } else {
                bail!("{name}: unsupported or obsolete unfused LFM3 program");
            };
            let channels = WIDTH / world;
            let vocab = VOCAB_SIZE / world;
            match op {
                "embed" => {
                    let table_shape = format!("[{vocab},{WIDTH}]");
                    validate_abi(
                        name,
                        entry,
                        &[
                            ("table", "bfloat16", &table_shape, "in"),
                            ("tokens", "int32", "[rows]", "in"),
                            ("out", "bfloat16", "[rows,2048]", "out"),
                        ],
                        &[("rows", "int32"), ("vocab_start", "int32")],
                    )?;
                    let g = &entry["geometry"];
                    ensure!(
                        g["vocab"] == vocab && g["width"] == WIDTH,
                        "{name}: LFM3 embed geometry mismatch"
                    );
                    ensure_no_scratch(name, entry)
                }
                "conv" => {
                    let proj_shape = format!("[rows,3,{channels}]");
                    let weight_shape = format!("[{channels},7]");
                    let history_shape = format!("[slots,7,{channels}]");
                    let out_shape = format!("[rows,{channels}]");
                    validate_abi(
                        name,
                        entry,
                        &[
                            ("proj", "bfloat16", &proj_shape, "in"),
                            ("weight", "bfloat16", &weight_shape, "in"),
                            ("history", "bfloat16", &history_shape, "inout"),
                            ("first", "int32", "[rows]", "in"),
                            ("slots", "int32", "[rows]", "in"),
                            ("out", "bfloat16", &out_shape, "out"),
                        ],
                        &[("rows", "int32"), ("history_stride", "int64")],
                    )?;
                    let g = &entry["geometry"];
                    ensure!(
                        g["channels"] == channels
                            && g["taps"] == 7
                            && g["history"] == "oldest_first"
                            && g["cache_abi"] == 1,
                        "{name}: LFM3 conv geometry mismatch"
                    );
                    ensure_no_scratch(name, entry)
                }
                "ffn" => {
                    let slice = INTERMEDIATE / world;
                    let w1_shape = format!("[1,{slice},1024]");
                    let s_bytes = slice * (WIDTH / 16) + 8;
                    let s_shape = format!("[{s_bytes}]");
                    let w2_shape = format!("[1,{WIDTH},{}]", slice / 2);
                    validate_abi(
                        name,
                        entry,
                        &[
                            ("x", "bfloat16", "[rows,2048]", "in"),
                            ("ids", "int32", "[rows,1]", "in"),
                            ("weights", "float32", "[rows,1]", "in"),
                            ("w1", "uint8", &w1_shape, "in"),
                            ("s1", "uint8", &s_shape, "in"),
                            ("w3", "uint8", &w1_shape, "in"),
                            ("s3", "uint8", &s_shape, "in"),
                            ("w2", "uint8", &w2_shape, "in"),
                            ("s2", "uint8", &s_shape, "in"),
                            ("out", "bfloat16", "[rows,2048]", "out"),
                            ("scratch", "uint8", "[fp8_moe_scratch_bytes]", "scratch"),
                        ],
                        &[("rows", "int32")],
                    )?;
                    let g = &entry["geometry"];
                    ensure!(
                        g["hidden"] == WIDTH
                            && g["experts"] == 1
                            && g["top_k"] == 1
                            && g["intermediate"] == INTERMEDIATE
                            && g["tp"] == world
                            && g["slice"] == slice
                            && g["route"] == "stream"
                            && g["weights"] == "nvfp4"
                            && g["activations"] == "a4"
                            && g["activation"] == "silu_bf16_product",
                        "{name}: LFM3 ffn geometry mismatch"
                    );
                    if let Some(scratch) = entry.get("scratch_bytes_at_capacity") {
                        let map = scratch
                            .as_object()
                            .with_context(|| format!("{name}: invalid scratch_bytes_at_capacity"))?;
                        ensure!(
                            map.len() == 1
                                && map.get("scratch").and_then(Value::as_u64).is_some_and(|n| n > 0),
                            "{name}: LFM3 ffn requires positive scratch"
                        );
                    }
                    Ok(())
                }
                _ => {
                    if let Some(tag) = op.strip_prefix("qkvg_post_full_") {
                        let layout = parse_layout(tag, false)
                            .with_context(|| format!("{name}: unsupported full KV format {tag}"))?;
                        return validate_qkvg_post(name, entry, world, false, layout);
                    }
                    if let Some(tag) = op.strip_prefix("qkvg_post_swa_") {
                        let layout = parse_layout(tag, true)
                            .with_context(|| format!("{name}: unsupported SWA KV format {tag}"))?;
                        return validate_qkvg_post(name, entry, world, true, layout);
                    }
                    if let Some(tag) = op.strip_prefix("full_gated_") {
                        let layout = parse_layout(tag, false)
                            .with_context(|| format!("{name}: unsupported full KV format {tag}"))?;
                        return validate_full_gated(name, entry, world, layout);
                    }
                    if let Some(tag) = op.strip_prefix("swa_gated_") {
                        let layout = parse_layout(tag, true)
                            .with_context(|| format!("{name}: unsupported SWA KV format {tag}"))?;
                        return validate_swa_gated(name, entry, world, layout);
                    }
                    bail!("{name}: unsupported or obsolete unfused LFM3 program");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ptr(name: &str, dtype: &str, shape: &str, role: &str) -> Value {
        json!({"name": name, "dtype": dtype, "shape": shape, "role": role})
    }

    fn scalar(name: &str, ty: &str) -> Value {
        json!({"name": name, "type": ty})
    }

    /// Synthesize the exact 50-program SM120 fused LFM3 manifest matching sparkinfer @ 94d7f416.
    fn fused_entries(capacity: usize) -> Vec<Value> {
        let mut entries = vec![
            json!({
                "name": "lfm3_rope_tables",
                "pointers": [
                    ptr("cos", "bfloat16", "[positions,64]", "out"),
                    ptr("sin", "bfloat16", "[positions,64]", "out"),
                ],
                "scalars": [
                    scalar("positions", "int32"),
                    scalar("theta", "float32"),
                    scalar("factor", "float32"),
                    scalar("original_max", "float32"),
                    scalar("low_factor", "float32"),
                    scalar("high_factor", "float32"),
                ],
                "geometry": {"rotary_span": 128, "llama3": false},
                "scratch_bytes_at_capacity": {},
            }),
            json!({
                "name": "lfm3_rms_norm",
                "pointers": [
                    ptr("x", "bfloat16", "[rows,2048]", "in"),
                    ptr("weight", "bfloat16", "[2048]", "in"),
                    ptr("out", "bfloat16", "[rows,2048]", "out"),
                ],
                "scalars": [scalar("rows", "int32")],
                "geometry": {"width": 2048, "eps": 1e-5, "round_normalized_before_weight": true},
                "scratch_bytes_at_capacity": {},
            }),
            json!({
                "name": "lfm3_post_norm_residual",
                "pointers": [
                    ptr("hidden", "bfloat16", "[rows,2048]", "in"),
                    ptr("branch", "bfloat16", "[rows,2048]", "in"),
                    ptr("post_weight", "bfloat16", "[2048]", "in"),
                    ptr("hidden_out", "bfloat16", "[rows,2048]", "out"),
                ],
                "scalars": [scalar("rows", "int32")],
                "geometry": {"width": 2048, "eps": 1e-5, "round_normalized_before_weight": true},
                "scratch_bytes_at_capacity": {},
            }),
            json!({
                "name": "lfm3_post_norm_residual_pre_norm",
                "pointers": [
                    ptr("hidden", "bfloat16", "[rows,2048]", "in"),
                    ptr("branch", "bfloat16", "[rows,2048]", "in"),
                    ptr("post_weight", "bfloat16", "[2048]", "in"),
                    ptr("pre_weight", "bfloat16", "[2048]", "in"),
                    ptr("hidden_out", "bfloat16", "[rows,2048]", "out"),
                    ptr("norm_out", "bfloat16", "[rows,2048]", "out"),
                ],
                "scalars": [scalar("rows", "int32")],
                "geometry": {"width": 2048, "eps": 1e-5, "round_normalized_before_weight": true},
                "scratch_bytes_at_capacity": {},
            }),
        ];
        for (width, outputs) in [
            (1024, 2048),
            (2048, 1544),
            (2048, 2048),
            (2048, 3072),
            (2048, 3088),
            (2048, 6144),
            (2048, 64_000),
            (2048, 128_000),
        ] {
            entries.push(json!({
                "name": format!("lfm3_linear_{width}_{outputs}"),
                "pointers": [
                    ptr("x", "bfloat16", &format!("[rows,{width}]"), "in"),
                    ptr("w", "bfloat16", &format!("[{outputs},{width}]"), "in"),
                    ptr("out", "bfloat16", &format!("[rows,{outputs}]"), "out"),
                ],
                "scalars": [scalar("rows", "int32")],
                "geometry": {"width": width, "outputs": outputs, "output_dtype": "torch.bfloat16"},
                "scratch_bytes_at_capacity": {},
            }));
        }
        for world in [1usize, 2] {
            let heads = FULL_HEADS / world;
            let kv_heads = FULL_KV_HEADS / world;
            let channels = WIDTH / world;
            let vocab = VOCAB_SIZE / world;
            let slice = INTERMEDIATE / world;
            let s_bytes = slice * (WIDTH / 16) + 8;
            let in_width = qkvg_width(world);
            entries.push(json!({
                "name": format!("lfm3_tp{world}_embed"),
                "pointers": [
                    ptr("table", "bfloat16", &format!("[{vocab},2048]"), "in"),
                    ptr("tokens", "int32", "[rows]", "in"),
                    ptr("out", "bfloat16", "[rows,2048]", "out"),
                ],
                "scalars": [scalar("rows", "int32"), scalar("vocab_start", "int32")],
                "geometry": {"vocab": vocab, "width": 2048},
                "scratch_bytes_at_capacity": {},
            }));
            entries.push(json!({
                "name": format!("lfm3_tp{world}_conv"),
                "pointers": [
                    ptr("proj", "bfloat16", &format!("[rows,3,{channels}]"), "in"),
                    ptr("weight", "bfloat16", &format!("[{channels},7]"), "in"),
                    ptr("history", "bfloat16", &format!("[slots,7,{channels}]"), "inout"),
                    ptr("first", "int32", "[rows]", "in"),
                    ptr("slots", "int32", "[rows]", "in"),
                    ptr("out", "bfloat16", &format!("[rows,{channels}]"), "out"),
                ],
                "scalars": [scalar("rows", "int32"), scalar("history_stride", "int64")],
                "geometry": {"channels": channels, "taps": 7, "max_rows": capacity, "history": "oldest_first", "cache_abi": 1},
                "scratch_bytes_at_capacity": {},
            }));
            entries.push(json!({
                "name": format!("lfm3_tp{world}_ffn"),
                "pointers": [
                    ptr("x", "bfloat16", "[rows,2048]", "in"),
                    ptr("ids", "int32", "[rows,1]", "in"),
                    ptr("weights", "float32", "[rows,1]", "in"),
                    ptr("w1", "uint8", &format!("[1,{slice},1024]"), "in"),
                    ptr("s1", "uint8", &format!("[{s_bytes}]"), "in"),
                    ptr("w3", "uint8", &format!("[1,{slice},1024]"), "in"),
                    ptr("s3", "uint8", &format!("[{s_bytes}]"), "in"),
                    ptr("w2", "uint8", &format!("[1,2048,{}]", slice / 2), "in"),
                    ptr("s2", "uint8", &format!("[{s_bytes}]"), "in"),
                    ptr("out", "bfloat16", "[rows,2048]", "out"),
                    ptr("scratch", "uint8", "[fp8_moe_scratch_bytes]", "scratch"),
                ],
                "scalars": [scalar("rows", "int32")],
                "geometry": {
                    "hidden": 2048, "experts": 1, "top_k": 1, "intermediate": 7680,
                    "tp": world, "slice": slice, "route": "stream", "weights": "nvfp4",
                    "activations": "a4", "activation": "silu_bf16_product",
                    "scale_convention": "modelopt",
                    "arithmetic_routes": [{"end_rows": capacity, "route_id": 0}],
                },
                "scratch_bytes_at_capacity": {"scratch": if world == 1 { 39_924_736 } else { 30_800_896 }},
            }));
            for &layout in GqaRowServingLayout::ALL {
                let tag = layout.program_tag();
                let (cache_dtype, cache_width, record_bytes) = cache_operand(layout, kv_heads);
                let split_cap = capacity.max(MAX_SPLITS);
                entries.push(json!({
                    "name": format!("lfm3_tp{world}_qkvg_post_full_{tag}"),
                    "pointers": [
                        ptr("qkvg", "bfloat16", &format!("[rows,{in_width}]"), "in"),
                        ptr("q_weight", "bfloat16", "[128]", "in"),
                        ptr("k_weight", "bfloat16", "[128]", "in"),
                        ptr("cos", "bfloat16", "[positions,64]", "in"),
                        ptr("sin", "bfloat16", "[positions,64]", "in"),
                        ptr("positions", "int64", "[rows]", "in"),
                        ptr("slots", "int64", "[rows]", "in"),
                        ptr("query", "bfloat16", &format!("[rows,{heads},128]"), "out"),
                        ptr("cache", cache_dtype, &format!("[slots,{cache_width}]"), "inout"),
                        ptr("gate", "bfloat16", &format!("[rows,{heads}]"), "out"),
                    ],
                    "scalars": [scalar("rows", "int32")],
                    "geometry": {
                        "heads": heads, "kv_heads": kv_heads, "head_dim": 128,
                        "in_width": in_width, "active_pairs": 32, "pair_stride": 64,
                        "eps": 1e-5, "round_normalized_before_weight": true,
                        "kv_format": layout.label(), "record_bytes": record_bytes,
                        "with_gate": true,
                    },
                    "scratch_bytes_at_capacity": {},
                }));
                entries.push(json!({
                    "name": format!("lfm3_tp{world}_full_gated_{tag}"),
                    "pointers": [
                        ptr("q", "bfloat16", &format!("[rows,{heads},128]"), "in"),
                        ptr("cache", cache_dtype, &format!("[page_slots,{cache_width}]"), "in"),
                        ptr("positions", "int64", "[rows]", "in"),
                        ptr("pages", "int32", "[rows|1,table_stride]", "in"),
                        ptr("gate", "bfloat16", &format!("[rows,{heads}]"), "in"),
                        ptr("out", "bfloat16", &format!("[rows,{heads},128]"), "out"),
                        ptr("scratch", "uint8", "[attention_scratch_bytes]", "scratch"),
                    ],
                    "scalars": [
                        scalar("rows", "int32"),
                        scalar("table_stride", "int32"),
                        scalar("splits", "int32"),
                    ],
                    "geometry": {
                        "heads": heads, "kv_heads": kv_heads, "head_dim": 128,
                        "kv_format": layout.label(), "record_bytes": record_bytes,
                        "max_rows": capacity, "page_rows": 64, "window": 0,
                        "gated": true, "max_splits": 32, "split_row_capacity": split_cap,
                    },
                    "scratch_bytes_at_capacity": {
                        "scratch": full_attention_scratch_bytes(split_cap, heads),
                    },
                }));
                if matches!(layout, GqaRowServingLayout::Bf16 | GqaRowServingLayout::Fp8 | GqaRowServingLayout::I8) {
                    entries.push(json!({
                        "name": format!("lfm3_tp{world}_qkvg_post_swa_{tag}"),
                        "pointers": [
                            ptr("qkvg", "bfloat16", &format!("[rows,{in_width}]"), "in"),
                            ptr("q_weight", "bfloat16", "[128]", "in"),
                            ptr("k_weight", "bfloat16", "[128]", "in"),
                            ptr("cos", "bfloat16", "[positions,64]", "in"),
                            ptr("sin", "bfloat16", "[positions,64]", "in"),
                            ptr("positions", "int64", "[rows]", "in"),
                            ptr("slots", "int64", "[rows]", "in"),
                            ptr("query", "bfloat16", &format!("[rows,{heads},128]"), "out"),
                            ptr("cache", cache_dtype, &format!("[slots,{cache_width}]"), "inout"),
                            ptr("gate", "bfloat16", &format!("[rows,{heads}]"), "out"),
                        ],
                        "scalars": [scalar("rows", "int32")],
                        "geometry": {
                            "heads": heads, "kv_heads": kv_heads, "head_dim": 128,
                            "in_width": in_width, "active_pairs": 64, "pair_stride": 64,
                            "eps": 1e-5, "round_normalized_before_weight": true,
                            "kv_format": layout.label(), "record_bytes": record_bytes,
                            "with_gate": true,
                        },
                        "scratch_bytes_at_capacity": {},
                    }));
                    entries.push(json!({
                        "name": format!("lfm3_tp{world}_swa_gated_{tag}"),
                        "pointers": [
                            ptr("q", "bfloat16", &format!("[rows,{heads},128]"), "in"),
                            ptr("step", cache_dtype, &format!("[rows,{cache_width}]"), "in"),
                            ptr("ring", cache_dtype, &format!("[slots*ring_rows,{cache_width}]"), "inout"),
                            ptr("positions", "int64", "[rows]", "in"),
                            ptr("ring_slots", "int64", "[rows]", "in"),
                            ptr("first", "int32", "[rows]", "in"),
                            ptr("gate", "bfloat16", &format!("[rows,{heads}]"), "in"),
                            ptr("out", "bfloat16", &format!("[rows,{heads},128]"), "out"),
                        ],
                        "scalars": [scalar("rows", "int32"), scalar("ring_rows", "int32")],
                        "geometry": {
                            "heads": heads, "kv_heads": kv_heads, "head_dim": 128,
                            "kv_format": layout.label(), "record_bytes": record_bytes,
                            "max_rows": capacity, "page_rows": 64, "window": 256,
                            "gated": true, "runtime_ring_stride": true,
                        },
                        "scratch_bytes_at_capacity": {},
                    }));
                }
            }
        }
        entries
    }

    #[test]
    fn fused_lfm3_abi_matches_exported_sm120_contract_and_rejects_mutations() -> Result<()> {
        assert_eq!(qkvg_width(1), 3088);
        assert_eq!(qkvg_width(2), 1544);
        assert_eq!(full_attention_scratch_bytes(4096, 16), 33_816_576);
        assert_eq!(full_attention_scratch_bytes(4096, 8), 16_908_288);
        for heads in [8usize, 16] {
            for cap in [32usize, 64, 512, 4096] {
                assert_eq!(
                    checked_full_attention_scratch_bytes(cap, heads)?,
                    full_attention_scratch_bytes(cap, heads),
                    "cap={cap} heads={heads}"
                );
            }
        }
        assert!(checked_full_attention_scratch_bytes(usize::MAX, 16).is_err());
        assert!(checked_full_attention_scratch_bytes(usize::MAX / 16, 16).is_err());

        // Verify exact record_bytes parity against sparkinfer @ 94d7f416 receipts.
        for (layout, tp1, tp2) in [
            (GqaRowServingLayout::Bf16, 2048, 1024),
            (GqaRowServingLayout::Fp8, 1056, 528),
            (GqaRowServingLayout::I8, 1072, 544),
            (GqaRowServingLayout::I8I4, 816, 416),
            (GqaRowServingLayout::I4, 560, 288),
        ] {
            assert_eq!(layout.record_bytes(4, 128), tp1, "tp1 {}", layout.label());
            assert_eq!(layout.record_bytes(2, 128), tp2, "tp2 {}", layout.label());
        }

        let entries = fused_entries(4096);
        assert_eq!(entries.len(), 50);
        for entry in &entries {
            let name = entry["name"].as_str().unwrap();
            validate_record_entry(name, entry)?;
            // Pointer dtype/shape/role mutations must fail closed.
            for field in ["dtype", "shape", "role"] {
                let mut mutant = entry.clone();
                mutant["pointers"][0][field] = json!("wrong");
                assert!(validate_record_entry(name, &mutant).is_err(), "{name} {field}");
            }
            // Scalar mutation must fail closed.
            let mut mutant = entry.clone();
            mutant["scalars"][0]["type"] = json!("uint8");
            assert!(validate_record_entry(name, &mutant).is_err(), "{name} scalar");
        }
        // Obsolete unfused LFM3 names must fail closed.
        for obsolete in [
            "lfm3_residual",
            "lfm3_rms",
            "lfm3_tp1_gate",
            "lfm3_tp1_pack_fp8",
            "lfm3_tp1_full_fp8",
            "lfm3_tp2_swa_bf16",
            "lfm3_norm_h16",
            "lfm3_rope_h16_p32",
            "lfm3_linear_2048_512",
            "lfm3_tp1_qkvg_post_swa_i4",
            "lfm3_tp2_swa_gated_i8_i4",
        ] {
            assert!(
                validate_record_entry(obsolete, &json!({"name": obsolete})).is_err(),
                "{obsolete} should fail closed"
            );
        }
        // Non-LFM3 names pass through untouched.
        validate_record_entry("qwen35_attn_post_kv_i8", &json!({}))?;
        Ok(())
    }

    /// The exact record plus `live_rows_ptr` and `live_rows: true`, as SparkInfer #367 exports it.
    fn live_twin(entry: &Value) -> (String, Value) {
        let mut live = entry.clone();
        let name = format!("{}_live", entry["name"].as_str().unwrap());
        live["name"] = json!(name);
        live["pointers"].as_array_mut().unwrap().push(ptr("live_rows_ptr", "int32", "[1]", "in"));
        live["geometry"]["live_rows"] = json!(true);
        (name, live)
    }

    #[test]
    fn live_twins_validate_as_their_exact_record_plus_the_live_word() -> Result<()> {
        for entry in fused_entries(4096) {
            let (name, live) = live_twin(&entry);
            if name == "lfm3_rope_tables_live" {
                assert!(validate_record_entry(&name, &live).is_err(), "RoPE tables run only at startup");
                continue;
            }
            validate_record_entry(&name, &live)?;
            // The exact record's own drift still fails closed through the twin.
            let mut mutant = live.clone();
            mutant["pointers"][0]["dtype"] = json!("wrong");
            assert!(validate_record_entry(&name, &mutant).is_err(), "{name} exact ABI");
            // Missing, misplaced or retyped live word fails closed.
            let mut mutant = live.clone();
            mutant["pointers"].as_array_mut().unwrap().pop();
            assert!(validate_record_entry(&name, &mutant).is_err(), "{name} no live word");
            for (field, value) in [("name", "rows_ptr"), ("dtype", "int64"), ("shape", "[rows]"), ("role", "out")] {
                let mut mutant = live.clone();
                let last = mutant["pointers"].as_array().unwrap().len() - 1;
                mutant["pointers"][last][field] = json!(value);
                assert!(validate_record_entry(&name, &mutant).is_err(), "{name} live {field}");
            }
            let mut mutant = live.clone();
            mutant["pointers"].as_array_mut().unwrap().insert(0, ptr("live_rows_ptr", "int32", "[1]", "in"));
            mutant["pointers"].as_array_mut().unwrap().pop();
            assert!(validate_record_entry(&name, &mutant).is_err(), "{name} leading live word");
            // An exact record under a live name, or a live flag on an exact name, fails closed.
            let mut mutant = live.clone();
            mutant["geometry"].as_object_mut().unwrap().remove("live_rows");
            assert!(validate_record_entry(&name, &mutant).is_err(), "{name} no live_rows");
            assert!(validate_record_entry(&name, &entry).is_err(), "{name} exact record");
            assert!(validate_record_entry(entry["name"].as_str().unwrap(), &live).is_err(), "{name} as exact");
        }
        Ok(())
    }

    #[test]
    fn malformed_live_twins_fail_closed_without_panicking() {
        let (name, live) = fused_entries(4096)
            .iter()
            .map(live_twin)
            .find(|(name, _)| name != "lfm3_rope_tables_live")
            .expect("a live-capable LFM3 record");
        let mut malformed = vec![json!(null), json!([]), json!("record"), json!(7)];
        for (field, value) in [("pointers", json!(null)), ("pointers", json!({})), ("geometry", json!(null)), ("geometry", json!([]))] {
            let mut mutant = live.clone();
            mutant[field] = value;
            malformed.push(mutant);
        }
        for field in ["pointers", "geometry"] {
            let mut mutant = live.clone();
            mutant.as_object_mut().unwrap().remove(field);
            malformed.push(mutant);
        }
        for entry in malformed {
            assert!(validate_record_entry(&name, &entry).is_err(), "{name}: {entry}");
        }
    }
}
