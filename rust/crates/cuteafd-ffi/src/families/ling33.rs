//! What Ling-3.3-flash's own programs must attest before the engine binds them. The engine sizes the open blocks, the
//! replay rows and the index pages from the numbers here; a program built for other ones is refused by name.
use crate::programs::ProgramSpec;
use anyhow::{ensure, Context, Result};
use cuteafd_core::MlaKvLayout;
use serde_json::{json, Value};

/// One sequence's open block in one MLA layer: a count, the phases of its first token and up to 3 raw keys with gates.
pub const TAIL_BYTES: usize = 1680;
/// One row of a step that may still be rejected: raw key, gate and phases.
pub const INDEX_REPLAY_ROW_BYTES: usize = 640;
/// Tokens of a block, which has one index key.
pub const BLOCK_TOKENS: usize = 4;
/// Blocks of an index page. A page has the keys of all its blocks first, then their scales.
pub const INDEX_PAGE_BLOCKS: usize = 64;
/// A block's key: E4M3 values.
pub const INDEX_KEY_BYTES: usize = 128;
/// A block's FP32 scale.
pub const INDEX_SCALE_BYTES: usize = 4;
pub const INDEX_PAGE_BYTES: usize = INDEX_PAGE_BLOCKS * (INDEX_KEY_BYTES + INDEX_SCALE_BYTES);
/// Blocks an indexer selects.
pub const SELECTED_BLOCKS: usize = 512;
/// Records a row attends to at most: those of the selected blocks and of the open one, filled up to whole tiles.
pub const ATTENDED_RECORDS: usize = 2112;
/// A row with up to this many tokens attends to all of them.
pub const DENSE_TOKENS: usize = 2051;

/// The programs with numbers to check, by what they are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Norm,
    KdaCore,
    KdaCommit,
    RankPack,
    Absorb,
    IndexProducer,
    IndexTopk,
    IndexExpand,
    Attention,
    GateValues,
}

fn expected(kind: Kind) -> Value {
    match kind {
        Kind::Norm => json!({"hidden": 4096, "eps": 1e-6, "head_split": false}),
        Kind::KdaCore => json!({"hidden": 4096, "kda_head_dim": 128, "conv_kernel": 4, "gate_lower_bound": -5.0, "norm_eps": 1e-6,
            "output_gate": "full_rank", "output_kind": "norm", "projected_inputs": true, "round_qk": true, "kda_beta": "f32",
            "kda_conv_round": "bf16", "kda_gate": "lower_bound", "kda_l2_eps": 1e-6, "kda_qk_round": "bf16", "kda_onorm_eps": 1e-6,
            "kda_onorm_gate": "sigmoid"}),
        Kind::KdaCommit => json!({"tail_bytes": TAIL_BYTES, "index_replay_row_bytes": INDEX_REPLAY_ROW_BYTES}),
        Kind::RankPack => json!({"split_qkv_a": true, "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_rope_dim": 64, "norm_eps": 1e-6,
            "mla_norm_round": "f32", "mrope_layout": "video_rope", "mrope_section": [8, 12, 12], "rope_pairing": "interleaved",
            "rope_phase_round": "bf16", "page_rows": 64}),
        Kind::Absorb => json!({"qk_nope_dim": 128, "qk_rope_dim": 64, "kv_lora_rank": 512, "transposed_w_kc_strides": [65536, 128, 1],
            "mrope_layout": "video_rope", "mrope_section": [8, 12, 12], "rope_pairing": "interleaved", "rope_phase_round": "bf16"}),
        Kind::IndexProducer => json!({"hidden": 4096, "q_lora_rank": 1536, "index_heads": 32, "index_head_dim": 128,
            "kpool": BLOCK_TOKENS, "eps": 1e-6, "k_norm_order": "post_pool", "weight_scale": 1.0, "mrope_layout": "video_rope",
            "mrope_section": [8, 12, 12], "rope_pairing": "interleaved_leading_64", "rope_phase_round": "bf16",
            "tail_bytes": TAIL_BYTES, "replay_row_bytes": INDEX_REPLAY_ROW_BYTES, "index_page_bytes": INDEX_PAGE_BYTES}),
        Kind::IndexTopk => json!({"topk": SELECTED_BLOCKS, "heads": 32, "kpool": BLOCK_TOKENS, "index_page_bytes": INDEX_PAGE_BYTES}),
        Kind::IndexExpand => json!({"pools": SELECTED_BLOCKS, "kpool": BLOCK_TOKENS, "width": ATTENDED_RECORDS, "dense_limit": DENSE_TOKENS}),
        Kind::Attention => json!({"topk": ATTENDED_RECORDS, "mla_softmax_scale": "qk_head_dim"}),
        Kind::GateValues => json!({"kv_lora_rank": 512, "v_head_dim": 128, "transposed_w_vc_strides": [65536, 512, 1],
            "mla_gate_input": "normed", "mla_gate_round": "bf16", "gate_granularity": "head_wise"}),
    }
}

/// -5 and -5.0 are the same number.
fn same(found: &Value, expected: &Value) -> bool {
    found == expected || found.as_f64().is_some_and(|number| Some(number) == expected.as_f64())
}

/// Refuses `spec` unless it was built for Ling-3.3-flash with the arithmetic and the sizes of `kind`.
pub fn check(kind: Kind, spec: &ProgramSpec) -> Result<()> {
    let geometry = &spec.geometry;
    ensure!(geometry["family"] == "ling33", "{} was not built for Ling-3.3-flash", spec.name);
    for (key, expected) in expected(kind).as_object().expect("an object") {
        ensure!(same(&geometry[key], expected), "{}: {key} is {}, and Ling-3.3-flash needs {expected}", spec.name, geometry[key]);
    }
    ensure!(kind != Kind::Attention || zeroes_masked_values(geometry), "{} multiplies masked FP8 values, or its KV records are unknown ({})",
        spec.name, geometry["kv_cache_tag"]);
    Ok(())
}

/// Integer records always carry a masked value as zero. Over FP8 records it is a switch of the export. A program that does
/// not say which records it reads passes for neither.
fn zeroes_masked_values(geometry: &Value) -> bool {
    match geometry["kv_cache_tag"].as_str().and_then(|tag| super::ling3::kv_mode_from_tag(tag).ok()) {
        Some(MlaKvLayout::Fp8) => geometry["zero_masked_v"] == true,
        Some(_) => true,
        None => false,
    }
}

/// A number of `spec`'s geometry.
pub fn number(spec: &ProgramSpec, key: &str) -> Result<usize> {
    let value = spec.geometry[key].as_u64().with_context(|| format!("{} does not say its {key}", spec.name))?;
    Ok(usize::try_from(value)?)
}

/// Bytes of one KDA layer's replay rows, which the core writes and the commit reads.
pub fn kda_replay_bytes(spec: &ProgramSpec) -> Result<usize> { number(spec, "replay_bytes") }

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(geometry: Value) -> ProgramSpec {
        ProgramSpec { name: "ling33_index_expand".into(), pointers: Vec::new(), scalar_kinds: Vec::new(), scratch: Default::default(),
            capacity_rows: 4096, geometry }
    }

    #[test]
    fn a_program_of_another_family_or_size_is_refused_by_name() {
        let good = json!({"family": "ling33", "pools": 512, "kpool": 4, "width": 2112, "dense_limit": 2051});
        check(Kind::IndexExpand, &spec(good.clone())).unwrap();
        let mut other = good.clone();
        other["family"] = "glmf".into();
        assert!(check(Kind::IndexExpand, &spec(other)).unwrap_err().to_string().contains("not built for Ling-3.3"));
        let mut narrow = good;
        narrow["width"] = 2048.into();
        let error = check(Kind::IndexExpand, &spec(narrow)).unwrap_err().to_string();
        assert!(error.contains("ling33_index_expand: width is 2048") && error.contains("2112"), "{error}");
    }

    #[test]
    fn attention_over_fp8_records_must_zero_masked_values() {
        let attention = |tag: &str, zeroes: bool| {
            let mut geometry = json!({"family": "ling33", "topk": 2112, "mla_softmax_scale": "qk_head_dim", "kv_cache_tag": tag});
            if zeroes {
                geometry["zero_masked_v"] = true.into();
            }
            check(Kind::Attention, &spec(geometry))
        };
        attention("fp8", true).unwrap();
        attention("i8", false).unwrap();
        assert!(attention("fp8", false).unwrap_err().to_string().contains("masked FP8 values"));
        assert!(attention("fp9", true).unwrap_err().to_string().contains("records are unknown (\"fp9\")"));
        let untagged = json!({"family": "ling33", "topk": 2112, "mla_softmax_scale": "qk_head_dim", "zero_masked_v": true});
        assert!(check(Kind::Attention, &spec(untagged)).unwrap_err().to_string().contains("records are unknown (null)"));
    }

    #[test]
    fn whole_and_fractional_numbers_compare_equal() {
        assert!(same(&json!(-5), &json!(-5.0)) && same(&json!(1), &json!(1.0)) && !same(&json!(1e-5), &json!(1e-6)));
    }
}
