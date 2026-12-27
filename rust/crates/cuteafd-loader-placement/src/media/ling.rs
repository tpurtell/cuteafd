//! Native still tower shared by Ling-3.2-flash and Ling-3.3-flash.
use crate::serving_capacity::WeightArenaLayout;
use anyhow::{Result, ensure};

pub const MAX_MERGED_ROWS: usize = 4096;
pub const HIDDEN: usize = 1152;
pub const INTERMEDIATE: usize = 4304;
pub const MERGE_WIDTH: usize = 4 * HIDDEN;
pub const PROJECTOR_HIDDEN: usize = 4096;
pub const OUTPUT_WIDTH: usize = 4096;
const CHUNK: usize = 4096;
pub const BLAS_BYTES: usize = 4 * 1024 * 1024;

pub fn expected_tensors() -> Vec<(String, Vec<usize>)> {
    let mut out = vec![
        (
            "model.visual.patch_embed.proj.weight".into(),
            vec![HIDDEN, 3, 2, 16, 16],
        ),
        ("model.visual.patch_embed.proj.bias".into(), vec![HIDDEN]),
        ("model.visual.pos_embed.weight".into(), vec![2304, HIDDEN]),
    ];
    for layer in 0..27 {
        for (tail, shape) in [
            ("attn.qkv.weight", vec![3 * HIDDEN, HIDDEN]),
            ("attn.qkv.bias", vec![3 * HIDDEN]),
            ("attn.proj.weight", vec![HIDDEN, HIDDEN]),
            ("attn.proj.bias", vec![HIDDEN]),
            ("mlp.linear_fc1.weight", vec![INTERMEDIATE, HIDDEN]),
            ("mlp.linear_fc1.bias", vec![INTERMEDIATE]),
            ("mlp.linear_fc2.weight", vec![HIDDEN, INTERMEDIATE]),
            ("mlp.linear_fc2.bias", vec![HIDDEN]),
            ("norm1.weight", vec![HIDDEN]),
            ("norm2.weight", vec![HIDDEN]),
            ("norm1.bias", vec![HIDDEN]),
            ("norm2.bias", vec![HIDDEN]),
        ] {
            out.push((format!("model.visual.blocks.{layer}.{tail}"), shape));
        }
    }
    out.extend([
        ("model.visual.merger.norm.weight".into(), vec![HIDDEN]),
        ("model.visual.merger.norm.bias".into(), vec![HIDDEN]),
        (
            "linear_proj.0.weight".into(),
            vec![PROJECTOR_HIDDEN, MERGE_WIDTH],
        ),
        ("linear_proj.0.bias".into(), vec![PROJECTOR_HIDDEN]),
        (
            "linear_proj.2.weight".into(),
            vec![OUTPUT_WIDTH, PROJECTOR_HIDDEN],
        ),
        ("linear_proj.2.bias".into(), vec![OUTPUT_WIDTH]),
    ]);
    out
}

/// Native scratch_qwen layout with the narrower external projector.
/// The finite still cap bounds every product below; the arena computes all
/// alignments and cumulative extents with checked arithmetic.
pub fn tower_scratch(rows: usize, owner: &str, label: &str) -> Result<WeightArenaLayout> {
    ensure!(
        (1..=MAX_MERGED_ROWS).contains(&rows),
        "{label} rows outside 1..={MAX_MERGED_ROWS}"
    );
    let n = rows * 4;
    let sizes = [
        ("x", n * HIDDEN * 4),
        ("xt", n * HIDDEN * 4),
        ("norm", n * HIDDEN * 2),
        ("patches", n * 1536 * 2),
        ("q", n * HIDDEN * 2),
        ("k", n * HIDDEN * 2),
        ("v", n * HIDDEN * 2),
        ("attn", n * HIDDEN * 2),
        ("output", rows * OUTPUT_WIDTH * 2),
        ("qkv", CHUNK * HIDDEN * 3 * 4),
        ("proj", CHUNK * HIDDEN * 4),
        ("gu", CHUNK * INTERMEDIATE * 4),
        ("mlp", CHUNK * INTERMEDIATE * 2),
        ("fc1", CHUNK * PROJECTOR_HIDDEN * 4),
        ("gelu", CHUNK * PROJECTOR_HIDDEN * 2),
        ("fc2", CHUNK * OUTPUT_WIDTH * 4),
        ("rgb", n * 16 * 16 * 3),
        ("lut", 3 * 256 * 4),
        ("hw_row", n * 2 * 4),
        ("pos_indices", n * 4 * 4),
        ("pos_weights", n * 4 * 4),
        // AOT strides use the raw capacity even at smaller still caps.
        ("lse", MAX_MERGED_ROWS * 4 * 16 * 4),
        ("cu_seqlens", 2 * 4),
        ("blas", BLAS_BYTES),
    ];
    WeightArenaLayout::new(
        owner,
        sizes.into_iter().map(|(name, bytes)| (name.into(), bytes)),
    )
}
