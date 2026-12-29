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
    tower_scratch_with_fitq2(rows, owner, label, 0)
}

/// Like [`tower_scratch`], adding the shared `#1405` `fq6` vision scratch region right before
/// `blas` when `fitq2_scratch_bytes > 0` (matching `vision_qwen.cuh::scratch_qwen`).
pub fn tower_scratch_with_fitq2(
    rows: usize,
    owner: &str,
    label: &str,
    fitq2_scratch_bytes: usize,
) -> Result<WeightArenaLayout> {
    ensure!(
        (1..=MAX_MERGED_ROWS).contains(&rows),
        "{label} rows outside 1..={MAX_MERGED_ROWS}"
    );
    let n = rows * 4;
    let mut sizes = vec![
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
    ];
    if fitq2_scratch_bytes > 0 {
        sizes.push(("fitq2_scratch", fitq2_scratch_bytes));
    }
    sizes.push(("blas", BLAS_BYTES));
    WeightArenaLayout::new(
        owner,
        sizes.into_iter().map(|(name, bytes)| (name.into(), bytes)),
    )
}

/// Expected exported `#1405` `fq6` input rotation block width for a Ling-3.3 vision GEMM
/// matching `native/shared/cuda/vision_qwen.cuh`: `16` only for `mlp.linear_fc2.weight`
/// (`K=4304`), `128` for all other 83 eligible vision GEMMs (`qkv`, `proj`, `linear_fc1`,
/// `linear_proj.{0,2}`), and `None` for non-GEMM vision tensors (`patch_embed`, `pos_embed`, etc.).
pub fn expected_native_fq6_rot_in(name: &str) -> Option<usize> {
    if name == "linear_proj.0.weight" || name == "linear_proj.2.weight" {
        return Some(128);
    }
    let rest = name.strip_prefix("model.visual.blocks.")?;
    let (block, leaf) = rest.split_once('.')?;
    let i: usize = block.parse().ok()?;
    if i >= 27 {
        return None;
    }
    match leaf {
        "attn.qkv.weight" | "attn.proj.weight" | "mlp.linear_fc1.weight" => Some(128),
        "mlp.linear_fc2.weight" => Some(16),
        _ => None,
    }
}

/// Exact Ling-3.3 vision weight and scratch arenas from an optional FITQ 2.0 manifest.
/// When any vision GEMM is [`Kind::NativeVisionFq6`], that matrix occupies its packed
/// `fq6_vision_region_bytes(k, n)` instead of dense BF16, and the shared `fitq2_scratch`
/// region is added right before `blas` (zero dense BF16 weight cache).
pub fn vision_arena_and_scratch_from_manifest(
    manifest: Option<&cuteafd_loader_io::formats::fitq2::Manifest>,
    max_output_rows: usize,
    weights_owner: &str,
    scratch_owner: &str,
    label: &str,
) -> Result<(WeightArenaLayout, WeightArenaLayout)> {
    use anyhow::Context as _;
    use cuteafd_loader_io::formats::fitq2::{
        FITQ2_FQ6_MARKER, Kind, fq6_vision_region_bytes, ling33_vision_fq6_scratch_bytes,
        validate_fq6_vision_geometry,
    };
    let mut regions = Vec::with_capacity(334);
    let mut has_native_fq6 = false;
    for (name, shape) in expected_tensors() {
        let bytes = if let Some((m, rec)) =
            manifest.and_then(|m| m.records.get(&name).map(|rec| (m, rec)))
        {
            if let Kind::NativeVisionFq6 {
                marker,
                rot_in,
                sign_in,
            } = &rec.kind
            {
                let expected_rot = expected_native_fq6_rot_in(&name).with_context(|| {
                    format!("{name}: not an eligible Ling-3.3 native fq6 vision GEMM")
                })?;
                ensure!(
                    *marker == FITQ2_FQ6_MARKER && *rot_in == expected_rot,
                    "{name}: Ling-3.3 native fq6 vision expects marker={FITQ2_FQ6_MARKER} rot_in={expected_rot}, found marker={marker} rot_in={rot_in}"
                );
                let &[rows, cols] = shape.as_slice() else {
                    anyhow::bail!("{name}: native fq6 vision tensor must be 2D");
                };
                validate_fq6_vision_geometry(cols, rows, *rot_in)?;
                let signs = m
                    .records
                    .get(sign_in)
                    .with_context(|| format!("{name}: missing vision signs {sign_in}"))?;
                ensure!(
                    signs.kind == Kind::Signs && signs.shape == [cols],
                    "{name}: invalid vision input signs {sign_in}"
                );
                has_native_fq6 = true;
                fq6_vision_region_bytes(cols, rows)?
            } else {
                let elems = shape
                    .iter()
                    .try_fold(1usize, |n, &dim| n.checked_mul(dim))
                    .context("Ling-3.3 vision tensor extent overflow")?;
                let elem_bytes = if shape.len() == 1 { 4 } else { 2 };
                elems
                    .checked_mul(elem_bytes)
                    .context("Ling-3.3 vision byte overflow")?
            }
        } else {
            let elems = shape
                .iter()
                .try_fold(1usize, |n, &dim| n.checked_mul(dim))
                .context("Ling-3.3 vision tensor extent overflow")?;
            let elem_bytes = if shape.len() == 1 { 4 } else { 2 };
            elems
                .checked_mul(elem_bytes)
                .context("Ling-3.3 vision byte overflow")?
        };
        regions.push((name, bytes));
    }
    regions.push(("rotary.inv_freq".into(), 18 * 4));
    let fitq2_scratch = if has_native_fq6 {
        ling33_vision_fq6_scratch_bytes(max_output_rows, true)?
    } else {
        0
    };
    let weights = WeightArenaLayout::new(weights_owner, regions)?;
    let scratch = tower_scratch_with_fitq2(max_output_rows, scratch_owner, label, fitq2_scratch)?;
    Ok((weights, scratch))
}
