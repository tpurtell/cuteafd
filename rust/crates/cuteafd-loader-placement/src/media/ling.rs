//! Native still tower for Ling-3.3-flash.
use crate::plan::checkpoint::header_policy::{LingModel, ling_model};
use crate::serving_capacity::WeightArenaLayout;
use anyhow::{Context, Result, ensure};
use cuteafd_core::DType;
pub use cuteafd_ffi::vision::LING_STILL;
use cuteafd_ffi::vision::{
    NO_VISION_OFFSET, NativeVision, TowerNorm, TowerProjector, VisionBlock, VisionSpec,
};
use cuteafd_loader_io::SafetensorsTensorMetadata;
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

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

/// Same prefix ownership as the Ling-3.3 text weight inventory. Do not feed these
/// headers into text static weights.
pub fn is_vision_tensor(name: &str) -> bool {
    name.starts_with("model.visual.") || name.starts_with("linear_proj.")
}

/// A source region stays BF16, except a bias/LN vector may be widened exactly
/// to F32 for the Qwen-style helpers, or a 2D GEMM weight may remain natively
/// packed `#1405` FITQ 2.0 `fq6` (`[payload || pad256 || f16 suh || pad256]`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VisionReadTransform {
    DirectBf16,
    VectorF32,
    NativeFq6,
}

/// `geometry_reserved` bit 1 on `LING_STILL`: native `#1405` packed `fq6` vision GEMMs
/// (110-bit per-matrix mask in `merger_extra[0..2]`).
pub const LING33_FITQ2_FQ6: u32 = 2;

/// Canonical 0..110 bit index for Ling-3.3 vision GEMM matrices in `merger_extra[0..2]`.
/// Excludes `model.visual.pos_embed.weight` (lookup table) and `patch_embed.proj.weight` (Conv3D).
pub fn ling33_gemm_bit_index(name: &str) -> Option<usize> {
    if name == "linear_proj.0.weight" {
        return Some(108);
    }
    if name == "linear_proj.2.weight" {
        return Some(109);
    }
    let rest = name.strip_prefix("model.visual.blocks.")?;
    let (block, leaf) = rest.split_once('.')?;
    let i: usize = block.parse().ok()?;
    if i >= 27 {
        return None;
    }
    let slot = match leaf {
        "attn.qkv.weight" => 0,
        "attn.proj.weight" => 1,
        "mlp.linear_fc1.weight" => 2,
        "mlp.linear_fc2.weight" => 3,
        _ => return None,
    };
    Some(4 * i + slot)
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VisionRead {
    pub metadata: SafetensorsTensorMetadata,
    pub transform: VisionReadTransform,
}

#[derive(Debug, Clone, Deserialize)]
struct RawVision {
    depth: usize,
    hidden_size: usize,
    num_heads: usize,
    intermediate_size: usize,
    patch_size: usize,
    spatial_merge_size: usize,
    temporal_patch_size: usize,
    out_hidden_size: usize,
    num_position_embeddings: usize,
    #[serde(default)]
    disable_merger_proj: bool,
    #[serde(default)]
    deepstack_visual_indexes: Vec<usize>,
}

/// The bundled Qwen3-VL-style tower (no DeepStack, LayerNorm-only merger) and
/// the top-level `linear_proj` projector (`out_hidden_size` -> hidden).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LingVision {
    pub depth: usize,
    pub hidden: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub patch: usize,
    pub spatial_merge: usize,
    pub temporal_patch: usize,
    /// Merged-token width the projector reads (`4 * hidden` after the 2x2 merge).
    pub merged: usize,
    pub position_embeddings: usize,
}

impl LingVision {
    fn optional(config: &Value) -> Result<Option<Self>> {
        Ok(match config.get("vision_config").filter(|value| !value.is_null()) {
            None => None,
            Some(value) => {
                let raw: RawVision = serde_json::from_value(value.clone()).context("Ling vision_config")?;
                ensure!(
                    raw.disable_merger_proj && raw.deepstack_visual_indexes.is_empty(),
                    "Ling's tower is the norm-only merger without DeepStack"
                );
                let merge = raw
                    .spatial_merge_size
                    .checked_mul(raw.spatial_merge_size)
                    .context("Ling vision spatial_merge_size overflows")?;
                ensure!(
                    raw.hidden_size.checked_mul(merge) == Some(raw.out_hidden_size),
                    "Ling merged width {} must be {} x {merge}",
                    raw.out_hidden_size,
                    raw.hidden_size
                );
                Some(Self {
                    depth: raw.depth,
                    hidden: raw.hidden_size,
                    heads: raw.num_heads,
                    intermediate: raw.intermediate_size,
                    patch: raw.patch_size,
                    spatial_merge: raw.spatial_merge_size,
                    temporal_patch: raw.temporal_patch_size,
                    merged: raw.out_hidden_size,
                    position_embeddings: raw.num_position_embeddings,
                })
            }
        })
    }
}

/// Dimensions shared by the tower and Bailing prompt processor. The text engine
/// validates its own attention layout separately.
pub struct LingMediaConfig {
    pub hidden: usize,
    pub vocab: usize,
    pub model: LingModel,
    pub vision: LingVision,
}

impl LingMediaConfig {
    pub fn from_hf(config: &Value) -> Result<Self> {
        ensure!(
            ling_model(config) == Some(LingModel::Flash33),
            "Ling vision tower requires a Ling-3.3-flash checkpoint"
        );
        let text = &config["text_config"];
        let hidden = usize::try_from(
            text["hidden_size"]
                .as_u64()
                .context("Ling text hidden_size")?,
        )?;
        let vocab = usize::try_from(
            text["vocab_size"]
                .as_u64()
                .context("Ling text vocab_size")?,
        )?;
        let vision = LingVision::optional(config)?
            .context("Ling checkpoint has no bundled vision tower")?;
        Ok(Self {
            hidden,
            vocab,
            model: LingModel::Flash33,
            vision,
        })
    }
}

/// Two prospective backing allocations, not separately charged views.
/// Scratch includes the BLAS subregion. Neither backing is allocated here.
#[derive(Clone, Debug)]
pub struct LingVisionPlan {
    model: LingModel,
    pub reads: Vec<VisionRead>,
    pub weights: WeightArenaLayout,
    pub scratch: WeightArenaLayout,
    pub source_payload_bytes: u64,
    /// Normalize each 1152-wide patch before grouping four contiguous rows.
    pub merger_norm: TowerNorm,
    /// External 4608 -> 4096 -> 4096 MLP, exact GELU, not the internal merger.
    pub projector: TowerProjector,
    pub max_output_rows: usize,
}

impl LingVisionPlan {
    /// Bind the tower only if the installed native validator accepts this
    /// profile and agrees on both allocations, including the BLAS subregion.
    pub fn native_spec(&self, library: &std::path::Path) -> Result<VisionSpec> {
        let spec = self.descriptor()?;
        let ledger = NativeVision::required(library, &spec)?;
        let blas = self
            .scratch
            .view("blas")
            .context("missing vision BLAS region")?;
        ensure!(
            ledger.weights == spec.weight_bytes
                && ledger.scratch == blas.offset() as u64
                && ledger.blas_workspace == blas.bytes() as u64
                && blas.offset() + blas.bytes() == self.scratch.bytes(),
            "Ling vision native arena mismatch: {ledger:?}, planned weights={} scratch={} BLAS={}",
            self.weights.bytes(),
            self.scratch.bytes(),
            blas.bytes()
        );
        Ok(spec)
    }

    /// Header-only descriptor for planning mounted and pushed uploads.
    /// Device owners must still query the native library before allocation.
    pub fn descriptor(&self) -> Result<VisionSpec> {
        // The fixed native profile implies these operations without a generic
        // tower extension. Reject a plan whose semantics would be lost.
        ensure!(
            self.merger_norm.kind == 1
                && self.projector.kind == 1
                && self.projector.activation == 1
                && self.projector.input_width == MERGE_WIDTH as u32
                && self.projector.hidden_width == PROJECTOR_HIDDEN as u32
                && self.projector.output_width == OUTPUT_WIDTH as u32
                && self.projector.reserved == 0,
            "Ling still tower requires LayerNorm and a 4096-wide exact GELU projector"
        );
        let offset = |name: &str| -> Result<u64> {
            let region = self
                .weights
                .view(name)
                .with_context(|| format!("missing {name}"))?;
            Ok(u64::try_from(region.offset())?)
        };
        let mut fq6_mask_lo = 0u64;
        let mut fq6_mask_hi = 0u64;
        for read in &self.reads {
            if read.transform == VisionReadTransform::NativeFq6 {
                let bit = ling33_gemm_bit_index(&read.metadata.name).with_context(|| {
                    format!("{}: not an eligible Ling-3.3 native fq6 vision GEMM", read.metadata.name)
                })?;
                if bit < 64 {
                    fq6_mask_lo |= 1u64 << bit;
                } else {
                    fq6_mask_hi |= 1u64 << (bit - 64);
                }
            }
        }
        let has_native_fq6 = (fq6_mask_lo | fq6_mask_hi) != 0;
        ensure!(
            !has_native_fq6 || self.model == LingModel::Flash33,
            "native fq6 vision GEMMs are only supported on Ling-3.3"
        );
        let mut merger_extra = [NO_VISION_OFFSET; 8];
        if has_native_fq6 {
            merger_extra[0] = fq6_mask_lo;
            merger_extra[1] = fq6_mask_hi;
        }
        let mut spec = VisionSpec {
            abi_version: 2,
            reserved: LING_STILL,
            // Ling-3.3 sums the four BF16 position products in FP32 (bit 0) and optionally
            // executes native #1405 packed fq6 vision GEMMs (bit 1).
            geometry_reserved: u32::from(self.model == LingModel::Flash33)
                | if has_native_fq6 { LING33_FITQ2_FQ6 } else { 0 },
            max_tokens: u32::try_from(self.max_output_rows)?,
            output_width: self.projector.output_width,
            weight_bytes: u64::try_from(self.weights.bytes())?,
            hidden: HIDDEN as u32,
            heads: 16,
            kv_heads: 16,
            head_dim: 72,
            intermediate: INTERMEDIATE as u32,
            patch_size: 16,
            merger_width: self.projector.input_width,
            norm_eps: self.merger_norm.epsilon,
            patch: offset("model.visual.patch_embed.proj.weight")?,
            patch_bias: offset("model.visual.patch_embed.proj.bias")?,
            pos_embed: offset("model.visual.pos_embed.weight")?,
            inv_freq: offset("rotary.inv_freq")?,
            merger_norm: self.merger_norm.weight,
            merger_norm_bias: self.merger_norm.bias,
            merger_fc1: self.projector.fc1,
            merger_fc1_bias: self.projector.fc1_bias,
            merger_fc2: self.projector.fc2,
            merger_fc2_bias: self.projector.fc2_bias,
            merger_extra,
            q_norm: vec![NO_VISION_OFFSET; 27],
            k_norm: vec![NO_VISION_OFFSET; 27],
            ..Default::default()
        }
        .with_depth(27);
        for (i, block) in spec.blocks.iter_mut().enumerate() {
            let field = |tail: &str| offset(&format!("model.visual.blocks.{i}.{tail}"));
            *block = VisionBlock {
                qkv: field("attn.qkv.weight")?,
                qkv_bias: field("attn.qkv.bias")?,
                proj: field("attn.proj.weight")?,
                proj_bias: field("attn.proj.bias")?,
                gate_up: field("mlp.linear_fc1.weight")?,
                gate_up_bias: field("mlp.linear_fc1.bias")?,
                down: field("mlp.linear_fc2.weight")?,
                down_bias: field("mlp.linear_fc2.bias")?,
                norm1: field("norm1.weight")?,
                norm2: field("norm2.weight")?,
                key0_bias: NO_VISION_OFFSET,
                ..Default::default()
            };
            spec.norm1_bias[i] = field("norm1.bias")?;
            spec.norm2_bias[i] = field("norm2.bias")?;
        }
        Ok(spec)
    }

    /// Consume header metadata from the loader's validated safetensors reader.
    /// Both tower prefixes are mandatory and exhaustive. Non-media tensor names
    /// belong to the text loader; source byte offsets are not arena offsets.
    pub fn from_headers<'a>(
        config: &Value,
        headers: impl IntoIterator<Item = &'a SafetensorsTensorMetadata>,
        max_output_rows: usize,
    ) -> Result<Self> {
        Self::from_headers_with_native_fq6(config, headers, max_output_rows, &BTreeSet::new())
    }

    /// Like [`Self::from_headers`], keeping the named vision GEMMs in native `#1405` packed `fq6`
    /// storage (`fq6_vision_region_bytes`) and reserving the shared `fitq2_scratch` region before `blas`.
    pub fn from_headers_with_native_fq6<'a>(
        config: &Value,
        headers: impl IntoIterator<Item = &'a SafetensorsTensorMetadata>,
        max_output_rows: usize,
        native_fq6: &BTreeSet<String>,
    ) -> Result<Self> {
        use cuteafd_loader_io::formats::fitq2::{
            fq6_vision_region_bytes, ling33_vision_fq6_scratch_bytes,
        };
        let cfg = LingMediaConfig::from_hf(config)?;
        let v = &cfg.vision;
        let raw = &config["vision_config"];
        ensure!(
            cfg.hidden == OUTPUT_WIDTH
                && v.depth == 27
                && v.hidden == HIDDEN
                && v.heads == 16
                && v.intermediate == INTERMEDIATE
                && v.patch == 16
                && v.spatial_merge == 2
                && v.temporal_patch == 2
                && v.merged == MERGE_WIDTH
                && v.position_embeddings == 2304
                && raw["model_type"] == "qwen3_moe_vit"
                && raw["hidden_act"] == "gelu_pytorch_tanh"
                && raw["in_channels"] == 3
                && raw["disable_merger_proj"] == true
                && raw["deepstack_visual_indexes"]
                    .as_array()
                    .is_some_and(Vec::is_empty),
            "unsupported Ling vision geometry, activation or merger"
        );
        for name in native_fq6 {
            ensure!(
                ling33_gemm_bit_index(name).is_some(),
                "{name}: not an eligible Ling-3.3 native fq6 vision GEMM"
            );
        }
        let fitq2_scratch = if native_fq6.is_empty() {
            0
        } else {
            ensure!(
                cfg.model == LingModel::Flash33,
                "native fq6 vision GEMMs require Ling-3.3"
            );
            ling33_vision_fq6_scratch_bytes(max_output_rows, true)?
        };
        let scratch = tower_scratch_with_fitq2(
            max_output_rows,
            "ling3.vision.scratch",
            "Ling still",
            fitq2_scratch,
        )?;
        let mut by_name = BTreeMap::new();
        for metadata in headers.into_iter().filter(|m| is_vision_tensor(&m.name)) {
            ensure!(
                by_name.insert(metadata.name.as_str(), metadata).is_none(),
                "duplicate Ling vision tensor {}",
                metadata.name
            );
        }
        let mut reads = Vec::new();
        let mut regions = Vec::new();
        let mut payload = 0u64;
        for (name, shape) in expected_tensors() {
            let metadata = by_name
                .remove(name.as_str())
                .with_context(|| format!("missing {name}"))?;
            let is_fq6 = native_fq6.contains(&name);
            let (source_bytes, transform, resident) = if is_fq6 {
                let &[rows, cols] = shape.as_slice() else {
                    anyhow::bail!("{name}: native fq6 vision tensor is not 2D");
                };
                let region_bytes = fq6_vision_region_bytes(cols, rows)?;
                let expected_len = u64::try_from(region_bytes)?;
                ensure!(
                    metadata.shape == shape && metadata.byte_length == expected_len,
                    "{name}: expected native fq6 {shape:?} with {region_bytes}-byte packed region"
                );
                (expected_len, VisionReadTransform::NativeFq6, region_bytes)
            } else {
                let bytes = shape
                    .iter()
                    .try_fold(2usize, |n, &dim| n.checked_mul(dim))
                    .context("Ling vision tensor extent overflow")?;
                let source_bytes = u64::try_from(bytes)?;
                ensure!(
                    metadata.dtype == DType::Bf16
                        && metadata.shape == shape
                        && metadata.byte_length == source_bytes
                        && metadata.byte_offset.checked_add(source_bytes).is_some(),
                    "{name}: expected BF16 {shape:?} and a valid {bytes}-byte source extent"
                );
                let transform = if shape.len() == 1 {
                    VisionReadTransform::VectorF32
                } else {
                    VisionReadTransform::DirectBf16
                };
                let resident = match transform {
                    VisionReadTransform::DirectBf16 => bytes,
                    VisionReadTransform::VectorF32 => bytes
                        .checked_mul(2)
                        .context("Ling vision vector extent overflow")?,
                    VisionReadTransform::NativeFq6 => unreachable!(),
                };
                (source_bytes, transform, resident)
            };
            payload = payload
                .checked_add(source_bytes)
                .context("Ling vision payload overflow")?;
            regions.push((name, resident));
            reads.push(VisionRead {
                metadata: metadata.clone(),
                transform,
            });
        }
        ensure!(
            by_name.is_empty(),
            "unexpected Ling vision tensors: {:?}",
            by_name.keys()
        );
        // The frequency table is one explicitly named region, not checkpoint bytes.
        // PackedWeightRegions keeps the final extent raw, matching Qwen.
        regions.push(("rotary.inv_freq".into(), 18 * 4));
        let weights = WeightArenaLayout::new("ling3.vision.weights", regions)?;
        let offset = |name: &str| -> Result<u64> {
            Ok(u64::try_from(
                weights
                    .view(name)
                    .with_context(|| format!("missing arena view {name}"))?
                    .offset(),
            )?)
        };
        let merger_norm = TowerNorm {
            kind: 1,
            epsilon: 1e-6,
            weight: offset("model.visual.merger.norm.weight")?,
            bias: offset("model.visual.merger.norm.bias")?,
        };
        let projector = TowerProjector {
            kind: 1,
            activation: 1,
            reserved: 0,
            input_width: MERGE_WIDTH as u32,
            hidden_width: PROJECTOR_HIDDEN as u32,
            output_width: OUTPUT_WIDTH as u32,
            fc1: offset("linear_proj.0.weight")?,
            fc1_bias: offset("linear_proj.0.bias")?,
            fc2: offset("linear_proj.2.weight")?,
            fc2_bias: offset("linear_proj.2.bias")?,
        };
        Ok(Self {
            model: cfg.model,
            reads,
            weights,
            scratch,
            source_payload_bytes: payload,
            merger_norm,
            projector,
            max_output_rows,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADERS: &str = include_str!(
        "../../../cuteafd-loader/src/families/ling3/fixtures/official-vision-headers.json"
    );

    #[derive(Deserialize)]
    struct HeaderFixture {
        header_bytes: u64,
        regions: Vec<Region>,
    }

    #[derive(Deserialize)]
    struct Region {
        name: String,
        shape: Vec<usize>,
        dtype: String,
        payload_bytes: u64,
        file_offsets: [u64; 2],
        proposed_offset: usize,
        proposed_resident_bytes: usize,
    }

    fn ling33_config() -> Value {
        let cases: Vec<Value> = serde_json::from_str(include_str!(
            "../../../cuteafd-loader/tests/fixtures/launch-families.json"
        ))
        .unwrap();
        cases
            .into_iter()
            .find(|c| c["name"].as_str().unwrap().starts_with("Ling-3.3-flash @"))
            .expect("missing Ling-3.3-flash config fixture")["config"]
            .take()
    }

    fn fixture() -> Result<(Value, HeaderFixture, Vec<SafetensorsTensorMetadata>)> {
        let fixture: HeaderFixture = serde_json::from_str(HEADERS)?;
        let headers = fixture
            .regions
            .iter()
            .map(|r| {
                assert_eq!(r.file_offsets[1] - r.file_offsets[0], r.payload_bytes);
                SafetensorsTensorMetadata {
                    name: r.name.clone(),
                    dtype: DType::from_safetensors(&r.dtype),
                    shape: r.shape.clone(),
                    byte_offset: 8 + fixture.header_bytes + r.file_offsets[0],
                    byte_length: r.payload_bytes,
                }
            })
            .collect();
        Ok((ling33_config(), fixture, headers))
    }

    #[test]
    fn ling33_vision_cpu_plan_matches_header_offsets_and_refuses_bad_headers() -> Result<()> {
        let (config, fixture, mut headers) = fixture()?;
        headers.reverse();
        for rows in [1024, 4096] {
            let plan = LingVisionPlan::from_headers(&config, &headers, rows)?;
            assert_eq!(plan.reads.len(), 333);
            assert_eq!(plan.source_payload_bytes, 903_107_040);
            assert_eq!(plan.weights.bytes(), 903_927_880);
            assert_eq!(plan.weights.views().len(), 334);
            let spec = plan.descriptor()?;
            assert_eq!(
                (spec.reserved, spec.geometry_reserved, spec.output_width, spec.merger_width),
                (LING_STILL, 1, 4096, 4608)
            );
            for (read, region) in plan.reads.iter().zip(&fixture.regions) {
                let view = plan.weights.view(&region.name).unwrap();
                assert_eq!(read.metadata.name, region.name);
                assert_eq!(view.offset(), region.proposed_offset, "{}", region.name);
                assert_eq!(view.bytes(), region.proposed_resident_bytes, "{}", region.name);
            }
            match rows {
                1024 => assert_eq!(plan.scratch.bytes(), 463_506_688),
                4096 => assert_eq!(plan.scratch.bytes(), 791_153_920),
                _ => unreachable!(),
            }
        }
        let mut missing = headers.clone();
        missing.retain(|h| h.name != "linear_proj.2.bias");
        assert!(LingVisionPlan::from_headers(&config, &missing, 4096)
            .unwrap_err()
            .to_string()
            .contains("missing linear_proj.2.bias"));
        for rows in [0, 4097, usize::MAX] {
            assert!(LingVisionPlan::from_headers(&config, &headers, rows).is_err());
        }
        Ok(())
    }
}
