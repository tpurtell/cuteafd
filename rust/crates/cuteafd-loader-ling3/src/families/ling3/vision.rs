//! Header-native Ling still tower and native descriptor. The required-byte
//! query verifies the planned arenas without running CUDA. Keep serve disabled
//! until media positions, runtime ownership and fidelity are qualified (#510).
use super::{Ling3Config, config::Ling3Vision};
use anyhow::{Context, Result, ensure};
use cuteafd_core::DType;
use cuteafd_ffi::vision::{
    NO_VISION_OFFSET, NativeVision, TowerNorm, TowerProjector, VisionBlock, VisionSpec,
};
use cuteafd_loader_io::SafetensorsTensorMetadata;
use cuteafd_loader_placement::plan::checkpoint::header_policy::{LingModel, ling_model};
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
use serde_json::Value;
use std::collections::BTreeMap;

pub use cuteafd_ffi::vision::LING_STILL;
pub use cuteafd_loader_placement::media::ling::{MAX_MERGED_ROWS, expected_tensors};
use cuteafd_loader_placement::media::ling::{HIDDEN, INTERMEDIATE, MERGE_WIDTH, OUTPUT_WIDTH, PROJECTOR_HIDDEN};
#[cfg(test)]
use cuteafd_loader_placement::media::ling::BLAS_BYTES;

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

/// Dimensions shared by the tower and Bailing prompt processor. The text engines
/// validate their own attention layouts separately.
pub struct LingMediaConfig {
    pub hidden: usize,
    pub vocab: usize,
    pub model: LingModel,
    pub vision: Ling3Vision,
}

impl LingMediaConfig {
    pub fn from_hf(config: &Value) -> Result<Self> {
        let (hidden, vocab, model, vision) = if ling_model(config) == Some(LingModel::Flash33) {
            let text = &config["text_config"];
            (
                usize::try_from(
                    text["hidden_size"]
                        .as_u64()
                        .context("Ling text hidden_size")?,
                )?,
                usize::try_from(
                    text["vocab_size"]
                        .as_u64()
                        .context("Ling text vocab_size")?,
                )?,
                LingModel::Flash33,
                Ling3Vision::optional(config)?,
            )
        } else {
            let cfg = Ling3Config::from_hf(config)?;
            (cfg.hidden, cfg.vocab, LingModel::Flash32, cfg.vision)
        };
        let vision = vision.context("Ling checkpoint has no bundled vision tower")?;
        Ok(Self {
            hidden,
            vocab,
            model,
            vision,
        })
    }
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
        Self::from_headers_with_native_fq6(config, headers, max_output_rows, &std::collections::BTreeSet::new())
    }

    /// Like [`Self::from_headers`], keeping the named vision GEMMs in native `#1405` packed `fq6`
    /// storage (`fq6_vision_region_bytes`) and reserving the shared `fitq2_scratch` region before `blas`.
    pub fn from_headers_with_native_fq6<'a>(
        config: &Value,
        headers: impl IntoIterator<Item = &'a SafetensorsTensorMetadata>,
        max_output_rows: usize,
        native_fq6: &std::collections::BTreeSet<String>,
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
        let scratch = cuteafd_loader_placement::media::ling::tower_scratch_with_fitq2(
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

/// Same prefix ownership as the Ling text weight inventory. Do not feed these
/// headers into text static weights.
pub fn is_vision_tensor(name: &str) -> bool {
    name.starts_with("model.visual.") || name.starts_with("linear_proj.")
}

pub fn tower_scratch(rows: usize) -> Result<WeightArenaLayout> {
    cuteafd_loader_placement::media::ling::tower_scratch(rows, "ling3.vision.scratch", "Ling still")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;
    use sha2::{Digest, Sha256};

    const CONFIG: &str =
        include_str!("../../../../cuteafd-loader/src/families/ling3/fixtures/config.json");
    // Exact subset of the official shard header extracted from the sealed
    // 2026-12-09 header audit, not generated tensor shapes or zero weights.
    const HEADERS: &str = include_str!(
        "../../../../cuteafd-loader/src/families/ling3/fixtures/official-vision-headers.json"
    );

    #[derive(Deserialize)]
    struct HeaderFixture {
        revision: String,
        config_sha256: String,
        header_bytes: u64,
        header_sha256: String,
        header_audit_sha256: String,
        shard: String,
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

    fn fixture() -> Result<(Value, HeaderFixture, Vec<SafetensorsTensorMetadata>)> {
        let fixture: HeaderFixture = serde_json::from_str(HEADERS)?;
        assert_eq!(fixture.revision, "e3042e5f03c61d012b1574a0956bb03b16f464fc");
        assert_eq!(
            fixture.header_audit_sha256,
            "905247ce84e787e0c90b7097a0fee38e40538a914245f505cd64b1474b81cb1a"
        );
        assert_eq!(
            format!("{:x}", Sha256::digest(CONFIG.as_bytes())),
            fixture.config_sha256
        );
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
        Ok((serde_json::from_str(CONFIG)?, fixture, headers))
    }

    fn assert_plan(plan: &LingVisionPlan, fixture: &HeaderFixture) {
        assert_eq!(plan.reads.len(), 333);
        assert_eq!(
            plan.reads
                .iter()
                .filter(|r| r.metadata.name.starts_with("model.visual."))
                .count(),
            329
        );
        assert_eq!(plan.source_payload_bytes, 903_107_040);
        assert_eq!(plan.weights.bytes(), 903_927_880);
        assert_eq!(plan.weights.views().len(), 334);
        for (read, region) in plan.reads.iter().zip(&fixture.regions) {
            let view = plan.weights.view(&region.name).unwrap();
            assert_eq!(read.metadata.name, region.name);
            assert_eq!(
                read.metadata.byte_offset,
                8 + fixture.header_bytes + region.file_offsets[0]
            );
            assert_eq!(view.offset(), region.proposed_offset, "{}", region.name);
            assert_eq!(
                view.bytes(),
                region.proposed_resident_bytes,
                "{}",
                region.name
            );
            assert_eq!(view.offset() % 256, 0);
            assert_eq!(
                read.transform,
                if region.shape.len() == 1 {
                    VisionReadTransform::VectorF32
                } else {
                    VisionReadTransform::DirectBf16
                }
            );
        }
        let freq = plan.weights.view("rotary.inv_freq").unwrap();
        assert_eq!((freq.offset(), freq.bytes()), (903_927_808, 72));
        assert_eq!(plan.merger_norm.kind, 1);
        assert_eq!(plan.merger_norm.epsilon, 1e-6);
        assert_eq!(
            plan.merger_norm.weight as usize,
            plan.weights
                .view("model.visual.merger.norm.weight")
                .unwrap()
                .offset()
        );
        assert_eq!(
            plan.merger_norm.bias as usize,
            plan.weights
                .view("model.visual.merger.norm.bias")
                .unwrap()
                .offset()
        );
        assert!(
            plan.weights
                .view("model.visual.merger.linear_fc1.weight")
                .is_none()
        );
        assert_eq!((plan.projector.kind, plan.projector.activation), (1, 1));
        assert_eq!(
            (
                plan.projector.input_width,
                plan.projector.hidden_width,
                plan.projector.output_width
            ),
            (4608, 4096, 4096)
        );
        for (name, offset) in [
            ("linear_proj.0.weight", plan.projector.fc1),
            ("linear_proj.0.bias", plan.projector.fc1_bias),
            ("linear_proj.2.weight", plan.projector.fc2),
            ("linear_proj.2.bias", plan.projector.fc2_bias),
        ] {
            assert_eq!(offset as usize, plan.weights.view(name).unwrap().offset());
        }
        // Named views including BLAS are contained in exactly one scratch
        // backing, not an additional allocation or charge.
        for layout in [&plan.weights, &plan.scratch] {
            let mut views: Vec<_> = layout.views().values().collect();
            views.sort_by_key(|v| v.offset());
            let mut end = 0;
            for view in views {
                assert!(view.offset() >= end);
                assert_eq!(view.offset() % 256, 0);
                end = view.offset() + view.bytes();
            }
            assert_eq!(end, layout.bytes());
        }
        assert_eq!(plan.scratch.view("blas").unwrap().bytes(), BLAS_BYTES);
        match plan.max_output_rows {
            1024 => {
                assert_eq!(plan.scratch.bytes(), 463_506_688);
                assert_eq!(plan.weights.bytes() + plan.scratch.bytes(), 1_367_434_568);
            }
            4096 => {
                assert_eq!(plan.scratch.bytes(), 791_153_920);
                assert_eq!(plan.weights.bytes() + plan.scratch.bytes(), 1_695_081_800);
            }
            _ => panic!("unexpected test capacity"),
        }
        assert_eq!(
            plan.scratch.view("output").unwrap().bytes(),
            plan.max_output_rows * OUTPUT_WIDTH * 2
        );
    }

    #[test]
    #[ignore = "requires CUTEAFD_VISION_LIBRARY with vision attention AOT, no GPU"]
    fn ling_vision_native_required_matches_header_arenas() -> Result<()> {
        let library = std::path::PathBuf::from(
            std::env::var_os("CUTEAFD_VISION_LIBRARY")
                .context("set CUTEAFD_VISION_LIBRARY to the native kernels library")?,
        );
        let (config, _, headers) = fixture()?;
        for rows in [1, 257, 1024, MAX_MERGED_ROWS] {
            let mut plan = LingVisionPlan::from_headers(&config, &headers, rows)?;
            let spec = plan.native_spec(&library)?;
            let mut bad = spec.clone();
            bad.reserved = 2;
            assert!(NativeVision::required(&library, &bad).is_err());
            bad = spec.clone();
            bad.output_width = 2560;
            assert!(NativeVision::required(&library, &bad).is_err());
            bad = spec;
            bad.merger_fc2 = bad.weight_bytes - 72;
            assert!(NativeVision::required(&library, &bad).is_err());
            plan.scratch = tower_scratch(rows % MAX_MERGED_ROWS + 1)?;
            assert!(
                plan.native_spec(&library)
                    .unwrap_err()
                    .to_string()
                    .contains("arena mismatch")
            );
        }
        Ok(())
    }

    #[test]
    fn ling_vision_cpu_plan_matches_authentic_header_and_proposed_owner_extents() -> Result<()> {
        let (config, fixture, mut headers) = fixture()?;
        // Header discovery order is irrelevant to the canonical arena layout.
        headers.reverse();
        for rows in [1024, 4096] {
            let plan = LingVisionPlan::from_headers(&config, &headers, rows)?;
            assert_plan(&plan, &fixture);
            let spec = plan.descriptor()?;
            assert_eq!(
                (spec.reserved, spec.output_width, spec.merger_width),
                (8, 4096, 4608)
            );
            let mut offsets = vec![spec.patch, spec.patch_bias, spec.pos_embed];
            for (i, b) in spec.blocks.iter().enumerate() {
                offsets.extend([
                    b.qkv,
                    b.qkv_bias,
                    b.proj,
                    b.proj_bias,
                    b.gate_up,
                    b.gate_up_bias,
                    b.down,
                    b.down_bias,
                    b.norm1,
                    b.norm2,
                    spec.norm1_bias[i],
                    spec.norm2_bias[i],
                ]);
            }
            offsets.extend([
                spec.merger_norm,
                spec.merger_norm_bias,
                spec.merger_fc1,
                spec.merger_fc1_bias,
                spec.merger_fc2,
                spec.merger_fc2_bias,
            ]);
            assert!(
                offsets
                    .iter()
                    .copied()
                    .eq(fixture.regions.iter().map(|r| r.proposed_offset as u64))
            );
        }
        let mut unsupported = LingVisionPlan::from_headers(&config, &headers, 1)?;
        unsupported.projector.activation = 2;
        assert!(unsupported.descriptor().is_err());
        unsupported.projector.activation = 1;
        unsupported.projector.hidden_width = 4608;
        assert!(unsupported.descriptor().is_err());
        unsupported.projector.hidden_width = PROJECTOR_HIDDEN as u32;
        unsupported.projector.input_width = 4096;
        assert!(unsupported.descriptor().is_err());
        unsupported.projector.input_width = MERGE_WIDTH as u32;
        unsupported.projector.output_width = 2560;
        assert!(unsupported.descriptor().is_err());
        // Independent tower tensors never appear in the text target arena.
        use crate::families::ling3::weights;
        let cfg = Ling3Config::from_hf(&config)?;
        let text_input = headers
            .iter()
            .map(|m| (m.name.clone(), m.shape.clone(), m.byte_length))
            .collect::<Vec<_>>();
        for ranks in [1, 2] {
            for rank in 0..ranks {
                assert!(
                    weights::coordinator_tensors(&cfg, &text_input, rank, ranks, weights::target)?
                        .is_empty()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn ling_vision_cpu_plan_refuses_unsupported_geometry_and_header_changes() -> Result<()> {
        let (config, _, headers) = fixture()?;
        let check = |headers: &[SafetensorsTensorMetadata], want: &str| {
            let error = LingVisionPlan::from_headers(&config, headers, 4096).unwrap_err();
            assert!(error.to_string().contains(want), "{error:#}");
        };
        let mut missing = headers.clone();
        missing.retain(|h| h.name != "linear_proj.2.bias");
        check(&missing, "missing linear_proj.2.bias");
        let mut extra = headers.clone();
        let mut additional = headers[0].clone();
        additional.name = "model.visual.merger.linear_fc1.weight".into();
        extra.push(additional);
        check(&extra, "unexpected Ling vision tensors");
        let mut duplicate = headers.clone();
        duplicate.push(headers[0].clone());
        check(&duplicate, "duplicate Ling vision tensor");
        let mut bad = headers.clone();
        bad[0].dtype = DType::F32;
        check(&bad, "expected BF16");
        bad = headers.clone();
        bad[0].shape[0] += 1;
        check(&bad, "expected BF16");
        bad = headers.clone();
        bad[0].byte_length -= 1;
        check(&bad, "source extent");
        bad = headers.clone();
        bad[0].byte_offset = u64::MAX;
        check(&bad, "source extent");
        for (key, value) in [
            ("disable_merger_proj", Value::Bool(false)),
            ("hidden_act", Value::String("gelu".into())),
            ("in_channels", 4.into()),
            ("patch_size", 14.into()),
            ("num_heads", 15.into()),
            ("deepstack_visual_indexes", serde_json::json!([1])),
        ] {
            let mut bad_config = config.clone();
            bad_config["vision_config"][key] = value;
            assert!(
                LingVisionPlan::from_headers(&bad_config, &headers, 4096).is_err(),
                "{key}"
            );
        }
        for rows in [0, 4097, usize::MAX] {
            assert!(LingVisionPlan::from_headers(&config, &headers, rows).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the local pinned official Ling-3.2-flash snapshot, reads headers only"]
    fn ling_vision_cpu_plan_real_pinned_header_matches_fixture() -> Result<()> {
        use std::{fs::File, io::Read, path::PathBuf};
        let (_, fixture, expected) = fixture()?;
        let path = PathBuf::from(std::env::var("CUTEAFD_LING_VISION_SNAPSHOT")?);
        assert_eq!(
            path.file_name().and_then(|p| p.to_str()),
            Some(fixture.revision.as_str())
        );
        let config = std::fs::read(path.join("config.json"))?;
        assert_eq!(
            format!("{:x}", Sha256::digest(&config)),
            fixture.config_sha256
        );
        let shard = path.join(&fixture.shard);
        let mut file = File::open(&shard)?;
        let mut length = [0u8; 8];
        file.read_exact(&mut length)?;
        let n = usize::try_from(u64::from_le_bytes(length))?;
        // This authentic shard has a known exact header size.
        assert_eq!(u64::try_from(n)?, fixture.header_bytes);
        let mut header = vec![0u8; n];
        file.read_exact(&mut header)?;
        assert_eq!(
            format!("{:x}", Sha256::digest(&header)),
            fixture.header_sha256
        );
        let map: Value =
            serde_json::from_slice(&std::fs::read(path.join("model.safetensors.index.json"))?)?;
        let inventory = map["weight_map"]
            .as_object()
            .context("missing weight_map")?;
        let mapped = inventory
            .iter()
            .filter(|(name, _)| is_vision_tensor(name))
            .collect::<Vec<_>>();
        assert_eq!(mapped.len(), expected.len());
        for (name, file) in mapped {
            assert_eq!(file.as_str(), Some(fixture.shard.as_str()));
            assert!(expected.iter().any(|m| &m.name == name));
        }
        let actual = cuteafd_loader_io::read_safetensors_metadata(&shard)?;
        let actual_by_name = actual
            .iter()
            .filter(|m| is_vision_tensor(&m.name))
            .map(|m| (m.name.as_str(), m))
            .collect::<BTreeMap<_, _>>();
        assert_eq!(actual_by_name.len(), expected.len());
        for header in &expected {
            assert_eq!(actual_by_name[header.name.as_str()], header);
        }
        let config = serde_json::from_slice(&config)?;
        assert_plan(
            &LingVisionPlan::from_headers(&config, &actual, 4096)?,
            &fixture,
        );
        Ok(())
    }
}
