//! DeepSeek V4.1 standalone FITQ 2.0 checkpoint catalog: dense core, Engram tables, and native
//! `#1405` packed `fq6` vision tower (`#1535` PR 2b).
//!
//! Routed MoE FITQ 2.0 experts are validated at manifest/catalog open time and fail closed on
//! Spark/RTX routed launch until PR 2c (after `#1477`). Bundled MTP (`--dspark`) fails closed
//! until PR 3.
use super::*;
use crate::{
    formats::{
        fitq2::{plan_dense_projection, DenseProjectionStaging, PhysicalPart},
        trellis_core::{CoreProjection, CoreSplit},
    },
    plan::checkpoint::{header_policy, CheckpointView},
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::DType;
use cuteafd_loader_io::{
    formats::{
        dense_trellis::TrellisSide,
        exl3_storage::fitq_dense_code,
        fitq2::{
            self, fq6_vision_payload_bytes, fq6_vision_suh_bytes, fq6_vision_tiles_bytes,
            is_packed_fitq2_marker, packedrow_fq6_row_bytes, Kind, Manifest, Record,
            FITQ2_FQ6_MARKER, FITQ2_FQ6_UNIT_BITS,
        },
    },
    Exl3Codebook, SafetensorsTensorMetadata,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

pub const FAMILY: &str = "deepseek_v41";
const GROUPED: &str = ".attn.wo_a";
const GROUPS: usize = 8;
const WO_A_SLICE_ROWS: usize = 1024;

pub const ROUTED_UNSUPPORTED: &str =
    "DeepSeek V4.1 FITQ 2.0 routed MoE experts are not yet wired (PR 2c after #1477); \
     dense core, Engram tables, and native #1405 fq6 vision are supported";
pub const DSPARK_UNSUPPORTED: &str =
    "--dspark is not yet supported for DeepSeek V4.1 FITQ 2.0 checkpoints (PR 3)";

/// Whether `config` declares a standalone FITQ 2.0 DeepSeek V4.1 checkpoint.
pub fn is_v41_fitq2(config: &serde_json::Value) -> bool {
    fitq2::detected(config) && header_policy::detect_family_id(config) == Some(FAMILY)
}

/// Fail-closed seam for Spark routed MoE workers until PR 2c lands.
pub fn refuse_routed_spark(role: &str) -> Result<OfficialV41Catalog> {
    bail!("{role}: {ROUTED_UNSUPPORTED}")
}

/// Native `#1405` packed `fq6` (`rot_in=128, rot_out=1`) vision linear matrix descriptor.
/// Weights persist strictly in packed `fq6` tiles + trailing FP32 `s_row` and F16 `suh` (zero
/// persistent BF16 weight cache).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct V41Fitq2VisionMatrix {
    pub record_name: String,
    pub stem: String,
    /// Logical `[N, K]` shape (`N % 128 == 0 && K % 128 == 0`).
    pub shape: [usize; 2],
    pub marker: u32,
    pub sign_in_record: String,
    pub streams_part: PhysicalPart,
    pub s_row_part: PhysicalPart,
    pub in_signs_part: PhysicalPart,
    pub tiles_bytes: usize,
    pub payload_bytes: usize,
    pub suh_bytes: usize,
    pub resident_bytes: usize,
}

impl V41Fitq2VisionMatrix {
    pub fn arena_regions(&self) -> [(String, usize); 2] {
        [
            (format!("{}.payload", self.stem), self.payload_bytes),
            (format!("{}.suh", self.stem), self.suh_bytes),
        ]
    }
}

/// Validated DeepSeek V4.1 FITQ 2.0 metadata attached to [`OfficialV41Catalog`].
#[derive(Debug, Clone)]
pub struct V41Fitq2Catalog {
    /// Dense backbone FITQ 2.0 projections (including `layers.{l}.attn.wo_a.slice.{0..7}`,
    /// `layers.{1,14}.engram.wkv`, and packed `layers.{l}.attn.indexer.wk`) by stem.
    /// Each entry stores the TP1 staging descriptor; TP2 callers query [`Self::dense_for_rank`].
    pub dense: BTreeMap<String, DenseProjectionStaging>,
    /// All native `#1405` packed `fq6` vision matrices by stem (`vision.blocks.*.attn.{wqkv,wo}`,
    /// `vision.blocks.*.mlp.{w1,w2}`, `aligner.{w1,w2}`).
    pub vision_fq6: BTreeMap<String, V41Fitq2VisionMatrix>,
    /// Validated FITQ 2.0 Engram table records (`layers.{1,14}.engram.embed.weight`) keyed by layer
    /// id, retained so `map_engram` and `engram_row_bytes` work for both full and role catalogs.
    pub engram_records: BTreeMap<usize, (String, Record)>,
    pub embed_int8row: bool,
    pub head_input_rotated: bool,
    pub embed_host_bytes: usize,
    pub head_host_bytes: usize,
    pub routed_expert_records: usize,
    pub routed_codes: BTreeSet<usize>,
    pub mtp_records: usize,
    pub has_bf16_mtp: bool,
}

impl V41Fitq2Catalog {
    /// Exact packed Engram row width in bytes (`258` for `int8row`, `194` for `packedrow fq6`).
    pub fn engram_row_bytes(&self) -> Result<usize> {
        ensure!(
            !self.engram_records.is_empty(),
            "V4.1 FITQ 2.0 catalog contains no Engram table records"
        );
        let mut width = None;
        for (layer, (name, record)) in &self.engram_records {
            let &[_, cols] = record.shape.as_slice() else {
                bail!("{name}: V4.1 FITQ 2.0 Engram table is not 2-D");
            };
            ensure!(cols == 256, "{name}: V4.1 FITQ 2.0 Engram width must be 256, got {cols}");
            let row = match record.kind {
                Kind::Int8Row => cols + 2,
                Kind::PackedRow {
                    marker: FITQ2_FQ6_MARKER,
                    unit_bits: FITQ2_FQ6_UNIT_BITS,
                } => packedrow_fq6_row_bytes(cols)? + 2,
                ref other => bail!("{name} (layer {layer}): unsupported FITQ 2.0 Engram kind {other:?}"),
            };
            if let Some(prev) = width {
                ensure!(
                    prev == row,
                    "V4.1 FITQ 2.0 Engram layers disagree on row width ({prev} vs {row} at layer {layer})"
                );
            } else {
                width = Some(row);
            }
        }
        width.context("V4.1 FITQ 2.0 Engram row width missing")
    }

    /// Resolve the exact [`DenseProjectionStaging`] descriptor for `stem` on `(rank, ranks)`.
    /// Whole modules (`ranks == 1`) return the pre-validated TP1 descriptor directly; TP2 shared
    /// expert halves (`ranks == 2`) delegate to read-only `formats::fitq2::plan_dense_projection`.
    pub fn dense_for_rank(
        &self,
        manifest: &Manifest,
        stem: &str,
        side: TrellisSide,
        rank: usize,
        ranks: usize,
    ) -> Result<DenseProjectionStaging> {
        let base = self
            .dense
            .get(stem)
            .with_context(|| format!("missing V4.1 FITQ 2.0 dense projection {stem}"))?;
        if ranks == 1 && rank == 0 && side == base.side {
            return Ok(base.clone());
        }
        let bands = if base.stem != base.record_name.strip_suffix(".weight").unwrap_or(&base.record_name) {
            Some(base.output_bands.clone())
        } else {
            None
        };
        let mut staged =
            plan_dense_projection(manifest, &base.record_name, side, rank, ranks, bands)?;
        staged.stem = stem.to_owned();
        Ok(staged)
    }

    pub fn vision_resident_bytes(&self) -> Result<u64> {
        self.vision_fq6.values().try_fold(0u64, |sum, m| {
            sum.checked_add(m.resident_bytes as u64)
                .context("V4.1 FITQ 2.0 vision resident bytes overflow")
        })
    }
}

fn is_routed_backbone(name: &str) -> bool {
    name.starts_with("layers.") && name.contains(".ffn.experts.")
}

fn is_vision_name(name: &str) -> bool {
    name.starts_with("vision.") || name.starts_with("aligner.") || name.starts_with("image_")
}

fn engram_layer_of(name: &str) -> Option<usize> {
    let tail = name.strip_prefix("layers.")?;
    let (layer, rest) = tail.split_once('.')?;
    (rest == "engram.embed.weight").then(|| layer.parse().ok()).flatten()
}

fn allowed_dense_split(stem: &str) -> Option<CoreSplit> {
    let tail = stem.strip_prefix("layers.")?;
    let (layer, rest) = tail.split_once('.')?;
    layer.parse::<usize>().ok()?;
    match rest {
        "attn.wq_a"
        | "attn.wq_b"
        | "attn.wkv"
        | "attn.wo_a"
        | "attn.wo_b"
        | "attn.indexer.wq_b"
        | "attn.indexer.wk"
        | "engram.wkv" => Some(CoreSplit::Whole),
        "ffn.shared_experts.w1" | "ffn.shared_experts.w3" => Some(CoreSplit::Output),
        "ffn.shared_experts.w2" => Some(CoreSplit::Input),
        _ => None,
    }
}

fn build_vision_fq6_matrix(
    manifest: &Manifest,
    name: &str,
    record: &Record,
    spec: &ExpectedTensor,
    marker: u32,
    sign_in: &str,
) -> Result<V41Fitq2VisionMatrix> {
    ensure!(
        is_vision_name(name) && name.ends_with(".weight"),
        "{name}: native fq6 vision record must be a vision/aligner weight"
    );
    ensure!(
        marker == FITQ2_FQ6_MARKER,
        "{name}: native vision requires fq6 marker {FITQ2_FQ6_MARKER}, got {marker}"
    );
    ensure!(
        spec.dtype == DType::Bf16 && record.shape == spec.shape && record.shape.len() == 2,
        "{name}: native fq6 vision shape/dtype mismatch (expected BF16 {:?}, got {:?})",
        spec.shape,
        record.shape
    );
    let [n, k] = [record.shape[0], record.shape[1]];
    let streams_part = PhysicalPart::from_record(record, "streams")?;
    let s_row_part = PhysicalPart::from_record(record, "s_row")?;
    let sign_rec = manifest
        .records
        .get(sign_in)
        .with_context(|| format!("{name}: missing sign_in record {sign_in}"))?;
    ensure!(
        sign_rec.kind == Kind::Signs && sign_rec.shape == [k],
        "{name}: invalid sign_in record {sign_in} ({:?}, {:?})",
        sign_rec.kind,
        sign_rec.shape
    );
    let in_signs_part = PhysicalPart::from_record(sign_rec, "bits")?;
    let tiles_bytes = fq6_vision_tiles_bytes(k, n)?;
    let payload_bytes = fq6_vision_payload_bytes(k, n)?;
    let suh_bytes = fq6_vision_suh_bytes(k)?;
    let resident_bytes = payload_bytes
        .checked_add(suh_bytes)
        .context("vision fq6 resident byte overflow")?;
    ensure!(
        streams_part.byte_length == tiles_bytes as u64,
        "{name}: streams length {} != expected {tiles_bytes}",
        streams_part.byte_length
    );
    ensure!(
        s_row_part.byte_length == (n * 4) as u64,
        "{name}: s_row length {} != expected {}",
        s_row_part.byte_length,
        n * 4
    );
    let stem = name.strip_suffix(".weight").unwrap().to_owned();
    Ok(V41Fitq2VisionMatrix {
        record_name: name.to_owned(),
        stem,
        shape: [n, k],
        marker,
        sign_in_record: sign_in.to_owned(),
        streams_part,
        s_row_part,
        in_signs_part,
        tiles_bytes,
        payload_bytes,
        suh_bytes,
        resident_bytes,
    })
}

fn validate_mtp_exact_spec(name: &str, official: &ExpectedTensor, actual: &SafetensorsTensorMetadata) -> Result<(ExpectedTensor, bool)> {
    let mut accepted = official.clone();
    let mut is_bf16_mtp = false;
    if official.dtype == DType::I8 && name.contains(".ffn.experts.") && actual.dtype == DType::Bf16 {
        ensure!(official.shape.len() == 2, "{name}: expected 2-D MTP expert");
        let n = official.shape[0];
        let k = official.shape[1].checked_mul(2).context("MTP expert width overflow")?;
        let bytes = (n as u64)
            .checked_mul(k as u64)
            .and_then(|v| v.checked_mul(2))
            .context("MTP expert byte length overflow")?;
        accepted = ExpectedTensor { dtype: DType::Bf16, shape: vec![n, k], bytes };
        is_bf16_mtp = true;
    } else if official.dtype == DType::F8E4M3 && actual.dtype == DType::Bf16 {
        let bytes = official.bytes.checked_mul(2).context("MTP BF16 byte length overflow")?;
        accepted = ExpectedTensor { dtype: DType::Bf16, shape: official.shape.clone(), bytes };
        is_bf16_mtp = true;
    }
    Ok((accepted, is_bf16_mtp))
}

fn register_dense_linear(
    manifest: &Manifest,
    name: &str,
    record: &Record,
    spec: &ExpectedTensor,
    marker: u32,
    exl3_core: &mut BTreeMap<String, CoreProjection>,
    dense: &mut BTreeMap<String, DenseProjectionStaging>,
) -> Result<()> {
    let stem = name
        .strip_suffix(".weight")
        .with_context(|| format!("{name}: V4.1 dense FITQ 2.0 record must end with .weight"))?;
    let split = allowed_dense_split(stem)
        .with_context(|| format!("{name}: unexpected V4.1 FITQ 2.0 dense projection"))?;
    ensure!(
        record.shape == spec.shape && record.shape.len() == 2,
        "{name}: shape mismatch (expected {:?}, got {:?})",
        spec.shape,
        record.shape
    );
    let bits = marker as usize;
    ensure!(fitq_dense_code(bits), "{name}: unsupported dense FITQ 2.0 marker {marker}");
    if stem.ends_with(GROUPED) {
        ensure!(
            record.shape == [GROUPS * WO_A_SLICE_ROWS, 4096],
            "{name}: grouped wo_a requires shape [8192, 4096], got {:?}",
            record.shape
        );
        let total_source: u64 = record.parts.values().map(|p| p.byte_length).sum();
        for group in 0..GROUPS {
            let band_stem = format!("{stem}.slice.{group}");
            let start = group * WO_A_SLICE_ROWS;
            let end = start + WO_A_SLICE_ROWS;
            let mut staged = plan_dense_projection(
                manifest,
                name,
                TrellisSide::Output,
                0,
                1,
                Some(vec![start..end]),
            )?;
            staged.stem = band_stem.clone();
            let proj = CoreProjection {
                stem: band_stem.clone(),
                bits,
                codebook: Exl3Codebook::FitqF32,
                shape: [WO_A_SLICE_ROWS, 4096],
                stored_outputs: WO_A_SLICE_ROWS,
                split: CoreSplit::Whole,
                source_bytes: total_source / GROUPS as u64,
            };
            staged.validate_against_core_layout(&exl3::core_layout(&proj, 0, 1)?)?;
            ensure!(exl3_core.insert(band_stem.clone(), proj).is_none(), "duplicate dense core {band_stem}");
            ensure!(dense.insert(band_stem, staged).is_none(), "duplicate dense staging");
        }
    } else {
        let staged = plan_dense_projection(manifest, name, TrellisSide::Output, 0, 1, None)?;
        let proj = CoreProjection {
            stem: stem.to_owned(),
            bits,
            codebook: Exl3Codebook::FitqF32,
            shape: [record.shape[0], record.shape[1]],
            stored_outputs: record.shape[0],
            split,
            source_bytes: record.parts.values().map(|p| p.byte_length).sum(),
        };
        staged.validate_against_core_layout(&exl3::core_layout(&proj, 0, 1)?)?;
        if split != CoreSplit::Whole {
            for rank in 0..2 {
                let side = if split == CoreSplit::Input {
                    TrellisSide::Input
                } else {
                    TrellisSide::Output
                };
                let tp2 = plan_dense_projection(manifest, name, side, rank, 2, None)?;
                tp2.validate_against_core_layout(&exl3::core_layout(&proj, rank, 2)?)?;
            }
        }
        ensure!(exl3_core.insert(stem.to_owned(), proj).is_none(), "duplicate dense core {stem}");
        ensure!(dense.insert(stem.to_owned(), staged).is_none(), "duplicate dense staging {stem}");
    }
    Ok(())
}

fn register_engram_record(
    name: &str,
    layer: usize,
    record: &Record,
    spec: &ExpectedTensor,
    engram_records: &mut BTreeMap<usize, (String, Record)>,
    tensors: &mut Vec<V41Tensor>,
) -> Result<()> {
    ensure!(
        record.role == "table" && record.shape == spec.shape,
        "{name}: invalid FITQ 2.0 Engram record (role {:?}, shape {:?}, expected {:?})",
        record.role,
        record.shape,
        spec.shape
    );
    let data_field = match record.kind {
        Kind::Int8Row => "u8",
        Kind::PackedRow {
            marker: FITQ2_FQ6_MARKER,
            unit_bits: FITQ2_FQ6_UNIT_BITS,
        } => "streams",
        ref other => bail!("{name}: unsupported FITQ 2.0 Engram encoding {other:?}"),
    };
    let data = record
        .parts
        .get(data_field)
        .with_context(|| format!("{name}: missing {data_field} part"))?;
    let scale = record
        .parts
        .get("scale")
        .with_context(|| format!("{name}: missing scale part"))?;
    let total_bytes = data
        .byte_length
        .checked_add(scale.byte_length)
        .context("FITQ 2.0 Engram byte length overflow")?;
    ensure!(
        engram_records.insert(layer, (name.to_owned(), record.clone())).is_none(),
        "duplicate FITQ 2.0 Engram record for layer {layer}"
    );
    tensors.push(V41Tensor {
        shard: record.shard.clone(),
        metadata: SafetensorsTensorMetadata {
            name: name.to_owned(),
            dtype: data.dtype.clone(),
            shape: record.shape.clone(),
            byte_offset: data.byte_offset,
            byte_length: total_bytes,
        },
        placement: V41TensorPlacement::HostMappedEngram,
    });
    Ok(())
}

/// Open and fully classify a standalone DeepSeek V4.1 FITQ 2.0 checkpoint for the coordinator.
/// Verifies every record in `fitq_manifest.json` against `official-v41-tensors.json` with 0
/// unknown, 0 missing, and 0 orphan sign records.
pub fn open_fitq2_catalog(view: CheckpointView) -> Result<OfficialV41Catalog> {
    let config_val = view.config()?;
    let config = OfficialV41Config::from_fitq2_json(&serde_json::to_vec(&config_val)?)?;
    let manifest = view
        .fitq2()
        .context("V4.1 FITQ 2.0 CheckpointView is missing its parsed manifest")?;
    let text = config.text();

    // Expected non-routed, non-scale official tensors (2,416 entries).
    let mut expected: BTreeMap<String, ExpectedTensor> = expected_tensors()?
        .into_iter()
        .filter(|(name, _)| !name.ends_with(".scale") && !is_routed_backbone(name))
        .collect();

    // Expected 30,720 routed backbone FITQ 2.0 records (`gate_up` + `down`).
    let mut expected_routed = BTreeSet::new();
    for layer in 0..text.num_hidden_layers {
        for expert in 0..text.n_routed_experts {
            expected_routed.insert(format!("layers.{layer}.ffn.experts.{expert}.gate_up"));
            expected_routed.insert(format!("layers.{layer}.ffn.experts.{expert}.down"));
        }
    }

    // Collect every referenced sign record so orphan signs fail closed.
    let mut referenced_signs = BTreeSet::new();
    for record in manifest.records.values() {
        match &record.kind {
            Kind::Linear { sign_in, .. }
            | Kind::InputRotated { sign_in, .. }
            | Kind::Decoded { sign_in, .. }
            | Kind::NativeVisionFq6 { sign_in, .. }
                if !sign_in.is_empty() =>
            {
                referenced_signs.insert(sign_in.as_str());
            }
            _ => {}
        }
    }

    let mut tensors = Vec::with_capacity(expected.len());
    let mut exl3_core = BTreeMap::new();
    let mut dense = BTreeMap::new();
    let mut vision_fq6 = BTreeMap::new();
    let mut engram_records = BTreeMap::new();
    let mut embed_int8row = false;
    let mut head_input_rotated = false;
    let mut embed_host_bytes = 0usize;
    let mut head_host_bytes = 0usize;
    let mut routed_expert_records = 0usize;
    let mut routed_codes = BTreeSet::new();
    let mut mtp_records = 0usize;
    let mut has_bf16_mtp = false;

    for (name, record) in &manifest.records {
        if record.kind == Kind::Signs {
            ensure!(
                referenced_signs.contains(name.as_str()),
                "orphan FITQ 2.0 sign record {name}"
            );
            continue;
        }
        ensure!(
            record.kind != Kind::Unused,
            "unexpected unused FITQ 2.0 record {name}"
        );
        if is_routed_backbone(name) {
            ensure!(
                expected_routed.remove(name),
                "unexpected FITQ 2.0 routed expert record {name}"
            );
            let Kind::Linear { marker, .. } = record.kind else {
                bail!("{name}: routed expert must be Kind::Linear, got {:?}", record.kind);
            };
            let want_shape = if name.ends_with(".gate_up") {
                [text.moe_intermediate_size * 2, text.hidden_size]
            } else {
                [text.hidden_size, text.moe_intermediate_size]
            };
            ensure!(
                record.shape == want_shape,
                "{name}: routed expert shape mismatch (expected {want_shape:?}, got {:?})",
                record.shape
            );
            ensure!(
                is_packed_fitq2_marker(marker),
                "{name}: unsupported routed FITQ 2.0 marker {marker}"
            );
            routed_expert_records += 1;
            routed_codes.insert(marker as usize);
            continue;
        }

        let spec = expected
            .remove(name)
            .with_context(|| format!("unexpected FITQ 2.0 record {name}"))?;

        if let Some(layer) = engram_layer_of(name) {
            ensure!(
                text.engram_layer_ids.contains(&layer),
                "{name}: unexpected Engram layer {layer}"
            );
            register_engram_record(name, layer, record, &spec, &mut engram_records, &mut tensors)?;
            continue;
        }

        if name == "embed.weight" {
            ensure!(
                record.shape == spec.shape,
                "embed.weight shape mismatch (expected {:?}, got {:?})",
                spec.shape,
                record.shape
            );
            match &record.kind {
                Kind::Int8Row => {
                    embed_int8row = true;
                    embed_host_bytes = usize::try_from(spec.bytes)?;
                    tensors.push(V41Tensor {
                        shard: record.shard.clone(),
                        metadata: SafetensorsTensorMetadata {
                            name: name.clone(),
                            dtype: DType::Bf16,
                            shape: spec.shape.clone(),
                            byte_offset: 0,
                            byte_length: spec.bytes,
                        },
                        placement: V41TensorPlacement::CoordinatorRtx,
                    });
                }
                Kind::Exact => {
                    let data = record.parts.get("data").context("embed.weight missing data")?;
                    let meta = SafetensorsTensorMetadata { name: name.clone(), ..data.clone() };
                    validate_tensor(&meta, &spec)?;
                    tensors.push(V41Tensor {
                        shard: record.shard.clone(),
                        metadata: meta,
                        placement: V41TensorPlacement::CoordinatorRtx,
                    });
                }
                other => bail!("embed.weight: unsupported FITQ 2.0 kind {other:?}"),
            }
            continue;
        }

        if name == "head.weight" {
            ensure!(
                record.shape == spec.shape,
                "head.weight shape mismatch (expected {:?}, got {:?})",
                spec.shape,
                record.shape
            );
            match &record.kind {
                Kind::InputRotated { .. } => {
                    head_input_rotated = true;
                    head_host_bytes = usize::try_from(spec.bytes)?;
                    tensors.push(V41Tensor {
                        shard: record.shard.clone(),
                        metadata: SafetensorsTensorMetadata {
                            name: name.clone(),
                            dtype: DType::Bf16,
                            shape: spec.shape.clone(),
                            byte_offset: 0,
                            byte_length: spec.bytes,
                        },
                        placement: V41TensorPlacement::CoordinatorRtx,
                    });
                }
                Kind::Exact => {
                    let data = record.parts.get("data").context("head.weight missing data")?;
                    let meta = SafetensorsTensorMetadata { name: name.clone(), ..data.clone() };
                    validate_tensor(&meta, &spec)?;
                    tensors.push(V41Tensor {
                        shard: record.shard.clone(),
                        metadata: meta,
                        placement: V41TensorPlacement::CoordinatorRtx,
                    });
                }
                other => bail!("head.weight: unsupported FITQ 2.0 kind {other:?}"),
            }
            continue;
        }

        if let Kind::NativeVisionFq6 { marker, rot_in, sign_in } = &record.kind {
            ensure!(*rot_in == 128, "{name}: V4.1 native vision requires rot_in=128, got {rot_in}");
            let matrix = build_vision_fq6_matrix(manifest, name, record, &spec, *marker, sign_in)?;
            ensure!(
                vision_fq6.insert(matrix.stem.clone(), matrix).is_none(),
                "duplicate native vision fq6 matrix {name}"
            );
            continue;
        }

        if name.starts_with("mtp.") {
            mtp_records += 1;
            match &record.kind {
                Kind::Exact => {
                    let data = record.parts.get("data").with_context(|| format!("{name}: missing data"))?;
                    let meta = SafetensorsTensorMetadata { name: name.clone(), ..data.clone() };
                    let (accepted, is_bf16) = validate_mtp_exact_spec(name, &spec, &meta)?;
                    validate_tensor(&meta, &accepted)?;
                    has_bf16_mtp |= is_bf16;
                    tensors.push(V41Tensor {
                        shard: record.shard.clone(),
                        metadata: meta,
                        placement: V41TensorPlacement::CoordinatorRtx,
                    });
                }
                Kind::Linear { .. } => {
                    // Future bundled quantized MTP records classify cleanly; `--dspark` fails
                    // closed until PR 3.
                }
                other => bail!("{name}: unsupported MTP FITQ 2.0 kind {other:?}"),
            }
            continue;
        }

        match &record.kind {
            Kind::Linear { marker, .. } => {
                register_dense_linear(
                    manifest,
                    name,
                    record,
                    &spec,
                    *marker,
                    &mut exl3_core,
                    &mut dense,
                )?;
            }
            Kind::Exact => {
                let data = record.parts.get("data").with_context(|| format!("{name}: missing data"))?;
                let meta = SafetensorsTensorMetadata { name: name.clone(), ..data.clone() };
                validate_tensor(&meta, &spec)?;
                tensors.push(V41Tensor {
                    shard: record.shard.clone(),
                    metadata: meta,
                    placement: v41_tensor_placement(name),
                });
            }
            other => bail!("{name}: unsupported V4.1 FITQ 2.0 record kind {other:?}"),
        }
    }

    ensure!(
        expected_routed.is_empty(),
        "V4.1 FITQ 2.0 checkpoint lacks {} routed expert records: {}",
        expected_routed.len(),
        expected_routed.iter().take(8).cloned().collect::<Vec<_>>().join(", ")
    );
    ensure!(
        expected.is_empty(),
        "V4.1 FITQ 2.0 checkpoint lacks {} official tensors: {}",
        expected.len(),
        expected.keys().take(8).map(String::as_str).collect::<Vec<_>>().join(", ")
    );
    ensure!(
        engram_records.len() == text.engram_layer_ids.len(),
        "V4.1 FITQ 2.0 checkpoint missing Engram tables"
    );

    let fitq2_catalog = V41Fitq2Catalog {
        dense,
        vision_fq6,
        engram_records,
        embed_int8row,
        head_input_rotated,
        embed_host_bytes,
        head_host_bytes,
        routed_expert_records,
        routed_codes,
        mtp_records,
        has_bf16_mtp,
    };
    fitq2_catalog.engram_row_bytes()?;

    tensors.sort_by(|a, b| a.metadata.name.cmp(&b.metadata.name));
    let snapshot = view.snapshot().to_path_buf();
    Ok(OfficialV41Catalog {
        source: CatalogSource::Selected(view),
        reader: Default::default(),
        exl3_arena_bytes: Default::default(),
        format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
        experts: v41_routed_shape(&config),
        config: Some(config),
        snapshot,
        tensors,
        exl3: None,
        exl3_core,
        fitq2: Some(fitq2_catalog),
        nvfp4: None,
        fp8: None,
    })
}

/// Open a role-scoped V4.1 FITQ 2.0 catalog (e.g. `"vision"` or `"engram"`), validating the full
/// `fitq_manifest.json` + `model.safetensors.index.json` while opening ONLY the physical shard(s)
/// holding records selected by `needed` (plus their referenced `sign_in` records).
pub fn open_fitq2_role_catalog(
    snapshot: &Path,
    role: &str,
    needed: impl Fn(&str) -> bool,
) -> Result<OfficialV41Catalog> {
    let config_bytes = std::fs::read(snapshot.join("config.json"))
        .with_context(|| format!("{role}: reading config.json in {}", snapshot.display()))?;
    let config_val: serde_json::Value = fitq2::unique_json(&config_bytes)?;
    let config = OfficialV41Config::from_fitq2_json(&config_bytes)?;
    let manifest_bytes = std::fs::read(snapshot.join(fitq2::MANIFEST))
        .with_context(|| format!("{role}: reading {} in {}", fitq2::MANIFEST, snapshot.display()))?;
    let index_bytes = std::fs::read(snapshot.join(fitq2::INDEX))
        .with_context(|| format!("{role}: reading {} in {}", fitq2::INDEX, snapshot.display()))?;
    let addendum_path = snapshot.join(fitq2::ADDENDUM);
    let addendum_bytes = addendum_path
        .try_exists()?
        .then(|| std::fs::read(&addendum_path))
        .transpose()?;
    let manifest = Manifest::read_role(
        snapshot,
        header_policy::fitq2_forms(&config_val),
        &manifest_bytes,
        &index_bytes,
        addendum_bytes.as_deref(),
        &needed,
    )
    .with_context(|| format!("opening V4.1 FITQ 2.0 role {role} at {}", snapshot.display()))?;

    let mut expected: BTreeMap<String, ExpectedTensor> = expected_tensors()?
        .into_iter()
        .filter(|(name, _)| !name.ends_with(".scale") && !is_routed_backbone(name) && needed(name))
        .collect();

    let mut tensors = Vec::with_capacity(expected.len());
    let mut exl3_core = BTreeMap::new();
    let mut dense = BTreeMap::new();
    let mut vision_fq6 = BTreeMap::new();
    let mut engram_records = BTreeMap::new();

    for (name, record) in &manifest.records {
        if record.kind == Kind::Signs {
            continue;
        }
        if is_routed_backbone(name) {
            bail!("{role}: {ROUTED_UNSUPPORTED}");
        }
        let spec = expected
            .remove(name)
            .with_context(|| format!("{role}: unexpected FITQ 2.0 record {name}"))?;

        if let Some(layer) = engram_layer_of(name) {
            register_engram_record(name, layer, record, &spec, &mut engram_records, &mut tensors)?;
            continue;
        }

        if let Kind::NativeVisionFq6 { marker, rot_in, sign_in } = &record.kind {
            ensure!(*rot_in == 128, "{role}: {name} V4.1 native vision requires rot_in=128, got {rot_in}");
            let matrix = build_vision_fq6_matrix(&manifest, name, record, &spec, *marker, sign_in)?;
            ensure!(
                vision_fq6.insert(matrix.stem.clone(), matrix).is_none(),
                "{role}: duplicate native vision fq6 matrix {name}"
            );
            continue;
        }

        match &record.kind {
            Kind::Linear { marker, .. } => {
                register_dense_linear(
                    &manifest,
                    name,
                    record,
                    &spec,
                    *marker,
                    &mut exl3_core,
                    &mut dense,
                )?;
            }
            Kind::Exact => {
                let data = record
                    .parts
                    .get("data")
                    .with_context(|| format!("{role}: {name} missing data"))?;
                let meta = SafetensorsTensorMetadata { name: name.clone(), ..data.clone() };
                validate_tensor(&meta, &spec)?;
                tensors.push(V41Tensor {
                    shard: record.shard.clone(),
                    metadata: meta,
                    placement: v41_tensor_placement(name),
                });
            }
            other => bail!("{role}: {name} has unsupported FITQ 2.0 kind {other:?}"),
        }
    }

    ensure!(
        expected.is_empty(),
        "{role}: V4.1 FITQ 2.0 checkpoint lacks {} required tensors: {}",
        expected.len(),
        expected.keys().take(8).map(String::as_str).collect::<Vec<_>>().join(", ")
    );
    if !engram_records.is_empty() {
        let probe = V41Fitq2Catalog {
            dense: BTreeMap::new(),
            vision_fq6: BTreeMap::new(),
            engram_records: engram_records.clone(),
            embed_int8row: false,
            head_input_rotated: false,
            embed_host_bytes: 0,
            head_host_bytes: 0,
            routed_expert_records: 0,
            routed_codes: BTreeSet::new(),
            mtp_records: 0,
            has_bf16_mtp: false,
        };
        probe.engram_row_bytes()?;
    }

    tensors.sort_by(|a, b| a.metadata.name.cmp(&b.metadata.name));
    Ok(OfficialV41Catalog {
        source: CatalogSource::Legacy,
        reader: Default::default(),
        exl3_arena_bytes: Default::default(),
        format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
        experts: v41_routed_shape(&config),
        config: Some(config),
        snapshot: snapshot.to_path_buf(),
        tensors,
        exl3: None,
        exl3_core,
        fitq2: Some(V41Fitq2Catalog {
            dense,
            vision_fq6,
            engram_records,
            embed_int8row: false,
            head_input_rotated: false,
            embed_host_bytes: 0,
            head_host_bytes: 0,
            routed_expert_records: 0,
            routed_codes: BTreeSet::new(),
            mtp_records: 0,
            has_bf16_mtp: false,
        }),
        nvfp4: None,
        fp8: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn v41_fitq2_fail_closed_seams_and_engram_widths() -> Result<()> {
        let spark_err = format!("{:#}", refuse_routed_spark("spark-rank-0").unwrap_err());
        assert!(spark_err.contains("PR 2c after #1477"), "{spark_err}");

        let make_rec = |kind: Kind| Record {
            kind,
            shape: vec![16, 256],
            layer: 1,
            role: "table".to_owned(),
            shard: "model-00001-of-00001.safetensors".to_owned(),
            parts: BTreeMap::new(),
        };
        let mut cat = V41Fitq2Catalog {
            dense: BTreeMap::new(),
            vision_fq6: BTreeMap::new(),
            engram_records: BTreeMap::from([
                (1, ("layers.1.engram.embed.weight".into(), make_rec(Kind::Int8Row))),
                (14, ("layers.14.engram.embed.weight".into(), make_rec(Kind::Int8Row))),
            ]),
            embed_int8row: true,
            head_input_rotated: true,
            embed_host_bytes: 129280 * 5120 * 2,
            head_host_bytes: 129280 * 5120 * 2,
            routed_expert_records: 30_720,
            routed_codes: BTreeSet::new(),
            mtp_records: 0,
            has_bf16_mtp: false,
        };
        assert_eq!(cat.engram_row_bytes()?, 258);

        let fq6 = Kind::PackedRow {
            marker: FITQ2_FQ6_MARKER,
            unit_bits: FITQ2_FQ6_UNIT_BITS,
        };
        cat.engram_records.insert(
            1,
            ("layers.1.engram.embed.weight".into(), make_rec(fq6.clone())),
        );
        // Mixed Engram layer widths fail closed.
        assert!(cat.engram_row_bytes().is_err());

        cat.engram_records.insert(
            14,
            ("layers.14.engram.embed.weight".into(), make_rec(fq6)),
        );
        assert_eq!(cat.engram_row_bytes()?, 194);
        Ok(())
    }

    #[test]
    fn from_v41_catalog_builds_remote_engram_sources_for_fitq2_int8row_and_fq6() -> Result<()> {
        use crate::push_load::builder::EngramLayerSource;
        use cuteafd_loader_io::formats::fitq2::{FITQ2_FQ6_MARKER, FITQ2_FQ6_UNIT_BITS};

        let dir = tempfile::tempdir()?;
        let mut config_json: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json"
        ))?;
        config_json["quantization_config"] = serde_json::json!({
            "quant_method": "fitq",
            "format_version": 2,
            "version": "2.0.1",
            "tile_order": "input_major",
            "manifest": "fitq_manifest.json",
        });
        let config = OfficialV41Config::from_fitq2_json(&serde_json::to_vec(&config_json)?)?;
        let make_rec = |kind: Kind, data_field: &str, data_shape: Vec<usize>, data_bytes: u64, data_dtype: DType| Record {
            kind,
            shape: vec![16, 256],
            shard: "model-00001-of-00001.safetensors".into(),
            layer: 1,
            role: "table".into(),
            parts: BTreeMap::from([
                (
                    data_field.into(),
                    SafetensorsTensorMetadata {
                        name: format!("x.{data_field}"),
                        dtype: data_dtype,
                        shape: data_shape,
                        byte_offset: 64,
                        byte_length: data_bytes,
                    },
                ),
                (
                    "scale".into(),
                    SafetensorsTensorMetadata {
                        name: "x.scale".into(),
                        dtype: DType::F16,
                        shape: vec![16],
                        byte_offset: 64 + data_bytes,
                        byte_length: 32,
                    },
                ),
            ]),
        };

        for (label, kind, data_field, data_shape, data_bytes, data_dtype, want_w, want_s) in [
            ("int8row", Kind::Int8Row, "u8", vec![16, 256], 16 * 256, DType::U8, 256usize, 2usize),
            (
                "packedrow_fq6",
                Kind::PackedRow { marker: FITQ2_FQ6_MARKER, unit_bits: FITQ2_FQ6_UNIT_BITS },
                "streams",
                vec![16, 48],
                16 * 192,
                DType::I32,
                192usize,
                2usize,
            ),
        ] {
            let rec1 = make_rec(kind.clone(), data_field, data_shape.clone(), data_bytes, data_dtype.clone());
            let rec14 = make_rec(kind, data_field, data_shape, data_bytes, data_dtype);
            let fitq2 = V41Fitq2Catalog {
                dense: BTreeMap::new(),
                vision_fq6: BTreeMap::new(),
                engram_records: BTreeMap::from([
                    (1, ("layers.1.engram.embed.weight".into(), rec1)),
                    (14, ("layers.14.engram.embed.weight".into(), rec14)),
                ]),
                embed_int8row: false,
                head_input_rotated: false,
                embed_host_bytes: 0,
                head_host_bytes: 0,
                routed_expert_records: 0,
                routed_codes: BTreeSet::new(),
                mtp_records: 0,
                has_bf16_mtp: false,
            };
            let catalog = OfficialV41Catalog {
                source: CatalogSource::Legacy,
                reader: Default::default(),
                exl3_arena_bytes: Default::default(),
                format: crate::plan::checkpoint::CheckpointFormat::HfIndexed,
                experts: v41_routed_shape(&config),
                config: Some(config.clone()),
                snapshot: dir.path().to_path_buf(),
                tensors: Vec::new(),
                exl3: None,
                exl3_core: BTreeMap::new(),
                fitq2: Some(fitq2),
                nvfp4: None,
                fp8: None,
            };
            let sources = EngramLayerSource::from_v41_catalog(&catalog)?;
            assert_eq!(sources.len(), 2, "{label}");
            for source in &sources {
                assert_eq!(source.row_bytes(), want_w + want_s, "{label}");
                assert_eq!(source.paired_widths(), Some((want_w, want_s)), "{label}");
                assert_eq!(source.total_rows()?, 16, "{label}");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires both real DeepSeek V4.1 FITQ 2.0 snapshots mounted on /mnt/sparknest or via env vars"]
    fn real_v41_fitq2_snapshots_classify_cleanly_zero_unknown_both_checkpoints() -> Result<()> {
        use crate::push_load::builder::EngramLayerSource;

        let cases = [
            (
                "2.60bpw (packedrow fq6 Engram)",
                "CUTEAFD_V41_FITQ2_260_SNAPSHOT",
                "/mnt/sparknest/hf-home/hub/models--Morrowmake--DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw/snapshots/7909f6e2e8aa5b920d9f03551bc8bcfdba15b4d1",
                194usize,
            ),
            (
                "3.25bpw (int8row Engram)",
                "CUTEAFD_V41_FITQ2_325_SNAPSHOT",
                "/mnt/sparknest/hf-home/hub/models--AdrienBrault--DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw/snapshots/4deced772d8aba18858917de3540c6965f528b1a",
                258usize,
            ),
        ];

        for (label, env_key, default_path, want_engram_row) in cases {
            let (root, explicit) = match std::env::var_os(env_key) {
                Some(v) => (std::path::PathBuf::from(v), true),
                None => (std::path::PathBuf::from(default_path), false),
            };
            if !root.is_dir() {
                if explicit {
                    bail!("{label}: {env_key} points to missing directory {}", root.display());
                }
                eprintln!("SKIP [{label}]: snapshot {} not mounted on this host", root.display());
                continue;
            }
            let catalog = read_official_v41_catalog(&root)?;
            let fitq2 = catalog.fitq2().context("expected FITQ 2.0 catalog")?;
            assert_eq!(fitq2.routed_expert_records, 30_720, "{label}");
            assert_eq!(fitq2.vision_fq6.len(), 130, "{label}");
            assert_eq!(fitq2.engram_records.len(), 2, "{label}");
            assert!(fitq2.embed_int8row, "{label}");
            assert!(fitq2.head_input_rotated, "{label}");
            assert_eq!(catalog.engram_row_bytes()?, want_engram_row, "{label}");
            // 40 layers * (wq_a, wq_b, wkv, 8*wo_a.slice, wo_b, w1, w3, w2) = 40*15 = 600
            // + 8 indexer.wq_b + 3 packed indexer.wk (layers 2,8,14; layer 20 exact BF16)
            // + 2 engram.wkv = 613 dense FITQ 2.0 projections.
            assert_eq!(fitq2.dense.len(), 613, "{label}");
            assert!(fitq2.dense.contains_key("layers.2.attn.indexer.wk"), "{label}");
            assert!(fitq2.dense.contains_key("layers.8.attn.indexer.wk"), "{label}");
            assert!(fitq2.dense.contains_key("layers.14.attn.indexer.wk"), "{label}");
            assert!(!fitq2.dense.contains_key("layers.20.attn.indexer.wk"), "{label}");
            assert_eq!(
                catalog.tensor("layers.20.attn.indexer.wk.weight")?.metadata.dtype,
                DType::Bf16,
                "{label}"
            );
            assert!(fitq2.dense.contains_key("layers.1.engram.wkv"), "{label}");
            assert!(fitq2.dense.contains_key("layers.14.engram.wkv"), "{label}");
            assert_eq!(fitq2.vision_resident_bytes()?, 365_154_304, "{label}");

            // Map and pack real Engram rows from both layers.
            for layer in [1usize, 14] {
                // SAFETY: read-only checkpoint snapshot on /mnt/sparknest is immutable for the test.
                let table = unsafe { catalog.map_engram(layer)? };
                assert_eq!(table.encoding().row_bytes(), want_engram_row, "{label} layer {layer}");
                let mut row = vec![0u8; want_engram_row];
                table.pack_rows(&[0], &mut row)?;
                assert!(row.iter().any(|&b| b != 0), "{label} layer {layer}: row 0 unexpectedly all-zero");
            }

            // Engram role catalog works without opening routed shards AND feeds Remote Engram
            // builders (`EngramLayerSource::from_v41_catalog`) identically to the full catalog.
            let engram_cat = read_official_v41_engram_catalog(&root)?;
            assert_eq!(engram_cat.engram_row_bytes()?, want_engram_row, "{label}");
            let full_remote = EngramLayerSource::from_v41_catalog(&catalog)?;
            let role_remote = EngramLayerSource::from_v41_catalog(&engram_cat)?;
            assert_eq!(full_remote, role_remote, "{label}: full vs engram-role Remote Engram sources mismatch");
            assert_eq!(full_remote.len(), 2, "{label}");
            for source in &full_remote {
                assert_eq!(source.row_bytes(), want_engram_row, "{label}");
                assert_eq!(source.paired_widths(), Some((want_engram_row - 2, 2)), "{label}");
            }

            // Vision role catalog opens only vision shards and matches full catalog 130/130 + 136/136.
            let vision_names: HashSet<String> = catalog
                .tensors()
                .iter()
                .map(|t| t.metadata.name.clone())
                .filter(|n| is_vision_name(n))
                .chain(fitq2.vision_fq6.values().map(|m| m.record_name.clone()))
                .collect();
            assert_eq!(vision_names.len(), 266, "{label}");
            let vision_cat =
                read_official_v41_role_catalog(&root, "vision", |n| vision_names.contains(n))?;
            let vision_fitq2 = vision_cat.fitq2().context("vision role missing fitq2")?;
            assert_eq!(vision_fitq2.vision_fq6, fitq2.vision_fq6, "{label}");
            assert_eq!(vision_cat.tensors().len(), 136, "{label}");

            // Routed Spark catalog fails closed until PR 2c.
            let spark_err = format!("{:#}", read_official_v41_spark_catalog(&root, 0, 4).unwrap_err());
            assert!(spark_err.contains("PR 2c after #1477"), "{label}: {spark_err}");
            eprintln!(
                "AUDIT PASS [{label}]: dense={} vision_fq6={} vision_exact=136 routed={} engram_row={}B remote_engram_layers={} routed_codes={:?}",
                fitq2.dense.len(),
                fitq2.vision_fq6.len(),
                fitq2.routed_expert_records,
                want_engram_row,
                full_remote.len(),
                fitq2.routed_codes,
            );
        }
        Ok(())
    }
}
