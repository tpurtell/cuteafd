//! Final V4.1 target operands, planned before allocation or payload reads.
use super::resident::Fp8Head;
use cuteafd_loader_io::SafetensorsTensorMetadata;
use cuteafd_loader_placement::{OfficialV41Catalog, serving_capacity::WeightArenaLayout};
use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3::{core_layout, core_modules, resident_bytes};
use cuteafd_loader_placement::formats::trellis_core::{CoreProjection, CoreSplit, CoreWeightLayout};

/// Coordinator EXL3 modules by stem; empty for a checkpoint that stores its matrices natively.
pub type CoreModules = BTreeMap<String, CoreProjection>;
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;

pub struct TargetLayout { pub ranks: Vec<WeightArenaLayout> }
impl TargetLayout {
    pub fn new(catalog: &OfficialV41Catalog, placement: Option<[usize; 40]>,
        gpu_embedding: bool, head: Fp8Head, split_query: bool, split_output: bool) -> Result<Self> {
        Self::from_headers(catalog.tensors().iter().map(|tensor| &tensor.metadata), catalog.exl3_core(),
            placement, gpu_embedding, head, split_query, split_output)
    }

    /// Dense programs for a resident rank, or the union for the offline plan.
    /// The final arenas decide ownership. Repeated equal geometries share one kernel.
    pub fn fitq2_core(&self, core: &CoreModules, rank: Option<usize>) -> Result<Vec<CoreWeightLayout>> {
        let ranks = self.ranks.len();
        ensure!(rank.is_none_or(|r| r < ranks), "missing V4.1 FITQ core rank");
        let mut active = Vec::<CoreWeightLayout>::new();
        for module in core.values() {
            let name = format!("{}.trellis", module.stem);
            let Some((owner, _)) = self.ranks.iter().enumerate().find(|(r, arena)|
                rank.is_none_or(|id| id == *r) && arena.view(&name).is_some()) else { continue };
            let split = module.stem == "head" || module.split != CoreSplit::Whole;
            let weight = if split { core_layout(module, owner, ranks)? } else { core_layout(module, 0, 1)? };
            ensure!(weight.codebook.is_fitq(), "unexpected MUL1 module {}", module.stem);
            if !active.iter().any(|other| other.shape == weight.shape && other.side == weight.side
                && other.bits == weight.bits && other.codebook == weight.codebook
                && (other.stem == "head") == (weight.stem == "head")) {
                active.push(weight);
            }
        }
        ensure!(!active.is_empty(), "empty V4.1 FITQ core rank");
        Ok(active)
    }

    pub fn from_headers<'a>(tensors: impl IntoIterator<Item = &'a SafetensorsTensorMetadata>, core: &CoreModules,
        placement: Option<[usize; 40]>, gpu_embedding: bool, head: Fp8Head,
        split_query: bool, split_output: bool) -> Result<Self> {
        let tensors: BTreeMap<_, _> = tensors.into_iter().map(|tensor| (tensor.name.as_str(), tensor)).collect();
        ensure!(placement.is_some() || !(split_query || split_output), "projection TP2 requires two target GPUs");
        ensure!(placement.as_ref().is_none_or(|map| map.iter().all(|&rank| rank < 2)), "invalid target weight placement");
        let count = if placement.is_some() { 2 } else { 1 };
        ensure!(core.is_empty() || !(split_query || split_output), "projection TP2 is unsupported for EXL3 attention");
        ensure!((head == Fp8Head::Exl3) == core.contains_key("head"), "vocabulary mode {} does not fit this checkpoint", head.setting());
        let head_tensor = tensors.get("head.weight").filter(|_| head != Fp8Head::Exl3);
        ensure!(head_tensor.is_some() || head == Fp8Head::Exl3, "missing vocabulary checkpoint operand");
        ensure!(head_tensor.is_none_or(|head_tensor| head_tensor.dtype == cuteafd_core::DType::Bf16 && head_tensor.shape == [129280, 5120]
            && head_tensor.byte_length == 129280 * 10240), "unexpected vocabulary checkpoint geometry");
        let mut requests = vec![BTreeMap::new(); count];
        for layer in 0..40 {
            let rank = placement.map(|map| map[layer]).unwrap_or(0);
            let mut names = Vec::new();
            for kind in ["attn", "ffn"] {
                names.extend([format!("layers.{layer}.hc_{kind}_fn"),
                    format!("layers.{layer}.hc_{kind}_scale"), format!("layers.{layer}.hc_{kind}_base"),
                    format!("layers.{layer}.{kind}_norm.weight")]);
            }
            names.extend(["weight", "bias", "bias_vl"].map(|suffix| format!("layers.{layer}.ffn.gate.{suffix}")));
            names.extend(["kv_norm.weight", "q_norm.weight", "attn_sink"].map(|suffix| format!("layers.{layer}.attn.{suffix}")));
            // Quantized matrices: an FP8 payload with its scales, or EXL3 modules.
            let mut matrices = ["wkv", "wq_a", "wo_a"].map(|stem| format!("layers.{layer}.attn.{stem}")).to_vec();
            for (split, stem) in [(split_query, "wq_b"), (split_output, "wo_b")] {
                if !split { matrices.push(format!("layers.{layer}.attn.{stem}")); }
            }
            if [2, 8, 14, 20].contains(&layer) {
                names.extend(["wkv", "norm"].map(|stem| format!("layers.{layer}.attn.compressor.{stem}.weight")));
                if layer != 20 { names.push(format!("layers.{layer}.attn.compressor.wgate.weight")); }
                let wk_stem = format!("layers.{layer}.attn.indexer.wk");
                if core.contains_key(&wk_stem) {
                    matrices.push(wk_stem);
                } else {
                    names.push(format!("{wk_stem}.weight"));
                }
                names.push(format!("layers.{layer}.attn.indexer.k_norm.weight"));
            }
            if [2, 8, 14, 20, 24, 28, 32, 36].contains(&layer) {
                matrices.push(format!("layers.{layer}.attn.indexer.wq_b"));
                names.push(format!("layers.{layer}.attn.indexer.weights_proj.weight"));
            }
            if placement.is_none() {
                matrices.extend(["w1", "w3", "w2"].map(|stem| format!("layers.{layer}.ffn.shared_experts.{stem}")));
            }
            if [1, 14].contains(&layer) {
                let wkv_stem = format!("layers.{layer}.engram.wkv");
                if core.contains_key(&wkv_stem) {
                    matrices.push(wkv_stem);
                    names.extend(["q_weight", "k_weight"].map(|suffix| format!("layers.{layer}.engram.{suffix}")));
                } else {
                    names.extend(["wkv.weight", "wkv.scale", "q_weight", "k_weight"]
                        .map(|suffix| format!("layers.{layer}.engram.{suffix}")));
                }
            }
            for stem in matrices {
                let modules = core_modules(core, &stem);
                if modules.is_empty() { names.extend(["weight", "scale"].map(|suffix| format!("{stem}.{suffix}"))); }
                if modules.len() == WO_A_SLICES && !modules[0].codebook.is_fitq() {
                    insert(&mut requests[rank], wo_a_tables_name(&stem), WO_A_TABLE_BYTES)?;
                }
                for module in modules { insert_module(&mut requests[rank], module, 0, 1)?; }
            }
            for name in names {
                let tensor = tensors.get(name.as_str()).with_context(|| format!("missing target operand {name}"))?;
                let bytes = usize::try_from(resident_bytes(tensor))?;
                insert(&mut requests[rank], name.clone(), bytes)?;
                if name.ends_with(".weight") && tensor.dtype == cuteafd_core::DType::F8E4M3 {
                    // Grouped wo_a uses its stored group-local extent, not expanded geometry.
                    insert(&mut requests[rank], packed_scale_name(&name), bytes / 32)?;
                }
            }
            if placement.is_some() {
                for (rank, requests) in requests.iter_mut().enumerate() {
                    for stem in ["w1", "w3", "w2"] {
                        if let Some(module) = core.get(&format!("layers.{layer}.ffn.shared_experts.{stem}")) {
                            insert_module(requests, module, rank, 2)?;
                            continue;
                        }
                        let name = format!("layers.{layer}.ffn.shared_experts.{stem}.weight");
                        let shape = if stem == "w2" { [5120, 2304] } else { [2304, 5120] };
                        let bytes = fp8_half_bytes(&tensors, &name, shape)?;
                        insert(requests, name.clone(), bytes)?;
                        insert(requests, packed_scale_name(&name), bytes / 32)?;
                    }
                    for (split, stem, shape) in [(split_query, "wq_b", [32768, 1280]), (split_output, "wo_b", [5120, 8192])] {
                        if split {
                            let name = format!("layers.{layer}.attn.{stem}.weight");
                            let bytes = fp8_half_bytes(&tensors, &name, shape)?;
                            insert(requests, name.clone(), bytes)?;
                            insert(requests, packed_scale_name(&name), bytes / 32)?;
                        }
                    }
                }
            }
        }
        if gpu_embedding {
            insert(&mut requests[0], "embed.weight".into(), usize::try_from(tensors.get("embed.weight").context("missing embedding")?.byte_length)?)?;
        }
        insert(&mut requests[count - 1], "norm.weight".into(), usize::try_from(tensors.get("norm.weight").context("missing norm")?.byte_length)?)?;
        for (rank, requests) in requests.iter_mut().enumerate() {
            if let Some(module) = core.get("head") { insert_module(requests, module, rank, count)?; }
            for (name, bytes) in head_requests(129280 / count, head)? { insert(requests, name, bytes)?; }
        }
        Ok(Self { ranks: requests.into_iter().enumerate().map(|(rank, requests)|
            WeightArenaLayout::new(format!("v41/target/gpu{rank}"), requests)).collect::<Result<_>>()? })
    }

    /// Extra conversion storage beside the entire preallocated final backing.
    pub fn vocabulary_transient_bytes(head: Fp8Head, ranks: usize) -> Result<usize> {
        ensure!(matches!(ranks, 1 | 2), "invalid V4.1 target rank count");
        Ok(match head {
            Fp8Head::Packed => (129280 / ranks) * 10240,
            Fp8Head::All => 16 * 10240,
            Fp8Head::Off | Fp8Head::Draft | Fp8Head::Exl3 => 0,
        })
    }
}

/// Independently retired dense dSpark weights; routed experts have their own arena.
pub fn draft_layout(catalog: &OfficialV41Catalog) -> Result<WeightArenaLayout> {
    draft_layout_from_headers(catalog.tensors().iter().map(|tensor| &tensor.metadata), catalog.exl3_core())
}

/// The one dSpark dense recipe the planner and the serving loader both charge:
/// checkpoint headers only, so planning needs no catalog or payload read.
pub fn draft_layout_from_headers<'a>(tensors: impl IntoIterator<Item = &'a SafetensorsTensorMetadata>,
    core: &CoreModules) -> Result<WeightArenaLayout> {
    let mut requests = BTreeMap::new();
    for module in core.values().filter(|module| module.stem.starts_with("mtp.")) {
        insert_module(&mut requests, module, 0, 1)?;
        if !module.codebook.is_fitq() {
            if let Some(wo_a) = module.stem.strip_suffix(".slice.0") {
                insert(&mut requests, wo_a_tables_name(wo_a), WO_A_TABLE_BYTES)?;
            }
        }
    }
    for meta in tensors {
        let name = &meta.name;
        if !name.starts_with("mtp.") || name.contains(".ffn.experts.")
            || core.contains_key(cuteafd_loader_placement::plan::format::split_stem(name).0) { continue; }
        let bytes = usize::try_from(resident_bytes(meta))?;
        insert(&mut requests, name.clone(), bytes)?;
        if name.ends_with(".weight") && meta.dtype == cuteafd_core::DType::F8E4M3
            && (!name.ends_with(".main_proj.weight") || name == "mtp.0.main_proj.weight") {
            insert(&mut requests, packed_scale_name(name), bytes / 32)?;
        }
    }
    WeightArenaLayout::new("v41/dspark/dense", requests)
}

/// The bundled vision tower's BF16 tensors, in the serving loader's order.
pub fn vision_names() -> Vec<String> {
    let mut names = ["vision.patch_embed.proj.weight", "vision.patch_embed.proj.bias", "vision.norm.weight",
        "aligner.w1.weight", "aligner.w1.bias", "aligner.w2.weight", "aligner.w2.bias",
        "image_start", "image_end", "image_newline"].map(String::from).to_vec();
    for layer in 0..32 {
        for suffix in ["norm1.weight", "attn.wqkv.weight", "attn.wqkv.bias", "attn.wo.weight",
            "attn.wo.bias", "norm2.weight", "mlp.w1.weight", "mlp.w2.weight"] {
            names.push(format!("vision.blocks.{layer}.{suffix}"));
        }
    }
    names
}

/// The vision tower's one coordinator arena, from checkpoint headers only: the
/// recipe the serving tower allocates and the planner charges.
pub fn vision_layout_from_headers<'a>(tensors: impl IntoIterator<Item = &'a SafetensorsTensorMetadata>)
    -> Result<WeightArenaLayout> {
    let tensors: BTreeMap<_, _> = tensors.into_iter().map(|tensor| (tensor.name.as_str(), tensor)).collect();
    WeightArenaLayout::new("v41/vision", vision_names().into_iter().map(|name| {
        let tensor = tensors.get(name.as_str()).with_context(|| format!("missing vision tensor {name}"))?;
        ensure!(tensor.dtype == cuteafd_core::DType::Bf16, "vision tensor must retain BF16: {name}");
        Ok((name, usize::try_from(tensor.byte_length)?))
    }).collect::<Result<Vec<_>>>()?)
}

/// The vision tower's one arena for any opened V4.1 catalog: exact BF16 layout for official/EXL3
/// checkpoints, or native `#1405` packed `fq6` (`payload` + `suh`, zero persistent BF16 cache)
/// alongside exact BF16 tensors for FITQ 2.0 checkpoints.
pub fn vision_layout_from_catalog(catalog: &OfficialV41Catalog) -> Result<WeightArenaLayout> {
    let Some(fitq2) = catalog.fitq2() else {
        return vision_layout_from_headers(catalog.tensors().iter().map(|tensor| &tensor.metadata));
    };
    let mut regions = Vec::with_capacity(266 + fitq2.vision_fq6.len());
    let mut visited_fq6 = 0usize;
    for name in vision_names() {
        if let Some(stem) = name.strip_suffix(".weight") {
            if let Some(matrix) = fitq2.vision_fq6.get(stem) {
                regions.extend(matrix.arena_regions());
                visited_fq6 += 1;
                continue;
            }
        }
        let tensor = catalog
            .tensor(&name)
            .with_context(|| format!("missing FITQ 2.0 exact vision tensor {name}"))?;
        ensure!(
            tensor.metadata.dtype == cuteafd_core::DType::Bf16,
            "FITQ 2.0 exact vision tensor must retain BF16: {name}"
        );
        regions.push((name, usize::try_from(tensor.metadata.byte_length)?));
    }
    ensure!(
        visited_fq6 == fitq2.vision_fq6.len(),
        "V4.1 FITQ 2.0 vision catalog contains {} unmapped native fq6 matrices",
        fitq2.vision_fq6.len().saturating_sub(visited_fq6)
    );
    WeightArenaLayout::new("v41/vision", regions)
}

fn fp8_half_bytes(tensors: &BTreeMap<&str, &SafetensorsTensorMetadata>, name: &str,
    shape: [usize; 2]) -> Result<usize> {
    let tensor = tensors.get(name).with_context(|| format!("missing TP2 weight {name}"))?;
    ensure!(tensor.dtype == cuteafd_core::DType::F8E4M3 && tensor.shape == shape
        && tensor.byte_length == (shape[0] * shape[1]) as u64, "unexpected TP2 weight geometry: {name}");
    let scale = name.strip_suffix(".weight").context("TP2 matrix name lacks weight suffix")?;
    let scale_name = format!("{scale}.scale");
    let scale = tensors.get(scale_name.as_str()).with_context(|| format!("missing TP2 scales {scale_name}"))?;
    ensure!(scale.shape == [shape[0] / 32, shape[1] / 32]
        && scale.dtype == cuteafd_core::DType::F8E8M0
        && scale.byte_length == (shape[0] * shape[1] / 1024) as u64,
        "unexpected TP2 scale geometry: {scale_name}");
    Ok(usize::try_from(tensor.byte_length)? / 2)
}

/// One EXL3 module's payload and rotation vectors; its codebook marker stays on the host.
fn insert_module(requests: &mut BTreeMap<String, usize>, module: &CoreProjection, rank: usize, ranks: usize) -> Result<()> {
    for (name, bytes) in core_layout(module, rank, ranks)?.arena_tensors(&module.stem)? { insert(requests, name, bytes)?; }
    Ok(())
}

fn insert(requests: &mut BTreeMap<String, usize>, name: String, bytes: usize) -> Result<()> {
    ensure!(bytes > 0 && requests.insert(name.clone(), bytes).is_none(), "invalid or duplicate V4.1 weight {name}");
    Ok(())
}
const WO_A_SLICES: usize = crate::serving_capacity::v41_routes::SLICES;
/// Device addresses of the eight EXL3 `wo_a` slices, beside them: I64 tables of their payloads, `suh` and `svh`.
pub const WO_A_TABLE_BYTES: usize = 3 * WO_A_SLICES * 8;
pub fn wo_a_tables_name(stem: &str) -> String { format!("{stem}.tables") }
pub fn packed_scale_name(weight: &str) -> String { format!("{weight}.packed_scales") }
pub fn head_requests(rows: usize, mode: Fp8Head) -> Result<Vec<(String, usize)>> {
    let mut requests = Vec::new();
    if matches!(mode, Fp8Head::Off | Fp8Head::Draft) { requests.push(("head.bf16".into(), rows * 10240)); }
    if matches!(mode, Fp8Head::All | Fp8Head::Draft) {
        requests.extend([("head.fp8.payload".into(), rows * 5120), ("head.fp8.scales".into(), rows * 160)]);
    }
    if mode == Fp8Head::Packed {
        requests.push(("head.packed12".into(), cuteafd_core::packed_head::PackedHeadLayout::new(rows, 5120)?.total_bytes()));
    }
    Ok(requests)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tensor(name: &str, dtype: cuteafd_core::DType, shape: &[usize], bytes: u64) -> SafetensorsTensorMetadata {
        SafetensorsTensorMetadata { name: name.into(), dtype, shape: shape.to_vec(), byte_offset: 0, byte_length: bytes }
    }

    #[test]
    fn tp2_extents_come_from_validated_native_headers() -> Result<()> {
        let weight = tensor("layers.0.attn.wq_b.weight", cuteafd_core::DType::F8E4M3, &[32768, 1280], 32768 * 1280);
        let scale = tensor("layers.0.attn.wq_b.scale", cuteafd_core::DType::F8E8M0, &[1024, 40], 1024 * 40);
        let headers = BTreeMap::from([(weight.name.as_str(), &weight), (scale.name.as_str(), &scale)]);
        assert_eq!(fp8_half_bytes(&headers, &weight.name, [32768, 1280])?, 16384 * 1280);
        assert!(fp8_half_bytes(&headers, &weight.name, [1280, 32768]).is_err());
        let mut invalid = scale.clone();
        invalid.byte_length *= 4;
        let headers = BTreeMap::from([(weight.name.as_str(), &weight), (invalid.name.as_str(), &invalid)]);
        assert!(fp8_half_bytes(&headers, &weight.name, [32768, 1280]).is_err());
        Ok(())
    }

    #[test]
    fn target_rejects_invalid_placement_and_missing_vocabulary() {
        let empty = Vec::<SafetensorsTensorMetadata>::new();
        assert!(TargetLayout::from_headers(&empty, &Default::default(), None, false, Fp8Head::All, true, false).is_err());
        assert!(TargetLayout::from_headers(&empty, &Default::default(), Some([2; 40]), false, Fp8Head::All, false, false).is_err());
        assert!(TargetLayout::from_headers(&empty, &Default::default(), None, false, Fp8Head::All, false, false).is_err());
    }

    #[test]
    fn head_transient_matches_final_backing_chronology() -> Result<()> {
        for ranks in [1, 2] {
            assert_eq!(TargetLayout::vocabulary_transient_bytes(Fp8Head::Packed, ranks)?, 129280 / ranks * 10240);
            assert_eq!(TargetLayout::vocabulary_transient_bytes(Fp8Head::All, ranks)?, 16 * 10240);
            for head in [Fp8Head::Off, Fp8Head::Draft] {
                assert_eq!(TargetLayout::vocabulary_transient_bytes(head, ranks)?, 0);
            }
        }
        assert!(TargetLayout::vocabulary_transient_bytes(Fp8Head::All, 3).is_err());
        Ok(())
    }
}

#[cfg(any(test, feature = "test-support"))]
pub fn fitq2_vision_program_fixture() -> Vec<serde_json::Value> {
    use cuteafd_ffi::fitq2_vision::{program_name, Fitq2Fq6VisionSpec};
    let make_entry = |k: usize, n: usize, aligner: bool, has_bias: bool, cap: usize| {
        let min_rows = if aligner { 1024 } else { 9216 };
        let name = program_name(Fitq2Fq6VisionSpec {
            k,
            n,
            rot_in: 128,
            min_rows,
            precision: "a8",
            has_bias,
        });
        serde_json::json!({
            "name": name,
            "capacity_rows": cap,
            "geometry": {
                "abi_version": 1,
                "kind": "fq6",
                "rot_in": 128,
                "rot_out": 1,
                "input_features": k,
                "output_features": n,
                "max_rows": cap,
                "precision": "a8",
                "output_dtype": "bf16",
                "has_bias": has_bias,
            }
        })
    };
    super::resident::V41_VISION_FQ6_GEOMETRIES
        .iter()
        .map(|&(k, n, aligner, has_bias)| {
            make_entry(k, n, aligner, has_bias, if aligner { 1024 } else { 9216 })
        })
        .collect()
}

#[cfg(test)]
mod fitq2_tests {
    use super::*;
    use crate::placement::families::deepseek_v41::{self as v41, admission, owners, resident};
    use crate::serving_capacity::v41_routes::Step;
    use cuteafd_loader_io::formats::{
        dense_trellis::TrellisSide,
        exl3_storage::{Exl3Codebook, FITQ_Q3K5, FITQ_Q3K5P5, FITQ_Q4K6},
    };
    use cuteafd_loader_placement::formats::trellis_core::CoreWeightLayout;
    use std::path::Path;

    #[test]
    fn fitq2_dense_scratch_is_invariant_across_all_codebooks_and_vision_scratch_matches_sparkinfer()
    -> Result<()> {
        let shapes = [
            ("layers.0.attn.wq_a", [1280, 5120], TrellisSide::Output),
            ("layers.0.attn.wq_b", [32768, 1280], TrellisSide::Output),
            ("layers.0.attn.wkv", [512, 5120], TrellisSide::Output),
            ("layers.0.attn.wo_a.slice.0", [1024, 4096], TrellisSide::Output),
            ("layers.0.attn.wo_b", [5120, 8192], TrellisSide::Output),
            ("layers.0.ffn.shared_experts.w1", [2304, 5120], TrellisSide::Output),
            ("layers.0.ffn.shared_experts.w2", [5120, 1152], TrellisSide::Input),
            ("layers.2.attn.indexer.wq_b", [4096, 1280], TrellisSide::Output),
            ("layers.2.attn.indexer.wk", [128, 512], TrellisSide::Output),
            ("layers.1.engram.wkv", [25600, 6144], TrellisSide::Output),
        ];
        for (stem, shape, side) in shapes {
            for (rows, step) in [(64usize, Step::Decode), (128, Step::Decode), (512, Step::Prefill)] {
                let mut baseline = None;
                for bits in [4usize, FITQ_Q3K5, FITQ_Q3K5P5, FITQ_Q4K6, 8] {
                    let layout = CoreWeightLayout {
                        stem: stem.to_owned(),
                        side,
                        rank: 0,
                        ranks: if side == TrellisSide::Input { 2 } else { 1 },
                        shape,
                        bytes: 0,
                        bits,
                        codebook: Exl3Codebook::FitqF32,
                    };
                    let req = owners::FitqDecode::default().owner_requests(&[&layout], rows, step)?;
                    if let Some(prev) = &baseline {
                        assert_eq!(prev, &req, "{stem} {step:?} rows={rows} bits={bits}");
                    } else {
                        baseline = Some(req);
                    }
                }
            }
        }
        let vision_fq6_scratch = resident::vision_fq6_scratch_bytes(9216, true)?;
        assert_eq!(vision_fq6_scratch, 32_800_768);
        let reqs = resident::vision_scratch_requests_fitq2()?;
        assert_eq!(*reqs.last().unwrap(), vision_fq6_scratch);
        Ok(())
    }

    #[test]
    fn require_fitq2_vision_programs_validates_all_six_geometries_and_rejects_missing() -> Result<()> {
        let all_six = fitq2_vision_program_fixture();
        owners::require_fitq2_vision_programs(&serde_json::json!({ "programs": all_six }), 9216)?;

        // Missing one geometry fails closed naming that exact program.
        let mut five = all_six.clone();
        five.pop();
        let err = format!(
            "{:#}",
            owners::require_fitq2_vision_programs(&serde_json::json!({ "programs": five }), 9216)
                .unwrap_err()
        );
        assert!(err.contains("fitq2_fq6_vision_k5120_n5120_r128_a8_bias"), "{err}");

        // Capacity shortfall on a ViT block fails closed.
        let mut short = all_six.clone();
        short[0]["capacity_rows"] = serde_json::json!(4096);
        short[0]["geometry"]["max_rows"] = serde_json::json!(4096);
        let err = format!(
            "{:#}",
            owners::require_fitq2_vision_programs(&serde_json::json!({ "programs": short }), 9216)
                .unwrap_err()
        );
        assert!(err.contains("fitq2_fq6_vision_k1024_n3072_r128_a8_bias"), "{err}");

        // Missing abi_version fails closed (mirrors runtime validate_spec).
        let mut no_abi = all_six.clone();
        no_abi[0]["geometry"].as_object_mut().unwrap().remove("abi_version");
        assert!(
            owners::require_fitq2_vision_programs(&serde_json::json!({ "programs": no_abi }), 9216)
                .is_err()
        );

        // Mismatched geometry.max_rows vs capacity_rows fails closed.
        let mut bad_max_rows = all_six.clone();
        bad_max_rows[0]["geometry"]["max_rows"] = serde_json::json!(16384);
        assert!(
            owners::require_fitq2_vision_programs(
                &serde_json::json!({ "programs": bad_max_rows }),
                9216
            )
            .is_err()
        );

        // Canonical name with wrong geometry (flipped has_bias) fails closed.
        let mut bad_geom = all_six.clone();
        bad_geom[0]["geometry"]["has_bias"] = serde_json::json!(false);
        assert!(
            owners::require_fitq2_vision_programs(
                &serde_json::json!({ "programs": bad_geom }),
                9216
            )
            .is_err()
        );

        // Ambiguous duplicate non-canonical entries for the same geometry fail closed.
        let mut ambiguous = all_six;
        let mut dup = ambiguous[0].clone();
        ambiguous[0]["name"] = serde_json::json!("custom_vision_alias_a");
        dup["name"] = serde_json::json!("custom_vision_alias_b");
        ambiguous.push(dup);
        let err = format!(
            "{:#}",
            owners::require_fitq2_vision_programs(
                &serde_json::json!({ "programs": ambiguous }),
                9216
            )
            .unwrap_err()
        );
        assert!(err.contains("ambiguous"), "{err}");
        Ok(())
    }

    #[test]
    #[ignore = "requires both real DeepSeek V4.1 FITQ 2.0 snapshots mounted on /mnt/sparknest or via env vars"]
    fn real_v41_fitq2_snapshots_admission_and_layouts_exact_both_checkpoints() -> Result<()> {
        let cases = [
            (
                "2.60bpw",
                "CUTEAFD_V41_FITQ2_260_SNAPSHOT",
                "/mnt/sparknest/hf-home/hub/models--Morrowmake--DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw/snapshots/7909f6e2e8aa5b920d9f03551bc8bcfdba15b4d1",
            ),
            (
                "3.25bpw",
                "CUTEAFD_V41_FITQ2_325_SNAPSHOT",
                "/mnt/sparknest/hf-home/hub/models--AdrienBrault--DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw/snapshots/4deced772d8aba18858917de3540c6965f528b1a",
            ),
        ];
        for (label, env_key, default_path) in cases {
            let (root, explicit) = match std::env::var_os(env_key) {
                Some(v) => (std::path::PathBuf::from(v), true),
                None => (std::path::PathBuf::from(default_path), false),
            };
            if !root.is_dir() {
                if explicit {
                    anyhow::bail!("{label}: {env_key} points to missing directory {}", root.display());
                }
                eprintln!("SKIP [{label}]: snapshot {} not mounted on this host", root.display());
                continue;
            }
            let catalog = cuteafd_loader_placement::read_official_v41_catalog(&root)?;
            for (ranks, placement) in [
                (1usize, None),
                (2, Some(std::array::from_fn(|layer| usize::from(layer >= 20)))),
            ] {
                for gpu_embed in [false, true] {
                    for head in [Fp8Head::Packed, Fp8Head::Off, Fp8Head::All] {
                        let layout = TargetLayout::new(&catalog, placement, gpu_embed, head, false, false)?;
                        assert_eq!(layout.ranks.len(), ranks, "{label}");
                        for arena in &layout.ranks {
                            assert!(
                                arena.views().keys().all(|k| !k.ends_with(".tables")),
                                "{label}: FITQ 2.0 TargetLayout must not allocate MUL1 wo_a tables"
                            );
                        }
                        assert!(layout.ranks[0].view("layers.2.attn.indexer.wk.trellis").is_some(), "{label}");
                        assert!(layout.ranks[ranks - 1].view("layers.20.attn.indexer.wk.weight").is_some(), "{label}");
                        assert!(layout.ranks[0].view("layers.1.engram.wkv.trellis").is_some(), "{label}");
                    }
                }
            }
            let vision_arena = vision_layout_from_catalog(&catalog)?;
            assert_eq!(vision_arena.views().len(), 130 * 2 + 136, "{label}");
            let spark_vision = admission::v41_spark_vision_bytes_from_catalog(&catalog)?;
            let vision_scratch = resident::vision_scratch_bytes_for_catalog(&catalog)?;
            assert_eq!(
                spark_vision,
                vision_arena.bytes() as u64
                    + vision_scratch
                    + cuteafd_loader_plan::plan::encoder::V41_SPARK_CUDA_OVERHEAD_BYTES,
                "{label}"
            );
            let config_json: serde_json::Value = serde_json::from_slice(&std::fs::read(
                root.join("config.json"),
            )?)?;
            for ranks in [1usize, 2] {
                let inv = resident::catalog_weights(&catalog, &config_json, ranks, false)?;
                assert_eq!(inv.len(), ranks, "{label}");
                let other_bytes: u64 = inv
                    .iter()
                    .flatten()
                    .filter(|item| item.group == "other" || item.format == "other")
                    .map(|item| item.bytes)
                    .sum();
                assert_eq!(other_bytes, 0, "{label}: other_bytes must be 0");
                let total_bytes: u64 = inv.iter().flatten().map(|item| item.bytes).sum();
                assert!(total_bytes > 0, "{label}: total_bytes must be > 0");
                let dspark_err = format!(
                    "{:#}",
                    resident::catalog_weights(&catalog, &config_json, ranks, true).unwrap_err()
                );
                assert!(dspark_err.contains("SPECULATOR=off"), "{label}: {dspark_err}");
            }
            let inv_err = format!(
                "{:#}",
                v41::expert_inventory(
                    &catalog,
                    Path::new("/nonexistent/PROGRAMS.json"),
                    128,
                    1,
                    188,
                    1,
                    128,
                    64,
                    1,
                    cuteafd_loader_placement::plan::fitq_prefill::Request::Auto, Default::default())
                .unwrap_err()
            );
            assert!(inv_err.contains("missing RTX program key") && inv_err.contains("/rtx-tp1/m1/v41_exl3.json"),
                "{label}: {inv_err}");
            eprintln!(
                "ADMISSION PASS [{label}]: vision_arena={} B vision_scratch={} B spark_vision={} B",
                vision_arena.bytes(),
                vision_scratch,
                spark_vision,
            );
        }
        Ok(())
    }
}
