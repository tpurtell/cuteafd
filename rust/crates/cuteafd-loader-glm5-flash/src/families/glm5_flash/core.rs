//! Header-native target core. Routed experts and the unused native MTP layer
//! are deliberately outside this inventory; DFlash2 owns its external drafter.
use super::{GlmNextAttention, GlmNextConfig};
use cuteafd_loader_placement::{formats::trellis_core::read_projections, formats::trellis_core::CoreContract, formats::trellis_core::CoreWeightLayout};
use cuteafd_loader_placement::plan::Checkpoint;
pub use cuteafd_loader_placement::{formats::trellis_core::CoreProjection, formats::trellis_core::CoreSplit};
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;

const PREFIX: &str = "model.language_model.layers.";

pub const NATIVE_CORE_WIDTHS: &[usize] = &[4, 6, 8];

/// MCQ stores the MTP expert projections as per-expert BF16 weights in original
/// (also the backing for derived FP8), and EXL3 in both compact indices. Older
/// publications share EXL3 across all views. Check the selected index without
/// making the external-drafter coordinator open an unused MTP shard.
pub fn check_mc_mtp_experts(cfg: &GlmNextConfig, checkpoint: &Checkpoint) -> Result<()> {
    if !checkpoint.view.as_ref().is_some_and(|view| view.is_mc()) { return Ok(()); }
    let prefix = format!("{PREFIX}{}.mlp.experts.", cfg.layers);
    let mut native = None;
    for name in checkpoint.weight_map.range(prefix.clone()..).map(|(name, _)| name)
        .take_while(|name| name.starts_with(&prefix)) {
        let weight = name.ends_with(".weight");
        if !weight && !name.ends_with(".trellis") { continue; }
        ensure!(native.get_or_insert(weight) == &weight,
            "GLM Flash MTP mixes BF16 and EXL3 experts at {name}");
        if weight {
            ensure!(!checkpoint.core_view().compact(), "GLM Flash compact MTP needs EXL3 at {name}");
            if let Some(header) = checkpoint.header(name) {
                let shape = if name.ends_with(".down_proj.weight") { [cfg.hidden, cfg.moe_intermediate] }
                    else { [cfg.moe_intermediate, cfg.hidden] };
                ensure!(header.dtype == cuteafd_core::DType::Bf16 && header.shape == shape,
                    "GLM Flash original MTP needs BF16 {shape:?} at {name}");
            }
        }
    }
    Ok(())
}

fn attention_leaves(kind: GlmNextAttention) -> [&'static str; 4] {
    match kind {
        GlmNextAttention::Kda => ["q_proj", "k_proj", "v_proj", "o_proj"],
        GlmNextAttention::Mla => ["q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "o_proj"],
    }
}

pub fn split(cfg: &GlmNextConfig, stem: &str) -> Option<CoreSplit> {
    if stem == "lm_head" { return Some(CoreSplit::Whole); }
    let (layer, leaf) = stem.strip_prefix(PREFIX)?.split_once('.')?;
    let layer = layer.parse::<usize>().ok()?;
    if layer >= cfg.layers { return None; }
    if let Some(leaf) = leaf.strip_prefix("self_attn.") {
        if !attention_leaves(cfg.attention[layer]).contains(&leaf) { return None; }
        return Some(match leaf {
            "q_a_proj" | "kv_a_proj_with_mqa" => CoreSplit::Whole,
            "o_proj" => CoreSplit::Input,
            _ => CoreSplit::Output,
        });
    }
    let mlp = if cfg.dense[layer] { "mlp." } else { "mlp.shared_experts." };
    match leaf.strip_prefix(mlp)? {
        "gate_proj" | "up_proj" => Some(CoreSplit::Output),
        "down_proj" => Some(CoreSplit::Input),
        _ => None,
    }
}

pub fn expected(cfg: &GlmNextConfig) -> BTreeMap<String, Vec<usize>> {
    let mut shapes = BTreeMap::from([("lm_head.weight".into(), vec![cfg.vocab_size, cfg.hidden])]);
    for layer in 0..cfg.layers {
        let root = format!("{PREFIX}{layer}");
        let attention = match cfg.attention[layer] {
            GlmNextAttention::Kda => {
                let d = cfg.kda_heads * cfg.kda_head_dim;
                [("q_proj", d, cfg.hidden), ("k_proj", d, cfg.hidden),
                    ("v_proj", d, cfg.hidden), ("o_proj", cfg.hidden, d)]
            }
            GlmNextAttention::Mla => [
                ("q_a_proj", cfg.q_lora_rank, cfg.hidden),
                ("kv_a_proj_with_mqa", cfg.kv_lora_rank, cfg.hidden),
                ("q_b_proj", cfg.heads * cfg.qk_nope_dim, cfg.q_lora_rank),
                ("o_proj", cfg.hidden, cfg.heads * cfg.v_head_dim),
            ],
        };
        for (leaf, n, k) in attention {
            shapes.insert(format!("{root}.self_attn.{leaf}.weight"), vec![n, k]);
        }
        let (mlp, inter) = if cfg.dense[layer] { ("mlp", cfg.dense_intermediate) }
            else { ("mlp.shared_experts", cfg.moe_intermediate) };
        for (leaf, n, k) in [("gate_proj", inter, cfg.hidden), ("up_proj", inter, cfg.hidden),
            ("down_proj", cfg.hidden, inter)] {
            shapes.insert(format!("{root}.{mlp}.{leaf}.weight"), vec![n, k]);
        }
    }
    shapes
}

#[derive(Debug, Default, Clone)]
pub struct CoreInventory {
    pub projections: BTreeMap<String, CoreProjection>,
    pub native: BTreeMap<String, NativeProjection>,
}

pub use cuteafd_loader_placement::{formats::native_attention::NativeLayout, formats::native_attention::NativeProjection};

impl CoreInventory {
    /// Whether a projection of this core is stored in FITQ, which is what int8 prefill runs on. The LM head never does.
    pub fn runs_fitq(&self) -> bool {
        self.projections.iter().any(|(stem, projection)| stem != "lm_head"
            && projection.codebook.is_fitq())
    }

    /// The body is all MUL1 over 128-wide rotations: `EXL3_PREFILL`'s core part chooses its prefill activations.
    pub fn runs_mul1(&self) -> bool {
        let mut body = self.projections.iter().filter(|(stem, _)| *stem != "lm_head").peekable();
        body.peek().is_some() && body.all(|(_, projection)| projection.codebook
            == cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mul1 && projection.rotation == 128)
    }

    pub fn from_checkpoint(cfg: &GlmNextConfig, checkpoint: &Checkpoint) -> Result<Self> {
        checkpoint.validate_fp8_roles("GLM Flash", |name| {
            let stem = name.strip_suffix(".weight").unwrap_or(name);
            let role = if stem == "lm_head" { "vocabulary head" }
                else if stem.contains(".self_attn.") { "attention projection" }
                else if stem.contains(".mlp.") { "dense/shared FFN" } else { "non-core" };
            cuteafd_loader_placement::formats::native_attention::Fp8Role::exact(role, split(cfg, stem).is_some() && name.ends_with(".weight"))
        })?;
        let selected = |name: &str| name.starts_with("lm_head.") || name.strip_prefix(PREFIX)
            .and_then(|rest| rest.split_once('.'))
            .is_some_and(|(layer, leaf)| layer.parse::<usize>().is_ok_and(|layer| layer < cfg.layers)
                && !leaf.contains(".experts."));
        let expected = expected(cfg);
        let projections = read_projections(checkpoint, &expected, selected,
            |stem| split(cfg, stem).map(|split| CoreContract { wide_inputs: true, family: "GLM Flash", widths: NATIVE_CORE_WIDTHS, split, view_varying: true, padded_outputs: false }))?;
        let mut inventory = Self { projections, native: BTreeMap::new() };
        // Stage complete native MLA/FFN groups whenever a member is BF16.
        // KDA's packed BF16 path already preserves its source precision.
        for (name, shape) in &expected {
            let stem = name.strip_suffix(".weight").unwrap();
            if !checkpoint.contains_tensor(name) { continue; }
            let group = stem.rsplit_once('.').map_or(stem, |(parent, _)| parent);
            let mixed = inventory.projections.keys().any(|name|
                name.rsplit_once('.').is_some_and(|(parent, _)| parent == group));
            let selected = checkpoint.projection(stem)?;
            let cuteafd_loader_placement::plan::checkpoint::ProjectionStorage::Native { dtype, shape: actual } = selected.storage else { continue; };
            let mla = stem.strip_prefix(PREFIX).and_then(|rest| rest.split_once('.'))
                .is_some_and(|(layer, leaf)| leaf.starts_with("self_attn.")
                    && layer.parse::<usize>().is_ok_and(|l| cfg.attention[l] == GlmNextAttention::Mla));
            let preserve = (mla || stem.contains(".mlp."))
                && expected.keys().any(|name| name.starts_with(&format!("{group}."))
                    && checkpoint.header(name).is_some_and(|t| t.dtype == cuteafd_core::DType::Bf16));
            let convert = checkpoint.converts_to_fp8(name);
            let converted_group = expected.keys().any(|name| name.starts_with(&format!("{group}."))
                && checkpoint.converts_to_fp8(name));
            if !mixed && !preserve && !convert && !converted_group { continue; }
            ensure!(&actual == shape, "{stem}: native core shape {actual:?}, expected {shape:?}");
            ensure!(matches!(dtype, cuteafd_core::DType::Bf16 | cuteafd_core::DType::F8E4M3),
                "{stem}: native core requires BF16 or E4M3, found {dtype:?}");
            let fp8 = dtype == cuteafd_core::DType::F8E4M3
                || convert;
            if dtype == cuteafd_core::DType::F8E4M3 {
                cuteafd_loader_placement::formats::native_attention::fp8_scale(&checkpoint.projection(stem)?, stem)?;
            }
            inventory.native.insert(stem.into(), NativeProjection { shape: [shape[0], shape[1]], fp8,
                split: split(cfg, stem).context("Flash native core split")? });
        }
        for layer in 0..cfg.layers {
            let root = format!("{PREFIX}{layer}");
            let attention = attention_leaves(cfg.attention[layer]);
            let mlp = if cfg.dense[layer] { "mlp" } else { "mlp.shared_experts" };
            for (module, leaves) in [("self_attn", &attention[..]),
                (mlp, &["gate_proj", "up_proj", "down_proj"][..])] {
                let present = leaves.iter().filter(|leaf|
                    inventory.projections.contains_key(&format!("{root}.{module}.{leaf}"))).count();
                let complete = leaves.iter().all(|leaf| {
                    let stem = format!("{root}.{module}.{leaf}");
                    inventory.projections.contains_key(&stem) || inventory.native.contains_key(&stem)
                });
                ensure!(present == 0 || present == leaves.len() || complete,
                    "{root}.{module}: incomplete native GLM Flash operator group");
            }
        }
        Ok(inventory)
    }

    /// Remove fused attention scratch only when every operand runs through the separately
    /// admitted stage path, whether its projection is trellis, BF16 or FP8.
    pub fn scratch_mask(&self, cfg: &GlmNextConfig, layers: usize) -> crate::serving_capacity::GlmfCoreScratch {
        let has = |layer, leaf: &str| self.projections.contains_key(&format!("{PREFIX}{layer}.{leaf}"));
        let staged = |layer, leaf: &str| has(layer, leaf)
            || self.native.contains_key(&format!("{PREFIX}{layer}.{leaf}"));
        crate::serving_capacity::GlmfCoreScratch {
            kda: (0..layers).filter(|&l| cfg.attention[l] == GlmNextAttention::Kda).all(|l| attention_leaves(cfg.attention[l]).iter().all(|leaf| staged(l, &format!("self_attn.{leaf}")))),
            mla: (0..layers).filter(|&l| cfg.attention[l] == GlmNextAttention::Mla).all(|l| attention_leaves(cfg.attention[l]).iter().all(|leaf| staged(l, &format!("self_attn.{leaf}")))),
            ffn: (0..layers).all(|l| staged(l, if cfg.dense[l] { "mlp.down_proj" } else { "mlp.shared_experts.down_proj" })),
        }
    }

    pub fn staged(&self, stem: &str) -> bool {
        self.projections.contains_key(stem) || self.native.contains_key(stem)
    }

    /// The all-stage loader owns both operators; a staged FFN alone must not
    /// divert a fused KDA attention group into that loader.
    pub fn staged_layer(&self, cfg: &GlmNextConfig, layer: usize) -> bool {
        let root = format!("{PREFIX}{layer}");
        let mlp = if cfg.dense[layer] { "mlp" } else { "mlp.shared_experts" };
        attention_leaves(cfg.attention[layer]).iter().all(|leaf| self.staged(&format!("{root}.self_attn.{leaf}")))
            && ["gate_proj", "up_proj", "down_proj"].iter().all(|leaf| self.staged(&format!("{root}.{mlp}.{leaf}")))
    }

    pub fn get_weight(&self, name: &str) -> Option<&CoreProjection> {
        self.projections.get(name.strip_suffix(".weight").unwrap_or(name))
    }

    pub fn layer_native(&self, cfg: &GlmNextConfig, layer: usize, ranks: usize, owner: Option<u8>)
        -> Result<Vec<BTreeMap<String, NativeLayout>>> {
        ensure!(layer < cfg.layers && matches!(ranks, 1 | 2)
            && owner.is_none_or(|gpu| ranks == 2 && usize::from(gpu) < ranks
                && cfg.attention[layer] == GlmNextAttention::Mla), "Flash native ownership");
        let root = format!("{PREFIX}{layer}.");
        let mut layouts = vec![BTreeMap::new(); ranks];
        for (stem, projection) in self.native.range(root.clone()..) {
            let Some(leaf) = stem.strip_prefix(&root) else { break; };
            let world = if owner.is_some() && leaf.starts_with("self_attn.") || projection.split == CoreSplit::Whole { 1 } else { ranks };
            let [mut n, mut k] = projection.shape;
            match projection.split {
                CoreSplit::Input => { ensure!(k % world == 0, "{stem}: input split"); k /= world; }
                CoreSplit::Output => { ensure!(n % world == 0, "{stem}: output split"); n /= world; }
                CoreSplit::Whole => {}
            }
            ensure!(!projection.fp8 || n % 128 == 0 && k % 128 == 0, "{stem}: partial FP8 scale block");
            for (rank, layouts) in layouts.iter_mut().enumerate() {
                if leaf.starts_with("self_attn.") && owner.is_some_and(|gpu| usize::from(gpu) != rank) { continue; }
                layouts.insert(leaf.into(), NativeLayout { stem: stem.clone(), shape: [n, k], fp8: projection.fp8,
                    rank: if world == 1 { 0 } else { rank }, ranks: world, split: projection.split });
            }
        }
        Ok(layouts)
    }

    /// Whole MLA follows its selected owner. KDA and FFNs retain their TP split.
    pub fn layer_weights(&self, cfg: &GlmNextConfig, layer: usize, ranks: usize, owner: Option<u8>)
        -> Result<Vec<BTreeMap<String, CoreWeightLayout>>> {
        use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
        use crate::families::glm5_flash::core_admission::CoreCharges;
        ensure!(layer < cfg.layers && matches!(ranks, 1 | 2)
            && owner.is_none_or(|gpu| ranks == 2 && usize::from(gpu) < ranks
                && cfg.attention[layer] == GlmNextAttention::Mla), "GLM Flash core ownership");
        let root = format!("{PREFIX}{layer}.");
        let mut layouts = (0..ranks).map(|_| BTreeMap::new()).collect::<Vec<_>>();
        for (stem, projection) in self.projections.range(root.clone()..) {
            let Some(leaf) = stem.strip_prefix(&root) else { break; };
            let attention = leaf.starts_with("self_attn.");
            let world = if projection.split == CoreSplit::Whole || attention && owner.is_some() { 1 } else { ranks };
            let side = if projection.split == CoreSplit::Input && world > 1 { TrellisSide::Input }
                else { TrellisSide::Output };
            for (rank, layouts) in layouts.iter_mut().enumerate() {
                if attention && owner.is_some_and(|gpu| usize::from(gpu) != rank) { continue; }
                layouts.insert(leaf.to_owned(), CoreWeightLayout::new(projection, side,
                    if world == 1 { 0 } else { rank }, world)?);
            }
        }
        Ok(layouts)
    }
}

#[cfg(test)]
mod tests {
    const EXACT: cuteafd_loader_placement::plan::fitq_prefill::CorePrefill = cuteafd_loader_placement::plan::fitq_prefill::CorePrefill::EXACT;
    /// INT8 on the FITQ core only, as `EXL3_PREFILL=int8` asks.
    const FITQ_INT8: cuteafd_loader_placement::plan::fitq_prefill::CorePrefill = cuteafd_loader_placement::plan::fitq_prefill::CorePrefill {
        fitq: cuteafd_loader_placement::plan::fitq_prefill::Policy::Int8, mul1: cuteafd_loader_placement::plan::fitq_prefill::Policy::Exact };
    use super::*;
    use cuteafd_loader_io::SafetensorsTensorMetadata;
    use cuteafd_loader_placement::plan::checkpoint::CheckpointTensor;
    use cuteafd_core::DType;

    #[test]
    fn original_mixed_attention_requires_bf16_stage_receipts() -> Result<()> {
        use super::super::core_admission::CoreCharges;
        let (cfg, mut checkpoint) = fixture();
        for leaf in ["q_b_proj", "o_proj"] {
            let stem = format!("{PREFIX}3.self_attn.{leaf}");
            checkpoint.tensors.retain(|t| !t.meta.name.starts_with(&format!("{stem}.")));
            let name = format!("{stem}.weight");
            let shape = expected(&cfg).remove(&name).unwrap();
            checkpoint.tensors.push(CheckpointTensor { shard: "native.safetensors".into(),
                meta: SafetensorsTensorMetadata { name, dtype: DType::Bf16, byte_offset: 0,
                    byte_length: shape.iter().product::<usize>() as u64 * 2, shape } });
        }
        checkpoint.tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
        checkpoint.weight_map = checkpoint.tensors.iter().map(|t| (t.meta.name.clone(), t.shard.clone())).collect();
        let core = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
        assert_eq!(core.projections.len(), 314);
        assert_eq!(core.native.len(), 2);
        assert!(core.native.values().all(|p| !p.fp8));
        assert!(core.scratch_mask(&cfg, cfg.layers).mla);
        let mut manifest = executable_package(&cfg, &core)?;
        assert!(CoreCharges::from_package(&cfg, &core, cfg.layers, 2,
            Some(&vec![0; cfg.layers]), 4096, 3, 64, None, false, EXACT, &[188, 188], &manifest).is_err(),
            "BF16 requires row-invariant exports before weight allocation");
        for layout in core.layer_native(&cfg, 3, 2, Some(0))?[0].values() {
            let [n, k] = layout.shape;
            manifest["programs"].as_array_mut().unwrap().push(serde_json::json!({
                "name": format!("draft_bf16_k{k}_n{n}"), "capacity_rows": 4096,
                "pointers": [{"name":"x"},{"name":"w"},{"name":"out"}],
                "scalars": [{"type":"int32"}], "scratch_bytes_at_capacity": {},
                "geometry": {"width":k,"outputs":n,"output_dtype":"torch.bfloat16",
                    "reduction":"ordered_k16","tiles_by_rows":[[16,1,4,16,64,6]]} }));
        }
        let charges = CoreCharges::from_package(&cfg, &core, cfg.layers, 2,
            Some(&vec![0; cfg.layers]), 4096, 3, 64, None, false, EXACT, &[188, 188], &manifest)?;
        assert_eq!(charges.programs.iter().filter(|n| n.starts_with("draft_bf16_")).count(), 2);
        for rank in &charges.ranks {
            for stage in rank.stages.as_ref().unwrap() { assert_eq!(stage.extents["scratch"], 4096); }
        }
        Ok(())
    }

    #[test]
    fn native_attention_tp_layouts_do_not_inherit_trellis_rotations() -> Result<()> {
        let (cfg, _) = fixture();
        let mut inventory = CoreInventory::default();
        for fp8 in [false,true] {
            for (leaf,shape,split) in [("q_b_proj",[16384,1536],CoreSplit::Output),
                ("o_proj",[4096,16384],CoreSplit::Input)] {
                inventory.native.insert(format!("{PREFIX}3.self_attn.{leaf}"),NativeProjection {shape,fp8,split});
            }
            let layouts = inventory.layer_native(&cfg,3,2,None)?;
            for rank in 0..2 {
                assert_eq!(layouts[rank]["self_attn.q_b_proj"].shape,[8192,1536]);
                assert_eq!(layouts[rank]["self_attn.o_proj"].shape,[4096,8192]);
                assert_eq!(layouts[rank]["self_attn.o_proj"].rank,rank);
                let layout = &layouts[rank]["self_attn.o_proj"];
                assert_eq!(layout.bytes()?,if fp8 { 4096*8192 + 32*64*4 } else { 4096*8192*2 });
            }
            let owned = inventory.layer_native(&cfg,3,2,Some(1))?;
            assert!(owned[0].is_empty());
            assert_eq!(owned[1]["self_attn.o_proj"].shape,[4096,16384]);
            assert_eq!(owned[1]["self_attn.o_proj"].rank,0);
        }
        Ok(())
    }

    #[test]
    fn owned_mla_fp8_keeps_dense_and_shared_ffns_tensor_parallel() -> Result<()> {
        use super::super::core_admission::{CoreCharges, fp8_projection_name, fp8_projection_prefix, route_stage_names};
        use std::collections::BTreeSet;
        let (cfg, _) = fixture();
        let mut core = CoreInventory::default();
        for (name, shape) in expected(&cfg) {
            let stem = name.strip_suffix(".weight").unwrap();
            if !stem.starts_with(&format!("{PREFIX}0.")) && !stem.starts_with(&format!("{PREFIX}3.")) { continue; }
            core.native.insert(stem.into(), NativeProjection { shape: [shape[0], shape[1]], fp8: true,
                split: split(&cfg, stem).unwrap() });
        }
        for owner in [0, 1] {
            let mut names = BTreeSet::new();
            for decode in [true, false] { names.extend(route_stage_names(&cfg, 2, true, decode, 64)); }
            for layer in [0, 3] {
                let mla_owner = (layer == 3).then_some(owner);
                for (rank, layouts) in core.layer_native(&cfg, layer, 2, mla_owner)?.iter().enumerate() {
                    let mlp = if layer == 0 { "mlp" } else { "mlp.shared_experts" };
                    let inter = if layer == 0 { cfg.dense_intermediate } else { cfg.moe_intermediate };
                    assert_eq!(layouts[&format!("{mlp}.gate_proj")].shape, [inter / 2, cfg.hidden]);
                    assert_eq!(layouts[&format!("{mlp}.down_proj")].shape, [cfg.hidden, inter / 2]);
                    for (leaf, layout) in layouts {
                        let whole = layer == 3 && leaf.starts_with("self_attn.");
                        let prefix = if whole { "glmf_stage" } else { "glmf2_stage" };
                        assert_eq!(layout.ranks, if whole { 1 } else { 2 });
                        assert_eq!(fp8_projection_prefix(layout), prefix);
                        for cap in [64, 4096] { names.insert(fp8_projection_name(prefix, layout.shape, cap)); }
                    }
                    assert_eq!(layouts.contains_key("self_attn.q_b_proj"), layer == 3 && rank == usize::from(owner));
                }
            }
            // Only the correct whole-attention / half-FFN exports exist. Wrong
            // attention-based FFN routing must fail this admission lookup.
            let manifest = serde_json::json!({"programs": names.iter().map(|name| serde_json::json!({
                "name": name, "scratch_bytes_at_capacity": {"scratch":
                    if name.starts_with("glmf2_stage_fp8_linear_") { 8192 } else { 4096 }}
            })).collect::<Vec<_>>()});
            let charges = CoreCharges::from_package(&cfg, &core, 4, 2, Some(&vec![owner; 4]),
                4096, 3, 64, None, false, EXACT, &[188, 188], &manifest)?;
            assert_eq!(charges.programs.into_iter().collect::<BTreeSet<_>>(), names);
            for rank in charges.ranks {
                for stage in rank.stages.unwrap() { assert_eq!(stage.extents["scratch"], 8192); }
            }
        }
        Ok(())
    }

    fn fixture() -> (GlmNextConfig, Checkpoint) {
        let mut config = crate::plan::testing::glm5_flash_config(45);
        config["text_config"]["vocab_size"] = serde_json::json!(154880);
        config["text_config"]["layer_types"] = serde_json::json!((0..45).map(|l|
            if l % 4 == 3 { "deepseek_sparse_attention" } else { "linear_attention" }).collect::<Vec<_>>());
        config["text_config"]["mlp_layer_types"] = serde_json::json!((0..45).map(|l|
            if l < 3 { "dense" } else { "sparse" }).collect::<Vec<_>>());
        config["quantization_config"] = serde_json::json!({"quant_method":"exl3", "format":"exl3",
            "checkpoint_format":"exl3", "bits":4.0, "core_bits":6.0, "mtp_bits":4.0, "head_bits":6.0,
            "per_module_metadata":"quantize_config.json:tensor_storage"});
        let cfg = GlmNextConfig::from_hf(&config).unwrap();
        let mut tensors = Vec::new();
        // The quant finalizer writes packed_specs: [K/16,N/16,16*bits] I16,
        // F16 input/output rotations and an I32 MCG marker. No side file needed.
        for (name, shape) in expected(&cfg) {
            let stem = name.strip_suffix(".weight").unwrap();
            let (n, k) = (shape[0], shape[1]);
            for (suffix, dtype, shape, width) in [("trellis", DType::I16, vec![k/16,n/16,96], 2),
                ("suh", DType::F16, vec![k], 2), ("svh", DType::F16, vec![n], 2),
                ("mcg", DType::I32, vec![1], 4)] {
                tensors.push(CheckpointTensor { shard: "fixture.safetensors".into(), meta: SafetensorsTensorMetadata {
                    name: format!("{stem}.{suffix}"), dtype, byte_offset: 0,
                    byte_length: width * shape.iter().product::<usize>() as u64, shape } });
            }
        }
        let checkpoint = Checkpoint { view: None, snapshot: Default::default(), config, quantize_config: None,
            weight_map: tensors.iter().map(|t| (t.meta.name.clone(), t.shard.clone())).collect(), tensors,
            missing_shards: Vec::new(), shard_bytes: 0 };
        (cfg, checkpoint)
    }

    fn complete_fixture() -> (GlmNextConfig, Checkpoint) {
        let (cfg, mut checkpoint) = fixture();
        let mut add = |name: String, dtype: DType, shape: Vec<usize>| {
            let width = match dtype { DType::Bf16 | DType::F16 | DType::I16 => 2, _ => 4 };
            checkpoint.tensors.push(CheckpointTensor { shard: "fixture.safetensors".into(),
                meta: SafetensorsTensorMetadata { name, dtype, byte_offset: 0,
                    byte_length: width * shape.iter().product::<usize>() as u64, shape } });
        };
        add("model.language_model.embed_tokens.weight".into(), DType::Bf16, vec![154880, 4096]);
        add("model.language_model.norm.weight".into(), DType::Bf16, vec![4096]);
        for layer in 0..46 {
            let p = format!("{PREFIX}{layer}");
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                add(format!("{p}.{norm}.weight"), DType::Bf16, vec![4096]);
            }
            if layer < 45 { for site in ["attn", "ffn"] {
                add(format!("{p}.hc_{site}_fn"), DType::Bf16, vec![24, 16384]);
                add(format!("{p}.hc_{site}_base"), DType::F32, vec![24]);
                add(format!("{p}.hc_{site}_scale"), DType::F32, vec![3]);
            } }
            if layer >= 3 {
                add(format!("{p}.mlp.gate.weight"), DType::Bf16, vec![288, 4096]);
                add(format!("{p}.mlp.gate.e_score_correction_bias"), DType::F32, vec![288]);
                for expert in 0..288 { for (leaf, n, k) in [("gate_proj", 2048, 4096),
                    ("up_proj", 2048, 4096), ("down_proj", 4096, 2048)] {
                    let stem = format!("{p}.mlp.experts.{expert}.{leaf}");
                    for (suffix, dtype, shape) in [("trellis", DType::I16, vec![k/16,n/16,64]),
                        ("suh", DType::F16, vec![k]), ("svh", DType::F16, vec![n]),
                        ("mcg", DType::I32, vec![1])] {
                        add(format!("{stem}.{suffix}"), dtype, shape);
                    }
                } }
            }
            if layer < 45 && cfg.attention[layer] == GlmNextAttention::Kda {
                for (leaf, shape) in [("b_proj.weight", vec![64,4096]),
                    ("f_a_proj.weight", vec![128,4096]), ("g_a_proj.weight", vec![128,4096]),
                    ("f_b_proj.weight", vec![8192,128]), ("g_b_proj.weight", vec![8192,128]),
                    ("o_norm.weight", vec![128])] {
                    add(format!("{p}.self_attn.{leaf}"), DType::Bf16, shape);
                }
                for kind in ["q", "k", "v"] {
                    add(format!("{p}.self_attn.{kind}_conv1d.weight"), DType::Bf16, vec![8192,1,4]);
                }
                add(format!("{p}.self_attn.A_log"), DType::F32, vec![64]);
                add(format!("{p}.self_attn.dt_bias"), DType::F32, vec![8192]);
            } else {
                for (leaf, shape) in [("q_a_layernorm.weight", vec![1536]),
                    ("kv_a_layernorm.weight", vec![512]), ("kv_b_proj.weight", vec![32768,512]),
                    ("indexer.wq_b.weight", vec![4096,1536]), ("indexer.wk.weight", vec![128,4096]),
                    ("indexer.weights_proj.weight", vec![32,4096]), ("indexer.k_norm.weight", vec![128]),
                    ("indexer.k_norm.bias", vec![128]), ("indexer.index_kpool_compress_ape", vec![4,128]),
                    ("indexer.index_kpool_compress_gate", vec![128,4096])] {
                    add(format!("{p}.self_attn.{leaf}"), DType::Bf16, shape);
                }
            }
            if layer == 45 {
                for (leaf, n, k) in [("self_attn.q_a_proj",1536,4096),
                    ("self_attn.q_b_proj",16384,1536), ("self_attn.kv_a_proj_with_mqa",512,4096),
                    ("self_attn.o_proj",4096,16384), ("mlp.shared_experts.gate_proj",2048,4096),
                    ("mlp.shared_experts.up_proj",2048,4096), ("mlp.shared_experts.down_proj",4096,2048),
                    ("eh_proj",4096,8192)] {
                    for (suffix, dtype, shape) in [("trellis", DType::I16, vec![k/16,n/16,64]),
                        ("suh", DType::F16, vec![k]), ("svh", DType::F16, vec![n]),
                        ("mcg", DType::I32, vec![1])] {
                        add(format!("{p}.{leaf}.{suffix}"), dtype, shape);
                    }
                }
                for norm in ["enorm", "hnorm", "shared_head.norm"] {
                    add(format!("{p}.{norm}.weight"), DType::Bf16, vec![4096]);
                }
            }
        }
        for (leaf, shape) in crate::plan::families::glm5_flash::glm_flash_vision_tensors() {
            add(format!("model.visual.{leaf}"), DType::Bf16, shape);
        }
        checkpoint.tensors.sort_by(|a,b| a.meta.name.cmp(&b.meta.name));
        checkpoint.weight_map = checkpoint.tensors.iter().map(|t| (t.meta.name.clone(), t.shard.clone())).collect();
        checkpoint.shard_bytes = checkpoint.tensors.iter().map(|t| t.meta.byte_length).sum();
        (cfg, checkpoint)
    }

    fn executable_package(cfg: &GlmNextConfig, core: &CoreInventory) -> Result<serde_json::Value> {
        use cuteafd_loader_io::{formats::dense_trellis::TrellisSide};
        use cuteafd_loader_placement::{formats::trellis_core::CoreWeightLayout};
        use serde_json::json;
        let mut weights = Vec::new();
        for ranks in [1, 2] { for owner in if ranks == 1 { vec![None] } else { vec![None, Some(0), Some(1)] } {
            for layer in 0..cfg.layers {
                let owner = owner.filter(|_| cfg.attention[layer] == GlmNextAttention::Mla);
                weights.extend(core.layer_weights(cfg, layer, ranks, owner)?.into_iter().flat_map(BTreeMap::into_values));
            }
        } }
        if let Some(head) = core.get_weight("lm_head") {
            weights.push(CoreWeightLayout::new(head, TrellisSide::Output, 0, 1)?);
        }
        let mut policies = BTreeMap::new();
        let mut programs = BTreeMap::new();
        for weight in weights {
            let [n, k] = weight.shape;
            let side = if weight.side == TrellisSide::Input { 2 } else { 1 };
            let shape = format!("k{k}_n{n}_s{side}_mcg");
            let routes = [format!("input_{shape}"), format!("core_{shape}"), format!("output_{shape}")];
            policies.insert(shape.clone(), json!({"shape":shape,"input_features":k,"output_features":n,
                "sharded_side":side,"codebook":"mcg","native_input":routes[0],"native_program":routes[1],
                "output_program":routes[2]}));
            let geometries = [json!({"features":k,"input_dtype":"bf16","max_rows":4096}),
                json!({"abi_version":1,"input_features":k,"output_features":n,"bits":6,"codebook":"mcg",
                    "sharded_side":side,"rotation_count":1,"max_rows":4096,"split_k_blocks":8,
                    "splits":k.div_ceil(1024),"ctas_per_sm":4}),
                json!({"features":n,"output_dtype":if weight.stem == "lm_head" { "f32" } else { "bf16" },"max_rows":4096})];
            let pointers = [vec!["input", "suh", "rotated", "input_block_scales"],
                vec!["rotated_inputs", "payload", "input_block_scales", "partial", "output"], vec!["input", "svh", "output"]];
            for i in 0..3 {
                let name = format!("dense_trellis_k6_{}", routes[i]);
                programs.insert(name.clone(), json!({"name":name,"capacity_rows":4096,"geometry":geometries[i],
                    "pointers":pointers[i].iter().map(|name| json!({"name":name})).collect::<Vec<_>>(),
                    "scalars":vec![json!({"type":"int32"}); if i == 1 { 3 } else { 2 }],
                    "scratch_bytes_at_capacity":if i == 1 { json!({"partial":4096*k.div_ceil(1024)*n*4}) } else { json!({}) }}));
            }
        }
        for (ranks, prefix) in [(1, "glmf"), (2, "glmf2")] {
            for (cap, mode, decode) in [("m64", "decode", true), ("m4096", "prefill", false)] {
                let mut names = vec![format!("{prefix}_mhc_pre"), format!("{prefix}_mhc_post_pre_{cap}"),
                    format!("{prefix}_kda_{cap}"), format!("{prefix}_kda_w8_{cap}"),
                    format!("{prefix}_kda_w8_expanded_{cap}"), format!("{prefix}_kda_w8_f32_{cap}"),
                    format!("{prefix}_kda_w8_f32_expanded_{cap}"), format!("{prefix}_mla_producer_{cap}"),
                    format!("{prefix}_index_producer_{cap}"), format!("{prefix}_index_producer_c_{cap}"),
                    format!("{prefix}_index_topk_{mode}_{cap}"), format!("{prefix}_sparse_mla_{mode}_{cap}"),
                    format!("{prefix}_o_{cap}")];
                for inter in [cfg.dense_intermediate / ranks, cfg.moe_intermediate / ranks] {
                    names.push(format!("{prefix}_ffn_i{inter}_{cap}"));
                }
                names.extend(super::super::core_admission::route_stage_names(cfg, ranks, false, decode, 64));
                for name in names { programs.insert(name.clone(), json!({"name":name,"scratch_bytes_at_capacity":{"scratch":4096}})); }
            }
        }
        Ok(json!({"capacities":{"max_context":1_048_576,"decode_rows":64,"prefill_rows":4096},
            "families":{"dense_trellis_k6":{"abi_version":1,"row_policies":policies.into_values().collect::<Vec<_>>()}},
            "programs":programs.into_values().collect::<Vec<_>>()}))
    }

    #[test]
    fn published_finalizer_manifest_has_executable_native_min_and_max_plans() -> Result<()> {
        use cuteafd_loader_plan::{plan::ExpertPlacement, plan::PlanOptions};
        use crate::plan::testing;
        use serde_json::json;
        let (cfg, mut checkpoint) = complete_fixture();
        checkpoint.config["vision_config"] = json!({"depth":24,"hidden_size":1024,"intermediate_size":4096,
            "num_heads":16,"out_hidden_size":4096,"patch_size":14,"temporal_patch_size":2,"spatial_merge_size":2,
            "projection_intermediate_size":10240,"in_channels":3,"attention_bias":true,"hidden_act":"silu",
            "rms_norm_eps":1e-5,"swiglu_limit":10.0});
        let root = tempfile::tempdir()?;
        // One sparse shard per layer avoids a giant safetensors header; no payload is read.
        let mut shards: BTreeMap<String, Vec<testing::Tensor>> = BTreeMap::new();
        for tensor in &checkpoint.tensors {
            let layer = tensor.meta.name.strip_prefix(PREFIX).and_then(|s| s.split_once('.')).map(|(l, _)| l).unwrap_or("shared");
            let dtype = match tensor.meta.dtype { DType::Bf16 => "BF16", DType::F32 => "F32", DType::F16 => "F16", DType::I16 => "I16", DType::I32 => "I32", _ => unreachable!() };
            shards.entry(format!("layer-{layer}.safetensors")).or_default().push((tensor.meta.name.clone(), dtype, tensor.meta.shape.clone()));
        }
        let mut weight_map = serde_json::Map::new();
        for (name, tensors) in shards {
            testing::write_safetensors(&root.path().join(&name), &tensors);
            for (tensor, ..) in tensors { weight_map.insert(tensor, json!(name)); }
        }
        std::fs::write(root.path().join("config.json"), checkpoint.config.to_string())?;
        std::fs::write(root.path().join("model.safetensors.index.json"), json!({"weight_map":weight_map}).to_string())?;
        let share = root.path().join("share");
        std::fs::create_dir_all(&share)?;
        let manifest = executable_package(&cfg, &CoreInventory::from_checkpoint(&cfg, &checkpoint)?)?;
        let path = share.join("PROGRAMS.json");
        std::fs::write(&path, manifest.to_string())?;
        for tp in [1, 2] { for capacity in cuteafd_loader_placement::placement::inventory::exl3_capacities(4096) {
            let dir = share.join(format!("exl3/exl3-glmf-k34/rtx-tp{tp}/m{capacity}"));
            std::fs::create_dir_all(&dir)?;
            std::fs::write(dir.join("v41_exl3.json"), json!({"hidden":4096,"intermediate":2048/tp,"experts":288,
                "capacity":capacity,"input_format":"e4m3_k32","trellis_lut":{"bytes":32},
                "buffers":{"scratch":{"bytes":capacity*16,"allocation":"scratch","dtype":"f32","zero_on_create":false},
                    "state":{"bytes":256,"allocation":"state","dtype":"i32","zero_on_create":true}}}).to_string())?;
        } }
        let draft = root.path().join("draft");
        std::fs::create_dir_all(&draft)?;
        std::fs::write(draft.join("config.json"), json!({"hidden_size":4096,"intermediate_size":12288,"num_hidden_layers":5,
            "num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"vocab_size":154880,
            "rms_norm_eps":1e-6,"sliding_window":2048,"rope_theta":10000.0,
            "dflash_config":{"target_layer_ids":[0,8,16,24,32],"conv_group_size":16,"selector_rank":256,"block_size":8,
                "conv_kernel_size":2,"mask_token_id":0,"selector_top_k":16}}).to_string())?;
        let input = testing::BudgetedPlanInput::open_with_families(root.path(), crate::FAMILIES)?;
        assert_eq!(input.checkpoint().tensors.len(), 151198);
        assert_eq!(input.checkpoint().tensors.iter().map(|t| t.meta.byte_length).sum::<u64>(), 165621841672);
        for (gpus, placement) in [(1, ExpertPlacement::Sparks { ranks: 2 }), (2, ExpertPlacement::Local)] {
            let report = input.plan(&PlanOptions { placement, attention_placement: Some(cuteafd_loader_placement::placement::AttentionPlacement::Heads),
                layout: Some(cuteafd_loader_plan::plan::layout::LayoutOptions { rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus],
                    head_split: gpus == 2, host_memory: Some(crate::plan::testing::SimulatedHost::raptor().host_ram), context_tokens: 262144,
                    pool_tokens: Some(262144), workspace_manifest: Some(path.clone()), glmf_drafter_snapshot: Some(draft.clone()),
                    weight_budget_bytes: 80 << 30, ..Default::default() }), ..Default::default() })?;
            assert!(report.executable(), "{}", cuteafd_loader_plan::plan::render(&report));
            let layout = report.memory_layout.as_ref().unwrap();
            assert!(layout.devices.iter().take(gpus).all(|d| d.items.iter().any(|i| i.group == "selected native core")));
            let representation = crate::families::glm5_flash::resident::GlmfRepresentation {
                kda_fp8: false, output_shard: false, head: crate::families::glm5_flash::resident::GlmfHeadFormat::Bf16,
            };
            let embedding = input.checkpoint().tensors.iter().find(|tensor|
                tensor.meta.name == "model.language_model.embed_tokens.weight").unwrap().meta.byte_length;
            let targets = crate::families::glm5_flash::weight_layout::target_options(input.checkpoint(), &cfg,
                &vec![cuteafd_loader_placement::placement::LayerMode::HeadSplit; cfg.layers], gpus, representation, embedding, None)?;
            let mut draft_owners = crate::placement::families::glm5_flash::admission::ProcessOwners::new(
                crate::plan::testing::SimulatedHost::raptor().host_ram, 0);
            draft_owners.draft(&draft, cuteafd_loader_plan::plan::layout::LayoutOptions::default().glmf_draft_representation, gpus, false)?;
            let draft_home = layout.devices.iter().take(gpus).position(|device| device.items.iter().any(|item|
                item.group == "allocation granularity" && item.format.starts_with("glm5_flash/draft/"))).unwrap();
            let expected = targets.into_iter().find(|arenas| arenas.iter().enumerate().all(|(rank, arena)| {
                let bytes = arena.bytes() as u64 + if rank == draft_home {
                    draft_owners.draft_arenas[rank].bytes() as u64
                } else { 0 };
                layout.devices[rank].items.iter().filter(|item| item.group == "weight arena")
                    .map(|item| item.bytes).sum::<u64>() == bytes
            })).expect("one exact target embedding home");
            for (rank, target) in expected.into_iter().enumerate() {
                use cuteafd_core::memory_layout::MemoryKind;
                let mut arenas = vec![(&target, MemoryKind::Weights)];
                if rank == draft_home { arenas.push((&draft_owners.draft_arenas[rank], MemoryKind::DrafterWeights)); }
                testing::assert_weight_arena_items(&layout.devices[rank], &arenas);
                assert!(!layout.devices[rank].items.iter().any(|item| item.group == "target weights"));
                for alias in layout.devices[rank].items.iter().filter(|item| item.group == "embedding") {
                    assert_eq!(alias.bytes, 0);
                    assert_eq!(alias.format, "alias of target weight arena; charged in weight arena");
                }
            }
            let serialized = serde_json::to_value(&report)?;
            let devices = serialized["memory_layout"]["devices"].as_array().unwrap();
            let sparks: Vec<_> = devices.iter().filter(|device| device["kind"] == "spark").collect();
            let ranks = if gpus == 1 { 2 } else { 0 };
            assert_eq!(report.spark_ranks, ranks);
            assert_eq!(sparks.len(), ranks);
            for (rank, device) in sparks.iter().enumerate() {
                assert_eq!(device["index"], rank);
                assert!(device["worker_budget_bytes"].as_u64().unwrap() > 0);
                assert_eq!(device["capacity_bytes"], device["worker_budget_bytes"]);
            }
        }
        Ok(())
    }

    #[test]
    fn native_only_bf16_stages_charge_no_trellis_scratch_and_one_receive_alias() -> Result<()> {
        use super::super::core_admission::{CoreCharges, receive_suffix_bytes};
        use serde_json::json;
        let (cfg, mut checkpoint) = fixture();
        checkpoint.tensors = expected(&cfg).into_iter().map(|(name, shape)| CheckpointTensor {
            shard: "original.safetensors".into(), meta: SafetensorsTensorMetadata {
                name, dtype: DType::Bf16, byte_offset: 0,
                byte_length: 2 * shape.iter().product::<usize>() as u64, shape,
            },
        }).collect();
        checkpoint.weight_map = checkpoint.tensors.iter().map(|t| (t.meta.name.clone(), t.shard.clone())).collect();
        let core = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
        assert!(core.projections.is_empty());
        assert!(!core.native.is_empty() && core.native.values().all(|w| !w.fp8));
        let mut manifest = executable_package(&cfg, &core)?;
        let mut geometries = BTreeMap::new();
        for ranks in [1, 2] { for layer in 0..cfg.layers {
            for weights in core.layer_native(&cfg, layer, ranks, None)? {
                for layout in weights.values() { geometries.insert(layout.shape, ()); }
            }
        } }
        for ([n, k], ()) in geometries {
            manifest["programs"].as_array_mut().unwrap().push(json!({
                "name": format!("draft_bf16_k{k}_n{n}"), "capacity_rows": 4096,
                "pointers": [{"name":"x"},{"name":"w"},{"name":"out"}],
                "scalars": [{"type":"int32"}], "scratch_bytes_at_capacity": {},
                "geometry": {"width":k,"outputs":n,"output_dtype":"torch.bfloat16",
                    "reduction":"ordered_k16","tiles_by_rows":[[16,1,4,16,64,6]]},
            }));
        }
        let mut old_capacity = manifest.clone();
        for program in old_capacity["programs"].as_array_mut().unwrap() {
            if program["name"].as_str().is_some_and(|name| name.starts_with("draft_bf16_")) {
                program["capacity_rows"] = json!(2048);
            }
        }
        for ranks in [1, 2] {
            for unit in [64, 512, 2048] {
                let before = CoreCharges::from_package(&cfg, &core, cfg.layers, ranks, None,
                    unit, 3, 64, None, false, EXACT, &[188, 188], &old_capacity)?;
                let after = CoreCharges::from_package(&cfg, &core, cfg.layers, ranks, None,
                    unit, 3, 64, None, false, EXACT, &[188, 188], &manifest)?;
                assert_eq!(before, after, "export capacity is not a workspace multiplier");
            }
            assert!(CoreCharges::from_package(&cfg, &core, cfg.layers, ranks, None,
                4096, 3, 64, None, false, EXACT, &[188, 188], &old_capacity).is_err());
            let inactive = CoreInventory::default();
            let before = CoreCharges::from_package(&cfg, &inactive, cfg.layers, ranks, None,
                4096, 3, 64, None, false, EXACT, &[188, 188], &old_capacity)?;
            let after = CoreCharges::from_package(&cfg, &inactive, cfg.layers, ranks, None,
                4096, 3, 64, None, false, EXACT, &[188, 188], &manifest)?;
            assert_eq!(before, after);
            assert_eq!(after.bytes(cfg.hidden)?, vec![0; ranks]);
            let charges = CoreCharges::from_package(&cfg, &core, cfg.layers, ranks, None,
                4096, 3, 64, None, false, EXACT, &[188, 188], &manifest)?;
            for rank in &charges.ranks {
                assert!(rank.body.is_empty() && rank.decode.is_none() && rank.prefill.is_none());
                assert!(rank.stages.is_some() && rank.retained_rows == 64 + 3 * 4096);
                assert_eq!(rank.owned_bytes(cfg.hidden)?, rank.allocations.iter().sum::<u64>());
                assert_eq!(rank.receive_suffix, if ranks == 1 { 0 }
                    else { receive_suffix_bytes(4096, cfg.hidden, 3, false)? });
                assert_eq!(rank.bytes(cfg.hidden)? - rank.owned_bytes(cfg.hidden)?, rank.receive_suffix as u64);
            }
        }
        Ok(())
    }

    #[test]
    fn target_and_borrowed_head_scratch_do_not_scale_with_prefill() -> Result<()> {
        use super::super::core_admission::CoreCharges;
        use cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout;
        let (cfg, checkpoint) = fixture();
        let mut core = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
        core.projections.retain(|name, _| name == "lm_head");
        let manifest = executable_package(&cfg, &core)?;
        let head = core.get_weight("lm_head").unwrap();
        for (ranks, decode_rows) in [(1, 64), (1, 128), (2, 64)] {
            for unit in [1, 64, 512, 4096] {
                let charges = CoreCharges::from_package(&cfg, &core, cfg.layers, ranks, None,
                    unit, 3, decode_rows, Some(64), false, EXACT, &[188, 188], &manifest)?;
                let target = ProjectionScratchLayout::new(head.shape[1], head.shape[0], decode_rows)?;
                let draft = ProjectionScratchLayout::new(head.shape[1], head.shape[0], 64)?;
                assert_eq!(charges.ranks[0].target_head.as_ref(), Some(&target));
                assert_eq!(charges.ranks[0].draft_head.as_ref(), Some(&draft));
                assert_eq!(charges.bytes(cfg.hidden)?[0], (target.bytes()? + draft.bytes()?) as u64);
                assert!(charges.ranks.iter().skip(1).all(|r| r.target_head.is_none() && r.draft_head.is_none()));
            }
        }
        let before = ProjectionScratchLayout::new(4096, 154880, 4096)?;
        let after = ProjectionScratchLayout::new(4096, 154880, 64)?;
        assert_eq!(before.bytes()? - after.bytes()?, 2_692_009_984);
        Ok(())
    }

    #[test]
    fn owned_short_prefix_and_mixed_kda_suffix_match_runtime_contract() -> Result<()> {
        use super::super::core_admission::{CoreCharges, CoreStageLayout, owned_mla, receive_suffix_bytes};
        let (cfg, checkpoint) = fixture();
        let mut core = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
        let manifest = executable_package(&cfg, &core)?;
        for layers in 1..=4 {
            let owners = vec![0; layers];
            let charges = CoreCharges::from_package(&cfg,&core,layers,2,Some(&owners),4096,3,64,None, false, EXACT, &[188, 188], &manifest)?;
            for (rank, requests) in charges.ranks.iter().zip(charges.requests()) {
                assert_eq!(rank.owned_bytes(cfg.hidden)?, requests.iter().sum::<u64>());
                assert_eq!(rank.owned_bytes(cfg.hidden)?, rank.allocations.iter().sum::<u64>());
                assert_eq!(rank.bytes(cfg.hidden)? - rank.owned_bytes(cfg.hidden)?, rank.receive_suffix as u64);
            }
            let owned = owned_mla(&cfg,layers,2,true);
            assert_eq!(owned,layers == 4);
            let expected = CoreStageLayout::new(&cfg,64,2,owned,4096)?;
            for rank in charges.ranks { assert_eq!(rank.stages.unwrap()[0],expected); }
        }
        core.projections.retain(|name,_| !(0..cfg.layers).any(|layer|
            cfg.attention[layer] == GlmNextAttention::Kda && name.starts_with(&format!("{PREFIX}{layer}.self_attn."))));
        assert!(!core.scratch_mask(&cfg,cfg.layers).kda);
        for output_shard in [false,true] {
            let charges = CoreCharges::from_package(&cfg,&core,cfg.layers,2,None,4096,3,64,None, output_shard, EXACT, &[188, 188], &manifest)?;
            let expected = receive_suffix_bytes(4096,cfg.hidden,3,output_shard)?;
            assert_eq!(expected,if output_shard { 6 } else { 4 } * 3 * 4096 * cfg.hidden * 2);
            assert!(charges.ranks.iter().all(|r| r.receive_suffix == expected));
            for (rank, requests) in charges.ranks.iter().zip(charges.requests()) {
                assert_eq!(rank.owned_bytes(cfg.hidden)?, requests.iter().sum::<u64>());
            }
        }
        assert!(receive_suffix_bytes(usize::MAX,4096,3,true).is_err());
        Ok(())
    }

    #[test]
    fn published_finalizer_manifest_and_native_residency() -> Result<()> {
        let (cfg, checkpoint) = complete_fixture();
        assert_eq!(checkpoint.tensors.len(), 151198);
        assert_eq!(checkpoint.shard_bytes, 165621841672);
        assert_eq!(CoreInventory::from_checkpoint(&cfg, &checkpoint)?.projections.len(), 316);
        for ranks in [1,2] {
            let repr = super::super::resident::GlmfRepresentation::default();
            let resident = super::super::resident::resident_weights(&checkpoint, &cfg, cfg.layers, ranks, repr)
                .map_err(anyhow::Error::msg)?;
            assert_eq!(resident.len(), ranks);
            assert!(resident[0].embedding > 0);
            assert!(resident.iter().all(|r| r.weights > 0));
            if ranks == 2 { assert_eq!(resident[1].embedding, 0); }
        }
        Ok(())
    }

    #[test]
    fn alternating_mla_native_k6_records_have_one_owner_in_both_directions() -> Result<()> {
        use super::super::resident::{resident_weights_placed, GlmfRepresentation};
        use cuteafd_loader_placement::placement::AttentionPlacement;
        let (cfg, mut checkpoint) = complete_fixture();
        checkpoint.tensors.retain(|tensor| !tensor.meta.name.contains(".mlp.experts."));
        let core = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
        for first in [0, 1] {
            let mut next = first;
            let mut previous = resident_weights_placed(&checkpoint, &cfg, 0, 2,
                GlmfRepresentation::default(), AttentionPlacement::Layers, first).map_err(anyhow::Error::msg)?;
            for layer in 0..cfg.layers {
                let mla = cfg.attention[layer] == GlmNextAttention::Mla;
                let owner = mla.then_some(next as u8);
                let owned = core.layer_weights(&cfg, layer, 2, owner)?;
                let split = core.layer_weights(&cfg, layer, 2, None)?;
                let whole = core.layer_weights(&cfg, layer, 1, None)?;
                for rank in 0..2 {
                    for (name, layout) in &split[rank] {
                        if mla && name.starts_with("self_attn.") {
                            assert_eq!(owned[rank].contains_key(name), rank == next, "layer {layer}, first {first}");
                            if rank == next { assert_eq!(owned[rank][name], whole[0][name]); }
                        } else {
                            assert_eq!(owned[rank].get(name), Some(layout), "KDA/FFN must retain TP split");
                        }
                    }
                }
                let current = resident_weights_placed(&checkpoint, &cfg, layer + 1, 2,
                    GlmfRepresentation::default(), AttentionPlacement::Layers, first).map_err(anyhow::Error::msg)?;
                if mla {
                    let layer_bytes = |ranks: usize, rank: usize| -> Result<u64> {
                        let before = resident_weights_placed(&checkpoint, &cfg, layer, ranks,
                            GlmfRepresentation::default(), AttentionPlacement::Heads, 0).map_err(anyhow::Error::msg)?;
                        let after = resident_weights_placed(&checkpoint, &cfg, layer + 1, ranks,
                            GlmfRepresentation::default(), AttentionPlacement::Heads, 0).map_err(anyhow::Error::msg)?;
                        Ok(after[rank].weights - before[rank].weights)
                    };
                    let full = layer_bytes(1, 0)?;
                    let peer = current[next ^ 1].weights - previous[next ^ 1].weights;
                    let native_ffn = split[next ^ 1].iter().filter(|(name, _)| name.starts_with("mlp."))
                        .map(|(_, layout)| layout.bytes as u64).sum::<u64>();
                    let shared = 2 * (4 * 24 * 16384 + 256 + 256) + 2 * 4096 * 2
                        + 288 * 4096 * 2 + 288 * 4;
                    assert_eq!(peer, native_ffn + shared, "peer retains only FFN, mHC, norms and router");
                    assert_eq!(current[next].weights - previous[next].weights,
                        full - (whole[0].iter().filter(|(name, _)| name.starts_with("mlp."))
                            .map(|(_, layout)| layout.bytes as u64).sum::<u64>() - native_ffn));
                    next ^= 1;
                }
                previous = current;
            }
        }
        Ok(())
    }

    #[test]
    fn dual_view_mc_mtp_experts_follow_the_selected_index() -> Result<()> {
        use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
        use cuteafd_loader_plan::{plan::family::Family, plan::files::required_tensors_with_families, plan::files::ReadRole, plan::Component};
        use crate::{plan::testing, plan::families::glm5_flash::GLM5_FLASH};
        let (cfg, checkpoint) = fixture();
        let mut config = checkpoint.config.clone();
        config["text_config"]["num_nextn_predict_layers"] = serde_json::json!(1);
        config["quantization_config"].as_object_mut().unwrap().remove("mtp_bits");
        let root = format!("{PREFIX}{}.mlp.experts.0.", cfg.layers);
        let mut mtp = BTreeMap::new();
        let mut shared = Vec::new();
        for (leaf, n, k) in [("gate_proj", cfg.moe_intermediate, cfg.hidden),
            ("up_proj", cfg.moe_intermediate, cfg.hidden), ("down_proj", cfg.hidden, cfg.moe_intermediate)] {
            mtp.insert(format!("{root}{leaf}.weight"), vec![n,k]);
            shared.extend(testing::exl3(&format!("{PREFIX}{}.mlp.experts.0.{leaf}", cfg.layers - 1), n, k, 4));
        }
        let dir = tempfile::tempdir()?;
        testing::write_mc_snapshot_with_mtp(dir.path(), &config, &shared, &expected(&cfg), &mtp);
        for mode in [CoreView::Original, CoreView::Fp8Compact, CoreView::K6Compact, CoreView::K8Compact] {
            let view = CheckpointView::select(dir.path(), mode)?;
            let mut cp = Checkpoint::open_view(&view)?;
            let model = GLM5_FLASH.open(&cp)?;
            for (name, shape) in &mtp {
                let trellis = name.replace(".weight", ".trellis");
                let (selected, absent) = if mode.compact() { (&trellis, name) } else { (name, &trellis) };
                assert!(!cp.contains_tensor(absent));
                assert_eq!(GLM5_FLASH.classify(model.spec(), selected).unwrap().component, Component::SpeculatorExpert);
                assert!(!view.converts_to_fp8(name));
                let header = cp.header(selected).unwrap();
                if mode.compact() {
                    assert_eq!(header.shape, [shape[1]/16, shape[0]/16, 64]);
                    assert_eq!(cp.weight_map[selected], "compact-mtp.safetensors");
                } else {
                    assert_eq!(header.dtype, DType::Bf16);
                    assert_eq!(&header.shape, shape);
                }
            }
            let required = required_tensors_with_families(crate::FAMILIES, &cp, ReadRole::Coordinator { local_experts: true, speculator: true })?;
            assert!(!required.iter().any(|name| name.starts_with(&root)));
            assert!(required.contains(&format!("{PREFIX}{}.mlp.experts.0.gate_proj.trellis", cfg.layers - 1)));
            let extra = if mode.compact() { "gate_proj.weight" } else { "gate_proj.trellis" };
            cp.weight_map.insert(format!("{root}{extra}"), "unexpected.safetensors".into());
            assert!(check_mc_mtp_experts(&cfg, &cp).is_err());
        }
        Ok(())
    }

    #[test]
    fn repaired_mc_mtp_is_not_a_target_fp8_owner() -> Result<()> {
        use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
        use cuteafd_loader_plan::{plan::family::Family, plan::files::required_tensors_with_families, plan::files::ReadRole, plan::Component};
        use crate::{plan::testing, plan::families::glm5_flash::GLM5_FLASH};
        let (cfg, checkpoint) = fixture();
        let mut config = checkpoint.config.clone();
        config["text_config"]["num_nextn_predict_layers"] = serde_json::json!(1);
        let target = expected(&cfg);
        // #2207 moves only these non-routed MTP matrices into original core.
        let root = format!("{PREFIX}{}", cfg.layers);
        let mut mtp = BTreeMap::new();
        for (leaf, n, k) in [("self_attn.q_a_proj", cfg.q_lora_rank, cfg.hidden),
            ("self_attn.kv_a_proj_with_mqa", cfg.kv_lora_rank, cfg.hidden),
            ("self_attn.q_b_proj", cfg.heads * cfg.qk_nope_dim, cfg.q_lora_rank),
            ("self_attn.o_proj", cfg.hidden, cfg.heads * cfg.v_head_dim),
            ("mlp.shared_experts.gate_proj", cfg.moe_intermediate, cfg.hidden),
            ("mlp.shared_experts.up_proj", cfg.moe_intermediate, cfg.hidden),
            ("mlp.shared_experts.down_proj", cfg.hidden, cfg.moe_intermediate),
            ("eh_proj", cfg.hidden, 2 * cfg.hidden)] {
            mtp.insert(format!("{root}.{leaf}.weight"), vec![n,k]);
        }
        let mut tensors = Vec::new();
        for layer in [cfg.layers - 1, cfg.layers] {
            for leaf in ["gate_proj", "up_proj", "down_proj"] {
                tensors.extend(testing::exl3(&format!("{PREFIX}{layer}.mlp.experts.0.{leaf}"),
                    cfg.hidden, cfg.hidden, 4));
            }
        }
        let dir = tempfile::tempdir()?;
        testing::write_mc_snapshot_with_mtp(dir.path(), &config, &tensors, &target, &mtp);
        let mut expert_headers = None;
        for mode in [CoreView::Original, CoreView::Fp8Compact, CoreView::K6Compact, CoreView::K8Compact] {
            let view = CheckpointView::select(dir.path(), mode)?;
            let cp = Checkpoint::open_view(&view)?;
            let model = GLM5_FLASH.open(&cp)?;
            let required = required_tensors_with_families(crate::FAMILIES, &cp, ReadRole::Coordinator { local_experts: false, speculator: true })?;
            assert!(!required.iter().any(|name| name.starts_with(&root)));
            let core = CoreInventory::from_checkpoint(&cfg, &cp)?;
            assert!(!core.native.keys().chain(core.projections.keys()).any(|name| name.starts_with(&root)));
            for name in mtp.keys() {
                assert_eq!(GLM5_FLASH.classify(model.spec(), name).unwrap().component, Component::Speculator);
                assert!(!cp.converts_to_fp8(name));
                if matches!(mode, CoreView::Original | CoreView::Fp8Compact) {
                    assert_eq!(cp.header(name).unwrap().dtype, DType::Bf16);
                    assert!(!cp.config["quantization_config"].as_object().unwrap().contains_key("mtp_bits"));
                } else {
                    let stem = name.strip_suffix(".weight").unwrap();
                    assert_eq!(cp.header(&format!("{stem}.trellis")).unwrap().shape[2], 64);
                }
            }
            let expert = format!("{root}.mlp.experts.0.gate_proj.trellis");
            assert_eq!(GLM5_FLASH.classify(model.spec(), &expert).unwrap().component, Component::SpeculatorExpert);
            let header = cp.header(&expert).unwrap();
            let actual = (cp.weight_map[&expert].clone(), header.dtype.clone(), header.shape.clone(), header.byte_length);
            if let Some(expected) = &expert_headers { assert_eq!(expected, &actual); }
            else { expert_headers = Some(actual); }
            if mode == CoreView::Fp8Compact {
                // Restored native MTP stays BF16 in the derived FP8 view (78af72b02).
                assert!(mtp.keys().all(|name| !view.fp8_tensors().contains(name)));
                assert!(cp.converts_to_fp8("lm_head.weight"));
                assert!(core.native.values().all(|weight| weight.fp8));
            }
        }
        Ok(())
    }

    #[test]
    fn published_target_core_has_316_header_native_owners_and_no_kv_padding() -> Result<()> {
        let (cfg, checkpoint) = fixture();
        let core = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
        assert_eq!(core.projections.len(), 316);
        assert_eq!(core.get_weight("lm_head").unwrap().shape, [154880, 4096]);
        for layer in 0..cfg.layers {
            if cfg.attention[layer] == GlmNextAttention::Mla {
                let kv = core.get_weight(&format!("{PREFIX}{layer}.self_attn.kv_a_proj_with_mqa")).unwrap();
                assert_eq!(kv.shape, [512, 4096]);
                assert_eq!(kv.stored_outputs, 512);
            }
            for ranks in [1, 2] {
                let layouts = core.layer_weights(&cfg, layer, ranks, None)?;
                assert!(layouts.iter().all(|rank| rank.len() == 7));
                for rank in layouts { for layout in rank.values() {
                    assert_eq!(layout.bytes, layout.shape[0]*layout.shape[1]*6/8
                        + 2*(layout.shape[0]+layout.shape[1]));
                } }
            }
        }
        Ok(())
    }

    #[test]
    fn mixed_native_attention_uses_staged_scratch_with_shipped_defaults() -> Result<()> {
        use crate::{serving_capacity::glmf_core_step_scratch, serving_capacity::GlmfScratchOptions};
        let (cfg, checkpoint) = fixture();
        let compact = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
        let compact_mask = compact.scratch_mask(&cfg, cfg.layers);
        // Shipped head-split flags must not reintroduce the fused KDA arena.
        let options = GlmfScratchOptions { split: true, kda_w8: true,
            kda_output_shard: true, kda_prefill_expanded: true, ..Default::default() };
        let lookup = |name: &str| {
            let stem = name.strip_prefix("glmf2_").or_else(|| name.strip_prefix("glmf_")).unwrap();
            if stem.starts_with("kda_") || stem.starts_with("mla_producer_")
                || stem.starts_with("o_") || stem.starts_with("ffn_i") { None }
            else { Some(if stem.starts_with("index_topk_") { 17 } else { 23 }) }
        };
        {
            let (_, mut checkpoint) = fixture();
            for (layer, leaf) in [(0, "o_proj"), (3, "q_b_proj"), (3, "o_proj")] {
                let stem = format!("{PREFIX}{layer}.self_attn.{leaf}");
                checkpoint.tensors.retain(|t| !t.meta.name.starts_with(&format!("{stem}.")));
                let name = format!("{stem}.weight");
                let shape = expected(&cfg).remove(&name).unwrap();
                checkpoint.tensors.push(CheckpointTensor { shard: "native.safetensors".into(),
                    meta: SafetensorsTensorMetadata { name, dtype: DType::Bf16, byte_offset: 0,
                        byte_length: shape.iter().product::<usize>() as u64 * 2, shape } });
            }
            checkpoint.tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
            checkpoint.weight_map = checkpoint.tensors.iter().map(|t| (t.meta.name.clone(), t.shard.clone())).collect();
            let mut core = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
            let mask = core.scratch_mask(&cfg, cfg.layers);
            assert_eq!(mask, compact_mask);
            assert_eq!(core.native.len(), 3);
            assert!(core.native.values().all(|p| !p.fp8));
            for (rows, decode) in [(64, true), (4096, false)] {
                let scratch = glmf_core_step_scratch(lookup, &cfg, options, rows, decode, mask)?;
                assert_eq!((scratch.programs, scratch.topk), (23, 17));
                assert_eq!(scratch, glmf_core_step_scratch(lookup, &cfg, options, rows, decode, compact_mask)?);
            }
            // An operand absent from both staged inventories still belongs to a fused group.
            core.projections.retain(|name, _| name != &format!("{PREFIX}1.self_attn.q_proj"));
            let fused = core.scratch_mask(&cfg, cfg.layers);
            assert!(!fused.kda && fused.mla && fused.ffn);
            assert!(glmf_core_step_scratch(lookup, &cfg, options, 4096, false, fused).is_err());
            let with_fused = |name: &str| lookup(name).or(Some(1_000_000));
            assert!(glmf_core_step_scratch(with_fused, &cfg, options, 4096, false, fused)?.programs >= 1_000_000);
            core.native.remove(&format!("{PREFIX}3.self_attn.q_b_proj"));
            assert!(!core.scratch_mask(&cfg, cfg.layers).mla);
        }
        Ok(())
    }

    #[test]
    fn scratch_masks_preserve_fused_storage_for_mixed_groups() -> Result<()> {
        let (cfg, checkpoint) = fixture();
        let mut core = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
        let all = core.scratch_mask(&cfg, cfg.layers);
        assert!(all.kda && all.mla && all.ffn);
        core.projections.retain(|name, _| !name.starts_with(&format!("{PREFIX}0.self_attn.")));
        let mixed = core.scratch_mask(&cfg, cfg.layers);
        assert!(!mixed.kda && mixed.mla && mixed.ffn);
        core.projections.retain(|name, _| !name.starts_with(&format!("{PREFIX}3.self_attn.")));
        core.projections.retain(|name, _| !name.starts_with(&format!("{PREFIX}1.mlp.")));
        let mixed = core.scratch_mask(&cfg, cfg.layers);
        assert!(!mixed.kda && !mixed.mla && !mixed.ffn);
        let empty = core.scratch_mask(&cfg, 0);
        assert!(empty.kda && empty.mla && empty.ffn);
        Ok(())
    }

    #[test]
    fn rejects_partial_groups_wrong_bits_and_quantized_keep_operands() {
        let (cfg, checkpoint) = fixture();
        for suffix in ["q_proj", "f_a_proj"] {
            let (_, mut changed) = fixture();
            let stem = format!("{PREFIX}0.self_attn.{suffix}");
            if suffix == "q_proj" {
                changed.tensors.retain(|t| !t.meta.name.starts_with(&stem));
                changed.weight_map.retain(|name, _| !name.starts_with(&stem));
            } else {
                let source = format!("{PREFIX}0.self_attn.q_proj");
                let extra = changed.tensors.iter().filter(|t| t.meta.name.starts_with(&source)).cloned()
                    .map(|mut t| { t.meta.name = t.meta.name.replacen(&source, &stem, 1); t }).collect::<Vec<_>>();
                changed.weight_map.extend(extra.iter().map(|t| (t.meta.name.clone(), t.shard.clone())));
                changed.tensors.extend(extra);
            }
            assert!(CoreInventory::from_checkpoint(&cfg, &changed).is_err());
        }
        let mut changed = checkpoint;
        let tensor = changed.tensors.iter_mut().find(|t| t.meta.name.ends_with("q_proj.trellis")).unwrap();
        tensor.meta.shape[2] = 80; // K5 is unsupported; K4/K6/K8 are valid.
        tensor.meta.byte_length = tensor.meta.shape.iter().product::<usize>() as u64 * 2;
        assert!(CoreInventory::from_checkpoint(&cfg, &changed).is_err());
    }

    /// The fixture's dense core at `bits`, restamped with `marker` (a FITQ
    /// core also gains each projection's `fitq_srow`, shaped like `svh`).
    fn codebook_checkpoint(bits: usize, marker: &str) -> (GlmNextConfig, Checkpoint) {
        let (cfg, mut checkpoint) = fixture();
        let mut row_scales = Vec::new();
        for tensor in &mut checkpoint.tensors {
            if tensor.meta.name.ends_with(".trellis") {
                tensor.meta.shape[2] = 16 * bits;
                tensor.meta.byte_length = tensor.meta.shape.iter().product::<usize>() as u64 * 2;
            } else if tensor.meta.name.ends_with(".mcg") && marker != "mcg" {
                tensor.meta.name = tensor.meta.name.replacen(".mcg", &format!(".{marker}"), 1);
            } else if marker == "fitq" && tensor.meta.name.ends_with(".svh") {
                let mut scale = tensor.clone();
                scale.meta.name = scale.meta.name.replacen(".svh", ".fitq_srow", 1);
                row_scales.push(scale);
            }
        }
        checkpoint.tensors.extend(row_scales);
        checkpoint.tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
        checkpoint.weight_map = checkpoint.tensors.iter()
            .map(|t| (t.meta.name.clone(), t.shard.clone())).collect();
        // FITQ packages are format 2 or 3: signs in rows of their rotation width (128 here).
        if marker == "fitq" { checkpoint = with_signs_in_rows(checkpoint, |_| 128); }
        (cfg, checkpoint)
    }

    /// [`codebook_checkpoint`] with a FITQ core of width key `key`, named in the storage map where
    /// the headers cannot (the metadata as the view's reader keeps it).
    fn fitq_checkpoint(key: usize) -> (GlmNextConfig, Checkpoint) {
        use cuteafd_loader_io::formats::exl3_storage::{core_width, fitq_shares_width, Exl3Codebook};
        let (cfg, mut checkpoint) = codebook_checkpoint(core_width(key), "fitq");
        if fitq_shares_width(key) {
            let storage = checkpoint.tensors.iter().filter_map(|t| t.meta.name.strip_suffix(".trellis"))
                .map(|stem| (stem.to_owned(), serde_json::json!({"codebook": Exl3Codebook::Fitq.native_name(key)})))
                .collect::<serde_json::Map<_, _>>();
            checkpoint.quantize_config = Some(serde_json::json!({"tensor_storage": storage}));
        }
        (cfg, checkpoint)
    }

    /// A package manifest whose dense-trellis policies and programs exist once
    /// per codebook in `books`, optionally keeping the policies of one.
    fn codebook_manifest(cfg: &GlmNextConfig, core: &CoreInventory, bits: usize, books: &[&str],
        keep_book: Option<&str>) -> Result<serde_json::Value> {
        use serde_json::json;
        let base = executable_package(cfg, core)?;
        let mut policies = Vec::new();
        let mut programs: BTreeMap<String, serde_json::Value> = base["programs"].as_array().unwrap().iter()
            .filter(|p| !p["name"].as_str().unwrap().starts_with("dense_trellis_k6_"))
            .map(|p| (p["name"].as_str().unwrap().to_owned(), p.clone())).collect();
        for policy in base["families"]["dense_trellis_k6"]["row_policies"].as_array().unwrap() {
            let k = policy["input_features"].as_u64().unwrap() as usize;
            let n = policy["output_features"].as_u64().unwrap() as usize;
            let side = policy["sharded_side"].as_u64().unwrap() as usize;
            let is_head = n == cfg.vocab_size;
            for book in books {
                let shape = format!("k{k}_n{n}_s{side}_k{bits}_{book}");
                let routes = [format!("input_{shape}"), format!("core_{shape}"), format!("output_{shape}")];
                if keep_book.is_none_or(|keep| keep == *book) {
                    policies.push(json!({"shape": shape, "input_features": k, "output_features": n,
                        "sharded_side": side, "bits": bits, "codebook": book,
                        "native_input": routes[0], "native_program": routes[1], "output_program": routes[2]}));
                }
                let geometries = [
                    json!({"features": k, "input_dtype": "bf16", "max_rows": 4096}),
                    json!({"abi_version": 1, "input_features": k, "output_features": n, "bits": bits,
                        "codebook": book, "sharded_side": side, "rotation_count": 1, "max_rows": 4096,
                        "split_k_blocks": 8, "splits": k.div_ceil(1024), "ctas_per_sm": 4}),
                    json!({"features": n, "output_dtype": if is_head { "f32" } else { "bf16" }, "max_rows": 4096}),
                ];
                let pointers = [
                    vec!["input", "suh", "rotated", "input_block_scales"],
                    vec!["rotated_inputs", "payload", "input_block_scales", "partial", "output"],
                    vec!["input", "svh", "output"],
                ];
                for i in 0..3 {
                    let name = format!("dense_trellis_k6_{}", routes[i]);
                    programs.insert(name.clone(), json!({"name": name, "capacity_rows": 4096,
                        "geometry": geometries[i],
                        "pointers": pointers[i].iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                        "scalars": vec![json!({"type": "int32"}); if i == 1 { 3 } else { 2 }],
                        "scratch_bytes_at_capacity": if i == 1 { json!({"partial": 4096 * k.div_ceil(1024) * n * 4}) } else { json!({}) }}));
                }
            }
        }
        Ok(json!({"capacities": {"max_context": 1_048_576, "decode_rows": 64, "prefill_rows": 4096},
            "families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": policies}},
            "programs": programs.values().cloned().collect::<Vec<_>>()}))
    }

    /// `manifest` plus one fused H128 + A8 prefill program per FITQ row policy (#491).
    fn with_a8(mut manifest: serde_json::Value) -> serde_json::Value {
        use serde_json::json;
        let mut entries = Vec::new();
        for policy in manifest["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap() {
            let book = policy["codebook"].as_str().unwrap().to_owned();
            if !book.starts_with("fitq") { continue; }
            let k = policy["input_features"].as_u64().unwrap() as usize;
            let name = format!("{}_a8", policy["native_program"].as_str().unwrap());
            policy["a8_program"] = json!(name);
            entries.push(json!({"name": format!("dense_trellis_k6_{name}"), "capacity_rows": 4096,
                "pointers": [json!({"name": "x"}), json!({"name": "suh"}), json!({"name": "payload"}),
                    json!({"name": "scratch"}), json!({"name": "output"})],
                "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"scratch": cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(4096, k).unwrap()},
                "geometry": {"abi_version": 1, "input_features": k, "output_features": policy["output_features"],
                    "bits": policy["bits"], "codebook": book, "sharded_side": policy["sharded_side"],
                    "rotation_count": 1, "max_rows": 4096, "exact_row_cap": 4096, "input_dtype": "bf16",
                    "activation_precision": "int8_k128", "fused_h128_ingress": true}}));
        }
        manifest["programs"].as_array_mut().unwrap().extend(entries);
        manifest
    }

    /// `manifest` plus the fused decode program of every K8 policy.
    fn with_fused(mut manifest: serde_json::Value, vocab: usize) -> serde_json::Value {
        use serde_json::json;
        let mut entries = Vec::new();
        for policy in manifest["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap() {
            let [k, n, side] = ["input_features", "output_features", "sharded_side"].map(|key| policy[key].as_u64().unwrap() as usize);
            let name = format!("{}_fused", policy["native_program"].as_str().unwrap());
            policy["fused_program"] = json!(name);
            let mut pointers = vec!["x", "payload", "suh"];
            if side == 1 { pointers.push("svh"); }
            pointers.extend(["scratch", "output"]);
            let output = if side == 2 { "raw_f32" } else if n == vocab { "f32" } else { "bf16" };
            entries.push(json!({"name": format!("dense_trellis_k6_{name}"), "capacity_rows": 128,
                "pointers": pointers.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(), "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"scratch": cuteafd_ffi::dense_trellis::fused_scratch_bytes(128, k, n).unwrap()},
                "geometry": {"abi_version": 1, "fused_transform": true, "input_features": k, "output_features": n, "bits": 8,
                    "codebook": policy["codebook"], "sharded_side": side, "max_rows": 128, "split_k_blocks": 8, "splits": k.div_ceil(1024),
                    "input_dtype": "bf16", "output_dtype": output, "ctas_per_sm": 4, "exact_row_cap": 128, "decode_route_thresholds": []}}));
        }
        manifest["programs"].as_array_mut().unwrap().extend(entries);
        manifest
    }

    /// `checkpoint` in FITQ format 2: the same signs in rows of `width` for a matrix's input and 128 for its output, and the format's key.
    /// Applying it again only changes the widths.
    fn with_signs_in_rows(mut checkpoint: Checkpoint, width: fn(&str) -> usize) -> Checkpoint {
        use cuteafd_loader_io::formats::exl3_storage::{FITQ_FORMAT_KEY, FITQ_FORMAT_ROTATION};
        checkpoint.config["quantization_config"][FITQ_FORMAT_KEY] = serde_json::json!(FITQ_FORMAT_ROTATION);
        for tensor in &mut checkpoint.tensors {
            let r = match tensor.meta.name.rsplit_once('.') {
                Some((stem, "suh")) => width(stem), Some((_, "svh")) => 128, _ => continue };
            let features = tensor.meta.shape.iter().product::<usize>();
            tensor.meta.shape = vec![features / r, r];
        }
        checkpoint
    }

    fn trellis_programs(charges: &super::super::core_admission::CoreCharges) -> Vec<&String> {
        charges.programs.iter().filter(|n| n.starts_with("dense_trellis_k6_")).collect()
    }

    #[test]
    fn dense_core_codebook_resolves_mul1_and_mcg_to_distinct_programs() -> Result<()> {
        use super::super::core_admission::CoreCharges;
        use cuteafd_loader_io::formats::exl3_storage::Exl3Codebook;

        for bits in [6usize, 8] {
            let (cfg, mcg_ckpt) = codebook_checkpoint(bits, "mcg");
            let (_, mul1_ckpt) = codebook_checkpoint(bits, "mul1");
            let mcg_core = CoreInventory::from_checkpoint(&cfg, &mcg_ckpt)?;
            let mul1_core = CoreInventory::from_checkpoint(&cfg, &mul1_ckpt)?;

            assert!(!mcg_core.projections.is_empty());
            assert!(mcg_core.projections.values().all(|p| p.codebook == Exl3Codebook::Mcg && p.bits == bits));
            assert!(mul1_core.projections.values().all(|p| p.codebook == Exl3Codebook::Mul1 && p.bits == bits));

            let books = ["mcg", "mul1"];
            let dual_manifest = codebook_manifest(&cfg, &mcg_core, bits, &books, None)?;
            let mcg_only = codebook_manifest(&cfg, &mcg_core, bits, &books, Some("mcg"))?;
            let mul1_only = codebook_manifest(&cfg, &mcg_core, bits, &books, Some("mul1"))?;

            for ranks in [1usize, 2] {
                let mcg_charges = CoreCharges::from_package(&cfg, &mcg_core, cfg.layers, ranks, None,
                    4096, 1, 64, None, false, EXACT, &[188, 188], &dual_manifest)?;
                let mul1_charges = CoreCharges::from_package(&cfg, &mul1_core, cfg.layers, ranks, None,
                    4096, 1, 64, None, false, EXACT, &[188, 188], &dual_manifest)?;

                let mcg_trellis = trellis_programs(&mcg_charges);
                let mul1_trellis = trellis_programs(&mul1_charges);

                assert!(!mcg_trellis.is_empty() && !mul1_trellis.is_empty());
                assert!(mcg_trellis.iter().all(|n| n.ends_with(&format!("_k{bits}_mcg"))),
                    "MCG dense core must resolve only to mcg programs: {mcg_trellis:?}");
                assert!(mul1_trellis.iter().all(|n| n.ends_with(&format!("_k{bits}_mul1"))),
                    "MUL1 dense core must resolve only to mul1 programs: {mul1_trellis:?}");

                // Missing the checkpoint's own codebook must fail closed, never fall back to the other codebook.
                assert!(CoreCharges::from_package(&cfg, &mul1_core, cfg.layers, ranks, None,
                    4096, 1, 64, None, false, EXACT, &[188, 188], &mcg_only).is_err(),
                    "MUL1 dense core must refuse an MCG-only manifest");
                assert!(CoreCharges::from_package(&cfg, &mcg_core, cfg.layers, ranks, None,
                    4096, 1, 64, None, false, EXACT, &[188, 188], &mul1_only).is_err(),
                    "MCG dense core must refuse a MUL1-only manifest");
            }
        }
        Ok(())
    }

    /// A MUL1 body prefills on the shared MUL1 programs where the package states them: one owner per rank replaces the
    /// prefill slot's exact-chain scratch, split-input matrices leave their raw F32 partial in its result rows, and the
    /// programs join the loaded code. Without them the chain stays at 16 bits; `core:int8` without them is refused.
    #[test]
    fn mul1_bodies_prefill_on_the_shared_programs_where_the_package_has_them() -> Result<()> {
        use cuteafd_loader_placement::formats::mul1_prefill::{self, Output, Precision};
        use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
        use crate::families::glm5_flash::core_admission::CoreCharges;
        use cuteafd_loader_placement::plan::fitq_prefill::Request;
        for bits in [6usize, 8] {
            let (cfg, checkpoint) = codebook_checkpoint(bits, "mul1");
            let core = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
            let chain = codebook_manifest(&cfg, &core, bits, &["mul1"], None)?;
            let mut routed = chain.clone();
            let mut names = vec!["v41_h128_ingress_bf16".to_owned(), "v41_staged_ingress".into(), "v41_h128_quant_a8".into()];
            for side in [1, 2] {
                names.push(format!("v41_mul1_unpack_k{bits}_s{side}"));
                for output in ["bf16", "raw_f32"] {
                    names.push(format!("v41_prefill_unpacked_{output}"));
                    names.push(format!("v41_prefill_a16_k{bits}_s{side}_{output}"));
                    names.push(format!("v41_prefill_a8_k{bits}_s{side}_{output}"));
                }
            }
            routed["families"]["dense_trellis_k6"]["v41_programs"] = serde_json::json!(names);
            for ranks in [1usize, 2] {
                let charge = |manifest: &serde_json::Value, request: Request| CoreCharges::from_package(&cfg, &core,
                    cfg.layers, ranks, None, 4096, 1, 64, None, false, request.core_prefill(), &[188, 188], manifest);
                let (before, after) = (charge(&chain, Request::Auto)?, charge(&routed, Request::Auto)?);
                // Split across two GPUs only INT8 takes the shared programs.
                let a16 = if ranks == 1 { &after.ranks[..] } else { assert_eq!(after, before, "{bits} 2 RTX"); &[] };
                for (old, new) in before.ranks.iter().zip(a16) {
                    assert!(old.mul1_prefill.is_none() && old.prefill.is_some());
                    let owner = new.mul1_prefill.as_ref().expect("a MUL1 body prefills on the shared programs");
                    assert!(owner.precision == Precision::A16 && owner.capacity == 4096);
                    // The owner runs the shapes that route; the exact chain keeps the tall ones (o, down, q_a, kv_a).
                    assert!(owner.matrices.iter().all(|m| m.routes(Precision::A16)) && !owner.matrices.is_empty());
                    let tall = new.body.iter().any(|w| w.shape[1] > w.shape[0]);
                    assert_eq!(new.prefill.is_some(), tall, "{bits} {ranks} RTX");
                    assert_eq!((&new.decode, &new.stages, &new.target_head), (&old.decode, &old.stages, &old.target_head));
                    let split = new.body.iter().any(|w| w.side == TrellisSide::Input);
                    assert_eq!(split, ranks == 2, "{bits} {ranks} RTX");
                    let split_routes = new.body.iter().any(|w| w.side == TrellisSide::Input && w.shape[0] >= w.shape[1]);
                    assert_eq!(owner.matrices.iter().any(|m| m.output == Output::RawF32), split_routes);
                    assert_eq!(owner.bytes()?.iter().any(|(name, _)| *name == mul1_prefill::RESULT), split_routes);
                    assert_eq!(new.allocations.iter().sum::<u64>(), new.owned_bytes(cfg.hidden)?);

                }
                assert!(after.ranks[0].mul1_prefill.as_ref().is_none_or(|owner| owner.programs().iter()
                    .all(|name| after.programs.contains(&format!("dense_trellis_k6_{name}")))));
                assert!(!after.programs.iter().any(|name| name.contains("_a8_")), "A16 binds no INT8 program");
                let a8 = charge(&routed, "core:int8,rtx:exact".parse().map_err(anyhow::Error::msg)?)?;
                assert!(a8.ranks.iter().all(|rank| rank.mul1_prefill.as_ref().unwrap().precision == Precision::A8 && rank.prefill.is_none()),
                    "INT8 routes every matrix");
                // A slot whose matrices all route holds less than the exact chain's prefill scratch.
                for (old, new) in before.ranks.iter().zip(&a8.ranks) {
                    assert!(new.bytes(cfg.hidden)? < old.bytes(cfg.hidden)?, "{bits} {ranks} RTX: INT8 holds more than the chain");
                }
                assert!(a8.programs.iter().any(|name| name.starts_with("dense_trellis_k6_v41_prefill_a8_")));
                assert_eq!(charge(&routed, Request::Exact)?, after);
                let refused = format!("{:#}", charge(&chain, "core:int8".parse().map_err(anyhow::Error::msg)?).unwrap_err());
                assert!(refused.contains("no MUL1 A8 prefill programs"), "{refused}");
            }
        }
        Ok(())
    }

    #[test]
    fn dense_core_fitq_resolves_fitq_programs_and_leaves_mul1_admission_unchanged() -> Result<()> {
        use super::super::core_admission::CoreCharges;
        use cuteafd_loader_io::{formats::dense_trellis::TrellisSide, formats::exl3_storage::{core_width, Exl3Codebook, FITQ_Q4K6}};
        use cuteafd_loader_placement::{formats::trellis_core::CoreWeightLayout};

        for (key, code) in [(4usize, "fitq_t4"), (FITQ_Q4K6, "fitq_q4k6"), (8, "fitq_plain8")] {
            let bits = core_width(key);
            let (cfg, mul1_ckpt) = codebook_checkpoint(bits, "mul1");
            let (_, fitq_ckpt) = fitq_checkpoint(key);
            let mul1_core = CoreInventory::from_checkpoint(&cfg, &mul1_ckpt)?;
            let fitq_core = CoreInventory::from_checkpoint(&cfg, &fitq_ckpt)?;
            assert_eq!(fitq_core.projections.len(), mul1_core.projections.len());
            assert!(fitq_core.projections.values().all(|p| p.codebook.is_fitq() && p.bits == key
                && p.codebook.native_name(p.bits) == code));

            // Each FITQ shard owns its tiles plus the F16 row scales of its outputs; MUL1 bytes do not move.
            for (stem, fitq) in &fitq_core.projections {
                let mul1 = &mul1_core.projections[stem];
                for ranks in [1usize, 2] {
                    let extra = fitq.resident_bytes(ranks)? - mul1.resident_bytes(ranks)?;
                    let n = fitq.stored_outputs as u64;
                    assert_eq!(extra, match fitq.split { CoreSplit::Output => 2 * n / ranks as u64, _ => 2 * n }, "{stem}");
                }
                assert_eq!(fitq.residency().0 + fitq.residency().1,
                    mul1.residency().0 + mul1.residency().1 + 2 * fitq.stored_outputs as u64);
                let layout = CoreWeightLayout::new(fitq, TrellisSide::Output, 0, 1)?;
                let tiles = layout.shape[0] * layout.shape[1] * bits / 8;
                assert_eq!(layout.payload_bytes()?, tiles + 2 * layout.shape[0]);
                assert_eq!(layout.arena_tensors(stem)?[0], (format!("{stem}.trellis"), tiles + 2 * layout.shape[0]));
                assert_eq!(CoreWeightLayout::new(mul1, TrellisSide::Output, 0, 1)?.payload_bytes()?, tiles);
            }

            let books = ["mul1", code];
            let dual_manifest = codebook_manifest(&cfg, &mul1_core, bits, &books, None)?;
            let mul1_only = codebook_manifest(&cfg, &mul1_core, bits, &books, Some("mul1"))?;
            for ranks in [1usize, 2] {
                let fitq_charges = CoreCharges::from_package(&cfg, &fitq_core, cfg.layers, ranks, None,
                    4096, 1, 64, None, false, EXACT, &[188, 188], &dual_manifest)?;
                let fitq_trellis = trellis_programs(&fitq_charges);
                assert!(!fitq_trellis.is_empty()
                    && fitq_trellis.iter().all(|n| n.ends_with(&format!("_k{bits}_{code}"))),
                    "FITQ dense core must resolve only to {code} programs: {fitq_trellis:?}");
                // The MUL1 core selects the same programs whether or not FITQ programs are installed.
                let with_fitq = CoreCharges::from_package(&cfg, &mul1_core, cfg.layers, ranks, None,
                    4096, 1, 64, None, false, EXACT, &[188, 188], &dual_manifest)?;
                let without = CoreCharges::from_package(&cfg, &mul1_core, cfg.layers, ranks, None,
                    4096, 1, 64, None, false, EXACT, &[188, 188], &mul1_only)?;
                assert_eq!(with_fitq.programs, without.programs);
                assert!(trellis_programs(&with_fitq).iter().all(|n| n.ends_with(&format!("_k{bits}_mul1"))));
                // No FITQ programs: fail closed, never decode FITQ tiles with a MUL1 program.
                assert!(CoreCharges::from_package(&cfg, &fitq_core, cfg.layers, ranks, None,
                    4096, 1, 64, None, false, EXACT, &[188, 188], &mul1_only).is_err(),
                    "FITQ dense core must refuse a MUL1-only manifest");
            }
        }
        // Int8 prefill (the default): the FITQ body charges one A8 program per geometry as a
        // separate bundle and one "a8" prefill extent; decode slots, the exact chain (and its fused
        // sentinel) and MUL1 admission do not move. A package without A8 programs fails closed.
        // EXL3_PREFILL=exact: the exact FITQ core splits K at every prefill row (SparkInfer
        // 52f7efb5 wide prefill), so the prefill slot owns the partial for every row it writes;
        // int8 never runs that core at prefill and keeps the 129-row split bound (#491).
        for (key, code) in [(FITQ_Q4K6, "fitq_q4k6"), (8, "fitq_plain8")] {
            let bits = core_width(key);
            let (cfg, mul1_ckpt) = codebook_checkpoint(bits, "mul1");
            let (_, fitq_ckpt) = fitq_checkpoint(key);
            let mul1_core = CoreInventory::from_checkpoint(&cfg, &mul1_ckpt)?;
            let fitq_core = CoreInventory::from_checkpoint(&cfg, &fitq_ckpt)?;
            let plain = codebook_manifest(&cfg, &mul1_core, bits, &["mul1", code], None)?;
            let a8 = with_a8(plain.clone());
            let int8 = FITQ_INT8;
            for ranks in [1usize, 2] {
                let exact = CoreCharges::from_package(&cfg, &fitq_core, cfg.layers, ranks, None, 4096, 1, 64, None, false, EXACT, &[188, 188], &a8)?;
                assert_eq!(exact, CoreCharges::from_package(&cfg, &fitq_core, cfg.layers, ranks, None, 4096, 1, 64, None, false, EXACT, &[188, 188], &plain)?);
                let fast = CoreCharges::from_package(&cfg, &fitq_core, cfg.layers, ranks, None, 4096, 1, 64, None, false, int8, &[188, 188], &a8)?;
                let added = fast.programs.iter().filter(|n| !exact.programs.contains(n)).collect::<Vec<_>>();
                assert!(!added.is_empty() && added.iter().all(|n| n.ends_with(&format!("_k{bits}_{code}_a8"))), "{added:?}");
                assert_eq!(fast.programs.len(), exact.programs.len() + added.len());
                for (fast, exact) in fast.ranks.iter().zip(&exact.ranks) {
                    assert_eq!((&fast.decode, &fast.target_head, &fast.draft_head, &fast.stages),
                        (&exact.decode, &exact.target_head, &exact.draft_head, &exact.stages));
                    let (Some(prefill), Some(base)) = (&fast.prefill, &exact.prefill) else {
                        assert_eq!(fast.prefill, exact.prefill); continue;
                    };
                    let widest = fast.body.iter().map(|w| w.shape[1]).max().unwrap();
                    assert_eq!(prefill.extents.get("a8").copied(),
                        Some(cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(4096, widest)?));
                    // Split-K partial the slot's core writes for each body weight at 4096 rows.
                    let split = |exact_core: bool| fast.body.iter().map(|w| {
                        let rows = if exact_core { cuteafd_ffi::dense_trellis::trellis_partial_rows(code, bits, w.shape[1], 4096) }
                            else { cuteafd_ffi::dense_trellis::TRELLIS_PARTIAL_ROWS };
                        rows * w.shape[1].div_ceil(1024) * w.shape[0] * 4
                    }).max().unwrap();
                    assert!(split(true) > split(false));
                    assert_eq!(base.extents["partial"], split(true), "exact FITQ prefill owns every split row");
                    assert_eq!(prefill.extents["partial"], split(false), "A8 prefill never runs the exact core");
                    let mut without = prefill.clone();
                    without.extents.remove("a8");
                    without.extents.insert("partial", split(true));
                    assert_eq!(&without, base);
                    assert!(fast.decode.as_ref().is_none_or(|d| !d.extents.contains_key("a8")));
                }
                let error = CoreCharges::from_package(&cfg, &fitq_core, cfg.layers, ranks, None, 4096, 1, 64, None, false, int8, &[188, 188], &plain)
                    .unwrap_err();
                assert!(format!("{error:#}").contains("EXL3_PREFILL=exact"), "{error:#}");
                // Non-FITQ cores ignore the setting and keep the 129-row split bound.
                let mul1 = CoreCharges::from_package(&cfg, &mul1_core, cfg.layers, ranks, None, 4096, 1, 64, None, false, EXACT, &[188, 188], &plain)?;
                assert_eq!(CoreCharges::from_package(&cfg, &mul1_core, cfg.layers, ranks, None, 4096, 1, 64, None, false, int8, &[188, 188], &a8)?, mul1);
                for rank in mul1.ranks.iter().filter(|r| r.prefill.is_some()) {
                    assert_eq!(rank.prefill.as_ref().unwrap().extents["partial"], rank.body.iter()
                        .map(|w| 129 * w.shape[1].div_ceil(1024) * w.shape[0] * 4).max().unwrap());
                }
            }
        }
        // Refuse the retired t6 in the kernel manifest or the storage metadata.
        let (cfg, named) = fitq_checkpoint(FITQ_Q4K6);
        let core = CoreInventory::from_checkpoint(&cfg, &named)?;
        let t6_only = codebook_manifest(&cfg, &core, 6, &["fitq_t6"], None)?;
        assert!(CoreCharges::from_package(&cfg, &core, cfg.layers, 1, None, 4096, 1, 64, None, false, EXACT, &[188, 188], &t6_only).is_err());
        let mut mixed = named;
        let stem = core.projections.keys().next().unwrap();
        mixed.quantize_config.as_mut().unwrap()["tensor_storage"][stem]["codebook"] = "fitq_t6".into();
        let error = format!("{:#}", CoreInventory::from_checkpoint(&cfg, &mixed).unwrap_err());
        assert!(error.contains("fitq_t6"), "{error}");
        // A FITQ marker without its row scale, and a second marker, both fail closed.
        let (cfg, mut missing) = codebook_checkpoint(6, "fitq");
        missing.tensors.retain(|t| !t.meta.name.ends_with(".fitq_srow"));
        missing.weight_map.retain(|name, _| !name.ends_with(".fitq_srow"));
        assert!(format!("{:#}", CoreInventory::from_checkpoint(&cfg, &missing).unwrap_err()).contains("fitq_srow"));
        let (cfg, mut both) = codebook_checkpoint(6, "fitq");
        let mut markers = both.tensors.iter().filter(|t| t.meta.name.ends_with(".fitq")).cloned().collect::<Vec<_>>();
        for marker in &mut markers { marker.meta.name = marker.meta.name.replacen(".fitq", ".mul1", 1); }
        both.tensors.extend(markers);
        both.tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
        both.weight_map = both.tensors.iter().map(|t| (t.meta.name.clone(), t.shard.clone())).collect();
        assert!(format!("{:#}", CoreInventory::from_checkpoint(&cfg, &both).unwrap_err()).contains("multiple EXL3 codebook markers"));
        Ok(())
    }

    /// A GLM Flash FITQ K4 package (format 2) with a compact core of width key `key` in `root`, its signs in rows of
    /// `rotation` (128 without one), with its program kit and a DFlash drafter: `(PROGRAMS.json, drafter)`.
    fn write_fitq_package(root: &std::path::Path, key: usize, rotation: Option<fn(&str) -> usize>)
        -> Result<(std::path::PathBuf, std::path::PathBuf)> {
        use crate::plan::testing;
        use cuteafd_loader_io::formats::exl3_storage::{core_width, Exl3Codebook};
        use serde_json::json;

        let bits = core_width(key);
        let (cfg, mut checkpoint) = complete_fixture();
        checkpoint.config["quantization_config"]["codebook"] = json!("fitq");
        checkpoint.config["quantization_config"]["core_bits"] = json!(bits as f64);
        checkpoint.config["quantization_config"]["head_bits"] = json!(bits as f64);
        checkpoint.config["vision_config"] = json!({"depth":24,"hidden_size":1024,"intermediate_size":4096,
            "num_heads":16,"out_hidden_size":4096,"patch_size":14,"temporal_patch_size":2,"spatial_merge_size":2,
            "projection_intermediate_size":10240,"in_channels":3,"attention_bias":true,"hidden_act":"silu",
            "rms_norm_eps":1e-5,"swiglu_limit":10.0});

        // Restamp the dense core + head to FITQ K`bits` (`shape[2] = 16 * bits`) and routed experts
        // to FITQ K4 (`shape[2] = 64`), adding `fitq_srow` beside every `svh`.
        let mut row_scales = Vec::new();
        for tensor in &mut checkpoint.tensors {
            let is_routed_or_mtp = tensor.meta.name.contains(".mlp.experts.")
                || tensor.meta.name.starts_with(&format!("{PREFIX}45."));
            if tensor.meta.name.ends_with(".trellis") && !is_routed_or_mtp {
                tensor.meta.shape[2] = 16 * bits;
                tensor.meta.byte_length = tensor.meta.shape.iter().product::<usize>() as u64 * 2;
            } else if tensor.meta.name.ends_with(".mcg") {
                tensor.meta.name = tensor.meta.name.replacen(".mcg", ".fitq", 1);
            } else if tensor.meta.name.ends_with(".svh") {
                let mut scale = tensor.clone();
                scale.meta.name = scale.meta.name.replacen(".svh", ".fitq_srow", 1);
                row_scales.push(scale);
            }
        }
        checkpoint.tensors.extend(row_scales);
        checkpoint.tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
        checkpoint.weight_map = checkpoint.tensors.iter()
            .map(|t| (t.meta.name.clone(), t.shard.clone())).collect();

        let rotation: fn(&str) -> usize = rotation.unwrap_or(|_| 128);
        checkpoint = with_signs_in_rows(checkpoint, rotation);
        // The storage map beside the headers names each code, and each rotation the sign records state.
        let mut storage = serde_json::Map::new();
        for tensor in &checkpoint.tensors {
            let Some((stem, suffix @ ("trellis" | "suh" | "svh" | "fitq" | "fitq_srow"))) = tensor.meta.name.rsplit_once('.') else { continue };
            let entry = storage.entry(stem).or_insert_with(|| json!({"quant_format": "exl3", "stored_tensors": {}}));
            if suffix == "trellis" {
                let core = !stem.contains(".mlp.experts.") && !stem.starts_with(&format!("{PREFIX}45."));
                let key = if core { key } else { tensor.meta.shape[2] / 16 };
                entry["bits_per_weight"] = json!(core_width(key));
                entry["codebook"] = json!(Exl3Codebook::Fitq.native_name(key));
                entry["rotation"] = json!({"input": rotation(stem), "output": 128});
            }
            let dtype = match tensor.meta.dtype { DType::F16 => "float16", DType::I16 => "int16", _ => "int32" };
            entry["stored_tensors"][&tensor.meta.name] = json!({"torch_dtype": dtype, "shape": tensor.meta.shape});
        }
        checkpoint.config["quantization_config"].as_object_mut().unwrap().extend([("method".into(), json!("exl3")),
            ("out_scales".into(), json!("auto")), ("group_size".into(), json!(-1)), ("desc_act".into(), json!(false))]);
        let mut document = checkpoint.config["quantization_config"].clone();
        document["tensor_storage"] = storage.into();
        std::fs::write(root.join("quantize_config.json"), document.to_string())?;
        checkpoint.quantize_config = Some(document);

        let mut shards: BTreeMap<String, Vec<testing::Tensor>> = BTreeMap::new();
        for tensor in &checkpoint.tensors {
            let layer = tensor.meta.name.strip_prefix(PREFIX).and_then(|s| s.split_once('.')).map(|(l, _)| l).unwrap_or("shared");
            let dtype = match tensor.meta.dtype { DType::Bf16 => "BF16", DType::F32 => "F32", DType::F16 => "F16", DType::I16 => "I16", DType::I32 => "I32", _ => unreachable!() };
            shards.entry(format!("layer-{layer}.safetensors")).or_default().push((tensor.meta.name.clone(), dtype, tensor.meta.shape.clone()));
        }
        let mut weight_map = serde_json::Map::new();
        for (name, tensors) in shards {
            testing::write_safetensors(&root.join(&name), &tensors);
            for (tensor, ..) in tensors { weight_map.insert(tensor, json!(name)); }
        }
        std::fs::write(root.join("config.json"), checkpoint.config.to_string())?;
        std::fs::write(root.join("model.safetensors.index.json"), json!({"weight_map": weight_map}).to_string())?;

        let share = root.join("share");
        std::fs::create_dir_all(&share)?;
        let core_inv = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
        let mut manifest = with_a8(codebook_manifest(&cfg, &core_inv, bits, &[Exl3Codebook::Fitq.native_name(key)], None)?);
        if core_inv.projections.values().any(|p| p.rotation > 128) { manifest = with_wide_inputs(manifest); }
        let programs = manifest["programs"].as_array_mut().unwrap();
        for name in [
            "glmf_scored_index_topk_decode_m64", "glmf_dsa_candidate_merge",
            "glmf_lse_combine2", "glmf_paged_staging_gather_kv",
            "glmf_paged_staging_gather_index", "glmf_index_expand_owned",
            "glmf2_kda_commit_c", "glmf_index_producer_c_m64", "glmf_index_producer_c_m4096",
            "glmf_sparse_mla_partial_h0_s1_m64", "glmf_sparse_mla_partial_h32_s1_m64",
        ] {
            if !programs.iter().any(|p| p["name"].as_str() == Some(name)) {
                programs.push(json!({"name": name, "scratch_bytes_at_capacity": {"scratch": 4096}}));
            }
        }
        // Every build links the routed input mixes beside its expert wire programs.
        programs.push(json!({"name": cuteafd_loader_placement::input_mix_program(4096, 4096), "scratch_bytes_at_capacity": {}}));
        let manifest_path = share.join("PROGRAMS.json");
        std::fs::write(&manifest_path, manifest.to_string())?;

        // FITQ K4/K6 TP1+TP2 routed package with capacity-dependent scratch so `2752` vs `4096` differs visibly.
        for tp in [1usize, 2] {
            for capacity in cuteafd_loader_placement::placement::inventory::exl3_capacities(4096) {
                let dir = share.join(format!("exl3/exl3-glmf-k4q4k6-fitq/rtx-tp{tp}/m{capacity}"));
                std::fs::create_dir_all(&dir)?;
                std::fs::write(dir.join("v41_exl3.json"), json!({
                    "codebook": "fitq", "bits": [4, 1046], "hidden": 4096, "intermediate": 2048 / tp, "experts": 288,
                    "capacity": capacity, "input_format": "e4m3_k32", "trellis_lut": {"bytes": 32},
                    "buffers": {
                        "scratch": {"bytes": capacity * 64, "allocation": "scratch", "dtype": "f32", "zero_on_create": false},
                        "state": {"bytes": 256, "allocation": "state", "dtype": "i32", "zero_on_create": true}
                    }
                }).to_string())?;
            }
        }
        let draft = root.join("draft");
        std::fs::create_dir_all(&draft)?;
        std::fs::write(draft.join("config.json"), json!({"hidden_size":4096,"intermediate_size":12288,"num_hidden_layers":5,
            "num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"vocab_size":154880,
            "rms_norm_eps":1e-6,"sliding_window":2048,"rope_theta":10000.0,
            "dflash_config":{"target_layer_ids":[0,8,16,24,32],"conv_group_size":16,"selector_rank":256,"block_size":8,
                "conv_kernel_size":2,"mask_token_id":0,"selector_top_k":16}}).to_string())?;
        Ok((manifest_path, draft))
    }

    /// FITQ format 2 (#843) with Sparks: a package whose core and routed gate / up inputs rotate in 4096 and 512
    /// plans on one and two RTX beside 2 and 4 Sparks like the same package in rows of 128, with the same placement
    /// and the same planned bytes. The only new bytes are each routed layer's own mix signs, and a kit without the program that mixes is refused.
    #[test]
    fn dense_and_routed_fitq_wide_inputs_plan_beside_sparks() -> Result<()> {
        use crate::plan::testing;
        use cuteafd_loader_placement::{placement::OnboardSetting, plan::fitq_prefill::Request, V41Exl3Layer, INPUT_MIX_SIGNS};
        use cuteafd_loader_plan::plan::{layout::LayoutOptions, ExpertPlacement, MediaMode, PlanOptions};
        let roots = [tempfile::tempdir()?, tempfile::tempdir()?];
        let (mut inputs, mut arenas) = (Vec::new(), Vec::new());
        for (root, rotation) in roots.iter().zip([None, Some(wide_width as fn(&str) -> usize)]) {
            let wide = rotation.is_some();
            let kit = write_fitq_package(root.path(), 8, rotation)?;
            let input = testing::BudgetedPlanInput::open_with_families(root.path(), crate::FAMILIES)?;
            let catalog = input.expert_catalog()?;
            for (world, rank) in [(1, 0), (2, 1), (4, 3)] {
                let part = catalog.exl3_spark_residency(V41Exl3Layer::Backbone(3), world, rank)?;
                assert_eq!((part.input_rotation, part.buffers.iter().any(|b| b.name == INPUT_MIX_SIGNS)),
                    (if wide { 4096 } else { 128 }, wide), "TP{world} rank {rank}");
            }
            // Per routed layer and owner: the buffers' end inside the arena, and the whole pages the planner charges.
            let exl3 = catalog.exl3().unwrap();
            let layers = exl3.target_input_rotations().len();
            assert_eq!(layers, 42);
            let mut bytes = Vec::new();
            for layer in (3..3 + layers).map(V41Exl3Layer::Backbone) { for world in [1usize, 2, 4] { for rank in 0..world {
                let part = exl3.residency(layer, world, rank)?;
                let (offsets, arena) = part.device_arena_layout()?;
                assert_eq!(exl3.resident_arena_bytes(layer, world, rank, false)?, arena as u64);
                bytes.push((offsets.last().unwrap() + part.buffers.last().unwrap().bytes, arena));
            } } }
            arenas.push(bytes);
            inputs.push((input, kit));
        }
        // Every owner of a routed layer holds one more vector, 4096 signs of two bytes, which the arena's last 2 MiB page takes.
        for (flat, wide) in arenas[0].iter().zip(&arenas[1]) {
            assert_eq!((wide.0 - flat.0, wide.1), (8192, flat.1));
            assert_eq!(wide.1, wide.0.next_multiple_of(2 << 20));
        }
        let options = |rtx, sparks, onboard, policy, manifest: &std::path::Path, draft: &std::path::Path| PlanOptions {
            placement: ExpertPlacement::from_spark_ranks(sparks), vision: MediaMode::Off, audio: MediaMode::Off,
            layout: Some(LayoutOptions {
                rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; rtx], head_split: rtx == 2,
                host_memory: Some(testing::SimulatedHost::raptor().host_ram), workspace_manifest: Some(manifest.to_owned()),
                glmf_drafter_snapshot: Some(draft.to_owned()), onboard: Some(OnboardSetting::Layers(onboard)),
                fitq_prefill: policy, ..Default::default() }),
            ..Default::default() };
        let (input, (manifest, draft)) = &inputs[1];
        let mix = cuteafd_loader_placement::input_mix_program(4096, 4096);
        let mut kit: serde_json::Value = serde_json::from_slice(&std::fs::read(manifest)?)?;
        kit["programs"].as_array_mut().unwrap().retain(|program| program["name"] != mix);
        let without = manifest.with_file_name("PROGRAMS-without-mix.json");
        std::fs::write(&without, kit.to_string())?;
        for rtx in [1, 2] {
            let reason = match input.plan(&options(rtx, 2, 0, Request::Exact, &without, draft)) {
                Ok(report) => { assert!(!report.executable()); format!("{:?}", report.hints) }
                Err(error) => format!("{error:#}"),
            };
            assert!(reason.contains(&mix), "{rtx} RTX: {reason}");
        }
        for rtx in [1usize, 2] { for sparks in [1usize, 2, 4] { for onboard in [0usize, 12] { for policy in [Request::Exact, Request::Auto] {
            let mut plans = Vec::new();
            for (input, (manifest, draft)) in &inputs {
                let report = input.plan(&options(rtx, sparks, onboard, policy, manifest, draft))?;
                // GLM Flash's expert packages exist for 2 to 8 Sparks, in either format.
                assert_eq!(report.executable(), sparks > 1, "{rtx} RTX + {sparks} Sparks, onboard {onboard}, {policy:?}: {}",
                    cuteafd_loader_plan::plan::render(&report));
                if sparks == 1 { continue; }
                assert_eq!((report.onboard_layers, report.spark_expert_world()), (Some(onboard), sparks));
                let placement = report.solver_placement.as_ref().unwrap();
                assert!(placement.items.len() == rtx && placement.items.iter().all(|items| !items.is_empty()));
                plans.push((report.prefill_unit_rows, report.prefill_waves, placement.pool_tokens, format!("{:?}", placement.items),
                    placement.layers.iter().map(|l| format!("{:?}", l.experts)).collect::<Vec<_>>()));
            }
            // So both plans charge the same bytes for every item of every GPU.
            assert!(plans.windows(2).all(|p| p[0] == p[1]), "{rtx} RTX + {sparks} Sparks, onboard {onboard}, {policy:?}");
        } } } }
        Ok(())
    }

    /// Item #840: GLM 5.3 Flash FITQ K4 + K8-compact core on 2 RTX + 2 Sparks with
    /// `VISION=auto`, `AUDIO=auto`, `POOL_TOKENS=auto`, and `RTX_EXPERT_LAYERS` unset.
    /// All 42 routed layers fit on the 2 RTX GPUs (`spark_expert_world == 0`) while
    /// 1 Spark serves Vision (`spark_ranks == 1`). Planner must re-admit the full local
    /// geometry (`PREFILL_WAVES=1, PREFILL_ROWS=4096`), refuse explicit multi-wave pins
    /// by name, and preserve `PREFILL_WAVES=3` on `RTX_EXPERT_LAYERS=0` / `21` controls.
    #[test]
    fn glm5_flash_fitq_k8_two_rtx_two_sparks_840_re_admits_local_prefill_shape() -> Result<()> {
        use crate::plan::testing;
        use cuteafd_loader_placement::placement::{ExpertHome, OnboardSetting};
        use cuteafd_loader_plan::plan::{
            deployment::{DeploymentOptions, DeploymentSpec},
            encoder::EncoderKind,
            layout::LayoutOptions,
            ExpertPlacement, MediaMode, PlanOptions,
        };
        use serde_json::json;

        let root = tempfile::tempdir()?;
        let (manifest_path, draft) = write_fitq_package(root.path(), 8, None)?;
        let packages = manifest_path.with_file_name("exl3").join("exl3-glmf-k4q4k6-fitq");

        let input = testing::BudgetedPlanInput::open_with_families(root.path(), crate::FAMILIES)?;
        let base_layout = LayoutOptions {
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2],
            head_split: true,
            host_memory: Some(testing::SimulatedHost::raptor().host_ram),
            workspace_manifest: Some(manifest_path),
            glmf_drafter_snapshot: Some(draft),
            pool_tokens: None,
            onboard: None,
            ..Default::default()
        };
        let auto_opts = PlanOptions {
            placement: ExpertPlacement::Sparks { ranks: 2 },
            vision: MediaMode::Auto,
            audio: MediaMode::Auto,
            layout: Some(base_layout.clone()),
            ..Default::default()
        };
        let peers = vec!["spark0:19441".to_string(), "spark1:19441".to_string()];
        let deploy_opts = DeploymentOptions { rtx_gpus: 2, peers: peers.clone(), ..Default::default() };

        // This kit's expert packages have no int8 programs. A launch that asks for int8 is refused; it must not
        // run with every routed layer on the Sparks instead (#898).
        let asked = input.plan(&PlanOptions { layout: Some(LayoutOptions {
            fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request::Int8, ..base_layout.clone() }), ..auto_opts.clone() })?;
        assert!(!asked.executable() && format!("{:?}", asked.hints).contains(": EXL3_PREFILL=int8 needs int8 prefill programs"),
            "{}", cuteafd_loader_plan::plan::render(&asked));

        // So is the same request without a layout, which reads its own default one.
        for (request, refused) in [("auto", false), ("exact", false), ("int8", true)] {
            let report = input.plan(&PlanOptions { layout: None, fitq_prefill: request.parse().map_err(anyhow::Error::msg)?,
                inventory_workspace_manifest: base_layout.workspace_manifest.clone(), ..auto_opts.clone() })?;
            assert_eq!(format!("{:?}", report.hints).contains(": EXL3_PREFILL=int8 needs int8 prefill programs"), refused,
                "{request}: {}", cuteafd_loader_plan::plan::render(&report));
        }

        // With int8 programs for one prefill capacity only, the package is incomplete: `auto` refuses it too, as the
        // engine does. `exact`, which does not need them, places the routed layers on the RTX.
        let partial = packages.join("rtx-tp2/m256-a8");
        std::fs::create_dir(&partial)?;
        let mut a8: serde_json::Value = serde_json::from_slice(&std::fs::read(packages.join("rtx-tp2/m256/v41_exl3.json"))?)?;
        a8["activations"] = json!("a8");
        std::fs::write(partial.join("v41_exl3.json"), a8.to_string())?;
        for request in [cuteafd_loader_placement::plan::fitq_prefill::Request::Auto, cuteafd_loader_placement::plan::fitq_prefill::Request::Exact] {
            let report = input.plan(&PlanOptions { layout: Some(LayoutOptions { fitq_prefill: request, ..base_layout.clone() }),
                ..auto_opts.clone() })?;
            if request == cuteafd_loader_placement::plan::fitq_prefill::Request::Exact {
                assert!(report.executable() && report.onboard_layers == Some(42), "{}", cuteafd_loader_plan::plan::render(&report));
            } else {
                assert!(!report.executable() && format!("{:?}", report.hints).contains("EXL3_PREFILL=exact keeps A16"),
                    "{}", cuteafd_loader_plan::plan::render(&report));
            }
        }
        std::fs::remove_dir_all(&partial)?;

        // 1. Exact #840: 2 RTX + 2 Sparks, VISION=auto, RTX_EXPERT_LAYERS unset -> all 42 layers
        //    onboard onto RTX, Vision stays on Spark 0, prefill resolves to 1 x 4096.
        let report = input.plan(&auto_opts)?;
        assert!(report.executable(), "{}", cuteafd_loader_plan::plan::render(&report));
        assert_eq!(report.onboard_layers, Some(42));
        assert_eq!(report.spark_expert_world(), 0);
        assert!(report.solver_placement.as_ref().unwrap().layers.iter()
            .all(|layer| layer.experts != ExpertHome::Spark));
        assert_eq!(report.encoder.as_ref().map(|e| &e.kind), Some(&EncoderKind::Spark { rank: 0 }));
        assert_eq!(
            (report.prefill_unit_rows, report.prefill_waves, report.prefill_span_rows, report.prefill_transports),
            (Some(4096), Some(1), Some(4096), Some(0)),
            "exact #840 must re-admit 1 x 4096 local prefill: {}", cuteafd_loader_plan::plan::render(&report)
        );
        let deployment = DeploymentSpec::from_report(&report, &deploy_opts)?;
        assert_eq!((deployment.spark_expert_world, deployment.spark_ranks), (0, 1));
        assert!(deployment.peers.is_empty());
        assert_eq!((deployment.prefill_unit_rows, deployment.prefill_waves, deployment.prefill_span_rows), (4096, 1, 4096));
        assert_eq!(deployment.spark_roles.len(), 1);
        assert!(!deployment.spark_roles[0].experts && deployment.spark_roles[0].encoder.is_some());

        // Exact memory admission parity: auto all-onboarded matches explicit RTX_EXPERT_LAYERS=42
        // byte-for-byte, and RTX device items + KV pool match a direct 0-Spark local plan.
        let mut explicit_all_opts = auto_opts.clone();
        explicit_all_opts.layout.as_mut().unwrap().onboard = Some(OnboardSetting::Layers(42));
        let explicit_all = input.plan(&explicit_all_opts)?;
        assert!(explicit_all.executable(), "{}", cuteafd_loader_plan::plan::render(&explicit_all));
        assert_eq!((explicit_all.prefill_unit_rows, explicit_all.prefill_waves, explicit_all.prefill_span_rows),
            (Some(4096), Some(1), Some(4096)));
        assert_eq!(report.solver_placement.as_ref().unwrap().pool_tokens,
            explicit_all.solver_placement.as_ref().unwrap().pool_tokens);
        assert_eq!(report.solver_placement.as_ref().unwrap().items,
            explicit_all.solver_placement.as_ref().unwrap().items);
        assert_eq!(serde_json::to_value(&report.phase_ledger)?,
            serde_json::to_value(&explicit_all.phase_ledger)?);

        let local_no_vision = input.plan(&PlanOptions {
            placement: ExpertPlacement::Local,
            vision: MediaMode::Off,
            ..auto_opts.clone()
        })?;
        assert!(local_no_vision.executable(), "{}", cuteafd_loader_plan::plan::render(&local_no_vision));
        assert_eq!(report.solver_placement.as_ref().unwrap().pool_tokens,
            local_no_vision.solver_placement.as_ref().unwrap().pool_tokens);
        assert_eq!(report.solver_placement.as_ref().unwrap().items,
            local_no_vision.solver_placement.as_ref().unwrap().items);

        // VISION=off on 2 RTX + 2 Sparks with RTX_EXPERT_LAYERS unset also resolves 1 x 4096 and 0 Sparks.
        let vision_off = input.plan(&PlanOptions { vision: MediaMode::Off, ..auto_opts.clone() })?;
        assert!(vision_off.executable(), "{}", cuteafd_loader_plan::plan::render(&vision_off));
        assert_eq!((vision_off.onboard_layers, vision_off.spark_expert_world(), vision_off.prefill_waves, vision_off.prefill_unit_rows),
            (Some(42), 0, Some(1), Some(4096)));
        let vision_off_deploy = DeploymentSpec::from_report(&vision_off, &deploy_opts)?;
        assert_eq!((vision_off_deploy.spark_expert_world, vision_off_deploy.spark_ranks, vision_off_deploy.prefill_waves), (0, 0, 1));

        // 2. Auto + explicit PREFILL_WAVES=3 with Sparks is a feasible cell: shared admission
        //    retains remote Spark experts (`onboard_layers == 41`, `spark_expert_world == 2`).
        let mut auto_3w = auto_opts.clone();
        auto_3w.layout.as_mut().unwrap().prefill_lanes = 3;
        auto_3w.layout.as_mut().unwrap().prefill_waves = 3;
        let auto_3w_report = input.plan(&auto_3w)?;
        assert!(auto_3w_report.executable(), "auto+3w: {}", cuteafd_loader_plan::plan::render(&auto_3w_report));
        assert_eq!(auto_3w_report.onboard_layers, Some(41));
        assert_eq!(auto_3w_report.spark_expert_world(), 2);
        assert_eq!(
            (auto_3w_report.prefill_unit_rows, auto_3w_report.prefill_waves, auto_3w_report.prefill_span_rows, auto_3w_report.prefill_transports),
            (Some(2752), Some(3), Some(8256), Some(1))
        );

        // 3. Tight VRAM where all 42 layers do not fit locally falls back to Spark multi-wave.
        let mut tight = auto_opts.clone();
        tight.layout.as_mut().unwrap().rtx_bytes = vec![64 << 30; 2];
        let fallback = input.plan(&tight)?;
        assert!(fallback.executable(), "fallback: {}", cuteafd_loader_plan::plan::render(&fallback));
        assert!(fallback.onboard_layers.unwrap() < 42, "expected partial onboarding: {:?}", fallback.onboard_layers);
        assert_eq!(fallback.spark_expert_world(), 2);
        assert_eq!(
            (fallback.prefill_unit_rows, fallback.prefill_waves, fallback.prefill_span_rows),
            (Some(2752), Some(3), Some(8256))
        );

        // 4. Explicit infeasible overrides when spark_expert_world == 0: refused by name with cause & remedy.
        let mut bad_all = auto_opts.clone();
        bad_all.layout.as_mut().unwrap().onboard = Some(OnboardSetting::Layers(42));
        bad_all.layout.as_mut().unwrap().prefill_lanes = 3;
        bad_all.layout.as_mut().unwrap().prefill_waves = 3;
        let refused_all = input.plan(&bad_all)?;
        assert!(!refused_all.placement_supported && !refused_all.executable(), "{}", cuteafd_loader_plan::plan::render(&refused_all));
        assert!(
            refused_all.hints.iter().any(|h| h.what.contains("unsupported prefill shape: 3 waves")
                && h.what.contains("executor supports at most 1 waves x 4096 rows")
                && h.what.contains("all 42 routed layers are onboarded")
                && h.what.contains("spark_expert_world == 0")
                && h.how.contains("RTX_EXPERT_LAYERS") && h.how.contains("PREFILL_WAVES=1")),
            "explicit-all-onboard: expected cause+remedy refusal, got {:?}", refused_all.hints
        );

        let mut bad_local = auto_opts.clone();
        bad_local.placement = ExpertPlacement::Local;
        bad_local.vision = MediaMode::Off;
        bad_local.layout.as_mut().unwrap().prefill_lanes = 3;
        bad_local.layout.as_mut().unwrap().prefill_waves = 3;
        let refused_local = input.plan(&bad_local)?;
        assert!(!refused_local.placement_supported && !refused_local.executable(), "{}", cuteafd_loader_plan::plan::render(&refused_local));
        assert!(
            refused_local.hints.iter().any(|h| h.what.contains("unsupported prefill shape: 3 waves")
                && h.what.contains("executor supports at most 1 waves x 4096 rows")),
            "zero-sparks: expected named prefill capacity refusal, got {:?}", refused_local.hints
        );

        let mut bad_rows = auto_opts.clone();
        bad_rows.layout.as_mut().unwrap().prefill_rows = 5120;
        let refused_rows = input.plan(&bad_rows)?;
        assert!(!refused_rows.placement_supported && !refused_rows.executable());
        assert!(refused_rows.hints.iter().any(|h| h.what.contains("unsupported prefill shape")), "{:?}", refused_rows.hints);

        // When admission fails on insufficient VRAM, the real memory shortfall surfaces directly
        // without being masked by any fallback error (N3).
        let mut impossible = auto_opts.clone();
        impossible.layout.as_mut().unwrap().rtx_bytes = vec![1 << 30; 2];
        let refused_both = input.plan(&impossible)?;
        assert!(!refused_both.placement_supported && !refused_both.executable());
        assert!(refused_both.hints.iter().any(|h| h.what.contains("GLM Flash pool-first placement:")),
            "expected real memory refusal hint: {:?}", refused_both.hints);

        // 5. Controls: RTX_EXPERT_LAYERS=0 and RTX_EXPERT_LAYERS=21 retain spark_expert_world == 2 and 3 waves.
        for layers in [0usize, 21] {
            let mut control_opts = auto_opts.clone();
            control_opts.layout.as_mut().unwrap().onboard = Some(OnboardSetting::Layers(layers));
            let control = input.plan(&control_opts)?;
            assert!(control.executable(), "layers={layers}: {}", cuteafd_loader_plan::plan::render(&control));
            assert_eq!(control.onboard_layers, Some(layers), "layers={layers}");
            assert_eq!(control.spark_expert_world(), 2, "layers={layers}");
            assert_eq!(
                (control.prefill_unit_rows, control.prefill_waves, control.prefill_span_rows, control.prefill_transports),
                (Some(2752), Some(3), Some(8256), Some(1)),
                "layers={layers}: {}", cuteafd_loader_plan::plan::render(&control)
            );
            let control_deploy = DeploymentSpec::from_report(&control, &deploy_opts)?;
            assert_eq!((control_deploy.spark_expert_world, control_deploy.spark_ranks, control_deploy.peers.len()), (2, 2, 2));
            assert_eq!((control_deploy.prefill_unit_rows, control_deploy.prefill_waves, control_deploy.prefill_span_rows),
                (2752, 3, 8256));
        }
        Ok(())
    }

    /// The input rotation of a FITQ format 2 core matrix: the hidden state in one 4096-wide block, the
    /// 1536-wide `q_b_proj` input in 512, every input the second card splits in 128.
    fn wide_width(stem: &str) -> usize {
        match stem.rsplit('.').next().unwrap() { "o_proj" | "down_proj" => 128, "q_b_proj" => 512, _ => 4096 }
    }

    /// `manifest` plus a policy with each FITQ geometry's wide input (and fused and A8) programs.
    fn with_wide_inputs(mut manifest: serde_json::Value) -> serde_json::Value {
        use serde_json::json;
        let programs = manifest["programs"].as_array().unwrap().iter()
            .map(|p| (p["name"].as_str().unwrap().to_owned(), p.clone())).collect::<BTreeMap<_, _>>();
        let (mut policies, mut entries) = (Vec::new(), Vec::new());
        for policy in manifest["families"]["dense_trellis_k6"]["row_policies"].as_array().unwrap() {
            let rotation = match policy["input_features"].as_u64().unwrap() { 4096 => 4096, 1536 => 512, _ => continue };
            if policy["sharded_side"] != 1 || !policy["codebook"].as_str().unwrap().starts_with("fitq") { continue; }
            let mut wide = policy.clone();
            wide["rotation"] = json!(rotation);
            for key in ["shape", "native_input", "fused_program", "a8_program"] {
                let Some(name) = policy[key].as_str() else { continue };
                wide[key] = json!(format!("{name}_r{rotation}"));
                if key == "shape" { continue; }
                let mut program = programs[&format!("dense_trellis_k6_{name}")].clone();
                program["name"] = json!(format!("dense_trellis_k6_{name}_r{rotation}"));
                program["geometry"]["rotation"] = json!(rotation);
                entries.push(program);
            }
            policies.push(wide);
        }
        manifest["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap().extend(policies);
        manifest["programs"].as_array_mut().unwrap().extend(entries);
        manifest
    }

    /// FITQ format 2 (#843): every core matrix runs the input program of the width its signs state, on one and
    /// two RTX, exact and INT8; nothing else of the admission moves. A kit without those programs is refused,
    /// and so is a wide input the second card would split.
    #[test]
    fn dense_core_fitq_wide_inputs_admit_with_their_own_programs() -> Result<()> {
        use super::super::core_admission::CoreCharges;
        use cuteafd_loader_io::{formats::exl3_storage::{core_width, FITQ_Q4K6}};
        let int8 = FITQ_INT8;
        for (key, code, fused) in [(FITQ_Q4K6, "fitq_q4k6", false), (8, "fitq_plain8", false), (8, "fitq_plain8", true)] {
            let (cfg, flat) = fitq_checkpoint(key);
            let rotated = |width| with_signs_in_rows(fitq_checkpoint(key).1, width);
            let (narrow, wide) = (CoreInventory::from_checkpoint(&cfg, &flat)?,
                CoreInventory::from_checkpoint(&cfg, &rotated(wide_width))?);
            assert!(narrow.projections.values().all(|p| p.rotation == 128));
            assert!(wide.projections.iter().all(|(stem, p)| p.rotation == wide_width(stem)));
            let mut kit = with_a8(codebook_manifest(&cfg, &narrow, core_width(key), &[code], None)?);
            if fused { kit = with_fused(kit, cfg.vocab_size); }
            let wide_kit = with_wide_inputs(kit.clone());
            for (ranks, policy) in [(1usize, EXACT), (1, int8), (2, EXACT), (2, int8)] {
                let charge = |core: &CoreInventory, kit: &serde_json::Value|
                    CoreCharges::from_package(&cfg, core, cfg.layers, ranks, None, 4096, 1, 64, None, false, policy, &[188, 188], kit);
                let (base, got) = (charge(&narrow, &kit)?, charge(&wide, &wide_kit)?);
                // The wide kit changes nothing for 128-wide inputs, and the width changes no byte.
                assert_eq!(charge(&narrow, &wide_kit)?, base);
                assert_eq!(got.bytes(cfg.hidden)?, base.bytes(cfg.hidden)?, "{code} {ranks} RTX");
                let own = got.programs.iter().filter(|n| !base.programs.contains(n)).collect::<Vec<_>>();
                assert!(own.iter().all(|n| n.ends_with("_r4096") || n.ends_with("_r512")), "{own:?}");
                for rotation in ["_r4096", "_r512"] {
                    assert!(own.iter().any(|n| n.contains("input_k") && n.ends_with(rotation)), "{own:?}");
                    assert_eq!(own.iter().any(|n| n.ends_with(&format!("_a8{rotation}"))), policy == int8, "{own:?}");
                    assert_eq!(own.iter().any(|n| n.ends_with(&format!("_fused{rotation}"))), fused, "{own:?}");
                }
                // The LM head's fused program too, whose scratch the target head holds.
                let head = own.iter().any(|n| n.contains(&format!("_n{}_", cfg.vocab_size)) && n.ends_with("_fused_r4096"));
                assert_eq!((head, got.ranks[0].target_head.as_ref().unwrap().extents.contains_key("fused")), (fused, fused), "{own:?}");
                let error = format!("{:#}", charge(&wide, &kit).unwrap_err());
                assert!(error.contains("input rotation"), "{error}");
                // A program that rotates in another width than its policy states is refused before any weight loads.
                for kind in ["input_k4096_n", "_fused_r4096"].iter().take(1 + usize::from(fused)) {
                    let mut other = wide_kit.clone();
                    for program in other["programs"].as_array_mut().unwrap().iter_mut()
                        .filter(|p| p["name"].as_str().unwrap().contains(kind) && p["geometry"]["rotation"] == 4096) {
                        program["geometry"]["rotation"] = serde_json::json!(2048);
                    }
                    let error = format!("{:#}", charge(&wide, &other).unwrap_err());
                    assert!(error.contains("program input rotation differs from its row policy"), "{kind}: {error}");
                }
            }
            let split = CoreInventory::from_checkpoint(&cfg, &rotated(|stem|
                if stem.ends_with("down_proj") { 1024 } else { wide_width(stem) }))?;
            let error = format!("{:#}", CoreCharges::from_package(&cfg, &split, cfg.layers, 2, None, 4096, 1, 64, None, false,
                EXACT, &[188, 188], &wide_kit).unwrap_err());
            assert!(error.contains("would cut its 1024-wide rotation blocks"), "{error}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "reads the published GLM-5.3 Flash FITQp K4 snapshot"]
    fn published_fitqp_k4_keeps_its_native_core_and_expert_tiers() -> Result<()> {
        use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
        use cuteafd_loader_io::formats::exl3_storage::{Exl3Codebook, FITQ_SPLIT_TIERS, FITQ_Q4K6};
        use crate::plan::testing::BudgetedPlanInput;
        let root = std::path::PathBuf::from(std::env::var("HF_HOME")?)
            .join("hub/models--wrldsuksgo2mars--GLM-5.3-Flash-FITQp-K4-MC/snapshots/a89b9716f433f7df715f2a107cea2e9901468307");
        for (view, key) in [(CoreView::Original, None), (CoreView::K8Compact, Some(8)), (CoreView::K6Compact, Some(FITQ_Q4K6))] {
            let selected = CheckpointView::select(&root, view)?;
            let checkpoint = Checkpoint::open_view(&selected)?;
            let cfg = GlmNextConfig::from_hf(&checkpoint.config)?;
            let core = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
            assert_eq!(core.projections.is_empty(), key.is_none());
            for p in core.projections.values() {
                assert_eq!(Some(p.bits), key);
                assert_eq!(p.codebook, Exl3Codebook::Fitq);
            }
            let input = BudgetedPlanInput::open_view_with_families(&selected, crate::FAMILIES)?;
            let catalog = input.expert_catalog()?;
            let manifest = catalog.exl3().expect("FITQ routed experts");
            assert_eq!(manifest.decoder_tiers(), FITQ_SPLIT_TIERS);
            assert_eq!(manifest.codebook(), Exl3Codebook::Fitq);
        }
        Ok(())
    }
}
