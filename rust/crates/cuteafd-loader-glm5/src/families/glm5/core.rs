//! GLM's explicit header-native dense core contract. Routed experts and the
//! disabled native MTP stage are outside the coordinator core inventory.
use super::GlmDsaConfig;
use cuteafd_loader_placement::{formats::trellis_core::CoreContract, formats::trellis_core::read_projections};
use cuteafd_loader_placement::plan::Checkpoint;

// GLM MC targets bind header-selected K6/K8 programs; ML4 remains K6-only.
pub const NATIVE_CORE_WIDTHS: &[usize] = &[6, 8];
pub const ML4_CORE_WIDTHS: &[usize] = &[6];

fn core_widths(cfg: &GlmDsaConfig) -> &'static [usize] {
    if cfg.variant.is_glm() { NATIVE_CORE_WIDTHS } else { ML4_CORE_WIDTHS }
}
pub use cuteafd_loader_placement::{formats::trellis_core::CoreProjection, formats::trellis_core::CoreSplit, formats::trellis_core::ProjectionScratchLayout};
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;

use super::names::Operand as Op;

/// The K6 core operands of a layer and how each is split over two GPUs: the
/// q-LoRA / latent down projections whole, the query up (or direct query)
/// projection by output heads, the output projection by input heads, the FFN
/// gate/up by output and down by input.
fn core_operands(cfg: &GlmDsaConfig, layer: usize) -> Vec<(&'static str, Op, CoreSplit)> {
    let mut operands = vec![("q_a", Op::QA, CoreSplit::Whole), ("kv_a", Op::KvA, CoreSplit::Whole),
        ("q_b", Op::QB, CoreSplit::Output), ("o", Op::O, CoreSplit::Input), ("gate", Op::Gate, CoreSplit::Output),
        ("up", Op::Up, CoreSplit::Output), ("down", Op::Down, CoreSplit::Input)];
    // A direct-query variant's indexer query projection may ship in the K6 core
    // (replicated on every attention rank, like the GLM indexer's operands).
    if cfg.variant.ml4().is_some() && cfg.indexers[layer] == super::GlmIndexer::Full {
        operands.push(("index_q", Op::IndexQ, CoreSplit::Whole));
    }
    operands
}

/// The planner and reader refuse the same unsupported attention publication.
#[derive(Debug, thiserror::Error)]
#[error("{tensors:?}: unsupported attention format {found}; expected {expected}")]
pub struct UnsupportedAttentionFormat {
    pub tensors: Vec<String>,
    pub found: String,
    pub expected: &'static str,
}

/// Fused legacy programs bind one weight format for the entire group.
pub fn fused_bf16(group: &str, program: &str, names: &[String], native_bf16: bool,
    dtype: impl Fn(&str) -> Result<cuteafd_core::DType>) -> Result<bool> {
    use cuteafd_core::DType;
    let members = names.iter().map(|name| Ok((name, dtype(name)?))).collect::<Result<Vec<_>>>()?;
    if native_bf16 && members.iter().all(|(_, dtype)| *dtype == DType::Bf16) { return Ok(true); }
    ensure!(members.iter().all(|(_, dtype)| *dtype == DType::F8E4M3),
        "GLM {group} group {members:?} cannot use one native weight format; add a mixed BF16/FP8 {program} program");
    Ok(false)
}

/// Whether `layer`'s attention runs in stages (trellis or converted cores, and all of ML4's).
/// Otherwise GLM 5.3 uses a fused producer. Loading and [`check_record_writer`] both use this.
pub fn staged_attention(cfg: &GlmDsaConfig, layer: usize, inventory: &CoreInventory) -> bool {
    [Op::QA, Op::KvA, Op::QB, Op::O].into_iter().filter_map(|op| cfg.stem(layer, op)).all(|stem|
        inventory.get_weight(&stem).is_some() || inventory.native.contains_key(&stem))
}

/// Refuses records other than FP8 if GLM 5.3 would write them with its fused FP8-weight producer
/// (`glm_producer`). No GPU has run that producer's other exports, and only plain FP8 attention
/// weights, like zai-org/GLM-5.3's, use it. The plan, the launcher's early check, serve and
/// golden all call this. FP8 records always pass, and nothing is read for them.
pub fn check_record_writer(cfg: &GlmDsaConfig, checkpoint: &Checkpoint) -> Result<()> {
    if !cfg.variant.is_glm() || cfg.kv_cache == cuteafd_core::MlaKvLayout::Fp8 { return Ok(()); }
    let inventory = CoreInventory::from_checkpoint(cfg, checkpoint)?;
    for layer in 0..cfg.layers {
        if staged_attention(cfg, layer, &inventory) { continue; }
        let group = [Op::QA, Op::KvA, Op::QB, Op::KvB, Op::O].into_iter()
            .filter_map(|op| cfg.weight(layer, op)).collect::<Vec<_>>();
        let bf16 = fused_bf16("attention", "glm_producer / glm_o", &group, true, |name| Ok(checkpoint.header(name)
            .with_context(|| format!("missing {name} header"))?.dtype.clone()))?;
        ensure!(bf16, "GLM 5.3 checkpoint {} has FP8 attention weights, and {} KV isn't available with them yet: \
            use MLA_KV_CACHE=fp8", model_name(&checkpoint.snapshot), cfg.kv_cache);
    }
    Ok(())
}

/// [`check_record_writer`] for a launch's core view, for callers with no open checkpoint: the
/// launcher's early check, serve and golden. It reads only the coordinator's headers, and opens
/// nothing for ML4 or FP8 records. Callers refuse EXLR8 records first.
pub fn check_view_record_writer(cfg: &GlmDsaConfig, view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView) -> Result<()> {
    if !cfg.variant.is_glm() || cfg.kv_cache == cuteafd_core::MlaKvLayout::Fp8 { return Ok(()); }
    check_record_writer(cfg, &cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(crate::FAMILIES, view, false, false)?)
}

/// `org/model` from a Hugging Face snapshot path, else the path itself.
fn model_name(snapshot: &std::path::Path) -> String {
    snapshot.ancestors().find_map(|dir| {
        let (org, model) = dir.file_name()?.to_str()?.strip_prefix("models--")?.split_once("--")?;
        Some(format!("{org}/{model}"))
    }).unwrap_or_else(|| snapshot.display().to_string())
}

pub fn validate_attention_format(cfg: &GlmDsaConfig, layer: usize, inventory: &CoreInventory)
    -> std::result::Result<(), UnsupportedAttentionFormat> {
    if cfg.variant.is_glm() { return Ok(()); }
    for op in [Op::QA, Op::KvA, Op::QB, Op::O] {
        let Some(stem) = cfg.stem(layer, op) else { continue; };
        if inventory.projections.contains_key(&stem)
            || inventory.native.contains_key(&stem) {
            continue;
        }
        return Err(UnsupportedAttentionFormat {
            tensors: vec![format!("{stem}.weight")],
            found: "projection not validated as trellis or native BF16/E4M3".into(),
            expected: "trellis or native BF16/E4M3 with F32 block-128 FP8 scales",
        });
    }
    Ok(())
}

fn validate_exlr8_attention(cfg: &GlmDsaConfig,
    records: &[cuteafd_loader_placement::plan::exlr8::dense::DenseRecord],
    selection: &cuteafd_loader_placement::plan::exlr8::dense::DenseSelection) -> Result<()> {
    let backbone = selection.backbone(records, cfg.layers)?;
    for layer in 0..cfg.layers {
        for (leaf, expected) in [
            ("q_b_proj", [cfg.heads * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim), cfg.q_lora_rank]),
            ("o_proj", [cfg.hidden, cfg.heads * cfg.v_head_dim]),
        ] {
            let name = format!("{}.self_attn.{leaf}.weight", selection.layer_prefix(layer)?);
            let mut matches = backbone.iter().filter(|record| record.tensor == name);
            let record = matches.next().with_context(|| format!("{name}: missing native EXLR8 attention record"))?;
            ensure!(matches.next().is_none(), "{name}: duplicate native EXLR8 attention record");
            ensure!(record.shape == expected,
                "{name}: expected native EXLR8 attention {expected:?}, found {:?}", record.shape);
        }
    }
    Ok(())
}

/// Validate HF publication attention (including unused MTP) or EXLR8's selected
/// native backbone records. Physical EXLR8 owners remain in its NativePlan.
pub fn validate_native_attention(cfg: &GlmDsaConfig, checkpoint: &Checkpoint) -> Result<()> {
    use cuteafd_loader_placement::plan::checkpoint::ProjectionStorage;
    use cuteafd_core::DType;
    if !cfg.variant.is_glm() { return Ok(()); }
    let exlr8 = checkpoint.view.as_ref().is_none_or(|view| !view.mode().compact())
        && cuteafd_loader_placement::plan::exlr8::recognizes(&checkpoint.snapshot)?;
    if exlr8 {
        let records = cuteafd_loader_placement::plan::exlr8::dense::DenseRecord::inventory(&checkpoint.snapshot)?;
        let selection = cuteafd_loader_placement::plan::exlr8::dense::DenseSelection::from_hf(&checkpoint.config)?;
        return validate_exlr8_attention(cfg, &records, &selection);
    }
    let layers = cfg.layers.checked_add(cfg.mtp_layers).context("GLM publication layer overflow")?;
    for layer in 0..layers {
        for (leaf, expected) in [
            ("q_b_proj", vec![cfg.heads * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim), cfg.q_lora_rank]),
            ("o_proj", vec![cfg.hidden, cfg.heads * cfg.v_head_dim]),
        ] {
            let stem = format!("model.layers.{layer}.self_attn.{leaf}");
            if checkpoint.contains_tensor(&format!("{stem}.trellis")) { continue; }
            let projection = checkpoint.projection(&stem)?;
            let ProjectionStorage::Native { dtype, shape } = &projection.storage else {
                return Err(UnsupportedAttentionFormat { tensors: vec![stem], found: format!("{:?}", projection.storage),
                    expected: "native BF16/E4M3 attention" }.into());
            };
            ensure!(shape == &expected && matches!(dtype, DType::Bf16 | DType::F8E4M3),
                "{stem}: expected native BF16/E4M3 {expected:?}, found {dtype:?} {shape:?}");
            if *dtype == DType::F8E4M3 {
                if projection.tensors.iter().any(|tensor| tensor.meta.name == format!("{stem}.weight_scale"))
                    && !projection.tensors.iter().any(|tensor| tensor.meta.name.ends_with(".weight_scale_inv")
                        || tensor.meta.name.ends_with(".qscale_weight")) {
                    // Ordinary GLM landing expands ModelOpt's scalar without changing E4M3 bytes.
                    // Mixed trellis/native stages validate their stricter block-grid contract below.
                    let scale = projection.tensors.iter().find(|tensor|
                        tensor.meta.name == format!("{stem}.weight_scale")).unwrap();
                    ensure!(scale.meta.dtype == DType::F32 && scale.meta.byte_length == 4
                        && scale.meta.shape.iter().all(|&extent| extent == 1),
                        "{stem}.weight_scale: expected one FP32 value");
                } else {
                    cuteafd_loader_placement::formats::native_attention::fp8_scale(&projection, &stem)?;
                }
                if checkpoint.converts_to_fp8(&format!("{stem}.weight")) {
                    return Err(cuteafd_loader_placement::formats::native_attention::UnsupportedFp8Conversion {
                        tensor: format!("{stem}.weight"), found: "E4M3".into() }.into());
                }
            }
        }
    }
    Ok(())
}

pub fn split(cfg: &GlmDsaConfig, stem: &str) -> Option<CoreSplit> {
    if stem == cfg.head() { return Some(CoreSplit::Whole); }
    let layer = stem.strip_prefix(if cfg.variant.is_glm() { "model.layers." } else { "layers." })?
        .split_once('.')?.0.parse::<usize>().ok()?;
    if layer >= cfg.layers { return None; }
    core_operands(cfg, layer).into_iter()
        .find(|(_, op, _)| cfg.stem(layer, *op).as_deref() == Some(stem)).map(|(_, _, split)| split)
}

pub fn expected(cfg: &GlmDsaConfig) -> BTreeMap<String, Vec<usize>> {
    let mut shapes = BTreeMap::from([(format!("{}.weight", cfg.head()), vec![cfg.vocab_size, cfg.hidden])]);
    for layer in 0..cfg.layers {
        let q_head = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
        let inter = if layer < cfg.first_moe_layer { cfg.dense_intermediate } else { cfg.moe_intermediate * cfg.shared_experts };
        let q_in = if cfg.q_lora_rank > 0 { cfg.q_lora_rank } else { cfg.hidden };
        for (op, n, k) in [
            (Op::QA, cfg.q_lora_rank, cfg.hidden),
            (Op::KvA, cfg.kv_lora_rank + if cfg.rope(layer) { cfg.qk_rope_head_dim } else { 0 }, cfg.hidden),
            (Op::QB, cfg.heads * q_head, q_in),
            (Op::O, cfg.hidden, cfg.heads * cfg.v_head_dim),
            (Op::Gate, inter, cfg.hidden), (Op::Up, inter, cfg.hidden), (Op::Down, cfg.hidden, inter),
        ] {
            if let Some(name) = cfg.weight(layer, op) { shapes.insert(name, vec![n, k]); }
        }
        if cfg.variant.ml4().is_some() && cfg.indexers[layer] == super::GlmIndexer::Full {
            if let Some(name) = cfg.weight(layer, Op::IndexQ) {
                shapes.insert(name, vec![cfg.index_heads * cfg.index_head_dim, cfg.hidden]);
            }
        }
    }
    shapes
}

/// Serialized BF16 stage operands beside the shared projection arena. Retained
/// BF16 partials and their F32 sum live in row slots and outlive the producer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreStageLayout { pub extents: BTreeMap<&'static str, usize> }
impl CoreStageLayout {
    pub fn new(cfg: &GlmDsaConfig, rows: usize, ranks: usize, owned_attention: bool) -> Result<Self> {
        ensure!((1..=4096).contains(&rows) && matches!(ranks, 1 | 2), "GLM K6 stage geometry");
        let heads = cfg.heads / if owned_attention { 1 } else { ranks };
        let intermediate = cfg.dense_intermediate.max(cfg.moe_intermediate * cfg.shared_experts) / ranks;
        let bf16 = |width: usize| rows.checked_mul(width).and_then(|n| n.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("GLM K6 stage extent overflow"));
        // `qkv`: the packed [q_a | kv_a] rows (direct-query variants: kv_a alone);
        // `q`: the widest K6 output staged before its crop/pack (q_b or the
        // direct query, q_a, or the padded kv_a); a direct-query variant's indexer
        // also stages LayerNorm(x) there (hidden wide, over a head split's 32 heads).
        let direct = cfg.q_lora_rank == 0;
        let mut extents = BTreeMap::from([
            ("qkv", bf16(cfg.q_lora_rank + cfg.kv_lora_rank + cfg.qk_rope_head_dim)?),
            ("q", bf16((heads * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim))
                .max(cfg.q_lora_rank).max((cfg.kv_lora_rank + cfg.qk_rope_head_dim).next_multiple_of(128))
                .max(if direct { cfg.hidden } else { 0 }))?),
            ("gate", bf16(intermediate)?), ("up", bf16(intermediate)?),
            ("hidden", bf16(intermediate)?), ("values", bf16(heads * cfg.v_head_dim)?),
        ]);
        if direct {
            // The direct-query indexer: its query `wq_b(LayerNorm(x))` and `[wk | weights_proj](x)`.
            extents.insert("iq", bf16(cfg.index_heads * cfg.index_head_dim)?);
            extents.insert("kw", bf16(cfg.index_head_dim + cfg.index_heads)?);
        }
        Ok(Self { extents })
    }
    pub fn bytes(&self) -> Result<usize> {
        self.extents.values().try_fold(0usize, |total, &n| total.checked_add(n)
            .ok_or_else(|| anyhow::anyhow!("GLM K6 stage total overflow")))
    }
}

#[derive(Debug, Default, Clone)]
pub struct CoreInventory {
    pub projections: BTreeMap<String, CoreProjection>,
    pub native: BTreeMap<String, NativeProjection>,
}

pub use cuteafd_loader_placement::{formats::native_attention::NativeLayout, formats::native_attention::NativeProjection};

pub fn native_output(layout: &NativeLayout) -> cuteafd_ffi::draft_projection::ProjectionOutput {
    use cuteafd_ffi::draft_projection::ProjectionOutput;
    if layout.split == CoreSplit::Input && layout.ranks > 1
        && !layout.stem.contains("shared_experts.")
    {
        ProjectionOutput::F32
    } else {
        ProjectionOutput::Bf16
    }
}

/// Executable metadata-selected roles, with explicit block padding.
pub fn fp8_role(cfg: &GlmDsaConfig, name: &str) -> cuteafd_loader_placement::formats::native_attention::Fp8Role {
    use cuteafd_loader_placement::formats::native_attention::Fp8Role;
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    let supported = cfg.variant.is_glm() && split(cfg, stem).is_some();
    let role = if stem == cfg.head() { "vocabulary head" }
        else if stem.contains(".self_attn.") { "attention projection" } else { "FFN projection" };
    if stem == cfg.head() || (0..cfg.layers).any(|layer| cfg.stem(layer, Op::KvA).as_deref() == Some(stem)) {
        Fp8Role::padded(role, supported, 128)
    } else { Fp8Role::exact(role, supported) }
}

impl CoreInventory {
    pub fn from_checkpoint(cfg: &GlmDsaConfig, checkpoint: &Checkpoint) -> Result<Self> {
        validate_native_attention(cfg, checkpoint)?;
        let head = format!("{}.", cfg.head());
        let layers = if cfg.variant.is_glm() { "model.layers." } else { "layers." };
        let selected = |name: &str| name.starts_with(&head) || name.strip_prefix(layers)
            .and_then(|rest| rest.split_once('.'))
            .is_some_and(|(layer, leaf)| layer.parse::<usize>().is_ok_and(|layer| layer < cfg.layers)
                && !leaf.starts_with("experts.") && !leaf.contains(".experts."));
        // kv_a may store N128 padding (RoPE latent N576 -> N640).
        let kv_a: std::collections::BTreeSet<String> = (0..cfg.layers).filter_map(|l| cfg.stem(l, Op::KvA)).collect();
        checkpoint.validate_fp8_roles("GLM", |name| fp8_role(cfg, name))?;
        let projections = read_projections(checkpoint, &expected(cfg), selected,
            |stem| split(cfg, stem).map(|split| CoreContract { wide_inputs: false, family: if cfg.variant.is_glm() { "GLM 5.3" } else { "Mistral Large 4" }, widths: core_widths(cfg), split,
                view_varying: true, padded_outputs: kv_a.contains(stem) }))?;
        let mut inventory = Self { projections, native: BTreeMap::new() };
        let shapes = expected(cfg);
        for layer in 0..cfg.layers {
            let operands = core_operands(cfg, layer).into_iter()
                .filter(|(_,op,_)| matches!(op,Op::QA | Op::KvA | Op::QB | Op::O | Op::Gate | Op::Up | Op::Down))
                .filter_map(|(_, op, split)| cfg.stem(layer, op).map(|stem| (stem, op, split)))
                .collect::<Vec<_>>();
            let attention = |op| matches!(op, Op::QA | Op::KvA | Op::QB | Op::O);
            for (stem, op, split) in &operands {
                let staged = cfg.variant.ml4().is_some() || operands.iter().any(|(member, member_op, _)|
                    attention(*member_op) == attention(*op)
                        && (inventory.projections.contains_key(member)
                            || checkpoint.converts_to_fp8(&format!("{member}.weight"))));
                // Stage complete logical groups, retaining unselected members
                // as native BF16. Never turn a group flag into quant selection.
                if !staged { continue; }
                let split = *split;
                if inventory.projections.contains_key(stem) { continue; }
                let selected = checkpoint.projection(&stem)?;
                let cuteafd_loader_placement::plan::checkpoint::ProjectionStorage::Native { dtype, shape } = &selected.storage else { continue; };
                let expected = shapes.get(&format!("{stem}.weight")).context("GLM native shape")?;
                ensure!(shape == expected && matches!(dtype, cuteafd_core::DType::Bf16 | cuteafd_core::DType::F8E4M3),
                    "{stem}: native core requires BF16/E4M3 shape {expected:?}, found {dtype:?} {shape:?}");
                if *dtype == cuteafd_core::DType::F8E4M3 {
                    cuteafd_loader_placement::formats::native_attention::fp8_scale(&selected, &stem)?;
                    if checkpoint.converts_to_fp8(&format!("{stem}.weight")) {
                        return Err(cuteafd_loader_placement::formats::native_attention::UnsupportedFp8Conversion {
                            tensor: format!("{stem}.weight"), found: "E4M3".into() }.into());
                    }
                }
                let converted = checkpoint.converts_to_fp8(&format!("{stem}.weight"));
                let stored = if converted { fp8_role(cfg, &format!("{stem}.weight")).stored_shape([shape[0],shape[1]])? }
                    else { [shape[0],shape[1]] };
                inventory.native.insert(stem.clone(), NativeProjection { shape: stored, split,
                    fp8: *dtype == cuteafd_core::DType::F8E4M3 || converted });
            }
        }
        let head_name = format!("{}.weight", cfg.head());
        if checkpoint.converts_to_fp8(&head_name) {
            let selected = checkpoint.projection(cfg.head())?;
            let cuteafd_loader_placement::plan::checkpoint::ProjectionStorage::Native { dtype, shape } = &selected.storage
                else { anyhow::bail!("selected FP8 head is not native"); };
            ensure!(*dtype == cuteafd_core::DType::Bf16 && *shape == [cfg.vocab_size,cfg.hidden],
                "selected FP8 vocabulary header differs from logical head");
            inventory.native.insert(cfg.head().into(), NativeProjection {
                shape: fp8_role(cfg, &head_name).stored_shape([shape[0],shape[1]])?,
                fp8: true, split: CoreSplit::Whole });
        }
        inventory.validate_groups(cfg)?;
        Ok(inventory)
    }

    pub fn get_weight(&self, name: &str) -> Option<&CoreProjection> {
        self.projections.get(name.strip_suffix(".weight").unwrap_or(name))
    }

    /// Header-selected compressed owners for one layer. Whole attention follows
    /// its existing owner; FFNs keep the ordinary intermediate split.
    pub fn layer_weights(&self, cfg: &GlmDsaConfig, layer: usize, ranks: usize,
        owner: Option<u8>) -> Result<Vec<BTreeMap<&'static str, cuteafd_loader_placement::formats::trellis_core::CoreWeightLayout>>> {
        use cuteafd_loader_io::{formats::dense_trellis::TrellisSide};
        use cuteafd_loader_placement::{formats::trellis_core::CoreWeightLayout};
        ensure!(layer < cfg.layers && matches!(ranks, 1 | 2)
            && owner.is_none_or(|gpu| ranks == 2 && usize::from(gpu) < ranks),
            "GLM native core layer ownership");
        let mut layouts = (0..ranks).map(|_| BTreeMap::new()).collect::<Vec<_>>();
        for (key, op, _) in core_operands(cfg, layer) {
            let Some(projection) = cfg.stem(layer, op).and_then(|stem| self.get_weight(&stem)) else { continue; };
            let attention = matches!(op, Op::QA | Op::KvA | Op::QB | Op::O | Op::IndexQ);
            let world = if projection.split == CoreSplit::Whole || attention && owner.is_some() { 1 } else { ranks };
            let side = if projection.split == CoreSplit::Input && world > 1 { TrellisSide::Input }
                else { TrellisSide::Output };
            for (rank, layouts) in layouts.iter_mut().enumerate() {
                if attention && owner.is_some_and(|gpu| usize::from(gpu) != rank) { continue; }
                layouts.insert(key, CoreWeightLayout::new(projection, side,
                    if world == 1 { 0 } else { rank }, world)?);
            }
        }
        Ok(layouts)
    }

    pub fn layer_native(&self, cfg: &GlmDsaConfig, layer: usize, ranks: usize, owner: Option<u8>)
        -> Result<Vec<BTreeMap<&'static str, NativeLayout>>> {
        ensure!(layer < cfg.layers && matches!(ranks, 1 | 2)
            && owner.is_none_or(|gpu| ranks == 2 && usize::from(gpu) < ranks), "GLM native ownership");
        let mut layouts = vec![BTreeMap::new(); ranks];
        for (key, op, _) in core_operands(cfg, layer) {
            let Some(stem) = cfg.stem(layer, op) else { continue; };
            let Some(projection) = self.native.get(&stem) else { continue; };
            let attention = matches!(op, Op::QA | Op::KvA | Op::QB | Op::O | Op::IndexQ);
            let world = if attention && owner.is_some() || projection.split == CoreSplit::Whole { 1 } else { ranks };
            let [mut n, mut k] = projection.shape;
            match projection.split {
                CoreSplit::Input => { ensure!(k % world == 0, "{stem}: input split"); k /= world; }
                CoreSplit::Output => { ensure!(n % world == 0, "{stem}: output split"); n /= world; }
                CoreSplit::Whole => {}
            }
            ensure!(!projection.fp8 || n % 128 == 0 && k % 128 == 0, "{stem}: partial FP8 scale block");
            for (rank, layouts) in layouts.iter_mut().enumerate() {
                if attention && owner.is_some_and(|gpu| usize::from(gpu) != rank) { continue; }
                layouts.insert(key, NativeLayout { stem: stem.clone(), shape: [n, k], fp8: projection.fp8,
                    rank: if world == 1 { 0 } else { rank }, ranks: world, split: projection.split });
            }
        }
        Ok(layouts)
    }

    pub fn validate_groups(&self, cfg: &GlmDsaConfig) -> Result<()> {
        for layer in 0..cfg.layers {
            for (module, ops) in [("attention", &[Op::QA, Op::KvA, Op::QB, Op::O][..]),
                ("ffn", &[Op::Gate, Op::Up, Op::Down][..])] {
                let stems = ops.iter().filter_map(|op| cfg.stem(layer, *op)).collect::<Vec<_>>();
                let present = stems.iter().filter(|stem| self.projections.contains_key(*stem)).count();
                let complete = stems.iter().all(|stem| self.projections.contains_key(stem) || self.native.contains_key(stem));
                ensure!(present == 0 || present == stems.len() || module == "attention" && complete,
                    "GLM layer {layer} {module} has an incomplete staged operator group");
            }
        }
        Ok(())
    }

}

/// Native storage beside the existing GLM workspaces. Head scratch is never
/// merged into the serialized body arena: target and drafter retain owners.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreRankLayout {
    pub body: Vec<cuteafd_loader_placement::formats::trellis_core::CoreWeightLayout>,
    pub native: Vec<NativeLayout>,
    pub native_scratch: [usize; 2],
    pub attention_partial_bytes: usize,
    pub down_partial_bytes: usize,
    pub stages: Option<[CoreStageLayout; 2]>,
    pub decode: Option<ProjectionScratchLayout>,
    pub prefill: Option<ProjectionScratchLayout>,
    /// Decode and prefill target launches are serialized on the rank-0 stream.
    pub target_head: Option<ProjectionScratchLayout>,
    pub draft_head: Option<ProjectionScratchLayout>,
    /// Independent target/drafter scratch for the shared block-FP8 head executor.
    pub fp8_head_scratch: Option<usize>,
    pub fp8_draft_head_scratch: Option<usize>,
    pub retained_rows: usize,
    pub receive_suffix: usize,
}
impl CoreRankLayout {
    pub fn bytes(&self, hidden: usize) -> Result<u64> {
        let mut bytes = self.receive_suffix;
        let mut add = |n: usize| -> Result<()> {
            bytes = bytes.checked_add(n).context("GLM K6 allocation total overflow")?;
            Ok(())
        };
        for layout in self.decode.iter().chain(&self.prefill).chain(&self.target_head).chain(&self.draft_head) {
            add(layout.bytes()?)?;
        }
        if let Some(stages) = &self.stages { for stage in stages { add(stage.bytes()?)?; } }
        for bytes in self.native_scratch { add(bytes)?; }
        for bytes in self.fp8_head_scratch.iter().chain(&self.fp8_draft_head_scratch) { add(*bytes)?; }
        // Native attention keeps F32 partials; K6 down keeps its BF16 wire ABI.
        add(self.retained_rows.checked_mul(hidden).and_then(|n| n.checked_mul(self.attention_partial_bytes + self.down_partial_bytes + 4))
            .context("GLM K6 retained plane extent overflow")?)?;
        Ok(bytes as u64)
    }
}

/// ML4 stages for each GPU's head share; Context writes into the combined query.
pub fn ml4_split_programs(cfg: &GlmDsaConfig, context: bool) -> Result<Vec<String>> {
    ml4_split_programs_rows(cfg, context, crate::placement::families::glm5::DECODE_ROWS as usize)
}

pub fn ml4_split_programs_rows(cfg: &GlmDsaConfig, context: bool, decode_rows: usize) -> Result<Vec<String>> {
    let split = cfg.split_program_family().context("Mistral Large 4 head split family")?;
    let caps: &[&str] = if decode_rows > 64 { &["m64", "m128", "m4096"] } else { &["m64", "m4096"] };
    let mut names = Vec::new();
    for &cap in caps {
        names.push(format!("{split}_values_{cap}"));
        for tag in ["", "_nope"] {
            names.push(format!("{split}_query_scale{tag}_{cap}"));
            names.push(format!("{split}_absorb{tag}_{cap}"));
            if context { names.push(format!("{split}_absorb{tag}_context_{cap}")); }
        }
        if context { names.push(format!("{split}_query_scale_context_{cap}")); }
    }
    Ok(names)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreCharges {
    pub ranks: Vec<CoreRankLayout>,
    pub programs: Vec<String>,
    /// The variant's own program namespace (`ml4`) when it has one beside the
    /// neutral policies; GLM selects `glm`/`glm_stage` (None).
    pub family: Option<&'static str>,
}
impl CoreCharges {
    pub fn from_package(cfg: &GlmDsaConfig, core: &CoreInventory, layers: usize,
        ranks: usize, owners: Option<&[u8]>, unit: usize, slots: usize,
        draft_rows: Option<usize>, manifest: &serde_json::Value) -> Result<Self> {
        Self::from_package_rows(cfg, core, layers, ranks, owners,
            crate::placement::families::glm5::DECODE_ROWS as usize, unit, slots, draft_rows, manifest)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_package_rows(cfg: &GlmDsaConfig, core: &CoreInventory, layers: usize,
        ranks: usize, owners: Option<&[u8]>, decode_rows: usize, unit: usize, slots: usize,
        draft_rows: Option<usize>, manifest: &serde_json::Value) -> Result<Self> {
        use cuteafd_loader_io::{formats::dense_trellis::TrellisSide};
        use cuteafd_loader_placement::{formats::trellis_core::CoreWeightLayout};
        let decode_cap = crate::placement::families::glm5::decode_program_rows(decode_rows as u64) as usize;
        let stage_caps: &[&str] = if decode_cap > 64 { &["m64", "m128", "m4096"] } else { &["m64", "m4096"] };
        ensure!(layers > 0 && layers <= cfg.layers && matches!(ranks, 1 | 2)
            && (1..=crate::placement::families::glm5::WIDE_DECODE_ROWS as usize).contains(&decode_rows)
            && (1..=4096).contains(&unit) && (1..=4).contains(&slots)
            && owners.is_none_or(|o| ranks == 2 && o.len() == layers), "GLM K6 admission geometry");
        let span = usize::try_from(crate::placement::families::glm5::prefill_span(unit as u64, slots as u64))?;
        let mut bodies = vec![Vec::new(); ranks];
        let mut native = vec![Vec::new(); ranks];
        for layer in 0..layers {
            for (rank, weights) in core.layer_native(cfg, layer, ranks, owners.map(|o| o[layer]))?.into_iter().enumerate() {
                native[rank].extend(weights.into_values());
            }
            for (rank, weights) in core.layer_weights(cfg, layer, ranks, owners.map(|o| o[layer]))?.into_iter().enumerate() {
                bodies[rank].extend(weights.into_values());
            }
        }
        let head = core.get_weight(cfg.head()).map(|p| CoreWeightLayout::new(p, TrellisSide::Output, 0, 1)).transpose()?;
        let fp8_head = core.native.get(cfg.head());
        let mut programs = std::collections::BTreeSet::new();
        let mut geometries = std::collections::BTreeSet::new();
        let mut fused_geometries = std::collections::BTreeSet::new();
        for weight in bodies.iter().flatten().chain(head.iter()) {
            let side = if weight.side == TrellisSide::Input { 2 } else { 1 };
            let is_head = matches!(weight.stem.as_str(), "lm_head" | "output");
            let gkey = (weight.shape, side, weight.codebook.marker(), weight.bits, is_head);
            if geometries.insert(gkey) {
                let resolved = policy_programs(weight, manifest)?;
                if resolved.len() == 4 { fused_geometries.insert(gkey); }
                for name in resolved { programs.insert(name); }
            }
        }
        use cuteafd_loader_placement::{placement::planner::native_attention::NativeProgram, placement::planner::native_attention::NativePrograms};
        let native_manifest = (native.iter().any(|weights| !weights.is_empty()) || fp8_head.is_some())
            .then(|| cuteafd_loader_placement::placement::inventory::ProgramsManifest::from_manifest(manifest)).transpose()?;
        let fp8_head_scratch = fp8_head.map(|head| -> Result<usize> {
            let layout = NativeLayout { stem: cfg.head().into(), shape: head.shape, fp8:true,
                rank:0,ranks:1,split:CoreSplit::Whole };
            let selected = NativePrograms::resolve(&[NativeProgram { layout:&layout,
                output:cuteafd_ffi::draft_projection::ProjectionOutput::F32 }],64,native_manifest.as_ref())?;
            programs.extend(selected.programs);
            Ok(usize::try_from(selected.fp8_scratch_bytes)?)
        }).transpose()?;
        let mut native_scratch = vec![[0usize; 2]; ranks];
        for (rank, weights) in native.iter().enumerate() {
            let requests = weights.iter().map(|layout| NativeProgram { layout,
                output: native_output(layout) }).collect::<Vec<_>>();
            let decode_selected = NativePrograms::resolve_decode(&requests, decode_cap, native_manifest.as_ref())?;
            programs.extend(decode_selected.programs);
            native_scratch[rank][0] = usize::try_from(decode_selected.fp8_scratch_bytes)?;
            let prefill_selected = NativePrograms::resolve(&requests, unit, native_manifest.as_ref())?;
            programs.extend(prefill_selected.programs);
            native_scratch[rank][1] = usize::try_from(prefill_selected.fp8_scratch_bytes)?;
        }
        if (bodies.iter().any(|body| !body.is_empty()) || native.iter().any(|weights| !weights.is_empty())) && cfg.variant.ml4().is_some() {
            // Mistral Large 4's attention stages (export_b12x_dsv4_aot --geometry ml4).
            let entries = manifest["programs"].as_array().context("Mistral Large 4 stage program inventory")?;
            for &cap in stage_caps {
                let mut names = vec![format!("ml4_values_{cap}"), format!("ml4_index_query_scale_{cap}"),
                    format!("ml4_index_layer_norm_{cap}")];
                for tag in ["", "_nope"] {
                    for stage in ["query_scale", "rank_pack", "absorb", "index_post"] {
                        names.push(format!("ml4_{stage}{tag}_{cap}"));
                    }
                }
                for name in names {
                    ensure!(entries.iter().filter(|p| p["name"] == name).count() == 1, "Mistral Large 4 K6 requires {name}");
                    programs.insert(name);
                }
            }
            ensure!(entries.iter().filter(|p| p["name"] == "ml4_index_kw").count() == 1,
                "Mistral Large 4 K6 requires ml4_index_kw");
            programs.insert("ml4_index_kw".to_string());
            // An indexer wq_b kept in its shipped FP8 block-128 form runs the
            // native FP8 projection (the checkpoint's tensor_storage decides).
            let fp8_index_q = (0..layers).any(|layer| cfg.indexers[layer] == super::GlmIndexer::Full
                && cfg.stem(layer, Op::IndexQ).is_some_and(|stem| core.get_weight(&stem).is_none()));
            if fp8_index_q {
                for &cap in stage_caps {
                    let name = format!("ml4_index_q_{cap}");
                    ensure!(entries.iter().filter(|p| p["name"] == name).count() == 1,
                        "Mistral Large 4 with an FP8 indexer wq_b requires {name}");
                    programs.insert(name);
                }
            }
            for inter in [cfg.dense_intermediate / ranks, cfg.moe_intermediate * cfg.shared_experts / ranks] {
                let name = format!("ml4_swiglu_i{inter}");
                ensure!(entries.iter().filter(|p| p["name"] == name).count() == 1, "Mistral Large 4 K6 requires {name}");
                programs.insert(name);
            }
            // A head split (heads or context placement) runs each GPU's 32-head share
            // (`ml42_*`); context also writes the share into the combined query (`_context`).
            if ranks == 2 && owners.is_none() {
                let context = crate::placement::families::glm5::context_programs_rows(cfg,
                    entries.iter().filter_map(|p| p["name"].as_str()),
                    |name| entries.iter().any(|p| p["name"] == name).then_some(0),
                    decode_cap as u64).is_some();
                for name in ml4_split_programs_rows(cfg, context, decode_cap)? {
                    ensure!(entries.iter().filter(|p| p["name"] == name).count() == 1,
                        "Mistral Large 4 head split requires {name}");
                    programs.insert(name);
                }
            }
        } else if bodies.iter().any(|body| !body.is_empty()) || native.iter().any(|weights| !weights.is_empty()) {
            let entries = manifest["programs"].as_array().context("GLM K6 stage program inventory")?;
            for prefix in if owners.is_some() { vec!["glm", "glm2"] }
                else if ranks == 2 { vec!["glm2"] } else { vec!["glm"] } {
                for inter in [cfg.dense_intermediate / ranks, cfg.moe_intermediate * cfg.shared_experts / ranks] {
                    let name = format!("{prefix}_stage_swiglu_i{inter}");
                    // Whole-attention stages still use the split FFN namespace.
                    if prefix == "glm" && ranks == 2 { continue; }
                    ensure!(entries.iter().filter(|p| p["name"] == name).count() == 1, "GLM K6 requires {name}");
                }
                let context = prefix == "glm2" && owners.is_none()
                    && crate::placement::families::glm5::context_programs_rows(cfg,
                        entries.iter().filter_map(|p| p["name"].as_str()),
                        |name| entries.iter().any(|p| p["name"] == name).then_some(0),
                        decode_cap as u64).is_some();
                for &cap in stage_caps {
                    for stage in ["rank_pack", "absorb_bf16", "query_rope", "values_bf16"].into_iter()
                        .chain(context.then_some("absorb_bf16_context"))
                        .chain(context.then_some("query_rope_context")) {
                        let name = format!("{prefix}_stage_{stage}_{cap}");
                        ensure!(entries.iter().filter(|p| p["name"] == name).count() == 1, "GLM K6 requires {name}");
                    }
                }
            }
        }
        let attention_partial_bytes = if native.iter().flatten().any(|w|
            w.split == CoreSplit::Input && w.ranks > 1) { 4 } else { 2 };
        let down_partial_bytes = if native.iter().flatten().any(|w|
            (w.stem.ends_with(".w2") || w.stem.ends_with(".down_proj"))
                && !w.stem.contains("shared_experts.")
                && w.split == CoreSplit::Input && w.ranks > 1) { 4 } else { 2 };
        let split = bodies.iter().flatten().any(|w| w.side == TrellisSide::Input)
            || attention_partial_bytes == 4;
        let has_fused = |weight: &CoreWeightLayout| {
            let side = if weight.side == TrellisSide::Input { 2 } else { 1 };
            let is_head = matches!(weight.stem.as_str(), "lm_head" | "output");
            fused_geometries.contains(&(weight.shape, side, weight.codebook.marker(), weight.bits, is_head))
        };
        let scratch = |body: &[CoreWeightLayout], rows| -> Result<Option<ProjectionScratchLayout>> {
            let mut result: Option<ProjectionScratchLayout> = None;
            for weight in body {
                let layout = ProjectionScratchLayout::new_with_fused(weight.shape[1], weight.shape[0], rows, has_fused(weight))?;
                if let Some(result) = &mut result { result.merge(&layout)?; } else { result = Some(layout); }
            }
            Ok(result)
        };
        let head_scratch = |rows| head.as_ref().map(|head|
            ProjectionScratchLayout::new_with_fused(head.shape[1], head.shape[0], rows, has_fused(head))).transpose();
        let mut layouts = Vec::new();
        for (rank, body) in bodies.into_iter().enumerate() {
            let active = !body.is_empty() || !native[rank].is_empty();
            let stages = if !active { None } else {
                Some([CoreStageLayout::new(cfg, decode_rows, ranks, owners.is_some())?,
                    CoreStageLayout::new(cfg, unit, ranks, owners.is_some())?])
            };
            let target_head = if rank == 0 { head_scratch(decode_rows)? } else { None };
            let draft_head = if rank == 0 { draft_rows.map(head_scratch).transpose()?.flatten() } else { None };
            layouts.push(CoreRankLayout {
                decode: scratch(&body, decode_rows)?, prefill: scratch(&body, unit)?, stages,
                retained_rows: if !active { 0 } else { decode_rows.checked_add(span).context("GLM K6 row span")? },
                receive_suffix: if ranks == 2 && split { 4usize.checked_mul(slots)
                    .and_then(|n| n.checked_mul(unit.max(decode_rows))).and_then(|n| n.checked_mul(cfg.hidden))
                    .and_then(|n| n.checked_mul(attention_partial_bytes)).context("GLM K6 receive suffix overflow")? } else { 0 },
                native: native[rank].clone(), native_scratch: native_scratch[rank], attention_partial_bytes,
                fp8_head_scratch: if rank == 0 { fp8_head_scratch } else { None },
                fp8_draft_head_scratch: if rank == 0 && draft_rows.is_some() { fp8_head_scratch } else { None },
                body, target_head, draft_head, down_partial_bytes,
            });
        }
        let result = Self { ranks: layouts, programs: programs.into_iter().collect(),
            family: (!cfg.variant.is_glm()).then(|| cfg.program_family()) };
        result.bytes(cfg.hidden)?;
        Ok(result)
    }
    pub fn bytes(&self, hidden: usize) -> Result<Vec<u64>> {
        self.ranks.iter().map(|rank| rank.bytes(hidden)).collect()
    }
    /// Native GLM explicitly selects its BF16 stages. Add only the neutral
    /// policies actually selected by the checkpoint, not every Kimi export.
    pub fn program_set(&self, manifest: &serde_json::Value, split: bool) -> cuteafd_loader_placement::placement::ProgramSet {
        let mut set = match self.family {
            Some(family) => cuteafd_loader_placement::placement::ProgramSet::from_manifest(manifest, &[family]),
            None => super::DensePrograms::Trellis.program_set(manifest, split),
        };
        set.names.extend(self.programs.iter().cloned());
        set.names.sort(); set.names.dedup();
        set
    }
}

fn policy_programs(weight: &cuteafd_loader_placement::formats::trellis_core::CoreWeightLayout,
    manifest: &serde_json::Value) -> Result<Vec<String>> {
    use cuteafd_ffi::dense_trellis::{validate_package_geometry_bits, TrellisDType};
    let book = weight.codebook.marker();
    let side = if weight.side == cuteafd_loader_io::formats::dense_trellis::TrellisSide::Input { 2 } else { 1 };
    validate_package_geometry_bits(manifest, weight.shape[1], weight.shape[0], side, weight.bits, book, 4096,
        // The vocabulary head (GLM `lm_head`, Mistral `output`) produces F32 logits.
        if matches!(weight.stem.as_str(), "lm_head" | "output") { TrellisDType::F32 } else { TrellisDType::Bf16 })
        .with_context(|| format!("{}: GLM native K6 package", weight.stem))
}

#[cfg(test)]
mod tests {
    /// Every stage a direct-query variant's step writes is admitted at its widest: under a head
    /// split ML4's 32 heads x 128 (4096) are narrower than the indexer's LayerNorm(x) (6144), and
    /// its indexer query and [wk | weights_proj] have K6 stages of their own. GLM's are unchanged.
    #[test]
    fn direct_query_stages_cover_the_indexer_layer_norm_and_its_outputs() {
        let ml4 = GlmDsaConfig::from_hf(&crate::families::mistral_large4::config::tests::official()).unwrap();
        for (ranks, owned) in [(1, false), (2, false), (2, true)] {
            let stage = CoreStageLayout::new(&ml4, 64, ranks, owned).unwrap();
            assert!(stage.extents["q"] >= 64 * ml4.hidden * 2, "{ranks} {owned}");
            assert_eq!(stage.extents["iq"], 64 * ml4.index_heads * ml4.index_head_dim * 2);
            assert_eq!(stage.extents["kw"], 64 * (ml4.index_head_dim + ml4.index_heads) * 2);
        }
        let glm = GlmDsaConfig::from_hf(&crate::plan::testing::glm5_config()).unwrap();
        for (ranks, owned) in [(1, false), (2, false), (2, true)] {
            let stage = CoreStageLayout::new(&glm, 64, ranks, owned).unwrap();
            let heads = glm.heads / if owned { 1 } else { ranks };
            assert_eq!(stage.extents["q"], 64 * 2 * (heads * (glm.qk_nope_head_dim + glm.qk_rope_head_dim))
                .max(glm.q_lora_rank).max((glm.kv_lora_rank + glm.qk_rope_head_dim).next_multiple_of(128)));
            assert!(!stage.extents.contains_key("iq") && !stage.extents.contains_key("kw"));
        }
    }

    use super::*;

    fn checkpoint(cfg: &GlmDsaConfig) -> cuteafd_loader_placement::plan::Checkpoint {
        use cuteafd_loader_placement::{plan::checkpoint::Checkpoint, plan::checkpoint::CheckpointTensor};
        use cuteafd_loader_io::SafetensorsTensorMetadata;
        use cuteafd_core::DType;
        let mut tensors=Vec::new();
        for (name,shape) in expected(cfg) {
            let stem=name.strip_suffix(".weight").unwrap();
            let n=if split(cfg, stem).is_some() && (0..cfg.layers).any(|layer| cfg.stem(layer, Op::KvA).as_deref() == Some(stem)) {
                shape[0].next_multiple_of(128)
            } else {shape[0]};
            let k=shape[1];
            for (suffix,dtype,shape,width) in [("trellis",DType::I16,vec![k/16,n/16,96],2),
                ("suh",DType::F16,vec![k],2),("svh",DType::F16,vec![n],2),("mcg",DType::I32,vec![1],4)] {
                tensors.push(CheckpointTensor {shard:"model.safetensors".into(),meta:SafetensorsTensorMetadata {
                    name:format!("{stem}.{suffix}"),dtype,byte_offset:0,
                    byte_length:width*shape.iter().product::<usize>() as u64,shape}});
            }
        }
        for (name, dtype, shape) in crate::plan::testing::glm5_tensors(|_, _, _| Vec::new()) {
            let stem = name.strip_suffix(".weight");
            if stem.is_some_and(|stem| split(cfg, stem).is_some()) || name.contains("scale") { continue; }
            let dtype = if dtype == "F32" { DType::F32 } else { DType::Bf16 };
            let width = if dtype == DType::F32 { 4 } else { 2 };
            tensors.push(CheckpointTensor { shard: "model.safetensors".into(), meta: SafetensorsTensorMetadata {
                name, dtype, byte_offset: 0, byte_length: width * shape.iter().product::<usize>() as u64, shape } });
        }
        let mut config = crate::plan::testing::glm5_config();
        config["vocab_size"] = serde_json::json!(cfg.vocab_size);
        Checkpoint {view: None, snapshot:Default::default(),config,quantize_config:None,
            weight_map:tensors.iter().map(|t|(t.meta.name.clone(),t.shard.clone())).collect(),tensors,
            missing_shards:Vec::new(),shard_bytes:0}
    }

    #[test]
    fn native_program_selection_preserves_glm_output_and_scratch_contracts() -> Result<()> {
        use cuteafd_loader_placement::{placement::planner::native_attention::NativeProgram, placement::planner::native_attention::NativePrograms};
        use cuteafd_ffi::draft_projection::ProjectionOutput;
        for fp8 in [false, true] {
            for (split, ranks, output) in [
                (CoreSplit::Whole, 1, ProjectionOutput::Bf16),
                (CoreSplit::Output, 2, ProjectionOutput::Bf16),
                (CoreSplit::Input, 2, ProjectionOutput::F32),
            ] {
                let layout = NativeLayout { stem: "model.layers.0.self_attn.o_proj".into(),
                    shape: [6144, 8192], fp8, rank: 0, ranks, split };
                assert_eq!(native_output(&layout), output);
                let request = [NativeProgram { layout: &layout, output: native_output(&layout) }];
                for rows in [1, 4, 8, 16, 64, 128, 2048] {
                    let selected = NativePrograms::resolve(&request, rows, None)?;
                    let expected = if fp8 {
                        let stage = if rows <= 64 { 64 } else { 4096 };
                        format!("native_attention_n6144_k8192_m{stage}{}",
                            if output == ProjectionOutput::F32 { "_f32" } else { "" })
                    } else { output.program_name(8192, 6144) };
                    assert_eq!(selected.programs, [expected]);
                    assert_eq!(selected.fp8_scratch_bytes, if fp8 { 256 } else { 0 });
                }
            }
            for stem in ["model.layers.3.mlp.shared_experts.down_proj", "layers.3.shared_experts.w2"] {
                let layout = NativeLayout { stem: stem.into(),
                    shape: [6144, 1024], fp8, rank: 0, ranks: 2, split: CoreSplit::Input };
                assert_eq!(native_output(&layout), ProjectionOutput::Bf16);
            }
        }
        Ok(())
    }

    #[test]
    fn fp8_body_selection_preserves_unselected_group_members_and_keep_roles() -> Result<()> {
        use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
        use crate::plan::testing;
        let mut config = testing::glm5_config();
        config["vocab_size"] = serde_json::json!(128);
        config["quantization_config"] = testing::exl3_compact(4);
        let cfg = GlmDsaConfig::from_hf(&config)?;
        let shapes = expected(&cfg);
        let mut tensors = testing::glm5_tensors(|stem,n,k| testing::exl3(stem,n,k,4));
        tensors.retain(|(name,_,_)| !name.ends_with("weight_scale_inv"));
        for (name, dtype, shape) in &mut tensors {
            if *dtype == "F8_E4M3" { *dtype = "BF16"; }
            if name == "lm_head.weight" || name == "model.embed_tokens.weight" { shape[0] = 128; }
        }
        for selected in [vec![Op::KvA], vec![Op::Gate], vec![Op::Gate,Op::Up,Op::Down]] {
            let selected = selected.iter().map(|op| {
                let name = cfg.weight(0,*op).unwrap(); (name.clone(), shapes[&name].clone())
            }).collect::<BTreeMap<_,_>>();
            let dir = tempfile::tempdir()?;
            testing::write_mc_snapshot(dir.path(),&config,&tensors,&selected);
            let cp = Checkpoint::open_view(&CheckpointView::select(dir.path(),CoreView::Fp8Compact)?)?;
            let core = CoreInventory::from_checkpoint(&cfg,&cp)?;
            for (stem, projection) in &core.native {
                assert_eq!(projection.fp8,selected.contains_key(&format!("{stem}.weight")),"{stem}");
            }
            for op in [Op::KvB,Op::IndexQ,Op::IndexK,Op::IndexWeights] {
                let stem = cfg.stem(0,op).unwrap();
                assert!(!core.native.contains_key(&stem));
                assert!(!cp.converts_to_fp8(&format!("{stem}.weight")));
                assert_eq!(cp.header(&format!("{stem}.weight")).unwrap().dtype,cuteafd_core::DType::Bf16);
            }
            if selected.contains_key(&cfg.weight(0,Op::KvA).unwrap()) {
                assert_eq!(core.native[&cfg.stem(0,Op::KvA).unwrap()].shape,[640,6144]);
                assert_eq!(core.native.len(),4);
            } else { assert_eq!(core.native.len(),3); }
            for ranks in [1,2] {
                let owners = core.layer_native(&cfg,0,ranks,None)?;
                for rank in owners { for layout in rank.values() {
                    assert_eq!(layout.fp8,selected.contains_key(&format!("{}.weight",layout.stem)));
                    assert!(layout.bytes()? > 0);
                } }
            }
        }
        Ok(())
    }

    #[test]
    fn repaired_mc_original_mtp_is_not_loaded_or_charged_to_target() -> Result<()> {
        use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView, plan::checkpoint::ProjectionStorage};
        use cuteafd_loader_plan::{plan::family::Family, plan::files::required_tensors_with_families, plan::files::ReadRole, plan::Component};
        use crate::{plan::testing, plan::families::glm::GLM5};
        let mut cfg = GlmDsaConfig::from_hf(&testing::glm5_config())?;
        cfg.mtp_layers = 1;
        cfg.vocab_size = 128;
        let cp = checkpoint(&cfg);
        let mut config = cp.config.clone();
        config["num_nextn_predict_layers"] = serde_json::json!(1);
        let target = expected(&cfg);
        let root = format!("model.layers.{}", cfg.layers);
        let mut mtp = BTreeMap::new();
        for (leaf, n, k) in [("self_attn.q_a_proj", cfg.q_lora_rank, cfg.hidden),
            ("self_attn.kv_a_proj_with_mqa", cfg.kv_lora_rank + cfg.qk_rope_head_dim, cfg.hidden),
            ("self_attn.q_b_proj", cfg.heads * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim), cfg.q_lora_rank),
            ("self_attn.o_proj", cfg.hidden, cfg.heads * cfg.v_head_dim),
            ("mlp.shared_experts.gate_proj", cfg.moe_intermediate, cfg.hidden),
            ("mlp.shared_experts.up_proj", cfg.moe_intermediate, cfg.hidden),
            ("mlp.shared_experts.down_proj", cfg.hidden, cfg.moe_intermediate),
            ("eh_proj", cfg.hidden, 2 * cfg.hidden)] {
            mtp.insert(format!("{root}.{leaf}.weight"), vec![n,k]);
        }
        let tensors = testing::exl3(&format!("{root}.mlp.experts.0.gate_proj"), cfg.moe_intermediate, cfg.hidden, 4);
        let dir = tempfile::tempdir()?;
        testing::write_mc_snapshot_with_mtp(dir.path(), &config, &tensors, &target, &mtp);
        for mode in [CoreView::Original, CoreView::K6Compact, CoreView::K8Compact] {
            let view = CheckpointView::select(dir.path(), mode)?;
            let cp = cuteafd_loader_placement::plan::Checkpoint::open_view(&view)?;
            let model = GLM5.open(&cp)?;
            let required = required_tensors_with_families(crate::FAMILIES, &cp, ReadRole::Coordinator { local_experts: false, speculator: true })?;
            assert!(!required.iter().any(|name| name.starts_with(&root)));
            let inventory = CoreInventory::from_checkpoint(&cfg, &cp)?;
            assert!(!inventory.native.keys().chain(inventory.projections.keys()).any(|name| name.starts_with(&root)));
            for name in mtp.keys() {
                assert_eq!(GLM5.classify(model.spec(), name).unwrap().component, Component::Speculator);
                let projection = cp.projection(name.strip_suffix(".weight").unwrap())?;
                if mode == CoreView::Original {
                    assert!(matches!(projection.storage, ProjectionStorage::Native { dtype: cuteafd_core::DType::Bf16, .. }));
                } else { assert_eq!(projection.storage, ProjectionStorage::Exl3); }
            }
            let expert = format!("{root}.mlp.experts.0.gate_proj.trellis");
            assert_eq!(GLM5.classify(model.spec(), &expert).unwrap().component, Component::SpeculatorExpert);
            assert_eq!(cp.header(&expert).unwrap().shape[2], 64);
        }
        // Whole-core GLM FP8 remains a separate executor qualification, not a silent skip.
        let fp8 = cuteafd_loader_placement::plan::Checkpoint::open_view(&CheckpointView::select(dir.path(), CoreView::Fp8Compact)?)?;
        assert!(mtp.keys().all(|name| !fp8.converts_to_fp8(name)));
        let core = CoreInventory::from_checkpoint(&cfg, &fp8)?;
        assert!(core.native.get(cfg.head()).is_some_and(|head| head.fp8));
        Ok(())
    }

    #[test]
    fn exlr8_attention_requires_every_backbone_record_and_logical_shape() -> Result<()> {
        use cuteafd_loader_placement::{plan::exlr8::dense::DenseRecord, plan::exlr8::dense::DenseSelection};
        let dir = tempfile::tempdir()?;
        crate::plan::testing::exlr8::glm_snapshot(dir.path());
        let config = crate::plan::testing::glm5_config();
        let cfg = GlmDsaConfig::from_hf(&config)?;
        let selection = DenseSelection::from_hf(&config)?;
        let template = DenseRecord::inventory(dir.path())?.remove(0);
        let mut records = Vec::new();
        for layer in 0..cfg.layers {
            for (leaf, shape) in [
                ("q_b_proj", [cfg.heads * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim), cfg.q_lora_rank]),
                ("o_proj", [cfg.hidden, cfg.heads * cfg.v_head_dim]),
            ] {
                let mut record = template.clone();
                record.tensor = format!("model.layers.{layer}.self_attn.{leaf}.weight");
                record.shape = shape.to_vec();
                records.push(record);
            }
        }
        validate_exlr8_attention(&cfg, &records, &selection)?;
        let removed = records.pop().unwrap();
        let error = validate_exlr8_attention(&cfg, &records, &selection).unwrap_err().to_string();
        assert!(error.contains(&removed.tensor) && error.contains("missing native EXLR8 attention record"), "{error}");
        records.push(removed.clone());
        records.last_mut().unwrap().shape[1] -= 128;
        let error = validate_exlr8_attention(&cfg, &records, &selection).unwrap_err().to_string();
        assert!(error.contains(&removed.tensor) && error.contains("expected native EXLR8 attention"), "{error}");
        records.pop();
        records.push(removed.clone());
        records.push(removed);
        assert!(validate_exlr8_attention(&cfg, &records, &selection).unwrap_err().to_string().contains("duplicate"));
        // The real header-native inventory must not bypass the same missing-record contract.
        let checkpoint = Checkpoint::inventory(dir.path())?;
        assert!(validate_native_attention(&cfg, &checkpoint).unwrap_err().to_string()
            .contains("missing native EXLR8 attention record"));
        Ok(())
    }

    #[test]
    #[ignore = "requires CUTEAFD_EXLR8_TEST_SNAPSHOT installed GLM EXLR8 checkpoint headers"]
    fn installed_exlr8_attention_validates_native_records_without_hf_projection_headers() -> Result<()> {
        let snapshot = std::path::PathBuf::from(std::env::var_os("CUTEAFD_EXLR8_TEST_SNAPSHOT")
            .context("CUTEAFD_EXLR8_TEST_SNAPSHOT required")?);
        let checkpoint = Checkpoint::inventory(&snapshot)?;
        let cfg = GlmDsaConfig::from_hf(&checkpoint.config)?;
        validate_native_attention(&cfg, &checkpoint)?;
        let inventory = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
        assert!(inventory.projections.is_empty() && inventory.native.is_empty(),
            "EXLR8 physical dense charges belong to NativePlan, not the HF core inventory");
        Ok(())
    }

    #[test]
    fn declared_native_attention_checks_mtp_without_making_it_a_runtime_owner() -> Result<()> {
        use cuteafd_loader_placement::plan::checkpoint::CheckpointTensor;
        use cuteafd_core::DType;
        let mut cfg = GlmDsaConfig::from_hf(&crate::plan::testing::glm5_config())?;
        cfg.mtp_layers = 1;
        let mut checkpoint = checkpoint(&cfg);
        for layer in 0..cfg.layers + cfg.mtp_layers {
            for (leaf, shape) in [
                ("q_b_proj", vec![cfg.heads * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim), cfg.q_lora_rank]),
                ("o_proj", vec![cfg.hidden, cfg.heads * cfg.v_head_dim]),
            ] {
                let stem = format!("model.layers.{layer}.self_attn.{leaf}");
                checkpoint.tensors.retain(|tensor| !tensor.meta.name.starts_with(&format!("{stem}.")));
                checkpoint.weight_map.retain(|name, _| !name.starts_with(&format!("{stem}.")));
                let name = format!("{stem}.weight");
                checkpoint.weight_map.insert(name.clone(), "native.safetensors".into());
                checkpoint.tensors.push(CheckpointTensor { shard: "native.safetensors".into(),
                    meta: cuteafd_loader_io::SafetensorsTensorMetadata { name, dtype: DType::Bf16,
                        byte_offset: 0, byte_length: shape.iter().product::<usize>() as u64 * 2, shape } });
            }
        }
        checkpoint.tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
        let dir = tempfile::tempdir()?;
        let config = dir.path().join("config.json");
        let mut view_config = checkpoint.config.clone();
        view_config["quantization_config"].as_object_mut().unwrap().remove("attention_view");
        std::fs::write(&config, serde_json::to_vec(&view_config)?)?;
        checkpoint.view = Some(cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(dir.path(),
            cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?);
        // Publication validation consumes retained headers, never the snapshot again.
        std::fs::remove_file(config)?;
        validate_native_attention(&cfg, &checkpoint)?;
        let mtp = format!("model.layers.{}.self_attn.o_proj", cfg.layers);
        assert_eq!(split(&cfg, &mtp), None);
        assert!(!expected(&cfg).contains_key(&format!("{mtp}.weight")));
        let tensor = checkpoint.tensors.iter_mut().find(|tensor| tensor.meta.name == format!("{mtp}.weight")).unwrap();
        tensor.meta.shape[1] -= 128;
        assert!(validate_native_attention(&cfg, &checkpoint).unwrap_err().to_string().contains(&mtp));
        checkpoint.tensors.retain(|tensor| tensor.meta.name != format!("{mtp}.weight"));
        let error = validate_native_attention(&cfg, &checkpoint).unwrap_err().to_string();
        assert!(error.contains(&mtp) && error.contains("selected projection headers missing"), "{error}");
        checkpoint.weight_map.remove(&format!("{mtp}.weight"));
        assert!(validate_native_attention(&cfg, &checkpoint).is_err());
        Ok(())
    }

    #[test]
    fn mixed_selected_attention_preserves_native_geometry_and_rejects_missing_members() -> Result<()> {
        use cuteafd_loader_placement::{plan::checkpoint::CoreView, plan::checkpoint::CheckpointView, plan::checkpoint::CheckpointTensor};
        use cuteafd_core::DType;
        let cfg = GlmDsaConfig::from_hf(&crate::plan::testing::glm5_config())?;
        for dtype in [DType::Bf16, DType::F8E4M3] {
            let mut checkpoint = checkpoint(&cfg);
            let dir = tempfile::tempdir()?;
            std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&checkpoint.config)?)?;
            checkpoint.view = Some(CheckpointView::select(dir.path(), CoreView::Original)?);
            for op in [Op::QB, Op::O] {
                let stem = cfg.stem(0, op).unwrap();
                checkpoint.tensors.retain(|tensor| !tensor.meta.name.starts_with(&format!("{stem}.")));
                let shape = expected(&cfg).remove(&format!("{stem}.weight")).unwrap();
                let width = if dtype == DType::Bf16 { 2 } else { 1 };
                checkpoint.tensors.push(CheckpointTensor { shard: "native.safetensors".into(),
                    meta: cuteafd_loader_io::SafetensorsTensorMetadata { name: format!("{stem}.weight"), dtype: dtype.clone(),
                        byte_offset: 0, byte_length: shape.iter().product::<usize>() as u64 * width,
                        shape: shape.clone() } });
                if dtype == DType::F8E4M3 {
                    let shape = vec![shape[0].div_ceil(128), shape[1].div_ceil(128)];
                    checkpoint.tensors.push(CheckpointTensor { shard: "native.safetensors".into(),
                        meta: cuteafd_loader_io::SafetensorsTensorMetadata { name: format!("{stem}.weight_scale_inv"), dtype: DType::F32,
                            byte_offset: 0, byte_length: shape.iter().product::<usize>() as u64 * 4, shape } });
                }
            }
            checkpoint.tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
            checkpoint.weight_map = checkpoint.tensors.iter().map(|t| (t.meta.name.clone(), t.shard.clone())).collect();
            std::fs::remove_file(dir.path().join("config.json"))?;
            let core = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
            assert_eq!(core.native.len(), 2);
            for (ranks, owner) in [(1, None), (2, None), (2, Some(1))] {
                let layouts = core.layer_native(&cfg, 0, ranks, owner)?;
                for (rank, weights) in layouts.iter().enumerate() {
                    if owner.is_some_and(|owner| usize::from(owner) != rank) { assert!(weights.is_empty()); continue; }
                    let world = if owner.is_some() { 1 } else { ranks };
                    assert_eq!(weights["q_b"].shape, [cfg.heads * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim) / world, cfg.q_lora_rank]);
                    assert_eq!(weights["o"].shape, [cfg.hidden, cfg.heads * cfg.v_head_dim / world]);
                    assert!(weights.values().all(|layout| layout.bytes().is_ok() && layout.fp8 == (dtype == DType::F8E4M3)));
                }
            }
            checkpoint.tensors.retain(|tensor| tensor.meta.name != cfg.weight(0, Op::O).unwrap());
            let error = CoreInventory::from_checkpoint(&cfg, &checkpoint).unwrap_err().to_string();
            assert!(error.contains("o_proj") && error.contains("selected projection headers missing"), "{error}");
            checkpoint.weight_map = checkpoint.tensors.iter().map(|t| (t.meta.name.clone(), t.shard.clone())).collect();
            assert!(CoreInventory::from_checkpoint(&cfg, &checkpoint).is_err());
        }
        Ok(())
    }

    #[test]
    fn ml4_selected_native_query_and_output_validate_exact_scales() -> Result<()> {
        use cuteafd_loader_placement::{plan::checkpoint::CoreView, plan::checkpoint::CheckpointView, plan::checkpoint::CheckpointTensor};
        use cuteafd_core::DType;
        let config = crate::plan::testing::mistral_large4_config();
        let cfg = GlmDsaConfig::from_hf(&config)?;
        let mut checkpoint = checkpoint(&cfg);
        checkpoint.config = config;
        let dir = tempfile::tempdir()?;
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&checkpoint.config)?)?;
        checkpoint.view = Some(CheckpointView::select(dir.path(), CoreView::Original)?);
        for layer in 0..cfg.layers {
            for op in [Op::QB, Op::O] {
                let stem = cfg.stem(layer, op).unwrap();
                checkpoint.tensors.retain(|tensor| !tensor.meta.name.starts_with(&format!("{stem}.")));
                let shape = expected(&cfg).remove(&format!("{stem}.weight")).unwrap();
                for (suffix, dtype, shape, width) in [
                    ("weight", DType::F8E4M3, shape.clone(), 1),
                    ("qscale_weight", DType::F32, shape.iter().map(|n| n.div_ceil(128)).collect(), 4),
                ] {
                    checkpoint.tensors.push(CheckpointTensor { shard: "native.safetensors".into(),
                        meta: cuteafd_loader_io::SafetensorsTensorMetadata { name: format!("{stem}.{suffix}"), dtype,
                            byte_offset: 0, byte_length: shape.iter().product::<usize>() as u64 * width, shape } });
                }
            }
        }
        let reindex = |checkpoint: &mut Checkpoint| {
            checkpoint.tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
            checkpoint.weight_map = checkpoint.tensors.iter().map(|t| (t.meta.name.clone(), t.shard.clone())).collect();
        };
        reindex(&mut checkpoint);
        let core = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
        assert_eq!(core.native.len(), cfg.layers * 2);
        for layer in 0..cfg.layers {
            validate_attention_format(&cfg, layer, &core)?;
            if let Some(stem) = cfg.stem(layer, Op::KvA) { assert!(core.projections.contains_key(&stem)); }
            for ranks in [1, 2] {
                let layouts = core.layer_native(&cfg, layer, ranks, None)?;
                assert!(layouts.iter().all(|rank| rank.len() == 2 && rank.values().all(|layout| layout.fp8)));
            }
        }
        assert!((0..cfg.layers).any(|layer| cfg.stem(layer, Op::KvA).is_none()), "exercise KV sharing");
        let original = checkpoint.tensors.clone();
        let weight = cfg.weight(0, Op::QB).unwrap();
        let scale = format!("{}.qscale_weight", cfg.stem(0, Op::QB).unwrap());
        for failure in ["missing", "shape", "scale_dtype", "weight_dtype"] {
            checkpoint.tensors = original.clone();
            checkpoint.view = Some(CheckpointView::select(dir.path(), CoreView::Original)?);
            match failure {
                "missing" => checkpoint.tensors.retain(|tensor| tensor.meta.name != scale),
                "shape" => checkpoint.tensors.iter_mut().find(|t| t.meta.name == scale).unwrap().meta.shape[0] += 1,
                "scale_dtype" => checkpoint.tensors.iter_mut().find(|t| t.meta.name == scale).unwrap().meta.dtype = DType::Bf16,
                "weight_dtype" => checkpoint.tensors.iter_mut().find(|t| t.meta.name == weight).unwrap().meta.dtype = DType::F16,
                _ => unreachable!(),
            }
            reindex(&mut checkpoint);
            assert!(CoreInventory::from_checkpoint(&cfg, &checkpoint).is_err(), "{failure}");
        }
        Ok(())
    }

    #[test]
    fn ml4_original_mixed_core_has_native_owners_and_f32_ffn_partials() -> Result<()> {
        use cuteafd_loader_placement::plan::checkpoint::CoreView;
        use crate::plan::testing;
        use cuteafd_core::DType;
        let root = tempfile::tempdir()?;
        let mut tensors = testing::mistral_large4_tensors(Some(&[1]), false);
        let experts = tensors.iter().filter_map(|(name, _, shape)| {
            let stem = name.strip_suffix(".weight")?;
            stem.contains(".experts.").then(|| (stem.to_owned(), shape.clone()))
        }).collect::<Vec<_>>();
        tensors.retain(|(name, ..)| !name.contains(".experts."));
        for (stem, shape) in experts { tensors.extend(testing::exl3(&stem, shape[0], shape[1], 4)); }
        let (mut quant, mut manifest) = testing::mistral_large4_exl3_config(&tensors);
        for metadata in [&mut quant, &mut manifest] {
            for key in ["core_bits", "head_bits", "lm_head"] { metadata.as_object_mut().unwrap().remove(key); }
        }
        let mut config = testing::mistral_large4_config();
        config.as_object_mut().unwrap().remove("transformers_weights");
        config["quantization_config"] = quant;
        testing::write_snapshot(root.path(), &config, &tensors, None);
        testing::write_quantize_config(root.path(), &manifest);
        let cfg = GlmDsaConfig::from_hf(&config)?;
        for checkpoint in [Checkpoint::open(root.path())?, Checkpoint::inventory(root.path())?] {
            assert_eq!(checkpoint.core_view(), CoreView::Original);
            let core = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
            assert!(core.projections.is_empty());
            assert_eq!(core.native.len(), cfg.layers * 5 + 63);
            assert_eq!(checkpoint.header("output.weight").unwrap().dtype, DType::Bf16);
            assert_eq!(checkpoint.header("layers.0.attention.wkv_b.weight").unwrap().dtype, DType::Bf16);
            for layer in 0..cfg.layers {
                validate_attention_format(&cfg, layer, &core)?;
                if let Some(stem) = cfg.stem(layer, Op::KvA) { assert!(!core.native[&stem].fp8); }
                for op in [Op::QB, Op::O, Op::Gate, Op::Up, Op::Down] {
                    assert!(core.native[&cfg.stem(layer, op).unwrap()].fp8);
                }
                let owned = core.layer_native(&cfg, layer, 2, Some(0))?;
                assert!(owned[1].keys().all(|key| matches!(*key, "gate" | "up" | "down")));
                assert_eq!(owned[1]["down"].ranks, 2);
            }
            let manifest = package(&cfg, &core)?;
            for ranks in [1, 2] {
                let charges = CoreCharges::from_package(&cfg, &core, cfg.layers, ranks, None, 4096, 3, None, &manifest)?;
                for rank in &charges.ranks {
                    assert!(rank.body.is_empty() && rank.decode.is_none() && rank.prefill.is_none());
                    assert!(rank.stages.is_some() && rank.native_scratch == [256; 2]);
                    assert_eq!(rank.down_partial_bytes, if ranks == 2 { 4 } else { 2 });
                    assert!(rank.target_head.is_none() && rank.draft_head.is_none());
                }
                if ranks == 2 {
                    assert!(charges.programs.iter().any(|name| name == "native_attention_n6144_k12288_m4096_f32"));
                    assert!(charges.programs.iter().any(|name| name == "native_attention_n6144_k3072_m4096"));
                    assert!(!charges.programs.iter().any(|name| name == "native_attention_n6144_k3072_m4096_f32"));
                }
            }
        }
        Ok(())
    }

    fn package(cfg: &GlmDsaConfig, core: &CoreInventory) -> Result<serde_json::Value> {
        crate::plan::testing::glm_k6_programs(cfg, core)
    }

    #[test]
    fn native_admission_resolves_every_header_width_including_equal_geometries() -> Result<()> {
        let mut cfg = GlmDsaConfig::from_hf(&crate::plan::testing::glm5_config())?;
        cfg.vocab_size = 256;
        for bits in [6, 8] {
            let mut checkpoint = checkpoint(&cfg);
            for tensor in &mut checkpoint.tensors {
                if tensor.meta.name.ends_with(".trellis") {
                    tensor.meta.shape[2] = bits * 16;
                    tensor.meta.byte_length = tensor.meta.shape.iter().product::<usize>() as u64 * 2;
                }
            }
            let core = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
            assert!(core.projections.values().all(|p| p.bits == bits));
            let manifest = package(&cfg, &core)?;
            for ranks in [1, 2] {
                let charge = CoreCharges::from_package(&cfg, &core, cfg.layers, ranks, None, 2752, 3, None, &manifest)?;
                assert!(charge.ranks.iter().flat_map(|rank| &rank.body).all(|w| w.bits == bits));
                assert!(charge.programs.iter().any(|name| name.contains(&format!("_b{bits}"))));
                let other = if bits == 6 { 8 } else { 6 };
                let mut wrong = manifest.clone();
                for program in wrong["programs"].as_array_mut().unwrap() {
                    if program["geometry"]["bits"].is_number() {
                        program["geometry"]["bits"] = serde_json::json!(other);
                    }
                }
                assert!(CoreCharges::from_package(&cfg, &core, cfg.layers, ranks, None, 2752, 3, None, &wrong).is_err());
            }
        }
        // Gate/up share geometry but may not share arithmetic-width validation.
        let mut core = CoreInventory::from_checkpoint(&cfg, &checkpoint(&cfg))?;
        let stem = cfg.stem(0, Op::Up).unwrap();
        core.projections.get_mut(&stem).unwrap().bits = 8;
        let manifest = package(&cfg, &core)?;
        CoreCharges::from_package(&cfg, &core, cfg.layers, 1, None, 64, 1, None, &manifest)?;
        let mut missing = manifest.clone();
        missing["programs"].as_array_mut().unwrap().retain(|program| program["geometry"]["bits"] != 8);
        assert!(CoreCharges::from_package(&cfg, &core, cfg.layers, 1, None, 64, 1, None, &missing).is_err());
        Ok(())
    }

    #[test]
    fn native_admission_separates_body_heads_row_reserve_and_peer_suffix() -> Result<()> {
        let mut cfg = GlmDsaConfig::from_hf(&crate::plan::testing::glm5_config())?;
        cfg.vocab_size = 256;
        let core = CoreInventory::from_checkpoint(&cfg, &checkpoint(&cfg))?;
        let manifest = package(&cfg, &core)?;
        for ranks in [1, 2] { for owners in if ranks == 1 { vec![None] } else { vec![None, Some([0, 1])] } {
            for (unit, slots) in [(1, 1), (32, 2), (64, 1), (2048, 2), (2752, 3), (4096, 4)] {
                for draft in [None, Some(128)] {
                    let charge = CoreCharges::from_package(&cfg, &core, cfg.layers, ranks, owners.as_ref().map(|o| o.as_slice()),
                        unit, slots, draft, &manifest)?;
                    let bytes = charge.bytes(cfg.hidden)?;
                    for (rank, layout) in charge.ranks.iter().enumerate() {
                        let mut expected = 0;
                        for (actual, rows) in [layout.decode.as_ref().unwrap(), layout.prefill.as_ref().unwrap()]
                            .into_iter().zip([64, unit]) {
                            let mut scratch: Option<ProjectionScratchLayout> = None;
                            for weight in &layout.body {
                                let next = ProjectionScratchLayout::new(weight.shape[1], weight.shape[0], rows)?;
                                if let Some(scratch) = &mut scratch { scratch.merge(&next)?; } else { scratch = Some(next); }
                            }
                            assert_eq!(Some(actual), scratch.as_ref());
                            expected += actual.storage()?.owners.values().sum::<usize>();
                        }
                        assert!(layout.decode.as_ref().unwrap().extents["accumulator"] <= 64 * 16384 * 4);
                        for (stage, rows) in layout.stages.as_ref().unwrap().iter().zip([64, unit]) {
                            assert_eq!(stage, &CoreStageLayout::new(&cfg, rows, ranks, owners.is_some())?);
                            expected += stage.extents.values().sum::<usize>();
                        }
                        assert_eq!(layout.retained_rows, 64 + crate::placement::families::glm5::prefill_span(unit as u64, slots as u64) as usize);
                        expected += layout.retained_rows * cfg.hidden * (2 + 2 + 4);
                        let suffix = if ranks == 2 { 4 * slots * unit.max(64) * cfg.hidden * 2 } else { 0 };
                        assert_eq!(layout.receive_suffix, suffix);
                        expected += suffix;
                        assert_eq!(layout.target_head.is_some(), rank == 0);
                        if let Some(head) = &layout.target_head { assert_eq!(head.rows, 64); expected += head.bytes()?; }
                        assert_eq!(layout.draft_head.as_ref().map(|h| h.rows), if rank == 0 { draft } else { None });
                        expected += layout.draft_head.as_ref().map(|h| h.bytes()).transpose()?.unwrap_or(0);
                        assert_eq!(bytes[rank], expected as u64);
                    }
                    let set = charge.program_set(&manifest, ranks == 2);
                    assert!(charge.programs.iter().all(|name| set.names.contains(name)));
                }
            }
        } }
        Ok(())
    }

    #[test]
    fn native_admission_rejects_missing_or_corrupt_executable_inventory() -> Result<()> {
        let mut cfg = GlmDsaConfig::from_hf(&crate::plan::testing::glm5_config())?;
        cfg.vocab_size = 256;
        let core = CoreInventory::from_checkpoint(&cfg, &checkpoint(&cfg))?;
        let manifest = package(&cfg, &core)?;
        let admit = |m: &serde_json::Value| CoreCharges::from_package(&cfg, &core, cfg.layers, 2, None, 2752, 3, Some(128), m);
        admit(&manifest)?;
        for corruption in ["policy", "duplicate-policy", "program", "duplicate-program", "capacity", "geometry", "dtype", "scratch", "pointer", "scalar", "stage"] {
            let mut m = manifest.clone();
            match corruption {
                "policy" => { m["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap().clear(); }
                "duplicate-policy" => { let p = m["families"]["dense_trellis_k6"]["row_policies"][0].clone();
                    m["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap().push(p); }
                "stage" => m["programs"].as_array_mut().unwrap().retain(|p| p["name"] != "glm2_stage_swiglu_i1024"),
                _ => {
                    let entries = m["programs"].as_array_mut().unwrap();
                    let index = entries.iter().position(|p| p["geometry"]["sharded_side"] == 2).unwrap();
                    match corruption {
                        "program" => { entries.remove(index); }
                        "duplicate-program" => { let p = entries[index].clone(); entries.push(p); }
                        "capacity" => entries[index]["capacity_rows"] = serde_json::json!(64),
                        "geometry" => entries[index]["geometry"]["bits"] = serde_json::json!(4),
                        "dtype" => entries[index]["geometry"]["input_dtype"] = serde_json::json!("bf16"),
                        "scratch" => entries[index]["scratch_bytes_at_capacity"]["partial"] = serde_json::json!(8),
                        "pointer" => entries[index]["pointers"][0]["name"] = serde_json::json!("wrong"),
                        "scalar" => entries[index]["scalars"][0]["type"] = serde_json::json!("int64"),
                        _ => unreachable!(),
                    }
                }
            }
            assert!(admit(&m).is_err(), "accepted {corruption}");
        }
        for (ranks, unit, slots, draft) in [(0, 64, 1, None), (3, 64, 1, None), (2, 0, 1, None),
            (2, 4097, 1, None), (2, 64, 0, None), (2, 64, 5, None), (2, 64, 1, Some(4097))] {
            assert!(CoreCharges::from_package(&cfg, &core, cfg.layers, ranks, None, unit, slots, draft, &manifest).is_err());
        }
        Ok(())
    }

    #[test]
    fn native_admission_tracks_head_only_body_only_and_partial_layer_loads() -> Result<()> {
        let mut cfg = GlmDsaConfig::from_hf(&crate::plan::testing::glm5_config())?;
        cfg.vocab_size = 256;
        let core = CoreInventory::from_checkpoint(&cfg, &checkpoint(&cfg))?;
        let manifest = package(&cfg, &core)?;
        for which in ["head", "body", "none", "partial"] {
            let mut selected = core.clone();
            selected.projections.retain(|stem, _| match which { "head" => stem == "lm_head", "body" => stem != "lm_head",
                "none" => false, _ => true });
            let layers = if which == "partial" { 1 } else { cfg.layers };
            let c = CoreCharges::from_package(&cfg, &selected, layers, 2, Some(&[0, 1][..layers]), 2048, 2, Some(128), &manifest)?;
            for (rank, c) in c.ranks.iter().enumerate() {
                let body = which == "body" || which == "partial";
                assert_eq!(c.decode.is_some(), body);
                assert_eq!(c.prefill.is_some(), body);
                assert_eq!(c.stages.is_some(), body);
                assert_eq!(c.retained_rows > 0, body);
                assert_eq!(c.receive_suffix > 0, body);
                assert_eq!(c.target_head.is_some(), rank == 0 && matches!(which, "head" | "partial"));
                if which == "none" { assert_eq!(c.bytes(cfg.hidden)?, 0); }
            }
        }
        Ok(())
    }

    #[test]
    fn planner_cache_geometry_charges_the_launch_mla_records() -> Result<()> {
        use cuteafd_loader_plan::{plan::family::Family, plan::FamilyModel};
        use cuteafd_loader_placement::serving_capacity::CacheOptions;
        use crate::serving_capacity::glm_cache_geometry;
        let cfg = GlmDsaConfig::from_hf(&crate::plan::testing::glm5_config())?;
        let checkpoint = checkpoint(&cfg);
        let model = crate::plan::families::glm::GLM5.open(&checkpoint)?;
        let fp8 = model.cache_geometry(CacheOptions::default())?.unwrap().ranks[0].persistent_unit_bytes;
        for &layout in <cuteafd_core::MlaKvLayout as cuteafd_core::PhysicalKvLayout>::ALL {
            let geometry = model.cache_geometry(CacheOptions { mla_kv: layout, ..Default::default() })?.unwrap();
            let expected = glm_cache_geometry(&cfg.clone().with_kv_cache(layout), cfg.layers, 1)?;
            assert_eq!(geometry.ranks[0].persistent_unit_bytes, expected.ranks[0].persistent_unit_bytes, "{layout}");
            // Each 64-row page of every layer differs from FP8 by the record difference alone.
            assert_eq!(geometry.ranks[0].persistent_unit_bytes as i64 - fp8 as i64,
                64 * cfg.layers as i64 * (layout.record_bytes() as i64 - 656), "{layout}");
        }
        Ok(())
    }

    #[test]
    fn native_operand_admission_preserves_logical_crop_and_keep_list() -> Result<()> {
        use cuteafd_loader_placement::{plan::format::Encoding, plan::format::QuantOperand};
        use cuteafd_loader_plan::{plan::family::Family, plan::FamilyModel, plan::spec::Component, plan::spec::TensorRole};
        let mut cfg = GlmDsaConfig::from_hf(&crate::plan::testing::glm5_config())?;
        cfg.vocab_size = 256;
        let checkpoint = checkpoint(&cfg);
        let model = crate::plan::families::glm::GLM5.open(&checkpoint)?;
        let operand = |logical| QuantOperand { encoding: Encoding::Exl3 { bits: 6 }, container: "I16".into(), logical,
            stored: vec![], scale: None, global_scale: None, input_scale: None, companions: vec![], expert_scale: None };
        for (name, shape) in expected(&cfg) {
            let stem = name.strip_suffix(".weight").unwrap();
            let role = crate::plan::families::glm::GLM5.classify(model.spec(), &name).unwrap();
            let mut op = operand(if stem.ends_with("kv_a_proj_with_mqa") { vec![640, cfg.hidden] } else { shape.clone() });
            model.accepts(&role, stem, &mut op).map_err(anyhow::Error::msg)?;
            assert_eq!(op.logical, shape);
        }
        for stem in ["model.layers.0.self_attn.kv_b_proj", "model.layers.0.self_attn.indexer.wq_b", "model.layers.0.mlp.gate"] {
            assert!(model.accepts(&TensorRole::new(Component::Attention), stem, &mut operand(vec![128, 6144])).is_err());
        }
        assert!(model.accepts(&TensorRole::new(Component::Speculator), "model.layers.2.self_attn.q_a_proj", &mut operand(vec![2048, 6144])).is_err());
        Ok(())
    }

    #[test]
    fn core_inventory_charges_native_payload_vectors_and_full_padded_crop() -> Result<()> {
        let mut cfg=GlmDsaConfig::from_hf(&crate::plan::testing::glm5_config())?;
        cfg.vocab_size=256;
        let checkpoint=checkpoint(&cfg);
        let core=CoreInventory::from_checkpoint(&cfg,&checkpoint)?;
        assert_eq!(core.projections.len(),15);
        let kv=core.get_weight("model.layers.0.self_attn.kv_a_proj_with_mqa.weight").unwrap();
        assert_eq!(kv.shape,[576,6144]);assert_eq!(kv.stored_outputs,640);
        assert_eq!(kv.resident_bytes(2)?,6144*640*6/8+2*(6144+640));
        for p in core.projections.values() {
            let (split,replicated)=p.residency();
            assert_eq!(p.resident_bytes(2)?,split/2+replicated);
            assert_eq!(p.resident_bytes(1)?,p.source_bytes-4);
        }
        let resident = |ranks, owners: Option<&[u8]>| -> Result<u64> {
            Ok(crate::plan::layout::glm5::resident_owned(&checkpoint, ranks, cfg.layers, owners)?
                .iter().flatten().filter(|(_, format, _)| format == "exl3-k6")
                .map(|(_, _, bytes)| bytes).sum())
        };
        assert_eq!(resident(1, None)?, core.projections.values()
            .map(|p| p.resident_bytes(1).unwrap()).sum::<u64>());
        assert_eq!(resident(2, None)?, core.projections.values().map(|p|
            p.resident_bytes(2).unwrap() * if p.stem == "lm_head" { 1 } else { 2 }).sum::<u64>());
        let owners = [0, 1];
        assert_eq!(resident(2, Some(&owners))?, core.projections.values().map(|p| {
            if p.stem.contains(".self_attn.") || p.stem == "lm_head" { p.resident_bytes(1).unwrap() }
            else { p.resident_bytes(2).unwrap() * 2 }
        }).sum::<u64>());
        let mut duplicate=checkpoint;
        duplicate.weight_map.insert("model.layers.0.self_attn.q_a_proj.weight".into(),"other.safetensors".into());
        assert!(CoreInventory::from_checkpoint(&cfg,&duplicate).is_err());
        Ok(())
    }

    #[test]
    fn native_layer_owners_match_residency_for_head_and_owned_attention() -> Result<()> {
        use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
        let mut cfg = GlmDsaConfig::from_hf(&crate::plan::testing::glm5_config())?;
        cfg.vocab_size = 256;
        let core = CoreInventory::from_checkpoint(&cfg, &checkpoint(&cfg))?;
        for layer in 0..cfg.layers {
            for (ranks, owner) in [(1, None), (2, None), (2, Some(0)), (2, Some(1))] {
                let layouts = core.layer_weights(&cfg, layer, ranks, owner)?;
                assert_eq!(layouts.len(), ranks);
                for (rank, weights) in layouts.iter().enumerate() {
                    let owns_attention = owner.is_none_or(|gpu| usize::from(gpu) == rank);
                    assert_eq!(weights.len(), if owns_attention { 7 } else { 3 });
                    for (&key, weight) in weights {
                        let projection = &core.projections[&weight.stem];
                        assert_eq!(weight.bytes as u64, projection.resident_bytes(weight.ranks)?);
                        assert_eq!(weight.rank, if weight.ranks == 1 { 0 } else { rank });
                        assert_eq!(weight.side, if ranks == 2 && (key == "down" || key == "o" && owner.is_none()) {
                            TrellisSide::Input
                        } else { TrellisSide::Output });
                        assert!(!weight.stem.contains("indexer") && !weight.stem.contains("kv_b"));
                    }
                    if owns_attention { assert_eq!(weights["kv_a"].shape, [640, cfg.hidden]); }
                }
            }
        }
        for (layer, ranks, owner) in [(cfg.layers, 1, None), (0, 0, None), (0, 1, Some(0)), (0, 2, Some(2))] {
            assert!(core.layer_weights(&cfg, layer, ranks, owner).is_err());
        }
        let ordinary = CoreInventory::default().layer_weights(&cfg, 0, 2, None)?;
        assert!(ordinary.iter().all(BTreeMap::is_empty));
        Ok(())
    }

    #[test]
    fn stage_layout_tracks_whole_attention_but_keeps_ffns_split() -> Result<()> {
        let cfg = GlmDsaConfig::from_hf(&crate::plan::testing::glm5_config())?;
        for rows in [1, 8, 64, 4096] {
            for ranks in [1, 2] {
                let split = CoreStageLayout::new(&cfg, rows, ranks, false)?;
                let owned = CoreStageLayout::new(&cfg, rows, ranks, true)?;
                let h = cfg.heads / ranks;
                assert_eq!(split.extents["values"], rows * h * cfg.v_head_dim * 2);
                assert_eq!(owned.extents["values"], rows * cfg.heads * cfg.v_head_dim * 2);
                for name in ["gate", "up", "hidden"] {
                    assert_eq!(split.extents[name], rows * cfg.dense_intermediate / ranks * 2);
                    assert_eq!(owned.extents[name], split.extents[name]);
                }
                assert_eq!(split.extents["qkv"], rows * 2624 * 2);
                assert!(split.extents["q"] >= rows * 640 * 2);
                assert_eq!(split.bytes()?, split.extents.values().sum::<usize>());
            }
        }
        for (rows, ranks) in [(0, 1), (4097, 1), (64, 0), (64, 3)] {
            assert!(CoreStageLayout::new(&cfg, rows, ranks, false).is_err());
        }
        Ok(())
    }

    #[test]
    fn glm_split_table_preserves_native_keep_list_and_ignores_mtp() -> Result<()> {
        let cfg = GlmDsaConfig::from_hf(&crate::plan::testing::glm5_config())?;
        assert_eq!(split(&cfg, "lm_head"), Some(CoreSplit::Whole));
        for (leaf, expected) in [("q_a_proj", CoreSplit::Whole), ("kv_a_proj_with_mqa", CoreSplit::Whole),
            ("q_b_proj", CoreSplit::Output), ("o_proj", CoreSplit::Input)] {
            assert_eq!(split(&cfg, &format!("model.layers.0.self_attn.{leaf}")), Some(expected));
        }
        for leaf in ["self_attn.kv_b_proj", "self_attn.indexer.wq_b", "mlp.gate", "input_layernorm"] {
            assert_eq!(split(&cfg, &format!("model.layers.0.{leaf}")), None);
        }
        assert_eq!(split(&cfg, &format!("model.layers.{}.self_attn.q_a_proj", cfg.layers)), None);
        Ok(())
    }
}
