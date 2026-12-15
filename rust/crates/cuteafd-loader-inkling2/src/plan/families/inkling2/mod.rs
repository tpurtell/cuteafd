//! Inkling 2 Small (`Inkling2ForConditionalGeneration`, `inkling2`): GQA with a
//! relative-position bias, per-token sinks, an output gate, L2 clips and short
//! K/V convolutions on every layer (40 sliding-window, 8 global), softmax
//! residual mixes over six-layer blocks, a sigmoid-routed SiTU MoE over fused
//! `w13`/`w2` expert tensors (MXFP8, native NVFP4 or EXL3 K4 by checkpoint and
//! layer), a bundled dSpark drafter (`mtp.safetensors`) and a bundled ViT.
//! The planner validates the checkpoint's own config and tensor headers; the
//! per-layer expert format is read from each layer's headers, never from
//! `hf_quant_config.json` (#1930).
use std::collections::BTreeMap;

use anyhow::{ensure, Result};

use crate::{families::inkling2::Inkling2Config, families::inkling2::Inkling2MtpConfig, families::inkling2::Inkling2VisionConfig};
use cuteafd_loader_placement::{plan::checkpoint::Checkpoint, plan::format, plan::format::QuantOperand, plan::format::ScaleEncoding, plan::names::indexed};
use cuteafd_loader_plan::{plan::family::*, plan::spec::*};

#[cfg(test)]
mod tests;

pub struct Inkling2;
pub static INKLING2: Inkling2 = Inkling2;

pub const TEXT: &str = "model.llm.";
pub const VISION: &str = "model.visual.";

/// How the release stores one logical weight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Storage {
    Bf16,
    F32,
    /// Routed experts: fused `[E, N, K]` tensors whose format each layer's
    /// headers decide (MXFP8, native NVFP4 or EXL3 K4).
    Experts,
}

#[derive(Debug, Clone)]
pub struct Contract {
    pub role: TensorRole,
    /// The logical shape (`[E, N, K]` for fused experts).
    pub shape: Vec<usize>,
    pub storage: Storage,
    /// Member suffixes beside the weight (`bias`), in the stem-grouping sense.
    pub companions: Vec<&'static str>,
    /// The stem's lone member is `.scale`, not `.weight` (the L2-clip scales).
    pub scale_member: bool,
}

/// Per-layer routed-expert storage, read from the layer's own headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExpertStorage {
    /// E4M3 with UE8M0 scales per row and 32 K columns; MXFP8 activations.
    Mxfp8,
    /// Packed E2M1 with E4M3 per-16 scales, an F32 per-expert amax and the
    /// outer denominator; per-token amax activations (fouroversix).
    Nvfp4,
    /// EXL3 trellis per expert (`gate_proj`/`up_proj`/`down_proj`).
    Exl3 { bits: usize },
}

pub(super) struct Model {
    pub cfg: Inkling2Config,
    spec: ModelSpec,
    /// Logical weights by stem.
    contracts: BTreeMap<String, Contract>,
    core: BTreeMap<String, cuteafd_loader_placement::formats::trellis_core::CoreProjection>,
    draft_shapes: BTreeMap<String, Vec<usize>>,
    /// Checkpoint bytes of every routed-expert tensor (headers only).
    pub routed_bytes: u64,
    /// Each routed layer's storage, from its own `w13` headers.
    pub expert_storage: Vec<ExpertStorage>,
}

mod placement;

fn text(name: &str) -> Option<&str> { name.strip_prefix(TEXT) }

/// The fused expert tensor names of one layer and projection (`w13` or `w2`).
pub fn expert_stem(layer: usize, projection: &str) -> String {
    format!("{TEXT}layers.{layer}.mlp.experts.{projection}")
}

impl Model {
    fn open(checkpoint: &Checkpoint) -> Result<Self> {
        let cfg = Inkling2Config::from_hf(&checkpoint.config)?;
        let vision = Inkling2VisionConfig::from_hf(&checkpoint.config)?;
        let mtp = Inkling2MtpConfig::from_hf(&checkpoint.config, &cfg)?;
        let (h, v, d) = (cfg.hidden, cfg.vocab_size, cfg.head_dim);
        let mut contracts = BTreeMap::new();
        let mut add = |stem: String, role: TensorRole, shape: Vec<usize>, storage| {
            let scale_member = stem.ends_with("_l2_clip");
            // The ViT's LayerNorms and linears carry a bias beside the weight;
            // its projector (`proj_in`/`proj_out`) and patch embedding do not.
            let bias = stem.starts_with(VISION) && (stem.ends_with(".ln_pre") || stem.ends_with(".ln_1")
                || stem.ends_with(".ln_2") || stem.contains(".self_attn.") || stem.contains(".mlp."));
            contracts.insert(stem, Contract { role, shape, storage, companions: if bias { vec!["bias"] } else { Vec::new() },
                scale_member });
        };
        add(format!("{TEXT}embed"), TensorRole::new(Component::Embedding), vec![v, h], Storage::Bf16);
        add(format!("{TEXT}unembed"), TensorRole::new(Component::LmHead), vec![v, h], Storage::Bf16);
        for norm in ["embed_norm", "norm"] {
            add(format!("{TEXT}{norm}"), TensorRole::new(Component::Norm), vec![h], Storage::Bf16);
        }
        add(format!("{TEXT}attn_res.output_query"), TensorRole::new(Component::ResidualMix), vec![h], Storage::F32);
        for layer in 0..cfg.layers {
            let base = format!("{TEXT}layers.{layer}");
            let at = |c| TensorRole::layer(c, layer);
            let local = cfg.local[layer];
            let a = format!("{base}.attn");
            for (proj, n, k) in [("wq_du", cfg.heads * d, h), ("wr_du", cfg.heads * cfg.d_rel, h),
                ("wk_dv", cfg.kv_heads * d, h), ("wv_dv", cfg.kv_heads * d, h), ("gate_attn", cfg.heads * d, h),
                ("attn_sink_proj", cfg.heads, h), ("wo_ud", h, cfg.heads * d)] {
                add(format!("{a}.{proj}"), at(Component::Attention), vec![n, k], Storage::Bf16);
            }
            add(format!("{a}.q_l2_clip"), at(Component::Attention), vec![cfg.heads, d], Storage::Bf16);
            add(format!("{a}.rel_l2_clip"), at(Component::Attention), vec![cfg.heads, cfg.d_rel], Storage::Bf16);
            add(format!("{a}.rel_logits_proj.proj"), at(Component::Attention),
                vec![cfg.d_rel, if local { cfg.window } else { cfg.rel_extent }], Storage::Bf16);
            for name in ["k", "v"] {
                let stem = format!("{a}.{name}_sconv");
                if local {
                    add(stem, at(Component::Attention), vec![cfg.kv_heads * d, 1, cfg.sconv_kernel], Storage::Bf16);
                } else {
                    add(format!("{stem}.static_w"), at(Component::Attention), vec![cfg.sconv_kernel, cfg.kv_heads * d], Storage::Bf16);
                    add(format!("{stem}.weight_proj"), at(Component::Attention), vec![cfg.kv_heads * cfg.sconv_kernel, h], Storage::Bf16);
                }
            }
            for name in ["attn_sconv", "mlp_sconv"] {
                add(format!("{base}.{name}"), at(Component::Attention), vec![h, 1, cfg.sconv_kernel], Storage::Bf16);
            }
            let norms: &[&str] = if local { &["attn_norm"] } else { &["q_input_norm", "k_input_norm", "v_input_norm"] };
            for norm in norms.iter().chain(["mlp_norm"].iter()) {
                add(format!("{base}.{norm}"), at(Component::Norm), vec![h], Storage::Bf16);
            }
            add(format!("{base}.mlp.gate"), at(Component::Router), vec![cfg.experts, h], Storage::Bf16);
            add(expert_stem(layer, "w13"), TensorRole::layer(Component::RoutedExpert, layer),
                vec![cfg.experts, 2 * cfg.intermediate, h], Storage::Experts);
            add(expert_stem(layer, "w2"), TensorRole::layer(Component::RoutedExpert, layer),
                vec![cfg.experts, h, cfg.intermediate], Storage::Experts);
            add(format!("{TEXT}attn_res.mlp_queries.{layer}"), at(Component::ResidualMix), vec![h], Storage::F32);
            if layer > 0 {
                add(format!("{TEXT}attn_res.attn_queries.{}", layer - 1), at(Component::ResidualMix),
                    if local { vec![h] } else { vec![3, h] }, Storage::F32);
            }
        }
        if let Some(vc) = &vision {
            let role = TensorRole::new(Component::Vision);
            let (vh, vi) = (vc.hidden, vc.intermediate);
            let tower = format!("{VISION}backbone");
            add(format!("{tower}.embeddings.patch_embedding"), role.clone(), vec![vh, 3 * vc.patch * vc.patch], Storage::Bf16);
            add(format!("{tower}.embeddings.position_embedding"), role.clone(), vec![vc.posemb_grid * vc.posemb_grid, vh], Storage::Bf16);
            for name in ["class_embedding", "cls_position_embedding"] {
                add(format!("{tower}.embeddings.{name}"), role.clone(), vec![vh], Storage::Bf16);
            }
            add(format!("{tower}.ln_pre"), role.clone(), vec![vh], Storage::Bf16);
            for layer in 0..vc.layers {
                let base = format!("{tower}.layers.{layer}");
                for norm in ["ln_1", "ln_2"] { add(format!("{base}.{norm}"), role.clone(), vec![vh], Storage::Bf16); }
                for scale in ["ls_1", "ls_2"] { add(format!("{base}.{scale}.gamma"), role.clone(), vec![vh], Storage::Bf16); }
                for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                    add(format!("{base}.self_attn.{proj}"), role.clone(), vec![vh, vh], Storage::Bf16);
                }
                add(format!("{base}.mlp.c_fc"), role.clone(), vec![vi, vh], Storage::Bf16);
                add(format!("{base}.mlp.c_proj"), role.clone(), vec![vh, vi], Storage::Bf16);
            }
            add(format!("{VISION}proj_in"), role.clone(), vec![vc.projector_hidden, vc.merge * vc.merge * vh], Storage::Bf16);
            add(format!("{VISION}proj_out"), role, vec![h, vc.projector_hidden], Storage::Bf16);
        }
        drop(add);
        for layer in 0..cfg.layers {
            // The router's F32 selection bias is a `bias` companion of the gate weight.
            contracts.get_mut(&format!("{TEXT}layers.{layer}.mlp.gate")).expect("router contract").companions.push("bias");
        }
        let routed_bytes = checkpoint.tensors.iter()
            .filter(|tensor| tensor.meta.name.contains(".mlp.experts."))
            .map(|tensor| tensor.meta.byte_length).sum();
        let expert_storage = (0..cfg.layers).map(|layer| expert_storage(checkpoint, layer)).collect::<Result<Vec<_>>>()?;
        let expected = contracts.iter().filter(|(_, contract)| contract.shape.len() == 2
            && matches!(contract.storage, Storage::Bf16)).map(|(stem, contract)|
                (format!("{stem}.weight"), contract.shape.clone())).collect();
        let mut core = cuteafd_loader_placement::formats::trellis_core::read_projections(checkpoint, &expected,
            |name| name.starts_with(TEXT) && !name.contains(".experts."),
            |stem| {
                let selected = stem == "model.llm.unembed" || ["wq_du", "wr_du", "wk_dv", "wv_dv", "gate_attn", "wo_ud"]
                    .iter().any(|name| stem.ends_with(&format!(".attn.{name}")));
                selected.then_some(cuteafd_loader_placement::formats::trellis_core::CoreContract { wide_inputs: false, family: "Inkling 2", widths: &[6, 8],
                    split: cuteafd_loader_placement::formats::trellis_core::CoreSplit::Whole,
                    padded_outputs: stem == "model.llm.unembed", view_varying: true })
            })?;
        let draft_shapes = if mtp.is_some() {
            use crate::{families::inkling2::recurrent_draft::source_shapes, families::inkling2::recurrent_draft::RecurrentBlockConfig};
            source_shapes(&RecurrentBlockConfig::from_hf(&checkpoint.config)?)?.into_iter()
                .map(|(name, shape)| (format!("mtp.{name}"), shape)).collect::<BTreeMap<_, _>>()
        } else { BTreeMap::new() };
        core.extend(cuteafd_loader_placement::formats::trellis_core::read_projections(checkpoint, &draft_shapes,
            |name| name.starts_with("mtp."), |stem| {
                let weight = format!("{stem}.weight");
                (draft_shapes.get(&weight).is_some_and(|shape| shape.len() == 2)
                    && !draft_shapes.contains_key(&format!("{stem}.bias"))
                    && stem != "mtp.markov_head.markov_w1").then_some(
                        cuteafd_loader_placement::formats::trellis_core::CoreContract { wide_inputs: false, family: "Inkling recurrent drafter", widths: &[6,8],
                            split: cuteafd_loader_placement::formats::trellis_core::CoreSplit::Whole, padded_outputs: false, view_varying: true })
            })?);
        let model = Self { spec: spec(&cfg, vision.is_some(), mtp.as_ref(), &expert_storage, checkpoint), cfg, contracts,
            core, draft_shapes, routed_bytes, expert_storage };
        // Open is structural: every contract member must be present by name, so
        // a missing tensor is a typed open error that names it. Exact dtype and
        // shape agreement and unknown tensors are `accepts` verdicts, reported
        // per tensor in the census (`--files` keeps working on a drifted quant).
        let tower_present = checkpoint.tensor_names().any(|name| name.starts_with(VISION));
        for (stem, contract) in &model.contracts {
            // The bundled tower is optional: a text-only role (or a text-only
            // publication) omits every `model.visual.*` tensor together.
            if contract.role.component == Component::Vision && !tower_present { continue; }
            if model.core.contains_key(stem) { continue; }
            match contract.storage {
                Storage::Experts => {
                    let layer = contract.role.layer.expect("routed experts are per layer");
                    let present = match model.expert_storage[layer] {
                        ExpertStorage::Exl3 { .. } => {
                            let projection = if stem.ends_with(".w2") { "down_proj" } else { "gate_proj" };
                            checkpoint.contains_tensor(&format!("{TEXT}layers.{layer}.mlp.experts.0.{projection}.trellis"))
                        }
                        _ => checkpoint.contains_tensor(&format!("{stem}_weight")),
                    };
                    ensure!(present, "Inkling 2 checkpoint lacks {stem} (routed_expert)");
                }
                _ => {
                    // Members stored without a `.weight` suffix: the relative projection,
                    // conv taps, layer-scale gammas, residual queries and the ViT's
                    // class/position embeddings (its patch embedding is a linear weight).
                    let bare = stem.ends_with(".proj") || stem.ends_with(".static_w") || stem.ends_with(".weight_proj")
                        || stem.ends_with(".gamma") || stem.contains(".attn_res.")
                        || (stem.ends_with("_embedding") && !stem.ends_with("patch_embedding"));
                    let name = if contract.scale_member { format!("{stem}.scale") } else if bare { stem.clone() }
                        else { format!("{stem}.weight") };
                    ensure!(checkpoint.contains_tensor(&name), "Inkling 2 checkpoint lacks {name} ({:?})", contract.role.component);
                    for companion in &contract.companions {
                        let name = format!("{stem}.{companion}");
                        ensure!(checkpoint.contains_tensor(&name), "Inkling 2 checkpoint lacks {name} ({:?})", contract.role.component);
                    }
                }
            }
        }
        Ok(model)
    }

    fn contract(&self, stem: &str) -> Option<&Contract> {
        self.contracts.get(stem).or_else(|| stem.strip_suffix(".weight").and_then(|s| self.contracts.get(s)))
    }

    /// Routed layers in order (every Inkling 2 layer is routed).
    pub fn routed(&self) -> Vec<usize> { (0..self.cfg.layers).collect() }
}

/// A layer's routed-expert storage from its own headers: `w13_weight_amax`
/// marks native NVFP4, a per-expert EXL3 trellis marks K-bit experts, and the
/// E4M3 fused tensor is MXFP8. The quantization metadata is never consulted.
pub fn expert_storage(checkpoint: &Checkpoint, layer: usize) -> Result<ExpertStorage> {
    let stem = expert_stem(layer, "w13");
    if let Some(header) = checkpoint.header(&format!("{TEXT}layers.{layer}.mlp.experts.0.gate_proj.trellis")) {
        let bits = header.shape.get(2).map(|rows| rows / 16).filter(|bits| (1..=8).contains(bits));
        return bits.map(|bits| ExpertStorage::Exl3 { bits })
            .ok_or_else(|| anyhow::anyhow!("{}: EXL3 trellis shape {:?} encodes no width", header.name, header.shape));
    }
    let weight = checkpoint.header(&format!("{stem}_weight"))
        .ok_or_else(|| anyhow::anyhow!("Inkling 2 checkpoint lacks {stem}_weight (routed_expert)"))?;
    Ok(match weight.dtype {
        cuteafd_core::DType::F8E4M3 => ExpertStorage::Mxfp8,
        cuteafd_core::DType::U8 if checkpoint.contains_tensor(&format!("{stem}_weight_amax")) => ExpertStorage::Nvfp4,
        ref dtype => anyhow::bail!("{stem}_weight: unsupported Inkling 2 expert storage {dtype:?}"),
    })
}

fn spec(cfg: &Inkling2Config, vision: bool, mtp: Option<&Inkling2MtpConfig>, storage: &[ExpertStorage],
    checkpoint: &Checkpoint) -> ModelSpec {
    let layers = (0..cfg.layers).map(|layer| LayerSpec {
        attention: if cfg.local[layer] {
            AttentionKind::SlidingGqa { heads: cfg.heads, kv_heads: cfg.kv_heads, head_dim: cfg.head_dim,
                window: cfg.window, sinks: true }
        } else {
            AttentionKind::Gqa { heads: cfg.heads, kv_heads: cfg.kv_heads, head_dim: cfg.head_dim }
        },
        ffn: FfnKind::Moe,
        rope: None,
    }).collect();
    let mut formats = BTreeMap::<String, Vec<usize>>::new();
    for (layer, storage) in storage.iter().enumerate() {
        let name = match storage {
            ExpertStorage::Mxfp8 => "MXFP8 W8A8".to_string(),
            ExpertStorage::Nvfp4 => "native NVFP4 W4A4 (per-token amax, fouroversix)".to_string(),
            ExpertStorage::Exl3 { bits } => format!("EXL3 K{bits}"),
        };
        formats.entry(name).or_default().push(layer);
    }
    let mut notes = vec![
        format!("attention: GQA {}/{} x {} on every layer; {} sliding-window-{} layers and {} global layers {:?} with \
            relative-position bias (d_rel {}, extent {}), per-token per-head sinks, sigmoid output gate, q/k L2 clip {:.3}, \
            r L2 clip {}, short K/V convolutions (kernel {}; dynamic per-token taps on global layers)",
            cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.local_layers(), cfg.window, cfg.global_layers().len(),
            cfg.global_layers(), cfg.d_rel, cfg.rel_extent, cfg.qk_l2_clip, cfg.rel_l2_clip, cfg.sconv_kernel),
        format!("residuals: softmax mixes over {}-layer blocks (F32 queries); per-layer attn_sconv/mlp_sconv", cfg.res_block),
        format!("MoE: sigmoid + bias top-{} of {}, log-sigmoid softmax weights x {}; SiTU (gate softcap {}, up softcap {}); \
            fused interleaved w13 (even rows gate, odd rows up); route weight before the down-projection input quantization",
            cfg.topk, cfg.experts, cfg.route_scale, cfg.gate_softcap, cfg.up_softcap),
        format!("routed expert storage by layer: {}", formats.iter().map(|(name, layers)| {
            let (first, last) = (layers[0], layers[layers.len() - 1]);
            if layers.len() == last - first + 1 { format!("{name} layers {first}..={last}") } else { format!("{name} layers {layers:?}") }
        }).collect::<Vec<_>>().join("; ")),
        format!("head: logits trimmed to {} of {} stored rows, softcap {}", cfg.unpadded_vocab_size, cfg.vocab_size, cfg.final_softcap),
    ];
    if let Some((floor, alpha)) = cfg.log_scaling {
        notes.push(format!("global layers scale q and r by 1 + {alpha} ln(max(1, (pos + 1) / {floor}))"));
    }
    if let Some(mtp) = mtp {
        notes.push(format!("bundled dSpark drafter (mtp.safetensors): {} dense layers (local {:?}, window {}), block {}, \
            rnn_hidden Markov head rank {}, target feature taps {:?}", mtp.layers, mtp.local.iter().enumerate()
            .filter(|(_, l)| **l).map(|(i, _)| i).collect::<Vec<_>>(), mtp.window, mtp.block, mtp.markov_rank, mtp.target_layers));
    }
    ModelSpec {
        family: "inkling2",
        architecture: checkpoint.architectures().first().cloned().unwrap_or_default(),
        hidden: cfg.hidden,
        vocab: cfg.vocab_size,
        layers,
        moe: Some(MoeSpec {
            experts: cfg.experts,
            top_k: cfg.topk,
            intermediate: cfg.intermediate,
            shared_experts: 0,
            shared_intermediate: 0,
            scoring: "sigmoid + bias for selection; log-sigmoid softmax weights".into(),
            routed_scaling: Some(cfg.route_scale),
            groups: None,
        }),
        speculator: mtp.map(|m| SpeculatorSpec::BundledDspark { layers: m.layers }),
        tables: Vec::new(),
        vision,
        notes,
    }
}

impl Family for Inkling2 {
    fn launch_description(&self, config: &serde_json::Value) -> anyhow::Result<cuteafd_loader_plan::plan::spec::LaunchDescription> {
        let model_type = config.get("model_type").and_then(serde_json::Value::as_str).unwrap_or("?");
        if model_type != "inkling2" { anyhow::bail!("not inkling2"); }
        let cfg = crate::families::inkling2::Inkling2Config::from_hf(config)?;
        Ok(cuteafd_loader_plan::plan::spec::LaunchDescription {
            family: "inkling2", model_type: model_type.to_owned(), first_expert_layer: 0, last_expert_layer: Some(cfg.layers - 1),
        })
    }

    fn eager_expert_header(&self, name: &str) -> bool {
        let Some(tail) = name.strip_prefix("model.llm.layers.") else { return false; };
        let Some((layer, tail)) = tail.split_once(".mlp.experts.") else { return false; };
        layer.parse::<usize>().is_ok() && matches!(tail, "w13_weight" | "w2_weight"
            | "0.gate_proj.trellis" | "0.up_proj.trellis" | "0.down_proj.trellis")
    }
    fn decode_lanes(&self) -> cuteafd_loader_plan::plan::decode_lanes::LaneSupport {
        cuteafd_loader_plan::plan::decode_lanes::LaneSupport::One {
            reason: "decode shares the one Spark link with every prefill wave; a second lane needs its own decode \
                link, decode workspaces and drafter scratch, and no two-lane A/B exists yet (#1930)" }
    }
    fn decode_rows(&self) -> cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport {
        cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport::fixed(
            128,
            7,
            "Inkling 2 coordinator decode programs cover 128 rows (missing inkling2_*_m256 export)",
        )
    }
    fn spark_decode(&self) -> Option<cuteafd_loader_plan::plan::spark_executions::SparkDecode> {
        Some(cuteafd_loader_plan::plan::spark_executions::SparkDecode { rows: 64 })
    }
    fn id(&self) -> &'static str { "inkling2" }
    fn runtime(&self) -> RuntimeStatus { RuntimeStatus::Serving }
    fn detect(&self, checkpoint: &Checkpoint) -> bool {
        checkpoint.architectures().iter().any(|a| a == "Inkling2ForConditionalGeneration")
            || checkpoint.model_type() == Some("inkling2")
    }
    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
        Ok(Box::new(Model::open(checkpoint).map_err(ConfigError::from_anyhow)?))
    }
    fn classify(&self, spec: &ModelSpec, name: &str) -> Option<TensorRole> {
        if name.starts_with(VISION) { return Some(TensorRole::new(Component::Vision)); }
        if name.starts_with("mtp.") { return Some(TensorRole::new(Component::Speculator)); }
        let rest = text(name)?;
        if rest.starts_with("embed.") || rest.starts_with("embed_norm.") {
            return Some(TensorRole::new(if rest.starts_with("embed.") { Component::Embedding } else { Component::Norm }));
        }
        if rest.starts_with("unembed.") { return Some(TensorRole::new(Component::LmHead)); }
        if rest.starts_with("norm.") { return Some(TensorRole::new(Component::Norm)); }
        if let Some(query) = rest.strip_prefix("attn_res.") {
            if query == "output_query" { return Some(TensorRole::new(Component::ResidualMix)); }
            let (kind, index) = query.split_once('.')?;
            let index: usize = index.parse().ok()?;
            // attn_queries.{i} feeds layer i + 1; mlp_queries.{i} feeds layer i.
            let layer = if kind == "attn_queries" { index + 1 } else if kind == "mlp_queries" { index } else { return None };
            return (layer < spec.layers.len()).then(|| TensorRole::layer(Component::ResidualMix, layer));
        }
        let (layer, rest) = indexed(rest, "layers.")?;
        if layer >= spec.layers.len() { return None; }
        if let Some(expert) = rest.strip_prefix("mlp.experts.") {
            // Fused `w13_weight*` / `w2_weight*` tensors, or per-expert EXL3 modules.
            if let Some((expert, _)) = expert.split_once('.').filter(|(e, _)| e.parse::<usize>().is_ok()) {
                return Some(TensorRole::expert(Component::RoutedExpert, layer, expert.parse().ok()?));
            }
            return Some(TensorRole::layer(Component::RoutedExpert, layer));
        }
        let component = if rest.starts_with("mlp.gate.") { Component::Router }
            else if rest.starts_with("attn.") || rest.starts_with("attn_sconv.") || rest.starts_with("mlp_sconv.") { Component::Attention }
            else if rest.ends_with("_norm.weight") || rest == "mlp_norm.weight" || rest == "attn_norm.weight" { Component::Norm }
            else { return None; };
        Some(TensorRole::layer(component, layer))
    }
    fn component_hint(&self, component: Component) -> Option<Hint> {
        if component == Component::Speculator { return None; }
        let how = match component {
            Component::Attention => "Export the biased-sink GQA tile (per-token per-head sinks, distance-indexed additive bias, window 1024), the short-conv (static and dynamic taps), L2-clip and output-gate kernels; see #1930 measure-first notes.",
            Component::ResidualMix => "Generalize the Kimi attn_res softmax mix to hidden 4608 (#1934 S2).",
            Component::RoutedExpert => "Export routed MXFP8 W8A8 and native NVFP4 W4A4 (per-token amax, fouroversix) experts with SiTU and route-weight-before-FC2 quantization, and register the EXL3 K4 geometry (4608, 2304, 384, 8, situ); see #1930 kernel notes.",
            Component::Vision => "Wire the bundled PE-Lang ViT (2-D rotary, layer scale) and 2x2 merge projector through shared media admission with their own arena.",
            _ => "Add the Inkling 2 serving hooks over the shared scheduler, fixed-depth packed prefill and bounded graph cache; admit named owners and packed arenas through the shared recipe.",
        };
        Some(Hint { what: format!("Inkling 2 {} execution is not implemented in this build", component.label()), how: how.into() })
    }
    fn optional(&self, component: Component) -> bool {
        matches!(component, Component::Vision | Component::Speculator)
    }
    /// Native fused and EXL3 operands use the shared catalog; this capability
    /// validates storage and package selection, not serving qualification.
    fn expert_catalog(&self) -> bool { true }


    fn matches_expert_catalog_config(&self, config: &serde_json::Value) -> bool {
        config["model_type"] == "inkling2"
    }
    fn read_expert_catalog(
        &self,
        snapshot: &std::path::Path,
        config: &serde_json::Value,
        checkpoint: Option<&Checkpoint>,
    ) -> Option<anyhow::Result<cuteafd_loader_placement::OfficialV41Catalog>> {
        Some((|| {
            let cfg = crate::families::inkling2::Inkling2Config::from_hf(config)?;
            let shape = cuteafd_loader_io::RoutedExpertShape {
                layers: cfg.layers, first_layer: 0,
                experts: cfg.experts, topk: cfg.topk, hidden: cfg.hidden, intermediate: cfg.intermediate,
                draft_stages: 0, draft_experts: 0, activation: cuteafd_core::ExpertActivation::Situ4_25,
            };
            if config["quantization_config"]["quant_method"] == "exl3" {
                return cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3_catalog_or_read(snapshot, shape, &[4, 5], checkpoint);
            }
            cuteafd_loader_placement::families::deepseek_v41::v41_catalog::fp8_catalog(snapshot, shape)
        })())
    }
}

impl FamilyModel for Model {
    fn activation(&self, _layer: usize, _shared: bool) -> Option<cuteafd_core::FfnActivation> {
        Some(self.cfg.activation())
    }
    fn spec(&self) -> &ModelSpec { &self.spec }
    fn accepts(&self, role: &TensorRole, stem: &str, operand: &mut QuantOperand) -> Result<(), String> {
        if let Some(projection) = self.core.get(stem) {
            return cuteafd_loader_plan::plan::families::require(operand.exl3_bits() == Some(projection.bits)
                && operand.logical == [projection.stored_outputs, projection.shape[1]],
                || format!("{stem}: expected selected header-native K{} [{},{}]", projection.bits,
                    projection.stored_outputs, projection.shape[1]));
        }
        if role.component == Component::Speculator {
            let name = if self.draft_shapes.contains_key(stem) { stem.to_owned() } else { format!("{stem}.weight") };
            let shape = self.draft_shapes.get(&name)
                .ok_or_else(|| format!("{stem}: outside the Inkling recurrent drafter tensor contract"))?;
            let bias = self.draft_shapes.contains_key(&format!("{stem}.bias"));
            return cuteafd_loader_plan::plan::families::require(operand.logical == *shape && operand.is_plain(&[format::Encoding::Bf16])
                && operand.input_scale.is_none() && operand.companions == if bias { vec!["bias"] } else { Vec::<&str>::new() },
                || format!("{stem}: expected recurrent BF16 {shape:?}, found {}", cuteafd_loader_plan::plan::families::describe(operand)));
        }
        // Per-expert EXL3 modules carry the expert id in their stem; the
        // contract is keyed by the fused per-layer stem.
        let (lookup, exl3_expert) = match role.expert {
            Some(_) if role.component == Component::RoutedExpert => {
                let layer = role.layer.ok_or_else(|| format!("{stem}: routed expert without a layer"))?;
                let projection = cuteafd_loader_plan::plan::families::leaf(stem);
                let fused = match projection { "gate_proj" | "up_proj" => "w13", "down_proj" => "w2",
                    other => return Err(format!("{stem}: unknown Inkling 2 expert projection {other}")) };
                (expert_stem(layer, fused), Some(projection))
            }
            _ => (stem.to_owned(), None),
        };
        let contract = self.contract(&lookup)
            .ok_or_else(|| format!("{stem}: outside the Inkling 2 tensor contract ({})", cuteafd_loader_plan::plan::families::describe(operand)))?;
        cuteafd_loader_plan::plan::families::require(contract.role.component == role.component && contract.role.layer == role.layer, ||
            format!("{stem}: classified {:?}, the contract says {:?}", role.component, contract.role.component))?;
        let companions = operand.companions.iter().map(String::as_str).collect::<Vec<_>>();
        match contract.storage {
            Storage::Bf16 => cuteafd_loader_plan::plan::families::require(operand.logical == contract.shape && operand.is_plain(&[format::Encoding::Bf16])
                && operand.input_scale.is_none() && companions == contract.companions,
                || format!("{stem}: expected BF16 {:?}{}, found {}", contract.shape,
                    if contract.companions.is_empty() { String::new() } else { format!(" with {:?}", contract.companions) },
                    cuteafd_loader_plan::plan::families::describe(operand))),
            Storage::F32 => cuteafd_loader_plan::plan::families::require(operand.logical == contract.shape && operand.is_plain(&[format::Encoding::F32])
                && operand.input_scale.is_none() && companions == contract.companions,
                || format!("{stem}: expected F32 {:?}, found {}", contract.shape, cuteafd_loader_plan::plan::families::describe(operand))),
            Storage::Experts => {
                let layer = contract.role.layer.expect("routed experts are per layer");
                let [experts, n, k] = contract.shape[..] else { unreachable!("fused expert contract is [E, N, K]") };
                match (self.expert_storage[layer], exl3_expert) {
                    (ExpertStorage::Mxfp8, None) => cuteafd_loader_plan::plan::families::require(operand.logical == contract.shape
                        && operand.is_fp8_row_groups(32, &[ScaleEncoding::Ue8m0]) && operand.global_scale.is_none()
                        && operand.input_scale.is_none(),
                        || format!("{stem}: expected MXFP8 E4M3 [{experts}, {n}, {k}] with UE8M0 scales per row and 32 columns, found {}",
                            cuteafd_loader_plan::plan::families::describe(operand))),
                    (ExpertStorage::Nvfp4, None) => cuteafd_loader_plan::plan::families::require(operand.logical == contract.shape
                        && operand.is_inkling_nvfp4(),
                        || format!("{stem}: expected native NVFP4 [{experts}, {n}, {k}]: packed E2M1 U8, E4M3 per-16 scales, \
                            F32 per-expert amax and outer denominator, found {}", cuteafd_loader_plan::plan::families::describe(operand))),
                    (ExpertStorage::Exl3 { bits }, Some(projection)) => {
                        let rows = if projection == "down_proj" { n } else { n / 2 };
                        cuteafd_loader_plan::plan::families::require(operand.exl3_routed().is_some_and(|(actual, _)| actual == bits)
                            && operand.logical == vec![rows, k],
                            || format!("{stem}: expected EXL3 K{bits} [{rows}, {k}] (interleaved w13 split by row parity), found {}",
                                cuteafd_loader_plan::plan::families::describe(operand)))
                    }
                    (ExpertStorage::Exl3 { .. }, None) => Err(format!("{stem}: layer {layer} stores EXL3 experts per expert; a fused tensor is outside the contract")),
                    (_, Some(_)) => Err(format!("{stem}: layer {layer} stores fused experts; a per-expert module is outside the contract")),
                }
            }
        }
    }
    fn experts(&self, operand: &QuantOperand) -> Option<ExpertContract> {
        let (package, block) = if operand.is_fp8_row_groups(32, &[ScaleEncoding::Ue8m0]) {
            ("inkling2:mxfp8".to_owned(), 32)
        } else if operand.is_inkling_nvfp4() {
            ("inkling2:nvfp4a4".to_owned(), 16)
        } else if let Some((4, codebook)) = operand.exl3_routed() {
            (format!("inkling2:exl3-k45{}", codebook.package_suffix()), 128)
        } else { return None; };
        Some(ExpertContract {
            spark_worlds: cuteafd_loader_placement::plan::experts_core::spark_worlds(&package, self.cfg.intermediate),
            local: Ok(format!("Inkling 2 RTX expert onboarding ({package} whole/TP2 package)")),
            package, block,
        })
    }
    fn contract_admission(&self) -> bool { true }
    fn native_serving_admission(&self) -> bool { true }
    fn placement(&self, input: &cuteafd_loader_plan::plan::PlanInput, report: &mut cuteafd_loader_plan::plan::PlanReport,
        options: &mut cuteafd_loader_plan::plan::layout::LayoutOptions, requested: cuteafd_loader_plan::plan::ExpertPlacement)
        -> Option<anyhow::Result<cuteafd_core::memory_layout::MemoryLayout>> {
        Some(Ok(placement::layout(self, input, report, options, requested)))
    }
}
