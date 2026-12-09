//! Ling-3.2-flash (`bailing_moe_v3_vl` / `BailingMoeV3VLForConditionalGeneration`):
//! 63 KDA + 9 gated MLA layers, 4 dense then 68 group-routed MoE layers, one
//! NextN MTP layer and a bundled vision tower. Opens the official FP8 release
//! (E4M3 128 x 128 blocks with FP32 `weight_scale_inv`) and the plain
//! EXL3-K4 package (#515: MUL1 K4 routed experts, the FP8 core byte for byte)
//! from their own config and safetensors headers. Planned until the ling3
//! kernels (#503-#505), engine (#506), MTP executor (#508) and vision (#510) land.
use std::collections::BTreeMap;

use anyhow::{ensure, Result};
use cuteafd_core::FfnActivation;

use crate::families::ling3::{weights, Ling3Attention, Ling3Config};
use crate::formats::exl3_storage::Exl3Codebook;
use crate::plan::{checkpoint::Checkpoint, family::*, format::{self, QuantOperand}, spec::*};

mod placement;
#[cfg(test)]
pub(crate) mod tests;

pub struct Ling3;
pub static LING3: Ling3 = Ling3;

pub const PACKAGE_FP8: &str = "ling3:fp8";
pub const PACKAGE_EXL3: &str = "ling3:exl3-k4";

/// How one logical weight is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Storage {
    /// A projection: BF16 or E4M3 with FP32 128 x 128 block scales.
    Linear,
    /// A vector or small table kept in BF16 or F32 (norms, conv taps, A_log, biases).
    Plain,
    /// A routed expert projection: FP8 block 128 or EXL3 K4 MUL1.
    Routed,
}

pub(super) struct Model {
    cfg: Ling3Config,
    spec: ModelSpec,
    /// Logical shape and storage by stem.
    contract: BTreeMap<String, (Vec<usize>, Storage)>,
    /// The checkpoint stores the NextN layer (`model.layers.{layers}.eh_proj`).
    mtp: bool,
}

/// E4M3 with FP32 scales whose rows fit one partial 128-row block (the NextN
/// `g_proj` [64, 4096] with a [1, 32] grid): the same storage as block 128.
fn fp8_one_partial_block(operand: &QuantOperand) -> bool {
    operand.encoding == format::Encoding::E4m3 && operand.scale.as_ref().is_some_and(|scale| scale.cols == 128
        && scale.encoding == format::ScaleEncoding::F32
        && matches!(scale.rows, format::RowTiling::Uniform { rows } if operand.logical.first() == Some(&rows) && rows < 128))
}

fn add_linear(contract: &mut BTreeMap<String, (Vec<usize>, Storage)>, stem: String, n: usize, k: usize) {
    contract.insert(stem, (vec![n, k], Storage::Linear));
}

impl Model {
    fn open(checkpoint: &Checkpoint) -> Result<Self> {
        let cfg = Ling3Config::from_hf(&checkpoint.config)?;
        let mtp_stem = format!("{}{}.eh_proj.weight", weights::LAYERS, cfg.mtp_layer());
        let mtp = checkpoint.contains_tensor(&mtp_stem);
        let (h, v) = (cfg.hidden, cfg.vocab);
        let mut contract = BTreeMap::new();
        contract.insert("model.word_embeddings".into(), (vec![v, h], Storage::Linear));
        contract.insert("lm_head".into(), (vec![v, h], Storage::Linear));
        contract.insert("model.norm".into(), (vec![h], Storage::Plain));
        let heads = cfg.heads;
        let layers = cfg.layers + usize::from(mtp);
        for layer in 0..layers {
            let base = format!("{}{layer}", weights::LAYERS);
            let next = layer == cfg.layers;
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                contract.insert(format!("{base}.{norm}"), (vec![h], Storage::Plain));
            }
            let a = format!("{base}.attention");
            if !next && cfg.attention[layer] == Ling3Attention::Kda {
                let d = cfg.kda_width();
                for proj in ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj"] {
                    add_linear(&mut contract, format!("{a}.{proj}"), d, h);
                }
                add_linear(&mut contract, format!("{a}.b_proj"), heads, h);
                add_linear(&mut contract, format!("{a}.o_proj"), h, d);
                for conv in ["q_conv1d", "k_conv1d", "v_conv1d"] {
                    contract.insert(format!("{a}.{conv}"), (vec![d, 1, cfg.conv_kernel], Storage::Plain));
                }
                contract.insert(format!("{a}.A_log"), (vec![heads], Storage::Plain));
                contract.insert(format!("{a}.dt_bias"), (vec![d], Storage::Plain));
                contract.insert(format!("{a}.o_norm"), (vec![cfg.kda_head_dim], Storage::Plain));
            } else {
                add_linear(&mut contract, format!("{a}.q_a_proj"), cfg.q_lora_rank, h);
                add_linear(&mut contract, format!("{a}.q_b_proj"), heads * cfg.q_head_dim(), cfg.q_lora_rank);
                add_linear(&mut contract, format!("{a}.kv_a_proj_with_mqa"), cfg.kv_lora_rank + cfg.qk_rope_dim, h);
                add_linear(&mut contract, format!("{a}.kv_b_proj"), heads * (cfg.qk_nope_dim + cfg.v_head_dim),
                    cfg.kv_lora_rank);
                add_linear(&mut contract, format!("{a}.dense"), h, heads * cfg.v_head_dim);
                add_linear(&mut contract, format!("{a}.g_proj"), heads, h);
                contract.insert(format!("{a}.q_a_layernorm"), (vec![cfg.q_lora_rank], Storage::Plain));
                contract.insert(format!("{a}.kv_a_layernorm"), (vec![cfg.kv_lora_rank], Storage::Plain));
            }
            let m = format!("{base}.mlp");
            let ffn = |contract: &mut BTreeMap<_, _>, prefix: String, i: usize, storage: Storage| {
                for (proj, n, k) in [("gate_proj", i, h), ("up_proj", i, h), ("down_proj", h, i)] {
                    contract.insert(format!("{prefix}.{proj}"), (vec![n, k], storage));
                }
            };
            if !next && !cfg.is_moe(layer) {
                ffn(&mut contract, m, cfg.dense_intermediate, Storage::Linear);
                continue;
            }
            add_linear(&mut contract, format!("{m}.gate"), cfg.experts, h);
            contract.insert(format!("{m}.gate.expert_bias"), (vec![cfg.experts], Storage::Plain));
            ffn(&mut contract, format!("{m}.shared_experts"), cfg.shared_intermediate, Storage::Linear);
            for expert in 0..cfg.experts {
                ffn(&mut contract, format!("{m}.experts.{expert}"), cfg.moe_intermediate, Storage::Routed);
            }
            if next {
                add_linear(&mut contract, format!("{base}.eh_proj"), h, 2 * h);
                for norm in ["enorm", "hnorm", "final_layernorm"] {
                    contract.insert(format!("{base}.{norm}"), (vec![h], Storage::Plain));
                }
            }
        }
        // Open is structural: every contract stem has a member by name, so a
        // missing tensor is a typed open error naming it; dtype/shape drift is
        // an `accepts` verdict in the census.
        for stem in contract.keys() {
            let present = checkpoint.contains_tensor(&format!("{stem}.weight")) || checkpoint.contains_tensor(stem)
                || checkpoint.contains_tensor(&format!("{stem}.trellis"));
            ensure!(present, "Ling-3.2-flash checkpoint lacks {stem}");
        }
        let vision = cfg.vision.is_some() && checkpoint.contains_tensor("model.visual.patch_embed.proj.weight");
        let spec = spec(&cfg, mtp, vision, checkpoint);
        Ok(Self { cfg, spec, contract, mtp })
    }

    fn expected(&self, stem: &str) -> Option<&(Vec<usize>, Storage)> {
        self.contract.get(stem).or_else(|| stem.strip_suffix(".weight").and_then(|s| self.contract.get(s)))
    }

    pub(super) fn cfg(&self) -> &Ling3Config { &self.cfg }
    pub(super) fn has_mtp(&self) -> bool { self.mtp }
}

fn spec(cfg: &Ling3Config, mtp: bool, vision: bool, checkpoint: &Checkpoint) -> ModelSpec {
    let layers = (0..cfg.layers).map(|layer| LayerSpec {
        attention: match cfg.attention[layer] {
            Ling3Attention::Kda => AttentionKind::Kda,
            Ling3Attention::Mla => AttentionKind::Mla { rope: true, output_gate: true },
        },
        ffn: if cfg.is_moe(layer) { FfnKind::Moe } else { FfnKind::Dense { intermediate: cfg.dense_intermediate } },
        rope: (cfg.attention[layer] == Ling3Attention::Mla)
            .then_some(RopeSpec { dims: cfg.qk_rope_dim, theta: cfg.rope_theta }),
    }).collect();
    let clamped = cfg.clamped_layers();
    ModelSpec {
        family: "ling3",
        architecture: checkpoint.architectures().first().cloned().unwrap_or_default(),
        hidden: cfg.hidden,
        vocab: cfg.vocab,
        layers,
        moe: Some(MoeSpec {
            experts: cfg.experts,
            top_k: cfg.topk,
            intermediate: cfg.moe_intermediate,
            shared_experts: 1,
            shared_intermediate: cfg.shared_intermediate,
            scoring: "sigmoid (FP32 router), expert_bias for selection only, group-limited top-k, normalized".into(),
            routed_scaling: Some(cfg.routed_scaling),
            groups: Some((cfg.n_group, cfg.topk_group)),
        }),
        speculator: mtp.then_some(SpeculatorSpec::NativeMtp { layers: 1 }),
        tables: Vec::new(),
        vision,
        notes: vec![
            format!("{} layers: {} KDA ({} heads x {}, projected lower-bound decay {}, separate q/k/v short convs of {}) \
                + {} gated MLA at {:?} (q_lora {}, latent {} + RoPE {}, M-RoPE {:?}, head-wise sigmoid gate)",
                cfg.layers, cfg.kda_layers().len(), cfg.heads, cfg.kda_head_dim, cfg.kda_lower_bound, cfg.conv_kernel,
                cfg.mla_layers().len(), cfg.mla_layers(), cfg.q_lora_rank, cfg.kv_lora_rank, cfg.qk_rope_dim,
                cfg.mrope_section),
            format!("layers 0..{} dense SwiGLU ({}); {}..{} {} experts top-{} in {} groups (top-{} groups), I={}, \
                one shared expert I={}", cfg.first_dense, cfg.dense_intermediate, cfg.first_dense, cfg.layers,
                cfg.experts, cfg.topk, cfg.n_group, cfg.topk_group, cfg.moe_intermediate, cfg.shared_intermediate),
            format!("per-layer SwiGLU limits on layers {}..={} (routed and shared), unclamped elsewhere",
                clamped.first().copied().unwrap_or(0), clamped.last().copied().unwrap_or(0)),
            format!("routed expert width {} = ten 128-row blocks: Spark TP 2/5/10 slice evenly, TP 3/4/6/7/8 rotate whole \
                blocks by layer (balanced to one block over the {} routed layers); RTX onboarding holds whole layers \
                (1 RTX) or TP2 halves", cfg.moe_intermediate, cfg.routed_layers().len()),
        ],
    }
}

impl Family for Ling3 {
    fn id(&self) -> &'static str { "ling3" }
    fn runtime(&self) -> RuntimeStatus { RuntimeStatus::Planned }
    /// Unmeasured until the L8 engine measures its prefill waves (#506).
    fn prefill_limits(&self) -> crate::serving_capacity::prefill_waves::PrefillLimits { Default::default() }
    fn decode_lanes(&self) -> crate::plan::decode_lanes::LaneSupport {
        crate::plan::decode_lanes::LaneSupport::One {
            reason: "the ling3 engine (#506) starts with one decode lane; a second lane needs its own KDA \
                state lanes, workspaces and a two-lane A/B (#744)" }
    }
    fn decode_rows(&self) -> crate::plan::decode_rows::DecodeRowSupport {
        // Chained NextN drafts; L10a (#508) fixes the qualified depth.
        crate::plan::decode_rows::DecodeRowSupport::fixed(crate::families::ling3::cache::WIDE_DECODE_ROWS as u32, 3,
            "ling3 decode programs cover up to 128 rows (missing ling3_*_m256 export, #503)")
    }
    fn spark_decode(&self) -> Option<crate::plan::spark_executions::SparkDecode> {
        Some(crate::plan::spark_executions::SparkDecode { rows: crate::plan::decode_rows::DEFAULT_DECODE_ROWS })
    }
    fn attention_precision(&self) -> crate::plan::attention_precision::PrecisionSupport {
        crate::plan::attention_precision::MLA_BF16_ONLY
    }
    fn detect(&self, checkpoint: &Checkpoint) -> bool { Ling3Config::detect(&checkpoint.config) }
    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
        Ok(Box::new(Model::open(checkpoint).map_err(ConfigError::from_anyhow)?))
    }
    fn classify(&self, spec: &ModelSpec, name: &str) -> Option<TensorRole> {
        if name.starts_with("model.visual.") || name.starts_with("linear_proj.") {
            return Some(TensorRole::new(Component::Vision));
        }
        match name {
            weights::EMBEDDING => return Some(TensorRole::new(Component::Embedding)),
            weights::HEAD => return Some(TensorRole::new(Component::LmHead)),
            weights::FINAL_NORM => return Some(TensorRole::new(Component::Norm)),
            _ => {}
        }
        let (layer, rest) = name.strip_prefix(weights::LAYERS)?.split_once('.')?;
        let layer: usize = layer.parse().ok()?;
        let expert = rest.strip_prefix("mlp.experts.").and_then(|r| r.split_once('.'))
            .filter(|(_, member)| !member.is_empty()).and_then(|(e, _)| e.parse::<usize>().ok());
        if layer == spec.layers.len() {
            return Some(match expert {
                Some(expert) => TensorRole::expert(Component::SpeculatorExpert, layer, expert),
                None => TensorRole::layer(Component::Speculator, layer),
            });
        }
        let ffn = &spec.layers.get(layer)?.ffn;
        if let Some(expert) = expert {
            return (*ffn == FfnKind::Moe).then(|| TensorRole::expert(Component::RoutedExpert, layer, expert));
        }
        let component = match rest.split('.').next()? {
            "input_layernorm" | "post_attention_layernorm" => Component::Norm,
            "attention" => Component::Attention,
            "mlp" => {
                let tail = rest.strip_prefix("mlp.")?;
                match ffn {
                    FfnKind::Moe if tail.starts_with("gate.") => Component::Router,
                    FfnKind::Moe if tail.starts_with("shared_experts.") => Component::SharedExpert,
                    FfnKind::Dense { .. } if ["gate_proj.", "up_proj.", "down_proj."].iter().any(|p| tail.starts_with(p)) =>
                        Component::DenseFfn,
                    _ => return None,
                }
            }
            _ => return None,
        };
        Some(TensorRole::layer(component, layer))
    }
    fn component_hint(&self, component: Component) -> Option<Hint> {
        let (what, how) = match component {
            Component::Attention => ("KDA (projected lower-bound decay, Ling beta, full-rank output gate) and gated MLA \
                (64 heads at hidden 4096, interleaved M-RoPE, head-wise sigmoid gate) kernels",
                "L7a (#503): KDA 64x128 via the projected-decay seam and gated MLA with every MLA_KV_CACHE record."),
            Component::Router => ("group-limited top-k routing (8 groups, top-4 groups, top-8 of 512 experts) in the engine",
                "L7b (#504): cuteafd_router_select group-limited top-k is shared; ling3 wires it in L8 (#506)."),
            Component::RoutedExpert => ("per-layer SwiGLU-limit routed expert kernels (FP8 and EXL3 K4, Spark and RTX)",
                "L7c (#505): silu(gate) clamp-max L times up clamp +-L on layers 64-71, unclamped elsewhere."),
            Component::SharedExpert | Component::DenseFfn => ("per-layer SwiGLU-limit dense and shared FFN kernels",
                "L7c (#505) with the L8 engine (#506)."),
            Component::Speculator | Component::SpeculatorExpert => ("native NextN MTP executor",
                "L10a (#508): independent NextN owners with exact commit/rewind/restore; off until L10b (#516)."),
            Component::Vision => ("Ling vision tower (norm-only merger) and linear_proj projector",
                "L12 (#510) on the shared Qwen3-VL tower."),
            Component::Embedding | Component::LmHead | Component::Norm => return None,
            _ => ("execution", "L8 (#506)."),
        };
        Some(Hint { what: format!("Ling-3.2-flash {what} not implemented in this build"), how: how.into() })
    }
    fn optional(&self, component: Component) -> bool {
        matches!(component, Component::Speculator | Component::SpeculatorExpert | Component::Vision)
    }
}

impl FamilyModel for Model {
    fn spec(&self) -> &ModelSpec { &self.spec }
    fn contract_admission(&self) -> bool { true }
    fn admits_expert_packages(&self) -> bool { true }
    fn activation(&self, layer: usize, shared: bool) -> Option<FfnActivation> {
        (layer <= self.cfg.layers).then(|| match self.cfg.swiglu_limit(layer, shared) {
            Some(limit) => FfnActivation::SiluPostClampFp32Product { limit },
            None => FfnActivation::SiluBf16Product { limit: None },
        })
    }
    fn accepts(&self, role: &TensorRole, stem: &str, operand: &mut QuantOperand) -> Result<(), String> {
        if role.component == Component::Vision {
            // The tower's own contract (shapes, the norm-only merger) is L12's (#510).
            return super::require(operand.is_plain(&[format::Encoding::Bf16, format::Encoding::F32])
                && operand.input_scale.is_none(), || format!("{stem}: expected plain BF16/F32 vision weight, found {}",
                    super::describe(operand)));
        }
        let (shape, storage) = self.expected(stem)
            .ok_or_else(|| format!("{stem}: outside the Ling-3.2-flash tensor contract ({})", super::describe(operand)))?;
        let shape_ok = operand.logical == *shape;
        let ok = match storage {
            Storage::Plain => operand.is_plain(&[format::Encoding::Bf16, format::Encoding::F32]),
            Storage::Linear => operand.is_plain(&[format::Encoding::Bf16]) || super::fp8_f32_block128(operand)
                || fp8_one_partial_block(operand),
            Storage::Routed => super::fp8_f32_block128(operand)
                || operand.exl3_routed() == Some((4, Exl3Codebook::Mul1)),
        } && operand.input_scale.is_none();
        super::require(shape_ok && ok, || format!("{stem}: expected {storage:?} {shape:?}, found {}",
            super::describe(operand)))
    }
    fn experts(&self, operand: &QuantOperand) -> Option<ExpertContract> {
        let package = if super::fp8_f32_block128(operand) { PACKAGE_FP8 }
            else if operand.exl3_routed() == Some((4, Exl3Codebook::Mul1)) { PACKAGE_EXL3 }
            else { return None };
        Some(ExpertContract {
            package: package.into(),
            block: weights::BLOCK,
            // LayerShard slices whole 128-row blocks of the 1280 width on every transport world.
            spark_worlds: crate::plan::experts::TRANSPORT_WORLDS.into_iter()
                .filter(|&world| world <= self.cfg.moe_intermediate / weights::BLOCK).collect(),
            local: Ok("ling3 RTX onboarding: whole layers on one RTX, TP2 halves on two (kernels #505)".into()),
        })
    }
    fn cache_geometry(&self, options: crate::serving_capacity::CacheOptions)
        -> Result<Option<crate::serving_capacity::FamilyCacheGeometry>, crate::serving_capacity::CacheGeometryError> {
        use crate::serving_capacity::{CacheGeometryError, FamilyCacheGeometry, KvPlacement};
        use crate::families::ling3::cache;
        let ranks = options.coordinator_ranks;
        if !matches!(ranks, 1 | 2) {
            return Err(CacheGeometryError::Unsupported { family: "ling3", what: "one RTX or a two-RTX KDA head split" });
        }
        let state = if options.kda_state_bytes == 2 { cache::KdaState::Bf16 } else { cache::KdaState::F32 };
        let rows = options.decode_rows.max(1);
        let geometry = (0..ranks).map(|rank| cache::rank_geometry(&self.cfg, rank, ranks, options.mla_kv, state, rows))
            .collect::<Result<Vec<_>>>()
            .map_err(|_| CacheGeometryError::Unsupported { family: "ling3", what: "MLA record at these decode rows" })?;
        Ok(Some(FamilyCacheGeometry { logical_unit_rows: cache::PAGE_ROWS,
            placement: if ranks == 1 { KvPlacement::SingleDevice } else { KvPlacement::PartitionedLayers },
            ranks: geometry }))
    }
    fn placement(&self, input: &crate::plan::PlanInput, report: &mut crate::plan::PlanReport,
        options: &mut crate::plan::layout::LayoutOptions, requested: crate::plan::ExpertPlacement)
        -> Option<Result<cuteafd_core::memory_layout::MemoryLayout>> {
        Some(Ok(placement::layout(self, input, report, options, requested)))
    }
}
