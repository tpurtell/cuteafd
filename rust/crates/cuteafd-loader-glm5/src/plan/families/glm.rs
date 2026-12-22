//! GLM 5.x (`glm_moe_dsa`): MLA + DeepSeek Sparse Attention indexers.
use anyhow::Result;
use serde_json::Value;

use cuteafd_loader_plan::plan::families::{bf16, bf16_or_fp8_block128, describe, fp8_f32_block128, leaf, require, routed_shape};
use crate::{families::glm5::GlmDsaConfig, families::glm5::GlmIndexer};
use cuteafd_loader_placement::{plan::checkpoint::opt_usize_field, plan::checkpoint::usize_field, plan::checkpoint::Checkpoint};
use cuteafd_loader_placement::plan::experts_core::spark_worlds;
use cuteafd_loader_plan::{plan::family::ConfigError, plan::family::ExpertContract, plan::family::Exlr8Execution, plan::family::Family, plan::family::FamilyModel, plan::family::Hint, plan::family::RuntimeStatus};
use cuteafd_loader_placement::{plan::format::QuantOperand, plan::format::ScaleEncoding};
use cuteafd_loader_placement::plan::names::indexed;
use cuteafd_loader_plan::plan::spec::*;

pub struct Glm;

/// GLM 5.x: serve-glm / glm-golden on the glm coordinator programs.
pub static GLM5: Glm = Glm;

fn strip_model_prefix(name: &str) -> Option<&str> {
    name.strip_prefix("model.language_model.").or_else(|| name.strip_prefix("model."))
}

/// Native MTP is unused with these families' external drafters.
pub fn native_mtp_role(layers: usize, name: &str) -> Option<TensorRole> {
    let (layer, rest) = indexed(strip_model_prefix(name)?, "layers.")?;
    if layer < layers { return None; }
    Some(if let Some((expert, _)) = indexed(rest, "mlp.experts.") {
        TensorRole::expert(Component::SpeculatorExpert, layer, expert)
    } else { TensorRole::layer(Component::Speculator, layer) })
}

impl Family for Glm {
    fn launch_description(&self, config: &serde_json::Value) -> anyhow::Result<cuteafd_loader_plan::plan::spec::LaunchDescription> {
        let model_type = config.get("model_type").and_then(serde_json::Value::as_str).unwrap_or("?");
        if model_type != "glm_moe_dsa" { anyhow::bail!("not glm5"); }
        let cfg = crate::families::glm5::GlmDsaConfig::from_hf(config)?;
        Ok(cuteafd_loader_plan::plan::spec::LaunchDescription {
            family: "glm5", model_type: model_type.to_owned(), first_expert_layer: cfg.first_moe_layer, last_expert_layer: None,
        })
    }

    fn eager_native_core_headers(&self) -> bool { true }
    fn fp8_native_mtp_layers(&self, config: &Value)
        -> Option<(&'static str, std::ops::Range<usize>)> {
        let text = config.get("text_config").unwrap_or(config);
        let first = opt_usize_field(text, "num_hidden_layers")?;
        let count = opt_usize_field(text, "num_nextn_predict_layers")?;
        Some(("model.layers.", first..first.checked_add(count)?))
    }
    fn fp8_prefill_groups(&self) -> &'static [cuteafd_loader_plan::plan::fp8_prefill::Group] {
        cuteafd_loader_plan::plan::fp8_prefill::GLM_GROUPS
    }
    fn native_head_widths(&self) -> &'static [usize] {
        crate::families::glm5::core::NATIVE_CORE_WIDTHS
    }
    fn exlr8_execution(&self) -> Exlr8Execution {
        Exlr8Execution { dense_worlds: &[1, 2], onboard_worlds: &[1, 2] }
    }
    fn decode_lanes(&self) -> cuteafd_loader_plan::plan::decode_lanes::LaneSupport {
        cuteafd_loader_plan::plan::decode_lanes::LaneSupport::One {
            reason: "a second lane needs its own graph set, about 3 GiB per GPU today (213 shapes), more than one onboarded layer (2.26 GiB per GPU), and the big dense core leaves little round trip to hide (predicted loss, #705, #744)",
        }
    }
    fn decode_rows(&self) -> cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport {
        cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport::fixed(
            128,
            7,
            "GLM 5.3 coordinator decode programs cover up to 128 rows (glm*_m128 / glm2_*_m128; missing glm*_m256 export)",
        )
    }
    fn attention_precision(&self) -> cuteafd_loader_plan::plan::attention_precision::PrecisionSupport {
        cuteafd_loader_plan::plan::attention_precision::MLA
    }
    fn spark_decode(&self) -> Option<cuteafd_loader_plan::plan::spark_executions::SparkDecode> {
        Some(cuteafd_loader_plan::plan::spark_executions::SparkDecode { rows: cuteafd_loader_placement::placement::shared_helpers::GLM_DECODE_ROWS as u32 })
    }
    fn id(&self) -> &'static str { "glm5" }
    fn media_cache_headroom(&self) -> bool { false }
    fn runtime(&self) -> RuntimeStatus { RuntimeStatus::Serving }
    fn expert_catalog(&self) -> bool { true }
    fn optional(&self, component: Component) -> bool {
        matches!(component, Component::Speculator | Component::SpeculatorExpert | Component::Vision)
    }
    fn detect(&self, checkpoint: &Checkpoint) -> bool {
        checkpoint.architectures().iter().any(|arch| arch == "GlmMoeDsaForCausalLM")
    }
    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
        Ok(Box::new(self.model(checkpoint).map_err(ConfigError::from_anyhow)?))
    }
    fn classify(&self, spec: &ModelSpec, name: &str) -> Option<TensorRole> {
        use Component::*;
        if name.starts_with("lm_head.") {
            return Some(TensorRole::new(LmHead));
        }
        if name.starts_with("model.visual.") || name.starts_with("visual.") || name.starts_with("model.vision") {
            return Some(TensorRole::new(Vision));
        }
        if let Some(role) = native_mtp_role(spec.layers.len(), name) { return Some(role); }
        let name = strip_model_prefix(name)?;
        match name {
            "embed_tokens.weight" => return Some(TensorRole::new(Embedding)),
            "norm.weight" => return Some(TensorRole::new(Norm)),
            _ => {}
        }
        let (layer, rest) = indexed(name, "layers.")?;
        if let Some((expert, _)) = indexed(rest, "mlp.experts.") {
            return Some(TensorRole::expert(RoutedExpert, layer, expert));
        }
        let component = if rest.starts_with("self_attn.indexer.") {
            Indexer
        } else if rest.starts_with("self_attn.") {
            Attention
        } else if rest.starts_with("mlp.gate.") {
            Router
        } else if rest.starts_with("mlp.shared_experts.") {
            SharedExpert
        } else if rest.starts_with("mlp.") {
            DenseFfn
        } else if rest.starts_with("hc_") {
            HyperConnection
        } else if rest.ends_with("layernorm.weight") {
            Norm
        } else {
            Other
        };
        Some(TensorRole::layer(component, layer))
    }
    fn component_hint_for(&self, _spec: &ModelSpec, component: Component, formats: &[String]) -> Option<Hint> {
        let modelopt = formats.iter().any(|f| f.starts_with("nvfp4") || f.starts_with("fp8-tensor"));
        if component != Component::RoutedExpert && modelopt {
            return Some(Hint {
                what: format!("{} stored as {} (a ModelOpt release's dense parts)", component.label(), formats.join(", ")),
                how: "PLAN.md Phase 5 S2: serve-glm prefills per-tensor FP8 MLPs as static W8A8 and quantizes BF16 \
                     selected original MC core weights to FP8 blocks at load; unselected operands stay native.".into(),
            });
        }
        self.component_hint(component)
    }
    fn component_hint(&self, component: Component) -> Option<Hint> {
        let glmrt = "../glmrt (the GLM-5.3 engine this family ports from)";
        let (what, how) = match component {
            Component::Attention | Component::Indexer => (
                "MLA with DeepSeek Sparse Attention indexer".to_string(),
                format!("Port from {glmrt}: native/cuda/kernels/dsa_indexer.cu and the real_full \
                 attention/mla.rs + attention/residual/dsa_indexer.rs path. b12x: attention/sparse_mla, \
                 dsa_indexer. Shared indexer layers reuse the previous full layer's selection \
                 (indexer_types)."),
            ),
            Component::RoutedExpert => (
                "top-8 sigmoid routed experts".to_string(),
                format!("Spark expertd-native is specialized to V4.1 geometry. Export b12x fused_moe for \
                 this geometry (see the model spec) and format; {glmrt} has mixed EXL3 K3/K4 top-8 \
                 dispatch (native/cuda/kernels/b12x_mixed_aot.h, b12x_direct.cu) and loader layouts \
                 (loader exl3_format.rs Glm53Exl3MixedTp4LayerLayout)."),
            ),
            Component::Router => (
                "sigmoid noaux_tc router with e_score_correction_bias, routed scale 2.5".to_string(),
                format!("{glmrt} native/cuda/kernels/router.cu implements the top-8 path."),
            ),
            Component::Speculator | Component::SpeculatorExpert => (
                "native MTP layer; DFlash2 external drafter preferred".to_string(),
                format!("{glmrt} commands/real_full/{{mtp,dflash*}}.rs. DFlash2 (incoai/GLM-5.3-DFlash2) \
                 is the measured best speculator for GLM-5.3."),
            ),
            Component::DenseFfn | Component::SharedExpert => (
                "FP8 dense and shared FFN on the coordinator".to_string(),
                "b12x gemm block_fp8_linear covers 128x128 FP8 at M small; reuse V4.1's shared-expert \
                 path with this geometry.".to_string(),
            ),
            Component::HyperConnection => (
                "mHC hyper-connections".to_string(),
                "V4.1 mHC kernels (v41_hc) apply at this width.".to_string(),
            ),
            _ => return None,
        };
        Some(Hint { what, how })
    }


    fn matches_expert_catalog_config(&self, config: &serde_json::Value) -> bool {
        config.get("model_type").and_then(serde_json::Value::as_str) == Some("glm_moe_dsa")
    }
    fn read_expert_catalog(
        &self,
        snapshot: &std::path::Path,
        config: &serde_json::Value,
        checkpoint: Option<&Checkpoint>,
    ) -> Option<anyhow::Result<cuteafd_loader_placement::OfficialV41Catalog>> {
        use anyhow::{ensure, Context};
        Some((|| {
            let cfg = GlmDsaConfig::from_hf(config)?;
            let dense: Vec<bool> = (0..cfg.layers).map(|layer| layer < cfg.first_moe_layer).collect();
            let first_layer = dense.iter().position(|dense| !dense).context("GLM config has no MoE layer")?;
            ensure!(dense[first_layer..].iter().all(|dense| !dense), "GLM MoE layers must follow the dense ones");
            let mut shape = cuteafd_loader_io::RoutedExpertShape {
                layers: cfg.layers, first_layer, experts: cfg.experts, topk: cfg.topk,
                hidden: cfg.hidden, intermediate: cfg.moe_intermediate,
                draft_stages: 0, draft_experts: 0, activation: cuteafd_core::ExpertActivation::SiluUnclamped,
            };
            let format = match checkpoint.and_then(|cp| cp.view.as_ref()) {
                Some(view) => cuteafd_loader_placement::plan::checkpoint::CheckpointFormat::detect_view(view)?,
                None => cuteafd_loader_placement::plan::checkpoint::CheckpointFormat::detect(snapshot)?,
            };
            if format == cuteafd_loader_placement::plan::checkpoint::CheckpointFormat::Exlr8 {
                let (_, _, family) = cuteafd_loader_placement::plan::exlr8::native::family_geometry(config)?;
                Checkpoint::inventory(snapshot)?;
                let draft_layers = cuteafd_loader_placement::plan::exlr8::draft_layers(snapshot, config)?;
                shape.draft_stages = if family == cuteafd_ffi::exlr8::KernelFamily::GlmFlash { 0 } else { draft_layers.len() };
                shape.draft_experts = if shape.draft_stages == 0 { 0 } else { shape.experts };
                return Ok(cuteafd_loader_placement::OfficialV41Catalog::from_exlr8(snapshot, shape));
            }
            if let Some(catalog) = cuteafd_loader_placement::families::deepseek_v41::v41_catalog::nvfp4_catalog(snapshot, config, shape)? {
                return Ok(catalog);
            }
            if config["quantization_config"]["quant_method"] == "fp8" {
                return cuteafd_loader_placement::families::deepseek_v41::v41_catalog::fp8_catalog(snapshot, shape);
            }
            ensure!(config["quantization_config"]["quant_method"] == "exl3",
                "GLM routed experts serve from EXL3 publications (e.g. wrldsuksgo2mars/GLM-5.3-EXL3-K4-v1),                  ModelOpt NVFP4 releases or, coordinator-local, from the official FP8 checkpoint");
            cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3_catalog_or_read(snapshot, shape, &[4, 5], checkpoint)
        })())
    }
}

impl Glm {
    fn model(&self, checkpoint: &Checkpoint) -> Result<GlmModel> {
        let text = checkpoint.text_config();
        let cfg = GlmDsaConfig::from_hf(&checkpoint.config)?;
        let layer_specs = (0..cfg.layers)
            .map(|layer| LayerSpec {
                attention: AttentionKind::MlaDsa { indexer: cfg.indexers[layer] == GlmIndexer::Full },
                ffn: if layer < cfg.first_moe_layer {
                    FfnKind::Dense { intermediate: cfg.dense_intermediate }
                } else {
                    FfnKind::Moe
                },
                rope: Some(RopeSpec { dims: cfg.qk_rope_head_dim, theta: cfg.rope_theta }),
            })
            .collect::<Vec<_>>();
        let moe = MoeSpec {
            experts: cfg.experts,
            top_k: cfg.topk,
            intermediate: cfg.moe_intermediate,
            shared_experts: cfg.shared_experts,
            shared_intermediate: cfg.moe_intermediate,
            scoring: "sigmoid".into(),
            routed_scaling: Some(cfg.routed_scale),
            groups: None,
        };
        let mtp = cfg.mtp_layers;
        let mut notes = Vec::new();
        if let Some(hc) = opt_usize_field(text, "hc_mult") {
            notes.push(format!(
                "mHC width {hc}, Sinkhorn {} iterations, final collapse hc_head",
                opt_usize_field(text, "hc_sinkhorn_iters").unwrap_or(0),
            ));
        }
        let rope = opt_usize_field(text, "qk_rope_head_dim").unwrap_or(0);
        let kv_lora = opt_usize_field(text, "kv_lora_rank").unwrap_or(0);
        notes.push(format!(
            "MLA q_lora {} kv_lora {kv_lora} rope {rope}, qk nope {} v {} (absorbed query {}; FP8 latent record \
             {} B: E4M3 + 4 FP32 group scales{})",
            opt_usize_field(text, "q_lora_rank").unwrap_or(0),
            opt_usize_field(text, "qk_nope_head_dim").unwrap_or(0),
            opt_usize_field(text, "v_head_dim").unwrap_or(0),
            kv_lora + rope,
            kv_lora + 4 * (kv_lora / 128) + 2 * rope,
            if rope > 0 { " + BF16 RoPE" } else { ", no RoPE" },
        ));
        let kpool = opt_usize_field(text, "index_kpool").unwrap_or(1);
        notes.push(format!(
            "DSA index top-k {}{}",
            opt_usize_field(text, "index_topk").unwrap_or(0),
            if kpool > 1 {
                format!(
                    " tokens = {} pools of {kpool} (gated softmax pool keys + learned position bias){}; \
                     dense causal up to {} tokens",
                    opt_usize_field(text, "index_topk").unwrap_or(0) / kpool,
                    if text.get("index_kpool_always_select_tail").and_then(Value::as_bool) == Some(true) {
                        ", plus the open tail pool"
                    } else {
                        ""
                    },
                    opt_usize_field(text, "index_topk").unwrap_or(0) + kpool - 1,
                )
            } else {
                String::new()
            },
        ));
        if let Some(limit) = text.get("swiglu_limit").and_then(Value::as_f64) {
            notes.push(format!(
                "SwiGLU clamp {limit} (gate <= {limit}, |up| <= {limit}) in dense, shared and routed experts"
            ));
        }
        let core_shapes = crate::families::glm5::core::expected(&cfg);
        Ok(GlmModel {
            cache_cfg: cfg,
            core_shapes,
            spec: ModelSpec {
                family: "glm5",
                architecture: "GlmMoeDsaForCausalLM".into(),
                hidden: usize_field(text, "hidden_size")?,
                vocab: usize_field(text, "vocab_size")?,
                layers: layer_specs,
                moe: Some(moe),
                speculator: (mtp > 0).then_some(SpeculatorSpec::NativeMtp { layers: mtp }),
                tables: Vec::new(),
                vision: checkpoint.config.get("vision_config").is_some(),
                notes,
            },
        })
    }
}

struct GlmModel {
    spec: ModelSpec,
    cache_cfg: GlmDsaConfig,
    core_shapes: std::collections::BTreeMap<String, Vec<usize>>,
}

const GLM5_DECODE_FP8: &[&str] = &["q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];

impl GlmModel {
    fn glm5(&self, stem: &str, operand: &QuantOperand) -> Result<(), String> {
        let name = leaf(stem);
        let indexer = stem.contains(".indexer.");
        if GLM5_DECODE_FP8.contains(&name) || (indexer && name == "wq_b") {
            let first_of_pair = matches!(name, "q_a_proj" | "gate_proj");
            let per_tensor = operand.encoding == cuteafd_loader_placement::plan::format::Encoding::E4m3
                && operand.scale.as_ref().is_some_and(|s| s.encoding == ScaleEncoding::F32 && s.grid.iter().product::<usize>() == 1);
            let stored = fp8_f32_block128(operand) || per_tensor
                || operand.is_plain(&[cuteafd_loader_placement::plan::format::Encoding::Bf16]);
            return require(stored && operand.matrix().is_some_and(|(rows, cols)| cols % 128 == 0
                && (!first_of_pair || rows % 128 == 0)), || {
                format!("serve-glm's decode programs read {name} as FP8 128x128 blocks (the checkpoint's FP8 blocks, \
                    per-tensor FP8, or BF16 quantized at load{}); found {}",
                    if first_of_pair { "; 128-row multiple" } else { "" }, describe(operand))
            });
        }
        match name {
            "kv_b_proj" | "wk" | "weights_proj" | "lm_head" => bf16_or_fp8_block128(operand, name),
            "gate" => bf16(operand, "the router weight"),
            "e_score_correction_bias" => require(operand.is_plain(&[cuteafd_loader_placement::plan::format::Encoding::F32]),
                || format!("the router bias must be FP32, found {}", describe(operand))),
            _ => bf16(operand, name),
        }
    }

    fn routed(&self, stem: &str, operand: &QuantOperand) -> Result<(), String> {
        let moe = self.spec.moe.as_ref().ok_or("no MoE geometry")?;
        let shape = routed_shape(stem, self.spec.hidden, moe.intermediate)
            .ok_or("not a routed projection (gate/up/down_proj)")?;
        require(operand.logical == shape, || format!("experts are {shape:?}, found {}", describe(operand)))?;
        if let Some((_, cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::FitqF32)) = operand.exl3_codebook() {
            return Err(format!(
                "glm5 {stem}: EXL3 FITQ routed experts are not supported (FITQ routed experts run on GLM 5.3 Flash only)"
            ));
        }
        require(operand.is_fp8_block(128, &[ScaleEncoding::F32, ScaleEncoding::Bf16])
            || operand.exl3_routed().is_some_and(|(bits, _)| (4..=5).contains(&bits))
            || matches!(operand.encoding, cuteafd_loader_placement::plan::format::Encoding::Exlr8 { bits: 2..=4 })
            || operand.is_nvfp4() && operand.scale.as_ref().is_some_and(|s| s.cols == 16), || {
            format!("routed experts run E4M3 with 128x128 scales, EXL3 K4-K5 or ModelOpt NVFP4 (group 16); found {}",
                describe(operand))
        })
    }
}

impl FamilyModel for GlmModel {
    fn contract_admission(&self) -> bool { true }
    fn admits_expert_packages(&self) -> bool { false }
    fn spec(&self) -> &ModelSpec { &self.spec }

    fn placement(&self, input: &cuteafd_loader_plan::plan::PlanInput, report: &mut cuteafd_loader_plan::plan::PlanReport,
        options: &mut cuteafd_loader_plan::plan::layout::LayoutOptions, _requested: cuteafd_loader_plan::plan::ExpertPlacement)
        -> Option<anyhow::Result<cuteafd_core::memory_layout::MemoryLayout>> {
        Some(Ok(crate::plan::layout::glm5::layout(report, self, input, options)))
    }

    fn cache_geometry(&self, options: cuteafd_loader_placement::serving_capacity::CacheOptions)
        -> Result<Option<cuteafd_loader_placement::serving_capacity::FamilyCacheGeometry>, cuteafd_loader_placement::serving_capacity::CacheGeometryError> {
        use cuteafd_loader_placement::serving_capacity::CacheGeometryError;
        use crate::serving_capacity::glm_cache_geometry;
        if options.native_mtp_layers > 0 {
            return Err(CacheGeometryError::Unsupported { family: "glm5", what: "native MTP is not executed; reserve DFlash separately" });
        }
        let cfg = self.cache_cfg.clone().with_kv_cache(options.mla_kv);
        glm_cache_geometry(&cfg, cfg.layers, options.coordinator_ranks).map(Some)
    }

    fn accepts(&self, role: &TensorRole, stem: &str, operand: &mut QuantOperand) -> Result<(), String> {
        match role.component {
            Component::RoutedExpert => self.routed(stem, operand),
            Component::Speculator | Component::SpeculatorExpert => {
                Err("the native MTP layer is not run (speculation uses a DFlash2 drafter)".into())
            }
            Component::Vision => Err("this GLM family's vision tower is not qualified".into()),
            _ if operand.exl3_codebook().is_some() => {
                let (bits, codebook) = operand.exl3_codebook().unwrap();
                require(matches!(codebook, cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mcg
                    | cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mul1), || format!(
                    "glm5 {stem}: unsupported dense core codebook {}", codebook.marker()))?;
                let widths = crate::families::glm5::core::NATIVE_CORE_WIDTHS;
                require(widths.contains(&bits), || format!(
                    "glm5 {stem}: unsupported dense core width K{bits}; shipping widths {widths:?}; add a native trellis_linear exporter program and family dispatch before loading this width"))?;
                let shape = self.core_shapes.get(&format!("{stem}.weight"))
                    .ok_or_else(|| format!("{stem}: outside GLM's native trellis core keep-list"))?;
                let padded = stem.ends_with(".self_attn.kv_a_proj_with_mqa")
                    && operand.logical == [shape[0].next_multiple_of(128), shape[1]];
                require(operand.logical == *shape || padded, || format!(
                    "{stem}: native trellis core shape {:?}, expected {shape:?} (kv_a may store N128 padding)", operand.logical))?;
                operand.logical = shape.clone();
                Ok(())
            }
            _ => self.glm5(stem, operand),
        }
    }

    fn experts(&self, operand: &QuantOperand) -> Option<ExpertContract> {
        let moe = self.spec.moe.as_ref()?;
        let expected = cuteafd_core::ExpertGeometry::GLM5;
        let geometry = cuteafd_core::ExpertGeometry {
            hidden: self.spec.hidden as u32,
            experts: moe.experts as u32,
            topk: moe.top_k as u32,
            intermediate: moe.intermediate as u32,
            layers: 0,
            activation: expected.activation,
        };
        if !geometry.same_shape(&expected) {
            return None;
        }
        let local = Err("serve-glm supports a solver-selected local RTX TP2 prefix, not standalone --local-experts placement".to_string());
        if operand.is_nvfp4() {
            return Some(ExpertContract {
                package: "glm:nvfp4".into(),
                block: 16,
                spark_worlds: spark_worlds("glm:nvfp4", moe.intermediate),
                local,
            });
        }
        if let Some((_, cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::FitqF32)) = operand.exl3_codebook() {
            return None;
        }
        if let Some((_, codebook)) = operand.exl3_routed() {
            let package = format!("glm:exl3-k45{}", codebook.package_suffix());
            return Some(ExpertContract {
                spark_worlds: spark_worlds(&package, moe.intermediate),
                package,
                block: 128,
                local,
            });
        }
        operand.is_fp8_block(128, &[ScaleEncoding::F32, ScaleEncoding::Bf16]).then(|| ExpertContract {
            package: "glm:fp8".into(),
            block: 128,
            spark_worlds: spark_worlds("glm:fp8", moe.intermediate),
            local,
        })
    }
}
