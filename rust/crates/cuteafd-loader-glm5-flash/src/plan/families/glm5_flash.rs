//! GLM 5.3 Flash (`glm5_next`): hybrid Kimi-Delta-Attention + DSA MLA with mHC.
use anyhow::Result;
use serde_json::Value;

use cuteafd_loader_plan::plan::families::{bf16, bf16_or_f32, bf16_or_fp8_block128, describe, fp8_f32_block128, leaf, require, routed_shape};
use crate::{families::glm5_flash::GlmNextAttention, families::glm5_flash::GlmNextConfig};
use cuteafd_loader_placement::{plan::checkpoint::opt_usize_field, plan::checkpoint::usize_field, plan::checkpoint::Checkpoint};
use cuteafd_loader_placement::plan::experts_core::spark_worlds;
use cuteafd_loader_plan::{plan::family::ConfigError, plan::family::ExpertContract, plan::family::Exlr8Execution, plan::family::Family, plan::family::FamilyModel, plan::family::Hint, plan::family::RuntimeStatus};
use cuteafd_loader_placement::{plan::format::QuantOperand, plan::format::ScaleEncoding};
use cuteafd_loader_placement::plan::names::indexed;
use cuteafd_loader_plan::plan::spec::*;

pub mod fitq2;

pub struct GlmFlash;

/// GLM 5.3 Flash: serve-glmf / glmf-golden on the glmf coordinator programs.
pub static GLM5_FLASH: GlmFlash = GlmFlash;

/// Shared GLM 5.3 Flash prefill capacity limits consumed identically by planner and engine.
pub fn flash_prefill_limits(expert_world: usize) -> cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits {
    cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits {
        max_waves: if expert_world == 0 { 1 } else { cuteafd_loader_placement::serving_capacity::prefill_waves::MAX_WAVES },
        ..cuteafd_loader_plan::plan::Family::prefill_limits(&GLM5_FLASH)
    }
}

fn str_list(config: &Value, key: &str) -> Vec<String> {
    config
        .get(key)
        .and_then(Value::as_array)
        .map(|values| values.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect())
        .unwrap_or_default()
}

fn strip_model_prefix(name: &str) -> Option<&str> {
    name.strip_prefix("model.language_model.").or_else(|| name.strip_prefix("model."))
}

fn native_mtp_role(layers: usize, name: &str) -> Option<TensorRole> {
    let (layer, rest) = indexed(strip_model_prefix(name)?, "layers.")?;
    if layer < layers { return None; }
    Some(if let Some((expert, _)) = indexed(rest, "mlp.experts.") {
        TensorRole::expert(Component::SpeculatorExpert, layer, expert)
    } else { TensorRole::layer(Component::Speculator, layer) })
}

impl Family for GlmFlash {
    fn fitq2_dense_slices(&self, view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        ranks: usize, attention: cuteafd_loader_placement::placement::AttentionPlacement)
        -> anyhow::Result<Option<cuteafd_loader_plan::plan::fitq2::DenseSlices>> {
        use cuteafd_loader_placement::formats::fitq2::dense_slices;
        use crate::families::glm5_flash::core::{expected, NATIVE_CORE_WIDTHS};
        let cfg = GlmNextConfig::from_hf(&view.config()?)?;
        dense_slices(view, ranks, &expected(&cfg), NATIVE_CORE_WIDTHS, |stem| fitq2::split(&cfg, stem, attention)).map(Some)
    }

    fn fitq2_executable_plan(&self, ctx: &cuteafd_loader_plan::plan::fitq2::Fitq2PlanContext<'_>)
        -> Result<Option<cuteafd_loader_plan::plan::fitq2::ExecutablePlan>> {
        fitq2::plan(ctx)
    }

    fn launch_description(&self, config: &serde_json::Value) -> anyhow::Result<cuteafd_loader_plan::plan::spec::LaunchDescription> {
        let model_type = config.get("model_type").and_then(serde_json::Value::as_str).unwrap_or("?");
        if model_type != "glm5_next" { anyhow::bail!("not glm5_flash"); }
        let cfg = crate::families::glm5_flash::GlmNextConfig::from_hf(config)?;
        let first = cfg.dense.iter().position(|dense| !dense).unwrap_or(cfg.layers);
        Ok(cuteafd_loader_plan::plan::spec::LaunchDescription {
            family: "glm5_flash", model_type: model_type.to_owned(), first_expert_layer: first, last_expert_layer: Some(cfg.layers - 1),
        })
    }

    fn eager_native_core_headers(&self) -> bool { true }
    fn fp8_native_mtp_layers(&self, config: &Value)
        -> Option<(&'static str, std::ops::Range<usize>)> {
        let text = config.get("text_config").unwrap_or(config);
        let first = opt_usize_field(text, "num_hidden_layers")?;
        let count = opt_usize_field(text, "num_nextn_predict_layers")?;
        Some(("model.language_model.layers.", first..first.checked_add(count)?))
    }
    fn fp8_prefill_groups(&self) -> &'static [cuteafd_loader_plan::plan::fp8_prefill::Group] {
        cuteafd_loader_plan::plan::fp8_prefill::GLMF_GROUPS
    }
    fn native_head_widths(&self) -> &'static [usize] {
        crate::families::glm5_flash::core::NATIVE_CORE_WIDTHS
    }
    fn exlr8_execution(&self) -> Exlr8Execution {
        Exlr8Execution { dense_worlds: &[1, 2], onboard_worlds: &[1, 2] }
    }
    fn decode_lanes(&self) -> cuteafd_loader_plan::plan::decode_lanes::LaneSupport {
        cuteafd_loader_plan::plan::decode_lanes::LaneSupport::One {
            reason: "the second lane is not wired yet: only the Spark-bound min card (1 RTX + 2 Sparks) can hide a round trip, and it is the OneOrTwo candidate awaiting its A/B; the 0-Spark layout has no exchange to hide (#744)",
        }
    }
    fn decode_rows(&self) -> cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport {
        cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport::fixed(
            128,
            7,
            "GLM Flash coordinator decode programs cover up to 128 rows (glmf*_m128 / glmf2_*_m128; missing glmf*_m256 export)",
        )
    }
    fn attention_precision(&self) -> cuteafd_loader_plan::plan::attention_precision::PrecisionSupport {
        cuteafd_loader_plan::plan::attention_precision::MLA
    }
    fn spark_decode(&self) -> Option<cuteafd_loader_plan::plan::spark_executions::SparkDecode> {
        Some(cuteafd_loader_plan::plan::spark_executions::SparkDecode { rows: crate::serving_capacity::GLMF_DECODE_ROWS as u32 })
    }
    fn id(&self) -> &'static str { "glm5_flash" }
    fn media_cache_headroom(&self) -> bool { true }
    fn runtime(&self) -> RuntimeStatus { RuntimeStatus::Serving }
    fn fp8_prefill_report(
        &self,
        checkpoint: &Checkpoint,
        policy: &cuteafd_loader_plan::plan::fp8_prefill::Policy,
        manifest: Option<&serde_json::Value>,
        ranks: usize,
        options: &cuteafd_loader_plan::plan::layout::LayoutOptions,
    ) -> Option<anyhow::Result<Vec<cuteafd_loader_plan::plan::fp8_prefill::Resolution>>> {
        Some((|| {
            let cfg = GlmNextConfig::from_hf(&checkpoint.config)?;
            crate::families::glm5_flash::fp8_prefill::flash_report(
                checkpoint,
                &cfg,
                policy,
                self.fp8_prefill_groups(),
                manifest,
                ranks,
                options.glmf_representation,
            )
        })())
    }

    fn placed_cache_geometry(
        &self,
        checkpoint: &Checkpoint,
        options: &cuteafd_loader_plan::plan::layout::LayoutOptions,
        attention: cuteafd_loader_placement::placement::AttentionPlacement,
        ranks: usize,
    ) -> Option<anyhow::Result<cuteafd_loader_placement::serving_capacity::FamilyCacheGeometry>> {
        use cuteafd_loader_placement::placement::AttentionPlacement;
        Some((|| {
            let cfg = GlmNextConfig::from_hf(&checkpoint.config)?.with_kv_cache(options.mla_kv)?;
            let index = match attention {
                AttentionPlacement::Context => cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Compact,
                AttentionPlacement::Heads if ranks == 2 => cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Keys,
                _ => options.glmf_index,
            };
            let glmf_program_rows = if options.decode_rows > 64 { 128 } else { 64 };
            Ok(crate::serving_capacity::glm_flash_placed_cache_geometry_rows(
                &cfg,
                cfg.layers,
                ranks,
                index,
                options.kda_state.bytes(),
                glmf_program_rows,
                attention,
                0,
            )?)
        })())
    }

    fn expert_catalog(&self) -> bool { true }
    fn optional(&self, component: Component) -> bool {
        matches!(component, Component::Speculator | Component::SpeculatorExpert | Component::Vision)
    }
    fn detect(&self, checkpoint: &Checkpoint) -> bool {
        checkpoint.architectures().iter().any(|arch| arch == "Glm5NextForConditionalGeneration")
    }
    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
        Ok(Box::new(self.model(checkpoint).map_err(ConfigError::from_anyhow)?))
    }
    fn classify(&self, spec: &ModelSpec, name: &str) -> Option<TensorRole> {
        use Component::*;
        if name.starts_with("lm_head.") {
            return Some(TensorRole::new(LmHead));
        }
        if is_vision(name) {
            return Some(TensorRole::new(Vision));
        }
        if let Some(role) = native_mtp_role(spec.layers.len(), name) { return Some(role); }
        let name = strip_model_prefix(name)?;
        if name.starts_with("embed_tokens.") {
            return Some(TensorRole::new(Embedding));
        }
        if name == "norm.weight" {
            return Some(TensorRole::new(Norm));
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
                how: "serve-glmf runs NVFP4 dense MLPs natively; MLA and dense/shared block projections run FP8 \
                     only: the checkpoint's E4M3 with FP32 128x128 scales (or --fp8-snapshot's), else BF16 \
                     quantized to those blocks at load (the only resident copy).".into(),
            });
        }
        self.component_hint(component)
    }
    fn component_hint(&self, component: Component) -> Option<Hint> {
        let glmrt = "../glmrt (the GLM-5.3 engine this family ports from)";
        let (what, how) = match component {
            Component::Attention => (
                "hybrid attention: Kimi Delta Attention (linear) layers plus MLA+DSA layers".to_string(),
                "Runs as the glmf programs (b12x integration/cuteafd/glmf.py: token-sequential KDA \
                 recurrence, no-RoPE MLA over 528-byte FP8 records, pooled indexer) in \
                 cuteafd-daemon src/glmf. Faster prefill: b12x sequence/kda_prefill (chunked) for \
                 the recurrence.".to_string(),
            ),
            Component::Speculator | Component::SpeculatorExpert => (
                "native MTP layer 45 (not run); external drafters: dSpark \
                 RedHatAI/GLM-5.3-Flash-speculator.dspark-preview, DFlash2 incoai/GLM-5.3-Flash-DFlash2".to_string(),
                "serve-glmf --draft SNAP drafts with either (run-family picks each checkpoint's measured best); \
                 KDA state rolls back by verify-by-replay of the kept rows (families/glm5_flash).".to_string(),
            ),
            Component::Indexer => (
                "DSA indexer over 4-token key pools".to_string(),
                "Pool keys are a per-channel softmax over each complete pool of LayerNorm(wk x) weighted by \
                 index_kpool_compress_gate x + ape; score = sum_h w_h relu(q_h . k_pool) / sqrt(128); top \
                 index_topk/kpool pools expand to tokens, plus the open tail pool. Up to index_topk + kpool - 1 \
                 tokens every token is selected, so short contexts are dense causal MLA.".to_string(),
            ),
            Component::RoutedExpert => (
                "top-8 of 288 sigmoid routed experts with SwiGLU clamp 10".to_string(),
                "EXL3 K3/K4 checkpoints: the glm:exl3 recipe at hidden 4096 / inter 2048 / 288 experts with \
                 the clamp enabled (python/tools/aot/package_exl3_aot.py). \
                 FP8 checkpoints: the fp8 routed family (native/cmake/shared/fp8_moe.cmake) at this geometry.".to_string(),
            ),
            Component::Router => (
                "sigmoid noaux_tc router with e_score_correction_bias, routed scale 2.5".to_string(),
                format!("{glmrt} native/cuda/kernels/router.cu implements the top-8 path."),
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
        config.get("model_type").and_then(serde_json::Value::as_str) == Some("glm5_next")
    }
    fn read_expert_catalog(
        &self,
        snapshot: &std::path::Path,
        config: &serde_json::Value,
        checkpoint: Option<&Checkpoint>,
    ) -> Option<anyhow::Result<cuteafd_loader_placement::OfficialV41Catalog>> {
        use anyhow::{ensure, Context};
        Some((|| {
            let cfg = GlmNextConfig::from_hf(config)?;
            let first_layer = cfg.dense.iter().position(|dense| !dense).context("GLM config has no MoE layer")?;
            ensure!(cfg.dense[first_layer..].iter().all(|dense| !dense), "GLM MoE layers must follow the dense ones");
            let mut shape = cuteafd_loader_io::RoutedExpertShape {
                layers: cfg.layers, first_layer, experts: cfg.experts, topk: cfg.topk,
                hidden: cfg.hidden, intermediate: cfg.moe_intermediate,
                draft_stages: 0, draft_experts: 0, activation: cuteafd_core::ExpertActivation::SiluClamp10,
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
            cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3_catalog_or_read(snapshot, shape, &[3, 4], checkpoint)
        })())
    }
}

impl GlmFlash {
    fn model(&self, checkpoint: &Checkpoint) -> Result<GlmFlashModel> {
        let text = checkpoint.text_config();
        let cfg = GlmNextConfig::from_hf(&checkpoint.config)?;
        crate::families::glm5_flash::core::check_mc_mtp_experts(&cfg, checkpoint)?;
        let layer_specs = (0..cfg.layers)
            .map(|layer| LayerSpec {
                attention: match cfg.attention[layer] {
                    GlmNextAttention::Kda => AttentionKind::Kda,
                    GlmNextAttention::Mla => AttentionKind::MlaDsa { indexer: true },
                },
                ffn: if cfg.dense[layer] {
                    FfnKind::Dense { intermediate: cfg.dense_intermediate }
                } else {
                    FfnKind::Moe
                },
                rope: None,
            })
            .collect::<Vec<_>>();
        let moe = MoeSpec {
            experts: cfg.experts,
            top_k: cfg.topk,
            intermediate: cfg.moe_intermediate,
            shared_experts: opt_usize_field(text, "n_shared_experts").unwrap_or(0),
            shared_intermediate: cfg.moe_intermediate,
            scoring: "sigmoid".into(),
            routed_scaling: Some(cfg.routed_scale),
            groups: None,
        };
        let mtp = opt_usize_field(text, "num_nextn_predict_layers").unwrap_or(0);
        let layer_types = str_list(text, "layer_types");
        let mut notes = Vec::new();
        if let Some(hc) = opt_usize_field(text, "hc_mult") {
            notes.push(format!(
                "mHC width {hc}, Sinkhorn {} iterations, final collapse unweighted mean",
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
        if let Some(linear) = text.get("linear_attn_config") {
            let heads = opt_usize_field(linear, "num_heads").unwrap_or(0);
            let dim = opt_usize_field(linear, "head_dim").unwrap_or(0);
            let kda = layer_types.iter().filter(|t| *t == "linear_attention").count();
            notes.push(format!(
                "KDA {heads} heads x {dim}, short conv {}, gate lower bound {}; recurrent state {:.1} MiB per \
                 sequence ({kda} layers x FP32 {heads}x{dim}x{dim}) plus conv state",
                opt_usize_field(linear, "short_conv_kernel_size").unwrap_or(0),
                linear.get("gate_lower_bound").and_then(Value::as_f64).unwrap_or(0.0),
                (kda * heads * dim * dim * 4) as f64 / (1u64 << 20) as f64,
            ));
        }
        if let Some(limit) = text.get("swiglu_limit").and_then(Value::as_f64) {
            notes.push(format!(
                "SwiGLU clamp {limit} (gate <= {limit}, |up| <= {limit}) in dense, shared and routed experts"
            ));
        }
        let vision = glm_flash_vision_resident_weights(checkpoint);
        let core_shapes = crate::families::glm5_flash::core::expected(&cfg);
        Ok(GlmFlashModel {
            fitq_pair: cuteafd_loader_placement::plan::experts_core::checkpoint_fitq_pair(checkpoint)
                .map_err(|e| e.to_string()),
            cache_cfg: cfg,
            core_shapes,
            vision,
            spec: ModelSpec {
                family: "glm5_flash",
                architecture: "Glm5NextForConditionalGeneration".into(),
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

pub fn glm_flash_vision_tensors() -> Vec<(String, Vec<usize>)> {
    let mut tensors = vec![
        ("patch_embed.proj.weight".into(), vec![1024, 3, 2, 14, 14]),
        ("patch_embed.proj.bias".into(), vec![1024]),
    ];
    for layer in 0..24 {
        for (name, shape) in [
            ("attn.qkv.weight", vec![3072, 1024]), ("attn.qkv.bias", vec![3072]),
            ("attn.proj.weight", vec![1024, 1024]), ("attn.proj.bias", vec![1024]),
            ("mlp.gate_proj.weight", vec![4096, 1024]), ("mlp.gate_proj.bias", vec![4096]),
            ("mlp.up_proj.weight", vec![4096, 1024]), ("mlp.up_proj.bias", vec![4096]),
            ("mlp.down_proj.weight", vec![1024, 4096]), ("mlp.down_proj.bias", vec![1024]),
            ("norm1.weight", vec![1024]), ("norm2.weight", vec![1024]),
            ("attn.q_norm.weight", vec![64]), ("attn.k_norm.weight", vec![64]),
        ] { tensors.push((format!("blocks.{layer}.{name}"), shape)); }
    }
    for (name, shape) in [
        ("post_layernorm.weight", vec![1024]), ("downsample.weight", vec![4096, 1024, 2, 2]),
        ("downsample.bias", vec![4096]), ("merger.proj.weight", vec![4096, 4096]),
        ("merger.post_projection_norm.weight", vec![4096]), ("merger.post_projection_norm.bias", vec![4096]),
        ("merger.gate_proj.weight", vec![10240, 4096]), ("merger.up_proj.weight", vec![10240, 4096]),
        ("merger.down_proj.weight", vec![4096, 10240]),
    ] { tensors.push((name.into(), shape)); }
    tensors
}

/// A tensor of the vision tower, which the vision runtime loads into an allocation of its own.
fn is_vision(name: &str) -> bool {
    name.starts_with("model.visual.") || name.starts_with("visual.") || name.starts_with("model.vision")
}

fn glm_flash_vision_shape(stem: &str) -> Option<Vec<usize>> {
    let name = stem.strip_prefix("model.visual.")?;
    glm_flash_vision_tensors().into_iter().find_map(|(tensor, shape)|
        (tensor.strip_suffix(".weight") == Some(name)).then_some(shape))
}

/// Index the BF16 tower by logical name, retaining the physical shard and
/// tensor key for the vision reader. FITQ role filters see only physical keys.
pub fn glm_flash_vision_headers(checkpoint: &Checkpoint)
    -> Result<std::collections::BTreeMap<&str, (&str, &cuteafd_loader_io::SafetensorsTensorMetadata)>, String> {
    if let Some(manifest) = checkpoint.view.as_ref().and_then(|view| view.fitq2()) {
        return manifest.records.iter().filter(|(name, _)| name.starts_with("model.visual."))
            .map(|(name, record)| {
                if record.kind != cuteafd_loader_io::formats::fitq2::Kind::Exact {
                    return Err(format!("{name} needs an exact BF16 tower tensor"));
                }
                let data = record.parts.get("data").ok_or_else(|| format!("{name} missing exact data"))?;
                Ok((name.as_str(), (record.shard.as_str(), data)))
            }).collect();
    }
    Ok(checkpoint.tensors.iter().filter(|t| t.meta.name.starts_with("model.visual."))
        .map(|t| (t.meta.name.as_str(), (t.shard.as_str(), &t.meta))).collect())
}

pub fn glm_flash_vision_resident_weights(checkpoint: &Checkpoint) -> Result<u64, String> {
    let config = &checkpoint.config;
    let v = &config["vision_config"];
    for (name, expected) in [("depth", 24), ("hidden_size", 1024), ("intermediate_size", 4096),
        ("num_heads", 16), ("out_hidden_size", 4096), ("patch_size", 14), ("temporal_patch_size", 2),
        ("spatial_merge_size", 2), ("projection_intermediate_size", 10240), ("in_channels", 3)] {
        if v[name].as_u64() != Some(expected) { return Err(format!("GLM vision_config.{name} needs {expected}; add a tower kernel")); }
    }
    if config["model_type"] != "glm5_next" || config["text_config"]["hidden_size"] != 4096
        || v["attention_bias"] != true || v["hidden_act"] != "silu"
        || v["rms_norm_eps"].as_f64() != Some(1e-5) || v["swiglu_limit"].as_f64() != Some(10.0)
        || v.get("rope_parameters").is_some_and(|rope| rope["rope_type"] != "axial" || rope["rope_theta"].as_f64() != Some(10000.0)) {
        return Err("GLM Flash vision/LM geometry is not supported by the resident tower".into());
    }
    let tensors = glm_flash_vision_headers(checkpoint)?;
    let expected = glm_flash_vision_tensors();
    if tensors.len() != expected.len() { return Err(format!("GLM resident tower needs {} tensors, found {}", expected.len(), tensors.len())); }
    let mut bytes = 0;
    for (name, shape) in expected {
        let (_, tensor) = tensors.get(format!("model.visual.{name}").as_str())
            .ok_or_else(|| format!("missing model.visual.{name}"))?;
        if tensor.dtype != cuteafd_core::DType::Bf16 || tensor.shape != shape
            || tensor.byte_length != (shape.iter().product::<usize>() * 2) as u64 {
            return Err(format!("model.visual.{name} needs BF16 {shape:?}"));
        }
        bytes += tensor.byte_length * if shape.len() == 1 { 2 } else { 1 };
    }
    Ok(bytes + 64)
}

struct GlmFlashModel {
    fitq_pair: Result<Option<[usize; 2]>, String>,
    spec: ModelSpec,
    cache_cfg: GlmNextConfig,
    core_shapes: std::collections::BTreeMap<String, Vec<usize>>,
    vision: Result<u64, String>,
}

impl GlmFlashModel {
    fn dense_operand(&self, role: &TensorRole, stem: &str, operand: &QuantOperand) -> Result<(), String> {
        let name = leaf(stem);
        let cfg = &self.cache_cfg;
        let block_shape = match role.layer {
            Some(layer) => match role.component {
                Component::Attention if cfg.attention.get(layer) == Some(&GlmNextAttention::Mla) => match name {
                    "q_a_proj" => Some(vec![cfg.q_lora_rank, cfg.hidden]),
                    "kv_a_proj_with_mqa" => Some(vec![cfg.kv_lora_rank, cfg.hidden]),
                    "q_b_proj" => Some(vec![cfg.heads.checked_mul(cfg.qk_nope_dim)
                        .ok_or_else(|| format!("{stem}: query geometry overflows"))?, cfg.q_lora_rank]),
                    "o_proj" => Some(vec![cfg.hidden, cfg.heads.checked_mul(cfg.v_head_dim)
                        .ok_or_else(|| format!("{stem}: output geometry overflows"))?]),
                    _ => None,
                },
                Component::DenseFfn | Component::SharedExpert => {
                    let inter = if role.component == Component::DenseFfn { cfg.dense_intermediate }
                        else { cfg.moe_intermediate };
                    match name {
                        "gate_proj" | "up_proj" => Some(vec![inter, cfg.hidden]),
                        "down_proj" => Some(vec![cfg.hidden, inter]),
                        _ => None,
                    }
                }
                _ => None,
            },
            _ => None,
        };
        if let Some(shape) = block_shape {
            let bf16_blocks = operand.is_plain(&[cuteafd_loader_placement::plan::format::Encoding::Bf16])
                && shape.iter().all(|&n| n % 128 == 0);
            return require((fp8_f32_block128(operand) || bf16_blocks) && operand.logical == shape, || format!(
                "GLMF {name} runs FP8 128x128 blocks: checkpoint E4M3 with FP32 128x128 scales, or BF16 \
                 quantized to blocks at load, shape {shape:?}; found {}", describe(operand)));
        }
        match name {
            "kv_b_proj" => bf16(operand, "kv_b_proj (absorbed into w_uk / w_uv)"),
            "A_log" | "dt_bias" | "q_conv1d" | "k_conv1d" | "v_conv1d" | "e_score_correction_bias" => {
                bf16_or_f32(operand, name)
            }
            _ if name.starts_with("hc_") => bf16_or_f32(operand, name),
            _ if name.ends_with("norm") || name.ends_with("layernorm") || name == "index_kpool_compress_ape" => {
                bf16(operand, name)
            }
            "gate" => bf16(operand, "the router weight"),
            _ if operand.matrix().is_some() => bf16_or_fp8_block128(operand, name),
            _ => bf16(operand, name),
        }
    }

    fn routed(&self, stem: &str, operand: &QuantOperand) -> Result<(), String> {
        let moe = self.spec.moe.as_ref().ok_or("no MoE geometry")?;
        let shape = routed_shape(stem, self.spec.hidden, moe.intermediate)
            .ok_or("not a routed projection (gate/up/down_proj)")?;
        require(operand.logical == shape, || format!("experts are {shape:?}, found {}", describe(operand)))?;
        if let Some((bits, _)) = operand.exl3_codebook().filter(|(_, codebook)| codebook.is_fitq()) {
            let pair = self.fitq_pair.as_ref().map_err(|e| format!("{stem}: K{bits}: {e}"))?;
            return require(pair.is_some_and(|pair| pair.contains(&bits)), || format!(
                "{stem}: EXL3 FITQ routed experts require the target decoder pair {pair:?}, found marker {bits}"));
        }
        require(operand.is_fp8_block(128, &[ScaleEncoding::F32, ScaleEncoding::Bf16])
            || operand.exl3_routed().is_some_and(|(bits, _)| (3..=4).contains(&bits))
            || operand.is_nvfp4() && operand.scale.as_ref().is_some_and(|s| s.cols == 16), || {
            format!("routed experts run E4M3 with 128x128 scales, EXL3 K3-K4 or ModelOpt NVFP4 (group 16); found {}",
                describe(operand))
        })
    }
}

impl FamilyModel for GlmFlashModel {
    fn contract_admission(&self) -> bool { true }
    fn admits_expert_packages(&self) -> bool { true }
    fn spec(&self) -> &ModelSpec { &self.spec }

    fn placement(&self, input: &cuteafd_loader_plan::plan::PlanInput, report: &mut cuteafd_loader_plan::plan::PlanReport,
        options: &mut cuteafd_loader_plan::plan::layout::LayoutOptions, _requested: cuteafd_loader_plan::plan::ExpertPlacement)
        -> Option<anyhow::Result<cuteafd_core::memory_layout::MemoryLayout>> {
        Some(Ok(crate::plan::layout::glm5_flash::layout(report, self, input, options)))
    }

    fn cache_geometry(&self, options: cuteafd_loader_placement::serving_capacity::CacheOptions)
        -> Result<Option<cuteafd_loader_placement::serving_capacity::FamilyCacheGeometry>, cuteafd_loader_placement::serving_capacity::CacheGeometryError> {
        use cuteafd_loader_placement::serving_capacity::CacheGeometryError;
        use crate::serving_capacity::glm_flash_rank_cache_geometry_rows;
        if options.native_mtp_layers > 0 {
            return Err(CacheGeometryError::Unsupported { family: "glm5_flash", what: "native MTP is not executed; reserve DFlash separately" });
        }
        let cfg = self.cache_cfg.clone().with_kv_cache(options.mla_kv).map_err(|_| CacheGeometryError::Unsupported {
            family: "glm5_flash", what: "an MLA RoPE storage choice for NoPE records" })?;
        glm_flash_rank_cache_geometry_rows(&cfg, cfg.layers, options.coordinator_ranks,
            options.glmf_index, options.kda_state.bytes(), if options.decode_rows > 64 { 128 } else { 64 }).map(Some)
    }

    fn accepts(&self, role: &TensorRole, stem: &str, operand: &mut QuantOperand) -> Result<(), String> {
        match role.component {
            Component::RoutedExpert => self.routed(stem, operand),
            Component::Speculator | Component::SpeculatorExpert => {
                Err("the native MTP layer is not run (speculation uses a DFlash2 drafter)".into())
            }
            Component::Vision => {
                self.vision.clone()?;
                let shape = glm_flash_vision_shape(stem).ok_or_else(|| format!("{stem} is not read by the resident GLM Flash tower"))?;
                require(operand.is_plain(&[cuteafd_loader_placement::plan::format::Encoding::Bf16]) && operand.logical == shape, ||
                    format!("{stem} needs BF16 {shape:?}, found {}", describe(operand)))
            }
            Component::DenseFfn if operand.is_nvfp4()
                && operand.scale.as_ref().is_some_and(|s| s.cols == 16) => Ok(()),
            _ if operand.exl3_codebook().is_some() => {
                let (bits, codebook) = operand.exl3_codebook().unwrap();
                require(matches!(codebook, cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mcg
                    | cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mul1
                    | cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::FitqF32), || format!(
                    "glm5_flash {stem}: unsupported dense core codebook {}", codebook.marker()))?;
                let widths = crate::families::glm5_flash::core::NATIVE_CORE_WIDTHS;
                let bits = cuteafd_loader_io::formats::exl3_storage::core_width(bits);
                require(widths.contains(&bits), || format!(
                    "glm5_flash {stem}: unsupported dense core width K{bits}; shipping widths {}; add a native trellis_linear exporter program and family dispatch before loading this width",
                    cuteafd_loader_placement::formats::trellis_core::shipping_widths(widths)))?;
                let shape = self.core_shapes.get(&format!("{stem}.weight"))
                    .ok_or_else(|| format!("{stem}: outside GLM's native trellis core keep-list"))?;
                require(operand.logical == *shape, || format!(
                    "{stem}: native trellis core shape {:?}, expected {shape:?} (kv_a may store N128 padding)", operand.logical))?;
                operand.logical = shape.clone();
                Ok(())
            }
            _ => self.dense_operand(role, stem, operand),
        }
    }

    fn experts(&self, operand: &QuantOperand) -> Option<ExpertContract> {
        let moe = self.spec.moe.as_ref()?;
        let expected = cuteafd_core::ExpertGeometry::GLM5_FLASH;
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
        let local = Ok("serve-glmf --local-experts (TP1 FP8, NVFP4 or EXL3 package)".to_string());
        if operand.is_nvfp4() {
            return Some(ExpertContract {
                package: "glmf:nvfp4".into(),
                block: 16,
                spark_worlds: spark_worlds("glmf:nvfp4", moe.intermediate),
                local,
            });
        }
        if let Some((bits, _)) = operand.exl3_codebook().filter(|(_, codebook)| codebook.is_fitq()) {
            let pair = self.fitq_pair.as_ref().ok().copied().flatten()?;
            let package = cuteafd_loader_placement::plan::experts_core::fitq_package("glmf", pair, bits)?;
            return Some(ExpertContract {
                spark_worlds: spark_worlds(&package, moe.intermediate),
                package,
                block: 128,
                local,
            });
        }
        if let Some((_, codebook)) = operand.exl3_routed() {
            let package = format!("glmf:exl3-k34{}", codebook.package_suffix());
            return Some(ExpertContract {
                spark_worlds: spark_worlds(&package, moe.intermediate),
                package,
                block: 128,
                local,
            });
        }
        operand.is_fp8_block(128, &[ScaleEncoding::F32, ScaleEncoding::Bf16]).then(|| ExpertContract {
            package: "glmf:fp8".into(),
            block: 128,
            spark_worlds: spark_worlds("glmf:fp8", moe.intermediate),
            local,
        })
    }
}
