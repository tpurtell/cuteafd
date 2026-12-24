//! Qwen 3.8 Flash Next (qwen4_exp): Gated DeltaNet linear attention with a
//! full-attention layer every fourth (with an indexer), fused expert tensors,
//! shared expert with a sigmoid gate, hyper-connections and PLE n-gram tables.
use cuteafd_loader_plan::plan::families::{bf16, bf16_or_f32, describe, leaf, require};
use crate::{families::qwen4::Qwen4Attention, families::qwen4::Qwen4Config};
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_placement::plan::experts_core::spark_worlds;
use cuteafd_loader_plan::{plan::family::ConfigError, plan::family::ExpertContract, plan::family::Family, plan::family::FamilyModel, plan::family::Hint, plan::family::RuntimeStatus};
use cuteafd_loader_placement::{plan::format::Encoding, plan::format::QuantOperand, plan::format::ScaleEncoding};
use cuteafd_loader_placement::plan::names::indexed;
use cuteafd_loader_plan::plan::spec::*;

pub struct Qwen;
pub static QWEN4: Qwen = Qwen;

impl Family for Qwen {
    /// The head split's two halves together are larger than one whole cache: index keys are on both GPUs.
    fn placed_cache_geometry(&self, checkpoint: &cuteafd_loader_plan::plan::Checkpoint, options: &cuteafd_loader_plan::plan::layout::LayoutOptions,
        attention: cuteafd_loader_placement::placement::AttentionPlacement, ranks: usize)
        -> Option<anyhow::Result<cuteafd_loader_placement::serving_capacity::FamilyCacheGeometry>> {
        (ranks == 2 && attention == cuteafd_loader_placement::placement::AttentionPlacement::Heads).then(|| {
            let cfg = crate::families::qwen4::Qwen4Config::from_hf(&checkpoint.config)?;
            Ok(crate::serving_capacity::qwen_cache_geometry_heads_rows(&cfg, cfg.layers, options.native_mtp_layers == 1,
                options.qwen_kv, options.decode_rows as usize)?)
        })
    }

    fn launch_description(&self, config: &serde_json::Value) -> anyhow::Result<cuteafd_loader_plan::plan::spec::LaunchDescription> {
        let model_type = config.get("model_type").and_then(serde_json::Value::as_str).unwrap_or("?");
        if model_type != "qwen4_exp" { anyhow::bail!("not qwen4"); }
        let cfg = crate::families::qwen4::Qwen4Config::from_hf(config)?;
        Ok(cuteafd_loader_plan::plan::spec::LaunchDescription {
            family: "qwen4", model_type: model_type.to_owned(), first_expert_layer: 0, last_expert_layer: Some(cfg.layers - 1),
        })
    }

    fn whole_expert_combine(&self) -> cuteafd_loader_plan::plan::family::WholeExpertCombine {
        cuteafd_loader_plan::plan::family::WholeExpertCombine::RoundRoutedThenAdd
    }
    fn decode_lanes(&self) -> cuteafd_loader_plan::plan::decode_lanes::LaneSupport {
        cuteafd_loader_plan::plan::decode_lanes::LaneSupport::One {
            reason: "Qwen 3.8 Flash Next cards are 1 RTX + 0 Sparks: no Spark round trip for a second lane to hide, and the 5090 + 1 Spark card is memory-tight for its workspace (#744)" }
    }
    fn decode_rows(&self) -> cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport {
        cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport::fixed(
            128,
            3,
            "Qwen4 coordinator decode programs cover up to 128 rows (qwen4_*_m64 / qwen4_*_m128)",
        )
    }
    fn spark_decode(&self) -> Option<cuteafd_loader_plan::plan::spark_executions::SparkDecode> {
        // The Qwen engine's decode programs run 64 rows.
        Some(cuteafd_loader_plan::plan::spark_executions::SparkDecode { rows: 64 })
    }
    fn prefill_limits(&self) -> cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits {
        // Shared token-table staging follows the admitted executor depth.
        cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits::default()
    }
    fn id(&self) -> &'static str {
        "qwen4"
    }
    fn media_cache_headroom(&self) -> bool { true }
    fn runtime(&self) -> RuntimeStatus {
        RuntimeStatus::Serving
    }

    fn expert_catalog(&self) -> bool {
        true
    }

    fn host_staging_bytes(
        &self,
        report: &cuteafd_loader_plan::plan::PlanReport,
        options: &cuteafd_loader_plan::plan::layout::LayoutOptions,
        checkpoint: &Checkpoint,
        unit_rows: u64,
        ranks: usize,
    ) -> Option<anyhow::Result<u64>> {
        use anyhow::Context;
        use crate::{families::qwen4::Qwen4Config, families::qwen4::upload_shape, families::qwen4::mtp_upload_shape, families::qwen4::VERIFY_ROWS};
        use crate::{serving_capacity::qwen_graphs::qwen_pool_pages, serving_capacity::qwen_graphs::QWEN_UNIT_PAGES};
        Some((|| {
            let spec = report.spec.as_ref().context("Qwen host staging without a model spec")?;
            let cfg = Qwen4Config::from_hf(&checkpoint.config)?;
            let pool = usize::try_from(report.memory_layout.as_ref().context("Qwen upload arena needs a KV layout")?.pool_tokens)?;
            let pages = qwen_pool_pages(pool).context("Qwen host page tables overflow")?.max(QWEN_UNIT_PAGES);
            let ple_ids = !cfg.ple_layers.first().is_some_and(|&layer| layer < spec.layers.len());
            let units = if ranks > 0 && options.prefill_waves > 1 { usize::try_from(options.prefill_waves)? } else { 0 };
            let mtp = cfg.mtp_layers > 0 && options.native_mtp_layers > 0;
            let prefill = upload_shape(
                usize::try_from(unit_rows)?, false, pages, pages / QWEN_UNIT_PAGES,
                cfg.ple_rows(), cfg.layers, units, ranks > 0, mtp, ple_ids, false,
            )?;
            let decode = upload_shape(
                VERIFY_ROWS, true, pages, pages / QWEN_UNIT_PAGES,
                cfg.ple_rows(), cfg.layers, 0, ranks > 0, mtp, ple_ids, options.rtx_bytes.len() == 1,
            )?;
            let separate_mtp = if units > 0 && mtp {
                mtp_upload_shape(usize::try_from(unit_rows)?, pages, pages / QWEN_UNIT_PAGES, units)?.capacity_bytes()?
            } else { 0 };
            let bytes = prefill.capacity_bytes()?
                .checked_add(decode.capacity_bytes()?)
                .and_then(|n| n.checked_add(separate_mtp))
                .and_then(|n| n.checked_mul(options.rtx_bytes.len()))
                .context("Qwen retained uploads overflow")? as u64;
            Ok(bytes)
        })())
    }

    fn host_extra_items(
        &self,
        report: &cuteafd_loader_plan::plan::PlanReport,
        options: &cuteafd_loader_plan::plan::layout::LayoutOptions,
        checkpoint: &Checkpoint,
        unit_rows: u64,
        items: &mut Vec<cuteafd_core::memory_layout::Item>,
    ) -> anyhow::Result<()> {
        use anyhow::{ensure, Context};
        use cuteafd_core::memory_layout::{Basis, Category, Item, ItemLifetime};
        let Some(spec) = report.spec.as_ref() else { return Ok(()); };
        let cfg = crate::families::qwen4::Qwen4Config::from_hf(&checkpoint.config)?;
        if cfg.ple_layers.first().is_some_and(|&layer| layer < spec.layers.len()) {
            let tensor = checkpoint.tensors.iter().find(|t| t.meta.name.contains("ngram_embedding.shard_"))
                .context("Qwen mapped PLE layer without table headers")?;
            ensure!(tensor.meta.shape.len() == 2 && tensor.meta.shape[0] > 0, "Qwen PLE table is not a nonempty matrix");
            let row_bytes = tensor.meta.byte_length / tensor.meta.shape[0] as u64;
            let ple_rows = cfg.ple_rows() as u64;
            let prefill = unit_rows.max(64).checked_mul(ple_rows).context("Qwen PLE prefill rows overflow")?;
            let decode = 64u64.checked_mul(ple_rows).context("Qwen PLE decode rows overflow")?;
            let staging = cuteafd_loader_io::formats::mapped_table::MappedStaging::new(
                usize::try_from(prefill)?,
                usize::try_from(report.prefill_waves.unwrap_or(options.prefill_waves))?,
                usize::try_from(decode)?,
                usize::try_from(row_bytes)?,
            )?;
            items.push(Item::new(
                Category::Staging,
                "staging/mapped-table",
                "PLE active/lookahead rows and worker workspace",
                staging.total_bytes as u64,
                Basis::Formula,
            ).with_lifetime(ItemLifetime::PostReadyReserve));
            let waves = usize::try_from(report.prefill_waves.unwrap_or(options.prefill_waves))?;
            let shares = cuteafd_loader_io::formats::mapped_table::token_table::TokenTable::shares(
                usize::try_from(unit_rows.max(64))?,
                waves,
                64,
                cfg.ple_rows(),
            );
            items.push(Item::new(
                Category::Workspace,
                "mapped-table/row-cache",
                "PLE bounded row cache (look-ahead window + decode)",
                cuteafd_loader_io::formats::mapped_table::token_table::TokenTable::cache_bytes(usize::try_from(row_bytes)?, shares) as u64,
                Basis::Formula,
            ).with_lifetime(ItemLifetime::PostReadyReserve));
        }
        Ok(())
    }

    fn optional(&self, component: Component) -> bool {
        // Text serving runs without the native MTP layer and the vision tower.
        matches!(component, Component::Speculator | Component::SpeculatorExpert | Component::Vision)
    }
    fn detect(&self, checkpoint: &Checkpoint) -> bool {
        checkpoint
            .architectures()
            .iter()
            .any(|arch| arch == "Qwen4ExpForConditionalGeneration" || arch == "Qwen4ExpForCausalLM")
    }

    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
        let cfg = Qwen4Config::from_hf(&checkpoint.config).map_err(ConfigError::from_anyhow)?;
        let layers = (0..cfg.layers)
            .map(|layer| match cfg.attention[layer] {
                Qwen4Attention::Gdn => LayerSpec { attention: AttentionKind::GatedDeltaNet, ffn: FfnKind::Moe, rope: None },
                Qwen4Attention::Full => LayerSpec {
                    attention: AttentionKind::Gqa { heads: cfg.heads, kv_heads: cfg.kv_heads, head_dim: cfg.head_dim },
                    ffn: FfnKind::Moe,
                    rope: Some(RopeSpec { dims: cfg.rope_dim, theta: cfg.rope_theta }),
                },
            })
            .collect();
        let spec = ModelSpec {
            family: "qwen4",
            architecture: checkpoint.architectures().first().cloned().unwrap_or_default(),
            hidden: cfg.hidden,
            vocab: cfg.vocab_size,
            layers,
            moe: Some(MoeSpec {
                experts: cfg.experts,
                top_k: cfg.topk,
                intermediate: cfg.moe_intermediate,
                shared_experts: 1,
                shared_intermediate: cfg.shared_intermediate,
                scoring: "softmax".into(),
                routed_scaling: None,
                groups: None,
            }),
            speculator: (cfg.mtp_layers > 0).then_some(SpeculatorSpec::NativeMtp { layers: cfg.mtp_layers }),
            tables: if cfg.ple_layers.is_empty() {
                Vec::new()
            } else {
                vec![MappedTableSpec { name: "ple-ngram".into(), layers: cfg.ple_layers.clone() }]
            },
            vision: checkpoint.config.get("vision_config").is_some(),
            notes: {
                let mut notes = vec![format!(
                    "hyper-connections {} (low rank {}), indexer budget {}",
                    cfg.hc_count, cfg.hc_lowrank, cfg.index_budget
                )];
                notes.extend(representation_notes(&cfg));
                notes
            },
        };
        let programs = cfg.check_programs().map_err(|e| format!("{e:#}"));
        let vision = vision_geometry(&checkpoint.config);
        Ok(Box::new(QwenModel { cfg, spec, programs, vision }))
    }

    fn classify(&self, _spec: &ModelSpec, name: &str) -> Option<TensorRole> {
        classify(name)
    }

    fn component_hint(&self, component: Component) -> Option<Hint> {
        let (what, how) = match component {
            Component::RoutedExpert => (
                "512 experts top-10 (hidden 2560, intermediate 640, SiLU unclamped) in a format without a \
                 routed kernel family"
                    .to_string(),
                "Executable: EXL3 K4/K5 (qwen4:exl3-k45, python/tools/aot/package_exl3_aot.py --geometry qwen4) \
                 and FP8 128x128 blocks (qwen4:fp8, native/cmake/shared/fp8_moe.cmake). \
                 BF16 fused [512, 1280, 2560] experts: serve the FP8 or EXL3 K4.25 publication, or add a BF16 \
                 routed family. ModelOpt NVFP4 (E2M1 + E4M3 per-16 scales + FP32 global) runs W4A16 as qwen4:nvfp4 \
                 (fp8_moe weights=nvfp4)."
                    .to_string(),
            ),
            Component::Speculator | Component::SpeculatorExpert => (
                "native MTP layer (full attention + 512 experts, hyper-connection feedback) is not run".to_string(),
                "serve-qwen4 verifies copy-window drafts only; MTP needs the mtp.* weights as one more qwen4 \
                 layer fed by fc_hidden/fc_embedding (see ../qflashrt quantization/qwen_model.py mtp_feedback) \
                 and its experts served (FP8/EXL3 packages)."
                    .to_string(),
            ),
            Component::Vision => (
                "Qwen resident BF16 ViT with native-id M-RoPE".to_string(),
                format!("27 blocks, H1152, 16 heads of 72, I4304, patch16x16x2, merge2; output H2560. \
                    Explicit VISION=auto/rtx/spark admits up to {} image tokens (detail=low 256); LM qualification remains required.",
                    cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS),
            ),
            Component::MappedTable | Component::TableProjection => (
                "PLE n-gram table in a format other than BF16 or E4M3 with one scale".to_string(),
                "The qwen4_ple_{bf16,fp8} programs gather 16 rows of 160 per token from a pinned host (or GPU) \
                 table; add a gather variant for the new format."
                    .to_string(),
            ),
            _ => (
                format!("{} tensors in a format other than BF16", component.label()),
                "The qwen4 coordinator programs take BF16 weights; dequantize at load (weights.rs) or add \
                 an FP8 program variant."
                    .to_string(),
            ),
        };
        Some(Hint { what, how })
    }


    fn matches_expert_catalog_config(&self, config: &serde_json::Value) -> bool {
        config.get("model_type").and_then(serde_json::Value::as_str) == Some("qwen4_exp")
    }
    fn read_expert_catalog(
        &self,
        snapshot: &std::path::Path,
        config: &serde_json::Value,
        checkpoint: Option<&Checkpoint>,
    ) -> Option<anyhow::Result<cuteafd_loader_placement::OfficialV41Catalog>> {
        Some(read_qwen4_expert_catalog(snapshot, config, checkpoint))
    }
}

/// Hybrid Qwen tensor names, shared by Flash Next and Qwen4 MoE: fused or per-expert
/// routed tensors, the PLE table and projections, hyper-connections, MTP and vision.
pub(super) fn classify(name: &str) -> Option<TensorRole> {
    use Component::*;
    if name.starts_with("lm_head.") {
        return Some(TensorRole::new(LmHead));
    }
    if name.starts_with("mtp.") {
        if name.contains(".mlp.experts.") {
            return Some(TensorRole::new(SpeculatorExpert));
        }
        return Some(TensorRole::new(Speculator));
    }
    if name.starts_with("model.visual.") || name.starts_with("visual.") {
        return Some(TensorRole::new(Vision));
    }
    let name = name.strip_prefix("model.language_model.")?;
    if name.starts_with("embed_tokens.") {
        return Some(TensorRole::new(Embedding));
    }
    if name == "norm.weight" {
        return Some(TensorRole::new(Norm));
    }
    if name.starts_with("hyper_connection_mixer.") {
        return Some(TensorRole::new(HyperConnection));
    }
    let (layer, rest) = indexed(name, "layers.")?;
    let component = if rest.starts_with("mlp.experts.") {
        // Fused [experts, ...] tensors: one tensor per projection per layer.
        RoutedExpert
    } else if rest.starts_with("ple.ple_embedding.") {
        MappedTable
    } else if rest.starts_with("ple.") {
        TableProjection
    } else if rest.starts_with("self_attn.indexer.") {
        Indexer
    } else if rest.starts_with("self_attn.") || rest.starts_with("linear_attn.") {
        Attention
    } else if rest.starts_with("mlp.gate.") {
        Router
    } else if rest.starts_with("mlp.shared_expert") {
        SharedExpert
    } else if rest.contains("hyper_connection.") {
        HyperConnection
    } else if rest.ends_with("layernorm.weight") || rest.ends_with("norm.weight") {
        Norm
    } else {
        Other
    };
    Some(TensorRole::layer(component, layer))
}

const GIB: f64 = (1u64 << 30) as f64;

/// The selectable resident representations (serve-qwen4 `--fp8-decode`, `--mtp-fp8-head`):
/// one format per weight, never BF16 plus an FP8 copy.
fn representation_notes(cfg: &Qwen4Config) -> Vec<String> {
    use crate::{families::qwen4::resident::resident_bytes, families::qwen4::resident::Qwen4Representation};

    let mtp = cfg.mtp_layers > 0;
    let all = resident_bytes(cfg, cfg.layers, mtp, Qwen4Representation { fp8_projections: true, fp8_head: true });
    let gib = |bytes: usize| bytes as f64 / GIB;
    vec![
        format!("GDN/attention in-out projections ({} layers{}): checkpoint BF16 {:.2} GiB resident by default; \
            --fp8-decode true holds them as E4M3 + FP32 128x128 block scales only ({:.2} GiB; qwen4_*_w8 programs: \
            16-row GEMV, W8A16 above and in prefill, --fp8-prefill-w8a8 for E4M3 activations), converting \
            128-row windows on the GPU through one {:.0} MiB device scratch per GPU",
            cfg.layers, if mtp { " + MTP" } else { "" }, gib(all.projections_bf16), gib(all.projections_fp8),
            cuteafd_loader_placement::shared::dense_read::STEP_BYTES as f64 / (1u64 << 20) as f64),
        format!("lm_head (shared by target and MTP drafts): BF16 {:.2} GiB by default; --mtp-fp8-head true holds \
            one E4M3 head with per-row x 128-K scales ({:.2} GiB, quantized on the host) and runs every logits \
            row through qwen4_head_fp8 in 16-row spans", gib(all.head_bf16), gib(all.head_fp8)),
    ]
}

struct QwenModel {
    cfg: Qwen4Config,
    spec: ModelSpec,
    /// `Qwen4Config::check_programs`: the shapes the qwen4 programs are built for.
    programs: Result<(), String>,
    vision: Result<(), String>,
}

impl FamilyModel for QwenModel {
    /// QwenSingle/QwenDual own host admission (PLE, uploads, logits, prefix,
    /// media, Spark transport) and the fixed prefill shape, including refusals.
    fn contract_admission(&self) -> bool { true }

    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn placement(&self, input: &cuteafd_loader_plan::plan::PlanInput, report: &mut cuteafd_loader_plan::plan::PlanReport,
        options: &mut cuteafd_loader_plan::plan::layout::LayoutOptions, requested: cuteafd_loader_plan::plan::ExpertPlacement)
        -> Option<anyhow::Result<cuteafd_core::memory_layout::MemoryLayout>> {
        Some(Ok(crate::plan::layout::qwen::layout(report, self, input, options, requested)))
    }

    fn cache_geometry(&self, options: cuteafd_loader_placement::serving_capacity::CacheOptions)
        -> Result<Option<cuteafd_loader_placement::serving_capacity::FamilyCacheGeometry>, cuteafd_loader_placement::serving_capacity::CacheGeometryError> {
        use cuteafd_loader_placement::serving_capacity::CacheGeometryError;
        use crate::serving_capacity::qwen_cache_geometry;
        if options.coordinator_ranks != 1 || options.native_mtp_layers > 1 {
            return Err(CacheGeometryError::Unsupported { family: "qwen4", what: "only one coordinator and at most one native MTP layer execute" });
        }
        qwen_cache_geometry(&self.cfg, self.cfg.layers, options.native_mtp_layers == 1, options.qwen_kv).map(Some)
    }

    fn accepts(&self, role: &TensorRole, stem: &str, operand: &mut QuantOperand) -> Result<(), String> {
        let name = leaf(stem);
        match role.component {
            Component::Speculator | Component::SpeculatorExpert => {
                return Err("the MTP drafter is not part of the plain serve path".into());
            }
            Component::Vision => {
                self.vision.clone()?;
                let shape = vision_shape(stem, self.spec.hidden).ok_or_else(|| format!("{stem} is not read by the resident Qwen tower"))?;
                return require(operand.is_plain(&[Encoding::Bf16]) && operand.logical == shape, ||
                    format!("{stem} needs BF16 {shape:?}, found {}", describe(operand)));
            },
            _ => {}
        }
        self.programs.clone()?;
        match role.component {
            Component::RoutedExpert => {
                let moe = self.spec.moe.as_ref().ok_or("no MoE geometry")?;
                let shape = cuteafd_loader_plan::plan::families::routed_shape(stem, self.spec.hidden, moe.intermediate)
                    .ok_or("not a routed projection (gate/up/down_proj)")?;
                require(operand.logical == shape, || format!("experts are {shape:?}, found {}", describe(operand)))?;
                require(operand.is_fp8_block(128, &[ScaleEncoding::F32, ScaleEncoding::Bf16])
                    || matches!(operand.exl3_routed(), Some((4..=5, _)))
                    || operand.is_nvfp4() && operand.scale.as_ref().is_some_and(|s| s.cols == 16), || {
                    format!("routed experts run EXL3 K4/K5 (qwen4:exl3-k45), E4M3 with 128x128 scales (qwen4:fp8) or \
                        ModelOpt NVFP4 group 16 (qwen4:nvfp4); found {}", describe(operand))
                })
            }
            // The n-gram table: BF16 or E4M3 shards (`ngram_embedding.shard_*`)
            // sharing one table scale (`ngram_embedding.weight_scale`), and its
            // integer hash parameters.
            Component::MappedTable => require(
                operand.is_plain(&[Encoding::Bf16, Encoding::E4m3, Encoding::F32])
                    || matches!(operand.encoding, Encoding::Int { .. }),
                || format!("PLE table data must be BF16, unscaled E4M3 shards, FP32 or integer; found {}", describe(operand)),
            ),
            _ if matches!(name, "conv1d" | "A_log" | "dt_bias") => bf16_or_f32(operand, name),
            _ => bf16(operand, "qwen4 coordinator tensors"),
        }
    }

    fn experts(&self, operand: &QuantOperand) -> Option<ExpertContract> {
        let moe = self.spec.moe.as_ref()?;
        let geometry = cuteafd_core::ExpertGeometry {
            hidden: self.spec.hidden as u32,
            experts: moe.experts as u32,
            topk: moe.top_k as u32,
            intermediate: moe.intermediate as u32,
            layers: 0,
            activation: cuteafd_core::ExpertActivation::SiluUnclamped,
        };
        if !geometry.same_shape(&cuteafd_core::ExpertGeometry::QWEN4) {
            return None;
        }
        if let Some((_, codebook)) = operand.exl3_routed() {
            let package = format!("qwen4:exl3-k45{}", codebook.package_suffix());
            return Some(ExpertContract {
                spark_worlds: spark_worlds(&package, moe.intermediate),
                package,
                block: 128,
                local: Ok("serve-qwen4 --local-experts (TP1 EXL3 package)".into()),
            });
        }
        if operand.is_nvfp4() {
            return Some(ExpertContract {
                package: "qwen4:nvfp4".into(),
                block: 16,
                spark_worlds: spark_worlds("qwen4:nvfp4", moe.intermediate),
                local: Ok("serve-qwen4 --local-experts (fp8-qwen4-nvfp4 tp1)".into()),
            });
        }
        operand.is_fp8_block(128, &[ScaleEncoding::F32, ScaleEncoding::Bf16]).then(|| ExpertContract {
            package: "qwen4:fp8".into(),
            block: 128,
            spark_worlds: spark_worlds("qwen4:fp8", moe.intermediate),
            local: Ok("serve-qwen4 --local-experts (fp8-qwen4 tp1)".into()),
        })
    }
}

fn vision_geometry(config: &serde_json::Value) -> Result<(), String> {
    let v = config.get("vision_config").ok_or("checkpoint has no vision_config")?;
    for (name, expected) in [("depth", 27), ("hidden_size", 1152), ("intermediate_size", 4304),
        ("num_heads", 16), ("num_position_embeddings", 2304), ("out_hidden_size", 2560),
        ("patch_size", 16), ("temporal_patch_size", 2), ("spatial_merge_size", 2)] {
        require(v[name].as_u64() == Some(expected), ||
            format!("vision_config.{name} needs {expected}; add a Qwen tower exporter/kernel"))?;
    }
    require(config["model_type"] == "qwen4_exp" && config["text_config"]["hidden_size"] == 2560
        && config["text_config"]["hc_count"] == 4 && v["hidden_act"] == "gelu_pytorch_tanh"
        && v["deepstack_visual_indexes"].as_array().is_some_and(Vec::is_empty), ||
        "Qwen tower config/merger geometry unsupported".into())
}

/// The resident tower's tensor shapes; the merger projects into the text model's `out_hidden`.
pub(super) fn vision_shape(stem: &str, out_hidden: usize) -> Option<Vec<usize>> {
    let name = stem.strip_prefix("model.visual.").or_else(|| stem.strip_prefix("visual."))?;
    let shape: &[usize] = match name {
        "patch_embed.proj" => &[1152, 3, 2, 16, 16],
        "pos_embed" => &[2304, 1152],
        "merger.norm" => &[1152],
        "merger.linear_fc1" => &[4608, 4608],
        "merger.linear_fc2" => return Some(vec![out_hidden, 4608]),
        _ => {
            let (block, rest) = indexed(name, "blocks.")?;
            if block >= 27 { return None; }
            match rest {
                "attn.qkv" => &[3456, 1152],
                "attn.proj" => &[1152, 1152],
                "mlp.linear_fc1" => &[4304, 1152],
                "mlp.linear_fc2" => &[1152, 4304],
                "norm1" | "norm2" => &[1152],
                _ => return None,
            }
        }
    };
    Some(shape.to_vec())
}

pub fn read_qwen4_mtp_expert_catalog(snapshot: &std::path::Path, stages: usize) -> anyhow::Result<cuteafd_loader_placement::OfficialV41Catalog> {
    let config = cuteafd_loader_placement::plan::checkpoint::read_json(&snapshot.join("config.json"))?;
    if config["quantization_config"]["quant_method"] == "exl3" {
        return read_qwen4_expert_catalog(snapshot, &config, None);
    }
    let cfg = crate::families::qwen4::Qwen4Config::from_hf(&config)?;
    anyhow::ensure!(stages > 0 && stages <= cfg.mtp_layers,
        "Qwen MTP role requests {stages} stages, config provides {}", cfg.mtp_layers);
    let shape = cuteafd_loader_io::RoutedExpertShape {
        layers: cfg.layers, first_layer: 0, experts: cfg.experts,
        topk: cfg.topk, hidden: cfg.hidden, intermediate: cfg.moe_intermediate,
        draft_stages: 0, draft_experts: 0, activation: cuteafd_core::ExpertActivation::SiluUnclamped,
    };
    let layers = (cfg.layers..cfg.layers + stages).collect();
    let fp8 = cuteafd_loader_placement::formats::fp8_experts::Fp8ExpertTensors::read_layers(snapshot, shape, &layers)?;
    for layer in layers { fp8.for_layer(layer)?; }
    Ok(cuteafd_loader_placement::OfficialV41Catalog::from_fp8(snapshot, shape, fp8))
}

fn read_qwen4_expert_catalog(
    snapshot: &std::path::Path,
    config: &serde_json::Value,
    checkpoint: Option<&Checkpoint>,
) -> anyhow::Result<cuteafd_loader_placement::OfficialV41Catalog> {
    let cfg = crate::families::qwen4::Qwen4Config::from_hf(config)?;
    let shape = cuteafd_loader_io::RoutedExpertShape {
        layers: cfg.layers, first_layer: 0, experts: cfg.experts, topk: cfg.topk,
        hidden: cfg.hidden, intermediate: cfg.moe_intermediate,
        draft_stages: 0, draft_experts: 0, activation: cuteafd_core::ExpertActivation::SiluUnclamped,
    };
    if let Some(catalog) = cuteafd_loader_placement::families::deepseek_v41::v41_catalog::nvfp4_catalog(snapshot, config, shape)? {
        return Ok(catalog);
    }
    let quant = &config["quantization_config"];
    if quant["quant_method"] == "fp8" {
        anyhow::ensure!(quant["weight_block_size"] == serde_json::json!([128, 128]),
            "Qwen FP8 routed experts must use 128x128 weight blocks");
        return cuteafd_loader_placement::families::deepseek_v41::v41_catalog::fp8_catalog(snapshot, shape);
    }
    if quant["quant_method"] == "exl3" {
        return cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3_catalog_or_read(snapshot, shape, &[4, 5], checkpoint);
    }
    if quant.get("config_groups").is_some() || quant["quant_method"] == "modelopt" {
        anyhow::bail!("Qwen ModelOpt routed experts other than NVFP4 have no expert package: serve the             NVFP4, FP8 (Qwen/Qwen3.8-Flash-Next-FP8) or EXL3 (wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-*) release");
    }
    anyhow::bail!("Qwen BF16 routed experts are fused [512, ...] tensors with no expert package: serve the         FP8 (Qwen/Qwen3.8-Flash-Next-FP8) or EXL3 (wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-*) release")
}
