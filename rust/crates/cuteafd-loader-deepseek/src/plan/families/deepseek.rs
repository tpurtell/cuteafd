//! DeepSeek V4 and V4.1: compressed MLA with indexers, mHC hyper-connections,
//! DeepSeek-native tensor names (optionally with HF-named EXL3 experts).
use anyhow::Result;
use serde_json::Value;

use cuteafd_loader_plan::plan::families::{describe, require, routed_shape};
use crate::families::deepseek_v4::DeepseekV4Config;
use cuteafd_loader_placement::{plan::checkpoint::opt_usize_field, plan::checkpoint::usize_field, plan::checkpoint::Checkpoint};
use cuteafd_loader_plan::{plan::family::ConfigError, plan::family::ExpertContract, plan::family::Family, plan::family::FamilyModel, plan::family::Hint, plan::family::RuntimeStatus};
use cuteafd_loader_placement::{plan::format::Encoding, plan::format::QuantOperand, plan::format::ScaleEncoding};
use cuteafd_loader_placement::{plan::names::indexed, plan::names::indexed_tail};
use cuteafd_loader_plan::plan::spec::*;

pub struct DeepSeek {
    id: &'static str,
    architecture: &'static str,
    runtime: RuntimeStatus,
    decode_lanes: cuteafd_loader_plan::plan::decode_lanes::LaneSupport,
    /// Rows one decode/verify step sends a Spark (V4.1: `V41_DECODE_ROWS`).
    decode_rows: u32,
}

pub static DEEPSEEK_V41: DeepSeek = DeepSeek {
    id: "deepseek_v41",
    architecture: "DeepseekV41ForCausalLM",
    runtime: RuntimeStatus::Serving,
    // Post-#2760 matched min/max A/Bs (#2460): 1 lane wins 1×RTX C4–C16/32K C8 (+20.4% KV),
    // while 2 lanes keep the 2×RTX C16 win and 2.28× larger KV pool.
    decode_lanes: cuteafd_loader_plan::plan::decode_lanes::LaneSupport::OneOrTwo { single_rtx: 1, dual_rtx: 2 },
    decode_rows: cuteafd_core::V41_VERIFY_ROWS as u32,
};
pub static DEEPSEEK_V4: DeepSeek = DeepSeek {
    id: "deepseek_v4",
    architecture: "DeepseekV4ForCausalLM",
    runtime: RuntimeStatus::Serving,
    decode_lanes: cuteafd_loader_plan::plan::decode_lanes::LaneSupport::One {
        reason: "the second lane is not wired yet: V4 Flash, the closest shape to V4.1, is the OneOrTwo candidate awaiting its A/B on its own decode endpoint (#744)" },
    // Installed V4 coordinator manifests fix `decode_rows`; serve passes it.
    decode_rows: 64,
};

fn usize_list(config: &Value, key: &str) -> Vec<usize> {
    config
        .get(key)
        .and_then(Value::as_array)
        .map(|values| values.iter().filter_map(Value::as_u64).map(|v| v as usize).collect())
        .unwrap_or_default()
}

impl Family for DeepSeek {
    fn launch_description(&self, config: &serde_json::Value) -> anyhow::Result<cuteafd_loader_plan::plan::spec::LaunchDescription> {
        let model_type = config.get("model_type").and_then(serde_json::Value::as_str).unwrap_or("?");
        if model_type != self.id { anyhow::bail!("not {}", self.id); }
        Ok(cuteafd_loader_plan::plan::spec::LaunchDescription {
            family: self.id, model_type: model_type.to_owned(), first_expert_layer: 0, last_expert_layer: None,
        })
    }

    fn prefill_limits(&self) -> cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits {
        cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits {
            min_unit_rows: if self.id == "deepseek_v41" {
                u64::from(cuteafd_core::coordinator_programs::V41_LIVE_MIN_ROWS)
            } else { 64 },
            ..Default::default()
        }
    }
    fn decode_lanes(&self) -> cuteafd_loader_plan::plan::decode_lanes::LaneSupport { self.decode_lanes }
    fn decode_rows(&self) -> cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport {
        if self.id == "deepseek_v41" {
            cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport::fixed(
                cuteafd_core::V41_VOCAB_ROWS as u32,
                cuteafd_core::MAX_DSPARK_PROPOSALS as u32,
                "V4.1 compiled verify programs cover up to 256 rows (V41_FP8_AOT / V41_TARGET_CAPACITIES / V41_VOCAB_ROWS)",
            )
        } else {
            cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport::fixed(
                128,
                7,
                "DeepSeek V4 coordinator decode programs cover up to 128 rows (dsv4*_m128 / dsv4*2_*_m128; missing dsv4*_m256 export)",
            )
        }
    }
    fn attention_precision(&self) -> cuteafd_loader_plan::plan::attention_precision::PrecisionSupport {
        if self.id == "deepseek_v41" { cuteafd_loader_plan::plan::attention_precision::MLA_BF16_ONLY }
        else { cuteafd_loader_plan::plan::attention_precision::MLA }
    }
    fn spark_decode(&self) -> Option<cuteafd_loader_plan::plan::spark_executions::SparkDecode> {
        Some(cuteafd_loader_plan::plan::spark_executions::SparkDecode { rows: self.decode_rows })
    }
    fn id(&self) -> &'static str {
        self.id
    }
    fn runtime(&self) -> RuntimeStatus {
        self.runtime
    }
    fn detect(&self, checkpoint: &Checkpoint) -> bool {
        checkpoint.architectures().iter().any(|arch| arch == self.architecture)
    }

    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
        let spec = if self.id == "deepseek_v4" {
            v4_spec(checkpoint).map_err(ConfigError::from_anyhow)?
        } else {
            v41_spec(checkpoint).map_err(ConfigError::from_anyhow)?
        };
        let v4_config = if self.id == "deepseek_v4" {
            Some(DeepseekV4Config::read(&checkpoint.snapshot, dspark_stages(checkpoint))
                .map_err(ConfigError::from_anyhow)?)
        } else { None };
        let mut strided_parts: std::collections::BTreeMap<String, Vec<(String, usize)>> = Default::default();
        for tensor in &checkpoint.tensors {
            let (stem, suffix) = cuteafd_loader_placement::plan::format::split_stem(&tensor.meta.name);
            if suffix.starts_with("strided_") && tensor.meta.shape.len() == 2 {
                strided_parts.entry(stem.into()).or_default().push((tensor.meta.name.clone(), tensor.meta.shape[0]));
            }
        }
        // The checkpoint that stores the tables declares their layout.
        let engram_storage = match checkpoint.view.as_ref().and_then(|view| view.companion()) {
            Some(companion) => cuteafd_loader_io::read_json_file::<Value>(&companion.snapshot().join("config.json"))
                .map_err(|error| ConfigError::from_anyhow(error.into()))?.get("engram_storage").cloned(),
            None => checkpoint.config.get("engram_storage").cloned(),
        };
        Ok(Box::new(DeepSeekModel { exl3_tiers: exl3_target_tiers(checkpoint), strided_parts, engram_storage, id: self.id, spec, v4_config, config: checkpoint.config.clone() }))
    }

    fn classify(&self, _spec: &ModelSpec, name: &str) -> Option<TensorRole> {
        use Component::*;
        match name {
            "embed.weight" => return Some(TensorRole::new(Embedding)),
            // EXL3 stores the vocabulary as `head.{trellis,suh,svh,mul1}`.
            _ if cuteafd_loader_placement::plan::format::split_stem(name).0 == "head" => return Some(TensorRole::new(LmHead)),
            "norm.weight" => return Some(TensorRole::new(Norm)),
            _ => {}
        }
        if name.starts_with("hc_head_") {
            return Some(TensorRole::new(HyperConnection));
        }
        if name.starts_with("vision.") || name.starts_with("aligner.") || name.starts_with("image_") {
            return Some(TensorRole::new(Vision));
        }
        // EXL3 publications store routed experts with HF names.
        if let Some((layer, rest)) = indexed(name, "model.layers.") {
            if let Some((expert, _)) = indexed(rest, "mlp.experts.") {
                return Some(TensorRole::expert(RoutedExpert, layer, expert));
            }
            return Some(TensorRole::layer(Other, layer));
        }
        if let Some((stage, rest)) = indexed_tail(name, "mtp.") {
            if let Some((expert, _)) = indexed(rest, "ffn.experts.")
                .or_else(|| indexed(rest, "mlp.experts."))
            {
                return Some(TensorRole::expert(SpeculatorExpert, stage, expert));
            }
            return Some(TensorRole::layer(Speculator, stage));
        }
        let (layer, rest) = indexed(name, "layers.")?;
        let component = if let Some((expert, _)) = indexed(rest, "ffn.experts.") {
            return Some(TensorRole::expert(RoutedExpert, layer, expert));
        } else if rest.starts_with("attn.compressor.") || rest.starts_with("attn.indexer.compressor.") {
            Compressor
        } else if rest.starts_with("attn.indexer.") {
            Indexer
        } else if rest.starts_with("attn.") {
            Attention
        } else if rest.starts_with("ffn.gate.") {
            Router
        } else if rest.starts_with("ffn.shared_experts.") {
            SharedExpert
        } else if rest.starts_with("hc_") {
            HyperConnection
        } else if rest.starts_with("engram.embed.") {
            MappedTable
        } else if rest.starts_with("engram.") {
            TableProjection
        } else if rest.ends_with("norm.weight") {
            Norm
        } else {
            Other
        };
        Some(TensorRole::layer(component, layer))
    }

    fn expert_catalog(&self) -> bool {
        self.id == "deepseek_v4"
    }

    fn optional(&self, component: Component) -> bool {
        self.id == "deepseek_v4"
            && matches!(component, Component::Speculator | Component::SpeculatorExpert | Component::Vision)
    }

    fn component_hint(&self, component: Component) -> Option<Hint> {
        if self.id == "deepseek_v4" && component == Component::RoutedExpert {
            return Some(Hint {
                what: "DeepSeek V4 routed experts in NVFP4".into(),
                how: "Spark expertd-native serves native MXFP4 and EXL3 K2-K4 experts at the checkpoint \
                      geometry (ExpertGeometry, read_expert_catalog; V4 Pro EXL3 packages exl3-dsv4p-k<tiers> \
                      from CUTEAFD_EXPERT_FAMILIES=dsv4p:exl3-k23). ModelOpt NVFP4 needs the V4.1 NVFP4 \
                      contract (loader v41_nvfp4) generalized the same way.".into(),
            });
        }
        if self.runtime == RuntimeStatus::Serving {
            return None;
        }
        let (what, how) = match component {
            Component::Attention | Component::Compressor | Component::Indexer => (
                "DeepSeek V4 compressed MLA (ratios 4/128 alternating), per-layer compressor and indexer",
                "Map each component against the official inference/model.py. V4.1's attention stack (rust daemon v41_attention_*, v41_compressor, v41_index_*, \
                 native/families/deepseek_v41/) is the template; V4 differs in ratio schedule (4 and 128 \
                 instead of 2 and 1), has an indexer compressor per ratio-4 layer, no CED encoder/decoder \
                 KV sharing, and FP8 128x128 blocks instead of 32x32. b12x kernels: \
                 attention/compressed_sparse_mla, dsv4_compressor, dsa_indexer. The legacy ds4rt engine \
                 (../ds4rt) served this family; its real_full attention path is the numerical reference.",
            ),
            Component::Router => (
                "hash routing on layers 0..num_hash_layers (ffn.gate.tid2eid) plus sqrtsoftplus noaux_tc",
                "tid2eid maps token id to its 6 experts for the first layers (no scores); later layers use \
                 V4.1's router with gate.bias. Add a hash-route path to the router kernel launch.",
            ),
            Component::RoutedExpert | Component::SpeculatorExpert => (
                "routed experts at this family's geometry",
                "Spark expertd-native and the V4.1 AOT exports are specialized to hidden 5120 / \
                 intermediate 2304 / 384 experts / top-6. Parameterize python/tools/export_b12x_v41_* \
                 by (hidden, intermediate, experts, top_k, format) and select the variant from the \
                 model spec; V4 Flash is 4096/2048/256/6 MXFP4, V4 Pro EXL3 K2 is 7168/3072/384/6 \
                 (b12x moe fused_moe Trellis).",
            ),
            Component::HyperConnection => (
                "mHC with hc_head_* output mixing",
                "V4.1 mHC kernels (v41_hc) apply; V4 adds the hc_head_{fn,base,scale} output head.",
            ),
            Component::Speculator => (
                "three-stage dSpark drafter",
                "Same structure as V4.1 dSpark (markov_head, confidence_head, main_proj) at this \
                 family's width; reuse v41_dspark with geometry parameters.",
            ),
            _ => return None,
        };
        Some(Hint { what: what.into(), how: how.into() })
    }


    fn matches_expert_catalog_config(&self, config: &serde_json::Value) -> bool {
        if self.id == "deepseek_v4" {
            config.get("model_type").and_then(serde_json::Value::as_str) == Some("deepseek_v4")
        } else {
            config.get("text_config").is_some()
        }
    }
    fn read_expert_catalog(
        &self,
        snapshot: &std::path::Path,
        _config: &serde_json::Value,
        checkpoint: Option<&Checkpoint>,
    ) -> Option<anyhow::Result<cuteafd_loader_placement::OfficialV41Catalog>> {
        if self.id == "deepseek_v41" {
            return Some(cuteafd_loader_placement::families::deepseek_v41::v41_catalog::read_official_v41_catalog(snapshot));
        }
        Some(read_deepseek_v4_expert_catalog(snapshot, checkpoint))
    }

    fn fitq2_family_layout(&self) -> bool { self.id == "deepseek_v41" }

    fn fitq2_uneven_tp(&self) -> bool { self.id == "deepseek_v41" }

    fn fitq2_components(
        &self,
        view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    ) -> anyhow::Result<Vec<cuteafd_loader_plan::plan::ComponentPlan>> {
        use anyhow::Context;
        use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::fitq2;
        if self.id != "deepseek_v41" {
            return Ok(Vec::new());
        }
        let manifest = view.fitq2().context("DeepSeek V4.1 FITQ 2.0 requires a parsed manifest")?;
        // Enforce strict 0-unknown / 0-missing V4.1 FITQ 2.0 catalog validation before reporting.
        let _catalog = fitq2::open_fitq2_catalog(view.clone())?;
        let dummy = ModelSpec {
            family: "deepseek_v41",
            architecture: "DeepseekV41ForCausalLM".into(),
            hidden: 5120,
            vocab: 129280,
            layers: Vec::new(),
            moe: None,
            speculator: None,
            tables: Vec::new(),
            vision: true,
            notes: Vec::new(),
        };
        cuteafd_loader_plan::plan::fitq2::components(
            manifest,
            |name, _| {
                self.classify(&dummy, name)
                    .map(|role| role.component)
                    .with_context(|| format!("unclassified DeepSeek V4.1 FITQ 2.0 record {name}"))
            },
            |part| matches!(part, Component::Speculator | Component::SpeculatorExpert),
            [],
        )
    }
}

fn dedup(values: &[usize]) -> Vec<usize> {
    let mut out: Vec<usize> = values.to_vec();
    out.sort_unstable();
    out.dedup();
    out
}

/// dSpark stages the checkpoint carries (`mtp.{s}.*`): V4's HF config says
/// one while every V4 checkpoint ships three.
fn dspark_stages(checkpoint: &Checkpoint) -> usize {
    checkpoint
        .tensor_names()
        .filter_map(|name| indexed_tail(name, "mtp.").map(|(index, _)| index))
        .max()
        .map_or(0, |max| max + 1)
}

/// V4's spec from the runtime's own reader (`DeepseekV4Config::read`:
/// `inference/config.json` when the snapshot has one, else the mapped HF
/// config), so serve-dsv4 and the plan see the same schedule.
fn v4_spec(checkpoint: &Checkpoint) -> Result<ModelSpec> {
    let stages = dspark_stages(checkpoint);
    let cfg = DeepseekV4Config::read(&checkpoint.snapshot, stages)?;
    let layers = (0..cfg.n_layers)
        .map(|layer| {
            let ratio = cfg.compress_ratios[layer];
            LayerSpec {
                attention: AttentionKind::CompressedMla { ratio, indexer: ratio == 4 },
                ffn: FfnKind::Moe,
                rope: Some(RopeSpec {
                    dims: cfg.rope_head_dim,
                    theta: if ratio == 0 { cfg.rope_theta } else { cfg.compress_rope_theta },
                }),
            }
        })
        .collect();
    let mut notes = vec![format!("compress ratios {:?}", dedup(&cfg.compress_ratios)), format!("mHC width {}", cfg.hc_mult)];
    if cfg.n_hash_layers > 0 {
        notes.push(format!("hash-routed layers 0..{} (ffn.gate.tid2eid)", cfg.n_hash_layers));
    }
    if checkpoint.snapshot.join("inference/config.json").is_file() {
        notes.push("configuration from inference/config.json (the runtime's reader)".into());
    }
    Ok(ModelSpec {
        family: "deepseek_v4",
        architecture: checkpoint.architectures().first().cloned().unwrap_or_default(),
        hidden: cfg.dim,
        vocab: cfg.vocab_size,
        layers,
        moe: Some(MoeSpec {
            experts: cfg.n_routed_experts,
            top_k: cfg.n_activated_experts,
            intermediate: cfg.moe_inter_dim,
            shared_experts: cfg.n_shared_experts,
            shared_intermediate: cfg.moe_inter_dim,
            scoring: cfg.score_func.clone(),
            routed_scaling: Some(cfg.route_scale),
            groups: None,
        }),
        speculator: (stages > 0).then(|| SpeculatorSpec::Dspark {
            stages,
            experts: cfg.n_routed_experts,
            top_k: cfg.n_activated_experts,
            target_layers: cfg.dspark_target_layer_ids.clone(),
        }),
        tables: Vec::new(),
        vision: checkpoint.config.get("vision_config").is_some(),
        notes,
    })
}

/// V4.1's spec from its HF config. serve-native validates the pinned official
/// configuration (`OfficialV41Config`); the planner describes V4.1
/// publications (EXL3, NVFP4) whose configs extend it, reading the same keys
/// without defaults for the schedule.
fn v41_spec(checkpoint: &Checkpoint) -> Result<ModelSpec> {
    let text = checkpoint.text_config();
    let layers = usize_field(text, "num_hidden_layers")?;
    let ratios = usize_list(text, "compress_ratios");
    anyhow::ensure!(ratios.len() >= layers, "compress_ratios has {} entries for {layers} layers", ratios.len());
    let index_sources = usize_list(text, "index_source_layer_ids");
    let hash_layers = opt_usize_field(text, "num_hash_layers").unwrap_or(0);
    // A layer carries its own indexer when its tensors say so; V4.1 publishes
    // the owners explicitly.
    let has_indexer = |layer: usize| {
        let prefix = format!("layers.{layer}.attn.indexer.");
        checkpoint.tensor_names().any(|name| name.starts_with(&prefix)) || index_sources.contains(&layer)
    };
    let layer_specs = (0..layers)
        .map(|layer| LayerSpec {
            attention: AttentionKind::CompressedMla { ratio: ratios[layer], indexer: has_indexer(layer) },
            ffn: FfnKind::Moe,
            rope: None,
        })
        .collect();
    let stages = dspark_stages(checkpoint);
    let speculator = (stages > 0).then(|| SpeculatorSpec::Dspark {
        stages,
        experts: opt_usize_field(text, "dspark_n_routed_experts")
            .or_else(|| opt_usize_field(text, "n_routed_experts"))
            .unwrap_or(0),
        top_k: opt_usize_field(text, "dspark_num_experts_per_tok")
            .or_else(|| opt_usize_field(text, "num_experts_per_tok"))
            .unwrap_or(0),
        target_layers: usize_list(text, "dspark_target_layer_ids"),
    });
    let engram = usize_list(text, "engram_layer_ids");
    let mut tables = Vec::new();
    if !engram.is_empty() {
        tables.push(MappedTableSpec { name: "engram".into(), layers: engram });
    }
    let mut notes = vec![format!("compress ratios {:?}", dedup(&ratios[..layers]))];
    if let Some(hc) = opt_usize_field(text, "hc_mult") {
        notes.push(format!("mHC width {hc}"));
    }
    if hash_layers > 0 {
        notes.push(format!("hash-routed layers 0..{hash_layers} (ffn.gate.tid2eid)"));
    }
    if let Some(sources) = text.get("kv_source_layer_ids") {
        notes.push(format!("CED KV sources {sources}"));
    }
    Ok(ModelSpec {
        family: "deepseek_v41",
        architecture: "DeepseekV41ForCausalLM".into(),
        hidden: usize_field(text, "hidden_size")?,
        vocab: usize_field(text, "vocab_size")?,
        layers: layer_specs,
        moe: Some(MoeSpec {
            experts: usize_field(text, "n_routed_experts")?,
            top_k: usize_field(text, "num_experts_per_tok")?,
            intermediate: usize_field(text, "moe_intermediate_size")?,
            shared_experts: opt_usize_field(text, "n_shared_experts").unwrap_or(0),
            shared_intermediate: usize_field(text, "moe_intermediate_size")?,
            scoring: text.get("scoring_func").and_then(Value::as_str).unwrap_or("softmax").into(),
            routed_scaling: text.get("routed_scaling_factor").and_then(Value::as_f64),
            groups: None,
        }),
        speculator,
        tables,
        vision: checkpoint.config.get("vision_config").is_some(),
        notes,
    })
}

struct DeepSeekModel {
    id: &'static str,
    spec: ModelSpec,
    v4_config: Option<DeepseekV4Config>,
    config: Value,
    strided_parts: std::collections::BTreeMap<String, Vec<(String, usize)>>,
    /// The declared layout of interleaved Engram tables; None for paired ones.
    engram_storage: Option<Value>,
    /// Decoder tiers of the package every target EXL3 expert runs on.
    exl3_tiers: Option<Vec<usize>>,
}

/// The target's routed EXL3 package tiers from the stored widths, by the catalog's own rule.
fn exl3_target_tiers(checkpoint: &Checkpoint) -> Option<Vec<usize>> {
    use cuteafd_loader_io::formats::exl3_storage::{exl3_module, EXL3_SUFFIXES};
    use cuteafd_loader_placement::families::deepseek_v41::v41_exl3::V41Exl3ProjectionKind;
    let mut modules = std::collections::BTreeMap::new();
    let mut seen = std::collections::BTreeSet::new();
    for (at, tensor) in checkpoint.tensors.iter().enumerate() {
        let Some(stem) = tensor.meta.name.strip_suffix(".trellis").filter(|stem|
            stem.starts_with("layers.") && stem.contains(".ffn.experts.")) else { continue };
        // One module per stored tile width decides.
        if !seen.insert(tensor.meta.shape.last().copied()) { continue; }
        let prefix = format!("{stem}.");
        let start = checkpoint.tensors[..at].partition_point(|t| t.meta.name.as_str() < prefix.as_str());
        let members = checkpoint.tensors[start..].iter().take_while(|t| t.meta.name.starts_with(&prefix))
            .map(|t| (&t.meta.name[prefix.len()..], &t.meta)).filter(|(suffix, _)| EXL3_SUFFIXES.contains(suffix))
            .collect::<std::collections::BTreeMap<_, _>>();
        let suffixes = members.keys().copied().collect::<Vec<_>>();
        let module = exl3_module(stem, &suffixes, |suffix| members.get(suffix).copied()).ok()?;
        modules.insert(stem.to_owned(), cuteafd_loader_placement::V41Exl3Projection { name: stem.to_owned(),
            kind: match stem.rsplit('.').next() {
                Some("w2" | "down_proj") => V41Exl3ProjectionKind::Down,
                Some("w3" | "up_proj") => V41Exl3ProjectionKind::Up,
                _ => V41Exl3ProjectionKind::Gate,
            },
            bits: module.bits, codebook: module.codebook,
            input_features: module.input_features, output_features: module.output_features });
    }
    if modules.is_empty() { return None; }
    cuteafd_loader_placement::families::deepseek_v41::v41_exl3::decoder_family(&modules).ok()
}

impl DeepSeekModel {
    fn geometry(&self) -> Option<&'static str> {
        let moe = self.spec.moe.as_ref()?;
        cuteafd_core::ExpertGeometry {
            hidden: self.spec.hidden as u32,
            experts: moe.experts as u32,
            topk: moe.top_k as u32,
            intermediate: moe.intermediate as u32,
            layers: self.spec.layers.len() as u32,
            activation: cuteafd_core::ExpertActivation::SiluClamp10,
        }
        .family()
    }

    fn routed(&self, stem: &str, operand: &QuantOperand) -> Result<(), String> {
        let moe = self.spec.moe.as_ref().ok_or("no MoE geometry")?;
        let geometry = self.geometry().ok_or_else(|| format!("no expert kernels at hidden {} / intermediate {} / {} \
            experts / top-{} (cuteafd_core::ExpertGeometry)", self.spec.hidden, moe.intermediate, moe.experts, moe.top_k))?;
        if operand.exl3_routed().is_some() && geometry == "dsv4f" {
            return Err("unsupported: EXL3 for DeepSeek V4 Flash".into());
        }
        let shape = routed_shape(stem, self.spec.hidden, moe.intermediate)
            .ok_or_else(|| format!("not a routed projection (w1/w2/w3 or gate/up/down_proj)"))?;
        require(operand.logical == shape, || format!("{geometry} experts are {shape:?}, found {}", describe(operand)))?;
        if self.id == "deepseek_v41" {
            // Which EXL3 widths run is the package's answer (`experts`), not a list here.
            return require(operand.is_mxfp4(32) || operand.exl3_routed().is_some() || operand.is_nvfp4(), || {
                format!("{geometry} experts run MXFP4 (E2M1 + UE8M0 per 32), EXL3 or ModelOpt NVFP4; found {}", describe(operand))
            });
        }
        require(operand.is_mxfp4(32) || matches!(operand.exl3_routed(), Some((2..=4, _))), || {
            format!("{geometry} experts run MXFP4 (E2M1 + UE8M0 per 32), EXL3 K2-K4; found {}", describe(operand))
        })
    }

    /// Block-FP8 coordinator weights: E4M3 with UE8M0 scales, 32x32 (V4.1)
    /// or 128x128 with 128-multiple extents (V4's scale prep).
    fn coordinator(&self, stem: &str, operand: &QuantOperand) -> Result<(), String> {
        if self.id == "deepseek_v41" && self.config["quantization_config"]["quant_method"] == "exl3" {
            // Attention, shared experts, indexer, drafter and head as EXL3 modules; the matrices
            // beside them in F16, run in their official dtype.
            if let Some((bits, _)) = operand.exl3_codebook() {
                return cuteafd_loader_placement::formats::trellis_core::validate_core_width(stem, bits)
                    .map_err(|error| error.to_string());
            }
            if operand.is_plain(&[Encoding::F16]) { return Ok(()); }
        }
        if operand.is_plain(&[Encoding::Bf16, Encoding::F32]) || matches!(operand.encoding, Encoding::Int { .. }) {
            return Ok(());
        }
        let block = if self.id == "deepseek_v4" { 128 } else { 32 };
        let extents = operand.matrix().is_some_and(|(n, k)| n % block == 0 && k % block == 0);
        require(operand.is_fp8_block(block, &[ScaleEncoding::Ue8m0]) && extents, || {
            format!("coordinator weights are BF16, FP32, integer or E4M3 with UE8M0 {block}x{block} block scales over \
                {block}-multiple extents; found {}", describe(operand))
        })
    }
}

impl FamilyModel for DeepSeekModel {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    /// Both native DeepSeek contracts declare their own device and host owners.
    fn contract_admission(&self) -> bool { matches!(self.id, "deepseek_v4" | "deepseek_v41") }

    /// The native slot ABI applies to the selected expert ranks only. Auto
    /// onboarding can leave every attached Spark without any expert layers.
    fn admits_expert_packages(&self) -> bool {
        self.id == "deepseek_v41" && self.exl3_tiers.as_deref() == cuteafd_loader_io::Exl3Codebook::Mul1.native_slot_menu()
    }

    /// V4.1's Engram pipeline preloads both layers' tables.
    fn mapped_table_preload(&self) -> bool {
        self.id == "deepseek_v41"
    }

    fn placement(&self, input: &cuteafd_loader_plan::plan::PlanInput, report: &mut cuteafd_loader_plan::plan::PlanReport,
        options: &mut cuteafd_loader_plan::plan::layout::LayoutOptions, _requested: cuteafd_loader_plan::plan::ExpertPlacement)
        -> Option<anyhow::Result<cuteafd_core::memory_layout::MemoryLayout>> {
        match self.id {
            "deepseek_v4" => Some(Ok(crate::plan::layout::deepseek_v4::layout(report, self, input, options))),
            "deepseek_v41" => Some(crate::plan::layout::v41::layout(report, self, input, options)),
            _ => None,
        }
    }

    fn cache_geometry(&self, options: cuteafd_loader_placement::serving_capacity::CacheOptions)
        -> Result<Option<cuteafd_loader_placement::serving_capacity::FamilyCacheGeometry>, cuteafd_loader_placement::serving_capacity::CacheGeometryError> {
        use cuteafd_loader_placement::serving_capacity::CacheGeometryError;
        use crate::{serving_capacity::deepseek_v41_cache_geometry, serving_capacity::deepseek_v4_cache_geometry};
        if let Some(cfg) = &self.v4_config {
            deepseek_v4_cache_geometry(cfg, options.coordinator_ranks, options.prefill_rows,
                options.native_mtp_layers).map(Some)
        } else if options.native_mtp_layers == 0 {
            deepseek_v41_cache_geometry(&self.config, options.coordinator_ranks).map(Some)
        } else {
            Err(CacheGeometryError::Unsupported {
                family: "deepseek_v41", what: "dSpark state is a separate reservation, not a target cache",
            })
        }
    }

    fn accepts(&self, role: &TensorRole, stem: &str, operand: &mut QuantOperand) -> Result<(), String> {
        match (self.id, role.component) {
            (_, Component::RoutedExpert) => self.routed(stem, operand),
            ("deepseek_v4", Component::Vision) => Err("serve-dsv4 takes no images".into()),
            (_, Component::SpeculatorExpert) => self.routed(stem, operand),
            (_, Component::MappedTable) => {
                let strided = operand.companions.iter().any(|s| s == "strided");
                if strided {
                    require(self.id == "deepseek_v41", || "strided engram requires V4.1".into())?;
                    let storage = self.engram_storage.as_ref()
                        .ok_or_else(|| "strided engram requires the checkpoint's fp8_row_interleaved_v1 declaration".to_string())?;
                    let storage = cuteafd_loader_placement::families::deepseek_v41::v41_config::EngramStorage::parse(storage)
                        .map_err(|error| format!("strided engram: {error:#}"))?;
                    let layer = role.layer.ok_or_else(|| "strided engram has no layer".to_string())?;
                    let parts = storage.parts.get(&layer.to_string())
                        .ok_or_else(|| "strided engram declared at unsupported layer".to_string())?;
                    require(parts.iter().map(|part| part.rows).sum::<usize>() == operand.logical[0]
                        && self.strided_parts.get(stem) == Some(&parts.iter().map(|p| (p.tensor.clone(), p.rows)).collect()),
                        || "strided engram config/header part rows differ".into())?;
                }
                require(self.engram_storage.is_none() || strided,
                    || "declared strided engram has a paired tensor layout".into())?;
                require(operand.is_fp8_row_groups(32, &[ScaleEncoding::Ue8m0]) || operand.is_nvfp4(),
                    || format!("engram rows are E4M3 with UE8M0 1x32 scales or NVFP4; found {}", describe(operand)))
            },
            _ => self.coordinator(stem, operand),
        }
    }

    fn experts(&self, operand: &QuantOperand) -> Option<ExpertContract> {
        let geometry = self.geometry()?;
        let format = match operand.exl3_routed() {
            Some((_, codebook)) if self.id == "deepseek_v41" => format!("exl3-k{}{}",
                cuteafd_loader_io::formats::exl3_storage::tier_tag(self.exl3_tiers.as_ref()?), codebook.package_suffix()),
            // The decoder-tier package the runtime loads, not the checkpoint
            // tier: Pro K2/K3 serve the shipped k23 pair (v41_catalog
            // exl3_catalog_or_read(.., &[2, 3])), a uniform tier its adjacent pair.
            Some((2 | 3, codebook)) => format!("exl3-k23{}", codebook.package_suffix()),
            Some((bits, codebook)) => format!("exl3-k{bits}{}{}", if bits == 6 { 5 } else { bits + 1 }, codebook.package_suffix()),
            None if operand.is_mxfp4(32) => "mxfp4".into(),
            None if operand.is_nvfp4() => "nvfp4".into(),
            None => return None,
        };
        let serve = if self.id == "deepseek_v4" { "serve-dsv4" } else { "serve-native" };
        Some(ExpertContract {
            package: format!("{geometry}:{format} (expertd-native)"),
            block: 128,
            // Native packages remain bounded independently of transport capacity.
            spark_worlds: cuteafd_loader_placement::plan::experts_core::spark_worlds(&format!("{geometry}:{format}"), self.spec().moe.as_ref()?.intermediate),
            local: Ok(format!("{serve} native RTX whole-layer or TP2 expert package")),
        })
    }
}

fn read_deepseek_v4_expert_catalog(
    snapshot: &std::path::Path,
    checkpoint: Option<&Checkpoint>,
) -> anyhow::Result<cuteafd_loader_placement::OfficialV41Catalog> {
    use anyhow::{ensure, Context};
    use cuteafd_core::DType;
    use std::collections::{BTreeMap, BTreeSet};
    let v4 = DeepseekV4Config::read(snapshot, 0)?;
    let (hidden, intermediate) = (v4.dim, v4.moe_inter_dim);
    ensure!(hidden % 32 == 0 && intermediate % 32 == 0,
        "DeepSeek V4 expert extents {hidden}x{intermediate} are not K32-aligned");
    let backbone = cuteafd_loader_io::RoutedExpertShape {
        layers: v4.n_layers, first_layer: 0, experts: v4.n_routed_experts, topk: v4.n_activated_experts,
        hidden, intermediate, draft_stages: 0, draft_experts: 0,
        activation: cuteafd_core::ExpertActivation::SiluClamp10,
    };
    let raw_config = cuteafd_loader_placement::families::deepseek_v41::v41_exl3::read_json(&snapshot.join("config.json"), 1024 * 1024)?;
    if raw_config["quantization_config"]["quant_method"] == "exl3" {
        ensure!(hidden != 4096, "unsupported: EXL3 for DeepSeek V4 Flash");
        return cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3_catalog_or_read(snapshot, backbone, &[2, 3], checkpoint);
    }
    #[derive(serde::Deserialize)]
    struct Index { weight_map: BTreeMap<String, String> }
    let index: Index = cuteafd_loader_placement::families::deepseek_v41::v41_exl3::read_json(
        &cuteafd_loader_placement::plan::checkpoint::index_path(snapshot)?, 64 * 1024 * 1024,
    ).and_then(|value| Ok(serde_json::from_value(value)?))?;
    let draft_stages = index.weight_map.keys()
        .filter_map(|name| name.strip_prefix("mtp.")?.split('.').next()?.parse::<usize>().ok())
        .max().map_or(0, |stage| stage + 1);
    let draft_experts = index.weight_map.keys()
        .filter(|name| name.starts_with("mtp.0.ffn.experts.") && name.ends_with(".w1.weight"))
        .count();
    let expect = |name: &str| -> Option<(DType, [usize; 2])> {
        let parts: Vec<_> = name.split('.').collect();
        let routed = parts.len() == 7 && parts[0] == "layers" && parts[2] == "ffn" && parts[3] == "experts";
        if !routed { return None; }
        let (rows, cols) = if parts[5] == "w2" { (hidden, intermediate) } else { (intermediate, hidden) };
        match parts[6] {
            "weight" => Some((DType::I8, [rows, cols / 2])),
            "scale" => Some((DType::F8E8M0, [rows, cols / 32])),
            _ => None,
        }
    };
    let mut shards: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for (name, shard) in &index.weight_map {
        shards.entry(shard).or_default().insert(name);
    }
    let mut tensors = Vec::with_capacity(index.weight_map.len());
    let mut routed = 0usize;
    for (shard, names) in shards {
        let metadata = cuteafd_loader_io::read_safetensors_metadata(&snapshot.join(shard))
            .with_context(|| format!("reading {shard}"))?;
        cuteafd_loader_placement::plan::checkpoint::validate_index_headers(shard, &names, &metadata)?;
        for tensor in metadata.into_iter().filter(|tensor| names.contains(tensor.name.as_str())) {
            let placement = match expect(&tensor.name) {
                Some((dtype, shape)) => {
                    ensure!(tensor.dtype == dtype && tensor.shape == shape,
                        "routed expert {} is {:?} {:?}, expected {dtype:?} {shape:?} (packed FP4 with E8M0 K32 scales)",
                        tensor.name, tensor.dtype, tensor.shape);
                    routed += 1;
                    cuteafd_loader_placement::families::deepseek_v41::v41_catalog::v41_tensor_placement(&tensor.name)
                }
                None => cuteafd_loader_placement::V41TensorPlacement::CoordinatorRtx,
            };
            tensors.push(cuteafd_loader_placement::V41Tensor { shard: shard.to_string(), metadata: tensor, placement });
        }
    }
    ensure!(routed == v4.n_layers * v4.n_routed_experts * 6,
        "checkpoint has {routed} routed expert tensors, expected {} layers x {} experts x 6",
        v4.n_layers, v4.n_routed_experts);
    tensors.sort_by(|a, b| a.metadata.name.cmp(&b.metadata.name));
    Ok(cuteafd_loader_placement::OfficialV41Catalog::from_native_tensors(
        snapshot,
        cuteafd_loader_io::RoutedExpertShape {
            layers: v4.n_layers, first_layer: 0, experts: v4.n_routed_experts, topk: v4.n_activated_experts,
            hidden, intermediate, draft_stages, draft_experts,
            activation: cuteafd_core::ExpertActivation::SiluClamp10,
        },
        tensors,
    ))
}
