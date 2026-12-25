//! Hy4-flash (`HYV4FlashForConditionalGeneration`, `hy_v4_flash`):
//! 42-layer hybrid MLA (12 compressed-indexer DSA + 30 SWA-512) with 4-stream
//! identity hyper-connections (iHC), 4-layer host-mapped Engram (FP8 shards or the
//! checkpoint's own BF16 tensors, by `engram_fp8_embedding`), LatentMoE (41 routed layers ×
//! 512 EXL3 K4 MUL1 experts, top-16, 1536 latent width, 1 shared expert,
//! SwiGLU limit 10.0), optional 5-layer DFly2 drafter and 27-layer ViT (#2478).
//!
//! Validates strictly from the checkpoint's own `config.json`, safetensors
//! tensor headers, and `cuteafd-mc.json` view / `engram_fp8` declarations.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use anyhow::{ensure, Context, Result};

use crate::families::hy4_flash::fitq2::{routed, Catalog, Role};
use cuteafd_loader_plan::plan::fitq2::code_name;
use crate::{families::hy4_flash::weight_layout::core_contract, families::hy4_flash::weight_layout::HEAD_STEM};
use crate::{families::hy4_flash::draft, families::hy4_flash::Hy4DflyConfig, families::hy4_flash::EngramRows, families::hy4_flash::Hy4FlashConfig, families::hy4_flash::Hy4VisionConfig};
use cuteafd_loader_placement::formats::fitq2::Fitq2RoutedPrograms;
use cuteafd_loader_placement::formats::trellis_core::CoreProjection;
use cuteafd_loader_placement::placement::AttentionPlacement;
use cuteafd_loader_placement::plan::checkpoint::CheckpointView;
use cuteafd_loader_placement::{plan::checkpoint::Checkpoint, plan::format::Encoding, plan::format::QuantOperand, plan::names::indexed};
use cuteafd_loader_plan::{plan::family::*, plan::spec::*};

mod placement;
#[cfg(any(test, feature = "test-support"))]
pub mod tests;

pub struct Hy4Flash;
pub static HY4_FLASH: Hy4Flash = Hy4Flash;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Storage {
    Bf16,
    F32,
    I32,
    /// Host-mapped Engram table: BF16 here, or FP8 in `engram-fp8-layer-*-part-*.safetensors`,
    /// which are in no index.
    MappedEngram,
}

#[derive(Debug, Clone)]
pub struct Contract {
    pub role: TensorRole,
    pub shape: Vec<usize>,
    pub storage: Storage,
    pub companions: Vec<&'static str>,
    pub bare: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExpertStorage {
    Exl3 { bits: usize, mul1: bool },
    Bf16,
}

pub struct Model {
    pub cfg: Hy4FlashConfig,
    spec: ModelSpec,
    engram_mapped: cuteafd_loader_io::formats::mapped_preload::MappedPlacement,
    contracts: BTreeMap<String, Contract>,
    pub core: BTreeMap<String, CoreProjection>,
    pub routed_bytes: u64,
    /// Empty for a FITQ 2.0 package.
    pub expert_storage: BTreeMap<usize, ExpertStorage>,
    /// The records of a FITQ 2.0 package.
    pub fitq2: Option<Arc<Catalog>>,
}

/// Every tensor of the target model, keyed by stem ([`Contract::bare`] tensors by name): role, shape and the
/// form it is stored in before any encoding.
pub fn target_contracts(cfg: &Hy4FlashConfig) -> Result<BTreeMap<String, Contract>> {
    let (h, v, hc) = (cfg.hidden, cfg.vocab_size, cfg.hc_mult);

    let mut contracts = BTreeMap::new();
    let mut add = |stem: String, role: TensorRole, shape: Vec<usize>, storage: Storage, companions: Vec<&'static str>, bare: bool| {
        contracts.insert(stem, Contract { role, shape, storage, companions, bare });
    };

    // Globals
    add("model.embed_tokens".into(), TensorRole::new(Component::Embedding), vec![v, h], Storage::Bf16, vec![], false);
    add(HEAD_STEM.into(), TensorRole::new(Component::LmHead), vec![v, h], Storage::Bf16, vec![], false);
    add("model.norm".into(), TensorRole::new(Component::Norm), vec![h], Storage::Bf16, vec![], false);
    add("model.hc_head.hc_head_fn".into(), TensorRole::new(Component::HyperConnection), vec![hc, hc * h], Storage::F32, vec![], true);
    add("model.hc_head.hc_head_base".into(), TensorRole::new(Component::HyperConnection), vec![hc], Storage::F32, vec![], true);
    add("model.hc_head.hc_head_scale".into(), TensorRole::new(Component::HyperConnection), vec![1], Storage::F32, vec![], true);

    for layer in 0..cfg.layers {
        let base = format!("model.layers.{layer}");
        let at = |c| TensorRole::layer(c, layer);
        let attn = cfg.attention(layer);

        // Layer norms + 4-stream iHC
        add(format!("{base}.input_layernorm"), at(Component::Norm), vec![h], Storage::Bf16, vec![], false);
        add(format!("{base}.post_attention_layernorm"), at(Component::Norm), vec![h], Storage::Bf16, vec![], false);
        for tag in ["hc_attn_layer", "hc_mlp_layer"] {
            let p = format!("{base}.{tag}.hc_pre");
            add(format!("{p}.hc_fn"), at(Component::HyperConnection), vec![2 * hc, hc * h], Storage::F32, vec![], true);
            add(format!("{p}.hc_base"), at(Component::HyperConnection), vec![2 * hc], Storage::F32, vec![], true);
            add(format!("{p}.hc_scale"), at(Component::HyperConnection), vec![2], Storage::F32, vec![], true);
        }

        // Attention
        let a = format!("{base}.self_attn");
        add(format!("{a}.q_a_proj"), at(Component::Attention), vec![cfg.q_lora_rank, h], Storage::Bf16, vec![], false);
        add(format!("{a}.q_a_layernorm"), at(Component::Attention), vec![cfg.q_lora_rank], Storage::Bf16, vec![], false);
        add(format!("{a}.q_b_proj"), at(Component::Attention), vec![attn.heads * attn.qk_head_dim(), cfg.q_lora_rank], Storage::Bf16, vec![], false);
        add(format!("{a}.kv_a_proj_with_mqa"), at(Component::Attention), vec![cfg.kv_lora_rank + attn.qk_rope_dim, h], Storage::Bf16, vec![], false);
        add(format!("{a}.kv_a_layernorm"), at(Component::Attention), vec![cfg.kv_lora_rank], Storage::Bf16, vec![], false);
        add(format!("{a}.kv_b_proj"), at(Component::Attention), vec![attn.heads * (attn.qk_nope_dim + attn.v_head_dim), cfg.kv_lora_rank], Storage::Bf16, vec![], false);
        add(format!("{a}.linear_gate"), at(Component::Attention), vec![attn.heads * attn.v_head_dim, h], Storage::Bf16, vec![], false);
        add(format!("{a}.o_proj"), at(Component::Attention), vec![h, attn.heads * attn.v_head_dim], Storage::Bf16, vec![], false);
        add(format!("{a}.post_proj_norm"), at(Component::Attention), vec![h], Storage::Bf16, vec![], false);
        add(format!("{a}.learnable_sink_param"), at(Component::Attention), vec![attn.heads], Storage::F32, vec![], true);

        // Compressed indexer (DSA layers)
        if attn.sparse {
            let d = cfg.indexer_head_dim;
            let n = cfg.indexer_heads;
            let ip = format!("{a}.compressed_indexer");
            add(format!("{ip}.query_projection"), at(Component::Indexer), vec![n * d, cfg.q_lora_rank], Storage::Bf16, vec![], false);
            add(format!("{ip}.head_weight_projection"), at(Component::Indexer), vec![n, h], Storage::Bf16, vec![], false);
            add(format!("{ip}.token_key_projection"), at(Component::Indexer), vec![d, h], Storage::Bf16, vec![], false);
            add(format!("{ip}.token_key_norm"), at(Component::Indexer), vec![d], Storage::Bf16, vec![], false);
            add(format!("{ip}.key_norm"), at(Component::Indexer), vec![d], Storage::F32, vec![], false);
            add(format!("{ip}.key_value_projection"), at(Component::Indexer), vec![d, d], Storage::F32, vec![], false);
            add(format!("{ip}.key_gate_projection"), at(Component::Indexer), vec![d, d], Storage::F32, vec![], false);
            add(format!("{ip}.intra_group_ape"), at(Component::Indexer), vec![cfg.indexer_compress_ratio, d], Storage::F32, vec![], true);
        }

        // FFN: dense vs LatentMoE
        if cfg.dense_layer[layer] {
            add(format!("{base}.mlp.gate_proj"), at(Component::DenseFfn), vec![cfg.intermediate, h], Storage::Bf16, vec![], false);
            add(format!("{base}.mlp.up_proj"), at(Component::DenseFfn), vec![cfg.intermediate, h], Storage::Bf16, vec![], false);
            add(format!("{base}.mlp.down_proj"), at(Component::DenseFfn), vec![h, cfg.intermediate], Storage::Bf16, vec![], false);
            add(format!("{base}.mlp.post_fc2_norm"), at(Component::DenseFfn), vec![h], Storage::Bf16, vec![], false);
        } else {
            let shared = cfg.moe_intermediate * cfg.shared_experts;
            add(format!("{base}.mlp.gate"), at(Component::Router), vec![cfg.experts, h], Storage::Bf16, vec![], false);
            add(format!("{base}.mlp.gate.e_score_correction_bias"), at(Component::Router), vec![cfg.experts], Storage::F32, vec![], true);
            add(format!("{base}.mlp.routed_expert_down_proj"), at(Component::LatentProjection), vec![cfg.routed_expert_hidden, h], Storage::Bf16, vec![], false);
            add(format!("{base}.mlp.routed_expert_up_proj"), at(Component::LatentProjection), vec![h, cfg.routed_expert_hidden], Storage::Bf16, vec![], false);
            add(format!("{base}.mlp.combine_output_norm"), at(Component::LatentProjection), vec![h], Storage::Bf16, vec![], false);
            add(format!("{base}.mlp.shared_experts.gate_proj"), at(Component::SharedExpert), vec![shared, h], Storage::Bf16, vec![], false);
            add(format!("{base}.mlp.shared_experts.up_proj"), at(Component::SharedExpert), vec![shared, h], Storage::Bf16, vec![], false);
            add(format!("{base}.mlp.shared_experts.down_proj"), at(Component::SharedExpert), vec![h, shared], Storage::Bf16, vec![], false);
        }

        // Engram layers (1, 11, 21, 31)
        if let Some(rows) = cfg.engram_rows(layer) {
            let ep = format!("{base}.engram_layer");
            let w = cfg.engram_head_width();
            let concat = cfg.engram_concat_width();
            add(
                format!("{ep}.multi_head_embedding.embedding"),
                at(Component::MappedTable),
                vec![usize::try_from(rows)?, w],
                Storage::MappedEngram,
                vec![],
                false,
            );
            add(format!("{ep}.lookup_table"), at(Component::TableProjection), vec![cfg.engram_lookup_table_size], Storage::I32, vec![], true);
            add(format!("{ep}.unified_pre_gamma"), at(Component::TableProjection), vec![h], Storage::Bf16, vec![], true);
            add(format!("{ep}.value_proj"), at(Component::TableProjection), vec![h, concat], Storage::Bf16, vec!["bias"], false);
            for j in 0..cfg.engram_total_heads() {
                add(format!("{ep}.lookup_per_head_norms.{j}"), at(Component::TableProjection), vec![w], Storage::Bf16, vec![], false);
            }
            for j in 0..hc {
                add(format!("{ep}.key_projs.{j}"), at(Component::TableProjection), vec![h, concat], Storage::Bf16, vec!["bias"], false);
                add(format!("{ep}.norm_key.{j}"), at(Component::TableProjection), vec![h], Storage::Bf16, vec![], false);
                add(format!("{ep}.norm_query.{j}"), at(Component::TableProjection), vec![h], Storage::Bf16, vec![], false);
                add(format!("{ep}.unified_per_hc_scales.{j}"), at(Component::TableProjection), vec![h], Storage::Bf16, vec![], true);
            }
        }
    }
    Ok(contracts)
}

impl Model {
    pub fn open(checkpoint: &Checkpoint) -> Result<Self> {
        if let Some(view) = checkpoint.view.as_ref().filter(|view| view.fitq2().is_some()) {
            return Self::open_fitq2(checkpoint, view);
        }
        let cfg = Hy4FlashConfig::from_hf(&checkpoint.config)?;
        cfg.release_geometry()?;
        let dfly = Hy4DflyConfig::from_hf(&checkpoint.config, &cfg)?;
        let vision = Hy4VisionConfig::from_hf(&checkpoint.config)?;
        let contracts = target_contracts(&cfg)?;

        let routed_bytes = checkpoint.tensors.iter()
            .filter(|t| t.meta.name.contains(".mlp.experts."))
            .map(|t| t.meta.byte_length)
            .sum();

        let mut expert_storage = BTreeMap::new();
        for layer in cfg.routed_layers() {
            expert_storage.insert(layer, detect_expert_storage(checkpoint, layer)?);
        }

        // Read EXL3 compact core projections (K8/K6 MUL1) on target + DFly2 layers.
        let mut expected: BTreeMap<String, Vec<usize>> = contracts.iter()
            .filter(|(_, c)| c.shape.len() == 2 && matches!(c.storage, Storage::Bf16) && !c.bare)
            .map(|(stem, c)| (format!("{stem}.weight"), c.shape.clone()))
            .collect();
        if let Some(dfly_cfg) = &dfly {
            for (stage, &layer) in dfly_cfg.target_kv_layers.iter().enumerate() {
                for (sub, shape) in draft::matrix_shapes(&cfg, layer) {
                    expected.insert(format!("{}{stage}.{sub}.weight", draft::PREFIX), shape.to_vec());
                }
            }
        }
        let core = cuteafd_loader_placement::formats::trellis_core::read_projections(
            checkpoint,
            &expected,
            |name| !name.contains(".mlp.experts.") && !name.starts_with("vit."),
            core_contract,
        )?;

        let fp8_tables = cfg.engram_fp8_embedding && checkpoint.view.as_ref().is_some_and(|view| view.engram_fp8().is_some());
        // Structural presence check on every target contract member.
        for (stem, contract) in &contracts {
            // `engram_placement` checks the FP8 tables; they are in no index.
            if core.contains_key(stem) || contract.storage == Storage::MappedEngram && fp8_tables {
                continue;
            }
            let name = if contract.bare { stem.clone() } else { format!("{stem}.weight") };
            ensure!(
                checkpoint.contains_tensor(&name),
                "Hy4-flash checkpoint lacks {name} ({:?})",
                contract.role.component
            );
            for companion in &contract.companions {
                let comp = format!("{stem}.{companion}");
                ensure!(
                    checkpoint.contains_tensor(&comp),
                    "Hy4-flash checkpoint lacks {comp} ({:?})",
                    contract.role.component
                );
            }
        }

        let engram_mapped = crate::families::hy4_flash::engram::engram_placement(checkpoint, &cfg)?;
        let spec = build_spec(&cfg, dfly.as_ref(), vision.is_some(), &storage_note(&expert_storage), checkpoint);

        Ok(Self {
            cfg,
            spec,
            engram_mapped,
            contracts,
            core,
            routed_bytes,
            expert_storage,
            fitq2: None,
        })
    }

    /// The catalog has checked every record; FP8 tables may come from a second checkpoint.
    fn open_fitq2(checkpoint: &Checkpoint, view: &CheckpointView) -> Result<Self> {
        let catalog = Catalog::open(view)?;
        let manifest = view.fitq2().context("not a FITQ 2.0 package")?;
        let cfg = catalog.cfg.clone();
        let dfly = Hy4DflyConfig::from_hf(&checkpoint.config, &cfg)?;
        let vision = Hy4VisionConfig::from_hf(&checkpoint.config)?;
        let routed_bytes = catalog.roles.iter().filter(|(_, role)| matches!(role, Role::Expert { .. }))
            .flat_map(|(name, _)| manifest.records[name].parts.values()).map(|part| part.byte_length).sum();
        let codes: BTreeSet<u32> = catalog.experts.values().flat_map(|experts| experts.codes()).map(|code| code as u32).collect();
        let storage = format!("FITQ 2.0 {}", codes.into_iter().map(code_name).collect::<Vec<_>>().join(", "));
        Ok(Self {
            spec: build_spec(&cfg, dfly.as_ref(), vision.is_some(), &storage, checkpoint),
            engram_mapped: crate::families::hy4_flash::engram::engram_placement(checkpoint, &cfg)?,
            contracts: target_contracts(&cfg)?,
            core: catalog.core.clone(),
            routed_bytes,
            expert_storage: BTreeMap::new(),
            fitq2: Some(Arc::new(catalog)),
            cfg,
        })
    }

    pub fn routed(&self) -> Vec<usize> {
        self.cfg.routed_layers()
    }
}

/// The Spark and card programs of a FITQ 2.0 package's experts.
fn fitq2_experts(programs: Fitq2RoutedPrograms) -> ExpertContract {
    ExpertContract {
        package: routed::package_name(programs).replacen("exl3-hy4f-", "hy4f:exl3-", 1),
        block: 128,
        spark_worlds: routed::SPARK_WORLDS.to_vec(),
        local: Ok("Hy4-flash RTX FITQ 2.0 experts (whole 1x or TP2 768+768)".into()),
    }
}

pub fn detect_expert_storage(checkpoint: &Checkpoint, layer: usize) -> Result<ExpertStorage> {
    let trellis_name = format!("model.layers.{layer}.mlp.experts.0.gate_proj.trellis");
    if let Some(header) = checkpoint.header(&trellis_name) {
        let bits = header.shape.get(2).map(|rows| rows / 16).filter(|bits| (1..=8).contains(bits))
            .ok_or_else(|| anyhow::anyhow!("{trellis_name}: EXL3 trellis shape {:?} encodes no width", header.shape))?;
        let mul1 = checkpoint.contains_tensor(&format!("model.layers.{layer}.mlp.experts.0.gate_proj.mul1"));
        return Ok(ExpertStorage::Exl3 { bits, mul1 });
    }
    let bf16_name = format!("model.layers.{layer}.mlp.experts.0.gate_proj.weight");
    if let Some(header) = checkpoint.header(&bf16_name) {
        ensure!(header.dtype == cuteafd_core::DType::Bf16,
            "{bf16_name}: unsupported Hy4-flash routed expert dtype {:?}", header.dtype);
        return Ok(ExpertStorage::Bf16);
    }
    anyhow::bail!("Hy4-flash checkpoint lacks routed expert headers at layer {layer} ({trellis_name} or {bf16_name})")
}

/// How the experts are stored, for the plan's notes.
fn storage_note(expert_storage: &BTreeMap<usize, ExpertStorage>) -> String {
    let mut formats = BTreeMap::<String, Vec<usize>>::new();
    for (&layer, &storage) in expert_storage {
        let label = match storage {
            ExpertStorage::Exl3 { bits, mul1: true } => format!("EXL3 K{bits} MUL1"),
            ExpertStorage::Exl3 { bits, mul1: false } => format!("EXL3 K{bits} MCG"),
            ExpertStorage::Bf16 => "BF16".to_string(),
        };
        formats.entry(label).or_default().push(layer);
    }
    formats.iter().map(|(label, ls)| format!("{label} ({} layers)", ls.len())).collect::<Vec<_>>().join("; ")
}

fn build_spec(
    cfg: &Hy4FlashConfig,
    dfly: Option<&Hy4DflyConfig>,
    vision: bool,
    expert_storage: &str,
    checkpoint: &Checkpoint,
) -> ModelSpec {
    let layers = (0..cfg.layers).map(|layer| {
        let attn = cfg.attention(layer);
        LayerSpec {
            attention: if attn.sparse {
                AttentionKind::MlaDsa { indexer: true }
            } else {
                AttentionKind::Mla { rope: true, output_gate: true }
            },
            ffn: if cfg.dense_layer[layer] {
                FfnKind::Dense { intermediate: cfg.intermediate }
            } else {
                FfnKind::Moe
            },
            rope: Some(RopeSpec {
                dims: attn.qk_rope_dim,
                theta: if attn.sparse { cfg.sparse_rope_theta } else { cfg.swa_rope_theta },
            }),
        }
    }).collect();

    let engram_rows = cfg.engram_layers.iter().filter_map(|&l| cfg.engram_rows(l)).sum::<u64>();
    let engram_gib = engram_rows as f64 * cfg.engram_table_rows().bytes() as f64 / (1u64 << 30) as f64;
    let mut notes = vec![
        format!(
            "attention: hybrid MLA ({} DSA layers {:?} with {} heads + {}-head compressed indexer C{} top-{}/{}; \
             {} SWA-{} layers with {} heads; kv_lora_rank {}, qk {}/{}, v {}, learnable F32 sinks, sigmoid output gate, sandwich norm)",
            cfg.sparse_layers().len(), cfg.sparse_layers(), cfg.sparse_heads, cfg.indexer_heads,
            cfg.indexer_compress_ratio, cfg.indexer_group_topk, cfg.indexer_candidate_topk,
            cfg.swa_layers().len(), cfg.sliding_window, cfg.swa_heads,
            cfg.kv_lora_rank, cfg.qk_nope_dim, cfg.qk_rope_dim, cfg.v_head_dim
        ),
        format!(
            "residuals: {}-stream identity hyper-connections (iHC, eps {}, magnitude {}) + hc_head collapse before final RMSNorm",
            cfg.hc_mult, cfg.hc_eps, cfg.hc_magnitude
        ),
        format!(
            "LatentMoE: {} routed layers (layer 0 dense {}), {}->{}, {} experts top-{} (sigmoid + bias, scale {}), \
             {} shared expert ({}), SwiGLU clamp {}; storage: {}",
            cfg.routed_layers().len(), cfg.intermediate, cfg.hidden, cfg.routed_expert_hidden,
            cfg.experts, cfg.topk, cfg.routed_scaling_factor, cfg.shared_experts, cfg.moe_intermediate,
            cfg.swiglu_limit,
            expert_storage
        ),
        format!(
            "Engram: 4 host-mapped {} tables at layers {:?} ({} heads x {} dims, {} total rows); storage: {}",
            cfg.engram_table_rows().label(),
            cfg.engram_layers, cfg.engram_total_heads(), cfg.engram_head_width(),
            engram_rows,
            match cfg.engram_table_rows() {
                EngramRows::Fp8 => format!("engram_fp8 strided shards ({engram_gib:.1} GiB, bitwise-exact to BF16 roundtrip)"),
                EngramRows::Bf16 => format!("the checkpoint's own tensors ({engram_gib:.1} GiB), not rounded"),
            },
        ),
    ];
    if let Some(d) = dfly {
        notes.push(format!(
            "bundled DFly2 drafter: {} layers (kv taps {:?}, index taps {:?}, top-{})",
            d.layers, d.target_kv_layers, d.target_index_layers, d.target_index_topk
        ));
    }

    ModelSpec {
        family: "hy4_flash",
        architecture: checkpoint.architectures().first().cloned().unwrap_or_default(),
        hidden: cfg.hidden,
        vocab: cfg.vocab_size,
        layers,
        moe: Some(MoeSpec {
            experts: cfg.experts,
            top_k: cfg.topk,
            intermediate: cfg.moe_intermediate,
            shared_experts: cfg.shared_experts,
            shared_intermediate: cfg.moe_intermediate * cfg.shared_experts,
            scoring: "sigmoid + bias".into(),
            routed_scaling: Some(cfg.routed_scaling_factor),
            groups: Some((cfg.n_group, cfg.topk_group)),
        }),
        speculator: dfly.map(|d| SpeculatorSpec::Dfly2 { layers: d.layers, target_layers: d.target_kv_layers.clone() }),
        tables: vec![MappedTableSpec { name: "engram".into(), layers: cfg.engram_layers.clone() }],
        vision,
        notes,
    }
}

/// The part of the model a tensor belongs to.
pub fn classify(layers: usize, name: &str) -> Option<TensorRole> {
    if name.starts_with("vit.") {
        return Some(TensorRole::new(Component::Vision));
    }
    if name.starts_with("model.dfly_layers.") {
        return Some(TensorRole::new(Component::Speculator));
    }
    if name.starts_with("lm_head.") {
        return Some(TensorRole::new(Component::LmHead));
    }
    let rest = name.strip_prefix("model.")?;
    if rest.starts_with("embed_tokens.") {
        return Some(TensorRole::new(Component::Embedding));
    }
    if rest.starts_with("norm.") {
        return Some(TensorRole::new(Component::Norm));
    }
    if rest.starts_with("hc_head.") {
        return Some(TensorRole::new(Component::HyperConnection));
    }
    let (layer, rest) = indexed(rest, "layers.")?;
    if layer >= layers {
        return None;
    }
    if let Some(expert) = rest.strip_prefix("mlp.experts.")
        .and_then(|r| r.split_once('.'))
        .and_then(|(e, _)| e.parse::<usize>().ok())
    {
        return Some(TensorRole::expert(Component::RoutedExpert, layer, expert));
    }
    let component = if rest.starts_with("self_attn.compressed_indexer.") {
        Component::Indexer
    } else if rest.starts_with("self_attn.") {
        Component::Attention
    } else if rest.starts_with("hc_attn_layer.") || rest.starts_with("hc_mlp_layer.") {
        Component::HyperConnection
    } else if rest.starts_with("input_layernorm.") || rest.starts_with("post_attention_layernorm.") {
        Component::Norm
    } else if rest.starts_with("engram_layer.multi_head_embedding.embedding.") {
        Component::MappedTable
    } else if rest.starts_with("engram_layer.") {
        Component::TableProjection
    } else if rest.starts_with("mlp.gate.") {
        Component::Router
    } else if rest.starts_with("mlp.shared_experts.") {
        Component::SharedExpert
    } else if rest.starts_with("mlp.routed_expert_") || rest.starts_with("mlp.combine_output_norm.") {
        Component::LatentProjection
    } else if rest.starts_with("mlp.") {
        Component::DenseFfn
    } else {
        return None;
    };
    Some(TensorRole::layer(component, layer))
}

impl Family for Hy4Flash {
    fn launch_description(&self, config: &serde_json::Value) -> anyhow::Result<cuteafd_loader_plan::plan::spec::LaunchDescription> {
        let model_type = config.get("model_type").and_then(serde_json::Value::as_str).unwrap_or("?");
        if model_type != "hy_v4_flash" { anyhow::bail!("not hy4_flash"); }
        let cfg = crate::families::hy4_flash::Hy4FlashConfig::from_hf(config)?;
        let first = cfg.dense_layer.iter().position(|dense| !dense).unwrap_or(cfg.layers);
        if cfg.dense_layer[first..].iter().any(|dense| *dense) {
            anyhow::bail!("unsupported hy4_flash MoE layer pattern: dense layer after a routed one");
        }
        Ok(cuteafd_loader_plan::plan::spec::LaunchDescription {
            family: "hy4_flash", model_type: model_type.to_owned(), first_expert_layer: first, last_expert_layer: Some(cfg.layers - 1),
        })
    }

    fn id(&self) -> &'static str { "hy4_flash" }
    fn runtime(&self) -> RuntimeStatus { RuntimeStatus::Serving }
    fn attention_precision(&self) -> cuteafd_loader_plan::plan::attention_precision::PrecisionSupport {
        cuteafd_loader_plan::plan::attention_precision::MLA_BF16_ONLY
    }
    fn decode_lanes(&self) -> cuteafd_loader_plan::plan::decode_lanes::LaneSupport {
        cuteafd_loader_plan::plan::decode_lanes::LaneSupport::One {
            reason: "Hy4-flash serving starts on one decode lane; a second lane waits for a measured two-lane A/B (#2478)",
        }
    }
    fn decode_rows(&self) -> cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport {
        cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport::fixed(
            crate::placement::families::hy4_flash::WIDE_DECODE_ROWS,
            7,
            "Hy4-flash split-K decode exports cover at most 128 rows (missing hy4f*_m256)",
        )
    }
    fn spark_decode(&self) -> Option<cuteafd_loader_plan::plan::spark_executions::SparkDecode> {
        Some(cuteafd_loader_plan::plan::spark_executions::SparkDecode { rows: crate::placement::families::hy4_flash::DECODE_ROWS })
    }
    fn eager_native_core_headers(&self) -> bool { true }
    fn eager_expert_header(&self, name: &str) -> bool {
        let Some(tail) = name.strip_prefix("model.layers.") else { return false; };
        let Some((layer, tail)) = tail.split_once(".mlp.experts.") else { return false; };
        layer.parse::<usize>().is_ok()
            && matches!(
                tail,
                "0.gate_proj.trellis" | "0.gate_proj.mul1" | "0.gate_proj.weight"
                    | "0.up_proj.trellis" | "0.down_proj.trellis"
            )
    }
    fn fp8_native_mtp_layers(&self, config: &serde_json::Value) -> Option<(&'static str, std::ops::Range<usize>)> {
        let layers = config.get("dfly_num_hidden_layers").and_then(serde_json::Value::as_u64)? as usize;
        (layers > 0).then_some(("model.dfly_layers.", 0..layers))
    }
    fn detect(&self, checkpoint: &Checkpoint) -> bool {
        checkpoint.architectures().iter().any(|a| a == "HYV4FlashForConditionalGeneration")
            || checkpoint.model_type() == Some("hy_v4_flash")
    }
    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
        Ok(Box::new(Model::open(checkpoint).map_err(ConfigError::from_anyhow)?))
    }
    fn classify(&self, spec: &ModelSpec, name: &str) -> Option<TensorRole> {
        classify(spec.layers.len(), name)
    }
    fn fitq2_components(&self, view: &CheckpointView) -> Result<Vec<cuteafd_loader_plan::plan::ComponentPlan>> {
        Catalog::read(view)?.components(view.fitq2().context("not a FITQ 2.0 package")?)
    }
    fn fitq2_family_layout(&self) -> bool { true }
    fn fitq2_slots_only(&self) -> bool { true }
    /// The matrices that stay encoded. The card holds the others in BF16.
    fn fitq2_dense_slices(&self, view: &CheckpointView, ranks: usize, attention: AttentionPlacement)
        -> Result<Option<cuteafd_loader_plan::plan::fitq2::DenseSlices>> {
        let ranks = if attention == AttentionPlacement::Layers { 1 } else { ranks };
        Catalog::read(view)?.dense_slices(ranks).map(Some)
    }
    fn component_hint(&self, component: Component) -> Option<Hint> {
        if component == Component::Vision { return None; }
        let how = match component {
            Component::Attention => "Export Hy4-flash absorbed MLA (H=32 DSA / H=64 SWA-512, scale=1/16, F32 learnable sinks folded into W_UV + sigmoid linear_gate + o_proj + post_proj_norm); see #2478.",
            Component::Indexer => "Export Hy4-flash 16-head compressed indexer (4-token gated pooling + intra_group_ape + top-511 group recall + current group -> 2048 candidate slots); see #2478.",
            Component::HyperConnection => "Export 4-stream iHC pre/post kernels and MhcHeadKernel(H=3072) in sparkinfer-glmrt; see #2478.",
            Component::RoutedExpert => "Wire hy4f EXL3 K4 MUL1 routed expert package (H1536, I1536, E512, K16, swiglu_limit=10.0) on the MUL1 branches (#415 / #2538); see #2478.",
            Component::MappedTable | Component::TableProjection => "Wire Hy4EngramTable + shared look-ahead and 4-stream GPU Engram gate kernel; see #2478.",
            Component::Speculator => "Bundled DFly2 requires the validated Hy4-flash draft headers and matching coordinator programs; use SPECULATOR=off for target-only serving.",
            _ => "Implement Hy4-flash text forward, golden parity, and serve-hy4f over the shared scheduler; see #2478.",
        };
        Some(Hint {
            what: format!("Hy4-flash {} execution is planned (#2478)", component.label()),
            how: how.into(),
        })
    }
    fn optional(&self, component: Component) -> bool {
        matches!(component, Component::Vision | Component::Speculator)
    }
    fn expert_catalog(&self) -> bool {
        true
    }


    fn matches_expert_catalog_config(&self, config: &serde_json::Value) -> bool {
        config["model_type"] == "hy_v4_flash"
    }
    fn read_expert_catalog(
        &self,
        snapshot: &std::path::Path,
        config: &serde_json::Value,
        checkpoint: Option<&Checkpoint>,
    ) -> Option<anyhow::Result<cuteafd_loader_placement::OfficialV41Catalog>> {
        use anyhow::{ensure, Context};
        Some((|| {
            let cfg = crate::families::hy4_flash::Hy4FlashConfig::from_hf(config)?;
            cfg.release_geometry()?;
            let first_layer = cfg.dense_layer.iter().position(|&dense| !dense)
                .context("Hy4-flash config has no routed layers")?;
            let end = cfg.dense_layer.iter().rposition(|&dense| !dense).unwrap() + 1;
            ensure!(cfg.dense_layer[first_layer..end].iter().all(|&dense| !dense),
                "Hy4-flash routed layer set is not contiguous");
            let shape = cuteafd_loader_io::RoutedExpertShape {
                layers: end, first_layer, experts: cfg.experts, topk: cfg.topk,
                hidden: cfg.routed_expert_hidden, intermediate: cfg.moe_intermediate,
                draft_stages: 0, draft_experts: 0, activation: cuteafd_core::ExpertActivation::SiluClamp10,
            };
            let is_exl3 = config["quantization_config"]["quant_method"] == "exl3"
                || checkpoint.is_some_and(|c| c.contains_tensor(&format!("model.layers.{first_layer}.mlp.experts.0.gate_proj.trellis")));
            ensure!(is_exl3, "Hy4-flash expert catalog supports EXL3 MUL1 checkpoints; BF16 fused experts have no Spark/RTX package");
            cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3_catalog_or_read(snapshot, shape, &[4, 5], checkpoint)
        })())
    }
}

impl FamilyModel for Model {
    fn spec(&self) -> &ModelSpec { &self.spec }
    fn mapped_only_table_placement(&self, _checkpoint: &Checkpoint)
        -> Option<cuteafd_loader_io::formats::mapped_preload::MappedPlacement> {
        Some(self.engram_mapped.clone())
    }
    fn contract_admission(&self) -> bool { true }
    fn native_serving_admission(&self) -> bool { true }
    fn cache_geometry(
        &self,
        options: cuteafd_loader_placement::serving_capacity::CacheOptions,
    ) -> Result<Option<cuteafd_loader_placement::serving_capacity::FamilyCacheGeometry>, cuteafd_loader_placement::serving_capacity::CacheGeometryError> {
        use crate::{families::hy4_flash::execution::CacheLayout, families::hy4_flash::execution::PAGE_ROWS};
        use cuteafd_loader_placement::{placement::AttentionPlacement, placement::LayerMode};
        use crate::placement::families::hy4_flash as placement_hy4;
        use cuteafd_loader_placement::{serving_capacity::CacheGeometryError, serving_capacity::FamilyCacheGeometry, serving_capacity::KvPlacement, serving_capacity::RankCacheGeometry};
        if !matches!(options.coordinator_ranks, 1 | 2) {
            return Err(CacheGeometryError::Unsupported {
                family: "hy4_flash",
                what: "requires one or two coordinator GPUs",
            });
        }
        if options.native_mtp_layers > 0 {
            return Err(CacheGeometryError::Unsupported {
                family: "hy4_flash",
                what: "optional DFly2 drafter is reserved separately from target cache",
            });
        }
        let gpus = options.coordinator_ranks;
        let attention = placement_hy4::HY4_FLASH
            .check_attention(options.attention_placement, gpus, gpus == 2)
            .map_err(|_| CacheGeometryError::Unsupported {
                family: "hy4_flash",
                what: "unsupported attention placement",
            })?;
        // Cache-only plans bypass admission. Keep their target placements in sync with serve.
        options.hy4_flash_kv.check_attention_placement(gpus, attention)
            .map_err(|_| CacheGeometryError::Unsupported {
                family: "hy4_flash",
                what: "unsupported 2-GPU KV placement; use ATTENTION_PLACEMENT=auto/context",
            })?;
        // The record-level check also serves golden runs, which allow non-BMS layer splits.
        if gpus == 2 && attention == AttentionPlacement::Layers && options.hy4_flash_kv.has_int() {
            return Err(CacheGeometryError::Unsupported {
                family: "hy4_flash",
                what: "2-GPU integer KV does not support ATTENTION_PLACEMENT=layers; use auto/context",
            });
        }
        let modes = placement_hy4::layer_modes(&self.cfg, gpus, attention);
        let kv_format = options.hy4_flash_kv.dsa;
        let swa_format = options.hy4_flash_kv.swa;
        let context_split = modes.iter().any(|m| *m == LayerMode::ContextSplit);
        let logical_unit_rows = if context_split { 2 * PAGE_ROWS as u64 } else { PAGE_ROWS as u64 };
        let placement = if gpus == 1 {
            KvPlacement::SingleDevice
        } else {
            match attention {
                AttentionPlacement::Context => KvPlacement::PartitionedContext,
                AttentionPlacement::Heads => KvPlacement::Replicated,
                AttentionPlacement::Layers => KvPlacement::PartitionedLayers,
            }
        };
        let mut ranks = Vec::with_capacity(gpus);
        for gpu in 0..gpus {
            let owned = |sparse: bool| -> usize {
                modes
                    .iter()
                    .enumerate()
                    .filter(|&(layer, mode)| {
                        self.cfg.sparse_layer[layer] == sparse
                            && match *mode {
                                LayerMode::Whole { gpu: owner, .. } => usize::from(owner) == gpu,
                                LayerMode::HeadSplit | LayerMode::ContextSplit => true,
                            }
                    })
                    .count()
            };
            let owned_dsa = owned(true);
            let owned_swa = owned(false);
            let layout = CacheLayout::for_unit(
                &self.cfg,
                kv_format,
                swa_format,
                1,
                owned_dsa,
                owned_swa,
                usize::try_from(options.prefill_rows).unwrap_or(0),
            )
            .map_err(|_| CacheGeometryError::Overflow("hy4_flash cache layout"))?;
            let per_dsa = (layout.dsa_kv_page_bytes + layout.dsa_index_page_bytes) as u64;
            ranks.push(RankCacheGeometry {
                persistent_unit_bytes: (owned_dsa as u64)
                    .checked_mul(per_dsa)
                    .ok_or(CacheGeometryError::Overflow("hy4_flash persistent unit"))?,
                active_state_per_sequence_bytes: (layout.active_swa_ring_bytes
                    + layout.active_indexer_pending_bytes) as u64,
                retained_mark_bytes: layout.mark_bytes_per_slot as u64,
                ..Default::default()
            });
        }
        Ok(Some(FamilyCacheGeometry {
            logical_unit_rows,
            placement,
            ranks,
        }))
    }
    fn activation(&self, layer: usize, shared: bool) -> Option<cuteafd_core::FfnActivation> {
        (layer < self.cfg.layers).then(|| self.cfg.activation(layer, shared))
    }
    fn accepts(&self, role: &TensorRole, stem: &str, operand: &mut QuantOperand) -> Result<(), String> {
        // Selected EXL3 compact core projections (K8/K6 MUL1 or MCG) on target and DFly2.
        if let Some(projection) = self.core.get(stem) {
            return cuteafd_loader_plan::plan::families::require(
                matches!(operand.encoding, Encoding::Exl3 { bits } if bits == projection.bits)
                    && operand.logical == [projection.stored_outputs, projection.shape[1]],
                || format!(
                    "{stem}: expected selected header-native EXL3 K{} [{}, {}], found {}",
                    projection.bits, projection.stored_outputs, projection.shape[1], cuteafd_loader_plan::plan::families::describe(operand)
                ),
            );
        }

        // Optional Vision and DFly2 components (validated structurally by dtype/presence; follow-up).
        if matches!(role.component, Component::Vision | Component::Speculator) {
            return cuteafd_loader_plan::plan::families::require(
                operand.is_plain(&[Encoding::Bf16, Encoding::F32]) && operand.input_scale.is_none(),
                || format!("{stem}: expected plain BF16/F32 optional {:?} tensor, found {}", role.component, cuteafd_loader_plan::plan::families::describe(operand)),
            );
        }

        // Routed experts: EXL3 K4 MUL1 (or BF16), per-expert [1536, 1536].
        if role.component == Component::RoutedExpert {
            let layer = role.layer.ok_or_else(|| format!("{stem}: routed expert without layer"))?;
            let leaf = cuteafd_loader_plan::plan::families::leaf(stem);
            let expected = match leaf {
                "gate_proj" | "up_proj" => [self.cfg.moe_intermediate, self.cfg.routed_expert_hidden],
                "down_proj" => [self.cfg.routed_expert_hidden, self.cfg.moe_intermediate],
                other => return Err(format!("{stem}: unknown Hy4-flash routed projection {other}")),
            };
            let storage = self.expert_storage.get(&layer).copied()
                .ok_or_else(|| format!("{stem}: layer {layer} is not a routed layer"))?;
            return match storage {
                ExpertStorage::Exl3 { bits, mul1 } => cuteafd_loader_plan::plan::families::require(
                    matches!(operand.encoding, Encoding::Exl3 { bits: b } if b == bits)
                        && operand.logical == expected
                        && operand.companions.iter().any(|c| c == if mul1 { "mul1" } else { "mcg" }),
                    || format!(
                        "{stem}: expected EXL3 K{bits} {} {expected:?}, found {}",
                        if mul1 { "MUL1" } else { "MCG" },
                        cuteafd_loader_plan::plan::families::describe(operand)
                    ),
                ),
                ExpertStorage::Bf16 => cuteafd_loader_plan::plan::families::require(
                    operand.is_plain(&[Encoding::Bf16]) && operand.logical == expected,
                    || format!("{stem}: expected BF16 {expected:?}, found {}", cuteafd_loader_plan::plan::families::describe(operand)),
                ),
            };
        }

        let contract = self.contracts.get(stem)
            .ok_or_else(|| format!("{stem}: outside the Hy4-flash tensor contract ({})", cuteafd_loader_plan::plan::families::describe(operand)))?;
        cuteafd_loader_plan::plan::families::require(
            contract.role.component == role.component && contract.role.layer == role.layer,
            || format!("{stem}: classified {:?}, contract says {:?}", role.component, contract.role.component),
        )?;
        let companions: Vec<&str> = operand.companions.iter().map(String::as_str).collect();
        let encoding = match contract.storage {
            Storage::Bf16 | Storage::MappedEngram => Encoding::Bf16,
            Storage::F32 => Encoding::F32,
            Storage::I32 => Encoding::Int { bits: 32 },
        };
        cuteafd_loader_plan::plan::families::require(
            operand.logical == contract.shape
                && operand.is_plain(&[encoding])
                && operand.input_scale.is_none()
                && companions == contract.companions,
            || format!(
                "{stem}: expected {:?} {:?}{}, found {}",
                contract.storage,
                contract.shape,
                if contract.companions.is_empty() { String::new() } else { format!(" with {:?}", contract.companions) },
                cuteafd_loader_plan::plan::families::describe(operand)
            ),
        )
    }
    fn experts(&self, operand: &QuantOperand) -> Option<ExpertContract> {
        match operand.encoding {
            Encoding::Exl3 { bits: 4 } => {
                let is_mul1 = operand.companions.iter().any(|c| c == "mul1");
                Some(ExpertContract {
                    package: if is_mul1 { "hy4f:exl3-k45-mul1".into() } else { "hy4f:exl3-k45".into() },
                    block: 128,
                    // 1536 / 128 = 12 blocks -> matches spark-package-ranges.json hy4f:exl3 worlds 1..=6.
                    spark_worlds: vec![1, 2, 3, 4, 5, 6],
                    local: if is_mul1 {
                        Ok("Hy4-flash RTX EXL3 K4 MUL1 onboarding (whole 1x or TP2 768+768)".into())
                    } else {
                        Err("Hy4-flash routed experts ship MUL1 only; MCG has no hy4f package".into())
                    },
                })
            }
            _ => None,
        }
    }
    fn placement(
        &self,
        input: &cuteafd_loader_plan::plan::PlanInput,
        report: &mut cuteafd_loader_plan::plan::PlanReport,
        options: &mut cuteafd_loader_plan::plan::layout::LayoutOptions,
        requested: cuteafd_loader_plan::plan::ExpertPlacement,
    ) -> Option<anyhow::Result<cuteafd_core::memory_layout::MemoryLayout>> {
        Some(Ok(placement::layout(self, input, report, options, requested)))
    }
}
