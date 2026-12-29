//! NemoChonk family descriptor (`"nemochonk"`): structural `params.json` detection,
//! consolidated sublayer-to-block tensor contract, Ask #301 Core View enforcement,
//! and shared contract planner (`solve_prepared`) integration.
use std::collections::BTreeMap;

use anyhow::{bail, ensure, Context, Result};
use cuteafd_loader_io::formats::exl3_storage::{
    tier_tag, Exl3Codebook, FITQ_DENSE_WIDTHS,
};
use cuteafd_loader_placement::{
    families::deepseek_v41::v41_exl3::read_deepseek_v4_exl3_manifest_view_sparse,
    plan::{
        checkpoint::{
            header_policy::{is_nemochonk_config, is_nemochonk_exl3_config},
            Checkpoint, CheckpointView, CoreView,
        },
        experts_core::{spark_package_recipe, spark_recipe},
        fitq_prefill,
        format::{Encoding, QuantOperand, RowTiling, ScaleEncoding},
    },
    serving_capacity::{
        prefill_waves::PrefillLimits, CacheGeometryError, CacheOptions, FamilyCacheGeometry,
        KvPlacement,
    },
};
use cuteafd_loader_plan::plan::{
    attention_precision, decode_lanes, decode_rows, family::*, layout::LayoutOptions,
    spark_executions, spec::*, MediaMode, PlanInput, PlanReport,
};

use crate::families::nemochonk::{
    cache,
    config::{is_nemochonk_fitq2_config, BlockFfn, BlockMixer, CoreNumericsMode, NemoChonkConfig},
    core, fitq2, reply_ref, weights,
};

pub mod measured;
mod placement;
#[cfg(any(test, feature = "test-support"))]
pub mod tests;

pub use crate::placement::families::nemochonk::{
    check_serving_capabilities, ServingRefusal, ServingRequest,
};
pub use placement::{header_inventory, header_inventory_for};

pub struct NemoChonk;
pub static NEMOCHONK: NemoChonk = NemoChonk;

/// Ordered decoder pairs of NemoChonk's MCG and MUL1 packages.
pub const NEMOCHONK_EXL3_PREFERRED_TIERS: &[usize] = &[
    2, 3,
    4, 5,
    5, 6,
    3, 4,
];

/// Registered Spark MXFP4 package key for `cfg` (`nemochonk_nano:mxfp4` / `nemochonk_flash:mxfp4`
/// matching `ExpertGeometry::NEMOCHONK_{NANO,FLASH}` strictly). Unknown shapes return `None`
/// and fail closed rather than falling back to a generic package with another block size.
pub fn spark_package_key(cfg: &NemoChonkConfig) -> Option<&'static str> {
    let geom = crate::placement::families::nemochonk::geometry(cfg);
    if geom.same_shape(&cuteafd_core::ExpertGeometry::NEMOCHONK_NANO) {
        Some("nemochonk_nano:mxfp4")
    } else if geom.same_shape(&cuteafd_core::ExpertGeometry::NEMOCHONK_FLASH) {
        Some("nemochonk_flash:mxfp4")
    } else {
        None
    }
}

fn decode_manifest(
    layout: Option<&cuteafd_loader_plan::plan::layout::LayoutOptions>,
) -> Option<&std::path::Path> {
    layout.and_then(|l| l.workspace_manifest.as_deref()).or_else(|| {
        let path = std::path::Path::new("/opt/cuteafd/share/PROGRAMS.json");
        path.is_file().then_some(path)
    })
}

/// Registered Spark EXL3/FITQ package key for `cfg` (`nemochonk_{nano|flash}:exl3-k<tiers>[-mul1|-fitq]`).
pub fn spark_exl3_package_key(
    cfg: &NemoChonkConfig,
    codebook: Exl3Codebook,
    tiers: &[usize],
) -> Option<String> {
    let geom = crate::placement::families::nemochonk::geometry(cfg);
    let family = if geom.same_shape(&cuteafd_core::ExpertGeometry::NEMOCHONK_NANO) {
        "nemochonk_nano"
    } else if geom.same_shape(&cuteafd_core::ExpertGeometry::NEMOCHONK_FLASH) {
        "nemochonk_flash"
    } else {
        return None;
    };
    Some(format!(
        "{family}:exl3-k{}{}",
        tier_tag(tiers),
        codebook.package_suffix()
    ))
}

/// EXL3 package family prefix (`nemochonk_nano` / `nemochonk_flash`) for installed package lookups.
pub fn exl3_package_family(cfg: &NemoChonkConfig) -> Option<&'static str> {
    let geom = crate::placement::families::nemochonk::geometry(cfg);
    if geom.same_shape(&cuteafd_core::ExpertGeometry::NEMOCHONK_NANO) {
        Some("nemochonk_nano")
    } else if geom.same_shape(&cuteafd_core::ExpertGeometry::NEMOCHONK_FLASH) {
        Some("nemochonk_flash")
    } else {
        None
    }
}

pub fn prefill_limits() -> PrefillLimits {
    PrefillLimits {
        max_waves: crate::placement::families::nemochonk::MAX_WAVES,
        ..PrefillLimits::default()
    }
}

/// Expected storage contract of one logical tensor stem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Storage {
    /// Core 2D linear projection: BF16 plain, or BF16 paired with F32 block-32 `qscale_weight`
    /// (Ask #301: ignored under `original`, converted to MXFP8 E4M3 + UE8M0 under `fp8-compact`).
    CoreLinear,
    /// Non-quantized BF16 tensor (embeddings, output head, norms, conv1d, decay, wide-residual scalars,
    /// GDP projections, latent projections, router gate, indexer projections).
    PlainBf16,
    /// Non-quantized FP32 vector (`router_biases`).
    PlainF32,
    /// Routed OCP MXFP4 (E2M1 packed U8 + UE8M0 block-32 U8 scales) expert matrix (`w1`, `w2`).
    RoutedMxfp4,
    /// Bundled Pixtral 30L BF16 vision tensor.
    VisionBf16,
}

struct ContractEntry {
    shape: Vec<usize>,
    storage: Storage,
    companions: &'static [&'static str],
}

pub(super) struct Model {
    cfg: NemoChonkConfig,
    spec: ModelSpec,
    contract: BTreeMap<String, ContractEntry>,
    mtp: bool,
    /// How this package stores the MTP envelope `mtp_linear` (legacy BF16 or quantized core).
    mtp_linear: Option<core::MtpLinear>,
    core_mode: CoreNumericsMode,
    fitq_core_markers: BTreeMap<String, usize>,
    routed_is_exl3: bool,
    mtp_routed_is_exl3: bool,
    exl3_codebook: Option<Exl3Codebook>,
    exl3_tiers: Vec<usize>,
}

fn is_mxfp4_block32(operand: &QuantOperand) -> bool {
    operand.encoding == Encoding::E2m1
        && operand.global_scale.is_none()
        && operand.scale.as_ref().is_some_and(|s| {
            s.encoding == ScaleEncoding::Ue8m0
                && s.cols == 32
                && matches!(s.rows, RowTiling::Uniform { rows: 1 })
        })
}

fn is_bf16_with_qscale_block32(operand: &QuantOperand) -> bool {
    operand.encoding == Encoding::Bf16
        && operand.global_scale.is_none()
        && operand.scale.as_ref().is_some_and(|s| {
            s.tensor == "qscale_weight"
                && s.encoding == ScaleEncoding::F32
                && s.cols == 32
                && matches!(s.rows, RowTiling::Uniform { rows: 1 })
        })
}

fn build_contract(cfg: &NemoChonkConfig, mtp: bool, vision: bool) -> BTreeMap<String, ContractEntry> {
    let mut c = BTreeMap::new();
    let d = cfg.dim;
    let v = cfg.vocab_size;
    let wr = cfg.wide_residual.num_residuals;
    let q_dim = cfg.n_heads * cfg.head_dim;
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;

    let entry = |shape: Vec<usize>, storage: Storage| ContractEntry {
        shape,
        storage,
        companions: &[],
    };
    let entry_with_bias = |shape: Vec<usize>, storage: Storage| ContractEntry {
        shape,
        storage,
        companions: &["bias"],
    };

    c.insert("tok_embeddings".into(), entry(vec![v, d], Storage::PlainBf16));
    c.insert("output".into(), entry(vec![v, d], Storage::PlainBf16));
    c.insert("norm".into(), entry(vec![d], Storage::PlainBf16));
    c.insert(
        "wide_residual_readout.read_logit".into(),
        entry(vec![wr], Storage::PlainBf16),
    );

    let add_conn = |c: &mut BTreeMap<String, ContractEntry>, prefix: &str| {
        c.insert(format!("{prefix}.reader.read_logit"), entry(vec![wr], Storage::PlainBf16));
        c.insert(format!("{prefix}.writer.write_logit"), entry(vec![wr], Storage::PlainBf16));
        c.insert(
            format!("{prefix}.writer.discount.retention_logit"),
            entry(vec![wr], Storage::PlainBf16),
        );
    };

    for block in &cfg.blocks {
        let m = block.mixer_sublayer;
        c.insert(format!("layers.{m}.attention_norm"), entry(vec![d], Storage::PlainBf16));
        add_conn(&mut c, &format!("layers.{m}.attention_connection"));
        match block.mixer {
            BlockMixer::Gdp => {
                let g = &cfg.gdp;
                c.insert(format!("layers.{m}.attention.decay.A_log"), entry(vec![g.n_qk_heads], Storage::PlainBf16));
                c.insert(format!("layers.{m}.attention.decay.dt_bias"), entry(vec![g.n_qk_heads], Storage::PlainBf16));
                c.insert(format!("layers.{m}.attention.q_conv1d"), entry(vec![g.q_dim(), g.conv_kernel_size], Storage::PlainBf16));
                c.insert(format!("layers.{m}.attention.k_conv1d"), entry(vec![g.k_dim(), g.conv_kernel_size], Storage::PlainBf16));
                c.insert(format!("layers.{m}.attention.v_conv1d"), entry(vec![g.v_dim(), g.conv_kernel_size], Storage::PlainBf16));
                c.insert(format!("layers.{m}.attention.o_norm"), entry(vec![g.out_dim()], Storage::PlainBf16));
                c.insert(
                    format!("layers.{m}.attention.w_beta"),
                    entry(vec![g.num_householder * g.n_qk_heads, d], Storage::PlainBf16),
                );
                c.insert(format!("layers.{m}.attention.w_decay"), entry(vec![g.n_qk_heads, d], Storage::PlainBf16));
                c.insert(format!("layers.{m}.attention.wq"), entry(vec![g.q_dim(), d], Storage::PlainBf16));
                c.insert(format!("layers.{m}.attention.wk"), entry(vec![g.k_dim(), d], Storage::PlainBf16));
                c.insert(format!("layers.{m}.attention.wv"), entry(vec![g.v_dim(), d], Storage::PlainBf16));
                c.insert(format!("layers.{m}.attention.wo"), entry(vec![d, g.out_dim()], Storage::PlainBf16));
                c.insert(format!("layers.{m}.attention.wo_gate"), entry(vec![g.out_dim(), d], Storage::PlainBf16));
            }
            BlockMixer::Dsa { has_indexer, .. } => {
                c.insert(format!("layers.{m}.attention.wq"), entry(vec![q_dim, d], Storage::CoreLinear));
                c.insert(format!("layers.{m}.attention.wk"), entry(vec![kv_dim, d], Storage::CoreLinear));
                c.insert(format!("layers.{m}.attention.wv"), entry(vec![kv_dim, d], Storage::CoreLinear));
                c.insert(format!("layers.{m}.attention.wo"), entry(vec![d, q_dim], Storage::CoreLinear));
                if has_indexer {
                    let idx = &cfg.dsa;
                    c.insert(
                        format!("layers.{m}.attention.indexer.k_norm"),
                        entry_with_bias(vec![idx.head_dim], Storage::PlainBf16),
                    );
                    c.insert(
                        format!("layers.{m}.attention.indexer.q_input_norm"),
                        entry_with_bias(vec![d], Storage::PlainBf16),
                    );
                    c.insert(format!("layers.{m}.attention.indexer.weights_proj"), entry(vec![idx.n_heads, d], Storage::PlainBf16));
                    c.insert(format!("layers.{m}.attention.indexer.wk"), entry(vec![idx.head_dim, d], Storage::PlainBf16));
                    c.insert(
                        format!("layers.{m}.attention.indexer.wq_b"),
                        entry(vec![idx.n_heads * idx.head_dim, d], Storage::CoreLinear),
                    );
                }
            }
        }
        match block.ffn {
            BlockFfn::None => {}
            BlockFfn::Dense { sublayer } => {
                c.insert(format!("layers.{sublayer}.ffn_norm"), entry(vec![d], Storage::PlainBf16));
                add_conn(&mut c, &format!("layers.{sublayer}.ffn_connection"));
                c.insert(
                    format!("layers.{sublayer}.ffn.ffn.w1"),
                    entry(vec![cfg.hidden_dim, d], Storage::CoreLinear),
                );
                c.insert(
                    format!("layers.{sublayer}.ffn.ffn.w2"),
                    entry(vec![d, cfg.hidden_dim], Storage::CoreLinear),
                );
            }
            BlockFfn::Moe { sublayer } => {
                let moe = &cfg.moe;
                c.insert(format!("layers.{sublayer}.ffn_norm"), entry(vec![d], Storage::PlainBf16));
                add_conn(&mut c, &format!("layers.{sublayer}.ffn_connection"));
                c.insert(format!("layers.{sublayer}.gate"), entry(vec![moe.num_experts, d], Storage::PlainBf16));
                if moe.use_load_balancing_bias {
                    c.insert(format!("layers.{sublayer}.router_biases"), entry(vec![moe.num_experts], Storage::PlainF32));
                }
                c.insert(
                    format!("layers.{sublayer}.routed_expert_down_proj"),
                    entry(vec![moe.expert_latent_dim, d], Storage::PlainBf16),
                );
                if moe.expert_latent_rms_norm {
                    c.insert(
                        format!("layers.{sublayer}.routed_expert_norm"),
                        entry(vec![moe.expert_latent_dim], Storage::PlainBf16),
                    );
                }
                c.insert(
                    format!("layers.{sublayer}.routed_expert_up_proj"),
                    entry(vec![d, moe.expert_latent_dim], Storage::PlainBf16),
                );
                if moe.shortcut_moe_pos1 {
                    c.insert(
                        format!("layers.{sublayer}.shortcut_moe_pre_norm"),
                        entry(vec![d], Storage::PlainBf16),
                    );
                    c.insert(
                        format!("layers.{sublayer}.shortcut_moe_reader.read_logit"),
                        entry(vec![wr], Storage::PlainBf16),
                    );
                }
                let shared_w = moe.expert_hidden_dim * moe.num_shared_experts;
                c.insert(
                    format!("layers.{sublayer}.shared_experts.w1"),
                    entry(vec![shared_w, d], Storage::CoreLinear),
                );
                c.insert(
                    format!("layers.{sublayer}.shared_experts.w2"),
                    entry(vec![d, shared_w], Storage::CoreLinear),
                );
                for e in 0..moe.num_experts {
                    c.insert(
                        format!("layers.{sublayer}.experts.{e}.w1"),
                        entry(vec![moe.expert_hidden_dim, moe.expert_latent_dim], Storage::RoutedMxfp4),
                    );
                    c.insert(
                        format!("layers.{sublayer}.experts.{e}.w2"),
                        entry(vec![moe.expert_latent_dim, moe.expert_hidden_dim], Storage::RoutedMxfp4),
                    );
                }
            }
        }
    }

    if mtp {
        if let Some(mtp_cfg) = &cfg.mtp {
            let idx = &mtp_cfg.dsa;
            c.insert("mtp_linear".into(), entry(vec![d, 2 * d], Storage::CoreLinear));
            c.insert("mtp_norm".into(), entry(vec![d], Storage::PlainBf16));
            c.insert("mtp_norm_e".into(), entry(vec![d], Storage::PlainBf16));
            c.insert("mtp_norm_h".into(), entry(vec![d], Storage::PlainBf16));
            c.insert("mtp_layers.0.attention_norm".into(), entry(vec![d], Storage::PlainBf16));
            c.insert("mtp_layers.0.attention.wq".into(), entry(vec![q_dim, d], Storage::CoreLinear));
            c.insert("mtp_layers.0.attention.wk".into(), entry(vec![kv_dim, d], Storage::CoreLinear));
            c.insert("mtp_layers.0.attention.wv".into(), entry(vec![kv_dim, d], Storage::CoreLinear));
            c.insert("mtp_layers.0.attention.wo".into(), entry(vec![d, q_dim], Storage::CoreLinear));
            c.insert(
                "mtp_layers.0.attention.indexer.k_norm".into(),
                entry_with_bias(vec![idx.head_dim], Storage::PlainBf16),
            );
            c.insert(
                "mtp_layers.0.attention.indexer.q_input_norm".into(),
                entry_with_bias(vec![d], Storage::PlainBf16),
            );
            c.insert("mtp_layers.0.attention.indexer.weights_proj".into(), entry(vec![idx.n_heads, d], Storage::PlainBf16));
            c.insert("mtp_layers.0.attention.indexer.wk".into(), entry(vec![idx.head_dim, d], Storage::PlainBf16));
            c.insert(
                "mtp_layers.0.attention.indexer.wq_b".into(),
                entry(vec![idx.n_heads * idx.head_dim, d], Storage::CoreLinear),
            );
            c.insert("mtp_layers.0.ffn_norm".into(), entry(vec![d], Storage::PlainBf16));
            if mtp_cfg.is_moe {
                let moe = &cfg.moe;
                c.insert("mtp_layers.0.gate".into(), entry(vec![moe.num_experts, d], Storage::PlainBf16));
                if moe.use_load_balancing_bias {
                    c.insert("mtp_layers.0.router_biases".into(), entry(vec![moe.num_experts], Storage::PlainF32));
                }
                c.insert(
                    "mtp_layers.0.routed_expert_down_proj".into(),
                    entry(vec![moe.expert_latent_dim, d], Storage::PlainBf16),
                );
                if moe.expert_latent_rms_norm {
                    c.insert(
                        "mtp_layers.0.routed_expert_norm".into(),
                        entry(vec![moe.expert_latent_dim], Storage::PlainBf16),
                    );
                }
                c.insert(
                    "mtp_layers.0.routed_expert_up_proj".into(),
                    entry(vec![d, moe.expert_latent_dim], Storage::PlainBf16),
                );
                if mtp_cfg.shortcut_moe {
                    c.insert("mtp_layers.0.shortcut_moe_pre_norm".into(), entry(vec![d], Storage::PlainBf16));
                }
                let shared_w = moe.expert_hidden_dim * moe.num_shared_experts;
                c.insert("mtp_layers.0.shared_experts.w1".into(), entry(vec![shared_w, d], Storage::CoreLinear));
                c.insert("mtp_layers.0.shared_experts.w2".into(), entry(vec![d, shared_w], Storage::CoreLinear));
                for e in 0..moe.num_experts {
                    c.insert(
                        format!("mtp_layers.0.experts.{e}.w1"),
                        entry(vec![moe.expert_hidden_dim, moe.expert_latent_dim], Storage::RoutedMxfp4),
                    );
                    c.insert(
                        format!("mtp_layers.0.experts.{e}.w2"),
                        entry(vec![moe.expert_latent_dim, moe.expert_hidden_dim], Storage::RoutedMxfp4),
                    );
                }
            }
        }
    }

    if vision {
        if let Some(vis) = &cfg.vision {
            let vh = vis.hidden_size;
            let vi = vis.intermediate_size;
            let merged = vh * vis.spatial_merge_size * vis.spatial_merge_size;
            c.insert(
                "vision_encoder.patch_conv".into(),
                entry(vec![vh, vis.num_channels, vis.patch_size, vis.patch_size], Storage::VisionBf16),
            );
            c.insert("vision_encoder.ln_pre".into(), entry(vec![vh], Storage::VisionBf16));
            for i in 0..vis.num_hidden_layers {
                let p = format!("vision_encoder.transformer.layers.{i}");
                for proj in ["wq", "wk", "wv", "wo"] {
                    c.insert(format!("{p}.attention.{proj}"), entry(vec![vh, vh], Storage::VisionBf16));
                }
                c.insert(format!("{p}.attention_norm"), entry(vec![vh], Storage::VisionBf16));
                c.insert(format!("{p}.ffn_norm"), entry(vec![vh], Storage::VisionBf16));
                c.insert(format!("{p}.feed_forward.w1"), entry(vec![vi, vh], Storage::VisionBf16));
                c.insert(format!("{p}.feed_forward.w2"), entry(vec![vh, vi], Storage::VisionBf16));
                c.insert(format!("{p}.feed_forward.w3"), entry(vec![vi, vh], Storage::VisionBf16));
            }
            if vis.add_pre_mm_projector_layer_norm {
                c.insert("pre_mm_projector_norm".into(), entry(vec![vh], Storage::VisionBf16));
            }
            c.insert("patch_merger.merging_layer".into(), entry(vec![vh, merged], Storage::VisionBf16));
            c.insert("vision_language_adapter.w_in".into(), entry(vec![d, vh], Storage::VisionBf16));
            c.insert("vision_language_adapter.w_out".into(), entry(vec![d, d], Storage::VisionBf16));
        }
    }
    c
}

fn build_spec(
    cfg: &NemoChonkConfig,
    mtp: bool,
    vision: bool,
    core_mode: CoreNumericsMode,
    routed_is_exl3: bool,
    exl3_codebook: Option<Exl3Codebook>,
    exl3_tiers: &[usize],
) -> ModelSpec {
    let layers = cfg
        .blocks
        .iter()
        .map(|block| LayerSpec {
            attention: match block.mixer {
                BlockMixer::Gdp => AttentionKind::Gdp {
                    qk_heads: cfg.gdp.n_qk_heads,
                    v_heads: cfg.gdp.n_v_heads,
                    qk_dim: cfg.gdp.qk_head_dim,
                    v_dim: cfg.gdp.v_head_dim,
                    householder: cfg.gdp.num_householder,
                    conv_kernel: cfg.gdp.conv_kernel_size,
                },
                BlockMixer::Dsa { has_indexer, .. } => AttentionKind::SparseMqa {
                    heads: cfg.n_heads,
                    kv_heads: cfg.n_kv_heads,
                    head_dim: cfg.head_dim,
                    topk: cfg.dsa.topk,
                    indexer: has_indexer,
                },
            },
            ffn: match block.ffn {
                BlockFfn::None => FfnKind::None,
                BlockFfn::Dense { .. } => FfnKind::Dense {
                    intermediate: cfg.hidden_dim,
                },
                BlockFfn::Moe { .. } => FfnKind::Moe,
            },
            rope: None,
        })
        .collect();

    let mut notes = vec![
        format!(
            "structural params.json: {} blocks ({} GDP + {} DSA; {} MoE + {} dense + {} bare) over {} consolidated sublayers",
            cfg.blocks.len(),
            cfg.gdp_blocks().len(),
            cfg.dsa_blocks().len(),
            cfg.moe_blocks().len(),
            cfg.dense_ffn_blocks().len(),
            cfg.bare_blocks().len(),
            cfg.n_layers,
        ),
        format!(
            "core numerics: {}; routed experts: {} (latent {}, expert_hidden {}, router_bias_space={})",
            core_mode.label(),
            if routed_is_exl3 {
                let book = exl3_codebook.map_or("exl3", Exl3Codebook::marker);
                if exl3_tiers.is_empty() {
                    format!("EXL3/{book} ungated LatentMoE")
                } else {
                    format!("EXL3/{book} K{} ungated LatentMoE", tier_tag(exl3_tiers))
                }
            } else {
                "W4A8 MXFP4xMXFP8 LatentMoE".into()
            },
            cfg.moe.expert_latent_dim,
            cfg.moe.expert_hidden_dim,
            cfg.moe.router_bias_space.label(),
        ),
        format!(
            "wide residual: {} streams; GDP R={} decay_lower_bound={:?}; squared_relu tanh clamp {}",
            cfg.wide_residual.num_residuals,
            cfg.gdp.num_householder,
            cfg.gdp.decay_lower_bound,
            cfg.squared_relu_tanh_clamp_scale,
        ),
    ];
    if let Some(vis) = &cfg.vision {
        if vision {
            notes.push(format!(
                "Pixtral {}L vision tower ({}x{} image, {}x{} patch, {}x{} merge -> {} max tokens)",
                vis.num_hidden_layers,
                vis.max_image_size,
                vis.max_image_size,
                vis.patch_size,
                vis.patch_size,
                vis.spatial_merge_size,
                vis.spatial_merge_size,
                vis.max_merged_tokens(),
            ));
        }
    }

    ModelSpec {
        family: "nemochonk",
        architecture: "NemoChonk".into(),
        hidden: cfg.dim,
        vocab: cfg.vocab_size,
        layers,
        moe: Some(MoeSpec {
            experts: cfg.moe.num_experts,
            top_k: cfg.moe.num_experts_per_tok,
            intermediate: cfg.moe.expert_hidden_dim,
            shared_experts: cfg.moe.num_shared_experts,
            shared_intermediate: cfg.moe.expert_hidden_dim * cfg.moe.num_shared_experts,
            scoring: cfg.moe.renorm_strategy.to_ascii_lowercase(),
            routed_scaling: Some(cfg.moe.routed_scale),
            groups: (cfg.moe.num_expert_groups > 1)
                .then_some((cfg.moe.num_expert_groups, cfg.moe.num_expert_groups_per_tok)),
        }),
        speculator: mtp.then(|| SpeculatorSpec::NativeMtp {
            layers: cfg.mtp.as_ref().map_or(1, |m| m.n_layers),
        }),
        tables: Vec::new(),
        vision,
        notes,
    }
}

impl Model {
    fn open(checkpoint: &Checkpoint) -> Result<Self> {
        let cfg = NemoChonkConfig::from_params(&checkpoint.config)?;
        if fitq2::is_fitq2_checkpoint(checkpoint) {
            let view = checkpoint.view.as_ref().context(
                "NemoChonk native FITQ 2.0 checkpoints must be opened through CheckpointView::select",
            )?;
            let catalog = fitq2::Fitq2Catalog::open(&cfg, view, 1)?;
            let mtp_linear = if catalog.has_mtp {
                Some(core::MtpLinear::in_fitq2(view.fitq2().context("missing FITQ 2.0 manifest")?)?)
            } else {
                None
            };
            let contract = build_contract(&cfg, catalog.has_mtp, catalog.has_vision);
            let exl3_tiers = catalog.routed_manifest.decoder_tiers().to_vec();
            let spec = build_spec(
                &cfg,
                catalog.has_mtp,
                catalog.has_vision,
                catalog.core_mode,
                true,
                Some(Exl3Codebook::FitqF32),
                &exl3_tiers,
            );
            return Ok(Self {
                cfg,
                spec,
                contract,
                mtp: catalog.has_mtp,
                mtp_linear,
                core_mode: catalog.core_mode,
                fitq_core_markers: catalog.core_projections.into_iter().map(|(stem, p)| (stem, p.bits)).collect(),
                routed_is_exl3: true,
                mtp_routed_is_exl3: catalog.mtp_routed_is_fitq2,
                exl3_codebook: Some(Exl3Codebook::FitqF32),
                exl3_tiers,
            });
        }
        let is_mc = checkpoint.view.as_ref().is_some_and(|v| v.is_mc());
        if let Some(rr) = checkpoint.view.as_ref().and_then(|v| v.reply_ref()) {
            let _ = reply_ref::validate_reply_ref(&cfg, rr)?;
        }
        let core_mode = CoreNumericsMode::from_checkpoint(&cfg, is_mc, checkpoint.core_view())?;
        let mtp = core::checkpoint_has_mtp(&cfg, checkpoint);
        core::refuse_drafter_without_envelope(&cfg, mtp, checkpoint.tensor_names())?;
        let mtp_linear = if !mtp {
            None
        } else if core_mode.is_trellis() {
            Some(core::MtpLinear::in_trellis_view(checkpoint)?)
        } else if checkpoint.core_view() == CoreView::Fp8Compact {
            Some(core::MtpLinear::in_fp8_view(checkpoint)?)
        } else {
            Some(core::MtpLinear::Bf16)
        };
        let vision = cfg.vision.is_some()
            && checkpoint.contains_tensor("vision_encoder.patch_conv.weight");
        let first_moe_sublayer = cfg.moe_blocks().first().map(|&b| cfg.blocks[b].mixer_sublayer);
        let routed_is_exl3 = is_nemochonk_exl3_config(&checkpoint.config)
            || first_moe_sublayer.is_some_and(|sub| {
                checkpoint.contains_tensor(&format!("layers.{sub}.experts.0.w1.trellis"))
            });
        let mtp_routed_is_exl3 =
            mtp && checkpoint.contains_tensor("mtp_layers.0.experts.0.w1.trellis");
        let contract = build_contract(&cfg, mtp, vision);
        // Structural contract verification: every stem (and required companion such as
        // indexer `k_norm.bias` / `q_input_norm.bias`) implied by params.json must exist.
        if !checkpoint.weight_map.is_empty() || !checkpoint.tensors.is_empty() {
            for (stem, entry) in &contract {
                let is_exl3_stem = (core_mode.is_trellis()
                    && core::on_keep_list(&cfg, stem, mtp_linear))
                    || (entry.storage == Storage::RoutedMxfp4
                        && ((stem.starts_with("layers.") && routed_is_exl3)
                            || (stem.starts_with("mtp_layers.") && mtp_routed_is_exl3)));
                if is_exl3_stem {
                    let trellis_name = format!("{stem}.trellis");
                    ensure!(
                        checkpoint.contains_tensor(&trellis_name),
                        "NemoChonk EXL3 checkpoint lacks {trellis_name}"
                    );
                    if let Some(header) = checkpoint.header(&trellis_name) {
                        ensure!(
                            header.dtype == cuteafd_core::DType::I16,
                            "{trellis_name}: expected I16 trellis, found {:?}",
                            header.dtype
                        );
                    }
                    continue;
                }
                let weight_name = format!("{stem}.weight");
                let primary_name = if checkpoint.contains_tensor(&weight_name) {
                    weight_name.as_str()
                } else {
                    ensure!(
                        checkpoint.contains_tensor(stem),
                        "NemoChonk checkpoint lacks {stem}"
                    );
                    stem.as_str()
                };
                if let Some(header) = checkpoint.header(primary_name) {
                    let expected_dtype = match entry.storage {
                        Storage::PlainBf16 | Storage::VisionBf16 | Storage::CoreLinear => {
                            cuteafd_core::DType::Bf16
                        }
                        Storage::PlainF32 => cuteafd_core::DType::F32,
                        Storage::RoutedMxfp4 => cuteafd_core::DType::U8,
                    };
                    ensure!(
                        header.dtype == expected_dtype,
                        "{primary_name}: expected {expected_dtype:?}, found {:?}",
                        header.dtype
                    );
                    if entry.storage != Storage::RoutedMxfp4 {
                        ensure!(
                            header.shape == entry.shape,
                            "{primary_name}: expected shape {:?}, found {:?}",
                            entry.shape,
                            header.shape
                        );
                    }
                }
                for companion in entry.companions {
                    let name = format!("{stem}.{companion}");
                    ensure!(checkpoint.contains_tensor(&name), "NemoChonk checkpoint lacks {name}");
                    if let Some(header) = checkpoint.header(&name) {
                        ensure!(
                            header.dtype == cuteafd_core::DType::Bf16 && header.shape == entry.shape,
                            "{name}: expected BF16 {:?}, found {:?} {:?}",
                            entry.shape,
                            header.dtype,
                            header.shape
                        );
                    }
                }
            }
        }
        let mut exl3_codebook = fitq_prefill::declared_codebook(&checkpoint.config);
        let mut exl3_tiers = Vec::new();
        if checkpoint.missing_shards.is_empty() && !checkpoint.tensors.is_empty() {
            if core_mode.is_trellis() {
                let codebook = exl3_codebook.unwrap_or(Exl3Codebook::Mcg);
                let _ = core::compact_projections(&cfg, checkpoint, mtp, codebook, 1)?;
            } else if core_mode.is_block_fp8() {
                let _ = core::fp8_projections(&cfg, checkpoint, mtp)?;
            }
            if routed_is_exl3 {
                if let Some(view) = checkpoint.view.as_ref() {
                    let moe_sublayers: Vec<usize> = cfg
                        .moe_blocks()
                        .into_iter()
                        .map(|b| cfg.blocks[b].mixer_sublayer)
                        .collect();
                    let first_sublayer = moe_sublayers
                        .first()
                        .copied()
                        .context("NemoChonk EXL3 config has no routed MoE blocks")?;
                    let shape = cuteafd_loader_io::RoutedExpertShape {
                        layers: cfg.n_layers,
                        first_layer: first_sublayer,
                        experts: cfg.moe.num_experts,
                        topk: cfg.moe.num_experts_per_tok,
                        hidden: cfg.moe.expert_latent_dim,
                        intermediate: cfg.moe.expert_hidden_dim,
                        draft_stages: usize::from(mtp_routed_is_exl3),
                        draft_experts: if mtp_routed_is_exl3 { cfg.moe.num_experts } else { 0 },
                        activation: cuteafd_core::ExpertActivation::ClampedRelu2,
                    };
                    let manifest = read_deepseek_v4_exl3_manifest_view_sparse(
                        view,
                        shape,
                        &moe_sublayers,
                        checkpoint.tensors.iter().map(|t| &t.meta),
                        NEMOCHONK_EXL3_PREFERRED_TIERS,
                    )?;
                    exl3_codebook = Some(manifest.codebook());
                    exl3_tiers = manifest.decoder_tiers().to_vec();
                }
            }
        }
        let spec = build_spec(
            &cfg,
            mtp,
            vision,
            core_mode,
            routed_is_exl3,
            exl3_codebook,
            &exl3_tiers,
        );
        Ok(Self {
            cfg,
            spec,
            contract,
            mtp,
            mtp_linear,
            core_mode,
            fitq_core_markers: BTreeMap::new(),
            routed_is_exl3,
            mtp_routed_is_exl3,
            exl3_codebook,
            exl3_tiers,
        })
    }

    pub(super) fn cfg(&self) -> &NemoChonkConfig {
        &self.cfg
    }

    pub(super) fn has_mtp(&self) -> bool {
        self.mtp
    }

    pub(super) fn routed_is_exl3(&self) -> bool {
        self.routed_is_exl3
    }

    fn expected(&self, stem: &str) -> Option<(&ContractEntry, bool)> {
        if let Some(entry) = self.contract.get(stem) {
            return Some((entry, false));
        }
        if let Some(base) = stem.strip_suffix(".weight") {
            return self.contract.get(base).map(|entry| (entry, false));
        }
        if let Some(base) = stem.strip_suffix(".bias") {
            return self
                .contract
                .get(base)
                .filter(|entry| entry.companions.contains(&"bias"))
                .map(|entry| (entry, true));
        }
        None
    }
}

impl FamilyModel for Model {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn accepts(&self, _role: &TensorRole, stem: &str, operand: &mut QuantOperand) -> Result<(), String> {
        let Some((entry, is_bias)) = self.expected(stem) else {
            return Err(format!("NemoChonk contract has no stem {stem}"));
        };
        if operand.logical != entry.shape {
            return Err(format!(
                "{stem}: expected logical shape {:?}, found {:?}",
                entry.shape, operand.logical
            ));
        }
        if operand.input_scale.is_some() {
            return Err(format!("{stem}: unexpected input_scale on NemoChonk tensor"));
        }
        let exl3 = operand.exl3_codebook();
        if let Some((_, codebook)) = exl3 {
            if is_bias || !entry.companions.is_empty() {
                return Err(format!(
                    "{stem}: unexpected EXL3 encoding on tensor with companions {:?}",
                    entry.companions
                ));
            }
            let expected_exl3_companions: Vec<&str> = [codebook.marker(), "suh", "svh"]
                .into_iter()
                .chain(codebook.is_fitq().then_some("fitq_srow"))
                .collect();
            if !operand
                .companions
                .iter()
                .map(String::as_str)
                .eq(expected_exl3_companions.iter().copied())
            {
                return Err(format!(
                    "{stem}: expected EXL3 companions {expected_exl3_companions:?}, found {:?}",
                    operand.companions
                ));
            }
            if let Some(declared) = self.exl3_codebook {
                if codebook != declared {
                    return Err(format!(
                        "{stem}: EXL3 codebook {} does not match checkpoint codebook {}",
                        codebook.marker(),
                        declared.marker()
                    ));
                }
            }
        } else {
            let expected_companions: &[&str] = if is_bias { &[] } else { entry.companions };
            if !operand
                .companions
                .iter()
                .map(String::as_str)
                .eq(expected_companions.iter().copied())
            {
                return Err(format!(
                    "{stem}: expected companions {expected_companions:?}, found {:?}",
                    operand.companions
                ));
            }
        }
        let ok = if is_bias {
            operand.is_plain(&[Encoding::Bf16])
        } else {
            let base_stem = stem.strip_suffix(".weight").unwrap_or(stem);
            let compact_trellis = self.core_mode.is_trellis()
                && core::on_keep_list(&self.cfg, base_stem, self.mtp_linear);
            let exl3_core_bits_ok = exl3.is_some_and(|(bits, book)| match self.core_mode {
                CoreNumericsMode::Exl3Compact { bits: want } => bits == usize::from(want),
                CoreNumericsMode::Fitq2Native { .. } => {
                    book == Exl3Codebook::FitqF32 && self.fitq_core_markers.get(base_stem) == Some(&bits)
                }
                _ => false,
            });
            match entry.storage {
                Storage::CoreLinear => {
                    (compact_trellis && exl3_core_bits_ok)
                        || (!compact_trellis
                            && (operand.is_plain(&[Encoding::Bf16])
                                || (self.cfg.supports_mxfp8_core()
                                    && is_bf16_with_qscale_block32(operand))))
                }
                Storage::PlainBf16 => {
                    (compact_trellis && exl3_core_bits_ok)
                        || (!compact_trellis && operand.is_plain(&[Encoding::Bf16]))
                }
                Storage::VisionBf16 => operand.is_plain(&[Encoding::Bf16]),
                Storage::PlainF32 => operand.is_plain(&[Encoding::F32]),
                Storage::RoutedMxfp4 => {
                    let is_exl3 = (base_stem.starts_with("layers.") && self.routed_is_exl3)
                        || (base_stem.starts_with("mtp_layers.") && self.mtp_routed_is_exl3);
                    if is_exl3 {
                        exl3.is_some()
                    } else {
                        is_mxfp4_block32(operand)
                    }
                }
            }
        };
        if !ok {
            return Err(format!(
                "{stem}: unsupported encoding {} for NemoChonk {:?}",
                operand.label(),
                entry.storage
            ));
        }
        Ok(())
    }

    fn experts(&self, operand: &QuantOperand) -> Option<ExpertContract> {
        if is_mxfp4_block32(operand) {
            let package = spark_package_key(&self.cfg)?;
            let intermediate = self.cfg.moe.expert_hidden_dim;
            let spark_worlds = (1..=8)
                .filter(|&w| spark_package_recipe(package, intermediate, w).is_ok())
                .collect();
            return Some(ExpertContract {
                package: package.into(),
                block: 32,
                spark_worlds,
                local: Ok("RTX W4A8 MXFP4xMXFP8 ungated LatentMoE".into()),
            });
        }
        if matches!(operand.encoding, Encoding::Exl3 { .. }) {
            let codebook = self.exl3_codebook.unwrap_or(Exl3Codebook::FitqF32);
            let tiers = if !self.exl3_tiers.is_empty() {
                self.exl3_tiers.as_slice()
            } else {
                cuteafd_loader_io::formats::fitq2::slots::SlotClass::M.menu()
            };
            let package = spark_exl3_package_key(&self.cfg, codebook, tiers)?;
            let intermediate = self.cfg.moe.expert_hidden_dim;
            let spark_worlds = (1..=8)
                .filter(|&w| spark_recipe(&package, intermediate, w).is_ok())
                .collect();
            return Some(ExpertContract {
                package,
                block: 128,
                spark_worlds,
                local: Ok(format!(
                    "RTX EXL3/{} K{} ungated clamped-ReLU^2 LatentMoE",
                    codebook.marker(),
                    tier_tag(tiers)
                )),
            });
        }
        None
    }

    fn cache_geometry(
        &self,
        options: CacheOptions,
    ) -> Result<Option<FamilyCacheGeometry>, CacheGeometryError> {
        let ranks = options.coordinator_ranks.max(1);
        if !matches!(ranks, 1 | 2) {
            return Err(CacheGeometryError::Unsupported {
                family: "nemochonk",
                what: "only 1 or 2 coordinator ranks are supported",
            });
        }
        if options.nemochonk_kv.dsa.bms_layout().is_some() {
            return Err(CacheGeometryError::Unsupported {
                family: "nemochonk",
                what: "BMS DSA writer and reader programs are not available",
            });
        }
        let mtp = options.native_mtp_layers > 0 && self.mtp;
        let per_rank = (0..ranks)
            .map(|rank| {
                cache::rank_geometry(
                    &self.cfg,
                    rank,
                    ranks,
                    options.nemochonk_kv,
                    mtp,
                    options.decode_rows,
                )
                .map_err(|err| {
                    if err.to_string().contains("overflow") {
                        CacheGeometryError::Overflow("NemoChonk cache geometry")
                    } else {
                        CacheGeometryError::Unsupported {
                            family: "nemochonk",
                            what: "invalid NemoChonk cache geometry",
                        }
                    }
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let placement = if ranks == 1 {
            KvPlacement::SingleDevice
        } else {
            KvPlacement::PartitionedLayers
        };
        Ok(Some(FamilyCacheGeometry {
            logical_unit_rows: cache::PAGE_ROWS,
            placement,
            ranks: per_rank,
        }))
    }

    fn vision_mode(&self, requested: MediaMode) -> MediaMode {
        if self.spec.vision {
            requested
        } else {
            MediaMode::Off
        }
    }

    fn contract_admission(&self) -> bool {
        true
    }

    fn native_serving_admission(&self) -> bool {
        // Shape- and option-specific admission is set inside `placement::plan_layout`
        // via the shared `check_serving_capabilities` contract; returning `false` here
        // prevents `plan/mod.rs` from unconditionally OR-ing `native_serving_admitted` to `true`.
        false
    }

    fn placement(
        &self,
        input: &PlanInput,
        report: &mut PlanReport,
        options: &mut LayoutOptions,
        requested: cuteafd_loader_plan::plan::ExpertPlacement,
    ) -> Option<anyhow::Result<cuteafd_core::memory_layout::MemoryLayout>> {
        Some(Ok(placement::layout(self, input, report, options, requested)))
    }
}

/// Reconstruct consolidated sublayer -> `(block_idx, is_dense_sublayer)` from `ModelSpec::layers`.
fn sublayer_to_block(spec: &ModelSpec, target_sublayer: usize) -> Option<(usize, bool)> {
    let mut sub = 0usize;
    for (block_idx, layer) in spec.layers.iter().enumerate() {
        if sub == target_sublayer {
            return Some((block_idx, false));
        }
        match layer.ffn {
            FfnKind::None => sub += 1,
            FfnKind::Moe => sub += 2,
            FfnKind::Dense { .. } => {
                if sub + 1 == target_sublayer {
                    return Some((block_idx, true));
                }
                sub += 2;
            }
        }
    }
    None
}

impl Family for NemoChonk {
    fn fitq2_dense_slices(
        &self,
        view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        ranks: usize,
        _attention: cuteafd_loader_placement::placement::AttentionPlacement,
    ) -> anyhow::Result<Option<cuteafd_loader_plan::plan::fitq2::DenseSlices>> {
        use crate::families::nemochonk::core::{compact_core_shape_and_split, expected};
        use cuteafd_loader_placement::formats::fitq2::dense_slices;
        let config = view.config()?;
        let cfg = NemoChonkConfig::from_params(&config)?;
        fitq2::check_fitq2_config(&config)?;
        if let Some(rr) = view.reply_ref() {
            let _ = reply_ref::validate_reply_ref(&cfg, rr)?;
        }
        let manifest = view.fitq2().context("missing FITQ 2.0 manifest")?;
        let _ = fitq2::core_mode(&cfg, manifest)?;
        dense_slices(view, ranks, &expected(&cfg, None), FITQ_DENSE_WIDTHS, |stem| {
            compact_core_shape_and_split(&cfg, stem, ranks).map(|(_, split)| split)
        })
        .map(Some)
    }

    fn fitq2_executable_plan(
        &self,
        ctx: &cuteafd_loader_plan::plan::fitq2::Fitq2PlanContext<'_>,
    ) -> anyhow::Result<Option<cuteafd_loader_plan::plan::fitq2::ExecutablePlan>> {
        use cuteafd_loader_placement::formats::fitq2::{
            plan_dense_staging, plan_exact_staging, resident_accounting, ExpertTileOrder,
            MatrixBytes, RoutedLayerStaging,
        };
        use cuteafd_loader_plan::plan::fitq2::{ExecutableDeployment, ExecutablePlan};

        let checkpoint = ctx.input.checkpoint();
        if !checkpoint.missing_shards.is_empty() {
            return Ok(None);
        }
        let cfg = NemoChonkConfig::from_params(&checkpoint.config)?;
        let catalog = fitq2::Fitq2Catalog::open(&cfg, ctx.view, ctx.rtx_gpus)?;

        let exact = plan_exact_staging(ctx.view)?;
        let expected_trunk = core::expected(&cfg, None);
        let dense = plan_dense_staging(ctx.view, &expected_trunk, FITQ_DENSE_WIDTHS, 0, ctx.rtx_gpus, |stem| {
            core::compact_core_shape_and_split(&cfg, stem, ctx.rtx_gpus).map(|(_, split)| split)
        })?;
        let sparks = ctx.options.placement.spark_ranks();
        let tile_order = ExpertTileOrder::InputMajor;
        let routed_backend = catalog.routed_backend();
        let tiers = catalog.routed_manifest.decoder_tiers();
        let spark_worlds = cuteafd_core::tp_units::FITQ_SPARK_WORLDS.to_vec();
        let fitq2_experts = spark_exl3_package_key(&cfg, Exl3Codebook::FitqF32, tiers).map(
            |package| ExpertContract {
                package,
                block: 128,
                spark_worlds,
                local: Ok(format!(
                    "RTX FITQ 2.0 K{} ungated clamped-ReLU^2 LatentMoE",
                    tier_tag(tiers)
                )),
            },
        );
        let moe_sublayers: Vec<u32> = cfg
            .moe_blocks()
            .into_iter()
            .map(|b| cfg.blocks[b].mixer_sublayer as u32)
            .collect();
        let base_deployment = |mtp: bool| ExecutableDeployment {
            experts: fitq2_experts.clone(),
            spec: Some(build_spec(
                &cfg,
                mtp,
                catalog.has_vision && !catalog.vision_is_fitq2_fq6,
                catalog.core_mode,
                true,
                Some(Exl3Codebook::FitqF32),
                tiers,
            )),
            ..Default::default()
        };
        let default_mtp = catalog.has_mtp;
        if sparks > 0 && catalog.is_ragged {
            let accounting = resident_accounting(&exact, &dense, &[])?;
            return Ok(Some(ExecutablePlan {
                runtime: RuntimeStatus::Planned,
                accounting,
                expert_tile_order: tile_order,
                host_ledger: None,
                unqualified_work_warnings: Vec::new(),
                memory_layout: None,
                placement_supported: false,
                fits: false,
                hints: vec![Hint {
                    what: format!(
                        "NemoChonk FITQ 2.0 ragged Spark offload ({sparks} Sparks) is not yet supported (scoped to #1615)"
                    ),
                    how: "Serve locally on 2x RTX (0 Sparks) until #1615 adds ragged Spark mount and SparkNest push.".into(),
                }],
                deployment: base_deployment(default_mtp),
            }));
        }
        let routed_world = if sparks == 0 { ctx.inventory.routed_tp } else { sparks };
        let routed_ep = ctx.inventory.routed_ep;
        let routed_tp = ctx.inventory.routed_tp;
        let staging_ranks: Vec<usize> = if sparks > 0 {
            (0..routed_ep).map(|ep_rank| ep_rank * routed_tp).collect()
        } else if catalog.is_ragged && routed_tp > 1 {
            (0..routed_tp).collect()
        } else {
            vec![0]
        };
        let mut widest_by_sub: BTreeMap<usize, MatrixBytes> = BTreeMap::new();
        let mut accounting_opt = None;
        for rank in staging_ranks {
            let routed_by_sub = fitq2::plan_trunk_routed_staging(
                &cfg,
                &catalog,
                ctx.view,
                routed_world,
                rank,
                sparks != 0,
                tile_order,
            )?;
            for (&sub, layer) in &routed_by_sub {
                let entry = widest_by_sub
                    .entry(sub)
                    .or_insert_with(|| layer.matrix_bytes.clone());
                if layer.matrix_bytes.total()? > entry.total()? {
                    *entry = layer.matrix_bytes.clone();
                }
            }
            let routed_refs: Vec<&RoutedLayerStaging> = routed_by_sub.values().collect();
            let acc = resident_accounting(&exact, &dense, &routed_refs)?;
            let replace = accounting_opt
                .as_ref()
                .is_none_or(|prev: &cuteafd_loader_placement::formats::fitq2::ResidentAccounting| {
                    acc.total_resident_bytes > prev.total_resident_bytes
                });
            if replace {
                accounting_opt = Some(acc);
            }
        }
        let accounting = accounting_opt.context("NemoChonk FITQ 2.0 missing routed staging")?;
        ensure!(
            accounting.other_bytes == 0,
            "NemoChonk FITQ 2.0 resident accounting forbids nonzero other_bytes"
        );
        ensure!(
            accounting.exact_bytes == ctx.inventory.exact_bytes,
            "NemoChonk FITQ 2.0 exact staging bytes ({}) differ from inventory ({})",
            accounting.exact_bytes,
            ctx.inventory.exact_bytes
        );
        let sum_matrix = |dst: &mut MatrixBytes, src: &MatrixBytes| -> Result<()> {
            dst.tiles = dst
                .tiles
                .checked_add(src.tiles)
                .context("FITQ 2.0 matrix tiles sum overflow")?;
            dst.row_scales = dst
                .row_scales
                .checked_add(src.row_scales)
                .context("FITQ 2.0 matrix row_scales sum overflow")?;
            dst.input_signs = dst
                .input_signs
                .checked_add(src.input_signs)
                .context("FITQ 2.0 matrix input_signs sum overflow")?;
            dst.output_signs = dst
                .output_signs
                .checked_add(src.output_signs)
                .context("FITQ 2.0 matrix output_signs sum overflow")?;
            Ok(())
        };
        if let Some(slices) = &ctx.inventory.dense_slices {
            let mut inv_dense = MatrixBytes::default();
            for slice in slices.values() {
                sum_matrix(&mut inv_dense, &slice.bytes)?;
            }
            ensure!(
                inv_dense == accounting.dense_matrix_bytes,
                "NemoChonk FITQ 2.0 dense staging matrix bytes differ from inventory dense_slices"
            );
        }
        let mut inv_routed = MatrixBytes::default();
        for layer_bytes in ctx.inventory.routed_per_rank.values() {
            sum_matrix(&mut inv_routed, layer_bytes)?;
        }
        let mut widest_routed = MatrixBytes::default();
        for layer_bytes in widest_by_sub.values() {
            sum_matrix(&mut widest_routed, layer_bytes)?;
        }
        ensure!(
            inv_routed == widest_routed,
            "NemoChonk FITQ 2.0 routed staging matrix bytes differ from inventory routed_per_rank"
        );
        let layout_prefill = ctx.options.layout.as_ref().map(|l| l.fitq_prefill);
        for req in [Some(ctx.options.fitq_prefill), layout_prefill]
            .into_iter()
            .flatten()
        {
            if let Err(err) = crate::placement::families::nemochonk::check_fitq2_prefill(
                req,
                &routed_backend,
                Some(catalog.a8_block),
            ) {
                return Ok(Some(ExecutablePlan {
                    runtime: RuntimeStatus::Planned,
                    accounting,
                    expert_tile_order: tile_order,
                    host_ledger: None,
                    unqualified_work_warnings: Vec::new(),
                    memory_layout: None,
                    placement_supported: false,
                    fits: false,
                    hints: vec![Hint {
                        what: format!("NemoChonk FITQ 2.0 prefill refused: {err}"),
                        how: "Set EXL3_PREFILL=auto, EXL3_PREFILL=rtx:int8 (routed experts on RTX and Sparks; the package needs a8_block_size 128) or EXL3_PREFILL=exact. Use EXL3_PREFILL=core:exact for 16-bit dense prefill.".into(),
                    }],
                    deployment: base_deployment(default_mtp),
                }));
            }
        }
        let effective_prefill = match layout_prefill {
            Some(req) if req != fitq_prefill::Request::Auto => req,
            _ => ctx.options.fitq_prefill,
        };
        let layout_decode = ctx.options.layout.as_ref().map(|l| l.fitq_decode);
        let requested_decode = layout_decode
            .filter(|req| *req != cuteafd_loader_placement::plan::fitq_decode::Request::AUTO)
            .unwrap_or(ctx.options.fitq_decode);
        let planned_decode_rows = ctx
            .options
            .layout
            .as_ref()
            .map(|l| l.decode_rows)
            .or(ctx.options.decode_rows)
            .unwrap_or(64)
            .max(1) as usize;
        let planned_mtp = ctx
            .options
            .layout
            .as_ref()
            .map_or(default_mtp, |l| l.native_mtp_layers > 0 && catalog.has_mtp);
        if catalog.vision_is_fitq2_fq6 && !matches!(ctx.options.vision, MediaMode::Off | MediaMode::Auto) {
            return Ok(Some(ExecutablePlan {
                runtime: RuntimeStatus::Planned,
                accounting,
                expert_tile_order: tile_order,
                host_ledger: None,
                unqualified_work_warnings: Vec::new(),
                memory_layout: None,
                placement_supported: false,
                fits: false,
                hints: vec![Hint {
                    what: "NemoChonk FITQ 2.0 mixed-BF16+fq6 Pixtral vision tower is not yet supported (pending #1616)".into(),
                    how: "Pass --vision off (or --vision auto) to serve text-only until #1616 adds FITQ 2.0 vision execution.".into(),
                }],
                deployment: base_deployment(planned_mtp),
            }));
        }
        let manifest_path = decode_manifest(ctx.options.layout.as_ref());
        let decision = match catalog.resolve_decode(
            &cfg, ctx.input, requested_decode, manifest_path.filter(|path| path.is_file()), ctx.rtx_gpus, sparks,
            planned_decode_rows, planned_mtp,
        ) {
            Ok(decision) => decision,
            Err(err) => {
                return Ok(Some(ExecutablePlan {
                    runtime: RuntimeStatus::Planned,
                    accounting,
                    expert_tile_order: tile_order,
                    host_ledger: None,
                    unqualified_work_warnings: Vec::new(),
                    memory_layout: None,
                    placement_supported: false,
                    fits: false,
                    hints: vec![Hint {
                        what: format!("NemoChonk FITQ 2.0 decode refused: {err}"),
                        how: "Set EXL3_DECODE=core:int8 (dense core INT8, 1x/2x RTX with or without Sparks, DECODE_ROWS<=128), EXL3_DECODE=rtx:int8 (routed experts on RTX and Sparks, DECODE_ROWS<=128), EXL3_DECODE=int8 (both, DECODE_ROWS<=128), or EXL3_DECODE=exact.".into(),
                    }],
                    deployment: base_deployment(planned_mtp),
                }));
            }
        };
        let effective_decode = decision.decode;

        let Some(layout_opts) = ctx.options.layout.as_ref().filter(|l| !l.inventory) else {
            return Ok(Some(ExecutablePlan {
                runtime: RuntimeStatus::Planned,
                accounting,
                expert_tile_order: tile_order,
                host_ledger: None,
                unqualified_work_warnings: Vec::new(),
                memory_layout: None,
                placement_supported: false,
                fits: false,
                hints: vec![Hint {
                    what: "NemoChonk FITQ 2.0 inventory: pass --layout for the joint owner solve".into(),
                    how: "Run cuteafd plan --layout with RTX and optional Spark budgets.".into(),
                }],
                deployment: base_deployment(planned_mtp),
            }));
        };

        let outcome = match placement::solve_fitq2(
            &cfg,
            &catalog,
            ctx,
            layout_opts,
            effective_prefill,
            effective_decode,
        ) {
            Ok(outcome) => outcome,
            Err(error) => {
                let fits_without_drafter = planned_mtp
                    && cuteafd_loader_placement::placement::expert_cache::is_capacity_shortfall(
                        &error,
                    )
                    && {
                        let mut without_mtp = layout_opts.clone();
                        without_mtp.native_mtp_layers = 0;
                        placement::solve_fitq2(
                            &cfg,
                            &catalog,
                            ctx,
                            &without_mtp,
                            effective_prefill,
                            effective_decode,
                        )
                        .is_ok()
                    };
                let (what, how) = if fits_without_drafter {
                    (
                        format!(
                            "NemoChonk FITQ 2.0 placement refused: {error:#} \
                             (fits without the MTP drafter; pass --mtp 0 or SPECULATOR=off)"
                        ),
                        "It fits without the MTP drafter: pass --mtp 0 or SPECULATOR=off to serve without it. \
                         Otherwise use 0 or 1 to 8 Spark ranks, \
                         automatic RTX onboarding, a smaller KV format, or more device memory."
                            .into(),
                    )
                } else {
                    (
                        format!("NemoChonk FITQ 2.0 placement refused: {error:#}"),
                        "Use 0 or 1 to 8 Spark ranks, \
                         automatic RTX onboarding, a smaller KV format, or more device memory."
                            .into(),
                    )
                };
                return Ok(Some(ExecutablePlan {
                    runtime: RuntimeStatus::Planned,
                    accounting,
                    expert_tile_order: tile_order,
                    host_ledger: None,
                    unqualified_work_warnings: Vec::new(),
                    memory_layout: None,
                    placement_supported: false,
                    fits: false,
                    hints: vec![Hint { what, how }],
                    deployment: base_deployment(planned_mtp),
                }));
            }
        };

        let mut hints = Vec::new();
        if let Err(refusal) = &outcome.capability {
            hints.push(Hint {
                what: format!("NemoChonk serving capability refusal: {refusal}"),
                how: "Adjust launch options to the admitted NemoChonk serving surface (1x/2x RTX, fp8/bf16 KV, DECODE_ROWS=64|128, local host cache, BF16 Spark replies, 1..=3 prefill waves).".into(),
            });
        }
        let within_capacity = outcome
            .memory_layout
            .devices
            .iter()
            .all(|device| device.used_bytes() <= device.capacity_bytes);
        if !within_capacity {
            hints.push(Hint {
                what: "NemoChonk FITQ 2.0 solved layout exceeds device memory capacity".into(),
                how: "Add Spark ranks, reduce KV pool/context, or increase device memory budget.".into(),
            });
        }

        let bank_check = match manifest_path {
            Some(path) => fitq2::verify_fitq2_program_bank_with_partial(
                &cfg,
                &catalog,
                &fitq2::Fitq2ProgramBankRequest {
                    manifest_path: path,
                    rtx_gpus: ctx.rtx_gpus,
                    sparks,
                    onboard_layers: outcome.onboard_layers,
                    mtp: outcome.mtp,
                    decode_rows: outcome.decode_rows,
                    prefill_rows: outcome.prefill_rows,
                    prefill_waves: outcome.prefill_waves,
                    fitq_prefill: outcome.fitq_prefill,
                    fitq_decode: effective_decode,
                },
                outcome.partial_rtx_workspace_rows,
            )
            .and_then(|report| {
                if layout_opts.expert_swap_boundary.is_online() {
                    if let Some(order) = report.rtx_tile_order {
                        ensure!(
                            order == ExpertTileOrder::InputMajor,
                            "NemoChonk EXPERT_SWAP_BOUNDARY=on requires InputMajor RTX tile order, got {order:?}"
                        );
                    }
                    if let Some(order) = report.spark_tile_order {
                        ensure!(
                            order == ExpertTileOrder::InputMajor,
                            "NemoChonk EXPERT_SWAP_BOUNDARY=on requires InputMajor Spark tile order, got {order:?}"
                        );
                    }
                }
                Ok(report)
            }),
            None => Err(anyhow::anyhow!(
                "no verified FITQ 2.0 C5/C6 PROGRAMS.json program bank found \
                 (requires fitq_abi == 1 dense policies and ungated clamped_relu2 routed packages)"
            )),
        };
        if let Err(err) = bank_check {
            hints.push(Hint {
                what: format!("NemoChonk FITQ 2.0 verified AOT program bank unavailable: {err:#}"),
                how: "Install a verified FITQ 2.0 C5/C6 program bank (`fitq_abi == 1` dense policies and ungated clamped_relu2 routed packages) and pass its PROGRAMS.json.".into(),
            });
        }

        let solved_spark_expert_layers = if sparks > 0 {
            moe_sublayers
                .get(outcome.onboard_layers..)
                .unwrap_or(&[])
                .to_vec()
        } else {
            Vec::new()
        };
        let span_rows = outcome.prefill_rows.saturating_mul(outcome.prefill_waves);
        let prefill_reserve_rows = layout_opts
            .prefill_reserve_rows
            .unwrap_or(cuteafd_loader_placement::serving_capacity::prefill_waves::RESERVE_ROWS);
        let deployment = ExecutableDeployment {
            prefill_unit_rows: Some(outcome.prefill_rows),
            prefill_waves: Some(outcome.prefill_waves),
            prefill_span_rows: Some(span_rows),
            prefill_reserve_rows: Some(prefill_reserve_rows),
            prefill_transports: Some(u64::from(!solved_spark_expert_layers.is_empty())),
            onboard_layers: Some(outcome.onboard_layers),
            solved_spark_expert_layers: Some(solved_spark_expert_layers),
            experts: fitq2_experts,
            spec: Some(build_spec(
                &cfg,
                outcome.mtp,
                catalog.has_vision && !catalog.vision_is_fitq2_fq6,
                catalog.core_mode,
                true,
                Some(Exl3Codebook::FitqF32),
                tiers,
            )),
            speculator: Some(if outcome.mtp { "mtp" } else { "off" }),
            encoder: outcome.encoder,
            exl3_decode: Some(decision),
        };

        if hints.is_empty() {
            Ok(Some(ExecutablePlan {
                runtime: RuntimeStatus::Serving,
                accounting,
                expert_tile_order: tile_order,
                host_ledger: Some(outcome.host_ledger),
                unqualified_work_warnings: outcome.warnings,
                memory_layout: Some(outcome.memory_layout),
                placement_supported: true,
                fits: true,
                hints: Vec::new(),
                deployment,
            }))
        } else {
            Ok(Some(ExecutablePlan {
                runtime: RuntimeStatus::Planned,
                accounting,
                expert_tile_order: tile_order,
                host_ledger: Some(outcome.host_ledger),
                unqualified_work_warnings: outcome.warnings,
                memory_layout: Some(outcome.memory_layout),
                placement_supported: false,
                fits: false,
                hints,
                deployment,
            }))
        }
    }

    fn launch_description(&self, config: &serde_json::Value) -> Result<LaunchDescription> {
        if !is_nemochonk_config(config) {
            bail!("not nemochonk");
        }
        let cfg = NemoChonkConfig::from_params(config)?;
        let moe = cfg.moe_blocks();
        let first = moe.first().copied().unwrap_or(cfg.blocks.len());
        let last = moe.last().copied();
        let model_type = config
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("nemochonk")
            .to_owned();
        Ok(LaunchDescription {
            family: "nemochonk",
            model_type,
            first_expert_layer: first,
            last_expert_layer: last,
        })
    }

    fn id(&self) -> &'static str {
        "nemochonk"
    }

    fn runtime(&self) -> RuntimeStatus {
        RuntimeStatus::Planned
    }

    fn prefill_limits(&self) -> PrefillLimits {
        prefill_limits()
    }

    fn decode_lanes(&self) -> decode_lanes::LaneSupport {
        decode_lanes::LaneSupport::One {
            reason: "NemoChonk starts on one decode lane; a second lane needs its own GDP state lanes, \
                workspaces and a two-lane A/B (#962, #744)",
        }
    }

    fn decode_rows(&self) -> decode_rows::DecodeRowSupport {
        decode_rows::DecodeRowSupport::fixed(
            cache::WIDE_DECODE_ROWS as u32,
            3,
            "NemoChonk decode programs cover up to 128 rows (native MTP depth 3, #962)",
        )
    }

    fn spark_decode(&self) -> Option<spark_executions::SparkDecode> {
        Some(spark_executions::SparkDecode {
            rows: decode_rows::DEFAULT_DECODE_ROWS,
        })
    }

    fn attention_precision(&self) -> attention_precision::PrecisionSupport {
        attention_precision::BF16_ONLY
    }

    fn detect(&self, checkpoint: &Checkpoint) -> bool {
        is_nemochonk_config(&checkpoint.config)
    }

    fn spark_layer_to_spec_layer(&self, spec: &ModelSpec, spark_layer: usize) -> Option<usize> {
        sublayer_to_block(spec, spark_layer)
            .filter(|&(block_idx, is_dense)| {
                !is_dense
                    && spec
                        .layers
                        .get(block_idx)
                        .is_some_and(|layer| layer.ffn == FfnKind::Moe)
            })
            .map(|(block_idx, _)| block_idx)
    }

    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
        Ok(Box::new(Model::open(checkpoint).map_err(ConfigError::from_anyhow)?))
    }

    fn fp8_native_tensor(&self, _config: &serde_json::Value, name: &str) -> bool {
        // Matches `header_policy::fp8_native_tensor` 1-for-1: MC NemoChonk `original`
        // keeps MTP routed experts as native MXFP4, which `fp8-compact` must leave untouched.
        name.starts_with("mtp_layers.0.experts.")
    }

    fn classify(&self, spec: &ModelSpec, name: &str) -> Option<TensorRole> {
        match name {
            "tok_embeddings.weight" => return Some(TensorRole::new(Component::Embedding)),
            "output.weight" => return Some(TensorRole::new(Component::LmHead)),
            "norm.weight" => return Some(TensorRole::new(Component::Norm)),
            "wide_residual_readout.read_logit" => {
                return Some(TensorRole::new(Component::HyperConnection));
            }
            _ => {}
        }
        if let Some(suffix) = name.strip_prefix("output.") {
            if weights::is_exl3_member(suffix) {
                return Some(TensorRole::new(Component::LmHead));
            }
        }
        if spec.vision && weights::is_vision_tensor(name) {
            return Some(TensorRole::new(Component::Vision));
        }
        if spec.speculator.is_some() {
            if matches!(
                name,
                "mtp_linear.weight"
                    | "mtp_linear.qscale_weight"
                    | "mtp_norm.weight"
                    | "mtp_norm_e.weight"
                    | "mtp_norm_h.weight"
            ) {
                return Some(TensorRole::layer(Component::Speculator, spec.layers.len()));
            }
            if let Some(rest) = name.strip_prefix("mtp_layers.0.") {
                if let Some((e_str, member)) = rest.strip_prefix("experts.").and_then(|s| s.split_once('.')) {
                    if let Ok(expert) = e_str.parse::<usize>() {
                        let valid = matches!(member, "gate_up" | "up" | "down")
                            || member.split_once('.').is_some_and(|(proj, suffix)| {
                                (matches!(proj, "w1" | "w2" | "gate_up" | "up" | "down")
                                    && matches!(suffix, "weight" | "weight_scale"))
                                    || (matches!(proj, "w1" | "w2") && weights::is_exl3_member(suffix))
                            });
                        if valid {
                            return Some(TensorRole::expert(
                                Component::SpeculatorExpert,
                                spec.layers.len(),
                                expert,
                            ));
                        }
                    }
                    return None;
                }
                return Some(TensorRole::layer(Component::Speculator, spec.layers.len()));
            }
        }
        let rest = name.strip_prefix("layers.")?;
        let (sub_str, tail) = rest.split_once('.')?;
        let sublayer: usize = sub_str.parse().ok()?;
        let (block_idx, is_dense_sublayer) = sublayer_to_block(spec, sublayer)?;
        let layer = spec.layers.get(block_idx)?;

        if is_dense_sublayer {
            let component = if tail == "ffn_norm.weight" {
                Component::Norm
            } else if tail.starts_with("ffn_connection.") {
                Component::HyperConnection
            } else if tail.starts_with("ffn.ffn.") {
                Component::DenseFfn
            } else {
                return None;
            };
            return Some(TensorRole::layer(component, block_idx));
        }

        if tail == "attention_norm.weight" {
            return Some(TensorRole::layer(Component::Norm, block_idx));
        }
        if tail.starts_with("attention_connection.") {
            return Some(TensorRole::layer(Component::HyperConnection, block_idx));
        }
        if let Some(attn) = tail.strip_prefix("attention.") {
            if attn.starts_with("indexer.") {
                return matches!(layer.attention, AttentionKind::SparseMqa { indexer: true, .. })
                    .then(|| TensorRole::layer(Component::Indexer, block_idx));
            }
            return Some(TensorRole::layer(Component::Attention, block_idx));
        }

        if layer.ffn != FfnKind::Moe {
            return None;
        }
        if let Some((e_str, member)) = tail.strip_prefix("experts.").and_then(|s| s.split_once('.')) {
            let expert: usize = e_str.parse().ok()?;
            let valid = matches!(member, "gate_up" | "up" | "down")
                || member.split_once('.').is_some_and(|(proj, suffix)| {
                    (matches!(proj, "w1" | "w2" | "gate_up" | "up" | "down")
                        && matches!(suffix, "weight" | "weight_scale"))
                        || (matches!(proj, "w1" | "w2") && weights::is_exl3_member(suffix))
                });
            return valid.then(|| TensorRole::expert(Component::RoutedExpert, block_idx, expert));
        }
        let component = if tail == "ffn_norm.weight" || tail == "shortcut_moe_pre_norm.weight" {
            Component::Norm
        } else if tail.starts_with("ffn_connection.") || tail == "shortcut_moe_reader.read_logit" {
            Component::HyperConnection
        } else if tail == "gate.weight" || tail == "router_biases" {
            Component::Router
        } else if matches!(
            tail,
            "routed_expert_down_proj.weight"
                | "routed_expert_norm.weight"
                | "routed_expert_up_proj.weight"
        ) {
            Component::LatentProjection
        } else if tail.starts_with("shared_experts.") {
            Component::SharedExpert
        } else {
            return None;
        };
        Some(TensorRole::layer(component, block_idx))
    }

    fn component_hint(&self, component: Component) -> Option<Hint> {
        let (what, how) = match component {
            Component::Attention => (
                "Rank-3 Householder GDP and NoPE DSA MQA (head_dim=256, 528 B FP8 KV) kernels",
                "M2 (#964) & M4 (#962): GDP WY prefill + replay decode and DSA MQA kernels.",
            ),
            Component::Indexer => (
                "FP8 DSA indexer (132 B/tok key cache, top-2048 selection)",
                "M2 (#964) & M4 (#962): FP8 indexer kernel and top-k selector.",
            ),
            Component::RoutedExpert => (
                "W4A8 MXFP4xMXFP8 ungated clamped-ReLU^2 LatentMoE expert kernels (RTX + Spark)",
                "M1 (#965): MXFP4 AOT packager and SM120/SM121 grouped GEMM kernels.",
            ),
            Component::SharedExpert | Component::DenseFfn => (
                "clamped squared-ReLU dense and shared FFN kernels (BF16 default / opt-in MXFP8)",
                "M4 (#962): ungated clamped-ReLU^2 FFN execution.",
            ),
            Component::Speculator | Component::SpeculatorExpert => (
                "native 1-layer DSA + LatentMoE MTP drafter (depth 3)",
                "M5 (#962): native MTP executor with exact GDP replay commit/rewind.",
            ),
            Component::Vision => (
                "Pixtral 30L vision encoder + 2x2 patch merger + GELU-tanh adapter",
                "M6 (#962): reuse shared Pixtral tower with NemoChonk LM width and GELU-tanh.",
            ),
            Component::Embedding
            | Component::LmHead
            | Component::Norm
            | Component::HyperConnection
            | Component::Router
            | Component::LatentProjection => return None,
            _ => ("execution", "M4 (#962)."),
        };
        Some(Hint {
            what: format!("NemoChonk {what} not implemented in this build"),
            how: how.into(),
        })
    }

    fn optional(&self, component: Component) -> bool {
        matches!(
            component,
            Component::Speculator | Component::SpeculatorExpert | Component::Vision
        )
    }

    fn native_mtp(&self) -> Option<NativeMtpPolicy> {
        Some(NativeMtpPolicy {
            label: "NemoChonk",
            default_depth: 3,
            min_depth: 1,
            max_depth: 3,
            require_weights_on_explicit_mtp: true,
            record_resolved_setting: true,
            enabled_reason: "three native NemoChonk MTP drafts when checkpoint provides MTP weights; zero when disabled",
            disabled_reason: "zero when NemoChonk native MTP is disabled or absent",
        })
    }

    fn has_native_mtp_weights(&self, snapshot: &std::path::Path) -> anyhow::Result<bool> {
        let config_name = cuteafd_loader_placement::plan::checkpoint::plain_config_name(snapshot);
        if !snapshot.join(config_name).is_file() {
            return Ok(false);
        }
        let config = cuteafd_loader_placement::plan::checkpoint::read_plain_config(snapshot)?;
        if config.get("mtp").is_none_or(serde_json::Value::is_null) {
            return Ok(false);
        }
        if cuteafd_loader_io::formats::fitq2::detected(&config) {
            let view = CheckpointView::select(snapshot, CoreView::Original)?;
            return Ok(view
                .fitq2()
                .is_some_and(|m| m.records.contains_key("mtp_linear.weight")));
        }
        snapshot_contains_tensor(snapshot, "mtp_linear.weight")
    }

    fn vision_attention_label(&self) -> Option<&'static str> {
        Some("Pixtral full-image head128 attention")
    }

    fn matches_expert_catalog_config(&self, config: &serde_json::Value) -> bool {
        is_nemochonk_config(config)
    }

    fn read_expert_catalog(
        &self,
        snapshot: &std::path::Path,
        config: &serde_json::Value,
        checkpoint: Option<&Checkpoint>,
    ) -> Option<anyhow::Result<cuteafd_loader_placement::OfficialV41Catalog>> {
        if is_nemochonk_fitq2_config(config) || checkpoint.is_some_and(fitq2::is_fitq2_checkpoint) {
            return Some(Err(anyhow::anyhow!(
                "NemoChonk native FITQ 2.0 checkpoints use Fitq2Catalog instead of legacy MXFP4/EXL3 OfficialV41Catalog"
            )));
        }
        Some((|| {
            let cfg = NemoChonkConfig::from_params(config)?;
            let moe_sublayers: Vec<usize> = cfg
                .moe_blocks()
                .into_iter()
                .map(|b| cfg.blocks[b].mixer_sublayer)
                .collect();
            let first_sublayer = moe_sublayers
                .first()
                .copied()
                .context("NemoChonk config has no routed MoE blocks")?;
            let routed_is_exl3 = is_nemochonk_exl3_config(config)
                || checkpoint.is_some_and(|cp| {
                    cp.contains_tensor(&format!("layers.{first_sublayer}.experts.0.w1.trellis"))
                });
            if routed_is_exl3 {
                let default_view;
                let view = match checkpoint.and_then(|cp| cp.view.as_ref()) {
                    Some(view) => view,
                    None => {
                        default_view = CheckpointView::select(snapshot, CoreView::Original)?;
                        &default_view
                    }
                };
                let weight_map: BTreeMap<String, String> = match checkpoint {
                    Some(cp) if !cp.weight_map.is_empty() => cp.weight_map.clone(),
                    _ => view.weight_map().cloned().unwrap_or_default(),
                };
                let has_exl3_mtp = cfg.mtp.is_some()
                    && (checkpoint.is_some_and(|cp| {
                        cp.contains_tensor("mtp_layers.0.experts.0.w1.trellis")
                    }) || weight_map.contains_key("mtp_layers.0.experts.0.w1.trellis"));
                let shape = cuteafd_loader_io::RoutedExpertShape {
                    layers: cfg.n_layers,
                    first_layer: first_sublayer,
                    experts: cfg.moe.num_experts,
                    topk: cfg.moe.num_experts_per_tok,
                    hidden: cfg.moe.expert_latent_dim,
                    intermediate: cfg.moe.expert_hidden_dim,
                    draft_stages: usize::from(has_exl3_mtp),
                    draft_experts: if has_exl3_mtp { cfg.moe.num_experts } else { 0 },
                    activation: cuteafd_core::ExpertActivation::ClampedRelu2,
                };
                return cuteafd_loader_placement::families::deepseek_v41::v41_catalog::deepseek_v4_exl3_catalog_sparse(
                    snapshot,
                    &weight_map,
                    shape,
                    &moe_sublayers,
                    NEMOCHONK_EXL3_PREFERRED_TIERS,
                    checkpoint,
                );
            }
            let has_mtp = cfg.mtp.is_some()
                && checkpoint.map_or(true, |cp| cp.contains_tensor("mtp_layers.0.experts.0.w1.weight"));
            let shape = cuteafd_loader_io::RoutedExpertShape {
                layers: cfg.n_layers,
                first_layer: first_sublayer,
                experts: cfg.moe.num_experts,
                topk: cfg.moe.num_experts_per_tok,
                hidden: cfg.moe.expert_latent_dim,
                intermediate: cfg.moe.expert_hidden_dim,
                draft_stages: usize::from(has_mtp),
                draft_experts: if has_mtp { cfg.moe.num_experts } else { 0 },
                activation: cuteafd_core::ExpertActivation::ClampedRelu2,
            };
            let catalog = cuteafd_loader_placement::fp8_catalog_with_checkpoint(
                snapshot,
                shape,
                checkpoint,
            )?;
            let experts = catalog.fp8().context("missing NemoChonk MXFP4 expert catalog")?;
            ensure!(
                experts.format() == cuteafd_loader_placement::formats::fp8_experts::ExpertFormat::Mxfp4
                    && !experts.is_gated(),
                "NemoChonk routed experts must be ungated OCP MXFP4 (found {:?}, gated={})",
                experts.format(),
                experts.is_gated()
            );
            Ok(catalog)
        })())
    }
}
