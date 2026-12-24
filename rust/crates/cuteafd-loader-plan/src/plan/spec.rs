//! Family-independent description of a model, derived from its configuration.
use serde::Serialize;

/// How one decoder layer attends.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum AttentionKind {
    /// DeepSeek V4/V4.1 compressed MLA: one KV head, `ratio` 0 = window only.
    CompressedMla { ratio: usize, indexer: bool },
    /// MLA with a DeepSeek Sparse Attention indexer (GLM 5.x).
    MlaDsa { indexer: bool },
    /// Grouped-query attention over the full context.
    Gqa { heads: usize, kv_heads: usize, head_dim: usize },
    /// Per-KV-head block selection over an independently projected sparse index.
    BlockSparseGqa { heads: usize, kv_heads: usize, head_dim: usize,
        block: usize, topk_blocks: usize, index_dim: usize },
    /// Grouped-query sliding-window attention.
    SlidingGqa { heads: usize, kv_heads: usize, head_dim: usize, window: usize, sinks: bool },
    /// Full causal MLA without an indexer (Kimi K3: no RoPE, sigmoid output gate).
    Mla { rope: bool, output_gate: bool },
    /// Kimi Delta Attention (linear recurrent).
    Kda,
    /// Gated causal depthwise convolution.
    ShortConv { width: usize },
    /// Gated DeltaNet (linear recurrent).
    GatedDeltaNet,
    /// Rank-R Householder Gated Delta Product (linear recurrent, NemoChonk).
    Gdp { qk_heads: usize, v_heads: usize, qk_dim: usize, v_dim: usize, householder: usize, conv_kernel: usize },
    /// Sparse MQA/GQA with an FP8 indexer (NemoChonk DSA).
    SparseMqa { heads: usize, kv_heads: usize, head_dim: usize, topk: usize, indexer: bool },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum FfnKind {
    None,
    Dense { intermediate: usize },
    Moe,
}

/// Rotary embedding of one layer's attention: the rotated leading dims of
/// each query/key head and the base.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct RopeSpec {
    pub dims: usize,
    pub theta: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LayerSpec {
    pub attention: AttentionKind,
    pub ffn: FfnKind,
    /// `None` for layers without RoPE (linear attention, no-RoPE MLA) or
    /// families whose spec does not carry it.
    pub rope: Option<RopeSpec>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MoeSpec {
    pub experts: usize,
    pub top_k: usize,
    pub intermediate: usize,
    pub shared_experts: usize,
    pub shared_intermediate: usize,
    /// "softmax", "sigmoid", "sqrtsoftplus", ...
    pub scoring: String,
    pub routed_scaling: Option<f64>,
    /// Expert-choice groups (DeepSeek `n_group` / `topk_group`), when used.
    pub groups: Option<(usize, usize)>,
}

impl MoeSpec {
    /// Validate `self.groups` (when present) against the shared group-limited router contract.
    pub fn validate_groups(&self) -> Result<(), cuteafd_core::router::RouterError> {
        if let Some((n_group, topk_group)) = self.groups {
            cuteafd_core::router::validate_router_groups(self.experts, self.top_k, n_group, topk_group)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum SpeculatorSpec {
    /// Native multi-token prediction layers shipped in the checkpoint.
    NativeMtp { layers: usize },
    /// Dense bundled dSpark described by the checkpoint's native config.
    BundledDspark { layers: usize },
    /// Bundled Hy4-flash DFly2, sharing target latent KV and recall.
    Dfly2 { layers: usize, target_layers: Vec<usize> },
    /// DeepSeek V4.x dSpark drafter stages shipped in the checkpoint.
    Dspark { stages: usize, experts: usize, top_k: usize, target_layers: Vec<usize> },
}

/// Resolved ownership of draft tensors in the target checkpoint. External
/// dSpark (GLM Flash) is deliberately distinct from bundled dSpark (V4.x).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftOwnership {
    None,
    NativeMtp,
    BundledDspark,
    BundledDfly2,
}

impl DraftOwnership {
    pub fn selected(family: &str, speculator: &str) -> Self {
        match (family, speculator) {
            ("mimo_v2" | "qwen4" | "qwen4_moe" | "qwen3_5" | "step5" | "ling3" | "nemochonk", "mtp") => Self::NativeMtp,
            ("deepseek_v4" | "deepseek_v41" | "mistral_large4" | "minimax_m3" | "inkling2" | "inkling2_mini" | "ernie55_flash", "dspark") => Self::BundledDspark,
            ("hy4" | "hy4_flash", "dfly2") => Self::BundledDfly2,
            _ => Self::None,
        }
    }

    /// The checkpoint-native draft ownership supported by `family`, derived from
    /// [`Self::selected`] so file inventories and planners never drift on bundled draft modes.
    pub fn checkpoint_native(family: &str) -> Self {
        for mode in ["mtp", "dspark", "dfly2"] {
            let ownership = Self::selected(family, mode);
            if ownership.uses_checkpoint() {
                return ownership;
            }
        }
        Self::None
    }

    pub fn uses_checkpoint(self) -> bool { self != Self::None }

    pub fn includes(self, component: super::Component) -> bool {
        !matches!(component, super::Component::Speculator | super::Component::SpeculatorExpert)
            || self.uses_checkpoint()
    }
}

/// A large lookup table that stays in host memory (engram, n-gram memory, PLE).
#[derive(Debug, Clone, Serialize)]
pub struct MappedTableSpec {
    pub name: String,
    pub layers: Vec<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelSpec {
    pub family: &'static str,
    pub architecture: String,
    pub hidden: usize,
    pub vocab: usize,
    pub layers: Vec<LayerSpec>,
    pub moe: Option<MoeSpec>,
    pub speculator: Option<SpeculatorSpec>,
    pub tables: Vec<MappedTableSpec>,
    pub vision: bool,
    /// Free-form facts worth printing (compression schedule, hyper-connection width, ...).
    pub notes: Vec<String>,
}

impl ModelSpec {
    pub fn moe_layers(&self) -> usize {
        self.layers.iter().filter(|layer| layer.ffn == FfnKind::Moe).count()
    }
}

/// What a tensor is for. Families map names onto these.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Component {
    Embedding,
    LmHead,
    Norm,
    Attention,
    Indexer,
    Compressor,
    HyperConnection,
    /// Attention-residual block mixing (Kimi K3), not a hyper-connection.
    ResidualMix,
    Router,
    SharedExpert,
    RoutedExpert,
    /// Latent-MoE projections around the routed experts (down, norm, up).
    LatentProjection,
    DenseFfn,
    MappedTable,
    /// On-GPU projections that consume a mapped table (engram, PLE).
    TableProjection,
    Speculator,
    SpeculatorExpert,
    Vision,
    Audio,
    Other,
}

impl Component {
    pub fn label(self) -> &'static str {
        match self {
            Component::Embedding => "embedding",
            Component::LmHead => "lm_head",
            Component::Norm => "norm",
            Component::Attention => "attention",
            Component::Indexer => "indexer",
            Component::Compressor => "compressor",
            Component::HyperConnection => "hyper_connection",
            Component::ResidualMix => "residual_mix",
            Component::LatentProjection => "latent_projection",
            Component::Router => "router",
            Component::SharedExpert => "shared_expert",
            Component::RoutedExpert => "routed_expert",
            Component::DenseFfn => "dense_ffn",
            Component::MappedTable => "mapped_table",
            Component::TableProjection => "table_projection",
            Component::Speculator => "speculator",
            Component::SpeculatorExpert => "speculator_expert",
            Component::Vision => "vision",
            Component::Audio => "audio",
            Component::Other => "other",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TensorRole {
    pub component: Component,
    pub layer: Option<usize>,
    pub expert: Option<usize>,
}

impl TensorRole {
    pub fn new(component: Component) -> Self {
        Self { component, layer: None, expert: None }
    }
    pub fn layer(component: Component, layer: usize) -> Self {
        Self { component, layer: Some(layer), expert: None }
    }
    pub fn expert(component: Component, layer: usize, expert: usize) -> Self {
        Self { component, layer: Some(layer), expert: Some(expert) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_spec_validates_group_limited_routing() {
        let ling = MoeSpec {
            experts: 512,
            top_k: 8,
            intermediate: 1280,
            shared_experts: 1,
            shared_intermediate: 1280,
            scoring: "sigmoid".into(),
            routed_scaling: Some(2.5),
            groups: Some((8, 4)),
        };
        assert!(ling.validate_groups().is_ok());

        let ungrouped = MoeSpec { groups: None, ..ling.clone() };
        assert!(ungrouped.validate_groups().is_ok());

        let bad_div = MoeSpec { groups: Some((6, 4)), ..ling.clone() };
        assert!(bad_div.validate_groups().is_err());

        let bad_topk = MoeSpec { experts: 16, top_k: 5, groups: Some((8, 2)), ..ling };
        assert!(bad_topk.validate_groups().is_err());
    }
}


/// The launch description of a checkpoint: its family and the decoder layers
/// whose routed experts the Spark ranks serve.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct LaunchDescription {
    pub family: &'static str,
    pub model_type: String,
    /// First decoder layer with routed experts.
    pub first_expert_layer: usize,
    /// Last decoder layer the Spark ranks serve; `None` through the end
    /// (MTP/nextn layers included).
    pub last_expert_layer: Option<usize>,
}

impl LaunchDescription {
    /// `FAMILY MODEL_TYPE FIRST LAST` (LAST -1: through the end), as
    /// checkpoint-family.py prints it.
    pub fn line(&self) -> String {
        let last = self.last_expert_layer.map_or("-1".to_string(), |l| l.to_string());
        format!("{} {} {} {last}", self.family, self.model_type, self.first_expert_layer)
    }
}
