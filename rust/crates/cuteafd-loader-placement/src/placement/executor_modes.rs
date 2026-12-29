//! Per-family executor mode sets (`ExecutorModes`), centralized as pure data
//! so Layer-1 placement/plan code can look up executor capabilities by family
//! ID without depending on any family crate.
use super::{AttentionPlacement, ExecutorModes, ExpertHome, FfnMode, LayerMode};

const WHOLE0: LayerMode = LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner };
const WHOLE1: LayerMode = LayerMode::Whole { gpu: 1, ffn: FfnMode::Owner };
const WHOLE0_SPLIT: LayerMode = LayerMode::Whole { gpu: 0, ffn: FfnMode::Split };
const WHOLE1_SPLIT: LayerMode = LayerMode::Whole { gpu: 1, ffn: FfnMode::Split };

/// V4 Flash/Pro: every layer head-split on two GPUs, or whole on GPU0; under
/// `context` the C4 layers token-split their compressed records (#58; C128,
/// window rings and carry stay replicated).
pub const DEEPSEEK_V4: ExecutorModes = ExecutorModes {
    family: "deepseek_v4",
    modes: &[LayerMode::HeadSplit, LayerMode::ContextSplit, WHOLE0],
    draft_experts: &[],
    hops: false,
    attention: AttentionPlacement::Context,
};

/// V4.1: layer ranges, layers 0-19 / 20-39 whole on each GPU with one boundary
/// hop (`DirectInputHop`) and the owner-reduce FFN; direct-input storage is V4.1-only today.
pub const DEEPSEEK_V41: ExecutorModes = ExecutorModes {
    family: "deepseek_v41",
    modes: &[WHOLE0, WHOLE1],
    draft_experts: &[],
    hops: true,
    attention: AttentionPlacement::Layers,
};

pub const ERGO: ExecutorModes = ExecutorModes {
    family: "ergo",
    modes: &[LayerMode::HeadSplit, WHOLE0],
    draft_experts: &[],
    hops: false,
    attention: AttentionPlacement::Heads,
};

/// GLM 5.3: every layer split over two GPUs, by heads or by context, or whole-owned with split FFN.
pub const GLM5: ExecutorModes = ExecutorModes {
    family: "glm5",
    modes: &[LayerMode::HeadSplit, LayerMode::ContextSplit, WHOLE0, WHOLE0_SPLIT, WHOLE1_SPLIT],
    draft_experts: &[],
    hops: true,
    attention: AttentionPlacement::Context,
};

/// GLM-5.4: two GPUs hold every other page of the context, one GPU holds everything.
pub const GLM54: ExecutorModes = ExecutorModes {
    family: "glm54",
    modes: &[LayerMode::ContextSplit, WHOLE0],
    draft_experts: &[],
    hops: true,
    attention: AttentionPlacement::Context,
};

/// GLM 5.3 Flash: every layer split over two GPUs, by heads or context, or whole-owned with split FFN.
pub const GLM5_FLASH: ExecutorModes = ExecutorModes {
    family: "glm5_flash",
    modes: &[LayerMode::HeadSplit, LayerMode::ContextSplit, WHOLE0, WHOLE0_SPLIT, WHOLE1_SPLIT],
    draft_experts: &[],
    hops: true,
    attention: AttentionPlacement::Context,
};

/// MiMo: `attach_peer` requires every layer split.
pub const MIMO_V2: ExecutorModes = ExecutorModes {
    family: "mimo_v2",
    modes: &[LayerMode::HeadSplit, WHOLE0],
    draft_experts: &[],
    hops: false,
    attention: AttentionPlacement::Heads,
};

/// Qwen: qualified whole-width contiguous layer ranges on a Spark-free pair.
pub const QWEN4: ExecutorModes = ExecutorModes {
    family: "qwen4",
    modes: &[WHOLE0, WHOLE1],
    draft_experts: &[],
    hops: true,
    attention: AttentionPlacement::Layers,
};

/// Qwen4 MoE: whole-width contiguous layer ranges on GPU0/GPU1 with boundary and exit residual hops,
/// or explicit head-split (`ATTENTION_PLACEMENT=heads`, #1595).
pub const QWEN4_MOE: ExecutorModes = ExecutorModes {
    family: "qwen4_moe",
    modes: &[WHOLE0, WHOLE1, LayerMode::HeadSplit],
    draft_experts: &[ExpertHome::RtxWhole { gpu: 0 }],
    hops: true,
    attention: AttentionPlacement::Layers,
};

pub const QWEN3_5: ExecutorModes = ExecutorModes {
    family: "qwen3_5",
    modes: &[WHOLE0, WHOLE1],
    draft_experts: &[],
    hops: true,
    attention: AttentionPlacement::Layers,
};

/// Kimi: TP2 KDA, whole-owned or context-split MLA and split dense/shared FFNs.
pub const KIMI_K3: ExecutorModes = ExecutorModes {
    family: "kimi_k3",
    modes: &[LayerMode::HeadSplit, WHOLE0_SPLIT, WHOLE1_SPLIT, LayerMode::ContextSplit],
    draft_experts: &[],
    hops: true,
    attention: AttentionPlacement::Layers,
};

/// Step-5: SWA head-split on a pair, alternating whole-owned CSA layers; one GPU owns every layer.
pub const STEP5: ExecutorModes = ExecutorModes {
    family: "step5",
    modes: &[WHOLE0, WHOLE1, LayerMode::HeadSplit],
    draft_experts: &[],
    hops: true,
    attention: AttentionPlacement::Layers,
};

pub const MUSE_SPARK: ExecutorModes = ExecutorModes {
    family: "muse_spark",
    modes: &[LayerMode::HeadSplit, WHOLE0],
    draft_experts: &[],
    hops: false,
    attention: AttentionPlacement::Heads,
};

pub const MINIMAX_M3: ExecutorModes = ExecutorModes {
    family: "minimax_m3",
    modes: &[WHOLE0, WHOLE1, WHOLE0_SPLIT, WHOLE1_SPLIT],
    draft_experts: &[],
    hops: true,
    attention: AttentionPlacement::Layers,
};

pub const INKLING2: ExecutorModes = ExecutorModes {
    family: "inkling2",
    modes: &[LayerMode::HeadSplit, LayerMode::ContextSplit, WHOLE0, WHOLE1],
    draft_experts: &[],
    hops: true,
    attention: AttentionPlacement::Heads,
};

pub const INKLING2_MINI: ExecutorModes = ExecutorModes {
    family: "inkling2_mini",
    modes: &[WHOLE0],
    draft_experts: &[],
    hops: false,
    attention: AttentionPlacement::Heads,
};

pub const HY4_FLASH: ExecutorModes = ExecutorModes {
    family: "hy4_flash",
    modes: &[LayerMode::HeadSplit, LayerMode::ContextSplit, WHOLE0, WHOLE1],
    draft_experts: &[],
    hops: true,
    attention: AttentionPlacement::Context,
};

/// Hy4 splits every layer on two GPUs. Both ranks execute every attention
/// and FFN, with no whole-layer handoff after the entry broadcast.
pub const HY4: ExecutorModes = ExecutorModes {
    family: "hy4",
    modes: &[LayerMode::HeadSplit, LayerMode::ContextSplit, WHOLE0],
    draft_experts: &[],
    hops: false,
    attention: AttentionPlacement::Context,
};

/// ERNIE keeps MLA projections on the layer owner; HCA splits heads.
pub const ERNIE55_FLASH: ExecutorModes = ExecutorModes {
    family: "ernie55_flash",
    modes: &[WHOLE0, LayerMode::HeadSplit, LayerMode::ContextSplit, WHOLE0_SPLIT, WHOLE1_SPLIT],
    draft_experts: &[],
    hops: true,
    attention: AttentionPlacement::Layers,
};

pub const LFM3: ExecutorModes = ExecutorModes {
    family: "lfm3",
    modes: &[WHOLE0, LayerMode::HeadSplit],
    draft_experts: &[],
    hops: false,
    attention: AttentionPlacement::Heads,
};

pub const LING3: ExecutorModes = ExecutorModes {
    family: "ling3",
    modes: &[WHOLE0, LayerMode::HeadSplit, WHOLE0_SPLIT, WHOLE1_SPLIT],
    draft_experts: &[ExpertHome::RtxWhole { gpu: 0 }, ExpertHome::RtxWhole { gpu: 1 }],
    hops: true,
    attention: AttentionPlacement::Layers,
};

/// Ling-3.3-flash: 1 RTX owns every layer; 2 RTX splits KDA heads and dense/shared FFNs while
/// alternating whole sparse-MLA owners across the two cards.
pub const LING33: ExecutorModes = ExecutorModes {
    family: "ling33",
    modes: &[WHOLE0, LayerMode::HeadSplit, WHOLE0_SPLIT, WHOLE1_SPLIT],
    draft_experts: &[],
    hops: true,
    attention: AttentionPlacement::Layers,
};

/// NemoChonk: 1 RTX keeps every block on GPU 0; 2 RTX splits GDP heads and
/// dense/shared FFNs while assigning each DSA block whole to an alternating GPU owner.
pub const NEMOCHONK: ExecutorModes = ExecutorModes {
    family: "nemochonk",
    modes: &[WHOLE0, LayerMode::HeadSplit, WHOLE0_SPLIT, WHOLE1_SPLIT],
    draft_experts: &[ExpertHome::RtxWhole { gpu: 0 }, ExpertHome::RtxWhole { gpu: 1 }],
    hops: true,
    attention: AttentionPlacement::Layers,
};

/// Every serving family's executor set, for lookups by family name.
pub const EXECUTORS: [ExecutorModes; 24] = [
    DEEPSEEK_V4,
    DEEPSEEK_V41,
    ERGO,
    GLM5,
    GLM5_FLASH,
    GLM54,
    MIMO_V2,
    QWEN4,
    QWEN4_MOE,
    QWEN3_5,
    KIMI_K3,
    STEP5,
    ExecutorModes { family: "muse_glimmer", ..LFM3 },
    MUSE_SPARK,
    MINIMAX_M3,
    INKLING2,
    INKLING2_MINI,
    HY4_FLASH,
    HY4,
    ERNIE55_FLASH,
    LFM3,
    LING3,
    LING33,
    NEMOCHONK,
];

pub fn executor(family: &str) -> Option<ExecutorModes> {
    EXECUTORS.into_iter().find(|e| e.family == family)
}
