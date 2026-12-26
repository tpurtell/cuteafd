//! The launches of one step, as data (#1398). So far: the weights they name, which the weight set is built against.

/// A weight matrix that a row plane is multiplied with, in whatever form the package stores it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Matrix {
    // Kimi Delta Attention. `Q`, `K` and `V` are the projections in front of the short convolutions.
    Q,
    K,
    V,
    /// `f_proj`: the decay of the state.
    Decay,
    /// `g_proj` of a KDA layer: the gate of its output norm.
    OutGate,
    /// `b_proj`: one logit per head.
    Beta,
    // Gated sparse MLA.
    QA,
    KvA,
    QB,
    /// `g_proj` of an MLA layer: one logit per head.
    HeadGate,
    /// `o_proj` of a KDA layer, `dense` of an MLA layer.
    O,
    // The dense MLP of layers 0..4, the shared expert of the others.
    Gate,
    Up,
    Down,
}

/// A weight that a program takes as an operand, unencoded. Its region in the weight arena has T2's operand name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Weight {
    InputNorm(usize),
    PostNorm(usize),
    FinalNorm,
    /// FP32 `[32]`, once per card: the frequencies of the M-RoPE pairs.
    InvFreq,
    Router(usize),
    /// FP32.
    RouterBias(usize),
    // Kimi Delta Attention.
    /// `conv_w`: the three convolutions `q | k | v` in FP32, `[3 * width, 4]`.
    ConvW(usize),
    /// FP32.
    ALog(usize),
    /// FP32.
    DtBias(usize),
    ONorm(usize),
    // Gated sparse MLA.
    QNorm(usize),
    KvNorm(usize),
    /// `w_kc_t`: `w_kc` as `[heads, 512, 128]`.
    KeyUp(usize),
    /// `w_vc_t`: `w_vc` as `[heads, 128, 512]`.
    ValueUp(usize),
    /// `indexer.wq_b`, which the index producer multiplies itself.
    IndexQ(usize),
    /// `indexer.w_ikw`: `wk`, `weights_proj` and `wk_gate` one behind the other, `[288, 4096]`.
    IndexKw(usize),
    IndexNorm(usize),
    IndexNormBias(usize),
    /// `indexer.wk_gate_ape`.
    IndexApe(usize),
}
