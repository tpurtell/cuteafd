//! Sizes of the buffers a step works on, from the model's own numbers.
use super::layers::Buf;
use cuteafd_ffi::ling33::{ATTENDED_RECORDS, SELECTED_BLOCKS};
use cuteafd_loader_ling33::families::ling33::Ling33Config;

/// Bytes of one row of `buf` on one of `gpus` GPUs. `None` for what is no row plane: tables, state, records, weights
/// and scratch, and the exponents inside `Wire`.
pub fn row_bytes(cfg: &Ling33Config, buf: Buf, gpus: usize) -> Option<usize> {
    let (hidden, kda) = (cfg.hidden * 2, cfg.kda_width() / gpus * 2);
    // An MLA layer is whole on its GPU.
    let heads = cfg.heads;
    let inter = cfg.dense_intermediate.max(cfg.shared_intermediate) / gpus * 2;
    Some(match buf {
        Buf::Positions3d => 3 * 8,
        Buf::SeqPositions | Buf::KvSlots | Buf::PoolSlots => 8,
        Buf::KdaSlots | Buf::SeqFirst | Buf::PoolLengths | Buf::Lengths => 4,
        Buf::Hidden | Buf::Input | Buf::Delta | Buf::Shared | Buf::Half => hidden,
        Buf::RouteIds | Buf::RouteWeights => cfg.topk * 4,
        // FP8 values and one exponent per 32 of them.
        Buf::Wire => cfg.hidden + cfg.hidden / 32,
        Buf::KdaQ | Buf::KdaK | Buf::KdaV | Buf::KdaDecay | Buf::KdaGate | Buf::KdaOut => kda,
        Buf::KdaBeta => cfg.heads / gpus * 2,
        Buf::QA | Buf::QueryResidual => cfg.q_lora_rank * 2,
        Buf::KvA => (cfg.kv_lora_rank + cfg.qk_rope_dim) * 2,
        Buf::QueryRaw => heads * (cfg.qk_nope_dim + cfg.qk_rope_dim) * 2,
        Buf::Query => heads * (cfg.kv_lora_rank + cfg.qk_rope_dim) * 2,
        Buf::IndexFp8 => cfg.index_heads * cfg.index_head_dim,
        Buf::IndexWeights => cfg.index_heads * 4,
        Buf::Pools => SELECTED_BLOCKS * 4,
        Buf::Indices => ATTENDED_RECORDS * 4,
        Buf::Attention => heads * cfg.kv_lora_rank * 2,
        Buf::GateLogits => heads * 2,
        Buf::Values => heads * cfg.v_head_dim * 2,
        Buf::Gate | Buf::Up | Buf::Activated => inter,
        Buf::RouterLogits => cfg.experts * 4,
        Buf::PageTable | Buf::PoolTable | Buf::PoolLogical | Buf::WireScales | Buf::Scratch | Buf::TopkScratch | Buf::KdaState(_)
            | Buf::KdaConv(_) | Buf::KdaReplay(_) | Buf::Tails(_) | Buf::IndexReplay(_) | Buf::Records(_) | Buf::IndexKeys(_)
            | Buf::Weight(_) => return None,
    })
}

/// The plan's name of a row plane or table, as the step arenas of `cuteafd-loader-ling33` list it.
pub fn field(buf: Buf) -> Option<&'static str> {
    Some(match buf {
        Buf::Positions3d => "positions_3d",
        Buf::SeqPositions => "seq_positions",
        Buf::KvSlots => "kv_slots",
        Buf::PoolSlots => "pool_slots",
        Buf::KdaSlots => "kda_slots",
        Buf::SeqFirst => "seq_first",
        Buf::PageTable => "page_table",
        Buf::PoolTable => "pool_table",
        Buf::PoolLengths => "pool_lengths",
        Buf::Hidden => "hidden",
        Buf::Input => "input",
        Buf::Delta => "delta",
        Buf::Shared => "shared",
        Buf::RouteIds => "route_ids",
        Buf::RouteWeights => "route_weights",
        Buf::Wire => "wire",
        Buf::KdaDecay => "decay",
        Buf::KdaGate => "gate",
        Buf::KdaBeta => "beta",
        Buf::KdaOut => "kda_out",
        Buf::QA => "q_a",
        Buf::KvA => "kv_a",
        Buf::QueryResidual => "q_resid",
        Buf::QueryRaw => "q_raw",
        Buf::Query => "query",
        Buf::IndexFp8 => "index_fp8",
        Buf::IndexWeights => "index_weights",
        Buf::Pools => "pools",
        Buf::Indices => "indices",
        Buf::Lengths => "lengths",
        Buf::Attention => "attention",
        Buf::GateLogits => "g_logits",
        Buf::Values => "values",
        Buf::Gate => "ffn_gate",
        Buf::Up => "ffn_up",
        Buf::Activated => "activated",
        Buf::RouterLogits => "router_logits",
        Buf::Half => "half",
        Buf::KdaQ | Buf::KdaK | Buf::KdaV | Buf::PoolLogical | Buf::WireScales | Buf::Scratch | Buf::TopkScratch | Buf::KdaState(_)
            | Buf::KdaConv(_) | Buf::KdaReplay(_) | Buf::Tails(_) | Buf::IndexReplay(_) | Buf::Records(_) | Buf::IndexKeys(_)
            | Buf::Weight(_) => return None,
    })
}

/// The three planes in front of a KDA layer's convolutions lie one behind the other in the plan's `kda_qkv`, each for all rows.
pub const KDA_INPUTS: &str = "kda_qkv";

/// Which third of [`KDA_INPUTS`] `buf` is.
pub fn kda_input(buf: Buf) -> Option<usize> {
    match buf { Buf::KdaQ => Some(0), Buf::KdaK => Some(1), Buf::KdaV => Some(2), _ => None }
}
