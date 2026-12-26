//! Sizes of the buffers a step works on, from the model's own numbers.
use super::layers::{Buf, Shape};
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

/// The arena that holds a row plane or table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arena {
    /// One for decode and one per prefill unit in flight: uploaded tables, and what is read again after other units ran.
    Wave,
    /// Shared by decode and all units.
    Step,
}

/// Tables the host writes for every step.
pub const UPLOADED: [Buf; 9] = [Buf::Positions3d, Buf::SeqPositions, Buf::KvSlots, Buf::PoolSlots, Buf::KdaSlots, Buf::SeqFirst,
    Buf::PageTable, Buf::PoolTable, Buf::PoolLengths];

/// The arena of a buffer and its name in there. None for weights, states, records, index keys and scratch, which are found by
/// layer or program.
pub fn place(buf: Buf) -> Option<(Arena, &'static str)> {
    let name = match buf {
        Buf::WireScales => field(Buf::Wire)?,
        _ if kda_input(buf).is_some() => KDA_INPUTS,
        _ => field(buf)?,
    };
    Some((if buf.outlives_part() || UPLOADED.contains(&buf) { Arena::Wave } else { Arena::Step }, name))
}

/// Where `buf` starts in the place it shares with others, whose planes hold `rows` rows each.
pub fn inner(cfg: &Ling33Config, buf: Buf, gpus: usize, rows: usize) -> usize {
    kda_input(buf).map_or(0, |third| third * rows * row_bytes(cfg, buf, gpus).expect("a row plane"))
}

/// The first byte of `buf` for a launch over `shape`, from [`inner`] on. A program numbers its rows from 0, so a launch
/// for the second sequence of a prefill unit starts at that sequence's rows, and at its tables.
pub fn offset(cfg: &Ling33Config, buf: Buf, shape: &Shape, gpus: usize) -> usize {
    match buf {
        Buf::PageTable => shape.pages.offset * 4,
        Buf::PoolTable => shape.pools.offset * 4,
        // The exponents lie behind the values of each row.
        Buf::WireScales => cfg.hidden + offset(cfg, Buf::Wire, shape, gpus),
        _ => row_bytes(cfg, buf, gpus).map_or(0, |bytes| shape.first * bytes),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::ling33::layers::{Kernel, Op, Schedule, Table};
    use cuteafd_loader_ling33::families::ling33::testing::official_config;
    use std::collections::BTreeMap;

    #[test]
    fn a_launch_for_the_second_sequence_starts_at_its_rows_and_tables() {
        let cfg = Ling33Config::from_hf(&official_config()).unwrap();
        let schedule = Schedule::new(&cfg, 1, &[]);
        let shape = Shape { first: 90, rows: 33, spec: false, pages: Table { offset: 2, width: 1, stride: 0 }, pools: Table { offset: 5, width: 4, stride: 0 } };
        let starts = |wanted: Kernel| schedule.ops.iter().find_map(|op| match op {
            Op::Program { kernel, pointers, .. } if *kernel == wanted =>
                Some(pointers.iter().map(|&(name, buf)| (name, offset(&cfg, buf, &shape, 1))).collect::<BTreeMap<_, _>>()),
            _ => None }).unwrap();
        // Keys and scratch are no rows of the step: they start at 0.
        assert_eq!(starts(Kernel::IndexTopk), BTreeMap::from([("q_fp8", 90 * 4096), ("weights", 90 * 128), ("index_k_cache", 0),
            ("page_table", 20), ("cache_lengths", 360), ("output_indices", 90 * 2048), ("scratch", 0)]));
        assert_eq!(starts(Kernel::IndexExpand), BTreeMap::from([("positions", 720), ("pools", 90 * 2048), ("pool_logical", 0),
            ("page_table", 8), ("indices", 90 * 8448), ("lengths", 360)]));
    }

    #[test]
    fn the_inputs_of_a_kda_layer_share_one_place() {
        let cfg = Ling33Config::from_hf(&official_config()).unwrap();
        for buf in [Buf::KdaQ, Buf::KdaK, Buf::KdaV] { assert_eq!(place(buf), Some((Arena::Step, KDA_INPUTS))); }
        assert_eq!([Buf::KdaQ, Buf::KdaK, Buf::KdaV].map(|buf| inner(&cfg, buf, 1, 4096)), [0, 4096 * 16384, 2 * 4096 * 16384]);
        assert_eq!(inner(&cfg, Buf::KdaV, 2, 128), 2 * 128 * 8192);
        assert_eq!((place(Buf::Hidden), place(Buf::WireScales), place(Buf::PoolTable), place(Buf::Scratch)),
            (Some((Arena::Wave, "hidden")), Some((Arena::Wave, "wire")), Some((Arena::Wave, "pool_table")), None));
    }
}
