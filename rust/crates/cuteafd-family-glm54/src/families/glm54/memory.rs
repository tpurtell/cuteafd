//! Where the operands of a launch lie: the name of a buffer in the planner's layout, and the first byte a launch
//! reads or writes in it.
use super::schedule::{Buf, Shape};
use cuteafd_loader_glm54::families::glm54::GlmLoopConfig;

/// The arena that holds a buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arena {
    /// One for decode and one per prefill unit in flight: uploaded tables, and what is read again after other units ran.
    Wave,
    /// Shared by decode and all units. `axes` and `row_index` are written once at startup and by no launch.
    Step,
}

/// The arena of a buffer and its name in there. None for weights, records, index keys, the 1D RoPE table and
/// scratch, which are found by bank, layer or program.
pub fn field(buf: Buf) -> Option<(Arena, String)> {
    let name = match buf {
        Buf::Axes => "axes",
        Buf::RowIndex => "row_index",
        Buf::Positions => "positions",
        Buf::RopePositions => "rope_positions",
        Buf::HistorySlots => "history_slots",
        Buf::WindowSlots => "window_slots",
        Buf::PageTable => "page_table",
        Buf::CacheLengths => "cache_lengths",
        Buf::TopkLengths => "topk_lengths",
        Buf::WindowTable => "window_table",
        Buf::CosSinRows => "cos_sin_rows",
        Buf::Hidden => "hidden",
        Buf::CycleInput => "cycle_input",
        Buf::Beta => "beta",
        Buf::LoopRows(n) => return Some((Arena::Wave, format!("loop_rows.{n}"))),
        Buf::LoopLengths(n) => return Some((Arena::Wave, format!("loop_lengths.{n}"))),
        Buf::Topk => "topk",
        Buf::Input => "input",
        Buf::Delta => "delta",
        Buf::Stage => "stage",
        Buf::RankRows => "rank_rows",
        Buf::QueryResidual => "query_residual",
        Buf::Query => "query",
        Buf::IndexQuery => "index_query",
        Buf::IndexKw => "index_kw",
        Buf::IndexFp8 => "index_fp8",
        Buf::IndexWeights => "index_weights",
        Buf::Attention => "attention",
        Buf::Values => "values",
        Buf::Gate => "gate",
        Buf::Up => "up",
        Buf::Activated => "activated",
        Buf::RouterLogits => "router_logits",
        Buf::RouteIds => "route_ids",
        Buf::RouteWeights => "route_weights",
        Buf::Wire | Buf::WireScales => "wire",
        Buf::Shared => "shared",
        Buf::CosSin | Buf::Scratch | Buf::TopkScratch | Buf::Records(_) | Buf::IndexKeys(_) | Buf::Weight(_) => return None,
    };
    let arena = match buf {
        Buf::Positions | Buf::RopePositions | Buf::HistorySlots | Buf::WindowSlots | Buf::PageTable | Buf::CacheLengths
            | Buf::TopkLengths | Buf::WindowTable => Arena::Wave,
        _ if buf.outlives_part() => Arena::Wave,
        _ => Arena::Step,
    };
    Some((arena, name.to_owned()))
}

/// Bytes of one row, on one GPU. None for tables and for buffers without rows.
pub fn row_bytes(cfg: &GlmLoopConfig, buf: Buf) -> Option<usize> {
    let latent = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    let inter = cfg.dense_intermediate.max(cfg.moe_intermediate * cfg.shared_experts);
    Some(match buf {
        Buf::Positions | Buf::HistorySlots | Buf::WindowSlots | Buf::RowIndex => 8,
        Buf::RopePositions => 12,
        Buf::CacheLengths | Buf::TopkLengths | Buf::LoopLengths(_) => 4,
        Buf::CosSinRows => cfg.qk_rope_head_dim * 4,
        Buf::Hidden | Buf::Input | Buf::Delta | Buf::Shared | Buf::CycleInput => cfg.hidden * 2,
        Buf::Beta => 2,
        Buf::Topk => cfg.index_topk * 4,
        Buf::LoopRows(_) => (cfg.index_topk + cfg.loops.window) * 4,
        Buf::Stage => (cfg.heads * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim)).max(cfg.q_lora_rank).max(latent) * 2,
        Buf::RankRows => (cfg.q_lora_rank + latent) * 2,
        Buf::QueryResidual => cfg.q_lora_rank * 2,
        Buf::Query => cfg.heads * latent * 2,
        Buf::IndexQuery => cfg.index_heads * cfg.index_head_dim * 2,
        Buf::IndexKw => (cfg.index_head_dim + cfg.index_heads) * 2,
        Buf::IndexFp8 => cfg.index_heads * cfg.index_head_dim,
        Buf::IndexWeights => cfg.index_heads * 4,
        Buf::Attention => cfg.heads * cfg.kv_lora_rank * 2,
        Buf::Values => cfg.heads * cfg.v_head_dim * 2,
        Buf::Gate | Buf::Up | Buf::Activated => inter * 2,
        Buf::RouterLogits => cfg.experts * 4,
        Buf::RouteIds | Buf::RouteWeights => cfg.topk * 4,
        Buf::Wire | Buf::WireScales => cfg.hidden + cfg.hidden / 32,
        Buf::CosSin | Buf::Axes | Buf::PageTable | Buf::WindowTable | Buf::Scratch | Buf::TopkScratch
            | Buf::Records(_) | Buf::IndexKeys(_) | Buf::Weight(_) => return None,
    })
}

/// The first byte of `buf` for a launch over `shape`. A program numbers its rows from 0, so a launch for the second
/// sequence of a prefill unit starts at that sequence's rows, and at its table.
pub fn offset(cfg: &GlmLoopConfig, buf: Buf, shape: &Shape) -> usize {
    match buf {
        Buf::PageTable => shape.history.offset * 4,
        Buf::WindowTable => shape.window.offset * 4,
        Buf::WireScales => cfg.hidden + offset(cfg, Buf::Wire, shape),
        _ => row_bytes(cfg, buf).map_or(0, |bytes| shape.first * bytes),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::glm54::schedule::{Kernel, Op, Schedule, Table};
    use cuteafd_loader_glm54::families::glm54::{testing, LayerPlan};
    use std::collections::{BTreeMap, BTreeSet};

    fn cfg() -> GlmLoopConfig { GlmLoopConfig::from_hf(&testing::config()).unwrap() }

    #[test]
    fn a_launch_for_the_second_sequence_starts_at_its_rows_and_tables() {
        let cfg = cfg();
        let schedule = Schedule::new(&cfg, &LayerPlan::new(&cfg), &[]);
        let shape = Shape { first: 90, rows: 33, history: Table { offset: 2, width: 1, stride: 0 }, window: Table { offset: 5, width: 4, stride: 0 } };
        let starts = |wanted: Kernel| schedule.ops.iter().find_map(|op| match op {
            Op::Program { kernel, pointers, .. } if *kernel == wanted =>
                Some(pointers.iter().map(|&(name, buf)| (name, offset(&cfg, buf, &shape))).collect::<BTreeMap<_, _>>()),
            _ => None }).unwrap();
        // Keys and scratch are no rows of the step: they start at 0.
        assert_eq!(starts(Kernel::IndexTopk), BTreeMap::from([("q_fp8", 90 * 4096), ("weights", 90 * 128), ("index_k_cache", 0),
            ("page_table", 8), ("cache_lengths", 360), ("output_indices", 90 * 8192), ("scratch", 0)]));
        assert_eq!(starts(Kernel::LoopIndices), BTreeMap::from([("topk", 90 * 8192), ("topk_lengths", 360), ("positions", 720),
            ("window_pages", 20), ("indices", 90 * 8704), ("lengths", 360)]));
    }

    /// Two buffers in one place would overwrite each other, and a program must find each of its operands.
    #[test]
    fn every_operand_has_a_place_of_its_own() {
        let cfg = cfg();
        let schedule = Schedule::new(&cfg, &LayerPlan::new(&cfg), &[]);
        let mut places = BTreeMap::new();
        for op in &schedule.ops {
            let Op::Program { pointers, .. } = op else { continue };
            for &(_, buf) in pointers {
                let known = matches!(buf, Buf::CosSin | Buf::Scratch | Buf::TopkScratch | Buf::Records(_) | Buf::IndexKeys(_) | Buf::Weight(_));
                assert_eq!(field(buf).is_none(), known, "{buf:?}");
                // The exponents lie inside the rows of `Wire`.
                if buf == Buf::WireScales { continue; }
                if let Some((_, name)) = field(buf) { places.insert(buf, name); }
            }
        }
        assert_eq!(places.values().collect::<BTreeSet<_>>().len(), places.len());
        assert_eq!(places.keys().filter(|buf| matches!(buf, Buf::LoopRows(_))).count(), 7);
    }
}
