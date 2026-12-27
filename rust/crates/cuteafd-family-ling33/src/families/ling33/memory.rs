//! Sizes of the buffers a step works on, from the model's own numbers.
use super::{layers::{Buf, Shape}, tables};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
use std::collections::{BTreeMap, BTreeSet};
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
            | Buf::OpenRows(_) | Buf::OpenSlots | Buf::LaunchRows | Buf::Weight(_) => return None,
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
        Buf::KdaQ => "kda_q",
        Buf::KdaK => "kda_k",
        Buf::KdaV => "kda_v",
        Buf::KdaDecay => "kda_decay",
        Buf::KdaGate => "kda_gate",
        Buf::KdaBeta => "kda_beta",
        Buf::KdaOut => "kda_out",
        Buf::QA => "q_a",
        Buf::KvA => "kv_a",
        Buf::QueryResidual => "query_residual",
        Buf::QueryRaw => "query_raw",
        Buf::Query => "query",
        Buf::IndexFp8 => "index_fp8",
        Buf::IndexWeights => "index_weights",
        Buf::Pools => "pools",
        Buf::Indices => "indices",
        Buf::Lengths => "lengths",
        Buf::Attention => "attention",
        Buf::GateLogits => "gate_logits",
        Buf::Values => "values",
        Buf::Gate => "gate",
        Buf::Up => "up",
        Buf::Activated => "activated",
        Buf::RouterLogits => "router_logits",
        Buf::Half => "half",
        Buf::PoolLogical | Buf::WireScales | Buf::Scratch | Buf::TopkScratch | Buf::KdaState(_)
            | Buf::KdaConv(_) | Buf::KdaReplay(_) | Buf::Tails(_) | Buf::IndexReplay(_) | Buf::Records(_) | Buf::IndexKeys(_)
            | Buf::OpenRows(_) | Buf::OpenSlots | Buf::LaunchRows | Buf::Weight(_) => return None,
    })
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

/// The arena of a buffer and its name in there. None for weights, states, records, index keys, open pages and scratch, which are
/// found by layer or program.
pub fn place(buf: Buf) -> Option<(Arena, &'static str)> {
    // The exponents lie in the rows of the values.
    let name = field(if buf == Buf::WireScales { Buf::Wire } else { buf })?;
    Some((if buf.outlives_part() || UPLOADED.contains(&buf) { Arena::Wave } else { Arena::Step }, name))
}

/// What sizes the step buffers of a deployment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Extent {
    pub decode_rows: usize,
    pub prefill_rows: usize,
    /// Rows whose logits a step or unit keeps.
    pub logit_rows: usize,
    pub sequences: usize,
    /// Tokens a sequence may have.
    pub context: usize,
}

/// One of a GPU's arenas: the shared one, the decode step's, or that of a prefill unit in flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Space { Step, Decode, Unit }

/// Every buffer the engine uses in `space` on GPU `gpu`, with exactly the bytes its rows and tables take. `bufs`: the
/// operands of the launches on that GPU.
pub fn wanted(cfg: &Ling33Config, bufs: &BTreeSet<Buf>, gpus: usize, gpu: usize, extent: &Extent, space: Space)
    -> Result<BTreeMap<&'static str, usize>> {
    // A decode step has a table per row, a prefill unit one per sequence.
    let (rows, tables) = match space {
        Space::Step => (extent.decode_rows.max(extent.prefill_rows), 0),
        Space::Decode => (extent.decode_rows, extent.decode_rows),
        Space::Unit => (extent.prefill_rows, extent.sequences),
    };
    let widest = tables::widest(extent.context);
    let mut out = BTreeMap::new();
    let mut add = |name: &'static str, bytes: usize| {
        // Two operands under one name would write over each other.
        ensure!(out.insert(name, bytes).is_none(), "two buffers of a Ling-3.3 step are called {name}");
        Ok(())
    };
    for &buf in bufs.iter().filter(|&&buf| buf != Buf::WireScales) {
        let Some((arena, name)) = place(buf) else { continue };
        if (arena == Arena::Step) != (space == Space::Step) { continue; }
        add(name, match buf {
            Buf::PageTable => tables * widest.0 * 4,
            // An index page for every four record pages, as the plan counts them: a column more than the complete blocks
            // need when the context ends inside a page, and one for a sequence without a complete block.
            Buf::PoolTable => tables * widest.0.div_ceil(4) * 4,
            _ => rows * row_bytes(cfg, buf, gpus).with_context(|| format!("{buf:?} has no rows"))?,
        })?;
    }
    // What the engine finds by name and not as an operand.
    match space {
        Space::Step => {
            if gpus == 2 { add("reduction", rows * cfg.hidden * 4)?; }
            if gpu == 0 { add("logits", extent.logit_rows * cfg.vocab * 4)?; }
        }
        Space::Decode | Space::Unit => {
            if gpu == 0 {
                add("ids", rows * 4)?;
                add("select", rows * 8)?;
            }
            if space == Space::Decode {
                add("step_header", 256)?;
                add("tables", 3 * extent.sequences * 4)?;
            }
        }
    }
    Ok(out)
}

/// What the plan has and the engine leaves alone (#1394): each goes from here when the loader drops it.
pub fn spare(name: &str, gpus: usize, gpu: usize, space: Space) -> bool {
    match name {
        "step_header" => space == Space::Unit,
        "ids" | "select" => gpu > 0,
        _ => false,
    }
}

/// Refuses a planned arena that is not exactly what the engine uses: a buffer of another size under the right name would
/// be bound without a word, and so would one whose name means something else to the plan.
pub fn check(planned: &WeightArenaLayout, wanted: &BTreeMap<&'static str, usize>, spare: impl Fn(&str) -> bool) -> Result<()> {
    let id = planned.id();
    for (name, &bytes) in wanted {
        let found = planned.view(name).with_context(|| format!("{id} has no buffer {name}"))?.bytes();
        ensure!(found == bytes, "{id}: {name} has {found} bytes in the plan, Ling-3.3's rows take {bytes}");
    }
    for (name, _) in planned.views() {
        ensure!(wanted.contains_key(name.as_str()) || spare(name), "{id}: nothing of Ling-3.3 uses the planned {name}");
    }
    Ok(())
}

/// The first byte of `buf` for a launch over `shape`. A program numbers its rows from 0, so a launch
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
    fn every_buffer_has_a_place_of_its_own() {
        assert_eq!([Buf::KdaQ, Buf::KdaK, Buf::KdaV].map(place), ["kda_q", "kda_k", "kda_v"].map(|name| Some((Arena::Step, name))));
        assert_eq!((place(Buf::Hidden), place(Buf::WireScales), place(Buf::PoolTable), place(Buf::Scratch)),
            (Some((Arena::Wave, "hidden")), Some((Arena::Wave, "wire")), Some((Arena::Wave, "pool_table")), None));
        // The KDA layer's gate and the MLP's are two buffers of different sizes.
        assert_eq!((place(Buf::KdaGate), place(Buf::Gate)), (Some((Arena::Step, "kda_gate")), Some((Arena::Step, "gate"))));
    }
}
