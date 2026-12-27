//! The buffers of a decode step and of a prefill unit on one card, by the names the engine binds them under.
//!
//! Units in flight interleave on one stream: while one waits for its experts, another runs. What a unit still reads
//! after such a wait lies in a **wave** arena of its own. Everything else is written and read within one layer and
//! lies in the **step** arena, which decode and all units share.
use super::{window::PAGE_ROWS, GlmLoopConfig, LayerPlan, TopK, WindowPages};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
use std::ops::Range;

/// Rows of a prefill unit that one launch of the LM head takes at most.
pub const PREFILL_LOGIT_ROWS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepShape {
    pub gpus: usize,
    pub gpu: usize,
    /// Most rows of one decode or verify step: 64 or 128.
    pub decode_rows: usize,
    /// Rows of one prefill unit.
    pub prefill_rows: usize,
    /// Prefill units in flight.
    pub waves: usize,
    /// Most tokens of one sequence.
    pub context: usize,
    /// Most sequences in a step or unit.
    pub sequences: usize,
}

/// Who runs in a wave arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wave {
    Decode,
    Prefill { slot: usize },
}

impl std::fmt::Display for Wave {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Decode => f.write_str("decode"),
            Self::Prefill { slot } => write!(f, "prefill.{slot}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepLayout {
    /// Buffers that live within one layer. Sized for the larger of a decode step and a prefill unit.
    pub step: WeightArenaLayout,
    /// One arena for decode, then one per prefill unit in flight.
    pub waves: Vec<(Wave, WeightArenaLayout)>,
    /// The pinned host copy of each wave's uploaded tables, in the same order and under the same names.
    pub uploads: Vec<(Wave, WeightArenaLayout)>,
}

type Fields = Vec<(String, usize)>;

/// The logical layers whose joined index list the second cycle reads again, in order: `loop_rows.<n>` is of the `n`-th.
pub fn joined_anchors(plan: &LayerPlan) -> Vec<usize> {
    let mut anchors: Vec<usize> = plan.layers.iter().filter_map(|layer| match (layer.kv, layer.topk) {
        (super::KvBank::Window { .. }, TopK::From { logical }) => Some(logical),
        _ => None,
    }).collect();
    anchors.sort_unstable();
    anchors.dedup();
    anchors
}

impl StepShape {
    fn check(&self) -> Result<()> {
        ensure!(matches!(self.gpus, 1 | 2) && self.gpu < self.gpus && matches!(self.decode_rows, 1..=128)
            && (1..=4096).contains(&self.prefill_rows) && self.waves > 0 && self.context > 0 && self.sequences > 0,
            "invalid GLM-5.4 step shape {self:?}");
        Ok(())
    }

    pub fn most_rows(&self) -> usize { self.decode_rows.max(self.prefill_rows) }

    fn lead(&self) -> bool { self.gpu == 0 }

    /// Tables the host writes and uploads for every step or unit.
    fn uploaded(&self, cfg: &GlmLoopConfig, wave: Wave) -> Fields {
        const ENTRY: usize = 4;
        let pages = self.context.div_ceil(PAGE_ROWS);
        let windows = WindowPages::new(cfg, self.gpus);
        let (rows, history, window) = match wave {
            // Every row has a table of its own.
            Wave::Decode => (self.decode_rows, self.decode_rows * pages, self.decode_rows * windows.table_width(self.decode_rows)),
            // Every sequence of the unit has one. However the rows are shared out, `r` of them touch at most
            // `r / 64 + 4` window pages.
            Wave::Prefill { .. } => (self.prefill_rows, self.sequences * pages,
                self.prefill_rows.div_ceil(PAGE_ROWS) + 4 * self.sequences),
        };
        [
            ("step_header", 256),
            ("positions", rows * 8),
            ("rope_positions", rows * 3 * 4),
            ("history_slots", rows * 8),
            ("window_slots", rows * 8),
            ("cache_lengths", rows * 4),
            ("topk_lengths", rows * 4),
            ("ids", rows * 4),
            ("select", rows * 8),
            ("page_table", history * ENTRY),
            ("window_table", window * ENTRY),
        ].map(|(name, bytes)| (name.to_owned(), bytes)).into()
    }

    fn wave(&self, cfg: &GlmLoopConfig, plan: &LayerPlan, wave: Wave) -> Fields {
        let rows = match wave { Wave::Decode => self.decode_rows, Wave::Prefill { .. } => self.prefill_rows };
        let hidden = cfg.hidden * 2;
        let mut out = self.uploaded(cfg, wave);
        let mut add = |name: &str, row: usize| out.push((name.to_owned(), rows * row));
        add("cos_sin_rows", cfg.qk_rope_head_dim * 4);
        add("hidden", hidden);
        add("input", hidden);
        // The rows for the experts: FP8 values and one exponent per 32 of them.
        // Placed between `input` and `delta` so its enclosing host pages stay inside the
        // wave arena allocation for GPUDirect RDMA (`RequestPlane`) with zero extra padding.
        // Every card computes its part of the experts from its own rows.
        add("wire", cfg.hidden + cfg.hidden / 32);
        add("delta", hidden);
        add("shared", hidden);
        // The state a cycle starts from and its gate, read again when the cycle ends.
        add("cycle_input", hidden);
        add("beta", 2);
        // The selection of the layers that follow an indexer.
        add("topk", cfg.index_topk * 4);
        for n in 0..joined_anchors(plan).len() {
            add(&format!("loop_rows.{n}"), (cfg.index_topk + cfg.loops.window) * 4);
            add(&format!("loop_lengths.{n}"), 4);
        }
        add("route_ids", cfg.topk * 4);
        add("route_weights", cfg.topk * 4);
        out
    }

    /// Buffers of one layer, for the larger of a decode step and a prefill unit.
    fn step(&self, cfg: &GlmLoopConfig) -> Fields {
        let rows = self.most_rows();
        let heads = cfg.heads / self.gpus;
        let query = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
        let latent = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let inter = cfg.dense_intermediate.max(cfg.moe_intermediate * cfg.shared_experts) / self.gpus;
        // 0, 1, 2, ..: row numbers for the programs that take their angles per row.
        let mut out = vec![("axes".to_owned(), cfg.qk_rope_head_dim / 2 * 4), ("row_index".to_owned(), rows * 8)];
        let mut add = |name: &str, row: usize| out.push((name.to_owned(), rows * row));
        // A projection's output before it is packed or rotated: `q_a`, `kv_a` or `q_b`.
        add("stage", (heads * query).max(cfg.q_lora_rank).max(latent) * 2);
        add("rank_rows", (cfg.q_lora_rank + latent) * 2);
        add("query_residual", cfg.q_lora_rank * 2);
        add("query", heads * latent * 2);
        add("index_query", cfg.index_heads * cfg.index_head_dim * 2);
        add("index_kw", (cfg.index_head_dim + cfg.index_heads) * 2);
        add("index_fp8", cfg.index_heads * cfg.index_head_dim);
        add("index_weights", cfg.index_heads * 4);
        add("attention", heads * cfg.kv_lora_rank * 2);
        add("values", heads * cfg.v_head_dim * 2);
        add("gate", inter * 2);
        add("up", inter * 2);
        add("activated", inter * 2);
        add("router_logits", cfg.experts * 4);
        if self.gpus == 2 {
            // Each card runs half of the inputs of `o_proj` and `down_proj`, one of them at a time. The halves go over in
            // BF16 and are added up in FP32.
            add("half", cfg.hidden * 2);
            add("reduction", cfg.hidden * 4);
        }
        if self.lead() { out.push(("logits".to_owned(), self.logit_rows() * cfg.vocab_size * 4)); }
        out
    }

    /// Rows of vocabulary logits at a time.
    pub fn logit_rows(&self) -> usize {
        self.decode_rows.max(self.prefill_rows.min(PREFILL_LOGIT_ROWS))
    }

    pub fn layout(&self, cfg: &GlmLoopConfig) -> Result<StepLayout> {
        self.check()?;
        let plan = LayerPlan::new(cfg);
        let gpu = self.gpu;
        let waves = || std::iter::once(Wave::Decode).chain((0..self.waves).map(|slot| Wave::Prefill { slot }));
        Ok(StepLayout {
            step: WeightArenaLayout::new(format!("glm54.step.{gpu}"), self.step(cfg)).context("GLM-5.4 step arena")?,
            waves: waves().map(|wave| Ok((wave,
                WeightArenaLayout::new(format!("glm54.wave.{gpu}.{wave}"), self.wave(cfg, &plan, wave))?))).collect::<Result<_>>()?,
            uploads: waves().map(|wave| Ok((wave,
                WeightArenaLayout::new(format!("glm54.upload.{gpu}.{wave}"), self.uploaded(cfg, wave))?))).collect::<Result<_>>()?,
        })
    }
}

/// The pinned copies of the tables in `uploads`, one allocation each: name, table, and which of its equal parts. The lists of
/// pages to gather have a part for each owner of pages.
pub fn pinned_tables(uploads: &WeightArenaLayout) -> Vec<(String, &str, Range<usize>)> {
    let mut out = Vec::new();
    for (name, table) in uploads.views() {
        let (id, bytes) = (format!("{}.{name}", uploads.id()), table.bytes());
        if name.starts_with("gather") {
            out.extend([0..bytes / 2, bytes / 2..bytes].into_iter().enumerate().map(|(part, range)| (format!("{id}.{part}"), name.as_str(), range)));
        } else {
            out.push((id, name.as_str(), 0..bytes));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> GlmLoopConfig { GlmLoopConfig::from_hf(&crate::families::glm54::testing::config()).unwrap() }

    fn shape(gpus: usize, gpu: usize) -> StepShape {
        StepShape { gpus, gpu, decode_rows: 64, prefill_rows: 2752, waves: 3, context: 1 << 20, sequences: 16 }
    }

    #[test]
    fn the_second_cycle_keeps_seven_lists() {
        let cfg = cfg();
        assert_eq!(joined_anchors(&LayerPlan::new(&cfg)), [26, 30, 34, 38, 42, 46, 50]);
        let layout = shape(1, 0).layout(&cfg).unwrap();
        for (wave, arena) in &layout.waves {
            let rows = if *wave == Wave::Decode { 64 } else { 2752 };
            let bytes = |name: &str| arena.view(name).unwrap().bytes();
            for n in 0..7 { assert_eq!(bytes(&format!("loop_rows.{n}")) + bytes(&format!("loop_lengths.{n}")), rows * 8708); }
            assert!(arena.view("loop_rows.7").is_none());
            assert_eq!(bytes("cycle_input") + bytes("beta"), rows * (12_288 + 2));
            assert_eq!(bytes("cos_sin_rows"), rows * 256);
            // 1M tokens are 16,384 pages. Decode has a table per row, a unit one per sequence.
            assert_eq!(bytes("page_table"), if rows == 64 { 64 } else { 16 } * 16_384 * 4);
            assert_eq!(bytes("window_table"), if rows == 64 { 64 * 4 * 4 } else { (43 + 4 * 16) * 4 });
        }
        assert_eq!(layout.waves.len(), 4);
        // The larger row count of the two sizes the shared arena, once.
        assert_eq!(layout.step.view("values").unwrap().bytes(), 2752 * 64 * 256 * 2);
        assert_eq!(layout.step.view("logits").unwrap().bytes(), 64 * 154_880 * 4);
    }

    #[test]
    fn the_second_card_has_half_the_heads_and_no_head() {
        let cfg = cfg();
        let one = shape(1, 0).layout(&cfg).unwrap();
        let two = shape(2, 1).layout(&cfg).unwrap();
        for name in ["stage", "query", "attention", "values", "gate", "up", "activated"] {
            assert_eq!(two.step.view(name).unwrap().bytes() * 2, one.step.view(name).unwrap().bytes(), "{name}");
        }
        assert!(two.step.view("logits").is_none());
        // It computes its half of the experts from its own rows.
        assert_eq!(two.waves[0].1.view("wire").unwrap().bytes(), one.waves[0].1.view("wire").unwrap().bytes());
        assert_eq!(two.step.view("reduction").unwrap().bytes(), 2752 * 6144 * 4);
        assert!(one.step.view("reduction").is_none());
        // Every uploaded table has its place on the card, under the same name and size.
        for (from, to) in two.uploads.iter().zip(&two.waves) {
            assert_eq!(from.0, to.0);
            for (name, view) in from.1.views() { assert_eq!(to.1.view(name).unwrap().bytes(), view.bytes(), "{name}"); }
        }
    }

    /// The window tables of a unit fit, however its rows are shared out among its sequences.
    #[test]
    fn a_units_window_tables_fit() {
        let pages = WindowPages::new(&cfg(), 1);
        for rows in [1, 63, 64, 65, 200, 700] {
            let mut widest = vec![0usize; rows + 1];
            for sequences in 1..=5 {
                widest = (0..=rows).map(|r| (0..=r).map(|own| widest[r - own] + if own == 0 { 0 } else { pages.table_width(own) })
                    .max().unwrap()).collect();
                assert!(widest[rows] <= rows.div_ceil(64) + 4 * sequences, "{rows} {sequences}");
            }
        }
    }

    #[test]
    fn refuses_empty_and_oversized_shapes() {
        for bad in [StepShape { gpus: 3, ..shape(1, 0) }, shape(1, 1), StepShape { decode_rows: 129, ..shape(1, 0) },
            StepShape { prefill_rows: 4097, ..shape(1, 0) }, StepShape { waves: 0, ..shape(1, 0) }] {
            assert!(bad.layout(&cfg()).is_err(), "{bad:?}");
        }
    }

    /// `"wire"` sits between `"input"` and `"delta"` in every wave arena so its
    /// enclosing 4 KiB host pages stay strictly inside the arena allocation for
    /// GPUDirect RDMA (`RequestPlane::new`), even for worst-case 256-byte-aligned
    /// `cudaMalloc` / fixture base pointers and every valid row/wave/GPU count.
    #[test]
    fn prefill_wire_stays_host_page_contained_for_every_shape_and_base_alignment() -> Result<()> {
        const PAGE: usize = 4096;
        let cfg = cfg();
        for gpus in [1usize, 2] {
            for waves in 1..=4usize {
                for prefill_rows in [1usize, 64, 256, 2048, 2752, 4096] {
                    let shape = StepShape {
                        gpus,
                        gpu: 0,
                        decode_rows: 64,
                        prefill_rows,
                        waves,
                        context: 1 << 16,
                        sequences: 16,
                    };
                    let layout = shape.layout(&cfg)?;
                    assert_eq!(layout.waves.len(), 1 + waves);
                    for slot in 0..waves {
                        let (kind, arena) = &layout.waves[1 + slot];
                        assert_eq!(*kind, Wave::Prefill { slot });
                        let wire = arena.view("wire").context("missing wire view")?;
                        assert_eq!(wire.bytes(), prefill_rows * (cfg.hidden + cfg.hidden / 32));
                        for shift in [0usize, 256, 512, PAGE - 256] {
                            let base = 64 * PAGE + shift;
                            let limit = base + arena.bytes();
                            let start = base + wire.offset();
                            let end = start + wire.bytes();
                            let first_page = start / PAGE * PAGE;
                            let end_page = end.next_multiple_of(PAGE);
                            assert!(
                                first_page >= base && end_page <= limit,
                                "gpus={gpus} waves={waves} rows={prefill_rows} slot={slot} shift={shift}: \
                                 wire [{start:#x}, {end:#x}) pages [{first_page:#x}, {end_page:#x}) outside [{base:#x}, {limit:#x})"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
