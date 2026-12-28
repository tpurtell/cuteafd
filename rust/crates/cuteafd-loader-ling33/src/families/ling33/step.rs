//! The buffers of a decode step and of a prefill unit on one card, by the names the engine binds them under.
//!
//! Units in flight interleave on one stream: while one waits for its experts, another runs. What a unit still reads
//! after such a wait lies in a **wave** arena of its own. Everything else is written and read within one layer and
//! lies in the **step** arena, which decode and all units share.
use super::{
    cache::{index_pages, owned_mla_layers, MlaOwners, PAGE_ROWS},
    Ling33Config,
};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
use std::ops::Range;

/// Rows of a prefill unit that one launch of the LM head takes at most.
pub const PREFILL_LOGIT_ROWS: usize = 64;
/// Expanded CSA sparse MLA index table width (`512 * 4 + 3` rounded to 64 = `2112`).
pub const SPARSE_MLA_TOPK: usize = 2112;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepShape {
    pub gpus: usize,
    pub gpu: usize,
    /// Which card has which MLA layer.
    pub owners: MlaOwners,
    /// Most rows of one decode or verify step: `1..=128`.
    pub decode_rows: usize,
    /// Rows of one prefill unit: `1..=4096`.
    pub prefill_rows: usize,
    /// Prefill units in flight.
    pub waves: usize,
    /// Most tokens of one sequence (up to native 1M = `1_048_576`).
    pub context: usize,
    /// Most sequences in a step or unit (`CONCURRENCY`, `1..=64`).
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

impl StepShape {
    pub(crate) fn check(&self) -> Result<()> {
        ensure!(
            self.sequences > 0 && self.sequences <= self.decode_rows,
            "Ling-3.3-flash concurrency ({}) exceeds decode_rows ({}) or is zero; \
             keep CONCURRENCY in 1..={}",
            self.sequences,
            self.decode_rows,
            self.decode_rows
        );
        ensure!(
            matches!(self.gpus, 1 | 2)
                && self.gpu < self.gpus
                && (1..=128).contains(&self.decode_rows)
                && (1..=4096).contains(&self.prefill_rows)
                && self.waves > 0
                && self.context > 0,
            "invalid Ling-3.3-flash step shape {self:?}"
        );
        Ok(())
    }

    pub const fn most_rows(&self) -> usize {
        if self.decode_rows > self.prefill_rows {
            self.decode_rows
        } else {
            self.prefill_rows
        }
    }

    const fn lead(&self) -> bool {
        self.gpu == 0
    }

    /// Rows of vocabulary logits computed at a time.
    pub fn logit_rows(&self) -> usize {
        self.decode_rows.max(self.prefill_rows.min(PREFILL_LOGIT_ROWS))
    }

    /// Tables the host writes and uploads for every decode step or prefill unit.
    fn uploaded(&self, wave: Wave) -> Fields {
        const ENTRY: usize = 4;
        let kv_pages = self.context.div_ceil(PAGE_ROWS);
        let pool_pages = index_pages(kv_pages);
        let (rows, table_rows) = match wave {
            Wave::Decode => (self.decode_rows, self.decode_rows),
            Wave::Prefill { .. } => (self.prefill_rows, self.sequences),
        };
        let mut out = Vec::new();
        if wave == Wave::Decode {
            out.push(("step_header", 256));
        }
        out.extend([
            ("positions_3d", rows * 3 * 8),
            ("seq_positions", rows * 8),
            ("kv_slots", rows * 8),
            ("pool_slots", rows * 8),
            ("kda_slots", rows * 4),
            ("seq_first", rows * 4),
            ("pool_lengths", rows * 4),
        ]);
        // Only the lead GPU embeds tokens and scatters media rows.
        if self.lead() {
            out.extend([("ids", rows * 4), ("select", rows * 8)]);
        }
        out.extend([
            ("page_table", table_rows * kv_pages * ENTRY),
            ("pool_table", table_rows * pool_pages * ENTRY),
        ]);
        if wave == Wave::Decode {
            // Compact KDA + CSA tail commit tables: `[3, sequences]` i32.
            out.push(("tables", 3 * self.sequences * 4));
        }
        out.into_iter().map(|(name, bytes)| (name.to_owned(), bytes)).collect()
    }

    /// Buffers of one wave that stay live across Spark expert exchange.
    fn wave(&self, cfg: &Ling33Config, wave: Wave) -> Fields {
        let rows = match wave {
            Wave::Decode => self.decode_rows,
            Wave::Prefill { .. } => self.prefill_rows,
        };
        let hidden = cfg.hidden * 2;
        let mut out = self.uploaded(wave);
        let mut add = |name: &str, row_bytes: usize| out.push((name.to_owned(), rows * row_bytes));
        add("hidden", hidden);
        add("input", hidden);
        // FP8 K32 wire rows for Spark exchange (1 B payload + 1 B exponent per 32 dims).
        // Placed between `input` and `delta` so its enclosing host pages stay inside the
        // wave arena allocation for GPUDirect RDMA (`RequestPlane`) with zero extra padding.
        add("wire", cfg.hidden + cfg.hidden / 32);
        add("delta", hidden);
        add("shared", hidden);
        add("route_ids", cfg.topk * 4);
        add("route_weights", cfg.topk * 4);
        out
    }

    /// Buffers within one layer, sized for `most_rows()`.
    /// Names and per-row widths match `family-ling33::memory` (`step-buffers.md`).
    fn step(&self, cfg: &Ling33Config) -> Fields {
        let rows = self.most_rows();
        let kda_heads = cfg.heads / self.gpus;
        let kda_w = kda_heads * cfg.kda_head_dim;
        let owns_mla = !owned_mla_layers(cfg, self.gpu, self.gpus, self.owners).is_empty();
        let inter = cfg.dense_intermediate.max(cfg.shared_intermediate) / self.gpus;

        let mut out = Vec::new();
        let mut add = |name: &str, row_bytes: usize| out.push((name.to_owned(), rows * row_bytes));

        // KDA layer projections & core output (head-split on TP2).
        add("kda_q", kda_w * 2);
        add("kda_k", kda_w * 2);
        add("kda_v", kda_w * 2);
        add("kda_decay", kda_w * 2);
        add("kda_gate", kda_w * 2);
        add("kda_beta", kda_heads * 2);
        add("kda_out", kda_w * 2);

        // Sparse CSA-MLA layer buffers (whole 64 heads on owning cards).
        if owns_mla {
            let heads = cfg.heads;
            add("q_a", cfg.q_lora_rank * 2);
            add("kv_a", cfg.mla_latent_dim() * 2);
            add("query_residual", cfg.q_lora_rank * 2);
            add("query_raw", heads * cfg.qk_head_dim() * 2);
            add("query", heads * cfg.mla_latent_dim() * 2);
            add("index_fp8", cfg.index_heads * cfg.index_head_dim);
            add("index_weights", cfg.index_heads * 4);
            add("pools", cfg.index_blocks() * 4);
            add("indices", SPARSE_MLA_TOPK * 4);
            add("lengths", 4);
            add("attention", heads * cfg.kv_lora_rank * 2);
            add("gate_logits", heads * 2);
            add("values", heads * cfg.v_head_dim * 2);
        }

        // Dense/shared FFN & MoE router.
        add("gate", inter * 2);
        add("up", inter * 2);
        add("activated", inter * 2);
        add("router_logits", cfg.experts * 4);

        // TP2 partial & FP32 reduction buffers (`half` and `reduction` exist on 2 cards only).
        if self.gpus == 2 {
            add("half", cfg.hidden * 2);
            add("reduction", cfg.hidden * 4);
        }
        if self.lead() {
            out.push(("logits".to_owned(), self.logit_rows() * cfg.vocab * 4));
        }
        out
    }

    pub fn layout(&self, cfg: &Ling33Config) -> Result<StepLayout> {
        self.check()?;
        let gpu = self.gpu;
        let waves = || std::iter::once(Wave::Decode).chain((0..self.waves).map(|slot| Wave::Prefill { slot }));
        Ok(StepLayout {
            step: WeightArenaLayout::new(format!("ling33.step.{gpu}"), self.step(cfg))
                .context("Ling-3.3-flash step arena")?,
            waves: waves()
                .map(|wave| {
                    Ok((
                        wave,
                        WeightArenaLayout::new(format!("ling33.wave.{gpu}.{wave}"), self.wave(cfg, wave))?,
                    ))
                })
                .collect::<Result<_>>()?,
            uploads: waves()
                .map(|wave| {
                    Ok((
                        wave,
                        WeightArenaLayout::new(format!("ling33.upload.{gpu}.{wave}"), self.uploaded(wave))?,
                    ))
                })
                .collect::<Result<_>>()?,
        })
    }
}

/// Pinned host copies of the tables in `uploads`, one allocation each.
pub fn pinned_tables(uploads: &WeightArenaLayout) -> Vec<(String, &str, Range<usize>)> {
    uploads
        .views()
        .iter()
        .map(|(name, table)| (format!("{}.{name}", uploads.id()), name.as_str(), 0..table.bytes()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `"wire"` sits between `"input"` and `"delta"` in every wave arena so its
    /// enclosing 4 KiB host pages stay strictly inside the arena allocation for
    /// GPUDirect RDMA (`RequestPlane::new`), even for worst-case 256-byte-aligned
    /// `cudaMalloc` / fixture base pointers and every valid row/wave/GPU count.
    #[test]
    fn prefill_wire_stays_host_page_contained_for_every_shape_and_base_alignment() -> Result<()> {
        const PAGE: usize = 4096;
        let cfg = Ling33Config::from_hf(&crate::families::ling33::testing::official_config())?;
        for gpus in [1usize, 2] {
            for waves in 1..=4usize {
                for prefill_rows in [1usize, 64, 256, 2048, 2752, 4096] {
                    let shape = StepShape {
                        gpus,
                        gpu: 0,
                        owners: MlaOwners::ByTurns,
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
