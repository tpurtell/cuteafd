//! What two cards need to share one KV pool: each holds every other page. For a decode step each attends to its own
//! pages for all heads, and they add the halves up. For a prefill unit both gather the pages of the sequence first.
use super::{step::StepShape, window::PAGE_ROWS, GlmLoopConfig, WindowPages};
use anyhow::{Context, Result};
use cuteafd_loader_placement::placement::{ContextBuffers, ContextExchangeLayout};
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;

/// Planes a page of a sequence is copied as: latent records, index keys, index scales, and the window's records.
const COMMIT_PLANES: usize = 4;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextLayout {
    /// All pages of the sequence a unit belongs to, of one layer: `kv` with the unit's window pages behind the
    /// history in order, and `index`.
    pub staging: WeightArenaLayout,
    pub staging_pages: usize,
    /// Partials, candidates and copy tables.
    pub workspace: WeightArenaLayout,
    /// The pinned host copies of the tables in `workspace`.
    pub uploads: WeightArenaLayout,
    pub exchange_bytes: usize,
    /// What the exchange of queries, candidates and partials is built from.
    pub exchange: ContextBuffers,
}

impl ContextLayout {
    pub fn new(cfg: &GlmLoopConfig, shape: &StepShape) -> Result<Self> {
        let &StepShape { gpu, decode_rows, prefill_rows, waves, context, .. } = shape;
        let pages = context.div_ceil(PAGE_ROWS);
        let windows = WindowPages::new(cfg, 2).table_width(prefill_rows);
        let page = cfg.page_bytes();
        let index_page = PAGE_ROWS * super::cache::INDEX_RECORD_BYTES;
        let half_heads = cfg.heads / 2;
        // The kernels leave each head's 512 values in BF16 and the logarithm of its weight in FP32.
        let partial = half_heads * (cfg.kv_lora_rank * 2 + 4);
        let candidates = cfg.index_topk * 8;
        // The pages one card owns of a unit, which can begin and end inside a page.
        let commit = (prefill_rows.div_ceil(PAGE_ROWS) + 1).div_ceil(2);
        let mut tables = vec![
            ("gather".to_owned(), 2 * pages.div_ceil(2) * 4),
        ];
        // Units in flight share the history, of which a later unit has more pages. Their windows differ.
        tables.extend((0..waves).map(|slot| (format!("gather_windows.{slot}"), 2 * windows.div_ceil(2) * 4)));
        // Source, destination and size of every copy.
        tables.extend((0..waves).map(|slot| (format!("commit.{slot}"), 3 * COMMIT_PLANES * commit * 8)));
        let mut workspace = vec![
            ("candidates".to_owned(), decode_rows * candidates),
            ("own_partial".to_owned(), decode_rows * partial),
            ("peer_partial".to_owned(), decode_rows * partial),
        ];
        workspace.extend(tables.iter().cloned());
        let exchange = ContextBuffers {
            query_row_bytes: (half_heads * (cfg.kv_lora_rank + cfg.qk_rope_head_dim) * 2) as u64,
            partial_row_bytes: partial as u64,
            candidate_row_bytes: candidates as u64,
            decode_rows: decode_rows as u64,
            lanes: 1,
            ..ContextBuffers::default()
        };
        Ok(Self {
            staging: WeightArenaLayout::new(format!("glm54.context_staging.{gpu}"),
                [("kv".to_owned(), (pages + windows) * page), ("index".to_owned(), pages * index_page)])?,
            staging_pages: pages,
            workspace: WeightArenaLayout::new(format!("glm54.context.{gpu}"), workspace)?,
            uploads: WeightArenaLayout::new(format!("glm54.upload.{gpu}.context"), tables)?,
            exchange_bytes: ContextExchangeLayout::new(&exchange).bytes().context("GLM-5.4 context exchange overflow")?.try_into()?,
            exchange,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staging_holds_a_whole_sequence_and_one_units_window() {
        let cfg = GlmLoopConfig::from_hf(&crate::families::glm54::testing::config()).unwrap();
        let shape = StepShape { gpus: 2, gpu: 1, decode_rows: 64, prefill_rows: 2752, waves: 3, context: 1 << 20, sequences: 16 };
        let layout = ContextLayout::new(&cfg, &shape).unwrap();
        assert_eq!(layout.staging_pages, 16_384);
        assert_eq!(layout.staging.view("kv").unwrap().bytes(), (16_384 + 46) * 41_984);
        assert_eq!(layout.staging.view("index").unwrap().bytes(), 16_384 * 8448);
        // 2752 rows touch 44 pages, 22 of them on one card.
        assert_eq!(layout.uploads.view("commit.2").unwrap().bytes(), 3 * 4 * 22 * 8);
        assert_eq!(layout.workspace.view("own_partial").unwrap().bytes(), 64 * 32 * 1028);
        // Two slots of queries, candidates and partials, and three flags of 16 bytes each.
        assert_eq!(layout.exchange_bytes, 2 * (64 * (2 * 32 * 576 * 2 + 2 * 2048 * 8 + 32 * 1028) + 48));
    }
}
