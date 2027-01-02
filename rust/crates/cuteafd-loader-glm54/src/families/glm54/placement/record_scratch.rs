//! One Spark record landing span shared by the serial reader, followed by
//! native scatter destinations. All sizes below are per physical card.
use super::{Glm54Inputs, GlmLoopConfig, LayerPlan, PAGE_ROWS, SM120_ALLOCATION_GRANULARITY_BYTES};
use crate::families::glm54::{KvBank, TopK};
use anyhow::{ensure, Context, Result};
use cuteafd_core::remote_arena::{dmabuf_overalloc_bytes, KvBankPage, REMOTE_ARENA_DMABUF_ALIGN};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecordScratchPlan {
    pub page: KvBankPage,
    pub capacity: usize,
    pub staging: usize,
    pub bank_bytes: usize,
    slots: Vec<usize>,
    pub logical: usize,
    pub raw: usize,
}

impl RecordScratchPlan {
    pub fn id(rank: usize) -> String {
        format!("glm54.sparse-kv.{rank}.miss-scratch")
    }

    pub fn new(cfg: &GlmLoopConfig, decode_rows: usize) -> Result<Self> {
        let capacity = decode_rows
            .checked_mul(cfg.index_topk)
            .context("Spark miss rows overflow")?;
        ensure!(capacity > 0, "empty Spark miss capacity");
        let bms = cfg.kv_cache.bms_page(cfg.qk_rope_head_dim, PAGE_ROWS);
        let page = KvBankPage {
            page_bytes: cfg.page_bytes() as u64,
            records_per_page: PAGE_ROWS as u64,
            record_bytes: cfg.record_bytes() as u64,
            format_version: if bms.is_some() {
                cuteafd_core::KV_BMS_PAGE_VERSION
            } else {
                1
            },
            bms,
        };
        // At most one distinct source block per admitted miss. BMS scatter
        // keeps row % 16, so each block needs its own destination block.
        let staging = cfg
            .record_bytes()
            .checked_add(bms.map_or(0, |p| p.header))
            .and_then(|n| n.checked_mul(capacity))
            .context("Spark staging overflow")?;
        let bank_bytes = match bms {
            Some(p) => capacity
                .div_ceil(p.headers())
                .checked_mul(p.stride())
                .context("BMS scatter overflow")?,
            None => staging,
        };
        let retained = cfg.loops.prelude
            ..cfg
                .loops
                .prelude
                .checked_add(cfg.loops.layers)
                .context("Spark loop range overflow")?;
        let plan = LayerPlan::new(cfg);
        // Cycle two reads the same history banks. Other groups share slots
        // after the previous group's final attention consumer.
        let mut slots = Vec::with_capacity(plan.history_banks);
        for layer in &plan.layers {
            if let KvBank::History { bank } = layer.kv {
                ensure!(bank == slots.len(), "non-dense GLM history banks");
                let source = match layer.topk {
                    TopK::Indexer { .. } => layer.logical,
                    TopK::From { logical } => logical,
                };
                slots.push(if retained.contains(&bank) {
                    bank - retained.start
                } else {
                    layer
                        .physical
                        .checked_sub(plan.layers[source].physical)
                        .and_then(|relative| retained.len().checked_add(relative))
                        .context("invalid Spark top-k reuse")?
                });
            }
        }
        ensure!(
            slots.len() == plan.history_banks,
            "missing Spark history banks"
        );
        let count = slots
            .iter()
            .max()
            .context("no Spark history banks")?
            .checked_add(1)
            .context("Spark bank count overflow")?;
        let logical = bank_bytes
            .checked_mul(count)
            .and_then(|n| staging.checked_add(n))
            .context("Spark scratch overflow")?;
        let raw = dmabuf_overalloc_bytes(logical, REMOTE_ARENA_DMABUF_ALIGN)
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .checked_next_multiple_of(SM120_ALLOCATION_GRANULARITY_BYTES as usize)
            .context("Spark scratch backing overflow")?;
        Ok(Self {
            page,
            capacity,
            staging,
            bank_bytes,
            slots,
            logical,
            raw,
        })
    }

    pub fn bank_offset(&self, bank: usize) -> Option<usize> {
        self.staging
            .checked_add(self.slots.get(bank)?.checked_mul(self.bank_bytes)?)
    }
}

impl Glm54Inputs {
    fn expected_record_scratch(&self) -> Result<RecordScratchPlan> {
        ensure!(
            self.dmabuf_kv && self.sparks > 0 && self.mtp.is_none(),
            "Spark history vault required"
        );
        ensure!(
            !self.cfg.kv_cache.is_bms(),
            "Spark record mapper lacks native BMS header geometry"
        );
        RecordScratchPlan::new(&self.cfg, self.shape.decode_rows)
    }

    /// The inputs are mutable between admission passes. Never silently reprice
    /// a plan that was derived from a different layout or decode width.
    pub fn check_record_scratch(&self) -> Result<()> {
        if let Some(plan) = self.record_scratch() {
            ensure!(
                *plan == self.expected_record_scratch()?,
                "Spark scratch inputs changed after planning"
            );
        }
        Ok(())
    }

    /// Internal pre-solve entry. No launch option selects sparse serving.
    pub fn plan_record_scratch(&mut self) -> Result<()> {
        self.record_scratch = Some(self.expected_record_scratch()?);
        Ok(())
    }

    pub fn record_scratch(&self) -> Option<&RecordScratchPlan> {
        self.record_scratch.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::glm54::testing;
    use cuteafd_core::MlaKvLayout;

    #[test]
    fn record_scratch_loop_retention_and_header_bound() -> Result<()> {
        let cfg = GlmLoopConfig::from_hf(&testing::config())?.with_kv_cache(MlaKvLayout::Fp8);
        let plan = RecordScratchPlan::new(&cfg, 64)?;
        assert_eq!(plan.capacity, 64 * 2048);
        assert_eq!(plan.staging, 82 << 20);
        assert_eq!(plan.logical, 33 * plan.staging);
        assert_eq!(plan.raw, plan.logical + (2 << 20));
        assert!(plan.bank_offset(cfg.layers).is_none());
        for bank in cfg.loops.prelude..cfg.loops.prelude + cfg.loops.layers {
            assert_eq!(
                plan.slots
                    .iter()
                    .filter(|&&slot| slot == plan.slots[bank])
                    .count(),
                1
            );
        }
        assert!(RecordScratchPlan::new(&cfg, 0).is_err());
        assert!(RecordScratchPlan::new(&cfg, usize::MAX).is_err());
        let bms = RecordScratchPlan::new(&cfg.with_kv_cache(MlaKvLayout::I4m), 1)?;
        let page = bms.page.bms.unwrap();
        assert_eq!(
            bms.staging,
            bms.capacity * (bms.page.record_bytes as usize + page.header)
        );
        assert_eq!(bms.bank_bytes, bms.capacity.div_ceil(4) * page.stride());
        Ok(())
    }
}
