//! Resolve a single RTX resident into all card DMA plans and physical Spark rank sizes.
use super::fitq2_repack::{verify_inverse_plans_coverage, Fitq2InversePlan};
use super::{
    fitq2_residency_hidden, fitq2_spark_share_bytes_for_rank, ExpertPullClient, LayerResidentState,
    OnlineSwapCoordinator, RepackExecutor, SlotBundle, SwapEpoch,
};
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;

/// Snapshot only. The sender must pin the source through remote confirmation
/// and reserve all rank images before issuing any DMA. No map is changed here.
pub struct ResidentInverse {
    pub layer_epoch: SwapEpoch,
    pub source: SlotBundle,
    pub cards: Vec<Fitq2InversePlan>,
    pub rank_bytes: BTreeMap<usize, usize>,
}

impl<C: ExpertPullClient, R: RepackExecutor> OnlineSwapCoordinator<C, R> {
    /// Clean duplicates (including every resident in complete mode) need no writeback.
    pub fn plan_writeback(
        &self,
        layer_id: usize,
        expert: usize,
    ) -> Result<Option<ResidentInverse>> {
        let layer = self
            .master
            .layer(layer_id)
            .context("unknown writeback layer")?;
        ensure!(layer.is_resident(expert), "expert {expert} is not on RTX");
        if layer.is_spark_resident(expert) {
            return Ok(None);
        }
        self.resident_inverse(layer, expert).map(Some)
    }

    pub(super) fn resident_inverse(
        &self,
        layer: &LayerResidentState,
        expert: usize,
    ) -> Result<ResidentInverse> {
        ensure!(
            !layer.is_compact(),
            "compact RTX slots cannot be written back"
        );
        let codes = layer.resident_codes(expert)?;
        let source = layer.decode_bundle(expert)?.context("missing RTX slot")?;
        let layout = &layer.layout;
        let hidden = fitq2_residency_hidden(layout)?;
        let mut cards = Vec::with_capacity(self.targets.len());
        for targets in &self.targets {
            let target = targets
                .get(&layer.layer_id)
                .context("missing inverse target")?;
            ensure!(
                target.layer_id == layer.layer_id
                    && target.world == layout.world
                    && target.hidden == hidden
                    && target.experts == layout.experts
                    && target.gated == layer.gated
                    && target.tiers == layout.tiers
                    && target.projection_counts == layout.projection_counts,
                "inverse target disagrees with resident layer {}",
                layer.layer_id
            );
            cards.push(Fitq2InversePlan::build(
                target,
                self.spark_world,
                self.routed_tp,
                expert,
                codes,
                source,
            )?);
        }
        // Charge whole Spark shares once, including ranks spanning both cards.
        let first = &self.targets[0][&layer.layer_id];
        ensure!(
            layout.rank == 0
                && layout.intermediate_start == first.intermediate_offset
                && layout.intermediate == first.local_intermediate,
            "inverse layout requires the canonical card-zero residency"
        );
        let base = cards[0].ep_rank * self.routed_tp;
        let mut rank_bytes = BTreeMap::new();
        for rank in 0..self.routed_tp {
            let bytes = fitq2_spark_share_bytes_for_rank(
                hidden,
                first.global_intermediate,
                self.routed_tp,
                rank,
                layer.gated,
                codes,
            )?;
            rank_bytes.insert(base + rank, bytes);
        }
        verify_inverse_plans_coverage(&cards, &rank_bytes)?;
        Ok(ResidentInverse {
            layer_epoch: layer.layer_epoch,
            source,
            cards,
            rank_bytes,
        })
    }
}
