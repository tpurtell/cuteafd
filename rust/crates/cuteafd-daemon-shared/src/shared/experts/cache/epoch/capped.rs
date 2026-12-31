//! Serialized EP1 handoff. The table owns RTX slots and routing only. The
//! caller owns all DMA leases, validates worker/session identity, and must
//! synchronize each published map on every card before allowing another step.
use super::super::{fitq2_residency_hidden, Fitq2TargetGeometry};
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CappedSwap {
    pub id: PromotionId,
    pub before: SwapEpoch,
    pub layer_id: usize,
    pub promote: usize,
    pub victim: usize,
    pub source: SlotBundle,
    pub dst: SlotBundle,
}

#[derive(Debug)]
enum Phase {
    Pulling { repacked: Vec<bool> },
    Draining,
    Returning { committed: Vec<bool> },
    Quarantined,
}

#[derive(Debug)]
pub(super) struct Transaction {
    swap: CappedSwap,
    generations: Vec<u64>,
    phase: Phase,
}

impl MasterResidentTable {
    fn ensure_not_quarantined(&self) -> Result<()> {
        ensure!(
            !matches!(self.capped_swap.as_ref().map(|tx| &tx.phase), Some(Phase::Quarantined)),
            "capped swaps quarantined for this session"
        );
        Ok(())
    }

    pub(super) fn ensure_no_capped_swap(&self) -> Result<()> {
        self.ensure_not_quarantined()?;
        ensure!(self.capped_swap.is_none(), "capped swap in progress");
        Ok(())
    }

    fn transaction(&mut self, swap: CappedSwap) -> Result<&mut Transaction> {
        self.ensure_not_quarantined()?;
        self.capped_swap.as_mut().filter(|t| t.swap == swap).context("stale capped swap")
    }

    /// Reserve the RTX portion after acquiring compatible future Spark slots,
    /// one image per rank and one outbound area per card under the same ID.
    /// Supply the expected committed slot generation in physical rank order.
    /// Unwind external leases on refusal, before any transfer. Prefer a
    /// confirmed duplicate drop upstream when available.
    pub fn reserve_capped_swap(
        &mut self,
        id: PromotionId,
        layer_id: usize,
        promote: usize,
        victim: usize,
        cards: &[Fitq2TargetGeometry],
        generations: &[u64],
    ) -> Result<Option<CappedSwap>> {
        let topology = self.capped_topology.context("requires capped residency")?;
        ensure!(
            id > self.last_capped_id && self.global_epoch.0 <= u64::MAX - 2,
            "reused promotion id or exhausted swap epoch"
        );
        // Remote reservations already used this ID, even if no local spare exists.
        self.last_capped_id = id;
        ensure!(
            topology.routed_tp == topology.spark_world && generations.len() == topology.spark_world,
            "capped return requires every EP1 rank"
        );
        ensure!(generations.iter().all(|&g| g != 0), "zero committed slot generation");
        self.ensure_no_capped_swap()?;
        ensure!(self.layers.values().all(|l| l.reserved.is_empty()), "another promotion is pending");
        // Repack writes expert-indexed rotations as well as slot-indexed weights.
        // Even a different free pair cannot protect readers of those rows.
        if self.retiring.iter().any(|r| r.layer_id == layer_id && r.expert_id == promote) {
            return Ok(None);
        }
        let layer = self.layers.get_mut(&layer_id).context("unknown capped layer")?;
        ensure!(
            !layer.is_resident(promote)
                && layer.is_spark_resident(promote)
                && layer.is_resident(victim)
                && !layer.is_spark_resident(victim),
            "expected cold Spark expert and sole RTX victim"
        );
        let key = layer.expert_keys[promote];
        ensure!(layer.expert_keys[victim] == key, "incompatible swap pools");
        let source = layer.decode_bundle(victim)?.context("missing victim bundle")?;
        ensure!(
            layer.tier_index_for_marker(key.codes.fc1_marker) == Some(source.fc1_tier)
                && layer.tier_index_for_marker(key.codes.fc2_marker) == Some(source.fc2_tier)
                && layer.fits(source, key.width_class),
            "incompatible victim slots"
        );

        // All cards share one descriptor map and the same per-tier capacities.
        // Startup validated live slots (including gate/up pairing) and the 511
        // limit. Only never-used or retired slots enter the free queues.
        let layout = &layer.layout;
        let hidden = fitq2_residency_hidden(layout)?;
        ensure!(cards.len() == topology.rtx_world, "missing RTX card");
        for (rank, card) in cards.iter().enumerate() {
            card.validate()?;
            ensure!(
                card.layer_id == layer_id
                    && card.rank == rank
                    && card.world == layout.world
                    && card.hidden == hidden
                    && card.experts == layout.experts
                    && card.global_intermediate == cards[0].global_intermediate
                    && card.gated == layer.gated
                    && card.tiers == layout.tiers
                    && card.projection_counts == layout.projection_counts
                    && cards[0].intermediate_offset == layout.intermediate_start
                    && cards[0].local_intermediate == layout.intermediate,
                "card {rank} disagrees with shared slot map"
            );
        }
        // Sole-owner pools are intentionally absent from ordinary policy.
        // The distinct transaction owns the spare, never a promotion entry.
        let Some(dst) = Self::take_pair(layer, key) else { return Ok(None) };
        let swap = CappedSwap { id, before: self.global_epoch, layer_id, promote, victim, source, dst };
        self.capped_swap = Some(Transaction {
            swap,
            generations: generations.to_vec(),
            phase: Phase::Pulling { repacked: vec![false; cards.len()] },
        });
        Ok(Some(swap))
    }

    /// Record completion only after this card's repack fence succeeds.
    pub fn capped_repacked(&mut self, swap: CappedSwap, card: usize) -> Result<()> {
        let Phase::Pulling { repacked } = &mut self.transaction(swap)?.phase else {
            anyhow::bail!("not pulling");
        };
        *repacked.get_mut(card).context("invalid card")? = true;
        Ok(())
    }

    /// Before A only, after proven cancellation/drain of every external lease
    /// and transfer. Uncertain drain requires quarantine instead.
    pub fn cancel_capped_after_drain(&mut self, swap: CappedSwap) -> Result<()> {
        ensure!(
            matches!(self.transaction(swap)?.phase, Phase::Pulling { .. }),
            "cannot cancel published or quarantined swap"
        );
        self.return_bundle(swap.layer_id, swap.dst, None)?;
        self.capped_swap = None;
        Ok(())
    }

    /// Terminal for the session. Retain the spare before A or both live
    /// bundles after A. A partial card publication must fail serving closed.
    pub fn quarantine_capped_swap(&mut self, swap: CappedSwap) -> Result<()> {
        self.transaction(swap)?.phase = Phase::Quarantined;
        Ok(())
    }

    /// Boundary A. Publish H without removing V. No further routing to
    /// Spark H, although old readers may still be using it.
    pub fn publish_capped_pair(
        &mut self,
        swap: CappedSwap,
        tracker: &ReaderEpochTracker,
    ) -> Result<SwapEpoch> {
        ensure!(!tracker.has_active_pins(), "map pinned");
        ensure!(
            matches!(&self.transaction(swap)?.phase, Phase::Pulling { repacked } if repacked.iter().all(|&done| done)),
            "missing card repack or pair already published"
        );
        let layer = self.layers.get_mut(&swap.layer_id).context("missing layer")?;
        let h = swap.promote;
        layer.set_expert_bundle(h, Some(swap.dst));
        layer.spark_resident[h / 64] &= !(1 << (h % 64));
        if let Err(err) = layer.validate() {
            layer.set_expert_bundle(h, None);
            layer.spark_resident[h / 64] |= 1 << (h % 64);
            return Err(err);
        }
        self.global_epoch = swap.before.next();
        layer.layer_epoch = self.global_epoch;
        self.capped_swap.as_mut().unwrap().phase = Phase::Draining;
        Ok(self.global_epoch)
    }

    /// Call only after all lanes' last-wave replies and every rank's compute
    /// and export drains. RTX reader retirement is independently required.
    pub fn begin_capped_return_after_spark_drain(
        &mut self,
        swap: CappedSwap,
        tracker: &ReaderEpochTracker,
    ) -> Result<()> {
        let tx = self.transaction(swap)?;
        ensure!(
            matches!(tx.phase, Phase::Draining) && tracker.is_retired(swap.before),
            "old map not drained or wrong return phase"
        );
        tx.phase = Phase::Returning { committed: vec![false; tx.generations.len()] };
        Ok(())
    }

    /// Only validated Commit or reconciled Status receipts count. A duplicate
    /// receipt cannot stand in for another rank.
    pub fn confirm_capped_commit(&mut self, swap: CappedSwap, rank: usize, generation: u64) -> Result<()> {
        let tx = self.transaction(swap)?;
        ensure!(tx.generations.get(rank) == Some(&generation), "wrong rank or generation");
        let Phase::Returning { committed } = &mut tx.phase else {
            anyhow::bail!("not returning");
        };
        committed[rank] = true;
        Ok(())
    }

    /// Boundary B. The source stays outside the free queues until all old
    /// readers retire, including any GPU steps issued between A and B.
    pub fn finish_capped_swap(
        &mut self,
        swap: CappedSwap,
        tracker: &ReaderEpochTracker,
    ) -> Result<SwapEpoch> {
        ensure!(!tracker.has_active_pins(), "map pinned");
        ensure!(
            matches!(&self.transaction(swap)?.phase, Phase::Returning { committed } if committed.iter().all(|&done| done)),
            "missing rank commits"
        );
        let layer = self.layers.get_mut(&swap.layer_id).context("missing layer")?;
        let v = swap.victim;
        layer.spark_resident[v / 64] |= 1 << (v % 64);
        layer.set_expert_bundle(v, None);
        if let Err(err) = layer.validate() {
            layer.set_expert_bundle(v, Some(swap.source));
            layer.spark_resident[v / 64] &= !(1 << (v % 64));
            return Err(err);
        }
        self.retiring.push(RetiringBundle {
            layer_id: swap.layer_id,
            expert_id: v,
            bundle: swap.source,
            retire_after: self.global_epoch,
        });
        self.global_epoch = self.global_epoch.next();
        layer.layer_epoch = self.global_epoch;
        self.capped_swap = None;
        Ok(self.global_epoch)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::tests::make_synthetic_layer_init;
    use super::*;

    fn table(caps: [usize; 3]) -> Result<(MasterResidentTable, Vec<Fitq2TargetGeometry>)> {
        let (init, cards) = layer_and_cards(caps, &[2, 3, 4, 5])?;
        let topology = OnlinePullTopology { rtx_world: 2, spark_world: 2, routed_tp: 2 };
        Ok((MasterResidentTable::new_capped(vec![init], 2, topology)?, cards))
    }

    fn layer_and_cards(
        caps: [usize; 3],
        backed: &[usize],
    ) -> Result<(MasterLayerInit, Vec<Fitq2TargetGeometry>)> {
        let (mut init, geometry) = make_synthetic_layer_init(3, 6, &[0, 1], 0);
        init.spark_resident = Some(build_resident_bitset(6, backed)?);
        init.layout.world = 2;
        init.layout.projection_counts[0] = caps;
        // Permute down locals independently from gate/up.
        init.descriptor_map.swap(12, 13);
        let mut cards = Vec::new();
        for rank in 0..2 {
            cards.push(Fitq2TargetGeometry::from_routed_shard(
                3,
                2,
                rank,
                geometry.hidden,
                2 * geometry.local_intermediate,
                6,
                true,
                geometry.tile_order,
                geometry.tiers.clone(),
                vec![caps],
            )?);
        }
        Ok((init, cards))
    }

    #[test]
    fn second_spare_cannot_bypass_retiring_rotation_rows() -> Result<()> {
        let (mut m, cards) = table([4; 3])?;
        let mut tracker = ReaderEpochTracker::new(1)?;
        let s = m.reserve_capped_swap(PromotionId(1), 3, 2, 0, &cards, &[7, 9])?.unwrap();
        for card in 0..2 {
            m.capped_repacked(s, card)?;
        }
        let a = m.publish_capped_pair(s, &tracker)?;
        tracker.record_step_fence(a, 42);
        m.begin_capped_return_after_spark_drain(s, &tracker)?;
        m.confirm_capped_commit(s, 0, 7)?;
        m.confirm_capped_commit(s, 1, 9)?;
        m.finish_capped_swap(s, &tracker)?;
        assert!(m.reclaim_retired(&tracker)?.is_empty());
        let l = m.layer(3).unwrap();
        assert_eq!(l.fc1_free[0], vec![3]);
        assert_eq!(l.fc2_free[0], vec![3]);
        assert!(m.reserve_capped_swap(PromotionId(2), 3, 0, 2, &cards, &[8, 10])?.is_none());
        tracker.poll_step_fences(|id| Ok(id == 42))?;
        assert_eq!(m.reclaim_retired(&tracker)?, [(3, 0)]);
        let reverse = m.reserve_capped_swap(PromotionId(3), 3, 0, 2, &cards, &[8, 10])?.unwrap();
        assert_eq!((reverse.dst.fc1_local, reverse.dst.fc2_local), (3, 3));
        Ok(())
    }

    #[test]
    fn capped_admission_requires_ep1_sole_victim_and_exclusive_reservation() -> Result<()> {
        let (init, cards) = layer_and_cards([4; 3], &[0, 1, 2, 3, 4, 5])?;
        let mut complete = MasterResidentTable::new(vec![init], 2)?;
        assert!(complete.reserve_capped_swap(PromotionId(1), 3, 2, 0, &cards, &[7, 9]).is_err());
        let (init, _) = layer_and_cards([4; 3], &[2, 3, 4, 5])?;
        let ep2 = OnlinePullTopology { rtx_world: 2, spark_world: 2, routed_tp: 1 };
        let mut split = MasterResidentTable::new_capped(vec![init], 2, ep2)?;
        assert!(split.reserve_capped_swap(PromotionId(1), 3, 2, 0, &cards, &[7, 9]).is_err());

        let (init, _) = layer_and_cards([4; 3], &[1, 2, 3, 4, 5])?;
        let ep1 = OnlinePullTopology { rtx_world: 2, spark_world: 2, routed_tp: 2 };
        let mut m = MasterResidentTable::new_capped(vec![init], 2, ep1)?;
        assert!(m.reserve_capped_swap(PromotionId(0), 3, 2, 0, &cards, &[7, 9]).is_err());
        assert!(m.reserve_capped_swap(PromotionId(1), 3, 2, 0, &cards, &[7, 0]).is_err());
        assert!(m.reserve_capped_swap(PromotionId(2), 3, 2, 1, &cards, &[7, 9]).is_err());
        let key = m.layer(3).unwrap().expert_keys[1];
        let ordinary = m.reserve_dest_bundle(3, key)?.unwrap();
        assert!(m.reserve_capped_swap(PromotionId(3), 3, 2, 0, &cards, &[7, 9]).is_err());
        m.release_unused_bundle(3, ordinary)?;
        let swap = m.reserve_capped_swap(PromotionId(4), 3, 2, 0, &cards, &[7, 9])?.unwrap();
        assert!(m.reserve_dest_bundle(3, key).is_err());
        m.cancel_capped_after_drain(swap)?;
        Ok(())
    }

    #[test]
    fn two_boundaries_keep_sole_source_until_all_commits_and_last_reader() -> Result<()> {
        let (mut m, cards) = table([3; 3])?;
        let mut tracker = ReaderEpochTracker::new(2)?;
        let s = m.reserve_capped_swap(PromotionId(1), 3, 2, 0, &cards, &[7, 9])?.unwrap();
        assert_eq!((s.source.fc1_local, s.source.fc2_local), (0, 1));
        assert_eq!((s.dst.fc1_local, s.dst.fc2_local), (2, 2));
        assert!(m.cancel_promotion(3, s.dst, s.id).is_err());
        m.capped_repacked(s, 0)?;
        m.capped_repacked(s, 0)?;
        assert!(m.publish_capped_pair(s, &tracker).is_err());
        m.capped_repacked(s, 1)?;
        let pin = tracker.pin_round(s.before);
        assert!(m.publish_capped_pair(s, &tracker).is_err());
        tracker.unpin_round(pin)?;
        tracker.lane_enter(1, s.before)?;
        let a = m.publish_capped_pair(s, &tracker)?;
        assert_eq!(a, SwapEpoch(1));
        assert_eq!(m.changed_layers_since(s.before), [3]);
        let l = m.layer(3).unwrap();
        assert_eq!(l.decode_bundle(0)?, Some(s.source));
        assert_eq!(l.decode_bundle(2)?, Some(s.dst));
        assert_eq!(l.card_only_bitset(), [0b111]);
        assert!(m.cancel_capped_after_drain(s).is_err());
        assert!(m.cancel_promotion(3, s.dst, s.id).is_err());
        assert!(m.confirm_capped_commit(s, 0, 7).is_err());
        assert!(m.begin_capped_return_after_spark_drain(s, &tracker).is_err());
        tracker.lane_leave(1)?;
        tracker.record_step_fence(a, 42);
        m.begin_capped_return_after_spark_drain(s, &tracker)?;
        m.confirm_capped_commit(s, 0, 7)?;
        m.confirm_capped_commit(s, 0, 7)?;
        assert!(m.confirm_capped_commit(s, 1, 7).is_err());
        assert!(m.confirm_capped_commit(CappedSwap { id: PromotionId(2), ..s }, 1, 9).is_err());
        assert!(m.finish_capped_swap(s, &tracker).is_err());
        assert_eq!(m.layer(3).unwrap().card_only_bitset(), [0b111]);
        m.confirm_capped_commit(s, 1, 9)?;
        let pin = tracker.pin_round(a);
        assert!(m.finish_capped_swap(s, &tracker).is_err());
        tracker.unpin_round(pin)?;
        assert_eq!(m.finish_capped_swap(s, &tracker)?, SwapEpoch(2));
        assert_eq!(m.changed_layers_since(a), [3]);
        let l = m.layer(3).unwrap();
        assert_eq!(l.resident_experts(), [1, 2]);
        assert!(l.is_spark_resident(0) && !l.is_spark_resident(2));
        assert_eq!(m.retiring_count(), 1);
        assert!(m.reclaim_retired(&tracker)?.is_empty());
        assert!(m.reserve_capped_swap(PromotionId(2), 3, 0, 2, &cards, &[8, 10])?.is_none());
        tracker.poll_step_fences(|id| Ok(id == 42))?;
        assert_eq!(m.reclaim_retired(&tracker)?, [(3, 0)]);
        let reverse = m.reserve_capped_swap(PromotionId(3), 3, 0, 2, &cards, &[8, 10])?.unwrap();
        assert_eq!((reverse.source, reverse.dst), (s.dst, s.source));
        Ok(())
    }

    #[test]
    fn refusal_and_drained_cancel_preserve_both_queues() -> Result<()> {
        for caps in [[3, 3, 2], [2, 2, 3]] {
            let (mut m, cards) = table(caps)?;
            assert!(m.reserve_capped_swap(PromotionId(1), 3, 2, 0, &cards, &[7, 9])?.is_none());
            let l = m.layer(3).unwrap();
            assert_eq!((l.fc1_free[0].len(), l.fc2_free[0].len()), (caps[1] - 2, caps[2] - 2));
        }
        let (mut m, mut cards) = table([3; 3])?;
        cards[1].projection_counts[0][0] = 2;
        assert!(m.reserve_capped_swap(PromotionId(1), 3, 2, 0, &cards, &[7, 9]).is_err());
        cards[1].projection_counts[0][0] = 3;
        assert!(m.reserve_capped_swap(PromotionId(1), 3, 2, 0, &cards, &[7, 9]).is_err());
        assert!(m.reserve_capped_swap(PromotionId(2), 3, 2, 0, &cards, &[7]).is_err());
        let s = m.reserve_capped_swap(PromotionId(3), 3, 2, 0, &cards, &[7, 9])?.unwrap();
        m.cancel_capped_after_drain(s)?;
        assert!(m.cancel_capped_after_drain(s).is_err());
        assert!(m.reserve_capped_swap(s.id, 3, 2, 0, &cards, &[7, 9]).is_err());
        let t = m.reserve_capped_swap(PromotionId(4), 3, 2, 0, &cards, &[7, 9])?.unwrap();
        assert_eq!(s.dst, t.dst);
        m.quarantine_capped_swap(t)?;
        assert!(m.cancel_capped_after_drain(t).is_err());
        assert_eq!(m.global_epoch(), SwapEpoch(0));
        assert_eq!(m.layer(3).unwrap().resident_experts(), [0, 1]);
        Ok(())
    }

    #[test]
    fn interrupted_overwrite_quarantines_both_live_bundles() -> Result<()> {
        let (mut m, cards) = table([4; 3])?;
        let tracker = ReaderEpochTracker::new(1)?;
        let s = m.reserve_capped_swap(PromotionId(1), 3, 2, 0, &cards, &[7, 9])?.unwrap();
        for card in 0..2 {
            m.capped_repacked(s, card)?;
        }
        m.publish_capped_pair(s, &tracker)?;
        m.begin_capped_return_after_spark_drain(s, &tracker)?;
        m.confirm_capped_commit(s, 0, 7)?;
        m.quarantine_capped_swap(s)?;
        assert!(m.confirm_capped_commit(s, 1, 9).is_err());
        assert!(m.finish_capped_swap(s, &tracker).is_err());
        assert!(m.cancel_capped_after_drain(s).is_err());
        let err = m.reserve_capped_swap(PromotionId(2), 3, 3, 1, &cards, &[8, 10]).unwrap_err();
        assert!(err.to_string().contains("quarantined"));
        assert!(m.quarantine_capped_swap(s).unwrap_err().to_string().contains("quarantined"));
        assert_eq!(m.layer(3).unwrap().card_only_bitset(), [0b111]);
        assert_eq!(m.retiring_count(), 0);
        Ok(())
    }
}
