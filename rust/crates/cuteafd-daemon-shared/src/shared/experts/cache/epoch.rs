//! Epoch-fenced slot retirement, `#1518` seam-safe staging allocator, and complete-layer
//! master resident table for `#1520` Step 3 online expert swapping.
//!
//! Enforces every mandatory safety invariant:
//! - **Idle lanes (`None`) never block retirement** (`> K_stage` swaps succeed cleanly).
//! - **In-flight GPU steps pin their active epoch until their non-blocking completion fence
//!   queries `Ready`** — ZERO `stream.drain()` stalls on the hot decode path!
//! - **`#1518` seam rules (Claude `#50079` / comment `#20625`)**:
//!   1. `State::Failed(Failure::Link)` ends only that ticket (expert stays on Spark for now);
//!      it does NOT mark the transport down.
//!   2. `State::Cancelling` blocks staging slot reuse until the ticket reaches a terminal
//!      `ended()` state; unproven/permanent `Cancelling` transitions the staging slot to
//!      permanent `Quarantined` for the rest of the process.
//!   3. Pre-enqueue ownership transfer: `Pulling -> Repacking` calls `close(ticket)` ONCE
//!      before enqueuing GPU repack copies; any abort during `Repacking` enters
//!      `AbortingRepack` and holds the slot + destination bundle until the repack fence is
//!      proven complete (or permanently `Quarantined` if event query/drain fails!).

use super::policy::{ExpertCodePair, LayerPolicySpec, SwapPoolKey, WidthClass};
use crate::shared::experts::exl3::execution::validate_slot_layer;
use crate::shared::experts::pull::Ticket;
use anyhow::{ensure, Context, Result};
use cuteafd_core::expert_cache::{
    build_complete_spark_resident_bitset, build_resident_bitset, resident_bitset_words,
    SparkPoolMode, V1_MAX_LOCAL_SLOTS_PER_LAYER,
};
use cuteafd_loader_placement::V41Exl3Residency;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Monotonic residency table commit epoch (`0` = initial post-startup state).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SwapEpoch(pub u64);

impl SwapEpoch {
    pub fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }
}

/// Unique identifier for one online promotion attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PromotionId(pub u64);

/// Opaque token identifying one active round-level map snapshot pin (`#1520` Step 4 Option C3).
///
/// While at least one [`MapPinId`] is active in [`ReaderEpochTracker`]:
/// - The pinned [`SwapEpoch`] participates in [`ReaderEpochTracker::min_active_epoch`] so no slot
///   belonging to the pinned map can be reclaimed or overwritten by background repacks.
/// - [`super::OnlineSwapCoordinator`] keeps `#1518` RDMA pulls and async GPU repacks running in
///   parallel into unreferenced destination slots while deferring atomic map commits to the safe
///   unpinned round boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MapPinId(pub u64);

/// Physical local slot indices inside one partial layer's fixed FITQ 2.0 weight arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SlotBundle {
    pub fc1_tier: usize,
    pub fc1_local: usize,
    pub fc2_tier: usize,
    pub fc2_local: usize,
}

/// Evicted slot bundle awaiting completion of all active readers & GPU steps with `epoch <= retire_after`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetiringBundle {
    pub layer_id: usize,
    pub expert_id: usize,
    pub bundle: SlotBundle,
    pub retire_after: SwapEpoch,
}

/// Non-blocking epoch tracker combining logical decode lanes, round-level map snapshot pins, and
/// in-flight GPU step fences.
///
/// An idle lane holds `None` and NEVER blocks slot reclamation. An active lane, an active
/// speculative round pin (`#1520` Step 4 Option C3), or an in-flight GPU decode/verify step pins
/// its `SwapEpoch` until it leaves / unpins / its non-blocking event fence reports complete.
#[derive(Debug)]
pub struct ReaderEpochTracker {
    lanes: Vec<Option<SwapEpoch>>,
    /// FIFO of `(epoch_used_by_step, fence_id)` for GPU steps submitted on the engine stream.
    in_flight_steps: VecDeque<(SwapEpoch, u64)>,
    /// Active round-level pinned-map reader leases across draft + verify + rollback/commit.
    pinned_rounds: BTreeMap<MapPinId, SwapEpoch>,
    next_pin_id: u64,
}

impl ReaderEpochTracker {
    pub fn new(num_lanes: usize) -> Result<Self> {
        ensure!(num_lanes > 0, "ReaderEpochTracker requires at least one lane");
        Ok(Self {
            lanes: vec![None; num_lanes],
            in_flight_steps: VecDeque::new(),
            pinned_rounds: BTreeMap::new(),
            next_pin_id: 1,
        })
    }

    /// Pin `epoch` for a speculative draft+verify round, preventing slot reclamation for any slot
    /// referenced by `epoch` until [`Self::unpin_round`] releases the returned [`MapPinId`].
    pub fn pin_round(&mut self, epoch: SwapEpoch) -> MapPinId {
        let id = MapPinId(self.next_pin_id);
        self.next_pin_id = self.next_pin_id.wrapping_add(1).max(1);
        self.pinned_rounds.insert(id, epoch);
        id
    }

    /// Release an active round-level map pin. Fails closed on an unknown or double-released token.
    pub fn unpin_round(&mut self, id: MapPinId) -> Result<SwapEpoch> {
        self.pinned_rounds
            .remove(&id)
            .with_context(|| format!("unknown or already-released map pin {id:?}"))
    }

    pub fn has_active_pins(&self) -> bool {
        !self.pinned_rounds.is_empty()
    }

    pub fn active_pin_count(&self) -> usize {
        self.pinned_rounds.len()
    }

    /// Smallest epoch pinned by any active speculative round, or `None` when unpinned.
    pub fn pinned_epoch(&self) -> Option<SwapEpoch> {
        self.pinned_rounds.values().copied().min()
    }

    pub fn lane_count(&self) -> usize {
        self.lanes.len()
    }

    pub fn lane_enter(&mut self, lane: usize, epoch: SwapEpoch) -> Result<()> {
        let slot = self
            .lanes
            .get_mut(lane)
            .with_context(|| format!("invalid decode lane {lane}"))?;
        *slot = Some(epoch);
        Ok(())
    }

    pub fn lane_leave(&mut self, lane: usize) -> Result<()> {
        let slot = self
            .lanes
            .get_mut(lane)
            .with_context(|| format!("invalid decode lane {lane}"))?;
        *slot = None;
        Ok(())
    }

    /// Lock ALL logical lanes (`0..lane_count()`) to the exact same [`SwapEpoch`] at a
    /// synchronized multi-card step boundary (`#1657`).
    pub fn enter_all_lanes(&mut self, epoch: SwapEpoch) {
        for slot in &mut self.lanes {
            *slot = Some(epoch);
        }
    }

    /// Release ALL logical lanes (`None` while idle so idle cards never block slot retirement).
    pub fn leave_all_lanes(&mut self) {
        for slot in &mut self.lanes {
            *slot = None;
        }
    }

    pub fn lane_epoch(&self, lane: usize) -> Option<SwapEpoch> {
        self.lanes.get(lane).copied().flatten()
    }

    /// Record an in-flight GPU step executing against `epoch` with completion fence `fence_id`.
    pub fn record_step_fence(&mut self, epoch: SwapEpoch, fence_id: u64) {
        self.in_flight_steps.push_back((epoch, fence_id));
    }

    /// Poll in-flight step fences in FIFO order using non-blocking `is_complete(fence_id)`.
    /// Stops at the first uncompleted fence (stream order). Returns number of steps retired.
    pub fn poll_step_fences<F>(&mut self, mut is_complete: F) -> Result<usize>
    where
        F: FnMut(u64) -> Result<bool>,
    {
        let mut retired = 0usize;
        while let Some(&(_, fence_id)) = self.in_flight_steps.front() {
            if is_complete(fence_id)? {
                self.in_flight_steps.pop_front();
                retired += 1;
            } else {
                break;
            }
        }
        Ok(retired)
    }

    pub fn in_flight_step_count(&self) -> usize {
        self.in_flight_steps.len()
    }

    /// Smallest epoch still referenced by any active lane, active round pin, or uncompleted GPU
    /// step, or `None` if idle.
    pub fn min_active_epoch(&self) -> Option<SwapEpoch> {
        let lane_min = self.lanes.iter().filter_map(|&e| e).min();
        let step_min = self.in_flight_steps.iter().map(|&(e, _)| e).min();
        let pin_min = self.pinned_rounds.values().copied().min();
        [lane_min, step_min, pin_min].into_iter().flatten().min()
    }

    /// Returns `true` iff no active lane, round pin, or in-flight GPU step can still read `retire_after`.
    pub fn is_retired(&self, retire_after: SwapEpoch) -> bool {
        self.min_active_epoch()
            .is_none_or(|min_active| min_active > retire_after)
    }
}

/// Lifecycle state of one fixed staging slot inside the card's registered `experts/pull-area`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StagingSlotState {
    Free,
    Pulling {
        promotion_id: PromotionId,
        ticket: Ticket,
        layer_id: usize,
        promote_expert: usize,
        evict_expert: usize,
        codes: ExpertCodePair,
        dst_bundle: SlotBundle,
        started_ns: u64,
    },
    /// Ticket was cancelled or transport stopped without drain proof: `#1518` may still land
    /// RDMA writes into this byte range until `state(ticket).ended()` becomes true!
    Cancelling {
        promotion_id: PromotionId,
        ticket: Ticket,
        layer_id: usize,
        promote_expert: usize,
        evict_expert: usize,
        dst_bundle: SlotBundle,
        since_ns: u64,
    },
    /// Pull completed cleanly, `close(ticket)` was ALREADY called ONCE, and async GPU repack
    /// copies from this staging slot into `dst_bundle` are running on `repack_stream`.
    Repacking {
        promotion_id: PromotionId,
        layer_id: usize,
        promote_expert: usize,
        evict_expert: usize,
        codes: ExpertCodePair,
        dst_bundle: SlotBundle,
        repack_fence_id: u64,
    },
    /// Repack was aborted while GPU copies were in flight: hold staging slot and `dst_bundle`
    /// until `repack_fence_id` completes (or quarantine permanently if query/drain fails!).
    AbortingRepack {
        promotion_id: PromotionId,
        layer_id: usize,
        promote_expert: usize,
        evict_expert: usize,
        dst_bundle: SlotBundle,
        repack_fence_id: u64,
    },
    /// Permanently quarantined until process exit (unproven `Cancelling` drain or failed repack
    /// event query/drain). Never reused or overwritten!
    Quarantined {
        reason: &'static str,
    },
}

/// Per-card transfer lifecycle inside one staging slot of a `1..=2` card swap (`#1657`).
///
/// A swap commits into [`MasterResidentTable`] ONLY once ALL cards reach [`Self::RepackReady`].
/// If ANY card fails, cancels, or quarantines, every peer card aborts cleanly and the slot stays
/// held until ALL cards reach a terminal state (`Aborted` or `Quarantined`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CardTransferState {
    Pulling {
        ticket: Ticket,
    },
    Cancelling {
        ticket: Ticket,
        since_ns: u64,
    },
    Repacking {
        repack_fence_id: u64,
    },
    AbortingRepack {
        repack_fence_id: u64,
    },
    RepackReady,
    Aborted,
    Quarantined {
        reason: &'static str,
        /// `true` iff GPU DMA into `dst_bundle` on this card may still be in flight. When `true`
        /// on ANY card, `dst_bundle` is permanently retained and never returned to
        /// [`MasterResidentTable`].
        bundle_tainted: bool,
    },
}

impl CardTransferState {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Aborted | Self::Quarantined { .. })
    }
}

/// Fixed-slot allocator for `1..=2` cards' registered `experts/pull-area` (`#1518` seam contract).
#[derive(Debug)]
pub struct StagingAllocator {
    card_slot_strides: Vec<u64>,
    slots: Vec<StagingSlotState>,
}

impl StagingAllocator {
    pub fn new(slot_count: usize, slot_stride_bytes: u64) -> Result<Self> {
        Self::new_multi_card(slot_count, vec![slot_stride_bytes])
    }

    pub fn new_multi_card(slot_count: usize, card_slot_strides: Vec<u64>) -> Result<Self> {
        ensure!(
            slot_count > 0
                && !card_slot_strides.is_empty()
                && card_slot_strides.len() <= crate::shared::experts::pull::CARDS
                && card_slot_strides.iter().all(|&s| s > 0 && s % 4096 == 0),
            "invalid StagingAllocator geometry ({slot_count} slots x {card_slot_strides:?} B)"
        );
        Ok(Self {
            card_slot_strides,
            slots: vec![StagingSlotState::Free; slot_count],
        })
    }

    pub fn card_count(&self) -> usize {
        self.card_slot_strides.len()
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    pub fn slot_stride_bytes(&self) -> u64 {
        self.card_slot_strides[0]
    }

    pub fn slot_stride_bytes_for_card(&self, card: usize) -> Option<u64> {
        self.card_slot_strides.get(card).copied()
    }

    pub fn slot_offset(&self, slot: usize) -> Option<u64> {
        self.slot_offset_for_card(0, slot)
    }

    pub fn slot_offset_for_card(&self, card: usize, slot: usize) -> Option<u64> {
        (slot < self.slots.len())
            .then(|| (slot as u64).checked_mul(*self.card_slot_strides.get(card)?))
            .flatten()
    }

    /// Synchronize slot summary state from the multi-card coordinator (refuses un-quarantining).
    pub(crate) fn set_slot_state(&mut self, slot: usize, next: StagingSlotState) -> Result<()> {
        let entry = self.slots.get_mut(slot).context("invalid staging slot")?;
        ensure!(
            !matches!(entry, StagingSlotState::Quarantined { .. }),
            "refusing to mutate permanently quarantined staging slot {slot}"
        );
        *entry = next;
        Ok(())
    }

    pub fn state(&self, slot: usize) -> Option<&StagingSlotState> {
        self.slots.get(slot)
    }

    pub fn states(&self) -> &[StagingSlotState] {
        &self.slots
    }

    pub fn free_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| matches!(s, StagingSlotState::Free))
            .count()
    }

    pub fn active_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    StagingSlotState::Pulling { .. }
                        | StagingSlotState::Cancelling { .. }
                        | StagingSlotState::Repacking { .. }
                        | StagingSlotState::AbortingRepack { .. }
                )
            })
            .count()
    }

    pub fn quarantined_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| matches!(s, StagingSlotState::Quarantined { .. }))
            .count()
    }

    pub fn cancelling_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| matches!(s, StagingSlotState::Cancelling { .. }))
            .count()
    }

    /// Find the lowest-index `Free` slot (never returns `Cancelling`, `AbortingRepack`, or `Quarantined`).
    pub fn first_free_slot(&self) -> Option<usize> {
        self.slots
            .iter()
            .position(|s| matches!(s, StagingSlotState::Free))
    }

    /// Transition `Free -> Pulling`.
    #[allow(clippy::too_many_arguments)]
    pub fn occupy_pulling(
        &mut self,
        slot: usize,
        promotion_id: PromotionId,
        ticket: Ticket,
        layer_id: usize,
        promote_expert: usize,
        evict_expert: usize,
        codes: ExpertCodePair,
        dst_bundle: SlotBundle,
        started_ns: u64,
    ) -> Result<()> {
        let entry = self.slots.get_mut(slot).context("invalid staging slot")?;
        ensure!(
            matches!(entry, StagingSlotState::Free),
            "staging slot {slot} is not Free ({entry:?})"
        );
        *entry = StagingSlotState::Pulling {
            promotion_id,
            ticket,
            layer_id,
            promote_expert,
            evict_expert,
            codes,
            dst_bundle,
            started_ns,
        };
        Ok(())
    }

    /// Transition `Pulling -> Cancelling` (slot remains UNUSABLE until terminal `ended()` state).
    pub fn mark_cancelling(&mut self, slot: usize, now_ns: u64) -> Result<()> {
        let entry = self.slots.get_mut(slot).context("invalid staging slot")?;
        match *entry {
            StagingSlotState::Pulling {
                promotion_id,
                ticket,
                layer_id,
                promote_expert,
                evict_expert,
                dst_bundle,
                ..
            } => {
                *entry = StagingSlotState::Cancelling {
                    promotion_id,
                    ticket,
                    layer_id,
                    promote_expert,
                    evict_expert,
                    dst_bundle,
                    since_ns: now_ns,
                };
                Ok(())
            }
            StagingSlotState::Cancelling { .. } => Ok(()),
            _ => anyhow::bail!("cannot transition staging slot {slot} from {entry:?} to Cancelling"),
        }
    }

    /// Pre-enqueue handoff: transition `Pulling -> Repacking` ONLY after `State::Complete` and
    /// after `close(ticket)` has been called once.
    pub fn transition_to_repacking(&mut self, slot: usize, repack_fence_id: u64) -> Result<()> {
        let entry = self.slots.get_mut(slot).context("invalid staging slot")?;
        match *entry {
            StagingSlotState::Pulling {
                promotion_id,
                layer_id,
                promote_expert,
                evict_expert,
                codes,
                dst_bundle,
                ..
            } => {
                *entry = StagingSlotState::Repacking {
                    promotion_id,
                    layer_id,
                    promote_expert,
                    evict_expert,
                    codes,
                    dst_bundle,
                    repack_fence_id,
                };
                Ok(())
            }
            _ => anyhow::bail!("cannot transition staging slot {slot} from {entry:?} to Repacking"),
        }
    }

    /// Transition `Repacking -> AbortingRepack` (holds slot + `dst_bundle` until GPU repack fence drains).
    pub fn mark_aborting_repack(&mut self, slot: usize) -> Result<()> {
        let entry = self.slots.get_mut(slot).context("invalid staging slot")?;
        match *entry {
            StagingSlotState::Repacking {
                promotion_id,
                layer_id,
                promote_expert,
                evict_expert,
                dst_bundle,
                repack_fence_id,
                ..
            } => {
                *entry = StagingSlotState::AbortingRepack {
                    promotion_id,
                    layer_id,
                    promote_expert,
                    evict_expert,
                    dst_bundle,
                    repack_fence_id,
                };
                Ok(())
            }
            _ => anyhow::bail!("cannot transition staging slot {slot} from {entry:?} to AbortingRepack"),
        }
    }

    /// Release a slot back to `Free` once its pull ticket reached terminal `ended()` and was closed,
    /// OR its GPU repack / aborting-repack fence completed cleanly.
    ///
    /// Refuses to free a `Quarantined` slot (fail-closed!).
    pub fn release_free(&mut self, slot: usize) -> Result<StagingSlotState> {
        let entry = self.slots.get_mut(slot).context("invalid staging slot")?;
        ensure!(
            !matches!(entry, StagingSlotState::Quarantined { .. }),
            "refusing to free permanently quarantined staging slot {slot}"
        );
        Ok(std::mem::replace(entry, StagingSlotState::Free))
    }

    /// Permanently quarantine `slot` until process exit (unproven `Cancelling` drain or failed
    /// GPU repack fence/drain). Returns the previous state for cleanup accounting.
    pub fn quarantine(&mut self, slot: usize, reason: &'static str) -> Result<StagingSlotState> {
        let entry = self.slots.get_mut(slot).context("invalid staging slot")?;
        Ok(std::mem::replace(
            entry,
            StagingSlotState::Quarantined { reason },
        ))
    }
}

/// Each class is a FIFO subsequence of the tier queue. Uniform layers always
/// take the front. A local keeps its class through cancellation and retirement.
fn first_matching_slot(
    free: &VecDeque<usize>,
    widths: &[WidthClass],
    class: WidthClass,
) -> Option<usize> {
    free.iter().position(|&local| widths[local] == class)
}

/// Complete host-side descriptor & bitset table for one swappable partial layer.
#[derive(Debug)]
pub struct LayerResidentState {
    pub layer_id: usize,
    pub layout: V41Exl3Residency,
    pub gated: bool,
    pub descriptor_bits: u32,
    expert_keys: Vec<SwapPoolKey>,
    // Stable after startup since every swap preserves the count per key.
    active_pools: BTreeSet<SwapPoolKey>,
    fc1_widths: Vec<Vec<WidthClass>>,
    fc2_widths: Vec<Vec<WidthClass>>,
    /// Complete host `descriptor_map[3 * E]` (`i32`), identical to the device layout.
    pub descriptor_map: Vec<i32>,
    /// Complete host `resident_bitset[ceil(E / 64)]` (`u64`), identical to the device layout.
    pub resident_bitset: Vec<u64>,
    /// Authoritative `ceil(E / 64)` bitset of experts confirmed resident on the Sparks
    /// (`#1657` / `#1564` seam; all-1s across `0..E` under [`SparkPoolMode::Complete`]).
    pub spark_resident: Vec<u64>,
    /// Per-tier free local slots for FC1 (`gate`/`up`, paired when `gated`).
    pub fc1_free: Vec<VecDeque<usize>>,
    /// Per-tier free local slots for FC2 (`down`).
    pub fc2_free: Vec<VecDeque<usize>>,
    /// Per-tier physical local slot capacity (`projection_counts[t][1]` / `[2]`).
    pub fc1_caps: Vec<usize>,
    pub fc2_caps: Vec<usize>,
    /// `SwapEpoch` at which this layer's table last changed.
    pub layer_epoch: SwapEpoch,
    /// Byte offset inside the shared device bitsets buffer (`StaticPartialCache::bitsets`).
    pub bitset_device_offset: usize,
}

impl LayerResidentState {
    pub fn decode_bundle(&self, expert_id: usize) -> Result<Option<SlotBundle>> {
        let e = self.layout.experts;
        ensure!(expert_id < e, "expert {expert_id} >= {e}");
        let mask = (1i32 << self.descriptor_bits) - 1;
        let up_word = self.descriptor_map[e + expert_id];
        let down_word = self.descriptor_map[2 * e + expert_id];
        if up_word < 0 && down_word < 0 {
            if self.gated {
                ensure!(
                    self.descriptor_map[expert_id] < 0,
                    "layer {} expert {expert_id} has gate descriptor without up/down",
                    self.layer_id
                );
            }
            return Ok(None);
        }
        ensure!(
            up_word >= 0 && down_word >= 0,
            "layer {} expert {expert_id} partially mapped (up={up_word}, down={down_word})",
            self.layer_id
        );
        if self.gated {
            ensure!(
                self.descriptor_map[expert_id] == up_word,
                "layer {} expert {expert_id} gate/up descriptors diverge ({} vs {up_word})",
                self.layer_id,
                self.descriptor_map[expert_id]
            );
        }
        Ok(Some(SlotBundle {
            fc1_tier: (up_word >> self.descriptor_bits) as usize,
            fc1_local: (up_word & mask) as usize,
            fc2_tier: (down_word >> self.descriptor_bits) as usize,
            fc2_local: (down_word & mask) as usize,
        }))
    }

    pub fn is_resident(&self, expert_id: usize) -> bool {
        expert_id < self.layout.experts
            && ((self.resident_bitset[expert_id / 64] >> (expert_id % 64)) & 1) != 0
    }

    /// True iff `expert_id` is confirmed resident on the Sparks (always true under
    /// [`SparkPoolMode::Complete`]; `#1564` / `#1661` seam).
    pub fn is_spark_resident(&self, expert_id: usize) -> bool {
        expert_id < self.layout.experts
            && ((self.spark_resident[expert_id / 64] >> (expert_id % 64)) & 1) != 0
    }

    pub fn spark_resident_bitset(&self) -> &[u64] {
        &self.spark_resident
    }

    /// Experts currently held ONLY on the RTX card(s) (`resident & !spark_resident`; always
    /// all-0s under [`SparkPoolMode::Complete`], ready for `#1564` / `#1661`).
    pub fn card_only_bitset(&self) -> Vec<u64> {
        self.resident_bitset
            .iter()
            .zip(&self.spark_resident)
            .map(|(&r, &s)| r & !s)
            .collect()
    }

    /// Residents that also have a confirmed Spark copy (`resident & spark_resident`; equals
    /// `resident_bitset` under [`SparkPoolMode::Complete`], ready for `#1661` loop rules).
    pub fn movable_resident_bitset(&self) -> Vec<u64> {
        self.resident_bitset
            .iter()
            .zip(&self.spark_resident)
            .map(|(&r, &s)| r & s)
            .collect()
    }

    pub fn resident_experts(&self) -> Vec<usize> {
        (0..self.layout.experts)
            .filter(|&eid| self.is_resident(eid))
            .collect()
    }

    pub fn tier_index_for_marker(&self, marker: u32) -> Option<usize> {
        self.layout.tiers.iter().position(|&t| t == marker as usize)
    }

    /// Both projections must have a matching destination before either is popped.
    fn available_slots(&self, key: SwapPoolKey) -> Option<[(usize, usize); 2]> {
        let t1 = self.tier_index_for_marker(key.codes.fc1_marker)?;
        let t2 = self.tier_index_for_marker(key.codes.fc2_marker)?;
        let p1 = first_matching_slot(&self.fc1_free[t1], &self.fc1_widths[t1], key.width_class)?;
        let p2 = first_matching_slot(&self.fc2_free[t2], &self.fc2_widths[t2], key.width_class)?;
        Some([(t1, p1), (t2, p2)])
    }

    fn fits(&self, bundle: SlotBundle, class: WidthClass) -> bool {
        self.fc1_widths[bundle.fc1_tier].get(bundle.fc1_local) == Some(&class)
            && self.fc2_widths[bundle.fc2_tier].get(bundle.fc2_local) == Some(&class)
    }

    fn set_expert_bundle(&mut self, expert_id: usize, bundle: Option<SlotBundle>) {
        let e = self.layout.experts;
        match bundle {
            Some(b) => {
                let fc1_word = ((b.fc1_tier << self.descriptor_bits) | b.fc1_local) as i32;
                let fc2_word = ((b.fc2_tier << self.descriptor_bits) | b.fc2_local) as i32;
                if self.gated {
                    self.descriptor_map[expert_id] = fc1_word;
                }
                self.descriptor_map[e + expert_id] = fc1_word;
                self.descriptor_map[2 * e + expert_id] = fc2_word;
                self.resident_bitset[expert_id / 64] |= 1u64 << (expert_id % 64);
            }
            None => {
                if self.gated {
                    self.descriptor_map[expert_id] = -1;
                }
                self.descriptor_map[e + expert_id] = -1;
                self.descriptor_map[2 * e + expert_id] = -1;
                self.resident_bitset[expert_id / 64] &= !(1u64 << (expert_id % 64));
            }
        }
    }

    pub fn validate(&self) -> Result<()> {
        validate_slot_layer(
            &self.layout,
            self.gated,
            &self.descriptor_map,
            true,
            Some(&self.resident_bitset),
        )?;
        let e = self.layout.experts;
        let full_mask = build_complete_spark_resident_bitset(e)?;
        ensure!(
            self.spark_resident.len() == full_mask.len(),
            "layer {} spark_resident bitset words {} != expected {}",
            self.layer_id,
            self.spark_resident.len(),
            full_mask.len()
        );
        for (w, (&s, (&r, &m))) in self
            .spark_resident
            .iter()
            .zip(self.resident_bitset.iter().zip(&full_mask))
            .enumerate()
        {
            ensure!(
                (s & !m) == 0,
                "layer {} spark_resident word {w} sets out-of-range expert bits ({s:#x})",
                self.layer_id
            );
            ensure!(
                ((r | s) & m) == m,
                "layer {} expert coverage gap in word {w}: resident|spark ({:#x}) != all ({m:#x})",
                self.layer_id,
                r | s
            );
        }
        Ok(())
    }

    /// Serialized little-endian byte payload for `descriptor_map` (`3 * E * 4` bytes).
    pub fn descriptor_map_bytes(&self) -> usize {
        self.descriptor_map.len() * 4
    }

    /// Serialized little-endian byte payload for `resident_bitset` (`ceil(E / 64) * 8` bytes).
    pub fn bitset_bytes(&self) -> usize {
        self.resident_bitset.len() * 8
    }

    /// Write little-endian `descriptor_map` into `dst`.
    pub fn write_descriptor_map_le(&self, dst: &mut [u8]) -> Result<()> {
        ensure!(
            dst.len() == self.descriptor_map_bytes(),
            "descriptor_map staging slice {} != {}",
            dst.len(),
            self.descriptor_map_bytes()
        );
        for (chunk, &word) in dst.chunks_exact_mut(4).zip(&self.descriptor_map) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        Ok(())
    }

    /// Write little-endian `resident_bitset` into `dst`.
    pub fn write_bitset_le(&self, dst: &mut [u8]) -> Result<()> {
        ensure!(
            dst.len() == self.bitset_bytes(),
            "resident_bitset staging slice {} != {}",
            dst.len(),
            self.bitset_bytes()
        );
        for (chunk, &word) in dst.chunks_exact_mut(8).zip(&self.resident_bitset) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        Ok(())
    }
}

/// Authoritative coordinator-side table across all online-swappable partial layers.
#[derive(Debug)]
pub struct MasterResidentTable {
    global_epoch: SwapEpoch,
    spark_pool_mode: SparkPoolMode,
    layers: BTreeMap<usize, LayerResidentState>,
    retiring: Vec<RetiringBundle>,
}

/// Initialization input for one layer inside [`MasterResidentTable`].
#[derive(Debug)]
pub struct MasterLayerInit {
    pub layer_id: usize,
    pub layout: V41Exl3Residency,
    pub gated: bool,
    pub expert_codes: Vec<ExpertCodePair>,
    pub descriptor_map: Vec<i32>,
    pub resident_bitset: Vec<u64>,
    /// Optional explicit Spark-residency bitset (`None` defaults to all-1s for
    /// [`SparkPoolMode::Complete`]; `#1564` seam).
    pub spark_resident: Option<Vec<u64>>,
    pub bitset_device_offset: usize,
}

impl MasterResidentTable {
    /// Construct the master resident table under [`SparkPoolMode::Complete`] and deterministically
    /// unmap up to `k_stage` highest-ID startup resident experts per swappable `(layer, codes)`
    /// pool so every swappable pool begins with free physical destination slots for zero-stall
    /// background repacking.
    pub fn new(inits: Vec<MasterLayerInit>, k_stage: usize) -> Result<Self> {
        Self::new_with_mode(inits, k_stage, SparkPoolMode::Complete)
    }

    /// Construct the master resident table under an explicit [`SparkPoolMode`] (`#1564` seam).
    pub fn new_with_mode(
        inits: Vec<MasterLayerInit>,
        k_stage: usize,
        spark_pool_mode: SparkPoolMode,
    ) -> Result<Self> {
        ensure!(!inits.is_empty(), "MasterResidentTable requires at least one partial layer");
        let mut layers = BTreeMap::new();
        for init in inits {
            let e = init.layout.experts;
            ensure!(
                init.expert_codes.len() == e
                    && init.descriptor_map.len() == 3 * e
                    && init.resident_bitset.len() == resident_bitset_words(e)
                    && init.layout.partial_residency,
                "layer {} invalid online master init",
                init.layer_id
            );
            let complete_spark = build_complete_spark_resident_bitset(e)?;
            let spark_resident = match init.spark_resident {
                Some(bits) => {
                    if spark_pool_mode.is_complete() {
                        ensure!(
                            bits == complete_spark,
                            "layer {} SparkPoolMode::Complete requires all-1s spark_resident bitset",
                            init.layer_id
                        );
                    }
                    bits
                }
                None => complete_spark,
            };
            let descriptor_bits = if e <= 512 { 9 } else { 10 };
            let num_tiers = init.layout.tiers.len();
            ensure!(
                init.layout.projection_counts.len() == num_tiers,
                "layer {} tier/projection_counts mismatch",
                init.layer_id
            );
            let mut fc1_caps = Vec::with_capacity(num_tiers);
            let mut fc2_caps = Vec::with_capacity(num_tiers);
            for counts in &init.layout.projection_counts {
                ensure!(
                    counts[1] <= V1_MAX_LOCAL_SLOTS_PER_LAYER
                        && counts[2] <= V1_MAX_LOCAL_SLOTS_PER_LAYER
                        && (!init.gated || counts[0] == counts[1]),
                    "layer {} invalid v1 slot tier counts {counts:?}",
                    init.layer_id
                );
                fc1_caps.push(counts[1]);
                fc2_caps.push(counts[2]);
            }
            let mut state = LayerResidentState {
                layer_id: init.layer_id,
                layout: init.layout,
                gated: init.gated,
                descriptor_bits,
                expert_keys: init.expert_codes.into_iter().map(ExpertCodePair::uniform).collect(),
                active_pools: BTreeSet::new(),
                fc1_widths: fc1_caps.iter().map(|&n| vec![WidthClass::Uniform; n]).collect(),
                fc2_widths: fc2_caps.iter().map(|&n| vec![WidthClass::Uniform; n]).collect(),
                descriptor_map: init.descriptor_map,
                resident_bitset: init.resident_bitset,
                spark_resident,
                fc1_free: vec![VecDeque::new(); num_tiers],
                fc2_free: vec![VecDeque::new(); num_tiers],
                fc1_caps,
                fc2_caps,
                layer_epoch: SwapEpoch(0),
                bitset_device_offset: init.bitset_device_offset,
            };
            state.validate()?;

            // Populate any initially-unused local slots first, then deterministically unmap up to
            // `k_stage` highest-ID resident experts per swappable `(fc1_tier, fc2_tier)` group
            // while keeping at least 1 resident expert in every active group.
            let mut used_fc1: Vec<Vec<bool>> =
                state.fc1_caps.iter().map(|&c| vec![false; c]).collect();
            let mut used_fc2: Vec<Vec<bool>> =
                state.fc2_caps.iter().map(|&c| vec![false; c]).collect();
            let mut resident_by_key = BTreeMap::<SwapPoolKey, Vec<usize>>::new();
            for eid in 0..e {
                if let Some(bundle) = state.decode_bundle(eid)? {
                    used_fc1[bundle.fc1_tier][bundle.fc1_local] = true;
                    used_fc2[bundle.fc2_tier][bundle.fc2_local] = true;
                    resident_by_key
                        .entry(state.expert_keys[eid])
                        .or_default()
                        .push(eid);
                }
            }
            for (t, flags) in used_fc1.iter().enumerate() {
                for (local, &used) in flags.iter().enumerate() {
                    if !used {
                        state.fc1_free[t].push_back(local);
                    }
                }
            }
            for (t, flags) in used_fc2.iter().enumerate() {
                for (local, &used) in flags.iter().enumerate() {
                    if !used {
                        state.fc2_free[t].push_back(local);
                    }
                }
            }
            for (key, residents) in resident_by_key {
                let Some(t1) = state.tier_index_for_marker(key.codes.fc1_marker) else { continue };
                let Some(t2) = state.tier_index_for_marker(key.codes.fc2_marker) else { continue };
                if !(0..e).any(|eid| !state.is_resident(eid) && state.expert_keys[eid] == key) {
                    continue;
                }
                // Uniform layers keep their existing shared-tier slack and stall accounting.
                if state.fc1_caps[t1] > 1 && state.fc2_caps[t2] > 1 {
                    state.active_pools.insert(key);
                }
                let need_fc1 = k_stage.saturating_sub(state.fc1_free[t1].len());
                let need_fc2 = k_stage.saturating_sub(state.fc2_free[t2].len());
                let unmap = need_fc1.max(need_fc2).min(residents.len() - 1);
                for eid in residents.into_iter().rev().take(unmap) {
                    if let Some(bundle) = state.decode_bundle(eid)? {
                        state.set_expert_bundle(eid, None);
                        state.fc1_free[bundle.fc1_tier].push_back(bundle.fc1_local);
                        state.fc2_free[bundle.fc2_tier].push_back(bundle.fc2_local);
                    }
                }
            }
            // Rebuild exact bitset from descriptor_map & verify every invariant fail-closed.
            let rebuilt_residents = state.resident_experts();
            state.resident_bitset = build_resident_bitset(e, &rebuilt_residents)?;
            state.validate()?;
            ensure!(
                layers.insert(state.layer_id, state).is_none(),
                "duplicate master layer_id {}",
                init.layer_id
            );
        }
        Ok(Self {
            global_epoch: SwapEpoch(0),
            spark_pool_mode,
            layers,
            retiring: Vec::new(),
        })
    }

    pub fn spark_pool_mode(&self) -> SparkPoolMode {
        self.spark_pool_mode
    }

    pub fn global_epoch(&self) -> SwapEpoch {
        self.global_epoch
    }

    pub fn layer(&self, layer_id: usize) -> Option<&LayerResidentState> {
        self.layers.get(&layer_id)
    }

    pub fn layers(&self) -> impl Iterator<Item = (&usize, &LayerResidentState)> {
        self.layers.iter()
    }

    pub fn retiring_count(&self) -> usize {
        self.retiring.len()
    }

    /// Build [`LayerPolicySpec`] snapshots reflecting post-`k_stage` initial residency.
    pub fn policy_specs(&self) -> Vec<LayerPolicySpec> {
        self.layers
            .values()
            .map(|l| LayerPolicySpec {
                layer_id: l.layer_id,
                total_experts: l.layout.experts,
                expert_pools: l.expert_keys.iter()
                    .map(|key| l.active_pools.get(key).copied())
                    .collect(),
                initial_resident: l.resident_experts(),
            })
            .collect()
    }

    /// Set of `(layer_id, pool)` pools that currently have zero free destination slots
    /// (because all `k_stage` slack slots are either reserved in flight or awaiting epoch retirement).
    pub fn pools_without_free_slots(&self) -> BTreeSet<(usize, SwapPoolKey)> {
        let mut blocked = BTreeSet::new();
        for (&layer_id, layer) in &self.layers {
            for &key in &layer.active_pools {
                if layer.available_slots(key).is_none() {
                    blocked.insert((layer_id, key));
                }
            }
        }
        blocked
    }

    /// Pop a free physical `(fc1_local, fc2_local)` destination bundle for `(layer_id, pool)`.
    /// Returns `None` if either pool currently has no free slots (`k_stage` stall).
    pub fn reserve_dest_bundle(
        &mut self,
        layer_id: usize,
        key: SwapPoolKey,
    ) -> Result<Option<SlotBundle>> {
        let layer = self
            .layers
            .get_mut(&layer_id)
            .with_context(|| format!("unknown online layer {layer_id}"))?;
        let Some([(fc1_tier, p1), (fc2_tier, p2)]) = layer.available_slots(key) else {
            return Ok(None);
        };
        let fc1_local = layer.fc1_free[fc1_tier].remove(p1).unwrap();
        let fc2_local = layer.fc2_free[fc2_tier].remove(p2).unwrap();
        Ok(Some(SlotBundle {
            fc1_tier,
            fc1_local,
            fc2_tier,
            fc2_local,
        }))
    }

    /// Return a reserved destination bundle whose pull/repack was cancelled or failed cleanly
    /// (with proven completion of any GPU writes into that bundle).
    pub fn release_unused_bundle(&mut self, layer_id: usize, bundle: SlotBundle) -> Result<()> {
        let layer = self
            .layers
            .get_mut(&layer_id)
            .with_context(|| format!("unknown online layer {layer_id}"))?;
        ensure!(
            bundle.fc1_tier < layer.fc1_free.len()
                && bundle.fc2_tier < layer.fc2_free.len()
                && bundle.fc1_local < layer.fc1_caps[bundle.fc1_tier]
                && bundle.fc2_local < layer.fc2_caps[bundle.fc2_tier],
            "layer {layer_id} released out-of-range slot bundle {bundle:?}"
        );
        ensure!(
            !layer.fc1_free[bundle.fc1_tier].contains(&bundle.fc1_local)
                && !layer.fc2_free[bundle.fc2_tier].contains(&bundle.fc2_local),
            "layer {layer_id} duplicate release of slot bundle {bundle:?}"
        );
        layer.fc1_free[bundle.fc1_tier].push_back(bundle.fc1_local);
        layer.fc2_free[bundle.fc2_tier].push_back(bundle.fc2_local);
        Ok(())
    }

    /// Atomically commit `(promote_expert -> new_bundle, evict_expert -> cold)` at a legal step
    /// boundary. Advances `global_epoch`, stamps `layer.layer_epoch`, validates `validate_slot_layer`
    /// fail-closed (rolling back on error), and enqueues the evicted bundle into `retiring` fenced
    /// on the pre-commit `old_epoch`.
    pub fn commit_swap(
        &mut self,
        layer_id: usize,
        promote_expert: usize,
        evict_expert: usize,
        new_bundle: SlotBundle,
        tracker: &ReaderEpochTracker,
    ) -> Result<(SwapEpoch, bool)> {
        ensure!(
            promote_expert != evict_expert,
            "layer {layer_id} cannot swap expert {promote_expert} with itself"
        );
        let old_epoch = self.global_epoch;
        let next_epoch = old_epoch.next();
        let layer = self
            .layers
            .get_mut(&layer_id)
            .with_context(|| format!("unknown online layer {layer_id}"))?;
        ensure!(
            !layer.is_resident(promote_expert),
            "layer {layer_id} promote_expert {promote_expert} is already resident"
        );
        ensure!(
            layer.is_spark_resident(promote_expert),
            "layer {layer_id} promote_expert {promote_expert} is not resident on Spark"
        );
        ensure!(
            layer.is_spark_resident(evict_expert),
            "layer {layer_id} evict_expert {evict_expert} has no confirmed Spark copy; refusing unbacked eviction"
        );
        let evicted_bundle = layer
            .decode_bundle(evict_expert)?
            .with_context(|| format!("layer {layer_id} evict_expert {evict_expert} is not resident"))?;
        ensure!(
            layer.expert_keys[promote_expert] == layer.expert_keys[evict_expert],
            "layer {layer_id} planar code mismatch or width mismatch between promote {promote_expert} and evict {evict_expert}"
        );
        ensure!(
            layer.tier_index_for_marker(layer.expert_keys[promote_expert].codes.fc1_marker)
                == Some(new_bundle.fc1_tier)
                && layer.tier_index_for_marker(layer.expert_keys[promote_expert].codes.fc2_marker)
                    == Some(new_bundle.fc2_tier),
            "layer {layer_id} destination bundle {new_bundle:?} tier disagrees with expert {promote_expert} codes"
        );

        let class = layer.expert_keys[promote_expert].width_class;
        ensure!(
            layer.fits(new_bundle, class) && layer.fits(evicted_bundle, class),
            "layer {layer_id} destination or victim slot disagrees with width {class:?}"
        );
        let saved_desc = layer.descriptor_map.clone();
        let saved_bits = layer.resident_bitset.clone();
        layer.set_expert_bundle(evict_expert, None);
        layer.set_expert_bundle(promote_expert, Some(new_bundle));
        if let Err(err) = layer.validate() {
            layer.descriptor_map = saved_desc;
            layer.resident_bitset = saved_bits;
            return Err(err).context("online swap commit violated FITQ 2.0 slot invariants");
        }
        layer.layer_epoch = next_epoch;
        self.global_epoch = next_epoch;

        // If no active lane or in-flight GPU step can still read `old_epoch`, reclaim immediately!
        if tracker.is_retired(old_epoch) {
            layer.fc1_free[evicted_bundle.fc1_tier].push_back(evicted_bundle.fc1_local);
            layer.fc2_free[evicted_bundle.fc2_tier].push_back(evicted_bundle.fc2_local);
            Ok((next_epoch, false))
        } else {
            self.retiring.push(RetiringBundle {
                layer_id,
                expert_id: evict_expert,
                bundle: evicted_bundle,
                retire_after: old_epoch,
            });
            Ok((next_epoch, true))
        }
    }

    /// Reclaim all retiring bundles whose `retire_after` epoch has drained from every active lane
    /// and in-flight GPU step. Returns `(layer_id, expert_id)` pairs reclaimed.
    pub fn reclaim_retired(&mut self, tracker: &ReaderEpochTracker) -> Result<Vec<(usize, usize)>> {
        let mut reclaimed = Vec::new();
        let pending = std::mem::take(&mut self.retiring);
        let mut still_retiring = Vec::with_capacity(pending.len());
        for entry in pending {
            if tracker.is_retired(entry.retire_after) {
                self.release_unused_bundle(entry.layer_id, entry.bundle)?;
                reclaimed.push((entry.layer_id, entry.expert_id));
            } else {
                still_retiring.push(entry);
            }
        }
        self.retiring = still_retiring;
        Ok(reclaimed)
    }

    /// Ascending layer IDs whose complete tables changed after `since` (complete-layer sync
    /// eliminates any risk of a slow lane missing intermediate flips!).
    pub fn changed_layers_since(&self, since: SwapEpoch) -> Vec<usize> {
        self.layers
            .values()
            .filter(|l| l.layer_epoch > since)
            .map(|l| l.layer_id)
            .collect()
    }

    /// Total staging bytes required to hold complete `(descriptor_map + resident_bitset)` copies
    /// for all tracked partial layers in one mapped pinned host buffer (`OWNER_LANE_META_STAGE`).
    pub fn total_lane_meta_stage_bytes(&self) -> usize {
        self.layers
            .values()
            .map(|l| l.descriptor_map_bytes() + l.bitset_bytes())
            .sum()
    }
}

#[cfg(test)]
#[test]
fn width_matching_is_atomic_across_permuted_projection_slots() -> Result<()> {
    let (init, _) = super::tests::make_synthetic_layer_init(3, 6, &[0, 1, 2], 0);
    let codes = init.expert_codes[0];
    let small = WidthClass::Compact(std::num::NonZeroUsize::new(4).unwrap());
    let large = WidthClass::Compact(std::num::NonZeroUsize::new(8).unwrap());
    let key = SwapPoolKey { codes, width_class: small };
    let mut master = MasterResidentTable::new(vec![init], 2)?;
    let layer = master.layers.get_mut(&3).unwrap();
    // Both FIFOs start [2, 1]. Only FC1 has a small slot.
    layer.fc1_widths[0] = vec![small, small, large];
    layer.fc2_widths[0] = vec![small, large, large];
    layer.expert_keys.fill(key);
    layer.active_pools = [key].into();
    assert_eq!(master.pools_without_free_slots(), [(3, key)].into());
    assert!(master.reserve_dest_bundle(3, key)?.is_none());
    master.layers.get_mut(&3).unwrap().fc2_widths[0][2] = small;
    assert!(master.pools_without_free_slots().is_empty());
    let dst = master.reserve_dest_bundle(3, key)?.unwrap();
    assert_eq!((dst.fc1_local, dst.fc2_local), (1, 2));
    let tracker = ReaderEpochTracker::new(1)?;
    let wrong = SlotBundle { fc2_local: 1, ..dst };
    assert!(master.commit_swap(3, 4, 0, wrong, &tracker).is_err());
    assert_eq!(master.global_epoch(), SwapEpoch(0));
    master.release_unused_bundle(3, dst)?;
    assert_eq!(master.reserve_dest_bundle(3, key)?, Some(dst));
    Ok(())
}
