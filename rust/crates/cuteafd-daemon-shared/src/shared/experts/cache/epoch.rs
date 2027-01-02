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

mod capped;
pub use capped::CappedSwap;

use super::policy::{ExpertCodePair, LayerPolicySpec, SwapPoolKey, WidthClass};
use crate::shared::experts::exl3::execution::{validate_ragged_map, validate_slot_layer};
use crate::shared::experts::pull::Ticket;
use anyhow::{ensure, Context, Result};
use cuteafd_core::expert_balance::Placement;
use cuteafd_core::expert_cache::{
    build_complete_spark_resident_bitset, build_resident_bitset, resident_bitset_words,
    SparkPoolMode, V1_MAX_LOCAL_SLOTS_PER_LAYER,
};
use cuteafd_loader_io::formats::fitq2::{fitq2_marker_tile_bytes, RAGGED_MAX_BLOCKS, RAGGED_MAX_OFFSET};
use cuteafd_loader_placement::placement::{expert_cache::OnlinePullTopology, saved_use::StartOrder};
use cuteafd_loader_placement::{formats::fitq2::compact_slot_blocks, V41Exl3Residency};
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
        pool: SwapPoolKey,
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
        pool: SwapPoolKey,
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
        pool: SwapPoolKey,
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
            pool,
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
                pool,
                dst_bundle,
                ..
            } => {
                *entry = StagingSlotState::Repacking {
                    promotion_id,
                    layer_id,
                    promote_expert,
                    evict_expert,
                    pool,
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

/// Stable physical offsets survive both reserve creation and slot retirement.
/// Logical widths belong to experts, independently of the two physical locals.
#[derive(Debug)]
struct CompactDirectory {
    blocks: Vec<usize>,
    up: Vec<Vec<usize>>,
    down: Vec<Vec<usize>>,
}

/// One logical bundle covers all RTX cards. A live promotion owns both
/// projection slots and pins its exact victim until publication or abort.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SourcePin {
    promote: usize,
    victim: usize,
    source: SlotBundle,
}

#[derive(Debug)]
struct Reservation {
    id: PromotionId,
    dst: SlotBundle,
    pin: Option<SourcePin>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct CompactDestination {
    pub blocks: usize,
    pub up_start: usize,
    pub down_start: usize,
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
    compact: Option<CompactDirectory>,
    reserved: Vec<Reservation>,
    /// Complete host `descriptor_map[3 * E]` (`i32`), identical to the device layout.
    pub descriptor_map: Vec<i32>,
    /// Experts that lie on the card, `ceil(E / 64)` words. The device doesn't get it: the slots are in `descriptor_map`.
    pub resident_bitset: Vec<u64>,
    /// Residents the card computes in decode (#1718), the bitset on the device. The Sparks compute the others.
    decode_on_card: Vec<u64>,
    /// The set to take over at the next boundary at which the map may change; it follows the swaps until then.
    next_decode_on_card: Option<Vec<u64>>,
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
    pub(super) fn resident_codes(&self, expert_id: usize) -> Result<ExpertCodePair> {
        ensure!(self.is_resident(expert_id), "expert {expert_id} is not on RTX");
        Ok(self.expert_keys[expert_id].codes)
    }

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

    /// Where the experts lie now, for the rules that choose [`Self::decode_on_card`].
    pub fn placement(&self) -> Placement<'_> {
        Placement { resident: &self.resident_bitset, on_sparks: &self.spark_resident }
    }

    pub fn decode_on_card(&self) -> &[u64] {
        &self.decode_on_card
    }

    /// Whether every expert is on the cards. Such a layer runs without the Sparks, which a swap would end.
    pub fn is_complete(&self) -> bool {
        self.resident_bitset.iter().map(|word| word.count_ones() as usize).sum::<usize>() == self.layout.experts
    }

    pub fn resident_experts(&self) -> Vec<usize> {
        (0..self.layout.experts)
            .filter(|&eid| self.is_resident(eid))
            .collect()
    }

    pub fn tier_index_for_marker(&self, marker: u32) -> Option<usize> {
        self.layout.tiers.iter().position(|&t| t == marker as usize)
    }

    fn reserve_uniform(&mut self, k_stage: usize, learned: Option<&[usize]>) -> Result<()> {
        let e = self.layout.experts;
        // Populate any initially-unused local slots first, then deterministically unmap up to
        // `k_stage` Spark-backed residents per swappable pool, the least used or else the highest IDs,
        // while keeping at least one Spark-backed victim per active group.
        let mut used_fc1: Vec<Vec<bool>> =
            self.fc1_caps.iter().map(|&c| vec![false; c]).collect();
        let mut used_fc2: Vec<Vec<bool>> =
            self.fc2_caps.iter().map(|&c| vec![false; c]).collect();
        let mut resident_by_key = BTreeMap::<SwapPoolKey, Vec<usize>>::new();
        for eid in 0..e {
            if let Some(bundle) = self.decode_bundle(eid)? {
                used_fc1[bundle.fc1_tier][bundle.fc1_local] = true;
                used_fc2[bundle.fc2_tier][bundle.fc2_local] = true;
                resident_by_key
                    .entry(self.expert_keys[eid])
                    .or_default()
                    .push(eid);
            }
        }
        for (t, flags) in used_fc1.iter().enumerate() {
            for (local, &used) in flags.iter().enumerate() {
                if !used {
                    self.fc1_free[t].push_back(local);
                }
            }
        }
        for (t, flags) in used_fc2.iter().enumerate() {
            for (local, &used) in flags.iter().enumerate() {
                if !used {
                    self.fc2_free[t].push_back(local);
                }
            }
        }
        for (key, mut residents) in resident_by_key {
            let Some(t1) = self.tier_index_for_marker(key.codes.fc1_marker) else { continue };
            let Some(t2) = self.tier_index_for_marker(key.codes.fc2_marker) else { continue };
            if !(0..e).any(|eid| !self.is_resident(eid) && self.expert_keys[eid] == key) {
                continue;
            }
            let need_fc1 = k_stage.saturating_sub(self.fc1_free[t1].len());
            let need_fc2 = k_stage.saturating_sub(self.fc2_free[t2].len());
            // RTX-only residents cannot be evicted. Keep the last eligible
            // victim even if a later EP group must donate the shared spare.
            residents.retain(|&eid| self.is_spark_resident(eid));
            least_used_last(&mut residents, learned);
            let unmap = need_fc1.max(need_fc2).min(residents.len().saturating_sub(1));
            if self.fc1_caps[t1] > 1 && self.fc2_caps[t2] > 1 && !residents.is_empty() {
                self.active_pools.insert(key);
            }
            for eid in residents.into_iter().rev().take(unmap) {
                if let Some(bundle) = self.decode_bundle(eid)? {
                    self.set_expert_bundle(eid, None);
                    self.fc1_free[bundle.fc1_tier].push_back(bundle.fc1_local);
                    self.fc2_free[bundle.fc2_tier].push_back(bundle.fc2_local);
                }
            }
        }
        Ok(())
    }

    /// Compact staging allocates exactly one physical pair per initial resident.
    /// Recover the class of each local before unmapping any experts. FC1 and FC2
    /// need not use the same permutation, even within a single tier.
    fn reserve_compact(&mut self, blocks: &[usize], k_stage: usize, learned: Option<&[usize]>) -> Result<()> {
        let e = self.layout.experts;
        ensure!(
            self.layout.world == 1 && self.layout.rank == 0 && self.layout.ep_groups == 1
                && self.layout.total_experts == e && !self.gated && self.layout.intermediate % 128 == 0
                && blocks.len() == e,
            "layer {} invalid compact TP1 geometry or width count", self.layer_id
        );
        // Prove the original physical directory (including slots we will free)
        // covers every local and has exactly the allocated class extents.
        let hidden = super::fitq2_residency_hidden(&self.layout)?;
        validate_ragged_map(&self.layout, self.gated, hidden, &self.descriptor_map)?;
        let map = self.layout.buffers.iter().find(|buf| buf.name == "ragged_map")
            .context("missing compact width map")?;
        let mut directory = CompactDirectory {
            blocks: blocks.to_vec(),
            up: self.fc1_caps.iter().map(|&n| vec![0; n]).collect(),
            down: self.fc2_caps.iter().map(|&n| vec![0; n]).collect(),
        };
        let full = self.layout.intermediate / 128;
        #[derive(Default)]
        struct Group {
            live: usize,
            eligible: Vec<usize>,
            cold: usize,
        }
        let mut groups = BTreeMap::<SwapPoolKey, Group>::new();
        let mut residents = 0;
        for (eid, &n) in blocks.iter().enumerate() {
            let cap = compact_slot_blocks(n, full)?;
            let key = &mut self.expert_keys[eid];
            key.width_class = WidthClass::Compact(
                std::num::NonZeroUsize::new(cap).context("empty compact slot")?,
            );
            let key = *key;
            let group = groups.entry(key).or_default();
            if let Some(b) = self.decode_bundle(eid)? {
                ensure!(
                    self.layout.tiers[b.fc1_tier] == key.codes.fc1_marker as usize
                        && self.layout.tiers[b.fc2_tier] == key.codes.fc2_marker as usize,
                    "layer {} compact expert {eid} descriptor disagrees with codes", self.layer_id
                );
                // The validator also proved that the two width words agree.
                ensure!(
                    (map.initial_words[e + eid] as usize & RAGGED_MAX_BLOCKS) == n,
                    "layer {} expert {eid} compact width disagrees with staging", self.layer_id
                );
                self.fc1_widths[b.fc1_tier][b.fc1_local] = key.width_class;
                self.fc2_widths[b.fc2_tier][b.fc2_local] = key.width_class;
                directory.up[b.fc1_tier][b.fc1_local] = map.initial_words[e + eid] as usize >> 12;
                directory.down[b.fc2_tier][b.fc2_local] = map.initial_words[2 * e + eid] as usize >> 12;
                group.live += 1;
                residents += 1;
                if self.is_spark_resident(eid) {
                    group.eligible.push(eid);
                }
            } else if self.is_spark_resident(eid) {
                group.cold += 1;
            }
        }
        ensure!(
            residents <= V1_MAX_LOCAL_SLOTS_PER_LAYER,
            "layer {} too many compact slots ({residents})", self.layer_id
        );

        self.compact = Some(directory);
        let mut order = Vec::new();
        for (key, Group { live, mut eligible, cold }) in groups {
            least_used_last(&mut eligible, learned);
            let t1 = fitq2_marker_tile_bytes(key.codes.fc1_marker).context("invalid FC1 marker")?;
            let t2 = fitq2_marker_tile_bytes(key.codes.fc2_marker).context("invalid FC2 marker")?;
            let rounds = cold.min(eligible.len().saturating_sub(1)).min(k_stage);
            if rounds > 0 {
                let priority = (std::cmp::Reverse(live), t1, t2, key.width_class, key.codes);
                order.push((priority, key, eligible, rounds));
            }
        }
        order.sort_unstable_by_key(|entry| entry.0);
        // Spend at most 1/16 of live capacity, giving each eligible pool
        // one reserve before assigning any pool its second.
        let mut budget = residents / 16;
        let max_rounds = order.iter().map(|entry| entry.3).max().unwrap_or(0);
        for round in 0..max_rounds {
            for &(_, key, ref eligible, rounds) in &order {
                if budget == 0 {
                    return Ok(());
                }
                if round >= rounds {
                    continue;
                }
                let eid = eligible[eligible.len() - 1 - round];
                let b = self.decode_bundle(eid)?.context("missing compact reserve")?;
                self.set_expert_bundle(eid, None);
                self.fc1_free[b.fc1_tier].push_back(b.fc1_local);
                self.fc2_free[b.fc2_tier].push_back(b.fc2_local);
                self.active_pools.insert(key);
                budget -= 1;
            }
        }
        Ok(())
    }

    fn reservation(&self, bundle: SlotBundle, id: PromotionId) -> Result<usize> {
        self.reserved.iter().position(|r| r.dst == bundle && r.id == id)
            .context("stale or unreserved promotion destination")
    }

    pub(super) fn compact_reservation(&self, bundle: SlotBundle) -> Result<usize> {
        self.compact.as_ref().context("missing compact slot directory")?;
        self.reserved.iter().position(|r| r.dst == bundle)
            .context("compact destination must be a reserved pair")
    }

    pub(super) fn compact_destination(
        &self,
        eid: usize,
        bundle: SlotBundle,
    ) -> Result<(ExpertCodePair, CompactDestination)> {
        let directory = self.compact.as_ref().context("missing compact slot directory")?;
        let key = self.expert_keys.get(eid).context("invalid compact expert")?;
        ensure!(
            self.tier_index_for_marker(key.codes.fc1_marker) == Some(bundle.fc1_tier)
                && self.tier_index_for_marker(key.codes.fc2_marker) == Some(bundle.fc2_tier)
                && self.fits(bundle, key.width_class),
            "compact expert {eid} cannot occupy {bundle:?}"
        );
        Ok((key.codes, CompactDestination {
            blocks: directory.blocks[eid],
            up_start: directory.up[bundle.fc1_tier][bundle.fc1_local],
            down_start: directory.down[bundle.fc2_tier][bundle.fc2_local],
        }))
    }

    /// Build a publication snapshot from the same committed descriptors as the
    /// resident bitset. Never patch the startup map or expose an in-flight DMA.
    pub fn compact_map_words(&self) -> Result<Vec<i32>> {
        ensure!(self.compact.is_some(), "expected a compact layer");
        let e = self.layout.experts;
        self.validate()?;
        let mut words = vec![0; 3 * e];
        for eid in 0..e {
            let Some(bundle) = self.decode_bundle(eid)? else { continue };
            let (_, dst) = self.compact_destination(eid, bundle)?;
            ensure!(
                dst.up_start <= RAGGED_MAX_OFFSET && dst.down_start <= RAGGED_MAX_OFFSET
                    && (1..=RAGGED_MAX_BLOCKS).contains(&dst.blocks),
                "compact expert {eid} exceeds the 19-bit offset / 12-bit width layout: {dst:?}"
            );
            words[e + eid] = ((dst.up_start << 12) | dst.blocks) as i32;
            words[2 * e + eid] = ((dst.down_start << 12) | dst.blocks) as i32;
        }
        Ok(words)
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

    /// Puts the expert into the slots of `bundle`, or takes it off the card. The card computes a newcomer in decode.
    fn set_expert_bundle(&mut self, expert_id: usize, bundle: Option<SlotBundle>) {
        let e = self.layout.experts;
        let (word, bit) = (expert_id / 64, 1u64 << (expert_id % 64));
        for set in [&mut self.resident_bitset, &mut self.decode_on_card].into_iter().chain(&mut self.next_decode_on_card) {
            if bundle.is_some() { set[word] |= bit } else { set[word] &= !bit }
        }
        match bundle {
            Some(b) => {
                let fc1_word = ((b.fc1_tier << self.descriptor_bits) | b.fc1_local) as i32;
                let fc2_word = ((b.fc2_tier << self.descriptor_bits) | b.fc2_local) as i32;
                if self.gated {
                    self.descriptor_map[expert_id] = fc1_word;
                }
                self.descriptor_map[e + expert_id] = fc1_word;
                self.descriptor_map[2 * e + expert_id] = fc2_word;
            }
            None => {
                if self.gated {
                    self.descriptor_map[expert_id] = -1;
                }
                self.descriptor_map[e + expert_id] = -1;
                self.descriptor_map[2 * e + expert_id] = -1;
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
        ensure!(
            self.placement().on_card(&self.decode_on_card) == self.decode_on_card,
            "layer {}: the card must compute in decode what no Spark holds, and only residents", self.layer_id
        );
        Ok(())
    }

    /// Serialized little-endian byte payload for `descriptor_map` (`3 * E * 4` bytes).
    pub fn descriptor_map_bytes(&self) -> usize {
        self.descriptor_map.len() * 4
    }

    /// Bytes of one expert set, `resident_bitset` or `decode_on_card` (`ceil(E / 64) * 8`).
    pub fn bitset_bytes(&self) -> usize {
        self.resident_bitset.len() * 8
    }

    pub(super) fn is_compact(&self) -> bool {
        self.compact.is_some()
    }

    /// One step frame stores descriptors, optional compact words, then `decode_on_card`.
    pub(super) fn map_bytes(&self) -> usize {
        self.descriptor_map_bytes() * if self.is_compact() { 2 } else { 1 }
    }

    pub(super) fn write_maps_le(&self, dst: &mut [u8]) -> Result<()> {
        ensure!(dst.len() == self.map_bytes(), "wrong map frame length for layer {}", self.layer_id);
        let (descriptor, ragged) = dst.split_at_mut(self.descriptor_map_bytes());
        self.write_descriptor_map_le(descriptor)?;
        if self.compact.is_some() {
            for (chunk, word) in ragged.chunks_exact_mut(4).zip(self.compact_map_words()?) {
                chunk.copy_from_slice(&word.to_le_bytes());
            }
        }
        Ok(())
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

    /// Write the bitset of the device, little-endian `decode_on_card`, into `dst`.
    pub fn write_bitset_le(&self, dst: &mut [u8]) -> Result<()> {
        ensure!(
            dst.len() == self.bitset_bytes(),
            "decode_on_card staging slice {} != {}",
            dst.len(),
            self.bitset_bytes()
        );
        for (chunk, &word) in dst.chunks_exact_mut(8).zip(&self.decode_on_card) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        Ok(())
    }
}

/// Sorts residents (ascending IDs) by the saved use, most used first. Without it they stay as they are.
fn least_used_last(residents: &mut [usize], learned: Option<&[usize]>) {
    let Some(learned) = learned else { return };
    residents.sort_by_key(|&eid| learned.iter().position(|&e| e == eid));
}

/// Authoritative coordinator-side table across all online-swappable partial layers.
#[derive(Debug)]
pub struct MasterResidentTable {
    global_epoch: SwapEpoch,
    spark_pool_mode: SparkPoolMode,
    capped_topology: Option<OnlinePullTopology>,
    capped_swap: Option<capped::Transaction>,
    last_capped_id: PromotionId,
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
        Self::initialize(inits.into_iter().map(|init| (init, None)), k_stage, None, &StartOrder::default())
    }

    /// Plan uniform capped residency from the Spark pull topology. The RTX
    /// staging layout covers global expert IDs even when the Sparks use EP.
    pub fn new_capped(
        inits: Vec<MasterLayerInit>,
        k_stage: usize,
        topology: OnlinePullTopology,
    ) -> Result<Self> {
        Self::initialize(inits.into_iter().map(|init| (init, None)), k_stage, Some(topology), &StartOrder::default())
    }

    // Only the staging-aware driver supplies compact widths. Uniform callers
    // cannot accidentally infer cold widths from the resident map.
    pub(super) fn initialize<'a>(
        inits: impl IntoIterator<Item = (MasterLayerInit, Option<&'a [usize]>)>,
        k_stage: usize,
        capped: Option<OnlinePullTopology>,
        start: &StartOrder,
    ) -> Result<Self> {
        let (spark_pool_mode, capped_ep_groups) = match capped {
            None => (SparkPoolMode::Complete, None),
            Some(OnlinePullTopology { spark_world, routed_tp, .. }) => {
                ensure!(
                    (1..=cuteafd_core::MAX_SPARK_WORLD).contains(&spark_world)
                        && routed_tp > 0 && spark_world % routed_tp == 0,
                    "invalid capped Spark topology (spark_world={spark_world}, routed_tp={routed_tp})"
                );
                (SparkPoolMode::Capped, Some(spark_world / routed_tp))
            }
        };
        let mut layers = BTreeMap::new();
        for (init, compact_blocks) in inits {
            let e = init.layout.experts;
            ensure!(
                init.expert_codes.len() == e
                    && init.descriptor_map.len() == 3 * e
                    && init.resident_bitset.len() == resident_bitset_words(e)
                    && init.layout.partial_residency,
                "layer {} invalid online master init",
                init.layer_id
            );
            if let Some(topology) = capped {
                ensure!(
                    (1..=super::CARDS).contains(&topology.rtx_world)
                        && init.layout.world == topology.rtx_world
                        && init.layout.rank == 0
                        && init.layout.ep_groups == 1 && init.layout.ep_rank == 0
                        && init.layout.total_experts == e,
                    "layer {} capped startup requires the global card-zero RTX layout", init.layer_id
                );
            }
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
                None => {
                    ensure!(
                        spark_pool_mode.is_complete(),
                        "layer {} capped Spark pool requires explicit residency", init.layer_id
                    );
                    complete_spark
                }
            };
            // Check shape before constructing state. validate() checks coverage
            // and stray bits both before and after spare reservation.
            ensure!(
                spark_resident.len() == resident_bitset_words(e),
                "layer {} invalid Spark residency mask length", init.layer_id
            );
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
            ensure!(
                capped_ep_groups.is_none() || compact_blocks.is_none(),
                "layer {} capped Spark swaps require uniform slots", init.layer_id
            );
            let mut state = LayerResidentState {
                layer_id: init.layer_id,
                layout: init.layout,
                gated: init.gated,
                descriptor_bits,
                expert_keys: SwapPoolKey::uniform_layer(init.expert_codes, capped_ep_groups)?,
                active_pools: BTreeSet::new(),
                fc1_widths: fc1_caps.iter().map(|&n| vec![WidthClass::Uniform; n]).collect(),
                fc2_widths: fc2_caps.iter().map(|&n| vec![WidthClass::Uniform; n]).collect(),
                compact: None,
                reserved: Vec::new(),
                descriptor_map: init.descriptor_map,
                decode_on_card: init.resident_bitset.clone(),
                next_decode_on_card: None,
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

            if let Some(blocks) = compact_blocks {
                state.reserve_compact(blocks, k_stage, start.learned(state.layer_id))?;
            } else {
                ensure!(
                    !state.layout.buffers.iter().any(|buf| buf.name == "ragged_map"),
                    "layer {} compact layout requires per-expert widths", state.layer_id
                );
                state.reserve_uniform(k_stage, start.learned(state.layer_id))?;
                if capped.is_some() && k_stage > 0 {
                    // Later groups may have donated shared RTX slots. Only
                    // now can we exclude pools with no usable destination.
                    let mut pools = std::mem::take(&mut state.active_pools);
                    pools.retain(|&key| state.available_slots(key).is_some());
                    state.active_pools = pools;
                }
            }
            // At most one reservation per spare, including completed repacks
            // queued behind a map pin. Keep the first order allocation-free here.
            state.reserved.reserve_exact(state.fc1_free.iter().map(VecDeque::len).sum());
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
        ensure!(!layers.is_empty(), "MasterResidentTable requires at least one partial layer");
        Ok(Self {
            global_epoch: SwapEpoch(0),
            spark_pool_mode,
            capped_topology: capped,
            capped_swap: None,
            last_capped_id: PromotionId(0),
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
                expert_pools: l.expert_keys.iter().enumerate()
                    .map(|(eid, key)| {
                        if l.is_spark_resident(eid) { l.active_pools.get(key).copied() } else { None }
                    })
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

    /// Pre-DMA admission for the shared TP map. Perform every fallible
    /// check before consuming either projection. No writable Spark slot
    /// or rank workspace exists yet, so a sole RTX owner cannot proceed.
    pub(super) fn reserve_promotion(
        &mut self,
        id: PromotionId,
        layer_id: usize,
        key: SwapPoolKey,
        promote: usize,
        victim: usize,
    ) -> Result<Option<SlotBundle>> {
        let layer = self.layer(layer_id).context("unknown promotion layer")?;
        ensure!(id.0 != 0, "missing promotion id");
        ensure!(!layer.is_complete(), "layer {layer_id} has every expert on the cards and takes no part in swaps");
        ensure!(
            !layer.is_resident(promote) && layer.is_spark_resident(promote),
            "promotion requires a cold Spark expert"
        );
        ensure!(layer.is_resident(victim), "victim is not resident on RTX");
        let source = layer.decode_bundle(victim)?.context("missing RTX victim")?;
        ensure!(
            !super::inverse::needs_writeback(
                self.spark_pool_mode.is_complete(), layer.is_spark_resident(victim),
            )?,
            "sole RTX victim requires Spark slot and workspace reservations"
        );
        ensure!(
            layer.expert_keys[promote] == key && layer.expert_keys[victim] == key,
            "promotion pool mismatch"
        );
        ensure!(
            layer.reserved.iter().all(|r| r.id != id && r.pin.is_none_or(|pin|
                pin.victim != victim && pin.promote != promote)),
            "promotion or source already reserved"
        );
        self.reserve_pair(layer_id, key, id, Some(SourcePin { promote, victim, source }))
    }

    /// Pop a free physical `(fc1_local, fc2_local)` destination bundle for `(layer_id, pool)`.
    /// Returns `None` if either pool currently has no free slots (`k_stage` stall).
    #[cfg(test)]
    pub fn reserve_dest_bundle(
        &mut self,
        layer_id: usize,
        key: SwapPoolKey,
    ) -> Result<Option<SlotBundle>> {
        self.reserve_pair(layer_id, key, PromotionId(0), None)
    }

    fn reserve_pair(
        &mut self,
        layer_id: usize,
        key: SwapPoolKey,
        id: PromotionId,
        pin: Option<SourcePin>,
    ) -> Result<Option<SlotBundle>> {
        self.ensure_no_capped_swap()?;
        let layer = self
            .layers
            .get_mut(&layer_id)
            .with_context(|| format!("unknown online layer {layer_id}"))?;
        if (!self.spark_pool_mode.is_complete() || matches!(key.width_class, WidthClass::Compact(_)))
            && !layer.active_pools.contains(&key)
        {
            return Ok(None);
        }
        let Some(bundle) = Self::take_pair(layer, key) else { return Ok(None) };
        layer.reserved.push(Reservation { id, dst: bundle, pin });
        Ok(Some(bundle))
    }

    fn take_pair(layer: &mut LayerResidentState, key: SwapPoolKey) -> Option<SlotBundle> {
        let [(fc1_tier, p1), (fc2_tier, p2)] = layer.available_slots(key)?;
        let fc1_local = layer.fc1_free[fc1_tier].remove(p1).unwrap();
        let fc2_local = layer.fc2_free[fc2_tier].remove(p2).unwrap();
        Some(SlotBundle { fc1_tier, fc1_local, fc2_tier, fc2_local })
    }

    /// Return a reserved destination bundle whose pull/repack was cancelled or failed cleanly
    /// (with proven completion of any GPU writes into that bundle).
    #[cfg(test)]
    pub fn release_unused_bundle(&mut self, layer_id: usize, bundle: SlotBundle) -> Result<()> {
        self.cancel_promotion(layer_id, bundle, PromotionId(0))
    }

    pub(super) fn cancel_promotion(
        &mut self,
        layer_id: usize,
        bundle: SlotBundle,
        id: PromotionId,
    ) -> Result<()> {
        self.return_bundle(layer_id, bundle, Some(id))
    }

    /// Only the inbound repack can still write. Forget the reservation
    /// without recycling either destination local. The victim was never
    /// read by this transfer and can be selected again.
    pub(super) fn quarantine_destination(
        &mut self,
        layer_id: usize,
        bundle: SlotBundle,
        id: PromotionId,
    ) -> Result<()> {
        let layer = self.layers.get_mut(&layer_id).context("unknown quarantine layer")?;
        let index = layer.reservation(bundle, id)?;
        layer.reserved.swap_remove(index);
        Ok(())
    }

    fn return_bundle(&mut self, layer_id: usize, bundle: SlotBundle, cancelled: Option<PromotionId>) -> Result<()> {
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
        if let Some(id) = cancelled {
            let index = layer.reservation(bundle, id)?;
            layer.reserved.swap_remove(index);
        } else {
            ensure!(
                !layer.reserved.iter().any(|r| r.dst == bundle),
                "retired bundle {bundle:?} is still reserved"
            );
        }
        layer.fc1_free[bundle.fc1_tier].push_back(bundle.fc1_local);
        layer.fc2_free[bundle.fc2_tier].push_back(bundle.fc2_local);
        Ok(())
    }

    #[cfg(test)]
    pub fn commit_swap(
        &mut self,
        layer_id: usize,
        promote_expert: usize,
        evict_expert: usize,
        new_bundle: SlotBundle,
        tracker: &ReaderEpochTracker,
    ) -> Result<(SwapEpoch, bool)> {
        self.commit_promotion(layer_id, promote_expert, evict_expert, new_bundle, tracker, PromotionId(0))
    }

    /// Atomically commit `(promote_expert -> new_bundle, evict_expert -> cold)` at a legal step
    /// boundary. Advances `global_epoch`, stamps `layer.layer_epoch`, validates `validate_slot_layer`
    /// fail-closed (rolling back on error), and enqueues the evicted bundle into `retiring` fenced
    /// on the pre-commit `old_epoch`.
    pub(super) fn commit_promotion(
        &mut self,
        layer_id: usize,
        promote_expert: usize,
        evict_expert: usize,
        new_bundle: SlotBundle,
        tracker: &ReaderEpochTracker,
        id: PromotionId,
    ) -> Result<(SwapEpoch, bool)> {
        self.ensure_no_capped_swap()?;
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
            "layer {layer_id} planar code, width or Spark EP group mismatch between promote {promote_expert} and evict {evict_expert}"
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
        let reservation = layer.reservation(new_bundle, id)?;
        if let Some(pin) = layer.reserved[reservation].pin {
            ensure!(
                pin.promote == promote_expert && pin.victim == evict_expert && pin.source == evicted_bundle,
                "promotion disagrees with pinned source or destination"
            );
        } else {
            ensure!(
                layer.reserved.iter().all(|r| r.pin.is_none_or(|p|
                    p.victim != evict_expert && p.promote != promote_expert)),
                "source or destination is already pinned"
            );
        }
        let saved_desc = layer.descriptor_map.clone();
        let saved_sets = (layer.resident_bitset.clone(), layer.decode_on_card.clone(), layer.next_decode_on_card.clone());
        layer.set_expert_bundle(evict_expert, None);
        layer.set_expert_bundle(promote_expert, Some(new_bundle));
        if let Err(err) = layer.validate() {
            layer.descriptor_map = saved_desc;
            (layer.resident_bitset, layer.decode_on_card, layer.next_decode_on_card) = saved_sets;
            return Err(err).context("online swap commit violated FITQ 2.0 slot invariants");
        }
        layer.reserved.swap_remove(reservation);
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

    /// Asks for `wanted`, chosen for the current [`LayerResidentState::placement`], as the experts of the layer that the
    /// card computes in decode. Residents that no Spark holds are always added. It is taken over by
    /// [`Self::commit_decode_on_card`].
    pub fn set_decode_on_card(&mut self, layer_id: usize, wanted: &[u64]) -> Result<()> {
        let layer = self.layers.get_mut(&layer_id).with_context(|| format!("unknown online layer {layer_id}"))?;
        ensure!(
            wanted.len() == layer.resident_bitset.len(),
            "layer {layer_id}: decode set has {} words, expected {}", wanted.len(), layer.resident_bitset.len()
        );
        layer.next_decode_on_card = Some(layer.placement().on_card(wanted));
        Ok(())
    }

    /// The set asked for that is not taken over yet.
    pub fn next_decode_on_card(&self, layer_id: usize) -> Option<&[u64]> { self.layers.get(&layer_id)?.next_decode_on_card.as_deref() }

    /// Whether a set asked for is not taken over yet.
    pub fn decode_sets_wait(&self) -> bool { self.layers.values().any(|layer| layer.next_decode_on_card.is_some()) }

    /// Takes over the sets asked for since the last boundary, all in one new epoch, as swaps change the map. Whether any
    /// layer changed.
    pub fn commit_decode_on_card(&mut self) -> bool {
        let epoch = self.global_epoch.next();
        let mut changed = false;
        for layer in self.layers.values_mut() {
            let Some(set) = layer.next_decode_on_card.take().filter(|set| *set != layer.decode_on_card) else { continue };
            layer.decode_on_card = set;
            layer.layer_epoch = epoch;
            changed = true;
        }
        if changed { self.global_epoch = epoch; }
        changed
    }

    /// Reclaim all retiring bundles whose `retire_after` epoch has drained from every active lane
    /// and in-flight GPU step. Returns `(layer_id, expert_id)` pairs reclaimed.
    pub fn reclaim_retired(&mut self, tracker: &ReaderEpochTracker) -> Result<Vec<(usize, usize)>> {
        let mut reclaimed = Vec::new();
        let pending = std::mem::take(&mut self.retiring);
        let mut still_retiring = Vec::with_capacity(pending.len());
        for entry in pending {
            if tracker.is_retired(entry.retire_after) {
                self.return_bundle(entry.layer_id, entry.bundle, None)?;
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

    /// Total staging bytes required to hold complete map and decode bitset copies
    /// for all tracked partial layers in one mapped pinned host buffer (`OWNER_LANE_META_STAGE`).
    pub fn total_lane_meta_stage_bytes(&self) -> usize {
        self.layers
            .values()
            .map(|l| l.map_bytes() + l.bitset_bytes())
            .sum()
    }
}

#[cfg(test)]
#[test]
fn uniform_spares_skip_rtx_only_residents() -> Result<()> {
    let topology = OnlinePullTopology { rtx_world: 1, spark_world: 2, routed_tp: 2 };
    for (backed, k, expected_free, expected_residents, active) in [
        (vec![0, 1, 3, 4, 5], 1, vec![1], vec![0, 2], 1),
        (vec![0, 1, 3, 4, 5], 2, vec![1], vec![0, 2], 1),
        (vec![0, 3, 4, 5], 2, vec![], vec![0, 1, 2], 0),
        (vec![3, 4, 5], 1, vec![], vec![0, 1, 2], 0),
    ] {
        let (mut init, _) = super::tests::make_synthetic_layer_init(3, 6, &[0, 1, 2], 0);
        init.spark_resident = Some(build_resident_bitset(6, &backed)?);
        let master = MasterResidentTable::new_capped(vec![init], k, topology)?;
        let layer = master.layer(3).unwrap();
        assert_eq!(layer.resident_experts(), expected_residents);
        assert_eq!(layer.fc1_free[0], expected_free);
        assert_eq!(layer.fc2_free[0], expected_free);
        assert_eq!(layer.active_pools.len(), active);
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn capped_startup_requires_valid_spark_topology_and_mask() {
    let build = |spark_world, routed_tp, mask| {
        let (mut init, _) = super::tests::make_synthetic_layer_init(3, 6, &[0, 1, 2], 0);
        init.spark_resident = mask;
        let topology = OnlinePullTopology { rtx_world: 1, spark_world, routed_tp };
        MasterResidentTable::new_capped(vec![init], 1, topology)
    };
    let too_many = cuteafd_core::MAX_SPARK_WORLD + 1;
    for (world, tp) in [(0, 1), (2, 0), (3, 2), (7, 1), (too_many, too_many)] {
        assert!(build(world, tp, Some(vec![0x3f])).is_err());
    }
    for (mask, reason) in [
        (None, "requires explicit residency"),
        (Some(vec![]), "invalid Spark residency mask length"),
        (Some(vec![0x3f, 0]), "invalid Spark residency mask length"),
        (Some(vec![0x7f]), "out-of-range expert bits"),
        (Some(vec![0x1f]), "coverage gap"),
    ] {
        let err = build(4, 2, mask).unwrap_err();
        assert!(err.to_string().contains(reason), "{err}");
    }
}

#[cfg(test)]
#[test]
fn capped_startup_requires_global_card_zero_layout() {
    for (rtx_world, world, rank, groups, total) in [
        (0, 0, 0, 1, 6),
        (3, 3, 0, 1, 6),
        (2, 1, 0, 1, 6),
        (2, 2, 1, 1, 6),
        (1, 1, 0, 2, 6),
        (1, 1, 0, 1, 7),
    ] {
        let (mut init, _) = super::tests::make_synthetic_layer_init(3, 6, &[0, 1, 2], 0);
        init.spark_resident = Some(vec![0x3f]);
        init.layout.world = world;
        init.layout.rank = rank;
        init.layout.ep_groups = groups;
        init.layout.total_experts = total;
        let topology = OnlinePullTopology { rtx_world, spark_world: 2, routed_tp: 1 };
        let err = MasterResidentTable::new_capped(vec![init], 2, topology).unwrap_err();
        assert!(err.to_string().contains("global card-zero RTX layout"), "{err}");
    }
}

#[cfg(test)]
#[test]
fn capped_ep2_keeps_first_victim_and_uses_later_group_spare() -> Result<()> {
    let (mut init, _) = super::tests::make_synthetic_layer_init(3, 8, &[0, 1, 4, 5], 0);
    init.spark_resident = Some(build_resident_bitset(8, &[0, 2, 3, 4, 5, 6, 7])?);
    let topology = OnlinePullTopology { rtx_world: 1, spark_world: 4, routed_tp: 2 };
    let mut master = MasterResidentTable::new_capped(vec![init], 2, topology)?;
    let spec = &master.policy_specs()[0];
    assert_eq!(spec.initial_resident, [0, 1, 4]);
    assert_eq!(spec.expert_pools[1], None);
    let first = spec.expert_pools[0].unwrap();
    let second = spec.expert_pools[4].unwrap();
    assert_eq!(first.spark_ep_rank, Some(0));
    assert_eq!(second.spark_ep_rank, Some(1));
    let dst = master.reserve_dest_bundle(3, first)?.unwrap();
    assert_eq!((dst.fc1_local, dst.fc2_local), (3, 3));
    assert!(master.reserve_dest_bundle(3, second)?.is_none());
    master.commit_swap(3, 2, 0, dst, &ReaderEpochTracker::new(1)?)?;
    assert_eq!(master.layer(3).unwrap().resident_experts(), [1, 2, 4]);
    Ok(())
}

#[cfg(test)]
#[test]
fn capped_startup_interleaves_short_groups_and_shares_rtx_slack() -> Result<()> {
    let (mut init, _) = super::tests::make_synthetic_layer_init(3, 7, &[0, 1, 2, 3], 0);
    init.spark_resident = Some(build_resident_bitset(7, &[0, 1, 3, 4, 5, 6])?);
    let topology = OnlinePullTopology { rtx_world: 1, spark_world: 6, routed_tp: 2 };
    let mut master = MasterResidentTable::new_capped(vec![init], 1, topology)?;
    assert_eq!(master.spark_pool_mode(), SparkPoolMode::Capped);
    let spec = &master.policy_specs()[0];
    assert_eq!(spec.initial_resident, [0, 1, 2]);
    // Group 2 has only an RTX-only resident. Its cold expert 5 cannot swap.
    let ranks: Vec<_> = spec.expert_pools.iter().map(|p| p.and_then(|k| k.spark_ep_rank)).collect();
    assert_eq!(ranks, [Some(0), Some(1), None, Some(0), Some(1), None, Some(0)]);
    let inactive = master.layer(3).unwrap().expert_keys[5];
    assert!(master.reserve_dest_bundle(3, inactive)?.is_none());
    let a = spec.expert_pools[0].unwrap();
    let b = spec.expert_pools[1].unwrap();
    assert!(master.reserve_dest_bundle(3, b)?.is_some());
    assert_eq!(master.pools_without_free_slots(), BTreeSet::from([(3, a), (3, b)]));
    Ok(())
}

#[cfg(test)]
#[test]
fn commit_rechecks_fixed_spark_group_before_publishing() -> Result<()> {
    let (mut init, _) = super::tests::make_synthetic_layer_init(3, 7, &[0, 1, 4, 5], 0);
    init.spark_resident = Some(build_resident_bitset(7, &[0, 1, 2, 3, 4, 6])?);
    let topology = OnlinePullTopology { rtx_world: 1, spark_world: 4, routed_tp: 2 };
    let mut master = MasterResidentTable::new_capped(vec![init], 1, topology)?;
    // EP2 splits after expert 3. Reserve 1 from the first group even though
    // the second group has a higher-ID duplicate (4).
    let spec = &master.policy_specs()[0];
    let pool = spec.expert_pools[0].unwrap();
    assert_eq!(pool.spark_ep_rank, Some(0));
    assert_eq!(spec.expert_pools[3], Some(pool));
    assert_eq!(spec.expert_pools[4].unwrap().spark_ep_rank, Some(1));
    assert_eq!(spec.expert_pools[5], None);
    // Neither a sole owner nor an unconfirmed duplicate can claim RTX
    // slack before the Spark-side reservations are available.
    let second = spec.expert_pools[4].unwrap();
    let before = master.layer(3).unwrap().fc1_free.clone();
    for victim in [4, 5] {
        assert!(master.reserve_promotion(PromotionId(1), 3, second, 6, victim).is_err());
        assert_eq!(master.layer(3).unwrap().fc1_free, before);
    }
    let dst = master.reserve_dest_bundle(3, pool)?.unwrap();
    let tracker = ReaderEpochTracker::new(1)?;
    let err = master.commit_swap(3, 6, 0, dst, &tracker).unwrap_err();
    assert!(err.to_string().contains("Spark EP group mismatch"));
    assert_eq!(master.global_epoch(), SwapEpoch(0));
    assert_eq!(master.layer(3).unwrap().resident_experts(), [0, 4, 5]);
    master.commit_swap(3, 3, 0, dst, &tracker)?;
    assert_eq!(master.layer(3).unwrap().resident_experts(), [3, 4, 5]);
    Ok(())
}

/// A swap would take an expert from a layer that runs without the Sparks (#1775).
#[cfg(test)]
#[test]
fn a_layer_with_every_expert_on_the_cards_takes_part_in_no_swap() -> Result<()> {
    for (resident, complete) in [(&[0, 1, 2, 3, 4, 5][..], true), (&[0, 1, 2, 3, 4], false)] {
        let (init, _) = super::tests::make_synthetic_layer_init(3, 6, resident, 0);
        let mut master = MasterResidentTable::new(vec![init], 1)?;
        assert_eq!(master.layer(3).unwrap().is_complete(), complete);
        let key = master.layer(3).unwrap().expert_keys[5];
        let swap = master.reserve_promotion(PromotionId(1), 3, key, 5, 0);
        match complete {
            true => assert_eq!(swap.unwrap_err().to_string(), "layer 3 has every expert on the cards and takes no part in swaps"),
            false => assert!(swap?.is_some()),
        }
    }
    Ok(())
}

/// Whatever is asked for, the card computes the experts that no Spark holds, in decode and in prefill (#1718).
#[cfg(test)]
#[test]
fn an_expert_only_on_the_card_is_never_given_to_the_sparks() -> Result<()> {
    let (init, _) = super::tests::make_synthetic_layer_init(3, 8, &[0, 1, 2, 3], 0);
    let pool = SwapPoolKey::uniform_layer(init.expert_codes.clone(), None)?[0];
    let mut master = MasterResidentTable::new(vec![init], 1)?;
    // Expert 1 lies only on the card, 0 and 2 on both sides, the others only on the Sparks. No start does this yet.
    master.layers.get_mut(&3).unwrap().spark_resident = vec![0b1111_1101];
    for (wanted, computed) in [(0, 0b010), (0b001, 0b011), (0b1000, 0b010), (u64::MAX, 0b111)] {
        master.set_decode_on_card(3, &[wanted])?;
        master.commit_decode_on_card();
        let layer = master.layer(3).unwrap();
        layer.validate()?;
        assert_eq!((layer.decode_on_card(), layer.placement().on_card(&[wanted])), (&[computed][..], vec![computed]), "{wanted:#b}");
    }
    // A failed commit leaves all three sets as they were.
    let tracker = ReaderEpochTracker::new(1)?;
    let slot = master.reserve_dest_bundle(3, pool)?.unwrap();
    master.set_decode_on_card(3, &[0b001])?;
    assert!(master.commit_swap(3, 5, 1, slot, &tracker).is_err(), "its only copy cannot be given up");
    let layer = master.layers.get_mut(&3).unwrap();
    layer.descriptor_map[6] = 0;
    assert!(master.commit_swap(3, 5, 0, slot, &tracker).is_err());
    let layer = master.layers.get_mut(&3).unwrap();
    layer.descriptor_map[6] = -1;
    assert_eq!((&layer.resident_bitset, &layer.decode_on_card, &layer.next_decode_on_card), (&vec![0b111], &vec![0b111], &Some(vec![0b011])));
    master.commit_swap(3, 5, 0, slot, &tracker)?;
    master.commit_decode_on_card();
    assert_eq!(master.layer(3).unwrap().decode_on_card(), [0b10_0010]);
    // A set that breaks the rule is refused, as is one with an expert that isn't on the card.
    for wrong in [0b10_0000, 0b10_0011] {
        let layer = master.layers.get_mut(&3).unwrap();
        layer.decode_on_card = vec![wrong];
        assert!(layer.validate().unwrap_err().to_string().contains("what no Spark holds"), "{wrong:#b}");
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn width_matching_is_atomic_across_permuted_projection_slots() -> Result<()> {
    let (init, _) = super::tests::make_synthetic_layer_init(3, 6, &[0, 1, 2], 0);
    let codes = init.expert_codes[0];
    let small = WidthClass::Compact(std::num::NonZeroUsize::new(4).unwrap());
    let large = WidthClass::Compact(std::num::NonZeroUsize::new(8).unwrap());
    let key = SwapPoolKey { width_class: small, ..codes.uniform() };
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

#[cfg(test)]
pub(super) fn compact_init(widths: &[usize], residents: usize) -> MasterLayerInit {
    use cuteafd_loader_io::formats::exl3_storage::{fitq_srow_header_bytes, tile_bytes};
    use cuteafd_loader_placement::V41Exl3ResidentBuffer;
    let e = widths.len();
    let ids = (0..residents).collect::<Vec<_>>();
    let (mut init, _) = super::tests::make_synthetic_layer_init(3, e, &ids, 0);
    init.gated = false;
    init.layout.fitq2_abi = cuteafd_loader_placement::formats::fitq2::Fitq2RoutedAbi::Slots;
    init.layout.total_experts = e;
    init.layout.intermediate = 8 * 128;
    init.layout.projection_counts[0][0] = 0;
    init.layout.buffers.retain(|b| b.name != "gate_suh");
    let rotations = init.layout.buffers.iter_mut().find(|b| b.name == "intermediate_rotations").unwrap();
    rotations.bytes = e * 2 * init.layout.intermediate * 2;
    init.descriptor_map[..e].fill(-1);
    init.descriptor_map[2 * e..2 * e + residents].reverse();
    init.layout.buffers.iter_mut().find(|b| b.name == "descriptor_map").unwrap()
        .initial_words.clone_from(&init.descriptor_map);
    let mut words = vec![0; 3 * e];
    let (mut blocks, mut down) = (0usize, 0usize);
    for i in 0..residents {
        let j = residents - 1 - i;
        words[e + i] = ((blocks << 12) | widths[i]) as i32;
        blocks += compact_slot_blocks(widths[i], 8).unwrap();
        words[2 * e + j] = ((down << 12) | widths[j]) as i32;
        down += compact_slot_blocks(widths[j], 8).unwrap();
    }
    init.layout.buffers.push(V41Exl3ResidentBuffer {
        name: "ragged_map".into(), bytes: words.len() * 4, initial_words: words,
    });
    let h = super::fitq2_residency_hidden(&init.layout).unwrap();
    let code = init.layout.tiers[0];
    let tiles = blocks * 8 * (h / 16) * tile_bytes(code);
    let header = fitq_srow_header_bytes(code);
    for (name, bytes) in [
        ("tier0_w13", tiles), ("tier0_w2", tiles),
        ("tier0_w13_srow", header + blocks * 128 * 4),
        ("tier0_w2_srow", header + residents * h * 4),
    ] {
        init.layout.buffers.push(V41Exl3ResidentBuffer {
            name: name.into(), bytes, initial_words: Vec::new(),
        });
    }
    init
}

#[cfg(test)]
pub(super) fn compact_master(widths: &[usize], residents: usize) -> Result<MasterResidentTable> {
    MasterResidentTable::initialize(
        [(compact_init(widths, residents), Some(widths))], 2, None, &StartOrder::default(),
    )
}

#[cfg(test)]
#[test]
fn compact_repack_rechecks_geometry_and_map_limits() -> Result<()> {
    let mut master = compact_master(&[4; 17], 16)?;
    let key = master.policy_specs()[0].expert_pools[16].unwrap();
    let dst = master.reserve_dest_bundle(3, key)?.unwrap();
    assert!(master.return_bundle(3, dst, None).is_err());
    let layer = master.layers.get_mut(&3).unwrap();
    let hidden = super::fitq2_residency_hidden(&layer.layout)?;
    let bytes = super::fitq2_spark_share_bytes_for_local_width(hidden, 512, false, key.codes)?;
    // Startup already rejects these shapes. Exercise the DMA boundary
    // independently with a valid reservation and inconsistent metadata.
    for (world, rank, start, gated) in [
        (2, 0, 0, false),
        (2, 1, 512, false),
        (1, 0, 128, false),
        (1, 0, 0, true),
    ] {
        layer.layout.world = world;
        layer.layout.rank = rank;
        layer.layout.intermediate_start = start;
        layer.gated = gated;
        let err = super::Fitq2RepackPlan::build_compact(layer, 1, 16, dst, &[bytes]).unwrap_err();
        assert!(err.to_string().contains("ungated TP1"), "{err:#}");
    }
    layer.gated = false;
    super::Fitq2RepackPlan::build_compact(layer, 1, 16, dst, &[bytes])?;
    let live = layer.decode_bundle(0)?.unwrap();
    for (up, down, blocks) in [
        (RAGGED_MAX_OFFSET + 1, 0, 4),
        (0, RAGGED_MAX_OFFSET + 1, 4),
        (0, 0, RAGGED_MAX_BLOCKS + 1),
    ] {
        let directory = layer.compact.as_mut().unwrap();
        directory.up[live.fc1_tier][live.fc1_local] = up;
        directory.down[live.fc2_tier][live.fc2_local] = down;
        directory.blocks[0] = blocks;
        assert!(layer.compact_map_words().is_err());
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn compact_reserves_follow_four_block_classes_through_retirement() -> Result<()> {
    let widths: Vec<_> = (0..52).map(|eid| [1, 5, 4, 8][eid % 4]).collect();
    let mut master = compact_master(&widths, 48)?;
    let specs = master.policy_specs();
    let pools = &specs[0].expert_pools;
    let small = pools[48].unwrap();
    let large = pools[49].unwrap();
    assert_eq!(small.width_class, WidthClass::Compact(4usize.try_into().unwrap()));
    assert_eq!(large.width_class, WidthClass::Compact(8usize.try_into().unwrap()));
    assert_eq!(pools[50], Some(small));
    assert_eq!(pools[51], Some(large));
    // 48/16 = 3 reserves. Both classes get one before the smaller class
    // gets the remaining slot on the tie in initial population.
    assert_eq!(specs[0].initial_resident, (0..44).chain([45]).collect::<Vec<_>>());
    let big = master.reserve_dest_bundle(3, large)?.unwrap();
    assert_eq!((big.fc1_local, big.fc2_local), (47, 0));
    assert_eq!(master.pools_without_free_slots(), [(3, large)].into());
    assert!(master.reserve_dest_bundle(3, large)?.is_none());
    let first = master.reserve_dest_bundle(3, small)?.unwrap();
    assert_eq!((first.fc1_local, first.fc2_local), (46, 1));
    let second = master.reserve_dest_bundle(3, small)?.unwrap();
    assert_eq!((second.fc1_local, second.fc2_local), (44, 3));
    master.release_unused_bundle(3, big)?;
    assert_eq!(master.pools_without_free_slots(), [(3, small)].into());

    let mut tracker = ReaderEpochTracker::new(1)?;
    tracker.lane_enter(0, SwapEpoch(0))?;
    assert!(master.commit_swap(3, 48, 1, first, &tracker).is_err());
    assert_eq!(master.commit_swap(3, 48, 0, first, &tracker)?, (SwapEpoch(1), true));
    assert!(master.reserve_dest_bundle(3, small)?.is_none());
    tracker.lane_leave(0)?;
    assert_eq!(master.reclaim_retired(&tracker)?, [(3, 0)]);
    let reclaimed = master.reserve_dest_bundle(3, small)?.unwrap();
    assert_eq!((reclaimed.fc1_local, reclaimed.fc2_local), (0, 47));
    assert_eq!(master.reserve_dest_bundle(3, large)?, Some(big));
    Ok(())
}

#[cfg(test)]
#[test]
fn compact_reserves_mask_static_pools_and_reject_unclassified_slots() -> Result<()> {
    let build = |init, widths: &[usize], k| {
        MasterResidentTable::initialize([(init, Some(widths))], k, None, &StartOrder::default())
    };
    let widths = [4; 17];
    // A uniform constructor must never assign these compact slots to uniform DMA.
    assert!(MasterResidentTable::new(vec![compact_init(&widths, 16)], 2).is_err());
    for (count, k) in [(15, 2), (16, 0)] {
        let master = build(compact_init(&widths, count), &widths, k)?;
        assert_eq!(master.layer(3).unwrap().resident_experts().len(), count);
        assert!(master.policy_specs()[0].expert_pools.iter().all(Option::is_none));
        assert!(master.pools_without_free_slots().is_empty());
    }
    let mut mixed = [5; 18];
    mixed[..7].fill(4);
    mixed[16] = 4;
    let master = build(compact_init(&mixed, 16), &mixed, 2)?;
    let specs = master.policy_specs();
    assert_eq!(specs[0].expert_pools[16], None);
    assert!(specs[0].expert_pools[17].is_some());
    assert!(!master.layer(3).unwrap().is_resident(15));

    let mut bad = compact_init(&widths, 16);
    bad.layout.projection_counts[0][1] += 1;
    assert!(build(bad, &widths, 2).is_err());
    let mut bad_width = widths;
    bad_width[0] = 3;
    assert!(build(compact_init(&widths, 16), &bad_width, 2).is_err());
    bad_width = widths;
    bad_width[16] = 9;
    assert!(build(compact_init(&widths, 16), &bad_width, 2).is_err());
    Ok(())
}

/// `on` begins with a few free slots per pool: those of the least used residents, or as without saved use those of the
/// highest numbers.
#[cfg(test)]
#[test]
fn the_first_free_slots_are_those_of_the_least_used_residents() -> Result<()> {
    use cuteafd_loader_placement::placement::saved_use::SavedUse;
    let dir = tempfile::tempdir()?;
    let learned = |experts: usize, uses: &[(usize, u64)]| {
        let mut saved = SavedUse::for_test(dir.path(), "org/model", &[3], experts);
        let mut counts = vec![0; experts];
        for &(eid, n) in uses { counts[eid] = n; }
        saved.add(3, 100, &counts);
        StartOrder::from_saved_for_test(saved)
    };
    let nothing = StartOrder::from_saved_for_test(SavedUse::for_test(dir.path(), "org/model", &[3], 6));
    let uniform = |start: &StartOrder| -> Result<Vec<usize>> {
        let (init, _) = super::tests::make_synthetic_layer_init(3, 6, &[0, 2, 3, 5], 0);
        let master = MasterResidentTable::initialize([(init, None)], 2, None, start)?;
        Ok(master.layer(3).unwrap().resident_experts())
    };
    assert_eq!(uniform(&StartOrder::default())?, [0, 2]);
    assert_eq!(uniform(&nothing)?, [0, 2]);
    // 4 is used most and isn't on the card. 0 and 2 are used least of those that are.
    assert_eq!(uniform(&learned(6, &[(4, 90), (5, 80), (3, 70), (2, 20), (0, 10)]))?, [3, 5]);
    // Equal ones: the highest number goes first.
    assert_eq!(uniform(&learned(6, &[(5, 50)]))?, [0, 5]);

    // Compact slots: one reserve of 16 residents, and two classes that each give up their own least used one.
    let widths = [4; 17];
    let compact = |start: &StartOrder, widths: &[usize], residents| -> Result<Vec<usize>> {
        let init = compact_init(widths, residents);
        let master = MasterResidentTable::initialize([(init, Some(widths))], 2, None, start)?;
        let layer = master.layer(3).unwrap();
        Ok((0..residents).filter(|&eid| !layer.is_resident(eid)).collect())
    };
    assert_eq!(compact(&StartOrder::default(), &widths, 16)?, [15]);
    let uses: Vec<_> = (0..17).filter(|&eid| eid != 6).map(|eid| (eid, 50)).collect();
    assert_eq!(compact(&learned(17, &uses), &widths, 16)?, [6]);
    let widths: Vec<_> = (0..36).map(|eid| [4, 8][eid % 2]).collect();
    let uses: Vec<_> = (0..36).filter(|eid| ![8, 9].contains(eid)).map(|eid| (eid, 50)).collect();
    assert_eq!(compact(&learned(36, &uses), &widths, 32)?, [8, 9]);
    Ok(())
}
