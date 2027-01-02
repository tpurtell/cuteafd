//! Spark return credit before and after transport adoption.
use super::{load_watch, ArmedGeneration, Execution, LoadedRank, VerifiedRank, Writeback};
use crate::shared::experts::cache::{
    fitq2_repack::{verify_inverse_plans_coverage, InverseStagingFragment},
    ExpertCodePair, PromotionId, ResidentInverse, SlotBundle, SwapEpoch,
};
use crate::shared::memory::{
    device::{Allocation, Device, Event},
    weight_arena::DeviceArena,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{memory_layout::ArenaTag, remote_arena::REMOTE_ARENA_THP_BYTES};
use cuteafd_ffi::{
    memory_ledger::{self, MemoryKind, Space},
    push_ring::RegisteredHostMapping,
    thp_arena::{ThpHostArena, ThpSystem},
};
use cuteafd_loader_placement::placement::planner;
use cuteafd_transport::remote_arena::{
    control::{ExpertWritebackAttachment, ExpertWritebackPin, WritebackImage},
    RemoteArenaBackend, RemoteArenaResponderDriver, TransferHold,
};
use std::{cell::Cell, ops::Range};
mod slots;

/// The worker admits one credit. Keep the planner's two host views, excluding
/// any THP tail, alongside the sealed device layout.
#[derive(Debug)]
pub(super) struct Landing {
    id: String,
    pub(super) image: Range<usize>,
    pub(super) ready: Range<usize>,
}

impl Landing {
    pub(super) fn from_plan(
        prefix: &str,
        rows: &[planner::Allocation],
        price: &Writeback,
    ) -> Result<Self> {
        let id = format!("{prefix}.landing");
        let range = |name: &str, bytes: u64| -> Result<Range<usize>> {
            let key = format!("{id}.{name}.0");
            let part = rows
                .iter()
                .find(|row| row.id == key)
                .context("missing Spark landing view")?;
            let view = part
                .view
                .as_ref()
                .context("missing Spark landing backing")?;
            let end = view
                .offset
                .checked_add(part.bytes)
                .context("Spark landing view overflow")?;
            ensure!(
                view.backing == id
                    && part.slot == Some(0)
                    && part.bytes == bytes
                    && end <= price.landing_bytes,
                "invalid Spark landing view {key}"
            );
            Ok(view.offset.try_into()?..end.try_into()?)
        };
        let image = range("image", price.stride)?;
        let ready = range("ready", size_of::<u64>() as u64)?;
        ensure!(
            price.images == 1
                && image.start == 0
                && image.end == ready.start
                && ready.start.is_multiple_of(align_of::<u64>()),
            "Spark landing differs from single-credit layout"
        );
        Ok(Self { id, image, ready })
    }

    /// Expose just the payload and one wire word while the landing is private.
    pub(super) fn views<'a>(
        &self,
        host: &'a mut ThpHostArena,
    ) -> Result<(&'a mut [u8], &'a mut [u8; 8])> {
        ensure!(
            !host.is_mr_registered(),
            "Spark return landing already registered"
        );
        let extent = host
            .as_mut_slice()
            .get_mut(..self.ready.end)
            .context("short Spark return landing")?;
        let (image, word) = extent.split_at_mut(self.ready.start);
        Ok((image, word.try_into()?))
    }
}

pub(super) struct ReturnArena<'d> {
    // The image view retains the sole device backing, including its arena ID.
    pub(super) repack: Allocation<'d>,
    pub(super) host: ThpHostArena,
}

/// Abandoning a pin keeps both registrations' backing alive. A successful
/// close requires an explicit drain proof from the execution owner.
pub(super) struct CudaPin<'d, D: RemoteArenaResponderDriver> {
    pin: ExpertWritebackPin<D>,
    registration: RegisteredHostMapping<'d>,
    done: Event<'d>,
}

impl<'d, D: RemoteArenaResponderDriver> CudaPin<'d, D> {
    pub(super) fn register(
        pin: ExpertWritebackPin<D>,
        rank: &VerifiedRank,
        device: Device<'d>,
        address: usize,
    ) -> Result<Self> {
        let registration = (|| {
            ensure!(
                device.library.cuda_get_device()? == device.id
                    && pin.is_committed()
                    && pin.address == address
                    && pin.bytes as u64 == rank.writeback.landing_bytes
                    && pin.mr_generation != 0,
                "committed Spark writeback differs from the verified landing"
            );
            let done = Event::new(device)?;
            let tag = memory_ledger::tag(MemoryKind::Transport, &rank.landing.id);
            // SAFETY: the exclusive worker pin keeps the original THP mapping
            // live even across network Release, until unregister succeeds.
            let registration = unsafe {
                RegisteredHostMapping::register(
                    device.library,
                    pin.address as *mut _,
                    pin.bytes,
                    tag,
                )?
            };
            Ok::<_, anyhow::Error>((registration, done))
        })();
        match registration {
            Ok((registration, done)) => Ok(Self {
                pin,
                registration,
                done,
            }),
            Err(error) => {
                // SAFETY: no CUDA registration succeeded and no user saw this pin.
                unsafe { pin.unpin() };
                Err(error)
            }
        }
    }

    pub(super) fn retired_after_drain(&self) -> bool {
        self.pin.retired_after_drain()
    }

    /// # Safety
    /// All CUDA work referencing the landing has drained.
    pub(super) unsafe fn close(self) {
        // SAFETY: the generation's execution streams have drained.
        if let Err(error) = unsafe { self.registration.unregister() } {
            tracing::error!(%error, "retaining Spark writeback pin after failed CUDA unregister");
            return;
        }
        // SAFETY: CUDA registration has ended and nobody can queue more work.
        unsafe { self.pin.unpin() };
    }
}

impl<'d> ReturnArena<'d> {
    pub(super) fn allocate(loaded: &LoadedRank<'d>, system: &dyn ThpSystem) -> Result<Self> {
        let rank = &loaded.verified;
        let mut host = {
            let _owner = memory_ledger::owner(&rank.landing.id);
            let tag = memory_ledger::tag(MemoryKind::Transport, &rank.landing.id);
            ThpHostArena::allocate_spark_remote_arena_with_system(
                tag,
                rank.writeback.landing_bytes.try_into()?,
                system,
            )?
        };
        load_watch::check()?;
        // Only an actual MR owns registration ledger bytes. Keep the priced
        // reserve until its eventual registration against this same mapping.
        ensure!(
            host.admission().registration_estimate_bytes <= rank.writeback.registration_bytes,
            "Spark landing exceeds admitted registration reserve"
        );
        let (image, ready) = rank.landing.views(&mut host)?;
        ensure!(
            (image.as_ptr() as usize).is_multiple_of(REMOTE_ARENA_THP_BYTES)
                && *ready == 0u64.to_le_bytes(),
            "invalid fresh Spark landing"
        );
        let _owner = memory_ledger::owner(rank.repack.id());
        let arena = DeviceArena::new(
            loaded.device,
            rank.repack.clone(),
            ArenaTag::workspace(memory_ledger::intern(rank.repack.id())),
        )?;
        let repack = arena.view("image.0", image.len())?;
        Ok(Self { repack, host })
    }

    pub(super) fn check(&self, rank: &VerifiedRank) -> Result<()> {
        let plan = &rank.landing;
        let raw = self
            .repack
            .weight_backing()
            .context("missing Spark repack backing")?;
        ensure!(
            raw.id == rank.repack.id()
                && raw.buffer.ptr == self.repack.buffer.ptr
                && raw.buffer.bytes == self.repack.buffer.bytes
                && plan.image.len() == self.repack.buffer.bytes
                && raw.buffer.device_id == self.repack.device.id,
            "invalid Spark return credit"
        );
        let rows = memory_ledger::allocations();
        for (id, kind, space, device, address, bytes) in [
            (
                raw.id,
                MemoryKind::Workspace,
                Space::Device,
                raw.buffer.device_id,
                raw.buffer.ptr as usize,
                rank.writeback.repack_bytes,
            ),
            (
                plan.id.as_str(),
                MemoryKind::Transport,
                Space::Pinned,
                -1,
                self.host.as_ptr() as usize,
                rank.writeback.landing_bytes,
            ),
        ] {
            let mut matched = rows.iter().filter(|row| row.key.owner == Some(id));
            let row = matched
                .next()
                .with_context(|| format!("missing Spark return owner {id}"))?;
            ensure!(
                matched.next().is_none()
                    && row.key.tag == memory_ledger::tag(kind, id)
                    && row.key.space == space
                    && row.key.device == device
                    && row.address == address
                    && row.bytes as u64 == bytes,
                "Spark return ledger differs from sealed backing {id}"
            );
        }
        Ok(())
    }
}

// The only slot map available here is the sealed startup map. Keep this
// handoff private and single-use until the versioned map and Commit exist.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Return {
    pub(super) id: PromotionId,
    pub(super) before: SwapEpoch,
    pub(super) layer: usize,
    pub(super) promote: usize,
    pub(super) victim: usize,
}

/// Both physical projections stay occupied by H. Only the future use by V is
/// reserved. Neither this record nor a copy receipt can authorize an overwrite.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Reservation {
    key: Return,
    bundle: SlotBundle,
    codes: ExpertCodePair,
    world: usize,
    rank: usize,
    session: u64,
    mr_generation: u64,
    // Expected future slot generation, independent of the transport MR.
    slot_generation: u64,
    stride: u64,
    bytes: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Free { last: PromotionId, issued: u64 },
    Posted(Reservation),
    Copying(Reservation),
    Staged(Reservation),
    Quarantined(Reservation),
}

/// One pending pair per loaded rank. Keep the serials across CUDA pin and
/// execution teardown. All sealed slots start at version one. A cancelled
/// future version is never issued again, even for a different pair.
pub(super) struct Slots {
    state: Cell<State>,
}

// A fresh sealed load owns the first version. Even a cancelled reservation
// permanently spends its successor. The qualification entry is single-use.
const SEALED_VERSION: u64 = 1;

impl Slots {
    pub(super) fn new() -> Self {
        Self {
            state: Cell::new(State::Free {
                last: PromotionId(0),
                issued: SEALED_VERSION,
            }),
        }
    }

    pub(super) fn available(&self) -> bool {
        matches!(self.state.get(), State::Free { .. })
    }

    fn release(&self, slot: Reservation) {
        self.state.set(State::Free {
            last: slot.key.id,
            issued: slot.slot_generation,
        });
    }

    pub(super) fn quarantine(&self) {
        self.finish(false, false);
    }

    pub(super) fn finish(&self, cuda_drained: bool, network_drained: bool) {
        match self.state.get() {
            State::Posted(slot) | State::Copying(slot) | State::Staged(slot) => {
                if cuda_drained
                    && (!matches!(self.state.get(), State::Posted(_)) || network_drained)
                {
                    self.release(slot);
                } else {
                    self.state.set(State::Quarantined(slot));
                }
            }
            State::Free { .. } | State::Quarantined(_) => {}
        }
    }
}

/// Owned, move-only sender grant. Opening the image irrevocably spends
/// the right to confirm no write, even if the first post later fails.
#[must_use]
pub(super) struct Credit {
    digest: String,
    slot: Reservation,
    opened: bool,
}

pub(super) struct NoWrite(Credit);

impl Credit {
    pub(super) fn confirm_no_write(self) -> Result<NoWrite> {
        ensure!(!self.opened, "Spark return image already opened");
        Ok(NoWrite(self))
    }
}

/// Ordered readback receipt. No worker references or authority to overwrite.
pub(super) struct Delivered {
    slot: Reservation,
    digest: String,
}

impl<'w, D: RemoteArenaResponderDriver> ArmedGeneration<'w, '_, D> {
    pub(super) fn reserve_return(&mut self, key: Return) -> Result<Credit> {
        let rank = &self.rank.verified;
        let pin = self.pin.as_ref().context("unregistered Spark return")?;
        let owner = &self.rank.slots;
        let State::Free { last, issued } = owner.state.get() else {
            anyhow::bail!("busy or quarantined Spark return")
        };
        ensure!(
            !pin.done.device.library.is_quarantined_after_failed_drain()
                && key.id > last
                && key.before == SwapEpoch(0),
            "stale Spark return"
        );
        let extent = rank.return_extent(key.layer, key.victim)?;
        let binding = self.rank.return_slot(key, &extent)?;
        let slot = Reservation {
            key,
            bundle: binding.bundle,
            codes: binding.codes,
            world: rank.world,
            rank: rank.rank,
            session: rank.worker_session_id,
            mr_generation: pin.pin.mr_generation,
            slot_generation: issued
                .checked_add(1)
                .context("Spark slot generation exhausted")?,
            stride: rank.writeback.stride,
            bytes: extent.end,
        };
        ensure!(
            pin.pin
                .publish_if_committed(|| owner.state.set(State::Posted(slot))),
            "retired Spark return generation"
        );
        Ok(Credit {
            slot,
            opened: false,
            digest: rank.selection_digest.clone(),
        })
    }

    fn check_posted(&self, slot: Reservation, digest: &str) -> Result<()> {
        let pin = self.pin.as_ref().context("unregistered Spark return")?;
        ensure!(
            self.rank.slots.state.get() == State::Posted(slot)
                && digest == self.rank.verified.selection_digest
                && slot.mr_generation == pin.pin.mr_generation
                && !pin.done.device.library.is_quarantined_after_failed_drain()
                && pin.pin.is_committed(),
            "wrong Spark return reservation or retired generation"
        );
        Ok(())
    }

    pub(super) fn cancel_unposted(&mut self, NoWrite(credit): NoWrite) -> Result<()> {
        self.check_posted(credit.slot, &credit.digest)?;
        self.rank.slots.release(credit.slot);
        Ok(())
    }

    pub(super) fn stage_return(&mut self, delivered: &Delivered) -> Result<()> {
        let slot = delivered.slot;
        self.check_posted(slot, &delivered.digest)?;
        let pin = self.pin.as_ref().context("unregistered Spark return")?;
        let key = slot.key;
        let extent = self.rank.verified.return_extent(key.layer, key.victim)?;
        let binding = self.rank.return_slot(key, &extent)?;
        ensure!(
            extent == (0..slot.bytes)
                && binding.bundle == slot.bundle
                && binding.codes == slot.codes,
            "Spark return slot changed"
        );
        let bytes = usize::try_from(slot.bytes)?;
        let source = cuteafd_ffi::CuteafdHostBuffer {
            ptr: pin.pin.address as *mut _,
            bytes,
            ..Default::default()
        };
        let index = self
            .rank
            .verified
            .model
            .executions
            .owners()
            .position(|owner| owner.owner == cuteafd_core::ExecutionOwner::Prefill)
            .context("missing Spark prefill owner")?;
        let Some(Execution::Exl3(worker)) = self.owners.get(index) else {
            anyhow::bail!("missing FITQ return stream")
        };
        // Failure after submission (including event record failure) leaves
        // the slot unavailable until the rank is reloaded.
        self.rank.slots.quarantine();
        // SAFETY: the readback sealed this rank against further writes.
        // The exclusive generation retains the CUDA pin, repack and event
        // through the prefill owner's drain, including on cancellation.
        unsafe { worker.stage_return(source, self.repack.buffer, &pin.done)? };
        self.rank.slots.state.set(State::Copying(slot));
        Ok(())
    }

    /// The receipt means only that CUDA consumed this candidate. Neither a
    /// transport completion nor a stamp makes the expert visible to readers.
    pub(super) fn poll_return(&mut self, key: Return) -> Result<bool> {
        let pin = self.pin.as_mut().context("unregistered Spark return")?;
        ensure!(
            !pin.done.device.library.is_quarantined_after_failed_drain(),
            "retired Spark return generation"
        );
        let slot = match self.rank.slots.state.get() {
            State::Staged(done) if done.key == key => {
                ensure!(pin.pin.is_committed(), "retired Spark return generation");
                return Ok(true);
            }
            State::Copying(current) if current.key == key => current,
            _ => anyhow::bail!("wrong Spark return or no copy in flight"),
        };
        self.rank.slots.quarantine();
        let device = pin.done.device;
        // SAFETY: the event was recorded after the copy on the live owner.
        let done = device.run(|| unsafe { device.library.cuda_event_query(pin.done.raw) })?;
        // A successful query leaves a drainable copy even if Release wins
        // the race with stamp_first. Only a query error poisons the slot.
        self.rank.slots.state.set(State::Copying(slot));
        if !done {
            ensure!(pin.pin.is_committed(), "retired Spark return generation");
            return Ok(false);
        }
        // SAFETY: the sealed landing is idle. The verified word follows the
        // full stride. The pin rechecks the generation under the Release lock.
        unsafe {
            pin.pin
                .stamp_first(self.rank.verified.landing.ready.start, key.id.0)?
        };
        self.rank.slots.state.set(State::Staged(slot));
        Ok(true)
    }
}

/// One rank, serialized on the attachment's existing QP. The caller retains
/// the victim and each registered area and fences its gather before posting.
pub(super) struct Outbound<'a, B: RemoteArenaBackend> {
    image: WritebackImage<'a, B>,
    credit: &'a Credit,
    writes: Vec<InverseStagingFragment>,
}

impl<'a, B: RemoteArenaBackend> Outbound<'a, B> {
    pub(super) fn open(
        attachment: &'a mut ExpertWritebackAttachment<B>,
        credits: &'a mut [Credit],
        inverse: &ResidentInverse,
        rank: usize,
    ) -> Result<Self> {
        let credit = credits.get(rank).context("missing Spark return rank")?;
        ensure!(!credit.opened, "stale or posted Spark slot");
        let slot = credit.slot;
        let world = slot.world;
        ensure!(
            credits.len() == world
                && attachment.ranks().len() == world
                && inverse.rank_bytes.len() == world
                && inverse.layer_epoch == slot.key.before,
            "incomplete or stale Spark return"
        );
        for (i, permit) in credits.iter().enumerate() {
            let c = permit.slot;
            let bytes = usize::try_from(c.bytes)?;
            ensure!(
                c.rank == i
                    && c.world == world
                    && c.key == slot.key
                    && c.codes == slot.codes
                    && permit.digest == credit.digest
                    && c.stride == slot.stride
                    && c.bytes <= c.stride
                    && inverse.rank_bytes.get(&i) == Some(&bytes)
                    && attachment.worker_session(i) == Some(c.session)
                    && attachment
                        .ranks()
                        .iter()
                        .any(|r| r.rank == i && r.mr_generation == c.mr_generation),
                "Spark return rank {i} differs from its sealed credit"
            );
        }
        verify_inverse_plans_coverage(&inverse.cards, &inverse.rank_bytes)?;
        let first = &inverse.cards[0];
        ensure!(
            first.spark_world == world
                && first.spark_tp == world
                && first.ep_groups == 1
                && first.ep_rank == 0
                && first.layer_id == slot.key.layer
                && first.expert_id == slot.key.victim,
            "Spark return inverse differs from reservation"
        );
        let mut writes: Vec<_> = inverse
            .cards
            .iter()
            .flat_map(|plan| plan.staging_writes())
            .filter(|piece| piece.dest_spark_rank == rank)
            .collect();
        writes.sort_by_key(|piece| std::cmp::Reverse(piece.dest_byte_offset));
        let image = attachment.image(rank, slot.stride, slot.bytes, 0)?;
        let credit = &mut credits[rank];
        credit.opened = true;
        Ok(Self {
            image,
            credit,
            writes,
        })
    }

    pub(super) fn next_card(&self) -> Option<usize> {
        self.writes.last().map(|piece| piece.source_card)
    }

    /// Supply a fresh hold for the entire registered outbound slot. The
    /// inverse selects the exact subrange, including short port grants.
    pub(super) fn try_write(
        &mut self,
        card: usize,
        device: i32,
        region: u32,
        bytes: usize,
        hold: TransferHold,
    ) -> Result<u32> {
        let piece = self
            .writes
            .last_mut()
            .context("Spark return already posted")?;
        ensure!(
            piece.source_card == card
                && piece
                    .staging_offset
                    .checked_add(piece.exact_length)
                    .is_some_and(|end| end <= bytes),
            "wrong Spark return source card or extent"
        );
        let sent = self.image.try_write(
            device,
            region,
            piece.staging_offset.try_into()?,
            piece.exact_length.try_into()?,
            hold,
        )?;
        piece.staging_offset += sent as usize;
        piece.exact_length -= sent as usize;
        if piece.exact_length == 0 {
            self.writes.pop();
        }
        Ok(sent)
    }

    pub(super) fn try_deliver(&mut self, device: i32) -> Result<Option<Delivered>> {
        Ok(self.image.try_seal(device)?.then(|| Delivered {
            slot: self.credit.slot,
            digest: self.credit.digest.clone(),
        }))
    }
}

#[cfg(test)]
pub(super) mod delivery;
