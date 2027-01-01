//! Spark return credit before and after transport adoption.
use super::{load_watch, ArmedGeneration, Execution, LoadedRank, VerifiedRank, Writeback};
use crate::shared::experts::cache::{
    fitq2_repack::{verify_inverse_plans_coverage, InverseStagingFragment},
    ExpertCodePair, PromotionId, ResidentInverse, SwapEpoch,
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
use cuteafd_loader_placement::{formats::fitq2::ExpertTileOrder, placement::planner};
use cuteafd_transport::remote_arena::{
    control::{ExpertWritebackAttachment, ExpertWritebackPin, WritebackImage},
    RemoteArenaBackend, RemoteArenaResponderDriver, TransferHold,
};
use std::ops::Range;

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
    state: State,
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
                state: State::Free,
            }),
            Err(error) => {
                // SAFETY: no CUDA registration succeeded and no user saw this pin.
                unsafe { pin.unpin() };
                Err(error)
            }
        }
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

/// The worker supplies the exact local share and endpoint identity. None of
/// the transport's THP padding or the ready word is part of this image.
#[derive(Clone, PartialEq, Eq)]
pub(super) struct Credit {
    key: Return,
    codes: ExpertCodePair,
    digest: String,
    world: usize,
    rank: usize,
    session: u64,
    mr_generation: u64,
    stride: u64,
    bytes: u64,
}

enum State {
    Free,
    Reserved(Credit),
    Copying(Return),
    Staged(Return),
    Failed,
}

/// Only an ordered readback can produce this value. It isn't a wire message
/// and carries no authority to change slots, routes or source ownership.
pub(super) struct Delivered(Credit);

impl<D: RemoteArenaResponderDriver> ArmedGeneration<'_, '_, D> {
    pub(super) fn reserve_return(&mut self, key: Return) -> Result<Credit> {
        let rank = &self.rank.verified;
        let pin = self.pin.as_mut().context("unregistered Spark return")?;
        ensure!(
            matches!(pin.state, State::Free)
                && !pin.done.device.library.is_quarantined_after_failed_drain()
                && pin.pin.is_committed()
                && key.id.0 != 0
                && key.before == SwapEpoch(0),
            "busy or stale Spark return"
        );
        let extent = rank.return_extent(key.layer, key.victim)?;
        let layer = &rank.resident.layers()[&key.layer];
        let shares = &rank.shares[&key.layer];
        let codes = shares[key.victim].0;
        let mask = layer.resident();
        let resident = |id: usize| mask[id / 64] & (1 << (id % 64)) != 0;
        ensure!(
            layer.mount().tile_order() == ExpertTileOrder::InputMajor
                && shares.get(key.promote).is_some_and(|s| s.0 == codes)
                && resident(key.promote)
                && !resident(key.victim)
                && extent.start == 0
                && extent.end <= rank.writeback.stride,
            "incompatible Spark return pair"
        );
        let credit = Credit {
            key,
            codes,
            digest: rank.selection_digest.clone(),
            world: rank.world,
            rank: rank.rank,
            session: rank.worker_session_id,
            mr_generation: pin.pin.mr_generation,
            stride: rank.writeback.stride,
            bytes: extent.end,
        };
        pin.state = State::Reserved(credit.clone());
        Ok(credit)
    }

    pub(super) fn stage_return(&mut self, Delivered(credit): &Delivered) -> Result<()> {
        let pin = self.pin.as_mut().context("unregistered Spark return")?;
        ensure!(
            matches!(&pin.state, State::Reserved(expected) if expected == credit)
                && !pin.done.device.library.is_quarantined_after_failed_drain()
                && pin.pin.is_committed(),
            "wrong Spark return reservation or retired generation"
        );
        let key = credit.key;
        let extent = self.rank.verified.return_extent(key.layer, key.victim)?;
        ensure!(extent == (0..credit.bytes), "Spark return extent changed");
        let bytes = usize::try_from(credit.bytes)?;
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
        // both buffers unavailable until the generation's final drain.
        pin.state = State::Failed;
        // SAFETY: the readback sealed this rank against further writes.
        // The exclusive generation retains the CUDA pin, repack and event
        // through the prefill owner's drain, including on cancellation.
        unsafe { worker.stage_return(source, self.repack.buffer, &pin.done)? };
        pin.state = State::Copying(key);
        Ok(())
    }

    /// The receipt means only that CUDA consumed this candidate. Neither a
    /// transport completion nor a stamp makes the expert visible to readers.
    pub(super) fn poll_return(&mut self, key: Return) -> Result<bool> {
        let pin = self.pin.as_mut().context("unregistered Spark return")?;
        ensure!(
            !pin.done.device.library.is_quarantined_after_failed_drain() && pin.pin.is_committed(),
            "retired Spark return generation"
        );
        match pin.state {
            State::Staged(done) if done == key => return Ok(true),
            State::Copying(current) if current == key => {}
            _ => anyhow::bail!("wrong Spark return or no copy in flight"),
        }
        pin.state = State::Failed;
        let device = pin.done.device;
        // SAFETY: the event was recorded after the copy on the live owner.
        if !device.run(|| unsafe { device.library.cuda_event_query(pin.done.raw) })? {
            pin.state = State::Copying(key);
            return Ok(false);
        }
        // SAFETY: the sealed landing is idle. The verified word follows the
        // full stride. The pin rechecks the generation under the Release lock.
        unsafe {
            pin.pin
                .stamp_first(self.rank.verified.landing.ready.start, key.id.0)?
        };
        pin.state = State::Staged(key);
        Ok(true)
    }
}

/// One rank, serialized on the attachment's existing QP. The caller retains
/// the victim and each registered area and fences its gather before posting.
pub(super) struct Outbound<'a, B: RemoteArenaBackend> {
    image: WritebackImage<'a, B>,
    credit: Credit,
    writes: Vec<InverseStagingFragment>,
}

impl<'a, B: RemoteArenaBackend> Outbound<'a, B> {
    pub(super) fn open(
        attachment: &'a mut ExpertWritebackAttachment<B>,
        credits: &[Credit],
        inverse: &ResidentInverse,
        rank: usize,
    ) -> Result<Self> {
        let credit = credits.get(rank).context("missing Spark return rank")?;
        let world = credit.world;
        ensure!(
            credits.len() == world
                && attachment.ranks().len() == world
                && inverse.rank_bytes.len() == world
                && inverse.layer_epoch == credit.key.before,
            "incomplete or stale Spark return"
        );
        for (i, c) in credits.iter().enumerate() {
            let bytes = usize::try_from(c.bytes)?;
            ensure!(
                c.rank == i
                    && c.world == world
                    && c.key == credit.key
                    && c.codes == credit.codes
                    && c.digest == credit.digest
                    && c.stride == credit.stride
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
                && first.layer_id == credit.key.layer
                && first.expert_id == credit.key.victim,
            "Spark return inverse differs from reservation"
        );
        let mut writes: Vec<_> = inverse
            .cards
            .iter()
            .flat_map(|plan| plan.staging_writes())
            .filter(|piece| piece.dest_spark_rank == rank)
            .collect();
        writes.sort_by_key(|piece| std::cmp::Reverse(piece.dest_byte_offset));
        let image = attachment.image(rank, credit.stride, credit.bytes, 0)?;
        Ok(Self {
            image,
            credit: credit.clone(),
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
        Ok(self
            .image
            .try_seal(device)?
            .then(|| Delivered(self.credit.clone())))
    }
}

#[cfg(test)]
pub(super) mod delivery;
