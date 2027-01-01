//! Spark return credit before and after transport adoption.
use super::{load_watch, LoadedRank, VerifiedRank, Writeback};
use crate::shared::memory::{device::Allocation, weight_arena::DeviceArena};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{memory_layout::ArenaTag, remote_arena::REMOTE_ARENA_THP_BYTES};
use cuteafd_ffi::{
    memory_ledger::{self, MemoryKind, Space},
    push_ring::RegisteredHostMapping,
    thp_arena::{ThpHostArena, ThpSystem},
    NativeLibrary,
};
use cuteafd_loader_placement::placement::planner;
use cuteafd_transport::remote_arena::{control::ExpertWritebackPin, RemoteArenaResponderDriver};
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
}

impl<'d, D: RemoteArenaResponderDriver> CudaPin<'d, D> {
    pub(super) fn register(
        pin: ExpertWritebackPin<D>,
        rank: &VerifiedRank,
        library: &'d NativeLibrary,
        address: usize,
    ) -> Result<Self> {
        let registration = (|| {
            ensure!(
                pin.address == address
                    && pin.bytes as u64 == rank.writeback.landing_bytes
                    && pin.mr_generation != 0,
                "committed Spark writeback differs from the verified landing"
            );
            let tag = memory_ledger::tag(MemoryKind::Transport, &rank.landing.id);
            // SAFETY: the exclusive worker pin keeps the original THP mapping
            // live even across network Release, until unregister succeeds.
            unsafe {
                RegisteredHostMapping::register(library, pin.address as *mut _, pin.bytes, tag)
            }
        })();
        match registration {
            Ok(registration) => Ok(Self { pin, registration }),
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
