//! Single-use Spark landing transferred from the verified rank's return credit.
use super::*;
use crate::remote_arena::{engine::TransferHold, port_budget::Class, window::TransferId};
use cuteafd_core::expert_cache::{OWNER_WRITEBACK_WORDS, PULL_STAGING_SLOT_ALIGN_BYTES};
use cuteafd_ffi::{memory_ledger::Tag, thp_arena::GuardedControlPage};
use cuteafd_loader_placement::placement::{expert_cache::Writeback, planner::Receipt};

enum Authorization {
    Disabled,
    Armed(ThpHostArena),
    Spent,
}

enum PinState {
    Free,
    Held,
    // CUDA has drained but network teardown has not yet retired the mapping.
    UnpinPending,
}

pub(super) struct WritebackState<D: RemoteArenaResponderDriver> {
    authorization: Authorization,
    pub(super) migration: Option<Arc<migration::Route>>,
    pub(super) slot: OwnerSlot<CommittedKvSlot<D>>,
    pub(super) generation: u64,
    pin: PinState,
    retired: Option<ThpHostArena>,
}

impl<D: RemoteArenaResponderDriver> WritebackState<D> {
    pub(super) fn new() -> Self {
        Self {
            authorization: Authorization::Disabled,
            migration: None,
            slot: OwnerSlot::Empty,
            generation: 0,
            pin: PinState::Free,
            retired: None,
        }
    }

    pub(super) fn armed(&self) -> bool {
        matches!(self.authorization, Authorization::Armed(_))
    }

    pub(super) fn pinned(&self) -> bool {
        matches!(self.pin, PinState::Held)
    }

    pub(super) fn reserve(&mut self, bytes: usize) -> Result<ThpHostArena, String> {
        if !matches!(&self.authorization, Authorization::Armed(arena) if arena.len() == bytes) {
            return Err(format!("no unused writeback assignment for {bytes} bytes"));
        }
        self.slot.reserve().map_err(str::to_owned)?;
        // Even an aborted Start cannot be retried: Release names only the session and owner.
        let Authorization::Armed(arena) =
            std::mem::replace(&mut self.authorization, Authorization::Spent)
        else {
            unreachable!("checked under the same host lock")
        };
        Ok(arena)
    }

    fn unpin(&mut self) -> Option<ThpHostArena> {
        debug_assert!(matches!(self.pin, PinState::Held));
        if matches!(self.slot, OwnerSlot::Empty) {
            self.pin = PinState::Free;
            self.retired.take()
        } else {
            // Do not allow another pin, including if the QPs are being
            // destroyed outside the host lock and the MR is still live.
            self.pin = PinState::UnpinPending;
            None
        }
    }

    pub(super) fn retire(&mut self, backing: Option<ThpHostArena>) -> Option<ThpHostArena> {
        debug_assert!(matches!(self.slot, OwnerSlot::InProgress));
        self.retired = backing;
        self.slot = OwnerSlot::Empty;
        self.generation += 1;
        if matches!(self.pin, PinState::Held) {
            None
        } else {
            self.pin = PinState::Free;
            self.retired.take()
        }
    }
}

/// Exclusive worker pin. Keeps the host and mapping alive across network release.
/// Dropping without explicit unpin retains the mapping for the process lifetime,
/// including on unwind. The caller must also retain any undrained CUDA resources.
#[must_use]
pub struct ExpertWritebackPin<D: RemoteArenaResponderDriver> {
    host: Option<Arc<SparkRemoteArenaHost<D>>>,
    pub address: usize,
    pub bytes: usize,
    /// Charge from the certified backing of this exact committed mapping.
    pub registration_bytes: u64,
    /// Same value the coordinator received in RemoteArenaReady.
    pub mr_generation: u64,
}

impl<D: RemoteArenaResponderDriver> ExpertWritebackPin<D> {
    /// The mapping survives Release, but a retired generation must not
    /// accept work or acknowledge a completed copy.
    pub fn is_committed(&self) -> bool {
        self.publish_if_committed(|| {})
    }

    /// Serialize a GPU owner's final local map store with network Release.
    /// The closure runs under the host lock and must only publish local
    /// state. Finish all GPU work, validation and waits before calling.
    pub fn publish_if_committed(&self, publish: impl FnOnce()) -> bool {
        let host = self.host.as_ref().expect("live pin");
        let state = host.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.writeback.pinned() && matches!(&state.writeback.slot, OwnerSlot::Committed(slot)
            if slot.mr_generation == self.mr_generation && slot._arena.ptr() == self.address)
        {
            publish();
            return true;
        }
        false
    }

    /// Only a successful Release deposits this pin's backing after QP teardown
    /// and MR deregistration. An in-progress or failed Release is not a drain.
    pub fn retired_after_drain(&self) -> bool {
        let host = self.host.as_ref().expect("live pin");
        let state = host.state.lock().unwrap_or_else(|e| e.into_inner());
        matches!(state.writeback.slot, OwnerSlot::Empty)
            && state.writeback.retired.as_ref().is_some_and(|arena| {
                arena.as_ptr() as usize == self.address && arena.len() == self.bytes
            })
    }

    /// Publish the first private copy receipt atomically with respect to
    /// Release. This does not acknowledge an expert slot or change routing.
    ///
    /// # Safety
    /// The caller has sealed this image against further DMA, observed its
    /// CUDA completion and verified the word offset against the worker plan.
    pub unsafe fn stamp_first(&self, offset: usize, stamp: u64) -> Result<(), RemoteArenaError> {
        let host = self.host.as_ref().expect("live pin");
        let state = host.state.lock().unwrap_or_else(|e| e.into_inner());
        let OwnerSlot::Committed(slot) = &state.writeback.slot else {
            return Err(RemoteArenaError::InvalidArgument("retired writeback".into()));
        };
        if slot.mr_generation != self.mr_generation || slot._arena.ptr() != self.address
            || stamp == 0 || offset == 0 || !offset.is_multiple_of(size_of::<u64>())
            || offset.checked_add(8).is_none_or(|end| end > slot._arena.bytes())
        {
            return Err(RemoteArenaError::InvalidArgument("invalid writeback receipt".into()));
        }
        // SAFETY: aligned, in the live mapping and exclusively owned above.
        let word = unsafe { &*((self.address + offset) as *const AtomicU64) };
        word.compare_exchange(0, stamp.to_le(), Ordering::Release, Ordering::Relaxed)
            .map_err(|_| RemoteArenaError::InvalidArgument("writeback already stamped".into()))?;
        Ok(())
    }

    /// # Safety
    /// No CPU or GPU may still access this view. Drain all CUDA work and
    /// unregister the host mapping before unpinning.
    pub unsafe fn unpin(mut self) {
        let host = self.host.take().expect("live pin");
        let mut state = host.state.lock().unwrap_or_else(|e| e.into_inner());
        let retired = state.writeback.unpin();
        drop(state);
        drop(retired);
    }
}

impl<D: RemoteArenaResponderDriver> Drop for ExpertWritebackPin<D> {
    fn drop(&mut self) {
        if let Some(host) = self.host.take() {
            std::mem::forget(host);
            tracing::error!("writeback pin abandoned without proof of CUDA drain, retaining host");
        }
    }
}

impl<D: RemoteArenaResponderDriver> SparkRemoteArenaHost<D> {
    /// Transfer the worker's unregistered landing. The session, rank and extent
    /// come from the verified assignment, never from a remote Start frame.
    /// On refusal the caller still owns the original mapping.
    pub fn arm_expert_writeback(
        &self,
        worker_session_id: u64,
        rank: usize,
        bytes: usize,
        arena: ThpHostArena,
    ) -> Result<(), (RemoteArenaControlError, ThpHostArena)> {
        if worker_session_id != self.worker_session_id {
            return Err((
                RemoteArenaControlError::SessionMismatch {
                    expected: self.worker_session_id,
                    actual: worker_session_id,
                },
                arena,
            ));
        }
        if rank != self.rank {
            return Err((
                RemoteArenaControlError::RankMismatch {
                    expected: self.rank,
                    actual: rank,
                },
                arena,
            ));
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if worker_session_id == 0
            || bytes == 0
            || bytes > isize::MAX as usize
            || !bytes.is_multiple_of(REMOTE_ARENA_THP_BYTES)
            || bytes != arena.len()
            || arena.is_mr_registered()
            || !matches!(state.writeback.authorization, Authorization::Disabled)
        {
            return Err((
                RemoteArenaControlError::InvalidArgument(
                    "invalid or repeated expert writeback assignment".into(),
                ),
                arena,
            ));
        }
        state.writeback.authorization = Authorization::Armed(arena);
        Ok(())
    }

    /// Changes on commit and after release has retired any pinned backing.
    pub fn expert_writeback_generation(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .writeback
            .generation
    }

    pub fn pin_expert_writeback(self: &Arc<Self>) -> Option<ExpertWritebackPin<D>> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let wb = &mut state.writeback;
        let OwnerSlot::Committed(slot) = &wb.slot else {
            return None;
        };
        if !matches!(wb.pin, PinState::Free) {
            return None;
        }
        wb.pin = PinState::Held;
        Some(ExpertWritebackPin {
            host: Some(Arc::clone(self)),
            address: slot._arena.ptr(),
            bytes: slot._arena.bytes(),
            registration_bytes: slot._arena.registration_bytes(),
            mr_generation: slot.mr_generation,
        })
    }
}

// Pin exactly one 4 KiB page. The words are little-endian on the wire.
struct ReadbackPage {
    words: std::mem::ManuallyDrop<GuardedControlPage>,
    region: u32,
    registrar: Arc<dyn ArenaRegistrar>,
}

impl ReadbackPage {
    fn register(registrar: Arc<dyn ArenaRegistrar>) -> Result<Self, RemoteArenaError> {
        let words = GuardedControlPage::allocate(Tag::transport(OWNER_WRITEBACK_WORDS))
            .map_err(|error| RemoteArenaError::InvalidArgument(format!("writeback page: {error}")))?;
        // SAFETY: the aligned mapping remains live through deregistration.
        let mr = unsafe {
            registrar.register_host(
                words.as_ptr(), GuardedControlPage::BYTES,
                RemoteArenaAccess::COORDINATOR_LANDING, false,
            )?
        };
        Ok(Self { words: std::mem::ManuallyDrop::new(words), region: mr.region, registrar })
    }

    fn word(&self, rank: usize) -> *mut u64 {
        assert!(rank < GuardedControlPage::BYTES / size_of::<u64>());
        self.words.as_ptr().cast::<u64>().wrapping_add(rank)
    }
}

impl Drop for ReadbackPage {
    fn drop(&mut self) {
        if let Err(error) = self.registrar.deregister(self.region) {
            std::mem::forget(Arc::clone(&self.registrar));
            tracing::error!(%error, "retaining registered writeback page");
        } else {
            // SAFETY: the MR is gone. This is the sole drop of the mapping.
            unsafe { std::mem::ManuallyDrop::drop(&mut self.words) };
        }
    }
}

fn open_port<B: RemoteArenaBackend>(
    engine: &RemoteArenaEngine<B>,
) -> Result<&Arc<PortBudget>, RemoteArenaError> {
    let budget = engine.port_budget().expect("bound at commit");
    if budget.closed() {
        return Err(RemoteArenaError::Terminal {
            reason: "writeback port closed".into(),
        });
    }
    Ok(budget)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ImageState {
    Unposted,
    Posted,
    Returning,
    Sealed,
}

/// Committed network owners only. Worker readiness and credit grants must follow
/// separately. Keep the original peer identities for all-rank teardown.
#[must_use = "release the attachment after stopping all producers"]
pub struct ExpertWritebackAttachment<B: RemoteArenaBackend> {
    pub(super) peers: Vec<SparkControlPeer>,
    pub(super) identity: Arc<()>,
    pub(super) ranks: Vec<AttachedKvRank<B>>,
    release_budget: Duration,
    page: Arc<ReadbackPage>,
    // A sealed image may have an outstanding worker-side CUDA reader.
    // Worker Commit does not retire RTX readers or authorize image reuse.
    images: [ImageState; cuteafd_core::MAX_SPARK_WORLD],
}

/// One serialized rank image. The caller owns the reservation through the
/// worker receipt. Dropping this view does not authorize Apply or reuse.
pub struct WritebackImage<'a, B: RemoteArenaBackend> {
    rank: &'a mut AttachedKvRank<B>,
    page: &'a Arc<ReadbackPage>,
    stride: u64,
    bytes: u64,
    posted: u64,
    previous: u64,
    read: Option<TransferId>,
    state: &'a mut ImageState,
}

impl<B: RemoteArenaBackend> WritebackImage<'_, B> {
    /// Reap posted work without submitting anything, including on cancellation.
    /// True indicates DMA quiescence only, never permission to Apply.
    pub fn poll_once(&mut self) -> Result<bool, RemoteArenaError> {
        self.rank.engine.poll_completions()?;
        Ok(self.rank.engine.in_flight_transfers_len() == 0)
    }

    /// Submit the next contiguous range in destination order after the
    /// source CUDA event. Supply a fresh hold on the registered source for
    /// each call. Advance by the returned byte count (zero for backpressure).
    pub fn try_write(
        &mut self,
        device: i32,
        region: u32,
        offset: u64,
        remaining: u32,
        hold: TransferHold,
    ) -> Result<u32, RemoteArenaError> {
        self.poll_once()?;
        let engine = &mut self.rank.engine;
        let budget = open_port(engine)?;
        if remaining == 0 || u64::from(remaining) > self.bytes - self.posted {
            return Err(RemoteArenaError::InvalidArgument(
                "write outside image".into(),
            ));
        }
        let Some(credit) = budget.try_pull_write_chunk(
            device,
            remaining.min(engine.backend().max_msg_sz()) as usize,
            engine.config().max_inflight_write_bytes,
        ) else {
            open_port(engine)?;
            return Ok(0);
        };
        let bytes = credit.bytes() as u32;
        let op = TransferOp {
            local_region: region,
            local_offset: offset,
            remote_offset: self.posted,
            rkey: self.rank.rkey,
            bytes,
        };
        // Even a failed submit can leave DMA outstanding. A later pre-DMA
        // Cancel must never bypass this attachment's terminal drain.
        if *self.state == ImageState::Unposted {
            *self.state = ImageState::Posted;
        }
        engine.submit(
            RemoteArenaOpcode::Write,
            vec![op],
            Some(Box::new((hold, credit))),
        )?;
        self.posted += u64::from(bytes);
        Ok(bytes)
    }

    /// Hand off one complete image for worker consumption. Even if the
    /// caller loses the acknowledgment, a second image cannot overwrite it.
    pub fn try_seal(&mut self, device: i32) -> Result<bool, RemoteArenaError> {
        if *self.state == ImageState::Sealed {
            return Err(RemoteArenaError::InvalidArgument("writeback already sealed".into()));
        }
        let ready = self.try_fence(device)?;
        if ready {
            *self.state = ImageState::Sealed;
        }
        Ok(ready)
    }

    /// Poll until all payload CQEs from both cards have retired, then
    /// submit exactly one signaled READ. Only Ok(true) permits Apply.
    pub fn try_fence(&mut self, device: i32) -> Result<bool, RemoteArenaError> {
        let idle = self.poll_once()?;
        let engine = &mut self.rank.engine;
        open_port(engine)?;
        if self.posted != self.bytes {
            return Err(RemoteArenaError::InvalidArgument(
                "incomplete writeback image".into(),
            ));
        }
        let index = self.rank.rank;
        let start = index * 8;
        if let Some(id) = self.read {
            if !engine.completed_polled(id)? {
                return Ok(false);
            }
            let word = self.page.word(index);
            // SAFETY: the aligned word is live and its READ completed. The
            // exclusive attachment borrow prevents another DMA to this rank word.
            let actual = u64::from_le(unsafe { std::ptr::read_volatile(word) });
            if actual != self.previous {
                return Err(RemoteArenaError::ProtocolViolation {
                    detail: format!(
                        "rank {index} writeback stamp {actual}, expected {}",
                        self.previous
                    ),
                });
            }
            return Ok(true);
        }
        // A generic engine can bypass a stalled WRITE with a READ. Never
        // enqueue this READ while even one payload operation remains.
        if !idle {
            return Ok(false);
        }
        let Some(credit) = open_port(engine)?.try_read(Class::Pull, index as u8, device, 8) else {
            open_port(engine)?;
            return Ok(false);
        };
        let op = TransferOp {
            local_region: self.page.region,
            local_offset: start as u64,
            remote_offset: self.stride,
            rkey: self.rank.rkey,
            bytes: 8,
        };
        self.read = Some(engine.submit(
            RemoteArenaOpcode::Read,
            vec![op],
            Some(Box::new((Arc::clone(self.page), credit))),
        )?);
        Ok(false)
    }
}

/// Progress stays with the single, non-cloneable client that proved Drain.
/// A fresh view must never reset the offset or reissue an outstanding READ.
#[derive(Default)]
pub(super) struct Cursor {
    posted: u64,
    read: Option<TransferId>,
}

impl<B: RemoteArenaBackend> ExpertWritebackAttachment<B> {
    pub(super) fn unposted(&self, rank: usize) -> bool {
        self.images.get(rank) == Some(&ImageState::Unposted)
    }

    /// Physical root for the coordinator census under its admitted allocation ID.
    pub fn readback_receipt(&self, id: impl Into<String>) -> Receipt {
        Receipt {
            allocation: Writeback::readback_allocation(id),
            address: self.page.words.as_ptr() as u64,
        }
    }

    pub fn ranks(&self) -> &[AttachedKvRank<B>] {
        &self.ranks
    }

    pub fn worker_session(&self, rank: usize) -> Option<u64> {
        self.peers.iter().find(|peer| peer.rank == rank).map(|peer| peer.worker_session_id)
    }

    /// Reap an abandoned image without posting. Wait for true before
    /// releasing its reservation or starting another rank.
    pub fn poll_once(&mut self) -> Result<bool, RemoteArenaError> {
        let mut idle = true;
        for rank in &mut self.ranks {
            if rank.engine.is_terminal() || rank.engine.in_flight_transfers_len() != 0 {
                rank.engine.poll_completions()?;
                idle &= rank.engine.in_flight_transfers_len() == 0;
            }
        }
        Ok(idle)
    }

    /// Use the admitted single-image geometry: repack_bytes == stride,
    /// followed by ready[0]. Only the image view may submit on this QP.
    pub fn image(
        &mut self,
        rank: usize,
        stride: u64,
        bytes: u64,
        previous: u64,
    ) -> Result<WritebackImage<'_, B>, RemoteArenaError> {
        if self
            .ranks
            .iter()
            .any(|r| r.engine.is_terminal() || r.engine.in_flight_transfers_len() != 0)
        {
            return Err(RemoteArenaError::InvalidArgument(
                "busy or terminal writeback attachment".into(),
            ));
        }
        let entry = self
            .ranks
            .iter_mut()
            .find(|r| r.rank == rank)
            .ok_or_else(|| RemoteArenaError::InvalidArgument("unknown writeback rank".into()))?;
        open_port(&entry.engine)?;
        const {
            assert!(cuteafd_core::MAX_SPARK_WORLD <= 256);
        }
        if rank >= cuteafd_core::MAX_SPARK_WORLD
            || matches!(self.images[rank], ImageState::Returning | ImageState::Sealed)
            || bytes == 0
            || bytes > stride
            || !stride.is_multiple_of(PULL_STAGING_SLOT_ALIGN_BYTES)
            || stride
                .checked_add(8)
                .and_then(|n| n.checked_next_multiple_of(REMOTE_ARENA_THP_BYTES as u64))
                != Some(entry.arena_bytes)
        {
            return Err(RemoteArenaError::InvalidArgument(
                "invalid or busy writeback image".into(),
            ));
        }
        let page = Arc::get_mut(&mut self.page)
            .ok_or_else(|| RemoteArenaError::InvalidArgument("busy writeback page".into()))?;
        // SAFETY: the unique page and idle engine exclude any outstanding DMA.
        unsafe { page.word(rank).write_volatile((!previous).to_le()) };
        Ok(WritebackImage {
            rank: entry,
            page: &self.page,
            stride,
            bytes,
            posted: 0,
            previous,
            read: None,
            state: &mut self.images[rank],
        })
    }

    /// Only the transaction client may resume a return. Losing that client
    /// leaves the rank closed even if the last posted piece has completed.
    pub(super) fn advance_return<E: From<RemoteArenaError>>(
        &mut self,
        rank: usize,
        tx: migration::Transaction,
        cursor: &mut Option<Cursor>,
        run: impl FnOnce(&mut WritebackImage<'_, B>) -> Result<(), E>,
    ) -> Result<bool, E> {
        let mut image = if let Some(progress) = cursor {
            let entry = self.ranks.iter_mut().find(|r| r.rank == rank)
                .ok_or_else(|| RemoteArenaError::InvalidArgument("unknown return rank".into()))?;
            if self.images.get(rank) != Some(&ImageState::Returning) {
                return Err(RemoteArenaError::InvalidArgument("stale return image".into()).into());
            }
            WritebackImage {
                rank: entry,
                page: &self.page,
                stride: tx.stride,
                bytes: tx.bytes,
                posted: progress.posted,
                previous: 0,
                read: progress.read,
                state: &mut self.images[rank],
            }
        } else {
            if !self.unposted(rank) {
                return Err(RemoteArenaError::InvalidArgument("return already posted".into()).into());
            }
            let image = self.image(rank, tx.stride, tx.bytes, 0)?;
            *image.state = ImageState::Returning;
            image
        };
        run(&mut image)?;
        *cursor = Some(Cursor { posted: image.posted, read: image.read });
        Ok(*image.state == ImageState::Sealed)
    }

    /// Stop posting before calling. Every source and credit must be held by its
    /// transfer through completion or proven drain. Release requires every
    /// engine to be idle (zero posted and queued work) or terminal with a
    /// proven drain. Otherwise all connections stay, the port is quarantined
    /// until process exit, and no worker receives Release.
    pub fn release(mut self, reason: &str) -> Result<(), RemoteArenaControlError> {
        for rank in &mut self.ranks {
            if !rank.engine.dma_quiescent() || rank.engine.pending_ops_len() != 0 {
                rank.engine.fail_and_drain(reason);
            }
        }
        if self.ranks.iter().any(|rank| !rank.engine.dma_quiescent()) {
            return Err(RemoteArenaError::Terminal {
                reason: "writeback DMA quiescence unproven, retaining all ranks".into(),
            }
            .into());
        }
        self.ranks.clear();
        release_remote_arena_peers_until(
            &self.peers,
            RemoteArenaOwner::ExpertWriteback,
            reason,
            false,
            Instant::now() + self.release_budget,
        )
    }
}

impl<B: RemoteArenaBackend> Drop for ExpertWritebackAttachment<B> {
    fn drop(&mut self) {
        // Includes unwind during drain. Never drop a backend with unknown DMA.
        if self.ranks.iter().any(|rank| !rank.engine.dma_quiescent()) {
            // Retain the connections before the first quarantine log can unwind.
            let retained = std::mem::ManuallyDrop::new(std::mem::take(&mut self.ranks));
            for rank in retained.iter() {
                if let Some(budget) = rank.engine.port_budget() {
                    budget.quarantine_writeback();
                }
            }
        }
    }
}

impl<D: RemoteArenaInitiatorDriver> RemoteArenaClusterClient<D> {
    pub fn attach_expert_writeback(
        &self,
        peers: &[SparkControlPeer],
        per_rank_bytes: usize,
        engine_config: EngineConfig,
        budget: &Arc<PortBudget>,
    ) -> Result<ExpertWritebackAttachment<D::Backend>, RemoteArenaControlError> {
        // A successful Start consumes the worker's only reservation. Check
        // here and again when binding the engine in case the port closed meanwhile.
        if engine_config.max_inflight_write_bytes == Some(0) {
            return Err(RemoteArenaControlError::InvalidArgument(
                "zero writeback byte limit".into(),
            ));
        }
        if budget.closed() {
            return Err(RemoteArenaControlError::InvalidArgument(
                "writeback port closed".into(),
            ));
        }
        // Allocate on the same PD before consuming the single-use worker arms.
        let registrar = Arc::clone(&self.driver)
            .writeback_registrar()
            .ok_or_else(|| {
                RemoteArenaControlError::InvalidArgument("no strict writeback registrar".into())
            })?;
        let page = Arc::new(ReadbackPage::register(registrar)?);
        let staged =
            self.start_cluster_phase1(peers, RemoteArenaOwner::ExpertWriteback, per_rank_bytes)?;
        let ranks =
            self.commit_kv_phase2(staged, SingleSet::ExpertWriteback(budget), engine_config)?;
        Ok(ExpertWritebackAttachment {
            peers: peers.to_vec(),
            identity: Arc::new(()),
            images: [ImageState::Unposted; cuteafd_core::MAX_SPARK_WORLD],
            page,
            ranks,
            release_budget: self.release_in_progress_deadline.unwrap_or(self.timeout),
        })
    }
}
