//! Single-use Spark landing. No worker arms this until it admits a capped assignment.
use super::*;

enum Authorization {
    Disabled,
    Armed(usize),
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
    pub(super) slot: OwnerSlot<CommittedKvSlot<D>>,
    pub(super) generation: u64,
    pin: PinState,
    retired: Option<ThpHostArena>,
}

impl<D: RemoteArenaResponderDriver> WritebackState<D> {
    pub(super) fn new() -> Self {
        Self {
            authorization: Authorization::Disabled,
            slot: OwnerSlot::Empty,
            generation: 0,
            pin: PinState::Free,
            retired: None,
        }
    }

    pub(super) fn reserve(&mut self, bytes: usize) -> Result<(), String> {
        if !matches!(self.authorization, Authorization::Armed(expected) if bytes == expected) {
            return Err(format!("no unused writeback assignment for {bytes} bytes"));
        }
        self.slot.reserve().map_err(str::to_owned)?;
        // Even an aborted Start cannot be retried: Release names only the session and owner.
        self.authorization = Authorization::Spent;
        Ok(())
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
    /// Same value the coordinator received in RemoteArenaReady.
    pub mr_generation: u64,
}

impl<D: RemoteArenaResponderDriver> ExpertWritebackPin<D> {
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
    /// Worker-local only. Supply the session, rank and THP extent from the
    /// independently validated assignment, never from a remote Start frame.
    pub fn arm_expert_writeback(
        &self,
        worker_session_id: u64,
        rank: usize,
        bytes: usize,
    ) -> Result<(), RemoteArenaControlError> {
        if worker_session_id != self.worker_session_id {
            return Err(RemoteArenaControlError::SessionMismatch {
                expected: self.worker_session_id,
                actual: worker_session_id,
            });
        }
        if rank != self.rank {
            return Err(RemoteArenaControlError::RankMismatch {
                expected: self.rank,
                actual: rank,
            });
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if worker_session_id == 0
            || bytes == 0
            || bytes > isize::MAX as usize
            || !bytes.is_multiple_of(REMOTE_ARENA_THP_BYTES)
            || !matches!(state.writeback.authorization, Authorization::Disabled)
        {
            return Err(RemoteArenaControlError::InvalidArgument(
                "invalid or repeated expert writeback assignment".into(),
            ));
        }
        state.writeback.authorization = Authorization::Armed(bytes);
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
            mr_generation: slot.mr_generation,
        })
    }
}

/// Committed network owners only. Worker readiness and credit grants must follow
/// separately. Keep the original peer identities for all-rank teardown.
#[must_use = "release the attachment after stopping all producers"]
pub struct ExpertWritebackAttachment<B: RemoteArenaBackend> {
    peers: Vec<SparkControlPeer>,
    ranks: Vec<AttachedKvRank<B>>,
    release_budget: Duration,
}

impl<B: RemoteArenaBackend> ExpertWritebackAttachment<B> {
    pub fn ranks_mut(&mut self) -> &mut [AttachedKvRank<B>] {
        &mut self.ranks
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
        if budget.closed() {
            return Err(RemoteArenaControlError::InvalidArgument(
                "writeback port closed".into(),
            ));
        }
        let staged =
            self.start_cluster_phase1(peers, RemoteArenaOwner::ExpertWriteback, per_rank_bytes)?;
        let ranks =
            self.commit_kv_phase2(staged, SingleSet::ExpertWriteback(budget), engine_config)?;
        Ok(ExpertWritebackAttachment {
            peers: peers.to_vec(),
            ranks,
            release_budget: self.release_in_progress_deadline.unwrap_or(self.timeout),
        })
    }
}
