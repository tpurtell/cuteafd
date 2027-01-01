//! Explicit qualification transport for a dedicated Spark KV grant. One
//! ticket owns every rank slot until its final strict reads have retired.
//! The responder packs in destination order, so the NIC scatters directly
//! into each contiguous landing run. No intermediate RTX scratch or CUDA
//! consumer can outlive the ticket.
use super::*;
use cuteafd_ffi::gather1519::{CAP, COUNT, DONE, GRANT, OUTPUT, RESERVED};
use cuteafd_transport::remote_arena::{NativeArenaRegistrar, RegisteredHostBuffer};

pub(super) struct Gather {
    pub(super) slots: Vec<Slot>,
    reads: Vec<RoutedOp>,
}

pub(super) struct Slot {
    pub(super) ctrl: RegisteredHostBuffer,
    sequence: u32,
    active: Option<(RoutedOp, usize)>,
}

impl RemoteArenaCopyEngine<'_> {
    pub(in crate::shared::prefix) fn validate_gather(
        layout: KvVaultLayout,
        limits: VaultLimits,
        ranks: usize,
    ) -> Result<()> {
        ensure!(
            layout.ranks() == ranks && ranks <= cuteafd_core::MAX_SPARK_WORLD,
            "gather rank count mismatch or outside the port budget"
        );
        ensure!(
            limits.tickets == 1 && !limits.timeout.is_zero() && limits.ops_per_ticket >= 2 * ranks,
            "gather needs a nonzero timeout and one ticket with room for two writes per rank"
        );
        ensure!(
            layout.per_rank_reservation_bytes() <= (GRANT - RESERVED) as u64,
            "gather layout overlaps the command/output slot"
        );
        Ok(())
    }

    pub(in crate::shared::prefix) fn reserve_gather(
        &mut self,
        layout: KvVaultLayout,
        limits: VaultLimits,
    ) -> Result<KvVault> {
        Self::validate_gather(layout, limits, self.ranks.len())?;
        ensure!(
            self.next_flat_offset == 0 && self.ranks.iter().all(|r| r.arena_bytes == GRANT as u64),
            "gather needs a dedicated grant"
        );
        let ctx = self
            .context_guard
            .clone()
            .context("missing gather context")?
            .downcast::<NativeArenaContext>()
            .map_err(|_| anyhow!("wrong gather context"))?;
        let registrar = Arc::new(NativeArenaRegistrar::from_context(ctx));
        let mut slots = reserved(self.ranks.len())?;
        for _ in &self.ranks {
            slots.push(Slot {
                ctrl: RegisteredHostBuffer::allocate_and_register(OUTPUT, registrar.clone())?,
                sequence: 0,
                active: None,
            });
        }
        let reads = reserved(limits.ops_per_ticket)?;
        let vault = self.reserve_vaults(&[layout], limits)?[0];
        ensure!(
            self.prefix_rank_bytes >= RESERVED as u64,
            "gather slot overlaps sealed pages"
        );
        self.prefix_rank_bytes = 0;
        self.vaults.as_mut().unwrap().gather = Some(Gather { slots, reads });
        Ok(vault)
    }
}

impl<B: RemoteArenaBackend> KvVaultTransport<'_, '_, B> {
    /// Only valid on a dedicated, negotiated qualification vault. No command
    /// is posted until drive. The normal planner validates all sealed generations,
    /// headers, fragments and destinations before we copy the descriptors.
    pub fn fetch_gather_qualification(
        &mut self,
        vault: KvVault,
        records: &[VaultRecordFetch<'_>],
    ) -> Result<VaultTicket, VaultError> {
        let ticket = self.fetch_records(vault, records)?;
        let state = self.engine.vaults.as_mut().unwrap();
        let batch = &mut state.tickets[ticket.index];
        let plan = state
            .gather
            .as_mut()
            .context("no negotiated gather grant")
            .and_then(|g| g.plan(batch, &self.engine.ranks));
        if let Err(err) = plan {
            batch.clear();
            return Err(VaultError::Rejected(err.to_string()));
        }
        // Replace the read waiters installed by fetch_records with command waiters.
        batch.producers_ready = false;
        batch.announce(
            // fetch_records verified this shared attachment. The port may
            // close concurrently, which drive handles via the rank drain.
            self.engine.ranks[0]
                .engine
                .port_budget()
                .expect("attached port"),
            &self.engine.read_device_ids,
        );
        Ok(ticket)
    }
}

fn word(buf: &mut [u8], at: usize, n: u32) {
    buf[at..at + 4].copy_from_slice(&n.to_le_bytes());
}

fn control(slot: &Slot, mut route: RoutedOp, offset: usize, bytes: usize) -> RoutedOp {
    route.op.local_region = slot.ctrl.region();
    route.op.local_offset = offset as u64;
    route.op.remote_offset = offset as u64;
    route.op.bytes = bytes as u32;
    route
}

fn append(batch: &mut Batch<'_>, op: RoutedOp) {
    let next = batch.ops.len();
    batch.ops.push(op);
    if let Some(last) = batch.groups.last_mut().filter(|g| g.rank == op.rank) {
        last.end += 1;
    } else {
        batch.groups.push(Group {
            rank: op.rank,
            dev: op.dev,
            next,
            end: next + 1,
            waiting: None,
        });
    }
}

impl Gather {
    pub(super) fn receipts(
        &self,
        inv: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str,
    ) -> Result<()> {
        inv.host(&format!("{name}.gather.slots"), &self.slots)?;
        inv.host(&format!("{name}.gather.reads"), &self.reads)?;
        for (i, slot) in self.slots.iter().enumerate() {
            inv.host_backing(
                &format!("{name}.gather.rank{i}"),
                slot.ctrl.as_ptr() as u64,
                slot.ctrl.len() as u64,
            )?;
        }
        Ok(())
    }

    fn plan<B: RemoteArenaBackend>(
        &mut self,
        batch: &mut Batch<'_>,
        ranks: &[RemoteRankEndpoint<B>],
    ) -> Result<()> {
        self.reads.clear();
        for slot in &mut self.slots {
            slot.active = None;
        }
        let owner = batch.ops[0].dev;
        for g in &batch.groups {
            ensure!(g.dev == owner, "gather crosses owner devices");
            let slot = &mut self.slots[g.rank];
            let engine = &ranks[g.rank].engine;
            let max = engine.backend().max_msg_sz();
            let count = g.end - g.next;
            ensure!(
                count <= CAP && slot.sequence < u32::MAX,
                "gather slot exhausted"
            );
            let payload = 4 + count * 12;
            ensure!(
                payload <= max as usize
                    && REMOTE_ARENA_MAX_CHAIN >= 2
                    && engine.backend().window_per_qp() >= 2
                    && payload + 4 <= MAX_SAVE_CHAIN_BYTES
                    && engine
                        .config()
                        .max_inflight_write_bytes
                        .is_none_or(|cap| cap >= payload + 4),
                "gather command cannot fit one RC chain"
            );
            slot.active = Some((batch.ops[g.next], payload));
            let cmd = slot.ctrl.as_mut_slice();
            word(cmd, COUNT, count as u32);
            let ops = &mut batch.ops[g.next..g.end];
            ops.sort_unstable_by_key(|r| (r.op.local_region, r.op.local_offset));
            let mut packed = 0u32;
            for (i, mut route) in ops.iter().copied().enumerate() {
                let src = u32::try_from(route.op.remote_offset)?;
                let len = route.op.bytes;
                ensure!(
                    (src | len) % 16 == 0
                        && src >= RESERVED as u32
                        && src.checked_add(len).is_some_and(|end| end <= GRANT as u32)
                        && len <= (RESERVED - OUTPUT) as u32 - packed,
                    "invalid gather span"
                );
                let at = COUNT + 4 + 12 * i;
                word(cmd, at, src);
                word(cmd, at + 4, packed);
                word(cmd, at + 8, len);
                route.op.remote_offset = OUTPUT as u64 + u64::from(packed);
                packed += len;
                if let Some(prev) = self.reads.last_mut().filter(|p| {
                    p.rank == g.rank
                        && p.op.local_region == route.op.local_region
                        && p.op.local_offset.checked_add(u64::from(p.op.bytes))
                            == Some(route.op.local_offset)
                        && p.op.bytes.checked_add(len).is_some_and(|n| n <= max)
                }) {
                    prev.op.bytes += len;
                } else {
                    self.reads.push(route);
                }
            }
        }
        // Commit per-rank sequences only after all fallible validation.
        batch.ops.clear();
        batch.groups.clear();
        batch.demand = Demand::Command;
        for slot in &mut self.slots {
            let Some((read, payload)) = slot.active else {
                continue;
            };
            slot.sequence += 1;
            let cmd = slot.ctrl.as_mut_slice();
            word(cmd, 0, slot.sequence);
            append(batch, control(slot, read, COUNT, payload));
            append(batch, control(slot, read, 0, 4));
        }
        Ok(())
    }

    // All WRs for this phase have retired. Never inspect a control buffer
    // while a previous ack read could still be writing to it.
    pub(super) fn advance(&mut self, batch: &mut Batch<'_>) -> Result<()> {
        batch.ops.clear();
        batch.producers_ready = false;
        for slot in &self.slots {
            let Some((read, _)) = slot.active else {
                continue;
            };
            if batch.demand == Demand::Ack {
                let ack =
                    u32::from_le_bytes(slot.ctrl.as_slice()[DONE..DONE + 4].try_into().unwrap());
                if ack == slot.sequence {
                    continue;
                }
                ensure!(
                    ack == slot.sequence - 1,
                    "unexpected gather acknowledgement"
                );
            }
            append(batch, control(slot, read, DONE, 4));
        }
        if batch.groups.is_empty() {
            batch.demand = Demand::GatherRead;
            for &read in &self.reads {
                append(batch, read);
            }
        } else {
            batch.demand = Demand::Ack;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::tests::make_mock_cluster;
    use super::super::tests::{bind_port, plain, BASE, LIMITS};
    use super::*;
    use cuteafd_transport::remote_arena::{
        MockArenaRegistrar, MockFault, MockLocalMemory, MockRemoteArenaBackend,
    };

    fn setup(
        layout: KvVaultLayout,
        write_cap: Option<usize>,
    ) -> Result<(
        RemoteArenaCopyEngine<'static, MockRemoteArenaBackend>,
        KvVault,
        MockLocalMemory,
        Arc<MockArenaRegistrar>,
    )> {
        let (mut engine, memory, _) = make_mock_cluster(
            layout.ranks(),
            12 << 20,
            &[(BASE, 65536, 0, false)],
            Vec::new(),
            write_cap,
        )?;
        bind_port(&mut engine)?;
        engine.owner_landing_verified = true;
        let vault = engine.reserve_vaults(
            &[layout],
            VaultLimits {
                tickets: 1,
                ..LIMITS
            },
        )?[0];
        let state = engine.vaults.as_mut().unwrap();
        state.pools[0].sealed.fill(Some(1));
        let registrar = MockArenaRegistrar::new();
        let mut slots = Vec::new();
        for _ in 0..layout.ranks() {
            let ctrl = RegisteredHostBuffer::allocate_and_register(OUTPUT, registrar.clone())?;
            memory.insert_region(ctrl.region(), OUTPUT);
            slots.push(Slot {
                ctrl,
                sequence: 0,
                active: None,
            });
        }
        state.gather = Some(Gather {
            slots,
            reads: reserved(LIMITS.ops_per_ticket)?,
        });
        Ok((engine, vault, memory, registrar))
    }

    fn request() -> VaultRecordFetch<'static> {
        VaultRecordFetch {
            slot: 0,
            generation: 1,
            bank: 0,
            rows: &[5, 1, 5],
            dst: DeviceRange {
                addr: BASE,
                bytes: 3 * 656,
            },
            header_dst: None,
        }
    }

    fn two_rank_requests() -> [VaultRecordFetch<'static>; 2] {
        [0, 1].map(|slot| {
            let mut record = request();
            record.slot = slot;
            record.dst.addr += slot * 4096;
            record
        })
    }

    #[test]
    fn grant_preflight_checks_topology_capacity_and_ticket_limits() -> Result<()> {
        let limits = VaultLimits {
            tickets: 1,
            ..LIMITS
        };
        let layout = KvVaultLayout::new(2, 1, plain(), 2)?;
        let check = RemoteArenaCopyEngine::validate_gather;
        check(layout, limits, 2)?;
        assert!(check(layout, limits, 1).is_err());
        assert!(check(layout, LIMITS, 2).is_err());
        assert!(check(
            layout,
            VaultLimits {
                timeout: Duration::ZERO,
                ..limits
            },
            2
        )
        .is_err());
        assert!(check(
            layout,
            VaultLimits {
                ops_per_ticket: 3,
                ..limits
            },
            2
        )
        .is_err());
        assert!(check(KvVaultLayout::new(2048, 1, plain(), 2)?, limits, 2).is_err());
        Ok(())
    }

    #[test]
    fn completed_two_rank_reads_win_deadline_and_reuse_next_sequence() -> Result<()> {
        let (mut engine, vault, memory, registrar) =
            setup(KvVaultLayout::new(2, 1, plain(), 2)?, None)?;
        for seq in [1u32, 2] {
            let ticket = engine
                .vault_transport()
                .fetch_gather_qualification(vault, &two_rank_requests())?;
            // MockLocalMemory and the Rust control buffers are separate. Mirror the
            // command into the mock NIC, then mirror only the retired ack bytes back.
            let state = engine.vaults.as_ref().unwrap();
            for slot in &state.gather.as_ref().unwrap().slots {
                memory.write(slot.ctrl.region(), 0, slot.ctrl.as_slice());
            }
            engine.vault_transport().drive()?;
            for rank in 0..2 {
                let arena = engine
                    .rank_engine_mut(rank)
                    .backend_mut()
                    .remote_arena_mut();
                assert_eq!(arena[..4], seq.to_le_bytes());
                assert_eq!(arena[DONE..DONE + 4], (seq - 1).to_le_bytes());
                arena[OUTPUT..OUTPUT + 3 * 656].fill(10 * seq as u8 + rank as u8);
                word(arena, DONE, seq);
            }
            engine.vault_transport().drive()?;
            let state = engine.vaults.as_mut().unwrap();
            for slot in &mut state.gather.as_mut().unwrap().slots {
                let ack = memory.read(slot.ctrl.region(), DONE, 4);
                assert_eq!(ack, seq.to_le_bytes());
                slot.ctrl.as_mut_slice()[DONE..DONE + 4].copy_from_slice(&ack);
            }
            engine.vault_transport().drive()?;
            let batch = &mut engine.vaults.as_mut().unwrap().tickets[ticket.index];
            assert!(batch.demand == Demand::GatherRead && batch.inflight.len() == 2);
            batch.started = Instant::now() - LIMITS.timeout;
            engine.vault_transport().drive()?;
            assert_eq!(
                engine.vault_transport().poll_ticket(ticket),
                VaultStatus::CompleteGpuVisible
            );
            for rank in 0..2 {
                assert_eq!(
                    memory.read(0, rank * 4096, 3 * 656),
                    vec![10 * seq as u8 + rank as u8; 3 * 656]
                );
            }
        }
        drop(engine);
        assert_eq!(
            (registrar.live_count(), registrar.deregister_count()),
            (0, 2)
        );
        Ok(())
    }

    #[test]
    fn drop_inflight_command_retains_control_registration_only_on_unproven_drain() -> Result<()> {
        for unproven in [false, true] {
            let (mut engine, vault, _, registrar) =
                setup(KvVaultLayout::new(1, 1, plain(), 1)?, None)?;
            let port = engine.port_budget().unwrap().clone();
            let backend = engine.rank_engine_mut(0).backend_mut();
            backend.auto_execute_on_post = false;
            if unproven {
                backend.push_fault(MockFault::FailDrainQp { qp_idx: 0 });
            }
            let ticket = engine
                .vault_transport()
                .fetch_gather_qualification(vault, &[request()])?;
            engine.vault_transport().drive()?;
            assert_eq!(engine.rank_engine(0).in_flight_wrs(), 2);
            assert_eq!(
                engine.vault_transport().poll_ticket(ticket),
                VaultStatus::Pending
            );
            drop(engine);
            assert_eq!(port.closed(), unproven);
            assert_eq!(registrar.live_count(), usize::from(unproven));
            assert_eq!(registrar.deregister_count(), usize::from(!unproven));
        }
        Ok(())
    }

    #[test]
    fn failed_qp_destroy_quarantines_idle_control_registration() -> Result<()> {
        let (mut engine, _, _, registrar) = setup(KvVaultLayout::new(1, 1, plain(), 1)?, None)?;
        engine
            .rank_engine_mut(0)
            .backend_mut()
            .push_fault(MockFault::FailDestroySet);
        drop(engine);
        assert_eq!(
            (registrar.live_count(), registrar.deregister_count()),
            (1, 0)
        );
        Ok(())
    }

    #[test]
    fn one_partial_command_failure_drains_both_ranks_and_quarantines_both_slots() -> Result<()> {
        let (mut engine, vault, _, registrar) = setup(KvVaultLayout::new(2, 1, plain(), 2)?, None)?;
        let port = engine.port_budget().unwrap().clone();
        engine.rank_engine_mut(0).backend_mut().auto_execute_on_post = false;
        let backend = engine.rank_engine_mut(1).backend_mut();
        backend.push_fault(MockFault::PartialPost {
            qp_idx: 0,
            posted: 1,
        });
        backend.push_fault(MockFault::FailDrainQp { qp_idx: 0 });
        let ticket = engine
            .vault_transport()
            .fetch_gather_qualification(vault, &two_rank_requests())?;
        assert!(matches!(
            engine.vault_transport().drive(),
            Err(VaultError::Transport {
                quiescent: false,
                ..
            })
        ));
        assert!(engine.rank_engine(0).is_drain_quiescent());
        assert!(!engine.rank_engine(1).is_drain_quiescent());
        assert!(matches!(
            engine.vault_transport().poll_ticket(ticket),
            VaultStatus::Failed {
                quiescent: false,
                ..
            }
        ));
        drop(engine);
        assert!(port.closed());
        assert_eq!(
            (registrar.live_count(), registrar.deregister_count()),
            (2, 0)
        );
        Ok(())
    }

    #[test]
    fn command_and_ack_gate_compact_reads_until_retirement() -> Result<()> {
        let (mut engine, vault, memory, _) = setup(KvVaultLayout::new(1, 1, plain(), 1)?, None)?;
        let ticket = engine
            .vault_transport()
            .fetch_gather_qualification(vault, &[request()])?;
        let state = engine.vaults.as_ref().unwrap();
        let gather = state.gather.as_ref().unwrap();
        let ctrl = &gather.slots[0].ctrl;
        assert_eq!(gather.reads.len(), 1);
        assert_eq!(gather.reads[0].op.bytes, 3 * 656);
        // MockLocalMemory models NIC MRs separately from the registered host allocations.
        memory.write(ctrl.region(), 0, ctrl.as_slice());
        engine.vault_transport().drive()?;
        let state = engine.vaults.as_ref().unwrap();
        assert_eq!(state.tickets[0].inflight[0].credit.bytes(), 8 + 3 * 12);
        let base = state.pools[0].rank_base as usize;
        let arena = engine.rank_engine_mut(0).backend_mut().remote_arena_mut();
        let get = |at| u32::from_le_bytes(arena[at..at + 4].try_into().unwrap()) as usize;
        assert_eq!((get(0), get(COUNT)), (1, 3));
        for (i, row) in [5, 1, 5].into_iter().enumerate() {
            let at = COUNT + 4 + i * 12;
            assert_eq!(
                (get(at), get(at + 4), get(at + 8)),
                (base + row * 656, i * 656, 656)
            );
        }
        arena[OUTPUT..OUTPUT + 3 * 656].fill(77);
        for _ in 0..3 {
            engine.vault_transport().drive()?;
            assert_eq!(
                engine.vault_transport().poll_ticket(ticket),
                VaultStatus::Pending
            );
            assert_eq!(memory.read(0, 0, 1), [0]);
            assert_eq!(
                engine.vaults.as_ref().unwrap().tickets[0].inflight[0]
                    .credit
                    .bytes(),
                4
            );
        }
        // Mirror the matching ack in the mock host MR, after the read completed.
        let state = engine.vaults.as_mut().unwrap();
        word(
            state.gather.as_mut().unwrap().slots[0].ctrl.as_mut_slice(),
            DONE,
            1,
        );
        engine.vault_transport().drive()?;
        engine.vault_transport().drive()?;
        assert!(engine
            .vault_transport()
            .fetch_gather_qualification(vault, &[request()])
            .is_err());
        assert_eq!(
            engine.vault_transport().poll_ticket(ticket),
            VaultStatus::CompleteGpuVisible
        );
        assert_eq!(memory.read(0, 0, 3 * 656), vec![77; 3 * 656]);
        assert_eq!(
            engine.vault_transport().poll_ticket(ticket),
            VaultStatus::Closed
        );
        Ok(())
    }

    #[test]
    fn bms_headers_are_distinct_and_ack_retries_only_lagging_ranks() -> Result<()> {
        use cuteafd_core::{remote_arena::KvBankPage, BmsPageLayout, KV_BMS_PAGE_VERSION};
        let bms = BmsPageLayout::new(64, 416, 272);
        let layout = KvVaultLayout::new(
            2,
            2,
            KvBankPage {
                page_bytes: bms.stride() as u64,
                records_per_page: 64,
                record_bytes: 416,
                format_version: KV_BMS_PAGE_VERSION,
                bms: Some(bms),
            },
            2,
        )?;
        let (mut engine, vault, _, _) = setup(layout, None)?;
        let requests = [0, 1].map(|slot| VaultRecordFetch {
            slot,
            generation: 1,
            bank: slot as u32,
            rows: &[39, 1, 34],
            dst: DeviceRange {
                addr: BASE + 4096 * slot,
                bytes: 3 * 416,
            },
            header_dst: Some(DeviceRange {
                addr: BASE + 8192 + 4096 * slot,
                bytes: 2 * 272,
            }),
        });
        let ticket = engine
            .vault_transport()
            .fetch_gather_qualification(vault, &requests)?;
        let state = engine.vaults.as_ref().unwrap();
        let gather = state.gather.as_ref().unwrap();
        assert_eq!(gather.reads.len(), 4);
        for (rank, slot) in gather.slots.iter().enumerate() {
            let cmd = slot.ctrl.as_slice();
            let base = state.pools[0].rank_base + layout.bank_location(rank as u64, rank as u32)?.1;
            for (i, block) in [0, 2].into_iter().enumerate() {
                let at = COUNT + 4 + (3 + i) * 12;
                let src = u32::from_le_bytes(cmd[at..at + 4].try_into().unwrap());
                assert_eq!(u64::from(src), base + layout.header_offset(block)?);
            }
        }
        engine.vault_transport().drive()?;
        engine.vault_transport().drive()?;
        let state = engine.vaults.as_mut().unwrap();
        word(
            state.gather.as_mut().unwrap().slots[0].ctrl.as_mut_slice(),
            DONE,
            1,
        );
        engine.vault_transport().drive()?;
        let state = engine.vaults.as_ref().unwrap();
        assert_eq!(state.tickets[0].inflight.len(), 1);
        assert_eq!(state.tickets[0].inflight[0].rank, 1);
        assert_eq!(
            engine.vault_transport().poll_ticket(ticket),
            VaultStatus::Pending
        );
        Ok(())
    }

    #[test]
    fn partial_command_with_unproven_drain_quarantines_the_control_mr() -> Result<()> {
        let (mut engine, vault, _, _) = setup(KvVaultLayout::new(1, 1, plain(), 1)?, None)?;
        let backend = engine.rank_engine_mut(0).backend_mut();
        backend.push_fault(MockFault::PartialPost {
            qp_idx: 0,
            posted: 1,
        });
        backend.push_fault(MockFault::FailDrainQp { qp_idx: 0 });
        let mut tx = engine.vault_transport();
        let ticket = tx.fetch_gather_qualification(vault, &[request()])?;
        assert!(matches!(
            tx.drive(),
            Err(VaultError::Transport {
                quiescent: false,
                ..
            })
        ));
        assert!(matches!(
            tx.poll_ticket(ticket),
            VaultStatus::Failed {
                quiescent: false,
                ..
            }
        ));
        assert!(engine
            .vaults
            .as_ref()
            .unwrap()
            .gather
            .as_ref()
            .unwrap()
            .slots[0]
            .ctrl
            .is_empty());
        Ok(())
    }

    #[test]
    fn reject_split_command_before_posting() -> Result<()> {
        let (mut engine, vault, _, _) = setup(KvVaultLayout::new(1, 1, plain(), 1)?, Some(43))?;
        assert!(matches!(
            engine
                .vault_transport()
                .fetch_gather_qualification(vault, &[request()]),
            Err(VaultError::Rejected(_))
        ));
        let state = engine.vaults.as_ref().unwrap();
        assert_eq!(state.gather.as_ref().unwrap().slots[0].sequence, 0);
        assert!(!engine.vault_work_pending());
        assert_eq!(engine.rank_engine(0).in_flight_wrs(), 0);
        Ok(())
    }

    #[test]
    fn wrong_ack_or_elapsed_ticket_deadline_is_terminal() -> Result<()> {
        for timeout in [false, true] {
            let (mut engine, vault, _, _) = setup(KvVaultLayout::new(1, 1, plain(), 1)?, None)?;
            let ticket = engine
                .vault_transport()
                .fetch_gather_qualification(vault, &[request()])?;
            engine.vault_transport().drive()?;
            engine.vault_transport().drive()?;
            let state = engine.vaults.as_mut().unwrap();
            if timeout {
                state.tickets[0].started = Instant::now() - LIMITS.timeout;
            } else {
                word(
                    state.gather.as_mut().unwrap().slots[0].ctrl.as_mut_slice(),
                    DONE,
                    2,
                );
            }
            assert!(engine.vault_transport().drive().is_err());
            assert!(matches!(
                engine.vault_transport().poll_ticket(ticket),
                VaultStatus::Failed { .. }
            ));
        }
        Ok(())
    }
}
