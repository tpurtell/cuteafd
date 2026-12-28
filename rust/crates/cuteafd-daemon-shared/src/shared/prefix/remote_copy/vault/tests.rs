use super::super::tests::make_mock_cluster;
use super::*;
use cuteafd_core::{remote_arena::KvBankPage, BmsPageLayout, KV_BMS_PAGE_VERSION};
use cuteafd_transport::remote_arena::{MockFault, MockRemoteArenaBackend};

const BASE: u64 = 0x3000_0000;
const DST: u64 = 0x4000_0000;
const LIMITS: VaultLimits = VaultLimits {
    tickets: 2,
    ops_per_ticket: 64,
    timeout: Duration::from_secs(1),
};

// Give each simulated cluster a unique NIC, including those testing
// unproven failures which leave the port closed for the process lifetime.
fn bind_port(
    engine: &mut RemoteArenaCopyEngine<'_, MockRemoteArenaBackend>,
) -> Result<Arc<PortBudget>> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let nic = format!("test-vault-port-{}", NEXT.fetch_add(1, Ordering::Relaxed));
    for rank in &mut engine.ranks {
        rank.engine.backend_mut().set_rdma_port(&nic, 1);
    }
    let budget = PortBudget::for_port(&nic, 1);
    engine.attach_port_budget(Arc::clone(&budget))?;
    Ok(budget)
}

fn plain() -> KvBankPage {
    KvBankPage {
        page_bytes: 64 * 656,
        records_per_page: 64,
        record_bytes: 656,
        format_version: 1,
        bms: None,
    }
}

fn finish(
    engine: &mut RemoteArenaCopyEngine<'_, MockRemoteArenaBackend>,
    ticket: VaultTicket,
) -> Result<VaultStatus> {
    let mut tx = engine.vault_transport();
    for _ in 0..128 {
        tx.drive()?;
        let status = tx.poll_ticket(ticket);
        if status != VaultStatus::Pending {
            return Ok(status);
        }
    }
    bail!("no progress within the test descriptor and credit bounds")
}

fn seal<'a>(
    engine: &mut RemoteArenaCopyEngine<'a, MockRemoteArenaBackend>,
    vault: KvVault,
    banks: &[DeviceRange],
    ready: &ProducerReady<'a>,
    generation: u64,
) -> Result<VaultTicket, VaultError> {
    engine.vault_transport().seal_pages(
        vault,
        &[VaultPageStore {
            slot: 2,
            generation,
            bank_ranges: banks,
            producer_ready: ready,
        }],
    )
}

#[test]
fn grouped_bms_seal_fetch_and_ticket_retirement() -> Result<()> {
    let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = fixture.load()?;
    let device = Device {
        library: &library,
        id: 0,
    };
    let stream = DeviceStream::new(device)?;
    let mut ready = ProducerReady::new(device)?;
    let (mut engine, shared, failures) = make_mock_cluster(
        3,
        8 << 20,
        &[
            (BASE, 4096, 0, true),
            (BASE + 4096, 256 << 10, 0, true),
            (DST, 128 << 10, 0, false),
        ],
        Vec::new(),
        None,
    )?;
    let port = bind_port(&mut engine)?;
    let bms = BmsPageLayout::new(64, 416, 272);
    let native = KvBankPage {
        page_bytes: bms.stride() as u64,
        records_per_page: 64,
        record_bytes: 416,
        format_version: KV_BMS_PAGE_VERSION,
        bms: Some(bms),
    };
    let layouts = [
        KvVaultLayout::new(150, 1, plain(), 3)?,
        KvVaultLayout::new(3, 4, native, 3)?,
    ];
    assert!(engine.reserve_vaults(&layouts, LIMITS).is_err());
    engine.owner_landing_verified = true;
    let pre = engine.allocate_chunk(1)?;
    engine
        .rank_engine_mut(1)
        .attach_port_budget(PortBudget::new(port.limits()))?;
    assert!(engine.reserve_vaults(&layouts, LIMITS).is_err());
    engine
        .rank_engine_mut(1)
        .attach_port_budget(Arc::clone(&port))?;
    assert!(engine
        .reserve_vaults(&[KvVaultLayout::new(3, 1, plain(), 4)?], LIMITS)
        .is_err());
    let vaults = engine.reserve_vaults(&layouts, LIMITS)?;
    assert_eq!(engine.prefix_cluster_bytes()?, 6 << 20);
    engine.allocate_chunk((6 << 20) - 1)?;
    assert!(engine.allocate_chunk(1).is_err());

    let page_bytes = bms.stride();
    let source: Vec<u8> = (0..page_bytes * 4)
        .map(|i| (i * 31 + i / 416) as u8)
        .collect();
    shared.write(0, 0, &source[..4096]);
    shared.write(2, 0, &source[4096..]);
    let banks: Vec<_> = (0..4)
        .map(|bank| DeviceRange {
            addr: BASE + (bank * page_bytes) as u64,
            bytes: page_bytes,
        })
        .collect();
    assert!(matches!(
        seal(&mut engine, vaults[1], &banks, &ready, 7),
        Err(VaultError::Rejected(_))
    ));
    ready.record(&stream)?;
    let ticket = seal(&mut engine, vaults[1], &banks, &ready, 7)?;
    // No waiter before the producer event is observed. Once ready, a save
    // ages behind misses without claiming the read turn of either card.
    let waiting = |engine: &RemoteArenaCopyEngine<'_, MockRemoteArenaBackend>| {
        engine.vaults.as_ref().unwrap().tickets[ticket.index].groups[0]
            .waiting
            .is_some()
    };
    assert!(!waiting(&engine));
    // Another write in flight keeps the age exception unavailable even
    // if the test thread is descheduled between these drive calls.
    let save = port.try_write(Class::Prefix, 1).unwrap();
    let miss = port.waiting(Class::Miss, 1);
    engine.vault_transport().drive()?;
    assert!(waiting(&engine));
    engine.vault_transport().drive()?;
    assert!(waiting(&engine));
    assert_eq!(
        engine.vault_transport().poll_ticket(ticket),
        VaultStatus::Pending
    );
    drop((miss, save));
    assert!(port.try_read(Class::Pull, 0, 1, 1).is_some());
    engine.vault_transport().drive()?;
    assert!(!port.drain(0), "writes must hold credits until their CQEs");
    port.resume(0);
    assert!(ready.record(&stream).is_err());
    assert!(seal(&mut engine, vaults[1], &banks, &ready, 8).is_err());
    assert_eq!(finish(&mut engine, ticket)?, VaultStatus::Sealed);
    assert_eq!(
        engine.vault_transport().poll_ticket(ticket),
        VaultStatus::Closed
    );
    assert!(seal(&mut engine, vaults[1], &banks, &ready, 7).is_err());
    assert!(seal(&mut engine, vaults[1], &banks, &ready, 6).is_err());
    let rank = engine.rank_engine(2).backend().remote_arena();
    assert_eq!(&rank[2 << 20..(2 << 20) + source.len()], &source);

    let rows = [63, 3, 63, 17];
    let fetch = |generation, header_dst| VaultRecordFetch {
        slot: 2,
        generation,
        bank: 3,
        rows: &rows,
        dst: DeviceRange {
            addr: DST,
            bytes: rows.len() * 416,
        },
        header_dst,
    };
    let hdr = Some(DeviceRange {
        addr: DST + 4096,
        bytes: 3 * 272,
    });
    let mut tx = engine.vault_transport();
    assert!(tx.fetch_records(vaults[1], &[fetch(6, hdr)]).is_err());
    assert!(tx.fetch_records(vaults[1], &[fetch(7, None)]).is_err());
    assert!(tx
        .fetch_records(vaults[1], &[fetch(7, hdr), fetch(7, hdr)])
        .is_err());
    // Work for a different GPU pins the port. A ready record miss keeps
    // priority even when no WR can yet be posted.
    let other = port.try_read(Class::Pull, 0, 1, 1).unwrap();
    let read = tx.fetch_records(vaults[1], &[fetch(7, hdr)])?;
    tx.drive()?;
    assert_eq!(tx.engine.outstanding_read_bytes(), 0);
    assert_eq!(tx.poll_ticket(read), VaultStatus::Pending);
    assert!(port.try_write(Class::Prefix, 0).is_none());
    drop(other);
    // Leave exactly one WR available. The rest must retain their offsets
    // and waiter through the next drive.
    let idle = port.limits();
    port.set_limits(Limits {
        requests: 2,
        ..idle
    });
    let held = port.try_read(Class::Miss, 2, 0, 1).unwrap();
    tx.drive()?;
    assert!(matches!(tx.engine.outstanding_read_bytes(), 416 | 272));
    drop(held);
    port.set_limits(idle);
    assert!(!port.drain(0));
    port.resume(0);
    assert!(tx.fetch_records(vaults[1], &[fetch(7, hdr)]).is_err());
    assert_eq!(tx.poll_ticket(ticket), VaultStatus::Closed);
    assert_eq!(finish(&mut engine, read)?, VaultStatus::CompleteGpuVisible);
    let bank = &source[3 * page_bytes..];
    for (i, row) in rows.iter().enumerate() {
        let offset = *row as usize * 416;
        assert_eq!(shared.read(4, i * 416, 416), bank[offset..offset + 416]);
    }
    for (i, block) in [0, 1, 3].into_iter().enumerate() {
        let offset = bms.header_offset(block);
        assert_eq!(
            shared.read(4, 4096 + i * 272, 272),
            bank[offset..offset + 272]
        );
    }
    // The last plain slot is rank 2's 50th page and crosses a THP boundary.
    let bytes = plain().page_bytes as usize;
    let page = DeviceRange { addr: BASE, bytes };
    let ticket = engine.vault_transport().seal_pages(
        vaults[0],
        &[VaultPageStore {
            slot: 149,
            generation: 1,
            bank_ranges: &[page],
            producer_ready: &ready,
        }],
    )?;
    assert_eq!(finish(&mut engine, ticket)?, VaultStatus::Sealed);
    let start = (4 << 20) + 49 * bytes;
    assert_eq!(
        &engine.rank_engine(2).backend().remote_arena()[start..start + bytes],
        &source[..bytes]
    );
    engine.set_read_pacing(ReadPacingConfig {
        max_inflight_read_bytes: 4096,
        max_concurrent_read_ranks: 1,
        max_read_chunk_bytes: 2048,
    })?;
    let page = VaultPageFetch {
        slot: 149,
        generation: 1,
        bank: 0,
        dst: DeviceRange { addr: DST, bytes },
    };
    let ticket = engine.vault_transport().fetch_pages(vaults[0], &[page])?;
    // A lazy whole-page restore waits as Prefix, below Miss and above Pull.
    assert!(port.try_read(Class::Miss, 0, 0, 1).is_some());
    assert!(port.try_read(Class::Pull, 0, 0, 1).is_none());
    assert_eq!(
        finish(&mut engine, ticket)?,
        VaultStatus::CompleteGpuVisible
    );
    assert_eq!(shared.read(4, 0, bytes), source[..bytes]);
    engine.release_chunk(pre)?;
    assert!(failures.lock().unwrap().is_empty());
    Ok(())
}

#[test]
fn misses_advance_under_single_rank_pressure_ahead_of_queued_prefix_reads() -> Result<()> {
    for ranks in [4, 6] {
        let (mut engine, shared, _) = make_mock_cluster(
            ranks,
            4 << 20,
            &[(BASE, 2 << 20, 0, false), (DST, 1 << 20, 1, false)],
            Vec::new(),
            None,
        )?;
        engine.owner_landing_verified = true;
        let nic = format!("test-kv-vault-{ranks}");
        for rank in &mut engine.ranks {
            rank.engine.backend_mut().set_rdma_port(&nic, 1);
        }
        let port = PortBudget::for_port(&nic, 1);
        assert!(engine.port_budget.is_none());
        let vault = engine.reserve_vaults(
            &[KvVaultLayout::new(ranks as u64, 1, plain(), ranks)?],
            LIMITS,
        )?[0];
        let chunk = engine.allocate_chunk(2 << 20)?;
        assert!(Arc::ptr_eq(engine.port_budget.as_ref().unwrap(), &port));
        assert!(Arc::ptr_eq(vault_port(&engine.ranks)?, &port));
        assert_eq!(port.limits().requests, usize::MAX);
        engine.set_port_pressure(Arc::new(SharedPortPressure::new(
            SharedPortState::SharedActive,
        )));
        assert_eq!(port.limits().ranks, 1);
        let records: Vec<_> = (0..ranks)
            .map(|rank| VaultRecordFetch {
                rows: &[0],
                header_dst: None,
                slot: rank as u64,
                generation: 9,
                bank: 0,
                dst: DeviceRange {
                    addr: DST + rank as u64 * 65536,
                    bytes: 656,
                },
            })
            .collect();
        for (rank, p) in records.iter().enumerate() {
            // Previously sealed bytes in each rank's existing KV allocation.
            engine.vaults.as_mut().unwrap().pools[0].sealed[rank] = Some(9);
            let arena = engine
                .rank_engine_mut(rank)
                .backend_mut()
                .remote_arena_mut();
            arena[2 << 20..(2 << 20) + p.dst.bytes].fill((rank + 1) as u8);
        }
        engine.h2d(
            Stream::Restore,
            HostRange {
                chunk: chunk.id,
                offset: 0,
                bytes: chunk.bytes,
            },
            DeviceRange {
                addr: BASE,
                bytes: chunk.bytes,
            },
        )?;
        let prefix = engine.record(Stream::Restore)?;
        assert!(port.try_read(Class::Pull, 0, 0, 1).is_none());
        let ticket = engine.vault_transport().fetch_records(vault, &records)?;
        for _ in 0..ranks + 2 {
            engine.vault_transport().drive()?;
            assert!(engine.active_read_ranks() <= 1);
            assert!(
                engine.outstanding_read_bytes()
                    <= engine.effective_read_pacing().max_inflight_read_bytes
            );
        }
        assert_eq!(
            engine.vault_transport().poll_ticket(ticket),
            VaultStatus::CompleteGpuVisible
        );
        assert!(!engine.completed(prefix)?);
        engine.release_barrier(Stream::Restore)?;
        assert!(port.try_read(Class::Pull, 0, 0, 1).is_some());
        for (rank, p) in records.iter().enumerate() {
            assert!(shared
                .read(1, rank * 65536, p.dst.bytes)
                .iter()
                .all(|&b| b == (rank + 1) as u8));
        }
    }
    Ok(())
}

#[test]
fn failed_miss_reports_drain_state_and_rejects_stale_tickets() -> Result<()> {
    for unproven in [false, true] {
        let (mut engine, _, _) =
            make_mock_cluster(1, 2 << 20, &[(BASE, 65536, 0, false)], Vec::new(), None)?;
        engine.owner_landing_verified = true;
        let port = bind_port(&mut engine)?;
        let vault = engine.reserve_vaults(&[KvVaultLayout::new(1, 1, plain(), 1)?], LIMITS)?[0];
        engine.vaults.as_mut().unwrap().pools[0].sealed[0] = Some(1);
        let backend = engine.rank_engine_mut(0).backend_mut();
        backend.push_fault(MockFault::PartialPost {
            qp_idx: 0,
            posted: 1,
        });
        if unproven {
            backend.push_fault(MockFault::FailDrainQp { qp_idx: 0 });
        }
        let mut tx = engine.vault_transport();
        let ticket = tx.fetch_records(
            vault,
            &[VaultRecordFetch {
                slot: 0,
                generation: 1,
                bank: 0,
                rows: &[3, 7],
                dst: DeviceRange {
                    addr: BASE,
                    bytes: 2 * 656,
                },
                header_dst: None,
            }],
        )?;
        assert!(
            matches!(tx.drive(), Err(VaultError::Transport {quiescent,..}) if quiescent != unproven)
        );
        assert!(
            matches!(tx.poll_ticket(ticket),VaultStatus::Failed {quiescent,..} if quiescent != unproven)
        );
        assert_eq!(tx.poll_ticket(ticket), VaultStatus::Closed);
        assert_eq!(port.closed(), unproven);
        assert_eq!(port.drain(0), !unproven);
        port.resume(0);
        assert_eq!(port.try_read(Class::Pull, 0, 0, 1).is_some(), !unproven);
    }
    Ok(())
}

#[test]
fn one_aged_save_credit_covers_a_bounded_chain_and_preserves_the_suffix() -> Result<()> {
    use cuteafd_transport::remote_arena::port_budget::TURN_AFTER;

    // Three 1.5 MiB banks cross the 4 MiB allowance in the last WR.
    // Make the rank engine post just one WR per CQ pass.
    const PAGE: usize = 3 << 19;
    let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = fixture.load()?;
    let device = Device {
        library: &library,
        id: 0,
    };
    let stream = DeviceStream::new(device)?;
    let mut ready = ProducerReady::new(device)?;
    let (mut engine, shared, _) = make_mock_cluster(
        1,
        6 << 20,
        &[(BASE, 3 * PAGE, 0, false)],
        Vec::new(),
        Some(PAGE),
    )?;
    let port = bind_port(&mut engine)?;
    engine.owner_landing_verified = true;
    let page = KvBankPage {
        page_bytes: PAGE as u64,
        records_per_page: 2048,
        record_bytes: 768,
        format_version: 1,
        bms: None,
    };
    let vault = engine.reserve_vaults(&[KvVaultLayout::new(1, 3, page, 1)?], LIMITS)?[0];
    let banks: [DeviceRange; 3] = std::array::from_fn(|bank| DeviceRange {
        addr: BASE + (bank * PAGE) as u64,
        bytes: PAGE,
    });
    let source: Vec<_> = (0..3 * PAGE).map(|i| (i ^ (i >> 19)) as u8).collect();
    shared.write(0, 0, &source);
    ready.record(&stream)?;
    let first = port.try_write(Class::Prefix, 1).unwrap();
    let miss = port.waiting(Class::Miss, 1);
    let ticket = engine.vault_transport().seal_pages(
        vault,
        &[VaultPageStore {
            slot: 0,
            generation: 1,
            bank_ranges: &banks,
            producer_ready: &ready,
        }],
    )?;
    engine.vault_transport().drive()?;
    assert_eq!(engine.rank_engine(0).in_flight_wrs(), 0);
    // Exercise the public arbiter's actual aging threshold under sustained
    // miss demand. A per-WR grant would admit just the first bank.
    std::thread::sleep(TURN_AFTER);
    drop(first);
    engine.vault_transport().drive()?;
    assert_eq!(engine.rank_engine(0).in_flight_write_bytes(), PAGE);
    assert_eq!(engine.rank_engine(0).pending_ops_len(), 2);
    assert!(!port.drain(0));
    engine.vault_transport().drive()?;
    assert_eq!(engine.rank_engine(0).in_flight_write_bytes(), PAGE);
    assert!(!port.drain(0));
    engine.vault_transport().drive()?;
    assert_eq!(engine.rank_engine(0).in_flight_write_bytes(), 1 << 20);
    assert!(!port.drain(0));
    engine.vault_transport().drive()?;
    assert!(port.drain(0));
    assert_eq!(
        engine.vault_transport().poll_ticket(ticket),
        VaultStatus::Pending
    );
    drop(miss);
    port.resume(0);
    engine.vault_transport().drive()?;
    assert_eq!(engine.rank_engine(0).in_flight_write_bytes(), 1 << 19);
    assert_eq!(finish(&mut engine, ticket)?, VaultStatus::Sealed);
    assert_eq!(
        &engine.rank_engine(0).backend().remote_arena()[..source.len()],
        &source
    );
    Ok(())
}

#[test]
fn admission_checks_physical_ports_and_existing_prefix_budget_before_reserving() -> Result<()> {
    let (mut engine, _, _) =
        make_mock_cluster(2, 4 << 20, &[(BASE, 65536, 0, false)], Vec::new(), None)?;
    engine.owner_landing_verified = true;
    let layouts = [KvVaultLayout::new(2, 1, plain(), 2)?];
    let original = engine.prefix_cluster_bytes()?;
    let nic = "test-vault-port-admission";
    engine
        .rank_engine_mut(0)
        .backend_mut()
        .set_rdma_port(nic, 1);
    assert!(engine.reserve_vaults(&layouts, LIMITS).is_err());
    engine
        .rank_engine_mut(1)
        .backend_mut()
        .set_rdma_port("different-nic", 1);
    assert!(engine.reserve_vaults(&layouts, LIMITS).is_err());
    engine
        .rank_engine_mut(1)
        .backend_mut()
        .set_rdma_port(nic, 2);
    assert!(engine.reserve_vaults(&layouts, LIMITS).is_err());
    assert!(engine.port_budget.is_none());
    assert!(engine
        .ranks
        .iter()
        .all(|r| r.engine.port_budget().is_none()));

    // A port mismatch now fails inside the prefix attach, even without a
    // vault. Its preflight must leave the earlier, matching rank untouched.
    let port = PortBudget::for_port(nic, 1);
    assert!(engine.attach_port_budget(Arc::clone(&port)).is_err());
    engine
        .rank_engine_mut(1)
        .backend_mut()
        .set_rdma_port(nic, 1);
    assert!(engine
        .attach_port_budget(PortBudget::for_port(nic, 2))
        .is_err());
    assert!(engine.port_budget.is_none());
    assert!(engine
        .ranks
        .iter()
        .all(|r| r.engine.port_budget().is_none()));
    assert_eq!(engine.prefix_cluster_bytes()?, original);
    assert!(engine.vaults.is_none());
    engine.attach_port_budget(port)?;
    engine.reserve_vaults(&layouts, LIMITS)?;
    Ok(())
}

#[test]
fn vault_rejects_unknown_detached_or_closed_existing_prefix_port() -> Result<()> {
    let (mut engine, _, _) =
        make_mock_cluster(2, 4 << 20, &[(BASE, 65536, 0, false)], Vec::new(), None)?;
    engine.owner_landing_verified = true;
    let layouts = [KvVaultLayout::new(2, 1, plain(), 2)?];
    let original = engine.prefix_cluster_bytes()?;
    let nic = "test-vault-port-guards";
    let port = PortBudget::for_port(nic, 1);

    // These two attachments are legal for an ordinary prefix transport.
    engine
        .rank_engine_mut(0)
        .backend_mut()
        .set_rdma_port(nic, 1);
    engine.attach_port_budget(Arc::clone(&port))?;
    assert!(engine.reserve_vaults(&layouts, LIMITS).is_err());
    // The previously unknown endpoint now identifies a different port.
    engine
        .rank_engine_mut(1)
        .backend_mut()
        .set_rdma_port(nic, 2);
    assert!(engine.reserve_vaults(&layouts, LIMITS).is_err());
    engine
        .rank_engine_mut(1)
        .backend_mut()
        .set_rdma_port(nic, 1);
    engine.attach_port_budget(PortBudget::new(Limits::IDLE))?;
    assert!(engine.reserve_vaults(&layouts, LIMITS).is_err());

    // Another engine failed to prove a drain on this port.
    engine.attach_port_budget(Arc::clone(&port))?;
    let read = port.try_read(Class::Pull, 0, 0, 1).unwrap();
    port.unproven();
    assert!(port.closed());
    assert!(engine.reserve_vaults(&layouts, LIMITS).is_err());
    assert_eq!(engine.prefix_cluster_bytes()?, original);
    assert!(engine.vaults.is_none());
    drop(read);
    engine.reserve_vaults(&layouts, LIMITS)?;
    Ok(())
}

#[test]
fn vault_miss_and_two_card_prefix_save_share_the_nonblocking_pump() -> Result<()> {
    let (mut engine, shared, _) = make_mock_cluster(
        1,
        4 << 20,
        &[(BASE, 65536, 2, false), (DST, 65536, 9, false)],
        Vec::new(),
        None,
    )?;
    engine.owner_landing_verified = true;
    let port = bind_port(&mut engine)?;
    let vault = engine.reserve_vaults(&[KvVaultLayout::new(1, 1, plain(), 1)?], LIMITS)?[0];
    let chunk = engine.allocate_chunk(8192)?;
    engine.vaults.as_mut().unwrap().pools[0].sealed[0] = Some(1);
    engine.rank_engine_mut(0).backend_mut().remote_arena_mut()[2 << 20..(2 << 20) + 656].fill(0x3c);
    shared.write(0, 0, &[0x52; 4096]);
    shared.write(1, 0, &[0x59; 4096]);
    // Keep the aged-write exception unavailable until the miss is issued.
    let prior = port.try_write(Class::Prefix, 3).unwrap();
    let ticket = engine.vault_transport().fetch_records(
        vault,
        &[VaultRecordFetch {
            slot: 0,
            generation: 1,
            bank: 0,
            rows: &[0],
            dst: DeviceRange {
                addr: DST + 8192,
                bytes: 656,
            },
            header_dst: None,
        }],
    )?;
    engine.d2h_many(
        Stream::Store,
        &[
            (
                DeviceRange {
                    addr: BASE,
                    bytes: 4096,
                },
                HostRange {
                    chunk: chunk.id,
                    offset: 0,
                    bytes: 4096,
                },
            ),
            (
                DeviceRange {
                    addr: DST,
                    bytes: 4096,
                },
                HostRange {
                    chunk: chunk.id,
                    offset: 4096,
                    bytes: 4096,
                },
            ),
        ],
    )?;
    let save = engine.record(Stream::Store)?;
    assert_eq!(engine.queued_writes.len(), 2);
    assert_eq!(engine.rank_engine(0).in_flight_wrs(), 0);
    // Polling the prefix event must run the queued vault read, even while
    // both saves are denied. Drain its destination before the next CQ pass.
    assert!(!engine.completed(save)?);
    assert_eq!(engine.rank_engine(0).in_flight_read_bytes(), 656);
    assert!(!port.drain(9));
    assert!(port.drain(2));
    port.resume(2);
    drop(prior);

    // The vault drive retires the read and posts only card 2's save.
    engine.vault_transport().drive()?;
    assert_eq!(
        engine.vault_transport().poll_ticket(ticket),
        VaultStatus::CompleteGpuVisible
    );
    assert_eq!(shared.read(1, 8192, 656), [0x3c; 656]);
    assert!(port.drain(9));
    assert!(!port.drain(2));
    assert!(!engine.completed(save)?);
    assert!(port.drain(2));
    assert_eq!(engine.queued_writes.len(), 1);

    port.resume(9);
    assert!(!engine.completed(save)?);
    assert!(!port.drain(9));
    assert!(port.drain(2));
    assert!(engine.completed(save)?);
    assert!(port.drain(9));
    port.resume(2);
    port.resume(9);
    let memory = engine.rank_engine(0).backend().remote_arena();
    assert_eq!(&memory[..4096], &[0x52; 4096]);
    assert_eq!(&memory[4096..8192], &[0x59; 4096]);
    Ok(())
}
