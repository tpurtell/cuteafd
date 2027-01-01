//! Expert pull (#1518): attaches the transport on the coordinator, after normal loading.
//!
//! Off unless `EXPERT_PULL=on`. Per card it checks that the network card's writes are ordered
//! for the card's kernels, allocates and registers the area; per Spark it attaches the
//! expert-export arena, starts the ring's epoch and reads the catalog of what the Spark holds.
use super::pull::{Link, Op, Stamps, CARDS, MAX_RANKS};
use super::pull_check::{self as check, Table};
use super::pull_link::{CardRegion, EngineLink, Lane, RANK_WORDS};
use super::pull_ring::{self as ring, Catalog};
use super::pull_transport::{AreaMemory, PullTransport};
use crate::shared::memory::device::{Allocation, Device};
use crate::shared::remote_arena_session::{collect_peer_control_peers, resolve_coordinator_rdma_selection};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::expert_cache::{online_pull_area_raw_bytes, OWNER_PULL_AREA, OWNER_WRITEBACK_AREA, OWNER_WRITEBACK_WORDS};
use cuteafd_core::memory_layout::Category;
use cuteafd_core::remote_arena::{RemoteArenaOwner, REMOTE_ARENA_DMABUF_ALIGN};
use cuteafd_ffi::memory_ledger::{self, MeasuredOwner, Space};
use cuteafd_ffi::{remote_arena::RemoteArenaOpcode, CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_placement::placement::{expert_cache::Writeback, planner as p};
use cuteafd_transport::remote_arena::control::ExpertWritebackAttachment;
use cuteafd_transport::remote_arena::port_budget::PortBudget;
use cuteafd_transport::remote_arena::{ArenaRegistrar, EngineConfig, NativeArenaContext, NativeArenaRegistrar, NativeRemoteArenaBackend,
    NativeRemoteArenaInitiatorDriver, RegisteredHostBuffer, RemoteArenaClusterClient, RemoteArenaControlError, SparkControlPeer, TransferOp};
use std::mem::ManuallyDrop;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

pub const ENV: &str = "EXPERT_PULL";
/// How long the Sparks get to open their rings and the first transfers to complete.
const ATTACH: Duration = Duration::from_secs(10);
/// The same when the Sparks first build their checksum tables (the hardware test).
const ATTACH_WITH_TABLES: Duration = Duration::from_secs(90);

static STAMPS: OnceLock<Stamps> = OnceLock::new();
/// The wave workers' stamps; `None` while the expert pull is off.
pub fn stamps() -> Option<&'static Stamps> { STAMPS.get() }

/// Charge the raw CUDA backing once. The Experts tag classifies the allocation,
/// while the guard supplies its planner group to the RTX reconciliation rows.
/// Keep registration and status-word storage outside that guard.
#[track_caller]
fn allocate_card_area<'a>(
    device: Device<'a>,
    logical_bytes: usize,
    owner: &'static str,
) -> Result<Allocation<'a>> {
    ensure!(
        matches!(owner, OWNER_PULL_AREA | OWNER_WRITEBACK_AREA),
        "invalid expert DMA area owner {owner}"
    );
    let _owner = cuteafd_ffi::memory_ledger::owner(owner);
    Allocation::dmabuf_exportable(
        device,
        logical_bytes,
        crate::shared::memory::Tag::experts(owner),
    )
}

/// Match the planner's one page of alignment slack per serialized slot. Bind
/// by coordinator ordinal, independent of physical CUDA device numbering.
fn outbound_sizes(rows: &[p::Allocation], cards: usize) -> Result<Vec<usize>> {
    let page = REMOTE_ARENA_DMABUF_ALIGN as u64;
    let mut sizes = vec![0; cards];
    let mut words = false;
    for row in rows.iter().filter(|r| matches!(r.group.as_str(), OWNER_WRITEBACK_AREA | OWNER_WRITEBACK_WORDS)) {
        ensure!(row.view.is_none() && row.slot.is_none() && row.lifetime == p::Lifetime::RESIDENT,
            "expert writeback requires independent resident roots");
        if row.group == OWNER_WRITEBACK_WORDS {
            let expected = Writeback::readback_allocation(&row.id);
            ensure!(!words && row == &expected, "invalid expert writeback readback page");
            words = true;
            continue;
        }
        let card = (0..cards).find(|&card| row.location == p::Location::coordinator(card as u8))
            .context("expert writeback area on unexpected device")?;
        ensure!(sizes[card] == 0 && row.category == Category::Experts && row.bytes > page
            && row.bytes % page == 0, "invalid expert writeback root for card {card}");
        sizes[card] = usize::try_from(row.bytes - page)?;
    }
    ensure!(words && !sizes.contains(&0), "missing expert writeback area or readback page");
    Ok(sizes)
}

/// EP1 uses one uniform landing per rank. Resolve the actual roots before
/// consuming any single-use worker arms. Image and ready views share the group.
fn landing_bytes(rows: &[p::Allocation], ranks: usize) -> Result<usize> {
    let thp = cuteafd_core::remote_arena::REMOTE_ARENA_THP_BYTES as u64;
    let mut seen = vec![false; ranks];
    let mut bytes = None;
    for row in rows.iter().filter(|r| r.group == Writeback::LANDING_GROUP && r.view.is_none()) {
        let rank = (0..ranks).find(|&rank| row.location == p::serving::spark_location(rank))
            .context("expert writeback landing on unexpected rank")?;
        ensure!(!seen[rank] && row.category == Category::Transport && row.slot.is_none()
            && row.lifetime == p::Lifetime::RESIDENT && row.alignment == thp
            && row.bytes > 0 && row.bytes % thp == 0 && row.bytes <= isize::MAX as u64,
            "invalid expert writeback landing on rank {rank}");
        seen[rank] = true;
        ensure!(*bytes.get_or_insert(row.bytes) == row.bytes, "unequal expert writeback landings");
    }
    ensure!(!seen.contains(&false), "missing expert writeback landing");
    Ok(usize::try_from(bytes.context("empty expert writeback world")?)?)
}

/// The registered claim is separate from the physical bytes of the CUDA
/// allocation. Sample only registration, before any QP or worker attachment.
fn charge_registration(gpu: i32, before: (usize, usize), after: (usize, usize)) -> Result<usize> {
    ensure!(before.1 == after.1, "device capacity changed during writeback registration");
    let bytes = before.0.checked_sub(after.0).context("free memory grew during writeback registration")?;
    memory_ledger::record_unclaimed(Space::Device, gpu, MeasuredOwner::ExpertWritebackRegistration, bytes);
    Ok(bytes)
}

/// A card's area and strict local MR. The registration owns the backing even
/// when restoring the previous CUDA device fails after successful registration.
struct CardArea<'a> {
    registrar: Arc<NativeArenaRegistrar>,
    region: u32,
    allocation: ManuallyDrop<Allocation<'a>>,
    registration: usize,
}
impl<'a> CardArea<'a> {
    fn register(
        device: Device<'a>, bytes: usize, owner: &'static str,
        registrar: &Arc<NativeArenaRegistrar>,
    ) -> Result<Self> {
        let ctx = registrar.context().context("expert DMA registrar must own its native context")?;
        let allocation = allocate_card_area(device, bytes, owner)?;
        let buffer = allocation.buffer;
        let outbound = owner == OWNER_WRITEBACK_AREA;
        if outbound {
            let raw = online_pull_area_raw_bytes(bytes as u64, REMOTE_ARENA_DMABUF_ALIGN as u64)?;
            ensure!(allocation.raw_buffer().bytes as u64 == raw && buffer.bytes == bytes
                && buffer.device_id == device.id, "writeback backing disagrees with admission");
        }
        device.run(|| {
            let before = if outbound {
                Some((memory_ledger::current_bytes(Space::Device, device.id),
                    device.library.cuda_physical_memory_info()?))
            } else { None };
            // SAFETY: The registrar holds this context, and the area retains
            // the dma-buf exportable buffer until successful deregistration.
            let (region, _) = unsafe {
                device.library.remote_arena_register_device(ctx.raw(), buffer.ptr, buffer.bytes, false)
            }?;
            let mut area = Self {
                registrar: Arc::clone(registrar), region, allocation: ManuallyDrop::new(allocation), registration: 0,
            };
            if let Some((allocated, before)) = before {
                let after = device.library.cuda_physical_memory_info()?;
                ensure!(allocated == memory_ledger::current_bytes(Space::Device, device.id),
                    "concurrent device allocation during writeback registration");
                area.registration = charge_registration(device.id, before, after)?;
            }
            Ok(area)
        })
    }
}
impl AreaMemory for CardArea<'_> {
    fn buffer(&self) -> CuteafdDeviceBuffer { self.allocation.buffer }
}
impl Drop for CardArea<'_> {
    fn drop(&mut self) {
        match self.registrar.deregister(self.region) {
            Ok(()) => {
                if self.registration != 0 {
                    memory_ledger::release_unclaimed_bytes(Space::Device, self.allocation.device.id,
                        MeasuredOwner::ExpertWritebackRegistration, self.registration);
                }
                // SAFETY: dropped once after deregistration.
                unsafe { ManuallyDrop::drop(&mut self.allocation) };
            }
            Err(error) => {
                std::mem::forget(Arc::clone(&self.registrar));
                tracing::error!(%error, "expert DMA area stays registered and allocated");
            }
        }
    }
}

type NativeLink = EngineLink<NativeRemoteArenaBackend, RegisteredHostBuffer>;
type Client = RemoteArenaClusterClient<NativeRemoteArenaInitiatorDriver>;

/// Whether the option is on; anything but `off` and `on` is refused.
pub fn enabled() -> Result<bool> {
    match std::env::var(ENV).as_deref() {
        Err(_) | Ok("off") => Ok(false),
        Ok("on") => Ok(true),
        Ok(other) => bail!("{ENV}={other}: expected off or on"),
    }
}

/// Starts the transport for `gpus` with `area_bytes` per card; `None` while the option is off.
pub fn start<'a>(library: &'a Arc<NativeLibrary>, peers: &[std::net::SocketAddr], gpus: &[i32], area_bytes: usize) -> Result<Option<PullTransport<'a>>> {
    if !enabled()? { return Ok(None); }
    Ok(Some(attach(library, peers, gpus, area_bytes, false)?.0))
}

/// As `start`, whatever the option says; with `tables` it also reads every Spark's
/// checksum table (the hardware test's).
pub fn attach<'a>(library: &'a Arc<NativeLibrary>, peers: &[std::net::SocketAddr], gpus: &[i32], area_bytes: usize, tables: bool)
    -> Result<(PullTransport<'a>, Vec<Table>)> {
    let card_specs: Vec<(i32, usize)> = gpus.iter().map(|&gpu| (gpu, area_bytes)).collect();
    let attached = attach_per_card(library, peers, &card_specs, tables, None)?;
    Ok((attached.transport, attached.tables))
}

/// Keep reverse QPs private. Committed network ownership grants neither
/// worker readiness nor a write credit. Release remote owners on every exit.
struct Reverse<A, T> {
    attachment: Option<A>,
    outbound: Vec<T>,
    release: fn(A, &str) -> Result<(), RemoteArenaControlError>,
}

impl<A, T> Drop for Reverse<A, T> {
    fn drop(&mut self) {
        // Fail closed even if release unwinds. A backend error means local
        // quiescence is unproven. RPC errors occur after local QP destruction.
        let sources = ManuallyDrop::new(std::mem::take(&mut self.outbound));
        let Some(attachment) = self.attachment.take() else { return };
        if let Err(error) = (self.release)(attachment, "expert pull teardown") {
            if matches!(error, RemoteArenaControlError::Backend(_)) {
                tracing::error!(%error, "retaining expert writeback sources after unproven drain");
                return;
            }
            tracing::error!(%error, "expert writeback remote release failed");
        }
        drop(ManuallyDrop::into_inner(sources));
    }
}

pub struct Attachment<'a> {
    pub transport: PullTransport<'a>,
    pub tables: Vec<Table>,
    _reverse: Option<Reverse<ExpertWritebackAttachment<NativeRemoteArenaBackend>, CardArea<'a>>>,
}

/// As [`attach`], with an explicit `(device_id, area_bytes)` pair per RTX card so uneven TP2
/// splits (`#1657`) allocate each card's exact admitted `pull_area_logical_bytes` (`other_bytes == 0`).
/// A capped plan additionally requires one outbound root per card and one
/// readback page. The reverse transport owns the page when attached.
pub fn attach_per_card<'a>(
    library: &'a Arc<NativeLibrary>,
    peers: &[std::net::SocketAddr],
    card_specs: &[(i32, usize)],
    tables: bool,
    capped: Option<&p::ResolvedPlan>,
) -> Result<Attachment<'a>> {
    ensure!(!card_specs.is_empty() && card_specs.len() <= CARDS && !peers.is_empty() && peers.len() <= MAX_RANKS,
        "expert pull: {} cards and {} Sparks", card_specs.len(), peers.len());
    let mut seen_gpus = std::collections::BTreeSet::new();
    for &(gpu, area_bytes) in card_specs {
        ensure!(seen_gpus.insert(gpu), "expert pull: duplicate GPU id {gpu}");
        ensure!(area_bytes > 0, "expert pull: GPU {gpu} requires positive area_bytes");
    }
    let outbound_plan = capped.map(|plan| -> Result<_> {
        let rows = &plan.facts.allocations;
        Ok((outbound_sizes(rows, card_specs.len())?, landing_bytes(rows, peers.len())?, rows))
    }).transpose()?;
    let rdma = resolve_coordinator_rdma_selection(peers)?;
    for &(gpu, _) in card_specs {
        let probe = Device { library, id: gpu }.run(|| cuteafd_transport::gpu_landing_probe(library, &rdma, 1 << 20, 1))?;
        ensure!(probe.usable(), "expert pull: on card {gpu} the network card's writes are not ordered for the card's kernels \
            (ordering attribute {}, {})", probe.writes_ordering, probe.status);
        tracing::info!(gpu, writes_ordering = probe.writes_ordering, "expert pull: card checked");
    }
    let budget = PortBudget::for_port(&rdma.device, rdma.port);
    let monitor = budget.monitor();
    let ctx = NativeArenaContext::open(Arc::clone(library), rdma)?;
    let registrar = Arc::new(NativeArenaRegistrar::from_context(Arc::clone(&ctx)));
    let client = RemoteArenaClusterClient::new(Arc::new(NativeRemoteArenaInitiatorDriver::new(Arc::clone(&ctx))));
    let (mut areas, mut cards) = (Vec::<Box<dyn AreaMemory + 'a>>::new(), Vec::new());
    let mut outbound = Vec::new();
    for (card, &(gpu, area_bytes)) in card_specs.iter().enumerate() {
        let device = Device { library, id: gpu };
        let area = CardArea::register(device, area_bytes, OWNER_PULL_AREA, &registrar)?;
        cards.push(CardRegion { region: area.region, device: gpu });
        areas.push(Box::new(area));
        if let Some((sizes, _, _)) = &outbound_plan {
            outbound.push(CardArea::register(device, sizes[card], OWNER_WRITEBACK_AREA, &registrar)?);
        }
    }
    let control = collect_peer_control_peers(peers)?;
    let reverse_plan = outbound_plan.map(|(_, bytes, rows)|
        (bytes, rows, control.clone(), Arc::clone(&budget)));
    let attached = client.attach_expert_export(&control, ring::ARENA, EngineConfig::default())?;
    let lanes = attached.into_iter().map(|rank| {
        let (mut engine, spark) = (rank.engine, rank.rank);
        // A lost pull connection ends the pull, never the server.
        engine.set_failure_sink(Arc::new(move |reason: &str| {
            if reason.contains(super::pull::STOP) { tracing::info!(rank = spark, "expert pull: connection closed") }
            else { tracing::error!(rank = spark, reason, "expert pull: connection failed") }
        }));
        Lane::new(engine, rank.rkey)
    }).collect();
    let words = RegisteredHostBuffer::allocate_and_register((peers.len() * RANK_WORDS * 8).next_multiple_of(4096), Arc::clone(&registrar));
    let link = words.context("expert pull: registering the status words").and_then(|words| EngineLink::new(lanes, words, cards, budget));
    let mut link = match link {
        Ok(link) => link,
        // The engines are gone with the closure above.
        Err(error) => {
            release(&client, &control);
            return Err(error);
        }
    };
    let (catalogs, tables) = match open(&mut link, &registrar, tables) {
        Ok(opened) => opened,
        Err(error) => {
            finish(link, false, &client, &control);
            return Err(error.context("expert pull: the Sparks' rings did not open"));
        }
    };
    let stamps = STAMPS.get_or_init(Stamps::default);
    let area_bytes_per_card: Vec<usize> = card_specs.iter().map(|&(_, b)| b).collect();
    let registered_compact_layers_per_spark: Vec<_> = (0..link.ranks())
        .map(|rank| link.head(rank, ring::COMPACT_LAYERS)).collect();
    tracing::info!(?registered_compact_layers_per_spark, cards = card_specs.len(), sparks = peers.len(), ?area_bytes_per_card, shared_port_monitor = monitor.is_some(),
        experts = catalogs.iter().map(|catalog| catalog.layers().map(|layer| layer.1.len()).sum::<usize>()).sum::<usize>(),
        "expert pull attached");
    let transport = PullTransport::start(link, areas, &catalogs, stamps, move |link, stopped| {
        // Keep the monitor for the entire pull, even when no prefix engine is attached.
        // It can stop on teardown even if an unproven drain keeps the link.
        drop(monitor);
        finish(link, stopped, &client, &control);
    })?;
    // Consume the single-use arms only once the forward rings and pull
    // thread are live. Any reverse failure now drops the running transport.
    let reverse = if let Some((bytes, rows, control, budget)) = reverse_plan {
        let driver = Arc::new(NativeRemoteArenaInitiatorDriver::new(Arc::clone(&ctx)));
        let reverse_client = RemoteArenaClusterClient::new(driver)
            .with_qp_geometry(1, cuteafd_core::remote_arena::REMOTE_ARENA_DEFAULT_WINDOW);
        let attached = reverse_client.attach_expert_writeback(
            &control, bytes, EngineConfig::default(), &budget,
        )?;
        let reverse = Reverse {
            attachment: Some(attached),
            outbound,
            release: ExpertWritebackAttachment::release,
        };
        let attached = reverse.attachment.as_ref().expect("just attached");
        let mut census = crate::shared::memory::receipts::Census::default();
        for row in rows {
            if row.group == OWNER_WRITEBACK_WORDS {
                census.receipts.push(attached.readback_receipt(&row.id));
            } else if row.group == OWNER_WRITEBACK_AREA {
                let p::Device::Coordinator(card) = row.location.device else {
                    bail!("non-card expert writeback area");
                };
                let raw = reverse.outbound[card as usize].allocation.raw_buffer();
                census.receipts.push(p::Receipt { allocation: row.clone(), address: raw.ptr as u64 });
            }
        }
        let devices: Vec<_> = card_specs.iter().map(|&(gpu, _)| gpu).collect();
        crate::shared::inventory::writeback_probe(&devices, &census)?;
        Some(reverse)
    } else { None };
    Ok(Attachment { transport, tables, _reverse: reverse })
}

/// Runs one transfer to its completion.
fn transfer(link: &mut NativeLink, rank: usize, op: Op, deadline: Instant) -> Result<()> {
    while !link.start(rank, op, 0)? {
        ensure!(Instant::now() < deadline, "Spark rank {rank}: no credit on the RDMA port");
        std::thread::yield_now();
    }
    while !link.done(rank)? {
        ensure!(Instant::now() < deadline, "Spark rank {rank}: a transfer did not complete");
        std::hint::spin_loop();
    }
    Ok(())
}

/// Reads the catalog or diagnostic table at attach. Other engines may already use this port.
fn read(link: &mut NativeLink, rank: usize, registrar: &Arc<NativeArenaRegistrar>, offset: usize, bytes: usize, deadline: Instant) -> Result<Vec<u8>> {
    let buffer = RegisteredHostBuffer::allocate_and_register(bytes.next_multiple_of(4096), Arc::clone(registrar))?;
    let mut at = 0;
    while at < bytes {
        ensure!(Instant::now() < deadline, "Spark rank {rank}: no credit on the RDMA port");
        let Some(credit) = link.read_chunk(rank, 0, (bytes - at).min(ring::PIECE)) else {
            std::thread::sleep(Duration::from_micros(100));
            continue;
        };
        let lane = &mut link.lanes[rank];
        let op = TransferOp { local_region: buffer.region(), local_offset: at as u64,
            remote_offset: (offset + at) as u64, rkey: lane.rkey, bytes: credit.bytes().try_into()? };
        let done = lane.engine.submit(RemoteArenaOpcode::Read, vec![op], Some(Box::new(credit)))
            .and_then(|id| lane.engine.wait(id, deadline.saturating_duration_since(Instant::now())));
        if !matches!(done, Ok(true)) {
            // The read is not proven finished: the Spark's bytes may still arrive, so the buffer
            // and its registration stay for the process.
            std::mem::forget(buffer);
            ensure!(done?, "Spark rank {rank}: a read of its arena did not complete");
            unreachable!("an unfinished read");
        }
        at += op.bytes as usize;
    }
    let read = buffer.as_slice()[..bytes].to_vec();
    buffer.deregister()?;
    Ok(read)
}

/// Starts a new epoch on every ring, waits until each Spark has taken it, and reads the
/// catalogs and, with `tables`, the checksum tables.
fn open(link: &mut NativeLink, registrar: &Arc<NativeArenaRegistrar>, tables: bool) -> Result<(Vec<Catalog>, Vec<Table>)> {
    let deadline = Instant::now() + if tables { ATTACH_WITH_TABLES } else { ATTACH };
    let epoch = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos() as u64 | 1;
    // With `tables` the write runs on over `ACKNOWLEDGED` (0 at a start) to `CHECK`.
    let start = Op::Write { index: ring::EPOCH, words: [epoch, 0, 1], count: if tables { 3 } else { 1 } };
    for rank in 0..link.ranks() { transfer(link, rank, start, deadline)?; }
    let (mut catalogs, mut sums) = (Vec::with_capacity(link.ranks()), Vec::new());
    for rank in 0..link.ranks() {
        loop {
            transfer(link, rank, Op::Head, deadline)?;
            if link.head(rank, ring::TAKEN_EPOCH) == epoch && (!tables || link.head(rank, check::TABLE_WORDS) != 0) { break; }
            ensure!(Instant::now() < deadline, "Spark rank {rank} did not open its ring (its log says why)");
            std::thread::sleep(Duration::from_millis(5));
        }
        let words = link.head(rank, ring::CATALOG_WORDS) as usize;
        ensure!(words > 0 && words * 4 <= ring::PIECE && ring::CATALOG + words * 4 <= ring::ARENA, "Spark rank {rank}: a catalog of {words} words");
        let catalog: Vec<u32> = read(link, rank, registrar, ring::CATALOG, words * 4, deadline)?.chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().expect("four bytes"))).collect();
        catalogs.push(Catalog::parse(&catalog).with_context(|| format!("Spark rank {rank}"))?);
        if tables {
            let words = link.head(rank, check::TABLE_WORDS) as usize;
            ensure!(words <= check::CAPACITY, "Spark rank {rank}: a checksum table of {words} words");
            let table: Vec<u64> = read(link, rank, registrar, check::TABLE, words * 8, deadline)?.chunks_exact(8)
                .map(|word| u64::from_le_bytes(word.try_into().expect("eight bytes"))).collect();
            let table = Table::parse(&table).with_context(|| format!("Spark rank {rank}"))?;
            ensure!(table.rank() as usize == rank, "the Spark at position {rank} of the peer list was launched as rank {}", table.rank());
            sums.push(table);
        }
    }
    Ok((catalogs, sums))
}

fn release(client: &Client, control: &[SparkControlPeer]) {
    if let Err(error) = client.release_owner(control, RemoteArenaOwner::ExpertExport, "expert pull stops") {
        tracing::warn!(%error, "expert pull: releasing the Sparks' rings failed");
    }
}

/// Gives the connections up. `stopped` says the thread's stop already proved them quiet;
/// otherwise they are taken down here. Without proof everything stays until the process
/// ends and no Spark is told to release.
fn finish(mut link: NativeLink, stopped: bool, client: &Client, control: &[SparkControlPeer]) {
    if stopped || link.fail(super::pull::STOP) {
        // Engines and status words first, then the Sparks' side.
        drop(link);
        release(client, control);
    } else {
        tracing::error!("expert pull: connections and rings stay until the process ends, a read may still be open");
        std::mem::forget(link);
    }
}

#[test]
fn expert_dma_areas_reconcile_independent_raw_backings() -> Result<()> {
    use crate::shared::memory_report::reconcile::ledger_owner_rows;
    use cuteafd_core::expert_cache::online_pull_area_logical_bytes;

    let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = fixture.load()?;
    let device = Device {
        library: &library,
        id: 0,
    };
    let page = REMOTE_ARENA_DMABUF_ALIGN as u64;
    let allocate = |owner, maximum, slots| -> Result<_> {
        let (_, logical) = online_pull_area_logical_bytes(maximum, slots)?;
        let raw = online_pull_area_raw_bytes(logical, page)?;
        let area = allocate_card_area(device, usize::try_from(logical)?, owner)?;
        assert_eq!(area.raw_buffer().bytes as u64, raw);
        assert_eq!(area.buffer.bytes as u64, logical);
        assert_eq!(area.tag(), Some(crate::shared::memory::Tag::experts(owner)));
        Ok((area, raw))
    };
    let bytes = |owner: &str| {
        memory_ledger::snapshot()
            .by_owner(Space::Device, device.id)
            .get(owner)
            .copied()
            .unwrap_or(0) as u64
    };
    assert!(allocate_card_area(device, 4096, OWNER_WRITEBACK_WORDS).is_err());
    let (pull, pull_raw) = allocate(OWNER_PULL_AREA, 4097, 2)?;
    assert_eq!(bytes(OWNER_WRITEBACK_AREA), 0);
    let (outbound, outbound_raw) = allocate(OWNER_WRITEBACK_AREA, 8193, 1)?;
    let rows = ledger_owner_rows(&memory_ledger::allocations(), device.id);
    for (owner, raw) in [
        (OWNER_PULL_AREA, pull_raw),
        (OWNER_WRITEBACK_AREA, outbound_raw),
    ] {
        assert_eq!(bytes(owner), raw);
        assert!(rows
            .iter()
            .any(|r| r["owner"] == owner && r["bytes"] == raw && r["allocations"] == 1));
    }
    drop(outbound);
    assert_eq!(bytes(OWNER_WRITEBACK_AREA), 0);
    assert_eq!(bytes(OWNER_PULL_AREA), pull_raw);
    drop(pull);
    assert_eq!(bytes(OWNER_PULL_AREA), 0);
    Ok(())
}

#[test]
fn outbound_sizes_follow_uneven_admitted_cards_and_reject_aliases() -> Result<()> {
    let page = REMOTE_ARENA_DMABUF_ALIGN as u64;
    let area = |card, logical| p::Allocation::buffer(
        format!("area{card}"), p::Location::coordinator(card), online_pull_area_raw_bytes(logical, page).unwrap(),
        p::Lifetime::RESIDENT, Category::Experts, OWNER_WRITEBACK_AREA,
    );
    let mut words = p::Allocation::buffer("words", p::Location::PINNED, page,
        p::Lifetime::RESIDENT, Category::Transport, OWNER_WRITEBACK_WORDS);
    words.alignment = page;
    let rows = [area(1, 3 * page), words, area(0, 2 * page)];
    assert_eq!(outbound_sizes(&rows, 2)?, [8192, 12288]);
    assert_eq!(outbound_sizes(&rows[1..], 1)?, [8192]);
    assert!(outbound_sizes(&rows, 1).is_err());
    assert!(outbound_sizes(&rows[1..], 2).is_err());
    assert!(outbound_sizes(&rows[2..], 1).is_err());
    let mut invalid = rows.clone();
    invalid[0] = area(0, page);
    assert!(outbound_sizes(&invalid, 2).is_err());
    invalid = rows.clone();
    invalid[1].alignment = 1;
    assert!(outbound_sizes(&invalid, 2).is_err());
    invalid = rows.clone();
    invalid[0].slot = Some(0);
    assert!(outbound_sizes(&invalid, 2).is_err());
    for raw in [0, page, page * 2 - 1] {
        invalid = rows.clone();
        invalid[0].bytes = raw;
        assert!(outbound_sizes(&invalid, 2).is_err());
    }
    Ok(())
}

#[test]
fn writeback_registration_charges_only_measured_growth() -> Result<()> {
    let gpu = 1564;
    let owner = MeasuredOwner::ExpertWritebackRegistration;
    let measured = || memory_ledger::snapshot().by_unclaimed(Space::Device, gpu).get(owner.label()).copied();
    assert!(charge_registration(gpu, (10, 100), (11, 100)).is_err());
    assert!(charge_registration(gpu, (10, 100), (9, 101)).is_err());
    assert_eq!(charge_registration(gpu, (10, 100), (10, 100))?, 0);
    assert_eq!(measured(), None);
    let first = charge_registration(gpu, (100, 100), (92, 100))?;
    let second = charge_registration(gpu, (92, 100), (88, 100))?;
    assert_eq!(measured(), Some(12));
    assert_eq!(memory_ledger::current_bytes(Space::Device, gpu), 0);
    memory_ledger::release_unclaimed_bytes(Space::Device, gpu, owner, first);
    assert_eq!(measured(), Some(4));
    memory_ledger::release_unclaimed_bytes(Space::Device, gpu, owner, second);
    assert_eq!(measured(), None);
    Ok(())
}

#[test]
fn writeback_requires_one_uniform_landing_per_spark() -> Result<()> {
    let writeback = Writeback::price(4096, 1)?;
    assert!(landing_bytes(&[], 0).is_err());
    let mut rows = writeback.layout("rank0", 0)?.1;
    for case in 0..3 {
        let mut invalid = rows.clone();
        let landing = invalid.iter_mut().find(|r| r.id == "rank0.landing").unwrap();
        match case {
            0 => landing.alignment = 1,
            1 => landing.bytes -= 1,
            _ => landing.slot = Some(0),
        }
        assert!(landing_bytes(&invalid, 1).is_err());
    }
    assert!(landing_bytes(&rows, 2).is_err());
    rows.extend(writeback.layout("rank1", 1)?.1);
    assert_eq!(landing_bytes(&rows, 2)?, writeback.landing_bytes as usize);
    assert!(landing_bytes(&rows, 1).is_err());
    let mut duplicate = rows.clone();
    duplicate.extend(writeback.layout("duplicate", 0)?.1);
    assert!(landing_bytes(&duplicate, 2).is_err());
    rows.iter_mut().find(|r| r.id == "rank1.landing").unwrap().bytes *= 2;
    assert!(landing_bytes(&rows, 2).is_err());
    Ok(())
}

#[test]
fn reverse_releases_sources_only_after_proven_local_drain() {
    use cuteafd_transport::remote_arena::RemoteArenaError;
    use std::cell::Cell;

    struct Source<'a>(&'a Cell<bool>);
    impl Drop for Source<'_> {
        fn drop(&mut self) { self.0.set(true); }
    }

    for case in 0..4 {
        let freed = Cell::new(false);
        let called = Cell::new(false);
        let reverse = Reverse {
            attachment: Some((&called, &freed, case)),
            outbound: vec![Source(&freed)],
            release: |(called, freed, case): (&Cell<bool>, &Cell<bool>, i32), _| {
                called.set(true);
                assert!(!freed.get());
                match case {
                    0 => Ok(()),
                    1 => Err(RemoteArenaControlError::UnexpectedResponse("release RPC".into())),
                    2 => Err(RemoteArenaError::Terminal { reason: "unproven drain".into() }.into()),
                    _ => panic!("release unwind"),
                }
            },
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(reverse)));
        assert!(called.get());
        assert_eq!(result.is_err(), case == 3);
        assert_eq!(freed.get(), case < 2);
    }
}
