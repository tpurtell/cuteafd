//! Expert pull (#1518): attaches the transport on the coordinator, after normal loading.
//!
//! Off unless `EXPERT_PULL=on`. Per card it checks that the network card's writes are ordered
//! for the card's kernels, allocates and registers the area; per Spark it attaches the
//! expert-export arena, starts the ring's epoch and reads the catalog of what the Spark holds.
use super::pull::{Link, Op, Stamps, CARDS, MAX_RANKS};
use super::pull_link::{CardRegion, EngineLink, Lane, RANK_WORDS};
use super::pull_ring::{self as ring, Catalog};
use super::pull_transport::{AreaMemory, PullTransport};
use crate::shared::memory::device::{Allocation, Device};
use crate::shared::remote_arena_session::{collect_peer_control_peers, resolve_coordinator_rdma_selection};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::remote_arena::RemoteArenaOwner;
use cuteafd_ffi::{remote_arena::RemoteArenaOpcode, CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_transport::remote_arena::port_budget::PortBudget;
use cuteafd_transport::remote_arena::{ArenaRegistrar, EngineConfig, NativeArenaContext, NativeArenaRegistrar, NativeRemoteArenaBackend,
    NativeRemoteArenaInitiatorDriver, RegisteredHostBuffer, RemoteArenaClusterClient, SparkControlPeer, TransferOp};
use std::mem::ManuallyDrop;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

pub const ENV: &str = "EXPERT_PULL";
/// How long the Sparks get to open their rings and the first transfers to complete.
const ATTACH: Duration = Duration::from_secs(10);

static STAMPS: OnceLock<Stamps> = OnceLock::new();
/// The wave workers' stamps; `None` while the expert pull is off.
pub fn stamps() -> Option<&'static Stamps> { STAMPS.get() }

/// A card's area: registered with the network card, then freed, in that order. If the
/// registration cannot be given up, the memory stays.
struct CardArea<'a> { registrar: Arc<NativeArenaRegistrar>, region: u32, allocation: ManuallyDrop<Allocation<'a>> }
impl AreaMemory for CardArea<'_> {
    fn buffer(&self) -> CuteafdDeviceBuffer { self.allocation.buffer }
}
impl Drop for CardArea<'_> {
    fn drop(&mut self) {
        match self.registrar.deregister(self.region) {
            // SAFETY: dropped once, here.
            Ok(()) => unsafe { ManuallyDrop::drop(&mut self.allocation) },
            Err(error) => tracing::error!(%error, "expert pull: a card area stays registered and allocated"),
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
    ensure!(!gpus.is_empty() && gpus.len() <= CARDS && !peers.is_empty() && peers.len() <= MAX_RANKS,
        "expert pull: {} cards and {} Sparks", gpus.len(), peers.len());
    let rdma = resolve_coordinator_rdma_selection(peers)?;
    for &gpu in gpus {
        let probe = Device { library, id: gpu }.run(|| cuteafd_transport::gpu_landing_probe(library, &rdma, 1 << 20, 1))?;
        ensure!(probe.usable(), "expert pull: on card {gpu} the network card's writes are not ordered for the card's kernels \
            (ordering attribute {}, {})", probe.writes_ordering, probe.status);
        tracing::info!(gpu, writes_ordering = probe.writes_ordering, "expert pull: card checked");
    }
    let budget = PortBudget::for_port(&rdma.device, rdma.port);
    let ctx = NativeArenaContext::open(Arc::clone(library), rdma)?;
    let registrar = Arc::new(NativeArenaRegistrar::from_context(Arc::clone(&ctx)));
    let client = RemoteArenaClusterClient::new(Arc::new(NativeRemoteArenaInitiatorDriver::new(Arc::clone(&ctx))));
    let (mut areas, mut cards) = (Vec::<Box<dyn AreaMemory + 'a>>::new(), Vec::new());
    for &gpu in gpus {
        let device = Device { library, id: gpu };
        let allocation = Allocation::dmabuf_exportable(device, area_bytes, crate::shared::memory::Tag::experts("experts/pull-area"))?;
        let buffer = allocation.buffer;
        // SAFETY: `ctx` is live, the buffer is dma-buf exportable, and `CardArea` keeps it past the registration.
        let (region, _) = device.run(|| unsafe { library.remote_arena_register_device(ctx.raw(), buffer.ptr, buffer.bytes, false) })?;
        areas.push(Box::new(CardArea { registrar: Arc::clone(&registrar), region, allocation: ManuallyDrop::new(allocation) }));
        cards.push(CardRegion { region, device: gpu });
    }
    let control = collect_peer_control_peers(peers)?;
    let attached = client.attach_expert_export(&control, ring::ARENA, EngineConfig::default())?;
    let lanes = attached.into_iter().map(|rank| {
        let (mut engine, spark) = (rank.engine, rank.rank);
        // A lost pull connection ends the pull, never the server.
        engine.set_failure_sink(Arc::new(move |reason: &str| tracing::error!(rank = spark, reason, "expert pull: connection failed")));
        Lane::new(engine, rank.rkey)
    }).collect();
    let words = RegisteredHostBuffer::allocate_and_register((peers.len() * RANK_WORDS * 8).next_multiple_of(4096), Arc::clone(&registrar));
    let mut link = match words {
        Ok(words) => EngineLink::new(lanes, words, cards, budget),
        Err(error) => {
            drop(lanes);
            release(&client, &control);
            return Err(error).context("expert pull: registering the status words");
        }
    };
    let catalogs = match open(&mut link, &registrar) {
        Ok(catalogs) => catalogs,
        Err(error) => {
            finish(link, false, &client, &control);
            return Err(error.context("expert pull: the Sparks' rings did not open"));
        }
    };
    let stamps = STAMPS.get_or_init(Stamps::default);
    tracing::info!(cards = gpus.len(), sparks = peers.len(), area_bytes, experts = catalogs.iter().map(|catalog| catalog.layers().map(|layer| layer.1.len()).sum::<usize>()).sum::<usize>(),
        "expert pull attached");
    PullTransport::start(link, areas, &catalogs, stamps, move |link, stopped| finish(link, stopped, &client, &control)).map(Some)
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

/// Starts a new epoch on every ring, waits until each Spark has taken it, and reads the catalogs.
fn open(link: &mut NativeLink, registrar: &Arc<NativeArenaRegistrar>) -> Result<Vec<Catalog>> {
    let deadline = Instant::now() + ATTACH;
    let epoch = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_nanos() as u64 | 1;
    for rank in 0..link.ranks() { transfer(link, rank, Op::Write { index: ring::EPOCH, words: [epoch, 0, 0], count: 1 }, deadline)?; }
    let mut catalogs = Vec::with_capacity(link.ranks());
    for rank in 0..link.ranks() {
        loop {
            transfer(link, rank, Op::Head, deadline)?;
            if link.head(rank, ring::TAKEN_EPOCH) == epoch { break; }
            ensure!(Instant::now() < deadline, "Spark rank {rank} did not open its ring (its log says why)");
            std::thread::sleep(Duration::from_millis(5));
        }
        let words = link.head(rank, ring::CATALOG_WORDS) as usize;
        ensure!(words > 0 && words * 4 <= ring::PIECE && ring::CATALOG + words * 4 <= ring::ARENA, "Spark rank {rank}: a catalog of {words} words");
        let buffer = RegisteredHostBuffer::allocate_and_register((words * 4).next_multiple_of(4096), Arc::clone(registrar))?;
        let lane = &mut link.lanes[rank];
        // Before the first request: nothing else reads on the port yet, so no credit is taken.
        let id = lane.engine.submit(RemoteArenaOpcode::Read, vec![TransferOp { local_region: buffer.region(), local_offset: 0,
            remote_offset: ring::CATALOG as u64, rkey: lane.rkey, bytes: (words * 4) as u32 }], None)?;
        ensure!(lane.engine.wait(id, deadline.saturating_duration_since(Instant::now()))?, "Spark rank {rank}: the catalog read did not complete");
        let read: Vec<u32> = buffer.as_slice()[..words * 4].chunks_exact(4).map(|word| u32::from_ne_bytes(word.try_into().expect("four bytes"))).collect();
        catalogs.push(Catalog::parse(&read).with_context(|| format!("Spark rank {rank}"))?);
        buffer.deregister()?;
    }
    Ok(catalogs)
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
    if stopped || link.fail("the expert pull stops") {
        // Engines and status words first, then the Sparks' side.
        drop(link);
        release(client, control);
    } else {
        tracing::error!("expert pull: connections and rings stay until the process ends, a read may still be open");
        std::mem::forget(link);
    }
}
