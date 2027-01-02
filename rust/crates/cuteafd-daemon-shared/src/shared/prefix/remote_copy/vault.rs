//! Spark-side backing for sealed KV bank groups. Vault tickets never enter the
//! prefix coalescer or its cumulative Store/Restore watermarks. A successful
//! read authorizes a *subsequent* launch on the destination owner GPU only.
//! Prequeued graph consumers need a separate visibility primitive.

#[cfg(feature = "dev-gather1519")]
mod gather;

use super::*;
use crate::shared::memory::device::{Event as DeviceEvent, Stream as DeviceStream};
use crate::shared::prefix::HostCopyEngine;
use cuteafd_core::{remote_arena::KvVaultLayout, KV_BMS_BLOCK_ROWS};
use cuteafd_engine::prefix::PrefixCache;
use cuteafd_transport::remote_arena::port_budget::{Class, Credit, PortBudget, Waiting};
use cuteafd_transport::GpuLandingProbe;
use std::sync::atomic::{AtomicU64, Ordering};

// A save turn admits one same-rank chain. Keep this independent of the
// dynamic read window and the rank engine's separate SQ write pacing.
const MAX_SAVE_CHAIN_BYTES: usize = 4 << 20;

/// Opaque within one engine lifetime. Slots in each vault are dense even
/// when the residency owner's logical pages are parity-sharded across GPUs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvVault {
    engine: u64,
    pool: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VaultTicket {
    engine: u64,
    index: usize,
    serial: u64,
}

/// Provided by admission from the maximum simultaneous transfers and the
/// worst-case fragmented descriptor count per ticket. No implicit fallback.
#[derive(Debug, Clone, Copy)]
pub struct VaultLimits {
    pub tickets: usize,
    pub ops_per_ticket: usize,
    pub timeout: Duration,
}

#[derive(Debug, thiserror::Error)]
pub enum VaultError {
    #[error("KV vault request rejected before posting: {0}")]
    Rejected(String),
    #[error("KV vault transport failed (DMA quiescent={quiescent}): {reason}")]
    Transport { quiescent: bool, reason: String },
}

#[derive(Debug, PartialEq, Eq)]
pub enum VaultStatus {
    Pending,
    Sealed,
    /// All strict RO=0 reads completed. Submit owner-device consumers only now.
    CompleteGpuVisible,
    Failed {
        quiescent: bool,
        reason: String,
    },
    /// An already consumed or foreign ticket conveys no storage guarantee.
    Closed,
}

/// Preallocate one event for each outstanding producer. A ticket retains the
/// recorded event so its next generation cannot be recorded prematurely.
pub struct ProducerReady<'a> {
    event: Rc<DeviceEvent<'a>>,
    recorded: bool,
}

impl<'a> ProducerReady<'a> {
    pub fn new(device: Device<'a>) -> Result<Self> {
        Ok(Self {
            event: Rc::new(DeviceEvent::new(device)?),
            recorded: false,
        })
    }

    pub fn record(&mut self, stream: &DeviceStream<'a>) -> Result<()> {
        let event = Rc::get_mut(&mut self.event).context("vault producer still in use")?;
        self.recorded = false;
        event.record(stream)?;
        self.recorded = true;
        Ok(())
    }
}

pub struct VaultPageStore<'s, 'a> {
    pub slot: u64,
    pub generation: u64,
    /// One full native page per bank on the producer GPU, in bank order.
    pub bank_ranges: &'s [DeviceRange],
    pub producer_ready: &'s ProducerReady<'a>,
}

#[derive(Debug)]
pub struct VaultPageFetch {
    pub slot: u64,
    pub generation: u64,
    pub bank: u32,
    pub dst: DeviceRange,
}

pub struct VaultRecordFetch<'s> {
    pub slot: u64,
    pub generation: u64,
    pub bank: u32,
    /// Page-local record IDs. Output order and multiplicity match exactly.
    pub rows: &'s [u64],
    pub dst: DeviceRange,
    /// BMS only. One header per distinct requested block in ascending block order.
    pub header_dst: Option<DeviceRange>,
}

struct Pool {
    layout: KvVaultLayout,
    rank_base: u64,
    sealed: Vec<Option<u64>>,
}

#[derive(Clone, Copy)]
struct RoutedOp {
    rank: usize,
    dev: usize,
    op: TransferOp,
}

struct Group {
    rank: usize,
    dev: usize,
    next: usize,
    end: usize,
    // Remains visible through *both* local pacing and port credit denials.
    waiting: Option<Waiting>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Demand {
    Seal,
    Restore,
    Records,
    #[cfg(feature = "dev-gather1519")]
    Command,
    #[cfg(feature = "dev-gather1519")]
    Ack,
    #[cfg(feature = "dev-gather1519")]
    GatherRead,
}

impl Demand {
    fn class(self) -> Class {
        match self {
            Self::Seal | Self::Restore => Class::Prefix,
            Self::Records => Class::Miss,
            #[cfg(feature = "dev-gather1519")]
            Self::Command | Self::Ack | Self::GatherRead => Class::Miss,
        }
    }

    fn store(self) -> bool {
        self == Self::Seal
    }

    fn writes(self) -> bool {
        #[cfg(feature = "dev-gather1519")]
        if self == Self::Command {
            return true;
        }
        self.store()
    }
}

// Stored inline in the ticket's preallocated descriptor budget. A partial
// submission may fail before returning its ID, so stage the credits before
// submit_slice and keep even those entries until the rank drain is known.
struct PendingCredit {
    rank: usize,
    id: Option<TransferId>,
    credit: Credit,
}

struct Batch<'a> {
    serial: u64,
    pool: usize,
    demand: Demand,
    started: Instant,
    slots: Vec<(usize, u64)>,
    producers: Vec<Rc<DeviceEvent<'a>>>,
    producers_ready: bool,
    ranges: Vec<(u64, u64)>,
    ops: Vec<RoutedOp>,
    groups: Vec<Group>,
    inflight: Vec<PendingCredit>,
}

fn reserved<T>(capacity: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(capacity)?;
    Ok(v)
}

impl<'a> Batch<'a> {
    fn new(capacity: usize, groups: usize) -> Result<Self> {
        Ok(Self {
            serial: 0,
            pool: 0,
            demand: Demand::Restore,
            started: Instant::now(),
            slots: reserved(capacity)?,
            producers: reserved(capacity)?,
            producers_ready: false,
            ranges: reserved(capacity)?,
            ops: reserved(capacity)?,
            groups: reserved(groups)?,
            inflight: reserved(capacity)?,
        })
    }

    fn clear(&mut self) {
        self.serial = 0;
        self.slots.clear();
        self.producers.clear();
        self.producers_ready = false;
        self.ranges.clear();
        self.ops.clear();
        self.groups.clear();
        self.inflight.clear();
    }

    fn pending(&self) -> bool {
        self.serial != 0 && (!self.groups.is_empty() || !self.inflight.is_empty())
    }

    fn ready(&self) -> Result<bool> {
        for event in &self.producers {
            let device = event.device;
            // SAFETY: a recorded event is retained by this ticket and cannot be
            // re-recorded. Device::run enters and restores its owning CUDA context.
            if !device.run(|| unsafe { device.library.cuda_event_query(event.raw) })? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Announce once, at admission for reads or after producer readiness
    /// for saves. A denied group keeps its original age until fully posted.
    fn announce(&mut self, budget: &Arc<PortBudget>, devices: &[i32]) {
        debug_assert!(!self.producers_ready);
        self.producers_ready = true;
        for group in &mut self.groups {
            let device = devices[group.dev];
            group.waiting = Some(if self.demand.writes() {
                budget.waiting_write(self.demand.class(), device)
            } else {
                budget.waiting(self.demand.class(), device)
            });
        }
    }

    fn finish_plan(&mut self, active: &[Self]) -> Result<()> {
        ensure!(!self.ops.is_empty(), "empty vault request");
        self.slots.sort_unstable();
        if self.demand.store() {
            ensure!(
                !self.slots.windows(2).any(|w| w[0].0 == w[1].0),
                "duplicate seal slot"
            );
        }
        self.ranges.sort_unstable();
        if !self.demand.store() {
            ensure!(
                !self.ranges.windows(2).any(|w| w[0].1 > w[1].0),
                "overlapping destinations"
            );
        }
        for other in active.iter().filter(|t| t.serial != 0) {
            if self.pool == other.pool && (self.demand.store() || other.demand.store()) {
                for &(slot, _) in &self.slots {
                    ensure!(
                        other.slots.binary_search_by_key(&slot, |s| s.0).is_err(),
                        "slot still in use"
                    );
                }
            }
            if !self.demand.store() || !other.demand.store() {
                let mut i = 0;
                for &(start, end) in &self.ranges {
                    while i < other.ranges.len() && other.ranges[i].1 <= start {
                        i += 1;
                    }
                    ensure!(
                        i == other.ranges.len() || other.ranges[i].0 >= end,
                        "device range still in use"
                    );
                }
            }
        }
        self.ops.sort_unstable_by_key(|o| (o.dev, o.rank));
        for (i, op) in self.ops.iter().enumerate() {
            if let Some(g) = self
                .groups
                .last_mut()
                .filter(|g| g.dev == op.dev && g.rank == op.rank)
            {
                g.end += 1;
            } else {
                self.groups.push(Group {
                    dev: op.dev,
                    rank: op.rank,
                    next: i,
                    end: i + 1,
                    waiting: None,
                });
            }
        }
        Ok(())
    }
}

pub(super) struct VaultState<'a> {
    engine: u64,
    serial: u64,
    limits: VaultLimits,
    next_ticket: usize,
    pools: Vec<Pool>,
    tickets: Vec<Batch<'a>>,
    scratch: Batch<'a>,
    blocks: Vec<u64>,
    chain: Vec<TransferOp>,
    #[cfg(feature = "dev-gather1519")]
    gather: Option<gather::Gather>,
}

impl VaultState<'_> {
    #[cfg(feature = "dev-gather1519")]
    pub(super) fn quarantine_gather(&mut self) {
        if let Some(gather) = &mut self.gather {
            for slot in &mut gather.slots {
                slot.ctrl.quarantine();
            }
        }
    }

    pub(super) fn drained<B: RemoteArenaBackend>(&mut self, ranks: &[RemoteRankEndpoint<B>]) {
        #[cfg(feature = "dev-gather1519")]
        if ranks.iter().any(|r| !r.engine.is_drain_quiescent()) {
            self.quarantine_gather();
        }
        for batch in &mut self.tickets {
            batch.groups.clear();
            for pending in batch.inflight.drain(..) {
                if !ranks[pending.rank].engine.is_drain_quiescent() {
                    // The rank has called PortBudget::unproven. Never give
                    // back this credit while DMA could still be in flight.
                    std::mem::forget(pending.credit);
                }
            }
        }
    }

    pub(super) fn receipts(
        &self,
        inv: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str,
    ) -> Result<()> {
        let name = format!("{name}.sparse-kv/descriptors");
        inv.host_backing(
            &name,
            std::ptr::from_ref(self) as u64,
            std::mem::size_of_val(self) as u64,
        )?;
        inv.host(&format!("{name}.pools"), &self.pools)?;
        for (i, pool) in self.pools.iter().enumerate() {
            inv.host(&format!("{name}.pool{i}.generations"), &pool.sealed)?;
        }
        inv.host(&format!("{name}.tickets"), &self.tickets)?;
        inv.host(&format!("{name}.blocks"), &self.blocks)?;
        inv.host(&format!("{name}.chain"), &self.chain)?;
        #[cfg(feature = "dev-gather1519")]
        if let Some(gather) = &self.gather {
            gather.receipts(inv, &name)?;
        }
        for (i, t) in self.tickets.iter().chain([&self.scratch]).enumerate() {
            let n = format!("{name}.batch{i}");
            inv.host(&format!("{n}.slots"), &t.slots)?;
            inv.host(&format!("{n}.producers"), &t.producers)?;
            inv.host(&format!("{n}.ranges"), &t.ranges)?;
            inv.host(&format!("{n}.ops"), &t.ops)?;
            inv.host(&format!("{n}.groups"), &t.groups)?;
            inv.host(&format!("{n}.inflight"), &t.inflight)?;
        }
        Ok(())
    }
}

// Prefix owns the attachment and pressure monitor. The rank engine closes
// its budget on unproven drain. Reject a missing or split attachment rather
// than accidentally opening a separate credit window for vault traffic.
fn vault_port<B: RemoteArenaBackend>(ranks: &[RemoteRankEndpoint<B>]) -> Result<&Arc<PortBudget>> {
    let budget = ranks
        .first()
        .and_then(|r| r.engine.port_budget())
        .context("missing KV vault port budget")?;
    ensure!(budget.port().is_some(), "KV vault budget has no RDMA port");
    ensure!(
        ranks.iter().all(|r| r
            .engine
            .port_budget()
            .is_some_and(|other| Arc::ptr_eq(other, budget))),
        "vault endpoints must share a port budget"
    );
    ensure!(!budget.closed(), "KV vault RDMA port closed");
    Ok(budget)
}

impl<'a, B: RemoteArenaBackend> RemoteArenaCopyEngine<'a, B> {
    pub(in crate::shared::prefix) fn verify_vault_landings(
        &mut self,
        nic: &str,
        port: u32,
        probed_port: u32,
        probes: &[GpuLandingProbe],
    ) {
        self.owner_landing_verified = port == probed_port
            && self
                .ranks
                .iter()
                .all(|r| r.engine.backend().rdma_port() == Some((nic, port)))
            && self.read_device_ids.iter().all(|&gpu| {
                probes.iter().any(|p| {
                    p.cuda_device == gpu && p.rdma_device == nic && p.usable() && p.dma_buf
                })
            });
    }

    /// Reuse an existing prefix attachment. Otherwise join the coordinator
    /// port only when vault storage is actually enabled, before prefix I/O.
    fn reservation_port(&self) -> Result<Option<Arc<PortBudget>>> {
        // The generic prefix engine accepts detached budgets and backends
        // without a known port. Vault I/O must share a named physical port.
        for rank in &self.ranks {
            ensure!(
                rank.engine.backend().rdma_port().is_some(),
                "missing KV vault RDMA port on Spark rank {}",
                rank.rank
            );
        }
        if let Some(attached) = &self.port_budget {
            ensure!(
                Arc::ptr_eq(attached, vault_port(&self.ranks)?),
                "prefix and vault port mismatch"
            );
            for rank in &self.ranks {
                rank.engine
                    .port_budget_fits(attached)
                    .with_context(|| format!("Spark rank {}", rank.rank))?;
            }
            return Ok(None);
        }
        let (nic, port) = self
            .ranks
            .first()
            .and_then(|r| r.engine.backend().rdma_port())
            .context("missing KV vault RDMA port")?;
        let budget = PortBudget::for_port(nic, port);
        ensure!(!budget.closed(), "KV vault RDMA port closed");
        ensure!(
            self.queued_read_ops_len() == 0
                && self.queued_writes.is_empty()
                && self.ranks.iter().all(|r| {
                    r.engine.port_budget().is_none()
                        && r.engine.in_flight_wrs() == 0
                        && r.engine.pending_ops_len() == 0
                }),
            "vault attachment requires one idle coordinator port"
        );
        Ok(Some(budget))
    }

    /// Install every vault together before giving prefix_cluster_bytes() to SlabPool.
    /// A failed reservation leaves the original prefix capacity and engine intact.
    pub fn reserve_vaults(
        &mut self,
        layouts: &[KvVaultLayout],
        limits: VaultLimits,
    ) -> Result<Vec<KvVault>> {
        static NEXT_ENGINE: AtomicU64 = AtomicU64::new(1);
        self.ensure_active()?;
        ensure!(
            self.vaults.is_none() && !layouts.is_empty(),
            "vault configuration missing or already installed"
        );
        ensure!(
            self.owner_landing_verified,
            "owner GPU landing ordering unverified"
        );
        ensure!(
            limits.tickets > 0 && limits.ops_per_ticket > 0 && !limits.timeout.is_zero(),
            "empty vault budget"
        );
        ensure!(
            self.ranks.iter().enumerate().all(|(i, r)| r.rank == i),
            "vault endpoints out of rank order"
        );
        ensure!(
            self.ranks.len() <= cuteafd_core::MAX_SPARK_WORLD,
            "vault endpoints exceed the port rank limit"
        );
        let attachment = self.reservation_port()?;
        let engine = NEXT_ENGINE
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| anyhow!("vault engine id overflow"))?;
        let mut rank_base = self.prefix_rank_bytes;
        let mut pools = reserved(layouts.len())?;
        let mut handles = reserved(layouts.len())?;
        for &layout in layouts {
            ensure!(
                layout.ranks() == self.num_ranks(),
                "vault rank count mismatch"
            );
            rank_base = rank_base
                .checked_sub(layout.per_rank_reservation_bytes())
                .context("vault exceeds grant")?;
            let remaining = rank_base
                .checked_mul(self.num_ranks() as u64)
                .context("prefix capacity overflow")?;
            ensure!(
                self.next_flat_offset <= remaining,
                "vault overlaps prefix chunks"
            );
            let slots = usize::try_from(layout.slots())?;
            let mut sealed = reserved(slots)?;
            sealed.resize(slots, None);
            handles.push(KvVault {
                engine,
                pool: pools.len(),
            });
            pools.push(Pool {
                layout,
                rank_base,
                sealed,
            });
        }
        let groups = self
            .read_device_ids
            .len()
            .checked_mul(self.num_ranks())
            .context("group count overflow")?;
        let mut tickets = reserved(limits.tickets)?;
        for _ in 0..limits.tickets {
            tickets.push(Batch::new(limits.ops_per_ticket, groups)?);
        }
        // One copy can straddle at most every registered MR. Grow the shared
        // routing scratch during admission, never when the first miss arrives.
        let routed = reserved(self.device_regions.len())?;
        let vaults = Box::new(VaultState {
            engine,
            next_ticket: 0,
            serial: 0,
            limits,
            pools,
            tickets,
            scratch: Batch::new(limits.ops_per_ticket, groups)?,
            blocks: reserved(limits.ops_per_ticket)?,
            chain: reserved(REMOTE_ARENA_MAX_CHAIN)?,
            #[cfg(feature = "dev-gather1519")]
            gather: None,
        });
        // The prefix attachment checks every rank with port_budget_fits
        // before joining any of them. Only publish the new partition after
        // this last fallible step succeeds.
        if let Some(budget) = attachment {
            self.attach_port_budget(budget)?;
        }
        self.routed = routed;
        self.vaults = Some(vaults);
        self.prefix_rank_bytes = rank_base;
        Ok(handles)
    }

    pub(super) fn vault_work_pending(&self) -> bool {
        self.vaults
            .as_ref()
            .is_some_and(|s| s.tickets.iter().any(Batch::pending))
    }

    pub fn vault_transport(&mut self) -> KvVaultTransport<'_, 'a, B> {
        KvVaultTransport { engine: self }
    }
}

/// A short borrow. All holds and in-flight state remain with the prefix engine.
pub struct KvVaultTransport<'e, 'a, B: RemoteArenaBackend = NativeRemoteArenaBackend> {
    engine: &'e mut RemoteArenaCopyEngine<'a, B>,
}

impl<'e, 'a> KvVaultTransport<'e, 'a> {
    pub fn from_prefix<M: Clone + Default>(
        prefix: &'e mut PrefixCache<HostCopyEngine<'a>, M>,
    ) -> Option<Self> {
        prefix
            .host_engine_mut()?
            .as_remote_mut()
            .map(RemoteArenaCopyEngine::vault_transport)
    }
}

// Lower only after checking the native layout. Never expose virtual prefix
// ranges to callers or let prefix coalescing join two independent bank slots.
struct Plan<'s, 'a, B: RemoteArenaBackend> {
    pool: &'s Pool,
    batch: &'s mut Batch<'a>,
    limit: usize,
    ranks: &'s [RemoteRankEndpoint<B>],
    regions: &'s Regions,
    device_regions: &'s [RegisteredDeviceRegion],
    dev_slots: &'s [usize],
    routed: &'s mut Vec<(usize, HostRange, CuteafdDeviceBuffer)>,
    blocks: &'s mut Vec<u64>,
    library: Option<&'a NativeLibrary>,
}

impl<'a, B: RemoteArenaBackend> Plan<'_, 'a, B> {
    fn hold(&mut self, slot: u64, generation: u64) -> Result<()> {
        let index = usize::try_from(slot)?;
        let sealed = *self.pool.sealed.get(index).context("slot outside vault")?;
        if self.batch.demand.store() {
            ensure!(
                sealed.is_none_or(|s| generation > s),
                "non-monotonic seal generation"
            );
        } else {
            ensure!(sealed == Some(generation), "stale or unsealed vault slot");
        }
        ensure!(
            self.batch.slots.len() < self.limit,
            "vault slot budget exceeded"
        );
        self.batch.slots.push((index, generation));
        Ok(())
    }

    fn copy(
        &mut self,
        slot: u64,
        bank: u32,
        offset: u64,
        range: DeviceRange,
        owner: &mut Option<i32>,
    ) -> Result<()> {
        let layout = self.pool.layout;
        let (rank, local) = layout.bank_location(slot, bank)?;
        ensure!(
            range.bytes > 0
                && offset
                    .checked_add(range.bytes as u64)
                    .is_some_and(|n| n <= layout.page().page_bytes),
            "copy crosses bank boundary"
        );
        let remote = self
            .pool
            .rank_base
            .checked_add(local)
            .and_then(|n| n.checked_add(offset))
            .context("vault offset overflow")?;
        let endpoint = &self.ranks[rank];
        ensure!(
            remote
                .checked_add(range.bytes as u64)
                .is_some_and(|n| n <= endpoint.arena_bytes),
            "copy outside rank"
        );
        let end = range
            .addr
            .checked_add(range.bytes as u64)
            .context("vault device address overflow")?;
        ensure!(
            self.batch.ranges.len() < self.limit,
            "vault range budget exceeded"
        );
        self.batch.ranges.push((range.addr, end));
        self.routed.clear();
        self.regions.route_indices(
            HostRange {
                chunk: 0,
                offset: 0,
                bytes: range.bytes,
            },
            range,
            self.routed,
        )?;
        for &(reg_idx, piece, buf) in self.routed.iter() {
            let reg = self.device_regions[reg_idx];
            ensure!(
                *owner.get_or_insert(buf.device_id) == buf.device_id,
                "vault request crosses GPU ownership"
            );
            let local = (buf.ptr as u64)
                .checked_sub(reg.buffer.ptr as u64)
                .context("device region underflow")?;
            let remote = remote
                .checked_add(piece.offset as u64)
                .context("remote fragment overflow")?;
            let max = endpoint.engine.backend().max_msg_sz() as usize;
            ensure!(max > 0, "empty RDMA message limit");
            for i in (0..piece.bytes).step_by(max) {
                ensure!(
                    self.batch.ops.len() < self.limit,
                    "vault operation budget exceeded"
                );
                self.batch.ops.push(RoutedOp {
                    rank,
                    dev: self.dev_slots[reg_idx],
                    op: TransferOp {
                        local_region: if self.batch.demand.store() {
                            reg.write_source_region
                        } else {
                            reg.read_landing_region
                        },
                        local_offset: local
                            .checked_add(i as u64)
                            .context("local fragment overflow")?,
                        remote_offset: remote
                            .checked_add(i as u64)
                            .context("remote fragment overflow")?,
                        rkey: endpoint.rkey,
                        bytes: u32::try_from((piece.bytes - i).min(max))?,
                    },
                });
            }
        }
        Ok(())
    }

    fn seal(&mut self, req: &VaultPageStore<'_, 'a>) -> Result<()> {
        self.hold(req.slot, req.generation)?;
        let event = &req.producer_ready.event;
        ensure!(req.producer_ready.recorded, "producer event not recorded");
        ensure!(
            self.library
                .is_none_or(|lib| std::ptr::eq(lib, event.device.library)),
            "producer CUDA context mismatch"
        );
        let layout = self.pool.layout;
        ensure!(
            req.bank_ranges.len() == layout.group_banks() as usize,
            "incomplete seal group"
        );
        for (bank, &range) in req.bank_ranges.iter().enumerate() {
            ensure!(
                range.bytes as u64 == layout.page().page_bytes,
                "seal must include the native page and headers"
            );
            self.copy(
                req.slot,
                u32::try_from(bank)?,
                0,
                range,
                &mut Some(event.device.id),
            )?;
        }
        self.batch.producers.push(Rc::clone(event));
        Ok(())
    }

    fn records(&mut self, req: &VaultRecordFetch<'_>, mut owner: Option<i32>) -> Result<()> {
        self.hold(req.slot, req.generation)?;
        let layout = self.pool.layout;
        let page = layout.page();
        ensure!(
            !req.rows.is_empty() && req.rows.len() <= self.limit - self.batch.ops.len(),
            "record count outside descriptor budget"
        );
        ensure!(
            (req.rows.len() as u64).checked_mul(page.record_bytes) == Some(req.dst.bytes as u64),
            "record destination length mismatch"
        );
        self.blocks.clear();
        let mut addr = req.dst.addr;
        for &row in req.rows {
            let range = DeviceRange {
                addr,
                bytes: usize::try_from(page.record_bytes)?,
            };
            self.copy(
                req.slot,
                req.bank,
                layout.record_offset(row)?,
                range,
                &mut owner,
            )?;
            addr = addr
                .checked_add(page.record_bytes)
                .context("record destination overflow")?;
            if page.bms.is_some() {
                self.blocks.push(row / KV_BMS_BLOCK_ROWS as u64);
            }
        }
        if let Some(bms) = page.bms {
            self.blocks.sort_unstable();
            self.blocks.dedup();
            let dst = req.header_dst.context("missing BMS header destination")?;
            ensure!(
                self.blocks.len().checked_mul(bms.header) == Some(dst.bytes),
                "BMS header length mismatch"
            );
            let mut addr = dst.addr;
            for i in 0..self.blocks.len() {
                let offset = layout.header_offset(self.blocks[i])?;
                self.copy(
                    req.slot,
                    req.bank,
                    offset,
                    DeviceRange {
                        addr,
                        bytes: bms.header,
                    },
                    &mut owner,
                )?;
                addr = addr
                    .checked_add(bms.header as u64)
                    .context("header destination overflow")?;
            }
        } else {
            ensure!(req.header_dst.is_none(), "plain records have no header");
        }
        Ok(())
    }
}

impl<'a, B: RemoteArenaBackend> KvVaultTransport<'_, 'a, B> {
    /// Returns the registered homogeneous [`KvVaultLayout`] for `vault` if it belongs to this engine.
    pub fn vault_layout(&self, vault: KvVault) -> Option<KvVaultLayout> {
        let state = self.engine.vaults.as_ref()?;
        if vault.engine != state.engine {
            return None;
        }
        state.pools.get(vault.pool).map(|pool| pool.layout)
    }

    /// True while any vault ticket on this engine still has queued ops or in-flight CQEs.
    pub fn has_pending_work(&self) -> bool {
        self.engine.vault_work_pending()
    }

    /// Shared coordinator RDMA port budget attached to this engine, if any.
    pub fn port_budget(&self) -> Option<&Arc<PortBudget>> {
        self.engine.port_budget()
    }

    fn failure(&self) -> Option<VaultError> {
        match &self.engine.terminal {
            TerminalState::Active => None,
            TerminalState::Quiescent { reason } | TerminalState::Unproven { reason } => {
                Some(VaultError::Transport {
                    quiescent: self.engine.is_drain_quiescent(),
                    reason: reason.clone(),
                })
            }
        }
    }

    fn enqueue(
        &mut self,
        vault: KvVault,
        demand: Demand,
        build: impl FnOnce(&mut Plan<'_, 'a, B>) -> Result<()>,
    ) -> Result<VaultTicket, VaultError> {
        if let Some(e) = self.failure() {
            return Err(e);
        }
        let e = &mut *self.engine;
        let state = e
            .vaults
            .as_mut()
            .ok_or_else(|| VaultError::Rejected("vaults not installed".into()))?;
        let budget = match vault_port(&e.ranks) {
            Ok(budget) => budget,
            Err(err) => {
                let reason = err.to_string();
                let quiescent = e.fail_all_ranks(reason.clone());
                return Err(VaultError::Transport { quiescent, reason });
            }
        };
        let prepare = || -> Result<VaultTicket> {
            ensure!(vault.engine == state.engine, "foreign vault");
            let index = state
                .tickets
                .iter()
                .position(|t| t.serial == 0)
                .context("no free vault ticket")?;
            let pool = state.pools.get(vault.pool).context("unknown vault")?;
            let batch = &mut state.scratch;
            batch.pool = vault.pool;
            batch.demand = demand;
            build(&mut Plan {
                pool,
                batch,
                limit: state.limits.ops_per_ticket,
                ranks: &e.ranks,
                regions: &e.regions,
                device_regions: &e.device_regions,
                dev_slots: &e.region_dev_slots,
                routed: &mut e.routed,
                blocks: &mut state.blocks,
                library: e.mr_cleanup.as_ref().map(|m| m.library),
            })?;
            batch.finish_plan(&state.tickets)?;
            state.serial = state.serial.checked_add(1).context("ticket id overflow")?;
            batch.serial = state.serial;
            batch.started = Instant::now();
            if !demand.store() {
                batch.announce(budget, &e.read_device_ids);
            }
            std::mem::swap(batch, &mut state.tickets[index]);
            Ok(VaultTicket {
                engine: state.engine,
                index,
                serial: state.serial,
            })
        };
        // Nothing is posted until drive. Roll back even partially staged event holds.
        prepare().map_err(|err| {
            state.scratch.clear();
            VaultError::Rejected(err.to_string())
        })
    }

    pub fn seal_pages(
        &mut self,
        vault: KvVault,
        pages: &[VaultPageStore<'_, 'a>],
    ) -> Result<VaultTicket, VaultError> {
        self.enqueue(vault, Demand::Seal, |plan| {
            pages.iter().try_for_each(|p| plan.seal(p))
        })
    }

    pub fn fetch_records(
        &mut self,
        vault: KvVault,
        records: &[VaultRecordFetch<'_>],
    ) -> Result<VaultTicket, VaultError> {
        self.enqueue(vault, Demand::Records, |plan| {
            records.iter().try_for_each(|r| plan.records(r, None))
        })
    }

    /// A leased read must land on the admitted owner, including every split and header.
    pub(crate) fn fetch_owner_records(
        &mut self,
        vault: KvVault,
        record: &VaultRecordFetch<'_>,
        owner: i32,
    ) -> Result<VaultTicket, VaultError> {
        self.enqueue(vault, Demand::Records, |plan| {
            plan.records(record, Some(owner))
        })
    }

    pub fn fetch_pages(
        &mut self,
        vault: KvVault,
        pages: &[VaultPageFetch],
    ) -> Result<VaultTicket, VaultError> {
        self.enqueue(vault, Demand::Restore, |plan| {
            for p in pages {
                plan.hold(p.slot, p.generation)?;
                ensure!(
                    p.dst.bytes as u64 == plan.pool.layout.page().page_bytes,
                    "page destination length mismatch"
                );
                plan.copy(p.slot, p.bank, 0, p.dst, &mut None)?;
            }
            Ok(())
        })
    }

    /// One CQ pass, including when posting is backpressured. The caller arranges
    /// another runtime wake while pending, without waiting on the GPU issuer.
    pub fn drive(&mut self) -> Result<(), VaultError> {
        if let Err(err) = self.engine.poll_all_ranks() {
            if !self.engine.is_terminal() {
                self.engine.fail_all_ranks(err.to_string());
            }
            return Err(self.failure().expect("failed vault drive is terminal"));
        }
        Ok(())
    }

    /// A terminal poll retires the ticket and releases the producer event holds.
    /// A failed ticket never publishes a new sealed generation. Quiescence covers
    /// NIC DMA only. The caller must also retire its source and consumer streams
    /// before recycling slots and quarantine storage on unproven drain.
    pub fn poll_ticket(&mut self, ticket: VaultTicket) -> VaultStatus {
        let failure = self.failure();
        let Some(state) = &mut self.engine.vaults else {
            return VaultStatus::Closed;
        };
        if ticket.engine != state.engine {
            return VaultStatus::Closed;
        }
        let Some(batch) = state.tickets.get_mut(ticket.index) else {
            return VaultStatus::Closed;
        };
        if batch.serial != ticket.serial || batch.serial == 0 {
            return VaultStatus::Closed;
        }
        let status = if let Some(VaultError::Transport { quiescent, reason }) = failure {
            VaultStatus::Failed { quiescent, reason }
        } else if batch.pending() {
            return VaultStatus::Pending;
        } else if batch.demand.store() {
            for &(slot, generation) in &batch.slots {
                state.pools[batch.pool].sealed[slot] = Some(generation);
            }
            VaultStatus::Sealed
        } else {
            VaultStatus::CompleteGpuVisible
        };
        batch.clear();
        status
    }
}

impl Group {
    /// Bound even a single page by the current chain allowance. A partial
    /// fragment advances only after the backend accepts its transfer.
    fn prepare_chain(
        &self,
        ops: &[RoutedOp],
        out: &mut Vec<TransferOp>,
        budget: usize,
        max_chunk: usize,
    ) {
        out.clear();
        let mut left = budget;
        for routed in ops[self.next..self.end].iter().take(REMOTE_ARENA_MAX_CHAIN) {
            if left == 0 {
                break;
            }
            let mut op = routed.op;
            let bytes = (op.bytes as usize).min(left).min(max_chunk);
            if bytes == 0 {
                break;
            }
            op.bytes = bytes as u32;
            out.push(op);
            left -= bytes;
            if op.bytes < routed.op.bytes {
                break;
            }
        }
    }

    /// Saves take one turn per bounded chain. Reads take one credit per
    /// WR and keep a denied suffix queued. No per-chain heap allocation.
    fn acquire(
        &self,
        demand: Demand,
        budget: &Arc<PortBudget>,
        device: i32,
        chain: &mut Vec<TransferOp>,
        inflight: &mut Vec<PendingCredit>,
    ) {
        debug_assert!(self.waiting.is_some());
        let start = inflight.len();
        for op in chain.iter() {
            let credit = if demand.writes() {
                budget.try_write(demand.class(), device, chain.iter().map(|op| op.bytes as usize).sum())
            } else {
                // reserve_vaults checked the physical rank against MAX_SPARK_WORLD.
                budget.try_read(demand.class(), self.rank as u8, device, op.bytes)
            };
            let Some(credit) = credit else { break };
            inflight.push(PendingCredit {
                rank: self.rank,
                id: None,
                credit,
            });
            if demand.writes() {
                break;
            }
        }
        if !demand.writes() {
            chain.truncate(inflight.len() - start);
        }
    }

    fn advance(&mut self, ops: &mut [RoutedOp], chain: &[TransferOp]) -> Result<()> {
        for posted in chain {
            let op = &mut ops[self.next].op;
            if op.bytes == posted.bytes {
                self.next += 1;
            } else {
                op.bytes -= posted.bytes;
                op.remote_offset = op
                    .remote_offset
                    .checked_add(u64::from(posted.bytes))
                    .context("vault cursor overflow")?;
                op.local_offset = op
                    .local_offset
                    .checked_add(u64::from(posted.bytes))
                    .context("landing cursor overflow")?;
            }
        }
        Ok(())
    }
}

impl<B: RemoteArenaBackend> RemoteArenaCopyEngine<'_, B> {
    /// Called after the single all-rank CQ poll and before any prefix refill.
    /// No prefix stream sequence or watermark participates in vault completion.
    pub(super) fn progress_vaults(&mut self) -> Result<bool> {
        let pacing = self.effective_read_pacing();
        let mut outstanding = self.outstanding_read_bytes();
        let mut active = self.active_read_ranks();
        let Some(state) = self.vaults.as_mut() else {
            return Ok(false);
        };
        let budget = Arc::clone(vault_port(&self.ranks)?);
        let mut progress = false;
        for batch in state.tickets.iter_mut().filter(|b| b.pending()) {
            let mut i = 0;
            while i < batch.inflight.len() {
                let pending = &batch.inflight[i];
                let id = pending.id.context("vault transfer failed before posting")?;
                if self.ranks[pending.rank].engine.completed_polled(id)? {
                    batch.inflight.swap_remove(i);
                    progress = true;
                } else {
                    i += 1;
                }
            }
            #[cfg(feature = "dev-gather1519")]
            if matches!(batch.demand, Demand::Command | Demand::Ack) {
                ensure!(
                    batch.started.elapsed() < state.limits.timeout,
                    "gather ticket deadline expired"
                );
                if !batch.pending() {
                    state.gather.as_mut().context("missing gather state")?.advance(batch)?;
                }
            }
            ensure!(
                !batch.pending() || batch.started.elapsed() < state.limits.timeout,
                "KV vault transfer deadline expired"
            );
            if !batch.producers_ready && batch.ready()? {
                batch.announce(&budget, &self.read_device_ids);
            }
        }

        // The port grants class and GPU turns. Rotate among our own tickets
        // and ranks too, so one long stream cannot own every free window.
        let limits = budget.limits();
        let count = state.tickets.len();
        let start = state.next_ticket;
        let mut posted = false;
        for i in (start..count).chain(0..start) {
            let batch = &mut state.tickets[i];
            if !batch.producers_ready || batch.groups.is_empty() {
                continue;
            }
            let mut last_posted = None;
            for (n, group) in batch.groups.iter_mut().enumerate() {
                if batch.inflight.len() == state.limits.ops_per_ticket {
                    break;
                }
                let rank = &mut self.ranks[group.rank].engine;
                let idle = rank.outstanding_read_bytes() == 0;
                let opcode = if batch.demand.writes() {
                    // Leave backpressure in the ticket, ahead of the rank SQ.
                    // A queued prefix save must not accumulate more vault chains.
                    if rank.pending_ops_len() != 0 {
                        continue;
                    }
                    #[cfg(feature = "dev-gather1519")]
                    if batch.demand == Demand::Command && rank.in_flight_wrs() != 0 {
                        // The descriptor payload and ready sequence must fit on
                        // one idle RC QP. Admission checked both window limits.
                        continue;
                    }
                    let available = rank.config().max_inflight_write_bytes.map_or(
                        MAX_SAVE_CHAIN_BYTES,
                        |cap| {
                            cap.saturating_sub(rank.in_flight_write_bytes())
                                .min(MAX_SAVE_CHAIN_BYTES)
                        },
                    );
                    group.prepare_chain(&batch.ops, &mut state.chain, available, usize::MAX);
                    #[cfg(feature = "dev-gather1519")]
                    if batch.demand == Demand::Command {
                        ensure!(state.chain.len() == 2, "split gather command");
                    }
                    RemoteArenaOpcode::Write
                } else {
                    if (outstanding > 0 && self.active_read_dev_slot != Some(group.dev))
                        || active > pacing.max_concurrent_read_ranks
                        || (idle && active == pacing.max_concurrent_read_ranks)
                        || outstanding >= pacing.max_inflight_read_bytes
                    {
                        continue;
                    }
                    group.prepare_chain(
                        &batch.ops,
                        &mut state.chain,
                        (pacing.max_inflight_read_bytes - outstanding).min(limits.read_bytes),
                        pacing.max_read_chunk_bytes.min(limits.chunk_bytes),
                    );
                    #[cfg(feature = "dev-gather1519")]
                    if batch.demand == Demand::Ack && state.chain.first().is_none_or(|op| op.bytes != 4) {
                        continue;
                    }
                    state
                        .chain
                        .truncate(state.limits.ops_per_ticket - batch.inflight.len());
                    RemoteArenaOpcode::Read
                };
                let start = batch.inflight.len();
                group.acquire(
                    batch.demand,
                    &budget,
                    self.read_device_ids[group.dev],
                    &mut state.chain,
                    &mut batch.inflight,
                );
                if batch.inflight.len() == start {
                    continue;
                }
                let id = rank.submit_slice(opcode, &state.chain, None)?;
                for pending in &mut batch.inflight[start..] {
                    pending.id = Some(id);
                }
                if !batch.demand.writes() {
                    self.active_read_dev_slot = Some(group.dev);
                    outstanding += state
                        .chain
                        .iter()
                        .map(|op| op.bytes as usize)
                        .sum::<usize>();
                    active += usize::from(idle);
                }
                group.advance(&mut batch.ops, &state.chain)?;
                last_posted = Some(n);
                if !posted {
                    state.next_ticket = (i + 1) % count;
                    posted = true;
                }
            }
            if let Some(n) = last_posted {
                batch.groups.rotate_left(n + 1);
                batch.groups.retain(|g| g.next < g.end);
            }
        }
        progress |= posted;
        Ok(progress)
    }
}

#[cfg(test)]
mod tests;
