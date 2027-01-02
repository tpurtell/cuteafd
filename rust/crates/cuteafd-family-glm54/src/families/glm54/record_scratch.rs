//! Owner-local Spark miss staging. No decode policy selects this path.
use super::{engine::Engine, owners::Owner, prefix::Prefix, startup::Planned};
use crate::shared::{
    kv_paging::{
        records::{RecordScratch, RecordSelection},
        tx::StoreLegSpec,
        ConsumerEventId, KvPagingError, KvTierRuntime,
    },
    memory::{
        device::{Allocation, Device},
        Tag,
    },
    prefix::{view, HostCopyEngine},
};
use anyhow::{ensure, Context, Result};
use cuteafd_engine::prefix::PrefixCache;
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_loader_glm54::families::glm54::{placement::RecordScratchPlan, window::PAGE_ROWS};
use cuteafd_loader_placement::placement::planner::Location;
use std::{cell::RefCell, rc::Rc};

pub(super) struct MissScratch<'a> {
    pub allocation: Rc<Allocation<'a>>,
    plan: RecordScratchPlan,
    staging: RefCell<RecordScratch>,
}

impl<'a> MissScratch<'a> {
    // Prefix emits history banks before indexer keys. The parity pool
    // and a single card both have one logical records component.
    pub(super) const COMPONENT: StoreLegSpec = StoreLegSpec {
        vault_id: 0,
        owner_rank: 0,
        format_tag: 1,
        subpage_rows: PAGE_ROWS as u16,
    };

    pub(super) fn new(device: Device<'a>, plan: &RecordScratchPlan) -> Result<Rc<Self>> {
        ensure!(
            plan.page.bms.is_none(),
            "Spark record mapper lacks native BMS headers"
        );
        let allocation = Rc::new(Allocation::dmabuf_exportable_exact_raw(
            device,
            plan.logical,
            plan.raw,
            Tag::workspace("glm54/miss-scratch"),
        )?);
        ensure!(
            allocation.raw_buffer().bytes == plan.raw,
            "Spark scratch allocation mismatch"
        );
        let range = DeviceRange {
            addr: allocation.buffer.ptr as u64,
            bytes: plan.staging,
        };
        let staging = RefCell::new(RecordScratch::new(
            device.id,
            Self::COMPONENT,
            plan.page,
            range,
            plan.capacity,
        ));
        Ok(Rc::new(Self {
            allocation,
            plan: plan.clone(),
            staging,
        }))
    }

    pub(super) fn owner(&self, rank: usize) -> Owner {
        Owner::device(RecordScratchPlan::id(rank), self.allocation.raw_buffer())
    }
}

impl Planned {
    pub(super) fn provision_record_scratch<'a>(
        &self,
        mut engine: Engine<'a>,
    ) -> Result<Engine<'a>> {
        let Some(plan) = self.inputs.record_scratch() else {
            return Ok(engine);
        };
        self.inputs.check_record_scratch()?;
        ensure!(
            self.spark_kv_plan.is_some()
                && *plan == RecordScratchPlan::new(&engine.cfg, self.launch.shape.decode_rows)?,
            "Spark scratch launch changed after planning"
        );
        for (rank, gpu) in engine.gpus.iter_mut().enumerate() {
            let id = RecordScratchPlan::id(rank);
            ensure!(
                self.admitted
                    .solved
                    .facts
                    .allocations
                    .iter()
                    .any(|a| a.id == id
                        && a.bytes == plan.raw as u64
                        && a.location == Location::coordinator(rank as u8)
                        && a.view.is_none()),
                "{id} was not admitted"
            );
            gpu.cache.miss = Some(MissScratch::new(gpu.stream.device, plan)?);
        }
        Ok(engine)
    }
}

impl<'a> Prefix<'a> {
    /// Materialize one native history span in selection order, duplicates included.
    /// This is private scratch, never a published cache page. Keep the step pinned
    /// through the last consumer before reusing an aliased bank. On error or
    /// cancellation the caller still guards selector D2H and retires the step,
    /// and the scheduler drains outstanding transport tickets.
    pub async fn fetch_history_records<'s>(
        &self,
        tier: &mut KvTierRuntime<'a, HostCopyEngine<'a>, ()>,
        cache: &mut PrefixCache<HostCopyEngine<'a>, ()>,
        gpu: usize,
        bank: usize,
        snapshot: u64,
        consumer: ConsumerEventId,
        mut discover: impl FnMut() -> Result<Option<&'s [RecordSelection<'s>]>, KvPagingError>,
    ) -> Result<Option<DeviceRange>> {
        let miss = self
            .caches
            .get(gpu)
            .and_then(|c| c.miss.as_ref())
            .context("no admitted Spark miss scratch for owner")?;
        let offset = miss
            .plan
            .bank_offset(bank)
            .context("unknown history bank")?;
        let stream = self.readers.get(gpu).context("missing history reader")?;
        let allocation = &miss.allocation;
        ensure!(
            stream.device.id == allocation.device.id
                && std::ptr::eq(stream.device.library, allocation.device.library),
            "history stream does not own Spark scratch"
        );
        let destination = view(allocation.buffer, offset, miss.plan.bank_bytes)?;
        let mut staging = miss
            .staging
            .try_borrow_mut()
            .context("Spark staging already borrowed")?;
        let compact = tier
            .fetch_step_records(cache, self, snapshot, consumer, &mut staging, || {
                let batch = discover()?;
                // Vault rank zero covers both halves. The sequence's logical
                // page parity still selects the only valid destination GPU.
                if batch.is_some_and(|sel| {
                    sel.iter().any(|s| {
                        s.bank as usize != bank || s.logical_unit % self.caches.len() != gpu
                    })
                }) {
                    return Err(KvPagingError::Rejected(
                        "wrong history bank or owner".into(),
                    ));
                }
                Ok(batch)
            })
            .await?;
        let Some(compact) = compact else {
            return Ok(None);
        };
        // Without BMS headers the wire order already is native row order.
        // Only copy the live prefix, even when this slot held a longer batch.
        let src = view(allocation.buffer, 0, compact.bytes)?;
        let dst = view(destination, 0, compact.bytes)?;
        ensure!(
            compact.addr == src.ptr as u64
                && compact.bytes <= miss.plan.staging
                && miss.plan.staging <= offset,
            "invalid history staging extent"
        );
        // A failed enqueue may still have submitted work. Stream::wait guards
        // cancellation itself and always waits for completion, even in a chain.
        let mut issue = stream.cancellation_guard("Spark history copy");
        stream.device.run(|| {
            // SAFETY: disjoint views of this stream owner's allocation. The
            // pinned step excludes staging reuse through completion or drain.
            unsafe {
                stream
                    .device
                    .library
                    .copy_d2d_async(dst, src, src.bytes, stream.raw)
            }
        })?;
        issue.complete = true;
        stream.wait().await?;
        Ok(Some(DeviceRange {
            addr: dst.ptr as u64,
            bytes: dst.bytes,
        }))
    }
}
