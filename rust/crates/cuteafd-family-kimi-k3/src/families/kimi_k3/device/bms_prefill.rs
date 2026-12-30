//! Private ContextSplit prefill, batched decode and verify on the two admitted rank streams.
use super::*;
use super::super::{bms::{ContextUnit as Plan, ContextWriter, ParityBinding, RankUnit, WriterInputs, WriterProjection},
    mla::CacheBank};
use crate::shared::{memory::{BmsOwner, device::Event}, prefill_pipeline::Unit};
use cuteafd_ffi::{KimiMlaBatch as Batch, programs::Scalar};
use cuteafd_loader_kimi_k3::families::kimi_k3::bms::KimiBmsOwners;
use std::cell::RefCell;

struct Rank<'a> {
    writer: ContextWriter<'a>,
    cache: Rc<CacheBank<'a>>,
    plan: KimiBmsOwners,
    metadata: Allocation<'a>,
    launch: Allocation<'a>,
    list: Allocation<'a>,
    provisional: Allocation<'a>,
}

struct Publication<'a> { sealed: [Event<'a>; 2], published: [Event<'a>; 2] }

/// Execution drains both retained streams before retiring the pair.
pub(in crate::families::kimi_k3) struct Pair<'a> {
    ranks: [Rank<'a>; 2],
    events: RefCell<Publication<'a>>,
}

pub(in crate::families::kimi_k3) fn metadata(plan: &KimiBmsOwners, bank: usize, unit: &RankUnit, destination: &mut [u8]) -> Result<()> {
    metadata_at(plan, bank, unit, destination, 0)
}

pub(in crate::families::kimi_k3) fn metadata_at(plan: &KimiBmsOwners, bank: usize, unit: &RankUnit, destination: &mut [u8],
    first_row: usize) -> Result<()> {
    let mut write = |key: &str, bytes: &[u8]| -> Result<()> {
        if bytes.is_empty() { return Ok(()); }
        let region = plan.metadata.view(&format!("{key}.{bank}")).context("Kimi BMS metadata bank")?;
        ensure!(first_row * 4 + bytes.len() <= region.bytes(), "Kimi BMS upload exceeds {key}");
        let first = region.offset() + first_row * 4;
        destination.get_mut(first..first+bytes.len())
            .context("Kimi BMS upload exceeds backing")?.copy_from_slice(bytes);
        Ok(())
    };
    write("staging_slots", &unit.staging_slots.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?;
    for (phase, copies) in [("before", &unit.commit_before), ("after", &unit.commit_after)] {
        let [logical, physical] = RankUnit::commit_metadata(copies);
        write(&format!("commit.{phase}.logical"), &logical)?;
        write(&format!("commit.{phase}.physical"), &physical)?;
    }
    Ok(())
}

impl<'a> Pair<'a> {
    pub(in crate::families::kimi_k3) fn bind(local: &[LocalLane<'a>], bindings: [ParityBinding<'a>; 2],
        plans: [KimiBmsOwners; 2]) -> Result<Self> {
        ensure!(local.len() == 2 && plans[0].layout == plans[1].layout && plans[0].layout.is_bms()
            && Rc::ptr_eq(&local[0].context.as_ref().context("Kimi BMS context")?.0,
                &local[1].context.as_ref().context("Kimi BMS context")?.0), "Kimi BMS requires one parity context");
        let bind = |rank: usize, binding: ParityBinding<'a>, plan: KimiBmsOwners| -> Result<_> {
            let l = &local[rank];
            ensure!(l.rank == rank && l.lane_index == 0 && l.decode_rows() <= 64 && l.graphs.is_none()
                && l.mla.parity() && l.mla.format() == plan.layout && plan.rank == rank
                && plan.metadata_banks == l.lane.layout.metadata_banks()
                && plan.launch_rows.rows == l.lane.layout.unit
                && l.programs.dsa.is_some() == binding.sparse(), "Kimi BMS lane differs from owner");
            ensure!(KimiBmsOwners::new(plan.layout, rank, plan.layers.clone(), l.kda.slots(),
                plan.marks, l.decode_rows(), l.lane.layout.unit, plan.metadata_banks, true)?.as_ref() == Some(&plan),
                "Kimi BMS metadata plan differs from admission");
            let device = l.stream().device;
            let launch = Allocation::bms(device, BmsOwner::LaunchRows, plan.launch_rows.bytes()? as usize,
                Tag::workspace("kimi/bms-launch-rows"))?;
            let provisional = Allocation::new(device, plan.provisional_bytes()?,
                Tag::workspace("kimi/bms-provisional-pages"))?;
            let list = Allocation::bms(device, BmsOwner::SealList, plan.seals.bytes()? as usize,
                Tag::kv("kimi/bms-seal-list"))?;
            let metadata = Allocation::bms(device, BmsOwner::StagingSlots, plan.metadata.bytes(),
                Tag::workspace("kimi/bms-staging-slots"))?;
            // SAFETY: the staging arena is fixed to this retained compute stream.
            device.run(|| unsafe { device.library.reserve_h2d_ordered(metadata.buffer, l.stream().raw) })?;
            // SAFETY: execution owns the allocations and retained bank through both stream drains.
            let writer = unsafe { l.mla.bind_bms_writer(0, binding, &plan, launch.buffer, list.buffer)? };
            Ok(Rank { writer, cache: l.mla.clone(), plan, metadata, launch, list, provisional })
        };
        let [a,b] = bindings;
        let [left,right] = plans;
        let events = || -> Result<_> { Ok([Event::new(local[0].stream().device)?, Event::new(local[1].stream().device)?]) };
        let pair = Self { ranks: [bind(0,a,left)?, bind(1,b,right)?],
            events: RefCell::new(Publication { sealed: events()?, published: events()? }) };
        pair.reconcile(local)?;
        Ok(pair)
    }

    /// Compare the solver's checked owner inventory with retained CUDA
    /// requests and both ordered pinned uploads, before admitting any rows.
    fn reconcile(&self, local: &[LocalLane<'a>]) -> Result<()> {
        use crate::shared::memory::receipts::Census;
        use cuteafd_ffi::memory_ledger::{allocations, Space};
        use cuteafd_loader_placement::placement::planner::{CoordinatorDevices, Location, PhaseOrder, Receipt};
        let physical = [local[0].stream().device.id, local[1].stream().device.id];
        let devices = CoordinatorDevices::new(&physical)?;
        let records = allocations();
        let mut census = Census::default();
        for (rank, live) in self.ranks.iter().enumerate() {
            let stream = local[rank].stream();
            let open = live.cache.open.as_ref().context("Kimi BMS staging absent")?;
            let mut expected = live.plan.allocations()?;
            let mut observe = |id: String, address: usize, bytes: usize, location: Location, space, device| -> Result<()> {
                let index = expected.iter().position(|a| a.id == id).context("Kimi BMS unplanned owner")?;
                let allocation = expected.swap_remove(index);
                let mut matches = records.iter().filter(|r| r.address == address && r.key.space == space
                    && r.key.device == device);
                let record = matches.next().with_context(|| format!("Kimi BMS untracked {id}"))?;
                ensure!(matches.next().is_none() && allocation.location == location && record.bytes == bytes
                    && allocation.bytes == bytes as u64 && record.key.tag.kind.category() == allocation.category,
                    "Kimi BMS measured owner differs from plan: {id}");
                if space == Space::Device && BmsOwner::named(&allocation.group).is_some() {
                    ensure!(record.key.owner == Some(allocation.group.as_str()), "Kimi BMS ledger owner differs: {id}");
                }
                census.receipts.push(Receipt { allocation, address: address as u64 });
                Ok(())
            };
            let mut device = |id, owner: &Allocation<'_>| {
                let b = owner.raw_buffer();
                observe(id, b.ptr as usize, b.bytes, devices.location(b.device_id)?, Space::Device, b.device_id)
            };
            device(format!("kimi_k3.cache.{rank}.bms_staging"), &open.slots)?;
            if let Some(marks) = &open.marks {
                device(format!("kimi_k3.cache.{rank}.bms_marks"), marks)?;
            }
            device(format!("kimi_k3.bms.{rank}.launch_rows"), &live.launch)?;
            device(format!("kimi_k3.bms.{rank}.provisional"), &live.provisional)?;
            device(format!("kimi_k3.bms.{rank}.seal_list"), &live.list)?;
            device(live.plan.metadata.id().to_owned(), &live.metadata)?;
            for (id, dst) in [(format!("kimi_k3.bms.{rank}.seal_list.upload"), live.list.buffer),
                (live.plan.uploads.id().to_owned(), live.metadata.buffer)] {
                let b = stream.device.library.ordered_h2d_staging_buffer(dst, stream.raw)?
                    .context("Kimi BMS missing ordered upload backing")?;
                observe(id, b.ptr as usize, b.bytes, Location::PINNED, Space::Pinned, -1)?;
            }
            ensure!(expected.is_empty(), "Kimi BMS missing planned owner");
        }
        census.normalize(PhaseOrder::DRAFT_THEN_TARGET)?;
        ensure!(census.receipts.iter().all(|r| r.allocation.view.is_none()), "Kimi BMS owner alias");
        tracing::info!(owners = census.receipts.len(), bytes = census.receipts.iter()
            .map(|r| r.allocation.bytes).sum::<u64>(), "Kimi paired BMS allocation receipts reconciled");
        Ok(())
    }

    pub(in crate::families::kimi_k3) fn stage(&self, local: &[LocalLane<'a>], sequence: &SequenceRows<'_>,
        pool: &cuteafd_engine::prefix::RefPagePool, units: &[Unit], waves: usize, layers: usize) -> Result<Vec<Plan>> {
        let owners = self.ranks.each_ref().map(|r| &r.plan);
        let plans = Plan::plan_call(owners[0].layout, owners, sequence, pool, waves, layers)?;
        ensure!(local.len() == 2 && plans.iter().map(|p| &p.0).eq(units)
            && units.iter().enumerate().all(|(index, unit)| index == unit.index),
            "Kimi BMS scheduler differs from page-aware call");
        let plans = plans.into_iter().map(|p| p.1).collect::<Vec<_>>();
        self.upload(local, &plans, false)?;
        Ok(plans)
    }

    pub(in crate::families::kimi_k3) fn stage_decode(&self, local: &[LocalLane<'a>],
        sequences: &[SequenceRows<'_>], pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Vec<Plan>> {
        let owners = self.ranks.each_ref().map(|r| &r.plan);
        let plans = sequences.iter().map(|sequence| {
            ensure!((1..=cuteafd_core::max_verify_drafts(sequence.start) + 1).contains(&sequence.rows),
                "Kimi BMS packed member crosses a seal boundary");
            let end = sequence.start.checked_add(sequence.rows).context("Kimi BMS decode position")?;
            Plan::plan(owners[0].layout, owners, sequence.slot, sequence.pages, pool, sequence.start..end, end)
        }).collect::<Result<Vec<_>>>()?;
        self.upload(local, &plans, true)?;
        Ok(plans)
    }

    fn upload(&self, local: &[LocalLane<'a>], plans: &[Plan], packed: bool) -> Result<()> {
        ensure!(local.len() == 2, "Kimi BMS lane count");
        for (i, rank) in self.ranks.iter().enumerate() {
            let lane = &local[i];
            ensure!(lane.rank == i && Rc::ptr_eq(&lane.mla, &rank.cache), "Kimi BMS cache owner changed");
            rank.cache.check_reader(0, lane.stream())?;
            let mut bytes = vec![0; rank.plan.metadata.bytes()];
            let mut first = 0;
            for (index, plan) in plans.iter().enumerate() {
                if packed {
                    let unit = plan.rank(i)?;
                    ensure!(unit.staging_slots.len() == plan.rows().len() && unit.commit_before.is_empty()
                        && unit.commit_after.len() <= 1, "Kimi BMS packed metadata shape");
                    metadata_at(&rank.plan, 0, unit, &mut bytes, first)?;
                    first += plan.rows().len();
                } else {
                    metadata(&rank.plan, index, plan.rank(i)?, &mut bytes)?;
                }
            }
            let stream = lane.stream();
            // SAFETY: one ordered upload per rank, all tables remain immutable across layers.
            stream.device.run(|| unsafe { stream.device.library.copy_h2d_reserved(
                rank.metadata.buffer, &bytes, stream.raw) })?;
        }
        Ok(())
    }

    pub(in crate::families::kimi_k3) fn layer(&self, local: &[LocalLane<'a>], layer: usize, rows: usize,
        plans: &[Plan], speculative: bool, member: Option<usize>) -> Result<()> {
        let bank = local[0].lane.metadata_bank;
        let plan = plans.get(member.unwrap_or(bank)).context("Kimi BMS layer outside staged call")?;
        let first_row = if member.is_some() {
            let span = local[0].lane.window.as_ref().context("Kimi BMS packed row window")?;
            ensure!(bank == 1 && (speculative || rows == 1) && span.len() == rows && span.end <= PAGE
                && local[1].lane.window.as_ref() == Some(span), "Kimi BMS packed attention row span");
            Some(span.start)
        } else { None };
        ensure!(plan.rows().len() == rows && local.iter().all(|l| l.lane.metadata_bank == bank
            && l.active_step_header().is_none() && l.cfg.attention.get(layer) == Some(&KimiAttention::Mla))
            && local[0].native_attention(layer)? == local[1].native_attention(layer)?,
            "Kimi BMS projected layer differs between ranks");
        let batches = [local[0].gathered_batch(layer, rows)?, local[1].gathered_batch(layer, rows)?];
        let streams = [local[0].stream().as_ref(), local[1].stream().as_ref()];
        let build = |r: usize| streams[r].device.run(|| self.ranks[r].prepare(&local[r], layer, batches[r], plan, first_row));
        let inputs = [build(0)?, build(1)?];
        let writers = self.ranks.each_ref().map(|r| &r.writer);
        let mut events = self.events.try_borrow_mut()?;
        let Publication { sealed, published } = &mut *events;
        // SAFETY: both producer streams joined prior owner commits before gather.
        // The retained banks, events and per-unit tables survive queued consumers.
        unsafe { plan.execute_layer(layer, writers, streams, inputs, sealed, published, speculative, |r| {
            // The callback is called in rank order after both writers publish.
            // Both index producers and both sends must precede the first merge.
            if r == 0 {
                for i in 0..2 { local[i].finish_bms_projection(layer, batches[i])?; }
                if local[0].programs.dsa.is_some() {
                    for first in (0..rows).step_by(64) {
                        for merge in [false,true] { for lane in local {
                            lane.context_dsa_chunk(layer, first, (rows-first).min(64), merge)?;
                        }}
                    }
                }
            }
            self.ranks[r].read(&local[r], batches[r])?;
            local[r].mla_output(layer, batches[r])
        }) }?;
        if speculative {
            // Later MLA layers reuse gathered scratch. Retain only proposed
            // records, in layer order, on the parity owner's producer stream.
            let logical = plan.rows().start / PAGE;
            let owner = logical % 2;
            let rank = &self.ranks[owner];
            let dst = rank.proposed(layer, first_row.unwrap_or(0), rows)?;
            let offset = logical * rank.plan.layout.page_bytes(64, PAGE)
                + plan.rows().start % PAGE * rank.plan.layout.record_bytes();
            let src = view(inputs[owner].gathered, offset, dst.bytes)?;
            let stream = streams[owner];
            // SAFETY: the pair and lane retain non-overlapping device storage
            // through drain. A pending verify excludes any subsequent step.
            stream.device.run(|| unsafe { stream.device.library.copy_d2d_async(dst, src, dst.bytes, stream.raw) })?;
        }
        Ok(())
    }

    /// Called after provisional identity, page table and keep validation.
    /// Cancellation leaves only scratch and out-of-frontier staging/index rows,
    /// which the next writer overwrites before any reader can observe them.
    pub(in crate::families::kimi_k3) fn commit(&self, local: &[LocalLane<'a>],
        accepted: &[super::super::state::Accepted<'_>]) -> Result<()> {
        let mut seals = [Vec::new(), Vec::new()];
        let mut copies = [Vec::new(), Vec::new()];
        // Plan all retained spans before changing either compact bank. Never
        // renumber first_row after cancellation or a discarded selection.
        for sequence in accepted {
            let Some(keep) = sequence.kept else { continue; };
            let start = sequence.start;
            let logical = start / PAGE;
            let placement = sequence.placement;
            let page = *placement.units.get(logical).context("Kimi BMS commit page")?;
            let owner = logical % 2;
            let rank = &self.ranks[owner];
            ensure!(rank.cache.owns_page(page) && (1..=sequence.rows.len()).contains(&keep)
                && sequence.rows.len() <= cuteafd_core::max_verify_drafts(start) + 1
                && placement.len == start + keep, "Kimi BMS commit outside provisional page");
            seals[owner].extend(crate::shared::bms_seal::commit_seals(i32::try_from(placement.slot)?,
                &placement.units, PAGE, start, placement.len)?);
            rank.cache.check_reader(0, local[owner].stream())?;
            let offset = start % PAGE * rank.plan.layout.record_bytes();
            for &layer in &rank.plan.layers {
                let src = rank.proposed(layer, sequence.first_row, keep)?;
                let full = rank.cache.page(layer, page as usize, PAGE)?;
                let dst = view(full, offset, src.bytes)?;
                let end = offset + src.bytes;
                copies[owner].push((src, dst, view(full, end, full.bytes - end)?));
            }
        }
        for (owner, rank) in self.ranks.iter().enumerate() {
            let stream = local[owner].stream();
            stream.device.run(|| {
                for &(src, dst, tail) in &copies[owner] {
                    // SAFETY: same retained stream as the writer, disjoint
                    // private pages, checked record spans and open headers.
                    unsafe {
                        stream.device.library.copy_d2d_async(dst, src, src.bytes, stream.raw)?;
                        stream.device.library.cuda_zero_bytes_async(tail, tail.bytes, stream.raw)?;
                    }
                }
                Ok(())
            })?;
            rank.writer.seal_commit(&seals[owner])?;
        }
        Ok(())
    }
}

const PAGE: usize = cuteafd_core::KV_BMS_SEAL_ROWS;

impl Rank<'_> {
    fn proposed(&self, layer: usize, first: usize, rows: usize) -> Result<CuteafdDeviceBuffer> {
        let ordinal = self.plan.layer_ordinal(layer).context("Kimi BMS provisional layer")?;
        ensure!(first < PAGE && (1..=PAGE - first).contains(&rows), "Kimi BMS provisional batch rows");
        let record = self.plan.layout.record_bytes();
        view(self.provisional.buffer, (ordinal * PAGE + first) * record, rows * record)
    }

    fn prepare(&self, lane: &LocalLane<'_>, layer: usize, b: Batch, plan: &Plan, first_row: Option<usize>) -> Result<WriterInputs> {
        let stream = lane.stream();
        let bank = lane.lane.metadata_bank;
        let ctx = &lane.context.as_ref().context("Kimi BMS context")?.0;
        let owner = &ctx.ranks[lane.rank];
        let unit = lane.context_units[bank].context("Kimi BMS gather metadata")?;
        let stride = self.plan.layout.page_bytes(64,64);
        let span = plan.rows();
        ensure!(b.cache.bytes == b.cache_pages*stride && span.end <= lane.max_context()
            && unit.shards.iter().sum::<usize>() == span.start.div_ceil(64)
            && lane.layer(layer)?.attention == crate::shared::placement::layers::AttentionShare::Split,
            "Kimi BMS gathered geometry or projection share");
        // A resumed tail is copied from its owner by execute_layer. Gather
        // only full history pages and clear every new page's stale headers.
        for rank in 0..2 {
            let pages = (span.start / 64 + 1 - rank) / 2;
            if pages == 0 { continue; }
            ensure!(pages <= unit.shards[rank], "Kimi BMS history exceeds parity table");
            let table = view(owner.metadata("gather tables", bank)?, rank*owner.compact_width()*4, pages*4)?;
            let pool = ctx.cache(rank, layer)?;
            // SAFETY: metadata is the validated parity prefix and the context retains both banks.
            unsafe { self.writer.gather().launch(&[pool.ptr,table.ptr,b.cache.ptr],
                &[Scalar::I32((pages*64) as i32),Scalar::I32(2),Scalar::I32(rank as i32)],stream.raw)?; }
        }
        let first = span.start.div_ceil(64);
        if first < span.end.div_ceil(64) {
            let new = view(b.cache, first*stride, (span.end.div_ceil(64)-first)*stride)?;
            // SAFETY: only untouched logical pages of this private rank's staging slot.
            unsafe { stream.device.library.cuda_zero_bytes_async(new,new.bytes,stream.raw)?; }
        }
        let weights = lane.layer(layer)?;
        let projection = if lane.native_attention(layer)? {
            let q_a = lane.buffer("K6 q_a")?;
            let kv_a = lane.buffer("K6 kv_a")?;
            let kv_stride = if let Some(kv) = weights.native.get("mla.kv_a") { kv.layout.shape[0] }
                else { weights.core("mla.kv_a")?.shape[0] };
            lane.compact_projection(layer, "mla.q_a", b.rows, b.x, q_a)?;
            lane.compact_projection(layer, "mla.kv_a", b.rows, b.x, kv_a)?;
            WriterProjection::Split { q_a, kv_a, kv_stride, scratch:
                if lane.lane.layout.operands.contains_key("K6 MLA scratch") {
                    lane.buffer("K6 MLA scratch")?
                } else { b.producer_scratch } }
        } else {
            lane.programs.mla[0].extend.bms_projection(weights.mla()?, b, stream.raw, false)?;
            WriterProjection::Packed(b.producer_scratch)
        };
        // Packed BMS tables are immutable slices of bank zero. Only the
        // lane's gathered attention metadata rotates through bank one.
        let table_bank = if first_row.is_some() { 0 } else { bank };
        let operand = |name: &str| -> Result<_> {
            let region = self.plan.metadata.view(&format!("{name}.{table_bank}")).context("Kimi BMS metadata")?;
            view(self.metadata.buffer, region.offset(), region.bytes())
        };
        let selected = |name: &str, count: usize| -> Result<_> {
            let table = operand(name)?;
            match first_row {
                Some(first) => view(table, first * 4, count * 4),
                None => Ok(table),
            }
        };
        Ok(WriterInputs { projection, q_norm: weights.buffer("mla.q_norm")?, kv_norm: weights.buffer("mla.kv_norm")?,
            slots: b.slots, q_resid: b.q_resid, gathered: b.cache, staging_slots: selected("staging_slots", b.rows)?,
            before: [operand("commit.before.logical")?, operand("commit.before.physical")?],
            after: [selected("commit.after.logical", 1)?, selected("commit.after.physical", 1)?] })
    }

    fn read(&self, lane: &LocalLane<'_>, b: Batch) -> Result<()> {
        let stream = lane.stream();
        let reader = self.writer.reader();
        let (table, lengths, offsets, requests, width, splits) = if lane.programs.dsa.is_some() {
            let owner = &lane.context.as_ref().context("Kimi BMS context")?.0.ranks[lane.rank];
            (owner.buffer("DSA merged indices")?, owner.metadata("DSA merged lengths", lane.lane.metadata_bank)?,
                lane.buffer("DSA query offsets")?, b.rows, 2048, 16)
        } else { (b.page_table, b.lengths, b.query_offsets, 1, b.page_table_width, 1) };
        let scratch = usize::try_from(*reader.spec().scratch.get("scratch")
            .context("Kimi BMS H48 reader missing scratch extent")?)?;
        let operands = [(b.query,b.rows*48*576*2),(b.cache,b.cache_pages*self.plan.layout.page_bytes(64,64)),
            (table,requests*width*4),(lengths,requests*4),(offsets,(requests+1)*4),
            (b.attention,b.rows*48*512*2),(b.lse,b.rows*48*4),(b.attention_scratch,scratch)];
        cuteafd_ffi::KimiBmsDenseContract::validate_gathered_reader(&operands, stream.device.id)?;
        // SAFETY: canonical candidate validates reader geometry. Gathered
        // pages and selected indices are published on this exact stream.
        stream.device.run(|| unsafe { reader.launch(&operands.map(|(buf,_)|buf.ptr),
            &[Scalar::I32(b.rows as i32),Scalar::I32(requests as i32),Scalar::I64(width as i64),
              Scalar::I32(splits)],stream.raw) })
    }
}

impl LocalLane<'_> {
    fn finish_bms_projection(&self, layer: usize, b: Batch) -> Result<()> {
        let weights = self.layer(layer)?;
        let stream = self.stream();
        stream.device.run(|| {
            if self.native_attention(layer)? {
                let q_b = self.buffer("K6 q_b")?;
                self.compact_projection(layer, "mla.q_b", b.rows, b.q_resid, q_b)?;
                self.mla_split(layer,b.rows)?.query(b.rows,q_b,weights.buffer("mla.uk")?,b.query,stream.raw)?;
            } else {
                self.programs.mla[0].extend.bms_projection(weights.mla()?, b, stream.raw, true)?;
            }
            if self.programs.dsa.is_some() { self.context_dsa_produce_gathered(layer,b)?; }
            Ok(())
        })
    }
}
