//! Per-lane stream bindings for the shared layer executor. The shared peer and
//! hop protocols own publication order; events join the exact lane's producers
//! and consumers to their admitted exchange streams.
use crate::shared::{
    memory::device::{Event, Stream},
    peer_split::{attention::LayerProtocol, hop::{HopLink, HopTicket}, PeerExchange},
};
use cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiAttention;
use anyhow::{ensure, Context, Result};
use cuteafd_loader_placement::{placement::FfnMode, placement::Hop, placement::HopPoint, placement::LayerExecutionPlan, placement::LayerMode};
use cuteafd_ffi::CuteafdDeviceBuffer;
use crate::shared::peer_split::attention::{AttentionStateOwners, LayerKernels, PipelineKernels};
use super::{block::MixSite, device::{CoreMeet, CorePartial, CoreShape, LocalLane}, spark::RoutedLane};
use crate::shared::experts::rtx::{ExpertInput, PartialDtype, PartialLayout, Routes, RtxExpertLayer, RtxShard, combine::TokenOwnerReduce, pair::SubmissionScope};
use std::{cell::{Cell, RefCell}, ffi::c_void, rc::Rc};

/// Only these two lane bindings are needed to create the layer executor.
pub(super) trait AttentionRank<'a> {
    fn compute_stream(&self) -> &Rc<Stream<'a>>;
    fn resident(&self, layer: usize) -> Result<(bool, bool, Option<bool>)>;
}

impl<'a> AttentionRank<'a> for LocalLane<'a> {
    fn compute_stream(&self) -> &Rc<Stream<'a>> { self.stream() }
    fn resident(&self, layer: usize) -> Result<(bool, bool, Option<bool>)> { self.attention_resident(layer) }
}

pub(super) type LocalExpert<'a> = Box<dyn RtxExpertLayer + 'a>;

fn require_token_sum(expert: &dyn RtxExpertLayer, rows: usize) -> Result<()> {
    ensure!(expert.uses_fp8_input() && expert.partial() == PartialDtype::F32
        && expert.partial_layout(rows)? == PartialLayout::Tokens,
        "Kimi RTX experts require latent FP8 K32 input and final FP32 token sums");
    Ok(())
}

#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct ResidentAttention {
    weights: Vec<u8>,
    kv: Vec<u8>,
    indexer: Option<Vec<u8>>,
}

impl ResidentAttention {
    pub(super) fn bind(plan: &LayerExecutionPlan, layer: usize,
        ranks: impl IntoIterator<Item = Result<(bool, bool, Option<bool>)>>) -> Result<Self> {
        let mut owners = Self::default();
        for (rank, resident) in ranks.into_iter().enumerate() {
            let rank = u8::try_from(rank).context("Kimi resident rank index overflow")?;
            let (weights, kv, indexer) = resident?;
            if weights { owners.weights.push(rank); }
            if kv { owners.kv.push(rank); }
            if rank == 0 { owners.indexer = indexer.map(|_| Vec::new()); }
            match (&mut owners.indexer, indexer) {
                (Some(ranks), Some(true)) => ranks.push(rank),
                (Some(_), Some(false)) | (None, None) => {},
                _ => anyhow::bail!("Kimi layer {layer} rank {rank} indexer presence differs across ranks"),
            }
        }
        plan.validate_state_owners(layer, &owners.weights)?;
        plan.validate_state_owners(layer, &owners.kv)?;
        if let Some(indexer) = &owners.indexer { plan.validate_state_owners(layer, indexer)?; }
        Ok(owners)
    }
}

/// A peer exchange owns both halves before it submits work on either stream.
struct CorePair {
    shape: CoreShape,
    partials: [CorePartial; 2],
    meets: [CoreMeet; 2],
}

enum CorePush {
    Bf16(CuteafdDeviceBuffer),
    Narrow { source: CuteafdDeviceBuffer, output: CuteafdDeviceBuffer },
}

impl CorePair {
    fn new(shape: CoreShape, partials: [CorePartial; 2], slots: [CuteafdDeviceBuffer; 2],
        devices: [i32; 2]) -> Result<Self> {
        let meet = |rank: usize| {
            let wire = partials[1 - rank].wire_in(shape, slots[rank])?;
            partials[rank].received(shape, wire, devices[rank])
        };
        Ok(Self { shape, partials, meets: [meet(0)?, meet(1)?] })
    }

    fn publications(&self, mut narrow: impl FnMut(usize) -> Result<CuteafdDeviceBuffer>) -> Result<[CorePush; 2]> {
        let mut prepare = |rank: usize| -> Result<CorePush> {
            match self.partials[rank] {
                CorePartial::K6Bf16(source) => Ok(CorePush::Bf16(source)),
                CorePartial::NativeF32(source) => {
                    let output = narrow(rank)?;
                    crate::shared::peer_split::validate_narrow_partial(source.device_id, source, output, self.shape.elements)?;
                    Ok(CorePush::Narrow { source, output })
                }
            }
        };
        Ok([prepare(0)?, prepare(1)?])
    }
}

struct LaneJoins<'a> {
    owners: Vec<ResidentAttention>,
    streams: Vec<Rc<Stream<'a>>>,
    produced: RefCell<Vec<Event<'a>>>,
    landed: RefCell<Vec<Event<'a>>>,
    reducer: Option<RefCell<TokenOwnerReduce<'a>>>,
    narrow: cuteafd_ffi::F32Bf16Narrow<'a>,
}

#[derive(Clone, Copy)]
pub enum Output { Normalized, Residual }

pub struct Execution<'a> {
    pub skip_routed_experts: bool,
    pub expert_usage: Option<Rc<cuteafd_ffi::expert_usage::ExpertUsage<'a>>>,
    pub usage_phase: Cell<cuteafd_ffi::expert_usage::UsagePhase>,
    pub plan: LayerExecutionPlan,
    lanes: Vec<LaneJoins<'a>>,
    entry_lane: Cell<Option<usize>>,
    state_ready: Vec<RefCell<Vec<Event<'a>>>>,
    state_pending: Vec<Vec<Cell<bool>>>,
    bms: Option<Box<super::device::bms_prefill::Pair<'a>>>,
}

impl Drop for Execution<'_> {
    fn drop(&mut self) {
        for lane in &self.lanes {
            for stream in &lane.streams { stream.drain_or_abort("Kimi layer event owners"); }
        }
    }
}

/// A ticket retains the lane whose consumer owes the event join. In particular,
/// landing a lane-1 hop must not silently join lane 0's compute stream.
pub struct Ticket {
    hop: HopTicket,
    lane: usize,
    to: usize,
}

impl<'a> Execution<'a> {
    pub(super) fn new(plan: LayerExecutionPlan, peer: Option<&PeerExchange<'a>>, hops: Option<&HopLink<'a>>,
        exchange_streams: Vec<Rc<Stream<'a>>>, local: &[Vec<impl AttentionRank<'a>>]) -> Result<Self> {
        let streams = local.iter().map(|ranks| ranks.iter().map(|rank| rank.compute_stream().clone()).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        ensure!(streams.len() as u64 == plan.spec().lanes && !streams.is_empty(),
            "Kimi layer streams differ from admitted lanes");
        let devices = exchange_streams.iter().map(|stream| stream.device.id).collect::<Vec<_>>();
        validate_rank_plan(&plan, devices.len())?;
        let handles = streams.iter().map(|ranks| ranks.iter().map(|stream|
            (stream.device.id, stream.raw)).collect::<Vec<_>>()).collect::<Vec<_>>();
        validate_rank_streams(&handles, &devices)?;
        // Bind the physical owners before creating events or publishing an execution lane.
        let owners = local.iter().map(|ranks| (0..plan.modes().len())
            .map(|layer| ResidentAttention::bind(&plan, layer, ranks.iter().map(|rank| rank.resident(layer))))
            .collect::<Result<Vec<_>>>()).collect::<Result<Vec<_>>>()?;
        match (peer, hops, devices.len()) {
            (Some(peer), Some(hops), 2) => {
                hops.validate_binding(&plan, peer)?;
                ensure!(exchange_streams.iter().enumerate().all(|(rank, stream)|
                    stream.device.id == peer.device(rank) && stream.raw == peer.stream(rank)),
                    "Kimi execution exchange streams differ from peer owners");
            }
            (None, None, 1) => {}
            _ => anyhow::bail!("Kimi exchange owners differ from physical rank count"),
        }
        ensure!(streams.iter().flatten().chain(&exchange_streams).all(|stream| std::ptr::eq(
            stream.device.library, streams[0][0].device.library)), "Kimi lane native libraries differ");
        let mut state_ready = Vec::new();
        let mut state_pending = Vec::new();
        for _ in plan.modes() {
            state_ready.push(RefCell::new(streams[0].iter().map(|stream| Event::new(stream.device))
                .collect::<Result<Vec<_>>>()?));
            state_pending.push(devices.iter().map(|_| Cell::new(false)).collect());
        }
        let lanes = streams.into_iter().zip(owners).enumerate().map(|(lane, (streams, owners))| {
            let events = || streams.iter().map(|stream| Event::new(stream.device)).collect::<Result<Vec<_>>>();
            let produced = RefCell::new(events()?);
            let landed = RefCell::new(events()?);
            let reducer = peer.map(|peer| TokenOwnerReduce::new(peer,
                [exchange_streams[0].clone(), exchange_streams[1].clone()],
                [streams[0].clone(), streams[1].clone()], lane, plan.spec().rows as usize, 3584))
                .transpose()?.map(RefCell::new);
            let narrow = streams[0].device.run(|| streams[0].device.library.f32_bf16_narrow())?;
            Ok(LaneJoins { owners, streams, produced, landed, reducer, narrow })
        }).collect::<Result<_>>()?;
        Ok(Self { skip_routed_experts: false, expert_usage: None, usage_phase: Cell::new(cuteafd_ffi::expert_usage::UsagePhase::Prefill), plan, lanes, entry_lane: Cell::new(None), state_ready, state_pending, bms: None })
    }

    /// The family has no second scheduler: use the shared layer-major pipeline
    /// for chunks sharing recurrent history, then materialize the selected terminal view.
    pub fn run<'e>(&'e self, scope: &'e SubmissionScope<'_>,
        peer: Option<&'e PeerExchange<'a>>, hops: Option<&'e HopLink<'a>>,
        locals: &'e mut [Vec<LocalLane<'a>>], routed: &'e mut [RoutedLane<'a>],
        experts: &'e mut [Vec<Option<LocalExpert<'a>>>], rows: &[usize], speculative: bool, output: Output, draft: Option<&'e super::draft::NativeDraft<'a>>) -> Result<Vec<CuteafdDeviceBuffer>> {
        ensure!(!rows.is_empty() && rows.len() == locals.len() && rows.len() == routed.len() && rows.len() == experts.len(),
            "Kimi shared pipeline needs matching local, Spark and row lanes");
        let protocol = self.protocol(peer, hops)?;
        let mut bindings = locals.iter_mut().zip(routed).zip(experts).zip(rows).enumerate().map(
            |(lane, (((local, routed), experts), &rows))| Bindings::new(local, routed, experts, self, peer, hops, scope, lane, rows, speculative)
        ).collect::<Result<Vec<_>>>()?;
        for binding in &mut bindings { binding.draft = draft; }
        crate::shared::peer_split::attention::layer_pipeline_with(scope, &self.plan, &protocol,
            crate::shared::peer_split::attention::LaneOrder::OrderedChunks, rows, &mut bindings)?;
        bindings.iter_mut().map(|binding| binding.output(output)).collect()
    }

    pub fn run_packed<'e>(&'e self, scope: &'e SubmissionScope<'_>,
        peer: Option<&'e PeerExchange<'a>>, hops: Option<&'e HopLink<'a>>,
        local: &'e mut [LocalLane<'a>], routed: &'e mut RoutedLane<'a>,
        experts: &'e mut [Option<LocalExpert<'a>>],
        sequences: &[super::device::SequenceRows<'_>], pool: &cuteafd_engine::prefix::RefPagePool,
        speculative: bool, draft: Option<&'e super::draft::NativeDraft<'a>>) -> Result<CuteafdDeviceBuffer> {
        ensure!(!speculative || self.bms.is_some(), "Kimi packed verify needs paired BMS replay");
        let rows = sequences.iter().map(|sequence| sequence.rows).sum();
        let protocol = self.protocol(peer, hops)?;
        let mut binding = Bindings::new(local, routed, experts, self, peer, hops, scope, 0, rows, speculative)?;
        binding.draft = draft;
        // Validate all slots/pages before any member can update recurrent state.
        let members = binding.local[0].packed_attention(sequences, pool)?;
        if let Some(pair) = &self.bms {
            ensure!(draft.is_none() && rows <= binding.local[0].decode_rows()
                && (speculative || sequences.iter().all(|s| s.rows == 1)), "Kimi paired decode batch geometry");
            binding.bms_units = pair.stage_decode(binding.local, sequences, pool)?;
            for lane in binding.local.iter_mut() { lane.stage_bms_kda(&members)?; }
        }
        binding.packed = Some(members);
        // Selecting a row view also disables replay: captured singleton attention
        // cannot stand in for a pack's member-specific state and positions.
        for local in binding.local.iter_mut() { local.select_subwave(Some(0..rows))?; }
        crate::shared::prefill_pipeline::with_cleanup(&mut binding, |binding| {
            crate::shared::peer_split::attention::layer_pipeline_with(scope, &self.plan, &protocol,
                crate::shared::peer_split::attention::LaneOrder::OrderedChunks, &[rows],
                std::slice::from_mut(binding))?;
            binding.output(Output::Normalized)
        }, |binding| {
            for local in binding.local.iter_mut() { local.clear_subwave(); }
            Ok(())
        })
    }

    pub(super) fn has_bms_prefill(&self) -> bool { self.bms.is_some() }

    /// Private, prefill-only binding. Neither public formats nor ordinary
    /// cache admission can construct the required BMS banks.
    pub fn bind_bms_prefill(&mut self, local: &[LocalLane<'a>],
        bindings: [super::bms::ParityBinding<'a>; 2],
        owners: [cuteafd_loader_kimi_k3::families::kimi_k3::bms::KimiBmsOwners; 2]) -> Result<()> {
        ensure!(self.bms.is_none() && local.len() == 2 && self.lanes.len() == 1
            && self.lanes[0].streams.len() == 2 && local.iter().enumerate().all(|(rank, lane)|
                Rc::ptr_eq(lane.stream(), &self.lanes[0].streams[rank])), "Kimi BMS private lane identity");
        self.bms = Some(Box::new(super::device::bms_prefill::Pair::bind(local, bindings, owners)?));
        Ok(())
    }

    /// One sequence's prefill as row units on the single admitted lane and
    /// Spark link (PLAN "Prefill contract"): up to `waves` units' expert waves
    /// in flight, each unit owning its rows of every lane operand.
    pub fn run_units(&self, scope: &SubmissionScope<'_>, peer: Option<&PeerExchange<'a>>,
        hops: Option<&HopLink<'a>>, local: &mut [LocalLane<'a>], routed: &mut RoutedLane<'a>,
        experts: &mut [Option<LocalExpert<'a>>], units: &[crate::shared::prefill_pipeline::Unit], waves: usize,
        sequence: &super::device::SequenceRows<'_>, pool: &cuteafd_engine::prefix::RefPagePool,
        speculative: bool, draft: Option<&super::draft::NativeDraft<'a>>) -> Result<CuteafdDeviceBuffer> {
        let protocol = self.protocol(peer, hops)?;
        ensure!(!speculative || (self.bms.is_some() && units.len() == 1
            && sequence.rows <= cuteafd_core::max_verify_drafts(sequence.start) + 1),
            "Kimi speculative unit must fit a single BMS page");
        ensure!(!units.is_empty(), "Kimi prefill has no units");
        let plans = if let Some(pair) = &self.bms {
            ensure!(draft.is_none(), "Kimi BMS private prefill cannot draft");
            pair.stage(local, sequence, pool, units, waves, self.plan.modes().len())?
        } else { Vec::new() };
        for lane in local.iter_mut() { lane.stage_attention_units(self.bms.is_some(), units, sequence, pool)?; }
        tracing::info!(start = sequence.start, rows = sequence.rows, units = units.len(), waves,
            sizes = ?units.iter().map(|unit| unit.rows.len()).collect::<Vec<_>>(),
            "Kimi prefill units");
        // Spark waves build, post and land on the routed link's exchange
        // worker while this thread queues GPU work.
        let mut binding = Bindings::new(local, routed, experts, self, peer, hops, scope, 0,
            units[0].rows.len(), speculative)?;
        binding.draft = draft;
        binding.defer_publication = true;
        binding.bms_units = plans;
        let mut hooks = UnitHooks { binding, protocol: &protocol,
            state: units.iter().map(|_| UnitState::default()).collect(), consumed:
                vec![vec![0; self.plan.hops().len()]; units.len()] };
        crate::shared::prefill_pipeline::with_cleanup(&mut hooks, |hooks| {
            crate::shared::prefill_pipeline::run_prefill_units(hooks, units, waves)?;
            ensure!(hooks.consumed.iter().flatten().all(|&count| count == 1), "Kimi unit hop inventory");
            Ok(())
        }, |hooks| {
            for local in hooks.binding.local.iter_mut() { local.clear_subwave(); }
            Ok(())
        })?;
        hooks.binding.local[self.plan.spec().head_gpu as usize].buffer("normalized")
    }

    /// A discarded batch publishes neither replay nor proposed BMS pages.
    /// Both peer readers must join the new events after any owner seal.
    pub fn commit_verified(&self, locals: &[LocalLane<'a>], tables: &[i32],
        accepted: &[super::state::Accepted<'_>]) -> Result<()> {
        if tables.is_empty() { return Ok(()); }
        let lane = locals[0].lane_index();
        let bound = self.lanes.get(lane).context("Kimi commit lane outside admission")?;
        ensure!(locals.len() == bound.streams.len() && locals.iter().all(|local| local.lane_index() == lane) && (0..locals.len()).all(|rank|
            Rc::ptr_eq(locals[rank].stream(), &bound.streams[rank])),
            "Kimi commit streams differ from replay lane");
        if let Some(pair) = &self.bms {
            pair.commit(locals, accepted)?;
        }
        for local in locals { local.commit_kda(tables)?; }
        verified_events(&locals[0].config().attention, locals.len(), self.bms.is_some(), |layer, rank| {
            self.state_ready[layer].borrow_mut()[rank].record(locals[rank].stream())?;
            self.state_pending[layer][rank].set(true);
            Ok(())
        })
    }

    /// Validate every borrowed link before entering the shared executor. No
    /// device guard spans the submission or an asynchronous yield.
    pub fn protocol<'e>(&'e self, peer: Option<&'e PeerExchange<'a>>, hops: Option<&'e HopLink<'a>>)
        -> Result<Protocol<'e, 'a>> {
        match (peer, hops, self.lanes[0].streams.len()) {
            (Some(peer), Some(hops), 2) => hops.validate_binding(&self.plan, peer)?,
            (None, None, 1) => {},
            _ => anyhow::bail!("Kimi protocol exchange owners differ from physical ranks"),
        }
        ensure!(self.entry_lane.get().is_none(), "Kimi entry publication was not consumed");
        Ok(Protocol { execution: self, peer, hops })
    }
}

pub struct Protocol<'e, 'a> {
    execution: &'e Execution<'a>,
    peer: Option<&'e PeerExchange<'a>>,
    hops: Option<&'e HopLink<'a>>,
}

impl<'e, 'a> Protocol<'e, 'a> {
    fn peer(&self) -> Result<&'e PeerExchange<'a>> { self.peer.context("single-device Kimi has no peer exchange") }
    fn hops(&self) -> Result<&'e HopLink<'a>> { self.hops.context("single-device Kimi has no hop link") }

    /// A source exchange stream joins both exact lane streams. Joining the
    /// destination's previous consumer also prevents receive-slot overwrite
    /// when a later hop reuses it. Cross-device event waits are intentional.
    fn producers(&self, lane: usize, exchange_rank: usize) -> Result<()> {
        let joins = self.execution.lanes.get(lane).context("Kimi hop lane outside admission")?;
        let mut events = joins.produced.borrow_mut();
        let raw = events.iter().map(|event| event.raw).collect::<Vec<_>>();
        let producers = producer_streams(self.execution.lanes.iter().map(|lane|
            [lane.streams[0].raw, lane.streams[1].raw]), lane)?;
        join_producers(producers, |rank, producer| {
            ensure!(producer == joins.streams[rank].raw, "Kimi hop producer stream changed");
            events[rank].record(&joins.streams[rank])
        }, |rank| self.peer()?.on(exchange_rank, || {
            // SAFETY: retained events were recorded on this exact lane's
            // producers; the exchange stream belongs to its validated rank.
            unsafe { joins.streams[exchange_rank].device.library.cuda_stream_wait_event(
                self.peer()?.stream(exchange_rank), raw[rank]) }
        }))
    }

    fn consumer(&self, lane: usize, rank: usize) -> Result<()> {
        let joins = self.execution.lanes.get(lane).context("Kimi hop lane outside admission")?;
        let event = &mut joins.landed.borrow_mut()[rank];
        self.peer()?.on(rank, || {
            // SAFETY: both the exchange stream and retained event belong to rank.
            unsafe { joins.streams[rank].device.library.cuda_event_record(
                event.raw, self.peer()?.stream(rank)) }
        })?;
        joins.streams[rank].device.run(|| {
            // SAFETY: this exact lane's consumer follows the matching hop wait.
            unsafe { joins.streams[rank].device.library.cuda_stream_wait_event(
                joins.streams[rank].raw, event.raw) }
        })
    }
}

impl LayerProtocol for Protocol<'_, '_> {
    type Ticket = Ticket;

    fn require_live(&self) -> Result<()> { self.peer.map_or(Ok(()), PeerExchange::require_live) }

    fn push_entry(&self, from: usize, source: *const c_void, destination: *mut c_void, bytes: usize) -> Result<()> {
        let lane = self.execution.entry_lane.get().context("Kimi entry source lane was not selected")?;
        self.producers(lane, from)?;
        self.peer()?.push_to(from, crate::shared::peer_split::DIRECT, source, destination, bytes)?;
        self.consumer(lane, from)
    }

    fn wait_entry(&self, to: usize) -> Result<()> {
        let lane = self.execution.entry_lane.get().context("Kimi entry publication has no lane")?;
        self.peer()?.wait(to, crate::shared::peer_split::DIRECT)?;
        self.consumer(lane, to)?;
        self.execution.entry_lane.set(None);
        Ok(())
    }

    fn send(&self, index: usize, lane: usize, source: *const c_void, rows: usize) -> Result<Ticket> {
        let hop = self.execution.plan.hops().get(index).context("Kimi hop outside plan")?;
        self.producers(lane, usize::from(hop.from))?;
        let ticket = Ticket { hop: self.hops()?.send(index, lane, source, rows)?, lane, to: usize::from(hop.to) };
        // The source delta may be overwritten by the FFN only after its copy.
        self.consumer(lane, usize::from(hop.from))?;
        Ok(ticket)
    }

    fn land(&self, ticket: Ticket) -> Result<*mut c_void> {
        let residual = self.hops()?.land(ticket.hop)?;
        self.consumer(ticket.lane, ticket.to)?;
        Ok(residual)
    }
}

impl Execution<'_> {
    /// Called by the family's entry pack binding: the shared protocol's entry
    /// ABI carries endpoints, not a lane ordinal. Refuse overlapping entries.
    pub fn entry(&self, lane: usize) -> Result<()> {
        ensure!(lane < self.lanes.len() && self.entry_lane.get().is_none(),
            "Kimi entry lane outside admission or publication still pending");
        self.entry_lane.set(Some(lane));
        Ok(())
    }
}

fn verified_events(attention: &[KimiAttention], ranks: usize, paired: bool,
    mut record: impl FnMut(usize, usize) -> Result<()>) -> Result<()> {
    for (layer, kind) in attention.iter().enumerate() {
        if !paired && *kind != KimiAttention::Kda { continue; }
        for rank in 0..ranks { record(layer, rank)?; }
    }
    Ok(())
}

fn join_producers(producers: [*mut c_void; 2], mut record: impl FnMut(usize, *mut c_void) -> Result<()>,
    mut wait: impl FnMut(usize) -> Result<()>) -> Result<()> {
    for (rank, producer) in producers.into_iter().enumerate() { record(rank, producer)?; wait(rank)?; }
    Ok(())
}

trait ContextRankKernels {
    fn wait_prior_commit(&mut self, reader: usize, owner: usize) -> Result<()>;
    fn attention_commit(&mut self, rank: usize) -> Result<()>;
    fn record_commit(&mut self, rank: usize) -> Result<()>;
    fn paired_prefill(&mut self) -> Result<bool> { Ok(false) }
    fn gathered_dsa_rows(&self) -> Option<usize> { None }
    fn prepare_dsa(&mut self, _rank: usize) -> Result<()> { anyhow::bail!("Kimi gathered DSA producer absent") }
    fn select_dsa(&mut self, _rank: usize, _first: usize, _rows: usize, _merge: bool) -> Result<()> {
        anyhow::bail!("Kimi gathered DSA selector absent")
    }
}

fn context_pair_with(kernels: &mut impl ContextRankKernels) -> Result<()> {
    // Snapshot both ranks' previous event generations before either event is
    // re-recorded. Either next-unit gather reads both persistent owner pools.
    for reader in 0..2 { for owner in 0..2 { kernels.wait_prior_commit(reader, owner)?; }}
    if kernels.paired_prefill()? {
        for rank in 0..2 { kernels.record_commit(rank)?; }
        return Ok(());
    }
    if let Some(rows) = kernels.gathered_dsa_rows() {
        for rank in 0..2 { kernels.prepare_dsa(rank)?; }
        for first in (0..rows).step_by(64) {
            let count = (rows - first).min(64);
            for merge in [false, true] {
                for rank in 0..2 { kernels.select_dsa(rank, first, count, merge)?; }
            }
        }
    }
    for rank in 0..2 {
        kernels.attention_commit(rank)?;
        kernels.record_commit(rank)?;
    }
    Ok(())
}

fn producer_streams(streams: impl Iterator<Item = [*mut c_void; 2]>, lane: usize)
    -> Result<[*mut c_void; 2]> {
    streams.into_iter().nth(lane).context("Kimi producer lane outside admission")
}

fn validate_rank_plan(plan: &LayerExecutionPlan, ranks: usize) -> Result<()> {
    validate_rank_geometry(plan.modes(), plan.spec(), ranks)?;
    ensure!(ranks == 2 || plan.hops().is_empty(), "single-device Kimi cannot retain peer hops");
    Ok(())
}

fn validate_rank_geometry(modes: &[LayerMode], spec: cuteafd_loader_placement::placement::HopSpec, ranks: usize) -> Result<()> {
    use cuteafd_loader_placement::placement::TerminalHome;
    ensure!(spec.entry_gpu == 0 && !modes.is_empty(), "Kimi entry or layer geometry");
    match ranks {
        1 => ensure!(spec.head_gpu == 0 && spec.terminal == TerminalHome::AttentionOwner
            && modes.iter().all(|mode| *mode == LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner }),
            "single-device Kimi requires one whole attention/FFN owner and a local head"),
        2 => ensure!(spec.head_gpu == 1 && spec.terminal == TerminalHome::Replicated
            && modes.iter().all(|mode| matches!(mode, LayerMode::HeadSplit | LayerMode::ContextSplit
                | LayerMode::Whole { ffn: FfnMode::Split, .. })), "Kimi TP2 requires split FFNs"),
        _ => anyhow::bail!("Kimi needs one or two physical ranks"),
    }
    Ok(())
}

fn validate_rank_streams(streams: &[Vec<(i32, *mut c_void)>], devices: &[i32]) -> Result<()> {
    ensure!(matches!(devices.len(), 1 | 2) && devices.iter().all(|device| *device >= 0)
        && (devices.len() == 1 || devices[0] != devices[1]), "Kimi needs distinct physical rank devices");
    for (lane, ranks) in streams.iter().enumerate() {
        ensure!(ranks.len() == devices.len(), "Kimi lane physical rank count differs");
        for (rank, &(device, stream)) in ranks.iter().enumerate() {
            ensure!(device == devices[rank] && !stream.is_null()
                && streams[..lane].iter().all(|prior| prior[rank] != (device, stream)),
                "Kimi lane {lane} rank {rank} stream differs or aliases another lane");
        }
    }
    Ok(())
}

/// Test-build fault point only: armed per thread, never by environment.
#[cfg(test)]
pub mod fault {
    thread_local! { static HALF_ISSUED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
    pub fn arm_half_issued() { HALF_ISSUED.with(|armed| armed.set(true)); }
    pub(super) fn take() -> bool { HALF_ISSUED.with(|armed| armed.replace(false)) }
}

#[cfg(test)]
fn validate_streams(streams: &[[(i32, *mut c_void); 2]], devices: [i32; 2]) -> Result<()> {
    ensure!(devices[0] != devices[1], "Kimi exchange needs distinct devices");
    for (lane, pair) in streams.iter().enumerate() {
        for rank in 0..2 {
            ensure!(pair[rank].0 == devices[rank] && !pair[rank].1.is_null(),
                "Kimi lane {lane} rank {rank} stream differs from exchange device");
            ensure!(streams[..lane].iter().all(|prior| prior[rank] != pair[rank]),
                "Kimi lane {lane} aliases another lane's rank {rank} stream");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepted_bms_pages_publish_both_peer_events_alongside_replay() -> Result<()> {
        use KimiAttention::{Kda, Mla};
        let events = |paired| -> Result<_> {
            let mut seen = Vec::new();
            verified_events(&[Mla, Kda, Mla], 2, paired, |layer, rank| {
                seen.push((layer, rank));
                Ok(())
            })?;
            Ok(seen)
        };
        assert_eq!(events(false)?, [(1, 0), (1, 1)]);
        assert_eq!(events(true)?, [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]);
        Ok(())
    }

    #[test]
    fn core_exchange_prepares_both_ranks_before_submission() -> Result<()> {
        let shape = CoreShape::new(2)?;
        let devices = [1, 0];
        let buffer = |device_id, address: usize, bytes| CuteafdDeviceBuffer {
            ptr: address as *mut _, bytes, device_id, flags: 0 };
        let slots = devices.map(|device| buffer(device, 0x30000, shape.bf16_bytes * 2));
        let narrows = devices.map(|device| buffer(device, 0x50000, shape.bf16_bytes));
        for native in [false, true] {
            let make = if native { CorePartial::NativeF32 } else { CorePartial::K6Bf16 };
            let bytes = if native { shape.elements * size_of::<f32>() } else { shape.bf16_bytes };
            let inputs = devices.map(|device| buffer(device, 0x10000, bytes));
            let partials = inputs.map(make);
            let pair = CorePair::new(shape, partials, slots, devices)?;
            let mut resolved = Vec::new();
            let pushes = pair.publications(|rank| { resolved.push(rank); Ok(narrows[rank]) })?;
            assert_eq!(resolved, if native { vec![0, 1] } else { vec![] });
            assert!(pushes.iter().all(|push| matches!(push, CorePush::Narrow { .. }) == native));
            for rank in 0..2 {
                let mut locals = partials;
                locals[rank] = make(buffer(devices[rank], 0, bytes));
                assert!(CorePair::new(shape, locals, slots, devices).is_err());
                for invalid in [buffer(devices[rank], 0, shape.bf16_bytes),
                    buffer(devices[rank], 0x30000, shape.bf16_bytes - 1),
                    buffer(devices[1 - rank], 0x30000, shape.bf16_bytes)] {
                    let mut bad = slots;
                    bad[rank] = invalid;
                    assert!(CorePair::new(shape, partials, bad, devices).is_err());
                }
                if native {
                    assert!(pair.publications(|r| if r == rank { anyhow::bail!("missing narrow plane") }
                        else { Ok(narrows[r]) }).is_err());
                    for invalid in [buffer(devices[rank], 0, shape.bf16_bytes), inputs[rank],
                        buffer(devices[rank], 0x50000, shape.bf16_bytes - 1), narrows[1 - rank]] {
                        assert!(pair.publications(|r| Ok(if r == rank { invalid } else { narrows[r] })).is_err());
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn whole_layer_rank_reports_agree_on_indexer_presence() -> Result<()> {
        use crate::shared::peer_split::attention::tests::execution_plan_shape;
        for owner in [0, 1] {
            let plan = execution_plan_shape(&[LayerMode::Whole { gpu: owner, ffn: FfnMode::Split }], 0, 1, 6, 1);
            let bind = |indexer: [Option<bool>; 2]| ResidentAttention::bind(&plan, 0,
                indexer.into_iter().enumerate().map(|(rank, present)| {
                    let owned = rank == usize::from(owner);
                    Ok((owned, owned, present))
                }));
            let present = [Some(owner == 0), Some(owner == 1)];
            assert_eq!(bind(present)?.indexer, Some(vec![owner]));
            assert_eq!(bind([None, None])?.indexer, None);
            for missing in 0..2 {
                let mut mixed = present;
                mixed[missing] = None;
                assert!(bind(mixed).unwrap_err().to_string().contains("rank 1 indexer presence differs"));
            }
            let overflow = (0..=256).map(|rank| Ok((rank == usize::from(owner), rank == usize::from(owner), None)));
            assert!(ResidentAttention::bind(&plan, 0, overflow).unwrap_err().to_string().contains("rank index overflow"));
        }
        Ok(())
    }

    #[test]
    fn execution_setup_rejects_misplaced_weights_kv_and_indexer_before_peer_binding() -> Result<()> {
        use crate::shared::{memory::device::Device, peer_split::attention::tests::execution_plan_shape};
        use cuteafd_loader_placement::placement::LayerPlanError;

        struct Rank<'a> { stream: Rc<Stream<'a>>, present: [bool; 3] }
        impl<'a> AttentionRank<'a> for Rank<'a> {
            fn compute_stream(&self) -> &Rc<Stream<'a>> { &self.stream }
            fn resident(&self, _: usize) -> Result<(bool, bool, Option<bool>)> {
                Ok((self.present[0], self.present[1], Some(self.present[2])))
            }
        }
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let streams = (0..2).map(|id| Stream::new(Device { library: &library, id }).map(Rc::new))
            .collect::<Result<Vec<_>>>()?;
        for mode in [LayerMode::Whole { gpu: 1, ffn: FfnMode::Split }, LayerMode::HeadSplit, LayerMode::ContextSplit] {
            let plan = execution_plan_shape(&[mode], 0, 1, 6, 1);
            let expected = plan.attention_owners(0)?;
            for operand in 0..3 {
                for actual in [vec![], vec![0], vec![1], vec![0, 1], vec![1, 2], vec![0, 1, 2]] {
                    let ranks = (0..3).map(|id| {
                        let mut present = [expected.contains(&id); 3];
                        present[operand] = actual.contains(&id);
                        present
                    }).collect::<Vec<_>>();
                    let bound = ResidentAttention::bind(&plan, 0, ranks.iter().map(|p| Ok((p[0], p[1], Some(p[2])))));
                    if actual == expected {
                        assert_eq!(bound?, ResidentAttention { weights: expected.clone(), kv: expected.clone(),
                            indexer: Some(expected.clone()) });
                        continue;
                    }
                    let error = LayerPlanError::StateOwners { layer: 0, actual: actual.clone(), expected: expected.clone() };
                    assert_eq!(bound.unwrap_err().downcast_ref::<LayerPlanError>(), Some(&error));
                    if actual.contains(&2) { continue; } // TP2 setup has exactly two physical ranks.
                    let local = vec![streams.iter().zip(ranks).map(|(stream, present)| Rank {
                        stream: stream.clone(), present
                    }).collect()];
                    let err = Execution::new(plan.clone(), None, None, streams.clone(), &local)
                        .err().expect("bad owners must fail setup");
                    assert_eq!(err.downcast_ref::<LayerPlanError>(), Some(&error), "{mode:?} operand {operand}: {err}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn k31_context_chunks_publish_both_ranks_before_waiting_and_reusing_storage() -> Result<()> {
        #[derive(Default)]
        struct Pair { published: [usize; 2], merged: [usize; 2], prepared: [bool; 2], calls: Vec<(usize, usize, bool)> }
        impl ContextRankKernels for Pair {
            fn wait_prior_commit(&mut self, _: usize, _: usize) -> Result<()> { Ok(()) }
            fn gathered_dsa_rows(&self) -> Option<usize> { Some(131) }
            fn prepare_dsa(&mut self, rank: usize) -> Result<()> { self.prepared[rank] = true; Ok(()) }
            fn select_dsa(&mut self, rank: usize, first: usize, rows: usize, merge: bool) -> Result<()> {
                ensure!(self.prepared == [true; 2], "both producers must be submitted first");
                if merge {
                    ensure!(self.published == [first + rows; 2], "wait before the peer publish");
                    self.merged[rank] = first + rows;
                } else {
                    ensure!(self.merged == [first; 2], "overwrite before both merges consume");
                    self.published[rank] = first + rows;
                }
                self.calls.push((rank, first, merge));
                Ok(())
            }
            fn attention_commit(&mut self, _: usize) -> Result<()> { ensure!(self.merged == [131; 2], "incomplete selection"); Ok(()) }
            fn record_commit(&mut self, _: usize) -> Result<()> { Ok(()) }
        }
        let mut pair = Pair::default();
        context_pair_with(&mut pair)?;
        assert_eq!(&pair.calls[..4], &[(0, 0, false), (1, 0, false), (0, 0, true), (1, 0, true)]);
        let mut serial = Pair::default();
        serial.prepare_dsa(0)?; serial.prepare_dsa(1)?;
        serial.select_dsa(0, 0, 64, false)?;
        assert!(serial.select_dsa(0, 0, 64, true).is_err(), "old serial-rank order must fail");
        Ok(())
    }

    #[test]
    fn gathered_unit_history_requires_both_prior_owner_commits() {
        #[derive(Clone, Copy)]
        enum Step { Wait { unit: usize, owner: usize }, Gather(usize), Commit(usize) }

        // Explore every interleaving, not one favorable rank order: host enqueue
        // order does not order the two GPU streams' remote history reads.
        fn check(streams: &[Vec<Step>; 2]) -> std::result::Result<(), (usize, usize, usize)> {
            let mut pending = vec![[0; 2]];
            let mut visited = std::collections::HashSet::new();
            while let Some(at) = pending.pop() {
                if !visited.insert(at) { continue; }
                let committed = |owner: usize, unit: usize| streams[owner][..at[owner]].iter()
                    .any(|step| matches!(step, Step::Commit(done) if *done == unit));
                let mut progressed = false;
                for rank in 0..2 {
                    let Some(step) = streams[rank].get(at[rank]) else { continue; };
                    match *step {
                        Step::Wait { unit, owner } if !committed(owner, unit) => continue,
                        Step::Gather(unit) if unit > 0 => {
                            for owner in 0..2 {
                                if !committed(owner, unit - 1) { return Err((rank, unit, owner)); }
                            }
                        }
                        _ => {}
                    }
                    progressed = true;
                    let mut next = at;
                    next[rank] += 1;
                    pending.push(next);
                }
                assert!(progressed || at == streams.each_ref().map(Vec::len),
                    "gathered owner-commit waits deadlock at {at:?}");
            }
            Ok(())
        }

        struct Recording {
            streams: [Vec<Step>; 2], unit: usize, calls: Vec<(&'static str, usize, usize)>,
        }
        impl ContextRankKernels for Recording {
            fn wait_prior_commit(&mut self, reader: usize, owner: usize) -> Result<()> {
                self.calls.push(("wait", reader, owner));
                if self.unit > 0 {
                    self.streams[reader].push(Step::Wait { unit: self.unit - 1, owner });
                }
                Ok(())
            }
            fn attention_commit(&mut self, rank: usize) -> Result<()> {
                use crate::shared::peer_split::context::{gathered_prefill_with, GatheredKernels};
                self.calls.push(("attention", rank, rank));
                struct Gathered<'a> { stream: &'a mut Vec<Step>, unit: usize }
                impl GatheredKernels for Gathered<'_> {
                    fn gather(&mut self, _: usize) -> Result<()> {
                        self.stream.push(Step::Gather(self.unit)); Ok(())
                    }
                    fn produce(&mut self) -> Result<()> { Ok(()) }
                    fn attention(&mut self) -> Result<()> { Ok(()) }
                    fn commit(&mut self) -> Result<()> {
                        self.stream.push(Step::Commit(self.unit)); Ok(())
                    }
                    fn output(&mut self) -> Result<()> { Ok(()) }
                }
                gathered_prefill_with(&mut Gathered { stream: &mut self.streams[rank], unit: self.unit })
            }
            fn record_commit(&mut self, rank: usize) -> Result<()> {
                self.calls.push(("record", rank, rank)); Ok(())
            }
        }
        let mut recording = Recording { streams: std::array::from_fn(|_| Vec::new()),
            unit: 0, calls: Vec::new() };
        for unit in 0..4 {
            recording.unit = unit;
            context_pair_with(&mut recording).unwrap();
        }
        for calls in recording.calls.chunks_exact(8) {
            assert!(calls[..4].iter().all(|call| call.0 == "wait"),
                "both previous event generations must be consumed before either re-record");
        }
        let streams = recording.streams;
        assert_eq!(check(&streams), Ok(()));
        for reader in 0..2 { for unit in 1..4 {
            let peer = 1 - reader;
            let mut missing_peer_wait = streams.clone();
            missing_peer_wait[reader].retain(|step| !matches!(*step,
                Step::Wait { unit: prior, owner } if prior == unit - 1 && owner == peer));
            // Removing only the peer edge must expose a read of stale owner
            // pages even though the reader still waits for its own commit.
            assert_eq!(check(&missing_peer_wait), Err((reader, unit, peer)));
        }}
    }

    #[test]
    fn batched_route_transfer_keeps_exact_extents_and_rejects_invalid_planes() -> Result<()> {
        for rows in [1, 16, 64, 2752] {
            let lengths = [rows * 16 * 4, rows * 16 * 4, rows * cuteafd_ffi::KimiExpertInput::ROW_BYTES];
            for bytes in lengths {
                let source = CuteafdDeviceBuffer { ptr: 0x1000usize as *mut _, bytes, device_id: 3, flags: 0 };
                let destination = CuteafdDeviceBuffer { ptr: 0x2000usize as *mut _, bytes, device_id: 7, flags: 0 };
                let plane = transfer_plane(source, destination, bytes)?;
                assert_eq!((plane.rows, plane.row_bytes, plane.source_pitch, plane.destination_pitch),
                    (1, bytes as u64, bytes as u64, bytes as u64));
                assert!(transfer_plane(source, destination, bytes + 16).is_err());
                assert!(transfer_plane(source, destination, bytes - 1).is_err());
                assert!(transfer_plane(source, source, bytes).is_err());
                assert!(transfer_plane(source, CuteafdDeviceBuffer { ptr: std::ptr::null_mut(), ..destination }, bytes).is_err());
            }
        }
        let code = include_str!("layers.rs").split("#[cfg(test)]").next().unwrap();
        assert_eq!(code.matches("local.stage_attention(&metadata").count(), 0);
        Ok(())
    }

    #[test]
    fn lane_one_cannot_bind_only_lane_zero_streams() -> Result<()> {
        let lanes = [[(3, 0x100usize as *mut c_void), (7, 0x200usize as *mut c_void)],
            [(3, 0x300usize as *mut c_void), (7, 0x400usize as *mut c_void)]];
        validate_streams(&lanes, [3, 7])?;
        let streams = lanes.map(|pair| pair.map(|(_, stream)| stream));
        assert_eq!(producer_streams(streams.into_iter(), 1)?, streams[1]);
        assert_ne!(producer_streams(streams.into_iter(), 1)?, streams[0]);
        assert!(producer_streams(streams.into_iter(), 2).is_err());
        let calls = RefCell::new(Vec::new());
        join_producers(producer_streams(streams.into_iter(), 1)?, |rank, stream| {
            calls.borrow_mut().push((rank, stream)); Ok(())
        }, |rank| { calls.borrow_mut().push((rank, std::ptr::null_mut())); Ok(()) })?;
        assert_eq!(*calls.borrow(), [(0, streams[1][0]), (0, std::ptr::null_mut()),
            (1, streams[1][1]), (1, std::ptr::null_mut())]);
        for rank in 0..2 {
            let mut wrong = lanes;
            wrong[1][rank] = lanes[0][rank];
            assert!(validate_streams(&wrong, [3, 7]).is_err());
            wrong[1][rank] = (lanes[1][rank].0, std::ptr::null_mut());
            assert!(validate_streams(&wrong, [3, 7]).is_err());
            wrong[1][rank] = (lanes[1][1-rank].0, lanes[1][rank].1);
            assert!(validate_streams(&wrong, [3, 7]).is_err());
        }
        Ok(())
    }

    #[test]
    fn single_device_binds_one_real_owner_without_aliasing_a_peer() -> Result<()> {
        use cuteafd_loader_placement::{placement::HopSpec, placement::HopStorage, placement::TerminalHome};
        let spec = HopSpec { storage: HopStorage::ReceiveSlots, row_bytes: 14336, rows: 64,
            lanes: 2, entry_gpu: 0, head_gpu: 0, terminal: TerminalHome::AttentionOwner };
        let modes = [LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner }; 4];
        validate_rank_geometry(&modes, spec, 1)?;
        for ranks in [0, 2, 3] { assert!(validate_rank_geometry(&modes, spec, ranks).is_err()); }
        assert!(validate_rank_geometry(&[LayerMode::HeadSplit], spec, 1).is_err());
        assert!(validate_rank_geometry(&[LayerMode::Whole { gpu: 1, ffn: FfnMode::Owner }], spec, 1).is_err());
        assert!(validate_rank_geometry(&modes, HopSpec { head_gpu: 1, ..spec }, 1).is_err());
        let streams = vec![vec![(3, 0x100usize as *mut c_void)], vec![(3, 0x200usize as *mut c_void)]];
        validate_rank_streams(&streams, &[3])?;
        assert!(validate_rank_streams(&streams, &[3, 3]).is_err());
        assert!(validate_rank_streams(&streams, &[7]).is_err());
        assert!(validate_rank_streams(&[streams[0].clone(), streams[0].clone()], &[3]).is_err());
        assert!(validate_rank_streams(&[vec![(3, std::ptr::null_mut())]], &[3]).is_err());
        Ok(())
    }

    #[test]
    fn producer_join_failure_never_queues_an_unrecorded_wait() {
        let calls = RefCell::new(Vec::new());
        let streams = [1usize as *mut c_void, 2usize as *mut c_void];
        let result = join_producers(streams, |rank, _| {
            calls.borrow_mut().push((rank, "record"));
            ensure!(rank != 1, "injected record failure"); Ok(())
        }, |rank| { calls.borrow_mut().push((rank, "wait")); Ok(()) });
        assert!(result.is_err());
        assert_eq!(*calls.borrow(), [(0, "record"), (0, "wait"), (1, "record")]);
    }
}

/// The shared pipeline owns layer/lane ordering; this binding supplies only
/// arithmetic and the exact payload at each planned boundary.
pub struct Bindings<'e, 'a, 's> {
    execution: &'e Execution<'a>,
    scope: &'e SubmissionScope<'s>,
    local: &'e mut [LocalLane<'a>],
    routed: &'e mut RoutedLane<'a>,
    experts: &'e mut [Option<LocalExpert<'a>>],
    protocol: Protocol<'e, 'a>,
    lane: usize,
    rows: usize,
    speculative: bool,
    owners: &'e [ResidentAttention],
    completed: usize,
    pending: Option<FfnTicket>,
    draft: Option<&'e super::draft::NativeDraft<'a>>,
    tap_first: usize,
    defer_publication: bool,
    packed: Option<Vec<super::device::AttentionRows>>,
    bms_units: Vec<super::bms::ContextUnit>,
}

impl Drop for Bindings<'_, '_, '_> {
    fn drop(&mut self) {
        if let Some(ticket) = self.pending.take() {
            if let Some(&spark) = ticket.spark() {
                self.routed.abort_wave(spark);
            }
        }
    }
}

pub type FfnTicket = crate::shared::latent_moe::LatentWaveTicket<Spark>;

/// The Spark wave of one FFN, on the routed link's exchange.
type Spark = super::spark::Ticket;

/// Single-GPU Kimi K3 adapter driving the shared latent-MoE coordinator sequence.
struct LocalLatent<'b, 'e, 'a, 's> {
    binding: &'b mut Bindings<'e, 'a, 's>,
    shared: Option<CuteafdDeviceBuffer>,
}

impl crate::shared::latent_moe::LatentCoordinator for LocalLatent<'_, '_, '_, '_> {
    type Routes = cuteafd_ffi::KimiRoutes;
    type LatentInput = CuteafdDeviceBuffer;
    type SparkTicket = Spark;

    fn norm_mode(&self) -> crate::shared::latent_moe::LatentNormMode {
        crate::shared::latent_moe::LatentNormMode::FusedInUp
    }

    fn expert_route(&self, layer: usize) -> Result<crate::shared::latent_moe::LatentExpertRoute> {
        use crate::shared::latent_moe::LatentExpertRoute;
        if self.binding.local[0].config().dense[layer] {
            return Ok(LatentExpertRoute::Dense);
        }
        if self.binding.execution.skip_routed_experts {
            return Ok(LatentExpertRoute::SkipRouted);
        }
        let rtx = self.binding.experts[0]
            .as_ref()
            .is_some_and(|expert| expert.layers().contains(&layer));
        Ok(if rtx { LatentExpertRoute::Onboarded } else { LatentExpertRoute::Spark })
    }

    fn on_skip_routed(&mut self, layer: usize) -> Result<()> {
        let phase = self.binding.execution.usage_phase.get();
        let tally = self.binding.execution.expert_usage.as_ref().map(|usage|
            usage.routes(self.binding.local[0].stream().device.id, layer, phase)).transpose()?;
        let _ = self.binding.local[0].route(layer, self.binding.rows, phase, tally)?;
        Ok(())
    }

    fn route(&mut self, layer: usize, _route: crate::shared::latent_moe::LatentExpertRoute) -> Result<Self::Routes> {
        let phase = self.binding.execution.usage_phase.get();
        let tally = self.binding.execution.expert_usage.as_ref().map(|usage|
            usage.routes(self.binding.local[0].stream().device.id, layer, phase)).transpose()?;
        self.binding.local[0].route_only(layer, self.binding.rows, phase, tally)
    }

    fn latent_down(&mut self, layer: usize, _route: crate::shared::latent_moe::LatentExpertRoute) -> Result<Self::LatentInput> {
        self.binding.local[0].latent_down(layer, self.binding.rows)
    }

    fn dispatch_onboarded(&mut self, layer: usize, routes: Self::Routes, wire: Self::LatentInput) -> Result<()> {
        let stream = self.binding.local[0].stream();
        let expert = self.binding.experts[0].as_mut().context("Kimi whole expert absent")?;
        ensure!(expert.shard() == RtxShard::Whole && expert.device() == stream.device.id,
            "Kimi single-device expert is not a whole physical owner");
        require_token_sum(expert.as_ref(), self.binding.rows)?;
        // SAFETY: all operands and whole-expert workspace are retained through lane drainage.
        unsafe { expert.enqueue_phase(self.binding.execution.usage_phase.get(), layer, self.binding.rows, ExpertInput::Fp8K32(wire.ptr),
            Routes { ids: routes.ids.ptr, weights: routes.weights.ptr }, stream.raw, &mut || {})?; }
        let partial = CuteafdDeviceBuffer { ptr: expert.output(), bytes: self.binding.rows * 3584 * 4,
            device_id: expert.device(), flags: 0 };
        let output = self.binding.local[0].buffer("expert combined")?;
        stream.device.run(|| crate::shared::dense_trellis::retain_partial(
            &self.binding.protocol.execution.lanes[self.binding.lane].narrow, partial, output, self.binding.rows * 3584, stream.raw))
    }

    fn dispatch_spark(&mut self, layer: usize, routes: Self::Routes, wire: Self::LatentInput) -> Result<Self::SparkTicket> {
        let kind = self.binding.source_kind();
        self.binding.routed.begin(&self.binding.local[0], layer, self.binding.rows, kind, routes, wire)
    }

    fn prepare_shared(&mut self, layer: usize, has_routed: bool) -> Result<()> {
        let shared = self.binding.local[0].ffn_result(layer, self.binding.rows)?;
        if has_routed {
            self.binding.local[0].adopt("shared output", shared, self.binding.rows, 7168)?;
        } else {
            self.shared = Some(shared);
        }
        Ok(())
    }

    fn land_spark(&mut self, _layer: usize, spark: &Self::SparkTicket) -> Result<()> {
        self.binding.routed.finish(&self.binding.local[0], *spark)
    }

    fn abort_spark(&mut self, _layer: usize, spark: Self::SparkTicket) -> Result<()> {
        self.binding.routed.abort_wave(spark);
        Ok(())
    }

    fn latent_up(&mut self, layer: usize) -> Result<()> {
        self.binding.local[0].latent_up(layer, self.binding.rows)?;
        Ok(())
    }

    fn combine_routed_and_shared(&mut self, _layer: usize) -> Result<()> {
        let combined = self.binding.local[0].combine_moe(self.binding.rows)?;
        self.binding.local[0].adopt("delta", combined, self.binding.rows, 7168)
    }

    fn finalize_shared_only(&mut self, _layer: usize) -> Result<()> {
        let shared = self.shared.take().context("Kimi shared output absent")?;
        self.binding.local[0].adopt("delta", shared, self.binding.rows, 7168)
    }
}

/// TP2 Kimi K3 adapter driving the shared latent-MoE coordinator sequence.
struct Tp2Latent<'b, 'e, 'a, 's> {
    binding: &'b mut Bindings<'e, 'a, 's>,
    owner: usize,
}

impl crate::shared::latent_moe::LatentCoordinator for Tp2Latent<'_, '_, '_, '_> {
    type Routes = cuteafd_ffi::KimiRoutes;
    type LatentInput = CuteafdDeviceBuffer;
    type SparkTicket = Spark;

    fn norm_mode(&self) -> crate::shared::latent_moe::LatentNormMode {
        crate::shared::latent_moe::LatentNormMode::FusedInUp
    }

    fn expert_route(&self, layer: usize) -> Result<crate::shared::latent_moe::LatentExpertRoute> {
        use crate::shared::latent_moe::LatentExpertRoute;
        if self.binding.local[0].config().dense[layer] {
            return Ok(LatentExpertRoute::Dense);
        }
        if self.binding.execution.skip_routed_experts {
            return Ok(LatentExpertRoute::SkipRouted);
        }
        let rtx = self.binding.experts.iter().any(|expert|
            expert.as_ref().is_some_and(|e| e.layers().contains(&layer)));
        Ok(if rtx { LatentExpertRoute::Onboarded } else { LatentExpertRoute::Spark })
    }

    fn on_skip_routed(&mut self, layer: usize) -> Result<()> {
        let _ = self.binding.local[self.owner].route(layer, self.binding.rows, self.binding.execution.usage_phase.get(), None)?;
        Ok(())
    }

    fn route(&mut self, layer: usize, _route: crate::shared::latent_moe::LatentExpertRoute) -> Result<Self::Routes> {
        let phase = self.binding.execution.usage_phase.get();
        let tally = self.binding.execution.expert_usage.as_ref().map(|usage|
            usage.routes(self.binding.local[self.owner].stream().device.id, layer, phase)).transpose()?;
        self.binding.local[self.owner].route_only(layer, self.binding.rows, phase, tally)
    }

    fn latent_down(&mut self, layer: usize, _route: crate::shared::latent_moe::LatentExpertRoute) -> Result<Self::LatentInput> {
        self.binding.local[self.owner].latent_down(layer, self.binding.rows)
    }

    fn dispatch_onboarded(&mut self, layer: usize, canonical: Self::Routes, wire: Self::LatentInput) -> Result<()> {
        self.binding.transfer_planes(self.owner, &[("route ids", canonical.ids.bytes),
            ("route weights", canonical.weights.bytes), ("expert wire", wire.bytes)])?;
        for rank in 0..2 {
            let stream = self.binding.local[rank].stream();
            let expert = self.binding.experts[rank].as_mut().context("Kimi missing TP2 expert rank")?;
            ensure!(expert.shard() == (RtxShard::Tp2 { rank: rank as u8 })
                && expert.device() == stream.device.id && expert.layers().contains(&layer),
                "Kimi TP2 expert shard/device/layers differ from admission");
            require_token_sum(expert.as_ref(), self.binding.rows)?;
            let peer = self.binding.protocol.peer()?;
            // SAFETY: canonical input publication joins this exact lane;
            // weights and scratch survive replay and terminal teardown.
            unsafe { expert.enqueue_phase(self.binding.execution.usage_phase.get(), layer, self.binding.rows,
                ExpertInput::Fp8K32(self.binding.local[rank].buffer("expert wire")?.ptr),
                Routes { ids: self.binding.local[rank].buffer("route ids")?.ptr,
                    weights: self.binding.local[rank].buffer("route weights")?.ptr }, stream.raw,
                &mut || crate::shared::decode_graph::fatal_drain(peer.publish_abort(),
                    "Kimi TP2 expert abort"))?; }
        }
        let experts = [self.binding.experts[0].as_ref().unwrap(), self.binding.experts[1].as_ref().unwrap()];
        let partials = std::array::from_fn(|rank| CuteafdDeviceBuffer {
            ptr: experts[rank].output(), bytes: self.binding.rows * 3584 * 4,
            device_id: experts[rank].device(), flags: 0 });
        // SAFETY: both final FP32 token partials are on the retained
        // producer streams; reduction completes before hidden-slot reuse.
        unsafe { self.binding.protocol.execution.lanes[self.binding.lane].reducer.as_ref().context("Kimi TP2 reducer absent")?.borrow_mut().reduce(
            self.binding.scope, self.binding.protocol.peer()?, self.owner, self.binding.rows, partials,
            self.binding.local[self.owner].buffer("expert combined")?, experts[0].partial(),
            experts[0].partial_layout(self.binding.rows)?) }
    }

    fn dispatch_spark(&mut self, layer: usize, canonical: Self::Routes, wire: Self::LatentInput) -> Result<Self::SparkTicket> {
        if self.owner == 0 {
            self.binding.transfer_planes(0, &[("route ids", canonical.ids.bytes),
                ("route weights", canonical.weights.bytes), ("expert wire", wire.bytes)])?;
        }
        let kind = self.binding.source_kind();
        let routes = cuteafd_ffi::KimiRoutes {
            ids: self.binding.local[1].buffer("route ids")?, weights: self.binding.local[1].buffer("route weights")? };
        let wire = self.binding.local[1].buffer("expert wire")?;
        self.binding.routed.begin(&self.binding.local[1], layer, self.binding.rows, kind, routes, wire)
    }

    fn prepare_shared(&mut self, layer: usize, has_routed: bool) -> Result<()> {
        let dest = if has_routed { "shared output" } else { "delta" };
        if self.binding.local[0].native_ffn(layer)? {
            self.binding.meet_core(layer, true, dest)
        } else {
            self.binding.meet("ffn output", dest)
        }
    }

    fn land_spark(&mut self, _layer: usize, spark: &Self::SparkTicket) -> Result<()> {
        self.binding.routed.finish(&self.binding.local[1], *spark)?;
        if self.owner == 0 {
            self.binding.transfer(1, "expert combined", self.binding.rows * 3584 * 2)?;
        }
        Ok(())
    }

    fn abort_spark(&mut self, _layer: usize, spark: Self::SparkTicket) -> Result<()> {
        self.binding.routed.abort_wave(spark);
        Ok(())
    }

    fn latent_up(&mut self, layer: usize) -> Result<()> {
        let rank = self.owner;
        let output = self.binding.local[rank].latent_up(layer, self.binding.rows)?;
        let other = 1 - rank;
        self.binding.protocol.producers(self.binding.lane, rank)?;
        self.binding.protocol.peer()?.push_to(rank, crate::shared::peer_split::DIRECT, output.ptr,
            self.binding.local[other].buffer("routed output")?.ptr, self.binding.rows * 7168 * 2)?;
        self.binding.protocol.consumer(self.binding.lane, rank)?;
        self.binding.protocol.peer()?.wait(other, crate::shared::peer_split::DIRECT)?;
        self.binding.protocol.consumer(self.binding.lane, other)
    }

    fn combine_routed_and_shared(&mut self, _layer: usize) -> Result<()> {
        for local in self.binding.local.iter_mut() {
            let combined = local.combine_moe(self.binding.rows)?;
            local.adopt("delta", combined, self.binding.rows, 7168)?;
        }
        Ok(())
    }

    fn finalize_shared_only(&mut self, _layer: usize) -> Result<()> {
        Ok(())
    }
}

fn transfer_plane(source: CuteafdDeviceBuffer, destination: CuteafdDeviceBuffer, bytes: usize)
    -> Result<cuteafd_ffi::peer_exchange::PeerPlane> {
    ensure!(bytes > 0 && bytes <= source.bytes && bytes <= destination.bytes
        && bytes % 16 == 0 && !source.ptr.is_null() && !destination.ptr.is_null()
        && (source.ptr as usize | destination.ptr as usize) % 16 == 0
        && source.device_id != destination.device_id, "Kimi canonical transfer extent/device/alignment");
    Ok(cuteafd_ffi::peer_exchange::PeerPlane { source: source.ptr, destination: destination.ptr,
        rows: 1, row_bytes: bytes as u64, source_pitch: bytes as u64, destination_pitch: bytes as u64 })
}

impl<'e, 'a, 's> Bindings<'e, 'a, 's> {
    fn source_kind(&self) -> cuteafd_transport::ExpertV2SourceKind {
        use cuteafd_transport::ExpertV2SourceKind;
        if self.speculative { return ExpertV2SourceKind::MtpVerify; }
        let prefill = self.rows > self.local[0].decode_rows();
        if prefill { ExpertV2SourceKind::Prefill } else { ExpertV2SourceKind::Decode }
    }

    pub fn new(local: &'e mut [LocalLane<'a>], routed: &'e mut RoutedLane<'a>,
        experts: &'e mut [Option<LocalExpert<'a>>], execution: &'e Execution<'a>, peer: Option<&'e PeerExchange<'a>>, hops: Option<&'e HopLink<'a>>,
        scope: &'e SubmissionScope<'s>, lane: usize, rows: usize, speculative: bool) -> Result<Self> {
        let protocol = execution.protocol(peer, hops)?;
        let joins = execution.lanes.get(lane).context("Kimi binding lane outside admission")?;
        ensure!((1..=execution.plan.spec().rows as usize).contains(&rows)
            && local.len() == joins.streams.len() && experts.len() == local.len()
            && execution.plan.modes().len() == local[0].config().layers,
            "Kimi binding row shape or physical rank geometry");
        for rank in 0..local.len() {
            ensure!(Rc::ptr_eq(local[rank].stream(), &joins.streams[rank])
                && local[rank].lane_index() == lane && rows <= local[rank].rows(),
                "Kimi layer binding differs from admitted lane owner");
        }
        if let Some(peer) = peer {
            for rank in 0..local.len() { peer.recv(rank, lane)?; }
            ensure!(peer.slot_bytes() >= rows * 7168 * 2, "Kimi peer slot shorter than hidden rows");
        }
        Ok(Self { execution, scope, local, routed, experts, protocol, lane, rows, speculative, owners: &joins.owners, completed: 0, pending: None, draft: None, tap_first: 0, defer_publication: false, packed: None, bms_units: Vec::new() })
    }

    fn begin_local_ffn(&mut self, layer: usize, owner: Option<usize>) -> Result<FfnTicket> {
        ensure!(owner == Some(0) && self.pending.is_none(), "Kimi single-owner FFN binding");
        let dense = self.local[0].config().dense[layer];
        if !dense { self.local[0].residual(MixSite::Ffn(layer), self.rows)?; }
        let mut coord = LocalLatent { binding: self, shared: None };
        let ticket = crate::shared::latent_moe::begin_latent_routed(&mut coord, layer)?;
        let mut guard = crate::shared::latent_moe::LatentWaveGuard::new(&mut coord, ticket);
        let overlap = {
            let binding = &mut *guard.coord_mut().binding;
            binding.local[0].ffn(layer, binding.rows, binding.speculative)
        };
        if let Err(err) = overlap {
            return Err(guard.abort_with_cause(err));
        }
        let ticket = guard.disarm();
        self.pending = Some(ticket);
        Ok(ticket)
    }

    fn finish_local_ffn(&mut self, layer: usize, ticket: FfnTicket) -> Result<()> {
        crate::shared::latent_moe::finish_latent_routed(
            &mut LocalLatent { binding: self, shared: None },
            layer,
            ticket,
        )?;
        self.local[0].capture_post_ffn(layer, self.rows)?;
        if let Some(draft) = self.draft { draft.tap_at(layer, &mut self.local[0], self.rows, self.tap_first)?; }
        self.pending = None;
        self.completed += 1;
        Ok(())
    }

    fn before_attention(&mut self, layer: usize) -> Result<()> {
        ensure!(layer == self.completed && self.pending.is_none(), "Kimi layer order differs from shared pipeline");
        for local in self.local.iter_mut() {
            if layer == 0 { local.seed(self.rows)?; }
            // Packed members and context buckets stage metadata between the
            // live-row residual and attention; ordinary attention folds it in.
            if self.packed.is_some() || self.execution.plan.modes()[layer] == LayerMode::ContextSplit
                || local.windowed() || !local.attention_resident(layer)?.0 {
                local.residual(MixSite::Attention(layer), self.rows)?;
            }
        }
        Ok(())
    }

    fn attention_rank(&mut self, layer: usize, rank: usize) -> Result<()> {
        let stream = self.local[rank].stream().clone();
        let execution = self.protocol.execution;
        let mut ready = execution.state_ready[layer].borrow_mut();
        if execution.state_pending[layer][rank].get() {
            stream.device.run(|| {
                // SAFETY: ordered chunks share this layer's state. The retained
                // event names the previous exact lane, not a rank-global stream.
                unsafe { stream.device.library.cuda_stream_wait_event(stream.raw, ready[rank].raw) }
            })?;
        }
        if let Some(members) = self.packed.as_ref().filter(|_| execution.bms.is_none()) {
            self.local[rank].attention_packed(layer, members)?;
        } else {
            self.local[rank].attention(layer, self.rows, self.speculative)?;
        }
        ready[rank].record(&stream)?;
        execution.state_pending[layer][rank].set(true);
        Ok(())
    }

    fn publish(&self, source: &str) -> Result<()> {
        // Both publications precede either wait. Every event names this lane,
        // never an assumed rank-global compute stream.
        for rank in 0..2 {
            #[cfg(test)]
            if rank == 1 && fault::take() { return self.inject_half_issued_failure(); }
            self.protocol.producers(self.lane, rank)?;
            self.protocol.peer()?.push(rank, self.lane, self.local[rank].buffer(source)?.ptr,
                self.rows * 7168 * 2)?;
        }
        Ok(())
    }

    fn meet(&mut self, source: &str, destination: &str) -> Result<()> {
        for rank in 0..2 {
            self.protocol.peer()?.wait(rank, self.lane)?;
            self.protocol.peer()?.add(rank, self.local[rank].buffer(source)?.ptr,
                self.protocol.peer()?.recv(rank, self.lane)?, self.local[rank].buffer(destination)?.ptr,
                self.rows * 7168)?;
            self.protocol.consumer(self.lane, rank)?;
        }
        Ok(())
    }

    fn core_pair(&self, layer: usize, ffn: bool) -> Result<CorePair> {
        let exchange = self.protocol.peer()?;
        CorePair::new(CoreShape::new(self.rows)?,
            [self.local[0].core_partial(layer, ffn, self.rows)?, self.local[1].core_partial(layer, ffn, self.rows)?],
            [exchange.recv_buffer(0, self.lane)?, exchange.recv_buffer(1, self.lane)?],
            [exchange.device(0), exchange.device(1)])
    }

    fn publish_core(&self, layer: usize, ffn: bool) -> Result<()> {
        let pair = self.core_pair(layer, ffn)?;
        let plane = if ffn { "ffn output" } else { "attention output" };
        let pushes = pair.publications(|rank| self.local[rank].plane(plane, self.rows, 7168))?;
        let exchange = self.protocol.peer()?;
        for (rank, push) in pushes.into_iter().enumerate() {
            #[cfg(test)]
            if rank == 1 && fault::take() { return self.inject_half_issued_failure(); }
            self.protocol.producers(self.lane, rank)?;
            match push {
                CorePush::Bf16(buffer) => exchange.push(rank, self.lane, buffer.ptr, buffer.bytes)?,
                CorePush::Narrow { source, output } => exchange.push_partial(rank, self.lane, source, output, pair.shape.elements)?,
            }
        }
        Ok(())
    }
    /// Test-only #2543 fault: a half-issued step (rank 0 waits for a push rank 1
    /// never queues) fails the way an RTX expert enqueue does: it publishes the
    /// abort itself, then returns, so the engine's teardown publishes again.
    #[cfg(test)]
    fn inject_half_issued_failure(&self) -> Result<()> {
        let peer = self.protocol.peer()?;
        peer.wait(0, self.lane)?;
        crate::shared::decode_graph::fatal_drain(peer.publish_abort(), "Kimi injected half-issued step abort");
        anyhow::bail!("injected Kimi half-issued step failure (test fault point)")
    }
    /// Trellis and fused FFN partials use BF16; native FP8 down retains F32.
    fn publish_ffn(&self, layer: usize) -> Result<()> {
        if self.local[0].native_ffn(layer)? {
            ensure!(self.local[1].native_ffn(layer)?, "Kimi compact FFN rank formats differ");
            self.publish_core(layer,true)
        } else {
            self.publish("ffn output")
        }
    }
    fn meet_core(&mut self, layer: usize, ffn: bool, destination: &str) -> Result<()> {
        let pair = self.core_pair(layer, ffn)?;
        let exchange = self.protocol.peer()?;
        for (rank, meet) in pair.meets.into_iter().enumerate() {
            exchange.wait(rank, self.lane)?;
            exchange.on(rank, || self.local[rank].reduce_core(layer, ffn, self.rows, meet, exchange, destination,
                exchange.stream(rank)))?;
            self.protocol.consumer(self.lane, rank)?;
        }
        Ok(())
    }

    /// Copies into retained lane operands, not a second exchange ring. Both
    /// producer joins include previous readers before any destination overwrite.
    fn transfer(&self, from: usize, name: &str, bytes: usize) -> Result<()> {
        ensure!(from < 2, "Kimi transfer source rank");
        let to = 1 - from;
        let plane = transfer_plane(self.local[from].buffer(name)?, self.local[to].buffer(name)?, bytes)?;
        self.protocol.producers(self.lane, from)?;
        self.protocol.peer()?.push_to(from, crate::shared::peer_split::DIRECT,
            plane.source, plane.destination, bytes)?;
        self.protocol.consumer(self.lane, from)?;
        self.protocol.peer()?.wait(to, crate::shared::peer_split::DIRECT)?;
        self.protocol.consumer(self.lane, to)
    }

    fn transfer_planes(&self, from: usize, operands: &[(&str, usize)]) -> Result<()> {
        ensure!(from < 2, "Kimi transfer source rank");
        let to = 1 - from;
        let planes = operands.iter().map(|&(name, bytes)| {
            transfer_plane(self.local[from].buffer(name)?, self.local[to].buffer(name)?, bytes)
        }).collect::<Result<Vec<_>>>()?;
        self.protocol.producers(self.lane, from)?;
        self.protocol.peer()?.push_planes(from, crate::shared::peer_split::DIRECT, &planes)?;
        self.protocol.consumer(self.lane, from)?;
        self.protocol.peer()?.wait(to, crate::shared::peer_split::DIRECT)?;
        self.protocol.consumer(self.lane, to)
    }

    /// Called after the shared pipeline, only on the head rank that owns the
    /// output score/norm weights. The other rank's stored history remains intact.
    pub fn output(&mut self, output: Output) -> Result<CuteafdDeviceBuffer> {
        ensure!(self.pending.is_none() && self.completed == self.protocol.execution.plan.modes().len(),
            "Kimi output requested before admitted layer completion");
        let head = self.protocol.execution.plan.spec().head_gpu as usize;
        match output {
            Output::Normalized => self.local[head].residual(MixSite::Output, self.rows),
            Output::Residual => self.local[head].terminal_residual(self.rows),
        }
    }
}

impl LayerKernels for Bindings<'_, '_, '_> {
    fn pack(&mut self, hop: Hop) -> Result<*const c_void> {
        ensure!(matches!(hop.at, HopPoint::Entry | HopPoint::AfterAttention(_)),
            "Kimi split-FFN plan cannot move a residual history arena");
        if hop.at == HopPoint::Entry { self.protocol.execution.entry(self.lane)?; }
        // Owned MLA publishes only its rounded attended delta. Both ranks have
        // already advanced identical residual histories before this hop.
        Ok(self.local[usize::from(hop.from)].buffer("delta")?.ptr)
    }
    fn entry_destination(&mut self, rank: usize) -> Result<*mut c_void> {
        Ok(self.local.get(rank).context("Kimi entry rank")?.buffer("delta")?.ptr)
    }
    fn adopt(&mut self, hop: Hop, residual: *mut c_void) -> Result<()> {
        let rank = usize::from(hop.to);
        if hop.at == HopPoint::Entry {
            ensure!(residual == self.local[rank].buffer("delta")?.ptr, "Kimi entry destination changed");
            return Ok(());
        }
        self.local[rank].adopt("delta", CuteafdDeviceBuffer { ptr: residual,
            bytes: self.rows * 7168 * 2, device_id: self.local[rank].stream().device.id, flags: 0 }, self.rows, 7168)
    }
    fn heads(&mut self, layer: usize) -> Result<()> {
        self.before_attention(layer)?;
        for rank in 0..2 { self.attention_rank(layer, rank)?; }
        if self.local[0].native_attention(layer)? {
            ensure!(self.local[1].native_attention(layer)?,"Kimi K6 attention rank formats differ");
            self.publish_core(layer,false)?;self.meet_core(layer,false,"delta")
        } else {
            self.publish("attention output")?;
            self.meet("attention output", "delta")
        }
    }
    fn context(&mut self, layer: usize, _: usize) -> Result<()> {
        self.before_attention(layer)?;
        struct Pair<'b, 'e, 'a, 's> {
            binding: &'b mut Bindings<'e, 'a, 's>,
            layer: usize,
            member: Option<usize>,
        }
        impl ContextRankKernels for Pair<'_, '_, '_, '_> {
            fn wait_prior_commit(&mut self, reader: usize, owner: usize) -> Result<()> {
                let execution = self.binding.protocol.execution;
                if execution.state_pending[self.layer][owner].get() {
                    let ready = execution.state_ready[self.layer].borrow();
                    let stream = self.binding.local[reader].stream();
                    stream.device.run(|| {
                        // SAFETY: the event and both exact compute streams are
                        // retained by Execution; cross-device waits are allowed.
                        unsafe { stream.device.library.cuda_stream_wait_event(stream.raw, ready[owner].raw) }
                    })?;
                }
                Ok(())
            }
            fn paired_prefill(&mut self) -> Result<bool> {
                let Some(pair) = &self.binding.execution.bms else { return Ok(false); };
                ensure!(self.binding.packed.is_none() && self.binding.lane == 0,
                    "Kimi BMS requires an isolated attention member");
                pair.layer(self.binding.local, self.layer, self.binding.rows, &self.binding.bms_units,
                    self.binding.speculative, self.member)?;
                Ok(true)
            }
            fn gathered_dsa_rows(&self) -> Option<usize> {
                self.binding.local[0].context_gathered_dsa().then_some(self.binding.rows)
            }
            fn prepare_dsa(&mut self, rank: usize) -> Result<()> {
                self.binding.local[rank].context_gathered_stage(self.layer, self.binding.rows, Some(true))
            }
            fn select_dsa(&mut self, rank: usize, first: usize, rows: usize, merge: bool) -> Result<()> {
                self.binding.local[rank].context_dsa_chunk(self.layer, first, rows, merge)
            }
            fn attention_commit(&mut self, rank: usize) -> Result<()> {
                if self.gathered_dsa_rows().is_some() {
                    return self.binding.local[rank].context_gathered_stage(self.layer, self.binding.rows, Some(false));
                }
                if let Some(members) = &self.binding.packed {
                    self.binding.local[rank].attention_packed(self.layer, members)
                } else {
                    self.binding.local[rank].context_attention(self.layer, self.binding.rows, self.binding.speculative)
                }
            }
            fn record_commit(&mut self, rank: usize) -> Result<()> {
                let execution = self.binding.protocol.execution;
                execution.state_ready[self.layer].borrow_mut()[rank]
                    .record(self.binding.local[rank].stream())?;
                execution.state_pending[self.layer][rank].set(true);
                Ok(())
            }
        }
        let paired = self.execution.bms.is_some();
        if (paired || self.local[0].context_dsa_diagnostic()) && self.packed.is_some() {
            let members = self.packed.take().context("Kimi packed context members absent")?;
            let total = self.rows;
            let saved = self.local.iter().map(LocalLane::save_context_member).collect::<Vec<_>>();
            let result: Result<()> = (|| {
                let mut first = 0;
                for (index, member) in members.iter().enumerate() {
                    for local in self.local.iter_mut() { local.stage_context_member(member, first, paired)?; }
                    self.rows = LocalLane::context_member_rows(member);
                    context_pair_with(&mut Pair { binding: self, layer, member: Some(index) })?;
                    self.local[0].context_dsa_dump(layer, self.rows)?;
                    first += self.rows;
                }
                Ok(())
            })();
            self.rows = total;
            for (local, saved) in self.local.iter_mut().zip(saved) { local.restore_context_member(saved); }
            self.packed = Some(members);
            result?;
        } else {
            context_pair_with(&mut Pair { binding: self, layer, member: None })?;
            // Diagnostic only: both peers have enqueued before either readback.
            self.local[0].context_dsa_dump(layer, self.rows)?;
        }
        // Both whole-step replays must be queued before ordinary producer
        // joins, otherwise rank 0's device wait can block rank 1's publication.
        if self.local[0].native_attention(layer)? {
            ensure!(self.local[1].native_attention(layer)?, "Kimi K6 attention rank formats differ");
            self.publish_core(layer,false)?; self.meet_core(layer, false, "delta")
        } else {
            self.publish("attention output")?;
            self.meet("attention output", "delta")
        }
    }
    fn owned(&mut self, layer: usize, gpu: usize) -> Result<()> {
        ensure!(gpu < self.local.len(), "Kimi attention owner rank");
        self.before_attention(layer)?;
        self.attention_rank(layer, gpu)?;
        let delta = self.local[gpu].buffer("attention output")?;
        self.local[gpu].adopt("delta", delta, self.rows, 7168)
    }
    fn ffn(&mut self, layer: usize, owner: Option<usize>) -> Result<()> {
        let ticket = self.begin_ffn(layer, owner)?;
        self.finish_ffn(layer, ticket)
    }
}

impl PipelineKernels for Bindings<'_, '_, '_> {
    type FfnTicket = FfnTicket;
    fn state_owners(&self, layer: usize) -> Result<AttentionStateOwners<'_>> {
        let owners = self.owners.get(layer).context("Kimi layer census outside inventory")?;
        Ok(AttentionStateOwners { weights: &owners.weights, kv: &owners.kv, indexer: owners.indexer.as_deref(), compressor: None })
    }
    fn begin_ffn(&mut self, layer: usize, owner: Option<usize>) -> Result<FfnTicket> {
        if self.local.len() == 1 { return self.begin_local_ffn(layer, owner); }
        ensure!(owner.is_none() && self.pending.is_none(), "Kimi FFN owner or unfinished wave");
        let dense = self.local[0].config().dense[layer];
        if !dense {
            for local in self.local.iter_mut() { local.residual(MixSite::Ffn(layer), self.rows)?; }
        }
        let owner = if dense { 0 } else { super::weights::routed_owner(self.local[0].config(), layer)? };
        let mut coord = Tp2Latent { binding: self, owner };
        let ticket = crate::shared::latent_moe::begin_latent_routed(&mut coord, layer)?;
        let mut guard = crate::shared::latent_moe::LatentWaveGuard::new(&mut coord, ticket);
        let overlap = (|| -> Result<()> {
            let has_spark = guard.ticket().spark().is_some();
            let binding = &mut *guard.coord_mut().binding;
            if has_spark {
                binding.local[1].ffn(layer, binding.rows, binding.speculative)?;
                binding.local[0].ffn(layer, binding.rows, binding.speculative)?;
            } else {
                for local in binding.local.iter_mut() { local.ffn(layer, binding.rows, binding.speculative)?; }
            }
            if !binding.defer_publication { binding.publish_ffn(layer)?; }
            Ok(())
        })();
        if let Err(err) = overlap {
            return Err(guard.abort_with_cause(err));
        }
        let ticket = guard.disarm();
        self.pending = Some(ticket);
        Ok(ticket)
    }
    fn finish_ffn(&mut self, layer: usize, ticket: FfnTicket) -> Result<()> {
        if self.pending != Some(ticket) || ticket.layer != layer {
            if let Some(&spark) = ticket.spark().or_else(|| self.pending.as_ref().and_then(FfnTicket::spark)) {
                self.routed.abort_wave(spark);
            }
            self.pending = None;
            anyhow::bail!("Kimi FFN ticket differs from pending layer");
        }
        self.pending = None;
        if self.local.len() == 1 { return self.finish_local_ffn(layer, ticket); }
        let mut coord = Tp2Latent { binding: self, owner: 0 };
        let mut guard = crate::shared::latent_moe::LatentWaveGuard::new(&mut coord, ticket);
        let owner = (|| -> Result<usize> {
            let binding = &mut *guard.coord_mut().binding;
            if binding.defer_publication {
                binding.publish_ffn(layer)?;
            }
            if binding.local[0].config().dense[layer] {
                Ok(0)
            } else {
                super::weights::routed_owner(binding.local[0].config(), layer)
            }
        })();
        let owner = match owner {
            Ok(owner) => owner,
            Err(err) => return Err(guard.abort_with_cause(err)),
        };
        guard.coord_mut().owner = owner;
        let ticket = guard.disarm();
        crate::shared::latent_moe::finish_latent_routed(&mut coord, layer, ticket)?;
        self.local[0].capture_post_ffn(layer, self.rows)?;
        // Checkpoint taps are the completed decoder prefix plus final FFN
        // delta, before the following residual mixer or final output norm.
        if let Some(draft) = self.draft { draft.tap_at(layer, &mut self.local[0], self.rows, self.tap_first)?; }
        self.completed += 1;
        Ok(())
    }
}

#[derive(Default, Clone, Copy)]
struct UnitState { completed: usize }

/// Each unit owns its rows of the lane's operands: selecting a unit points
/// every row plane (residual arena, delta, outputs, router/wire, K6 partials)
/// at its rows, so another unit's hooks never touch them. Attention metadata
/// are immutable per-unit banks; the phase arena is rewritten inside each hook.
struct UnitHooks<'h, 'e, 'a, 's> {
    binding: Bindings<'e, 'a, 's>,
    protocol: &'h Protocol<'e, 'a>,
    state: Vec<UnitState>,
    consumed: Vec<Vec<usize>>,
}

impl UnitHooks<'_, '_, '_, '_> {
    fn select(&mut self, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        for local in self.binding.local.iter_mut() {
            local.select_subwave(Some(unit.rows.clone()))?;
            local.select_core_view_unit(unit.index, unit.rows.len())?;
        }
        self.binding.rows = unit.rows.len();
        self.binding.completed = self.state[unit.index].completed;
        self.binding.tap_first = unit.rows.start;
        Ok(())
    }
}

impl crate::shared::prefill_pipeline::PrefillHooks for UnitHooks<'_, '_, '_, '_> {
    type Ticket = FfnTicket;
    fn route(&self, layer: usize) -> crate::shared::prefill_pipeline::FfnRoute {
        // Dense and RTX-resident layers complete inside one hook; the Spark
        // ones hold a wave across hooks.
        let cfg = self.binding.local[0].config();
        let rtx = self.binding.experts.iter().any(|expert| expert.as_ref().is_some_and(|e| e.layers().contains(&layer)));
        if cfg.dense[layer] || rtx || self.binding.execution.skip_routed_experts { crate::shared::prefill_pipeline::FfnRoute::Local }
        else { crate::shared::prefill_pipeline::FfnRoute::Spark }
    }
    fn begin_unit(&mut self, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        ensure!(unit.layers.start == 0 && unit.sequence == 0, "Kimi units run every layer of one sequence");
        Ok(())
    }
    fn attention(&mut self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        self.select(unit)?;
        self.binding.pending = None;
        crate::shared::peer_split::attention::pipeline_attention(self.protocol, &self.binding.protocol.execution.plan,
            layer, 0, unit.rows.len(), &mut self.binding, &mut self.consumed[unit.index])?;
        Ok(())
    }
    fn local_ffn(&mut self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        self.select(unit)?;
        self.binding.pending = None;
        let ticket = self.binding.begin_ffn(layer, (self.binding.local.len() == 1).then_some(0))?;
        self.binding.finish_ffn(layer, ticket)?;
        self.state[unit.index].completed += 1;
        Ok(())
    }
    fn send_experts(&mut self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit) -> Result<FfnTicket> {
        self.select(unit)?;
        self.binding.pending = None;
        let ticket = self.binding.begin_ffn(layer, (self.binding.local.len() == 1).then_some(0))?;
        self.binding.pending = None;
        Ok(ticket)
    }
    fn land_experts(&mut self, layer: usize, unit: &crate::shared::prefill_pipeline::Unit, ticket: FfnTicket)
        -> Result<()> {
        self.binding.pending = Some(ticket);
        self.select(unit)?;
        self.binding.finish_ffn(layer, ticket)?;
        self.state[unit.index].completed += 1;
        Ok(())
    }
    fn end_unit(&mut self, unit: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        self.select(unit)?;
        crate::shared::peer_split::attention::pipeline_hops(self.protocol, &self.binding.protocol.execution.plan,
            HopPoint::Exit, 0, unit.rows.len(), &mut self.binding, &mut self.consumed[unit.index])?;
        self.binding.output(Output::Normalized)?;
        Ok(())
    }
    fn commit_unit(&mut self, _: &crate::shared::prefill_pipeline::Unit) -> Result<()> {
        // The caller publishes the frontier after the whole call, or after
        // selecting and committing the verified prefix.
        Ok(())
    }
}
