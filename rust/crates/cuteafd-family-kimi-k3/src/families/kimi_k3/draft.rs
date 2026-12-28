//! Kimi's binding of the shared MLA DFlash executor to local or remote streams.
use cuteafd_loader_kimi_k3::families::kimi_k3::core::{FP8_DRAFT_HEAD_GROUP, K6_DRAFT_HEAD_GROUP};
use super::{weights::GlobalWeights,draft_common::CommonDraft};
use crate::shared::{draft::remote::{Prepared, RemoteBridge}, fp8_linear::{Fp8Rows, Fp8Scales},
    memory::{device::{Allocation, DeviceOwner, Stream}, Tag}, peer_split::{RankDevice, TerminalState},
    speculation::dflash::{ContextRow, DflashDrafter, Draft, DraftSeq, TargetHead, TAP_ROWS}};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{GqaPlaneKvLayout, KvPrecision, MlaKvFormat, MlaKvLayout, PhysicalKvLayout, ResolvedMlaDrafter, resolve_active_mla_draft_kv};
use cuteafd_ffi::{CuteafdDeviceBuffer, programs::Programs};
use cuteafd_loader_plan::{draft_representation::GlmDraftCapacity, draft_representation::GlmDraftRepresentation};
use cuteafd_loader_kimi_k3::{families::kimi_k3::draft::DraftLayout, families::kimi_k3::records::DraftKv};
use cuteafd_loader_placement::placement::Demand;
use cuteafd_loader_plan::{formats::dflash::MlaDflashConfig, formats::dflash::MlaDraftRuntimeLayout};
use std::{cell::{Cell, RefCell}, path::PathBuf, rc::Rc};

#[derive(Clone, Debug)]
pub struct Options {
    pub snapshot: PathBuf,
    pub fp8: bool,
    pub tp2_dflash: bool,
    pub cache_format: cuteafd_core::MlaKvLayout,
    pub context_window: usize,
    /// `DRAFT_KV_CACHE`, for either kind of drafter: [`Options::kv`] resolves it for this one.
    pub draft_kv_cache: KvPrecision,
}

/// The MLA DFlash2 record of `DRAFT_KV_CACHE=precision`: windowed, so `bf16`, `fp8` or `i8`.
fn mla_record(precision: KvPrecision) -> Result<MlaKvLayout> {
    Ok(match precision {
        KvPrecision::Bf16 => MlaKvLayout::Bf16,
        KvPrecision::Fp8 => MlaKvLayout::Fp8,
        KvPrecision::I8 => MlaKvLayout::I8,
        KvPrecision::I4 | KvPrecision::I4m | KvPrecision::I4mr =>
            bail!("Kimi MLA drafter rings are windowed (bf16, fp8, i8): DRAFT_KV_CACHE={precision} has no record"),
    })
}

/// A `--draft-kv-cache` value (a clap `value_parser`): `bf16`, `fp8`, and `i8` once this build
/// serves Kimi's integer records.
pub fn parse_kv(value: &str) -> Result<KvPrecision> {
    let precision = value.parse::<KvPrecision>()?;
    mla_record(precision)?.kimi("kimi_k3 DFlash2")?;
    Ok(precision)
}

impl Options {
    /// The kind of drafter this checkpoint is, with the record its MLA rings store.
    pub fn kv(&self) -> Result<DraftKv> {
        let mla = MlaKvLayout::resolve(MlaKvFormat::content(self.draft_kv_cache))?;
        let resolved = cuteafd_loader_kimi_k3::families::kimi_k3::records::resolve_draft_kv_from_snapshot(&self.snapshot, mla)?;
        if matches!(resolved, DraftKv::Mla(_)) {
            mla_record(self.draft_kv_cache)?;
        }
        Ok(resolved)
    }

    /// Block dSpark's GQA planes. No integer MLA record has one.
    fn planes(&self) -> Result<GqaPlaneKvLayout> {
        let mla = MlaKvLayout::resolve(MlaKvFormat::content(self.draft_kv_cache))?;
        resolve_active_mla_draft_kv(
            "Kimi",
            mla,
            ResolvedMlaDrafter::NonMla { kind: "block dSpark", supported: "GQA planes (bf16, fp8)" },
        )?;
        match self.draft_kv_cache {
            KvPrecision::Bf16 => Ok(GqaPlaneKvLayout::Bf16),
            KvPrecision::Fp8 => Ok(GqaPlaneKvLayout::Fp8),
            KvPrecision::I8 | KvPrecision::I4 | KvPrecision::I4m | KvPrecision::I4mr => unreachable!("integer draft rejected by resolve_active_mla_draft_kv"),
        }
    }

    pub fn representation(&self) -> GlmDraftRepresentation {
        if self.fp8 { GlmDraftRepresentation::Fp8Only } else { GlmDraftRepresentation::Bf16Only }
    }

    /// Exact verify widths with startup graphs: anchor plus a full draft block.
    pub fn verify_rows(&self) -> Result<usize> {
        if crate::shared::speculation::block_dspark::is_dspark(&self.snapshot)? {
            return Ok(cuteafd_loader_plan::formats::block_dspark::BlockDsparkConfig::read(&self.snapshot)?.block + 1);
        }
        Ok(MlaDflashConfig::read(&self.snapshot)?.block)
    }

    pub fn layout(&self,slots:usize,context:usize,sms:usize,head_rank:usize)->Result<DraftLayout> {
        if crate::shared::speculation::block_dspark::is_dspark(&self.snapshot)? {
            ensure!(!self.tp2_dflash,"block dSpark uses physical GQA head splits, not TP2_DFLASH");
            let planes=self.planes()?;
            if head_rank==1 && self.context_window==0 && cuteafd_loader_plan::formats::block_dspark::BlockDsparkConfig::read(&self.snapshot)?.window.is_some() {
                let rank=|rank|cuteafd_loader_plan::formats::block_dspark::BlockDsparkRuntimeLayout::for_rank_representation(
                    &self.snapshot,slots,slots.min(8),sms,&format!("kimi/draft/{rank}"),planes,rank,2,head_rank,self.representation());
                return Ok(DraftLayout::BlockTp2 { ranks:Box::new([rank(0)?,rank(1)?]),lead:head_rank });
            }
            return Ok(DraftLayout::Block(cuteafd_loader_plan::formats::block_dspark::BlockDsparkRuntimeLayout::with_context(
                &self.snapshot,slots,slots.min(8),sms,&format!("kimi/draft/{head_rank}"),planes,self.representation(),
                context,slots.checked_mul(context).context("block draft pool overflow")?,self.context_window)?));
        }
        ensure!(self.context_window==0,"DRAFT_CONTEXT_WINDOW currently requires a Kimi block DSpark drafter");
        let cfg=MlaDflashConfig::read(&self.snapshot)?;
        Ok(cfg.serving_runtime_layout(self.representation(),GlmDraftCapacity::new(slots,slots.min(8),cfg.block)?,
            context,slots.checked_mul(context).context("draft pool overflow")?,sms,Fp8Rows::W8a16.code() as u8,
            mla_record(self.draft_kv_cache)?)?.with_context_split(self.tp2_dflash)?.into())
    }

}

/// The target's tap staging holds one prefill call's `rows` (the lane rows).
pub fn bridge_demands(layout: &DraftLayout, rows: usize) -> Result<Vec<Demand>> {
    cuteafd_loader_kimi_k3::families::kimi_k3::draft::bridge_demands(layout, rows, 2)
}

/// Bridge inputs always live on target rank zero, even when the drafter runs remotely.
pub(super) fn allocate_bridge_input<'a>(device: crate::shared::memory::device::Device<'a>,
    demands: &[Demand], name: &str) -> Result<Allocation<'a>> {
    let demand = demands.iter().find(|d| d.gpu == 0 && d.group == name)
        .context("Kimi draft bridge inventory missing")?;
    let _owner = cuteafd_ffi::memory_ledger::owner(&demand.group);
    Allocation::new(device, usize::try_from(demand.bytes)?, Tag::drafter_workspace("kimi/draft-bridge"))
}

/// Field order is intentional: the common executor drops before its borrowed
/// target weights, including on partial startup failure.
struct Owners<D, T> { draft: D, target: T }

/// Local drafting uses an ordinary retained stream, never a same-device peer exchange.
enum Bridge<'a> {
    Remote(RemoteBridge<'a>),
    Local { stream: Stream<'a>, terminal: Cell<TerminalState> },
}

impl<'a> Bridge<'a> {
    fn stream(&self) -> &Stream<'a> {
        match self { Self::Remote(bridge) => &bridge.stream, Self::Local { stream, .. } => stream }
    }
    fn require_live(&self) -> Result<()> {
        match self {
            Self::Remote(bridge) => bridge.require_live(),
            Self::Local { terminal, .. } => {
                ensure!(terminal.get() == TerminalState::Active, "Kimi local draft is terminal ({:?})", terminal.get());
                Ok(())
            }
        }
    }
    fn abort(&self) -> Result<()> {
        match self {
            Self::Remote(bridge) => bridge.publish_abort(),
            Self::Local { terminal, .. } => {
                if terminal.get() == TerminalState::Active { terminal.set(TerminalState::Aborting); }
                Ok(())
            }
        }
    }
    fn finish_request(&self) -> Result<()> {
        self.require_live()?;
        match self { Self::Remote(bridge) => bridge.finish_request(), Self::Local { .. } => Ok(()) }
    }
    fn copy_local(&self, destination: CuteafdDeviceBuffer, source: CuteafdDeviceBuffer,
        bytes: usize, producer: Option<&crate::shared::memory::device::Event<'a>>) -> Result<()> {
        self.require_live()?;
        let Self::Local { stream, .. } = self else { anyhow::bail!("Kimi local copy requires a local bridge") };
        ensure!(source.device_id == stream.device.id && destination.device_id == stream.device.id
            && bytes <= source.bytes && bytes <= destination.bytes,
            "Kimi local draft copy exceeds actual device owners");
        stream.device.run(|| {
            // SAFETY: the adapter retains both buffers, the event and this stream
            // through its terminal drain; readers follow this copy on the same stream.
            unsafe {
                if let Some(event) = producer { stream.device.library.cuda_stream_wait_event(stream.raw, event.raw)?; }
                stream.device.library.copy_d2d_async(destination, source, bytes, stream.raw)
            }
        })
    }
    fn synchronize(&self) -> Result<()> {
        match self { Self::Remote(bridge) => bridge.synchronize(), Self::Local { stream, .. } => stream.drain() }
    }
    fn finish_terminal(&self, drained: bool) {
        match self {
            Self::Remote(bridge) => bridge.finish_terminal(drained),
            Self::Local { terminal, .. } if terminal.get() == TerminalState::Aborting => {
                terminal.set(if drained { TerminalState::Drained } else { TerminalState::Retained });
            }
            Self::Local { .. } => {}
        }
    }
    fn checked<T>(&self, work: impl FnOnce() -> Result<T>) -> Result<T> {
        self.require_live()?;
        let result = work();
        if result.is_err() {
            crate::shared::decode_graph::fatal_drain(self.abort(), "Kimi draft abort publication");
        }
        result
    }
}

/// Startup-only peer copy preserves the checkpoint's native BF16/K4/K6/K8 bytes.
/// All planes retain one independently admitted drafter weight arena.
pub(super) struct HeadReplica<'a> {
    bf16: Option<Allocation<'a>>,
    fp8: Option<crate::shared::native_attention::NativeAttentionWeights<'a>>,
    core: Option<crate::shared::dense_trellis::CoreWeights<'a>>,
}
impl<'a> HeadReplica<'a> {
    pub(super) fn allocate(device: crate::shared::memory::device::Device<'a>,
        layout: cuteafd_loader_placement::serving_capacity::WeightArenaLayout,
        core: &cuteafd_loader_kimi_k3::families::kimi_k3::core::CoreInventory) -> Result<Self> {
        let arena = crate::shared::memory::weight_arena::DeviceWeightArena::new(device, layout,
            cuteafd_core::memory_layout::ArenaTag::drafter_weights("kimi/draft-head"))?;
        if let Some(head) = core.get_weight("language_model.lm_head") {
            let layout = cuteafd_loader_placement::formats::trellis_core::CoreWeightLayout::new(head,
                cuteafd_loader_io::formats::dense_trellis::TrellisSide::Output, 0, 1)?;
            let mut planes = layout.arena_tensors("head")?.into_iter()
                .map(|(name, bytes)| arena.view(&name, bytes)).collect::<Result<Vec<_>>>()?.into_iter();
            Ok(Self { bf16: None, fp8: None, core: Some(crate::shared::dense_trellis::CoreWeights {
                payload: planes.next().unwrap(), suh: planes.next().unwrap(), svh: planes.next().unwrap(),
                shape: layout.shape, side: layout.side, bits: layout.bits, codebook: layout.codebook }) })
        } else if let Some(layout) = core.fp8_head()? {
            let plane = |name| -> Result<_> { Ok(crate::shared::memory::DeviceAllocation::from_allocation(
                arena.view(name, arena.layout().view(name).context("Kimi FP8 replica plane missing")?.bytes())?)) };
            Ok(Self { bf16: None, core: None, fp8: Some(crate::shared::native_attention::NativeAttentionWeights {
                layout, values: plane("head.values")?, scales: Some(plane("head.scales")?),
            }) })
        } else {
            Ok(Self { bf16: Some(arena.view("head", arena.layout().view("head").unwrap().bytes())?), core: None, fp8: None })
        }
    }
    fn copy(&self, source: &GlobalWeights<'a>, stream: &Stream<'a>) -> Result<()> {
        let copy = |destination: CuteafdDeviceBuffer, source: CuteafdDeviceBuffer| -> Result<()> {
            ensure!(destination.bytes == source.bytes, "Kimi native head replica extent changed");
            stream.device.run(|| {
                // SAFETY: startup drained the source stream; both retained arenas survive
                // the destination drain below, before any graph or request can read them.
                unsafe { stream.device.library.copy_peer_async(destination, source, source.bytes, stream.raw) }
            })
        };
        if let Some(destination) = &self.core {
            let source = source.core_head.as_ref().context("Kimi native head replica source missing")?;
            ensure!(destination.shape == source.shape && destination.bits == source.bits
                && destination.codebook == source.codebook && destination.side == source.side,
                "Kimi native head replica format changed");
            copy(destination.payload.buffer, source.payload.buffer)?;
            copy(destination.suh.buffer, source.suh.buffer)?;
            copy(destination.svh.buffer, source.svh.buffer)?;
        } else if let Some(destination) = &self.fp8 {
            let source = source.fp8_head.as_ref().context("Kimi FP8 replica source absent")?;
            ensure!(destination.layout == source.layout, "Kimi FP8 replica layout changed");
            copy(destination.values.buffer, source.values.buffer)?;
            copy(destination.scales.as_ref().context("Kimi FP8 replica scales absent")?.buffer,
                source.scales.as_ref().context("Kimi FP8 source scales absent")?.buffer)?;
        } else { copy(self.bf16.as_ref().unwrap().buffer, source.buffer("head")?)?; }
        stream.drain()
    }
}

pub struct NativeDraft<'a> {
    hidden_stream: cuteafd_loader_kimi_k3::families::kimi_k3::draft::DraftHiddenStream,
    head_replica: Option<HeadReplica<'a>>,
    // Copy fences must retire before either rank's draft stream/planes drop.
    block_marks:Vec<crate::shared::speculation::block_dspark::WindowSnapshots<'a>>,
    owners: Owners<DeviceOwner<'a, CommonDraft<'a>>, Option<Vec<Rc<GlobalWeights<'a>>>>>,
    taps: Allocation<'a>,
    ids: Allocation<'a>,
    input: Allocation<'a>,
    // Bridge controls and its stream outlive all common/target staging owners.
    bridge: Bridge<'a>,
    target_streams: Vec<Rc<Stream<'a>>>,
    producer: RefCell<crate::shared::memory::device::Event<'a>>,
    consumed: RefCell<crate::shared::memory::device::Event<'a>>,
    context_pending: Cell<bool>,
    window_marks: Option<Rc<Allocation<'a>>>,
    window_bytes: usize,
    programs: &'a Programs<'a>,
    /// The drafter owns a head program and scratch at its admitted row capacity;
    /// only the immutable target head weights are shared with the target lane.
    fp8_head: Option<(crate::shared::target_head::BlockFp8Head<'a>, Allocation<'a>)>,
    k6_head: Option<(crate::shared::dense_trellis::Projection<'a>, crate::shared::dense_trellis::ProjectionScratch<'a>)>,
    cache_format: cuteafd_core::MlaKvLayout,
    marks: usize,
}

// Kimi constructs this owner before loading target weights. Shared post-target
// drafters retain their DraftLoad default instead of inheriting Kimi's chronology.
pub(super) fn common_draft_receipts(draft: &DflashDrafter<'_>,
    devices: cuteafd_loader_placement::placement::planner::CoordinatorDevices<'_>)
    -> Result<Vec<cuteafd_loader_placement::placement::planner::Receipt>> {
    draft.allocation_receipts_with_lifetime(devices, "kimi.draft",
        cuteafd_loader_placement::placement::planner::Lifetime::RESIDENT)
}

impl<'a> NativeDraft<'a> {
    pub fn allocation_receipts(&self, devices: cuteafd_loader_placement::placement::planner::CoordinatorDevices<'_>)
        -> Result<Vec<cuteafd_loader_placement::placement::planner::Receipt>> {
        let mut receipts = self.owners.draft.device.run(|| self.owners.draft.allocation_receipts(devices))?;
        if let Some(replica) = &self.head_replica {
            let mut inventory = crate::shared::memory::receipts::Inventory::new(devices, "kimi.draft-head",
                cuteafd_loader_placement::placement::planner::Lifetime::RESIDENT, cuteafd_core::memory_layout::Category::Drafter, "native draft head replica");
            if let Some(owner) = &replica.bf16 { owner.inventory(&mut inventory, "head")?; }
            if let Some(owner) = &replica.core {
                for (name, plane) in [("trellis", &owner.payload), ("suh", &owner.suh), ("svh", &owner.svh)] {
                    plane.inventory(&mut inventory, name)?;
                }
            }
            if let Some(head) = &replica.fp8 {
                head.values.inventory(&mut inventory, "head.values")?;
                head.scales.as_ref().context("Kimi FP8 replica scales absent")?.inventory(&mut inventory, "head.scales")?;
            }
            receipts.extend(inventory.receipts);
        }
        Ok(receipts)
    }

    pub fn load(admission: &mut super::admission::Admission<'a>,
        programs: &'a Programs<'a>, options: &Options, streams: [Rc<Stream<'a>>; 2],
        layout: &DraftLayout) -> Result<Self> {
        Self::load_for_ranks(admission, programs, options, streams.to_vec(), layout, None)
    }

    pub fn load_for_ranks(admission: &mut super::admission::Admission<'a>,
        programs: &'a Programs<'a>, options: &Options, streams: Vec<Rc<Stream<'a>>>,
        layout: &DraftLayout,
        exchange: Option<([Rc<Stream<'a>>; 2], Rc<crate::shared::peer_split::PeerExchange<'a>>)>) -> Result<Self> {
        let hidden_stream = cuteafd_loader_kimi_k3::families::kimi_k3::draft::DraftHiddenStream::read(&options.snapshot)?;
        ensure!(hidden_stream == layout.hidden_stream(), "Kimi draft hidden stream differs from admitted checkpoint fact");
        ensure!(options.kv()? == layout.draft_kv(), "Kimi draft options/admission cache records differ");
        if let DraftLayout::Mla(layout) = layout {
            ensure!(layout.paged_cache().record_bytes == layout.cache_format().record_bytes(),
                "Kimi draft ring stride differs from its record");
        }
        ensure!(matches!(streams.len(), 1 | 2)
            && (streams.len() == 1 || streams[0].device.id != streams[1].device.id),
            "Kimi draft requires one or two distinct physical owners");
        let head = usize::from(cuteafd_loader_plan::placement::draft::home(&admission.placement)
            .context("Kimi admitted draft home absent")?);
        ensure!(head < streams.len(), "Kimi admitted draft home outside physical ranks");
        let ranks = streams.iter().map(|s| RankDevice { device: s.device.id, stream: s.raw }).collect::<Vec<_>>();
        let library = streams[0].device.library;
        let bridge = if head == 0 {
            Bridge::Local { stream: Stream::new(streams[0].device)?, terminal: Cell::new(TerminalState::Active) }
        } else {
            Bridge::Remote(RemoteBridge::new(Prepared::new(library, ranks[0], ranks[head], head,
                "kimi-remote-mla-dflash", crate::shared::draft::remote::decode_extent(
                    layout.capacity().block_rows, layout.target_hidden(), layout.target_vocab(), head)?)?))
        };
        let head_replica = admission.allocate_draft_head(bridge.stream().device)?;
        // Recording preserves admitted allocation order; mount and push both
        // stream through bounded STEP_BYTES staging without prefetching the file.
        let mut draft = match layout {
            DraftLayout::Mla(_) => {
                let draft=admission.allocate_draft(bridge.stream().device,programs,&options.snapshot,
                    bridge.stream().raw,options.representation(),Fp8Scales::Amax,Fp8Rows::W8a16,exchange)?;
                let device=draft.device;
                device.own(|| Ok(CommonDraft::Mla(draft.into_inner())))?
            }
            DraftLayout::Block(_) => admission.allocate_block_draft(bridge.stream().device,programs,
                &options.snapshot,bridge.stream().raw)?,
            DraftLayout::BlockTp2 { .. }=>admission.allocate_block_tp2(bridge.stream().device,programs,
                &options.snapshot,bridge.stream().raw)?,
        };
        draft.bind_cooperative_producers(&ranks)?;
        let demands = cuteafd_loader_kimi_k3::families::kimi_k3::draft::bridge_demands(
            layout, admission.lane_rows(), streams.len())?;
        let device = streams[0].device;
        let marks = usize::try_from(admission.mark_selection.slots)?;
        let window_bytes = layout.window_mark_bytes()?;
        let mut block_marks=Vec::new();
        let window_marks=if draft.is_block() {
            let devices=streams.iter().map(|s|s.device).collect::<Vec<_>>();
            let backings=admission.allocate_block_marks(&devices)?;
            if marks>0 && window_bytes>0 {
                let readers=draft.block_readers()?;
                let planes=draft.block_window_planes(0)?;
                for backing in backings {
                    let reader=*readers.iter().find(|r|r.device==backing.device.id).context("block mark producer absent")?;
                    let extents=planes.iter().filter(|p|p.device_id==reader.device).map(|p|p.bytes).collect();
                    block_marks.push(crate::shared::speculation::block_dspark::WindowSnapshots::with_backing(
                        reader,backing,extents,marks)?);
                }
            }
            None
        } else { admission.allocate_draft_marks(streams[head].device)? };
        let cache_format=match layout { DraftLayout::Mla(layout)=>layout.cache_format(),_=>options.cache_format };
        Ok(Self { hidden_stream, head_replica,
            block_marks,window_marks, window_bytes, programs, k6_head: None, fp8_head: None, cache_format, marks, owners: Owners { draft, target: None },
            taps: allocate_bridge_input(device, &demands, "DFlash bridge taps")?,
            ids: allocate_bridge_input(device, &demands, "DFlash bridge input ids")?,
            input: allocate_bridge_input(device, &demands, "DFlash bridge gathered input")?,
            bridge, producer: RefCell::new(crate::shared::memory::device::Event::new(device)?),
            consumed: RefCell::new(crate::shared::memory::device::Event::new(streams[head].device)?),
            context_pending: Cell::new(false), target_streams: streams })
    }

    pub fn cache_format(&self) -> cuteafd_core::MlaKvLayout { self.cache_format }

    /// Validate the head rank, retaining a separate K6 program and scratch
    /// sized at the drafter's own admitted capacity.
    pub fn bind_target(&mut self, target: [Rc<GlobalWeights<'a>>; 2],
        head_programs: Rc<super::device::NativePrograms<'a>>) -> Result<()> {
        self.bind_target_ranks(target.to_vec(), head_programs)
    }

    pub fn bind_target_ranks(&mut self, target: Vec<Rc<GlobalWeights<'a>>>,
        head_programs: Rc<super::device::NativePrograms<'a>>) -> Result<()> {
        ensure!(self.owners.target.is_none() && target.len() == self.target_streams.len(),
            "Kimi draft target already bound or physical inventory differs");
        let head = target.len() - 1;
        for (rank, owner) in target.iter().enumerate() { owner.check_device(self.target_streams[rank].device)?; }
        let cfg = self.owners.draft.geometry();
        if let Some(replica) = &self.head_replica {
            self.target_streams[head].drain()?;
            let copied = replica.copy(&target[head], self.bridge.stream());
            if copied.is_err() {
                crate::shared::decode_graph::fatal_drain(self.bridge.stream().drain(), "Kimi draft head replica startup failure");
            }
            copied?;
        }
        let execution_device = self.bridge.stream().device;
        ensure!(target[0].buffer("embedding")?.bytes == cfg.vocab * cfg.hidden * 2,
            "Kimi draft target embedding differs from admitted BF16 geometry");
        if let Some(weight) = &target[head].core_head {
            ensure!(weight.shape == [cfg.vocab, cfg.hidden], "Kimi draft K6 target head geometry differs");
            ensure!(head_programs.device.id == self.target_streams[head].device.id,
                "Kimi draft K6 head programs are not on the head rank");
            let rows = self.owners.draft.max_batch_sequences().checked_mul(cfg.block)
                .context("Kimi draft head row capacity overflow")?;
            let projection = execution_device.run(|| {
                crate::shared::dense_trellis::Projection::load_geometry_bits(self.programs,
                    cfg.hidden, cfg.vocab, 1, weight.bits, crate::shared::dense_trellis::codebook(weight),
                    rows, cuteafd_ffi::dense_trellis::TrellisDType::F32)
            })?;
            let scratch = {
                // The inner projection scope is shared with target lanes. Keep the
                // drafter's admission group visible at Ready and first request.
                let _owner = cuteafd_ffi::memory_ledger::owner(K6_DRAFT_HEAD_GROUP);
                let _scope = cuteafd_ffi::memory_ledger::scope("drafter/kimi K6 head scratch");
                crate::shared::dense_trellis::ProjectionLayout::new(&projection.program, rows)?
                    .allocate(execution_device, Tag::drafter_workspace("kimi/draft-head-projection"))?
            };
            self.k6_head = Some((projection, scratch));
        } else if let Some(weight) = &target[head].fp8_head {
            ensure!(weight.layout.shape == [cfg.vocab, cfg.hidden], "Kimi draft FP8 head geometry differs");
            let projection = execution_device.run(|| crate::shared::target_head::BlockFp8Head::load(self.programs, weight.layout.shape))?;
            let _owner = cuteafd_ffi::memory_ledger::owner(FP8_DRAFT_HEAD_GROUP);
            let scratch = Allocation::new(execution_device, projection.scratch_bytes()?, Tag::drafter_workspace("kimi/draft-head-fp8"))?;
            self.fp8_head = Some((projection, scratch));
        } else {
            ensure!(target[head].buffer("head")?.bytes == cfg.vocab * cfg.hidden * 2,
                "Kimi draft target head differs from admitted BF16 geometry");
        }
        self.owners.target = Some(target);
        self.owners.draft.device.run(|| self.owners.draft.prime_remote())?;
        // Prime the target-side ordered ID staging before readiness. This is an
        // ordered copy fence, not a compute drain; startup retires it explicitly.
        for count in 1..=self.owners.draft.max_batch_sequences() {
            self.gather(&vec![cfg.mask_token; count * cfg.block])?;
        }
        self.target_streams[0].drain()?;
        if matches!(self.bridge, Bridge::Local { .. }) { self.bridge.synchronize()?; }
        Ok(())
    }

    fn gather(&self, tokens: &[u32]) -> Result<()> {
        let draft = &self.owners.draft;
        ensure!(!tokens.is_empty() && tokens.len() * 4 <= self.ids.buffer.bytes
            && tokens.iter().all(|&id| (id as usize) < draft.geometry().vocab), "Kimi draft embedding IDs exceed admission");
        let weights = self.owners.target.as_ref().context("Kimi draft target is not bound")?;
        let table = weights[0].buffer("embedding")?;
        let ids = crate::shared::prefix::view(self.ids.buffer, 0, tokens.len() * 4)?;
        let output = crate::shared::prefix::view(self.input.buffer, 0, tokens.len() * draft.geometry().hidden * 2)?;
        let data = tokens.iter().flat_map(|id| id.to_le_bytes()).collect::<Vec<_>>();
        let stream = match &self.bridge {
            Bridge::Remote(bridge) => bridge.exchange.stream(0),
            Bridge::Local { stream, .. } => stream.raw,
        };
        self.target_streams[0].device.run(|| {
            // SAFETY: all target operands and this exact stream survive the draft's drain.
            unsafe {
                draft.device.library.copy_h2d_ordered(self.ids.buffer, &data, stream)?;
                draft.device.library.cuda_embedding_lookup_bf16_async(table, ids, output, tokens.len(),
                    draft.geometry().vocab, draft.geometry().hidden, stream)
            }
        })
    }

    pub fn tap(&self, layer: usize, local: &mut super::device::LocalLane<'a>, rows: usize) -> Result<()> {
        self.tap_at(layer, local, rows, 0)
    }

    pub fn tap_at(&self, layer: usize, local: &mut super::device::LocalLane<'a>,
        rows: usize, to: usize) -> Result<()> {
        let Some(index) = self.owners.draft.tap_index(layer) else { return Ok(()) };
        let cfg = self.owners.draft.geometry();
        let offset = tap_offset(to, rows, cfg.taps.len() * cfg.hidden, self.tap_rows())?;
        ensure!(Rc::ptr_eq(local.stream(), &self.target_streams[0]),
            "Kimi draft taps exceed staging or use the wrong producer stream");
        let hidden = match self.hidden_stream {
            cuteafd_loader_kimi_k3::families::kimi_k3::draft::DraftHiddenStream::PlainResidual => local.terminal_residual(rows)?,
            cuteafd_loader_kimi_k3::families::kimi_k3::draft::DraftHiddenStream::AttnRes => local.draft_stream(layer, rows)?,
        };
        local.stream().device.run(|| {
            // SAFETY: terminal_residual and this strided copy share the exact producer
            // stream; target staging survives every reader and is not graph-captured.
            unsafe { self.owners.draft.device.library.glm_dflash_tap(hidden.ptr.cast_const(),
                self.taps.buffer.ptr.wrapping_byte_add(offset), rows, cfg.hidden, cfg.taps.len() * cfg.hidden,
                index * cfg.hidden, local.stream().raw) }
        })
    }

    /// Join the previous context readers before the next target overwrites taps.
    pub fn prepare_target(&self) -> Result<()> {
        if self.context_pending.replace(false) {
            self.target_streams[0].device.run(|| {
                // SAFETY: this exact cross-rank event and both streams are retained.
                unsafe { self.owners.draft.device.library.cuda_stream_wait_event(
                    self.target_streams[0].raw, self.consumed.borrow().raw) }
            })?;
        }
        Ok(())
    }

    pub fn update(&self, rows: &[ContextRow]) -> Result<()> {
        for slice in context_slices(rows, self.tap_rows())? { self.update_slice(&slice)?; }
        Ok(())
    }

    /// Rows of the target's tap staging (one prefill call's lane rows).
    fn tap_rows(&self) -> usize {
        let cfg = self.owners.draft.geometry();
        self.taps.buffer.bytes / (cfg.taps.len() * cfg.hidden * 2)
    }

    fn update_slice(&self, rows: &[ContextRow]) -> Result<()> {
        let first = rows.iter().map(|r| r.tap_row).min().context("empty Kimi context slice")?;
        let last = rows.iter().map(|r| r.tap_row).max().unwrap();
        let rebased = rows.iter().map(|r| ContextRow { tap_row: r.tap_row - first, ..*r }).collect::<Vec<_>>();
        let draft = &self.owners.draft;
        let pitch = draft.geometry().taps.len() * draft.geometry().hidden * 2;
        self.bridge.checked(|| draft.device.run(|| {
            draft.update_with(&rebased, || {
                self.producer.borrow_mut().record(&self.target_streams[0])?;
                match &self.bridge {
                    Bridge::Remote(bridge) => {
                        bridge.exchange.on(0, || {
                            // SAFETY: retained event joins this exact producer and consumer.
                            unsafe { draft.device.library.cuda_stream_wait_event(bridge.exchange.stream(0),
                                self.producer.borrow().raw) }
                        })?;
                        // SAFETY: checked source frontier and rebased destination fit their owners.
                        let plane = unsafe { cuteafd_ffi::peer_exchange::PeerPlane {
                            source: self.taps.buffer.ptr.cast::<u8>().add(first * pitch).cast(),
                            destination: draft.taps().ptr,
                            rows: (last - first + 1) as u64, row_bytes: pitch as u64,
                            source_pitch: pitch as u64, destination_pitch: pitch as u64,
                        } };
                        bridge.publish_context(&[plane])
                    }
                    Bridge::Local { .. } => {
                        let bytes = (last - first + 1) * pitch;
                        let source = crate::shared::prefix::view(self.taps.buffer, first * pitch, bytes)?;
                        self.bridge.copy_local(draft.taps(), source, bytes, Some(&self.producer.borrow()))
                    }
                }
            })?;
            if let Bridge::Remote(bridge) = &self.bridge { bridge.acknowledge_context()?; }
            self.consumed.borrow_mut().record(self.bridge.stream())?;
            self.context_pending.set(true);
            Ok(())
        }))
    }

    pub fn reset(&self, slot: usize, origin: usize) -> Result<()> {
        self.bridge.finish_request()?;
        self.owners.draft.device.run(|| self.owners.draft.reset_context(slot, origin))
    }
    pub fn discard(&self, slot: usize) -> Result<()> {
        self.bridge.finish_request()?;
        self.owners.draft.device.run(|| self.owners.draft.discard_context(slot))
    }
    #[cfg(test)]
    pub(super) fn readback(&self, slot: usize, tap_rows: usize) -> Result<crate::shared::speculation::dflash::MlaReadback> {
        self.owners.draft.device.run(|| self.owners.draft.mla_readback(slot, tap_rows))
    }

    pub fn device(&self) -> crate::shared::memory::device::Device<'a> { self.owners.draft.device }
    pub fn common(&self) -> &CommonDraft<'a> { &self.owners.draft }
    pub fn frontier(&self, slot: usize) -> Result<(usize, usize)> { self.common().mla_frontier(slot) }
    pub fn mark_owners(&self) -> Vec<Rc<Allocation<'a>>> {
        self.window_marks.iter().cloned().chain(self.block_marks.iter().map(|m|m.backing())).collect()
    }
    pub fn mark_bytes(&self) -> usize { self.window_bytes }
    pub fn mark_segments(&self, mark: usize) -> Result<Vec<CuteafdDeviceBuffer>> {
        ensure!(mark < self.marks, "Kimi draft window mark outside admission");
        if self.common().is_block() { return self.block_marks.iter().map(|m|m.mark(mark)).collect(); }
        let window_marks = self.window_marks.as_ref().context("Kimi draft prefix marks are disabled")?;
        let windows = self.common().mla_window_segments(0)?;
        let mut offset = mark * self.window_bytes;
        if self.common().is_block() { offset += 16; }
        let mut parts = windows.into_iter().map(|window| {
            let view = crate::shared::prefix::view(window_marks.buffer, offset, window.bytes)?;
            offset += window.bytes;
            Ok(view)
        }).collect::<Result<Vec<_>>>()?;
        if self.common().is_block() {
            parts.insert(0,crate::shared::prefix::view(window_marks.buffer,mark*self.window_bytes,16)?);
        }
        Ok(parts)
    }
    pub fn move_mark(&self, mark: usize, slot: usize, capture: bool) -> Result<()> {
        if self.window_bytes==0 { return Ok(()); }
        if self.common().is_block() {
            ensure!(mark<self.marks && !self.block_marks.is_empty(),"block marks disabled/outside admission");
            let planes=self.common().block_window_planes(slot)?;
            let frontier=if capture { self.frontier(slot)? } else {
                let metadata=self.block_marks.iter().map(|m|m.metadata(mark)).collect::<Result<Vec<_>>>()?;
                ensure!(metadata.windows(2).all(|p|p[0]==p[1]),"block rank mark frontiers disagree");
                metadata[0]
            };
            for snapshots in &self.block_marks {
                let device=snapshots.backing().device.id;
                let local=planes.iter().copied().filter(|p|p.device_id==device).collect::<Vec<_>>();
                // SAFETY: same-device planes and admitted mark backing outlive the
                // shared event fences, whose readers name this rank's producer.
                unsafe {
                    if capture { snapshots.capture(mark,&local,frontier.0,frontier.1)?; }
                    else { ensure!(snapshots.restore(mark,&local,frontier.1)?==frontier,"block restore frontier changed"); }
                }
            }
            if !capture { self.common().restore_frontier(slot,frontier.0,frontier.1)?; }
            return Ok(());
        }
        let marks=self.mark_segments(mark)?;
        self.drain()?;
        self.owners.draft.device.run(||self.common().copy_mla_windows(slot,&marks,capture))
    }

    pub fn max_batch_sequences(&self) -> usize { self.owners.draft.max_batch_sequences() }
    pub fn drafts(&self) -> usize { self.owners.draft.drafts() }
    pub fn require_live(&self) -> Result<()> { self.bridge.require_live()?; self.common().require_live() }
    pub fn abort(&self) -> Result<()> { let a=self.bridge.abort(); let b=self.common().abort(); a.and(b) }
    pub fn drain(&self) -> Result<()> {
        for marks in &self.block_marks { marks.drain()?; }
        self.bridge.synchronize()?; self.common().drain_mla()
    }
    pub fn finish_terminal(&self, drained: bool) {
        self.bridge.finish_terminal(drained); self.common().finish_terminal(drained);
    }

    pub fn propose(&self, sequences: &[DraftSeq]) -> Result<Vec<Draft>> {
        let draft = &self.owners.draft;
        let target = self.owners.target.as_ref().context("Kimi draft target is not bound")?;
        let head = target.len() - 1;
        // The reference is tied to this adapter's retained owner, not to a copied
        // buffer descriptor or a synthetic legacy allocation.
        self.bridge.checked(|| draft.device.run(|| {
            let input = |tokens: &[u32], output: CuteafdDeviceBuffer, stream| {
                ensure!(stream == self.bridge.stream().raw, "Kimi draft input stream differs from bridge");
                self.gather(tokens)?;
                let bytes = tokens.len() * draft.geometry().hidden * 2;
                match &self.bridge {
                    Bridge::Remote(bridge) => bridge.send_input(self.input.buffer.ptr.cast_const(), output.ptr, bytes),
                    Bridge::Local { .. } => self.bridge.copy_local(output, self.input.buffer, bytes, None),
                }
            };
            let head = match (&self.k6_head, &self.fp8_head) {
                (Some((projection, scratch)), None) => {
                    let weight = self.head_replica.as_ref().and_then(|replica| replica.core.as_ref())
                        .or(target[head].core_head.as_ref()).context("Kimi draft native target head absent")?;
                    let device = self.bridge.stream().device.id;
                    let (hidden, vocab) = (draft.geometry().hidden, draft.geometry().vocab);
                    TargetHead::Launch(Box::new(move |x, logits, rows, stream| {
                        ensure!(stream == self.bridge.stream().raw, "Kimi draft K6 head stream differs from bridge");
                        let input = CuteafdDeviceBuffer { ptr: x.cast_mut(), bytes: rows * hidden * 2, device_id: device, flags: 0 };
                        let output = CuteafdDeviceBuffer { ptr: logits.cast(), bytes: rows * vocab * 4, device_id: device, flags: 0 };
                        // The drafter's own scratch, used only on this bridge stream; the
                        // target head weights are retained by the bound target owner.
                        projection.local(rows, input, weight, scratch, output, stream)
                    }))
                }
                (None, Some((projection, scratch))) => {
                    let weight = self.head_replica.as_ref().and_then(|replica| replica.fp8.as_ref())
                        .or(target[head].fp8_head.as_ref()).context("Kimi draft FP8 target head absent")?;
                    let device = self.bridge.stream().device.id;
                    let (hidden, vocab) = (draft.geometry().hidden, draft.geometry().vocab);
                    TargetHead::Launch(Box::new(move |x, logits, rows, stream| {
                        ensure!(stream == self.bridge.stream().raw, "Kimi draft FP8 head stream differs from bridge");
                        let input = CuteafdDeviceBuffer { ptr: x.cast_mut(), bytes: rows * hidden * 2, device_id: device, flags: 0 };
                        let output = CuteafdDeviceBuffer { ptr: logits.cast(), bytes: rows * vocab * 4, device_id: device, flags: 0 };
                        projection.launch(rows, input, weight, output, scratch.buffer, stream)
                    }))
                }
                (Some(_), Some(_)) => anyhow::bail!("Kimi draft head has multiple formats"),
                (None, None) => TargetHead::Bf16Buffer(match self.head_replica.as_ref().and_then(|replica| replica.bf16.as_ref()) {
                    Some(owner) => &owner.buffer,
                    None => target[head].borrowed_buffer("head")?,
                }),
            };
            draft.draft_device_with(sequences, &input, head)
        }))
    }
}

impl crate::shared::prefix::cuda_copy::SnapshotOwner for NativeDraft<'_> {
    fn snapshot_buffers(&self) -> Result<Vec<CuteafdDeviceBuffer>> { self.common().mla_snapshot_buffers() }
}

impl Drop for NativeDraft<'_> {
    fn drop(&mut self) {
        crate::shared::decode_graph::fatal_drain(self.drain(), "Kimi native draft teardown");
        for stream in &self.target_streams { stream.drain_or_abort("Kimi draft target borrowers"); }
    }
}

/// Bound the span, not just the number of accepted rows: rejected verify rows
/// can leave holes between requests in the target's tap staging.
fn context_slices(rows: &[ContextRow], tap_rows: usize) -> Result<Vec<Vec<ContextRow>>> {
    let mut rows = rows.to_vec();
    rows.sort_unstable_by_key(|r| r.tap_row);
    ensure!(rows.iter().all(|r| r.tap_row < tap_rows)
        && rows.windows(2).all(|pair| pair[0].tap_row != pair[1].tap_row),
        "Kimi context taps are duplicate or outside target staging");
    let mut slices: Vec<Vec<ContextRow>> = Vec::new();
    for row in rows {
        if slices.last().is_none_or(|slice| row.tap_row - slice[0].tap_row >= TAP_ROWS) {
            slices.push(Vec::new());
        }
        slices.last_mut().unwrap().push(row);
    }
    Ok(slices)
}

fn tap_offset(to: usize, rows: usize, stride: usize, tap_rows: usize) -> Result<usize> {
    ensure!(to.checked_add(rows).is_some_and(|end| end <= tap_rows),
        "Kimi draft tap destination exceeds staging");
    to.checked_mul(stride).and_then(|offset| offset.checked_mul(2))
        .context("Kimi draft tap offset overflow")
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::PhysicalKvLayout;
    /// Fixed lane rows for these tap fixtures, independent of serving defaults.
    const TARGET_TAP_ROWS: usize = 4096;

    #[test]
    fn checkpoint_taps_preserve_plain_and_select_read_only_attn_res() {
        let source = include_str!("draft.rs");
        let tap = source.split("pub fn tap_at").nth(1).unwrap()
            .split("/// Join the previous context readers").next().unwrap();
        assert!(tap.contains("DraftHiddenStream::PlainResidual => local.terminal_residual(rows)?"));
        assert!(tap.contains("DraftHiddenStream::AttnRes => local.draft_stream(layer, rows)?"));
        assert!(tap.contains("Rc::ptr_eq(local.stream(), &self.target_streams[0])"));
        let source = include_str!("device.rs");
        let stream = source.split("pub fn draft_stream").nth(1).unwrap()
            .split("pub fn capture_post_ffn").next().unwrap();
        assert!(stream.contains("draft_mix_site(&self.cfg, layer)?"));
        assert!(stream.contains("self.global.buffer(\"output.score\")?"));
        assert!(!stream.contains("residual_body("));
    }

    #[test]
    fn block_tp2_private_flags_follow_target_producer_event_on_lead_stream() {
        let block=crate::shared::source_paths::read_shared_source("speculation/block_dspark.rs");
        let load=block.split("pub fn load_tp2_with").nth(1).unwrap()
            .split("/// Uploads the drafter").next().unwrap();
        assert!(load.contains("if rank==lead { lead_stream } else { peer_stream.raw }"));
        assert!(load.contains("PeerExchange::new_abortable(library,rank_streams,1,slot,slot)"));
        assert!(load.contains("block-dspark-tp2-private"));
        let ordering=block.split("fn order_cooperative_producers").nth(1).unwrap()
            .split("pub fn require_live").next().unwrap();
        assert!(ordering.contains("require_cooperative_producer_event(rank,*producer,event.device.id,event.raw)"));
        assert!(ordering.find("cuda_event_record(event.raw,producer.stream)").unwrap()
            <ordering.find("cuda_stream_wait_event(split.exchange.stream(rank),event.raw)").unwrap());
        for (start,end) in [("fn update_on_device","pub fn reset_context"),("fn forward_tp2","fn norm_first")] {
            let operation=block.split(start).nth(1).unwrap().split(end).next().unwrap();
            assert!(operation.find("self.order_cooperative_producers()?").unwrap()
                <operation.find("split.exchange.wait(").unwrap(),"{start}: spinner precedes producer event");
        }
        let update=block.split("fn update_on_device").nth(1).unwrap().split("pub fn reset_context").next().unwrap();
        assert!(update.find("ensure!(last < TAP_ROWS").unwrap()<update.find("split.exchange.push_to").unwrap());
        assert!(update.find("duplicate block dSpark tap destination").unwrap()<update.find("split.exchange.push_to").unwrap());
        let binding=include_str!("draft.rs");
        assert!(binding.contains("&options.snapshot,bridge.stream().raw)?"));
        let remote=crate::shared::source_paths::read_shared_source("draft/remote.rs");
        let publish=remote.split("pub fn publish_context").nth(1).unwrap()
            .split("pub fn acknowledge_context").next().unwrap();
        let produced=publish.find("cuda_event_record(self.target_ready.raw, self.target_peer.stream)").unwrap();
        let waited=publish.find("cuda_stream_wait_event(self.stream.raw, self.target_ready.raw)").unwrap();
        assert!(produced<waited && waited<publish.find("self.exchange.wait(1, CONTEXT)").unwrap());
        let update=binding.split("fn update_slice").nth(1).unwrap().split("pub fn reset").next().unwrap();
        assert!(update.find("self.producer.borrow_mut().record(&self.target_streams[0])").unwrap()
            <update.find("bridge.publish_context").unwrap());
    }

    #[test]
    fn draft_arena_census_counts_load_and_matches_admitted_startup_without_double_charge() -> Result<()> {
        use cuteafd_loader_placement::{placement::planner::CoordinatorDevices, placement::planner::Location, placement::planner::Phase, placement::planner::PhaseOrder};
        crate::shared::speculation::dflash::physical_tests::with_mla_arena_fixture(|draft, layout, planned| {
            let mut census = crate::shared::memory::receipts::Census::default();
            census.owners(common_draft_receipts(draft, CoordinatorDevices::new(&[1])?)?);
            census.normalize(PhaseOrder::DRAFT_THEN_TARGET)?;
            let root = census.receipts.iter().find(|receipt| receipt.allocation.id == planned.id())
                .context("Kimi retained draft arena root missing")?;
            assert!(root.allocation.lifetime.contains(Phase::Load, PhaseOrder::DRAFT_THEN_TARGET));
            assert_eq!(root.allocation.bytes, layout.weights().resident_bytes()?);
            let load = census.receipts.iter().filter(|receipt| receipt.allocation.location == Location::coordinator(0)
                && receipt.allocation.view.is_none()
                && receipt.allocation.lifetime.contains(Phase::Load, PhaseOrder::DRAFT_THEN_TARGET))
                .map(|receipt| receipt.allocation.bytes).sum::<u64>();
            let aliases = census.receipts.iter().filter(|receipt| receipt.allocation.view.as_ref()
                .is_some_and(|view| view.backing == planned.id())).map(|receipt| receipt.allocation.bytes).sum::<u64>();
            assert_eq!(aliases, root.allocation.bytes);
            let (admitted, startup) = layout.demands(0)?;
            assert_eq!(load, admitted.owned.iter().map(|owner| owner.bytes).sum::<u64>());
            assert_eq!(load, layout.resident_bytes()?);
            // Immutable aliases contribute zero physical bytes; staging contributes once.
            assert_eq!(load + layout.weights().max_load_staging, startup.bytes);
            assert_eq!(admitted.owned.iter().filter(|owner| owner.group == "MLA DFlash owned weights").count(), 1);
            Ok(())
        })
    }

    /// A request at the end of the context takes neither its own step nor the bridge down (#1471): an error inside the
    /// bridge would end drafting for good, and the error itself ends the scheduler with all its requests.
    #[test]
    fn requests_at_the_end_of_the_context_leave_the_bridge_live() -> Result<()> {
        use crate::shared::speculation::dflash::physical_tests::{at_the_end_of_the_context, draft_fixed, with_mla_fixture};
        with_mla_fixture(false, false, true, |fixture, library, drafter, _, _| {
            let device = crate::shared::memory::device::Device { library, id: library.cuda_get_device()? };
            let bridge = Bridge::Local { stream: Stream::new(device)?, terminal: Cell::new(TerminalState::Active) };
            at_the_end_of_the_context(fixture, library, drafter, |&[end, far], left| {
                let expected = if left < drafter.cfg.block { 0 } else { drafter.cfg.drafts() };
                for (sequences, expected) in [(vec![end], vec![expected]), (vec![end, far], vec![expected, drafter.cfg.drafts()])] {
                    let drafts = bridge.checked(|| draft_fixed(library, drafter, &sequences, None))
                        .with_context(|| format!("{left} rows before the end"))?;
                    assert_eq!(drafts.iter().map(|draft| draft.tokens.len()).collect::<Vec<_>>(), expected, "{left} rows left");
                }
                bridge.require_live()
            })
        })
    }

    #[test]
    fn subwave_taps_match_full_chunk_bytes() -> Result<()> {
        let (rows, hidden, taps) = (4096, 7, 3);
        let stride = taps * hidden;
        let mut full = vec![0u8; rows * stride * 2];
        let mut split = full.clone();
        for tap in 0..taps {
            let source = (0..rows * hidden * 2).map(|i| (i * 13 + tap) as u8).collect::<Vec<_>>();
            for row in 0..rows {
                let at = row * stride * 2 + tap * hidden * 2;
                full[at..at + hidden * 2].copy_from_slice(&source[row * hidden * 2..(row + 1) * hidden * 2]);
            }
            for (first, count) in [(0, 1408), (1408, 1408), (2816, 1280)] {
                let base = tap_offset(first, count, stride, TARGET_TAP_ROWS)?;
                for row in 0..count {
                    let at = base + row * stride * 2 + tap * hidden * 2;
                    let from = (first + row) * hidden * 2;
                    split[at..at + hidden * 2].copy_from_slice(&source[from..from + hidden * 2]);
                }
            }
        }
        assert_eq!(split, full);
        assert!(tap_offset(4095, 2, stride, TARGET_TAP_ROWS).is_err());
        assert!(tap_offset(8191, 1, stride, 8192).is_ok() && tap_offset(8191, 2, stride, 8192).is_err());
        assert!(tap_offset(usize::MAX, 1, stride, TARGET_TAP_ROWS).is_err());
        Ok(())
    }

    fn native_hosted_tail(dense: &[bool], csv: &str) -> Result<(usize, Vec<usize>)> {
        let hosted = csv.split(',').map(str::parse)
            .collect::<std::result::Result<Vec<usize>, _>>()?;
        let routed = dense.iter().enumerate().filter_map(|(layer, dense)| (!dense).then_some(layer))
            .collect::<Vec<_>>();
        let local = routed.len().checked_sub(hosted.len())
            .context("native proof worker list exceeds the routed layer count")?;
        ensure!(routed[local..] == hosted,
            "native proof workers must host an exact routed-layer suffix");
        Ok((local, hosted))
    }

    #[test]
    fn native_placement_derives_local_prefix_from_exact_worker_tail() -> Result<()> {
        let mut dense = vec![false; 93];
        dense[0] = true;
        let csv = (6..93).map(|layer| layer.to_string()).collect::<Vec<_>>().join(",");
        assert_eq!(native_hosted_tail(&dense, &csv)?, (5, (6..93).collect()));
        assert_eq!(native_hosted_tail(&[true, false, true, false, false], "3,4")?, (1, vec![3, 4]));
        for invalid in ["", "5,7,8", "91,91,92", "92,91", "0,91,92", "91,93", "91,92,"] {
            assert!(native_hosted_tail(&dense, invalid).is_err(), "accepted {invalid:?}");
        }
        assert!(native_hosted_tail(&[true, false], "0,1").is_err());
        Ok(())
    }

    #[test]
    fn each_drafter_kind_takes_only_its_own_kv_formats() -> Result<()> {
        use super::super::kv_programs::formats;
        use cuteafd_loader_kimi_k3::families::kimi_k3::records::KvFormats;
        let mla = serde_json::json!({"architectures":["DFlash2DraftModel"], "hidden_size":7168,
            "intermediate_size":14336, "num_hidden_layers":5, "num_attention_heads":64,
            "num_key_value_heads":64, "q_lora_rank":1536, "kv_lora_rank":512,
            "qk_nope_head_dim":128, "qk_rope_head_dim":64, "v_head_dim":128,
            "rms_norm_eps":1e-5, "vocab_size":163840, "draft_vocab_size":163840,
            "max_position_embeddings":1048576, "num_target_layers":93,
            "layer_types":["sliding_attention","sliding_attention","sliding_attention",
                "sliding_attention","full_attention"], "sliding_window":4096,
            "use_sliding_window":true, "is_causal":false, "mla_use_output_gate":false,
            "attention_bias":false, "hidden_act":"silu", "fc_norm":false,
            "rope_parameters":{"rope_type":"yarn", "rope_theta":50000.0, "factor":32.0,
                "original_max_position_embeddings":32768, "beta_fast":32, "beta_slow":1,
                "mscale":1.0, "mscale_all_dim":1.0},
            "dflash_config":{"attention_mode":"mla", "block_size":8,
                "conv_kernel_size":2, "conv_group_size":16, "selector_rank":256,
                "selector_top_k":16, "target_layer_ids":[0,1], "mask_token_id":163592}});
        let snapshot = |config: &serde_json::Value| -> Result<tempfile::TempDir> {
            let root = tempfile::tempdir()?;
            std::fs::write(root.path().join("config.json"), config.to_string())?;
            Ok(root)
        };
        let options = |root: &tempfile::TempDir, draft_kv_cache| Options { snapshot: root.path().to_owned(), fp8: false,
            tp2_dflash: false, cache_format: MlaKvLayout::Fp8, context_window: 0, draft_kv_cache };
        let (mla, block) = (snapshot(&mla)?, snapshot(&serde_json::json!({"speculators_model_type":"dspark"}))?);
        let expected = [(KvPrecision::Bf16, Some(MlaKvLayout::Bf16), Some(GqaPlaneKvLayout::Bf16)),
            (KvPrecision::Fp8, Some(MlaKvLayout::Fp8), Some(GqaPlaneKvLayout::Fp8)),
            (KvPrecision::I8, Some(MlaKvLayout::I8), None), (KvPrecision::I4, None, None)];
        assert_eq!(expected.map(|(precision, ..)| precision).as_slice(), KvPrecision::ALL);
        for target in MlaKvLayout::ALL {
            assert_eq!(formats(*target, None)?, KvFormats::new(*target, DraftKv::Absent)?);
            for (precision, record, planes) in expected {
                let draft = options(&mla, precision);
                assert_eq!(formats(*target, Some(&draft)).ok(), record.map(|record| KvFormats::new(*target, DraftKv::Mla(record)).unwrap()));
                let layout = draft.layout(2, 8192, 188, 0).ok();
                assert_eq!(layout.as_ref().map(DraftLayout::draft_kv), record.map(DraftKv::Mla), "{precision:?}");
                if let (Some(DraftLayout::Mla(layout)), Some(record)) = (&layout, record) {
                    assert_eq!(layout.paged_cache().record_bytes, record.record_bytes());
                }
                // Block dSpark refuses an integer format before anything is read from its weights.
                let draft = options(&block, precision);
                assert_eq!(draft.planes().ok(), planes, "{precision:?}");
                assert_eq!(formats(*target, Some(&draft)).ok(), planes.map(|_| KvFormats::new(*target, DraftKv::Block).unwrap()));
            }
        }
        // A checkpoint of neither kind is refused, whatever the format.
        let unknown = snapshot(&serde_json::json!({"architectures":["OtherDraftModel"]}))?;
        for precision in KvPrecision::ALL { assert!(options(&unknown, precision).kv().is_err(), "{precision:?}"); }
        // The command line takes `i8` only once this build serves it, and never `i4`.
        for (value, parsed) in [("bf16", true), ("fp8", true), ("i8", cuteafd_core::KIMI_K2_MLA_KV_SERVING), ("i4", false),
            ("fp8:fp8", false), ("int8", false)] {
            assert_eq!(parse_kv(value).is_ok(), parsed, "{value}");
        }
        Ok(())
    }

    #[test]
    fn wide_prefill_keeps_every_tap_in_two_common_slices() -> Result<()> {
        let rows = (0..TARGET_TAP_ROWS).map(|tap_row| ContextRow {
            tap_row, slot: 3, position: 8192 + tap_row }).collect::<Vec<_>>();
        let slices = context_slices(&rows, TARGET_TAP_ROWS)?;
        assert_eq!(slices.iter().map(Vec::len).collect::<Vec<_>>(), [TAP_ROWS, TAP_ROWS]);
        for (actual, expected) in slices.iter().flatten().zip(&rows) {
            assert_eq!((actual.tap_row, actual.slot, actual.position),
                (expected.tap_row, expected.slot, expected.position));
        }
        Ok(())
    }

    #[test]
    fn accepted_tap_holes_bound_span_not_row_count() -> Result<()> {
        let rows = [4095, 2047, 2048, 0].map(|tap_row| ContextRow {
            tap_row, slot: tap_row / TAP_ROWS, position: 17000 + tap_row });
        let slices = context_slices(&rows, TARGET_TAP_ROWS)?;
        assert_eq!(slices.iter().map(|slice| slice.iter().map(|r| r.tap_row)
            .collect::<Vec<_>>()).collect::<Vec<_>>(), [vec![0, 2047], vec![2048, 4095]]);
        for slice in &slices {
            let first = slice[0].tap_row;
            assert!(slice.iter().all(|row| row.tap_row - first < TAP_ROWS));
        }
        assert!(context_slices(&[], TARGET_TAP_ROWS)?.is_empty());
        assert!(context_slices(&[rows[0], rows[0]], TARGET_TAP_ROWS).is_err());
        assert!(context_slices(&[ContextRow { tap_row: TARGET_TAP_ROWS, ..rows[0] }], TARGET_TAP_ROWS).is_err());
        Ok(())
    }

    #[test]
    fn lithos_tp1_and_tp2_keep_one_whole_lead_local_body_and_native_taps() -> Result<()> {
        use cuteafd_loader_placement::{plan::testing::t, plan::testing::write_safetensors};
        use cuteafd_loader_plan::{formats::block_dspark::BlockDsparkConfig, formats::block_dspark::block_dspark_weight_recipe};
        let root=tempfile::tempdir()?;
        let raw=include_str!("../../../../cuteafd-loader/src/families/kimi_k3/fixtures/lithos-dspark-config.json");
        std::fs::write(root.path().join("config.json"),raw)?;
        let config=BlockDsparkConfig::read(root.path())?;
        let tensors=RefCell::new(Vec::new());
        block_dspark_weight_recipe(&config,|name,shape| {
            tensors.borrow_mut().push(t(name,"BF16",shape));Ok::<_,anyhow::Error>(())
        },|parts,cols| { for (name,rows) in parts { tensors.borrow_mut().push(t(*name,"BF16",&[*rows,cols])); } Ok(()) })?;
        write_safetensors(&root.path().join("model.safetensors"),&tensors.into_inner());
        for head in [0,1] { for context_window in [0,2048] { for kv in [KvPrecision::Bf16,KvPrecision::Fp8] {
            let options=Options { snapshot:root.path().to_owned(),fp8:false,tp2_dflash:false,
                cache_format:cuteafd_core::MlaKvLayout::Fp8,draft_kv_cache:kv,context_window };
            assert!(crate::shared::speculation::block_dspark::is_dspark(&options.snapshot)?);
            let layout=options.layout(16,8192,188,head)?;
            let DraftLayout::Block(local)=&layout else { anyhow::bail!("Lithos must not create body collectives") };
            assert_eq!((local.config.heads,local.config.kv_heads,local.config.intermediate),(64,16,14336));
            assert_eq!(layout.target_taps(),[7,23,67,83,91]);
            assert_eq!(local.reduction_bytes,0);assert!(local.exchange_buffers.is_empty());
            layout.validate_capacity(16,64,8192,cuteafd_core::MlaKvLayout::Fp8)?;
            let (owned,_)=layout.demands(head as u8)?;
            assert!(owned.owned.iter().all(|d|d.gpu==head as u8));
            assert!(Options {tp2_dflash:true,..options}.layout(16,8192,188,head).is_err());
        } } }
        Ok(())
    }

    #[test]
    fn precision_is_one_explicit_resident_representation() {
        let options = Options { snapshot: PathBuf::new(), fp8: false, cache_format: cuteafd_core::MlaKvLayout::Fp8, tp2_dflash: false, context_window: 0, draft_kv_cache: cuteafd_core::KvPrecision::Fp8 };
        assert_eq!(options.representation(), GlmDraftRepresentation::Bf16Only);
        assert_eq!(Options { fp8: true, ..options }.representation(), GlmDraftRepresentation::Fp8Only);
    }

    #[test]
    #[ignore = "requires sealed Kimi target/drafter, six Spark workers and CUTEAFD_KIMI_PUSH_DUMP via golden-run"]
    fn native_mla_push_dumps_each_requested_batch() -> Result<()> {
        let _ = tracing_subscriber::fmt().with_ansi(false)
            .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
            .with_test_writer().try_init();
        use crate::shared::qwen::scheduler::{self, Backend};
        use cuteafd_engine::{media::RequestMedia, prefix::{PrefixFamily, RefPagePool}};
        use super::super::{backend::{DraftState, KimiBackend}, prefix::Placement, startup};
        use std::sync::Arc;
        let env = |key| std::env::var(key).with_context(|| format!("Kimi push regression needs {key}"));
        let snapshot = PathBuf::from(env("CUTEAFD_GOLDEN_SNAPSHOT")?);
        let drafter = PathBuf::from(env("CUTEAFD_KIMI_DRAFT_SNAPSHOT")?);
        let output = PathBuf::from(env("CUTEAFD_KIMI_PUSH_DUMP")?);
        use crate::shared::golden_scores::push_regression as regression;
        let native = PathBuf::from(env("CUTEAFD_NATIVE_LIB")?);
        let manifest = PathBuf::from(env("CUTEAFD_PROGRAM_MANIFEST")?);
        let peers = env("CUTEAFD_GOLDEN_PEERS")?.split(',').map(str::parse)
            .collect::<std::result::Result<Vec<std::net::SocketAddr>, _>>()?;
        ensure!(peers.len() == 6, "Kimi push regression requires six real Spark ranks");
        use crate::shared::experts::rtx::push::PushPolicy;
        ensure!(PushPolicy::for_snapshot(&snapshot)? == PushPolicy::Required
            && PushPolicy::for_snapshot(&drafter)? == PushPolicy::Required,
            "Kimi push regression requires target and drafter in a push namespace");
        let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_with_families(cuteafd_loader_kimi_k3::FAMILIES, &snapshot, false, false)?;
        let cfg = cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config::from_hf(&checkpoint.config)?;
        cfg.release_geometry()?;
        let (local_layers, hosted_layers) = native_hosted_tail(&cfg.dense,
            &env("CUTEAFD_GOLDEN_EXPERT_LAYERS")?)?;
        cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::KIMI_K3)
            .map_err(|_| anyhow::anyhow!("Kimi push regression requires an isolated test process"))?;
        startup::preflight(&checkpoint, &manifest, &native)?;
        // SAFETY: golden-run supplies the sealed library; all borrowers drop before it.
        let library = Arc::new(unsafe { cuteafd_ffi::NativeLibrary::load(&native)? });
        let programs = library.programs()?.with_manifest(&manifest)?;
        let cache_format = cuteafd_core::MlaKvLayout::Fp8;
        let spark_cap = cuteafd_core::memory_policy::MemoryPolicy { spark_cap: Some(110 << 30), ..Default::default() };
        let loaded = spark_cap.scoped(|| startup::load(&library, &programs, &checkpoint, &cfg, &cfg, startup::Options { token_select: crate::shared::token_io::SelectPlacement::Device, media: None, role: startup::Role::Golden { skip_routed_experts: false }, expert_usage: false, expert_usage_reader: Default::default(),
            cache_format, attention: None, devices: [0], native_lib: &native, manifest: &manifest, peers,
            rtx_expert_layers: cuteafd_loader_placement::placement::OnboardSetting::Layers(local_layers),
            rows: 2048, waves: 2, prefill_rows: Some(1024),
            context: cuteafd_loader_placement::placement::planner::Context::pinned(8192), slots: 2, marks: crate::families::kimi_k3::startup::Marks::Fixed(0), max_context: 8192, pool_tokens: Some(16384), graphs: false, decode_graphs: false, decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets::Auto,
            ffn_mode: cuteafd_ffi::KimiFfnMode::default(), hosted_layers: Some(hosted_layers),
            draft: Some(Options { snapshot: drafter, fp8: true, tp2_dflash: false, cache_format, context_window: 0, draft_kv_cache: cuteafd_core::KvPrecision::Fp8 }), verify_rows: 0, decode_rows: 64, prefix: None,
            prove_serve_admission: false,
        }))?;
        let engine = &loaded.engine;
        let backend = KimiBackend::new(engine)?;
        let family = engine.prefix_family()?;
        let layout = family.layout();
        let mut pool = RefPagePool::new(layout.pages, layout.page_rows);
        let draft = engine.native_draft().context("Kimi push regression needs MLA DFlash")?;
        ensure!(draft.max_batch_sequences() >= 2, "Kimi push regression needs two admitted draft slots");
        std::fs::create_dir_all(&output)?;
        let prefix_error = |error: cuteafd_engine::prefix::BoxError| anyhow::anyhow!("{error}");
        for sequences in [1, 2] {
            let prompts = regression::prompts(sequences);
            let mut placements = Vec::new();
            let mut states = Vec::new();
            for (slot, prompt) in prompts.iter().enumerate() {
                let capacity = (prompt.len() + 16).div_ceil(layout.page_rows) * layout.page_rows;
                let mut placement = Placement { media_spans: Vec::new(), units: pool.alloc(capacity / layout.page_rows)?, slot, len: 0, state_len: 0 };
                family.bind(&mut placement).map_err(prefix_error)?;
                family.admit_draft_pages(&mut placement, capacity).map_err(prefix_error)?;
                backend.bind_request(&mut placement, (), RequestMedia::new(Vec::new(), cfg.hidden, prompt.len())?, prompt, 0)?;
                let mut state = DraftState::default();
                for (index, chunk) in prompt.chunks(1024).enumerate() {
                    backend.prefill_device(&mut placement, chunk, 1, &pool)?;
                    backend.prefill_draft(&placement, index * 1024, chunk, Some(42 + slot as u32), &mut state)?;
                }
                ensure!(draft.frontier(slot)? == (0, prompt.len()), "missing Kimi draft context slot {slot}");
                placements.push(placement);
                states.push(state);
            }
            let propose = |states: &mut [DraftState]| -> Result<Vec<Vec<u32>>> {
                let mut batch = placements.iter().zip(states).map(|(placement, seq)| scheduler::DraftSeq {
                    placement, seq, depth: draft.drafts() }).collect::<Vec<_>>();
                backend.draft(&mut batch, &mut scheduler::DraftTiming::default(), &mut crate::shared::token_io::TokenSelector::new(&library,
                    crate::shared::token_io::SelectPlacement::Device, backend.geometry().vocab_size, 1)?)
            };
            regression::draft_dump(&output, sequences, draft.drafts(), draft.common().geometry().block,
                cfg.vocab_size, || Ok((propose(&mut states)?, draft.common().last_logits(sequences)?)))?;
            // Fixed teacher-forced rows keep target comparison independent of draft agreement.
            let rows = regression::teacher_rows();
            let mut batch = placements.iter_mut().map(|placement| (placement, rows.as_slice())).collect::<Vec<_>>();
            let logits = backend.verify_device(&mut batch, true, &pool)?.context("Kimi verify logits absent")?;
            library.cuda_set_device(0)?;
            let values = logits.to_host(&library)?;
            regression::target_dump(&output, sequences, cfg.vocab_size, &values)?;
            for placement in &mut placements {
                backend.cancel(placement)?;
                family.drain().map_err(prefix_error)?;
                family.discard(placement).map_err(prefix_error)?;
                pool.release(&placement.units);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires sealed Kimi target, MLA drafter and six real Spark workers via golden-run --native-test"]
    fn native_mla_restored_cold_matches_fresh_and_uncached_target() -> Result<()> {
        use crate::shared::qwen::scheduler::{self, Backend};
        use cuteafd_engine::{media::RequestMedia, prefix::{MarkSlot, PrefixFamily, RefPagePool, TailCopy}};
        use super::super::{backend::{DraftState, KimiBackend}, prefix::Placement, startup};
        use std::sync::Arc;
        let env = |key| std::env::var(key).with_context(|| format!("native MLA proof needs {key}"));
        let snapshot = PathBuf::from(env("CUTEAFD_GOLDEN_SNAPSHOT")?);
        let drafter = PathBuf::from(env("CUTEAFD_KIMI_DRAFT_SNAPSHOT")?);
        let native = PathBuf::from(env("CUTEAFD_NATIVE_LIB")?);
        let manifest = PathBuf::from(env("CUTEAFD_PROGRAM_MANIFEST")?);
        let peers = env("CUTEAFD_GOLDEN_PEERS")?.split(',').map(str::parse)
            .collect::<std::result::Result<Vec<std::net::SocketAddr>, _>>()?;
        let cache_format = std::env::var("CUTEAFD_KIMI_KV_CACHE").unwrap_or_else(|_| "bf16".into()).parse().map_err(anyhow::Error::msg)?;
        let tp2_dflash = std::env::var("CUTEAFD_KIMI_TP2_DFLASH").unwrap_or_else(|_| "false".into()).parse::<bool>()?;
        let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_with_families(cuteafd_loader_kimi_k3::FAMILIES, &snapshot, false, false)?;
        let cfg = cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config::from_hf(&checkpoint.config)?;
        cfg.release_geometry()?;
        let (local_layers, hosted_layers) = native_hosted_tail(&cfg.dense,
            &env("CUTEAFD_GOLDEN_EXPERT_LAYERS")?)?;
        cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::KIMI_K3)
            .map_err(|_| anyhow::anyhow!("native MLA proof requires an isolated test process"))?;
        startup::preflight(&checkpoint, &manifest, &native)?;
        // SAFETY: golden-run supplies the sealed library; all borrowers drop before it.
        let library = Arc::new(unsafe { cuteafd_ffi::NativeLibrary::load(&native)? });
        let programs = library.programs()?.with_manifest(&manifest)?;
        let loaded = startup::load(&library, &programs, &checkpoint, &cfg, &cfg, startup::Options { token_select: crate::shared::token_io::SelectPlacement::Device, media: None, role: startup::Role::Golden { skip_routed_experts: false }, expert_usage: false, expert_usage_reader: Default::default(),
            cache_format,
            attention: None, devices: [0, 1], native_lib: &native, manifest: &manifest, peers,
            rtx_expert_layers: cuteafd_loader_placement::placement::OnboardSetting::Layers(local_layers),
            rows: TARGET_TAP_ROWS, waves: 2, prefill_rows: None, context: cuteafd_loader_placement::placement::planner::Context::pinned(524_288), slots: 1, marks: crate::families::kimi_k3::startup::Marks::Fixed(1), max_context: 524_288,
            pool_tokens: Some(524_288), graphs: true, decode_graphs: true, decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets::Auto, ffn_mode: cuteafd_ffi::KimiFfnMode::default(),
            hosted_layers: Some(hosted_layers),
            draft: Some(Options { snapshot: drafter, fp8: true, tp2_dflash, cache_format, context_window: 0, draft_kv_cache: cuteafd_core::KvPrecision::Fp8 }), verify_rows: 0, decode_rows: 64, prefix: None,
            prove_serve_admission: false,
        })?;
        let engine = &loaded.engine;
        let backend = KimiBackend::new(engine)?;
        let family = engine.prefix_family()?;
        let layout = family.layout();
        let mut pool = RefPagePool::new(layout.pages, layout.page_rows);
        let draft = engine.native_draft().context("native proof drafter absent")?;
        let prefix_error = |error: cuteafd_engine::prefix::BoxError| anyhow::anyhow!("{error}");
        // Cross the 4096-row sliding ring and retain a partial full-cache page.
        let tokens = (0..4163).map(|i| 1000 + (i * 37 % 4096) as u32).collect::<Vec<_>>();
        let suffix = [2201, 2202, 2203];
        let extent = (tokens.len() + suffix.len() + 16).div_ceil(layout.page_rows);
        let allocate = |pool: &mut RefPagePool| -> Result<Placement> {
            Ok(Placement { media_spans: Vec::new(), units: pool.alloc(extent)?, slot: 0, len: 0, state_len: 0 })
        };
        let bind = |placement: &mut Placement, resume| -> Result<()> {
            backend.bind_request(placement, (), RequestMedia::new(Vec::new(), cfg.hidden, tokens.len())?,
                &tokens, resume)
        };
        let prefill = |placement: &mut Placement, seq: &mut DraftState, start, ids: &[u32], pool: &RefPagePool| -> Result<u32> {
            let mut next = None;
            for (index, chunk) in ids.chunks(TARGET_TAP_ROWS).enumerate() {
                let logits = backend.prefill_device(placement, chunk, 1, pool)?.context("native prefill logits absent")?;
                let values = engine.library().cuda_set_device(1).and_then(|_| logits.to_host(engine.library()))?;
                next = Some(values.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap().0 as u32);
                backend.prefill_draft(placement, start + index * TARGET_TAP_ROWS, chunk, next, seq)?;
            }
            next.context("native proof empty prefill")
        };
        // Retain real MLA pages and an exact KDA mark. The saved last page is never appended to.
        let mut saved = allocate(&mut pool)?;
        family.bind(&mut saved).map_err(prefix_error)?;
        family.admit_draft_pages(&mut saved, extent * layout.page_rows).map_err(prefix_error)?;
        bind(&mut saved, 0)?;
        let mut seq = DraftState::default();
        prefill(&mut saved, &mut seq, 0, &tokens, &pool)?;
        family.capture(MarkSlot(0), &saved, tokens.len()).map_err(prefix_error)?;
        let attachment = family.capture_draft_pages(&saved, tokens.len()).map_err(prefix_error)?
            .context("native warm proof did not capture draft pages")?;
        assert_eq!(family.capture_meta(&saved, tokens.len()).map_err(prefix_error)?.draft, Some((0, tokens.len())));
        family.drain().map_err(prefix_error)?;
        family.discard(&mut saved).map_err(prefix_error)?;
        let mut states = Vec::new();
        let mut proposals = Vec::new();
        let mut verifies = Vec::new();
        let mut common_verify = Vec::new();
        let mut warm_states = Vec::new();
        for arm in 0..4 {
            let mut placement = allocate(&mut pool)?;
            family.bind(&mut placement).map_err(prefix_error)?;
            let mut seq = DraftState::default();
            if arm == 0 || arm == 3 {
                for (index, (&from, &to)) in saved.units.iter().zip(&placement.units).enumerate() {
                    let rows = tokens.len().saturating_sub(index * layout.page_rows).min(layout.page_rows);
                    if rows > 0 { family.copy_rows(TailCopy { from, to, rows, owner: None }).map_err(prefix_error)?; }
                }
                family.restore(Some(MarkSlot(0)), &mut placement, tokens.len()).map_err(prefix_error)?;
                family.restore_draft_pages((arm == 3).then_some(&attachment), &mut placement, tokens.len())
                    .map_err(prefix_error)?;
                family.admit_draft_pages(&mut placement, extent * layout.page_rows).map_err(prefix_error)?;
                bind(&mut placement, tokens.len())?;
                backend.restore_draft(&placement, tokens.len(), &tokens, &mut seq)?;
            } else {
                family.admit_draft_pages(&mut placement, extent * layout.page_rows).map_err(prefix_error)?;
                bind(&mut placement, 0)?;
                prefill(&mut placement, &mut seq, 0, &tokens, &pool)?;
                if arm == 1 {
                    // Missing/revoked draft pages must erase the warm binding to cold(P).
                    family.restore_draft_pages(None, &mut placement, tokens.len()).map_err(prefix_error)?;
                    family.admit_draft_pages(&mut placement, extent * layout.page_rows).map_err(prefix_error)?;
                    bind(&mut placement, tokens.len())?;
                    seq = DraftState::default();
                }
            }
            if arm < 2 {
                let cold = draft.readback(0, 0)?;
                assert_eq!(cold.frontier, (tokens.len(), tokens.len()));
                assert!(cold.layers.iter().all(Vec::is_empty));
            }
            let anchor = prefill(&mut placement, &mut seq, tokens.len(), &suffix, &pool)?;
            if arm < 2 { states.push(draft.readback(0, suffix.len())?); }
            else { warm_states.push(draft.readback(0, suffix.len())?); }
            let proposed = backend.draft(&mut [scheduler::DraftSeq {
                placement: &placement, seq: &mut seq, depth: 7 }], &mut scheduler::DraftTiming::default(), &mut crate::shared::token_io::TokenSelector::new(&library,
                    crate::shared::token_io::SelectPlacement::Device, backend.geometry().vocab_size, 1)?)?.remove(0);
            assert_eq!(proposed.len(), 7);
            if arm == 0 { common_verify = std::iter::once(anchor).chain(proposed.iter().copied()).collect(); }
            else { assert_eq!(common_verify[0], anchor); }
            proposals.push(proposed);
            let start = placement.len;
            let logits = backend.verify_device(&mut [(&mut placement, &common_verify)], true, &pool)?
                .context("native verify logits absent")?;
            library.cuda_set_device(1)?;
            let values = logits.to_host(&library)?;
            verifies.push(values.iter().map(|value| value.to_bits()).collect::<Vec<_>>());
            // Keep only the anchor: rejected provisional rows must not enter the next context.
            placement.len = start + 1;
            backend.accept(&mut [scheduler::Verified { placement: &mut placement, seq: &mut seq,
                start, history: (), rows: &common_verify, first_row: 0,
                kept: Some((1, common_verify[1])), finished: false, neural: true }], true)?;
            if arm < 2 { states.push(draft.readback(0, 1)?); }
            else { warm_states.push(draft.readback(0, 1)?); }
            backend.cancel(&placement)?;
            family.drain().map_err(prefix_error)?;
            family.discard(&mut placement).map_err(prefix_error)?;
            pool.release(&placement.units);
        }
        assert_eq!(states[0], states[2], "restored/fresh cold(P) suffix cache and tap bytes");
        assert_eq!(states[1], states[3], "restored/fresh cold(P) accepted-only cache and tap bytes");
        assert_eq!(proposals[0], proposals[1], "first seven draft tokens after cold(P)");
        assert_eq!(verifies[0], verifies[1], "restored versus fresh cold(P) target verification bits");
        assert_eq!(verifies[0], verifies[2], "both cold arms versus fresh no-snapshot target verification bits");
        assert_eq!(warm_states[0], warm_states[2], "warm restored/scratch suffix cache and tap bytes");
        assert_eq!(warm_states[1], warm_states[3], "warm restored/scratch accepted-only cache and tap bytes");
        assert_eq!(proposals[2], proposals[3], "warm restored/scratch proposals");
        assert_eq!(verifies[2], verifies[3], "warm restored/scratch target logits");
        family.release_draft_pages(&attachment).map_err(prefix_error)?;
        pool.release(&saved.units);
        Ok(())
    }

    #[test]
    fn native_head_replica_peer_copy_is_byte_exact_and_one_backing_for_bf16_k4_k6_k8() -> Result<()> {
        use crate::shared::memory::{device::Device, receipts::Inventory};
        use cuteafd_loader_io::{formats::exl3_storage::Exl3Codebook, formats::dense_trellis::TrellisSide};
        use cuteafd_loader_kimi_k3::families::kimi_k3::core::CoreInventory;
        use cuteafd_loader_placement::{formats::trellis_core::CoreProjection, formats::trellis_core::CoreSplit, placement::planner::CoordinatorDevices, placement::planner::Lifetime, serving_capacity::WeightArenaLayout};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.peer_ordering_model(&library)?;
        fixture.immediate_copies(&library)?;
        let devices = [Device { library: &library, id: 0 }, Device { library: &library, id: 1 }];
        let stream = Stream::new(devices[0])?;
        for bits in [0, 4, 6, 8] {
            let mut core = CoreInventory::default();
            if bits != 0 { core.projections.insert("language_model.lm_head".into(), CoreProjection {
                stem: "language_model.lm_head".into(), bits, codebook: Exl3Codebook::Mcg,
                shape: [128, 128], stored_outputs: 128, split: CoreSplit::Whole, source_bytes: 0 }); }
            let layout = cuteafd_loader_kimi_k3::placement::families::kimi::draft_head_replica(&core, 128, 128)?;
            let replica = HeadReplica::allocate(devices[0], layout.clone(), &core)?;
            let source_arena = crate::shared::memory::weight_arena::DeviceWeightArena::new(devices[1],
                WeightArenaLayout::new("source", layout.views().iter().map(|(name,view)| (name.clone(),view.bytes())))?,
                cuteafd_core::memory_layout::ArenaTag::weights("test-head"))?;
            let upload = |name, bytes| -> Result<Allocation<'_>> {
                let owner = source_arena.view(name, bytes)?;
                let data = (0..bytes).map(|i| ((i*17+bits*3)%251) as u8).collect::<Vec<_>>();
                devices[1].run(|| library.copy_h2d(owner.buffer, &data))?;
                Ok(owner)
            };
            let source = if let Some(weight) = &replica.core {
                GlobalWeights::draft_head_fixture(None, Some(crate::shared::dense_trellis::CoreWeights {
                    payload: upload("head.trellis",weight.payload.buffer.bytes)?,
                    suh: upload("head.suh",weight.suh.buffer.bytes)?, svh: upload("head.svh",weight.svh.buffer.bytes)?,
                    shape: weight.shape, side: TrellisSide::Output, bits, codebook: weight.codebook }))
            } else { GlobalWeights::draft_head_fixture(Some(upload("head",128*128*2)?), None) };
            replica.copy(&source, &stream)?;
            let mut inventory = Inventory::new(CoordinatorDevices::new(&[0,1])?, "replica", Lifetime::RESIDENT,
                cuteafd_core::memory_layout::Category::Drafter, "replica");
            let planes = match &replica.core {
                Some(weight) => vec![&weight.payload,&weight.suh,&weight.svh],
                None => vec![replica.bf16.as_ref().unwrap()],
            };
            for (index, owner) in planes.into_iter().enumerate() {
                let mut data = vec![0;owner.buffer.bytes];
                devices[0].run(||library.copy_d2h_quiescent(&mut data,owner.buffer))?;
                assert_eq!(data,(0..data.len()).map(|i| ((i*17+bits*3)%251) as u8).collect::<Vec<_>>());
                owner.inventory(&mut inventory,&format!("plane.{index}"))?;
            }
            let mut census = crate::shared::memory::receipts::Census::default();
            census.owners(inventory.receipts);
            census.normalize(cuteafd_loader_placement::placement::planner::PhaseOrder::DRAFT_THEN_TARGET)?;
            assert_eq!(census.receipts.iter().filter(|r|r.allocation.view.is_none()).count(),1);
            assert_eq!(census.receipts.iter().find(|r|r.allocation.view.is_none()).unwrap().allocation.bytes,layout.bytes() as u64);
        }
        Ok(())
    }

    #[test]
    fn common_drafter_drops_before_borrowed_target_owner() {
        struct Owner(&'static str, Rc<RefCell<Vec<&'static str>>>);
        impl Drop for Owner { fn drop(&mut self) { self.1.borrow_mut().push(self.0); } }
        let drops = Rc::new(RefCell::new(Vec::new()));
        drop(Owners { draft: Owner("draft", drops.clone()), target: Owner("head", drops.clone()) });
        assert_eq!(*drops.borrow(), ["draft", "head"]);
    }

    #[test]
    fn local_bridge_drains_without_peer_waits_and_closes_after_failure() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = crate::shared::memory::device::Device { library: &library, id: 0 };
        fixture.immediate_copies(&library)?;
        let bridge = Bridge::Local { stream: Stream::new(device)?, terminal: Cell::new(TerminalState::Active) };
        let target = Stream::new(device)?;
        let source = Allocation::new(device, 64, crate::shared::memory::TEST)?;
        let destination = Allocation::new(device, 32, crate::shared::memory::TEST)?;
        let bytes = (0u8..64).collect::<Vec<_>>();
        device.run(|| library.copy_h2d(source.buffer, &bytes))?;
        let mut producer = crate::shared::memory::device::Event::new(device)?;
        let mut consumed = crate::shared::memory::device::Event::new(device)?;
        let view = crate::shared::prefix::view(source.buffer, 16, 32)?;
        let before = fixture.events()?.len();
        producer.record(&target)?;
        bridge.checked(|| bridge.copy_local(destination.buffer, view, 32, Some(&producer)))?;
        consumed.record(bridge.stream())?;
        device.run(|| {
            // SAFETY: the test retains both streams and the ordering event through drain.
            unsafe { library.cuda_stream_wait_event(target.raw, consumed.raw) }
        })?;
        assert_eq!(&fixture.events()?[before..], "RWCRW");
        bridge.synchronize()?;
        let mut actual = vec![0; 32];
        device.run(|| library.copy_d2h_quiescent(&mut actual, destination.buffer))?;
        assert_eq!(actual, bytes[16..48]);
        let before = fixture.events()?;
        let foreign = CuteafdDeviceBuffer { device_id: 1, ..view };
        assert!(bridge.copy_local(destination.buffer, foreign, 32, None).is_err());
        assert!(bridge.copy_local(destination.buffer, view, 33, None).is_err());
        assert_eq!(fixture.events()?, before, "invalid extents must not enqueue work");
        bridge.checked(|| Ok(()))?;
        bridge.finish_request()?;
        assert_eq!(bridge.stream().device.id, 0);
        let error: Result<()> = bridge.checked(|| anyhow::bail!("injected draft submission failure"));
        assert!(error.is_err());
        assert!(bridge.require_live().is_err());
        bridge.synchronize()?;
        bridge.finish_terminal(true);
        assert!(matches!(&bridge, Bridge::Local { terminal, .. } if terminal.get() == TerminalState::Drained));
        bridge.abort()?;
        assert!(bridge.checked(|| Ok(())).is_err());
        Ok(())
    }
}
