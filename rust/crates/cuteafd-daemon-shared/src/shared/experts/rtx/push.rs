//! Coordinator (RTX) ranks of a push group, receive side: each coordinator GPU
//! receives its TP2 expert halves (and, where the family lands them, its dense
//! operands) on its own thread and ring, under the same control protocol as a
//! Spark rank. Publication follows the whole-group commit.
#[cfg(any(test, feature = "test-support"))]
pub mod tests;
mod policy;
mod sets;
use sets::{SetLayout, Sets};
pub use policy::{PushPolicy, PushStartupError};
use crate::shared::memory::Tag;
use crate::shared::memory::{push_consumer::PushDestination, push_coordinator::CoordinatorExpertPlan};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_placement::{push_load::builder::CheckedPlan, OfficialV41Catalog, V41Exl3Layer};

/// Load admitted dense owners through a standalone coordinator group, or the
/// ordinary mount outside a push namespace. Owners stay live until group commit.
pub fn load_alone<'a, T>(snapshot: &std::path::Path,
    devices: &[crate::shared::memory::device::Device<'a>],
    load: impl FnOnce() -> Result<T>) -> Result<T> {
    load_alone_with_records(snapshot, devices, Default::default(), load)
}

/// [`load_alone`] that also lands a media owner's deferred tower arena in the
/// same dense group, then releases that owner once the group has committed.
pub fn load_alone_with_media<'a, T>(snapshot: &std::path::Path,
    devices: &[crate::shared::memory::device::Device<'a>],
    media: crate::shared::vision::push::Contribution,
    load: impl FnOnce() -> Result<T>) -> Result<T> {
    let owners = load_alone_with_records(snapshot, devices, media.records(), load)?;
    media.commit()?;
    Ok(owners)
}

/// [`load_alone`] with the records of another owner, who releases itself after this returns.
pub fn load_alone_with_records<'a, T>(snapshot: &std::path::Path,
    devices: &[crate::shared::memory::device::Device<'a>],
    others: super::dense::Records,
    load: impl FnOnce() -> Result<T>) -> Result<T> {
    use super::dense;
    let policy = PushPolicy::for_snapshot(snapshot)?;
    if policy == PushPolicy::Mount {
        ensure!(others.operands.is_empty() && others.steps.is_empty(), "a mounted checkpoint has no push records");
        return load();
    }
    let (owners, push, dense, operands, steps) = policy.plan(|| {
        let (owners, mut records) = dense::recording(load)?;
        records.extend(others);
        let (operands, steps) = (records.operands.len(), records.steps.len());
        let dense = dense::plan_records(snapshot, records, devices, 0)?;
        let push = CoordinatorPush::prepare_alone(snapshot, None, devices.len(), None)?;
        Ok((owners, push, dense, operands, steps))
    }).context("standalone coordinator dense push planning")?
        .context("required dense group was not planned")?;
    let (delivered, ()) = push.receive_with(devices.to_vec(), None, 0, Some(Ok(dense)), || ());
    let delivered = policy.committed(delivered).context("standalone coordinator dense push delivery")?;
    tracing::info!(pushed = delivered.is_some(), operands, steps, "standalone coordinator dense operands landed");
    Ok(owners)
}

/// The receive ring of one coordinator rank, in any group.
pub fn ring_bytes() -> Result<usize> {
    use cuteafd_ffi::push_ring::{RegisteredRing, DEFAULT_SLOTS, DEFAULT_SLOT_BYTES};
    RegisteredRing::registered_bytes(DEFAULT_SLOTS, DEFAULT_SLOT_BYTES)
}

/// Host memory of a [`load_alone`] group. Every card registers a ring, even one that receives nothing.
pub fn alone_host_bytes(cards: usize, staging: super::dense::HostStaging) -> Result<u64> {
    let payload = staging.bytes()?;
    Ok(ring_bytes()?.checked_mul(cards).and_then(|rings| rings.checked_add(payload))
        .context("standalone push staging overflow")?.try_into()?)
}

/// The group of `SparkAdmission::load_fitq2_core_routed` for a layout without Sparks: the cards hold every expert.
pub fn load_fitq2_alone<'d, const N: usize>(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    devices: [crate::shared::memory::device::Device<'d>; N],
    layouts: [cuteafd_loader_placement::serving_capacity::WeightArenaLayout; N],
    contract: crate::shared::memory::push_fitq2_dense::DenseContract<'_>, dense_host_bytes: [usize; N],
    sets: Vec<[crate::shared::memory::push_fitq2::RtxSet; N]>)
    -> Result<Vec<crate::shared::memory::push_fitq2_exact::CoordinatorWeights<'d>>> {
    load_fitq2_alone_at(view, devices, layouts, contract, dense_host_bytes, sets, None)
}

fn load_fitq2_alone_at<'d, const N: usize>(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    devices: [crate::shared::memory::device::Device<'d>; N],
    layouts: [cuteafd_loader_placement::serving_capacity::WeightArenaLayout; N],
    contract: crate::shared::memory::push_fitq2_dense::DenseContract<'_>, dense_host_bytes: [usize; N],
    sets: Vec<[crate::shared::memory::push_fitq2::RtxSet; N]>, socket: Option<String>)
    -> Result<Vec<crate::shared::memory::push_fitq2_exact::CoordinatorWeights<'d>>> {
    use crate::shared::memory::{push_fitq2_dense, push_fitq2_exact::CoordinatorWeights};
    let policy = PushPolicy::for_snapshot(view.snapshot())?;
    ensure!(policy == PushPolicy::Required, "a FITQ push without Sparks requires SparkNest");
    ensure!(matches!(N, 1 | 2) && devices.windows(2).all(|d| d[0].id != d[1].id && std::ptr::eq(d[0].library, d[1].library)),
        "FITQ needs one or two distinct coordinator devices in one library");
    let mut core = std::array::from_fn(|_| None);
    let planned = policy.plan(|| {
        let dense = push_fitq2_dense::prepare(view, layouts, devices, Some(contract), dense_host_bytes, &mut core)?;
        let push = CoordinatorPush::prepare_alone_group(view.snapshot(), None, N, CoordinatorExperts::fitq2_sets(sets), socket,
            Some(view.clone()))?;
        Ok((dense, push))
    })?;
    let (dense, push) = planned.context("required FITQ group was not planned")?;
    let (received, ()) = push.receive_sets_with(devices.to_vec(), None, 0, Some(Ok(dense)), || ());
    let received = policy.committed(received)?.context("required FITQ group did not commit")?;
    CoordinatorWeights::committed(core, std::array::from_fn(|_| None), received)
}

/// A coordinator rank's logical space: its dense operands (a family-provided
/// destination) in `[0, base)`, then the TP2 expert arena (device bytes, then
/// its host validation tail) from `base`, then the dense destination's staged
/// bytes (its host part) from `host_base`. Gaps separate the three, so no
/// fragment spans two.
pub struct Combined<D, T> {
    dense: D,
    base: u64,
    host_base: u64,
    tp2: T,
}

impl<D: PushDestination<Delivered = ()>, T: PushDestination> Combined<D, T> {
    pub fn new(dense: D, base: u64, tp2: T) -> Result<Self> {
        ensure!(dense.device_bytes() as u64 <= base && base % 256 == 0, "dense operands overlap the TP2 arena");
        let (host_base, _) = rank_bytes(base, PushDestination::logical_bytes(&tp2) as u64, 1);
        Ok(Self { dense, base, host_base, tp2 })
    }
    fn dense_host(&self) -> u64 { (self.dense.logical_bytes() - self.dense.device_bytes()) as u64 }
    /// The dense destination's own offset of a staged fragment at `offset`.
    fn staged(&self, offset: u64) -> Option<u64> {
        (self.dense_host() > 0 && offset >= self.host_base).then(|| offset - self.host_base + self.dense.device_bytes() as u64)
    }
    fn tp2_offset(&self, offset: u64) -> Option<u64> { offset.checked_sub(self.base) }
}

impl<D: PushDestination<Delivered = ()>, T: PushDestination> PushDestination for Combined<D, T> {
    type Delivered = T::Delivered;
    fn belongs_to(&self, device: crate::shared::memory::device::Device<'_>) -> bool {
        self.dense.belongs_to(device) && PushDestination::belongs_to(&self.tp2, device)
    }
    fn logical_bytes(&self) -> usize {
        match self.dense_host() { 0 => self.base as usize + PushDestination::logical_bytes(&self.tp2),
            host => (self.host_base + host) as usize }
    }
    fn device_bytes(&self) -> usize { self.base as usize + PushDestination::device_bytes(&self.tp2) }
    fn check_fragment(&self, offset: u64, bytes: u64) -> Result<()> {
        if let Some(at) = self.staged(offset) { return self.dense.check_fragment(at, bytes); }
        match self.tp2_offset(offset) {
            Some(at) => PushDestination::check_fragment(&self.tp2, at, bytes),
            None => self.dense.check_fragment(offset, bytes),
        }
    }
    fn destination(&self, offset: usize, bytes: usize) -> Result<cuteafd_ffi::CuteafdDeviceBuffer> {
        match self.tp2_offset(offset as u64) {
            Some(at) => PushDestination::destination(&self.tp2, at as usize, bytes),
            None => self.dense.destination(offset, bytes),
        }
    }
    fn inspect_device_fragment(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        match self.tp2_offset(offset) {
            Some(at) => PushDestination::inspect_device_fragment(&mut self.tp2, at, bytes),
            None => self.dense.inspect_device_fragment(offset, bytes),
        }
    }
    fn copy_validation(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        if let Some(at) = self.staged(offset) { return self.dense.copy_validation(at, bytes); }
        let at = self.tp2_offset(offset).context("host tail fragment in the dense operands")?;
        PushDestination::copy_validation(&mut self.tp2, at, bytes)
    }
    fn copied(&mut self, offset: u64, bytes: u64) -> Result<()> {
        match self.tp2_offset(offset) {
            Some(at) => PushDestination::copied(&mut self.tp2, at, bytes),
            None => self.dense.copied(offset, bytes),
        }
    }
    fn done(self) -> Result<T::Delivered> {
        self.dense.done()?;
        PushDestination::done(self.tp2)
    }
}

/// One coordinator GPU's published TP2 halves: EXL3 or native layers (empty
/// when the rank carried dense operands alone).
pub enum PushedExperts<'a> {
    Exl3(Vec<crate::shared::experts::exl3::Exl3Weights<'a>>),
    Pmul1x(Vec<std::rc::Rc<crate::shared::experts::pmul1x::weights::PmulWeights<'a>>>),
    Exlr8(Vec<crate::shared::experts::exlr8::Exlr8Weights<'a>>),
    Native(Vec<crate::shared::experts::layer::ExpertWeights<'a>>),
    Fp8(Vec<crate::shared::experts::fp8::Fp8Layer<'a>>),
    Fitq2(crate::shared::memory::weight_arena::ReadyArena<'a>),
    /// One Qwen4 MoE rank set's delivered arena; its lookups are generated on adoption.
    Qwen4Moe(crate::shared::memory::weight_arena::DeliveredArena<'a>),
}

impl<'a> Default for PushedExperts<'a> {
    fn default() -> Self { Self::Exl3(Vec::new()) }
}

impl<'a> PushedExperts<'a> {
    pub fn len(&self) -> usize { match self { Self::Exl3(w) => w.len(), Self::Native(w) => w.len(), Self::Exlr8(w) => w.len(),
        Self::Pmul1x(w) => w.len(), Self::Fp8(w) => w.len(), Self::Qwen4Moe(_) | Self::Fitq2(_) => 1 } }
    pub fn exl3(self) -> Result<Vec<crate::shared::experts::exl3::Exl3Weights<'a>>> {
        match self { Self::Exl3(w) => Ok(w), _ => anyhow::bail!("non-EXL3 TP2 halves where EXL3 expected") }
    }
    pub fn pmul1x(self) -> Result<Vec<std::rc::Rc<crate::shared::experts::pmul1x::weights::PmulWeights<'a>>>> {
        match self { Self::Pmul1x(w) => Ok(w), _ => anyhow::bail!("expected native PMUL RTX weights") }
    }
    pub fn exlr8(self) -> Result<Vec<crate::shared::experts::exlr8::Exlr8Weights<'a>>> {
        match self { Self::Exlr8(w) => Ok(w), _ => anyhow::bail!("non-EXLR8 TP2 halves where EXLR8 expected") }
    }
    pub fn qwen4moe(self) -> Result<crate::shared::memory::weight_arena::DeliveredArena<'a>> {
        match self { Self::Qwen4Moe(arena) => Ok(arena), _ => anyhow::bail!("non-Qwen4-MoE payload where a Qwen4 MoE set expected") }
    }
    pub fn fp8(self) -> Result<Vec<crate::shared::experts::fp8::Fp8Layer<'a>>> {
        match self { Self::Fp8(w) => Ok(w), _ => anyhow::bail!("non-FP8-family payload where FP8-family expected") }
    }
    pub fn native(self) -> Result<Vec<crate::shared::experts::layer::ExpertWeights<'a>>> {
        match self { Self::Native(w) => Ok(w), Self::Exl3(w) if w.is_empty() => Ok(Vec::new()),
            _ => anyhow::bail!("non-native TP2 halves where native expected") }
    }

    pub fn whole_native(self, expected: &[(crate::shared::experts::layer::ExpertLayer, usize)],
        admitted: usize) -> Result<Vec<crate::shared::experts::layer::ExpertWeights<'a>>> {
        let weights = self.native()?;
        let actual = weights.iter().map(|w| (w.layer, w.budget.resident_bytes)).collect::<Vec<_>>();
        validate_whole_inventory(&actual, expected, admitted)?;
        Ok(weights)
    }
}

fn validate_whole_inventory(actual: &[(crate::shared::experts::layer::ExpertLayer, usize)],
    expected: &[(crate::shared::experts::layer::ExpertLayer, usize)], admitted: usize) -> Result<()> {
    ensure!(actual == expected, "committed whole expert inventory differs from selected layers or resident bytes");
    let bytes = actual.iter().try_fold(0usize, |total, (_, bytes)| total.checked_add(*bytes))
        .context("committed whole expert bytes overflow")?;
    ensure!(bytes <= admitted, "committed whole experts exceed admitted resident bytes");
    Ok(())
}

/// A family's dense operands for one GPU: their destination, and where the
/// TP2 arena starts in the rank's logical space.
pub struct DenseRank<D> {
    pub destination: D,
    pub base: u64,
}

/// One coordinator GPU's TP2 halves alone (the TP2-only group replay).
#[allow(clippy::too_many_arguments)]
pub fn receive_tp2<'a>(
    device: crate::shared::memory::device::Device<'a>, catalog: &OfficialV41Catalog, plan: CoordinatorExpertPlan,
    checked: &CheckedPlan, rank: usize, client: &cuteafd_loader_placement::push_load::PushClient,
    stream: &mut std::net::TcpStream, credentials: cuteafd_loader_placement::push_load::Credentials, slots: usize, slot_bytes: usize,
) -> Result<Option<PushedExperts<'a>>> {
    receive_rank::<NoDense>(device, Some((catalog, plan, checked)), None, rank, client, stream, credentials,
        slots, slot_bytes)
}

/// No dense operands on this rank (families whose dense weights load by mount).
pub struct NoDense;
impl PushDestination for NoDense {
    type Delivered = ();
    fn belongs_to(&self, _: crate::shared::memory::device::Device<'_>) -> bool { true }
    fn logical_bytes(&self) -> usize { 0 }
    fn device_bytes(&self) -> usize { 0 }
    fn check_fragment(&self, _: u64, _: u64) -> Result<()> { anyhow::bail!("no dense operands on this rank") }
    fn destination(&self, _: usize, _: usize) -> Result<cuteafd_ffi::CuteafdDeviceBuffer> {
        anyhow::bail!("no dense operands on this rank")
    }
    fn inspect_device_fragment(&mut self, _: u64, _: &[u8]) -> Result<()> {
        anyhow::bail!("no dense operands on this rank")
    }
    fn copy_validation(&mut self, _: u64, _: &[u8]) -> Result<()> { anyhow::bail!("no dense operands on this rank") }
    fn copied(&mut self, _: u64, _: u64) -> Result<()> { anyhow::bail!("no dense operands on this rank") }
    fn done(self) -> Result<()> { Ok(()) }
}

#[derive(Debug, thiserror::Error)]
#[error("push rank {rank} on device {device}: {stage} failed for {bytes} bytes: {source:#}")]
struct RankJoinError {
    rank: usize,
    device: i32,
    stage: &'static str,
    bytes: usize,
    #[source]
    source: anyhow::Error,
}

fn join_stage<T>(group: u64, rank: usize, device: i32, stage: &'static str, bytes: usize,
    work: impl FnOnce() -> Result<T>) -> Result<T> {
    let start = std::time::Instant::now();
    tracing::info!(group, rank, device, stage, bytes, "coordinator push join stage starting");
    let result = work().map_err(|source| RankJoinError { rank, device, stage, bytes, source });
    tracing::info!(group, rank, device, stage, bytes, elapsed_ms = start.elapsed().as_millis(),
        success = result.is_ok(), "coordinator push join stage finished");
    Ok(result?)
}

/// One coordinator GPU's rank of a push group, received on its own thread and
/// ring under the same control protocol as a Spark rank (a loopback stream to
/// the group driver): its TP2 halves (`tp2`: their entries alone from offset
/// 0, the arena's own footprint) and/or its dense operands (`dense`, in
/// `[0, dense.base)` of the rank). `Ok(None)`: the whole group fell back; every
/// arena reference is dropped before the drained acknowledgment. With no TP2,
/// a committed rank returns no expert weights.
#[allow(clippy::too_many_arguments)]
pub fn receive_rank<'a, D: PushDestination<Delivered = ()>>(
    device: crate::shared::memory::device::Device<'a>,
    tp2: Option<(&OfficialV41Catalog, CoordinatorExpertPlan, &CheckedPlan)>, dense: Option<DenseRank<D>>, rank: usize,
    client: &cuteafd_loader_placement::push_load::PushClient, stream: &mut std::net::TcpStream, credentials: cuteafd_loader_placement::push_load::Credentials,
    slots: usize, slot_bytes: usize,
) -> Result<Option<PushedExperts<'a>>> {
    receive_sets_rank(device, tp2.into_iter().map(|(catalog, plan, checked)| (Some(catalog), plan, checked)).collect(),
        dense, rank, client, stream, credentials, slots, slot_bytes)?.map(single_set).transpose()
}

fn single_set(mut sets: Vec<PushedExperts<'_>>) -> Result<PushedExperts<'_>> {
    ensure!(sets.len() <= 1, "single-set caller received multiple independent expert owners");
    Ok(sets.pop().unwrap_or_default())
}

#[allow(clippy::too_many_arguments)]
fn receive_sets_rank<'a, D: PushDestination<Delivered = ()>>(
    device: crate::shared::memory::device::Device<'a>,
    tp2: Vec<(Option<&OfficialV41Catalog>, CoordinatorExpertPlan, &CheckedPlan)>, dense: Option<DenseRank<D>>, rank: usize,
    client: &cuteafd_loader_placement::push_load::PushClient, stream: &mut std::net::TcpStream, credentials: cuteafd_loader_placement::push_load::Credentials,
    slots: usize, slot_bytes: usize,
) -> Result<Option<Vec<PushedExperts<'a>>>> {
    use crate::shared::memory::{push_consumer, push_initialize, weight_arena::ExpectedCoverage};
    use cuteafd_ffi::push_ring::RegisteredRing;
    use cuteafd_transport::worker_selection::push;
    use std::os::fd::AsRawFd;
    ensure!(!tp2.is_empty() || dense.is_some(), "coordinator rank receives nothing");
    let reads = crate::shared::memory::load_timing::Split::start();
    let library = device.library;
    let cuteafd_loader_placement::push_load::Credentials { group, token, rank: member } = credentials;
    tracing::info!(group, rank, device = device.id, expert_sets = tp2.len(), dense = dense.is_some(),
        "coordinator push rank joining load group");
    let joined = device.run(|| -> Result<_> {
        for (_,plan,_) in &tp2 {
            if let Some((_,programs))=&plan.pmul1x {
                programs.role().require_device(library,device.id)?;
            }
        }
        let arena = tp2.iter().map(|(_, plan, checked)| {
            join_stage(group, rank, device.id, "expert arena", plan.layout.bytes(), || {
                let expected = ExpectedCoverage::from_plan(checked, u32::try_from(rank)?)?;
                let layout = match &plan.fp8 {
                    Some(fp8) => fp8.arena_layout(device.id)?,
                    None => match &plan.fitq2 {
                        Some(set) => set.named_layout(device.id)?,
                        None => plan.layout.clone(),
                    },
                };
                if plan.fitq2.is_some() {
                    plan.scales.destination_tagged(device, layout, expected, super::exl3::fitq2::target_tag())
                } else {
                    plan.scales.destination(device, layout, expected)
                }
            })
        }).collect::<Result<Vec<_>>>()?;
        let arena = if arena.is_empty() { None } else { Some(Sets::new(arena)?) };
        let ring_bytes = RegisteredRing::registered_bytes(slots, slot_bytes)?;
        let ring = join_stage(group, rank, device.id, "host-ring registration", ring_bytes,
            || RegisteredRing::new(library, slots, slot_bytes, Tag::staging("experts/rtx-push-ring"))
                .map_err(|source| PushStartupError::StagingAllocation { device: device.id,
                    bytes: ring_bytes, owner: "receive ring", source: source.into() }.into()))?;
        let joined = join_stage(group, rank, device.id, "SparkNest client.join", ring_bytes, || {
            Ok(client.join(cuteafd_loader_placement::push_load::JoinArgs { group, token,
                rank: member, ring_fd: ring.fd().as_raw_fd(),
                slots: u32::try_from(ring.slots())?, slot_bytes: u32::try_from(ring.slot_bytes())? })?)
        })?;
        Ok((arena, ring, joined))
    });
    if let Err(error) = &joined { tracing::info!(group, rank, %error, "coordinator push rank join failed"); }
    push::joined_with(stream, joined.as_ref().map(|_| ()).map_err(|error| format!("{error:#}"))).context("coordinator push joined frame")?;
    let host_ready = dense.as_ref().map(|rank| rank.destination.host_ready()).unwrap_or_default();
    let candidate = joined.and_then(|(arena, ring, joined)| {
        let delivered = match (arena, dense) {
            (Some(arena), Some(DenseRank { destination, base })) =>
                Some(push_consumer::consume(device, Combined::new(destination, base, arena)?, ring, joined, slots)?),
            (Some(arena), None) => Some(push_consumer::consume(device, arena, ring, joined, slots)?),
            (None, Some(DenseRank { destination, .. })) => {
                push_consumer::consume(device, destination, ring, joined, slots)?;
                None
            }
            (None, None) => unreachable!("checked above"),
        };
        let delivered = delivered.unwrap_or_default();
        ensure!(tp2.len() == delivered.len(), "expert-set delivery count differs from plans");
        tp2.into_iter().zip(delivered).map(|((catalog, plan, _), delivered)| {
        if let Some(set) = plan.fitq2 { return set.initialize(delivered).map(PushedExperts::Fitq2); }
        if plan.qwen4moe.is_some() { return Ok(PushedExperts::Qwen4Moe(delivered)); }
        if let Some(fp8) = &plan.fp8 {
            let initialize = fp8.layers.iter().map(|layer| match &layer.initialize {
                push_initialize::Layer::Fp8 { widen, scalars, scalar_convention, inputs, expand } => push_initialize::Layer::Fp8 {
                    widen: widen.clone(), scalars: scalars.clone(), scalar_convention: *scalar_convention, inputs: inputs.clone(), expand: expand.clone(),
                },
                _ => unreachable!("FP8 planner only emits FP8 initializers"),
            }).collect::<Vec<_>>();
            let ready = std::rc::Rc::new(push_initialize::initialize(delivered, &initialize, None, 0)?);
            return fp8.layers.iter().enumerate().map(|(region, layer)| {
                crate::shared::experts::fp8::Fp8Layer::from_push(ready.clone(), region, layer,
                    fp8.layout.region(region)?.start)
            }).collect::<Result<Vec<_>>>().map(PushedExperts::Fp8);
        }
        if let Some((image,programs))=plan.pmul1x {
            let ready=std::rc::Rc::new(image.initialize(delivered)?);
            return image.tables.into_iter().enumerate().map(|(region,table)|
                crate::shared::experts::pmul1x::weights::PmulWeights::from_push(
                    ready.clone(),region,table,&programs)).collect::<Result<Vec<_>>>().map(PushedExperts::Pmul1x);
        }
        if !plan.exlr8.is_empty() {
            let initialize = plan.exlr8.iter().enumerate().map(|(region, residency)|
                push_initialize::Layer::Exlr8 { region, residency }).collect::<Vec<_>>();
            let ready = std::rc::Rc::new(push_initialize::initialize(delivered, &initialize, None, 0)?);
            return plan.exlr8.into_iter().enumerate().map(|(region, layout)| {
                let budget = crate::shared::experts::exlr8::Exlr8Weights::plan(&layout)?;
                crate::shared::experts::exlr8::Exlr8Weights::from_push(ready.clone(), region, layout, budget)
            }).collect::<Result<Vec<_>>>().map(PushedExperts::Exlr8);
        }
        let catalog = catalog.context("coordinator expert push needs the expert catalog")?;
        if !plan.native.is_empty() {
            // Native halves: the Spark native post-Done plane transform, then views.
            let mut scalar_offset = 0;
            let initialize = plan.native.iter().enumerate().map(|(region, layout)| {
                let first = scalar_offset;
                scalar_offset += layout.scalar_bytes();
                push_initialize::Layer::Native { region, layout, scalars: first..scalar_offset }
            }).collect::<Vec<_>>();
            let ready = std::rc::Rc::new(push_initialize::initialize(delivered, &initialize, None, plan.scratch_bytes())?);
            return plan.native.iter().zip(&plan.native_layers).enumerate().map(|(region, (layout, &selection))| {
                let budget = crate::shared::experts::layer::ExpertWeights::plan(library, catalog, selection)?;
                crate::shared::experts::layer::ExpertWeights::from_push(library, ready.clone(), region, selection,
                    layout, budget)
            }).collect::<Result<Vec<_>>>().map(PushedExperts::Native);
        }
        let initialize = plan.residencies.iter().enumerate().map(|(region, residency)|
            push_initialize::Layer::Exl3 { region, residency }).collect::<Vec<_>>();
        let ready = std::rc::Rc::new(push_initialize::initialize(delivered, &initialize, Some(&plan.validation), 0)?);
        plan.residencies.into_iter().enumerate().map(|(region, layout)| {
            use crate::shared::experts::layer::ExpertLayer;
            // The mount loader's selection of this residency.
            let selection = match (layout.layer, layout.world) {
                (V41Exl3Layer::Backbone(layer), 2) => ExpertLayer::BackboneTp2 { layer, rank: layout.rank },
                (V41Exl3Layer::Backbone(layer), 1) => ExpertLayer::BackboneFull { layer },
                (V41Exl3Layer::Dspark(stage), 1) => ExpertLayer::Dspark { stage },
                (layer, world) => anyhow::bail!("coordinator EXL3 residency {layer:?} at world {world}"),
            };
            let budget = crate::shared::experts::exl3::Exl3Weights::plan(catalog, selection)?;
            crate::shared::experts::exl3::Exl3Weights::from_push(ready.clone(), region, layout, budget)
        }).collect::<Result<Vec<_>>>().map(PushedExperts::Exl3)
        }).collect::<Result<Vec<_>>>()
    });
    if let Err(error) = &candidate { tracing::warn!(group, rank, error = %format_args!("{error:#}"), "coordinator push candidate rejected"); }
    if push::completed_with(stream, candidate.as_ref().map(|_| ()).map_err(|error| format!("{error:#}"))).context("coordinator push completion")? {
        let weights = candidate?;
        for ready in host_ready { ready.store(true, std::sync::atomic::Ordering::Release); }
        #[cfg(any(test, feature = "test-support"))]
        {
            assert_eq!(reads.read_bytes(), 0, "coordinator rank {rank} receiver read the mount");
            eprintln!("coordinator rank {rank}: zero receiver-thread mount bytes");
        }
        reads.log("coordinator receiver push");
        tracing::info!(group, rank, expert_sets = weights.len(), layers = weights.iter().map(PushedExperts::len).sum::<usize>(), "coordinator push committed; publishing ready rank arena");
        return Ok(Some(weights));
    }
    // A successful local candidate is dropped before acknowledging the group drain.
    let allocation_error = candidate.err().filter(|error| error.chain().any(|cause|
        matches!(cause.downcast_ref::<PushStartupError>(), Some(PushStartupError::StagingAllocation { .. }))));
    ensure!(!library.is_quarantined_after_failed_drain(), "failed push drain prevents safe startup cleanup");
    push::drained(stream).context("coordinator push drained barrier")?;
    tracing::warn!(group, rank, "whole push group discarded before coordinator startup failure");
    if let Some(error) = allocation_error { return Err(error); }
    Ok(None)
}

/// A family's dense plan for one GPU: device entries from 0 of the rank's
/// logical space up to `base` (where the TP2 arena starts), and `host_bytes`
/// of staged entries placed at the `host_base` the driver passes (after the
/// TP2 arena's device and host bytes).
pub struct DensePlan {
    pub base: u64,
    pub host_bytes: u64,
    pub host_staging: super::dense::HostStaging,
    pub peer_copies: Vec<super::dense::PeerCopy>,
    pub append: Box<dyn Fn(&mut cuteafd_loader_placement::push_load::builder::Builder, u32, u64) -> Result<()> + Send>,
}

/// A rank's logical bytes: dense device `[0, base)`, the TP2 arena, then
/// (after a gap) the dense staged steps: (where those start, the total).
fn rank_bytes(base: u64, tp2: u64, host: u64) -> (u64, u64) {
    let host_base = if tp2 == 0 { base } else { (base + tp2 + 1).next_multiple_of(256) };
    (host_base, if host == 0 { base + tp2 } else { host_base + host })
}

type DenseSlot = std::sync::Arc<std::sync::Mutex<Option<Vec<DensePlan>>>>;

/// Whole experts, or one EXL3 TP2 half of them, on one placement-selected coordinator rank. The
/// checkpoint shard (world 1/rank 0, or the half) is independent of the owning coordinator rank.
#[derive(Clone, Debug)]
pub struct WholeOwner {
    pub rank: usize,
    pub selections: Vec<crate::shared::experts::layer::ExpertLayer>,
    pub budget: usize,
}

/// Expert owners are independent of the dense ranks: every dense GPU joins,
/// including ranks with no whole expert layers assigned by placement.
#[derive(Clone, Debug)]
pub enum CoordinatorExperts {
    Tp2 { layers: Vec<usize>, budgets: Vec<usize> },
    Pmul1x { layers: Vec<usize>, budgets: Vec<usize>, programs: cuteafd_ffi::pmul1x::RolePrograms },
    Exlr8 { manifest: String, layers: Vec<usize>, budgets: Vec<usize> },
    Whole { owners: Vec<WholeOwner> },
    Native { owners: Vec<WholeOwner> },
    /// One independently retired routed FITQ set across all RTX ranks.
    Fitq2(Box<[crate::shared::memory::push_fitq2::RtxSet]>),
    /// Independently retired expert sets, in publication order on every GPU.
    Sets(Vec<CoordinatorExperts>),
    /// Qwen4 MoE rank sets of every active coordinator push GPU: admitted per-rank
    /// target and (on rank 0 only) Whole MTP arenas, read from the checkpoint's own sources.
    Qwen4Moe { sources: std::sync::Arc<cuteafd_loader_qwen4::placement::families::qwen4::moe_experts::mount::ExpertSources>,
        ranks: Vec<Vec<cuteafd_loader_qwen4::placement::families::qwen4::moe_experts::ExpertArena>> },
}

impl CoordinatorExperts {
    /// All-Spark routing still joins all dense ranks, without expert owners.
    pub(crate) fn fitq2_sets<const N: usize>(sets: Vec<[crate::shared::memory::push_fitq2::RtxSet; N]>) -> Option<Self> {
        (!sets.is_empty()).then(|| Self::Sets(sets.into_iter()
            .map(|pair| Self::Fitq2(Box::new(pair))).collect()))
    }

    fn validate_ranks(&self, gpus: usize) -> Result<()> {
        match self {
            Self::Sets(sets) => {
                ensure!(!sets.is_empty(), "coordinator expert sets are empty");
                for set in sets { set.validate_ranks(gpus)?; }
            }
            Self::Fitq2(ranks) => {
                ensure!(ranks.len() == gpus, "FITQ expert and dense rank counts differ");
                match ranks.as_ref() {
                    [whole] => whole.check_whole()?,
                    [left, right] => left.check_pair(right)?,
                    _ => anyhow::bail!("FITQ requires one or two RTX ranks"),
                }
            }
            Self::Tp2 { budgets, .. } => ensure!(gpus == 2 && budgets.len() == gpus,
                "coordinator TP2 budgets require two ranks"),
            Self::Pmul1x { budgets, programs, .. } => ensure!(matches!(gpus,1|2) && budgets.len() == gpus
                && programs.role() == cuteafd_ffi::pmul1x::Role::Rtx, "PMUL push requires qualified RTX whole/TP2 programs"),
            Self::Exlr8 { budgets, .. } => ensure!(budgets.len() == gpus,
                "coordinator EXLR8 budgets differ from dense ranks"),
            Self::Qwen4Moe { ranks, .. } => ensure!(
                ranks.len() == gpus && ranks.iter().all(|sets| !sets.is_empty()),
                "Qwen4 MoE push rank sets ({}) differ from active coordinator push ranks ({gpus})",
                ranks.len()
            ),
            Self::Whole { owners } | Self::Native { owners } => {
                ensure!(!owners.is_empty(), "whole coordinator push needs expert owners");
                let mut ranks = std::collections::BTreeSet::new();
                for owner in owners {
                    ensure!(owner.rank < gpus && ranks.insert(owner.rank) && !owner.selections.is_empty(),
                        "whole expert owner is empty, duplicated or outside coordinator ranks");
                }
            }
        }
        Ok(())
    }

    /// Whether any set reads the checkpoint's expert catalog.
    fn needs_catalog(&self) -> bool {
        match self {
            Self::Sets(sets) => sets.iter().any(Self::needs_catalog),
            Self::Qwen4Moe { .. } | Self::Fitq2(_) => false,
            _ => true,
        }
    }

    fn plans(&self, catalog: Option<&OfficialV41Catalog>, gpu: usize) -> Result<Vec<CoordinatorExpertPlan>> {
        match self {
            Self::Sets(sets) => sets.iter().try_fold(Vec::new(), |mut plans, set| {
                plans.extend(set.plans(catalog, gpu)?);
                Ok(plans)
            }),
            Self::Fitq2(ranks) => {
                let set = ranks.get(gpu).context("FITQ rank out of range")?;
                Ok(vec![CoordinatorExpertPlan::fitq2(set.clone(), gpu)?])
            }
            Self::Qwen4Moe { sources, ranks } => {
                use crate::shared::memory::push_coordinator::Qwen4MoeSet;
                ranks.get(gpu).context("Qwen4 MoE push rank out of range")?
                    .iter().cloned()
                    .map(|arena| CoordinatorExpertPlan::qwen4moe(Qwen4MoeSet { sources: sources.clone(), arena }, gpu))
                    .collect()
            }
            _ => Ok(self.plan(catalog.context("coordinator expert push needs the expert catalog")?, gpu)?
                .into_iter().collect()),
        }
    }

    /// Dense-only ranks have no expert plan. A whole owner's checkpoint shard
    /// identity never depends on its position in the coordinator group.
    fn plan(&self, catalog: &OfficialV41Catalog, gpu: usize) -> Result<Option<CoordinatorExpertPlan>> {
        let plan = match self {
            Self::Sets(_) | Self::Fitq2(_) | Self::Qwen4Moe { .. } => anyhow::bail!("expert sets require the multi-set planner"),
            Self::Pmul1x { layers, programs, budgets } => CoordinatorExpertPlan::pmul1x(catalog,programs,layers,
                budgets.len(),gpu,*budgets.get(gpu).context("PMUL RTX push missing admitted rank budget")?)?,
            Self::Exlr8 { manifest, layers, budgets } => CoordinatorExpertPlan::exlr8(catalog, manifest, layers, budgets.len(), gpu,
                *budgets.get(gpu).context("coordinator EXLR8 TP2 budget per GPU")?)?,
            Self::Tp2 { layers, budgets } => CoordinatorExpertPlan::new(catalog, layers, gpu,
                *budgets.get(gpu).context("coordinator TP2 budget per GPU")?)?,
            Self::Whole { owners } | Self::Native { owners } => {
                let Some(WholeOwner { selections, budget, .. }) = owners.iter().find(|owner| owner.rank == gpu)
                    else { return Ok(None) };
                if matches!(self, Self::Native { .. }) {
                    return CoordinatorExpertPlan::native_selected(catalog, selections, gpu, *budget).map(Some);
                }
                use crate::shared::experts::layer::ExpertLayer;
                let half = selections.iter().any(|s| matches!(s, ExpertLayer::BackboneTp2 { .. }));
                ensure!(if half { catalog.exl3().is_some() && selections.iter().all(|s| matches!(s, ExpertLayer::BackboneTp2 { .. })) }
                    else { selections.iter().all(|s| matches!(s, ExpertLayer::BackboneFull { .. } | ExpertLayer::Dspark { .. })) },
                    "an owner's coordinator plan takes full backbone layers and draft stages, or EXL3 TP2 halves alone");
                if catalog.exl3().is_none() {
                    let layers = selections.iter().map(|s| match s {
                        ExpertLayer::BackboneFull { layer } => Ok(*layer),
                        _ => anyhow::bail!("native whole coordinator push requires backbone layers"),
                    }).collect::<Result<Vec<_>>>()?;
                    CoordinatorExpertPlan::whole_native(catalog, &layers, *budget)?
                } else {
                    let residencies = selections.iter().map(|&s| crate::shared::experts::exl3::planned_residency(catalog, s))
                        .collect::<Result<Vec<_>>>()?;
                    if half { CoordinatorExpertPlan::half(residencies, *budget)? } else { CoordinatorExpertPlan::whole(residencies, *budget)? }
                }
            }
        };
        Ok(Some(plan))
    }
}

/// The coordinator side of one Spark push group: one rank per coordinator GPU
/// (one or two), each carrying its admitted TP2 expert halves and/or the
/// family's dense operands. Per-GPU TP2 plans, the in-process loopback
/// streams, and the entries the group driver appends after the Spark ranks.
pub struct CoordinatorPush {
    gpus: Vec<(Vec<CoordinatorExpertPlan>, std::net::TcpStream)>,
    host: String,
    snapshot: std::path::PathBuf,
    dense: DenseSlot,
    /// The group driver when no Spark admission drives the group (coordinator ranks alone).
    driver: Option<AloneDriver>,
    /// The SparkNest push endpoint the ranks join (and an alone driver creates on).
    socket: Option<String>,
}

/// Diagnostics only: logical ring bytes and the source-frontier upper bound.
struct HostStagingBound {
    total: u64,
    expert: Vec<u64>,
    dense: Vec<u64>,
    retained: Vec<u64>,
}

fn sets_host_envelope(plans: &[&[CoordinatorExpertPlan]], dense: &[super::dense::HostStaging]) -> Result<HostStagingBound> {
    ensure!(dense.is_empty() || dense.len() == plans.len(), "push dense host rank identity");
    let sum = |plans: &[CoordinatorExpertPlan], bytes: fn(&CoordinatorExpertPlan) -> Result<usize>| -> Result<u64> {
        plans.iter().try_fold(0u64, |total, plan| total.checked_add(u64::try_from(bytes(plan)?)?)
            .context("expert sets host extent overflow"))
    };
    let expert = plans.iter().map(|plans| sum(plans, CoordinatorExpertPlan::transient_host_bytes)).collect::<Result<Vec<_>>>()?;
    let dense = (0..plans.len()).map(|rank| dense.get(rank).map_or(Ok(0), |p| p.bytes())
        .and_then(|bytes| Ok(u64::try_from(bytes)?))).collect::<Result<Vec<_>>>()?;
    let retained = plans.iter().map(|plans| sum(plans, CoordinatorExpertPlan::retained_host_bytes)).collect::<Result<Vec<_>>>()?;
    let rings = (plans.len() * ring_bytes()?) as u64;
    let total = expert.iter().chain(&dense).chain(&retained).try_fold(rings, |sum, bytes|
        sum.checked_add(*bytes).context("coordinator push host staging extent overflow"))?;
    Ok(HostStagingBound { total, expert, dense, retained })
}

/// The push group driver of coordinator ranks alone, on its own thread; joined
/// after every rank has committed or drained.
struct AloneDriver {
    cancel: Vec<std::net::TcpStream>,
    thread: Option<std::thread::JoinHandle<Result<()>>>,
}
impl AloneDriver {
    fn join(mut self) -> Result<()> {
        self.thread.take().map_or(Ok(()), |thread| thread.join()
            .map_err(|_| anyhow::anyhow!("coordinator push driver panicked"))?)
    }
}
impl Drop for AloneDriver {
    fn drop(&mut self) {
        for stream in &self.cancel { let _ = stream.shutdown(std::net::Shutdown::Both); }
        if let Some(thread) = self.thread.take() { let _ = thread.join(); }
    }
}

/// The push client on `socket`, or the configured endpoint.
fn client(socket: Option<String>) -> Result<cuteafd_loader_placement::push_load::PushClient> {
    Ok(match socket {
        Some(socket) => cuteafd_loader_placement::push_load::PushClient::at(socket, cuteafd_loader_placement::push_load::PUSH_IDLE_TIMEOUT)?,
        None => cuteafd_loader_placement::push_load::PushClient::default(),
    })
}

/// Group rank of coordinator GPU `gpu` after `sparks` Spark ranks.
fn group_rank(sparks: usize, gpu: usize) -> usize { sparks + gpu }

fn validate_selected_catalog(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    catalog: Option<&OfficialV41Catalog>) -> Result<()> {
    if let Some(catalog) = catalog {
        let selected = catalog.selected_view().context("selected-view push requires a selected-view expert catalog")?;
        ensure!(selected.snapshot() == view.snapshot() && selected.fingerprint() == view.fingerprint(),
            "push expert catalog differs from selected attention view");
    }
    Ok(())
}

impl CoordinatorPush {
    /// Metadata only, before any allocation: `gpus` coordinator ranks, with each
    /// GPU's admitted TP2 halves when `tp2` is (layers, per-GPU resident budgets).
    pub fn prepare(snapshot: &std::path::Path, catalog: Option<&OfficialV41Catalog>, gpus: usize,
        experts: Option<CoordinatorExperts>)
        -> Result<(Self, Vec<std::net::TcpStream>, crate::shared::memory::push_exl3::CoordinatorRanks)> {
        ensure!((1..=2).contains(&gpus), "one or two coordinator GPUs");
        let (_, host) = cuteafd_loader_placement::push_load::namespace(snapshot)?;
        let plans = match &experts {
            Some(experts) => {
                experts.validate_ranks(gpus)?;
                (0..gpus).map(|gpu| experts.plans(catalog, gpu)).collect::<Result<Vec<_>>>()?
            }
            None => (0..gpus).map(|_| Vec::new()).collect(),
        };
        for (gpu, sets) in plans.iter().enumerate() {
            for plan in sets {
                if let Some(set) = &plan.fitq2 { set.check(snapshot, gpu)?; }
            }
        }
        let (mut driver, mut ranks) = (Vec::new(), Vec::new());
        for _ in 0..gpus {
            let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
            let rank = std::net::TcpStream::connect(listener.local_addr()?)?;
            let (accepted, _) = listener.accept()?;
            driver.push(accepted);
            ranks.push(rank);
        }
        let dense: DenseSlot = Default::default();
        // TP2 entries are re-derived from headers; dense entries (set before the
        // offers are sent) carry no device state either.
        let append_experts = experts;
        let append_dense = dense.clone();
        let append = Box::new(move |builder: &mut cuteafd_loader_placement::push_load::builder::Builder,
            catalog: Option<&OfficialV41Catalog>, offers: &[cuteafd_transport::worker_selection::push::Offer]| -> Result<()> {
            ensure!(offers.len() == gpus, "coordinator push offer count differs");
            let dense = append_dense.lock().map_err(|_| anyhow::anyhow!("coordinator dense plan poisoned"))?;
            for (gpu, offer) in offers.iter().enumerate() {
                let rank = u32::try_from(offer.rank)?;
                let (base, host) = dense.as_ref().map_or((0, 0), |dense| (dense[gpu].base, dense[gpu].host_bytes));
                let tp2 = append_experts.as_ref().map(|experts| experts.plans(catalog, gpu))
                    .transpose()?.unwrap_or_default();
                let layout = SetLayout::plans(&tp2)?;
                let (host_base, total) = rank_bytes(base, layout.logical_bytes(), host);
                if let Some(dense) = dense.as_ref() { (dense[gpu].append)(builder, rank, host_base)?; }
                for (index, plan) in tp2.iter().enumerate() {
                    let (device, host) = layout.offsets(index)?;
                    plan.append_split(builder, catalog, rank, base + device, base + host)?;
                }
                ensure!(offer.placement.is_empty() && offer.arena_bytes == total,
                    "coordinator push offer differs from its admitted arenas");
            }
            Ok(())
        });
        let ranks_spec = crate::shared::memory::push_exl3::CoordinatorRanks { pmul_future_host_bytes: None, ranks: gpus, append };
        Ok((Self { gpus: plans.into_iter().zip(ranks).collect(), host, snapshot: snapshot.to_path_buf(), dense,
            driver: None, socket: None }, driver, ranks_spec))
    }

    /// Bind the group to the selected checkpoint catalog without reopening the default view.
    pub fn prepare_view(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        catalog: Option<&OfficialV41Catalog>, gpus: usize, experts: Option<CoordinatorExperts>)
        -> Result<(Self, Vec<std::net::TcpStream>, crate::shared::memory::push_exl3::CoordinatorRanks)> {
        validate_selected_catalog(view, catalog)?;
        Self::prepare(view.snapshot(), catalog, gpus, experts)
    }

    /// [`Self::prepare`] for a launch without Spark peers: the coordinator GPUs
    /// form the push group alone, driven by a thread of this owner (the same
    /// whole-group commit or drained failure). Every family's coordinator dense
    /// records push this way on Spark-free layouts.
    /// With `experts`, the GPUs' admitted expert layers join the group too.
    pub fn prepare_alone(snapshot: &std::path::Path, catalog: Option<&OfficialV41Catalog>, gpus: usize,
        experts: Option<CoordinatorExperts>) -> Result<Self> {
        Self::prepare_alone_at(snapshot, catalog, gpus, experts, None)
    }

    /// [`Self::prepare_alone`] on push endpoint `socket` (None: the configured one).
    pub fn prepare_alone_at(snapshot: &std::path::Path, catalog: Option<&OfficialV41Catalog>, gpus: usize,
        experts: Option<CoordinatorExperts>, socket: Option<String>) -> Result<Self> {
        Self::prepare_alone_group(snapshot, catalog, gpus, experts, socket, None)
    }

    pub fn prepare_alone_view(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        catalog: Option<&OfficialV41Catalog>, gpus: usize, experts: Option<CoordinatorExperts>) -> Result<Self> {
        validate_selected_catalog(view, catalog)?;
        Self::prepare_alone_group(view.snapshot(), catalog, gpus, experts, None, Some(view.clone()))
    }

    fn prepare_alone_group(snapshot: &std::path::Path, catalog: Option<&OfficialV41Catalog>, gpus: usize,
        experts: Option<CoordinatorExperts>, socket: Option<String>,
        view: Option<cuteafd_loader_placement::plan::checkpoint::CheckpointView>) -> Result<Self> {
        let needs_catalog = experts.as_ref().is_some_and(CoordinatorExperts::needs_catalog);
        let (mut push, streams, ranks) = Self::prepare(snapshot, catalog, gpus, experts)?;
        push.socket = socket.clone();
        let cancel = streams.iter().map(std::net::TcpStream::try_clone).collect::<std::io::Result<Vec<_>>>()?;
        let snapshot = snapshot.to_path_buf();
        let thread = std::thread::Builder::new().name("coordinator-push".into()).spawn(move || {
            let mut streams = streams;
            cuteafd_transport::worker_selection::push::coordinate(&mut streams, |offers| {
                // As the Spark driver: the expert catalog is reopened on this thread.
                let catalog = needs_catalog.then(|| match &view {
                    Some(view) => cuteafd_loader::read_expert_catalog_view(view),
                    None => cuteafd_loader::read_expert_catalog(&snapshot),
                }).transpose()?;
                crate::shared::memory::push_exl3::prepare_coordinator(&snapshot, catalog.as_ref(), offers, &ranks,
                    &client(socket.clone())?)
            })
        })?;
        push.driver = Some(AloneDriver { cancel, thread: Some(thread) });
        Ok(push)
    }

    /// Test-only: publish a plan dump's finished dense plans to the group's
    /// coordinator rows, as `receive_with` does before the offers are sent.
    #[cfg(any(test, feature = "test-support"))]
    pub fn install_dense(&mut self, plans: Vec<DensePlan>) {
        *self.dense.lock().expect("coordinator dense slot") = Some(plans);
    }

    /// Single-set families reject unexpected extra owners instead of dropping them.
    pub fn receive_with<'a, D: PushDestination<Delivered = ()>, U>(self,
        devices: Vec<crate::shared::memory::device::Device<'a>>, catalog: Option<&OfficialV41Catalog>, sparks: usize,
        dense: Option<Result<(Vec<DensePlan>, Vec<D>)>>, beside: impl FnOnce() -> U)
        -> (Result<Option<Vec<PushedExperts<'a>>>>, U) {
        let (result, value) = self.receive_sets_with(devices, catalog, sparks, dense, beside);
        (result.and_then(|ranks| ranks.map(|ranks| ranks.into_iter().map(single_set).collect()).transpose()), value)
    }

    /// Receives every coordinator GPU (two: each on its own thread) while
    /// `beside` runs on this thread. `dense`: each GPU's plan (published to the
    /// group driver before the offers) and destination (unaliased descriptors of
    /// operand allocations the caller keeps alive and unread until this returns
    /// and the group commits). Planning failures decline all coordinator
    /// ranks and fail startup only after the peer handshake completes.
    #[allow(clippy::type_complexity)]
    pub fn receive_sets_with<'a, D: PushDestination<Delivered = ()>, U>(self,
        devices: Vec<crate::shared::memory::device::Device<'a>>, catalog: Option<&OfficialV41Catalog>, sparks: usize,
        dense: Option<Result<(Vec<DensePlan>, Vec<D>)>>, beside: impl FnOnce() -> U)
        -> (Result<Option<Vec<Vec<PushedExperts<'a>>>>>, U) {
        let _operation = cuteafd_ffi::memory_ledger::load_diagnostic::operation(
            if dense.is_some() { "core-push-group" } else { "expert-push-group" });
        use cuteafd_ffi::push_ring::{DEFAULT_SLOTS, DEFAULT_SLOT_BYTES};
        let Self { gpus, host, snapshot, dense: slot, driver, socket } = self;
        if devices.len() != gpus.len() || dense.as_ref().is_some_and(|d| d.as_ref()
            .is_ok_and(|(p, d)| p.len() != gpus.len() || d.len() != gpus.len())) {
            return (Err(anyhow::anyhow!("coordinator push GPUs differ from their plans")), beside());
        }
        let peer_copies = dense.as_ref().and_then(|d| d.as_ref().ok()).map(|(plans, _)|
            plans.iter().flat_map(|plan| plan.peer_copies.iter().cloned()).collect::<Vec<_>>()).unwrap_or_default();
        let world = sparks + gpus.len();
        // Record the upper bound for diagnostics before offers. A planning error
        // still sends declines to release Spark peers.
        let planning = (|| -> Result<()> {
            if let Some(Err(error)) = &dense { anyhow::bail!("dense planning: {error:#}"); }
            let staging = dense.as_ref().and_then(|d| d.as_ref().ok())
                .map(|(plans, _)| plans.iter().map(|p| p.host_staging).collect::<Vec<_>>()).unwrap_or_default();
            let plans = gpus.iter().map(|(plans, _)| plans.as_slice()).collect::<Vec<_>>();
            let actual = sets_host_envelope(&plans, &staging)?;
            tracing::info!(host_bound_bytes = actual.total, expert_bytes = ?actual.expert,
                dense_bytes = ?actual.dense, retained_bytes = ?actual.retained,
                "coordinator push host staging bound before offers");
            Ok(())
        })();
        let declined = planning.is_err();
        let (bases, destinations): (Vec<(u64, u64)>, Vec<Option<D>>) = match dense.and_then(Result::ok) {
            Some((plans, destinations)) => {
                let bases = plans.iter().map(|p| (p.base, p.host_bytes)).collect();
                match slot.lock() {
                    Ok(mut slot) => *slot = Some(plans),
                    Err(_) => return (Err(anyhow::anyhow!("coordinator dense plan poisoned")), beside()),
                }
                (bases, destinations.into_iter().map(Some).collect())
            }
            None => (vec![(0, 0); gpus.len()], (0..gpus.len()).map(|_| None).collect()),
        };
        let client = match client(socket) { Ok(client) => client, Err(error) => return (Err(error), beside()) };
        let phase = crate::shared::memory::load_timing::Split::start();
        let (snapshot, namespace_host) = (&snapshot, &host);
        let receive = |gpu: usize, (tp2, mut stream, dense): (Vec<CoordinatorExpertPlan>, std::net::TcpStream, Option<D>)| {
            let rank = group_rank(sparks, gpu);
            let (base, host) = bases[gpu];
            let planned = crate::shared::memory::load_timing::step(Some(devices[gpu].id), "plan this card", 0, || -> Result<_> {
                ensure!(!declined, "coordinator dense operands were not planned");
                let (root, _) = cuteafd_loader_placement::push_load::namespace(snapshot)?;
                tp2.iter().map(|plan| {
                    let checked = plan.checked(catalog, &root, world, rank)?;
                    ensure!(checked.plan.files.iter().all(|f| cuteafd_loader_placement::push_load::is_push_shard(&root.join(f))),
                        "coordinator push source is not a SparkNest shard");
                    Ok(checked)
                }).collect::<Result<Vec<_>>>()
            });
            if let Err(error) = &planned { tracing::warn!(gpu, %error, "coordinator push planning failed; declining group"); }
            let tp2_bytes = SetLayout::plans(&tp2)?.logical_bytes();
            let (_, arena_bytes) = rank_bytes(base, tp2_bytes, host);
            let offer = planned.as_ref().map(|_| cuteafd_transport::worker_selection::push::Offer {
                rank, host: namespace_host.clone(), arena_bytes, placement: Vec::new() })
                .map_err(|error| format!("{error:#}"));
            let (checked, credentials) = planned_offer(&mut stream, planned, offer)?;
            let tp2 = tp2.into_iter().zip(&checked).map(|(plan, checked)| (catalog, plan, checked)).collect();
            receive_sets_rank(devices[gpu], tp2, dense.map(|destination| DenseRank { destination, base }), rank,
                &client, &mut stream, credentials, DEFAULT_SLOTS, DEFAULT_SLOT_BYTES)
        };
        let inputs: Vec<_> = gpus.into_iter().zip(destinations).map(|((tp2, stream), dense)| (tp2, stream, dense)).collect();
        let (results, value) = if inputs.len() == 2 {
            let [first, second]: [_; 2] = match inputs.try_into() { Ok(pair) => pair, Err(_) => unreachable!() };
            // SAFETY: each GPU's input (its plan, stream and dense destination) is used by
            // that GPU's thread only; the dense descriptors refer to allocations the caller
            // keeps alive and unread until this returns. Each GPU result is a freshly
            // committed, drained rank arena and its views, unaliased (every Rc clone stays
            // inside that GPU's Vec); a fallback returns None after dropping its arena.
            let (pair, value) = unsafe { cuteafd_ffi::synchronized_load::load_pair_with([first, second], receive, beside) };
            (pair.map(Vec::from), value)
        } else {
            let mut inputs = inputs;
            let result = inputs.pop().context("one coordinator GPU").and_then(|input| receive(0, input)).map(|r| vec![r]);
            (result, beside())
        };
        // Every rank has committed or drained: the driver has finished its protocol.
        let driven = driver.map_or(Ok(()), AloneDriver::join);
        let pushed = results.and_then(|results| {
            driven?;
            let committed = results.iter().filter(|r| r.is_some()).count();
            match committed {
                0 => Ok(None),
                n if n == results.len() => Ok(Some(results.into_iter().map(|r| r.unwrap_or_default()).collect())),
                _ => anyhow::bail!("coordinator push GPUs disagree on the group commit"),
            }
        });
        let pushed = match planning {
            Err(error) => Err(PushStartupError::Planning(error).into()),
            Ok(()) => match pushed {
                // Preserve the driver's refusal, including the rejecting rank's reason.
                Err(error) if matches!(error.downcast_ref::<PushStartupError>(), Some(PushStartupError::Uncommitted(_))) => Err(error),
                result => PushPolicy::Required.committed(result).map_err(Into::into),
            },
        };
        let pushed = devices.first().context("peer load copies need a coordinator device")
            .and_then(|device| super::dense::committed_peer_copies(device.library, pushed, &peer_copies));
        phase.log("coordinator group push");
        (pushed, value)
    }
}

/// Planning failures must participate in Begin/decline before being returned.
fn planned_offer<T>(stream: &mut std::net::TcpStream, planned: Result<T>,
    offer: std::result::Result<cuteafd_transport::worker_selection::push::Offer, String>)
    -> Result<(T, cuteafd_loader_placement::push_load::Credentials)> {
    use cuteafd_transport::worker_selection::push::Begin;
    let begin = cuteafd_transport::worker_selection::push::offer_with(stream, offer)?;
    let planned = planned.map_err(PushStartupError::Planning)?;
    match begin {
        Begin::Join(credentials) => Ok((planned, credentials)),
        Begin::Declined(cause) => Err(PushStartupError::Uncommitted(Some(cause)).into()),
    }
}
