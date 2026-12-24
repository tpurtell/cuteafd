//! Persistent rank-local target owners and the ordinary forward stage order.
//! Expert execution and multi-rank completion are supplied by the engine;
//! this module does not create either a backend or an alternative model path.
use super::projections::ProjectionScratch;
use super::{
    StepPhase,
    cache::{CacheRank, TargetPrefix},
    forward::{self, F32Meet, Forward, HeadPairBuffers, OrdinaryRank, OrdinaryUnit, RouteViews},
    mla::{AttentionUnit, TargetPhases},
    native::{NativeTarget, TargetHead},
    projections::RankProjections,
    request::{BatchLimits, DecodeAppend, PendingOrdinaryDecode, PrefillSubmission, UnitInput},
};
use crate::shared::{
    distributed_head::Handoff,
    memory::device::{Device, DeviceOwner, Event, Stream},
    peer_split::{self, PeerExchange, RankDevice},
    prefill_pipeline::{FfnRoute, PrefillHooks, Unit, run_prefill_units},
    prefix::view,
    token_io::DeviceLogits,
};
use anyhow::{Context, Result, ensure};
use cuteafd_engine::prefix::RefPagePool;
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, programs::Programs};
use cuteafd_loader_ernie55_flash::{families::ernie55_flash::Ernie55FlashConfig, families::ernie55_flash::execution, families::ernie55_flash::execution::PairTransportAdmission, families::ernie55_flash::execution::TargetCacheGeometry, families::ernie55_flash::execution::WorkspaceAdmission, families::ernie55_flash::projections::WeightPlan};
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use std::rc::Rc;

/// Separate static owner: borrowed by the executor for its entire lifetime,
/// including startup phase initialization and all ordinary requests.
pub struct RankWeights<'a> {
    projections: RankProjections<'a>,
    native: NativeTarget<'a>,
    device: Device<'a>,
    rank: usize,
    ranks: usize,
    rows: usize,
}

impl<'a> RankWeights<'a> {
    pub fn load(
        device: Device<'a>,
        programs: &'a Programs<'a>,
        checkpoint: &Checkpoint,
        cfg: &Ernie55FlashConfig,
        rank: usize,
        ranks: usize,
        rows: usize,
        decode_rows: usize,
        context: usize,
        admitted: usize,
        attention: cuteafd_loader_placement::placement::AttentionPlacement,
        target_prefill: Option<cuteafd_loader_ernie55_flash::families::ernie55_flash::projections::TargetPrefill>,
    ) -> Result<Self> {
        ensure!(
            matches!(ranks, 1 | 2)
                && rank < ranks
                && (1..=4096).contains(&rows)
                && (1..=cuteafd_loader_ernie55_flash::plan::families::ernie55_flash::WIDE_DECODE_ROWS as usize).contains(&decode_rows)
                && decode_rows <= rows
                && context > 0
                && context as u64 <= cfg.max_position,
            "ERNIE target rank capacity"
        );
        let plan = WeightPlan::target(cfg, checkpoint, rank, ranks, attention)?;
        let native = device.run(|| NativeTarget::load(programs, ranks, rows, decode_rows, context))?;
        let projections =
            RankProjections::load(device, programs, checkpoint, &plan, rows, decode_rows, admitted, target_prefill)?;
        Ok(Self {
            projections,
            native,
            device,
            rank,
            ranks,
            rows,
        })
    }

    /// Exact workspace demand for this bound rank and head-row capacity,
    /// including alignment in packed projection scratch. The caller reconciles
    /// these named demands with placement before constructing a live lane.
    pub fn workspace_requirements(
        &self,
        cfg: &Ernie55FlashConfig,
        head_rows: usize,
        ordinary_slots: usize,
        state_slots: usize,
        context_mla: Option<cuteafd_core::MlaKvLayout>,
        bms: bool,
    ) -> Result<WorkspaceAdmission> {
        ensure!(
            (1..=self.rows).contains(&head_rows),
            "ERNIE selected head capacity"
        );
        let layer = cfg
            .mla_layers()
            .into_iter()
            .find(|&layer| cfg.mla_owner(layer, self.ranks) == Some(self.rank))
            .context("ERNIE rank has no MLA layer")?;
        let stride = self
            .projections
            .layout(&format!(
                "model.layers.{layer}.self_attn.kv_a_proj_with_mqa"
            ))?
            .shape[0];
        let context = self.native.context();
        let mut workspace = WorkspaceAdmission::new(
            self.rows,
            head_rows,
            self.rank,
            self.ranks,
            context,
            stride,
            self.projections.scratch_bytes()?,
            ordinary_slots,
            state_slots,
            context_mla,
            bms,
        )?;
        workspace.mul1_prefill = self.projections.prefill.as_ref().map(|layout| layout.receipts()).transpose()?;
        Ok(workspace)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Attention(usize),
    Dense(usize),
    Route(usize),
    Land(usize),
    Head,
}

pub fn stages(cfg: &Ernie55FlashConfig) -> Vec<Stage> {
    let mut out = Vec::new();
    for layer in 0..cfg.layers {
        out.push(Stage::Attention(layer));
        if layer < cfg.first_dense {
            out.push(Stage::Dense(layer));
        } else {
            out.extend([Stage::Route(layer), Stage::Land(layer)]);
        }
    }
    out.push(Stage::Head);
    out
}

/// The actual routed-layer placement supplies its existing shared-engine
/// route classification. Dense layers never require an expert ticket.
/// This is the route inventory for `PrefillHooks::route`, not a private
/// prefill scheduler or a decision about where experts should live.
pub fn prefill_routes(
    cfg: &Ernie55FlashConfig,
    routed: &[FfnRoute],
) -> Result<Vec<FfnRoute>> {
    ensure!(
        routed.len() == cfg.layers - cfg.first_dense,
        "ERNIE prefill route inventory"
    );
    Ok(std::iter::repeat_n(FfnRoute::Local, cfg.first_dense)
        .chain(routed.iter().copied())
        .collect())
}

/// One lane on one stream. All workspaces are stable for its lifetime, and
/// the cache registers this stream as a reader before allocating live state.
/// Each admitted ordinary slot holds one unit in flight: everything a unit
/// keeps across hooks lives in its slot, and the section scratch is hook-local.
/// The caller may retain the cache Rc for the shared exact prefix owner.
pub struct RankExecutor<'w, 'a> {
    forward: Forward<'w, 'a>,
    cache: Rc<CacheRank<'a>>,
    phases: TargetPhases<'a>,
    section: AttentionUnit<'a>,
    ordinary: Vec<OrdinaryUnit<'a>>,
    scratch: Option<ProjectionScratch<'a>>,
    head: DeviceOwner<'a, TargetHead<'a>>,
    head_unit: OrdinaryUnit<'a>,
    cfg: &'w Ernie55FlashConfig,
    rank: usize,
    ranks: usize,
    rows: usize,
    head_rows: usize,
    stream: Rc<Stream<'a>>,
    graphs: super::graphs::TargetGraphs<'a>,
    stages: Vec<Stage>,
    draft: Option<dspark::DraftLane<'a>>,
    deferred: Option<std::cell::RefCell<super::deferred::DeferredHca<'a>>>,
}

impl<'w, 'a> RankExecutor<'w, 'a> {
    /// Bind a ContextSplit rank's BMS launches over its own and `peer`'s parity banks
    /// (`CacheRank::bind_bms`); nothing without BMS pages.
    pub(super) fn bind_split_bms(&self, programs: &Programs<'a>, peer: &Self) -> Result<()> {
        ensure!(self.cache.context_rank().is_some() && peer.rank == 1 - self.rank, "ERNIE BMS split binding ranks");
        let rows = self.section.bms().then(|| self.section.buffer("bms_latent")).transpose()?;
        self.cache.bind_bms(programs, &self.stream, rows, Some(&peer.cache))
    }

    /// This rank's BMS page seal (`None` without BMS pages).
    pub(super) fn sealer(&self) -> Option<&crate::shared::bms_kernels::ProgramSealer<'a>> { self.cache.bms_sealer() }

    pub fn new(
        weights: &'w RankWeights<'a>,
        programs: &Programs<'a>,
        cfg: &'w Ernie55FlashConfig,
        geometry: TargetCacheGeometry,
        head_rows: usize,
        admitted: WorkspaceAdmission,
        diagnostics: &super::attribution::StartupAttribution,
    ) -> Result<Self> {
        let RankWeights {
            projections,
            native,
            device,
            rank,
            ranks,
            rows,
        } = weights;
        let (device, rank, ranks, rows) = (*device, *rank, *ranks, *rows);
        let context_mla = geometry.kv.context_rank.map(|_| geometry.kv.formats.mla);
        let required = weights.workspace_requirements(cfg, head_rows, admitted.ordinary_slots, geometry.slots, context_mla,
            geometry.kv.formats.mla.is_bms())?;
        ensure!(
            admitted == required,
            "ERNIE local workspace admission differs from native geometry: admitted {admitted:?}, required {required:?}"
        );
        ensure!(
            geometry.kv
                == cuteafd_loader_ernie55_flash::families::ernie55_flash::KvAdmission::for_rank(
                    cfg,
                    rank,
                    ranks,
                    geometry.kv.dspark_stages > 0,
                    geometry.kv.formats,
                    context_mla.is_some(),
                ),
            "ERNIE rank cache ownership"
        );
        let forward = Forward::new(
            projections,
            native,
            device,
            rank,
            ranks,
            rows,
            head_rows,
            programs,
            cfg,
            geometry.kv.formats.mla,
            context_mla.is_some(),
        )?;
        let stream = Rc::new(Stream::new(device)?);
        let ordinary_layout = execution::ordinary_unit_layout(rows, ranks)?;
        let head_layout = execution::target_head_layout(head_rows, rank, ranks)?;
        let mut ordinary = Vec::with_capacity(admitted.ordinary_slots);
        for _ in 0..admitted.ordinary_slots {
            let unit = OrdinaryUnit::allocate(device, ordinary_layout.clone(), admitted.ordinary,
                "ernie55_flash/ordinary-unit")?;
            device.run(|| unsafe {
                // SAFETY: this slot retains its own token staging on the rank stream.
                device.library.reserve_h2d_ordered(unit.buffer("tokens")?, stream.raw)
            })?;
            ordinary.push(unit);
        }
        let head_unit = OrdinaryUnit::allocate(
            device,
            head_layout,
            admitted.head,
            "ernie55_flash/head-unit",
        )?;
        let scratch = projections.scratch()?;
        let section = AttentionUnit::new(
            stream.clone(),
            forward.mla_native(),
            ranks,
            admitted.attention,
            geometry.slots,
            head_rows,
        )?;
        let phases = TargetPhases::new(device, native, forward.mla_native(), &stream)?;
        let head = device.own(|| TargetHead::new(device, ranks, head_rows, diagnostics))?;
        let cache = Rc::new(CacheRank::new(vec![stream.clone()], geometry, rows)?);
        // A ContextSplit rank binds its BMS launches with its peer's banks (`bind_split_bms`).
        if geometry.kv.context_rank.is_none() {
            cache.bind_bms(programs, &stream, section.bms().then(|| section.buffer("bms_latent")).transpose()?, None)?;
        }
        let linear_thresholds = projections.decode_route_thresholds(head_rows)?;
        let buckets = super::graphs::validate_target_buckets(
            head_rows,
            &linear_thresholds,
            cfg.layers > cfg.first_dense,
        )?;
        let graphs = super::graphs::TargetGraphs::new(
            stream.clone(),
            rank,
            cfg.layers,
            head_rows,
            admitted.ordinary_slots,
            buckets,
        )?;
        Ok(Self {
            forward,
            cache,
            phases,
            section,
            ordinary,
            scratch,
            head,
            head_unit,
            cfg,
            rank,
            ranks,
            rows,
            head_rows,
            graphs,
            stream,
            stages: stages(cfg), draft: None, deferred: None,
        })
    }

    /// Resolve and apply this rank's bucket mode ([`Self::resolve_decode_buckets`]).
    fn configure_decode_buckets(&self, programs: &Programs<'a>,
        mode: crate::shared::decode_graph::DecodeGraphBuckets,
        graphs: crate::shared::decode_graph::DecodeGraphState, context_split: bool,
    ) -> Result<()> {
        let (live, decision) = self.resolve_decode_buckets(programs, mode, graphs, context_split)?;
        self.apply_decode_buckets(programs, live)?;
        crate::shared::decode_graph::publish_bucket_resolution(decision);
        Ok(())
    }

    /// The live ladder this rank resolves, or `None` for the padded family ladder
    /// (`validate_target_buckets`). Qualified `auto` goes live when every live twin,
    /// ABI symbol and route threshold is present and keeps the padded ladder
    /// otherwise; the shared resolver fails `on` closed on unsupported topology,
    /// ABI or reserve; `off` never probes.
    fn resolve_decode_buckets(&self, programs: &Programs<'a>,
        mode: crate::shared::decode_graph::DecodeGraphBuckets,
        graphs: crate::shared::decode_graph::DecodeGraphState, context_split: bool,
    ) -> Result<(Option<Vec<usize>>, crate::shared::decode_graph::BucketResolution)> {
        let thresholds = self.forward.weights.decode_route_thresholds(self.head_rows)?;
        super::graphs::resolve_live_bucket_decision(mode, graphs, context_split, self.head_rows, &thresholds,
            self.cfg.layers > self.cfg.first_dense,
            |buckets| {
                let mut missing = self.forward.weights.missing_live_projections(buckets);
                missing.extend(self.forward.missing_native_live(programs));
                let native = self.stream.device.library;
                missing.extend(native.missing_live_decode_abi(cuteafd_ffi::LiveDecodeAbiRequirements {
                    load_narrow_f32_bf16: true, ..Default::default()
                }.symbols()).into_iter().map(str::to_owned));
                missing
            })
    }

    fn apply_decode_buckets(&self, programs: &Programs<'a>, live: Option<Vec<usize>>) -> Result<()> {
        if let Some(buckets) = live {
            // Selected live twins were included in the preweight inventory.
            self.forward.bind_native_live(programs)?;
            self.graphs.configure_live_buckets(buckets)?;
        }
        Ok(())
    }

    pub(super) fn configure_draft_graphs(&self) -> Result<()> {
        let Some(lane) = &self.draft else { return Ok(()); };
        let thresholds = lane
            .weights
            .projections
            .decode_route_thresholds(cuteafd_loader_ernie55_flash::families::ernie55_flash::fit::DRAFT_EXPERT_ROWS)?;
        let buckets = super::graphs::dspark_row_buckets(&thresholds)?;
        self.graphs.set_draft_buckets(buckets)
    }

    /// Header for the pending fully admitted live-capture path. Legacy graphs
    /// do not upload an unused header or claim zero-waste.
    fn upload_live_step_header(&self, step: &PreparedStep) -> Result<Buffer> {
        self.section.upload_decode_step(cuteafd_ffi::DecodeStepHeader::new(
            step.actual_rows, step.bucket_rows, step.spec)?)
    }

    /// SAFETY: caller has admitted every captured consumer (including shared
    /// projections) and the header remains owned until graph retirement.
    unsafe fn with_native_live_step<T>(&self, header: Buffer,
        work: impl FnOnce() -> Result<T>) -> Result<T> {
        unsafe { self.forward.with_native_live(header, work) }
    }

    /// Every target section is a bucket graph. Live buckets bind the
    /// persistent step header only for [`Section::live`] sections, whose
    /// operations all have `*_live` twins. The rest (HCA's exact RNE query
    /// norm and strided group copies, the tail's DMA, rank egress) capture
    /// their exact programs at bucket rows, exactly like the padded ladder,
    /// until their shared live counterparts qualify. Eager work between
    /// sections covers the bucket rows in every mode, so padded rows read
    /// by those exact programs carry the same finite operands as off.
    ///
    /// [`Section::live`]: super::graphs::Section::live
    unsafe fn run_target_section(
        &self, key: super::graphs::Key, actual_rows: usize,
        mut work: impl FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        if !self.graphs.live_active() || !key.section.live() {
            return unsafe { self.graphs.run(key, || work(key.rows)) };
        }
        ensure!((1..=key.rows).contains(&actual_rows), "ERNIE live section rows");
        let header = self.section.buffer("decode_step_header")?;
        unsafe { self.graphs.run(key, || self.with_native_live_step(header, || work(key.rows))) }
    }

    fn upload_step_metadata(&self, step: &PreparedStep) -> Result<()> {
        if self.graphs.live_active() {
            self.upload_live_step_header(step)?;
        }
        self.section.upload_hca(&step.batch)?;
        self.section.upload_planes(&step.slot_planes(self.section.bms(), self.section.split())?)
    }

    /// A section ended by the work dev captures with it (resident expert
    /// dispatch and local landing, or the TP1 head): one bucket graph, except
    /// a live section under live buckets: its live frontend, then `tail`
    /// eagerly at actual rows.
    unsafe fn run_section_then(
        &self, key: super::graphs::Key, actual_rows: usize,
        section: impl FnMut(usize) -> Result<()>, tail: impl FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        unsafe {
            self.graphs.run_then(key, actual_rows,
                |section| self.run_target_section(key, actual_rows, section), section, tail)
        }
    }

    unsafe fn finish_tail_tp1(
        &self,
        prev_ffn: Option<(usize, bool)>,
        residual: Buffer,
        bucket_rows: usize,
        actual_rows: usize,
    ) -> Result<()> {
        let key = super::graphs::Key::new(0, bucket_rows, super::graphs::Section::Tail, prev_ffn.is_some());
        let ffn = self.rank_view(0, true, StepPhase::Decode)?;
        let b = |name| self.head_unit.buffer(name);
        let stream = &self.stream;
        unsafe {
            self.run_section_then(key, actual_rows, |rows| {
                if let Some((prev, dense)) = prev_ffn {
                    ffn.finish_deferred_ffn(prev, dense, rows)?;
                }
                self.prepare_head_rows(residual, rows)
            }, |rows| {
                // `Section::Tail` has no live twin: in every bucket mode the
                // head is captured with the rest of the Tail graph at bucket
                // rows, exactly as off (`run_then`'s exact branch).
                self.forward.head_project(&self.head, rows, b("features")?, b("logits")?, stream)?;
                self.forward.head_finish(rows, b("logits")?, b("transformed")?, stream)
            })
        }
    }

    pub fn cache(&self) -> Rc<CacheRank<'a>> {
        self.cache.clone()
    }

    pub fn stream(&self) -> &Stream<'a> {
        &self.stream
    }

    /// Rank-local retained operands for the already implemented ordinary
    /// attention and dense-FFN adapters. A multi-rank owner must finish the
    /// existing shared section before alternating residual views. This
    /// exposes local ownership only, not a peer or expert execution path.
    fn rank_view(&self, slot: usize, flipped: bool, phase: StepPhase) -> Result<OrdinaryRank<'_, 'w, 'a>> {
        let ordinary = self.slot(slot)?;
        let current = if flipped { "residual_next" } else { "residual" };
        let next = if flipped { "residual" } else { "residual_next" };
        Ok(OrdinaryRank {
            forward: &self.forward,
            cache: &self.cache,
            phases: &self.phases,
            section: &self.section,
            ordinary,
            scratch: self.scratch.as_ref(),
            residual: ordinary.buffer(current)?,
            output: ordinary.buffer(next)?,
            graphs: &self.graphs, slot, flipped, phase,
        })
    }

    fn check_unit_input(&self, input: &UnitInput) -> Result<()> {
        let UnitInput {
            tokens,
            batch,
            heads,
            ..
        } = input;
        ensure!(
            self.rank == 0
                && !tokens.is_empty()
                && tokens.len() <= self.rows
                && tokens.len() == batch.positions.len()
                && tokens.iter().all(|&t| (t as usize) < self.cfg.vocab)
                && heads.iter().map(|h| h.rows.len()).sum::<usize>() <= self.head_rows
                && heads
                    .iter()
                    .all(|h| !h.rows.is_empty() && h.rows.end <= tokens.len()),
            "ERNIE local ordinary unit geometry"
        );
        Ok(())
    }

    fn check_input(&self, input: &UnitInput) -> Result<()> {
        ensure!(self.ranks == 1, "ERNIE local unit is TP1 only");
        self.check_unit_input(input)
    }

    fn slot(&self, index: usize) -> Result<&OrdinaryUnit<'a>> {
        self.ordinary.get(index).context("ERNIE ordinary slot exceeds admitted inventory")
    }

    /// Gather local native columns into the selected ordinary residual bank.
    fn embed_tokens(&self, slot: usize, tokens: &[u32], destination: Buffer) -> Result<()> {
        let b = self.slot(slot)?.buffer("tokens")?;
        let stream = &self.stream;
        stream.device.run(|| unsafe {
            // SAFETY: retained staging, valid ids and same lane stream.
            stream
                .device
                .library
                .copy_h2d_reserved(b, super::mla::word_bytes(tokens), stream.raw)?;
            self.forward
                .embed(b, destination, tokens.len(), stream)
        })
    }

    /// Rank-zero head features, copying contiguous `0..rows` in one DMA when
    /// possible or compacting sparse row selections.
    fn prepare_head_rows(&self, residual: Buffer, rows: usize) -> Result<()> {
        ensure!(
            self.rank == 0 && rows > 0 && rows <= self.head_rows,
            "ERNIE ordinary head selection capacity"
        );
        let b = |name| self.head_unit.buffer(name);
        let bytes = rows * 4 * 4096 * 2;
        let compact = b("residual")?;
        let stream = &self.stream;
        stream.device.run(|| unsafe {
            // SAFETY: rows 0..rows belong to this unit's residual on the exclusive stream.
            stream.device.library.copy_d2d_async(
                view(compact, 0, bytes)?,
                view(residual, 0, bytes)?,
                bytes,
                stream.raw,
            )?;
            self.forward.head_features(rows, compact, b("collapsed")?, b("features")?, stream)
        })
    }

    /// Rank-zero head features, compacting only genuinely selected rows.
    fn prepare_head(&self, residual: Buffer, selected: &[usize]) -> Result<()> {
        if !selected.is_empty() && selected.iter().enumerate().all(|(i, &src)| src == i) {
            return self.prepare_head_rows(residual, selected.len());
        }
        ensure!(
            self.rank == 0 && !selected.is_empty() && selected.len() <= self.head_rows,
            "ERNIE ordinary head selection capacity"
        );
        let b = |name| self.head_unit.buffer(name);
        let stride = 4 * 4096 * 2;
        let compact = b("residual")?;
        let stream = &self.stream;
        stream.device.run(|| unsafe {
            // SAFETY: selected rows have passed ordinary input validation;
            // both sources and destination survive the head on this stream.
            for (dst, &src) in selected.iter().enumerate() {
                stream.device.library.copy_d2d_async(
                    view(compact, dst * stride, stride)?,
                    view(residual, src * stride, stride)?,
                    stride,
                    stream.raw,
                )?;
            }
            self.forward.head_features(
                selected.len(),
                compact,
                b("collapsed")?,
                b("features")?,
                stream,
            )
        })
    }

    /// The one serialized unit of a decode, verify or score pass, on slot 0.
    pub fn begin<'r, 'i>(&'r mut self, input: &'i UnitInput) -> Result<ActiveUnit<'r, 'w, 'a, 'i>> {
        self.begin_input(0, UnitData::Borrowed(input))
    }

    /// The serialized single unit: nothing else is in flight on the lane, so
    /// a failed embed may drain it from this temporary owner.
    fn begin_input<'r, 'i>(
        &'r self,
        slot: usize,
        input: UnitData<'i>,
    ) -> Result<ActiveUnit<'r, 'w, 'a, 'i>> {
        let unit = self.claim(slot, input)?;
        unit.embed()?;
        Ok(unit)
    }

    /// A unit on its own ordinary slot, with no device work queued yet. The
    /// submission owner holds the lane exclusively, never claims a slot that
    /// is still in flight, and installs the unit in its slot table before
    /// `embed` (`install_then`): a unit's Drop drains the lane, which must
    /// follow the submission's terminal guard whenever waves are outstanding.
    fn claim<'r, 'i>(
        &'r self,
        slot: usize,
        input: UnitData<'i>,
    ) -> Result<ActiveUnit<'r, 'w, 'a, 'i>> {
        self.check_input(input.get())?;
        self.slot(slot)?;
        Ok(ActiveUnit {
            owner: self,
            slot,
            input,
            at: 0,
            flipped: false,
            head_count: 0, head_first: 0, drain_on_drop: true,
        })
    }

    /// Drain the lane once. The draft context commits on this same stream, so
    /// the one observed completion also settles its ordered commits.
    fn drain_settled(&self) -> Result<()> {
        let drained = self.stream.drain();
        match &self.draft {
            Some(lane) => lane.context.try_borrow_mut()?.settled(drained),
            None => drained,
        }
    }

    fn check_local_experts(
        &self,
        experts: &crate::shared::experts::rtx::exl3::Exl3Tp2<'_>,
    ) -> Result<()> {
        use crate::shared::experts::rtx::{PartialDtype, RtxExpertLayer, RtxShard};
        ensure!(
            self.ranks == 1
                && self.rank == 0
                && experts.device() == self.stream.device.id
                && experts.shard() == RtxShard::Whole
                && !experts.uses_fp8_input()
                && experts.partial() == PartialDtype::F32
                && experts
                    .layers()
                    .iter()
                    .copied()
                    .eq(self.cfg.first_dense..self.cfg.layers),
            "ERNIE ordinary local unit requires every complete native routed layer"
        );
        Ok(())
    }

    fn batch_limits(&self) -> BatchLimits {
        BatchLimits {
            rows: self.rows,
            head_rows: self.head_rows,
            pages: self.cache.page_count(),
            parity: self.cache.context_rank().is_some(),
            context: self.section.context(),
            slots: self.cache.state_slots(),
            vocab: self.cfg.vocab,
            layers: self.cfg.layers,
        }
    }

    /// Execute the ordinary verify append and retain its single-use receipt
    /// for the scheduler's subsequent `accept`. No speculative proposal or
    /// rejected-row cache mutation is permitted by `DecodeAppend`.
    ///
    /// # Safety
    /// The submitted pages and live state are initialized/admitted and COWed;
    /// logits consumers obey `execute_local_unit`. On failure retire the
    /// corresponding placements. The caller retains the returned receipt
    /// until the scheduler accepts or retires the requests.
    pub unsafe fn verify_local(
        &mut self,
        experts: &mut crate::shared::experts::rtx::exl3::Exl3Tp2<'_>,
        sequences: &mut [(&mut super::cache::Placement, &[u32])],
        pool: &RefPagePool,
        consume: impl FnOnce(&[(usize, DeviceLogits)]) -> Result<()>,
    ) -> Result<PendingOrdinaryDecode> {
        self.check_local_experts(experts)?;
        let append = DecodeAppend::new_verify(sequences, self.batch_limits(), pool)?;
        unsafe {
            self.execute_local_unit(&append.input, experts, consume)?;
        }
        append.finish_verify(|| self.stream.drain())
    }

    /// Execute and commit the complete ordinary teacher-forced span.
    ///
    /// # Safety
    /// Same admitted/COW and initialized-state requirements as ordinary
    /// verify; errors retire the submission without publishing a frontier.
    pub unsafe fn score_local(
        &mut self,
        experts: &mut crate::shared::experts::rtx::exl3::Exl3Tp2<'_>,
        sequences: &mut [(&mut super::cache::Placement, &[u32])],
        pool: &RefPagePool,
        consume: impl FnOnce(&[(usize, DeviceLogits)]) -> Result<()>,
    ) -> Result<()> {
        self.check_local_experts(experts)?;
        let append = DecodeAppend::new_score(sequences, self.batch_limits(), pool)?;
        unsafe {
            self.execute_local_unit(&append.input, experts, consume)?;
        }
        append.publish_score(sequences, || self.stream.drain())
    }

    /// Resident TP1 prefill uses the shared scheduler with the one slot that
    /// this executor actually owns. There is no spinning wait or alternate
    /// layer path. The caller retains admitted COW pages and consumes each
    /// member's logits before the next scheduled unit reuses its storage.
    ///
    /// # Safety
    /// Previously visible cache and pending/ring state are initialized. On
    /// any error, retire all submitted placements without capturing a prefix.
    /// The callback completes every use of its borrowed logits before return.
    pub unsafe fn prefill_local(
        &mut self,
        experts: &mut crate::shared::experts::rtx::exl3::Exl3Tp2<'_>,
        placements: &mut [&mut super::cache::Placement],
        sources: &[&[u32]],
        logit_rows: &[usize],
        units: &[Unit],
        pool: &RefPagePool,
        consume: &mut dyn FnMut(&[(usize, DeviceLogits)]) -> Result<()>,
    ) -> Result<()> {
        self.check_local_experts(experts)?;
        let limits = self.batch_limits();
        let waves = self.ordinary.len();
        let mut submission =
            PrefillSubmission::new(placements, sources, logit_rows, units, waves, limits, pool)?;
        {
            let first_dense = self.cfg.first_dense;
            let mut hooks = LocalPrefill {
                executor: &*self,
                slots: (0..waves).map(|_| None).collect(),
                experts,
                submission: &mut submission,
                consume,
                first_dense,
            };
            run_prefill_units(&mut hooks, units, waves)?;
        }
        submission.publish(placements, || self.stream.drain())
    }

    /// Execute one admitted ordinary shared-scheduler unit with all routed
    /// layers resident on this rank. The callback consumes its selected rows
    /// before the lane's next unit can reuse the head workspace.
    ///
    /// # Safety
    /// The caller has admitted and COWed the batch; preceding visible cache,
    /// pending compressor and ring records are initialized. The callback
    /// finishes all consumers of logits before returning and retains no
    /// device views across another unit. An error never publishes a frontier.
    pub unsafe fn execute_local_unit(
        &mut self,
        input: &UnitInput,
        experts: &mut crate::shared::experts::rtx::exl3::Exl3Tp2<'_>,
        consume: impl FnOnce(&[(usize, DeviceLogits)]) -> Result<()>,
    ) -> Result<()> {
        // Refuse missing layer owners before publishing any work.
        self.check_local_experts(experts)?;
        if !input.batch.prefill && self.graphs.active() && contiguous_head_rows(&input.heads, input.tokens.len())
            && !(self.cache.mla_format().is_bms() && input.batch.seals_pages()) {
            return unsafe { self.execute_local_unit_graphed(input, experts, consume) };
        }
        let mut active = self.begin(input)?;
        while let Some(stage) = active.next() {
            match stage {
                // SAFETY: caller initialized every previous visible record,
                // and this unit keeps each layer ordered on its retained stream.
                Stage::Attention(layer) => unsafe { active.attention(layer)? },
                Stage::Dense(layer) => active.dense(layer)?,
                Stage::Route(layer) => active.local_routed(layer, experts)?,
                Stage::Land(layer) => {
                    anyhow::bail!("ERNIE routed layer {layer} has no completed producer")
                }
                Stage::Head => active.head()?,
            }
        }
        let members = active.complete_members()?;
        consume(&members)
    }

    unsafe fn execute_local_unit_graphed(
        &mut self,
        input: &UnitInput,
        experts: &mut crate::shared::experts::rtx::exl3::Exl3Tp2<'_>,
        consume: impl FnOnce(&[(usize, DeviceLogits)]) -> Result<()>,
    ) -> Result<()> {
        use super::graphs::{Key, Section};
        struct GraphedUnitGuard<'a> {
            stream: Rc<Stream<'a>>,
            armed: bool,
        }
        impl Drop for GraphedUnitGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    self.stream
                        .drain_or_abort("ERNIE ordinary graphed unit teardown");
                }
            }
        }
        self.check_input(input)?;
        let mut guard = GraphedUnitGuard {
            stream: Rc::clone(&self.stream),
            armed: true,
        };
        let actual_rows = input.tokens.len();
        let bucket_rows = self.graphs.bucket_rows(actual_rows);
        let step = PreparedStep::new(input, bucket_rows, &self.cache, self.section.context())?;
        self.upload_step_metadata(&step)?;
        self.embed_tokens(0, &step.tokens, self.slot(0)?.buffer("residual")?)?;
        let mut prev_ffn: Option<(usize, bool)> = None;
        let mut hca_ordinal = 0usize;
        let mut mla_ordinal = 0usize;
        for layer in 0..self.cfg.layers {
            let dense = layer < self.cfg.first_dense;
            let attn = self.rank_view(0, false, StepPhase::Decode)?;
            let ffn = self.rank_view(0, true, StepPhase::Decode)?;
            let prev = prev_ffn.take();
            if self.cfg.mla_owner(layer, 1).is_some() {
                let owned_layer = mla_ordinal;
                mla_ordinal += 1;
                unsafe {
                    self.run_target_section(Key::new(layer, bucket_rows, Section::MlaPre, prev.is_some()), actual_rows, |section_rows| {
                        ffn.finish_deferred_ffn_before_attn(prev, layer, section_rows, &attn)?;
                        attn.mla_pre(layer, owned_layer, section_rows)
                    })?;
                    attn.mla_select(owned_layer, bucket_rows, step.mla_width, step.table_stride)?;
                    self.run_section_then(Key::new(layer, bucket_rows, Section::MlaPostLocal, false), actual_rows, |rows| {
                        attn.mla_post(layer, owned_layer, rows, attn.b("delta")?)?;
                        attn.post_pre(layer, true, rows, attn.b("delta")?)?;
                        if dense {
                            ffn.dense_ffn_after_pre(layer, rows)
                        } else {
                            ffn.route_after_pre(layer, rows).map(|_| ())
                        }
                    }, |rows| {
                        if dense { return Ok(()); }
                        super::experts::enqueue_resident(experts, layer, rows, ffn.route_views()?, &self.stream)?;
                        ffn.land_local(layer, rows)
                    })?;
                }
            } else {
                let hca_index = hca_ordinal;
                hca_ordinal += 1;
                let compress = [attn.b("compress_kv")?, attn.b("compress_gate")?];
                unsafe {
                    self.run_target_section(Key::new(layer, bucket_rows, Section::HcaPre, prev.is_some()), actual_rows, |section_rows| {
                        ffn.finish_deferred_ffn_before_attn(prev, layer, section_rows, &attn)?;
                        attn.hca_pre_commit(layer, hca_index, compress, section_rows, step.table_stride)
                    })?;
                    attn.hca_commit(layer, hca_index, compress, step.actual_rows, &input.batch.swa_commit)?;
                    self.run_section_then(Key::new(layer, bucket_rows, Section::HcaPostLocal, false), actual_rows, |rows| {
                        attn.hca_vha_partial_local(layer, rows)?;
                        attn.hca_finish_local(layer, rows, attn.b("vha_partial")?, attn.b("delta")?)?;
                        attn.post_pre(layer, true, rows, attn.b("delta")?)?;
                        if dense {
                            ffn.dense_ffn_after_pre(layer, rows)
                        } else {
                            ffn.route_after_pre(layer, rows).map(|_| ())
                        }
                    }, |rows| {
                        if dense { return Ok(()); }
                        super::experts::enqueue_resident(experts, layer, rows, ffn.route_views()?, &self.stream)?;
                        ffn.land_local(layer, rows)
                    })?;
                }
            }
            if dense {
                prev_ffn = Some((layer, true));
            }
        }
        let final_residual = self.rank_view(0, false, StepPhase::Decode)?.residual;
        unsafe { self.finish_tail_tp1(prev_ffn.take(), final_residual, bucket_rows, actual_rows)?; }
        self.stream.drain()?;
        let logits = transformed_view(
            view(self.head_unit.buffer("transformed")?, 0, actual_rows * self.cfg.vocab * 4)?,
            actual_rows,
            self.cfg.vocab,
            &self.stream,
        )?;
        let members = member_logits(&input.heads, Some(logits));
        consume(&members)?;
        guard.armed = false;
        Ok(())
    }
}

impl Drop for RankExecutor<'_, '_> {
    fn drop(&mut self) {
        crate::shared::decode_graph::fatal_drain(self.graphs.drain(), "ERNIE rank graph teardown before owners");
    }
}

/// Live unit owns one ordinary slot of the lane. A dropped or failed unit
/// drains queued local work before releasing its slot; dropping is not a
/// commit of prefix state. The caller must discard/restore an incomplete
/// request. Any separate expert owner must finish its uses before this unit
/// is dropped; the local stream drain does not complete work submitted by
/// that owner (a Spark submission quiesces its exchange first).
pub struct ActiveUnit<'r, 'w, 'a, 'i> {
    owner: &'r RankExecutor<'w, 'a>,
    slot: usize,
    input: UnitData<'i>,
    at: usize,
    flipped: bool,
    head_count: usize,
    head_first: usize,
    drain_on_drop: bool,
}

/// Decode borrows the append metadata while retaining its independent
/// publication receipt. Prefill owns only the currently scheduled metadata;
/// no self-referential borrow or full-submission device metadata staging.
enum UnitData<'i> {
    Borrowed(&'i UnitInput),
    Owned(UnitInput),
}

impl UnitData<'_> {
    fn get(&self) -> &UnitInput {
        match self {
            Self::Borrowed(input) => input,
            Self::Owned(input) => input,
        }
    }
}

impl<'r, 'w, 'a, 'i> ActiveUnit<'r, 'w, 'a, 'i> {
    fn embed(&self) -> Result<()> {
        self.owner.embed_tokens(self.slot, &self.input.get().tokens, self.owner.slot(self.slot)?.buffer("residual")?)
    }

    fn input(&self) -> &UnitInput {
        self.input.get()
    }

    /// Hook-local F32 scratch of the Spark rank-plane sum.
    fn sum_scratch(&self) -> Result<Buffer> {
        self.owner.section.ordinary_compute("latent_partial").unwrap_or_else(|| self.b("latent_partial"))
    }

    pub fn next(&self) -> Option<Stage> {
        self.owner.stages.get(self.at).copied()
    }
    fn expect(&self, stage: Stage) -> Result<()> {
        ensure!(
            self.next() == Some(stage),
            "ERNIE forward stage order: expected {:?}, got {stage:?}",
            self.next()
        );
        Ok(())
    }
    fn b(&self, name: &str) -> Result<Buffer> {
        self.owner.slot(self.slot)?.buffer(name)
    }
    fn residual(&self) -> Result<Buffer> {
        self.b(if self.flipped {
            "residual_next"
        } else {
            "residual"
        })
    }
    fn output(&self) -> Result<Buffer> {
        self.b(if self.flipped {
            "residual"
        } else {
            "residual_next"
        })
    }
    fn phase(&self) -> StepPhase {
        StepPhase::from_prefill(self.input.get().batch.prefill)
    }
    fn rank(&self) -> Result<OrdinaryRank<'_, 'w, 'a>> {
        self.owner.rank_view(self.slot, self.flipped, self.phase())
    }
    pub fn stream(&self) -> &Stream<'_> {
        &self.owner.stream
    }
    pub fn rows(&self) -> usize {
        self.input.get().batch.positions.len()
    }
    fn advance_residual(&mut self) {
        self.at += 1;
        self.flipped = !self.flipped;
    }

    /// # Safety
    /// The batch was admitted/COWed and every earlier visible layer record
    /// is initialized (including the live pending and SWA state).
    pub unsafe fn attention(&mut self, layer: usize) -> Result<()> {
        unsafe { self.attention_mode(layer, false) }
    }

    unsafe fn attention_mode(&mut self, layer: usize, deferred: bool) -> Result<()> {
        self.expect(Stage::Attention(layer))?;
        let rank = self.rank()?;
        if deferred {
            let mut buffer = self.owner.deferred.as_ref().context("ERNIE missing target deferred owner")?.try_borrow_mut()?;
            unsafe { forward::attention_with_commits(self.owner.cfg, layer, &self.input.get().batch, &[rank], None, Some(&mut [&mut buffer]), None)?; }
        } else {
            unsafe { forward::ordinary_attention(self.owner.cfg, layer, &self.input.get().batch, &[rank], None)?; }
        }
        self.at += 1;
        self.flipped = false;
        Ok(())
    }

    pub fn dense(&mut self, layer: usize) -> Result<()> {
        self.expect(Stage::Dense(layer))?;
        ensure!(!self.flipped, "ERNIE dense expects unflipped view after attention");
        // SAFETY: the stage cursor orders attention before dense; all views
        // belong to the exclusive lane and remain live until its drain.
        unsafe {
            forward::ordinary_local_ffn(self.owner.cfg, layer, self.rows(),
                &[self.owner.rank_view(self.slot, true, self.phase())?], None)?;
        }
        self.advance_residual();
        Ok(())
    }

    pub fn route(&mut self, layer: usize) -> Result<RouteViews> {
        self.expect(Stage::Route(layer))?;
        ensure!(!self.flipped, "ERNIE route expects unflipped view after attention");
        // SAFETY: this rank retains the routed operands until its land stage.
        let views = unsafe { self.owner.rank_view(self.slot, true, self.phase())?.route(layer, self.rows())? };
        self.advance_residual();
        Ok(views)
    }

    /// Execute a full resident layer natively on the same exclusive stream.
    /// No shared-expert contribution enters the routed latent sum.
    pub fn local_routed(
        &mut self,
        layer: usize,
        experts: &mut crate::shared::experts::rtx::exl3::Exl3Tp2<'_>,
    ) -> Result<()> {
        let route = self.route(layer)?;
        // SAFETY: this lane owns the route views until landing and serializes
        // the same-device expert producer with the target consumer.
        unsafe {
            super::experts::enqueue_resident(experts, layer, self.rows(), route, self.stream())?;
            self.land(layer)
        }
    }

    /// # Safety
    /// The real expert owner completed `RouteViews::sum` for this exact
    /// layer and batch, ordered before this lane consumes it. All route
    /// consumers are finished before their views are reused.
    pub unsafe fn land(&mut self, layer: usize) -> Result<()> {
        self.expect(Stage::Land(layer))?;
        // SAFETY: this is a complete sum and the same retained rank view.
        unsafe {
            self.rank()?.land(layer, self.rows())?;
        }
        self.advance_residual();
        Ok(())
    }

    /// Project only the requested final rows, in scheduler order. An empty
    /// selection is an ordinary nonterminal prefill unit, not a fake head.
    pub fn head(&mut self) -> Result<()> { self.head_at(0) }
    fn head_at(&mut self, first: usize) -> Result<()> {
        self.expect(Stage::Head)?;
        if self.flipped {
            // Only reached when the final model layer itself is dense.
            unsafe { self.rank()?.post(self.rows(), self.b("delta")?)?; }
            self.flipped = false;
        }
        let selected: Vec<_> = self
            .input
            .get()
            .heads
            .iter()
            .flat_map(|h| h.rows.clone())
            .collect();
        ensure!(
            first.checked_add(selected.len()).is_some_and(|end| end <= self.owner.head_rows) && selected.iter().all(|&r| r < self.rows()),
            "ERNIE head selection"
        );
        let o = self.owner;
        if !selected.is_empty() {
            let b = |name| o.head_unit.buffer(name);
            o.prepare_head(self.residual()?, &selected)?;
            let stream = &o.stream;
            stream.device.run(|| unsafe {
                o.forward.head_project(
                    &o.head,
                    selected.len(),
                    b("features")?,
                    b("logits")?,
                    stream,
                )?;
                o.forward
                    .head_finish(selected.len(), b("logits")?, view(b("transformed")?, first * o.cfg.vocab * 4, selected.len() * o.cfg.vocab * 4)?, stream)
            })?;
        }
        self.head_count = selected.len();
        self.head_first = first;
        self.at += 1;
        Ok(())
    }

    /// Completion boundary for the scheduler; no frontier is advanced here.
    /// Read logits only after the same stream has completed.
    pub fn complete(&self) -> Result<Option<DeviceLogits>> {
        ensure!(self.next().is_none(), "ERNIE unit has incomplete stages");
        self.owner.stream.drain()?;
        self.completed()
    }

    /// The head view after the caller observed this lane's drain.
    fn completed(&self) -> Result<Option<DeviceLogits>> {
        ensure!(self.next().is_none(), "ERNIE unit has incomplete stages");
        if self.head_count == 0 {
            return Ok(None);
        }
        let logits = self.owner.head_unit.buffer("transformed")?;
        let vocab = self.owner.cfg.vocab;
        transformed_view(view(logits, self.head_first * vocab * 4, self.head_count * vocab * 4)?, self.head_count, vocab, &self.owner.stream).map(Some)
    }

    /// Release a committed prefill unit's slot without a host drain. Its
    /// successor in the slot and the submission's final drain are ordered
    /// behind its queued work on the same stream; a failed submission still
    /// drains through its remaining units and its terminal teardown.
    fn release(mut self) -> Result<()> {
        ensure!(self.next().is_none(), "ERNIE unit released with incomplete stages");
        self.drain_on_drop = false;
        Ok(())
    }

    /// Packed prefill callbacks consume these contiguous member rows before
    /// the next `begin` reuses the persistent head workspace.
    pub fn complete_members(&self) -> Result<Vec<(usize, DeviceLogits)>> {
        Ok(member_logits(&self.input.get().heads, self.complete()?))
    }

    /// Marks this unit complete without draining when the caller reads `transformed`
    /// asynchronously on the same stream (or synchronizes it via `BlockingWait`).
    pub fn complete_async(&mut self) -> Result<()> {
        ensure!(self.next().is_none(), "ERNIE unit has incomplete stages");
        self.drain_on_drop = false;
        Ok(())
    }
}

impl Drop for ActiveUnit<'_, '_, '_, '_> {
    fn drop(&mut self) {
        if self.drain_on_drop {
            self.owner
                .stream
                .drain_or_abort("ERNIE ordinary active unit teardown");
        }
    }
}

/// The serialized resident pair owns every peer-wait and head handoff for
/// its two target streams. It does not establish a private serve loop, Spark
/// routing or speculative rollback. A failed submission is terminal for both
/// streams, not a retry with partly mutated cache state.
pub struct PairExecutor<'w, 'a> {
    exchange: PeerExchange<'a>,
    meet: F32Meet<'a>,
    head: Handoff<'a>,
    fence: [Event<'a>; 2],
    ledger: receive::Ledger,
    ranks: [RankExecutor<'w, 'a>; 2],
    experts: Option<[crate::shared::experts::rtx::exl3::Exl3Tp2<'a>; 2]>,
    remote: Option<pair_remote::PairRemote<'a>>,
    // After `experts`: its caches keep both rank streams, which experts that failed to record their
    // completion drain on Drop.
    prefix: TargetPrefix<'a>,
    terminal: bool,
    pending: Option<PendingOrdinaryDecode>,
    speculative: Option<super::request::SpecVerify>,
}

impl<'w, 'a> PairExecutor<'w, 'a> {
    pub fn new(
        ranks: [RankExecutor<'w, 'a>; 2],
        experts: Option<[crate::shared::experts::rtx::exl3::Exl3Tp2<'a>; 2]>,
        remote: Option<pair_remote::PairRemote<'a>>,
        decode_rows: usize,
        admitted: PairTransportAdmission,
    ) -> Result<Self> {
        let [a, b] = &ranks;
        ensure!(
            a.rank == 0
                && b.rank == 1
                && a.ranks == 2
                && b.ranks == 2
                && a.ordinary.len() == b.ordinary.len()
                && a.rows == b.rows
                && a.head_rows == b.head_rows
                && a.section.context() == b.section.context()
                && std::ptr::eq(a.cfg, b.cfg),
            "ERNIE TP2 persistent rank geometry"
        );
        let devices = [a.stream.device, b.stream.device];
        ensure!(
            devices[0].id != devices[1].id && std::ptr::eq(devices[0].library, devices[1].library),
            "ERNIE TP2 rank devices"
        );
        let required = PairTransportAdmission::new(
            if b.draft.is_some() { a.rows.max(cuteafd_loader_ernie55_flash::families::ernie55_flash::fit::DRAFT_EXPERT_ROWS) } else { a.rows },
            decode_rows,
            cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics(),
        )?;
        ensure!(
            required == admitted,
            "ERNIE TP2 transport admission differs from native receive inventory"
        );
        let caches = ranks.iter().map(|r| r.cache()).collect();
        let cancellation = remote.as_ref().map(|remote| remote.cancellation());
        let prefix = match (&a.draft, &b.draft) {
            (None,None) => match cancellation {
                Some(cancellation) => TargetPrefix::with_spark(caches, cancellation)?,
                None => TargetPrefix::new(caches)?,
            },
            (Some(a),None) if a.weights.whole_outer => TargetPrefix::with_draft(caches, a.view,
                vec![a.context.clone()], cancellation)?,
            (Some(a),Some(b)) if a.view == b.view => TargetPrefix::with_draft(caches, a.view,
                vec![a.context.clone(), b.context.clone()], cancellation)?,
            _ => anyhow::bail!("ERNIE pair draft ranks use different modes or core views"),
        };
        let exchange = PeerExchange::new_abortable_sized(
            devices[0].library,
            ranks.each_ref().map(|r| RankDevice {
                device: r.stream.device.id,
                stream: r.stream.raw,
            }),
            &admitted.receive,
            admitted.decode_lane_bytes,
        )?;
        exchange.trace_identity("ernie55_flash.tp2");
        let mut remaining: [std::collections::BTreeMap<String, usize>; 2] =
            std::array::from_fn(|_| {
                let mut m = admitted
                    .receive
                    .iter()
                    .enumerate()
                    .map(|(i, &bytes)| (format!("peer.recv.{i}"), bytes))
                    .collect::<std::collections::BTreeMap<_, _>>();
                m.insert("peer.control".into(), admitted.control);
                m.insert("peer.abort".into(), admitted.abort);
                if admitted.progress != 0 {
                    m.insert("peer.progress".into(), admitted.progress);
                }
                m
            });
        for (rank, name, buffer) in exchange.allocation_buffers() {
            ensure!(
                buffer.device_id == devices[rank].id
                    && remaining[rank].remove(&name) == Some(buffer.bytes),
                "ERNIE TP2 peer allocation {name} differs from admitted owner"
            );
        }
        ensure!(
            remaining.iter().all(|m| m.is_empty()),
            "ERNIE TP2 peer allocation inventory incomplete"
        );
        let meet = F32Meet::new(devices)?;
        let head = Handoff::new(a.stream.clone(), b.stream.clone())?;
        let fence = [Event::new(devices[0])?, Event::new(devices[1])?];
        let pair = Self {
            exchange,
            meet,
            head,
            fence,
            ledger: receive::Ledger::new(),
            ranks,
            experts,
            remote,
            prefix,
            terminal: false,
            pending: None, speculative: None,
        };
        pair.check_resident_experts()?;
        Ok(pair)
    }

    pub fn prefix(&self) -> TargetPrefix<'a> {
        self.prefix.clone()
    }

    /// Each rank records its own completed consumers before either cross-rank
    /// wait is submitted. Device event waits capture that recorded generation;
    /// the next section cannot overwrite a receive plane while the peer reads
    /// it. No host synchronization or additional receive buffer is needed.
    /// The ledger accounts for the fence; callers go through `enter`.
    fn fence_section(&mut self) -> Result<()> {
        for rank in 0..2 {
            self.fence[rank].record(&self.ranks[rank].stream)?;
        }
        for rank in 0..2 {
            let stream = &self.ranks[rank].stream;
            let other = self.fence[1 - rank].raw;
            stream.device.run(|| unsafe {
                // SAFETY: both event generations were recorded before either
                // wait; the pair retains their streams and event owners.
                stream
                    .device
                    .library
                    .cuda_stream_wait_event(stream.raw, other)
            })?;
        }
        Ok(())
    }

    /// Queue the next section's exchange: fence both streams first only when
    /// one of its leading pushes would land on a receive plane whose last
    /// reader no device wait has yet ordered (`receive`).
    fn enter(&mut self, shape: receive::Shape) -> Result<()> {
        if self.ledger.enter(&shape)? {
            self.fence_section()?;
        }
        Ok(())
    }

    /// Before an exchange owner the ledger does not model (the draft wave):
    /// fence if anything is uncovered, and assume nothing is covered after.
    fn enter_external(&mut self) -> Result<()> {
        if self.ledger.dirty() {
            self.fence_section()?;
        }
        self.ledger.forget();
        Ok(())
    }

    /// A commit's BMS seals on both ranks, each over the layers and pages it seals.
    ///
    /// Under ContextSplit a layer's owner also seals the pages its peer's parity bank holds, by
    /// P2P. The peer's prefix copies (COW tail copies, captures, host offload) are ordered only
    /// against the peer's own stream, so once both ranks enqueued their seals both streams join
    /// (`fence_section`: both events recorded before either wait): every later copy or step on
    /// either rank follows every seal of its pages. The whole commit (seals and join) runs under
    /// the pair's terminal guard, as a submission does: a rank failing part way, a failed join or
    /// an unwind leaves the pair terminal through its terminal sequence (abort published, both
    /// ranks drained, the module quarantined if a drain fails), so no partially enqueued P2P seal
    /// outlives the failed commit and the scheduler retires the pair rather than continuing.
    /// Without ContextSplit each rank seals only its own bank, as before.
    pub(super) fn seal(&mut self, site: crate::shared::bms_seal::SealSite, seals: &[crate::shared::bms_seal::BmsSeal])
        -> Result<()> {
        use crate::shared::bms_seal::BmsPageSealer;
        let seal_ranks = |pair: &Self| pair.ranks.iter().try_for_each(|rank|
            rank.sealer().context("ERNIE BMS commit seal without a bound sealer")?.seal(site, seals));
        if self.ranks[0].cache.context_rank().is_none() { return seal_ranks(self); }
        self.require_live()?;
        let mut guard = PairSubmission { owner: self, complete: false };
        seal_ranks(guard.owner)?;
        guard.owner.fence_section()?;
        guard.owner.ledger.fenced();
        guard.complete = true;
        Ok(())
    }

    fn require_live(&self) -> Result<()> {
        ensure!(!self.terminal, "ERNIE TP2 target is terminal");
        self.exchange.require_live()?;
        if let Some(remote) = &self.remote { remote.healthy()?; }
        Ok(())
    }

    fn terminate(&mut self) {
        if self.terminal {
            return;
        }
        self.terminal = true;
        let remote = std::cell::RefCell::new(self.remote.as_mut());
        let result = peer_split::terminal_sequence(
            &[&self.exchange],
            || {
                if let Some(remote) = remote.borrow_mut().as_deref_mut() { remote.quiesce()?; }
                Ok(())
            },
            || {
                self.prefix.drain_ranks()?;
                if let Some(remote) = remote.borrow_mut().as_deref_mut() { remote.release()?; }
                Ok(())
            },
        );
        if result.is_err() {
            self.ranks[0]
                .stream
                .device
                .library
                .quarantine_module_after_failed_drain();
        }
        crate::shared::decode_graph::fatal_drain(result, "ERNIE TP2 terminal owners");
    }

    /// Execute one real ordinary resident unit, with rank-ordered native
    /// VHA and routed-expert meets. Head output survives only until the next
    /// unit. Any failure publishes abort and drains both ranks before returning.
    ///
    /// # Safety
    /// Caller has admitted/COWed all visible records and initialized live
    /// pending/ring state. The expert owners must be the balanced native halves
    /// for every routed layer. Queue reads on the producing rank-0 stream
    /// before starting another unit.
    /// On failure retire the corresponding placements; no frontier advances.
    pub unsafe fn execute_resident_unit(
        &mut self,
        input: &UnitInput,
    ) -> Result<Option<DeviceLogits>> {
        let mut submission = PairSubmission {
            owner: self,
            complete: false,
        };
        // Ends before `submission`, whose failure path drains the prefix copies (#1231).
        let _step = crate::shared::prefix::copy_stream::engine_step();
        submission.owner.require_live()?;
        // SAFETY: method's initialized cache and expert ownership contract.
        let logits = if !input.batch.prefill && submission.owner.remote.is_none() && submission.owner.ranks[0].graphs.active()
            && contiguous_head_rows(&input.heads, input.tokens.len())
            && !(submission.owner.ranks[0].cache.mla_format().is_bms() && input.batch.seals_pages())
        {
            unsafe { submission.owner.execute_resident_graphed(0, input, false)? }
        } else {
            unsafe { submission.owner.execute_inner(input)? }
        };
        submission.complete = true;
        Ok(logits)
    }

    /// Ordinary one-row verify retains a receipt until the shared scheduler
    /// accepts the generated token. Speculation still requires E4 rollback.
    ///
    /// # Safety
    /// Same admitted/COW and initialized-state requirements as the unit path.
    /// The returned receipt is consumed by scheduler accept or retirement;
    /// on error retire the submission without prefix capture.
    pub unsafe fn verify_resident(
        &mut self,
        sequences: &mut [(&mut super::cache::Placement, &[u32])],
        pool: &RefPagePool,
    ) -> Result<DeviceLogits> {
        ensure!(self.pending.is_none(), "ERNIE verify already pending");
        self.require_live()?;
        let append = DecodeAppend::new_verify(sequences, self.ranks[0].batch_limits(), pool)?;
        let logits = unsafe { self.execute_resident_unit(&append.input)? }
            .context("ERNIE decode produced no rank-0 logits")?;
        self.pending = Some(append.finish_verify(|| self.require_live())?);
        Ok(logits)
    }

    /// Teacher-forced ordinary pair scoring commits all submitted rows only
    /// after both rank streams finish producing the original batch.
    ///
    /// # Safety
    /// Same as ordinary pair verify; caller retires on failure.
    pub unsafe fn score_resident(
        &mut self,
        sequences: &mut [(&mut super::cache::Placement, &[u32])],
        pool: &RefPagePool,
    ) -> Result<DeviceLogits> {
        self.require_live()?;
        ensure!(self.pending.is_none() && self.speculative.is_none(), "ERNIE score during pending verify");
        let append = DecodeAppend::new_score(sequences, self.ranks[0].batch_limits(), pool)?;
        let logits = unsafe { self.execute_resident_unit(&append.input)? }
            .context("ERNIE decode produced no rank-0 logits")?;
        append.publish_score(sequences, || {
            for r in &self.ranks {
                r.stream.drain()?;
            }
            self.require_live()
        })?;
        Ok(logits)
    }

    pub fn accept<D, H>(&mut self, verified: &mut [crate::shared::qwen::scheduler::Verified<'_,
        super::cache::Placement, D, H>]) -> Result<()> {
        self.pending.take().context("ERNIE accept without a verify receipt")?.accept(verified)
    }

    pub fn cancel(&mut self) -> Result<()> {
        self.pending = None;
        if self.speculative.take().is_some() {
            for rank in &self.ranks {
                rank.deferred.as_ref().context("missing ERNIE cancelled rollback rank")?.try_borrow_mut()?.cancel()?;
                if let Some(lane) = &rank.draft { lane.context.try_borrow_mut()?.cancel_staging()?; }
            }
        }
        self.prefix.drain_ranks()
    }

    fn check_resident_experts(&self) -> Result<()> {
        use crate::shared::experts::rtx::{PartialDtype, RtxExpertLayer, RtxShard};
        let cfg = self.ranks[0].cfg;
        if let Some(remote) = &self.remote {
            ensure!(remote.device() == self.ranks[0].stream.device.id,
                "ERNIE pair Spark endpoint must live on the lead rank");
        }
        if let Some(experts) = &self.experts {
            for (rank, expert) in experts.iter().enumerate() {
                ensure!(expert.device() == self.ranks[rank].stream.device.id
                    && expert.shard() == (RtxShard::Tp2 { rank: rank as u8 })
                    && expert.partial() == PartialDtype::F32 && !expert.uses_fp8_input()
                    && experts[0].layers() == expert.layers(), "ERNIE balanced resident routed halves");
            }
        }
        for layer in cfg.routed_layers() {
            let resident = self.experts.as_ref().is_some_and(|experts| experts[0].layers().contains(&layer));
            ensure!(resident != self.remote.as_ref().is_some_and(|remote| remote.contains(layer)),
                "ERNIE pair routed layer {layer} requires exactly one producer");
        }
        Ok(())
    }

    unsafe fn execute_resident_graphed(
        &mut self,
        unit_slot: usize,
        input: &UnitInput,
        deferred: bool,
    ) -> Result<Option<DeviceLogits>> {
        use super::graphs::{Key, Section};
        self.ranks[0].check_unit_input(input)?;
        let actual_rows = input.tokens.len();
        ensure!(
            contiguous_head_rows(&input.heads, actual_rows),
            "ERNIE graphed resident head requires contiguous rows from 0"
        );
        let bucket_rows = self.ranks[0].graphs.bucket_rows(actual_rows);
        ensure!(
            bucket_rows == self.ranks[1].graphs.bucket_rows(actual_rows)
                && self.ranks[0].graphs.live_active() == self.ranks[1].graphs.live_active(),
            "ERNIE pair bucket or live-row mode mismatch"
        );
        let step = PreparedStep::new(input, bucket_rows, &self.ranks[0].cache, self.ranks[0].section.context())?;
        if !deferred {
            for rank in &self.ranks {
                rank.draft_begin(0, actual_rows, false)?;
            }
        }
        for rank in &self.ranks {
            rank.upload_step_metadata(&step)?;
        }
        // The graphed step runs the modeled sections (`receive`): the same
        // exchange ops and planes per rank, with captured compute between
        // them. Only eager ops touch the exchange; the one captured read of
        // a receive plane (the MLA non-owner post) is on OUTPUT, as modeled.
        self.enter(receive::Shape::BEGIN)?;
        self.begin_resident_tokens(unit_slot, &step.tokens, receive::BEGIN_SLOT)?;
        let cfg = self.ranks[0].cfg;
        let has_draft = self.ranks[0].draft.is_some();
        let mut prev_ffn: Option<(usize, bool)> = None;
        let mut mla_ordinals = [0usize; 2];
        let mut hca_ordinal = 0usize;
        for layer in 0..cfg.layers {
            // Each section enters the receive ledger before its first push: any
            // fence is an eager event wait between graph launches, never captured.
            self.enter(match cfg.mla_owner(layer, 2) {
                Some(owner) => receive::Shape::mla(owner)?,
                None => receive::Shape::HCA,
            })?;
            if let Some(owner) = cfg.mla_owner(layer, 2) {
                let context = self.ranks[owner].cache.context_rank().is_some();
                let owned_layer = if context { mla_ordinals.iter().sum() } else { mla_ordinals[owner] };
                mla_ordinals[owner] += 1;
                let other = 1 - owner;
                let prev = prev_ffn.take();
                {
                    let attn = self.ranks[owner].rank_view(unit_slot, false, StepPhase::Decode)?;
                    let ffn = self.ranks[owner].rank_view(unit_slot, true, StepPhase::Decode)?;
                    unsafe {
                        self.ranks[owner].run_target_section(
                            Key::new(layer, bucket_rows, Section::MlaPre, prev.is_some()),
                            actual_rows, |section_rows| {
                                ffn.finish_deferred_ffn_before_attn(prev, layer, section_rows, &attn)?;
                                attn.mla_pre(layer, owned_layer, section_rows)
                            },
                        )?;
                    }
                }
                {
                    let attn = self.ranks[other].rank_view(unit_slot, false, StepPhase::Decode)?;
                    let ffn = self.ranks[other].rank_view(unit_slot, true, StepPhase::Decode)?;
                    if prev.is_some() {
                        unsafe {
                            self.ranks[other].run_target_section(
                                Key::new(layer, bucket_rows, Section::MlaPre, true),
                                actual_rows, |section_rows| ffn.finish_deferred_ffn_before_attn(prev, layer, section_rows, &attn),
                            )?;
                        }
                    } else {
                        unsafe { attn.pre(layer, bucket_rows)?; }
                    }
                }
                let local_delta = if context {
                    let ranks = [
                        self.ranks[0].rank_view(unit_slot, false, StepPhase::Decode)?,
                        self.ranks[1].rank_view(unit_slot, false, StepPhase::Decode)?,
                    ];
                    unsafe { super::context::attend(layer, owned_layer, owner, &ranks, &self.exchange,
                        bucket_rows, step.mla_width, step.table_stride, None, &Default::default(), true)? }
                } else {
                    let attn = self.ranks[owner].rank_view(unit_slot, false, StepPhase::Decode)?;
                    let delta = attn.b("delta")?;
                    unsafe {
                        attn.mla_select(owned_layer, bucket_rows, step.mla_width, step.table_stride)?;
                        self.ranks[owner].run_target_section(Key::new(layer, bucket_rows, Section::MlaPost, false),
                            actual_rows, |section_rows| attn.mla_post(layer, owned_layer, section_rows, delta))?;
                    }
                    delta
                };
                let bytes = bucket_rows * 4096 * 2;
                let slot = receive::ATTENTION_SLOTS[1];
                self.exchange.push(owner, slot, local_delta.ptr, bytes)?;
                self.exchange.wait(other, slot)?;
                let remote_delta = Buffer {
                    ptr: self.exchange.recv(other, slot)?,
                    bytes,
                    device_id: self.exchange.device(other),
                    flags: 0,
                };
                {
                    let PairExecutor { ranks, experts, exchange, .. } = self;
                    let experts = experts.as_mut().context("ERNIE missing resident graph experts")?;
                    let mut abort = || {
                        let _ = exchange.publish_abort();
                    };
                    for r in 0..2 {
                        let attn = ranks[r].rank_view(unit_slot, false, StepPhase::Decode)?;
                        let ffn = ranks[r].rank_view(unit_slot, true, StepPhase::Decode)?;
                        let delta = if r == owner { local_delta } else { remote_delta };
                        unsafe {
                            ranks[r].run_section_then(
                                Key::new(layer, bucket_rows, Section::HcaPostAndRoute, false),
                                actual_rows, |rows| {
                                    attn.post_pre(layer, true, rows, delta)?;
                                    ffn.route_after_pre(layer, rows).map(|_| ())
                                },
                                |rows| super::experts::enqueue_resident_half(
                                    &mut experts[r], r, layer, rows, ffn.route_views()?,
                                    &ranks[r].stream, &mut abort,
                                ),
                            )?;
                        }
                    }
                }
                // The routed FFN section enters only after the captured post that
                // reads the non-owner's OUTPUT plane is queued (an MLA-section read).
                self.enter(receive::Shape::ROUTED)?;
                let partial = [
                    self.ranks[0].rank_view(unit_slot, true, StepPhase::Decode)?.b("partial")?,
                    self.ranks[1].rank_view(unit_slot, true, StepPhase::Decode)?.b("partial")?,
                ];
                let sum = [
                    self.ranks[0].rank_view(unit_slot, true, StepPhase::Decode)?.b("sum")?,
                    self.ranks[1].rank_view(unit_slot, true, StepPhase::Decode)?.b("sum")?,
                ];
                let lat_partial = [
                    self.ranks[0].rank_view(unit_slot, true, StepPhase::Decode)?.b("latent_partial")?,
                    self.ranks[1].rank_view(unit_slot, true, StepPhase::Decode)?.b("latent_partial")?,
                ];
                let lat_sum = [
                    self.ranks[0].rank_view(unit_slot, true, StepPhase::Decode)?.b("latent_sum")?,
                    self.ranks[1].rank_view(unit_slot, true, StepPhase::Decode)?.b("latent_sum")?,
                ];
                unsafe {
                    self.meet.sum(&self.exchange, receive::ROUTED_SLOTS[0], bucket_rows * 4096, partial, sum)?;
                    self.meet.sum(&self.exchange, receive::ROUTED_SLOTS[1], bucket_rows * 2048, lat_partial, lat_sum)?;
                }
                prev_ffn = Some((layer, false));
            } else {
                let hca_index = hca_ordinal;
                hca_ordinal += 1;
                let dense = layer < cfg.first_dense;
                let prev = prev_ffn.take();
                for r in 0..2 {
                    let compress = if deferred {
                        let deferred = self.ranks[r].deferred.as_ref().context("ERNIE deferred rank owner")?;
                        Some(deferred.try_borrow_mut()?.advance_producer(
                            hca_index,
                            actual_rows,
                            bucket_rows,
                            &self.ranks[r].stream,
                        )?)
                    } else {
                        None
                    };
                    let attn = self.ranks[r].rank_view(unit_slot, false, StepPhase::Decode)?;
                    let ffn = self.ranks[r].rank_view(unit_slot, true, StepPhase::Decode)?;
                    let compress_bufs = compress.unwrap_or([attn.b("compress_kv")?, attn.b("compress_gate")?]);
                    if deferred {
                        unsafe {
                            self.ranks[r].run_target_section(
                                Key::new(layer, bucket_rows, Section::HcaProduce, prev.is_some()),
                                actual_rows, |section_rows| {
                                    ffn.finish_deferred_ffn_before_attn(prev, layer, section_rows, &attn)?;
                                    attn.hca_pre_commit(layer, hca_index, compress_bufs, section_rows, step.table_stride)?;
                                    attn.hca_vha_partial_local(layer, section_rows)
                                },
                            )?;
                        }
                    } else {
                        unsafe {
                            self.ranks[r].run_target_section(
                                Key::new(layer, bucket_rows, Section::HcaPre, prev.is_some()),
                                actual_rows, |section_rows| {
                                    ffn.finish_deferred_ffn_before_attn(prev, layer, section_rows, &attn)?;
                                    attn.hca_pre_commit(layer, hca_index, compress_bufs, section_rows, step.table_stride)
                                },
                            )?;
                            attn.hca_commit(layer, hca_index, compress_bufs, actual_rows, &input.batch.swa_commit)?;
                            attn.hca_vha_partial_local(layer, bucket_rows)?;
                        }
                    }
                }
                let vha_partial = [
                    self.ranks[0].rank_view(unit_slot, false, StepPhase::Decode)?.b("vha_partial")?,
                    self.ranks[1].rank_view(unit_slot, false, StepPhase::Decode)?.b("vha_partial")?,
                ];
                let vha_sum = [
                    self.ranks[0].rank_view(unit_slot, false, StepPhase::Decode)?.b("vha_sum")?,
                    self.ranks[1].rank_view(unit_slot, false, StepPhase::Decode)?.b("vha_sum")?,
                ];
                unsafe {
                    self.meet.sum(&self.exchange, receive::ATTENTION_SLOTS[0], bucket_rows * 16 * 512, vha_partial, vha_sum)?;
                }
                for r in 0..2 {
                    let attn = self.ranks[r].rank_view(unit_slot, false, StepPhase::Decode)?;
                    unsafe {
                        self.ranks[r].run_target_section(
                            Key::new(layer, bucket_rows, Section::HcaFinish, false),
                            actual_rows, |section_rows| attn.hca_finish_local(layer, section_rows, attn.b("vha_sum")?, attn.b("partial")?),
                        )?;
                    }
                }
                let partial = [
                    self.ranks[0].rank_view(unit_slot, false, StepPhase::Decode)?.b("partial")?,
                    self.ranks[1].rank_view(unit_slot, false, StepPhase::Decode)?.b("partial")?,
                ];
                let sum = [
                    self.ranks[0].rank_view(unit_slot, false, StepPhase::Decode)?.b("sum")?,
                    self.ranks[1].rank_view(unit_slot, false, StepPhase::Decode)?.b("sum")?,
                ];
                unsafe {
                    self.meet.sum(&self.exchange, receive::ATTENTION_SLOTS[1], bucket_rows * 4096, partial, sum)?;
                }
                // The FFN section: every attention read above is queued; its first
                // push follows the captured egress/post/route launch below.
                self.enter(if dense { receive::Shape::DENSE } else { receive::Shape::ROUTED })?;
                {
                    let PairExecutor { ranks, experts, exchange, .. } = self;
                    let experts = experts.as_mut().context("ERNIE missing resident graph experts")?;
                    let mut abort = || {
                        let _ = exchange.publish_abort();
                    };
                    for r in 0..2 {
                        let attn = ranks[r].rank_view(unit_slot, false, StepPhase::Decode)?;
                        let ffn = ranks[r].rank_view(unit_slot, true, StepPhase::Decode)?;
                        unsafe {
                            ranks[r].run_section_then(
                                Key::new(layer, bucket_rows, Section::HcaPostAndRoute, false),
                                actual_rows, |rows| {
                                    attn.tp2_o_proj_egress(layer, rows)?;
                                    attn.post_pre(layer, true, rows, attn.b("delta")?)?;
                                    if dense {
                                        ffn.dense_ffn_after_pre(layer, rows)
                                    } else {
                                        ffn.route_after_pre(layer, rows).map(|_| ())
                                    }
                                },
                                |rows| {
                                    if dense { return Ok(()); }
                                    super::experts::enqueue_resident_half(
                                        &mut experts[r], r, layer, rows, ffn.route_views()?,
                                        &ranks[r].stream, &mut abort,
                                    )
                                },
                            )?;
                        }
                    }
                }
                let partial = [
                    self.ranks[0].rank_view(unit_slot, true, StepPhase::Decode)?.b("partial")?,
                    self.ranks[1].rank_view(unit_slot, true, StepPhase::Decode)?.b("partial")?,
                ];
                let sum = [
                    self.ranks[0].rank_view(unit_slot, true, StepPhase::Decode)?.b("sum")?,
                    self.ranks[1].rank_view(unit_slot, true, StepPhase::Decode)?.b("sum")?,
                ];
                unsafe {
                    let shared = if dense { receive::DENSE_SLOT } else { receive::ROUTED_SLOTS[0] };
                    self.meet.sum(&self.exchange, shared, bucket_rows * 4096, partial, sum)?;
                    if !dense {
                        let lat_partial = [
                            self.ranks[0].rank_view(unit_slot, true, StepPhase::Decode)?.b("latent_partial")?,
                            self.ranks[1].rank_view(unit_slot, true, StepPhase::Decode)?.b("latent_partial")?,
                        ];
                        let lat_sum = [
                            self.ranks[0].rank_view(unit_slot, true, StepPhase::Decode)?.b("latent_sum")?,
                            self.ranks[1].rank_view(unit_slot, true, StepPhase::Decode)?.b("latent_sum")?,
                        ];
                        self.meet.sum(&self.exchange, receive::ROUTED_SLOTS[1], bucket_rows * 2048, lat_partial, lat_sum)?;
                    }
                }
                prev_ffn = Some((layer, dense));
            }
            if has_draft && (40..=42).contains(&layer) {
                if let Some((p_layer, p_dense)) = prev_ffn.take() {
                    for r in 0..2 {
                        let ffn = self.ranks[r].rank_view(unit_slot, true, StepPhase::Decode)?;
                        unsafe {
                            self.ranks[r].run_target_section(
                                Key::new(p_layer, bucket_rows, Section::FfnLand, false),
                                actual_rows, |section_rows| ffn.finish_deferred_ffn(p_layer, p_dense, section_rows),
                            )?;
                        }
                    }
                }
                for rank in &self.ranks {
                    unsafe {
                        rank.tap_draft(layer, rank.slot(unit_slot)?.buffer("residual")?, 0, actual_rows)?;
                    }
                }
            }
        }
        if !deferred && has_draft {
            self.commit_full_draft(0, &input.batch)?;
        }
        let tail_ffn = prev_ffn.take();
        {
            let a = &self.ranks[0];
            let final_residual = a.rank_view(unit_slot, false, StepPhase::Decode)?.residual;
            let ffn = a.rank_view(unit_slot, true, StepPhase::Decode)?;
            unsafe {
                a.run_target_section(Key::new(0, bucket_rows, Section::Tail, tail_ffn.is_some()), actual_rows, |section_rows| {
                    if let Some((p_layer, p_dense)) = tail_ffn {
                        ffn.finish_deferred_ffn(p_layer, p_dense, section_rows)?;
                    }
                    a.prepare_head_rows(final_residual, section_rows)
                })?;
            }
        }
        if let Some((p_layer, p_dense)) = tail_ffn {
            let b = &self.ranks[1];
            let ffn = b.rank_view(unit_slot, true, StepPhase::Decode)?;
            unsafe {
                b.run_target_section(Key::new(0, bucket_rows, Section::Tail, true), actual_rows, |section_rows| {
                    ffn.finish_deferred_ffn(p_layer, p_dense, section_rows)
                })?;
            }
        }
        let [a, b] = &self.ranks;
        let buffers = HeadPairBuffers {
            features: a.head_unit.buffer("features")?,
            remote_features: b.head_unit.buffer("features")?,
            shard: [a.head_unit.buffer("logits")?, b.head_unit.buffer("logits")?],
            full: a.head_unit.buffer("full")?,
            transformed: view(a.head_unit.buffer("transformed")?, 0, actual_rows * cfg.vocab * 4)?,
        };
        unsafe {
            forward::head_pair(
                &a.forward,
                &b.forward,
                [&a.head, &b.head],
                [&a.stream, &b.stream],
                &self.head,
                actual_rows,
                &buffers,
            )?;
        }
        let logits = transformed_view(buffers.transformed, actual_rows, cfg.vocab, &a.stream)?;
        self.require_live()?;
        Ok(Some(logits))
    }

    fn remote_layer(&self, layer: usize) -> bool {
        self.remote.as_ref().is_some_and(|remote| remote.contains(layer))
    }

    unsafe fn execute_inner(
        &mut self,
        input: &UnitInput,
    ) -> Result<Option<DeviceLogits>> {
        for rank in &self.ranks { rank.draft_begin(0, input.tokens.len(), false)?; }
        self.begin_resident(0, input)?;
        for layer in 0..self.ranks[0].cfg.layers {
            // SAFETY: the caller initialized the visible cache and retained
            // both expert halves. The same pair stages serve packed prefill.
            unsafe {
                self.attention_resident_mode(0, input, layer, false, input.batch.prefill,
                    cuteafd_transport::ExpertV2SourceKind::Decode)?;
                self.ffn_unit(0, input, layer, cuteafd_transport::ExpertV2SourceKind::Decode)?;
                if self.ranks[0].draft.is_some() && (40..=42).contains(&layer) {
                    for rank in &self.ranks { rank.tap_draft(layer, rank.slot(0)?.buffer("residual")?, 0, input.tokens.len())?; }
                }
            }
        }
        self.commit_full_draft(0, &input.batch)?;
        self.finish_resident(0, input)
    }

    fn begin_resident(&mut self, unit_slot: usize, input: &UnitInput) -> Result<()> {
        self.ranks[0].check_unit_input(input)?;
        self.enter(receive::Shape::BEGIN)?;
        self.begin_resident_tokens(unit_slot, &input.tokens, receive::BEGIN_SLOT)
    }

    /// Swap the embedding column halves through receive plane `slot`. Both
    /// the modeled and the graphed entry order the plane through the ledger
    /// (`enter(Shape::BEGIN)`) and pass its `BEGIN_SLOT`.
    fn begin_resident_tokens(&mut self, unit_slot: usize, tokens: &[u32], slot: usize) -> Result<()> {
        let rows = tokens.len();
        // residual_next is dead until the first attention post. Use it as
        // the packed local gather source; the peer receives its own copy.
        for (rank, lane) in self.ranks.iter().enumerate() {
            let local = lane.slot(unit_slot)?.buffer("residual_next")?;
            lane.embed_tokens(unit_slot, tokens, local)?;
            self.exchange.push(rank, slot, local.ptr, rows * 4 * 2048 * 2)?;
        }
        for (rank, lane) in self.ranks.iter().enumerate() {
            self.exchange.wait(rank, slot)?;
            let peer = Buffer { ptr: self.exchange.recv(rank, slot)?, bytes: rows * 4 * 2048 * 2,
                device_id: lane.stream.device.id, flags: 0 };
            let local = lane.slot(unit_slot)?.buffer("residual_next")?;
            let halves = if rank == 0 { [local, peer] } else { [peer, local] };
            join_embedding_halves(halves, lane.slot(unit_slot)?.buffer("residual")?, rows, &lane.stream)?;
        }
        Ok(())
    }

    unsafe fn attention_resident(&mut self, slot: usize, input: &UnitInput, layer: usize) -> Result<()> {
        // Every complete layer writes the second residual in attention and
        // restores the first in its FFN. The head reads the first residual.
        unsafe {
            self.attention_resident_mode(slot, input, layer, false, true,
                cuteafd_transport::ExpertV2SourceKind::Prefill)
        }
    }

    unsafe fn attention_resident_mode(&mut self, slot: usize, input: &UnitInput, layer: usize,
        deferred: bool, prefill: bool, kind: cuteafd_transport::ExpertV2SourceKind) -> Result<()> {
        let cfg = self.ranks[0].cfg;
        let off_home = forward::sum_off_home(kind, !deferred && self.remote_layer(layer));
        self.enter(match cfg.mla_owner(layer, 2) {
            Some(owner) => receive::Shape::mla(owner)?,
            None if off_home.is_some() => receive::Shape::HCA_OFF_HOME,
            None => receive::Shape::HCA,
        })?;
        let prev_dense = layer > 0 && layer - 1 < cfg.first_dense;
        let phase = StepPhase::from_prefill(prefill || input.batch.prefill);
        let ranks = [
            self.ranks[0].rank_view(slot, prev_dense, phase)?,
            self.ranks[1].rank_view(slot, prev_dense, phase)?,
        ];
        if let Some(owner) = cfg.mla_owner(layer, 2).filter(|_| ranks[0].cache.context_rank().is_some()) {
            let ordinal = cfg.mla_layers().iter().position(|&l| l == layer).context("ERNIE context layer ordinal")?;
            let mla = ranks[owner].cache.mla_batch(&input.batch, ranks[owner].section.context())?;
            let rows = mla.positions.len();
            for r in &ranks {
                r.section.upload(&mla)?;
                unsafe {
                    if r.flipped {
                        r.post_pre(layer, false, rows, r.b("delta")?)?;
                    } else {
                        r.pre(layer, rows)?;
                    }
                }
            }
            // BMS pages: a prefill unit seals the pages it completes around this layer's attention.
            let seals = if prefill && ranks[owner].cache.mla_format().is_bms() { input.batch.prefill_seals()? }
                else { Default::default() };
            let delta = unsafe {
                ranks[owner].mla_pre(layer, ordinal, rows)?;
                super::context::attend(layer, ordinal, owner, &ranks, &self.exchange, rows, mla.width,
                    mla.table_stride, prefill.then_some(&mla), &seals, false)?
            };
            let other = 1-owner;
            let output = receive::ATTENTION_SLOTS[1];
            let bytes = rows * 4096 * 2;
            self.exchange.push(owner, output, delta.ptr, bytes)?;
            self.exchange.wait(other, output)?;
            let remote = Buffer { ptr: self.exchange.recv(other, output)?, bytes, device_id: self.exchange.device(other), flags: 0 };
            unsafe { ranks[other].receive_remote_delta(remote, bytes)?; }
            return Ok(());
        }
        let exchange = Some((&self.exchange, &self.meet, receive::ATTENTION_SLOTS));
        // The ordinary and deferred paths share the identical compute call.
        if deferred {
            let mut a = self.ranks[0].deferred.as_ref().context("ERNIE deferred lead owner")?.try_borrow_mut()?;
            let mut b = self.ranks[1].deferred.as_ref().context("ERNIE deferred peer owner")?.try_borrow_mut()?;
            unsafe { forward::attention_with_commits(cfg, layer, &input.batch, &ranks, exchange, Some(&mut [&mut a, &mut b]), None)?; }
        } else {
            unsafe { forward::attention_with_commits(cfg, layer, &input.batch, &ranks, exchange, None, off_home)?; }
        }
        Ok(())
    }

    unsafe fn ffn_resident(
        &mut self,
        slot: usize,
        rows: usize,
        layer: usize,
        phase: StepPhase,
    ) -> Result<()> {
        let cfg = self.ranks[0].cfg;
        self.enter(if layer < cfg.first_dense { receive::Shape::DENSE } else { receive::Shape::ROUTED })?;
        let ranks = [
            self.ranks[0].rank_view(slot, true, phase)?,
            self.ranks[1].rank_view(slot, true, phase)?,
        ];
        if layer < cfg.first_dense {
            unsafe {
                forward::ordinary_local_ffn(
                    cfg,
                    layer,
                    rows,
                    &ranks,
                    Some((&self.exchange, &self.meet, receive::DENSE_SLOT)),
                )?;
            }
        } else {
            let mut abort = || {
                let _ = self.exchange.publish_abort();
            };
            unsafe {
                forward::ordinary_resident_pair_ffn(
                    cfg,
                    layer,
                    rows,
                    &ranks,
                    self.experts.as_mut().context("ERNIE missing resident routed halves")?,
                    &self.exchange,
                    &self.meet,
                    receive::ROUTED_SLOTS,
                    &mut abort,
                )?;
            }
        }
        Ok(())
    }

    /// Queue a remote FFN through the same target section and shared
    /// Spark exchange. The unit's slot owns routing and shared output
    /// until its ticket is landed by the shared prefill schedule.
    unsafe fn send_remote(&mut self, slot: usize, input: &UnitInput, layer: usize,
        kind: cuteafd_transport::ExpertV2SourceKind) -> Result<crate::shared::spark_waves::WaveTicket> {
        let off_home = forward::sum_off_home(kind, true);
        if off_home.is_some() {
            self.enter(receive::Shape::REMOTE_ROUTE_OFF_HOME)?;
        } else {
            self.enter(receive::Shape::REMOTE_ROUTE)?;
        }
        let rows = input.tokens.len();
        let phase = StepPhase::from_prefill(input.batch.prefill);
        let ranks = [
            self.ranks[0].rank_view(slot, true, phase)?,
            self.ranks[1].rank_view(slot, true, phase)?,
        ];
        let [a, b] = &ranks;
        let route = unsafe { a.route(layer, rows)? };
        // Rank 1 uses the same frontend for its mHC state and shared FFN
        // partial; its routed IDs/latent are intentionally not sent.
        unsafe { b.route(layer, rows)?; }
        let ticket = unsafe { self.remote.as_mut().context("ERNIE missing pair Spark link")?
            .send(layer, input, route, &self.ranks[0].stream, kind)? };
        let shared_slot = if off_home.is_some() {
            receive::REMOTE_ROUTE_OFF_HOME_SLOT
        } else {
            receive::ROUTED_SLOTS[0]
        };
        unsafe {
            forward::ordinary_pair_shared_ffn(layer, rows, &ranks, &self.exchange, &self.meet, shared_slot, off_home)?;
        }
        Ok(ticket)
    }

    unsafe fn land_remote(&mut self, slot: usize, layer: usize, rows: usize,
        ticket: crate::shared::spark_waves::WaveTicket, phase: StepPhase) -> Result<()> {
        self.enter(receive::Shape::REMOTE_LAND)?;
        let ranks = [
            self.ranks[0].rank_view(slot, true, phase)?,
            self.ranks[1].rank_view(slot, true, phase)?,
        ];
        let [a, b] = &ranks;
        let (lead, peer) = (a.b("latent_sum")?, b.b("latent_sum")?);
        let bytes = rows.checked_mul(2048 * 4).context("ERNIE pair Spark sum extent")?;
        unsafe {
            self.remote.as_mut().context("ERNIE missing pair Spark link")?
                .land(ticket, lead, a.b("latent_partial")?, &self.ranks[0].stream)?;
        }
        // Broadcasting the full FP32 result byte-for-byte preserves the
        // Spark rank summation order (even negative zero); no second add.
        self.exchange.push(0, PairTransportAdmission::LATENT, lead.ptr, bytes)?;
        self.exchange.wait(1, PairTransportAdmission::LATENT)?;
        let src = Buffer { ptr: self.exchange.recv(1, PairTransportAdmission::LATENT)?,
            bytes, device_id: self.ranks[1].stream.device.id, flags: 0 };
        let stream = &self.ranks[1].stream;
        stream.device.run(|| unsafe { stream.device.library.copy_d2d_async(peer, src, bytes, stream.raw) })?;
        for r in &ranks { unsafe { r.land(layer, rows)?; } }
        self.require_live()
    }

    unsafe fn ffn_unit(&mut self, slot: usize, input: &UnitInput, layer: usize,
        kind: cuteafd_transport::ExpertV2SourceKind) -> Result<()> {
        let phase = StepPhase::from_prefill(input.batch.prefill);
        if self.remote_layer(layer) {
            let ticket = unsafe { self.send_remote(slot, input, layer, kind)? };
            unsafe { self.land_remote(slot, layer, input.tokens.len(), ticket, phase) }
        } else {
            unsafe { self.ffn_resident(slot, input.tokens.len(), layer, phase) }
        }
    }

    fn finish_resident(&self, slot: usize, input: &UnitInput) -> Result<Option<DeviceLogits>> {
        self.finish_resident_at(slot, input, 0)
    }
    /// No drain: the consumer queues its reads on the producing stream, a
    /// prefill unit's successor is ordered behind it on both rank streams
    /// (and their section fences), and a submission drains once before any
    /// frontier is published.
    fn finish_resident_at(&self, slot: usize, input: &UnitInput, first: usize) -> Result<Option<DeviceLogits>> {
        let cfg = self.ranks[0].cfg;
        let [a, b] = &self.ranks;
        let selected = input
            .heads
            .iter()
            .flat_map(|h| h.rows.clone())
            .collect::<Vec<_>>();
        let logits = if selected.is_empty() {
            None
        } else {
            let phase = StepPhase::from_prefill(input.batch.prefill);
            if cfg.layers > 0 && cfg.layers - 1 < cfg.first_dense {
                let ffn = a.rank_view(slot, true, phase)?;
                unsafe { ffn.post(input.tokens.len(), ffn.b("delta")?)?; }
            }
            let rank = a.rank_view(slot, false, phase)?;
            a.prepare_head(rank.residual, &selected)?;
            let buffers = HeadPairBuffers {
                features: a.head_unit.buffer("features")?,
                remote_features: b.head_unit.buffer("features")?,
                shard: [a.head_unit.buffer("logits")?, b.head_unit.buffer("logits")?],
                full: a.head_unit.buffer("full")?,
                transformed: view(a.head_unit.buffer("transformed")?, first * cfg.vocab * 4, selected.len() * cfg.vocab * 4)?,
            };
            // SAFETY: persistent heads, feature and output arenas, same exclusive streams.
            unsafe {
                forward::head_pair(
                    &a.forward,
                    &b.forward,
                    [&a.head, &b.head],
                    [&a.stream, &b.stream],
                    &self.head,
                    selected.len(),
                    &buffers,
                )?;
            }
            Some(transformed_view(buffers.transformed, selected.len(), cfg.vocab, &a.stream)?)
        };
        self.require_live()?;
        Ok(logits)
    }
}

pub(super) struct PreparedStep {
    spec: bool,
    pub actual_rows: usize,
    pub bucket_rows: usize,
    pub tokens: Vec<u32>,
    pub batch: super::cache::HcaBatch,
    pub mla_slots: Vec<i32>,
    /// Each row's open-page staging slot (`-1` past the live rows), which a BMS section's
    /// captured writer reads beside `mla_slots`.
    pub mla_staging: Vec<i32>,
    pub mla_width: usize,
    pub table_stride: usize,
}

impl PreparedStep {
    pub fn new(
        input: &UnitInput,
        bucket_rows: usize,
        cache: &super::cache::CacheRank<'_>,
        context: usize,
    ) -> Result<Self> {
        Self::from_mla(input, bucket_rows, cache.mla_batch(&input.batch, context)?)
    }

    fn from_mla(input: &UnitInput, bucket_rows: usize, mut mla: super::cache::MlaBatch) -> Result<Self> {
        let actual_rows = input.tokens.len();
        let &last = input.tokens.last().context("ERNIE empty decode tokens")?;
        let mut tokens = input.tokens.clone();
        tokens.resize(bucket_rows, last);
        let mut batch = input.batch.clone();
        batch.pad_to(bucket_rows)?;
        mla.pad_to(bucket_rows)?;
        Ok(Self {
            spec: input.spec,
            actual_rows,
            bucket_rows,
            tokens,
            batch,
            mla_slots: mla.slots,
            mla_staging: mla.staging,
            mla_width: mla.width,
            table_stride: input.batch.table_stride,
        })
    }

    /// The row slot planes the step uploads before its captured sections: each row's write slot
    /// and, on a BMS section (`bms`), the open-page writer's physical and staging slots, which
    /// the captured `mla_pre` reads and no eager upload refreshes.
    pub fn slot_planes(&self, bms: bool, split: bool) -> Result<Vec<(&'static str, Vec<u8>)>> {
        ensure!((1..=self.bucket_rows).contains(&self.mla_slots.len()), "ERNIE MLA slot metadata extent");
        super::mla::slot_planes(&self.mla_slots, &self.mla_staging, bms, split)
    }
}

pub(super) fn contiguous_head_rows(
    heads: &[super::request::HeadRows],
    actual_rows: usize,
) -> bool {
    actual_rows > 0 && heads.iter().flat_map(|h| h.rows.clone()).eq(0..actual_rows)
}

mod dspark;
mod pair_prefill;
mod receive;
mod pair_remote;
pub mod spark;
pub mod startup;
pub mod backend;

/// Unwinding through a partially queued pair is also terminal. The guard
/// publishes and drains peer ownership before the caller can drop its expert
/// owners, even if a head consumer panics rather than returning an error.
struct PairSubmission<'r, 'w, 'a> {
    owner: &'r mut PairExecutor<'w, 'a>,
    complete: bool,
}
impl Drop for PairSubmission<'_, '_, '_> {
    fn drop(&mut self) {
        if !self.complete {
            self.owner.terminate();
        }
    }
}

impl Drop for PairExecutor<'_, '_> {
    fn drop(&mut self) {
        self.terminate();
    }
}

/// Both source halves are ready on the rank stream: the local half by stream
/// order, the peer half (read in place from this rank's receive slot) behind
/// the device wait on its push. Interleave columns byte-for-byte for every
/// mHC copy. This read is the slot's last reader until the peer pushes into
/// it again; the pair's receive ledger orders that push after this read by a
/// later device wait or, where none does, a bilateral fence (`receive`). The
/// draft wave's entry joins the same way, behind `enter_external`.
pub(super) fn join_embedding_halves(halves: [Buffer; 2], residual: Buffer, rows: usize, stream: &Stream<'_>) -> Result<()> {
    let columns = 2048 * 2;
    ensure!((1..=4096).contains(&rows) && residual.device_id == stream.device.id
        && residual.bytes >= rows * 4 * 2 * columns
        && halves.iter().all(|h| h.device_id == stream.device.id && h.bytes >= rows * 4 * columns),
        "ERNIE pair embedding row extent");
    stream.device.run(|| {
        for (rank, half) in halves.into_iter().enumerate() {
            // SAFETY: retained disjoint source, destination and column stripes on the same device.
            unsafe { stream.device.library.copy_d2d_2d_async(view(residual, rank * columns, residual.bytes - rank * columns)?,
                2 * columns, half, columns, columns, rows * 4, stream.raw)?; }
        }
        Ok(())
    })
}

/// Borrow the head owner's original contiguous plane through the next producing
/// step. Rank-local and paired heads share this same-stream view contract.
fn transformed_view(buffer: Buffer, rows: usize, vocab: usize, stream: &Stream<'_>) -> Result<DeviceLogits> {
    let bytes = rows.checked_mul(vocab).and_then(|n| n.checked_mul(size_of::<f32>()))
        .context("ERNIE transformed logits size overflow")?;
    ensure!(bytes > 0 && bytes <= buffer.bytes && !buffer.ptr.is_null()
        && buffer.device_id == stream.device.id, "ERNIE transformed logits owner or extent differs");
    Ok(DeviceLogits { ptr: buffer.ptr.cast_const(), rows, vocab, stride: vocab,
        stream: stream.raw, greedy: None })
}

/// Recover the one admitted logits view from its contiguous member slices.
fn joined_logits(parts: &[DeviceLogits]) -> Result<DeviceLogits> {
    let first = *parts.first().context("ERNIE missing Spark target logits")?;
    let mut rows = 0usize;
    for part in parts {
        let offset = rows.checked_mul(first.stride).and_then(|n| n.checked_mul(4)).context("ERNIE logits offset")?;
        ensure!(part.rows > 0 && part.stream == first.stream && part.vocab == first.vocab && part.stride == first.stride
            && part.greedy.is_none() && part.ptr == first.ptr.wrapping_byte_add(offset), "ERNIE split head view mismatch");
        rows = rows.checked_add(part.rows).context("ERNIE combined head rows")?;
    }
    Ok(DeviceLogits { rows, ..first })
}

fn member_logits(
    heads: &[super::request::HeadRows],
    logits: Option<DeviceLogits>,
) -> Vec<(usize, DeviceLogits)> {
    let Some(logits) = logits else {
        return Vec::new();
    };
    let mut offset = 0;
    heads
        .iter()
        .map(|head| {
            let rows = head.rows.len();
            let member = DeviceLogits {
                ptr: logits.ptr.wrapping_byte_add(offset * logits.stride * 4),
                rows,
                ..logits
            };
            offset += rows;
            (head.sequence, member)
        })
        .collect()
}

/// Completely resident TP1 on the shared scheduler. Each admitted ordinary
/// slot holds one unit; a successful commit releases it. The exclusive
/// device lease stays held until the whole submission has drained. No expert
/// ticket can be produced in this all-local route inventory.
struct LocalPrefill<'e, 'w, 'a, 'p, 'x> {
    executor: &'e RankExecutor<'w, 'a>,
    slots: Vec<Option<(usize, ActiveUnit<'e, 'w, 'a, 'static>)>>,
    experts: &'e mut crate::shared::experts::rtx::exl3::Exl3Tp2<'x>,
    submission: &'e mut PrefillSubmission<'p>,
    consume: &'e mut dyn FnMut(&[(usize, DeviceLogits)]) -> Result<()>,
    first_dense: usize,
}

/// Begin a unit: claim it, install it in its free slot, and only then run its
/// first fallible device work. A unit that fails or panics while starting is
/// already owned by the submission's slot table, so the submission's terminal
/// guard (cancel and quiesce) runs before that unit's Drop drains the lane.
/// `claim` queues no device work and returns no owner when it fails.
fn install_then<T>(slots: &mut [Option<(usize, T)>], unit: &Unit, claim: impl FnOnce() -> Result<T>,
    start: impl FnOnce(&mut T) -> Result<()>) -> Result<()> {
    let slot = slots.get_mut(unit.slot).context("ERNIE prefill slot exceeds admitted inventory")?;
    ensure!(slot.is_none(), "ERNIE prefill slot is busy");
    let (_, owner) = slot.insert((unit.index, claim()?));
    start(owner)
}

/// The unit that owns `unit.slot`, by identity: a slot never serves another unit.
fn slot_unit<'s, T>(slots: &'s mut [Option<(usize, T)>], unit: &Unit) -> Result<&'s mut T> {
    match slots.get_mut(unit.slot).context("ERNIE prefill slot exceeds admitted inventory")? {
        Some((index, active)) if *index == unit.index => Ok(active),
        _ => anyhow::bail!("ERNIE prefill slot ownership"),
    }
}

impl PrefillHooks for LocalPrefill<'_, '_, '_, '_, '_> {
    type Ticket = std::convert::Infallible;

    fn route(&self, _: usize) -> FfnRoute {
        FfnRoute::Local
    }

    fn begin_unit(&mut self, unit: &Unit) -> Result<()> {
        let input = self.submission.unit_input(unit)?;
        let executor = self.executor;
        install_then(&mut self.slots, unit, || executor.claim(unit.slot, UnitData::Owned(input)), |active| active.embed())
    }

    fn attention(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        // SAFETY: the enclosing submission requires admitted initialized
        // cache state, and the shared schedule orders causal predecessors.
        unsafe { slot_unit(&mut self.slots, unit)?.attention(layer) }
    }

    fn local_ffn(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        let active = slot_unit(&mut self.slots, unit)?;
        if layer < self.first_dense {
            active.dense(layer)
        } else {
            active.local_routed(layer, self.experts)
        }
    }

    fn send_experts(&mut self, _: usize, _: &Unit) -> Result<Self::Ticket> {
        anyhow::bail!("ERNIE resident prefill has no Spark route")
    }

    fn land_experts(&mut self, _: usize, _: &Unit, ticket: Self::Ticket) -> Result<()> {
        match ticket {}
    }

    fn end_unit(&mut self, unit: &Unit) -> Result<()> {
        slot_unit(&mut self.slots, unit)?.expect(Stage::Head)
    }

    fn commit_unit(&mut self, unit: &Unit) -> Result<()> {
        // End and Commit can be separated by other units: project the shared
        // head in commit order and consume it before the next unit can.
        let active = slot_unit(&mut self.slots, unit)?;
        active.head()?;
        let members = active.complete_members()?;
        (self.consume)(&members)?;
        self.submission.complete_unit(unit)?;
        self.slots[unit.slot] = None;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #482: a ContextSplit BMS section uploads one physical slot plane per parity bank: each
    /// row at its page's parity bank's local slot (pool unit `u` holds local unit `u / 2`) and
    /// `-1` in the other plane, so each of the owner's two writer launches writes and stages a
    /// row exactly once. Padded rows write neither bank; the write slots stay global.
    #[test]
    fn context_split_bms_slot_planes_route_rows_to_their_parity_bank() -> Result<()> {
        let slots = [4 * 256 + 10, 7 * 256 + 3, 7 * 256 + 255, 0, -1];
        let staging = [2, 2, 5, 1, -1];
        let planes = super::super::mla::slot_planes(&slots, &staging, true, true)?;
        assert_eq!(planes.iter().map(|(name, _)| *name).collect::<Vec<_>>(), ["slots", "bms_slots", "staging_slots"]);
        let physical = planes[1].1.chunks(8).map(|w| i64::from_ne_bytes(w.try_into().unwrap())).collect::<Vec<_>>();
        assert_eq!(physical, [2 * 256 + 10, -1, -1, 0, -1, /* rank 1 */ -1, 3 * 256 + 3, 3 * 256 + 255, -1, -1]);
        for row in 0..4 {
            assert_eq!((physical[row] >= 0) as u8 + (physical[5 + row] >= 0) as u8, 1, "row {row} in one bank");
        }
        let words = |bytes: &[u8]| bytes.chunks(4).map(|w| i32::from_ne_bytes(w.try_into().unwrap())).collect::<Vec<_>>();
        assert_eq!((words(&planes[0].1), words(&planes[2].1)), (slots.to_vec(), staging.to_vec()));
        // Without ContextSplit one plane of global slots, as before; without BMS no writer planes.
        let whole = super::super::mla::slot_planes(&slots, &staging, true, false)?;
        assert_eq!(whole[1].1.chunks(8).map(|w| i64::from_ne_bytes(w.try_into().unwrap())).collect::<Vec<_>>(),
            slots.map(i64::from));
        assert_eq!(super::super::mla::slot_planes(&slots, &staging, false, true)?.len(), 1);
        Ok(())
    }

    /// A graphed decode step uploads the BMS open-page writer's slots with its own (#418): its
    /// captured `mla_pre` writes each row's record at `bms_slots` and stages it at
    /// `staging_slots`, and only the eager `AttentionUnit::upload` refreshed them before, so a
    /// graphed step wrote at the previous eager launch's slots. Padded rows write nothing.
    #[test]
    fn graphed_step_uploads_the_bms_writer_slots() -> Result<()> {
        use super::super::cache::{HcaBatch, MlaBatch, Placement};
        use cuteafd_loader_ernie55_flash::{families::ernie55_flash::execution::BMS_H2D_PLANES, families::ernie55_flash::kv::HCA_SOURCE_PAGE};
        let mut pool = cuteafd_engine::prefix::RefPagePool::new(4, HCA_SOURCE_PAGE);
        let units = pool.alloc(1)?;
        let mut placement = Placement { units: units.clone(), slot: 2, len: 60, state_len: 60, pending: false };
        let tokens = vec![7u32; 3];
        let batch = HcaBatch::for_decode(&[(&mut placement, &tokens)], &pool, 4, 1)?;
        let mla = MlaBatch::from_hca(&batch, 4, 4096)?;
        let step = PreparedStep::from_mla(&UnitInput { spec: false, tokens, batch, heads: Vec::new() }, 8, mla)?;
        let base = units[0] as i32 * HCA_SOURCE_PAGE as i32 + 60;
        let slots = [base, base + 1, base + 2, -1, -1, -1, -1, -1];
        let words = |bytes: &[u8]| bytes.chunks(4).map(|w| i32::from_ne_bytes(w.try_into().unwrap())).collect::<Vec<_>>();
        let planes = step.slot_planes(true, false)?;
        let names = planes.iter().map(|(name, _)| *name).collect::<Vec<_>>();
        assert_eq!(names, ["slots", "bms_slots", "staging_slots"]);
        assert_eq!(names[1..], *BMS_H2D_PLANES, "every BMS plane the section reserves");
        assert_eq!(words(&planes[0].1), slots);
        let physical = planes[1].1.chunks(8).map(|w| i64::from_ne_bytes(w.try_into().unwrap())).collect::<Vec<_>>();
        assert_eq!(physical, slots.map(i64::from));
        assert_eq!(words(&planes[2].1), [2, 2, 2, -1, -1, -1, -1, -1]);
        // Without BMS pages the step uploads its write slots alone, as before.
        let plain = step.slot_planes(false, false)?;
        assert_eq!((plain.len(), plain[0].0, words(&plain[0].1)), (1, "slots", slots.to_vec()));
        Ok(())
    }
    #[test]
    fn pair_prefix_keeps_the_rank_streams_past_the_experts() {
        // A pair needs weights and kernels the CPU fixture has not: read its drop order.
        let fields = include_str!("executor.rs").split("pub struct PairExecutor<").nth(1).unwrap().split("\n}").next().unwrap();
        let at = |field: &str| fields.find(field).unwrap_or_else(|| panic!("{field} in {fields}"));
        assert!(at("\n    ranks: ") < at("\n    experts: ") && at("\n    experts: ") < at("\n    prefix: "));
    }
    #[test]
    fn transformed_batch_read_is_ordered_before_head_reuse_after_consumer_error() -> Result<()> {
        use crate::shared::memory::{Tag, device::Allocation};
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.queued_experts(&library)?;
        for physical in [&[1][..], &[1, 0][..]] {
            let streams = physical.iter().map(|&id| Stream::new(Device { library: &library, id }))
                .collect::<Result<Vec<_>>>()?;
            let stream = &streams[0];
            let device = stream.device;
            for rows in [1, 64] {
                let vocab = 3;
                let bytes = rows * vocab * size_of::<f32>();
                let plane = Allocation::new(device, bytes, Tag::workspace("test/ernie-head"))?;
                let saved = Allocation::new(device, bytes, Tag::workspace("test/ernie-consumer"))?;
                let initial = (0..rows * vocab).flat_map(|i| (i as f32).to_ne_bytes()).collect::<Vec<_>>();
                let next = (0..rows * vocab).flat_map(|i| (-(i as f32) - 1.).to_ne_bytes()).collect::<Vec<_>>();
                let view = transformed_view(plane.buffer, rows, vocab, stream)?;
                assert_eq!((view.ptr, view.rows, view.stride, view.stream),
                    (plane.buffer.ptr.cast_const(), rows, vocab, stream.raw));
                if streams.len() == 2 {
                    assert!(transformed_view(plane.buffer, rows, vocab, &streams[1]).is_err());
                }
                let src = Buffer { ptr: view.ptr.cast_mut(), ..plane.buffer };
                // SAFETY: all host and device owners live through the final drain on the producing stream.
                device.run(|| unsafe {
                    library.copy_h2d_async(plane.buffer, &initial, stream.raw)?;
                    let consumer = || -> Result<()> {
                        library.copy_d2d_async(saved.buffer, src, bytes, view.stream)?;
                        anyhow::bail!("later consumer enqueue failed")
                    };
                    assert!(consumer().is_err());
                    library.copy_h2d_async(plane.buffer, &next, stream.raw)?;
                    stream.drain()
                })?;
                let mut landed = vec![0; bytes];
                stream.copy_d2h(&mut landed, saved.buffer)?;
                assert_eq!(landed, initial);
                stream.copy_d2h(&mut landed, plane.buffer)?;
                assert_eq!(landed, next);
            }
        }
        Ok(())
    }

    /// Unset, `auto` and `off` keep the pre-live launches: in each graphed
    /// decode body every resident dispatch, local landing and TP1 head is
    /// the tail of a `run_section_then`, which captures it with its section
    /// unless live buckets are active (the fake-DSO trace in graphs.rs).
    #[test]
    fn graphed_decode_tails_only_run_through_run_section_then() {
        fn method<'s>(source: &'s str, signature: &str) -> &'s str {
            source.split_once(signature).unwrap().1.split("\n    }\n").next().unwrap()
        }
        fn calls<'s>(body: &'s str, call: &str) -> Vec<&'s str> {
            body.match_indices(call).map(|(at, needle)| {
                let open = at + needle.len() - 1;
                let mut depth = 0usize;
                let close = body[open..].char_indices().find_map(|(i, c)| {
                    match c { '(' => depth += 1, ')' => { depth -= 1; if depth == 0 { return Some(open + i); } } _ => {} }
                    None
                }).expect("balanced call");
                &body[at..=close]
            }).collect()
        }
        let executor = include_str!("executor.rs").split("\n#[cfg(test)]").next().unwrap();
        let spark = include_str!("executor/spark.rs").split("\n#[cfg(test)]").next().unwrap();
        for (body, tails, sections) in [
            (method(executor, "unsafe fn execute_local_unit_graphed("), &["enqueue_resident(", "land_local("][..], 2),
            (method(executor, "unsafe fn execute_resident_graphed("), &["enqueue_resident_half("][..], 2),
            (method(spark, "unsafe fn unit_graphed("), &["finish_local_routed("][..], 3),
            (method(executor, "unsafe fn finish_tail_tp1("), &["head_project(", "head_finish("][..], 1),
        ] {
            let wrapped = calls(body, "run_section_then(");
            assert_eq!(wrapped.len(), sections);
            for tail in tails {
                let inside: usize = wrapped.iter().map(|call| call.matches(tail).count()).sum();
                assert!(inside == sections && body.matches(tail).count() == inside, "{tail} outside run_section_then");
            }
        }
        // Rank meets cover dev's bucket extent in every mode: exact sections
        // read the padded rows they sum.
        let pair = method(executor, "unsafe fn execute_resident_graphed(");
        let meets = calls(pair, "self.meet.sum(");
        assert_eq!(meets.len(), 6);
        assert!(meets.iter().all(|meet| meet.contains(", bucket_rows * ")), "{meets:?}");
        assert!(!executor.contains("eager_rows") && !spark.contains("eager_rows"));
        // No target section runs outside a graph: only `live` sections bind the header.
        let run = method(executor, "unsafe fn run_target_section(");
        assert!(!run.contains("return work(") && run.matches("self.graphs.run(key, ").count() == 2, "{run}");
        assert!(run.contains("if !self.graphs.live_active() || !key.section.live() {"), "{run}");
    }

    #[test]
    fn ordinary_stage_order_requires_each_routed_landing_before_next_attention() -> Result<()> {
        let cfg = Ernie55FlashConfig::from_hf(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json"
        ))?)?;
        let plan = stages(&cfg);
        assert_eq!(plan[..2], [Stage::Attention(0), Stage::Dense(0)]);
        for layer in 1..cfg.layers {
            let at = 2 + (layer - 1) * 3;
            assert_eq!(
                plan[at..at + 3],
                [
                    Stage::Attention(layer),
                    Stage::Route(layer),
                    Stage::Land(layer)
                ]
            );
        }
        assert_eq!(plan.last(), Some(&Stage::Head));
        // Pure schedule fixture: no expert owner is created or exercised.
        use crate::shared::prefill_pipeline::{Step, prefill_schedule, sequence_units};
        let routes = prefill_routes(&cfg, &vec![FfnRoute::Local; cfg.layers - cfg.first_dense])?;
        let units = sequence_units(64, 64, 1, cfg.layers)?;
        let scheduled = prefill_schedule(&routes, &units, 1)?;
        let mut expected = vec![Step::Begin { unit: 0 }];
        for layer in 0..cfg.layers {
            expected.extend([
                Step::Attention { layer, unit: 0 },
                Step::Local { layer, unit: 0 },
            ]);
        }
        expected.extend([Step::End { unit: 0 }, Step::Commit { unit: 0 }]);
        assert_eq!(scheduled, expected);
        Ok(())
    }
}

#[cfg(test)]
mod a00;
