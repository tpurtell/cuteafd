//! Private RTX target execution over packed units with one alternating two-slot exchange.
use super::{
    backend::VERIFY_ROWS_PER_SEQUENCE,
    live_rows,
    batch::{decode_stride_ladder, Tables},
    bms::PreparedStep,
    graphs::{decode_step_keys, Graphs, Key, Pair},
    prefix::Prefix,
    programs::{RankPrograms, Twin},
    rank::{Rank, RankBms},
    storage::{Cache, CacheLayout},
    weights::Weights,
    workspace::Workspace,
};
use crate::shared::prefill_pipeline::{self, FfnRoute, PrefillHooks, Unit, UnitSegment};
use crate::shared::{
    bms_kernels::{bind_seals, PreparedProgramSealer, SealOwner, SealPrograms},
    bms_seal::{BmsPageSealer, BmsSeal},
    decode_graph::{self, census::LaunchCoverage, device::Cycle},
    memory::{
        device::{Allocation, Device, Stream},
        receipts::{Census, Inventory},
    },
    peer_split::{
        self, PeerExchange, RankDevice, TerminalOwner, TerminalPeerError, TerminalState, DIRECT,
    },
    prefix::view,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::memory_layout::{Category, Tag};
use cuteafd_ffi::{peer_exchange::PeerPlane, programs::Programs, CuteafdDeviceBuffer as B};
use cuteafd_loader_lfm3::{families::lfm3::bms_admission::CandidateAdmission, families::lfm3::bms_admission::RequestShape, families::lfm3::cache::KvFormats, families::lfm3::Config};
use cuteafd_loader_placement::{placement::planner::CoordinatorDevices, placement::planner::Lifetime, placement::planner::PhaseOrder, plan::Checkpoint};
use cuteafd_loader_lfm3::families::lfm3::REDUCE_SLOTS;
use std::{cell::Cell, ops::Range, rc::Rc};

pub struct Capacity {
    pub pages: usize,
    pub sequences: usize,
    pub marks: usize,
    /// Bytes of the drafter's rings at the end of every mark, or none.
    pub mark_rings: usize,
    pub rows: usize,
    pub head_rows: usize,
    pub context: usize,
}

/// Fixed 64 KiB-aligned sub-region layout partitioning `sidecar_va["lfm3"]` into weights,
/// KV/conv/SWA/marks, workspace (incl. RoPE + constant planes), and FP32 logits so sidecar
/// virtual addresses NEVER move across evict/wake cycles (`0` graph recaptures).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElasticArenaSlices {
    pub weights: Range<usize>,
    pub kv_paged: Range<usize>,
    pub kv_live: Range<usize>,
    pub kv_marks: Option<Range<usize>>,
    pub workspace: Range<usize>,
    pub logits: Range<usize>,
    pub active_weights_bytes: u64,
    pub active_kv_bytes: u64,
    pub active_workspace_bytes: u64,
    pub slot_bytes: usize,
}

impl ElasticArenaSlices {
    const SLICE_ALIGN: usize = 64 << 10; // 64 KiB (satisfies both 256 B & 64 KiB arena alignment)

    pub fn compute(
        weights_bytes: usize,
        kv_paged_bytes: usize,
        kv_live_bytes: usize,
        kv_marks_bytes: usize,
        workspace_bytes: usize,
        logits_bytes: usize,
        slab_bytes: usize,
    ) -> Result<Self> {
        ensure!(
            slab_bytes >= cuteafd_engine::elastic::MIN_SLAB_BYTES
                && slab_bytes % cuteafd_engine::elastic::MIN_SLAB_BYTES == 0,
            "LFM3 elastic slab_bytes ({slab_bytes}) must be a positive multiple of 16 MiB"
        );
        ensure!(
            weights_bytes > 0 && kv_paged_bytes > 0 && kv_live_bytes > 0 && workspace_bytes > 0 && logits_bytes > 0,
            "LFM3 elastic arena sub-region must be non-empty"
        );
        let align = |v: usize| -> Result<usize> {
            v.checked_add(Self::SLICE_ALIGN - 1)
                .map(|n| n & !(Self::SLICE_ALIGN - 1))
                .context("LFM3 elastic slice alignment overflow")
        };
        let mut cursor = 0usize;
        let take = |cursor: &mut usize, len: usize| -> Result<Range<usize>> {
            let start = align(*cursor)?;
            let end = start
                .checked_add(len)
                .context("LFM3 elastic arena extent overflow")?;
            *cursor = end;
            Ok(start..end)
        };
        let weights = take(&mut cursor, weights_bytes)?;
        let kv_start = align(cursor)?;
        let kv_paged = take(&mut cursor, kv_paged_bytes)?;
        let kv_live = take(&mut cursor, kv_live_bytes)?;
        let kv_marks = (kv_marks_bytes > 0)
            .then(|| take(&mut cursor, kv_marks_bytes))
            .transpose()?;
        let kv_end = cursor;
        let ws_start = align(cursor)?;
        let workspace = take(&mut cursor, workspace_bytes)?;
        let logits = take(&mut cursor, logits_bytes)?;
        let ws_end = cursor;
        let slot_bytes = ws_end
            .checked_add(slab_bytes - 1)
            .map(|n| (n / slab_bytes) * slab_bytes)
            .context("LFM3 elastic slot_bytes rounding overflow")?;
        // Include tiny inter-slice alignment padding inside each bucket so
        // active_weights + active_kv + active_workspace + slab_rounding_slack == slot_bytes cleanly!
        let active_weights_bytes = kv_start as u64;
        let active_kv_bytes = (ws_start - kv_start) as u64;
        let active_workspace_bytes = (ws_end - ws_start) as u64;
        ensure!(
            active_weights_bytes + active_kv_bytes + active_workspace_bytes <= slot_bytes as u64
                && kv_end <= ws_start,
            "LFM3 elastic arena accounting invariant mismatch"
        );
        Ok(Self {
            weights,
            kv_paged,
            kv_live,
            kv_marks,
            workspace,
            logits,
            active_weights_bytes,
            active_kv_bytes,
            active_workspace_bytes,
            slot_bytes,
        })
    }
}

/// TP2 partial-sum receive slots, alternating per reduction. Before a rank
/// pushes into the peer's slot S again, it has waited for the peer's push of
/// slot 1 - S, which the peer queued after its add read slot S. No reverse
/// DIRECT barrier is needed between consecutive reductions.
#[derive(Default)]
struct ReduceSlots(Cell<usize>);

impl ReduceSlots {
    fn next(&self) -> usize {
        let slot = self.0.get();
        self.0.set((slot + 1) % cuteafd_loader_lfm3::families::lfm3::REDUCE_SLOTS);
        slot
    }
    /// The slot the next reduction uses: a full decode step's starting parity.
    fn start(&self) -> usize {
        self.0.get()
    }
    /// Advance past one whole step's `reductions`, once per step on the host.
    fn advance(&self, reductions: usize) {
        self.0.set((self.0.get() + reductions) % REDUCE_SLOTS);
    }
}

/// One phase of a full TP2 decode step on every rank, or on one rank while
/// recording that rank's executable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Embedding partial into `delta`.
    Embed,
    /// Operator partial; `prev_ffn` folds the previous FFN sum into its norm.
    Operator { layer: usize, prev_ffn: bool },
    /// FFN partial over the operator sum.
    Ffn(usize),
    /// Push `delta` into the peer's `slot`, wait for the peer's, then add
    /// (into `hidden` for the embedding, else into `norm`).
    Reduce { slot: usize, embedding: bool },
    /// The last layer's finish and this rank's vocabulary stripe.
    Head(usize),
    /// Both stripes into the lead's gathered `plane`, then the lead's widen.
    Gather(usize),
}

/// The whole-step schedule of `layers` layers from reduce slot `start`, in
/// the shared unit schedule's order (begin, then attention and FFN per
/// layer) with one reduction after each partial: the embedding plus two per
/// layer, alternating slots. Its head publishes into plane `start`.
fn full_step(layers: usize, start: usize) -> Vec<Phase> {
    let mut slots = (0..).map(|k| (start + k) % REDUCE_SLOTS);
    let mut reduce = |embedding| Phase::Reduce { slot: slots.next().expect("slots"), embedding };
    let mut phases = vec![Phase::Embed, reduce(true)];
    for layer in 0..layers {
        phases.extend([
            Phase::Operator { layer, prev_ffn: layer > 0 },
            reduce(false),
            Phase::Ffn(layer),
            reduce(false),
        ]);
    }
    phases.extend([Phase::Head(layers - 1), Phase::Gather(start)]);
    phases
}

fn reductions(phases: &[Phase]) -> usize {
    phases.iter().filter(|p| matches!(p, Phase::Reduce { .. })).count()
}

/// Byte range of gathered-logit plane `plane` for `rows` head rows inside the
/// lead's `GATHER_PLANES` x `head_rows` arena (`gathered_logit_bytes`).
fn gather_plane_range(head_rows: usize, plane: usize, rows: usize) -> Result<Range<usize>> {
    ensure!(
        plane < cuteafd_loader_lfm3::families::lfm3::GATHER_PLANES && rows > 0 && rows <= head_rows,
        "LFM3 gathered plane {plane} of {rows} rows is outside the admitted planes"
    );
    let row = 128000 * 2;
    let plane_bytes = head_rows.checked_mul(row).context("LFM3 gathered plane overflow")?;
    let start = plane.checked_mul(plane_bytes).context("LFM3 gathered plane overflow")?;
    Ok(start..start + rows * row)
}

/// Decode/verify reductions (and short eager prefill reductions) use the SM
/// peer-copy path through the admitted head-row capacity. Wider prefill uses
/// the sender's copy engine on the same rank stream.
fn decode_lane_bytes(head_rows: usize, rows: usize) -> Result<usize> {
    ensure!(head_rows > 0 && head_rows <= rows, "invalid LFM3 decode peer extent");
    head_rows.checked_mul(4096).context("LFM3 decode peer extent overflow")
}

/// Terminal retirement is idempotent, but a failed publication/drain is never
/// retried as if the queues were idle.
fn retire(
    terminal: &Cell<TerminalState>,
    owners: &[&dyn TerminalOwner],
    drain: impl FnOnce() -> Result<()>,
) -> Result<()> {
    match terminal.get() {
        TerminalState::Drained => return Ok(()),
        TerminalState::Active => terminal.set(TerminalState::Aborting),
        state => return Err(TerminalPeerError::Closed(state).into()),
    }
    let result = peer_split::terminal_sequence(owners, || Ok(()), drain);
    terminal.set(if result.is_ok() {
        TerminalState::Drained
    } else {
        TerminalState::Retained
    });
    result
}

/// Rows of a full decode/verify step whose head covers every bucket row in
/// order. Only such a step runs as one whole-step executable: prefill-shaped,
/// sliced or reordered heads keep the ordered eager path. Live metadata is
/// uploaded; the graph key binds only rows and the table stride.
fn full_step_rows(
    tables: &Tables,
    rows: usize,
    head: &Range<usize>,
    head_live: usize,
    capacity: usize,
    head_capacity: usize,
) -> Option<usize> {
    (tables.decode
        && rows > 0
        && rows == tables.positions.len()
        && rows <= capacity
        && rows <= head_capacity
        && *head == (0..rows)
        && head_live == rows)
        .then_some(rows)
}

/// GPU-owning resources held by [`Engine`], wrapped in `ManuallyDrop` so
/// `Engine::drop` can quarantine every buffer, rank stream, and graph bank
/// whenever teardown drain cannot be proved under `FatalDrainPolicy::FaultEngine`
/// (including during panic unwind).
pub struct EngineResources<'a> {
    graphs: Option<Graphs<'a>>,
    sealer: Option<PreparedProgramSealer<'a>>,
    exchange: Option<PeerExchange<'a>>,
    reduce_slots: ReduceSlots,
    gathered: Option<Allocation<'a>>,
    /// A full TP2 decode step published its head without the reverse
    /// acknowledgement (its successor's reductions order plane reuse). The
    /// next standalone head, which has no such reduction, acknowledges first.
    head_ack: Cell<bool>,
    logits: Allocation<'a>,
    pub graph_coverage: LaunchCoverage,
    /// Zero-waste `*d_live_rows` bucketed decode (`live_rows::resolve`): every
    /// rank bound its `_live` twins and graphed decode steps pad to the
    /// shared ladder.
    live: bool,
    full_kv: cuteafd_core::GqaRowServingLayout,
    pub ranks: Vec<Rank<'a>>,
}

pub struct Engine<'a> {
    // Engine Drop publishes aborts and drains before Graphs Drop or any
    // exchange, stream, or buffer retirement.
    terminal: Cell<TerminalState>,
    resources: std::mem::ManuallyDrop<EngineResources<'a>>,
}

impl<'a> std::ops::Deref for Engine<'a> {
    type Target = EngineResources<'a>;
    fn deref(&self) -> &Self::Target {
        &self.resources
    }
}

/// Bound private native roles, held across the post-module/pre-weight
/// memory sample and candidate admission. Not a public startup route.
pub(super) struct BmsCandidateRoles<'a> {
    ranks: Vec<(Device<'a>, RankPrograms<Twin<'a>>, SealPrograms<'a>)>,
    formats: KvFormats,
    rows: usize,
    context: usize,
    pub scratch: usize,
}

impl<'a> BmsCandidateRoles<'a> {
    pub(super) fn bind(
        programs: &Programs<'a>, devices: &[i32], formats: KvFormats,
        rows: usize, context: usize,
    ) -> Result<Self> {
        let world = devices.len();
        ensure!(matches!(world, 1 | 2) && (world == 1 || devices[0] != devices[1]),
            "LFM3 private BMS candidate requires distinct RTX ranks");
        let layout = cuteafd_ffi::lfm3::BmsFullLayout::new(formats.full, world)?;
        let owner = SealOwner::Rows {
            layout: formats.full.bms_layout().context("missing BMS format")?,
            kv_heads: 4 / world, k_dim: 128, v_dim: 128,
        };
        ensure!(owner.channels() == layout.channels, "LFM3 BMS owner channels differ");
        let library = programs.library();
        if world == 2 {
            ensure!(peer_split::probed_device(library, devices[0], Some(devices[1]))?
                == Some(devices[1]), "LFM3 private BMS TP2 requires native P2P");
        }
        let mut ranks = Vec::with_capacity(world);
        let mut scratch = 0;
        for &id in devices {
            let gpu = library.cuda_device_info(id)?;
            ensure!(gpu.cuda_available != 0 && gpu.integrated == 0
                && (gpu.compute_capability_major, gpu.compute_capability_minor) == (12, 0),
                "LFM3 private BMS candidate requires discrete SM120 RTX");
            let device = Device { library, id };
            let (forward, bytes) = device.run(|| RankPrograms::load_bms_candidate(
                programs, world, formats, rows, context))?;
            let seals = bind_seals(device, programs, &format!("lfm3_tp{world}"),
                formats.full.program_suffix(), owner)?;
            scratch = scratch.max(bytes);
            if world == 2 {
                device.run(|| {
                    library.peer_exchange_initialize()?;
                    library.peer_abort_initialize()?;
                    if cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics() {
                        library.peer_diagnostic_initialize()?;
                    }
                    Ok(())
                })?;
            }
            ranks.push((device, forward, seals));
        }
        Ok(Self { ranks, formats, rows, context, scratch })
    }
}

impl<'a> Engine<'a> {
    pub fn open(
        programs: &Programs<'a>,
        checkpoint: &Checkpoint,
        devices: &[i32],
        formats: KvFormats,
        cap: &Capacity,
        live: bool,
    ) -> Result<Self> {
        let world = devices.len();
        ensure!(
            matches!(world, 1 | 2) && (world == 1 || devices[0] != devices[1]),
            "LFM3 requires one or two distinct RTX devices"
        );
        let is_bms = formats.full.bms_layout().is_some();
        ensure!(
            !live || !is_bms,
            "LFM3 BMS does not support zero-waste live decode graph buckets"
        );
        super::validate_bms_decode_rows(formats.full, Some(u32::try_from(cap.head_rows)?))?;
        let library = programs.library();
        let cfg = Config::parse(checkpoint)?;
        ensure!(
            cap.context <= cfg.max_position_embeddings
                && cap.rows > 0
                && cap.sequences > 0
                && cap.sequences <= i32::MAX as usize,
            "invalid LFM3 admitted capacities"
        );
        ensure!(
            !live || live_rows::ineligible(cap.rows, cap.head_rows).is_empty(),
            "LFM3 bucketed decode needs one full-attention group per step"
        );
        decode_lane_bytes(cap.head_rows, cap.rows)?;
        // reduce_receive_sizes is also the shared admission extent; validate
        // the multiplication before constructing its two receive slots.
        cap.rows.checked_mul(4096).context("LFM3 receive extent overflow")?;
        for &id in devices {
            let gpu = library.cuda_device_info(id)?;
            ensure!(
                gpu.cuda_available != 0
                    && gpu.integrated == 0
                    && (gpu.compute_capability_major, gpu.compute_capability_minor) == (12, 0),
                "LFM3 requires discrete SM120 RTX on every rank"
            );
        }
        if world == 2 {
            ensure!(
                crate::shared::peer_split::probed_device(library, devices[0], Some(devices[1]))?
                    == Some(devices[1]),
                "LFM3 balanced TP2 requires native P2P"
            );
        }
        let mut ranks = Vec::with_capacity(world);
        let mut rank_sealers = Vec::with_capacity(if is_bms { world } else { 0 });
        for (index, &id) in devices.iter().enumerate() {
            let device = Device { library, id };
            let (kernels, scratch) = device.run(|| {
                let (kernels, scratch) = RankPrograms::load(programs, world, formats, cap.rows, cap.context)?;
                if live {
                    kernels.bind_live(programs, world, formats)?;
                }
                Ok((kernels, scratch))
            })?;
            let layout =
                CacheLayout::new(&cfg, formats, world, cap.rows, cap.pages, cap.sequences)?
                    .with_mark_rings(cap.mark_rings)?;
            let stream = Rc::new(Stream::new(device)?);
            let cache = Rc::new(Cache::new(device, layout, cap.marks)?);
            let weights = Weights::load(device, checkpoint, index, world, &stream)?.target(&cfg)?;
            let work = Workspace::new(
                &stream,
                index,
                world,
                cap.rows,
                cap.context,
                cap.head_rows,
                formats,
                scratch,
            )?;
            if let Some(plan) = &cache.layout.bms {
                let seal_programs = plan.bind_seals(device, programs, formats.full, world)?;
                // SAFETY: engine owns rank allocations/streams and its terminal path drains
                // before their retirement.
                let rank_sealer = unsafe { cache.rank_sealer(&stream, seal_programs)? };
                rank_sealers.push(rank_sealer);
            }
            let rank = Rank {
                stream,
                cache,
                work,
                weights,
                programs: kernels,
                index,
                spec: None,
            };
            rank.validate_full_attention_scratch()?;
            rank.initialize_rope(&cfg)?;
            ranks.push(rank);
        }
        let sealer = if is_bms {
            let prepared = PreparedProgramSealer::new(rank_sealers)?;
            let mut mirrors = Vec::with_capacity(ranks.len() * 2);
            for rank in &ranks {
                mirrors.extend(rank.cache.seal_mirror_backings(&rank.stream)?);
            }
            super::storage::validate_seal_backings(
                &mirrors,
                &cuteafd_ffi::memory_ledger::allocations(),
            )?;
            Some(prepared)
        } else {
            None
        };
        Self::finish_open(ranks, cap, live, formats.full, sealer)
    }

    /// Open a single-GPU elastic VMM LFM3 sidecar engine bound to fixed offsets inside the
    /// permanently VA-invariant `sidecar_va` buffer (`0 B` physical VRAM while `Cold`).
    ///
    /// Performs ZERO GPU memory reads/writes to `sidecar_va` while `Cold`; callers MUST stream
    /// weights and invoke [`Self::reinit_persistent_state`] under `LaunchGate(Waking)` before
    /// promoting the sidecar to `Resident`.
    #[allow(clippy::too_many_arguments)]
    pub fn open_elastic_cold(
        programs: &Programs<'a>,
        checkpoint: &Checkpoint,
        device_id: i32,
        formats: KvFormats,
        cap: &Capacity,
        sidecar_va: B,
        slices: &ElasticArenaSlices,
        weights_layout: cuteafd_loader_placement::serving_capacity::WeightArenaLayout,
    ) -> Result<Self> {
        ensure!(
            formats.full.bms_layout().is_none(),
            "LFM3 elastic VMM sidecar requires non-BMS full KV format"
        );
        ensure!(
            sidecar_va.device_id == device_id
                && !sidecar_va.ptr.is_null()
                && sidecar_va.bytes >= slices.slot_bytes,
            "LFM3 elastic sidecar_va buffer mismatch (device={}, bytes={}, need={})",
            sidecar_va.device_id,
            sidecar_va.bytes,
            slices.slot_bytes
        );
        let library = programs.library();
        let cfg = Config::parse(checkpoint)?;
        let device = Device {
            library,
            id: device_id,
        };
        let (kernels, scratch) = device.run(|| {
            RankPrograms::load(programs, 1, formats, cap.rows, cap.context)
        })?;
        let cache_layout = CacheLayout::new(&cfg, formats, 1, cap.rows, cap.pages, cap.sequences)?;
        let ws_layout = cuteafd_loader_lfm3::families::lfm3::workspace::workspace_layout(
            0,
            1,
            cap.rows,
            cap.context,
            cap.head_rows,
            formats,
            scratch,
        )?;
        // SAFETY: `sidecar_va` is a permanently invariant VMM reservation owned by the primary
        // `Qwen4ElasticVmmState` / `NativeElasticVmmPool`, which joins this worker thread (dropping
        // this `Engine` and every `Rc<Allocation>` view derived from `va_root`) before Step 5 of
        // `deterministic_bounded_shutdown` destroys the pool; all GPU accesses occur strictly under
        // generation-bound `LaunchGate` guards while mapped and are drained/fenced before unmap.
        let va_root = Rc::new(unsafe { Allocation::borrowed_external(device, sidecar_va)? });
        let view_slice = |r: &Range<usize>| -> Result<Rc<Allocation<'a>>> {
            Ok(Rc::new(Allocation::view(&va_root, r.start, r.len())?))
        };
        let stream = Rc::new(Stream::new(device)?);
        let weights = Weights::from_external_backing(
            device,
            view_slice(&slices.weights)?,
            weights_layout,
        )?
        .target(&cfg)?;
        let cache = Rc::new(Cache::from_external_backings(
            cache_layout,
            view_slice(&slices.kv_paged)?,
            view_slice(&slices.kv_live)?,
            slices.kv_marks.as_ref().map(view_slice).transpose()?,
            cap.marks,
        )?);
        let work = Workspace::from_external_backing(
            &stream,
            view_slice(&slices.workspace)?,
            1,
            cap.rows,
            cap.context,
            cap.head_rows,
            ws_layout,
            false, // Cold: do NOT touch unmapped sidecar_va until Waking!
        )?;
        let rank = Rank {
            stream,
            cache,
            work,
            weights,
            programs: kernels,
            index: 0,
            spec: None,
        };
        rank.validate_full_attention_scratch()?;
        let logits = Allocation::view(&va_root, slices.logits.start, slices.logits.len())?;
        Ok(Self {
            terminal: Cell::new(TerminalState::Active),
            resources: std::mem::ManuallyDrop::new(EngineResources {
                graphs: None,
                sealer: None,
                exchange: None,
                reduce_slots: ReduceSlots::default(),
                gathered: None,
                head_ack: Cell::new(false),
                logits,
                graph_coverage: LaunchCoverage::new(),
                live: false,
                full_kv: formats.full,
                ranks: vec![rank],
            }),
        })
    }

    /// Reinitialize every persistent constant plane (`workspace.rs:154-166` `ids` zero +
    /// `probabilities` `1.0f32`, `rank.rs:319-340` `global_cos/sin` & `sliding_cos/sin` RoPE
    /// tables) AND zero sidecar KV/conv/SWA/marks buffers on rank 0's stream.
    ///
    /// MUST be called under `LaunchGate(Waking)` and drained before `Waking -> Resident`!
    pub fn reinit_persistent_state(&self, cfg: &Config) -> Result<()> {
        for rank in &self.ranks {
            rank.work.init_constants(&rank.stream)?;
            rank.initialize_rope(cfg)?;
            rank.cache.zero_buffers_async(&rank.stream)?;
        }
        Ok(())
    }

    /// Private eager rank construction after actual BMS modules have been
    /// bound and their post-module device samples passed to the solver.
    /// Public Engine::open and the shared serving scheduler cannot call it.
    pub(super) fn open_bms_admitted(
        roles: BmsCandidateRoles<'a>,
        checkpoint: &Checkpoint,
        cap: &Capacity,
        shape: RequestShape,
        admission: &CandidateAdmission,
        plan: &cuteafd_loader_placement::placement::planner::ResolvedPlan,
    ) -> Result<(Self, Vec<SealPrograms<'a>>)> {
        let BmsCandidateRoles { ranks: bound, formats, rows, context, scratch } = roles;
        let world = bound.len();
        ensure!(rows == cap.rows && context == cap.context
            && shape.pages == cap.pages && shape.slots == cap.sequences
            && shape.mark_slots == cap.marks && shape.rows == cap.rows
            && shape.head_rows == cap.head_rows && shape.context == context
            && admission.ranks.len() == world
            && usize::try_from(plan.pool_tokens)? == cap.pages.checked_mul(64)
                .context("LFM3 BMS admitted pool overflow")?,
            "LFM3 BMS role extent differs from actual solved admission");
        // Do not even begin allocating if a claimed owner differs from the
        // exact plan that charged each of the candidate rank backings.
        for rank in &admission.ranks {
            rank.verify_plan(&plan.facts.allocations)?;
        }
        let cfg = Config::parse(checkpoint)?;
        let mut ranks = Vec::with_capacity(world);
        let mut seals = Vec::with_capacity(world);
        for (index, (device, kernels, sealer)) in bound.into_iter().enumerate() {
            let layout = CacheLayout::new_bms_candidate(
                &cfg, formats, world, index, shape, admission)?;
            let stream = Rc::new(Stream::new(device)?);
            let cache = Rc::new(Cache::new(device, layout, cap.marks)?);
            let weights = Weights::load(device, checkpoint, index, world, &stream)?.target(&cfg)?;
            let work = Workspace::new_bms_candidate(
                &stream, index, world, shape, formats, scratch, &admission.ranks[index],
            )?;
            let rank = Rank { stream, cache, work, weights, programs: kernels, index, spec: None };
            rank.validate_full_attention_scratch()?;
            {
                // A partial RoPE initialization must drain before any
                // candidate rank owners can be released on an error.
                let mut fence = rank.stream.cancellation_guard("LFM3 BMS candidate RoPE");
                rank.initialize_rope(&cfg)?;
                rank.stream.drain()?;
                fence.complete = true;
            }
            ranks.push(rank);
            seals.push(sealer);
        }
        Ok((Self::from_bms_candidate_ranks(ranks, cap, shape, admission, roles.formats.full)?, seals))
    }

    /// Assemble an explicitly prepared BMS candidate from already-bound,
    /// admitted and retained rank owners. This is not a serving admission
    /// path: the caller supplies the private rank allocations and owner plan.
    /// No public Engine::open or graph route calls this constructor.
    pub(super) fn from_bms_candidate_ranks(
        ranks: Vec<Rank<'a>>,
        cap: &Capacity,
        shape: RequestShape,
        admission: &CandidateAdmission,
        full_kv: cuteafd_core::GqaRowServingLayout,
    ) -> Result<Self> {
        let world = ranks.len();
        ensure!(
            matches!(world, 1 | 2)
                && admission.ranks.len() == world
                && shape.prefill_waves == 1
                && shape.pages == cap.pages
                && shape.slots == cap.sequences
                && shape.mark_slots == cap.marks
                && shape.rows == cap.rows
                && shape.head_rows == cap.head_rows
                && shape.context == cap.context,
            "LFM3 BMS candidate ranks differ from admitted shape"
        );
        let library = ranks[0].stream.device.library;
        for (index, (rank, expected)) in ranks.iter().zip(&admission.ranks).enumerate() {
            let layout = &rank.cache.layout;
            let plan = layout
                .bms
                .as_ref()
                .context("LFM3 candidate rank lacks BMS layout")?;
            let buffers = rank
                .cache
                .bms
                .as_ref()
                .context("LFM3 candidate rank lacks BMS allocations")?;
            let device = &rank.stream.device;
            ensure!(
                rank.index == index
                    && std::ptr::eq(library, device.library)
                    && rank.programs.bms_full == Some(expected.full.layout)
                    && plan.full_layout() == expected.full.layout
                    && plan.staging() == expected.full.staging
                    && plan.launch_rows == expected.launch
                    && plan.seal_list == expected.seals
                    && rank.weights.blocks.len() == layout.layers.len()
                    && rank
                        .weights
                        .blocks
                        .iter()
                        .zip(&layout.layers)
                        .all(|(b, p)| matches!(
                            (&b.operator, p),
                            (
                                super::weights::Operator::Conv { .. },
                                super::storage::Plane::Conv { .. }
                            ) | (
                                super::weights::Operator::Gqa { sliding: true, .. },
                                super::storage::Plane::Sliding { .. }
                            ) | (
                                super::weights::Operator::Gqa { sliding: false, .. },
                                super::storage::Plane::Paged { .. }
                            )
                        ))
                    && layout.identity == admission.identity
                    && layout.pages == cap.pages
                    && layout.slots == cap.sequences
                    && layout.page_bytes == expected.full.page_bytes
                    && layout.active == expected.active
                    && layout.mark_bytes == expected.mark_bytes
                    && rank.cache.mark_slots == cap.marks
                    && rank.work.capacity == cap.rows
                    && rank.work.context == cap.context
                    && rank.work.head_rows == cap.head_rows
                    && rank.work.kv_heads == 4 / world
                    && rank.work.heads == 16 / world
                    && rank.work.matches_candidate(expected),
                "LFM3 BMS rank differs from admitted owners"
            );
            let requested = |name: &str| -> Result<usize> {
                Ok(usize::try_from(
                    expected
                        .owners
                        .iter()
                        .find(|c| c.after.id == format!("lfm3.r{index}.{name}"))
                        .with_context(|| format!("missing LFM3 BMS admitted owner {name}"))?
                        .after
                        .bytes,
                )?)
            };
            ensure!(
                rank.cache.paged.buffer.bytes == requested("full")?
                    && rank.cache.live.buffer.bytes == requested("active")?
                    && rank.cache.marks.as_ref().map_or(0, |a| a.buffer.bytes)
                        == if cap.marks == 0 {
                            0
                        } else {
                            requested("marks")?
                        }
                    && buffers.staging.buffer.bytes == requested("bms_staging")?
                    && buffers.launch_rows.buffer.bytes == requested("bms_launch_rows")?
                    && buffers.seal_list.buffer.bytes == requested("bms_seal_list")?,
                "LFM3 BMS retained physical buffer request mismatch"
            );
            let gpu = library.cuda_device_info(device.id)?;
            ensure!(
                gpu.cuda_available != 0
                    && gpu.integrated == 0
                    && (gpu.compute_capability_major, gpu.compute_capability_minor) == (12, 0),
                "LFM3 private BMS candidate requires discrete SM120"
            );
            rank.validate_full_attention_scratch()?;
        }
        if world == 2 {
            let [a, b] = [ranks[0].stream.device.id, ranks[1].stream.device.id];
            ensure!(
                a != b && crate::shared::peer_split::probed_device(library, a, Some(b))? == Some(b),
                "LFM3 private BMS TP2 requires native P2P"
            );
        }
        Self::finish_open(ranks, cap, false, full_kv, None)
    }

    fn finish_open(
        ranks: Vec<Rank<'a>>,
        cap: &Capacity,
        live: bool,
        full_kv: cuteafd_core::GqaRowServingLayout,
        sealer: Option<PreparedProgramSealer<'a>>,
    ) -> Result<Self> {
        cap.rows
            .checked_mul(4096)
            .context("LFM3 receive extent overflow")?;
        let world = ranks.len();
        let device = ranks[0].stream.device;
        let library = device.library;
        let decode_lane_bytes = decode_lane_bytes(cap.head_rows, cap.rows)?;
        let exchange = if world == 2 {
            let rank = |i: usize| RankDevice {
                device: ranks[i].stream.device.id,
                stream: ranks[i].stream.raw,
            };
            Some(device.run(|| {
                // Alternating two-slot exchange removes the per-reduce DIRECT reverse barrier.
                PeerExchange::new_abortable_sized(
                    library,
                    [rank(0), rank(1)],
                    &cuteafd_loader_lfm3::families::lfm3::reduce_receive_sizes(cap.rows),
                    decode_lane_bytes,
                )
            })?)
        } else {
            None
        };
        let bytes = cap
            .head_rows
            .checked_mul(128000)
            .context("LFM3 logit capacity overflow")?;
        let gathered = (world == 2)
            .then(|| -> Result<_> {
                let bytes = cuteafd_loader_lfm3::families::lfm3::gathered_logit_bytes(cap.head_rows, 128000)
                    .context("LFM3 gathered logit extent overflow")?;
                Allocation::new(device, bytes, Tag::workspace("lfm3/gathered-logits"))
            })
            .transpose()?;
        let logits = Allocation::new(device, bytes * 4, Tag::workspace("lfm3/f32-logits"))?;
        Ok(Self {
            terminal: Cell::new(TerminalState::Active),
            resources: std::mem::ManuallyDrop::new(EngineResources {
                graphs: None,
                sealer,
                exchange,
                reduce_slots: ReduceSlots::default(),
                gathered,
                head_ack: Cell::new(false),
                logits,
                graph_coverage: LaunchCoverage::new(),
                live,
                full_kv,
                ranks,
            }),
        })
    }

    pub fn prefix(&self) -> Result<Prefix<'a>> {
        Prefix::new(
            self.ranks.iter().map(|r| Rc::clone(&r.cache)).collect(),
            self.ranks
                .iter()
                .map(|r| vec![Rc::clone(&r.stream)])
                .collect(),
            self.ranks[0].spec.as_ref().map(|spec| Rc::clone(&spec.drafter)),
        )
    }

    pub fn mode_label(&self) -> &'static str {
        if self.exchange.is_some() {
            "heads"
        } else {
            "single"
        }
    }

    /// Loads the admitted drafter beside the target of one card, on the target's stream. From then on every decode
    /// step records its convolutions and taps its rows; `live`: its steps are bucketed.
    pub fn attach_drafter(
        &mut self,
        programs: &'a Programs<'a>,
        admitted: &cuteafd_loader_lfm3::families::lfm3::draft::Drafter,
        live: bool,
    ) -> Result<()> {
        ensure!(
            self.ranks.len() == 1 && self.ranks[0].spec.is_none(),
            "{}",
            cuteafd_loader_lfm3::families::lfm3::draft::ONE_CARD
        );
        ensure!(!self.bms() && self.graphs.is_none(), "the LFM3 drafter loads before decode graphs, and not over BMS pages");
        let rank = &self.ranks[0];
        let conv: Vec<bool> = rank
            .weights
            .blocks
            .iter()
            .map(|block| matches!(block.operator, super::weights::Operator::Conv { .. }))
            .collect();
        let spec = super::draft::Speculation::load(
            programs,
            &rank.stream,
            admitted,
            rank.weights.embed.buffer,
            &conv,
            rank.work.head_rows,
            rank.cache.layout.slots,
            live,
        )?;
        self.resources.ranks[0].spec = Some(spec);
        Ok(())
    }

    /// Record every retained weight, workspace, KV, peer-exchange, and logit owner.
    pub fn inventory(&self, device_ids: &[i32]) -> Result<Census> {
        let devices = CoordinatorDevices::new(device_ids)?;
        let mut weights = Inventory::new(
            devices,
            "lfm3.weights",
            Lifetime::RESIDENT,
            Category::Weights,
            "LFM3 target weights",
        );
        let mut retained = Inventory::new(
            devices,
            "lfm3.retained",
            Lifetime::RESIDENT,
            Category::Workspace,
            "LFM3 retained owners",
        );
        for rank in &self.ranks {
            rank.weights.inventory(&mut weights, rank.index)?;
            rank.work.inventory(&mut retained, rank.index)?;
            rank.cache.inventory(&mut retained, rank.index)?;
        }
        self.logits.inventory(&mut retained, "lfm3.r0.f32-logits")?;
        let spec = self.ranks[0].spec.as_ref();
        if let Some(spec) = spec {
            spec.inventory(&mut retained)?;
        }
        if let Some(gathered) = &self.gathered {
            gathered.inventory(&mut retained, "lfm3.r0.gathered-logits")?;
        }
        if let Some(x) = &self.exchange {
            for (rank, name, buf) in x.allocation_buffers() {
                retained.device(&format!("lfm3.r{rank}.{name}"), buf)?;
            }
        }
        let mut census = Census::default();
        census.owners(weights.receipts);
        census.owners(retained.receipts);
        if let Some(spec) = spec {
            census.owners(spec.receipts(devices)?);
        }
        census.normalize(PhaseOrder::TARGET_THEN_DRAFT)?;
        Ok(census)
    }

    fn reduce(&self, rows: usize, embedding: bool) -> Result<()> {
        let Some(x) = self.exchange.as_ref() else {
            return Ok(());
        };
        let slot = self.reduce_slots.next();
        // Both SM push/signal and the wide copy-engine path are submitted on
        // the sender's rank stream. Its next delta write follows the copy on
        // that same stream, and receive-slot reuse is ordered by ReduceSlots.
        for rank in &self.ranks {
            self.reduce_push(x, rank, slot, rows)?;
        }
        for rank in &self.ranks {
            self.reduce_join(x, rank, slot, rows, embedding)?;
        }
        Ok(())
    }

    /// `rank`'s partial into the peer's receive `slot`.
    fn reduce_push(&self, x: &PeerExchange<'a>, rank: &Rank<'a>, slot: usize, rows: usize) -> Result<()> {
        x.push(rank.index, slot, rank.work.delta.ptr, rows * 2048 * 2)
    }

    /// `rank` waits for the peer's partial in `slot` and adds its own.
    fn reduce_join(
        &self,
        x: &PeerExchange<'a>,
        rank: &Rank<'a>,
        slot: usize,
        rows: usize,
        embedding: bool,
    ) -> Result<()> {
        x.wait(rank.index, slot)?;
        let out = if embedding { rank.work.hidden } else { rank.work.norm };
        x.add(rank.index, rank.work.delta.ptr, x.recv(rank.index, slot)?, out.ptr, rows * 2048)
    }

    pub fn require_live(&self) -> Result<()> {
        if self.terminal.get() != TerminalState::Active {
            return Err(TerminalPeerError::Closed(self.terminal.get()).into());
        }
        if let Some(x) = &self.exchange {
            x.require_live()?;
        }
        Ok(())
    }

    fn shutdown(&self) -> Result<()> {
        let owners: Vec<&dyn TerminalOwner> =
            self.exchange.iter().map(|x| x as &dyn TerminalOwner).collect();
        // Engine-owned compute and metadata copies are on the retained rank
        // streams. PrefixCopies/host-cache readers retain their own backing
        // and are retired by their independent owners. No engine-owned links
        // need quiescing. Failed abort publication skips blocked rank drains.
        retire(&self.terminal, &owners, || self.drain_ranks())
    }

    pub(super) fn execute<T>(&self, work: impl FnOnce() -> Result<T>) -> Result<T> {
        crate::shared::experts::rtx::pair::submit(
            || self.require_live(),
            || {
                // Primary uses AbortProcess; in-process sidecar uses FaultEngine
                // (faulting only this sidecar without aborting the process).
                if !decode_graph::fatal_drain_checked(self.shutdown(), "LFM3 submission shutdown") {
                    anyhow::bail!("LFM3 sidecar submission shutdown drain failed");
                }
                Ok(())
            },
            work,
        )
    }

    /// The rows a graphed decode step of `rows` live rows runs (`live_rows::step_rows`).
    pub fn step_rows(&self, rows: usize, decode_rows: usize) -> usize {
        live_rows::step_rows(rows, decode_rows, self.live)
    }

    pub fn bms(&self) -> bool {
        self.sealer.is_some()
    }

    pub fn full_kv_layout(&self) -> cuteafd_core::GqaRowServingLayout {
        self.full_kv
    }

    pub fn graphs_enabled(&self) -> bool {
        self.graphs.is_some()
    }

    pub fn enable_graphs(
        &mut self,
        policy: &[cuteafd_loader_placement::placement::graph_reserve::Resolved],
    ) -> Result<()> {
        let graphs = Graphs::new(&self.resources.ranks, policy)?;
        self.resources.graphs = graphs;
        Ok(())
    }

    /// Run one side-effect-free 1-token eager decode step (all slot indices `-1`)
    /// and drain every rank so all native kernels, logit-widen paths, and
    /// library workspaces settle before readiness — including when decode graphs
    /// (`--sidecar-lfm3-decode-graphs=false`) or `GRAPH_PREWARM=off` skip graph
    /// capture.
    pub fn warm_eager_step(&self) -> Result<()> {
        let warm_tables = Tables {
            decode: true,
            positions: vec![-1],
            full_slots: vec![-1],
            ring_slots: vec![-1],
            state_slots: vec![-1],
            first: vec![0],
            step_slots: vec![-1],
            pages: vec![0],
            table_stride: 0,
        };
        let _ = self.verify_and_head_with(
            &warm_tables,
            &[0],
            &[],
            None,
            false,
            0..1,
            1,
            "decode",
            1,
            1,
        )?;
        self.drain()
    }

    /// Capture every decode graph serving can replay at startup when `GRAPH_PREWARM=on`:
    /// [`prewarm_geometries`] for this pool, admitted context and `decode_rows`.
    /// Under `GRAPH_PREWARM=off`, `sites::startup(false)` returns `None`, skipping startup capture
    /// cleanly so first-touch lazy runtime capture handles live traffic.
    pub fn prewarm_graphs(&self, decode_rows: usize) -> Result<()> {
        let single = self.ranks[0].spec.as_ref().map_or(VERIFY_ROWS_PER_SEQUENCE, |spec| spec.block());
        self.prewarm_with_verify_limit(decode_rows, single)
    }

    // The golden width sweep also verifies an entire continuation as one
    // sequence, so it needs the stride-zero keys beyond the serving limit.
    pub(super) fn prewarm_with_verify_limit(&self, decode_rows: usize, single: usize) -> Result<()> {
        let Some(graphs) = self.graphs.as_ref() else {
            return Ok(());
        };
        if decode_rows == 0 {
            return Ok(());
        }
        // TP2 pairs span both ranks: they always prewarm and are sealed at
        // readiness, even under `GRAPH_PREWARM=off`.
        let Some(_startup) = decode_graph::sites::startup(graphs.spanning()) else {
            return Ok(());
        };
        let lead = &self.ranks[0];
        let make_tables = |bucket: usize, stride: usize| Tables {
            decode: true,
            positions: vec![-1; bucket],
            full_slots: vec![-1; bucket],
            ring_slots: vec![-1; bucket],
            state_slots: vec![-1; bucket],
            first: (0..bucket as i32).collect(),
            step_slots: vec![-1; bucket],
            pages: vec![0; if stride == 0 { 1 } else { bucket * stride }],
            table_stride: stride,
        };
        // Pass 0 runs once eagerly so modules and cuBLAS workspaces settle before capture.
        self.warm_eager_step()?;

        // With a drafter one request alone runs steps of up to a block of rows: they are captured here, not on
        // their first use.
        let plan = prewarm_geometries(
            decode_rows,
            single,
            lead.cache.layout.pages,
            lead.work.context,
            self.live,
        );
        let keys = plan
            .iter()
            .flat_map(|&(rows, stride)| decode_step_keys(self.ranks.len(), rows, stride))
            .collect::<std::collections::HashSet<_>>()
            .len();
        tracing::info!(
            geometries = plan.len(),
            keys_per_rank = keys,
            live = self.live,
            "LFM3 decode graph prewarm"
        );
        // Each TP2 whole step flips the starting parity: consecutive steps of
        // one geometry capture (or replay) both of its parity keys.
        let parities = decode_step_keys(self.ranks.len(), 1, 0).len();
        graphs.warm(|| {
            for &(bucket, stride) in &plan {
                let tables = make_tables(bucket, stride);
                let zeros = vec![0u32; bucket];
                for _ in 0..parities {
                    let _ = self.verify_and_head_with(
                        &tables,
                        &zeros,
                        &[],
                        Some(Cycle::Decode),
                        true,
                        0..bucket,
                        bucket,
                        "decode",
                        1,
                        bucket,
                    )?;
                }
            }
            Ok(())
        })?;
        self.drain()
    }

    /// One ungraphed unit of at most `capacity` rows: every caller chunks to it.
    pub fn forward(&self, tables: &Tables, tokens: &[u32], segments: &[UnitSegment]) -> Result<()> {
        let _step = self
            .graph_coverage
            .step("prefill", segments.len().max(1), tokens.len());
        self.execute(|| self.forward_inner(tables, tokens, segments))
    }

    /// A callback may submit copies or token selection on the head stream.
    /// An outer error anywhere in the pass retires both ranks together.
    pub(super) fn packed_prefill(
        &self,
        tables: &Tables,
        tokens: &[u32],
        segments: &[UnitSegment],
        live: usize,
        mut consume: impl FnMut(usize, B) -> crate::shared::prefill_packing::MemberOutcome,
    ) -> Result<Vec<Result<()>>> {
        let _step = self.graph_coverage.step("prefill", segments.len().max(1), tokens.len());
        self.execute(|| {
            self.forward_inner(tables, tokens, segments)?;
            crate::shared::prefill_packing::finish_members(
                segments.len(),
                |i| {
                    let end = segments[i].rows.end;
                    self.head_inner(end - 1..end, live)
                },
                &mut consume,
            )
        })
    }

    /// Execute forward and terminal vocabulary head together inside one graph cycle.
    /// A full TP1 decode step is one executable: target, last finish, head and widen
    /// (a bucketed step widens after it, at its live count); TP2 replays a pair.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_and_head(
        &self,
        tables: &Tables,
        tokens: &[u32],
        segments: &[UnitSegment],
        head_rows: Range<usize>,
        head_live: usize,
        cycle: Option<Cycle>,
        phase: &'static str,
        requests: usize,
        live_tokens: usize,
        speculative: bool,
    ) -> Result<B> {
        ensure!(!speculative || self.ranks[0].spec.is_some(), "LFM3 has no drafter to verify");
        let _step = self.graph_coverage.step(phase, requests, live_tokens);
        let out = self.verify_and_head_with(
            tables,
            tokens,
            segments,
            cycle,
            false,
            head_rows,
            head_live,
            phase,
            requests,
            live_tokens,
        )?;
        if !speculative {
            // A plain step keeps all of its rows.
            self.commit_conv(None)?;
        }
        Ok(out)
    }

    /// Shifts the rows `kept` names of the last decode step (`None`: all of them) into the conv histories. Without a
    /// drafter the step wrote its histories itself and this does nothing.
    pub fn commit_conv(&self, kept: Option<&[super::draft::Recorded]>) -> Result<()> {
        let lead = &self.ranks[0];
        let Some(spec) = &lead.spec else { return Ok(()) };
        self.execute(|| spec.commit(&lead.stream, kept, |layer| lead.cache.layer(layer)))
    }

    /// Runs prefill `unit` with the drafter's taps `taps` of its rows. Without a drafter it runs `unit`.
    pub fn tapped<T>(
        &self,
        taps: impl FnOnce() -> Vec<super::draft::TapSpan>,
        unit: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        match &self.ranks[0].spec {
            Some(spec) => spec.during(false, taps(), unit),
            None => unit(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_and_head_with(
        &self,
        tables: &Tables,
        tokens: &[u32],
        segments: &[UnitSegment],
        cycle: Option<Cycle>,
        prewarm: bool,
        head_rows: Range<usize>,
        head_live: usize,
        _phase: &'static str,
        _requests: usize,
        live_tokens: usize,
    ) -> Result<B> {
        let mode = self.mode_label();
        let layers = self.ranks[0].weights.blocks.len();
        ensure!(layers > 0, "LFM3 model has no blocks");
        let Some(spec) = &self.ranks[0].spec else {
            return self.decode_step_inner(tables, tokens, segments, cycle, prewarm, head_rows, head_live, live_tokens, mode, layers);
        };
        // With a drafter every decode step taps all its rows at their own index and records its convolutions; the
        // graph of a step holds both.
        let rows = tokens.len();
        let taps = vec![super::draft::TapSpan { first: 0, rows, to: 0 }];
        let out = spec.during(true, taps, || {
            self.decode_step_inner(tables, tokens, segments, cycle, prewarm, head_rows, head_live, live_tokens, mode, layers)
        })?;
        spec.record(super::draft::step_members(&tables.state_slots, &tables.first)?, rows)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_step_inner(
        &self,
        tables: &Tables,
        tokens: &[u32],
        segments: &[UnitSegment],
        cycle: Option<Cycle>,
        prewarm: bool,
        head_rows: Range<usize>,
        head_live: usize,
        live_tokens: usize,
        mode: &'static str,
        layers: usize,
    ) -> Result<B> {
        self.execute(|| {
            let lead = &self.ranks[0];
            let full = full_step_rows(
                tables,
                tokens.len(),
                &head_rows,
                head_live,
                lead.work.capacity,
                lead.work.head_rows,
            );
            let Some(((bank, cycle), rows)) = self.graphs.as_ref().zip(cycle).zip(full) else {
                self.forward_inner(tables, tokens, segments)?;
                return self.head_inner(head_rows, head_live);
            };
            // A bucketed step reads its live count on device from each rank's
            // header, ordered after the tables on the rank stream; every launch
            // of either branch runs its `_live` twin under the scope.
            let header = self
                .live
                .then(|| cuteafd_ffi::DecodeStepHeader::new(live_tokens, rows, false))
                .transpose()?;
            // Uploads stay outside capture; every body reads the stable device tables.
            let live = header.as_ref().map(|_| live_tokens);
            let _live = live_rows::upload_then_scope(live, || {
                for r in &self.ranks {
                    r.work.upload(&r.stream, tables, tokens)?;
                    if r.work.bms_staging_slots.is_some() {
                        r.work.upload_bms_slots(&r.stream, &tables.state_slots, r.cache.layout.slots)?;
                    }
                    if let Some(header) = &header {
                        r.work.upload_header(&r.stream, header)?;
                    }
                }
                Ok(())
            })?;
            let out = view(self.logits.buffer, 0, rows * 128000 * 4)?;
            let coverage = (&self.graph_coverage, mode, "decode_step");
            let Some(x) = self.exchange.as_ref() else {
                let unit = step_unit(segments, rows, layers);
                // One body for first-touch eager, capture and every fallback: no
                // upload, nested graph or host-state change; one last finish and,
                // unless bucketed, the widen.
                let body = || {
                    self.run_single_unit(tables, &unit, true)?;
                    let logits = lead.finish_block_and_logits(layers - 1, rows, lead.work.delta)?;
                    match live {
                        Some(_) => Ok(()),
                        None => self.widen(lead, logits, out, rows),
                    }
                };
                let key = Key::decode_step(rows, tables.table_stride, 0);
                bank.cycle(&self.ranks, cycle, || bank.run(0, &lead.stream, key, prewarm, coverage, body))?;
                if let Some(live) = live {
                    self.live_widen(lead, live, rows, out)?;
                }
                // A replay skips the host body: the retained F32 view is written on
                // the lead stream either way.
                return Ok(out);
            };
            // The host binds the starting parity once per whole step: both rank
            // executables bake the same alternating slots and gathered plane.
            let start = self.reduce_slots.start();
            let phases = full_step(layers, start);
            let key = Key::decode_step(rows, tables.table_stride, start);
            bank.cycle(&self.ranks, cycle, || {
                let pair = bank.run_pair(&self.ranks, key, prewarm, coverage, |rank| {
                    self.run_phases(x, &phases, Some(rank), tables, rows, out)
                })?;
                if pair == Pair::Eager {
                    // Never half a pair: both ranks run the same step eagerly together.
                    self.run_phases(x, &phases, None, tables, rows, out)?;
                }
                Ok(())
            })?;
            self.reduce_slots.advance(reductions(&phases));
            // The next step's reductions order the reuse of this step's plane.
            self.head_ack.set(true);
            Ok(out)
        })
    }

    /// Queue `phases` on every rank (`only == None`, each reduction pushed by
    /// both ranks before either waits) or on rank `only` alone, recording its
    /// executable. Per rank, both issue the identical sequence of launches.
    fn run_phases(
        &self,
        x: &PeerExchange<'a>,
        phases: &[Phase],
        only: Option<usize>,
        tables: &Tables,
        rows: usize,
        out: B,
    ) -> Result<()> {
        let ranks = match only {
            Some(rank) => std::slice::from_ref(self.ranks.get(rank).context("LFM3 rank")?),
            None => &self.ranks[..],
        };
        ensure!(tables.positions.len() == rows, "LFM3 whole step rows differ from its tables");
        for &phase in phases {
            match phase {
                Phase::Embed => {
                    for r in ranks {
                        r.embed(rows, r.work.delta)?;
                    }
                }
                Phase::Operator { layer, prev_ffn } => {
                    for r in ranks {
                        r.operator_partial(layer, tables, prev_ffn.then_some(r.work.norm))?;
                    }
                }
                Phase::Ffn(layer) => {
                    for r in ranks {
                        r.ffn_partial(layer, rows, r.work.norm)?;
                    }
                }
                Phase::Reduce { slot, embedding } => {
                    for r in ranks {
                        self.reduce_push(x, r, slot, rows)?;
                    }
                    for r in ranks {
                        self.reduce_join(x, r, slot, rows, embedding)?;
                    }
                }
                Phase::Head(last) => {
                    for r in ranks {
                        r.finish_block_and_logits(last, rows, r.work.norm)?;
                    }
                }
                Phase::Gather(plane) => {
                    let plane = self.gather_plane(plane, rows)?;
                    for r in ranks {
                        self.gather_send(x, r, rows, plane)?;
                    }
                    if ranks.iter().any(|r| r.index == 0) {
                        self.gather_widen(x, rows, plane, out)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// The upload refuses more rows than the admitted unit `capacity`.
    fn forward_inner(&self, tables: &Tables, tokens: &[u32], segments: &[UnitSegment]) -> Result<()> {
        if self.ranks.iter().any(|r| r.programs.bms_full.is_some()) {
            ensure!(
                tables.decode,
                "LFM3 BMS prefill must run through forward_bms_prefill with its prepared sealer"
            );
        }
        let layers = self.ranks[0].weights.blocks.len();
        ensure!(
            tokens.len() == tables.positions.len() && !tokens.is_empty(),
            "LFM3 token/table length mismatch"
        );
        for r in &self.ranks {
            r.work.upload(&r.stream, tables, tokens)?;
            if r.work.bms_staging_slots.is_some() {
                r.work.upload_bms_slots(&r.stream, &tables.state_slots, r.cache.layout.slots)?;
            }
        }
        let unit = step_unit(segments, tokens.len(), layers);
        // Only `verify_and_head_with` graphs, and only a whole decode step.
        self.run_single_unit(tables, &unit, false)
    }

    /// One eager BMS prefill unit with its prepared per-layer before/after page seals.
    pub(super) fn forward_bms_prefill(
        &self,
        prepared: &PreparedStep<'_>,
        tokens: &[u32],
        segments: &[UnitSegment],
    ) -> Result<()> {
        let sealer = self
            .sealer
            .as_ref()
            .context("LFM3 BMS prefill requires a bound sealer")?;
        let prefill_seals = prepared
            .prefill_seals()
            .context("LFM3 BMS prefill missing prefill seal plan")?;
        let tables = prepared.tables();
        let rows = tables.positions.len();
        let layers = self.ranks[0].weights.blocks.len();
        ensure!(
            rows > 0 && rows == tokens.len() && layers > 0,
            "LFM3 BMS prefill token/table length mismatch"
        );
        for rank in &self.ranks {
            rank.work.validate_bms_uploads(
                &rank.stream,
                tables,
                tokens,
                prepared.staging_slots(),
                rank.cache.layout.slots,
            )?;
        }
        let plan = sealer.plan_prefill(&[prefill_seals])?;
        let _step = self
            .graph_coverage
            .step("prefill", segments.len().max(1), rows);
        self.execute(|| {
            let scope = sealer.issue(plan)?;
            let members = (0..self.ranks.len())
                .map(|rank| scope.rank_member(rank, 0))
                .collect::<Result<Vec<_>>>()?;
            for rank in &self.ranks {
                rank.work.upload(&rank.stream, tables, tokens)?;
                rank.work.upload_bms_slots(
                    &rank.stream,
                    prepared.staging_slots(),
                    rank.cache.layout.slots,
                )?;
            }
            for rank in &self.ranks {
                rank.embed(
                    rows,
                    if self.exchange.is_some() {
                        rank.work.delta
                    } else {
                        rank.work.hidden
                    },
                )?;
            }
            self.reduce(rows, true)?;
            let sum = |rank: &Rank<'_>| {
                if self.exchange.is_some() {
                    rank.work.norm
                } else {
                    rank.work.delta
                }
            };
            for layer in 0..layers {
                for (index, rank) in self.ranks.iter().enumerate() {
                    rank.operator_partial_bms(
                        layer,
                        tables,
                        (layer > 0).then_some(sum(rank)),
                        prepared,
                        &members[index],
                    )?;
                }
                self.reduce(rows, false)?;
                for rank in &self.ranks {
                    rank.ffn_partial(layer, rows, sum(rank))?;
                }
                self.reduce(rows, false)?;
            }
            for rank in &self.ranks {
                rank.finish_block(layers - 1, rows, sum(rank))?;
            }
            drop(members);
            scope.finish()?;
            Ok(())
        })
    }

    /// Seal every BMS page completed by a committed decode/score step.
    pub fn seal_commit(&self, seals: &[BmsSeal]) -> Result<()> {
        let sealer = self
            .sealer
            .as_ref()
            .context("LFM3 BMS commit without bound sealer")?;
        let plan = sealer.plan_commit(seals)?;
        self.execute(|| {
            let scope = sealer.issue(plan)?;
            scope.seal_commit()?;
            scope.finish()
        })
    }

    fn run_single_unit(&self, tables: &Tables, unit: &Unit, defer_last_finish: bool) -> Result<()> {
        let mut step = Step { engine: self, tables, defer_last_finish };
        prefill_pipeline::run_prefill_units(&mut step, std::slice::from_ref(unit), 1)
    }

    /// Widen `rows` BF16 vocabulary rows to the lead's F32 logits on its stream.
    fn widen(&self, lead: &Rank<'a>, bf16: B, out: B, rows: usize) -> Result<()> {
        ensure!(
            bf16.bytes >= rows * 128000 * 2 && out.bytes >= rows * 128000 * 4,
            "LFM3 widen exceeds its logit views"
        );
        // SAFETY: both views are retained lead buffers; their producer precedes this widen on the lead stream.
        lead.stream.device.run(|| unsafe {
            lead.stream.device.library.load_widen_bf16_f32(
                bf16.ptr,
                out.ptr,
                rows * 128000,
                lead.stream.raw,
            )
        })
    }

    /// The widen of a bucketed TP1 whole step: its executable holds only `_live`
    /// twins, so the BF16 -> F32 widen follows it on the lead stream at the
    /// step's `live` count instead of the bucket's `rows`.
    fn live_widen(&self, lead: &Rank<'a>, live: usize, rows: usize, out: B) -> Result<()> {
        ensure!(live > 0 && live <= rows, "LFM3 live head rows exceed the bucket");
        let logits = view(lead.work.logits, 0, live * 128000 * 2)?;
        self.widen(lead, logits, out, live)
    }

    /// Run the same first-layer W4A4 program and TP reduction as the full target on reference activations.
    pub(super) fn first_ffn(&self, input: &[u8]) -> Result<Vec<u8>> {
        let lead = &self.ranks[0];
        let rows = input.len() / 4096;
        ensure!(
            rows > 0 && rows <= lead.work.capacity && input.len() == rows * 4096,
            "invalid LFM3 qualification input"
        );
        self.execute(|| {
            // The qualification input uses the existing loader's blocking staging window. Complete
            // queued consumers on both ranks before replacing these shared work views.
            self.drain_ranks()?;
            for r in &self.ranks {
                r.stream
                    .device
                    .run(|| r.stream.device.library.copy_h2d(r.work.norm, input))?;
            }
            for r in &self.ranks {
                r.ffn(&r.weights.blocks[0], rows)?;
            }
            self.reduce(rows, false)?;
            let sum = if self.exchange.is_some() {
                lead.work.norm
            } else {
                lead.work.delta
            };
            let src = view(sum, 0, input.len())?;
            let mut out = vec![0; input.len()];
            // SAFETY: the lead stream joins the partial sums before this bounded, blocking read.
            lead.stream.device.run(|| unsafe {
                lead.stream
                    .device
                    .library
                    .copy_d2h(&mut out, src, lead.stream.raw)
            })?;
            Ok(out)
        })
    }

    pub fn head(&self, rows: Range<usize>, live: usize) -> Result<B> {
        self.execute(|| self.head_inner(rows, live))
    }

    /// A standalone head (prefill, scoring, packed members): TP2 gathers into
    /// plane 0, acknowledged before (when a whole step left its plane
    /// unacknowledged and no reduction follows it) and after its publication.
    fn head_inner(&self, rows: Range<usize>, live: usize) -> Result<B> {
        let lead = &self.ranks[0];
        let count = rows.len();
        let out = view(self.logits.buffer, 0, count * 128000 * 4)?;
        let Some(x) = &self.exchange else {
            let logits = lead.logits(rows, live)?;
            self.widen(lead, logits, out, count)?;
            return Ok(out);
        };
        for rank in &self.ranks {
            rank.logits(rows.clone(), live)?;
        }
        let plane = self.gather_plane(0, count)?;
        if self.head_ack.replace(false) {
            // Rank 1 waits for the last whole step's widen before replacing a plane.
            x.signal(0, DIRECT)?;
            x.wait(1, DIRECT)?;
        }
        for rank in &self.ranks {
            self.gather_send(x, rank, count, plane)?;
        }
        self.gather_widen(x, count, plane, out)?;
        // The next remote head must not replace its stripe before the widening is complete.
        x.signal(0, DIRECT)?;
        x.wait(1, DIRECT)?;
        Ok(out)
    }

    /// The gathered plane `plane` for `rows` head rows.
    fn gather_plane(&self, plane: usize, rows: usize) -> Result<B> {
        let gathered = self.gathered.as_ref().context("LFM3 lacks gathered logits")?;
        let range = gather_plane_range(self.ranks[0].work.head_rows, plane, rows)?;
        view(gathered.buffer, range.start, range.len())
    }

    /// Queue `rank`'s vocabulary stripe into the lead's gathered `plane`: a
    /// local copy on the lead, a DIRECT publication from rank 1.
    fn gather_send(&self, x: &PeerExchange<'a>, rank: &Rank<'a>, rows: usize, plane: B) -> Result<()> {
        let stripe = 64000 * 2;
        let source = view(rank.work.logits, 0, rows * stripe)?;
        let planes = [PeerPlane {
            source: source.ptr,
            destination: plane.ptr.wrapping_byte_add(rank.index * stripe),
            rows: rows as u64,
            row_bytes: stripe as u64,
            source_pitch: stripe as u64,
            destination_pitch: 2 * stripe as u64,
        }];
        if rank.index == 0 {
            // SAFETY: each rank writes a disjoint vocabulary stripe of the lead's retained logit arena.
            rank.stream.device.run(|| unsafe {
                rank.stream
                    .device
                    .library
                    .peer_push_planes(&planes, None, 0, rank.stream.raw)
            })
        } else {
            x.push_planes(rank.index, DIRECT, &planes)
        }
    }

    /// The lead waits for rank 1's stripe, then widens the plane to F32.
    fn gather_widen(&self, x: &PeerExchange<'a>, rows: usize, plane: B, out: B) -> Result<()> {
        x.wait(0, DIRECT)?;
        self.widen(&self.ranks[0], plane, out, rows)
    }

    fn drain_ranks(&self) -> Result<()> {
        for r in &self.ranks {
            r.stream.drain()?
        }
        // Both streams are idle: no full-step plane awaits its reader.
        self.head_ack.set(false);
        Ok(())
    }

    pub fn drain(&self) -> Result<()> {
        if self.terminal.get() == TerminalState::Drained {
            return Ok(());
        }
        // A failed ordinary synchronize also enters the submission retirement
        // path instead of letting the caller release request state first.
        self.execute(|| self.drain_ranks())
    }
}

/// Candidate-only eager runner borrowing its actual admitted engine. The
/// exclusive per-rank BMS owner forbids another writer before this unit's
/// prefill seals or committed decode seals have completed. No graph bank.
pub(super) struct BmsRunner<'e, 'a> {
    engine: &'e Engine<'a>,
    ranks: Vec<RankBms<'e, 'a>>,
    sealer: PreparedProgramSealer<'a>,
}

impl<'e, 'a> BmsRunner<'e, 'a> {
    pub fn new(engine: &'e mut Engine<'a>, seals: Vec<SealPrograms<'a>>) -> Result<Self> {
        let engine: &'e Engine<'a> = &*engine;
        ensure!(
            engine.graphs.is_none()
                && !engine.ranks.is_empty()
                && engine.ranks.len() == seals.len()
                && engine.ranks.iter().all(|r| r.programs.bms_full.is_some()),
            "LFM3 private eager runner needs exactly one BMS sealer per rank and no graph bank"
        );
        let (ranks, sealer) = engine.execute(|| {
            let (ranks, rank_sealers): (Vec<_>, Vec<_>) = engine
                .ranks
                .iter()
                .zip(seals)
                .map(|(rank, programs)| {
                    // SAFETY: engine owns rank allocations/streams and its terminal path drains
                    // before their retirement. The runner has no graph entry and drains every unit.
                    unsafe { rank.prepare_bms_rank(programs) }
                })
                .collect::<Result<Vec<_>>>()?.into_iter().unzip();
            let sealer = PreparedProgramSealer::new(rank_sealers)?;
            // Resolve the two retained mirrors by actual destination and
            // stream, then reconcile their exact addresses against the ledger.
            // Other LFM3 runners may legitimately have the same owner labels.
            let mut mirrors = Vec::with_capacity(ranks.len() * 2);
            for rank in &engine.ranks {
                mirrors.extend(rank.cache.seal_mirror_backings(&rank.stream)?);
            }
            super::storage::validate_seal_backings(&mirrors, &cuteafd_ffi::memory_ledger::allocations())?;
            Ok((ranks, sealer))
        })?;
        Ok(Self { engine, ranks, sealer })
    }

    pub fn engine(&self) -> &Engine<'a> {
        self.engine
    }

    pub fn abort_publication(&self) {
        decode_graph::fatal_drain(self.engine.shutdown(), "LFM3 BMS publication failure");
    }

    /// One prepared page-bounded packed unit, one wave. Existing rank operators,
    /// TP reductions, FFN and terminal block/head math are reused verbatim.
    /// The caller publishes placement frontiers only after this method returns.
    pub fn run_unit(
        &mut self,
        prepared: &PreparedStep<'_>,
        tokens: &[u32],
        head: Option<Range<usize>>,
        committed: &[(i32, usize)],
    ) -> Result<Option<B>> {
        let e = self.engine;
        let rows = prepared.tables().positions.len();
        let live = prepared
            .tables()
            .positions
            .iter()
            .take_while(|&&p| p >= 0)
            .count();
        let layers = e.ranks[0].weights.blocks.len();
        ensure!(
            e.graphs.is_none()
                && rows > 0
                && live > 0
                && rows == tokens.len()
                && e.ranks
                    .iter()
                    .all(|r| rows <= r.work.capacity && r.weights.blocks.len() == layers)
                && layers > 0
                && prepared.tables().positions[live..].iter().all(|&p| p == -1)
                && head.as_ref().is_none_or(|h| !h.is_empty()
                    && h.end <= live
                    && e.ranks.iter().all(|r| h.len() <= r.work.head_rows)),
            "LFM3 private BMS runner requires one admitted packed unit and head range"
        );
        // Validate decode frontiers before any upload/launch as well as at commit.
        prepared.validate_commit(committed)?;
        for rank in &e.ranks {
            rank.work.validate_bms_uploads(&rank.stream, prepared.tables(), tokens,
                prepared.staging_slots(), rank.cache.layout.slots)?;
        }
        // The runner issues exactly one admitted packed unit (rows <= work
        // capacity checked above) and drains before returning. No next unit
        // can interleave its producers. Build every rank's plan on the CPU,
        // before the engine's terminal guard; commit upload occurs only
        // after all eager producers have issued successfully.
        let (prefill_plan, commit_plan) = match (prepared.prefill_seals(), prepared.commit_seals()) {
            (Some(seals), None) => (Some(self.sealer.plan_prefill(&[seals])?), None),
            (None, Some(seals)) => (None, Some(self.sealer.plan_commit(seals)?)),
            _ => anyhow::bail!("invalid LFM3 BMS issue phase"),
        };
        e.execute(|| {
            let scope = prefill_plan.map(|plan| self.sealer.issue(plan)).transpose()?;
            let members = scope.as_ref().map(|scope| (0..e.ranks.len())
                .map(|rank| scope.rank_member(rank, 0)).collect::<Result<Vec<_>>>()).transpose()?;
            let mut steps = self
                .ranks
                .iter_mut()
                .map(|rank| rank.begin(prepared, tokens))
                .collect::<Result<Vec<_>>>()?;
            for rank in &e.ranks {
                rank.embed(
                    rows,
                    if e.exchange.is_some() {
                        rank.work.delta
                    } else {
                        rank.work.hidden
                    },
                )?;
            }
            e.reduce(rows, true)?;
            let sum = |rank: &Rank<'_>| {
                if e.exchange.is_some() {
                    rank.work.norm
                } else {
                    rank.work.delta
                }
            };
            for layer in 0..layers {
                for (index, (rank, step)) in e.ranks.iter().zip(&mut steps).enumerate() {
                    let member = members.as_ref().map(|m| &m[index] as &dyn BmsPageSealer);
                    step.operator_partial(layer, (layer > 0).then_some(sum(rank)), member)?;
                }
                e.reduce(rows, false)?;
                for rank in &e.ranks {
                    rank.ffn_partial(layer, rows, sum(rank))?;
                }
                e.reduce(rows, false)?;
            }
            for rank in &e.ranks {
                rank.finish_block(layers - 1, rows, sum(rank))?;
            }
            let logits = head
                .map(|range| e.head_inner(range, live))
                .transpose()?;
            // All eager target rows have been chosen for commit, and no
            // placement length or prefix publication has occurred yet.
            drop(members);
            if let Some(scope) = scope { scope.finish()?; }
            if let Some(plan) = commit_plan {
                let scope = self.sealer.issue(plan)?;
                scope.seal_commit()?;
                scope.finish()?;
            }
            for step in steps {
                if prepared.is_prefill() {
                    step.finish_prefill()?;
                } else {
                    step.commit_decode(committed)?;
                }
            }
            // Every rank's native seal and model work must finish before the
            // backend publishes the new frontier (or copies a prefix mark).
            e.drain_ranks()?;
            Ok(logits)
        })
    }
}

impl Drop for Engine<'_> {
    fn drop(&mut self) {
        // Runs before Graphs Drop (which synchronizes and clears its banks),
        // including after a panic/partial submission. A successful retirement
        // is idempotent; primary aborts on unproved drain while sidecar faults
        // via FatalDrainPolicy::FaultEngine and quarantines every GPU buffer,
        // rank stream, and graph bank rather than dropping `self.resources`.
        let drained = self.shutdown();
        // SAFETY: called once in Drop with no further access to `self.resources`.
        unsafe {
            decode_graph::drop_or_quarantine(&mut self.resources, drained, "LFM3 engine teardown");
        }
    }
}

/// Every `(padded rows, table stride)` a graphed decode step can run, ascending.
/// A step of `n` live rows pads to `live_rows::step_rows(n, decode_rows, live)`. One sequence
/// (`n <= rows_per_sequence`) keeps a broadcast stride-zero table; two or more
/// key a stride from [`decode_stride_ladder`] (`Tables::new`/`decode_stride`).
pub(super) fn prewarm_geometries(
    decode_rows: usize,
    rows_per_sequence: usize,
    pool_pages: usize,
    context: usize,
    live: bool,
) -> Vec<(usize, usize)> {
    let bucket = |n| live_rows::step_rows(n, decode_rows, live);
    let single = (1..=rows_per_sequence.min(decode_rows)).map(|n| (bucket(n), 0));
    let ladder = decode_stride_ladder(pool_pages, context);
    let packed = (2..=decode_rows).flat_map(|n| {
        let rows = bucket(n);
        ladder.iter().map(move |&stride| (rows, stride))
    });
    single
        .chain(packed)
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// The one unit of a step over `rows` token rows. A packed step keeps its
/// members, and the shared schedule checks that they tile `rows`. Decode and
/// verify pad their live members to a graph row bucket (`bucket_rows`): when
/// the members tile only a prefix of `rows`, the tail is padding that belongs
/// to no request, so the step is a singleton unit, as graph prewarm captures
/// it, and the hooks read each row's request from `Tables`.
fn step_unit(segments: &[UnitSegment], rows: usize, layers: usize) -> Unit {
    let unit = Unit::single(0..rows, layers);
    let live = segments
        .iter()
        .try_fold(0, |first, s| (s.rows.start == first).then_some(s.rows.end));
    if live.is_some_and(|live| live < rows) {
        return unit;
    }
    Unit { segments: segments.to_vec(), ..unit }
}

/// The target has one local dense lane. Every packed member retains its own
/// page table and state slot throughout the shared unit's layer walk.
struct Step<'e, 'a> {
    engine: &'e Engine<'a>,
    tables: &'e Tables,
    defer_last_finish: bool,
}

impl PrefillHooks for Step<'_, '_> {
    type Ticket = std::convert::Infallible;
    fn route(&self, _: usize) -> FfnRoute {
        FfnRoute::Local
    }
    fn begin_unit(&mut self, unit: &Unit) -> Result<()> {
        let e = self.engine;
        let rows = unit.rows.len();
        for rank in &e.ranks {
            rank.embed(
                rows,
                if e.exchange.is_some() {
                    rank.work.delta
                } else {
                    rank.work.hidden
                },
            )?;
        }
        e.reduce(rows, true)
    }
    fn attention(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        let e = self.engine;
        let rows = unit.rows.len();
        let prev_ffn = layer > unit.layers.start;
        let tables = self.tables;
        for rank in &e.ranks {
            let sum = if e.exchange.is_some() {
                rank.work.norm
            } else {
                rank.work.delta
            };
            rank.operator_partial(layer, tables, prev_ffn.then_some(sum))?;
        }
        e.reduce(rows, false)
    }
    fn local_ffn(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        let e = self.engine;
        let rows = unit.rows.len();
        let sum = |r: &Rank<'_>| {
            if e.exchange.is_some() {
                r.work.norm
            } else {
                r.work.delta
            }
        };
        for r in &e.ranks {
            r.ffn_partial(layer, rows, sum(r))?;
        }
        e.reduce(rows, false)
    }
    fn send_experts(&mut self, _: usize, _: &Unit) -> Result<Self::Ticket> {
        bail!("LFM3 uses only its resident RTX FFN")
    }
    fn land_experts(&mut self, _: usize, _: &Unit, ticket: Self::Ticket) -> Result<()> {
        match ticket {}
    }
    fn end_unit(&mut self, unit: &Unit) -> Result<()> {
        if self.defer_last_finish || unit.layers.is_empty() {
            return Ok(());
        }
        let e = self.engine;
        let rows = unit.rows.len();
        let last = unit.layers.end - 1;
        let sum = |r: &Rank<'_>| {
            if e.exchange.is_some() {
                r.work.norm
            } else {
                r.work.delta
            }
        };
        for r in &e.ranks {
            r.finish_block(last, rows, sum(r))?;
        }
        Ok(())
    }
    fn commit_unit(&mut self, _: &Unit) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        decode_lane_bytes, full_step_rows, retire, Phase, ReduceSlots, Tables, TerminalOwner,
        TerminalState,
    };
    use cuteafd_loader_lfm3::{families::lfm3::GATHER_PLANES, families::lfm3::REDUCE_SLOTS};
    use anyhow::Result;
    use std::cell::{Cell, RefCell};

    /// Only a full decode step whose head covers its bucket rows in order runs
    /// as one whole-step executable; its live positions are uploaded, not keyed.
    #[test]
    fn whole_step_requires_a_complete_in_order_decode_head() {
        let mut tables = Tables {
            decode: true,
            positions: vec![7, 9, 13, -1],
            full_slots: Vec::new(),
            ring_slots: Vec::new(),
            state_slots: Vec::new(),
            first: Vec::new(),
            step_slots: Vec::new(),
            pages: Vec::new(),
            table_stride: 64,
        };
        let full = |tables: &Tables| full_step_rows(tables, 4, &(0..4), 4, 4096, 64);
        assert_eq!(full(&tables), Some(4));
        tables.positions = vec![320, 608, 16, -1];
        assert_eq!(full(&tables), Some(4));
        // A sliced, short or wider-than-admitted head keeps the eager path.
        assert_eq!(full_step_rows(&tables, 4, &(1..4), 4, 4096, 64), None);
        assert_eq!(full_step_rows(&tables, 4, &(0..3), 4, 4096, 64), None);
        assert_eq!(full_step_rows(&tables, 4, &(0..4), 3, 4096, 64), None);
        assert_eq!(full_step_rows(&tables, 4, &(0..4), 4, 4096, 3), None);
        assert_eq!(full_step_rows(&tables, 4, &(0..4), 4, 3, 64), None);
        // The token count must equal the uploaded table rows.
        assert_eq!(full_step_rows(&tables, 3, &(0..3), 3, 4096, 64), None);
        // Prefill tables never alias a decode executable.
        tables.decode = false;
        assert_eq!(full(&tables), None);
        tables.decode = true;
        tables.positions.clear();
        assert_eq!(full_step_rows(&tables, 0, &(0..0), 0, 4096, 64), None);
    }

    #[test]
    fn decode_extent_covers_all_admitted_head_rows_and_short_prefill() -> Result<()> {
        use crate::shared::memory::device::sm_peer_copy_for;
        for head_rows in [1, 4, 16, 64] {
            let bytes = decode_lane_bytes(head_rows, 4096)?;
            assert_eq!(bytes, head_rows * 4096);
            for rows in 1..=head_rows {
                assert!(sm_peer_copy_for(true, rows * 4096, bytes));
            }
            assert!(!sm_peer_copy_for(true, (head_rows + 1) * 4096, bytes));
        }
        assert!(decode_lane_bytes(0, 4096).is_err());
        assert!(decode_lane_bytes(65, 64).is_err());
        assert!(decode_lane_bytes(usize::MAX, usize::MAX).is_err());
        Ok(())
    }

    #[derive(Default)]
    struct MockTerminal {
        order: RefCell<Vec<&'static str>>,
        fail_abort: bool,
        fail_drain: bool,
    }

    impl TerminalOwner for MockTerminal {
        fn publish_abort(&self) -> Result<()> {
            self.order.borrow_mut().push("abort");
            anyhow::ensure!(!self.fail_abort, "abort publication failed");
            Ok(())
        }
        fn drain_terminal(&self) -> Result<()> {
            self.order.borrow_mut().push("peer-drain");
            anyhow::ensure!(!self.fail_drain, "peer drain failed");
            Ok(())
        }
        fn finish_terminal(&self, drained: bool) {
            self.order.borrow_mut().push(if drained { "finished" } else { "retained" });
        }
    }

    #[test]
    fn submission_error_and_unwind_retire_before_owner_drop() {
        use crate::shared::experts::rtx::pair::{submit, StepFailure};
        for panic in [false, true] {
            let terminal = Cell::new(TerminalState::Active);
            let owner = MockTerminal::default();
            let shutdown = || retire(&terminal, &[&owner], || {
                owner.order.borrow_mut().push("rank-drain");
                Ok(())
            });
            let attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                submit(
                    || Ok(()),
                    shutdown,
                    || -> Result<()> {
                        owner.order.borrow_mut().push("partially-queued");
                        assert!(!panic, "injected submission unwind");
                        anyhow::bail!("injected submission failure")
                    },
                )
            }));
            if panic {
                assert!(attempt.is_err());
            } else {
                assert!(StepFailure::is_terminal(&attempt.unwrap().unwrap_err()));
            }
            assert_eq!(terminal.get(), TerminalState::Drained);
            assert_eq!(&*owner.order.borrow(), &[
                "partially-queued", "abort", "peer-drain", "rank-drain", "finished",
            ]);
            // Engine Drop uses the same retire path; a completed shutdown
            // must not republish or drain a second time.
            retire(&terminal, &[&owner], || panic!("duplicate drain")).unwrap();
            assert_eq!(owner.order.borrow().len(), 5);
        }
    }

    #[test]
    fn failed_terminal_proof_retains_owners_and_never_retries() {
        for (fail_abort, fail_drain, expected) in [
            (true, false, vec!["abort", "retained"]),
            (false, true, vec!["abort", "peer-drain", "retained"]),
            (false, false, vec!["abort", "peer-drain", "rank-drain", "retained"]),
        ] {
            let terminal = Cell::new(TerminalState::Active);
            let owner = MockTerminal { fail_abort, fail_drain, ..Default::default() };
            assert!(retire(&terminal, &[&owner], || {
                owner.order.borrow_mut().push("rank-drain");
                anyhow::bail!("rank drain failed")
            }).is_err());
            assert_eq!(terminal.get(), TerminalState::Retained);
            assert_eq!(*owner.order.borrow(), expected);
            assert!(retire(&terminal, &[&owner], || panic!("unsafe retry")).is_err());
            assert_eq!(*owner.order.borrow(), expected);
        }
    }

    #[test]
    fn single_rank_terminal_retirement_also_drains_before_release() -> Result<()> {
        let terminal = Cell::new(TerminalState::Active);
        let drains = Cell::new(0);
        retire(&terminal, &[], || {
            drains.set(drains.get() + 1);
            Ok(())
        })?;
        assert_eq!(terminal.get(), TerminalState::Drained);
        retire(&terminal, &[], || panic!("duplicate single-rank drain"))?;
        assert_eq!(drains.get(), 1);
        Ok(())
    }

    /// TP2 runs every step through the shared unit schedule (TP1 replays its
    /// whole-step graph without it). The census C2 wave (prompts of 3126 and
    /// 6097 tokens) failed on its first decode step: two live rows padded to
    /// the 4-row bucket were packed as a unit whose members cover 2 of 4 rows.
    mod step_unit {
        use super::super::step_unit;
        use crate::families::lfm3::backend::bucket_rows;
        use crate::shared::prefill_pipeline::{prefill_schedule, FfnRoute, Step, Unit, UnitSegment};

        const LAYERS: usize = 24;

        fn members(frontiers: &[usize]) -> Vec<UnitSegment> {
            frontiers.iter().enumerate().map(|(sequence, &end)| UnitSegment {
                sequence,
                rows: sequence..sequence + 1,
                tokens: end..end + 1,
                prompt_end: false,
                snapshot: false,
                head: false,
            }).collect()
        }

        fn schedule(unit: Unit) -> anyhow::Result<Vec<Step>> {
            prefill_schedule(&[FfnRoute::Local; LAYERS], &[unit], 1)
        }

        #[test]
        fn padded_decode_members_never_form_a_packed_unit() -> anyhow::Result<()> {
            // C2 decode after its 3126/6097-token prefills; the long waves' 3 rows; C16 exact.
            for (frontiers, budget) in [
                (&[3126, 6097][..], 64),
                (&[5000, 6500, 7500], 64),
                (&[1024; 16], 64),
                (&[1024; 65], 128),
                (&[1024; 127], 128),
                (&[1024; 128], 128),
            ] {
                let padded = bucket_rows(frontiers.len(), budget);
                let segments = members(frontiers);
                let packed = Unit { segments, ..Unit::single(0..padded, LAYERS) };
                if padded > frontiers.len() {
                    let error = schedule(packed).unwrap_err().to_string();
                    assert_eq!(error, "packed members do not cover unit 0");
                }
                let unit = step_unit(&members(frontiers), padded, LAYERS);
                assert_eq!(unit.segments.is_empty(), padded > frontiers.len());
                let steps = schedule(unit)?;
                assert_eq!(steps.len(), 2 * LAYERS + 3);
                assert_eq!((steps[0], steps[steps.len() - 1]), (Step::Begin { unit: 0 }, Step::Commit { unit: 0 }));
            }
            Ok(())
        }

        /// A packed prefill (`prefill_packed`) is never padded: it keeps its
        /// members, and the shared coverage check still guards them.
        #[test]
        fn packed_prefill_keeps_its_members_under_the_coverage_check() -> anyhow::Result<()> {
            let member = |sequence, rows: std::ops::Range<usize>, first| UnitSegment {
                sequence,
                tokens: first..first + rows.len(),
                rows,
                prompt_end: false,
                snapshot: false,
                head: false,
            };
            let segments = vec![member(0, 0..100, 0), member(1, 100..356, 64), member(2, 356..400, 0)];
            let unit = step_unit(&segments, 400, LAYERS);
            assert_eq!(unit.segments, segments);
            assert_eq!(schedule(unit)?.len(), 2 * LAYERS + 3);
            // Members past the unit's rows, or with a gap, stay packed and are refused.
            let error = schedule(step_unit(&segments, 380, LAYERS)).unwrap_err().to_string();
            assert_eq!(error, "packed members do not cover unit 0");
            let gap = vec![member(0, 0..100, 0), member(1, 128..400, 0)];
            let error = schedule(step_unit(&gap, 400, LAYERS)).unwrap_err().to_string();
            assert_eq!(error, "invalid packed member in unit 0");
            Ok(())
        }
    }

    mod prewarm {
        use super::super::prewarm_geometries;
        use crate::families::lfm3::{
            backend::VERIFY_ROWS_PER_SEQUENCE,
            batch::{Placement, Tables},
            graphs::{decode_step_keys, Key},
            live_rows::step_rows,
        };
        use crate::shared::prefill_pipeline::UnitSegment;
        use anyhow::Result;
        use std::collections::{BTreeSet, HashSet};

        /// Stride of a decode table whose members' widest needs `pages` pages,
        /// built and widened by the serving path (`Tables::new` + `decode_stride`).
        fn serving_stride(members: usize, pages: usize, pool: usize, context: usize) -> Result<usize> {
            let segment = |sequence: usize, row: usize, end: usize| UnitSegment {
                sequence,
                rows: row..row + 1,
                tokens: end - 1..end,
                prompt_end: false,
                snapshot: false,
                head: false,
            };
            let ids: Vec<u32> = (0..pages as u32).collect();
            let segments: Vec<_> = (0..members)
                .map(|m| segment(m, m, if m == 0 { (pages * 64).min(context) } else { 1 }))
                .collect();
            let ring = cuteafd_core::prefix::swa_ring(256, 64, 64).unwrap();
            let mut tables = Tables::new(&segments, members, context, ring, pool, members, |id| {
                Ok(Placement { slot: id, pages: &ids })
            })?;
            tables.decode = true;
            tables.decode_stride(pool, context)?;
            Ok(tables.table_stride)
        }

        /// Every geometry the serving decode path can produce: `members` sequences of
        /// up to `per_sequence` rows each, padded by `step_rows` (the padded or the
        /// zero-waste ladder), whose widest member needs any page count the context
        /// and pool admit.
        fn serving_geometries(
            decode_rows: usize,
            per_sequence: usize,
            pool: usize,
            context: usize,
            live: bool,
        ) -> Result<BTreeSet<(usize, usize)>> {
            let widest = context.div_ceil(64).min(pool);
            let single: BTreeSet<usize> = (1..=widest)
                .map(|p| serving_stride(1, p, pool, context))
                .collect::<Result<_>>()?;
            assert_eq!(single, BTreeSet::from([0]), "one sequence broadcasts its table");
            let packed: BTreeSet<usize> = (1..=widest)
                .map(|p| serving_stride(2, p, pool, context))
                .collect::<Result<_>>()?;
            let mut out = BTreeSet::new();
            for members in 1..=decode_rows {
                for rows in members..=(members * per_sequence).min(decode_rows) {
                    let padded = step_rows(rows, decode_rows, live);
                    if members == 1 {
                        out.insert((padded, 0));
                    } else {
                        out.extend(packed.iter().map(|&s| (padded, s)));
                    }
                }
            }
            Ok(out)
        }

        fn keys(geometries: &BTreeSet<(usize, usize)>, world: usize) -> HashSet<Key> {
            geometries
                .iter()
                .flat_map(|&(rows, stride)| decode_step_keys(world, rows, stride))
                .collect()
        }

        #[test]
        fn prewarm_keys_equal_every_key_serving_can_produce() -> Result<()> {
            // (context, pool pages, decode rows, verify rows per sequence)
            let cases = [
                (262_144, 1 << 20, 128, VERIFY_ROWS_PER_SEQUENCE),
                (262_144, 1 << 20, 64, VERIFY_ROWS_PER_SEQUENCE),
                (32_768, 1 << 20, 64, VERIFY_ROWS_PER_SEQUENCE),
                (262_144, 1000, 24, VERIFY_ROWS_PER_SEQUENCE),
                (8_192, 4096, 1, VERIFY_ROWS_PER_SEQUENCE),
                (2_048, 4096, 4, VERIFY_ROWS_PER_SEQUENCE),
                // The M128 golden replays every verify width as one sequence.
                (1_870, 444, 128, 128),
                // A drafter would verify several rows of one sequence on stride zero.
                (32_768, 1 << 20, 64, 4),
            ];
            for (context, pool, decode_rows, per_sequence) in cases {
                for live in [false, true] {
                    let planned: BTreeSet<_> = prewarm_geometries(decode_rows, per_sequence, pool, context, live)
                        .into_iter()
                        .collect();
                    let served = serving_geometries(decode_rows, per_sequence, pool, context, live)?;
                    assert_eq!(planned, served, "context={context} pool={pool} rows={decode_rows} live={live}");
                    for world in [1, 2] {
                        assert_eq!(keys(&planned, world), keys(&served, world), "world={world} live={live}");
                    }
                }
            }
            Ok(())
        }

        #[test]
        fn no_draft_prewarm_keys_stride_zero_only_at_one_row() {
            // With a drafter one request alone verifies up to 16 rows: its stride-zero steps of 4, 8 and 16 rows are
            // captured at start beside the one-row step, and nothing else changes.
            let alone = prewarm_geometries(64, VERIFY_ROWS_PER_SEQUENCE, 1 << 20, 262_144, false);
            let drafting = prewarm_geometries(64, 16, 1 << 20, 262_144, false);
            let added: Vec<_> = drafting.iter().filter(|key| !alone.contains(key)).copied().collect();
            assert!(alone.iter().all(|key| drafting.contains(key)));
            assert!(!added.is_empty() && added.iter().all(|&(rows, stride)| stride == 0 && (2..=16).contains(&rows)), "{added:?}");
            assert!(added.contains(&(16, 0)), "{added:?}");
            assert_eq!(VERIFY_ROWS_PER_SEQUENCE, 1);
            let plan = prewarm_geometries(64, VERIFY_ROWS_PER_SEQUENCE, 1 << 20, 262_144, false);
            let zero: Vec<_> = plan.iter().filter(|g| g.1 == 0).collect();
            assert_eq!(zero, [&(1, 0)]);
            assert!(plan.iter().all(|&(rows, stride)| (rows == 1) == (stride == 0)));
            let strides: BTreeSet<_> = plan.iter().map(|g| g.1).filter(|&s| s > 0).collect();
            assert_eq!(strides, BTreeSet::from([64, 128, 256, 512, 1024, 2048, 4096]));
            // Native 256K context: 1 + 3 x 7 whole decode steps; TP2 per rank
            // keys each of them at both starting parities.
            let geometries = plan.into_iter().collect();
            assert_eq!(keys(&geometries, 1).len(), 22);
            assert_eq!(keys(&geometries, 2).len(), 2 * 22);
            let short: BTreeSet<_> =
                prewarm_geometries(64, VERIFY_ROWS_PER_SEQUENCE, 1 << 20, 32_768, false).into_iter().collect();
            assert_eq!(keys(&short, 1).len(), 13);
            assert_eq!(keys(&short, 2).len(), 2 * 13);
        }

        #[test]
        fn padded_wide_prewarm_adds_one_geometry_per_packed_stride() {
            let plan = |rows| {
                prewarm_geometries(rows, VERIFY_ROWS_PER_SEQUENCE, 1 << 20, 262_144, false)
                    .into_iter()
                    .collect::<BTreeSet<_>>()
            };
            let narrow = plan(64);
            for budget in [65, 96, 127, 128] {
                let wide = plan(budget);
                assert!(wide.is_superset(&narrow));
                let added: Vec<_> = wide.difference(&narrow).copied().collect();
                assert_eq!(added, [64, 128, 256, 512, 1024, 2048, 4096].map(|stride| (budget, stride)));
                assert_eq!(keys(&wide, 1).len(), 29);
                assert_eq!(keys(&wide, 2).len(), 58);
            }
        }

        #[test]
        fn zero_waste_prewarm_keys_the_shared_ladder() {
            // `on`: rungs [1, 4, 8, 16, 32, 48, 64]; stride zero still only at one row.
            let plan = prewarm_geometries(64, VERIFY_ROWS_PER_SEQUENCE, 1 << 20, 262_144, true);
            let rows: BTreeSet<_> = plan.iter().map(|g| g.0).collect();
            assert_eq!(rows, BTreeSet::from([1, 4, 8, 16, 32, 48, 64]));
            assert!(plan.iter().all(|&(rows, stride)| (rows == 1) == (stride == 0)));
            // Native 256K: 1 + 6 x 7 whole decode steps, one per bucket and stride;
            // TP2 per rank keys each of them at both starting parities.
            let geometries = plan.into_iter().collect();
            assert_eq!(keys(&geometries, 1).len(), 43);
            assert_eq!(keys(&geometries, 2).len(), 2 * 43);
            let short: BTreeSet<_> =
                prewarm_geometries(64, VERIFY_ROWS_PER_SEQUENCE, 1 << 20, 32_768, true).into_iter().collect();
            assert_eq!(keys(&short, 1).len(), 25);
            assert_eq!(keys(&short, 2).len(), 2 * 25);
            // A 24-row decode budget clamps the top rung.
            let narrow: BTreeSet<_> = prewarm_geometries(24, VERIFY_ROWS_PER_SEQUENCE, 1 << 20, 32_768, true)
                .into_iter()
                .map(|g| g.0)
                .collect();
            assert_eq!(narrow, BTreeSet::from([1, 4, 8, 16, 24]));
        }
    }

    /// Symbolic device-order model of the TP2 exchange (the #358 ordering
    /// contract): each rank's in-order stream of peer operations, joined only
    /// by flag waits. Not a CUDA or numerical proof.
    mod order {
        use super::{GATHER_PLANES, REDUCE_SLOTS};

        /// The reverse/forward head flag, after the reduce slots' flags.
        pub(super) const DIRECT: usize = REDUCE_SLOTS;

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(super) enum Buf {
            /// A reduce receive slot of the reading rank.
            Recv(usize),
            /// A gathered-logit plane of the lead.
            Plane(usize),
        }

        #[derive(Clone, Copy, Debug)]
        pub(super) enum Sym {
            /// Write `write` (a buffer of rank `to`), then publish the next
            /// sequence of `to`'s flag `flag`.
            Push { to: usize, flag: usize, write: Option<Buf> },
            /// Wait for the next sequence of this rank's flag `flag`.
            Wait(usize),
            /// Read one of this rank's buffers.
            Read(Buf),
        }

        pub(super) type Streams = [Vec<Sym>; 2];

        /// Rank `rank`'s part of one reduction through `slot`.
        pub(super) fn reduce(rank: usize, slot: usize) -> [Sym; 3] {
            [
                Sym::Push { to: 1 - rank, flag: slot, write: Some(Buf::Recv(slot)) },
                Sym::Wait(slot),
                Sym::Read(Buf::Recv(slot)),
            ]
        }

        /// Rank `rank`'s part of a head gathered into `plane`.
        pub(super) fn gather(rank: usize, plane: usize) -> Vec<Sym> {
            assert!(plane < GATHER_PLANES);
            if rank == 0 {
                vec![Sym::Wait(DIRECT), Sym::Read(Buf::Plane(plane))]
            } else {
                vec![Sym::Push { to: 0, flag: DIRECT, write: Some(Buf::Plane(plane)) }]
            }
        }

        /// The lead acknowledges its widen; rank 1 waits for it.
        pub(super) fn ack(rank: usize) -> Sym {
            if rank == 0 {
                Sym::Push { to: 1, flag: DIRECT, write: None }
            } else {
                Sym::Wait(DIRECT)
            }
        }

        /// A standalone head: plane 0, optionally acknowledging a full
        /// step's unacknowledged plane first, and acknowledged after.
        pub(super) fn standalone(streams: &mut Streams, pending: bool) {
            for (rank, stream) in streams.iter_mut().enumerate() {
                if pending {
                    stream.push(ack(rank));
                }
                stream.extend(gather(rank, 0));
                stream.push(ack(rank));
            }
        }

        /// Runs both streams with vector clocks. Every read must follow a
        /// write it reads and be ordered against every other write of that
        /// buffer (before or after it); otherwise the streams race.
        pub(super) fn check(streams: &Streams) -> Result<(), String> {
            type Clock = [usize; 2];
            let flags = DIRECT + 1;
            let mut at = [0usize; 2];
            let mut clock: [Clock; 2] = [[0; 2]; 2];
            let mut published: [Vec<Vec<Clock>>; 2] = [vec![Vec::new(); flags], vec![Vec::new(); flags]];
            let mut waited = [vec![0usize; flags], vec![0usize; flags]];
            // (owner rank, buffer, writer rank, writer clock)
            let mut writes: Vec<(usize, Buf, usize, Clock)> = Vec::new();
            let mut reads: Vec<(usize, Buf, Clock)> = Vec::new();
            loop {
                let mut progressed = false;
                for rank in 0..2 {
                    let Some(&op) = streams[rank].get(at[rank]) else { continue };
                    let mut now = clock[rank];
                    now[rank] += 1;
                    match op {
                        Sym::Push { to, flag, write } => {
                            if let Some(buf) = write {
                                writes.push((to, buf, rank, now));
                            }
                            published[to][flag].push(now);
                        }
                        Sym::Wait(flag) => {
                            let Some(push) = published[rank][flag].get(waited[rank][flag]) else { continue };
                            now = [now[0].max(push[0]), now[1].max(push[1])];
                            waited[rank][flag] += 1;
                        }
                        Sym::Read(buf) => reads.push((rank, buf, now)),
                    }
                    clock[rank] = now;
                    at[rank] += 1;
                    progressed = true;
                }
                if !progressed {
                    break;
                }
            }
            if at.iter().zip(streams).any(|(&i, s)| i != s.len()) {
                return Err(format!("deadlock at {at:?}"));
            }
            for &(reader, buf, read) in &reads {
                let mut fed = false;
                for &(owner, written, writer, write) in &writes {
                    if owner != reader || written != buf {
                        continue;
                    }
                    let before = write[writer] <= read[writer];
                    let after = write[reader] >= read[reader];
                    if !before && !after {
                        return Err(format!("rank {writer} write of {buf:?} races rank {reader}'s read"));
                    }
                    fed |= before;
                }
                if !fed {
                    return Err(format!("rank {reader} reads {buf:?} before any write"));
                }
            }
            Ok(())
        }
    }

    /// Each rank's peer operations of the production whole step from `start`
    /// (`full_step`): its reductions, then the head gathered into the plane
    /// of the starting parity without a reverse acknowledgement.
    fn whole_step(streams: &mut order::Streams, layers: usize, start: usize) {
        for (rank, stream) in streams.iter_mut().enumerate() {
            for phase in super::full_step(layers, start) {
                match phase {
                    Phase::Reduce { slot, .. } => stream.extend(order::reduce(rank, slot)),
                    Phase::Gather(plane) => stream.extend(order::gather(rank, plane)),
                    _ => {}
                }
            }
        }
    }

    /// The whole step runs the shared unit schedule's order on each rank: the
    /// embedding, then attention and FFN per layer, each followed by its
    /// reduction (`Step` hooks), then the last finish and head, then the gather.
    #[test]
    fn whole_step_follows_the_shared_unit_schedule_with_alternating_slots() -> Result<()> {
        use crate::shared::prefill_pipeline::{prefill_schedule, FfnRoute, Step, Unit};
        const LAYERS: usize = 24;
        for start in 0..REDUCE_SLOTS {
            let phases = super::full_step(LAYERS, start);
            assert_eq!(super::reductions(&phases), 1 + 2 * LAYERS);
            let mut expected = Vec::new();
            for step in prefill_schedule(&[FfnRoute::Local; LAYERS], &[Unit::single(0..4, LAYERS)], 1)? {
                match step {
                    Step::Begin { .. } => expected.push(Phase::Embed),
                    Step::Attention { layer, .. } => {
                        expected.push(Phase::Operator { layer, prev_ffn: layer > 0 })
                    }
                    Step::Local { layer, .. } => expected.push(Phase::Ffn(layer)),
                    Step::End { .. } => expected.push(Phase::Head(LAYERS - 1)),
                    Step::Commit { .. } => expected.push(Phase::Gather(start)),
                    other => panic!("LFM3 runs no {other:?}"),
                }
            }
            let computed: Vec<_> =
                phases.iter().copied().filter(|p| !matches!(p, Phase::Reduce { .. })).collect();
            assert_eq!(computed, expected);
            // Every partial (embedding, operator, FFN) is followed by its reduction.
            let mut k = 0;
            for pair in phases.windows(2) {
                if matches!(pair[0], Phase::Embed | Phase::Operator { .. } | Phase::Ffn(_)) {
                    let embedding = pair[0] == Phase::Embed;
                    assert_eq!(pair[1], Phase::Reduce { slot: (start + k) % REDUCE_SLOTS, embedding });
                    k += 1;
                }
            }
            assert_eq!(k, 1 + 2 * LAYERS);
            // 49 reductions: a whole step ends on its own parity, so the next starts on the other.
            let slots = ReduceSlots(Cell::new(start));
            slots.advance(super::reductions(&phases));
            assert_eq!(slots.start(), 1 - start);
        }
        Ok(())
    }

    #[test]
    fn alternating_reduce_slots_never_overwrite_a_slot_the_peer_still_reads() {
        // Embedding plus operator and FFN reductions of 24 layers, over three steps.
        let count = 3 * (1 + 2 * 24);
        let slots = ReduceSlots::default();
        let mut streams = order::Streams::default();
        for _ in 0..count {
            let slot = slots.next();
            for (rank, stream) in streams.iter_mut().enumerate() {
                stream.extend(order::reduce(rank, slot));
            }
        }
        assert_eq!(order::check(&streams), Ok(()));
        // A single reused slot without the reverse barrier races the peer's add.
        let mut fixed = order::Streams::default();
        for _ in 0..count {
            for (rank, stream) in fixed.iter_mut().enumerate() {
                stream.extend(order::reduce(rank, 0));
            }
        }
        assert!(order::check(&fixed).is_err());
    }

    /// Whole steps alternate gathered planes with their starting parity: the
    /// next step's reductions order rank 1's reuse of a plane after the lead's
    /// widen, from either initial parity, over the actual 24-layer schedule.
    #[test]
    fn double_buffered_whole_steps_need_no_reverse_acknowledgement() {
        let layers = 24;
        for initial in 0..2 {
            let slots = ReduceSlots(Cell::new(initial));
            let mut streams = order::Streams::default();
            for _ in 0..4 {
                let start = slots.start();
                whole_step(&mut streams, layers, start);
                for _ in 0..1 + 2 * layers {
                    slots.next();
                }
                // 49 reductions: every whole step flips the starting parity.
                assert_ne!(slots.start(), start);
            }
            assert_eq!(order::check(&streams), Ok(()), "initial parity {initial}");
        }
        // A replay that ignores the starting parity reuses a plane and a slot unordered.
        let mut fixed = order::Streams::default();
        for _ in 0..4 {
            whole_step(&mut fixed, layers, 0);
        }
        assert!(order::check(&fixed).is_err());
    }

    /// Standalone heads have no reduction between them: double-buffering
    /// them without acknowledgement races, and a standalone head after a
    /// whole step acknowledges the step's plane first.
    #[test]
    fn standalone_heads_keep_their_acknowledgements() {
        // Alternating planes alone do not order rank 1's third write.
        let mut unfenced = order::Streams::default();
        for plane in [0, 1, 0] {
            for (rank, stream) in unfenced.iter_mut().enumerate() {
                stream.extend(order::gather(rank, plane));
            }
        }
        assert!(order::check(&unfenced).unwrap_err().contains("races"));
        // Whole step (plane 0), standalone heads, whole steps, standalone again.
        let mut barriered = order::Streams::default();
        whole_step(&mut barriered, 24, 0);
        order::standalone(&mut barriered, true);
        order::standalone(&mut barriered, false);
        whole_step(&mut barriered, 24, 1);
        whole_step(&mut barriered, 24, 0);
        order::standalone(&mut barriered, true);
        assert_eq!(order::check(&barriered), Ok(()));
        // Without the leading acknowledgement the standalone head races plane 0.
        let mut missing = order::Streams::default();
        whole_step(&mut missing, 24, 0);
        order::standalone(&mut missing, false);
        assert!(order::check(&missing).unwrap_err().contains("races"));
    }

    /// Two equal, disjoint planes inside the admitted arena.
    #[test]
    fn gathered_planes_are_equal_disjoint_slices_of_the_admitted_arena() -> Result<()> {
        use super::gather_plane_range;
        for head_rows in [1, 4, 64] {
            let total = cuteafd_loader_lfm3::families::lfm3::gathered_logit_bytes(head_rows, 128000).unwrap();
            let zero = gather_plane_range(head_rows, 0, head_rows)?;
            let one = gather_plane_range(head_rows, 1, head_rows)?;
            assert_eq!((zero.start, zero.end, one.start, one.end), (0, total / 2, total / 2, total));
            assert_eq!(gather_plane_range(head_rows, 1, 1)?, total / 2..total / 2 + 256_000);
            assert!(gather_plane_range(head_rows, 2, 1).is_err());
            assert!(gather_plane_range(head_rows, 0, head_rows + 1).is_err());
            assert!(gather_plane_range(head_rows, 0, 0).is_err());
        }
        assert!(gather_plane_range(usize::MAX, 1, 1).is_err());
        Ok(())
    }
}


#[cfg(test)]
mod prepared_seal_boundary_tests {
    #[test]
    fn lfm3_prepared_seal_boundary_preflights_all_ranks_and_closes_before_publish() {
        let source = include_str!("engine.rs");
        let unit = source.split("pub fn run_unit(").nth(1).unwrap()
            .split("impl Drop for Engine").next().unwrap();
        let guarded = unit.find("e.execute(||").unwrap();
        assert!(unit.find("validate_bms_uploads").unwrap() < guarded);
        assert!(unit.find("plan_prefill").unwrap() < guarded);
        assert!(unit.find("plan_commit").unwrap() < guarded);
        assert!(unit.find("self.sealer.issue(plan)").unwrap() > guarded);
        assert!(unit.find("scope.seal_commit()").unwrap() > unit.find("e.head_inner").unwrap());
        assert!(unit.find("scope.finish()?").unwrap() < unit.find("e.drain_ranks()?").unwrap());
        assert!(!include_str!("rank.rs").contains("ProgramSealer::new"));
    }
}

#[cfg(test)]
mod elastic_arena_tests {
    use super::ElasticArenaSlices;
    use anyhow::Result;
    use cuteafd_engine::elastic::{LaunchGate, LaunchKind};

    #[test]
    fn elastic_arena_slices_align_and_conserve_exact_slot_bytes() -> Result<()> {
        let slab = 16usize << 20;
        let slices = ElasticArenaSlices::compute(
            1_745 * (1 << 20) + 123,
            792 * (1 << 20) + 4_096,
            16 * (1 << 20) + 77,
            8 * (1 << 20),
            120 * (1 << 20) + 333,
            40 * (1 << 20) + 512,
            slab,
        )?;
        assert_eq!(slices.slot_bytes % slab, 0);
        for start in [
            slices.weights.start,
            slices.kv_paged.start,
            slices.kv_live.start,
            slices.kv_marks.as_ref().unwrap().start,
            slices.workspace.start,
            slices.logits.start,
        ] {
            assert_eq!(start % ElasticArenaSlices::SLICE_ALIGN, 0);
        }
        // Regions must be strictly disjoint and fit within `slot_bytes`.
        assert!(slices.weights.end <= slices.kv_paged.start);
        assert!(slices.kv_paged.end <= slices.kv_live.start);
        assert!(slices.kv_live.end <= slices.kv_marks.as_ref().unwrap().start);
        assert!(slices.kv_marks.as_ref().unwrap().end <= slices.workspace.start);
        assert!(slices.workspace.end <= slices.logits.start);
        assert!(slices.logits.end <= slices.slot_bytes);
        // Exact conservation: active buckets + slab_rounding_slack == slot_bytes.
        let sum = slices.active_weights_bytes
            + slices.active_kv_bytes
            + slices.active_workspace_bytes;
        assert!(sum <= slices.slot_bytes as u64);
        assert!((slices.slot_bytes as u64) - sum < slab as u64);

        // Refuses < 16 MiB slabs and empty regions.
        assert!(ElasticArenaSlices::compute(1024, 1024, 1024, 0, 1024, 1024, 2 << 20).is_err());
        assert!(ElasticArenaSlices::compute(0, 1024, 1024, 0, 1024, 1024, slab).is_err());
        Ok(())
    }

    #[test]
    fn elastic_lfm3_persistent_state_reinit_and_cold_zero_touch_contract() {
        let engine_src = include_str!("engine.rs");
        let reinit = engine_src
            .split("pub fn reinit_persistent_state(")
            .nth(1)
            .unwrap()
            .split("\n    pub fn ")
            .next()
            .unwrap();
        // Persistent constant preservation: both `workspace.rs:154-166` (`init_constants`)
        // AND `rank.rs:319-340` (`initialize_rope`) plus zeroing KV/conv/SWA buffers MUST run!
        assert!(reinit.contains("init_constants"));
        assert!(reinit.contains("initialize_rope"));
        assert!(reinit.contains("zero_buffers_async"));

        // `open_elastic_cold` must pass `init_device_now = false` to workspace (0 GPU touches while Cold).
        let cold = engine_src
            .split("pub fn open_elastic_cold(")
            .nth(1)
            .unwrap()
            .split("pub fn reinit_persistent_state(")
            .next()
            .unwrap();
        assert!(cold.contains("Workspace::from_external_backing"));
        assert!(cold.contains("false"));
        assert!(!cold.contains("initialize_rope"));

        // `LaunchGate` protects both Waking H2D/reinit and steady-state Inference against stale generations.
        let gate = std::sync::Arc::new(LaunchGate::new());
        assert!(gate.try_enter(1, LaunchKind::Waking).is_err());
        let g = 1u64;
        gate.open_for_waking(g).unwrap();
        assert!(gate.try_enter(g, LaunchKind::Waking).is_ok());
        assert!(gate.try_enter(g, LaunchKind::Inference).is_err());
        gate.promote_to_resident(g).unwrap();
        assert!(gate.try_enter(g, LaunchKind::Inference).is_ok());
        assert!(gate.try_enter(g + 1, LaunchKind::Inference).is_err());
        gate.close_and_drain(std::time::Duration::from_secs(1)).unwrap();
        assert!(gate.try_enter(g, LaunchKind::Inference).is_err());
    }
}
