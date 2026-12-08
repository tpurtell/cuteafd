//! Private RTX target execution over packed units with one alternating two-slot exchange.
use super::{
    backend::VERIFY_ROWS_PER_SEQUENCE,
    live_rows,
    batch::{decode_stride_ladder, Tables},
    bms::PreparedStep,
    graphs::{decode_step_keys, Graphs, Key},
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
    bms_seal::BmsPageSealer,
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
use cuteafd_loader::{
    families::lfm3::{
        bms_admission::{CandidateAdmission, RequestShape},
        cache::KvFormats,
        Config,
    },
    placement::planner::{CoordinatorDevices, Lifetime, PhaseOrder},
    plan::Checkpoint,
};
use std::{cell::Cell, ops::Range, rc::Rc};

pub struct Capacity {
    pub pages: usize,
    pub sequences: usize,
    pub marks: usize,
    pub rows: usize,
    pub head_rows: usize,
    pub context: usize,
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
        self.0.set((slot + 1) % cuteafd_loader::families::lfm3::REDUCE_SLOTS);
        slot
    }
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

pub struct Engine<'a> {
    // Engine Drop publishes aborts and drains before Graphs Drop or any
    // exchange, stream, or buffer retirement.
    terminal: Cell<TerminalState>,
    graphs: Option<Graphs<'a>>,
    exchange: Option<PeerExchange<'a>>,
    reduce_slots: ReduceSlots,
    gathered: Option<Allocation<'a>>,
    logits: Allocation<'a>,
    pub(crate) graph_coverage: LaunchCoverage,
    /// Zero-waste `*d_live_rows` bucketed decode (`live_rows::resolve`): every
    /// rank bound its `_live` twins and graphed decode steps pad to the
    /// shared ladder.
    live: bool,
    pub ranks: Vec<Rank<'a>>,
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
                    if cuteafd_loader::serving_capacity::peer_wait_diagnostics() {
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
        ensure!(formats.full.bms_layout().is_none(),
            "LFM3 BMS private startup owners require the qualified native AOT role and complete lifecycle (#413)");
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
                CacheLayout::new(&cfg, formats, world, cap.rows, cap.pages, cap.sequences)?;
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
            let rank = Rank {
                stream,
                cache,
                work,
                weights,
                programs: kernels,
                index,
            };
            rank.validate_full_attention_scratch()?;
            rank.initialize_rope(&cfg)?;
            ranks.push(rank);
        }
        Self::finish_open(ranks, cap, live)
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
        plan: &cuteafd_loader::placement::planner::ResolvedPlan,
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
            let rank = Rank { stream, cache, work, weights, programs: kernels, index };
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
        Ok((Self::from_bms_candidate_ranks(ranks, cap, shape, admission)?, seals))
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
        Self::finish_open(ranks, cap, false)
    }

    fn finish_open(ranks: Vec<Rank<'a>>, cap: &Capacity, live: bool) -> Result<Self> {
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
                    &cuteafd_loader::families::lfm3::reduce_receive_sizes(cap.rows),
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
            .then(|| Allocation::new(device, bytes * 2, Tag::workspace("lfm3/gathered-logits")))
            .transpose()?;
        let logits = Allocation::new(device, bytes * 4, Tag::workspace("lfm3/f32-logits"))?;
        Ok(Self {
            terminal: Cell::new(TerminalState::Active),
            graphs: None,
            exchange,
            reduce_slots: ReduceSlots::default(),
            gathered,
            logits,
            graph_coverage: LaunchCoverage::new(),
            live,
            ranks,
        })
    }

    pub fn prefix(&self) -> Result<Prefix<'a>> {
        Prefix::new(
            self.ranks.iter().map(|r| Rc::clone(&r.cache)).collect(),
            self.ranks
                .iter()
                .map(|r| vec![Rc::clone(&r.stream)])
                .collect(),
        )
    }

    pub(crate) fn mode_label(&self) -> &'static str {
        if self.exchange.is_some() {
            "heads"
        } else {
            "single"
        }
    }

    /// Record every retained weight, workspace, KV, peer-exchange, and logit owner.
    pub(crate) fn inventory(&self, device_ids: &[i32]) -> Result<Census> {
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
        census.normalize(PhaseOrder::TARGET_THEN_DRAFT)?;
        Ok(census)
    }

    fn reduce(&self, rows: usize, embedding: bool) -> Result<()> {
        let Some(x) = self.exchange.as_ref() else {
            return Ok(());
        };
        let slot = self.reduce_slots.next();
        let elements = rows * 2048;
        // Both SM push/signal and the wide copy-engine path are submitted on
        // the sender's rank stream. Its next delta write follows the copy on
        // that same stream, and receive-slot reuse is ordered by ReduceSlots.
        for rank in &self.ranks {
            x.push(rank.index, slot, rank.work.delta.ptr, elements * 2)?;
        }
        for rank in &self.ranks {
            x.wait(rank.index, slot)?;
            let out = if embedding {
                rank.work.hidden
            } else {
                rank.work.norm
            };
            x.add(
                rank.index,
                rank.work.delta.ptr,
                x.recv(rank.index, slot)?,
                out.ptr,
                elements,
            )?;
        }
        Ok(())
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

    fn execute<T>(&self, work: impl FnOnce() -> Result<T>) -> Result<T> {
        crate::shared::experts::rtx::pair::submit(
            || self.require_live(),
            || {
                // Without a quarantine owner, abort the process rather than
                // allowing error/unwind to release unproved queued storage.
                decode_graph::fatal_drain(self.shutdown(), "LFM3 submission shutdown");
                Ok(())
            },
            work,
        )
    }

    /// The rows a graphed decode step of `rows` live rows runs (`live_rows::step_rows`).
    pub(crate) fn step_rows(&self, rows: usize, decode_rows: usize) -> usize {
        live_rows::step_rows(rows, decode_rows, self.live)
    }

    pub fn enable_graphs(
        &mut self,
        policy: &[cuteafd_loader::placement::graph_reserve::Resolved],
    ) -> Result<()> {
        ensure!(
            self.ranks.iter().all(|r| r.programs.bms_full.is_none()),
            "LFM3 BMS candidate is ungraphed only"
        );
        self.graphs = Graphs::new(&self.ranks, policy)?;
        Ok(())
    }

    /// Capture every decode graph serving can replay at startup when `GRAPH_PREWARM=on`:
    /// [`prewarm_geometries`] for this pool, admitted context and `decode_rows`.
    /// Under `GRAPH_PREWARM=off`, `sites::startup(false)` returns `None`, skipping startup capture
    /// cleanly so first-touch lazy runtime capture handles live traffic.
    pub fn prewarm_graphs(&self, decode_rows: usize) -> Result<()> {
        let Some(graphs) = self.graphs.as_ref() else {
            return Ok(());
        };
        if decode_rows == 0 {
            return Ok(());
        }
        let Some(_startup) = decode_graph::sites::startup(false) else {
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
        let warm_tables = make_tables(1, 0);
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
        self.drain()?;

        let plan = prewarm_geometries(
            decode_rows,
            VERIFY_ROWS_PER_SEQUENCE,
            lead.cache.layout.pages,
            lead.work.context,
            self.live,
        );
        let full = self.full_attention_layers();
        let keys = plan
            .iter()
            .flat_map(|&(rows, stride)| decode_step_keys(&full, self.ranks.len(), rows, stride))
            .collect::<std::collections::HashSet<_>>()
            .len();
        tracing::info!(
            geometries = plan.len(),
            keys_per_rank = keys,
            live = self.live,
            "LFM3 decode graph prewarm"
        );
        graphs.warm(|| {
            for &(bucket, stride) in &plan {
                let tables = make_tables(bucket, stride);
                let zeros = vec![0u32; bucket];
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
            Ok(())
        })?;
        self.drain()
    }

    /// Full-attention layers, the only ones whose graphs key the page-table stride.
    fn full_attention_layers(&self) -> Vec<bool> {
        self.ranks[0]
            .weights
            .blocks
            .iter()
            .map(|b| is_full_attention(&b.operator))
            .collect()
    }

    pub fn forward_mode(
        &self,
        tables: &Tables,
        tokens: &[u32],
        segments: &[UnitSegment],
        cycle: Option<Cycle>,
    ) -> Result<()> {
        let mode = self.mode_label();
        let phase = match cycle {
            Some(Cycle::Verify) => "verify",
            Some(Cycle::Decode) => "decode",
            _ => "prefill",
        };
        let _step = self
            .graph_coverage
            .step(phase, segments.len().max(1), tokens.len());
        self.execute(|| self.forward_inner(tables, tokens, segments, cycle, false, false, mode))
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
        let mode = self.mode_label();
        let _step = self.graph_coverage.step("prefill", segments.len().max(1), tokens.len());
        self.execute(|| {
            self.forward_inner(tables, tokens, segments, None, false, false, mode)?;
            crate::shared::prefill_packing::finish_members(
                segments.len(),
                |i| {
                    let end = segments[i].rows.end;
                    self.head_inner(end - 1..end, live, None, None, false, mode)
                },
                &mut consume,
            )
        })
    }

    /// Execute forward and terminal vocabulary head together inside one graph cycle so
    /// the final post-FFN residual (`finish_block(last_layer)`) folds into `Part::Head`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_and_head(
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
    ) -> Result<B> {
        let _step = self.graph_coverage.step(phase, requests, live_tokens);
        self.verify_and_head_with(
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
        )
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
        self.execute(|| {
            if let Some((bank, cycle)) = self.graphs.as_ref().zip(cycle) {
                // A bucketed step reads its live count on device from each rank's
                // header, ordered after the tables on the rank stream.
                let header = self
                    .live
                    .then(|| cuteafd_ffi::DecodeStepHeader::new(live_tokens, tokens.len(), false))
                    .transpose()?;
                for r in &self.ranks {
                    r.work.upload(&r.stream, tables, tokens)?;
                    if let Some(header) = &header {
                        r.work.upload_header(&r.stream, header)?;
                    }
                }
                let _live = live_rows::scope(header.map(|_| live_tokens));
                let unit = step_unit(segments, tokens.len(), layers);
                bank.cycle(&self.ranks, cycle, || {
                    self.run_single_unit(tables, tokens, &unit, Some(bank), true, prewarm, mode)?;
                    self.head_inner(
                        head_rows,
                        head_live,
                        Some(layers - 1),
                        Some(bank),
                        prewarm,
                        mode,
                    )
                })
            } else {
                self.forward_inner(tables, tokens, segments, None, false, false, mode)?;
                self.head_inner(head_rows, head_live, None, None, false, mode)
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_inner(
        &self,
        tables: &Tables,
        tokens: &[u32],
        segments: &[UnitSegment],
        cycle: Option<Cycle>,
        defer_last_finish: bool,
        prewarm: bool,
        mode: &'static str,
    ) -> Result<()> {
        ensure!(
            self.ranks.iter().all(|r| r.programs.bms_full.is_none()),
            "LFM3 BMS requires explicit candidate eager runner"
        );
        let layers = self.ranks[0].weights.blocks.len();
        let unit_rows = self.ranks[0].work.capacity;
        ensure!(
            tokens.len() == tables.positions.len() && !tokens.is_empty(),
            "LFM3 token/table length mismatch"
        );
        if tokens.len() > unit_rows {
            ensure!(
                cycle.is_none() && segments.len() <= 1,
                "LFM3 multi-unit prefill requires ungraphed single-sequence input"
            );
            let units = prefill_pipeline::sequence_units(tokens.len(), unit_rows, 1, layers)?;
            let mut step = Step {
                engine: self,
                tables,
                unit_tables: None,
                tokens,
                upload_each_unit: true,
                defer_last_finish,
                prewarm,
                graphs: None,
                mode,
            };
            return prefill_pipeline::run_prefill_units(&mut step, &units, 1);
        }
        for r in &self.ranks {
            r.work.upload(&r.stream, tables, tokens)?;
        }
        let unit = step_unit(segments, tokens.len(), layers);
        if let Some((bank, cycle)) = self.graphs.as_ref().zip(cycle) {
            bank.cycle(&self.ranks, cycle, || {
                self.run_single_unit(
                    tables,
                    tokens,
                    &unit,
                    Some(bank),
                    defer_last_finish,
                    prewarm,
                    mode,
                )
            })
        } else {
            self.run_single_unit(tables, tokens, &unit, None, defer_last_finish, false, mode)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_single_unit(
        &self,
        tables: &Tables,
        tokens: &[u32],
        unit: &Unit,
        graphs: Option<&Graphs<'a>>,
        defer_last_finish: bool,
        prewarm: bool,
        mode: &'static str,
    ) -> Result<()> {
        let run = |bank| {
            let mut step = Step {
                engine: self,
                tables,
                unit_tables: None,
                tokens,
                upload_each_unit: false,
                defer_last_finish,
                prewarm,
                graphs: bank,
                mode,
            };
            prefill_pipeline::run_prefill_units(&mut step, std::slice::from_ref(unit), 1)
        };
        if let Some(bank) = graphs.filter(|_| self.ranks.len() == 1) {
            let rank = &self.ranks[0];
            let key = Key::target(tokens.len(), tables.table_stride, defer_last_finish);
            bank.run(
                0,
                &rank.stream,
                key,
                prewarm,
                (&self.graph_coverage, mode, "target"),
                || run(None),
            )
        } else {
            run(graphs)
        }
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
        self.execute(|| self.head_inner(rows, live, None, None, false, self.mode_label()))
    }

    fn head_inner(
        &self,
        rows: Range<usize>,
        live: usize,
        finish_layer: Option<usize>,
        graphs: Option<&Graphs<'a>>,
        prewarm: bool,
        mode: &'static str,
    ) -> Result<B> {
        let lead = &self.ranks[0];
        let count = rows.len();
        let can_graph = rows.start == 0 && live == count;
        let out = view(self.logits.buffer, 0, count * 128000 * 4)?;
        let finish_sum = |rank: &Rank<'a>| {
            if self.exchange.is_some() {
                rank.work.norm
            } else {
                rank.work.delta
            }
        };
        let rank_head = |rank: &Rank<'a>, widen_to_f32: Option<B>| -> Result<()> {
            let logits = match finish_layer {
                Some(last) if can_graph => {
                    rank.finish_block_and_logits(last, count, finish_sum(rank))?
                }
                Some(last) => {
                    rank.finish_block(last, live, finish_sum(rank))?;
                    rank.logits(rows.clone(), live)?
                }
                None => rank.logits(rows.clone(), live)?,
            };
            if let Some(f32_out) = widen_to_f32 {
                // SAFETY: logits writes count * 128000 BF16 values on lead before widening on the same stream.
                rank.stream.device.run(|| unsafe {
                    rank.stream.device.library.load_widen_bf16_f32(
                        logits.ptr,
                        f32_out.ptr,
                        count * 128000,
                        rank.stream.raw,
                    )
                })?;
            }
            Ok(())
        };

        if let Some(x) = &self.exchange {
            for rank in &self.ranks {
                let work = || rank_head(rank, None);
                if let Some(bank) = graphs.filter(|_| can_graph) {
                    let key = Key::head(count, finish_layer.is_some());
                    bank.run(
                        rank.index,
                        &rank.stream,
                        key,
                        prewarm,
                        (&self.graph_coverage, mode, "head"),
                        work,
                    )?;
                } else {
                    work()?;
                }
            }
            let stripe = 64000 * 2;
            let source = view(lead.work.logits, 0, count * stripe)?;
            let peer = view(self.ranks[1].work.logits, 0, count * stripe)?;
            let library = lead.stream.device.library;
            let stream = lead.stream.raw;
            let gathered = view(
                self.gathered
                    .as_ref()
                    .context("LFM3 lacks gathered logits")?
                    .buffer,
                0,
                count * 128000 * 2,
            )?;
            let plane = |b: B, offset: usize| PeerPlane {
                source: b.ptr,
                destination: gathered.ptr.wrapping_byte_add(offset),
                rows: count as u64,
                row_bytes: stripe as u64,
                source_pitch: stripe as u64,
                destination_pitch: 2 * stripe as u64,
            };
            // SAFETY: each rank writes a disjoint vocabulary stripe of the lead's retained logit arena.
            lead.stream.device.run(|| unsafe {
                library.peer_push_planes(&[plane(source, 0)], None, 0, stream)
            })?;
            x.push_planes(1, DIRECT, &[plane(peer, stripe)])?;
            x.wait(0, DIRECT)?;
            // SAFETY: the gathered stripes completed before widening on the lead stream.
            lead.stream.device.run(|| unsafe {
                library.load_widen_bf16_f32(gathered.ptr, out.ptr, count * 128000, stream)
            })?;
            // In TP2 the next remote head must not replace its stripe before the widening is complete.
            x.signal(0, DIRECT)?;
            x.wait(1, DIRECT)?;
            Ok(out)
        } else {
            // A bucketed head graph holds only `_live` twins; the widen follows
            // it at the step's live count.
            let live_widen = live_rows::live_count();
            let work = || rank_head(lead, live_widen.is_none().then_some(out));
            if let Some(bank) = graphs.filter(|_| can_graph) {
                let key = Key::head(count, finish_layer.is_some());
                bank.run(
                    0,
                    &lead.stream,
                    key,
                    prewarm,
                    (&self.graph_coverage, mode, "head"),
                    work,
                )?;
            } else {
                work()?;
            }
            if let Some(rows) = live_widen {
                ensure!(rows <= count, "LFM3 live head rows exceed the bucket");
                let logits = view(lead.work.logits, 0, rows * 128000 * 2)?;
                // SAFETY: the head wrote these BF16 rows on the lead stream before this widen.
                lead.stream.device.run(|| unsafe {
                    lead.stream.device.library.load_widen_bf16_f32(
                        logits.ptr,
                        out.ptr,
                        rows * 128000,
                        lead.stream.raw,
                    )
                })?;
            }
            Ok(out)
        }
    }

    fn drain_ranks(&self) -> Result<()> {
        for r in &self.ranks {
            r.stream.drain()?
        }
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
            let expected_pinned = engine.ranks.iter().try_fold(0u64, |total, rank| {
                let bytes = rank.cache.layout.bms.as_ref().context("missing LFM3 BMS cache")?.seal_list.bytes()?;
                total.checked_add(bytes).context("LFM3 BMS pinned extent overflow")
            })?;
            let ledger = cuteafd_ffi::memory_ledger::snapshot();
            let bytes = ledger.by_owner(cuteafd_ffi::memory_ledger::Space::Pinned, -1)
                .get(cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER).copied().unwrap_or(0);
            let allocations: usize = ledger.rows.iter().filter(|row|
                row.key.space == cuteafd_ffi::memory_ledger::Space::Pinned &&
                row.key.owner == Some(cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER)
            ).map(|row| row.allocations).sum();
            ensure!(bytes as u64 == expected_pinned && allocations == ranks.len() * 2,
                "LFM3 prepared seal pinned allocations differ from admission");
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
                .map(|range| e.head_inner(range, live, None, None, false, e.mode_label()))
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
        // is idempotent; unproved drainage must never reach field drop.
        decode_graph::fatal_drain(self.shutdown(), "LFM3 engine teardown");
    }
}

fn is_full_attention(operator: &super::weights::Operator<'_>) -> bool {
    matches!(operator, super::weights::Operator::Gqa { sliding: false, .. })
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
    unit_tables: Option<Tables>,
    tokens: &'e [u32],
    upload_each_unit: bool,
    defer_last_finish: bool,
    prewarm: bool,
    graphs: Option<&'e Graphs<'a>>,
    mode: &'static str,
}

impl Step<'_, '_> {
    fn active_tables(&self) -> &Tables {
        self.unit_tables.as_ref().unwrap_or(self.tables)
    }
}

impl PrefillHooks for Step<'_, '_> {
    type Ticket = std::convert::Infallible;
    fn route(&self, _: usize) -> FfnRoute {
        FfnRoute::Local
    }
    fn begin_unit(&mut self, unit: &Unit) -> Result<()> {
        if self.upload_each_unit {
            let sliced = self.tables.slice(unit.rows.clone())?;
            let unit_tokens = &self.tokens[unit.rows.clone()];
            for rank in &self.engine.ranks {
                rank.work.upload(&rank.stream, &sliced, unit_tokens)?;
            }
            self.unit_tables = Some(sliced);
        }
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
        let tables = self.active_tables();
        for rank in &e.ranks {
            let sum = if e.exchange.is_some() {
                rank.work.norm
            } else {
                rank.work.delta
            };
            let work = || rank.operator_partial(layer, tables, prev_ffn.then_some(sum));
            if let Some(bank) = self.graphs {
                let full = is_full_attention(&rank.weights.blocks[layer].operator);
                bank.run(
                    rank.index,
                    &rank.stream,
                    Key::operator(layer, rows, tables.table_stride, full, prev_ffn),
                    self.prewarm,
                    (&e.graph_coverage, self.mode, "operator"),
                    work,
                )?;
            } else {
                work()?;
            }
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
            let work = || r.ffn_partial(layer, rows, sum(r));
            if let Some(bank) = self.graphs {
                bank.run(
                    r.index,
                    &r.stream,
                    Key::ffn(layer, rows),
                    self.prewarm,
                    (&e.graph_coverage, self.mode, "ffn"),
                    work,
                )?;
            } else {
                work()?;
            }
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
    use super::{decode_lane_bytes, retire, ReduceSlots, TerminalOwner, TerminalState};
    use anyhow::Result;
    use std::cell::{Cell, RefCell};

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
            for frontiers in [&[3126, 6097][..], &[5000, 6500, 7500], &[1024; 16]] {
                let padded = bucket_rows(frontiers.len(), 64);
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

        /// Official LFM3-1.7B schedule: full attention at these 6 of 24 layers.
        fn full_layers() -> Vec<bool> {
            (0..24).map(|l| [4, 8, 12, 16, 20, 23].contains(&l)).collect()
        }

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
                .map(|m| segment(m, m, if m == 0 { pages * 64 } else { 1 }))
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
            let full = full_layers();
            geometries
                .iter()
                .flat_map(|&(rows, stride)| decode_step_keys(&full, world, rows, stride))
                .collect()
        }

        #[test]
        fn prewarm_keys_equal_every_key_serving_can_produce() -> Result<()> {
            // (context, pool pages, decode rows, verify rows per sequence)
            let cases = [
                (262_144, 1 << 20, 64, VERIFY_ROWS_PER_SEQUENCE),
                (32_768, 1 << 20, 64, VERIFY_ROWS_PER_SEQUENCE),
                (262_144, 1000, 24, VERIFY_ROWS_PER_SEQUENCE),
                (8_192, 4096, 1, VERIFY_ROWS_PER_SEQUENCE),
                (2_048, 4096, 4, VERIFY_ROWS_PER_SEQUENCE),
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
            assert_eq!(VERIFY_ROWS_PER_SEQUENCE, 1);
            let plan = prewarm_geometries(64, VERIFY_ROWS_PER_SEQUENCE, 1 << 20, 262_144, false);
            let zero: Vec<_> = plan.iter().filter(|g| g.1 == 0).collect();
            assert_eq!(zero, [&(1, 0)]);
            assert!(plan.iter().all(|&(rows, stride)| (rows == 1) == (stride == 0)));
            let strides: BTreeSet<_> = plan.iter().map(|g| g.1).filter(|&s| s > 0).collect();
            assert_eq!(strides, BTreeSet::from([64, 128, 256, 512, 1024, 2048, 4096]));
            // Native 256K context: TP1 1 + 3 x 7 targets + 4 heads; TP2 per rank
            // 49 at one row, then 18 stride-free operators + 6 x 7 full operators
            // + 24 FFNs + 1 head per padded bucket.
            let geometries = plan.into_iter().collect();
            assert_eq!(keys(&geometries, 1).len(), 26);
            assert_eq!(keys(&geometries, 2).len(), 49 + 3 * (18 + 6 * 7 + 24 + 1));
            let short: BTreeSet<_> =
                prewarm_geometries(64, VERIFY_ROWS_PER_SEQUENCE, 1 << 20, 32_768, false).into_iter().collect();
            assert_eq!(keys(&short, 1).len(), 17);
            assert_eq!(keys(&short, 2).len(), 49 + 3 * (18 + 6 * 4 + 24 + 1));
        }

        #[test]
        fn zero_waste_prewarm_keys_the_shared_ladder() {
            // `on`: rungs [1, 4, 8, 16, 32, 48, 64]; stride zero still only at one row.
            let plan = prewarm_geometries(64, VERIFY_ROWS_PER_SEQUENCE, 1 << 20, 262_144, true);
            let rows: BTreeSet<_> = plan.iter().map(|g| g.0).collect();
            assert_eq!(rows, BTreeSet::from([1, 4, 8, 16, 32, 48, 64]));
            assert!(plan.iter().all(|&(rows, stride)| (rows == 1) == (stride == 0)));
            // Native 256K: TP1 1 + 6 x 7 targets + 7 heads; TP2 per rank 49 at one
            // row, then 18 + 6 x 7 + 24 + 1 per wider rung.
            let geometries = plan.into_iter().collect();
            assert_eq!(keys(&geometries, 1).len(), 50);
            assert_eq!(keys(&geometries, 2).len(), 49 + 6 * (18 + 6 * 7 + 24 + 1));
            let short: BTreeSet<_> =
                prewarm_geometries(64, VERIFY_ROWS_PER_SEQUENCE, 1 << 20, 32_768, true).into_iter().collect();
            assert_eq!(keys(&short, 1).len(), 32);
            assert_eq!(keys(&short, 2).len(), 49 + 6 * (18 + 6 * 4 + 24 + 1));
            // A 24-row decode budget clamps the top rung.
            let narrow: BTreeSet<_> = prewarm_geometries(24, VERIFY_ROWS_PER_SEQUENCE, 1 << 20, 32_768, true)
                .into_iter()
                .map(|g| g.0)
                .collect();
            assert_eq!(narrow, BTreeSet::from([1, 4, 8, 16, 24]));
        }
    }

    /// One queued operation of `Engine::reduce` on a rank's stream.
    #[derive(Clone, Copy)]
    enum Op {
        /// Copy this rank's partial into the peer's receive slot.
        Push(usize),
        /// Block until the peer's next push into this rank's slot lands.
        Wait(usize),
        /// `add` reads this rank's receive slot.
        Read(usize),
    }

    /// The queue order of `count` reductions as `Engine::reduce` issues them:
    /// both pushes, then each rank's wait and add.
    fn reductions(count: usize, mut slot: impl FnMut() -> usize) -> [Vec<Op>; 2] {
        let mut streams = [Vec::new(), Vec::new()];
        for _ in 0..count {
            let slot = slot();
            for stream in &mut streams {
                stream.push(Op::Push(slot));
            }
            for stream in &mut streams {
                stream.extend([Op::Wait(slot), Op::Read(slot)]);
            }
        }
        streams
    }

    /// Every push into a receive slot must happen after the receiver's reads
    /// of the earlier publications in that slot. Happens-before is in-order
    /// streams plus each wait joining its matching push (vector clocks).
    /// Returns the first push that may overwrite a slot the peer still reads.
    fn overwrite(streams: &[Vec<Op>; 2]) -> Option<String> {
        type Clock = [usize; 2];
        let mut at = [0usize; 2];
        let mut clock: [Clock; 2] = [[0; 2]; 2];
        // Per (destination rank, slot): every push clock in publication order.
        let mut pushes: [[Vec<Clock>; 2]; 2] = Default::default();
        let mut waited = [[0usize; 2]; 2];
        // Per (rank, slot): (publication index, clock) of every read.
        let mut reads: [[Vec<(usize, Clock)>; 2]; 2] = Default::default();
        loop {
            let mut progressed = false;
            for rank in 0..2 {
                let Some(&op) = streams[rank].get(at[rank]) else { continue };
                let mut now = clock[rank];
                now[rank] += 1;
                match op {
                    Op::Push(slot) => pushes[1 - rank][slot].push(now),
                    Op::Wait(slot) => {
                        let Some(push) = pushes[rank][slot].get(waited[rank][slot]) else { continue };
                        now = [now[0].max(push[0]), now[1].max(push[1])];
                        waited[rank][slot] += 1;
                    }
                    Op::Read(slot) => {
                        assert!(waited[rank][slot] > 0, "read before any wait");
                        reads[rank][slot].push((waited[rank][slot] - 1, now));
                    }
                }
                clock[rank] = now;
                at[rank] += 1;
                progressed = true;
            }
            if !progressed {
                break;
            }
        }
        assert!(at.iter().zip(streams).all(|(&i, s)| i == s.len()), "reductions deadlock");
        for reader in 0..2 {
            for slot in 0..2 {
                for (index, push) in pushes[reader][slot].iter().enumerate() {
                    if let Some((read, _)) = reads[reader][slot]
                        .iter()
                        .find(|(read, clock)| *read < index && clock[reader] > push[reader])
                    {
                        return Some(format!(
                            "push {index} into rank {reader} slot {slot} races its read of publication {read}"
                        ));
                    }
                }
            }
        }
        None
    }

    #[test]
    fn alternating_reduce_slots_never_overwrite_a_slot_the_peer_still_reads() {
        // Embedding plus operator and FFN reductions of 24 layers, over three steps.
        let count = 3 * (1 + 2 * 24);
        let slots = ReduceSlots::default();
        let streams = reductions(count, || slots.next());
        assert_eq!(overwrite(&streams), None);
        // A single reused slot without the reverse barrier races the peer's add.
        assert!(overwrite(&reductions(count, || 0)).is_some());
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
