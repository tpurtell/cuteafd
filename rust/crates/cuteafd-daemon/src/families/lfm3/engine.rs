//! Private RTX target execution over packed units with one alternating two-slot exchange.
use super::{
    backend::VERIFY_ROWS_PER_SEQUENCE,
    live_rows,
    batch::{decode_stride_ladder, Tables},
    graphs::{decode_step_keys, Graphs, Key},
    prefix::Prefix,
    programs::RankPrograms,
    rank::Rank,
    storage::{Cache, CacheLayout},
    weights::Weights,
    workspace::Workspace,
};
use crate::shared::prefill_pipeline::{self, FfnRoute, PrefillHooks, Unit, UnitSegment};
use crate::shared::{
    decode_graph::{
        self,
        census::LaunchCoverage,
        device::Cycle,
    },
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
    families::lfm3::{cache::KvFormats, Config},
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
    /// The slot the next reduction uses: a full decode step's starting parity.
    fn start(&self) -> usize {
        self.0.get()
    }
}

/// Byte range of gathered-logit plane `plane` for `rows` head rows inside the
/// lead's `GATHER_PLANES` x `head_rows` arena (`gathered_logit_bytes`).
fn gather_plane_range(head_rows: usize, plane: usize, rows: usize) -> Result<Range<usize>> {
    ensure!(
        plane < cuteafd_loader::families::lfm3::GATHER_PLANES && rows > 0 && rows <= head_rows,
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

pub struct Engine<'a> {
    // Engine Drop publishes aborts and drains before Graphs Drop or any
    // exchange, stream, or buffer retirement.
    terminal: Cell<TerminalState>,
    graphs: Option<Graphs<'a>>,
    exchange: Option<PeerExchange<'a>>,
    reduce_slots: ReduceSlots,
    gathered: Option<Allocation<'a>>,
    /// A full TP2 decode step published its head without the reverse
    /// acknowledgement (its successor's reductions order plane reuse). The
    /// next standalone head, which has no such reduction, acknowledges first.
    head_ack: Cell<bool>,
    logits: Allocation<'a>,
    pub(crate) graph_coverage: LaunchCoverage,
    /// Zero-waste `*d_live_rows` bucketed decode (`live_rows::resolve`): every
    /// rank bound its `_live` twins and graphed decode steps pad to the
    /// shared ladder.
    live: bool,
    pub ranks: Vec<Rank<'a>>,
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
        let decode_lane_bytes = decode_lane_bytes(cap.head_rows, cap.rows)?;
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
        let device = ranks[0].stream.device;
        let exchange = if world == 2 {
            let rank = |i: usize| RankDevice {
                device: devices[i],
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
            .then(|| -> Result<_> {
                let bytes = cuteafd_loader::families::lfm3::gathered_logit_bytes(cap.head_rows, 128000)
                    .context("LFM3 gathered logit extent overflow")?;
                Allocation::new(device, bytes, Tag::workspace("lfm3/gathered-logits"))
            })
            .transpose()?;
        let logits = Allocation::new(device, bytes * 4, Tag::workspace("lfm3/f32-logits"))?;
        Ok(Self {
            terminal: Cell::new(TerminalState::Active),
            graphs: None,
            exchange,
            reduce_slots: ReduceSlots::default(),
            gathered,
            head_ack: Cell::new(false),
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
                    self.head_inner(end - 1..end, live, None, None, false, mode, None)
                },
                &mut consume,
            )
        })
    }

    /// Execute forward and terminal vocabulary head together inside one graph cycle.
    /// A full TP1 decode step is one executable: target, last finish, head and widen.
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
            let lead = &self.ranks[0];
            let full = full_step_rows(
                tables,
                tokens.len(),
                &head_rows,
                head_live,
                lead.work.capacity,
                lead.work.head_rows,
            );
            // A bucketed step reads its live count on device from each rank's
            // header, ordered after the tables on the rank stream.
            let header = (self.live && self.graphs.is_some() && cycle.is_some())
                .then(|| cuteafd_ffi::DecodeStepHeader::new(live_tokens, tokens.len(), false))
                .transpose()?;
            if let (Some((bank, cycle)), Some(rows), 1) =
                (self.graphs.as_ref().zip(cycle), full, self.ranks.len())
            {
                // Uploads stay outside capture; the body reads the stable device tables.
                lead.work.upload(&lead.stream, tables, tokens)?;
                if let Some(header) = &header {
                    lead.work.upload_header(&lead.stream, header)?;
                }
                let live = header.map(|_| live_tokens);
                let _live = live_rows::scope(live);
                let unit = step_unit(segments, rows, layers);
                let out = view(self.logits.buffer, 0, rows * 128000 * 4)?;
                // One body for first-touch eager, capture and every fallback: no
                // upload, nested graph or host-state change; one last finish and,
                // unless bucketed, the widen.
                let body = || {
                    self.run_single_unit(tables, tokens, &unit, None, true, false, mode)?;
                    let logits = lead.finish_block_and_logits(layers - 1, rows, lead.work.delta)?;
                    match live {
                        Some(_) => Ok(()),
                        None => self.widen(lead, logits, out, rows),
                    }
                };
                let key = Key::decode_step(rows, tables.table_stride);
                bank.cycle(&self.ranks, cycle, || {
                    bank.run(
                        0,
                        &lead.stream,
                        key,
                        prewarm,
                        (&self.graph_coverage, mode, "decode_step"),
                        body,
                    )
                })?;
                if let Some(live) = live {
                    self.live_widen(lead, live, rows, out)?;
                }
                // A replay skips the host body: the retained F32 view is written on
                // the lead stream either way.
                return Ok(out);
            }
            if let Some((bank, cycle)) = self.graphs.as_ref().zip(cycle).filter(|_| self.ranks.len() == 2) {
                for r in &self.ranks {
                    r.work.upload(&r.stream, tables, tokens)?;
                    if let Some(header) = &header {
                        r.work.upload_header(&r.stream, header)?;
                    }
                }
                let _live = live_rows::scope(header.map(|_| live_tokens));
                let unit = step_unit(segments, tokens.len(), layers);
                // A full step publishes its head into the plane of its starting parity.
                let plane = full.map(|_| self.reduce_slots.start());
                bank.cycle(&self.ranks, cycle, || {
                    self.run_single_unit(tables, tokens, &unit, Some(bank), true, prewarm, mode)?;
                    self.head_inner(
                        head_rows,
                        head_live,
                        Some(layers - 1),
                        Some(bank),
                        prewarm,
                        mode,
                        plane,
                    )
                })
            } else {
                self.forward_inner(tables, tokens, segments, None, false, false, mode)?;
                self.head_inner(head_rows, head_live, None, None, false, mode, None)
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
        // TP1 graphs only the whole decode step (`verify_and_head_with`).
        if let Some((bank, cycle)) = self.graphs.as_ref().zip(cycle).filter(|_| self.ranks.len() == 2) {
            bank.cycle(&self.ranks, cycle, || {
                self.run_single_unit(tables, tokens, &unit, Some(bank), defer_last_finish, prewarm, mode)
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
        ensure!(
            graphs.is_none() || self.ranks.len() == 2,
            "LFM3 TP1 graphs only its whole decode step"
        );
        let mut step = Step {
            engine: self,
            tables,
            unit_tables: None,
            tokens,
            upload_each_unit: false,
            defer_last_finish,
            prewarm,
            graphs,
            mode,
        };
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
        self.execute(|| self.head_inner(rows, live, None, None, false, self.mode_label(), None))
    }

    /// `step_plane` marks the head of a full TP2 decode step: it publishes into
    /// that gathered plane (the step's starting reduce parity) and leaves the
    /// reverse acknowledgement to the next step's reductions. Any other head
    /// is standalone: plane 0, acknowledged before and after its publication.
    #[allow(clippy::too_many_arguments)]
    fn head_inner(
        &self,
        rows: Range<usize>,
        live: usize,
        finish_layer: Option<usize>,
        graphs: Option<&Graphs<'a>>,
        prewarm: bool,
        mode: &'static str,
        step_plane: Option<usize>,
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
                self.widen(rank, logits, f32_out, count)?;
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
            let step = step_plane.filter(|_| finish_layer.is_some() && can_graph);
            let plane = self.gather_plane(step.unwrap_or(0), count)?;
            if step.is_none() && self.head_ack.replace(false) {
                // The last full step left its plane unacknowledged and no
                // reduction follows it here: rank 1 waits for that widen.
                x.signal(0, DIRECT)?;
                x.wait(1, DIRECT)?;
            }
            for rank in &self.ranks {
                self.gather_send(x, rank, count, plane)?;
            }
            self.gather_widen(x, count, plane, out)?;
            if step.is_some() {
                // The next step's reductions order rank 1's next write into this
                // plane after the widen; the step after that reuses it.
                self.head_ack.set(true);
            } else {
                // The next remote head must not replace its stripe before the widening is complete.
                x.signal(0, DIRECT)?;
                x.wait(1, DIRECT)?;
            }
            Ok(out)
        } else {
            // A TP1 head graphs only inside its whole decode step.
            ensure!(graphs.is_none(), "LFM3 TP1 graphs only its whole decode step");
            rank_head(lead, Some(out))?;
            Ok(out)
        }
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
    use super::{decode_lane_bytes, full_step_rows, retire, ReduceSlots, Tables, TerminalOwner, TerminalState};
    use cuteafd_loader::families::lfm3::{GATHER_PLANES, REDUCE_SLOTS};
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
            // Native 256K context: TP1 1 + 3 x 7 whole decode steps; TP2 per rank
            // 49 at one row, then 18 stride-free operators + 6 x 7 full operators
            // + 24 FFNs + 1 head per padded bucket.
            let geometries = plan.into_iter().collect();
            assert_eq!(keys(&geometries, 1).len(), 22);
            assert_eq!(keys(&geometries, 2).len(), 49 + 3 * (18 + 6 * 7 + 24 + 1));
            let short: BTreeSet<_> =
                prewarm_geometries(64, VERIFY_ROWS_PER_SEQUENCE, 1 << 20, 32_768, false).into_iter().collect();
            assert_eq!(keys(&short, 1).len(), 13);
            assert_eq!(keys(&short, 2).len(), 49 + 3 * (18 + 6 * 4 + 24 + 1));
        }

        #[test]
        fn zero_waste_prewarm_keys_the_shared_ladder() {
            // `on`: rungs [1, 4, 8, 16, 32, 48, 64]; stride zero still only at one row.
            let plan = prewarm_geometries(64, VERIFY_ROWS_PER_SEQUENCE, 1 << 20, 262_144, true);
            let rows: BTreeSet<_> = plan.iter().map(|g| g.0).collect();
            assert_eq!(rows, BTreeSet::from([1, 4, 8, 16, 32, 48, 64]));
            assert!(plan.iter().all(|&(rows, stride)| (rows == 1) == (stride == 0)));
            // Native 256K: TP1 1 + 6 x 7 whole decode steps; TP2 per rank 49 at
            // one row, then 18 + 6 x 7 + 24 + 1 per wider rung.
            let geometries = plan.into_iter().collect();
            assert_eq!(keys(&geometries, 1).len(), 43);
            assert_eq!(keys(&geometries, 2).len(), 49 + 6 * (18 + 6 * 7 + 24 + 1));
            let short: BTreeSet<_> =
                prewarm_geometries(64, VERIFY_ROWS_PER_SEQUENCE, 1 << 20, 32_768, true).into_iter().collect();
            assert_eq!(keys(&short, 1).len(), 25);
            assert_eq!(keys(&short, 2).len(), 49 + 6 * (18 + 6 * 4 + 24 + 1));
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

    /// The per-rank stream of one full decode step from `start`: the
    /// embedding plus two reductions per layer, then the head gathered into
    /// the plane of the starting parity without a reverse acknowledgement.
    fn full_step(streams: &mut order::Streams, layers: usize, start: usize) {
        for (rank, stream) in streams.iter_mut().enumerate() {
            for k in 0..1 + 2 * layers {
                stream.extend(order::reduce(rank, (start + k) % REDUCE_SLOTS));
            }
            stream.extend(order::gather(rank, start));
        }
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
                full_step(&mut streams, layers, start);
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
            full_step(&mut fixed, layers, 0);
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
        full_step(&mut barriered, 24, 0);
        order::standalone(&mut barriered, true);
        order::standalone(&mut barriered, false);
        full_step(&mut barriered, 24, 1);
        full_step(&mut barriered, 24, 0);
        order::standalone(&mut barriered, true);
        assert_eq!(order::check(&barriered), Ok(()));
        // Without the leading acknowledgement the standalone head races plane 0.
        let mut missing = order::Streams::default();
        full_step(&mut missing, 24, 0);
        order::standalone(&mut missing, false);
        assert!(order::check(&missing).unwrap_err().contains("races"));
    }

    /// Two equal, disjoint planes inside the admitted arena.
    #[test]
    fn gathered_planes_are_equal_disjoint_slices_of_the_admitted_arena() -> Result<()> {
        use super::gather_plane_range;
        for head_rows in [1, 4, 64] {
            let total = cuteafd_loader::families::lfm3::gathered_logit_bytes(head_rows, 128000).unwrap();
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
