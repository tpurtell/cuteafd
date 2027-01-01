//! Ling-3.3-flash under the shared scheduler, which owns admission, batching, token selection and acceptance.
use super::{
    draft::Drafter,
    engine::{Engine, Frame},
    host::{Call, Host, Job, Rows, Taps},
    layers::Schedule,
    owners::Owner,
    pools::{self, IndexTable, UNIT_ROWS},
    prefill::{self, Runner},
    tables::{text_positions, Kept, Span},
};
use crate::shared::{
    bms_seal::{BmsPageSealer, BmsSeal, SealSite},
    experts::cache::{in_online_step, OnlineCacheTelemetry},
    peer_split::TerminalOwner,
    prefill_packing::{self, Limits, MemberOutcome, PackingMode},
    prefill_pipeline::{FfnRoute, Unit},
    prefix::{HostCopyEngine, PrefixArgs},
    memory_report::ready,
    probe::{ProbeRef, ScoreLogits, ScoringRows},
    qwen::scheduler::{self, DraftSeq, DraftTiming, PrefillSeq, Prompt, Verified},
    spark_waves,
    speculation::dflash::TAP_ROWS,
    token_io::{DeviceLogits, TokenSelector},
};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_engine::{media::{round_frontier, EmbeddingCache, EncodeJob, MediaChunk, RequestMedia}, prefix::{PrefixCache, PrefixFamily, RefPagePool}};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_placement::placement::{graph_reserve::Resolved, planner::{CoordinatorDevices, Receipt, ResolvedPlan}};
use std::{cell::{Cell, RefCell}, ops::Range, path::Path, rc::Rc};

/// How the chat template opens a message.
const MESSAGE_STARTS: [&str; 1] = ["<role>"];

/// T, H and W of a request's rows. After an image a row's position is no longer its place in the sequence, so a request keeps
/// them to its end.
pub trait RowPositions {
    /// Three numbers for each of the rows `start..start + rows`.
    fn rows(&self, start: usize, rows: usize) -> Result<Vec<i64>>;
}

/// The tower's side of a request (#1401).
pub trait Media {
    fn prepare(&self, job: NativeRequest, tokens: Vec<u32>, context: usize) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)>;
    /// None for a request of text alone, whose rows have their place in the sequence on all three axes.
    fn positions(&self, tokens: &[u32], job: &NativeRequest, media: &RequestMedia) -> Result<Option<Rc<dyn RowPositions>>>;
    fn probe_features(&self, prompt: &Prompt, media: &mut RequestMedia, cache: &mut EmbeddingCache, snapshot: &Path) -> Result<()>;
}

impl RowPositions for super::media::Positions {
    fn rows(&self, start: usize, rows: usize) -> Result<Vec<i64>> { self.rows(start, rows) }
}

/// The still processor is present only for an admitted encoder.
pub struct RequestProcessor {
    pub still: Option<super::media::StillProcessor>,
    pub vocab: u32,
    pub hidden: usize,
}

impl Media for RequestProcessor {
    fn prepare(&self, job: NativeRequest, tokens: Vec<u32>, context: usize) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
        if let Some(still) = &self.still {
            return still.prepare(job, tokens, context);
        }
        ensure!(job.media.is_empty() && job.images.is_empty() && job.image_groups.is_empty() && job.audio.is_empty(),
            "this Ling-3.3 server has no vision tower");
        ensure!(tokens.len() <= context, "a prompt of {} tokens in a context of {context}", tokens.len());
        let keys = cuteafd_engine::media::MediaKeys::new(&tokens, self.vocab, &[])?;
        let media = RequestMedia::new(Vec::new(), self.hidden, tokens.len())?;
        Ok((Prompt { job, tokens, keys }, media, Vec::new()))
    }
    fn positions(&self, tokens: &[u32], job: &NativeRequest, media: &RequestMedia) -> Result<Option<Rc<dyn RowPositions>>> {
        if media.spans().is_empty() { return Ok(None); }
        let processor = self.still.as_ref().context("Ling-3.3 image spans without a tower")?;
        Ok(Some(Rc::new(processor.positions(tokens, job, media)?)))
    }
    fn probe_features(&self, prompt: &Prompt, _: &mut RequestMedia, _: &mut EmbeddingCache, _: &Path) -> Result<()> {
        ensure!(prompt.job.probe.as_ref().is_none_or(|p| !p.spec.feature_scoring()), "Ling-3.3 has no external media feature scorer");
        Ok(())
    }
}

/// A request's place in the caches.
#[derive(Clone, Default)]
pub struct Placement {
    pub slot: usize,
    /// Its units ([`pools`]), which the prefix cache calls pages.
    pub pages: Vec<u32>,
    pub len: usize,
    /// Computed anew from the request on every admission, so a snapshot does not have them.
    pub positions: Option<Rc<dyn RowPositions>>,
    pub media: Option<RequestMedia>,
}

impl Placement {
    pub(super) fn positions(&self, start: usize, rows: usize) -> Result<Vec<i64>> {
        match &self.positions { Some(positions) => positions.rows(start, rows), None => Ok(text_positions(start, rows)) }
    }
}

impl scheduler::Placement for Placement {
    fn len(&self) -> usize { self.len }
    fn set_len(&mut self, len: usize) { self.len = len; }
    fn units(&self) -> &[u32] { &self.pages }
    fn slot(&self) -> i32 { self.slot as i32 }
    fn spans(&self) -> &[cuteafd_core::MediaSpan] { self.media.as_ref().map_or(&[], |media| media.spans()) }
}

/// The prefix cache's side of a deployment (`prefix.rs`, #1399): snapshots of records, index keys, recurrent states and open
/// blocks.
pub trait Snapshots<'a> {
    type Family: PrefixFamily<(), Placement = Placement>;
    /// The family and its cache for `lanes` lanes, and what it has allocated on the cards under the plan's names. `table`
    /// is the one the steps upload: units that a request gets later are bound there. `drafter`'s rings begin and end with
    /// the requests.
    fn open(&self, engine: &Engine<'a>, drafter: Option<Rc<Drafter<'a>>>, table: Rc<RefCell<IndexTable>>, sizes: &Sizes, args: &PrefixArgs, lanes: usize)
        -> Result<(Self::Family, PrefixCache<HostCopyEngine<'a>, ()>, Vec<Owner>)> {
        let (family, cache, owners, _) = self.open_with_spark(engine, drafter, table, sizes, args, lanes, None)?;
        Ok((family, cache, owners))
    }

    /// As [`Self::open`], optionally attaching a Spark `#1519` KV-tier spec and returning
    /// `(family, cache, owners, reported_bytes)`.
    #[allow(clippy::too_many_arguments)]
    fn open_with_spark(
        &self,
        engine: &Engine<'a>,
        drafter: Option<Rc<Drafter<'a>>>,
        table: Rc<RefCell<IndexTable>>,
        sizes: &Sizes,
        args: &PrefixArgs,
        lanes: usize,
        spark: Option<crate::shared::prefix::SparkKvTierSpec>,
    ) -> Result<(Self::Family, PrefixCache<HostCopyEngine<'a>, ()>, Vec<Owner>, u64)>;

    /// All KV/index and positional mark allocations for `fallback_ddr5` (`KV_TIER=spark-ddr5`).
    fn all_allocations(&self, family: &Self::Family) -> Vec<Rc<crate::shared::memory::device::Allocation<'a>>>;

    /// Positional mark arenas only for `mark_host_ddr5` (`KV_TIER=spark`).
    fn mark_allocations(&self, family: &Self::Family) -> Vec<Rc<crate::shared::memory::device::Allocation<'a>>>;
}

/// The rows of a prefill call.
pub(super) struct Rowset<'r> {
    pub(super) tokens: Vec<u32>,
    /// By sequence: its rows in the call, the position of the first one, and its images.
    pub(super) parts: Vec<(Range<usize>, usize, Option<&'r RequestMedia>)>,
    /// A single sequence wants the logits of its last rows; of several, each gets its last one.
    pub(super) logit_rows: usize,
    pub(super) taps: Vec<Rows>,
}

/// The part of `wanted` that lies in `unit`, counted from the unit's first row.
fn within(wanted: Rows, unit: &Range<usize>) -> Option<Rows> {
    let (first, end) = (wanted.first.max(unit.start), (wanted.first + wanted.rows).min(unit.end));
    (first < end).then(|| Rows { first: first - unit.start, rows: end - first, to: wanted.to + first - wanted.first })
}

impl Rowset<'_> {
    pub(super) fn job(&self, unit: &Unit, decode: bool) -> Result<Job> {
        let mut media = MediaChunk::default();
        for (rows, start, images) in &self.parts {
            let (first, end) = (rows.start.max(unit.rows.start), rows.end.min(unit.rows.end));
            let Some(images) = images.filter(|images| first < end && !images.spans().is_empty()) else { continue };
            let mut part = MediaChunk::default();
            images.write_chunk(start + first - rows.start, start + end - rows.start, &mut part)?;
            media.indices.extend(part.indices.iter().map(|row| row + (first - unit.rows.start) as u32));
            media.features.append(&mut part.features);
        }
        let heads = match unit.segments.is_empty() {
            true => within(Rows { first: self.tokens.len() - self.logit_rows, rows: self.logit_rows, to: 0 }, &unit.rows).into_iter().collect(),
            false => unit.segments.iter().enumerate().map(|(to, segment)| Rows { first: segment.rows.end - 1, rows: 1, to }).collect(),
        };
        Ok(Job { decode, warm_up: false, tokens: self.tokens[unit.rows.clone()].to_vec(), media, heads, sent: None, hot: None,
            taps: self.taps.iter().filter_map(|&tap| within(tap, &unit.rows)).collect(),
            origins: unit.reply_origins()?.map(std::sync::Arc::new) })
    }
}

struct Units<'r, 'a> {
    engine: &'r Engine<'a>,
    host: &'r mut Host<'a>,
    table: &'r IndexTable,
    rows: &'r Rowset<'r>,
}

impl Runner for Units<'_, '_> {
    type Frame = (Frame, Job);
    fn route(&self, layer: usize) -> FfnRoute { if self.host.on_card(layer) { FfnRoute::Local } else { FfnRoute::Spark } }
    fn begin(&mut self, unit: &Unit, spans: &[Span<'_>], ends: &[usize]) -> Result<Self::Frame> {
        for pair in self.host.pairs() { pair.begin_unit(unit.slot, unit.index, unit.rows.len())?; }
        Ok((self.engine.begin_prefill(unit.slot, self.table, spans, ends)?, self.rows.job(unit, false)?))
    }
    fn run(&mut self, _: &Unit, (frame, job): &mut Self::Frame, ops: Range<usize>) -> Result<()> {
        self.engine.run(frame, ops, &mut Call { engine: self.engine, host: self.host, job })?;
        // SAFETY: a range that sends experts ends behind the shared expert, on the lead's stream, and no other unit has
        // run since.
        unsafe { self.host.enqueue_split(job, self.engine.cfg.hidden, &self.engine.lead().stream) }
    }
    fn finish(&mut self, unit: &Unit, _: Self::Frame) -> Result<()> {
        self.host.pairs().try_for_each(|pair| pair.finish_unit(unit.slot, unit.index))
    }
}

pub use crate::shared::draft::state::DraftState;

/// The sizes the plan has fixed.
#[derive(Debug, Clone, Copy)]
pub struct Sizes {
    pub slots: usize,
    pub decode_rows: usize,
    pub context: usize,
    pub prefill: prefill::Limits,
    /// Snapshots kept on the card.
    pub marks: usize,
    /// Pinned main memory that the plan has admitted for copies of snapshots. 0: none are kept there.
    pub host_bytes: u64,
}

/// The memory plan of a launch, and its cards.
pub struct Memory {
    pub plan: ResolvedPlan,
    pub devices: Vec<i32>,
}

pub struct Backend<'a, M, X> {
    host: RefCell<Host<'a>>,
    /// The host's taps are a second handle on it.
    drafter: Option<Rc<Drafter<'a>>>,
    engine: Engine<'a>,
    table: Rc<RefCell<IndexTable>>,
    media: M,
    snapshots: X,
    sizes: Sizes,
    memory: Memory,
    /// The snapshots of the prefix cache.
    marks: RefCell<Vec<Owner>>,
    packing: PackingMode,
    /// Rows of the last step whose rows could be rejected.
    pending: Cell<usize>,
    profile: RefCell<[f64; 2]>,
    failed: Cell<bool>,
    /// Optional admitted `#1519` Spark KV-tiering spec (`KV_TIER=spark|spark-ddr5`).
    spark_kv_tier: RefCell<crate::shared::prefix::SparkKvTierSlot>,
    spark_kv_topology: String,
    host_quota_bytes: u64,
    explicit_host_budget: bool,
    planned_host_vault: Option<cuteafd_core::prefix::KvTierHostVaultPlan>,
}

impl<M, X> Drop for Backend<'_, M, X> {
    fn drop(&mut self) { self.terminate(); }
}

/// Rows that a call appends go only to units that no snapshot and no other request shares, and whose index page is in
/// the sequence's place.
fn check_append(placement: &Placement, rows: usize, pool: &RefPagePool, table: &IndexTable) -> Result<()> {
    ensure!(rows > 0, "a Ling-3.3 step without rows for slot {}", placement.slot);
    ensure!(pool.page_rows() == UNIT_ROWS, "Ling-3.3's cache has pages of {} rows, not units of {UNIT_ROWS}", pool.page_rows());
    let written = placement.len / UNIT_ROWS..pools::units(placement.len + rows);
    for unit in written.clone() {
        let id = *placement.pages.get(unit).with_context(|| format!("Ling-3.3 slot {} has no unit for row {}", placement.slot, unit * UNIT_ROWS))?;
        ensure!((id as usize) < pool.capacity() && pool.refs(id) == 1, "Ling-3.3 would write unit {id}, which others read");
    }
    table.check(&placement.pages, written)
}

impl<'a, M, X> Backend<'a, M, X> {
    /// `table` is [`Engine::index_table`]'s.
    #[allow(clippy::too_many_arguments)]
    pub fn new(engine: Engine<'a>, host: Host<'a>, table: IndexTable, media: M, snapshots: X, sizes: Sizes, memory: Memory, packing: PackingMode) -> Self {
        Self { host: RefCell::new(host), drafter: None, engine, table: Rc::new(RefCell::new(table)), media, snapshots, sizes, memory, marks: RefCell::default(),
            packing, pending: Cell::new(0), profile: RefCell::default(), failed: Cell::new(false),
            spark_kv_tier: RefCell::new(crate::shared::prefix::SparkKvTierSlot::Unadmitted),
            spark_kv_topology: String::new(), host_quota_bytes: 0, explicit_host_budget: false, planned_host_vault: None }
    }

    /// Attaches the admitted `#1519` Spark KV-tiering spec and coordinator host prefix quota
    /// (for vaulted positional marks under `KV_TIER=spark`, and DDR5 fallback + marks under
    /// `KV_TIER=spark-ddr5`).
    pub fn with_spark_kv_tier(
        mut self,
        spec: crate::shared::prefix::SparkKvTierSpec,
        topology: String,
        host_quota_bytes: u64,
        explicit_host_budget: bool,
        planned_host_vault: Option<cuteafd_core::prefix::KvTierHostVaultPlan>,
    ) -> Self {
        self.spark_kv_tier = RefCell::new(crate::shared::prefix::SparkKvTierSlot::Ready(spec));
        self.spark_kv_topology = topology;
        self.host_quota_bytes = host_quota_bytes;
        self.explicit_host_budget = explicit_host_budget;
        self.planned_host_vault = planned_host_vault;
        self
    }

    /// Attaches the planner-admitted `#1521`/`#1623` `KvTierHostVaultPlan` for `KV_TIER=host-ddr5`
    /// non-tautological startup receipt parity.
    pub fn with_planned_kv_tier_host(
        mut self,
        plan: cuteafd_core::prefix::KvTierHostVaultPlan,
    ) -> Self {
        self.planned_host_vault = Some(plan);
        self
    }

    pub fn engine(&self) -> &Engine<'a> { &self.engine }
    pub fn sizes(&self) -> Sizes { self.sizes }
    pub fn memory(&self) -> &Memory { &self.memory }

    /// From now on the steps hand `drafter` the states it reads, and requests draft with it. The engine's list has its taps.
    pub fn attach_drafter(&mut self, drafter: Drafter<'a>) {
        let drafter = Rc::new(drafter);
        self.host.borrow_mut().taps = Some(Box::new(drafter.clone()));
        self.drafter = Some(drafter);
    }

    /// A step boundary without a scheduler: commits the swaps that are ready unless a round holds the map, and returns the
    /// counters. `None` without `EXPERT_SWAP_BOUNDARY=on`.
    pub fn tick_experts(&self) -> Result<Option<OnlineCacheTelemetry>> {
        self.guarded(|host| {
            host.tick_online_expert_cache()?;
            Ok(host.online_expert_cache_telemetry())
        })
    }

    pub fn drafter(&self) -> Result<&Drafter<'a>> { self.drafter.as_deref().context("Ling-3.3 has no drafter") }

    /// What the drafter has allocated, under the plan's names.
    pub fn draft_receipts(&self) -> Result<Vec<Receipt>> {
        self.drafter.as_ref().map_or(Ok(Vec::new()), |drafter| drafter.allocation_receipts(CoordinatorDevices::new(&self.memory.devices)?))
    }

    /// The host's side, for the memory report and for whoever adds a drafter.
    pub fn host(&self) -> std::cell::RefMut<'_, Host<'a>> { self.host.borrow_mut() }

    /// A buffer of GPU `gpu`, once every step that is queued there has run.
    pub fn read(&self, gpu: usize, buffer: cuteafd_ffi::CuteafdDeviceBuffer, out: &mut [u8]) -> Result<()> {
        Ok(self.engine.gpus[gpu].stream.copy_d2h(out, buffer)?)
    }

    /// Stops the Sparks and the drafter, waits for the GPUs and gives the link back. Nothing runs afterwards.
    fn terminate(&self) {
        if self.failed.replace(true) { return; }
        let mut host = self.host.borrow_mut();
        // A stream may wait for a reply that never comes; this releases it.
        let mut spark = host.spark.take();
        #[cfg(test)]
        let test_exchange = host.test_exchange.take();
        // A drafter on GPU 1 and the stream of GPU 0 wait for each other, too.
        let drafter = self.drafter.as_ref().map(|drafter| &drafter.common as &dyn TerminalOwner);
        let others = host.pairs().map(|pair| &pair.routes as &dyn TerminalOwner).chain(drafter).collect::<Vec<_>>();
        let drained = self.engine.stop(&others, || spark.as_mut().map_or(Ok(()), |spark| spark.terminal_quiesce()));
        if drained.is_err() { self.engine.lead().stream.device.library.quarantine_module_after_failed_drain(); }
        crate::shared::decode_graph::fatal_drain(drained, "Ling-3.3");
        let repack_drained = self.engine.lead().stream.device.run(|| host.drain_online_repack_shutdown());
        if repack_drained.is_err() { self.engine.lead().stream.device.library.quarantine_module_after_failed_drain(); }
        crate::shared::decode_graph::fatal_drain(repack_drained, "Ling-3.3 online repack");
        // Deregister all Spark RDMA MRs (including prefill RequestPlanes over `gpu.waves`)
        // before `spark` drops and before `engine` can free `gpu.waves`.
        let released = spark.as_mut().map_or(Ok(()), |spark| {
            self.engine.lead().stream.device.run(|| {
                spark.terminal_drain_copies()?;
                spark.terminal_release()
            })
        });
        if released.is_err() { self.engine.lead().stream.device.library.quarantine_module_after_failed_drain(); }
        crate::shared::decode_graph::fatal_drain(released, "Ling-3.3");
        drop(spark);
        #[cfg(test)]
        drop(test_exchange);
    }

    /// An error if anything that a step waits for has stopped. The scheduler asks before every round, and every step before it
    /// queues anything.
    fn check_live(&self) -> Result<()> {
        ensure!(!self.failed.get(), "Ling-3.3 has stopped after an error");
        if let Some(halves) = &self.engine.halves { halves.require_live()?; }
        self.host.borrow().pairs().try_for_each(|pair| pair.routes.require_live())?;
        if let Some(drafter) = &self.drafter { drafter.common.require_live()?; }
        spark_waves::healthy()
    }

    /// A step that broke off, by an error or a panic, may have left the card waiting for the Sparks, and states half written.
    /// Everything stops then.
    fn guarded<T>(&self, step: impl FnOnce(&mut Host<'a>) -> Result<T>) -> Result<T> {
        crate::shared::experts::rtx::pair::submit(|| self.check_live(), || { self.terminate(); Ok(()) }, || {
            let out = step(&mut self.host.borrow_mut())?;
            spark_waves::healthy()?;
            Ok(out)
        })
    }

    fn logits(&self, rows: usize) -> Result<DeviceLogits> {
        let vocab = self.engine.cfg.vocab;
        Ok(DeviceLogits { ptr: self.engine.logits()?.ptr, rows, vocab, stride: vocab, stream: self.engine.lead().stream.raw, greedy: None })
    }

    fn drafts(&self) -> bool { self.host.borrow().taps.is_some() }

    /// Prefills one sequence, or several in one unit, and advances them.
    fn prefill(&self, sequences: &mut [(&mut Placement, &[u32])], logit_rows: usize, taps: Vec<Rows>, pool: &RefPagePool) -> Result<()> {
        self.prefill_within(&self.sizes.prefill, sequences, logit_rows, taps, pool)
    }

    /// Prefills a sequence with one unit after the other, whatever the launch has in flight: the run that a self-test
    /// compares the units in flight with.
    pub fn prefill_alone(&self, placement: &mut Placement, tokens: &[u32], pool: &RefPagePool) -> Result<()> {
        if tokens.is_empty() { return Ok(()); }
        self.prefill_within(&prefill::Limits { waves: 1, ..self.sizes.prefill }, &mut [(placement, tokens)], 0, Vec::new(), pool)
    }

    fn prefill_within(&self, limits: &prefill::Limits, sequences: &mut [(&mut Placement, &[u32])], logit_rows: usize, taps: Vec<Rows>,
        pool: &RefPagePool) -> Result<()> {
        let table = self.table.borrow();
        for (placement, tokens) in sequences.iter() { check_append(placement, tokens.len(), pool, &table)?; }
        let positions = sequences.iter().map(|(placement, tokens)| placement.positions(placement.len, tokens.len())).collect::<Result<Vec<_>>>()?;
        self.guarded(|host| {
            let mut first = 0;
            let parts = sequences.iter().map(|(placement, tokens)| {
                let rows = first..first + tokens.len();
                first = rows.end;
                (rows, placement.len, placement.media.as_ref())
            }).collect();
            let rows = Rowset { tokens: sequences.iter().flat_map(|(_, tokens)| tokens.iter().copied()).collect(), parts, logit_rows, taps };
            let spans = sequences.iter().zip(&positions).map(|((placement, tokens), positions)| Span { slot: placement.slot,
                units: &placement.pages, start: placement.len, rows: tokens.len(), positions }).collect::<Vec<_>>();
            for pair in host.pairs() { pair.start_checks(false)?; }
            let units = |host: &mut Host<'a>| prefill::run(&mut Units { engine: &self.engine, host, table: &table, rows: &rows },
                &self.engine.list, &spans, limits, logit_rows);
            if host.splits_prefill() {
                let stream = &self.engine.lead().stream;
                // SAFETY: the lead's stream outlives the host, and `guarded` drains it after any error.
                in_online_step(host, |host| stream.device.run(|| unsafe { host.begin_online_expert_step(stream.raw) }), units,
                    |host, step| stream.device.run(|| unsafe { host.end_online_expert_step(step, stream.raw) }))?;
            } else {
                units(host)?;
            }
            host.pairs().try_for_each(|pair| pair.finish_span())?;
            // Land completed `#1518` transfers and commit ready swaps when unpinned without
            // draining decode route deltas or ordering new swaps (`#1743` / `#1649`).
            host.land_online_expert_transfers()
        })?;
        for (placement, tokens) in sequences { placement.len += tokens.len(); }
        Ok(())
    }

    /// From now on every step hands `taps` the stream after each layer. For the self-test's dump, which owns the backend: a
    /// server's list has no taps without a drafter, and the launches of the list stay as they are.
    pub(super) fn tap_every_layer(&mut self, taps: Box<dyn Taps + 'a>) {
        let engine = &mut self.engine;
        let (kv, owners) = (engine.lead().cache.layout.kv_cache, engine.lead().cache.layout.owners);
        engine.list = Schedule::over(&engine.cfg, engine.gpus.len(), owners, &(1..=engine.cfg.layers).collect::<Vec<_>>(), kv);
        self.host.borrow_mut().taps = Some(taps);
    }

    /// Prefills `tokens` with the logits of the last `logit_rows` rows, and hands over `taps` of them.
    pub(super) fn prefill_tapped(&self, placement: &mut Placement, tokens: &[u32], logit_rows: usize, taps: Vec<Rows>, pool: &RefPagePool)
        -> Result<DeviceLogits> {
        self.prefill(&mut [(placement, tokens)], logit_rows, taps, pool)?;
        self.logits(logit_rows)
    }

    /// Runs one row through all layers, before any request does. Afterwards everything that steps allocate is there, and
    /// [`Self::owners`] complete.
    pub fn first_step(&self) -> Result<()> {
        let mut pool = RefPagePool::new(self.engine.layout.units(), UNIT_ROWS);
        let pages = pool.alloc(1).context("no unit for a first step")?;
        self.table.borrow_mut().bind(0, &pages)?;
        let mut placement = Placement { pages, ..Default::default() };
        self.step(&[(&mut placement, &[0])], &pool, false, true)?;
        self.guarded(|_| self.engine.drain())
    }

    /// Makes the decode steps graphs ([`Engine::record_graphs`]), after a first step without them: what the first launch of a
    /// program takes on a card is there before the growth of the graphs is measured, and is not counted as theirs.
    pub fn record_graphs(&mut self, reserves: &[Resolved]) -> Result<()> {
        self.engine.at_start(|| self.first_step())?;
        let on_cards = self.host.borrow().onboard.clone();
        self.engine.record_graphs(reserves, &on_cards)?;
        // With a drafter a step's rows may be rejected, and such steps have graphs of their own.
        let spec = self.drafter.is_some() && crate::shared::decode_graph::prewarm_enabled();
        if spec { self.engine.warm_buckets(true)?; }
        self.engine.log_graphs(spec)
    }

    /// Everything allocated for the engine, the head, the counters of the routes and the snapshots of the prefix cache. The
    /// experts on the cards are in [`Host::card_receipts`].
    pub fn owners(&self) -> Result<Vec<Owner>> {
        Ok([self.engine.owners()?, self.host.borrow().owners(), self.marks.borrow().clone()].concat())
    }

    /// Runs a decode step over the next rows of every sequence. `spec`: the rows may be rejected, and the sequences advance
    /// when [`scheduler::Backend::accept`] says which were not.
    fn step(&self, sequences: &[(&mut Placement, &[u32])], pool: &RefPagePool, spec: bool, warm_up: bool) -> Result<DeviceLogits> {
        let table = self.table.borrow();
        for (placement, tokens) in sequences { check_append(placement, tokens.len(), pool, &table)?; }
        let positions = sequences.iter().map(|(placement, tokens)| placement.positions(placement.len, tokens.len())).collect::<Result<Vec<_>>>()?;
        self.guarded(|host| {
            let mut first = 0;
            let parts = sequences.iter().map(|(placement, tokens)| {
                let rows = first..first + tokens.len();
                first = rows.end;
                (rows, placement.len, placement.media.as_ref())
            }).collect();
            let rows = first;
            let set = Rowset { tokens: sequences.iter().flat_map(|(_, tokens)| tokens.iter().copied()).collect(), parts, logit_rows: rows,
                taps: if host.taps.is_some() { vec![Rows { first: 0, rows, to: 0 }] } else { Vec::new() } };
            let spans = sequences.iter().zip(&positions).map(|((placement, tokens), positions)| Span { slot: placement.slot,
                units: &placement.pages, start: placement.len, rows: tokens.len(), positions }).collect::<Vec<_>>();
            let list = &self.engine.list;
            let mut job = set.job(&Unit::single(0..rows, list.layers.len()), true)?;
            job.warm_up = warm_up;
            for pair in host.pairs() { pair.begin_checks(&[rows], warm_up)?; }
            if !warm_up { host.decoding(sequences.len()); }
            let lead_stream = self.engine.lead().stream.raw;
            // SAFETY: `lead_stream` is GPU 0's live compute stream (owned by `self.engine`, which
            // outlives `self.host`), paired with `end_online_expert_step` on the exact same
            // `lead_stream` below, and `self.guarded` drains all streams via `self.terminate()` on
            // any error or unwind (including if a multi-chunk `sm_copy_regions` fails mid-batch).
            let online_step = unsafe { host.begin_online_expert_step(lead_stream)? };
            let run_res = (|| -> Result<DeviceLogits> {
                let frame = self.engine.begin_decode(&table, &spans, spec)?;
                self.engine.run(&frame, 0..list.ops.len(), &mut Call { engine: &self.engine, host, job: &mut job })?;
                host.pairs().try_for_each(|pair| pair.finish_checks())?;
                self.pending.set(if spec { rows } else { 0 });
                self.logits(rows)
            })();
            // SAFETY: `lead_stream` is the exact same live GPU 0 compute stream used in
            // `begin_online_expert_step`, `online_step` is its returned token, and any error drains
            // all streams via `self.guarded` -> `self.terminate()` before `host` drops.
            if let Err(err) = unsafe { host.end_online_expert_step(online_step, lead_stream) } {
                if run_res.is_ok() {
                    return Err(err);
                }
            }
            run_res
        })
    }
}

impl<'a, M: Media, X: Snapshots<'a>> Backend<'a, M, X> {
    /// Prefills `tokens` and hands over the logits of all of them, in parts, each with the number of its first row.
    pub fn prefill_scored(&self, placement: &mut Placement, tokens: &[u32], pool: &RefPagePool,
        mut each: impl FnMut(usize, DeviceLogits) -> Result<()>) -> Result<()> {
        use scheduler::Backend as _;
        for rows in prefill::scored_calls(placement.len, tokens.len(), self.sizes.prefill.logit_rows, self.engine.bms_pages()) {
            let first = rows.start;
            each(first, self.prefill_device(placement, &tokens[rows.clone()], rows.len(), pool)?.context("no logits to score")?)?;
        }
        Ok(())
    }

    /// As [`scheduler::Backend::prefix_cache`], without the plan's main memory: every snapshot stays on the cards, as in a
    /// launch with `--host-cache-bytes 0`. For the check that a request goes on from the cards' own copy.
    pub fn prefix_cache_on_cards(&self, args: &PrefixArgs, lanes: usize) -> Result<(X::Family, PrefixCache<HostCopyEngine<'a>, ()>)> {
        self.open_cache(&Sizes { host_bytes: 0, ..self.sizes }, args, lanes)
    }

    fn open_cache(&self, sizes: &Sizes, args: &PrefixArgs, lanes: usize) -> Result<(X::Family, PrefixCache<HostCopyEngine<'a>, ()>)> {
        let kv_tier_mode = args.kv_tier.into_mode();
        let spark = if kv_tier_mode.uses_spark() {
            Some(
                self.spark_kv_tier
                    .borrow_mut()
                    .take_for_prefix_cache("Ling-3.3-flash")?,
            )
        } else {
            None
        };
        let (family, cache, marks, reported_bytes) = self.snapshots.open_with_spark(
            &self.engine,
            self.drafter.clone(),
            self.table.clone(),
            sizes,
            args,
            lanes,
            spark,
        )?;
        self.marks.replace(marks);
        if kv_tier_mode.uses_spark() {
            cuteafd_bench::context::ResolvedSettings::default()
                .value("spark-kv-tier-bytes", reported_bytes)
                .publish();
        }
        Ok((family, cache))
    }
}

impl<'a, M: Media, X: Snapshots<'a>> scheduler::Backend<'a> for Backend<'a, M, X> {
    type Placement = Placement;
    type Draft = DraftState;
    type History = ();
    type Coordinates = Option<Rc<dyn RowPositions>>;
    type Encoder = super::media::ClipEncoder;
    type Meta = ();
    type Prefix = X::Family;

    fn geometry(&self) -> scheduler::Geometry {
        scheduler::Geometry { family: "ling33", vocab_size: self.engine.cfg.vocab, max_context: self.sizes.context, slots: self.sizes.slots,
            prefill_rows: self.sizes.prefill.rows * self.sizes.prefill.waves, decode_rows: self.sizes.decode_rows }
    }
    fn selector_ready(&self, selector: &mut TokenSelector<'a>) -> Result<()> {
        let planned = self.memory.plan.facts.allocations.iter().filter(|allocation| allocation.id.starts_with("selector.")).cloned().collect::<Vec<_>>();
        ready::selector_ready(selector, &self.memory.devices, &planned)
    }
    fn message_starts(&self) -> &[&str] { &MESSAGE_STARTS }
    fn user_header(&self) -> Option<(&str, &str)> { Some(crate::shared::prefix::LING_USER) }
    fn library(&self) -> &'a NativeLibrary { self.engine.lead().stream.device.library }
    fn profile(&self) -> &RefCell<[f64; 2]> { &self.profile }
    /// With a request's `verify_s` beside it: the part of its decode steps that the cards wait for the host.
    fn log_table_stats(&self, phase: &str) {
        if phase != "decode" { return; }
        let (steps, issue_s) = self.engine.take_issued();
        if steps > 0 { tracing::info!(steps, issue_s, issue_us_per_step = 1e6 * issue_s / steps as f64, "Ling-3.3 decode steps queued"); }
    }

    fn prefix_cache(&self, args: &PrefixArgs, lanes: usize) -> Result<(X::Family, PrefixCache<HostCopyEngine<'a>, ()>)> {
        self.open_cache(&self.sizes, args, lanes)
    }

    fn build_kv_tier_runtime(
        &self,
        args: &PrefixArgs,
        family: &Self::Prefix,
        cache: &mut PrefixCache<HostCopyEngine<'a>, Self::Meta>,
    ) -> Result<Option<crate::shared::kv_paging::KvTierRuntime<'a, HostCopyEngine<'a>, Self::Meta>>>
    {
        let mode = args.kv_tier.into_mode();
        if !mode.uses_spark() {
            return crate::shared::kv_paging::build_shared_kv_tier_runtime_with_plan(
                args,
                family,
                cache,
                self.planned_host_vault,
            );
        }
        ensure!(
            self.host_quota_bytes > 0,
            "Ling-3.3-flash KV_TIER={} requires a positive admitted HOST_CACHE_BYTES quota for vaulted positional marks (#1521)",
            mode.label()
        );
        let (fallback_ddr5, mark_host_ddr5) = match mode {
            crate::shared::kv_paging::KvTierMode::SparkDdr5 => {
                let fb_cuda = crate::shared::prefix::CudaCopyEngine::registered_owned(
                    self.library(),
                    self.snapshots.all_allocations(family),
                )?;
                (Some((fb_cuda, self.host_quota_bytes)), None)
            }
            crate::shared::kv_paging::KvTierMode::Spark => {
                let mark_cuda = crate::shared::prefix::CudaCopyEngine::registered_owned(
                    self.library(),
                    self.snapshots.mark_allocations(family),
                )?;
                (None, Some((mark_cuda, self.host_quota_bytes)))
            }
            _ => (None, None),
        };
        crate::shared::kv_paging::build_shared_kv_tier_runtime_with_spark(
            args,
            family,
            cache,
            crate::shared::kv_paging::SparkKvTierFactoryConfig {
                library: self.library(),
                fallback_ddr5,
                mark_host_ddr5,
                explicit_host_budget: self.explicit_host_budget,
                planned_host_vault: self.planned_host_vault,
                reserved_vault_slots: 0,
                kv_min_tokens: 0,
                vault_limits: None,
                topology: self.spark_kv_topology.clone(),
                kv_format: self.engine.lead().cache.layout.kv_cache.label(),
            },
        )
    }

    fn prepare(&self, job: NativeRequest, tokens: Vec<u32>) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
        self.media.prepare(job, tokens, self.sizes.context)
    }
    fn probe_features(&self, prompt: &Prompt, media: &mut RequestMedia, cache: &mut EmbeddingCache, snapshot: &Path) -> Result<()> {
        self.media.probe_features(prompt, media, cache, snapshot)
    }
    fn coordinates(&self, tokens: &[u32], job: &NativeRequest, media: &RequestMedia) -> Result<Option<Rc<dyn RowPositions>>> {
        ensure!(media.prompt_len() == tokens.len(), "images for {} tokens in a prompt of {}", media.prompt_len(), tokens.len());
        self.media.positions(tokens, job, media)
    }
    /// A request that goes on from a snapshot drafts with the rings the snapshot had for it, which begin with the
    /// sequence, or with empty ones from where it goes on. The prefix cache has restored them.
    fn restore_draft(&self, placement: &Placement, frontier: usize, _: &[u32], draft: &mut DraftState) -> Result<()> {
        let from = match &self.drafter {
            Some(drafter) => {
                let (origin, end) = drafter.common.mla_frontier(placement.slot)?;
                ensure!(end == frontier, "the rings of slot {} end at {end}, and its request goes on at {frontier}", placement.slot);
                origin
            }
            None => frontier,
        };
        scheduler::DraftState::restored(draft, from);
        Ok(())
    }
    fn placement(&self, pages: Vec<u32>, slot: i32) -> Placement {
        // The cache hands out units of its own pool only. All work that reads their index pages in another place is queued
        // before anything of this request.
        self.table.borrow_mut().bind(0, &pages).expect("units of the cache's pool");
        Placement { slot: slot as usize, pages, ..Default::default() }
    }
    fn bind_request(&self, placement: &mut Placement, positions: Option<Rc<dyn RowPositions>>, media: RequestMedia, tokens: &[u32],
        resume: usize) -> Result<()> {
        ensure!(resume <= tokens.len() && placement.len == resume, "a Ling-3.3 request goes on at {resume}, and its slot at {}", placement.len);
        // The rows of an image are computed together.
        ensure!(round_frontier(resume, media.spans()) == resume, "a Ling-3.3 request goes on at {resume}, inside an image");
        (placement.positions, placement.media) = (positions, Some(media));
        Ok(())
    }
    fn history(&self, _: &Placement) {}
    fn require_live(&self) -> Result<()> { self.check_live() }

    fn prefill_device(&self, placement: &mut Placement, tokens: &[u32], logit_rows: usize, pool: &RefPagePool) -> Result<Option<DeviceLogits>> {
        // Refused here, because an error inside a step stops the engine. Scoring comes in parts that fit.
        ensure!(logit_rows <= 1 || logit_rows == tokens.len() && logit_rows <= self.sizes.prefill.logit_rows,
            "Ling-3.3 gives the logits of the last row or of a whole call of up to {} rows, not of {logit_rows} from {}",
            self.sizes.prefill.logit_rows, tokens.len());
        if tokens.is_empty() { return Ok(None); }
        let taps = self.drafter.iter().map(|drafter| drafter.prefill_taps(placement.slot, placement.len, tokens.len())).collect();
        self.prefill(&mut [(placement, tokens)], logit_rows, taps, pool)?;
        (logit_rows > 0).then(|| self.logits(logit_rows)).transpose()
    }
    fn streamed_prefill_scoring(&self) -> bool { true }
    fn prefill_scoring(&self, placement: &mut Placement, tokens: &[u32], logit_rows: usize, position: usize, probe: &ProbeRef,
        pool: &RefPagePool) -> Result<Option<ScoreLogits>> {
        if logit_rows <= 1 { return Ok(self.prefill_device(placement, tokens, logit_rows, pool)?.map(ScoreLogits::Device)); }
        let from = tokens.len().checked_sub(logit_rows).context("more scored rows than tokens")?;
        self.prefill_device(placement, &tokens[..from], 0, pool)?;
        self.prefill_scored(placement, &tokens[from..], pool, |first, logits| ScoringRows { consumer: probe, position }.record(self.library(), first, &logits))?;
        Ok(Some(ScoreLogits::Recorded))
    }
    fn coordinator_packed_cap(&self) -> Result<Option<usize>> { Ok(self.packing.unattested_route_cap()) }
    fn packed_limits(&self) -> Option<Limits> {
        let rows = self.sizes.prefill.rows;
        Some(Limits { rows, chunk_rows: rows, max_context: self.sizes.context, taps: self.drafter.as_ref().map(|_| TAP_ROWS) })
    }
    /// A unit has room for the page tables of [`Sizes::slots`] full sequences, and no more sequences than that exist.
    fn prefill_packed(&self, sequences: &mut [PrefillSeq<'_, Placement, DraftState>], pool: &RefPagePool,
        on_logits: &mut dyn FnMut(usize, DeviceLogits) -> MemberOutcome) -> Result<Vec<Result<()>>> {
        let limits = self.checked_packed_limits()?.context("Ling-3.3 packs no prompts")?;
        ensure!(sequences.iter().all(|seq| seq.start == seq.placement.len), "a packed Ling-3.3 prompt does not start at its end");
        let segments = prefill_packing::plan(&sequences.iter().map(|seq| (seq.start, seq.tokens.len())).collect::<Vec<_>>(), &limits)?;
        let taps = if self.drafter.is_some() { Drafter::packed_taps(&segments, |n| sequences[n].neural) } else { Vec::new() };
        let members = sequences.len();
        self.prefill(&mut sequences.iter_mut().map(|seq| (&mut *seq.placement, seq.tokens)).collect::<Vec<_>>(), 1, taps, pool)?;
        if let Some(drafter) = &self.drafter { drafter.prefill_packed(&segments, sequences)?; }
        let logits = self.logits(members)?;
        prefill_packing::finish_members(members,
            |n| Ok(DeviceLogits { ptr: logits.ptr.wrapping_byte_add(n * logits.stride * 4), rows: 1, ..logits }), on_logits)
    }

    fn verify_device(&self, sequences: &mut [(&mut Placement, &[u32])], speculative: bool, pool: &RefPagePool) -> Result<Option<DeviceLogits>> {
        ensure!(!speculative || self.drafts(), "Ling-3.3 has no drafter");
        // Without a drafter a row is final as soon as it has run; the scheduler accepts every one of them.
        self.step(sequences, pool, speculative, false).map(Some)
    }
    fn score_device(&self, sequences: &mut [(&mut Placement, &[u32])], pool: &RefPagePool) -> Result<Option<DeviceLogits>> {
        let logits = self.step(sequences, pool, false, false)?;
        for (placement, tokens) in sequences { placement.len += tokens.len(); }
        // Route through `self.guarded` so a CUDA completion-event query error marks the backend
        // failed and drains its streams cleanly rather than leaving a live backend after a failed tick.
        self.guarded(|host| host.tick_online_expert_cache())?;
        Ok(Some(logits))
    }
    fn bms_sealer(&self) -> Option<&dyn BmsPageSealer> { self.engine.bms_pages().then_some(self) }
    fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize { self.engine.bucket(rows) }
    fn verify_attention_trace(&self, contexts: &[Vec<usize>], rows: usize) -> crate::shared::speculation_trace::Deferred {
        let contexts = contexts.to_vec();
        crate::shared::speculation_trace::Deferred::new(move ||
            serde_json::json!({"kind": "ling33_csa512x4", "rows": rows, "contexts": contexts}))
    }

    fn prefill_draft(&self, placement: &Placement, start: usize, _: &[u32], next: Option<u32>, draft: &mut DraftState) -> Result<()> {
        self.drafter()?.prefill(placement, start, next, draft)
    }
    fn draft(&self, sequences: &mut [DraftSeq<'_, Placement, DraftState>], timing: &mut DraftTiming, _: &mut TokenSelector<'_>) -> Result<Vec<Vec<u32>>> {
        self.drafter()?.draft(&self.engine, &self.host.borrow(), sequences, timing)
    }
    fn has_draft_block(&self, placement: &Placement) -> bool { self.drafter.as_ref().is_some_and(|drafter| drafter.has_block(placement)) }
    fn draft_head_kind(&self) -> cuteafd_core::HeadScore {
        self.drafter.as_ref().map_or(cuteafd_core::HeadScore::None, |drafter| drafter.common.score_source())
    }
    fn configure_draft_scores(&self, traced: bool, scored: bool) {
        if let Some(drafter) = &self.drafter { drafter.common.set_selector_readback(traced, scored); }
    }
    fn draft_head<'d>(&self, draft: &'d DraftState) -> Option<&'d [f32]> { Some(&draft.confidence) }

    fn accept(&self, verified: &mut [Verified<'_, Placement, DraftState, ()>], speculative: bool) -> Result<()> {
        let rows = self.pending.take();
        ensure!(speculative == (rows > 0), "Ling-3.3 accepts rows of another kind of step than it ran");
        let mut kept = Vec::new();
        for seq in verified.iter() {
            let keep = seq.kept.map(|(rows, _)| rows);
            ensure!(keep.unwrap_or(0) <= seq.rows.len(), "{keep:?} rows kept of {}", seq.rows.len());
            // Rows that could not be rejected have changed the states already.
            ensure!(speculative || seq.finished || keep == Some(seq.rows.len()), "Ling-3.3 cannot take back rows of slot {}", seq.placement.slot);
            kept.push(Kept { slot: seq.placement.slot, first_row: seq.first_row, rows: seq.rows.len(), kept: keep });
        }
        if speculative { self.guarded(|_| self.engine.commit(&kept, rows))?; }
        for seq in verified.iter_mut() { seq.placement.len = seq.start + seq.kept.map_or(0, |(rows, _)| rows); }
        self.drafter.as_ref().map_or(Ok(()), |drafter| drafter.accept(verified))?;
        // Step-boundary online expert cache tick: non-blocking fence poll, swap commit, and
        // `#1518` pull scheduling (zero `stream.drain()`). Routed through `self.guarded` so a
        // CUDA completion-event query failure terminates and drains the backend cleanly.
        self.guarded(|host| host.tick_online_expert_cache())
    }

    fn begin_expert_round(&self) -> Result<()> {
        // Validate live + spark_waves health BEFORE acquiring the map pin so a guarded postcheck
        // failure can never leak a pin before the caller constructs `ExpertRoundGuard`.
        self.guarded(|_| Ok(()))?;
        self.host.borrow_mut().begin_online_expert_round();
        Ok(())
    }

    fn pump_expert_transfers(&self) -> Result<()> {
        self.guarded(|host| host.pump_online_expert_transfers())
    }

    fn end_expert_round(&self) {
        self.host.borrow_mut().end_online_expert_round();
    }
}

/// The scheduler seals what a round has accepted, before the rows of the next one.
impl<M, X> BmsPageSealer for Backend<'_, M, X> {
    fn seal(&self, site: SealSite, seals: &[BmsSeal]) -> Result<()> {
        ensure!(site == SealSite::Commit, "Ling-3.3's prefill seals its own pages");
        self.guarded(|_| self.engine.seal_committed(seals))
    }
}

#[cfg(test)]
#[path = "scheduler_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "fixture_tests.rs"]
pub(super) mod fixture;

#[cfg(test)]
#[path = "schedule_tests.rs"]
mod schedule;
