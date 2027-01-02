//! GLM-5.4 under the shared scheduler, which owns admission, batching, token selection and acceptance.
use super::{
    engine::{Engine, Frame},
    host::{Call, Host, Job, Rows},
    owners::{self, Owner},
    prefill::{self, Runner},
    prefix::{self, Placement, Prefix},
    tables::Span,
    window::WindowPool,
};
use crate::shared::{
    bms_seal::{BmsPageSealer, BmsSeal, SealSite},
    experts::cache::{in_online_step, OnlineCacheTelemetry, OnlineStepDriver},
    peer_split::TerminalOwner,
    prefill_packing::{self, Limits, MemberOutcome, PackingMode},
    prefill_pipeline::{FfnRoute, Unit},
    prefix::{HostCopyEngine, PrefixArgs},
    memory_report::ready,
    probe::{ProbeRef, ScoreLogits, ScoringRows},
    serve::GLM_MESSAGE_STARTS,
    qwen::{scheduler::{self, DraftSeq, DraftTiming, PrefillSeq, Prompt, Verified}, Encoder},
    spark_waves,
    speculation::dflash::{ContextRow, DraftSeq as DflashSeq, TAP_ROWS},
    speculation::nextn::driver::Catchup,
    token_io::{DeviceLogits, TokenSelector},
};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_engine::{media::{EmbeddingCache, EncodeJob, MediaChunk, RequestMedia}, prefix::{PrefixCache, PrefixFamily, RefPagePool}};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_glm54::families::glm54::window::PAGE_ROWS;
use cuteafd_loader_io::media::rope::RopePositions;
use cuteafd_loader_placement::placement::{graph_reserve::Resolved, planner::ResolvedPlan};
use std::{cell::{Cell, RefCell}, ops::Range, path::Path, rc::Rc, sync::Arc};

/// The tower's side of a request.
pub trait Media {
    fn prepare(&self, job: NativeRequest, tokens: Vec<u32>, context: usize) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)>;
    fn rope(&self, tokens: &[u32], job: &NativeRequest, media: &RequestMedia) -> Result<RopePositions>;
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

fn packed_taps(segments: &[prefill_packing::Segment], neural_slot: impl Fn(usize) -> Option<usize>) -> (Vec<Rows>, Vec<ContextRow>) {
    let (mut taps, mut updates) = (Vec::new(), Vec::new());
    for (n, segment) in segments.iter().enumerate() {
        let Some(slot) = neural_slot(n) else { continue };
        if segment.tap_rows == 0 { continue; }
        taps.push(Rows { first: segment.end_row() - segment.tap_rows, rows: segment.tap_rows, to: segment.tap_offset });
        let start = segment.start + segment.rows - segment.tap_rows;
        updates.extend((0..segment.tap_rows).map(|row| ContextRow { slot, tap_row: segment.tap_offset + row, position: start + row }));
    }
    (taps, updates)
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
        Ok(Job { decode, native_verify: false, warm_up: false, tokens: self.tokens[unit.rows.clone()].to_vec(), media, heads, sent: None, hot: None,
            taps: self.taps.iter().filter_map(|&tap| within(tap, &unit.rows)).collect(),
            origins: unit.reply_origins()?.map(Arc::new) })
    }
}

struct Units<'r, 'a> {
    engine: &'r Engine<'a>,
    host: &'r mut Host<'a>,
    rows: &'r Rowset<'r>,
    spans: &'r [Span<'r>],
}

impl Runner for Units<'_, '_> {
    type Frame = (Frame, Job);
    fn route(&self, logical: usize) -> FfnRoute {
        if self.host.on_card(self.engine.lists.prefill.layers[logical].physical) { FfnRoute::Local } else { FfnRoute::Spark }
    }
    fn begin(&mut self, unit: &Unit, window: &WindowPool, spans: &[Span<'_>], ends: &[usize]) -> Result<Self::Frame> {
        if let Some(pair) = self.host.pair() { pair.begin_unit(unit.slot, unit.index, unit.rows.len())?; }
        Ok((self.engine.begin_prefill(unit.slot, window, spans, ends)?, self.rows.job(unit, false)?))
    }
    fn run(&mut self, _: &Unit, (frame, job): &mut Self::Frame, ops: Range<usize>) -> Result<()> {
        self.engine.run(frame, ops, &mut Call { engine: self.engine, host: self.host, job })?;
        // SAFETY: a range that sends experts ends behind the shared expert, on the lead's stream, and no other unit has
        // run since.
        unsafe { self.host.enqueue_split(job, self.engine.cfg.hidden, &self.engine.lead().stream) }
    }
    fn finish(&mut self, unit: &Unit, (_, job): Self::Frame) -> Result<()> {
        // The wave's final-normed Input is still private until this slot is returned.
        if self.engine.has_mtp() {
            let mut spans = Vec::new();
            let mut updates = Vec::new();
            for (index, s) in self.spans.iter().enumerate() {
                let (start, range) = if unit.segments.is_empty() { (s.start + unit.rows.start, 0..unit.rows.len()) }
                    else { (s.start, unit.segments[index].rows.clone()) };
                spans.push(Span { start, rows: range.len(), ..*s });
                updates.push(Catchup { slot: s.slot, start, first: range.start, tokens: job.tokens[range].to_vec() });
            }
            self.engine.mtp_update(1 + unit.slot, &spans, &updates, &job.media)?;
        }
        if let Some(pair) = self.host.pair() { pair.finish_unit(unit.slot, unit.index)?; }
        Ok(())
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
}

enum SparkKvTierSlot {
    Unadmitted,
    Ready(crate::shared::prefix::SparkKvTierSpec),
    Consumed,
}

impl SparkKvTierSlot {
    fn take_for_prefix_cache(&mut self) -> Result<crate::shared::prefix::SparkKvTierSpec> {
        match std::mem::replace(self, Self::Consumed) {
            Self::Ready(spec) => Ok(spec),
            Self::Unadmitted => {
                *self = Self::Unadmitted;
                anyhow::bail!(
                    "GLM-5.4 KV_TIER=spark|spark-ddr5 requires an admitted SparkKvTierSpec with connected Spark peers (never admitted)"
                )
            }
            Self::Consumed => anyhow::bail!(
                "GLM-5.4 SparkKvTierSpec was already consumed by an earlier prefix_cache() call (one-shot serving mount)"
            ),
        }
    }
}

/// The memory plan of a launch, and its cards.
pub struct Memory {
    pub plan: ResolvedPlan,
    pub devices: Vec<i32>,
}

pub struct Backend<'a, M> {
    host: RefCell<Host<'a>>,
    engine: Engine<'a>,
    window: Rc<RefCell<WindowPool>>,
    media: M,
    sizes: Sizes,
    memory: Memory,
    /// The snapshots of the prefix cache.
    marks: RefCell<Vec<Owner>>,
    packing: PackingMode,
    profile: RefCell<[f64; 2]>,
    failed: Cell<bool>,
    spark_kv_tier: RefCell<SparkKvTierSlot>,
    spark_kv_topology: String,
    host_quota_bytes: u64,
    explicit_host_budget: bool,
    planned_host_vault: Option<cuteafd_core::prefix::KvTierHostVaultPlan>,
}

impl<M> Drop for Backend<'_, M> {
    fn drop(&mut self) { self.terminate(); }
}

/// Rows that a call appends go only to pages that no snapshot shares.
fn check_append(placement: &Placement, rows: usize, pool: &RefPagePool, mtp: bool) -> Result<()> {
    ensure!(rows > 0, "a GLM-5.4 step without rows for slot {}", placement.slot);
    for page in placement.len.saturating_sub(usize::from(mtp)) / PAGE_ROWS..(placement.len + rows).div_ceil(PAGE_ROWS) {
        let id = *placement.pages.get(page).with_context(|| format!("GLM-5.4 slot {} has no page for row {}", placement.slot, page * PAGE_ROWS))?;
        ensure!((id as usize) < pool.capacity() && pool.refs(id) == 1, "GLM-5.4 would write page {id}, which others read");
    }
    Ok(())
}

/// Makes room in the windows for the next rows of every sequence, or for none. Rows that an earlier step has run and
/// nobody has accepted are gone.
fn reserve(window: &mut WindowPool, sequences: &[(usize, usize, usize)]) -> Result<()> {
    for (n, &(slot, start, rows)) in sequences.iter().enumerate() {
        let done = (|| {
            if window.len(slot)? != start { window.commit(slot, start)?; }
            window.reserve(slot, start, rows)
        })();
        if done.is_err() {
            for &(slot, start, _) in &sequences[..n] { window.commit(slot, start)?; }
            return done;
        }
    }
    Ok(())
}

impl<'a, M> Backend<'a, M> {
    pub fn new(engine: Engine<'a>, host: Host<'a>, window: WindowPool, media: M, sizes: Sizes, memory: Memory, packing: PackingMode) -> Self {
        Self { host: RefCell::new(host), engine, window: Rc::new(RefCell::new(window)), media, sizes, memory, marks: RefCell::default(), packing,
            profile: RefCell::default(), failed: Cell::new(false), spark_kv_tier: RefCell::new(SparkKvTierSlot::Unadmitted), spark_kv_topology: String::new(), host_quota_bytes: 0, explicit_host_budget: false, planned_host_vault: None }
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
        self.spark_kv_tier = RefCell::new(SparkKvTierSlot::Ready(spec));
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

    /// Makes the decode steps graphs ([`Engine::record_graphs`]), after a first step without them: what the first launch of a
    /// program takes on a card is there before the growth of the graphs is measured, and is not counted as theirs.
    pub fn record_graphs(&mut self, reserves: &[Resolved], placement: Option<(usize, usize)>) -> Result<()> {
        self.first_step().context("GLM-5.4's first step")?;
        if let Some(draft) = &mut self.host.get_mut().drafter { draft.attach_graphs(&self.engine, reserves)?; }
        self.engine.record_graphs(reserves, placement)?;
        if let Some(draft) = &self.host.get_mut().drafter { draft.warm_graphs(&self.engine, placement)?; }
        Ok(())
    }

    /// Runs `steps` without graphs.
    pub(super) fn eagerly<T>(&self, steps: impl FnOnce() -> Result<T>) -> Result<T> {
        let Some(graphs) = &self.engine.graphs else { return steps() };
        // Both sites consult the target pause flag, including nested golden checks.
        struct Restore<'s>(&'s Cell<bool>, bool);
        impl Drop for Restore<'_> {
            fn drop(&mut self) { self.0.set(self.1); }
        }
        let _restore = Restore(&graphs.paused, graphs.paused.replace(true));
        steps()
    }

    /// How many graphs ran again.
    pub(super) fn replayed(&self) -> u64 { self.engine.graphs.as_ref().map_or(0, |graphs| graphs.ran.get()[0] as u64) }

    pub(super) fn sizes(&self) -> Sizes { self.sizes }

    /// Borrow the live drafter between golden steps. Release before the next submission.
    pub(super) fn drafter(&self) -> Result<std::cell::Ref<'_, super::draft::Drafter<'a>>> {
        std::cell::Ref::filter_map(self.host.borrow(), |host| host.drafter.as_ref())
            .map_err(|_| anyhow::anyhow!("GLM-5.4 has no drafter"))
    }

    /// Native draft depth of the loaded drafter (native MTP or DFlash2), or `None` without one.
    pub(super) fn draft_depth(&self) -> Option<usize> {
        self.engine.mtp_depth().or_else(|| self.host.borrow().drafter.as_ref().map(|drafter| drafter.common.cfg.drafts()))
    }

    /// A step boundary without a scheduler: commits the swaps that are ready unless a round holds the map, and returns the
    /// counters. `None` without `EXPERT_SWAP_BOUNDARY=on`.
    pub(super) fn tick_experts(&self) -> Result<Option<OnlineCacheTelemetry>> {
        self.guarded(|host| {
            host.tick_online_expert_cache()?;
            Ok(host.online_expert_cache_telemetry())
        })
    }

    /// Current online expert cache counters without ticking. `None` without `EXPERT_SWAP_BOUNDARY=on`.
    pub(super) fn online_expert_cache_telemetry(&self) -> Option<OnlineCacheTelemetry> {
        self.host.borrow().online_expert_cache_telemetry()
    }

    /// For a server, see [`Host::enable_decode_share`].
    pub fn enable_decode_share(&self) -> Result<()> { self.host.borrow_mut().enable_decode_share() }

    /// See [`OnlineStepDriver::map_verify`]. The drafting adapter also runs without swaps.
    pub(super) fn map_verify(&self, requests: usize) {
        if let Some(online) = self.host.borrow_mut().online_expert_cache_mut() { online.map_verify(requests); }
    }

    /// `run` on the driver of the online expert map.
    pub(super) fn online_experts<T>(&self, run: impl FnOnce(&mut OnlineStepDriver<'a>) -> Result<T>) -> Result<T> {
        run(self.host.borrow_mut().online_expert_cache_mut().context("this launch swaps no experts")?)
    }

    /// How many pages of BMS records commits have completed since the last time.
    #[cfg(test)]
    pub(super) fn sealed(&self) -> usize { self.engine.lead().bms.as_ref().map_or(0, |bms| bms.committed.take()) }

    #[cfg(test)]
    pub(super) fn host(&self) -> std::cell::RefMut<'_, Host<'a>> { self.host.borrow_mut() }
    #[cfg(test)]
    pub(super) fn engine(&self) -> &Engine<'a> { &self.engine }

    /// A buffer of GPU `gpu`, once every step that is queued there has run.
    pub(super) fn read(&self, gpu: usize, buffer: cuteafd_ffi::CuteafdDeviceBuffer, out: &mut [u8]) -> Result<()> {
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
        let experts = host.pair().map(|pair| &pair.routes as &dyn TerminalOwner);
        // A drafter on GPU 1 and the stream of GPU 0 wait for each other, too.
        let drafter = host.drafter.as_ref().map(|drafter| &drafter.common as &dyn TerminalOwner);
        let others = experts.into_iter().chain(drafter).collect::<Vec<_>>();
        let drained = self.engine.stop(&others, || spark.as_mut().map_or(Ok(()), |spark| spark.terminal_quiesce()));
        if drained.is_err() { self.engine.lead().stream.device.library.quarantine_module_after_failed_drain(); }
        if crate::shared::decode_graph::fatal_drain_checked(drained, "GLM-5.4") {
            // The joint drain includes the GPU 1 bridge. Settle the final
            // markers while both sites and their operands still exist.
            if let Some(graphs) = host.drafter.as_mut().and_then(|draft| draft.graphs.take()) {
                if let Err(error) = graphs.bank.poll().and_then(|_| self.engine.graphs.as_ref().map_or(Ok(()), |target| target.poll())) {
                    tracing::warn!(%error, "GLM-5.4 final graph sample failed after drain");
                }
                graphs.bank.clear();
            }
        } else {
            // A non-aborting fault policy still cannot free unproved graph
            // operands or destroy the remote stream underneath its launches.
            std::mem::forget(host.drafter.take());
        }
        let repack_drained = self.engine.lead().stream.device.run(|| host.drain_online_repack_shutdown());
        if repack_drained.is_err() { self.engine.lead().stream.device.library.quarantine_module_after_failed_drain(); }
        crate::shared::decode_graph::fatal_drain(repack_drained, "GLM-5.4 online repack");
        // Deregister all Spark RDMA MRs (including prefill RequestPlanes over `gpu.waves`)
        // before `spark` drops and before `engine` can free `gpu.waves`.
        let released = spark.as_mut().map_or(Ok(()), |spark| {
            self.engine.lead().stream.device.run(|| {
                spark.terminal_drain_copies()?;
                spark.terminal_release()
            })
        });
        if released.is_err() { self.engine.lead().stream.device.library.quarantine_module_after_failed_drain(); }
        crate::shared::decode_graph::fatal_drain(released, "GLM-5.4");
        drop(spark);
        #[cfg(test)]
        drop(test_exchange);
    }

    /// An error if anything that a step waits for has stopped. The scheduler asks before every round, and every step before it
    /// queues anything.
    fn check_live(&self) -> Result<()> {
        ensure!(!self.failed.get(), "GLM-5.4 has stopped after an error");
        if let Some(exchange) = &self.engine.exchange { exchange.halves.require_live()?; }
        let host = self.host.borrow();
        if let Some(pair) = host.pair() { pair.routes.require_live()?; }
        if let Some(drafter) = &host.drafter { drafter.common.require_live()?; }
        spark_waves::healthy()
    }

    /// A step that broke off, by an error or a panic, may have left the card waiting for the Sparks, and pages half written.
    /// Everything stops then.
    fn guarded<T>(&self, step: impl FnOnce(&mut Host<'a>) -> Result<T>) -> Result<T> {
        crate::shared::experts::rtx::pair::submit(|| self.check_live(), || { self.terminate(); Ok(()) }, || {
            let out = step(&mut self.host.borrow_mut())?;
            spark_waves::healthy()?;
            Ok(out)
        })
    }

    fn logits(&self, rows: usize) -> Result<DeviceLogits> {
        let vocab = self.engine.cfg.vocab_size;
        Ok(DeviceLogits { ptr: self.engine.logits()?.ptr, rows, vocab, stride: vocab, stream: self.engine.lead().stream.raw, greedy: None })
    }

    fn dflash(&self) -> bool { self.host.borrow().drafter.is_some() }

    /// Prefills one sequence, or several in one unit, and advances them.
    fn prefill(&self, sequences: &mut [(&mut Placement, &[u32])], logit_rows: usize, taps: Vec<Rows>, pool: &RefPagePool) -> Result<()> {
        self.prefill_within(sequences, logit_rows, taps, pool, &self.sizes.prefill)
    }

    /// Prefills the next rows of a sequence as one unit with nothing else in flight.
    pub(super) fn prefill_alone(&self, placement: &mut Placement, tokens: &[u32], pool: &RefPagePool) -> Result<()> {
        self.prefill_within(&mut [(placement, tokens)], 0, Vec::new(), pool, &prefill::Limits { waves: 1, ..self.sizes.prefill })?;
        self.guarded(|host| host.land_online_expert_transfers())
    }

    fn prefill_within(&self, sequences: &mut [(&mut Placement, &[u32])], logit_rows: usize, taps: Vec<Rows>, pool: &RefPagePool,
        limits: &prefill::Limits) -> Result<()> {
        for (placement, tokens) in sequences.iter() { check_append(placement, tokens.len(), pool, self.engine.has_mtp())?; }
        self.guarded(|host| {
            let mut first = 0;
            let parts = sequences.iter().map(|(placement, tokens)| {
                let rows = first..first + tokens.len();
                first = rows.end;
                (rows, placement.len, placement.media.as_ref())
            }).collect();
            let rows = Rowset { tokens: sequences.iter().flat_map(|(_, tokens)| tokens.iter().copied()).collect(), parts, logit_rows, taps };
            let spans = sequences.iter().map(|(placement, tokens)| Span { slot: placement.slot, pages: &placement.pages,
                start: placement.len, rows: tokens.len(), rope: &placement.rope }).collect::<Vec<_>>();
            if let Some(pair) = host.pair() { pair.start_checks(false)?; }
            let units = |host: &mut Host<'a>| {
                host.read_card_layers();
                prefill::run(&mut Units { engine: &self.engine, host, rows: &rows, spans: &spans },
                    &self.engine.lists.prefill, &mut self.window.borrow_mut(), &spans, limits, logit_rows)
            };
            if host.splits_prefill() {
                let stream = &self.engine.lead().stream;
                // SAFETY: the lead's stream outlives the host, and `guarded` drains it after any error.
                in_online_step(host, |host| stream.device.run(|| unsafe { host.begin_online_expert_step(stream.raw) }), units,
                    |host, step| stream.device.run(|| unsafe { host.end_online_expert_step(step, stream.raw) }))?;
            } else {
                units(host)?;
            }
            host.pair().map_or(Ok(()), |pair| pair.finish_span())
        })?;
        for (placement, tokens) in sequences { placement.len += tokens.len(); }
        Ok(())
    }

    /// Runs one row through all layers, before any request does, with the check that both GPUs route alike. Afterwards everything
    /// that steps allocate is there, and [`Self::owners`] complete.
    fn first_step(&self) -> Result<()> {
        let mut pool = RefPagePool::new(self.engine.layout.history_pages * self.engine.gpus.len(), PAGE_ROWS);
        let mut placement = Placement { pages: pool.alloc(1).context("no page for a first step")?, ..Default::default() };
        self.step(&[(&mut placement, &[0])], &pool, true, false)?;
        self.guarded(|_| self.engine.drain())?;
        self.window.borrow_mut().release(placement.slot)
    }

    /// Everything allocated for the engine, the head, the experts on the cards and the snapshots of the prefix cache.
    fn owners(&self) -> Result<Vec<Owner>> {
        Ok([self.engine.owners()?, self.host.borrow().owners(&self.memory.devices)?, self.marks.borrow().clone()].concat())
    }

    /// Runs a first step and compares the memory in use with the plan. For a server whose prefix cache is there and that has
    /// no request yet.
    pub fn check_memory(&self) -> Result<()> {
        self.first_step().context("GLM-5.4's first step")?;
        let draft = self.host.borrow().draft_receipts(&self.memory.devices)?;
        owners::check(self.owners()?, draft, &self.memory.plan, &self.memory.devices)
    }

    /// Runs a decode step over the next rows of every sequence. The sequences advance when their rows are accepted.
    fn step(&self, sequences: &[(&mut Placement, &[u32])], pool: &RefPagePool, check: bool, native_verify: bool) -> Result<DeviceLogits> {
        for (placement, tokens) in sequences { check_append(placement, tokens.len(), pool, self.engine.has_mtp())?; }
        reserve(&mut self.window.borrow_mut(), &sequences.iter().map(|(p, tokens)| (p.slot, p.len, tokens.len())).collect::<Vec<_>>())?;
        self.guarded(|host| {
            // This step can follow the final draft of a request. Retire its
            // proved-idle owners even when later rounds only decode.
            if let Some(graphs) = host.drafter.as_ref().and_then(|draft| draft.graphs.as_ref()) {
                graphs.bank.poll()?;
            }
            let mut first = 0;
            let parts = sequences.iter().map(|(placement, tokens)| {
                let rows = first..first + tokens.len();
                first = rows.end;
                (rows, placement.len, placement.media.as_ref())
            }).collect();
            let rows = first;
            let set = Rowset { tokens: sequences.iter().flat_map(|(_, tokens)| tokens.iter().copied()).collect(), parts, logit_rows: rows,
                taps: vec![Rows { first: 0, rows, to: 0 }] };
            let spans = sequences.iter().map(|(placement, tokens)| Span { slot: placement.slot, pages: &placement.pages,
                start: placement.len, rows: tokens.len(), rope: &placement.rope }).collect::<Vec<_>>();
            let list = &self.engine.lists.decode;
            let mut job = set.job(&Unit::single(0..rows, list.layers.len()), true)?;
            job.warm_up = check;
            job.native_verify = native_verify;
            if let Some(pair) = host.pair() { pair.begin_checks(&[rows], check)?; }
            if !check { host.decoding(sequences.len()); }
            let lead_stream = self.engine.lead().stream.raw;
            // SAFETY: `lead_stream` is GPU 0's live compute stream (owned by `self.engine`, which
            // outlives `self.host`), paired with `end_online_expert_step` on the exact same
            // `lead_stream` below, and `self.guarded` drains all streams via `self.terminate()` on
            // any error or unwind (including if a multi-chunk `sm_copy_regions` fails mid-batch).
            let online_step = unsafe { host.begin_online_expert_step(lead_stream)? };
            let run_res = (|| -> Result<DeviceLogits> {
                host.read_card_layers();
                let frame = self.engine.begin_decode(&self.window.borrow(), &spans)?;
                self.engine.run(&frame, 0..list.ops.len(), &mut Call { engine: &self.engine, host, job: &mut job })?;
                if let Some(pair) = host.pair() { pair.finish_checks()?; }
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

    fn commit_mtp<'p>(&self, kept: impl Iterator<Item = (&'p Placement, usize, usize, &'p [u32])>) -> Result<()> {
        let mut spans = Vec::new();
        let mut updates = Vec::new();
        let mut media = MediaChunk::default();
        for (p, start, first, tokens) in kept {
            if tokens.is_empty() { continue; }
            if let Some(images) = p.media.as_ref().filter(|m| start < m.prompt_len() && !m.spans().is_empty()) {
                let mut part = MediaChunk::default();
                images.write_chunk(start, start + tokens.len(), &mut part)?;
                media.indices.extend(part.indices.iter().map(|row| row + first as u32));
                media.features.append(&mut part.features);
            }
            spans.push(Span { slot: p.slot, pages: &p.pages, start, rows: tokens.len(), rope: &p.rope });
            updates.push(Catchup { slot: p.slot, start, first, tokens: tokens.to_vec() });
        }
        if updates.is_empty() { return Ok(()); }
        self.guarded(|_| self.engine.mtp_update(0, &spans, &updates, &media))
    }

    /// Gives the drafter the states that the last step has put aside for it.
    fn update_drafter(&self, rows: &[ContextRow]) -> Result<()> {
        if rows.is_empty() { return Ok(()); }
        self.host.borrow().drafter.as_ref().context("GLM-5.4 has no drafter")?.common.update(rows)
    }
}

impl<'a, M: Media> Backend<'a, M> {
    /// Enable both selector readbacks for the golden check without borrowing the host across submissions.
    pub(super) fn trace_draft_scores(&self) -> Result<impl Drop + use<'_, 'a, M>> {
        use scheduler::Backend as _;
        struct Restore<'r, 'a, M: Media>(&'r Backend<'a, M>, (bool, bool));
        impl<M: Media> Drop for Restore<'_, '_, M> {
            fn drop(&mut self) {
                let (traced, scored) = self.1;
                self.0.configure_draft_scores(traced, scored);
            }
        }
        let restore = Restore(self, self.drafter()?.common.selector_readback());
        self.configure_draft_scores(true, true);
        Ok(restore)
    }

    /// Prefills `tokens` and hands over the logits of all of them, in parts, each with the number of its first row.
    pub(super) fn prefill_scored(&self, placement: &mut Placement, tokens: &[u32], pool: &RefPagePool,
        mut each: impl FnMut(usize, DeviceLogits) -> Result<()>) -> Result<()> {
        use scheduler::Backend as _;
        for rows in prefill::scored_calls(placement.len, tokens.len(), self.sizes.prefill.logit_rows, self.engine.lists.prefill.seals()) {
            let first = rows.start;
            each(first, self.prefill_device(placement, &tokens[rows.clone()], rows.len(), pool)?.context("no logits to score")?)?;
        }
        Ok(())
    }
}

impl<'a, M: Media> scheduler::Backend<'a> for Backend<'a, M> {
    type Placement = Placement;
    type Draft = DraftState;
    type History = ();
    type Coordinates = RopePositions;
    type Encoder = Encoder;
    type Meta = ();
    type Prefix = Prefix<'a>;

    fn geometry(&self) -> scheduler::Geometry {
        scheduler::Geometry { family: "glm54", vocab_size: self.engine.cfg.vocab_size, max_context: self.sizes.context, slots: self.sizes.slots,
            prefill_rows: self.sizes.prefill.rows * self.sizes.prefill.waves, decode_rows: self.sizes.decode_rows }
    }
    fn selector_ready(&self, selector: &mut TokenSelector<'a>) -> Result<()> {
        let planned = self.memory.plan.facts.allocations.iter().filter(|allocation| allocation.id.starts_with("selector.")).cloned().collect::<Vec<_>>();
        ready::selector_ready(selector, &self.memory.devices, &planned)
    }
    fn message_starts(&self) -> &[&str] { &GLM_MESSAGE_STARTS }
    fn user_header(&self) -> Option<(&str, &str)> { Some(crate::shared::prefix::GLM_USER) }
    fn shared_start_by_default(&self) -> bool { true }
    /// A request goes on only where a snapshot was taken. This one lies in front of the answer's start, for a next
    /// request that opens the answer differently or not at all. A second one found nothing more in recorded sessions.
    fn boundaries_by_default(&self) -> usize { 1 }
    fn library(&self) -> &'a NativeLibrary { self.engine.lead().stream.device.library }
    fn profile(&self) -> &RefCell<[f64; 2]> { &self.profile }

    fn prefix_cache(&self, args: &PrefixArgs, lanes: usize) -> Result<(Prefix<'a>, PrefixCache<HostCopyEngine<'a>, ()>)> {
        prefix::check_partial(args)?;
        let family = Prefix::new(&self.engine.cfg, self.engine.gpus.iter().map(|gpu| (gpu.cache.clone(), gpu.stream.clone())).collect(),
            self.window.clone(), self.sizes.marks)?.with_mtp(self.engine.mtp_cache())?;
        self.marks.replace(family.planned_owners());
        let kv_tier_mode = args.kv_tier.into_mode();
        let spark_spec = if kv_tier_mode.uses_spark() {
            Some(self.spark_kv_tier.borrow_mut().take_for_prefix_cache()?)
        } else {
            None
        };
        let layout = family.layout();
        let (cache, reported_bytes) = family.cache_with_spark(args, self.sizes.context, lanes, spark_spec)?;
        let host_bytes = if kv_tier_mode.uses_spark() {
            cuteafd_bench::context::ResolvedSettings::default()
                .value("spark-kv-tier-bytes", reported_bytes)
                .publish();
            self.host_quota_bytes
        } else {
            reported_bytes
        };
        let capacity = (layout.pages * layout.page_rows) as u64;
        cuteafd_bench::context::set_kv(capacity, Some(capacity), layout.pages as u64, &family.record_format().to_string(), host_bytes);
        Ok((family, cache))
    }

    fn build_kv_tier_runtime(
        &self,
        args: &PrefixArgs,
        family: &Self::Prefix,
        cache: &mut PrefixCache<HostCopyEngine<'a>, Self::Meta>,
    ) -> Result<Option<crate::shared::kv_paging::KvTierRuntime<'a, HostCopyEngine<'a>, Self::Meta>>> {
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
            "GLM-5.4 KV_TIER={} requires a positive admitted HOST_CACHE_BYTES quota for vaulted positional marks (#1521)",
            mode.label()
        );
        let (fallback_ddr5, mark_host_ddr5) = match mode {
            crate::shared::kv_paging::KvTierMode::SparkDdr5 => {
                // Single shared CudaCopyEngine registering BOTH KV/index pages AND mark arenas.
                let fb_cuda = crate::shared::prefix::CudaCopyEngine::registered_owned(
                    self.library(),
                    family.owners(),
                )?;
                (Some((fb_cuda, self.host_quota_bytes)), None)
            }
            crate::shared::kv_paging::KvTierMode::Spark => {
                // Dedicated CudaCopyEngine registering ONLY mark arenas (KV stays on Spark).
                let mark_cuda = crate::shared::prefix::CudaCopyEngine::registered_owned(
                    self.library(),
                    family.mark_owners(),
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
                kv_format: self.engine.cfg.kv_cache.label(),
            },
        )
    }

    fn prepare(&self, job: NativeRequest, tokens: Vec<u32>) -> Result<(Prompt, RequestMedia, Vec<EncodeJob>)> {
        self.media.prepare(job, tokens, self.sizes.context)
    }
    fn probe_features(&self, prompt: &Prompt, media: &mut RequestMedia, cache: &mut EmbeddingCache, snapshot: &Path) -> Result<()> {
        let root = std::env::var_os("CUTEAFD_MEDIA_FEATURES_DIR");
        super::media::probe_features(prompt, media, cache, snapshot, root.as_deref().map(Path::new))
    }
    fn coordinates(&self, tokens: &[u32], job: &NativeRequest, media: &RequestMedia) -> Result<RopePositions> {
        ensure!(media.prompt_len() == tokens.len(), "images for {} tokens in a prompt of {}", media.prompt_len(), tokens.len());
        self.media.rope(tokens, job, media)
    }
    fn placement(&self, pages: Vec<u32>, slot: i32) -> Placement {
        let slot = slot as usize;
        // All work that reads the last request's window is queued before anything of this one.
        self.window.borrow_mut().release(slot).expect("a slot of the scheduler");
        Placement { slot, pages, ..Default::default() }
    }
    fn bind_request(&self, placement: &mut Placement, rope: RopePositions, media: RequestMedia, tokens: &[u32], resume: usize) -> Result<()> {
        ensure!(resume <= tokens.len() && placement.len == resume && self.window.borrow().len(placement.slot)? == resume,
            "a GLM-5.4 request goes on at {resume}, and its slot at {}", placement.len);
        (placement.rope, placement.media) = (rope, Some(media));
        Ok(())
    }
    fn history(&self, _: &Placement) {}
    fn restore_draft(&self, placement: &Placement, frontier: usize, _: &[u32], draft: &mut DraftState) -> Result<()> {
        ensure!(frontier == placement.len, "GLM-5.4 draft restore has a different frontier");
        scheduler::DraftState::restored(draft, frontier);
        // The prefix family restored the pending hidden row along with the target window.
        if self.engine.has_mtp() && frontier > 0 { draft.extend(frontier, None); }
        Ok(())
    }
    fn require_live(&self) -> Result<()> { self.check_live() }

    fn prefill_device(&self, placement: &mut Placement, tokens: &[u32], logit_rows: usize, pool: &RefPagePool) -> Result<Option<DeviceLogits>> {
        // Refused here, because an error inside a step stops the engine. Scoring comes in parts that fit.
        ensure!(logit_rows <= 1 || logit_rows == tokens.len() && logit_rows <= self.sizes.prefill.logit_rows,
            "GLM-5.4 gives the logits of the last row or of a whole call of up to {} rows, not of {logit_rows} from {}",
            self.sizes.prefill.logit_rows, tokens.len());
        if tokens.is_empty() { return Ok(None); }
        let rows = tokens.len().min(TAP_ROWS);
        let taps = if self.dflash() { vec![Rows { first: tokens.len() - rows, rows, to: 0 }] } else { Vec::new() };
        self.prefill(&mut [(placement, tokens)], logit_rows, taps, pool)?;
        (logit_rows > 0).then(|| self.logits(logit_rows)).transpose()
    }
    fn coordinator_packed_cap(&self) -> Result<Option<usize>> { Ok(self.packing.unattested_route_cap()) }
    // Histories share a staging bank. Each owner writes every other page, starting at its rank.
    fn packed_table_budget(&self) -> Option<prefill_packing::TableBudget> {
        let pages = self.engine.layout.context.div_ceil(PAGE_ROWS);
        (self.engine.gpus.len() == 2).then_some(prefill_packing::TableBudget([pages.div_ceil(2), pages / 2]))
    }
    fn packed_table_entries(&self, placement: &Placement, _: usize) -> [usize; 2] {
        let pages = placement.pages.len();
        [pages.div_ceil(2), pages / 2]
    }
    fn packed_limits(&self) -> Option<Limits> {
        let rows = self.sizes.prefill.rows;
        Some(Limits { rows, chunk_rows: rows, max_context: self.sizes.context, taps: self.dflash().then_some(TAP_ROWS) })
    }
    /// A unit has room for the page tables of [`Sizes::slots`] full sequences, and no more sequences than that exist.
    fn prefill_packed(&self, sequences: &mut [PrefillSeq<'_, Placement, DraftState>], pool: &RefPagePool,
        on_logits: &mut dyn FnMut(usize, DeviceLogits) -> MemberOutcome) -> Result<Vec<Result<()>>> {
        let limits = self.checked_packed_limits()?.context("GLM-5.4 packing is disabled")?;
        ensure!(sequences.iter().all(|seq| seq.start == seq.placement.len), "a packed GLM-5.4 prompt does not start at its end");
        ensure!(self.packed_table_budget().is_none_or(|budget| budget.fits(sequences.iter().map(|seq| self.packed_table_entries(seq.placement, seq.start + seq.tokens.len())))),
            "packed GLM-5.4 histories exceed staging");
        let segments = prefill_packing::plan(&sequences.iter().map(|seq| (seq.start, seq.tokens.len())).collect::<Vec<_>>(), &limits)?;
        let (taps, updates) = packed_taps(&segments, |n| sequences[n].neural.then_some(sequences[n].placement.slot));
        let members = sequences.len();
        self.prefill(&mut sequences.iter_mut().map(|seq| (&mut *seq.placement, seq.tokens)).collect::<Vec<_>>(), 1, taps, pool)?;
        self.update_drafter(&updates)?;
        for (seq, segment) in sequences.iter_mut().zip(&segments).filter(|(seq, segment)| seq.neural && segment.tap_rows > 0) {
            seq.draft.extend(segment.start, seq.next);
        }
        if self.engine.has_mtp() {
            for seq in sequences.iter_mut().filter(|s| s.neural) { seq.draft.extend(seq.start, seq.next); }
        }
        let logits = self.logits(members)?;
        prefill_packing::finish_members(members,
            |n| Ok(DeviceLogits { ptr: logits.ptr.wrapping_byte_add(n * logits.stride * 4), rows: 1, ..logits }), on_logits)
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

    fn verify_device(&self, sequences: &mut [(&mut Placement, &[u32])], speculative: bool, pool: &RefPagePool) -> Result<Option<DeviceLogits>> {
        ensure!(!speculative || self.engine.has_mtp() || self.dflash(), "GLM-5.4 has no drafter");
        self.step(sequences, pool, false, speculative && self.engine.has_mtp()).map(Some)
    }
    fn score_device(&self, sequences: &mut [(&mut Placement, &[u32])], pool: &RefPagePool) -> Result<Option<DeviceLogits>> {
        let logits = self.step(sequences, pool, false, false)?;
        if self.engine.has_mtp() {
            let mut first = 0;
            self.commit_mtp(sequences.iter().map(|(p, tokens)| {
                let start = first;
                first += tokens.len();
                (&**p, p.len, start, *tokens)
            }))?;
        }
        for (placement, tokens) in sequences {
            placement.len += tokens.len();
            self.window.borrow_mut().commit(placement.slot, placement.len)?;
        }
        // Route through `self.guarded` so a CUDA completion-event query error marks the backend
        // failed and drains its streams cleanly rather than leaving a live backend after a failed tick.
        self.guarded(|host| host.tick_online_expert_cache())?;
        Ok(Some(logits))
    }
    fn bms_sealer(&self) -> Option<&dyn BmsPageSealer> { self.engine.lead().bms.is_some().then_some(self) }
    fn verify_bucket_rows(&self, rows: usize, _: bool) -> usize { self.engine.bucket(rows) }
    fn verify_attention_trace(&self, contexts: &[Vec<usize>], rows: usize) -> crate::shared::speculation_trace::Deferred {
        let contexts = contexts.to_vec();
        crate::shared::speculation_trace::Deferred::new(move ||
            serde_json::json!({"kind": "glm54_dsa2048_loop128", "rows": rows, "contexts": contexts}))
    }

    fn prefill_draft(&self, placement: &Placement, start: usize, chunk: &[u32], next: Option<u32>, draft: &mut DraftState) -> Result<()> {
        ensure!(!chunk.is_empty() && placement.len == start + chunk.len(), "the drafter's rows end elsewhere than the prompt");
        if self.engine.has_mtp() {
            draft.extend(start, next);
            return Ok(());
        }
        let rows = chunk.len().min(TAP_ROWS);
        self.update_drafter(&(0..rows).map(|row| ContextRow { tap_row: row, slot: placement.slot, position: placement.len - rows + row }).collect::<Vec<_>>())?;
        draft.extend(start, next);
        Ok(())
    }

    fn draft(&self, sequences: &mut [DraftSeq<'_, Placement, DraftState>], timing: &mut DraftTiming, selector: &mut TokenSelector<'_>) -> Result<Vec<Vec<u32>>> {
        let started = std::time::Instant::now();
        if self.engine.has_mtp() {
            let mut out = vec![Vec::new(); sequences.len()];
            let mut spans = Vec::new();
            let mut anchors = Vec::new();
            let mut members = Vec::new();
            for (i, seq) in sequences.iter().enumerate().filter(|(_, s)| s.depth > 0) {
                let p = seq.placement;
                ensure!(seq.seq.ready && p.len > 0, "missing native MTP context");
                members.push(i);
                anchors.push(seq.seq.anchor.context("no native MTP anchor")?);
                spans.push(Span { slot: p.slot, start: p.len - 1, rows: seq.depth, pages: &p.pages, rope: &p.rope });
            }
            if let Some(depth) = spans.iter().map(|s| s.rows).max() {
                let drafts = self.guarded(|host| self.engine.mtp_chain(host, &spans, &anchors, selector))?;
                for (i, tokens) in members.into_iter().zip(drafts) { out[i] = tokens; }
                timing.steps += depth;
            }
            timing.seconds += started.elapsed().as_secs_f64();
            return Ok(out);
        }
        self.guarded(|host| {
            let draft = host.drafter.as_ref().context("GLM-5.4 has no drafter")?;
            let mut wanted = Vec::new();
            for (n, seq) in sequences.iter_mut().enumerate() {
                seq.seq.confidence.clear();
                if seq.depth == 0 { continue; }
                ensure!(seq.seq.ready, "GLM-5.4 drafts for slot {} without a context", seq.placement.slot);
                wanted.push((n, DflashSeq { slot: seq.placement.slot, anchor: seq.seq.anchor.context("no token to draft from")?,
                    position: seq.placement.len, valid_from: seq.seq.valid_from }));
            }
            let mut out = vec![Vec::new(); sequences.len()];
            // Zero-depth calls still contribute elapsed time without starting a graph cycle.
            let target = self.engine.graphs.as_ref().filter(|graphs| !wanted.is_empty() && !graphs.paused.get());
            let graphs = target.and(draft.graphs.as_ref());
            let mut batches = || -> Result<()> {
                let lead = self.engine.lead();
                for batch in wanted.chunks(draft.common.max_batch_sequences()) {
                    let seqs = batch.iter().map(|&(_, seq)| seq).collect::<Vec<_>>();
                    let head = host.target_head(&self.engine);
                    let drafts = match graphs {
                        Some(graphs) => draft.common.draft_graphed(&seqs, lead.weights.embedding()?, head, graphs, &lead.stream)?,
                        None => draft.common.draft_device(&seqs, lead.weights.embedding()?, head)?,
                    };
                    ensure!(drafts.len() == batch.len(), "{} drafts for {} sequences", drafts.len(), batch.len());
                    for (&(n, _), mut draft) in batch.iter().zip(drafts) {
                        let depth = sequences[n].depth;
                        ensure!(draft.tokens.len() >= depth, "a draft of {} tokens instead of {depth}", draft.tokens.len());
                        draft.tokens.truncate(depth);
                        draft.confidence.truncate(depth);
                        (sequences[n].seq.confidence, out[n]) = (draft.confidence, draft.tokens);
                    }
                    timing.steps += 1;
                }
                Ok(())
            };
            if let Some(graphs) = graphs {
                // One event cycle covers every chunk, independent of batch capacity.
                if let Some(target) = target { target.poll()?; }
                graphs.bank.cycle(batches)?;
            } else {
                batches()?;
            }
            timing.seconds += started.elapsed().as_secs_f64();
            Ok(out)
        })
    }
    fn draft_head_kind(&self) -> cuteafd_core::HeadScore {
        self.host.borrow().drafter.as_ref().map_or(cuteafd_core::HeadScore::None, |drafter| drafter.common.score_source())
    }
    fn configure_draft_scores(&self, traced: bool, scored: bool) {
        if let Some(drafter) = &self.host.borrow().drafter { drafter.common.set_selector_readback(traced, scored); }
    }
    fn draft_head<'d>(&self, draft: &'d DraftState) -> Option<&'d [f32]> {
        (!self.engine.has_mtp()).then_some(draft.confidence.as_slice())
    }

    fn accept(&self, verified: &mut [Verified<'_, Placement, DraftState, ()>], _: bool) -> Result<()> {
        if self.engine.has_mtp() {
            // Include target-only probes and completed turns: either can publish a snapshot.
            // The shared scheduler may have advanced placement.len while emitting.
            for seq in verified.iter() {
                ensure!(seq.kept.is_none_or(|(n, _)| n <= seq.rows.len()), "invalid native MTP verify commit");
            }
            self.commit_mtp(verified.iter().filter_map(|seq| seq.kept.map(|(keep, _)|
                (&*seq.placement, seq.start, seq.first_row, &seq.rows[..keep]))))?;
        }
        let mut rows = Vec::new();
        for seq in verified.iter_mut() {
            let keep = seq.kept.map_or(0, |(rows, _)| rows);
            ensure!(keep <= seq.rows.len(), "{keep} rows kept of {}", seq.rows.len());
            seq.placement.len = seq.start + keep;
            self.window.borrow_mut().commit(seq.placement.slot, seq.placement.len)?;
            if self.engine.has_mtp() { continue; }
            let Some((keep, _)) = seq.neural_kept() else { continue };
            rows.extend((0..keep).map(|row| ContextRow { tap_row: seq.first_row + row, slot: seq.placement.slot, position: seq.start + row }));
        }
        self.update_drafter(&rows)?;
        for seq in verified {
            if let Some((_, next)) = seq.neural_kept() { (seq.seq.ready, seq.seq.anchor) = (true, Some(next)); }
        }
        // Step-boundary online expert cache tick (`#1520` Step 3 / `#1567`): zero-stall, no-op in `off`/`static`.
        // Routed through `self.guarded` so any CUDA event query failure marks the backend failed and drains streams.
        self.guarded(|host| host.tick_online_expert_cache())?;
        Ok(())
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

    fn land_expert_transfers(&self) -> Result<()> {
        self.guarded(|host| host.land_online_expert_transfers())
    }
}

/// The scheduler seals what a round has accepted, before the rows of the next one.
impl<M> BmsPageSealer for Backend<'_, M> {
    fn seal(&self, site: SealSite, seals: &[BmsSeal]) -> Result<()> {
        ensure!(site == SealSite::Commit, "GLM-5.4's prefill seals its own pages");
        self.guarded(|_| self.engine.lead().bms.as_ref().context("GLM-5.4 has no BMS records")?.seal_committed(seals, &self.window.borrow()))
    }
}

#[cfg(test)]
mod drafter_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::glm54::prefill::{units, Limits as PrefillLimits};
    use cuteafd_core::{ImageKey, MediaSpan};
    use cuteafd_loader_glm54::families::glm54::{testing, GlmLoopConfig, WindowPages};

    const LIMITS: PrefillLimits = PrefillLimits { rows: 128, waves: 2, logit_rows: 64 };

    #[test]
    fn native_mtp_keeps_the_last_full_page_private() {
        let mut pool = RefPagePool::parity(12, PAGE_ROWS, 0);
        let source = Placement { pages: pool.alloc(3).unwrap(), len: 2 * PAGE_ROWS, ..Default::default() };
        let shared = pool.fork(&source.pages, source.len, 2).unwrap();
        assert!(check_append(&source, 1, &pool, false).is_ok());
        assert!(check_append(&source, 1, &pool, true).is_err());
        pool.release(&shared.pages);
        let (pages, copies) = pool.fork_writable(&source.pages, source.len, 3, source.len - 1).unwrap();
        assert_eq!(copies.len(), 1);
        assert_eq!((copies[0].from, copies[0].to, copies[0].rows), (source.pages[1], pages[1], PAGE_ROWS));
        assert_eq!(source.pages[0], pages[0]);
        let resumed = Placement { pages, len: source.len, ..Default::default() };
        for placement in [&source, &resumed] { check_append(placement, 1, &pool, true).unwrap(); }
    }

    fn jobs(set: &Rowset<'_>) -> Vec<(Range<usize>, Job)> {
        let rope = RopePositions::default();
        let spans = set.parts.iter().enumerate().map(|(slot, (rows, start, _))| Span { slot, pages: &[], start: *start, rows: rows.len(), rope: &rope }).collect::<Vec<_>>();
        units(&spans, &LIMITS, set.logit_rows, 106, false).unwrap().into_iter().map(|unit| (unit.rows.clone(), set.job(&unit, false).unwrap())).collect()
    }

    /// Whatever the units, every wanted row is copied once to its place.
    #[test]
    fn taps_and_logits_find_their_rows_in_every_unit() {
        for (total, logit_rows) in [(300usize, 1usize), (128, 1), (129, 1), (1000, 1), (300, 0), (1000, 0), (20, 20), (64, 64)] {
            for tapped in [1, total.min(100), total] {
                let set = Rowset { tokens: (0..total as u32).collect(), parts: vec![(0..total, 64, None)], logit_rows,
                    taps: vec![Rows { first: total - tapped, rows: tapped, to: 0 }] };
                let (mut heads, mut taps) = (vec![None; logit_rows], vec![None; tapped]);
                for (rows, job) in jobs(&set) {
                    assert_eq!(job.tokens, set.tokens[rows.clone()]);
                    for (wanted, out) in [(&job.heads, &mut heads), (&job.taps, &mut taps)] {
                        for part in wanted.iter() { for n in 0..part.rows { assert_eq!(out[part.to + n].replace(rows.start + part.first + n), None); } }
                    }
                }
                assert!(heads.iter().enumerate().all(|(n, row)| *row == Some(total - logit_rows + n)), "{total} {logit_rows}");
                assert!(taps.iter().enumerate().all(|(n, row)| *row == Some(total - tapped + n)));
            }
        }
    }

    #[test]
    fn packed_taps_keep_restored_positions_and_skip_non_neural_members() {
        let limits = Limits { rows: 128, chunk_rows: 128, max_context: 1024, taps: Some(128) };
        let chunks = [(63, 2), (0, 7), (257, 1)];
        let segments = prefill_packing::plan(&chunks, &limits).unwrap();
        let (taps, updates) = packed_taps(&segments, |n| [Some(4), None, Some(2)][n]);
        assert_eq!(taps, [Rows { first: 0, rows: 2, to: 0 }, Rows { first: 9, rows: 1, to: 9 }]);
        assert_eq!(updates, [(4, 0, 63), (4, 1, 64), (2, 9, 257)].map(|(slot, tap_row, position)| ContextRow { slot, tap_row, position }));
        let exact = Limits { rows: PackingMode::Exact.unattested_route_cap().unwrap(), ..limits };
        assert!(prefill_packing::plan(&chunks, &exact).is_err());
    }

    #[test]
    fn packed_prompts_get_the_logits_of_their_last_rows() {
        let set = Rowset { tokens: vec![7; 71], parts: vec![(0..50, 0, None), (50..51, 64, None), (51..71, 0, None)], logit_rows: 1, taps: Vec::new() };
        let jobs = jobs(&set);
        assert_eq!(jobs.len(), 1);
        assert_eq!(jobs[0].1.heads, [(49, 0), (50, 1), (70, 2)].map(|(first, to)| Rows { first, rows: 1, to }));
    }

    /// An image lies across two units, and in a packed unit behind another prompt.
    #[test]
    fn image_rows_go_where_their_placeholders_are() {
        let hidden = 1;
        let key = ImageKey([3; 32]);
        let span = MediaSpan { key: key.into(), start: 120, len: 40 };
        let mut media = RequestMedia::new(vec![span], hidden, 300).unwrap();
        let mut cache = EmbeddingCache::new(1 << 20);
        let _pin = cache.reserve(key, 80).unwrap();
        media.attach(cache.complete(key, (0..80u8).collect()).unwrap()).unwrap();
        let set = Rowset { tokens: vec![0; 300], parts: vec![(0..300, 0, Some(&media))], logit_rows: 1, taps: Vec::new() };
        let found = jobs(&set).into_iter().flat_map(|(rows, job)| job.media.indices.iter().zip(job.media.features.chunks_exact(2))
            .map(|(&row, bytes)| (rows.start + row as usize, bytes[0])).collect::<Vec<_>>()).collect::<Vec<_>>();
        assert_eq!(found, (0..40).map(|n| (120 + n, 2 * n as u8)).collect::<Vec<_>>());
        let set = Rowset { tokens: vec![0; 60], parts: vec![(0..20, 0, None), (20..60, 110, Some(&media))], logit_rows: 1, taps: Vec::new() };
        // Row 110 of the prompt is row 20 of the unit, so the image begins at row 30.
        assert_eq!(jobs(&set)[0].1.media.indices, (30..60).collect::<Vec<u32>>());
    }

    /// The last sequence finds no room: the others keep the windows they had. Rows nobody accepted are given up.
    #[test]
    fn windows_are_reserved_for_all_sequences_or_for_none() {
        let cfg = GlmLoopConfig::from_hf(&testing::config()).unwrap();
        let mut pool = WindowPool::new(WindowPages::new(&cfg, 1), 3, 0, 7).unwrap();
        reserve(&mut pool, &[(0, 0, 100), (1, 0, 100)]).unwrap();
        pool.commit(0, 100).unwrap();
        pool.commit(1, 100).unwrap();
        let before = pool.free();
        assert!(reserve(&mut pool, &[(0, 100, 64), (1, 100, 64), (2, 0, 128)]).is_err());
        assert_eq!((pool.free(), pool.len(0).unwrap(), pool.len(1).unwrap(), pool.len(2).unwrap()), (before.clone(), 100, 100, 0));
        reserve(&mut pool, &[(0, 100, 64)]).unwrap();
        reserve(&mut pool, &[(0, 100, 1)]).unwrap();
        pool.commit(0, 100).unwrap();
        assert_eq!(pool.free(), before);
    }

    #[test]
    fn spark_kv_tier_slot_distinguishes_never_admitted_from_already_consumed() -> Result<()> {
        let mut unadmitted = SparkKvTierSlot::Unadmitted;
        let err = unadmitted.take_for_prefix_cache().err().expect("unadmitted must error");
        assert!(format!("{err:#}").contains("never admitted"), "{err:#}");
        // Repeated attempts on an unadmitted slot stay unadmitted.
        let err2 = unadmitted.take_for_prefix_cache().err().expect("unadmitted stays unadmitted");
        assert!(format!("{err2:#}").contains("never admitted"), "{err2:#}");

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = Arc::new(fixture.load()?);
        let mut ready = SparkKvTierSlot::Ready(crate::shared::prefix::SparkKvTierSpec {
            library,
            peers: vec!["192.0.2.1:19441".parse()?],
            per_rank_arena_bytes: 2 << 20,
            gpu_ids: vec![0],
            shared_ctx: None,
            timeout: std::time::Duration::from_secs(5),
        });
        assert!(ready.take_for_prefix_cache().is_ok());
        let consumed_err = ready.take_for_prefix_cache().err().expect("second take must error");
        assert!(format!("{consumed_err:#}").contains("already consumed"), "{consumed_err:#}");
        Ok(())
    }
}
