//! Token-table adapter: rows read ahead into the table's bounded row cache
//! (from admission for prompts, as soon as decode tokens are known), each step's
//! gather a cache lookup plus copy into pinned staging, and a host-triggered
//! H2D at the consumer.
use anyhow::{ensure, Context, Result};
use super::memory::device::{Device, Stream};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary, PinnedBytes};
use cuteafd_loader_io::{GatherFailure, GatherPoll, GatherTicket, MappedTable, TableStatsSnapshot};
use cuteafd_loader_io::formats::mapped_table::ReadPriority;
use cuteafd_loader_io::{formats::mapped_table::lookahead::LookaheadHandle, formats::mapped_table::lookahead::RowSource as AheadSource, formats::mapped_table::lookahead::UnitPlan};
use cuteafd_loader_io::{formats::mapped_table::token_table::TokenTable, formats::mapped_table::token_table::TokenTableLookahead};
use cuteafd_loader_io::shared::token_table::TablePipeline;
use cuteafd_loader_io::shared::token_table::AdmissionTimedOut;
use std::{cell::{Cell, RefCell}, ffi::c_void, sync::{Arc, Mutex}, time::Duration};
use crate::shared::memory::Tag;

/// How long a consumer waits for its rows (and for a staging slot) before it
/// gives up on the request (unchanged by #1817; only the failure is typed).
const GATHER_WAIT: Duration = Duration::from_secs(120);

/// Host gather and admission timeouts are the only request-local failures
/// here: every copy, event, quarantine and worker failure stays terminal.
fn gather_timeout(table: &str, cause: anyhow::Error) -> anyhow::Error {
    anyhow::Error::new(crate::shared::experts::rtx::pair::RecoverableStepError::new(
        crate::shared::experts::rtx::pair::Recovery::HostGather, format!("{table} token-table: {cause:#}")))
}

/// The consumer's bounded wait for its gathered rows. A timeout cancels the
/// ticket (the worker returns the slot once its job ends) and is typed
/// request-local; a failed job or stopped worker is not.
pub fn wait_rows<S: Send + 'static, J>(table: &str, ticket: &mut GatherTicket<S, J, anyhow::Error>,
    timeout: Duration) -> Result<cuteafd_loader_io::GatherLease<S, J>> {
    match ticket.wait_timeout(timeout) {
        Ok(GatherPoll::Ready(lease)) => Ok(lease),
        Ok(_) => anyhow::bail!("token-table gather cancelled"),
        Err(GatherFailure::TimedOut(waited)) =>
            Err(gather_timeout(table, anyhow::anyhow!("gather wait timed out after {waited:?}"))),
        Err(GatherFailure::Job(error)) => Err(error),
        Err(GatherFailure::Worker(error)) => Err(error.into()),
    }
}
pub trait RowSource: Send + Sync {
    fn units(&self) -> usize;
    fn rows(&self, unit: usize) -> &[i64];
}
impl RowSource for Vec<i64> {
    fn units(&self) -> usize { 1 }
    fn rows(&self, unit: usize) -> &[i64] { assert_eq!(unit, 0); self }
}
impl<T: RowSource> RowSource for Vec<T> {
    fn units(&self) -> usize { self.len() }
    fn rows(&self, unit: usize) -> &[i64] { self[unit].rows(0) }
}
pub struct RowBatch { source: Arc<dyn RowSource>, begun: Mutex<Vec<bool>> }
#[derive(Clone)]
struct RowJob { batch: Arc<RowBatch>, unit: usize }
struct RowSlot { bytes: PinnedBytes }
type Pipeline = TablePipeline<RowSlot, RowJob>;
type Ticket = GatherTicket<RowSlot, RowJob, anyhow::Error>;
pub struct PendingRows { ticket: Option<Ticket>, job: RowJob, pipeline: Arc<Pipeline>, bytes: usize, decode: bool }

/// Optional Spark RemoteArena configuration for [`MappedTableDevice::new_with_spark`].
pub struct MappedTableSparkOptions<'b> {
    /// Memory-ledger tag for the opt-in 2 MiB THP `RowCache` backing.
    pub cache_tag: cuteafd_ffi::memory_ledger::Tag,
    /// Factory invoked AFTER installing the THP `RowCache` on `TokenTable` so the Spark reader
    /// registers and targets `token_table.cache()` directly (`Arc::ptr_eq`).
    pub reader_factory: Box<
        dyn FnOnce(&TokenTable) -> Result<Arc<dyn cuteafd_loader_io::SparkTableReader>> + 'b,
    >,
}

struct Destination { pointer: usize, consumed: *mut c_void, recorded: bool }
pub struct MappedTableDevice<'a> {
    library: &'a NativeLibrary,
    device: i32,
    name: &'static str,
    lookahead: TokenTableLookahead,
    prefill: Arc<Pipeline>,
    decode: Arc<Pipeline>,
    prefill_rows: usize,
    decode_rows: usize,
    prefill_slots: usize,
    host_workspace_bytes: usize,
    cache_bytes: usize,
    logged: Cell<TableStatsSnapshot>,
    destinations: RefCell<Vec<Destination>>,
    active_destination: Cell<usize>,
    upload: Stream<'a>,
    landed: *mut c_void,
    warm: Option<cuteafd_loader_io::formats::mapped_warm::TableWarm>,
}
impl<'a> MappedTableDevice<'a> {
    /// `prefill_rows`/`decode_rows` are table rows per staged prefill unit and
    /// decode step; `prefill_slots` units run in flight; `rows_per_token`
    /// table rows per token size the row cache.
    pub fn new(library: &'a NativeLibrary, name: &'static str, table: MappedTable,
        prefill_rows: usize, prefill_slots: usize, decode_rows: usize, rows_per_token: usize) -> Result<Self> {
        Self::new_with_spark(library, name, table, prefill_rows, prefill_slots, decode_rows, rows_per_token, None)
    }

    /// Variant of [`Self::new`] accepting optional Spark RemoteArena THP `RowCache` backing and
    /// reader attachment (Item #954). When `spark` is `Some`, the THP `RowCache` is installed and
    /// the Spark reader is attached BEFORE constructing [`TokenTableLookahead`] so look-ahead
    /// observes `Placement::Spark`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_spark(
        library: &'a NativeLibrary,
        name: &'static str,
        table: MappedTable,
        prefill_rows: usize,
        prefill_slots: usize,
        decode_rows: usize,
        rows_per_token: usize,
        spark: Option<MappedTableSparkOptions<'_>>,
    ) -> Result<Self> {
        table.prepare_reads();
        let _scope = cuteafd_ffi::memory_ledger::scope("mapped-table");
        let staging = cuteafd_loader_io::formats::mapped_table::MappedStaging::new(prefill_rows, prefill_slots, decode_rows, table.row_bytes())?;
        let shares = TokenTable::shares(prefill_rows / rows_per_token.max(1), prefill_slots,
            decode_rows / rows_per_token.max(1), rows_per_token);
        let cache_bytes = if spark.is_some() {
            TokenTable::cache_bytes_thp(table.row_bytes(), shares)
        } else {
            TokenTable::cache_bytes(table.row_bytes(), shares)
        };
        // This existing shared preflight includes the mapped pipeline's
        // host-only cache/workers. During the explicit load diagnostic
        // also enforce its named live host reserve before constructing it.
        // Do not hold the check across nested pinned allocation calls.
        if cuteafd_ffi::memory_ledger::load_diagnostic::active() {
            let bytes = staging.workspace_bytes.checked_add(cache_bytes).context("mapped table diagnostic bound overflow")?;
            cuteafd_ffi::memory_ledger::load_diagnostic::reserve_untracked_host_envelope(bytes,
                cuteafd_ffi::memory_ledger::Tag::staging("mapped-table/host-envelope"))?;
        }
        super::memory::budget::admit_host_memory(0, &[("staging/mapped-table", staging.total_bytes as u64),
            ("mapped-table/row-cache", cache_bytes as u64)], 0, 0)?;
        let device = library.cuda_get_device()?;
        table.name_stats(name);
        let logged = Cell::new(table.stats().snapshot());
        let table = match spark {
            Some(opts) => {
                let table = TokenTable::new_with_thp(table, shares, rows_per_token, opts.cache_tag)?;
                let reader = (opts.reader_factory)(&table)?;
                table.attach_spark_reader(reader)?;
                table
            }
            None => TokenTable::new(table, shares, rows_per_token)?,
        };
        let pipeline = |rows: usize, slots: usize, suffix: &str, priority: ReadPriority| -> Result<Arc<Pipeline>> {
            let table = Arc::clone(&table);
            let storage = (0..slots).map(|_| Ok(RowSlot { bytes: library.pinned_bytes(rows * table.row_bytes(), Tag::staging("shared/mapped-table-rows"))? }))
                .collect::<Result<Vec<_>>>()?;
            Ok(Arc::new(TablePipeline::new(&format!("{name}-{suffix}"), storage, move |slot: &mut RowSlot, job: &RowJob| {
                let ids = job.batch.source.rows(job.unit);
                let rows = ids.iter().map(|&id| u64::try_from(id)).collect::<std::result::Result<Vec<_>, _>>()?;
                let bytes = rows.len() * table.row_bytes();
                table.gather(&rows, &mut slot.bytes.bytes_mut()[..bytes], priority)
            }, |slot| Ok(slot.bytes.copy_ready()?))?))
        };
        let prefill = pipeline(prefill_rows, 2 * prefill_slots, "prefill", ReadPriority::Prefill)?;
        let decode = pipeline(decode_rows, 2, "decode", ReadPriority::Decode)?;
        let lookahead = TokenTableLookahead::new(name, table)?;
        Ok(Self { library, device, name, logged, lookahead,
            prefill, decode, prefill_rows, decode_rows, prefill_slots, host_workspace_bytes: staging.workspace_bytes,
            cache_bytes,
            destinations: RefCell::new(Vec::new()), active_destination: Cell::new(0),
            upload: Stream::new(Device { library, id: device })?,
            landed: library.cuda_event_create_ordering()?,
            warm: None })
    }
    pub fn host_workspace_bytes(&self) -> usize { self.host_workspace_bytes }
    pub fn token_table(&self) -> &Arc<TokenTable> { self.lookahead.table() }
    pub fn is_spark_backed(&self) -> bool { self.lookahead.table().is_spark_backed() }
    /// Drains any attached Spark RemoteArena reader via `#408` `fail_and_drain` on terminal
    /// scheduler shutdown. Idempotent when already drained or when local.
    pub fn fail_and_drain_spark_reader(&self, reason: &str) {
        self.lookahead.table().fail_and_drain_spark_reader(reason);
    }
    /// Starts an opt-in background Linux page-cache warm (`ENGRAM_WARM=on`) once `ready` holds.
    /// Fails closed if the table is Spark-backed (`ENGRAM_PLACEMENT=spark` conflict) or already
    /// warming; dropping this `MappedTableDevice` cancels the warmer cleanly.
    pub fn start_warm(&mut self, readers: usize, ready: impl Fn() -> bool + Send + 'static) -> Result<()> {
        ensure!(
            !self.is_spark_backed(),
            "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on"
        );
        ensure!(self.warm.is_none(), "mapped table warm already started");
        self.warm = Some(cuteafd_loader_io::formats::mapped_warm::TableWarm::start(
            self.name,
            Arc::clone(self.lookahead.table()),
            |table| vec![table.table()],
            readers,
            ready,
        )?);
        Ok(())
    }
    /// Diagnostic raw retained extents; neither the mapped file payload nor
    /// Vec/mmap reservation implies physical commitment. Worker metadata stays
    /// unknown. Do not alter the existing host admission or formula envelope.
    pub fn diagnostic_host_backing(&self) -> serde_json::Value {
        let table = self.lookahead.table();
        serde_json::json!({
            "mapped_file_payload_bytes": table.table().bytes(),
            "mapped_file_parts": table.table().part_count(),
            "row_cache": table.cache().diagnostic_backing_extents(),
            "planned_worker_workspace_bytes": self.host_workspace_bytes,
            "planned_row_cache_bytes": self.cache_bytes,
            "worker_metadata_bytes": null,
            "physical_commit_bytes": null,
        })
    }
    /// The row cache's host bytes (admitted at construction).
    pub fn cache_bytes(&self) -> usize { self.cache_bytes }
    /// Prefill units staged ahead of the one running.
    pub fn depth(&self) -> usize { self.prefill_slots }
    /// Read a prompt's rows (`source`, from absolute position `start`) into the
    /// row cache ahead of its gathers, in its prefill units.
    pub fn start_lookahead(&self, tag: u64, start: u64, source: Box<dyn AheadSource>, units: UnitPlan) -> LookaheadHandle {
        self.lookahead.start(tag, start, source, units)
    }
    pub fn decode_hint_tokens(&self) -> usize { self.lookahead.decode_hint_tokens() }
    /// Read a decode step's rows into the row cache now. Never blocks.
    pub fn prefetch_decode(&self, ids: &[i64]) -> Result<()> {
        let rows = ids.iter().map(|&id| u64::try_from(id).context("negative table row")).collect::<Result<Vec<_>>>()?;
        self.lookahead.decode(rows);
        Ok(())
    }
    pub fn batch(&self, source: Arc<dyn RowSource>) -> Arc<RowBatch> {
        Arc::new(RowBatch { begun: Mutex::new(vec![false; source.units()]), source })
    }
    pub fn begin_unit(&self, batch: &Arc<RowBatch>, unit: usize, decode: bool) -> Result<PendingRows> {
        let _device = Device { library: self.library, id: self.device }.enter()?;
        let mut begun = batch.begun.lock().unwrap_or_else(|p| p.into_inner());
        let entry = begun.get_mut(unit).context("invalid table unit")?;
        ensure!(!*entry, "table unit already begun");
        let ids = batch.source.rows(unit);
        let capacity = if decode { self.decode_rows } else { self.prefill_rows };
        let table = self.lookahead.table();
        ensure!(ids.len() <= capacity && ids.iter().all(|&id| id >= 0 && (id as u64) < table.table().rows()), "invalid table rows");
        let pipeline = Arc::clone(if decode { &self.decode } else { &self.prefill });
        let job = RowJob { batch: Arc::clone(batch), unit };
        let ticket = pipeline.try_submit(job.clone(), true)?;
        *entry = true;
        Ok(PendingRows { ticket, job, pipeline, bytes: ids.len() * table.row_bytes(), decode })
    }
    pub fn begin(&self, source: Arc<dyn RowSource>, decode: bool) -> Result<PendingRows> {
        self.begin_unit(&self.batch(source), 0, decode)
    }
    /// Called after independent preceding-layer work is enqueued, immediately
    /// before PLE. No copy-engine operation waits behind a host readiness flag.
    /// # Safety
    /// dst and stream are on this device and remain live until consumption.
    pub unsafe fn finish(&self, mut pending: PendingRows, dst: CuteafdDeviceBuffer, stream: *mut c_void) -> Result<usize> {
        let _device = Device { library: self.library, id: self.device }.enter()?;
        ensure!(!self.library.is_quarantined_after_failed_drain(), "token-table device is quarantined");
        ensure!(dst.device_id == self.device && dst.bytes >= pending.bytes, "token-table destination geometry");
        let started = std::time::Instant::now();
        // #1817: until the copy below is enqueued this consumer queued nothing;
        // a host-side wait that gives up here is request-local (`gather_timeout`).
        // Dropping a ticket cancels its job; the worker returns the slot itself.
        let mut ticket = match pending.ticket.take() {
            Some(ticket) => ticket,
            None => match pending.pipeline.submit_timeout(pending.job.clone(), true, GATHER_WAIT) {
                Ok(ticket) => ticket,
                Err(error) if error.is::<AdmissionTimedOut>() => return Err(gather_timeout(self.name, error)),
                Err(error) => return Err(error),
            },
        };
        if super::fault::fire(super::fault::Site::GatherTimeout) {
            ticket.cancel();
            return Err(gather_timeout(self.name, anyhow::anyhow!("gather wait timed out after {GATHER_WAIT:?} (injected)")));
        }
        let mut lease = wait_rows(self.name, &mut ticket, GATHER_WAIT)?;
        let stats = self.lookahead.table().table().stats();
        let elapsed = started.elapsed();
        stats.record_stall(elapsed);
        if pending.decode { stats.record_decode_stall(elapsed); }
        if elapsed >= Duration::from_micros(100) { stats.record_consumer_stall(pending.decode, elapsed); }
        let slot = lease.slot_mut().context("empty table lease")?;
        let mut destinations = self.destinations.borrow_mut();
        let index = match destinations.iter().position(|entry| entry.pointer == dst.ptr as usize) {
            Some(index) => index,
            None => { destinations.push(Destination { pointer: dst.ptr as usize,
                consumed: self.library.cuda_event_create_ordering()?, recorded: false }); destinations.len() - 1 }
        };
        let destination = &destinations[index];
        if destination.recorded {
            let gate_started = std::time::Instant::now();
            let deadline = gate_started + Duration::from_secs(120);
            let wait = (|| -> Result<()> {
                // Only the previous PLE reader, never unrelated execution-stream work.
                // SAFETY: destination owns this event on the current device.
                while !unsafe { self.library.cuda_event_query(destination.consumed)? } {
                    ensure!(std::time::Instant::now() < deadline, "token-table consumer gate timed out");
                    std::thread::sleep(Duration::from_micros(50));
                }
                Ok(())
            })();
            stats.record_destination_gate_wait(gate_started.elapsed());
            wait?;
        }
        self.active_destination.set(index);
        // SAFETY: the lease owns the pinned source, and remains retained through
        // copied_on even when a partially enqueued copy fails.
        let copied = unsafe { super::token_table::enqueue(self.library, slot.bytes.buffer(),
            &[super::token_table::CopyPlane { destination: dst, offset: 0, bytes: pending.bytes }], self.upload.raw) };
        // SAFETY: this stream contains all reads from the source.
        let fenced = unsafe { slot.bytes.copied_on(self.upload.raw) };
        pending.pipeline.retain_copy(lease);
        if copied.is_err() || fenced.is_err() {
            // SAFETY: failed enqueues must drain before destination teardown.
            if unsafe { self.library.cuda_stream_synchronize(self.upload.raw) }.is_err() { self.library.quarantine_module_after_failed_drain(); }
        }
        copied?; fenced?;
        // SAFETY: upload is already issued on a stream with no pending gate.
        // The consuming stream alone joins its landing, after earlier work.
        let landed = unsafe {
            self.library.cuda_event_record(self.landed, self.upload.raw)
                .and_then(|()| self.library.cuda_stream_wait_event(stream, self.landed))
        };
        if landed.is_err() && self.upload.drain().is_err() {
            self.library.quarantine_module_after_failed_drain();
        }
        landed?;
        Ok(pending.bytes)
    }
    /// Request-local recovery (#1817): drain this table's upload stream and
    /// return every copied staging slot whose copy completed. The owner drains
    /// the consuming streams first; a failure here is terminal.
    pub fn drain(&self) -> Result<()> {
        let _device = Device { library: self.library, id: self.device }.enter()?;
        ensure!(!self.library.is_quarantined_after_failed_drain(), "token-table device is quarantined");
        self.upload.drain()?;
        self.prefill.reclaim_copies()?;
        self.decode.reclaim_copies()
    }

    /// Record immediately after the PLE reader (or its captured segment).
    /// # Safety
    /// stream contains the reader of the most recently landed destination.
    pub unsafe fn consumed(&self, stream: *mut c_void) -> Result<()> {
        let _device = Device { library: self.library, id: self.device }.enter()?;
        let mut destinations = self.destinations.borrow_mut();
        let destination = destinations.get_mut(self.active_destination.get()).context("PLE consumption without landing")?;
        // SAFETY: event and stream belong to this device and outlive queued work.
        if let Err(error) = unsafe { self.library.cuda_event_record(destination.consumed, stream) } {
            // An unproved reader must never permit another destination overwrite.
            self.library.quarantine_module_after_failed_drain();
            return Err(error);
        }
        destination.recorded = true;
        Ok(())
    }
    pub fn log_interval(&self, event: &str) {
        let now = self.lookahead.table().table().stats().snapshot();
        let d = now.since(&self.logged.replace(now));
        if d.cache_hit_rows + d.distinct_rows + d.cache_wait_rows + d.lookahead_rows + d.stall_prefill_fallback_rows
            + d.stall_decode_fallback_rows + d.destination_gate_steps + d.decode_hint_rounds == 0 { return; }
        // Gather side: rows the gathers read themselves (fallback) or waited for
        // another reader to fill (pending); cache_wait_rows also counts the
        // look-ahead finding a gather ahead of it. Device side: rows read from
        // the table and their summed service time.
        tracing::info!(table = self.name, event, cache_hit_rows = d.cache_hit_rows, cache_wait_rows = d.cache_wait_rows,
            distinct_rows = d.distinct_rows, demand_rows = d.demand_rows, demand_hit_rows = d.demand_hit_rows,
            lookahead_rows = d.lookahead_rows, prefill_fallback_rows = d.stall_prefill_fallback_rows,
            prefill_pending_rows = d.stall_prefill_pending_rows, decode_fallback_rows = d.stall_decode_fallback_rows,
            decode_pending_rows = d.stall_decode_pending_rows, device_rows = d.page_misses,
            device_ms = d.miss_ns as f64 / 1e6, stall_ms = d.stall_ns as f64 / 1e6,
            decode_steps = d.decode_steps, decode_stall_ms = d.decode_stall_ns as f64 / 1e6,
            stall_decode_events = d.stall_decode_events, stall_prefill_events = d.stall_prefill_events,
            stall_decode_ms = d.stall_decode_ns as f64 / 1e6, stall_prefill_ms = d.stall_prefill_ns as f64 / 1e6,
            destination_gate_steps = d.destination_gate_steps, destination_gate_ms = d.destination_gate_ns as f64 / 1e6,
            destination_gate_histogram = ?d.destination_gate_histogram,
            decode_hint_rounds = d.decode_hint_rounds, decode_hint_rows = d.decode_hint_rows,
            decode_hint_replaced_rounds = d.decode_hint_replaced_rounds, locked_bytes = d.locked_bytes, "mapped table");
    }
}

impl Drop for MappedTableDevice<'_> {
    fn drop(&mut self) {
        let Ok(_device) = (Device { library: self.library, id: self.device }).enter() else {
            self.library.quarantine_module_after_failed_drain();
            return;
        };
        let drained = (|| -> Result<()> {
            // SAFETY: owner retains upload stream and all destination events.
            unsafe {
                self.library.cuda_stream_synchronize(self.upload.raw)?;
                for destination in self.destinations.get_mut().iter().filter(|d| d.recorded) {
                    self.library.cuda_event_synchronize(destination.consumed)?;
                }
            }
            Ok(())
        })();
        if drained.is_err() { self.library.quarantine_module_after_failed_drain(); return; }
        // SAFETY: all producers/readers have drained.
        unsafe {
            let _ = self.library.cuda_event_destroy(self.landed);
            for destination in self.destinations.get_mut() { let _ = self.library.cuda_event_destroy(destination.consumed); }
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn qwen_host_admission_retains_mapped_worker_workspace() {
        let source = include_str!("mapped_table.rs");
        let constructor = source.split("pub fn new(library:").nth(1).unwrap()
            .split("pub fn host_workspace_bytes").next().unwrap();
        assert!(constructor.contains("host_workspace_bytes: staging.workspace_bytes"));
        let engine = crate::shared::source_paths::read_family_source("qwen4", "engine.rs");
        let demands = engine.split("fn future_host_workspaces(&self").nth(1).unwrap()
            .split("/// Size every unit-table upload").next().unwrap();
        assert!(demands.contains("ple.mapped().host_workspace_bytes() as u64"));
        assert!(demands.contains("staging/mapped-table-worker"));
        assert!(demands.contains("(\"mapped-table/row-cache\".to_owned(), ple.mapped().cache_bytes() as u64)"));
    }

    #[test]
    fn prompts_read_ahead_from_admission_and_gathers_go_through_the_row_cache() {
        let scheduler = include_str!("qwen/scheduler.rs");
        let admit = scheduler.split("// Family table rows for the whole prompt are read from admission").nth(1).unwrap();
        assert!(admit.find("engine.read_ahead(&placement, &tokens, resume, &plan.chunks)").unwrap()
            < admit.find("prefills.push(Prefill {").unwrap());
        assert!(!scheduler.contains("engine.prefetch("), "per-chunk bursts are gone");
        let source = include_str!("mapped_table.rs");
        let new = source.split("pub fn new(library:").nth(1).unwrap().split("pub fn host_workspace_bytes").next().unwrap();
        assert!(new.contains("table.gather(&rows, &mut slot.bytes.bytes_mut()[..bytes], priority)"));
        assert!(new.contains("(\"mapped-table/row-cache\", cache_bytes as u64)"));
    }

    /// #1817: only the host-side wait and admission timeouts before any
    /// enqueue are request-local; every later failure in `finish` is terminal.
    #[test]
    fn only_pre_enqueue_gather_timeouts_are_request_local() {
        let source = include_str!("mapped_table.rs");
        let finish = source.split("pub unsafe fn finish(").nth(1).unwrap().split("pub fn drain(").next().unwrap();
        let enqueue = finish.find("super::token_table::enqueue(").unwrap();
        let typed: Vec<_> = finish.match_indices("gather_timeout(").map(|(at, _)| at).collect();
        assert!(!typed.is_empty() && typed.iter().all(|&at| at < enqueue), "a request-local error after the copy enqueue");
        assert!(finish.find("wait_rows(self.name, &mut ticket, GATHER_WAIT)").unwrap() < enqueue);
        assert!(finish.contains("Err(error) if error.is::<AdmissionTimedOut>()"));
        assert!(finish.find("fault::Site::GatherTimeout").unwrap() < enqueue);
        let wait = source.split("pub fn wait_rows<").nth(1).unwrap().split("\n}").next().unwrap();
        assert_eq!(wait.matches("gather_timeout(").count(), 1, "only TimedOut is request-local");
        assert!(wait.contains("Err(GatherFailure::Job(error)) => Err(error)"));
        assert!(wait.contains("Err(GatherFailure::Worker(error)) => Err(error.into())"));
        assert!(source.contains("const GATHER_WAIT: Duration = Duration::from_secs(120);"), "timeouts are unchanged");
    }

    #[test]
    fn landing_gates_previous_consumer_not_execution_tail() {
        let source = include_str!("mapped_table.rs");
        let finish = source.split("pub unsafe fn finish(").nth(1).unwrap().split("pub unsafe fn consumed(").next().unwrap();
        assert!(finish.contains("cuda_event_query(destination.consumed)"));
        assert!(!finish.contains("cuda_stream_synchronize(stream)"));
        assert!(finish.contains("cuda_stream_wait_event(stream, self.landed)"));
        let engine = crate::shared::source_paths::read_family_source("qwen4", "engine.rs");
        let ple = engine.split("    fn ple(").nth(1).unwrap().split("    fn w8(").next().unwrap();
        assert!(ple.contains("table.mapped().consumed(self.execution_stream())"));
    }
}
