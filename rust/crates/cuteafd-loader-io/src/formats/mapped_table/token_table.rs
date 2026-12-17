//! A single-plane token table (Qwen PLE n-grams) behind the shared row cache and
//! look-ahead: prompts are read ahead from admission, decode rows as soon as
//! the token is known, and each gather is a cache lookup plus a copy into the
//! caller's staging, reading only rows nobody has fetched.
use super::lookahead::{Lookahead, LookaheadHandle, LookaheadTable, RowLanding, RowSource, UnitPlan};
use super::remote::{SparkTableRead, SparkTableReader, SpotCheckTable};
use super::row_cache::{Lookup, RowCache, RowClass};
use super::{GatherMode, MappedTable, PreparedTableGather, ReadPriority, TableStats};
use anyhow::{ensure, Context, Result};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

/// A mapped table with its row cache.
pub struct TokenTable {
    table: Arc<MappedTable>,
    cache: Arc<RowCache>,
    rows_per_token: usize,
    /// Optional Spark RemoteArena one-sided RDMA reader (`ENGRAM_PLACEMENT=spark` / `auto`).
    /// Retained across `#408` failover so RDMA registrations and THP storage stay accounted until drop.
    spark_reader: OnceLock<Arc<dyn SparkTableReader>>,
    /// Tests only: a placement other than the files' own.
    #[cfg(test)]
    placement: Option<super::placement::Placement>,
}

/// A look-ahead read of one table: its rows land in a private buffer.
struct TableLanding { gather: PreparedTableGather, table: Arc<MappedTable>, bytes: Vec<u8> }
impl RowLanding for TableLanding {
    fn poll(&mut self) -> Result<bool> { Ok(self.gather.poll(&self.table, &mut self.bytes)?) }
    fn row(&self, index: usize) -> [&[u8]; 2] {
        let width = self.table.row_bytes();
        [&self.bytes[index * width..(index + 1) * width], &[]]
    }
}

/// A Spark RemoteArena look-ahead read: rows land directly into reserved `RowCache` slots
/// under a `DmaHold`, so `lookahead::publish` flips slot states via `Pins::publish_landed`
/// with zero copying (RFC #425 R2 §4c).
struct SparkRowLanding {
    read: Option<Box<dyn SparkTableRead>>,
    reader: Arc<dyn SparkTableReader>,
}
impl RowLanding for SparkRowLanding {
    fn poll(&mut self) -> Result<bool> {
        let Some(read) = self.read.as_mut() else {
            return Ok(true);
        };
        match read.poll() {
            Ok(done) => Ok(done),
            Err(err) => {
                self.read = None;
                self.reader
                    .fail_and_drain("TokenTable look-ahead Spark RDMA READ failed");
                Err(err)
            }
        }
    }
    fn row(&self, _index: usize) -> [&[u8]; 2] {
        unreachable!("SparkRowLanding lands directly in RowCache; call publish_landed")
    }
    fn landed_in_cache(&self) -> bool {
        true
    }
}

impl LookaheadTable for TokenTable {
    fn cache(&self) -> &Arc<RowCache> { &self.cache }
    fn start_read(&self, rows: &[u64], slots: &[u32], pins: &mut super::row_cache::Pins, priority: ReadPriority) -> Result<Box<dyn RowLanding>> {
        self.start_read_checked(rows, slots, pins, priority, true)?
            .ok_or_else(|| anyhow::anyhow!("unexpected remote fallback refusal when allowed"))
    }
    fn start_read_checked(
        &self,
        rows: &[u64],
        slots: &[u32],
        pins: &mut super::row_cache::Pins,
        priority: ReadPriority,
        allow_remote_fallback: bool,
    ) -> Result<Option<Box<dyn RowLanding>>> {
        if let Some(reader) = self.spark_reader().filter(|r| r.is_active()) {
            let hold = pins.hold_for_dma(slots)?;
            match reader.start_read(rows, slots, Some(hold), &[], priority) {
                Ok(read) => {
                    return Ok(Some(Box::new(SparkRowLanding {
                        read: Some(read),
                        reader: Arc::clone(reader),
                    })));
                }
                Err(err) => {
                    reader.fail_and_drain("TokenTable look-ahead Spark RDMA start_read failed");
                    return Err(err);
                }
            }
        }
        if !allow_remote_fallback && self.mapped_placement() == super::placement::Placement::Remote {
            return Ok(None);
        }
        let mut bytes = vec![0; rows.len() * self.table.row_bytes()];
        let slots: Vec<usize> = (0..rows.len()).collect();
        let gather = self.table.prepare_gather(rows, &slots, &mut bytes, priority, 1, GatherMode { no_wait: true })?;
        Ok(Some(Box::new(TableLanding { gather, table: Arc::clone(&self.table), bytes })))
    }
    fn stats(&self) -> &TableStats { self.table.stats() }
    fn rows_per_token(&self) -> usize { self.rows_per_token }
    fn placement(&self) -> super::placement::Placement {
        if self.is_spark_active() {
            return super::placement::Placement::Spark;
        }
        self.mapped_placement()
    }
}

impl TokenTable {
    fn mapped_placement(&self) -> super::placement::Placement {
        #[cfg(test)]
        if let Some(placement) = self.placement { return placement; }
        self.table.placement()
    }
    /// `shares` are the cache's (prefill, decode) rows; `rows_per_token` bounds
    /// a prompt token's rows.
    pub fn new(table: MappedTable, shares: [usize; 2], rows_per_token: usize) -> Result<Arc<Self>> {
        let cache = RowCache::new(table.row_bytes(), shares, table.shared_stats())?;
        Ok(Arc::new(Self {
            table: Arc::new(table),
            cache,
            rows_per_token,
            spark_reader: OnceLock::new(),
            #[cfg(test)]
            placement: None,
        }))
    }
    /// Constructs a `TokenTable` backed by an opt-in best-effort 2 MiB THP [`RowCache`] for
    /// coordinator Spark RemoteArena RDMA landings (falls back cleanly to 4 KiB pages on
    /// fragmented hosts while preserving `MADV_DONTFORK` and `memory_ledger` accounting).
    pub fn new_with_thp(
        table: MappedTable,
        shares: [usize; 2],
        rows_per_token: usize,
        tag: cuteafd_ffi::memory_ledger::Tag,
    ) -> Result<Arc<Self>> {
        let capacity = shares[0]
            .checked_add(shares[1])
            .context("token-table THP RowCache capacity overflow")?;
        let cache = RowCache::with_thp_backing(
            table.row_bytes(),
            capacity,
            shares,
            table.shared_stats(),
            tag,
        )?;
        Ok(Arc::new(Self {
            table: Arc::new(table),
            cache,
            rows_per_token,
            spark_reader: OnceLock::new(),
            #[cfg(test)]
            placement: None,
        }))
    }
    /// Constructs a `TokenTable` backed by an opt-in 2 MiB THP [`RowCache`] using an injectable
    /// [`ThpSystem`] probe for deterministic CPU tests.
    pub fn new_with_thp_system(
        table: MappedTable,
        shares: [usize; 2],
        rows_per_token: usize,
        tag: cuteafd_ffi::memory_ledger::Tag,
        sys: &dyn cuteafd_ffi::thp_arena::ThpSystem,
    ) -> Result<Arc<Self>> {
        let capacity = shares[0]
            .checked_add(shares[1])
            .context("token-table THP RowCache capacity overflow")?;
        let cache = RowCache::with_thp_backing_system(
            table.row_bytes(),
            capacity,
            shares,
            table.shared_stats(),
            tag,
            sys,
        )?;
        Ok(Arc::new(Self {
            table: Arc::new(table),
            cache,
            rows_per_token,
            spark_reader: OnceLock::new(),
            #[cfg(test)]
            placement: None,
        }))
    }
    /// Attach a Spark RemoteArena one-sided RDMA reader before constructing [`TokenTableLookahead`].
    ///
    /// Fails closed if a reader is already attached (preventing orphaning an in-flight reader and
    /// its `RowCache` MR registration) or if `reader.cache()` is not the exact [`RowCache`]
    /// installed on this table (`Arc::ptr_eq`), preventing one-sided RDMA landings from targeting
    /// a stale cache.
    pub fn attach_spark_reader(&self, reader: Arc<dyn SparkTableReader>) -> Result<()> {
        ensure!(
            self.spark_reader.get().is_none(),
            "TokenTable already has a SparkTableReader attached"
        );
        ensure!(
            Arc::ptr_eq(reader.cache(), &self.cache),
            "SparkTableReader RowCache identity mismatch: reader targets a different RowCache than this TokenTable"
        );
        self.spark_reader
            .set(reader)
            .map_err(|_| anyhow::anyhow!("TokenTable already has a SparkTableReader attached"))?;
        Ok(())
    }
    pub fn spark_reader(&self) -> Option<&Arc<dyn SparkTableReader>> {
        self.spark_reader.get()
    }
    pub fn is_spark_backed(&self) -> bool {
        self.spark_reader.get().is_some()
    }
    pub fn is_spark_active(&self) -> bool {
        self.spark_reader.get().is_some_and(|r| r.is_active())
    }
    /// Drains any attached Spark RemoteArena reader via `#408` `fail_and_drain`, ensuring in-flight
    /// DMA finishes before falling back to local [`MappedTable`] while retaining host memory
    /// charges as long as any DMA, RDMA registration, or THP backing remains live. Idempotent.
    pub fn fail_and_drain_spark_reader(&self, reason: &str) {
        if let Some(reader) = self.spark_reader.get() {
            reader.fail_and_drain(reason);
        }
    }
    /// Cache shares for prefill units of `unit_rows` tokens `depth` deep (the
    /// look-ahead's window plus the unit in flight) and `decode_rows` decode rows
    /// (two verify windows), at `rows_per_token` rows a token.
    pub fn shares(unit_rows: usize, depth: usize, decode_rows: usize, rows_per_token: usize) -> [usize; 2] {
        [(super::lookahead::window_units(depth) + 1) * unit_rows * rows_per_token, 2 * decode_rows * rows_per_token]
    }
    /// Host bytes of a cache of `shares` rows of `row_bytes`.
    pub fn cache_bytes(row_bytes: usize, shares: [usize; 2]) -> usize { RowCache::host_bytes(row_bytes, shares) }
    /// Host bytes of a 2 MiB THP-backed cache of `shares` rows of `row_bytes`.
    pub fn cache_bytes_thp(row_bytes: usize, shares: [usize; 2]) -> usize {
        RowCache::host_bytes_thp(row_bytes, shares[0] + shares[1])
    }
    pub fn table(&self) -> &MappedTable { &self.table }
    pub fn cache(&self) -> &Arc<RowCache> { &self.cache }
    pub fn rows_per_token(&self) -> usize { self.rows_per_token }
    pub fn row_bytes(&self) -> usize { self.table.row_bytes() }

    /// Packs arbitrary row IDs from the local [`MappedTable`] into `dst` (used by the mandatory
    /// post-fill 1,024-row per-column Spark RemoteArena spot-check, RFC #425 R2 §4b).
    pub fn pack_rows(&self, rows: &[u64], dst: &mut [u8]) -> Result<()> {
        let width = self.table.row_bytes();
        let expected = rows
            .len()
            .checked_mul(width)
            .context("token-table pack_rows byte length overflow")?;
        ensure!(
            dst.len() == expected,
            "token-table pack_rows destination length {} != expected {expected}",
            dst.len()
        );
        if rows.is_empty() {
            return Ok(());
        }
        self.table.gather_into(rows, dst)?;
        Ok(())
    }

    /// Release clean OS page cache behind the local checkpoint mapping (`POSIX_FADV_DONTNEED`).
    pub fn drop_cached(&self) {
        self.table.drop_cached();
    }

    /// Gather `ids` (in order, duplicates allowed) into `output`, `row_bytes`
    /// each: cached rows are copied, rows another reader is filling are waited
    /// for, and the rest are read here (and published when the cache admits them).
    /// A demand gather of the first table reads ahead of look-ahead reads.
    pub fn gather(&self, ids: &[u64], output: &mut [u8], priority: ReadPriority) -> Result<()> {
        self.gather_at_priority(ids, output, priority.first())
    }

    /// Gather `ids` into `output` at the caller's exact [`ReadPriority`] (multi-table
    /// families pass `priority.first()` for their first table and `priority` for later ones).
    pub fn gather_at_priority(&self, ids: &[u64], output: &mut [u8], priority: ReadPriority) -> Result<()> {
        let width = self.table.row_bytes();
        ensure!(output.len() == ids.len() * width, "token-table gather destination differs from its rows");
        // Distinct rows in order; duplicates are copied from their first slot.
        let mut first = HashMap::with_capacity(ids.len());
        let (mut distinct, mut slots, mut dups) = (Vec::new(), Vec::new(), Vec::new());
        for (slot, &id) in ids.iter().enumerate() {
            ensure!(id < self.table.rows(), "token-table row {id} outside its {} rows", self.table.rows());
            match first.entry(id) {
                std::collections::hash_map::Entry::Occupied(canonical) => dups.push((*canonical.get(), slot)),
                std::collections::hash_map::Entry::Vacant(entry) => { entry.insert(slot); distinct.push(id); slots.push(slot); }
            }
        }
        let class = if priority.is_decode() { RowClass::Decode } else { RowClass::Prefill };
        let (mut pins, lookups) = self.cache.acquire_demand(&distinct, class);
        let (mut misses, mut pending) = (Vec::new(), Vec::new());
        for ((lookup, &id), &slot) in lookups.iter().zip(&distinct).zip(&slots) {
            match *lookup {
                Lookup::Ready(cached) => output[slot * width..(slot + 1) * width].copy_from_slice(pins.row(cached)),
                Lookup::Wait(cached) => pending.push((cached, slot, id)),
                Lookup::Fill(cached) => misses.push((id, Some(cached), slot)),
                Lookup::Uncached => misses.push((id, None, slot)),
            }
        }
        let read = |misses: &[(u64, Option<u32>, usize)], output: &mut [u8]| -> Result<Vec<u8>> {
            let ids: Vec<u64> = misses.iter().map(|m| m.0).collect();
            let mut bytes = vec![0; ids.len() * width];
            let dense: Vec<usize> = (0..ids.len()).collect();
            self.table.prepare_gather(&ids, &dense, &mut bytes, priority, 2, GatherMode::default())?
                .finish(&self.table, &mut bytes)?;
            for (i, &(_, _, slot)) in misses.iter().enumerate() {
                output[slot * width..(slot + 1) * width].copy_from_slice(&bytes[i * width..(i + 1) * width]);
            }
            Ok(bytes)
        };
        let mut fallback = misses.len();
        if !misses.is_empty() {
            if let Some(reader) = self.spark_reader().filter(|r| r.is_active()) {
                let mut cached_ids = Vec::new();
                let mut cached_slots = Vec::new();
                let mut cached_targets = Vec::new();
                let mut uncached_ids = Vec::new();
                let mut uncached_targets = Vec::new();
                for &(id, cached, out_slot) in &misses {
                    match cached {
                        Some(c) => {
                            cached_ids.push(id);
                            cached_slots.push(c);
                            cached_targets.push((c, out_slot));
                        }
                        None => {
                            uncached_ids.push(id);
                            uncached_targets.push(out_slot);
                        }
                    }
                }
                let hold = if cached_slots.is_empty() {
                    None
                } else {
                    Some(pins.hold_for_dma(&cached_slots)?)
                };
                match reader.start_read(&cached_ids, &cached_slots, hold, &uncached_ids, priority) {
                    Ok(mut spark_read) => match spark_read.finish() {
                        Ok(()) => {
                            pins.publish_landed(&cached_slots)?;
                            for &(cached, out_slot) in &cached_targets {
                                output[out_slot * width..(out_slot + 1) * width]
                                    .copy_from_slice(pins.row(cached));
                            }
                            for (u_idx, &out_slot) in uncached_targets.iter().enumerate() {
                                output[out_slot * width..(out_slot + 1) * width]
                                    .copy_from_slice(spark_read.uncached_row(u_idx));
                            }
                        }
                        Err(err) => {
                            drop(spark_read);
                            reader.fail_and_drain(
                                "TokenTable Spark RemoteArena read failed mid-burst",
                            );
                            tracing::warn!(
                                rows = misses.len(),
                                %err,
                                "Spark RemoteArena token-table read failed mid-burst; failing over explicitly to local MappedTable"
                            );
                            // Never publish partially-landed DMA slots; complete exact bytes
                            // from the local MappedTable.
                            read(&misses, output)?;
                        }
                    },
                    Err(err) => {
                        reader.fail_and_drain("TokenTable Spark RemoteArena read failed at submit");
                        tracing::warn!(
                            rows = misses.len(),
                            %err,
                            "Spark RemoteArena token-table read unavailable at submit; failing over explicitly to local MappedTable"
                        );
                        // Leave reserved slots unpublished (Pins::drop fails them safely
                        // without touching any DMA-quarantined slot).
                        read(&misses, output)?;
                    }
                }
            } else {
                let bytes = read(&misses, output)?;
                pins.publish_all(misses.iter().enumerate().filter_map(|(i, &(_, cached, _))|
                    cached.map(|c| (c, [&bytes[i * width..(i + 1) * width], &[][..]]))))?;
            }
        }
        let mut failed = Vec::new();
        for &(cached, slot, id) in &pending {
            if pins.wait(cached) { output[slot * width..(slot + 1) * width].copy_from_slice(pins.row(cached)); }
            else { failed.push((id, None, slot)); }
        }
        if !failed.is_empty() {
            // Their filler stopped (a cancelled request or failed read): read them here.
            read(&failed, output)?;
            fallback += failed.len();
        }
        let waited = pending.len() - failed.len();
        if fallback > 0 || waited > 0 { self.table.stats().record_gather_misses(class == RowClass::Decode, fallback, waited); }
        drop(pins);
        for (source, slot) in dups {
            output.copy_within(source * width..(source + 1) * width, slot * width);
        }
        Ok(())
    }
}

impl SpotCheckTable for TokenTable {
    fn row_width(&self) -> usize { self.row_bytes() }
    fn cache(&self) -> &Arc<RowCache> { self.cache() }
    fn pack_rows(&self, rows: &[u64], dst: &mut [u8]) -> Result<()> {
        TokenTable::pack_rows(self, rows, dst)
    }
    fn drop_cached(&self) {
        TokenTable::drop_cached(self)
    }
}

/// A prompt's rows for a one-table look-ahead: `hash(tokens)` appends each
/// token's rows (in token order) and advances its own history.
pub struct HashedSource<H: FnMut(&[u32], &mut Vec<u64>) -> Result<()> + Send + 'static> {
    pub tokens: Vec<u32>,
    pub hash: H,
}
impl<H: FnMut(&[u32], &mut Vec<u64>) -> Result<()> + Send + 'static> RowSource for HashedSource<H> {
    fn tokens(&self) -> usize { self.tokens.len() }
    fn rows(&mut self, tokens: std::ops::Range<usize>) -> Result<Vec<Vec<u64>>> {
        let mut rows = Vec::new();
        (self.hash)(&self.tokens[tokens], &mut rows)?;
        Ok(vec![rows])
    }
}

/// A token table with its look-ahead planner.
pub struct TokenTableLookahead { table: Arc<TokenTable>, planner: Lookahead }
impl TokenTableLookahead {
    pub fn new(name: &str, table: Arc<TokenTable>) -> Result<Self> {
        let planner = Lookahead::new(name, vec![Arc::clone(&table) as Arc<dyn LookaheadTable>], 1)
            .context("starting a token-table look-ahead")?;
        Ok(Self { table, planner })
    }
    pub fn table(&self) -> &Arc<TokenTable> { &self.table }
    pub fn decode_hint_tokens(&self) -> usize { self.planner.decode_hint_tokens() }
    /// Read ahead a prompt's rows (`source`, from absolute position `start`) in its units.
    pub fn start(&self, tag: u64, start: u64, source: Box<dyn RowSource>, units: UnitPlan) -> LookaheadHandle {
        self.planner.start(tag, start, source, units)
    }
    /// Read a decode round's rows into the decode share now. Never blocks.
    pub fn decode(&self, rows: Vec<u64>) { if !rows.is_empty() { self.planner.decode(0, vec![rows]); } }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::mapped_table::RowFormat;
    use std::os::unix::fs::FileExt;

    fn fixture(rows: u64, width: usize, shares: [usize; 2]) -> Result<(tempfile::NamedTempFile, Arc<TokenTable>)> {
        let file = tempfile::NamedTempFile::new()?;
        file.as_file().set_len(rows * width as u64)?;
        for row in 0..rows { file.as_file().write_all_at(&vec![(row % 251) as u8; width], row * width as u64)?; }
        // SAFETY: the fixture file outlives the mapping.
        let table = unsafe { MappedTable::single(file.path(), 0, rows, RowFormat { dtype: cuteafd_core::DType::U8, width, row_bytes: width })? };
        Ok((file, TokenTable::new(table, shares, 4)?))
    }

    #[test]
    fn gather_copies_duplicates_and_publishes_into_the_cache() -> Result<()> {
        let (_file, table) = fixture(1000, 160, [64, 16])?;
        let ids = [7u64, 3, 7, 999, 3, 0];
        let mut out = vec![0u8; ids.len() * 160];
        table.gather(&ids, &mut out, ReadPriority::Prefill)?;
        for (i, &id) in ids.iter().enumerate() { assert!(out[i * 160..(i + 1) * 160].iter().all(|&b| b == (id % 251) as u8)); }
        // Every distinct row is now cached.
        let (pins, lookups) = table.cache().acquire(&[0, 3, 7, 999], RowClass::Decode);
        assert!(lookups.iter().all(|l| matches!(l, Lookup::Ready(_))), "{lookups:?}");
        drop(pins);
        // A gather past the share reads uncached rows privately and stays exact.
        let ids: Vec<u64> = (100..300).collect();
        let mut out = vec![0u8; ids.len() * 160];
        table.gather(&ids, &mut out, ReadPriority::Prefill)?;
        for (i, &id) in ids.iter().enumerate() { assert_eq!(out[i * 160], (id % 251) as u8); }
        Ok(())
    }

    /// A remote-only table reads a prompt ahead only from the call after the one
    /// running: the running call's rows are left to its demand gathers.
    #[test]
    fn remote_tables_read_ahead_from_the_next_call() -> Result<()> {
        let (_file, table) = fixture(4096, 160, [4 * 512, 64])?;
        let mut owned = Arc::try_unwrap(table).ok().expect("sole owner");
        owned.placement = Some(super::super::placement::Placement::Remote);
        let table = Arc::new(owned);
        let ahead = TokenTableLookahead::new("test-remote", Arc::clone(&table))?;
        assert!(ahead.planner.remote());
        let hash = |t: &[u32], rows: &mut Vec<u64>| -> Result<()> {
            rows.extend(t.iter().flat_map(|&t| (0..4u64).map(move |h| u64::from(t) * 4 + h)));
            Ok(())
        };
        // The API permits a queued remote request to read call 0 before it
        // starts running. Establish the premise of this test before the
        // planner sees the request: start() queries tokens on this thread,
        // then the planner queries tokens on its own thread before planning.
        // A sleep between start and running cannot enforce this ordering.
        struct RunningSource {
            inner: Box<dyn RowSource>,
            caller: std::thread::ThreadId,
            gate: std::sync::Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        }
        impl RowSource for RunningSource {
            fn tokens(&self) -> usize {
                if std::thread::current().id() != self.caller {
                    if let Some(gate) = self.gate.lock().unwrap().take() {
                        gate.recv_timeout(std::time::Duration::from_secs(30))
                            .expect("test did not mark the request running");
                    }
                }
                self.inner.tokens()
            }
            fn rows(&mut self, tokens: std::ops::Range<usize>) -> Result<Vec<Vec<u64>>> {
                self.inner.rows(tokens)
            }
        }
        let (running, gate) = std::sync::mpsc::channel();
        let source = RunningSource {
            inner: Box::new(HashedSource { tokens: (0..256).collect(), hash }),
            caller: std::thread::current().id(),
            gate: std::sync::Mutex::new(Some(gate)),
        };
        // Two calls of one unit: tokens 0..128 (running), 128..256 (next).
        let handle = ahead.start(1, 0, Box::new(source),
            UnitPlan { ends: vec![128, 256], depth: 1, calls: vec![0, 1] });
        handle.running();
        running.send(())?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while table.stats().snapshot().lookahead_rows < 512 {
            assert!(std::time::Instant::now() < deadline, "the next call was not read ahead");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        // Look-ahead increments this counter after publication, so observing
        // all 512 rows is sufficient; no post-read sleep is needed.
        assert_eq!(table.stats().snapshot().lookahead_rows, 512, "only the next call's rows");
        let (pins, running) = table.cache().acquire(&(0..512).collect::<Vec<_>>(), RowClass::Decode);
        // (The decode share is small: past it rows come back Uncached; none is Ready or in flight.)
        let cached = running.iter().filter(|l| matches!(l, Lookup::Ready(_) | Lookup::Wait(_))).count();
        assert_eq!(cached, 0, "the running call's rows are not cached");
        drop(pins);
        let (pins, next) = table.cache().acquire(&(512..1024).collect::<Vec<_>>(), RowClass::Decode);
        assert!(next.iter().all(|l| matches!(l, Lookup::Ready(_))));
        drop(pins);
        assert!(handle.last_table_gate().load(std::sync::atomic::Ordering::Acquire) >= 128, "the skipped call's gate is open");
        // Decode rows still land.
        ahead.decode(vec![4000, 4001]);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while table.stats().snapshot().lookahead_rows < 514 {
            assert!(std::time::Instant::now() < deadline, "decode rows did not land");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        Ok(())
    }

    #[test]
    fn look_ahead_fills_a_prompt_and_its_gathers_hit() -> Result<()> {
        let (_file, table) = fixture(4096, 160, [4 * 512, 64])?;
        let ahead = TokenTableLookahead::new("test-ple", Arc::clone(&table))?;
        let tokens: Vec<u32> = (0..256).collect();
        // Four rows a token from a toy hash; the source keeps no history.
        let hash = |t: &[u32], rows: &mut Vec<u64>| -> Result<()> {
            rows.extend(t.iter().flat_map(|&t| (0..4u64).map(move |h| (u64::from(t) * 4 + h) % 4096)));
            Ok(())
        };
        let handle = ahead.start(1, 0, Box::new(HashedSource { tokens: tokens.clone(), hash }),
            UnitPlan::new(vec![128, 256], 1));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while table.stats().snapshot().lookahead_rows < 1024 {
            assert!(std::time::Instant::now() < deadline, "look-ahead did not land");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let before = table.stats().snapshot();
        let ids: Vec<u64> = (0..1024).collect();
        let mut out = vec![0u8; ids.len() * 160];
        table.gather(&ids, &mut out, ReadPriority::Prefill)?;
        let delta = table.stats().snapshot().since(&before);
        assert_eq!((delta.cache_hit_rows, delta.stall_prefill_fallback_rows), (1024, 0));
        assert!(!handle.commit(256));
        // Decode rows land in the decode share.
        ahead.decode(vec![4000, 4001]);
        while table.stats().snapshot().lookahead_rows < 1026 {
            assert!(std::time::Instant::now() < deadline, "decode look-ahead did not land");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        Ok(())
    }

    /// The look-ahead reserves a batch only as it submits its read: rows of a
    /// piece it has not reached yet are free for a demand gather to read itself.
    #[test]
    fn look_ahead_never_reserves_rows_ahead_of_its_reads() -> Result<()> {
        // 160 B rows: one batch is 2048 rows; a piece of 384 tokens x 16 rows is 6144.
        let (_file, table) = fixture(1 << 16, 160, [1 << 16, 1024])?;
        let ahead = TokenTableLookahead::new("test-ple", Arc::clone(&table))?;
        let hash = |t: &[u32], rows: &mut Vec<u64>| -> Result<()> {
            rows.extend(t.iter().flat_map(|&t| (0..16u64).map(move |h| u64::from(t) * 16 + h)));
            Ok(())
        };
        let tokens: Vec<u32> = (0..384).collect();
        let _handle = ahead.start(1, 0, Box::new(HashedSource { tokens, hash }), UnitPlan::new(vec![384], 1));
        // Whatever the planner has done so far, at most one batch per in-flight read is Filling.
        for _ in 0..50 {
            let rows: Vec<u64> = (0..384 * 16).collect();
            let (pins, lookups) = table.cache().acquire(&rows, RowClass::Decode);
            let waiting = lookups.iter().filter(|l| matches!(l, Lookup::Wait(_))).count();
            assert!(waiting <= 3 * 2048, "{waiting} rows reserved but not being read");
            drop(pins);
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        Ok(())
    }

    /// Prefill gathers from a staged token table (STAGE_DIR: every 2-D tensor of
    /// STAGE_ROW_BYTES-byte rows in its safetensors files, in file and tensor
    /// order), STAGE_ROWS_PER_TOKEN rows a token (PLE 16 x 160 B, strided Engram
    /// 24 x 264 B). One prompt of BENCH_TOKENS (default 8192) random tokens in
    /// units of 2752, 3 deep, BENCH_COMPUTE_MS (default 30) between units.
    /// BENCH_ARM `direct` reads each unit's rows at gather time (the dev path);
    /// `cached` adds the row cache and look-ahead from the prompt's start, its
    /// profile from LOOKAHEAD_BENCH_INFLIGHT / LOOKAHEAD_BENCH_PIECE. BENCH_DROP
    /// runs first (a true drop, e.g. `nest drop-caches`). Prints wall, gather time,
    /// device reads, mean service per read and reads in flight.
    #[test]
    #[ignore = "CPU/IO microbench on staged tables, run in release"]
    fn staged_table_gather_microbench() -> Result<()> {
        let Some(dir) = std::env::var_os("STAGE_DIR") else { return Ok(()) };
        let env = |name: &str, default: usize| std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default);
        let (row_bytes, per_token) = (env("STAGE_ROW_BYTES", 160), env("STAGE_ROWS_PER_TOKEN", 16));
        let mut files: Vec<_> = std::fs::read_dir(&dir)?.filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors")).collect();
        files.sort();
        let mut parts = Vec::new();
        for file in &files {
            let mut tensors = crate::read_safetensors_metadata(file)?;
            tensors.retain(|t| t.shape.len() == 2 && t.byte_length == (t.shape[0] * row_bytes) as u64);
            tensors.sort_by_key(|t| t.byte_offset);
            parts.extend(tensors.iter().map(|t| super::super::TablePart { path: file.clone(), offset: t.byte_offset, rows: t.shape[0] as u64 }));
        }
        anyhow::ensure!(!parts.is_empty(), "no {row_bytes}-byte-row tensors under {dir:?}");
        let (unit, depth) = (2752usize, 3usize);
        let tokens = env("BENCH_TOKENS", 8192);
        let compute = std::time::Duration::from_millis(env("BENCH_COMPUTE_MS", 30) as u64);
        let arm = std::env::var("BENCH_ARM").unwrap_or_else(|_| "cached".into());
        // SAFETY: the staged files are sealed and immutable for the bench's lifetime.
        let table = unsafe { MappedTable::open(&parts, RowFormat { dtype: cuteafd_core::DType::U8, width: row_bytes, row_bytes })? };
        table.prepare_reads();
        let table = TokenTable::new(table, TokenTable::shares(unit, depth, 64, per_token), per_token)?;
        let rows = table.table().rows();
        let mut seed = env("BENCH_SEED", 0x9E37_79B9) as u64;
        let ids: Vec<u64> = (0..tokens * per_token).map(|_| { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed % rows }).collect();
        let ends: Vec<usize> = (1..=tokens.div_ceil(unit)).map(|u| (u * unit).min(tokens)).collect();
        if let Ok(command) = std::env::var("BENCH_DROP") {
            let status = std::process::Command::new("sh").arg("-c").arg(&command).status()?;
            anyhow::ensure!(status.success(), "drop command failed: {command}");
        }
        let ahead = TokenTableLookahead::new("bench-table", Arc::clone(&table))?;
        let before = table.stats().snapshot();
        let started = std::time::Instant::now();
        let handle = (arm == "cached").then(|| {
            let (rows, mut next) = (ids.clone(), 0usize);
            let hash = move |t: &[u32], out: &mut Vec<u64>| -> Result<()> {
                out.extend_from_slice(&rows[next * per_token..(next + t.len()) * per_token]);
                next += t.len();
                Ok(())
            };
            ahead.start(0, 0, Box::new(HashedSource { tokens: vec![0; tokens], hash }),
                UnitPlan::new(ends.iter().map(|&e| e as u64).collect(), depth))
        });
        let (mut gather, mut at) = (0f64, 0);
        let mut out = vec![0u8; unit * per_token * row_bytes];
        for &end in &ends {
            let unit_ids = &ids[at * per_token..end * per_token];
            let bytes = &mut out[..unit_ids.len() * row_bytes];
            let t = std::time::Instant::now();
            if arm == "cached" { table.gather(unit_ids, bytes, ReadPriority::Prefill)?; }
            else { table.table().gather_into_priority(unit_ids, bytes, ReadPriority::PrefillFirst)?; }
            gather += t.elapsed().as_secs_f64() * 1e3;
            if let Some(handle) = &handle { handle.commit(end as u64); }
            std::thread::sleep(compute);
            at = end;
        }
        let wall = started.elapsed().as_secs_f64();
        drop(handle);
        let d = table.stats().snapshot().since(&before);
        println!("RESULT dir={} arm={arm} tokens={tokens} inflight={} piece={} wall_ms={:.0} gather_ms={:.0} device_reads={} \
            service_ms_per_read={:.2} reads_in_flight={:.1} hits={} fallback={} pending={} lookahead={}",
            std::path::Path::new(&dir).file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned()),
            std::env::var("LOOKAHEAD_BENCH_INFLIGHT").unwrap_or_else(|_| "3".into()),
            std::env::var("LOOKAHEAD_BENCH_PIECE").unwrap_or_else(|_| "auto".into()),
            wall * 1e3, gather, d.page_misses, d.miss_ns as f64 / 1e6 / d.page_misses.max(1) as f64,
            d.miss_ns as f64 / 1e9 / wall, d.cache_hit_rows, d.stall_prefill_fallback_rows, d.stall_prefill_pending_rows,
            d.lookahead_rows);
        Ok(())
    }

    struct MockThpSystem;
    impl cuteafd_ffi::thp_arena::ThpSystem for MockThpSystem {
        fn base_page_size(&self) -> std::result::Result<usize, cuteafd_ffi::thp_arena::ThpArenaError> {
            Ok(4096)
        }
        fn read_thp_enabled(&self) -> std::result::Result<String, cuteafd_ffi::thp_arena::ThpArenaError> {
            Ok("always [madvise] never\n".into())
        }
        fn read_hpage_pmd_size(&self) -> std::result::Result<u64, cuteafd_ffi::thp_arena::ThpArenaError> {
            Ok(cuteafd_core::remote_arena::REMOTE_ARENA_THP_BYTES as u64)
        }
        fn read_meminfo(&self) -> std::result::Result<String, cuteafd_ffi::thp_arena::ThpArenaError> {
            Ok("MemTotal: 196608000 kB\nMemFree: 100000000 kB\nMemAvailable: 120000000 kB\nInactive(file): 30000000 kB\nCommitLimit: 200000000 kB\nCommitted_AS: 1000000 kB\n".into())
        }
        fn read_zoneinfo(&self) -> std::result::Result<String, cuteafd_ffi::thp_arena::ThpArenaError> {
            Ok("Node 0, zone Normal\n  pages free 10000\n        low 100\n        high 200\n".into())
        }
        fn read_overcommit_memory(&self) -> std::result::Result<i32, cuteafd_ffi::thp_arena::ThpArenaError> {
            Ok(0)
        }
        fn memlock_limit_bytes(&self) -> std::result::Result<Option<u64>, cuteafd_ffi::thp_arena::ThpArenaError> {
            Ok(None)
        }
        fn read_self_smaps(&self) -> std::result::Result<String, cuteafd_ffi::thp_arena::ThpArenaError> {
            Ok(String::new())
        }
        fn read_self_smaps_for(
            &self,
            start: usize,
            bytes: usize,
        ) -> std::result::Result<String, cuteafd_ffi::thp_arena::ThpArenaError> {
            let kib = bytes / 1024;
            Ok(format!(
                "{start:x}-{:x} rw-p 00000000 00:00 0\nSize: {kib} kB\nKernelPageSize: 4 kB\nMMUPageSize: 4 kB\nRss: {kib} kB\nAnonHugePages: {kib} kB\nVmFlags: rd wr mr mw me ac hg\n",
                start + bytes
            ))
        }
        unsafe fn collapse_huge_pages(
            &self,
            _: *mut std::ffi::c_void,
            _: usize,
        ) -> std::result::Result<(), cuteafd_ffi::thp_arena::ThpArenaError> {
            Ok(())
        }
    }

    fn fixture_thp(
        rows: u64,
        width: usize,
        shares: [usize; 2],
        tag: cuteafd_ffi::memory_ledger::Tag,
    ) -> Result<(tempfile::NamedTempFile, Arc<TokenTable>)> {
        let file = tempfile::NamedTempFile::new()?;
        file.as_file().set_len(rows * width as u64)?;
        for row in 0..rows {
            file.as_file()
                .write_all_at(&vec![(row % 251) as u8; width], row * width as u64)?;
        }
        // SAFETY: the fixture file outlives the mapping.
        let table = unsafe {
            MappedTable::single(
                file.path(),
                0,
                rows,
                RowFormat { dtype: cuteafd_core::DType::U8, width, row_bytes: width },
            )?
        };
        Ok((file, TokenTable::new_with_thp_system(table, shares, 4, tag, &MockThpSystem)?))
    }

    #[derive(Clone, Copy)]
    enum MockSparkMode {
        /// Land exact bytes `(row % 251) ^ xor_mask` directly into RowCache + scratch.
        Healthy { xor_mask: u8 },
        /// Fail at `start_read` submit time.
        FailOnSubmit,
        /// Write partial corrupt sentinel `0xDE` into cached DMA slot(s), hold DmaHold until
        /// `fail_and_drain`, and fail mid-burst in `finish()` / `poll()` with `#408`.
        FailMidBurst408,
    }

    struct MockSparkReader {
        cache: Arc<RowCache>,
        width: usize,
        scratch_bytes: usize,
        mode: std::sync::Mutex<MockSparkMode>,
        active: std::sync::atomic::AtomicBool,
        starts: std::sync::atomic::AtomicUsize,
        drains: std::sync::atomic::AtomicUsize,
        /// Holds pending DmaHolds until `fail_and_drain` proves DMA quiescence.
        inflight_holds: std::sync::Mutex<Vec<super::super::row_cache::DmaHold>>,
    }

    impl MockSparkReader {
        fn new(cache: Arc<RowCache>, width: usize, scratch_bytes: usize, mode: MockSparkMode) -> Arc<Self> {
            Arc::new(Self {
                cache,
                width,
                scratch_bytes,
                mode: std::sync::Mutex::new(mode),
                active: std::sync::atomic::AtomicBool::new(true),
                starts: std::sync::atomic::AtomicUsize::new(0),
                drains: std::sync::atomic::AtomicUsize::new(0),
                inflight_holds: std::sync::Mutex::new(Vec::new()),
            })
        }
    }

    struct MockSparkRead {
        cache: Arc<RowCache>,
        width: usize,
        cached_rows: Vec<u64>,
        cached_slots: Vec<u32>,
        hold: Option<super::super::row_cache::DmaHold>,
        uncached_bytes: Vec<u8>,
        mode: MockSparkMode,
        done: bool,
    }

    impl MockSparkRead {
        fn land_healthy(&mut self, xor_mask: u8) {
            if self.done {
                return;
            }
            for (&row, &slot) in self.cached_rows.iter().zip(&self.cached_slots) {
                let offset = self.cache.slot_offset(slot);
                let byte = ((row % 251) as u8) ^ xor_mask;
                // SAFETY: slot is reserved and protected by `self.hold` (DmaHold).
                unsafe {
                    std::ptr::write_bytes(self.cache.backing_ptr().add(offset), byte, self.width);
                }
            }
            // Release DmaHold once DMA completes (before returning Ready).
            self.hold = None;
            self.done = true;
        }
    }

    impl SparkTableRead for MockSparkRead {
        fn poll(&mut self) -> Result<bool> {
            match self.mode {
                MockSparkMode::Healthy { xor_mask } => {
                    self.land_healthy(xor_mask);
                    Ok(true)
                }
                MockSparkMode::FailMidBurst408 => {
                    anyhow::bail!("#408 Spark rank died mid-burst during RDMA READ")
                }
                MockSparkMode::FailOnSubmit => unreachable!(),
            }
        }
        fn finish(&mut self) -> Result<()> {
            let _ = self.poll()?;
            Ok(())
        }
        fn uncached_row(&self, uncached_idx: usize) -> &[u8] {
            &self.uncached_bytes[uncached_idx * self.width..(uncached_idx + 1) * self.width]
        }
    }

    impl SparkTableReader for MockSparkReader {
        fn start_read(
            &self,
            cached_rows: &[u64],
            cached_slots: &[u32],
            hold: Option<super::super::row_cache::DmaHold>,
            uncached_rows: &[u64],
            _priority: ReadPriority,
        ) -> Result<Box<dyn SparkTableRead>> {
            self.starts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mode = *self.mode.lock().unwrap();
            match mode {
                MockSparkMode::FailOnSubmit => {
                    if let Some(h) = hold {
                        self.inflight_holds.lock().unwrap().push(h);
                    }
                    anyhow::bail!("Spark QP unavailable at submit")
                }
                MockSparkMode::FailMidBurst408 => {
                    // Simulate a partial corrupt DMA landing into the first cached slot while
                    // keeping DmaHold active until `fail_and_drain` quiesces the QP.
                    if let Some(&slot) = cached_slots.first() {
                        let offset = self.cache.slot_offset(slot);
                        // SAFETY: slot is reserved and protected by `hold` (DmaHold).
                        unsafe {
                            std::ptr::write_bytes(self.cache.backing_ptr().add(offset), 0xDE, self.width);
                        }
                    }
                    if let Some(h) = hold {
                        self.inflight_holds.lock().unwrap().push(h);
                    }
                    Ok(Box::new(MockSparkRead {
                        cache: Arc::clone(&self.cache),
                        width: self.width,
                        cached_rows: cached_rows.to_vec(),
                        cached_slots: cached_slots.to_vec(),
                        hold: None,
                        uncached_bytes: Vec::new(),
                        mode,
                        done: false,
                    }))
                }
                MockSparkMode::Healthy { xor_mask } => {
                    let mut uncached_bytes = Vec::with_capacity(uncached_rows.len() * self.width);
                    for &row in uncached_rows {
                        let byte = ((row % 251) as u8) ^ xor_mask;
                        uncached_bytes.extend(std::iter::repeat_n(byte, self.width));
                    }
                    Ok(Box::new(MockSparkRead {
                        cache: Arc::clone(&self.cache),
                        width: self.width,
                        cached_rows: cached_rows.to_vec(),
                        cached_slots: cached_slots.to_vec(),
                        hold,
                        uncached_bytes,
                        mode,
                        done: false,
                    }))
                }
            }
        }
        fn is_active(&self) -> bool {
            self.active.load(std::sync::atomic::Ordering::Acquire)
        }
        fn scratch_bytes_per_lane(&self) -> usize {
            self.scratch_bytes
        }
        fn cache(&self) -> &Arc<RowCache> {
            &self.cache
        }
        fn fail_and_drain(&self, _reason: &str) {
            self.drains.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.active.store(false, std::sync::atomic::Ordering::Release);
            // Quiescing DMA releases all held DmaHolds before returning.
            self.inflight_holds.lock().unwrap().clear();
        }
    }

    #[test]
    fn spark_reader_attach_enforces_cache_identity_single_attach_and_spot_check_table() -> Result<()> {
        let tag = cuteafd_ffi::memory_ledger::Tag::new(
            cuteafd_ffi::memory_ledger::MemoryKind::Workspace,
            "test/token-table-thp-identity",
        );
        let (_file, table) = fixture_thp(64, 128, [16, 8], tag)?;
        assert!(table.cache().is_thp());
        assert!(table.cache().is_rdma_arena_backed());

        // SpotCheckTable contract packs exact rows and releases page cache cleanly.
        let spot: &dyn SpotCheckTable = table.as_ref();
        assert_eq!(spot.row_width(), 128);
        assert!(Arc::ptr_eq(spot.cache(), table.cache()));
        let mut packed = vec![0u8; 3 * 128];
        spot.pack_rows(&[0, 17, 63], &mut packed)?;
        assert!(packed[0..128].iter().all(|&b| b == 0));
        assert!(packed[128..256].iter().all(|&b| b == 17));
        assert!(packed[256..384].iter().all(|&b| b == 63));
        spot.drop_cached();

        // Foreign RowCache fails closed without marking the table Spark-backed.
        let foreign_cache = RowCache::new(128, [8, 4], Arc::new(TableStats::default()))?;
        let foreign_reader = MockSparkReader::new(foreign_cache, 128, 4096, MockSparkMode::Healthy { xor_mask: 0 });
        let err = table
            .attach_spark_reader(foreign_reader)
            .expect_err("foreign RowCache reader must fail closed");
        assert!(err.to_string().contains("RowCache identity mismatch"), "{err:#}");
        assert!(!table.is_spark_backed());

        // Exact matching RowCache attaches cleanly; second attach fails closed and preserves original.
        let matching = MockSparkReader::new(Arc::clone(table.cache()), 128, 4096, MockSparkMode::Healthy { xor_mask: 0 });
        let matching_dyn: Arc<dyn SparkTableReader> = matching;
        table.attach_spark_reader(Arc::clone(&matching_dyn))?;
        assert!(table.is_spark_backed());
        assert!(table.is_spark_active());

        let second = MockSparkReader::new(Arc::clone(table.cache()), 128, 4096, MockSparkMode::Healthy { xor_mask: 0 });
        let dup_err = table
            .attach_spark_reader(second)
            .expect_err("double SparkTableReader attachment must fail closed");
        assert!(
            dup_err.to_string().contains("already has a SparkTableReader attached"),
            "{dup_err:#}"
        );
        assert!(Arc::ptr_eq(table.spark_reader().unwrap(), &matching_dyn));
        Ok(())
    }

    #[test]
    fn spark_reader_normal_gather_and_lookahead_preserve_placement_spark() -> Result<()> {
        let tag = cuteafd_ffi::memory_ledger::Tag::new(
            cuteafd_ffi::memory_ledger::MemoryKind::Workspace,
            "test/token-table-thp-spark",
        );
        let (_file, table) = fixture_thp(4096, 160, [4 * 512, 64], tag)?;
        // Simulate a FUSE-remote file underneath; attaching Spark must promote Placement::Spark
        // so look-ahead is NOT bypassed by the FUSE remote guard.
        let mut owned = Arc::try_unwrap(table).ok().expect("sole owner");
        owned.placement = Some(super::super::placement::Placement::Remote);
        let table = Arc::new(owned);
        assert_eq!(LookaheadTable::placement(&*table), super::super::placement::Placement::Remote);

        // Distinguish Spark bytes from local MappedTable bytes via xor_mask = 0x5A so we prove
        // reads truly came from Spark RDMA (both look-ahead direct-into-RowCache and demand uncached).
        let reader = MockSparkReader::new(
            Arc::clone(table.cache()),
            160,
            1024 * 160,
            MockSparkMode::Healthy { xor_mask: 0x5A },
        );
        table.attach_spark_reader(Arc::clone(&reader) as Arc<dyn SparkTableReader>)?;
        assert_eq!(LookaheadTable::placement(&*table), super::super::placement::Placement::Spark);

        let ahead = TokenTableLookahead::new("test-spark-ple", Arc::clone(&table))?;
        assert!(!ahead.planner.remote(), "Placement::Spark must preserve full look-ahead");

        let hash = |t: &[u32], rows: &mut Vec<u64>| -> Result<()> {
            rows.extend(t.iter().flat_map(|&t| (0..4u64).map(move |h| u64::from(t) * 4 + h)));
            Ok(())
        };
        let handle = ahead.start(
            1,
            0,
            Box::new(HashedSource { tokens: (0..128).collect(), hash }),
            UnitPlan::new(vec![128], 1),
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while table.stats().snapshot().lookahead_rows < 512 {
            assert!(std::time::Instant::now() < deadline, "Spark look-ahead did not land");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(reader.starts.load(std::sync::atomic::Ordering::SeqCst) > 0);
        assert_eq!(table.cache().dma_held_slots(), 0);

        // Demand gather over look-ahead rows hits RowCache with zero extra Spark reads.
        let starts_before = reader.starts.load(std::sync::atomic::Ordering::SeqCst);
        let ids: Vec<u64> = (0..512).collect();
        let mut out = vec![0u8; ids.len() * 160];
        table.gather(&ids, &mut out, ReadPriority::Prefill)?;
        assert_eq!(reader.starts.load(std::sync::atomic::Ordering::SeqCst), starts_before);
        for (i, &id) in ids.iter().enumerate() {
            let expected = ((id % 251) as u8) ^ 0x5A;
            assert!(out[i * 160..(i + 1) * 160].iter().all(|&b| b == expected));
        }
        drop(handle);
        drop(ahead);

        // Demand gather with cache misses, duplicates, and uncached overflow (> decode share of 64).
        let miss_ids: Vec<u64> = (1000..1080).chain([1005, 1079]).collect();
        let mut miss_out = vec![0u8; miss_ids.len() * 160];
        table.gather_at_priority(&miss_ids, &mut miss_out, ReadPriority::Decode)?;
        assert!(reader.starts.load(std::sync::atomic::Ordering::SeqCst) > starts_before);
        for (i, &id) in miss_ids.iter().enumerate() {
            let expected = ((id % 251) as u8) ^ 0x5A;
            assert!(miss_out[i * 160..(i + 1) * 160].iter().all(|&b| b == expected));
        }
        assert_eq!(table.cache().dma_held_slots(), 0);
        Ok(())
    }

    #[test]
    fn pre_commit_refusal_keeps_non_thp_cache_and_zero_scratch_charges() -> Result<()> {
        // Pre-commit Spark refusal leaves TokenTable on plain non-THP RowCache with no Spark
        // reader, 0 scratch pool bytes, and 0 THP ledger charges.
        let (_file, table) = fixture(512, 100, [64, 16])?;
        assert!(!table.cache().is_thp());
        assert!(!table.cache().is_rdma_arena_backed());
        assert!(!table.is_spark_backed());
        assert!(table.spark_reader().is_none());
        assert_eq!(
            cuteafd_ffi::memory_ledger::tag_of(table.cache().backing_ptr() as usize),
            None
        );

        let ids = [1u64, 42, 511, 42];
        let mut out = vec![0u8; ids.len() * 100];
        table.gather(&ids, &mut out, ReadPriority::Prefill)?;
        for (i, &id) in ids.iter().enumerate() {
            assert!(out[i * 100..(i + 1) * 100].iter().all(|&b| b == (id % 251) as u8));
        }
        Ok(())
    }

    #[test]
    fn mid_read_408_failover_drains_dma_avoids_partial_publish_and_retains_host_charges() -> Result<()> {
        use cuteafd_ffi::memory_ledger::{self, MemoryKind, Tag};

        let tag = Tag::new(MemoryKind::Workspace, "test/token-table-408-failover");
        let (_file, table) = fixture_thp(512, 100, [64, 16], tag)?;
        let cache_ptr = table.cache().backing_ptr() as usize;
        assert_eq!(memory_ledger::tag_of(cache_ptr), Some(tag));

        let reader = MockSparkReader::new(
            Arc::clone(table.cache()),
            100,
            64 * 100,
            MockSparkMode::FailMidBurst408,
        );
        table.attach_spark_reader(Arc::clone(&reader) as Arc<dyn SparkTableReader>)?;

        // Gather triggers mid-burst `#408` error AFTER the mock wrote sentinel 0xDE into slot 0
        // and while holding DmaHold. TokenTable must drain DMA, fall back to local MappedTable,
        // return exact local bytes (no 0xDE!), and NEVER publish the partial DMA slots.
        let ids = [3u64, 7, 19, 7, 500];
        let mut out = vec![0u8; ids.len() * 100];
        table.gather(&ids, &mut out, ReadPriority::Prefill)?;

        for (i, &id) in ids.iter().enumerate() {
            let expected = (id % 251) as u8;
            assert!(
                out[i * 100..(i + 1) * 100].iter().all(|&b| b == expected),
                "row {id} must match exact local MappedTable byte {expected:#x}, not partial DMA"
            );
        }
        assert_eq!(reader.drains.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert!(!table.is_spark_active());
        assert_eq!(table.cache().dma_held_slots(), 0, "fail_and_drain must release all DmaHolds");
        assert_eq!(table.cache().dma_quarantined_slots(), 0);

        // Partial DMA slots must NOT have been published into RowCache as Ready.
        let (pins, lookups) = table.cache().acquire(&[3, 7, 19, 500], RowClass::Decode);
        assert!(
            lookups.iter().all(|l| !matches!(l, Lookup::Ready(_))),
            "partial DMA slots must never be published on #408 failover: {lookups:?}"
        );
        drop(pins);

        // Host memory charges MUST remain retained while the THP backing / reader registration lives.
        assert!(table.is_spark_backed());
        assert!(table.cache().is_rdma_arena_backed());
        assert_eq!(
            memory_ledger::tag_of(cache_ptr),
            Some(tag),
            "THP host charge must remain retained across mid-read failover until teardown"
        );

        // Subsequent gather goes straight to local MappedTable (0 further Spark calls) and caches cleanly.
        let starts_after_failover = reader.starts.load(std::sync::atomic::Ordering::SeqCst);
        let mut out2 = vec![0u8; ids.len() * 100];
        table.gather(&ids, &mut out2, ReadPriority::Prefill)?;
        assert_eq!(reader.starts.load(std::sync::atomic::Ordering::SeqCst), starts_after_failover);
        assert_eq!(out2, out);
        let (pins, lookups) = table.cache().acquire(&[3, 7, 19, 500], RowClass::Decode);
        assert!(lookups.iter().all(|l| matches!(l, Lookup::Ready(_))));
        drop(pins);

        // Also cover submit-time failure path on a second table.
        let tag_submit = Tag::new(MemoryKind::Workspace, "test/token-table-submit-failover");
        let (_file2, table2) = fixture_thp(128, 128, [32, 16], tag_submit)?;
        let submit_reader = MockSparkReader::new(
            Arc::clone(table2.cache()),
            128,
            32 * 128,
            MockSparkMode::FailOnSubmit,
        );
        table2.attach_spark_reader(Arc::clone(&submit_reader) as Arc<dyn SparkTableReader>)?;
        let mut out_submit = vec![0u8; 2 * 128];
        table2.gather(&[5, 9], &mut out_submit, ReadPriority::Decode)?;
        assert!(out_submit[..128].iter().all(|&b| b == 5));
        assert!(out_submit[128..256].iter().all(|&b| b == 9));
        assert_eq!(submit_reader.drains.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert!(!table2.is_spark_active());
        assert_eq!(table2.cache().dma_held_slots(), 0);
        drop(table2);
        drop(submit_reader);

        // Dropping table + reader releases the THP backing and its ledger charge.
        drop(table);
        drop(reader);
        assert_eq!(
            memory_ledger::tag_of(cache_ptr),
            None,
            "THP host charge must release once table and reader drop"
        );
        Ok(())
    }

    #[test]
    fn fuse_token_table_failover_switches_placement_and_lookahead_to_remote_policy() -> Result<()> {
        use super::super::placement::Placement;

        let tag = cuteafd_ffi::memory_ledger::Tag::new(
            cuteafd_ffi::memory_ledger::MemoryKind::Workspace,
            "test/token-table-failover-remote-policy",
        );
        let (_file, table) = fixture_thp(4096, 160, [4 * 512, 64], tag)?;
        // Underlying checkpoint is FUSE-remote.
        let mut owned = Arc::try_unwrap(table).ok().expect("sole owner");
        owned.placement = Some(Placement::Remote);
        let table = Arc::new(owned);
        assert_eq!(LookaheadTable::placement(&*table), Placement::Remote);

        // Attach active Spark reader (xor_mask 0x5A distinguishes Spark bytes from local file bytes).
        let reader = MockSparkReader::new(
            Arc::clone(table.cache()),
            160,
            1024 * 160,
            MockSparkMode::Healthy { xor_mask: 0x5A },
        );
        table.attach_spark_reader(Arc::clone(&reader) as Arc<dyn SparkTableReader>)?;
        assert_eq!(LookaheadTable::placement(&*table), Placement::Spark);

        // Construct ONE live Lookahead planner while Spark is active.
        let ahead = TokenTableLookahead::new("test-spark-failover-remote", Arc::clone(&table))?;
        assert!(!ahead.planner.remote(), "active Spark reader must preserve full look-ahead");

        struct RunningSource {
            inner: Box<dyn RowSource>,
            caller: std::thread::ThreadId,
            gate: std::sync::Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        }
        impl RowSource for RunningSource {
            fn tokens(&self) -> usize {
                if std::thread::current().id() != self.caller {
                    if let Some(gate) = self.gate.lock().unwrap().take() {
                        gate.recv_timeout(std::time::Duration::from_secs(30))
                            .expect("test did not mark the request running");
                    }
                }
                self.inner.tokens()
            }
            fn rows(&mut self, tokens: std::ops::Range<usize>) -> Result<Vec<Vec<u64>>> {
                self.inner.rows(tokens)
            }
        }
        let make_hash = |base_row: u64| {
            move |t: &[u32], rows: &mut Vec<u64>| -> Result<()> {
                rows.extend(t.iter().flat_map(|&tok| (0..4u64).map(move |h| base_row + u64::from(tok) * 4 + h)));
                Ok(())
            }
        };

        // Phase 1 (Spark active): running call 0 (0..128) AND next call 1 (128..256) BOTH land via Spark.
        let (tx1, rx1) = std::sync::mpsc::channel();
        let source1 = RunningSource {
            inner: Box::new(HashedSource { tokens: (0..256).collect(), hash: make_hash(0) }),
            caller: std::thread::current().id(),
            gate: std::sync::Mutex::new(Some(rx1)),
        };
        let handle1 = ahead.start(
            1,
            0,
            Box::new(source1),
            UnitPlan { ends: vec![128, 256], depth: 1, calls: vec![0, 1] },
        );
        handle1.running();
        tx1.send(())?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while table.stats().snapshot().lookahead_rows < 1024 {
            assert!(std::time::Instant::now() < deadline, "active Spark look-ahead did not land both calls");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(table.stats().snapshot().lookahead_rows, 1024);
        let (pins, call0) = table.cache().acquire(&(0..512).collect::<Vec<_>>(), RowClass::Decode);
        assert!(call0.iter().all(|l| matches!(l, Lookup::Ready(_))), "running call must be read ahead while Spark is active");
        drop(pins);
        drop(handle1);

        // Phase 2 (Terminal Spark drain/failover on the SAME live table & planner):
        // placement() and Lookahead::remote() must flip immediately to Placement::Remote!
        let spark_starts_before_drain = reader.starts.load(std::sync::atomic::Ordering::SeqCst);
        table.fail_and_drain_spark_reader("test terminal Spark failover on FUSE checkpoint");
        assert!(table.is_spark_backed(), "reader registration/THP stays retained until drop");
        assert!(!table.is_spark_active());
        assert_eq!(
            LookaheadTable::placement(&*table),
            Placement::Remote,
            "drained Spark reader must fall back to underlying FUSE Placement::Remote"
        );
        assert!(
            ahead.planner.remote(),
            "existing Lookahead planner must dynamically switch to remote policy after failover"
        );

        // Phase 3: a new running prompt on the SAME live Lookahead planner skips its running call
        // (rows 2048..2560) and speculatively reads ONLY call 1 (rows 2560..3072) from local MappedTable.
        let before = table.stats().snapshot().lookahead_rows;
        let (tx2, rx2) = std::sync::mpsc::channel();
        let source2 = RunningSource {
            inner: Box::new(HashedSource { tokens: (0..256).collect(), hash: make_hash(2048) }),
            caller: std::thread::current().id(),
            gate: std::sync::Mutex::new(Some(rx2)),
        };
        let handle2 = ahead.start(
            2,
            0,
            Box::new(source2),
            UnitPlan { ends: vec![128, 256], depth: 1, calls: vec![0, 1] },
        );
        handle2.running();
        tx2.send(())?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while table.stats().snapshot().lookahead_rows < before + 512 {
            assert!(std::time::Instant::now() < deadline, "post-failover next call was not read ahead");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(
            table.stats().snapshot().lookahead_rows - before,
            512,
            "post-failover FUSE look-ahead must read only the next call, not the running call"
        );
        assert_eq!(
            reader.starts.load(std::sync::atomic::Ordering::SeqCst),
            spark_starts_before_drain,
            "drained Spark reader must receive zero further reads"
        );
        let (pins, running_rows) = table.cache().acquire(&(2048..2560).collect::<Vec<_>>(), RowClass::Decode);
        let cached_running = running_rows
            .iter()
            .filter(|l| matches!(l, Lookup::Ready(_) | Lookup::Wait(_)))
            .count();
        assert_eq!(cached_running, 0, "post-failover running call rows must not be speculatively read");
        drop(pins);
        let (pins, next_rows) = table.cache().acquire(&(2560..3072).collect::<Vec<_>>(), RowClass::Decode);
        for (idx, lookup) in next_rows.iter().enumerate() {
            let Lookup::Ready(slot) = *lookup else {
                panic!("post-failover next-call row {} missing: {lookup:?}", 2560 + idx);
            };
            let expected = ((2560 + idx) % 251) as u8;
            assert!(
                pins.row(slot).iter().all(|&b| b == expected),
                "post-failover next-call row must carry local MappedTable bytes, not Spark xor bytes"
            );
        }
        drop(pins);
        assert!(
            handle2.last_table_gate().load(std::sync::atomic::Ordering::Acquire) >= 128,
            "the skipped running call's gate must open immediately"
        );
        drop(handle2);
        drop(ahead);
        Ok(())
    }

    #[test]
    fn live_running_request_skips_unsubmitted_piece_rows_and_opens_gate_on_spark_failover() -> Result<()> {
        use super::super::placement::Placement;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        // width=8192 => batch_rows = 1 MiB / 8192 = 128, while MIN_PIECE_TOKENS=64 * 4 = 256 rows/piece.
        // Piece 0 therefore submits 128 rows in batch 1 and leaves 128 unsubmitted rows in step.queue.
        let width = 8192usize;
        let tag = cuteafd_ffi::memory_ledger::Tag::new(
            cuteafd_ffi::memory_ledger::MemoryKind::Workspace,
            "test/token-table-live-piece-failover",
        );
        let (_file, table) = fixture_thp(1024, width, [1024, 64], tag)?;
        let mut owned = Arc::try_unwrap(table).ok().expect("sole owner");
        owned.placement = Some(Placement::Remote);
        let table = Arc::new(owned);

        struct GatedSparkRead {
            cache: Arc<RowCache>,
            width: usize,
            rows: Vec<u64>,
            slots: Vec<u32>,
            hold: Option<super::super::row_cache::DmaHold>,
            release: Arc<AtomicBool>,
            done: bool,
        }
        impl SparkTableRead for GatedSparkRead {
            fn poll(&mut self) -> Result<bool> {
                if self.done {
                    return Ok(true);
                }
                if !self.release.load(Ordering::Acquire) {
                    return Ok(false);
                }
                for (&row, &slot) in self.rows.iter().zip(&self.slots) {
                    let offset = self.cache.slot_offset(slot);
                    let byte = ((row % 251) as u8) ^ 0x5A;
                    // SAFETY: slot is reserved and protected by `self.hold`.
                    unsafe {
                        std::ptr::write_bytes(self.cache.backing_ptr().add(offset), byte, self.width);
                    }
                }
                self.hold = None;
                self.done = true;
                Ok(true)
            }
            fn finish(&mut self) -> Result<()> {
                while !self.poll()? {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                Ok(())
            }
            fn uncached_row(&self, _idx: usize) -> &[u8] {
                &[]
            }
        }
        struct GatedSparkReader {
            cache: Arc<RowCache>,
            width: usize,
            active: AtomicBool,
            release: Arc<AtomicBool>,
            starts: AtomicUsize,
            drains: AtomicUsize,
        }
        impl SparkTableReader for GatedSparkReader {
            fn is_active(&self) -> bool {
                self.active.load(Ordering::Acquire)
            }
            fn scratch_bytes_per_lane(&self) -> usize {
                128 * self.width
            }
            fn start_read(
                &self,
                cached_rows: &[u64],
                cached_slots: &[u32],
                hold: Option<super::super::row_cache::DmaHold>,
                _uncached_rows: &[u64],
                _priority: ReadPriority,
            ) -> Result<Box<dyn SparkTableRead>> {
                self.starts.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(GatedSparkRead {
                    cache: Arc::clone(&self.cache),
                    width: self.width,
                    rows: cached_rows.to_vec(),
                    slots: cached_slots.to_vec(),
                    hold,
                    release: Arc::clone(&self.release),
                    done: false,
                }))
            }
            fn fail_and_drain(&self, _reason: &str) {
                self.active.store(false, Ordering::Release);
                self.drains.fetch_add(1, Ordering::SeqCst);
            }
            fn cache(&self) -> &Arc<RowCache> {
                &self.cache
            }
        }

        let release = Arc::new(AtomicBool::new(false));
        let reader = Arc::new(GatedSparkReader {
            cache: Arc::clone(table.cache()),
            width,
            active: AtomicBool::new(true),
            release: Arc::clone(&release),
            starts: AtomicUsize::new(0),
            drains: AtomicUsize::new(0),
        });
        table.attach_spark_reader(Arc::clone(&reader) as Arc<dyn SparkTableReader>)?;
        let ahead = TokenTableLookahead::new("test-live-piece-failover", Arc::clone(&table))?;

        let source = HashedSource {
            tokens: (0..64u32).collect(),
            hash: |t: &[u32], rows: &mut Vec<u64>| -> Result<()> {
                rows.extend(t.iter().flat_map(|&tok| (0..4u64).map(move |h| u64::from(tok) * 4 + h)));
                Ok(())
            },
        };
        let handle = ahead.start(
            1,
            0,
            Box::new(source),
            UnitPlan { ends: vec![64], depth: 1, calls: vec![0] },
        );
        handle.running();

        // Wait until piece 0's first 128-row batch is in flight (leaving 128 unsubmitted rows in step.queue).
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while reader.starts.load(Ordering::SeqCst) == 0 {
            assert!(std::time::Instant::now() < deadline, "batch 1 of piece 0 never started");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(reader.starts.load(Ordering::SeqCst), 1, "only batch 1 of the single 64-token piece can be in flight");
        assert_eq!(
            handle.last_table_gate().load(Ordering::Acquire),
            0,
            "gate must stay closed while piece 0 still has unsubmitted rows in step.queue"
        );

        // Trigger terminal Spark failover WHILE `handle` is still alive and batch 1 is STILL HELD.
        table.fail_and_drain_spark_reader("live mid-piece Spark failover");

        // 1. Gate MUST reopen immediately BEFORE releasing the held Spark batch!
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while handle.last_table_gate().load(Ordering::Acquire) < 64 {
            assert!(
                std::time::Instant::now() < deadline,
                "running-call gate did not reopen immediately while batch 1 was still held (gate={})",
                handle.last_table_gate().load(Ordering::Acquire),
            );
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(
            table.stats().snapshot().lookahead_rows,
            0,
            "gate must open before the held Spark batch completes"
        );

        // 2. Now release the held Spark batch and wait separately for its 128 in-flight rows to land.
        release.store(true, Ordering::Release);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while table.stats().snapshot().lookahead_rows < 128 {
            assert!(
                std::time::Instant::now() < deadline,
                "in-flight Spark batch 1 did not settle after release (rows={})",
                table.stats().snapshot().lookahead_rows,
            );
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        // Give the planner a short quiet tick to confirm zero extra FUSE reads are submitted for the skipped queue.
        std::thread::sleep(std::time::Duration::from_millis(20));

        assert_eq!(reader.starts.load(Ordering::SeqCst), 1, "drained Spark reader must receive zero further reads");
        assert_eq!(
            table.stats().snapshot().lookahead_rows,
            128,
            "the 128 unsubmitted rows of piece 0 (128..256) must NOT be speculatively read from FUSE"
        );
        assert!(
            handle.last_table_gate().load(Ordering::Acquire) >= 64,
            "running-call gate must remain open past call 0 after failover"
        );

        // Verify the 128 in-flight Spark rows landed with Spark bytes while unsubmitted rows 128..256 stayed uncached.
        let (pins, landed) = table.cache().acquire(&(0..128).collect::<Vec<_>>(), RowClass::Decode);
        for (idx, lookup) in landed.iter().enumerate() {
            let Lookup::Ready(slot) = *lookup else {
                panic!("in-flight Spark row {idx} did not land cleanly: {lookup:?}");
            };
            let expected = ((idx % 251) as u8) ^ 0x5A;
            assert!(pins.row(slot).iter().all(|&b| b == expected));
        }
        drop(pins);

        let (pins, unsubmitted) = table.cache().acquire(&(128..256).collect::<Vec<_>>(), RowClass::Decode);
        let leaked = unsubmitted
            .iter()
            .filter(|l| matches!(l, Lookup::Ready(_) | Lookup::Wait(_)))
            .count();
        assert_eq!(leaked, 0, "unsubmitted piece-0 rows must not be read speculatively from FUSE");
        drop(pins);

        // 3. Direct submission-time TOCTOU guard check: after Spark drains on a FUSE table,
        //    running-call submission (`allow_remote_fallback = false`) refuses FUSE fallback
        //    and releases reserved Fill slots cleanly; non-running (`true`) still submits.
        let probe_rows = [500u64, 501, 502, 503];
        let (mut pins, lookups) = table.cache().acquire(&probe_rows, RowClass::Prefill);
        let slots: Vec<u32> = lookups.iter().map(|l| match *l {
            Lookup::Fill(slot) => slot,
            other => panic!("expected Fill for fresh probe row, got {other:?}"),
        }).collect();
        let refused = LookaheadTable::start_read_checked(
            &*table,
            &probe_rows,
            &slots,
            &mut pins,
            ReadPriority::Prefill,
            false,
        )?;
        assert!(refused.is_none(), "running-call submission must never fall back to FUSE after Spark drain");
        drop(pins);
        let (mut pins2, lookups2) = table.cache().acquire(&probe_rows, RowClass::Prefill);
        let slots2: Vec<u32> = lookups2.iter().map(|l| match *l {
            Lookup::Fill(slot) => slot,
            other => panic!("refused submission must cleanly release Fill slots, got {other:?}"),
        }).collect();
        let allowed = LookaheadTable::start_read_checked(
            &*table,
            &probe_rows,
            &slots2,
            &mut pins2,
            ReadPriority::Prefill,
            true,
        )?;
        assert!(allowed.is_some(), "non-running submission must still fall back to MappedTable");
        drop(allowed);
        drop(pins2);

        drop(handle);
        drop(ahead);
        Ok(())
    }
}
