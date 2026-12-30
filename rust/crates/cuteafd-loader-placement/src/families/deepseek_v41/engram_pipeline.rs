//! Request-owned early engram I/O and accepted-prefix history transactions.
use super::Step;
use cuteafd_loader_io::EngramTokenMap;
use crate::{EngramGatherLease, EngramGatherPoll, EngramGatherTicket, EngramGatherer, EngramTable, OfficialV41Catalog};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{EngramBatch, EngramHistory, ENGRAM_LAYERS};
use std::sync::Arc;

pub struct EngramRequestTokens<'a> {
    pub history: &'a EngramHistory,
    pub token_ids: &'a [u32],
    pub image_mask: Option<&'a [bool]>,
    /// The request's look-ahead layer-14 reservation frontier
    /// ([`cuteafd_loader_io::LookaheadHandle::l14_gate`]), when one runs.
    pub l14_gate: Option<Arc<std::sync::atomic::AtomicU64>>,
}
enum LayerIo {
    AwaitingAdmission,
    Queued(EngramGatherTicket),
    Ready(EngramGatherLease),
    Cancelled,
    Consumed,
}
pub struct EngramWave {
    pipeline: Arc<()>,
    gatherer: Arc<EngramGatherer>,
    tables: [Arc<EngramTable>; 2],
    batches: Vec<Arc<EngramBatch>>,
    layers: [LayerIo; 2],
    finished: bool,
    waiting: [Option<std::time::Instant>; 2],
    step: Step,
    /// Per batch with a look-ahead: its frontier and the batch's end position.
    l14_gates: Vec<(Arc<std::sync::atomic::AtomicU64>, u64)>,
}
impl EngramWave {
    pub fn copy_capacity_stalled(&self, layer: usize) -> Result<bool> {
        Ok(matches!(self.layers.get(layer), Some(LayerIo::AwaitingAdmission))
            && self.gatherer.copy_capacity_stalled()?)
    }
    pub fn batches(&self) -> &[Arc<EngramBatch>] {
        &self.batches
    }
    pub fn retain_copy(&self, lease: EngramGatherLease) { self.gatherer.retain_copy(lease); }
    pub fn reclaim_copies(&self) -> Result<()> { self.gatherer.reclaim_copies() }
    /// Await admission and I/O using only wave-owned state. The caller must
    /// revalidate request generations through `EngramPipeline::poll` afterwards.
    pub async fn wait_gather(&mut self, layer: usize) -> Result<()> {
        ensure!(!self.finished, "engram wave is already finished");
        ensure!(layer < self.layers.len(), "invalid engram layer index");
        self.waiting[layer].get_or_insert_with(std::time::Instant::now);
        let result = self.wait_layer(layer).await;
        if result.is_err() { self.cancel(); }
        result
    }
    async fn wait_layer(&mut self, layer: usize) -> Result<()> {
        if matches!(self.layers[layer], LayerIo::AwaitingAdmission) {
            self.gatherer.reclaim_copies()?;
            let ticket = self.gatherer.submit(Arc::clone(&self.tables[layer]),
                &self.batches, layer).await?;
            self.layers[layer] = LayerIo::Queued(ticket);
        }
        let result = match &mut self.layers[layer] {
            LayerIo::Queued(ticket) => ticket.wait().await?,
            LayerIo::Ready(_) | LayerIo::Cancelled => return Ok(()),
            LayerIo::Consumed => anyhow::bail!("engram layer result already consumed"),
            LayerIo::AwaitingAdmission => unreachable!("admission completed above"),
        };
        self.layers[layer] = match result {
            EngramGatherPoll::Ready(lease) => LayerIo::Ready(lease),
            EngramGatherPoll::Cancelled => LayerIo::Cancelled,
            EngramGatherPoll::Pending => anyhow::bail!("engram gather wait resolved before completion"),
        };
        Ok(())
    }
    /// Layer 14 is admitted early only behind the look-ahead's layer-14
    /// reservations (one deadline order for both readers); at the consumer's
    /// wait it is admitted regardless.
    fn l14_due(&self) -> bool {
        self.l14_gates.iter().all(|(gate, end)| gate.load(std::sync::atomic::Ordering::Acquire) >= *end)
    }
    fn admit(&mut self, layer: usize) -> Result<()> {
        if layer == 1 && !self.l14_due() { return Ok(()); }
        if matches!(self.layers[layer], LayerIo::AwaitingAdmission) {
            if let Some(ticket) = self.gatherer.try_submit(Arc::clone(&self.tables[layer]),
                &self.batches, layer)? {
                self.layers[layer] = LayerIo::Queued(ticket);
            }
        }
        Ok(())
    }
    /// Cancel early I/O without committing any token history.
    pub fn cancel(&mut self) {
        self.finished = true;
        self.layers = [LayerIo::Consumed, LayerIo::Consumed];
    }
    /// Preflight history publication before an enclosing device-cache commit.
    pub fn validate_commit(&self, histories: &[&EngramHistory], accepted: &[usize]) -> Result<()> {
        ensure!(!self.finished, "engram wave is already finished");
        ensure!(
            histories.len() == self.batches.len() && accepted.len() == self.batches.len(),
            "engram wave acceptance dimensions differ"
        );
        for ((history, batch), &count) in histories.iter().zip(&self.batches).zip(accepted) {
            history.validate_commit(batch, count)?;
        }
        Ok(())
    }
    /// Commit accepted prefixes only after validating the complete physical wave.
    /// Rejected speculative rows never enter history. Success and failure both
    /// cancel remaining I/O and release ready leases. Use [`Self::validate_commit`]
    /// for a retryable preflight.
    pub fn commit(
        &mut self,
        histories: &mut [&mut EngramHistory],
        accepted: &[usize],
    ) -> Result<()> {
        let result = self.commit_inner(histories, accepted);
        self.cancel();
        result
    }
    fn commit_inner(
        &self,
        histories: &mut [&mut EngramHistory],
        accepted: &[usize],
    ) -> Result<()> {
        self.validate_commit(
            &histories.iter().map(|h| &**h).collect::<Vec<_>>(),
            accepted,
        )?;
        // Exclusive history borrows prevent changes between validation and commit.
        for ((history, batch), &count) in histories.iter_mut().zip(&self.batches).zip(accepted) {
            history.commit(batch, count)?;
        }
        Ok(())
    }
}

pub struct EngramPipeline {
    identity: Arc<()>,
    tables: [Arc<EngramTable>; 2],
    token_map: EngramTokenMap,
    gatherer: Arc<EngramGatherer>,
    decode_gatherer: Arc<EngramGatherer>,
    capacity: usize,
    placement: cuteafd_loader_io::formats::mapped_preload::MappedPlacement,
    engram_placement: cuteafd_core::remote_arena::EngramPlacementDecision,
    shape: crate::EngramStagingShape,
    /// Opt-in background page-cache warm; dropping the pipeline stops it.
    warm: Option<cuteafd_loader_io::formats::mapped_warm::TableWarm>,
    /// Prompt rows read into the row caches ahead of the gathers.
    lookahead: crate::EngramLookahead,
}
fn validate_wave(requests: &[EngramRequestTokens<'_>], capacity: usize) -> Result<()> {
    ensure!(
        !requests.is_empty() && requests.len() <= cuteafd_core::V41_MAX_REQUESTS,
        "engram wave requires 1..={} requests", cuteafd_core::V41_MAX_REQUESTS
    );
    let total = requests.iter().try_fold(0usize, |sum, request| {
        ensure!(
            !request.token_ids.is_empty(),
            "engram request batch is empty"
        );
        sum.checked_add(request.token_ids.len())
            .context("engram wave row overflow")
    })?;
    ensure!(
        total <= capacity,
        "engram wave exceeds pipeline capacity"
    );
    // Reject repeated histories before any work is admitted; one request owns
    // exactly one contiguous batch in a physical wave.
    for (index, request) in requests.iter().enumerate() {
        ensure!(
            !requests[..index]
                .iter()
                .any(|prior| std::ptr::eq(prior.history, request.history)),
            "engram wave repeats a request history"
        );
    }
    Ok(())
}

/// Factory invoked by [`EngramPipeline::new_admitted_with_placement`] AFTER installing each
/// table's strict 2 MiB THP [`RowCache`](cuteafd_loader_io::formats::mapped_table::row_cache::RowCache),
/// so Spark readers register and target `tables[i].cache()` directly (RFC #425 R2 §4c).
pub type SparkEngramReaderFactory<'a> = Box<
    dyn FnOnce(&[EngramTable; 2]) -> Result<[Arc<dyn crate::SparkEngramReader>; 2]> + 'a,
>;

/// Shared table-placement, local preload, RowCache installation (best-effort 2 MiB THP with clean
/// 4 KiB fallback on fragmented coordinator hosts), and Spark reader wiring used by
/// [`EngramPipeline::new_admitted_with_placement`].
///
/// Fails closed if `spark_reader_factory.is_some()` disagrees with
/// `engram_placement.resolved == ResolvedEngramPlacement::Spark`, or if any constructed reader
/// targets a different [`RowCache`](cuteafd_loader_io::formats::mapped_table::row_cache::RowCache) than its
/// table. When `thp_sys` is `None`, uses the production Linux THP system probe.
pub fn configure_engram_tables_with_placement(
    mut tables: [EngramTable; 2],
    shape: crate::EngramStagingShape,
    mut placement: cuteafd_loader_io::formats::mapped_preload::MappedPlacement,
    engram_placement: &cuteafd_core::remote_arena::EngramPlacementDecision,
    spark_reader_factory: Option<SparkEngramReaderFactory<'_>>,
    thp_sys: Option<&dyn cuteafd_ffi::thp_arena::ThpSystem>,
) -> Result<([Arc<EngramTable>; 2], cuteafd_loader_io::formats::mapped_preload::MappedPlacement)> {
    use cuteafd_loader_io::formats::mapped_preload::PRELOAD_READERS;
    use cuteafd_core::remote_arena::ResolvedEngramPlacement;

    let spark_resolved = engram_placement.resolved == ResolvedEngramPlacement::Spark;
    ensure!(
        spark_reader_factory.is_some() == spark_resolved,
        "EngramPipeline Spark reader factory presence ({}) disagrees with resolved ENGRAM_PLACEMENT ({})",
        spark_reader_factory.is_some(),
        engram_placement.resolved
    );
    if spark_resolved {
        // RFC §5: resolved Spark placement suppresses local preload cleanly.
        placement.suppress_preload("suppressed by ENGRAM_PLACEMENT=spark");
    }
    let scale_bytes = placement.scale_bytes;
    let table_bytes = placement.table_bytes;
    let preload_cap = placement.cap_bytes;
    let host_budget = placement.host_budget_bytes;
    let started = std::time::Instant::now();
    if placement.preloaded > 0 {
        if placement.tables_preloaded() {
            tracing::info!(table_bytes, readers = PRELOAD_READERS, "mapped table preload started");
        }
        if let Err(error) = preload_tables(&mut tables, placement.tables_preloaded()) {
            placement.fallback(&error);
        }
    }
    let elapsed = started.elapsed();
    tracing::info!(placement = %placement.label(), scale_bytes, table_bytes,
        preloaded_bytes = placement.preloaded_bytes, cap_bytes = preload_cap,
        auto_scale_preload = placement.auto_scale_preload,
        host_budget_bytes = host_budget, reason = %placement.reason,
        engram_placement_requested = %engram_placement.requested,
        engram_placement_resolved = %engram_placement.resolved,
        engram_placement_reason = %engram_placement.reason,
        elapsed_ms = elapsed.as_millis(),
        gb_per_s = placement.preloaded_bytes as f64 / elapsed.as_secs_f64().max(1e-9) / 1e9,
        "mapped scale preload admission");
    let shares = shape.cache_shares();
    let spark_capacity = shares[0]
        .checked_add(shares[1])
        .context("engram Spark RowCache capacity overflow")?;
    for table in &mut tables {
        table.weights().prepare_reads();
        if let Some(scales) = table.scales() { scales.prepare_reads(); }
        if spark_resolved {
            let tag = cuteafd_core::remote_arena::engram_row_cache_owner_tag();
            match thp_sys {
                Some(sys) => table.set_cache_with_thp_system(spark_capacity, shares, tag, sys)?,
                None => table.set_cache_with_thp(spark_capacity, shares, tag)?,
            }
        } else {
            table.set_cache_shares(shares)?;
        }
    }
    if let Some(build_readers) = spark_reader_factory {
        let [r0, r1] = build_readers(&tables)?;
        tables[0].attach_spark_reader(r0)?;
        tables[1].attach_spark_reader(r1)?;
    }
    Ok((tables.map(Arc::new), placement))
}

impl EngramPipeline {
    /// # Safety
    /// Official checkpoint files must stay immutable while any mapping/job is alive.
    pub unsafe fn new(
        library: &cuteafd_ffi::NativeLibrary,
        catalog: &OfficialV41Catalog,
        token_map: EngramTokenMap,
        shape: crate::EngramStagingShape,
        preload_policy: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy,
    ) -> Result<Self> {
        let headers = catalog.tensors().iter().map(|tensor| &tensor.metadata).collect::<Vec<_>>();
        let (host_total, budget) = cuteafd_loader_io::formats::mapped_preload::host_memory()
            .map(|(total, available)| (total, available.saturating_sub(total / 10)))
            .unwrap_or_else(|error| {
                tracing::warn!(%error, "cannot admit mapped table preload; keeping all tables mapped");
                (0, 0)
            });
        let placement = crate::placement::shared_helpers::engram_mapped_placement_for_checkpoint(
            &headers,
            catalog.selected_view().and_then(|view| view.fitq2()),
            shape,
            budget,
            host_total,
            preload_policy,
        )?;
        // SAFETY: forwarded immutable checkpoint contract.
        unsafe { Self::new_admitted(library, catalog, token_map, shape, placement) }
    }

    /// Consume the table placement already charged by the serving recipe.
    /// # Safety
    /// Official checkpoint files remain immutable while mappings/jobs are alive.
    pub unsafe fn new_admitted(library: &cuteafd_ffi::NativeLibrary, catalog: &OfficialV41Catalog,
        token_map: EngramTokenMap, shape: crate::EngramStagingShape,
        placement: cuteafd_loader_io::formats::mapped_preload::MappedPlacement) -> Result<Self> {
        let decision = cuteafd_core::remote_arena::EngramPlacementDecision {
            requested: cuteafd_core::remote_arena::EngramPlacementMode::Auto,
            resolved: cuteafd_core::remote_arena::ResolvedEngramPlacement::Local,
            reason: if placement.tables_preloaded() {
                "all Engram table bytes preloaded in coordinator host RAM".into()
            } else {
                "local mapped Engram tables".into()
            },
        };
        // SAFETY: forwarded immutable checkpoint contract.
        unsafe { Self::new_admitted_with_placement(library, catalog, token_map, shape, placement, decision, None) }
    }

    /// Consume the admitted table placement and resolved `ENGRAM_PLACEMENT` decision,
    /// installing best-effort 2 MiB THP [`RowCache`](cuteafd_loader_io::formats::mapped_table::row_cache::RowCache)s
    /// (with clean 4 KiB fallback on fragmented coordinator hosts) and constructing/attaching Spark
    /// RemoteArena readers via `spark_reader_factory` when
    /// `engram_placement.resolved == ResolvedEngramPlacement::Spark` (RFC #425 R2 §§ 4b, 4c, 5).
    ///
    /// Fails closed if `spark_reader_factory.is_some()` disagrees with
    /// `engram_placement.resolved == ResolvedEngramPlacement::Spark`, or if a reader targets a
    /// different `RowCache` than its table.
    ///
    /// # Safety
    /// Official checkpoint files remain immutable while mappings/jobs are alive.
    pub unsafe fn new_admitted_with_placement(
        library: &cuteafd_ffi::NativeLibrary,
        catalog: &OfficialV41Catalog,
        token_map: EngramTokenMap,
        shape: crate::EngramStagingShape,
        placement: cuteafd_loader_io::formats::mapped_preload::MappedPlacement,
        engram_placement: cuteafd_core::remote_arena::EngramPlacementDecision,
        spark_reader_factory: Option<SparkEngramReaderFactory<'_>>,
    ) -> Result<Self> {
        use cuteafd_core::remote_arena::ResolvedEngramPlacement;
        let capacity = shape.rows();
        let spark_resolved = engram_placement.resolved == ResolvedEngramPlacement::Spark;
        ensure!(
            spark_reader_factory.is_some() == spark_resolved,
            "EngramPipeline Spark reader factory presence ({}) disagrees with resolved ENGRAM_PLACEMENT ({})",
            spark_reader_factory.is_some(),
            engram_placement.resolved
        );
        // SAFETY: forwarded immutable checkpoint contract.
        let tables = unsafe { [catalog.map_engram(ENGRAM_LAYERS[0] as usize)?,
            catalog.map_engram(ENGRAM_LAYERS[1] as usize)?] };
        let (tables, placement) = configure_engram_tables_with_placement(
            tables,
            shape,
            placement,
            &engram_placement,
            spark_reader_factory,
            None,
        )?;
        let lookahead = crate::EngramLookahead::new(tables.clone(), shape.decode_lanes())?;
        Ok(Self {
            identity: Arc::new(()),
            tables,
            token_map,
            gatherer: Arc::new(EngramGatherer::new_pinned(library, shape)?),
            decode_gatherer: Arc::new(EngramGatherer::new_decode(library, shape)?),
            capacity,
            placement,
            engram_placement,
            shape,
            warm: None,
            lookahead,
        })
    }
    pub fn placement(&self) -> &cuteafd_loader_io::formats::mapped_preload::MappedPlacement { &self.placement }
    pub fn engram_placement(&self) -> &cuteafd_core::remote_arena::EngramPlacementDecision { &self.engram_placement }
    pub fn tables(&self) -> &[Arc<EngramTable>; 2] { &self.tables }
    /// Executes `#408` terminal failure drain across every attached Spark RemoteArena reader
    /// (idempotent across shared per-rank engines and repeated calls).
    pub fn fail_and_drain_spark_readers(&self, reason: &str) {
        for table in &self.tables {
            table.fail_and_drain_spark_reader(reason);
        }
    }
    pub fn shape(&self) -> crate::EngramStagingShape { self.shape }
    /// Both layers' row caches (rows, index and slot metadata).
    pub fn cache_bytes(&self) -> usize {
        let width = self.tables[0].row_width();
        if self.engram_placement.resolved == cuteafd_core::remote_arena::ResolvedEngramPlacement::Spark {
            2 * cuteafd_loader_io::formats::mapped_table::row_cache::RowCache::host_bytes_thp(
                width,
                self.tables[0].cache().capacity(),
            )
        } else {
            self.shape.cache_bytes(width)
        }
    }
    pub fn reclaim_copies(&self) -> Result<()> {
        self.gatherer.reclaim_copies()?; self.decode_gatherer.reclaim_copies()
    }
    /// Opt-in background page-cache warm of both tables
    /// ([`TableWarm::start`](cuteafd_loader_io::formats::mapped_warm::TableWarm::start)):
    /// once `ready` holds and available host memory admits them, `readers`
    /// threads read the scale tables (every row read needs one, at a fraction
    /// of the weight bytes), then the weights. Preloaded tables are skipped.
    /// Dropping the pipeline stops it between chunks.
    pub fn start_warm(&mut self, readers: usize, ready: impl Fn() -> bool + Send + 'static) -> Result<()> {
        ensure!(
            self.engram_placement.requested != cuteafd_core::remote_arena::EngramPlacementMode::Spark
                && self.engram_placement.resolved != cuteafd_core::remote_arena::ResolvedEngramPlacement::Spark,
            "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on"
        );
        ensure!(self.warm.is_none(), "engram warm already started");
        self.warm = Some(cuteafd_loader_io::formats::mapped_warm::TableWarm::start("engram", self.tables.clone(),
            |[first, second]| first.scales().into_iter().chain(second.scales())
                .chain([first.weights(), second.weights()]).collect(),
            readers, ready)?);
        Ok(())
    }
    /// Read the Engram rows of `tokens` (the prompt from `history`'s frontier on)
    /// into the row caches ahead of the gathers; publish commits on the handle.
    /// `units` are the prompt's prefill units (absolute ends) and their depth.
    pub fn start_lookahead(&self, request_id: u64, history: &EngramHistory, tokens: &[u32],
        units: cuteafd_loader_io::TableUnitPlan) -> Result<cuteafd_loader_io::LookaheadHandle> {
        let compressed = tokens.iter().map(|&token| self.token_map.compress(token, false)).collect::<Result<Vec<_>>>()?;
        Ok(self.lookahead.start_tagged(request_id, history.fork()?, compressed, units))
    }
    pub fn decode_hint_tokens(&self) -> usize {
        self.shape.decode_rows().min(self.lookahead.decode_hint_tokens())
    }
    /// Submit one complete, bounded hint per lane. Only row IDs cross into
    /// the worker, so neither release nor slot reuse can affect the read.
    pub fn prefetch_decode(&self, lane: usize, members: &[(&[u32], &[u32])]) -> Result<()> {
        ensure!(lane < usize::from(self.shape.decode_lanes()), "invalid Engram hint lane");
        ensure!(members.iter().map(|(_, tokens)| tokens.len()).sum::<usize>() <= self.decode_hint_tokens(),
            "Engram decode hint exceeds table capacity");
        let rows = self.token_map.decode_hint_rows(members)?;
        if !rows[0].is_empty() { self.lookahead.decode(lane, rows); }
        Ok(())
    }
    pub fn new_history(&self) -> Result<EngramHistory> {
        Ok(EngramHistory::new(self.token_map.pad_id())?)
    }
    /// Normalize only the bounded suffix needed to resume Engram at a retained
    /// compression boundary. Tokens are chronological, immediately before it.
    pub fn history_at(&self, position: u64, recent: &[u32], image_mask: Option<&[u8]>) -> Result<EngramHistory> {
        self.token_map.history_at(position, recent, image_mask)
    }
    /// Call as soon as decode, prefill or verification token IDs and image spans are known.
    /// Prepare all hashes before starting I/O, preserving committed request histories.
    pub fn prepare(&self, requests: &[EngramRequestTokens<'_>]) -> Result<EngramWave> {
        self.prepare_on(requests, Step::Prefill)
    }
    pub fn prepare_decode(&self, requests: &[EngramRequestTokens<'_>]) -> Result<EngramWave> {
        self.prepare_on(requests, Step::Decode)
    }
    fn prepare_on(&self, requests: &[EngramRequestTokens<'_>], step: Step) -> Result<EngramWave> {
        self.reclaim_copies()?;
        let (capacity, gatherer) = match step {
            Step::Decode => (self.shape.decode_rows(), &self.decode_gatherer),
            Step::Prefill => (self.capacity, &self.gatherer),
        };
        validate_wave(requests, capacity)?;
        let batches: Result<Vec<_>> = requests
            .iter()
            .map(|request| {
                self.token_map
                    .prepare_batch(
                        request.history,
                        request.history.position(),
                        request.token_ids,
                        request.image_mask,
                        self.capacity,
                    )
                    .map(Arc::new)
            })
            .collect();
        let batches = batches?;
        let l14_gates = requests.iter().zip(&batches).filter_map(|(request, batch)| request.l14_gate.as_ref()
            .map(|gate| (Arc::clone(gate), request.history.position() + batch.hashes().len() as u64))).collect();
        let mut wave = EngramWave {
            pipeline: Arc::clone(&self.identity),
            gatherer: Arc::clone(gatherer),
            tables: self.tables.clone(),
            batches,
            layers: [LayerIo::AwaitingAdmission, LayerIo::AwaitingAdmission],
            finished: false,
            waiting: [None; 2],
            step,
            l14_gates,
        };
        // Both layers' host gathers start now (L14 right after L1, for prefill
        // and decode alike); the gather worker runs every queued L1 before any
        // L14, so an early L14 never delays a unit's L1 deadline. Each layer's
        // upload stays host-issued after its gate (never parked on a copy engine).
        wave.admit(0)?;
        wave.admit(1)?;
        Ok(wave)
    }
    /// Retry bounded admission and poll without waiting for mapped pages.
    /// A returned lease must be uploaded or dropped before its staging can be reused.
    pub fn poll(
        &self,
        wave: &mut EngramWave,
        histories: &[&EngramHistory],
        layer: usize,
    ) -> Result<EngramGatherPoll> {
        wave.poll_gather(&self.identity, histories, layer)
    }
}

impl EngramWave {
    fn poll_gather(&mut self, pipeline: &Arc<()>, histories: &[&EngramHistory],
        layer: usize) -> Result<EngramGatherPoll> {
        let wave = self;
        ensure!(!wave.finished, "engram wave is already finished");
        ensure!(layer < 2, "invalid engram layer index");
        let result = (|| {
            ensure!(
                Arc::ptr_eq(pipeline, &wave.pipeline),
                "engram wave belongs to another pipeline"
            );
            ensure!(
                histories.len() == wave.batches.len(),
                "engram wave history count differs"
            );
            for (history, batch) in histories.iter().zip(&wave.batches) {
                history.validate_commit(batch, 0)?;
            }
            wave.gatherer.reclaim_copies()?;
            wave.admit(layer)?;
            let result = match &mut wave.layers[layer] {
                LayerIo::AwaitingAdmission => {
                    wave.waiting[layer].get_or_insert_with(std::time::Instant::now);
                    return Ok(EngramGatherPoll::Pending);
                },
                LayerIo::Queued(ticket) => ticket.poll()?,
                LayerIo::Ready(_) => {
                    let LayerIo::Ready(lease) = std::mem::replace(&mut wave.layers[layer], LayerIo::Consumed)
                        else { unreachable!("matched ready lease") };
                    EngramGatherPoll::Ready(lease)
                }
                LayerIo::Cancelled => EngramGatherPoll::Cancelled,
                LayerIo::Consumed => anyhow::bail!("engram layer result already consumed"),
            };
            if let EngramGatherPoll::Ready(lease) = &result {
                ensure!(
                    lease.batches().len() == wave.batches.len()
                        && lease
                            .batches()
                            .iter()
                            .zip(&wave.batches)
                            .all(|(a, b)| Arc::ptr_eq(a, b)),
                    "engram gather result belongs to a different wave"
                );
            }
            if matches!(result, EngramGatherPoll::Pending) {
                wave.waiting[layer].get_or_insert_with(std::time::Instant::now);
            } else if matches!(result, EngramGatherPoll::Ready(_)) {
                let elapsed = wave.waiting[layer].take().map_or(std::time::Duration::ZERO, |t| t.elapsed());
                record_layer_wait(&wave.tables[layer], elapsed, wave.step);
            }
            if !matches!(result, EngramGatherPoll::Pending) {
                wave.layers[layer] = LayerIo::Consumed;
            }
            Ok(result)
        })();
        if result.is_err() {
            wave.cancel();
        }
        result
    }
}

// Preload scales first when separate, then whole row payloads when admitted.
fn preload_tables(tables: &mut [EngramTable], include_rows: bool) -> Result<()> {
    let mut targets = Vec::new();
    let mut rows = Vec::new();
    for table in tables {
        let (weights, scales) = table.tables_mut();
        targets.extend(scales);
        if include_rows { rows.push(weights); }
    }
    targets.extend(rows);
    cuteafd_loader_io::MappedTable::preload_all(&mut targets, cuteafd_loader_io::formats::mapped_preload::PRELOAD_READERS)?;
    Ok(())
}

// A lease contains both weight and scale rows. Its consumer wait belongs to
// the layer/pair, not each tensor; store it on weights so totals never double.
fn record_layer_wait(table: &EngramTable, elapsed: std::time::Duration, step: Step) {
    table.weights().stats().record_stall(elapsed);
    let decode = step == Step::Decode;
    if decode { table.weights().stats().record_decode_stall(elapsed); }
    // An await of rows already landed costs microseconds; a stall is a real wait.
    if elapsed >= std::time::Duration::from_micros(100) { table.weights().stats().record_consumer_stall(decode, elapsed); }
}

#[cfg(test)]
mod wait_tests {
    use super::*;
    use std::{future::Future, task::{Context as TaskContext, Poll, Wake, Waker}, time::{Duration, Instant}};

    #[test]
    fn wave_request_count_is_independent_of_token_row_capacity() -> Result<()> {
        let histories = (0..65).map(|_| EngramHistory::new(2)).collect::<Result<Vec<_>, _>>()?;
        let one = [7];
        let two = [7, 8];
        for count in [16, 33, 64] {
            let mut requests: Vec<_> = histories[..count].iter().map(|history| EngramRequestTokens {
                history, token_ids: &one, image_mask: None, l14_gate: None,
            }).collect();
            validate_wave(&requests, count)?;
            assert!(validate_wave(&requests, count - 1).is_err());
            requests[0].token_ids = &two;
            assert!(validate_wave(&requests, count).is_err());
            validate_wave(&requests, count + 1)?;
            requests[0].history = requests[1].history;
            assert!(validate_wave(&requests, count + 1).is_err());
        }
        let requests: Vec<_> = histories.iter().map(|history| EngramRequestTokens {
            history, token_ids: &one, image_mask: None, l14_gate: None,
        }).collect();
        assert!(validate_wave(&requests, 256).is_err());
        assert!(validate_wave(&[], 256).is_err());
        Ok(())
    }

    #[test]
    fn strided_multipart_preload_preserves_weight_and_scale_rows() -> Result<()> {
        use std::io::Write;
        use cuteafd_loader_io::formats::mapped_preload::MappedPlacement;
        let dir = tempfile::tempdir()?;
        let mut tables = Vec::new();
        let mut expected = Vec::new();
        for layer in 0..2 {
            let mut parts = Vec::new();
            let mut payload = Vec::new();
            let mut start = 0;
            for (part, count) in [3, 5, 2].into_iter().enumerate() {
                let path = dir.path().join(format!("{layer}-{part}"));
                let mut file = std::fs::File::create(&path)?;
                file.write_all(&[0xee; 13])?;
                for row in start..start + count {
                    let bytes: Vec<_> = (0..264).map(|col| ((layer * 41 + row * 17 + col) % 251) as u8).collect();
                    file.write_all(&bytes)?;
                    payload.extend(bytes);
                }
                parts.push(cuteafd_loader_io::TablePart { path, offset: 13, rows: count as u64 });
                start += count;
            }
            // SAFETY: immutable fixture files remain owned until both tables drop.
            let rows = unsafe { cuteafd_loader_io::MappedTable::open(&parts,
                cuteafd_loader_io::RowFormat::of(cuteafd_core::DType::U8, 264)?)? };
            tables.push(EngramTable::new_strided(rows)?);
            expected.push(payload);
        }
        let bytes = 2 * 10 * 264;
        for (cap, host, count) in [(0, bytes, 0), (bytes - 1, bytes, 0),
            (bytes, bytes - 1, 0), (bytes, bytes, 2)] {
            let placement = MappedPlacement::resolve(2, 0, 0, cap, host).admit_tables(bytes);
            assert_eq!((placement.mapped, placement.preloaded), (2 - count, count));
            assert_eq!(placement.preloaded_bytes, if count == 2 { bytes } else { 0 });
        }
        // Scale-only selection must not mistake interleaved rows for separate scales.
        preload_tables(&mut tables, false)?;
        assert!(tables.iter().all(|table| table.weights().warm_bytes() == 10 * 264));
        preload_tables(&mut tables, true)?;
        for (table, payload) in tables.iter().zip(expected) {
            assert!(table.scales().is_none());
            assert_eq!(table.weights().warm_bytes(), 0);
            let mut packed = vec![0; 5 * 264];
            table.weights().gather_slots(&[9, 2, 3, 8, 3], &[4, 1, 0, 3, 2], &mut packed)?;
            for (slot, row) in [3, 2, 3, 8, 9].into_iter().enumerate() {
                assert_eq!(&packed[slot * 264..slot * 264 + 256], &payload[row * 264..row * 264 + 256]);
                assert_eq!(&packed[slot * 264 + 256..(slot + 1) * 264], &payload[row * 264 + 256..(row + 1) * 264]);
            }
        }
        Ok(())
    }

    struct ThreadWake(std::thread::Thread);
    impl Wake for ThreadWake {
        fn wake(self: Arc<Self>) { self.0.unpark(); }
        fn wake_by_ref(self: &Arc<Self>) { self.0.unpark(); }
    }
    fn block_on<T>(future: impl Future<Output = T>) -> T {
        let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
        let mut cx = TaskContext::from_waker(&waker);
        let mut future = std::pin::pin!(future);
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            if let Poll::Ready(result) = future.as_mut().poll(&mut cx) { return result; }
            assert!(Instant::now() < deadline, "engram fixture completion timed out");
            std::thread::park_timeout(deadline.saturating_duration_since(Instant::now()));
        }
    }
    fn table_fixture(selected: &[u64]) -> Result<Arc<EngramTable>> {
        use std::os::unix::fs::FileExt;
        let weights = tempfile::NamedTempFile::new()?;
        let scales = tempfile::NamedTempFile::new()?;
        let rows = cuteafd_core::ENGRAM_ROWS[0];
        weights.as_file().set_len(rows * 256)?;
        scales.as_file().set_len(rows * 8)?;
        for &row in selected {
            let weight: Vec<_> = (0..256).map(|column| row.wrapping_mul(37).wrapping_add(column) as u8).collect();
            let scale: Vec<_> = (0..8).map(|column| row.wrapping_mul(19).wrapping_add(column + 1) as u8).collect();
            weights.as_file().write_all_at(&weight, row * 256)?;
            scales.as_file().write_all_at(&scale, row * 8)?;
        }
        // SAFETY: immutable sparse files remain mapped after their names are removed.
        let map = |file: &tempfile::NamedTempFile, width| unsafe {
            cuteafd_loader_io::MappedTable::single(file.path(), 0, rows,
                cuteafd_loader_io::RowFormat { dtype: cuteafd_core::DType::U8, width, row_bytes: width })
        };
        Ok(Arc::new(EngramTable::new(map(&weights, 256)?, map(&scales, 8)?)?))
    }
    fn wave_fixture(table: Arc<EngramTable>, gatherer: Arc<EngramGatherer>, batch: Arc<EngramBatch>) -> EngramWave {
        EngramWave { pipeline: Arc::new(()), gatherer, tables: [table.clone(), table],
            batches: vec![batch],
            layers: [LayerIo::AwaitingAdmission, LayerIo::Consumed], finished: false,
            waiting: [None; 2], step: Step::Prefill, l14_gates: Vec::new() }
    }

    #[test]
    fn failed_commit_releases_ready_lease_before_wave_drop() -> Result<()> {
        let history = EngramHistory::new(2)?;
        let batch = Arc::new(history.prepare(0, &[Some(11)], 1)?);
        let table = table_fixture(&batch.prefetch_rows(0)?)?;
        let budget = crate::EngramBatchStaging::storage_bytes(1)?;
        let gatherer = Arc::new(EngramGatherer::new(1, 1, budget)?);
        let mut wave = wave_fixture(table.clone(), gatherer.clone(), batch);
        block_on(wave.wait_gather(0))?;
        assert!(matches!(wave.layers[0], LayerIo::Ready(_)));

        // Preflight is retryable and must leave the sole staging slot held.
        let mut foreign = EngramHistory::new(2)?;
        assert!(wave.validate_commit(&[&foreign], &[1]).is_err());
        wave.validate_commit(&[&history], &[1])?;
        assert!(gatherer.try_submit(table.clone(), wave.batches(), 0)?.is_none());

        let error = wave.commit(&mut [&mut foreign], &[1]).unwrap_err();
        assert!(error.to_string().contains("stale or foreign engram batch"));
        assert_eq!(foreign.position(), 0);
        let mut recycled = gatherer.try_submit(table, wave.batches(), 0)?
            .context("failed commit retained the only staging slot")?;
        assert!(matches!(block_on(recycled.wait())?, EngramGatherPoll::Ready(_)));
        assert!(wave.finished);
        Ok(())
    }

    #[test]
    fn awaited_gather_rejects_request_reuse_and_changed_generation() -> Result<()> {
        let table = table_fixture(&[])?;
        let budget = crate::EngramBatchStaging::storage_bytes(1)?;
        let gatherer = Arc::new(EngramGatherer::new(1, 1, budget)?);
        for reused in [false, true] {
            let mut history = EngramHistory::new(2)?;
            let batch = Arc::new(history.prepare(0, &[Some(11)], 1)?);
            let mut blocker = gatherer.try_submit(table.clone(), std::slice::from_ref(&batch), 0)?.unwrap();
            let EngramGatherPoll::Ready(lease) = block_on(blocker.wait())?
                else { anyhow::bail!("fixture gather did not complete") };
            let mut wave = wave_fixture(table.clone(), gatherer.clone(), batch.clone());
            let identity = wave.pipeline.clone();
            {
                let wait = wave.wait_gather(0);
                let mut wait = std::pin::pin!(wait);
                let waker = Waker::from(Arc::new(ThreadWake(std::thread::current())));
                assert!(wait.as_mut().poll(&mut TaskContext::from_waker(&waker)).is_pending());
                if reused { history = EngramHistory::new(2)?; }
                else { history.commit(&batch, 0)?; }
                drop(lease);
                block_on(wait)?;
            }
            assert!(matches!(wave.layers[0], LayerIo::Ready(_)));
            let error = wave.poll_gather(&identity, &[&history], 0).err().context("stale gather was consumed")?;
            assert!(error.to_string().contains("stale or foreign engram batch"));
            assert!(wave.finished);
            let mut recycled = block_on(gatherer.submit(table.clone(), std::slice::from_ref(&batch), 0))?;
            assert!(matches!(block_on(recycled.wait())?, EngramGatherPoll::Ready(_)));
        }
        Ok(())
    }

    #[test]
    fn awaited_gather_matches_direct_rows_and_consumes_once() -> Result<()> {
        let history = EngramHistory::new(2)?;
        let batch = Arc::new(history.prepare(0, &[Some(11), None, Some(13)], 3)?);
        let table = table_fixture(&batch.prefetch_rows(0)?)?;
        let gatherer = Arc::new(EngramGatherer::new(1, 3, crate::EngramBatchStaging::storage_bytes(3)?)?);
        let mut direct = crate::EngramBatchStaging::new(3)?;
        let expected = direct.gather(&table, &[batch.as_ref()], 0)?;
        assert!(expected.weights.iter().any(|&value| value != 0));
        assert!(expected.scales.iter().any(|&value| value != 0));
        let mut wave = wave_fixture(table.clone(), gatherer, batch);
        let identity = wave.pipeline.clone();
        block_on(wave.wait_gather(0))?;
        // Waiting twice must preserve the ready lease, not consume it twice.
        block_on(wave.wait_gather(0))?;
        let EngramGatherPoll::Ready(lease) = wave.poll_gather(&identity, &[&history], 0)?
            else { anyhow::bail!("awaited fixture gather was not ready") };
        let actual = lease.view()?;
        assert_eq!(actual.weights, expected.weights);
        assert_eq!(actual.scales, expected.scales);
        assert_eq!(actual.text_mask, expected.text_mask);
        assert_eq!((actual.rows, actual.layer_index), (expected.rows, expected.layer_index));
        assert!(block_on(wave.wait_gather(0)).is_err());
        assert!(wave.finished);
        assert_eq!(table.weights().stats().snapshot().consumer_steps, 1);
        Ok(())
    }

    #[test]
    fn cancelled_wave_never_consumes_queued_or_ready_gathers() -> Result<()> {
        let table = table_fixture(&[])?;
        let gatherer = Arc::new(EngramGatherer::new(1, 1, crate::EngramBatchStaging::storage_bytes(1)?)?);
        let history = EngramHistory::new(2)?;
        for ready in [false, true] {
            let batch = Arc::new(history.prepare(0, &[Some(11)], 1)?);
            let mut wave = wave_fixture(table.clone(), gatherer.clone(), batch);
            wave.admit(0)?;
            if ready { block_on(wave.wait_gather(0))?; }
            let identity = wave.pipeline.clone();
            wave.cancel();
            assert!(block_on(wave.wait_gather(0)).is_err());
            assert!(wave.poll_gather(&identity, &[&history], 0).is_err());
        }
        Ok(())
    }

    #[test]
    fn layer_wait_is_recorded_once_for_weight_scale_pair() -> Result<()> {
        let weights = tempfile::NamedTempFile::new()?;
        let scales = tempfile::NamedTempFile::new()?;
        weights.as_file().set_len(cuteafd_core::ENGRAM_ROWS[0] * 256)?;
        scales.as_file().set_len(cuteafd_core::ENGRAM_ROWS[0] * 8)?;
        // SAFETY: owned immutable sparse fixtures remain live through the maps.
        let map = |file: &tempfile::NamedTempFile, width| unsafe {
            cuteafd_loader_io::MappedTable::single(file.path(), 0, cuteafd_core::ENGRAM_ROWS[0],
                cuteafd_loader_io::RowFormat { dtype: cuteafd_core::DType::U8, width, row_bytes: width })
        };
        let table = EngramTable::new(map(&weights, 256)?, map(&scales, 8)?)?;
        record_layer_wait(&table, std::time::Duration::from_micros(7), Step::Decode);
        record_layer_wait(&table, std::time::Duration::from_micros(3), Step::Prefill);
        let weight = table.weights().stats().snapshot();
        let scale = table.scales().unwrap().stats().snapshot();
        assert_eq!((weight.consumer_steps, weight.stall_ns), (2, 10_000));
        assert_eq!((weight.decode_steps, weight.decode_stall_ns), (1, 7_000));
        assert_eq!((scale.consumer_steps, scale.stall_ns, scale.decode_steps, scale.decode_stall_ns), (0, 0, 0, 0));
        Ok(())
    }

    /// Regression tests for Review #1233 [IMPORTANT #2] & [IMPORTANT #6]:
    /// - Mismatch between `spark_reader_factory.is_some()` and `resolved == Spark` fails closed.
    /// - Preload suppression is keyed strictly on `resolved == Spark` (NOT raw `requested`).
    /// - Resolved `Spark` installs strict 2 MiB THP `RowCache`s BEFORE calling the factory, wires
    ///   matching readers cleanly, and refuses any reader bound to a foreign `RowCache`.
    #[test]
    fn placement_wiring_enforces_factory_agreement_preload_rule_and_thp_row_cache_identity() -> Result<()> {
        use cuteafd_loader_io::formats::mapped_preload::MappedPlacement;
        use cuteafd_loader_io::formats::mapped_table::row_cache::{DmaHold, RowCache};
        use cuteafd_loader_io::formats::mapped_table::ReadPriority;
        use crate::{SparkEngramRead, SparkEngramReader};
        use cuteafd_core::remote_arena::{
            EngramPlacementDecision, EngramPlacementMode, ResolvedEngramPlacement,
            REMOTE_ARENA_THP_BYTES,
        };
        use cuteafd_ffi::thp_arena::{ThpArenaError, ThpSystem};
        use std::ffi::c_void;
        use std::io::Write;

        struct FakeThp;
        impl ThpSystem for FakeThp {
            fn base_page_size(&self) -> std::result::Result<usize, ThpArenaError> { Ok(4096) }
            fn read_thp_enabled(&self) -> std::result::Result<String, ThpArenaError> { Ok("always [madvise] never\n".into()) }
            fn read_hpage_pmd_size(&self) -> std::result::Result<u64, ThpArenaError> { Ok(REMOTE_ARENA_THP_BYTES as u64) }
            fn read_meminfo(&self) -> std::result::Result<String, ThpArenaError> {
                Ok("MemTotal: 196608000 kB\nMemFree: 100000000 kB\nMemAvailable: 120000000 kB\nInactive(file): 30000000 kB\nCommitLimit: 200000000 kB\nCommitted_AS: 1000000 kB\n".into())
            }
            fn read_zoneinfo(&self) -> std::result::Result<String, ThpArenaError> {
                Ok("Node 0, zone Normal\n  pages free 10000\n        low 100\n        high 200\n".into())
            }
            fn read_overcommit_memory(&self) -> std::result::Result<i32, ThpArenaError> { Ok(0) }
            fn memlock_limit_bytes(&self) -> std::result::Result<Option<u64>, ThpArenaError> { Ok(None) }
            fn read_self_smaps(&self) -> std::result::Result<String, ThpArenaError> { Ok(String::new()) }
            fn read_self_smaps_for(&self, start: usize, bytes: usize) -> std::result::Result<String, ThpArenaError> {
                let kib = bytes / 1024;
                Ok(format!("{start:x}-{:x} rw-p 00000000 00:00 0\nSize: {kib} kB\nKernelPageSize: 4 kB\nMMUPageSize: 4 kB\nRss: {kib} kB\nAnonHugePages: {kib} kB\nVmFlags: rd wr mr mw me ac hg\n", start + bytes))
            }
            unsafe fn collapse_huge_pages(&self, _: *mut c_void, _: usize) -> std::result::Result<(), ThpArenaError> { Ok(()) }
        }

        struct StubReader {
            cache: Arc<RowCache>,
        }
        impl SparkEngramReader for StubReader {
            fn start_read(&self, _: &[u64], _: &[u32], _: Option<DmaHold>, _: &[u64], _: ReadPriority) -> Result<Box<dyn SparkEngramRead>> {
                anyhow::bail!("stub")
            }
            fn is_active(&self) -> bool { true }
            fn scratch_bytes_per_lane(&self) -> usize { 0 }
            fn cache(&self) -> &Arc<RowCache> { &self.cache }
            fn fail_and_drain(&self, _reason: &str) {}
        }

        let dir = tempfile::tempdir()?;
        let make_tables = || -> Result<[EngramTable; 2]> {
            let mut out = Vec::with_capacity(2);
            for layer in 0..2 {
                let path = dir.path().join(format!("layer-{layer}.bin"));
                let mut f = std::fs::File::create(&path)?;
                f.write_all(&vec![(layer + 1) as u8; 8 * 264])?;
                // SAFETY: temp dir lives through the whole test.
                let mt = unsafe {
                    cuteafd_loader_io::MappedTable::single(&path, 0, 8, cuteafd_loader_io::RowFormat::of(cuteafd_core::DType::U8, 264)?)?
                };
                out.push(EngramTable::new_strided(mt)?);
            }
            Ok(out.try_into().ok().unwrap())
        };
        let shape = crate::EngramStagingShape::new(64, 1, 1)?;
        let table_bytes = 2 * 8 * 264;
        let full_preload = MappedPlacement::resolve(2, 0, 0, table_bytes, table_bytes).admit_tables(table_bytes);
        assert!(full_preload.tables_preloaded());

        // 1. Mismatch: resolved == Spark with factory == None MUST fail closed.
        let spark_decision = EngramPlacementDecision {
            requested: EngramPlacementMode::Spark,
            resolved: ResolvedEngramPlacement::Spark,
            reason: "test spark".into(),
        };
        let err = configure_engram_tables_with_placement(
            make_tables()?,
            shape,
            full_preload.clone(),
            &spark_decision,
            None,
            Some(&FakeThp),
        )
        .err()
        .expect("resolved=Spark with no reader factory must fail closed");
        assert!(err.to_string().contains("disagrees with resolved ENGRAM_PLACEMENT"), "{err:#}");

        // 2. Mismatch: resolved == Local with factory == Some MUST fail closed.
        let local_decision = EngramPlacementDecision {
            requested: EngramPlacementMode::Auto,
            resolved: ResolvedEngramPlacement::Local,
            reason: "test local".into(),
        };
        let err = configure_engram_tables_with_placement(
            make_tables()?,
            shape,
            full_preload.clone(),
            &local_decision,
            Some(Box::new(|tables| {
                Ok([
                    Arc::new(StubReader { cache: Arc::clone(tables[0].cache()) }) as Arc<dyn SparkEngramReader>,
                    Arc::new(StubReader { cache: Arc::clone(tables[1].cache()) }) as Arc<dyn SparkEngramReader>,
                ])
            })),
            Some(&FakeThp),
        )
        .err()
        .expect("resolved=Local with reader factory must fail closed");
        assert!(err.to_string().contains("disagrees with resolved ENGRAM_PLACEMENT"), "{err:#}");

        // 3. requested == Spark but resolved == Local (factory == None): MUST NOT suppress local preload!
        let requested_spark_resolved_local = EngramPlacementDecision {
            requested: EngramPlacementMode::Spark,
            resolved: ResolvedEngramPlacement::Local,
            reason: "synthetic local resolution".into(),
        };
        let (local_tables, kept_placement) = configure_engram_tables_with_placement(
            make_tables()?,
            shape,
            full_preload.clone(),
            &requested_spark_resolved_local,
            None,
            Some(&FakeThp),
        )?;
        assert_eq!(kept_placement.preloaded, 2, "Local-resolved placement must NOT suppress preload");
        assert_eq!(kept_placement.preloaded_bytes, table_bytes);
        assert!(local_tables.iter().all(|t| !t.is_spark_backed() && !t.cache().is_thp()));
        assert!(local_tables.iter().all(|t| t.weights().warm_bytes() == 0));

        // 4. resolved == Spark with matching factory: suppresses preload, installs strict 2 MiB THP
        //    RowCache BEFORE calling factory, and attaches matching readers cleanly!
        let expected_shares = shape.cache_shares();
        let expected_cap = expected_shares[0] + expected_shares[1];
        let (spark_tables, suppressed_placement) = configure_engram_tables_with_placement(
            make_tables()?,
            shape,
            full_preload.clone(),
            &spark_decision,
            Some(Box::new(move |tables| {
                for table in tables {
                    assert!(table.cache().is_thp(), "THP RowCache must be installed BEFORE reader factory runs");
                    assert_eq!(table.cache().capacity(), expected_cap);
                }
                Ok([
                    Arc::new(StubReader { cache: Arc::clone(tables[0].cache()) }) as Arc<dyn SparkEngramReader>,
                    Arc::new(StubReader { cache: Arc::clone(tables[1].cache()) }) as Arc<dyn SparkEngramReader>,
                ])
            })),
            Some(&FakeThp),
        )?;
        assert_eq!(suppressed_placement.preloaded, 0);
        assert_eq!(suppressed_placement.preloaded_bytes, 0);
        for table in &spark_tables {
            assert!(table.is_spark_backed());
            assert!(table.cache().is_thp());
            assert!(Arc::ptr_eq(table.spark_reader().unwrap().cache(), table.cache()));
        }

        // 5. resolved == Spark where factory returns reader bound to a foreign RowCache: fails closed!
        let foreign_cache = RowCache::new(264, [4, 2], Arc::new(cuteafd_loader_io::TableStats::default()))?;
        let err = configure_engram_tables_with_placement(
            make_tables()?,
            shape,
            full_preload.clone(),
            &spark_decision,
            Some(Box::new(move |tables| {
                Ok([
                    Arc::new(StubReader { cache: Arc::clone(tables[0].cache()) }) as Arc<dyn SparkEngramReader>,
                    Arc::new(StubReader { cache: foreign_cache }) as Arc<dyn SparkEngramReader>,
                ])
            })),
            Some(&FakeThp),
        )
        .err()
        .expect("reader targeting a foreign RowCache must fail closed");
        assert!(err.to_string().contains("RowCache identity mismatch"), "{err:#}");

        // 6. Fragmented coordinator host where MADV_COLLAPSE returns ENOMEM: Spark Engram
        //    table configuration MUST fall back cleanly to 4 KiB pages (never aborting startup!)
        //    while preserving 2 MiB-aligned RDMA arena RowCache backing and reader identity.
        struct FragmentedThp;
        impl ThpSystem for FragmentedThp {
            fn base_page_size(&self) -> std::result::Result<usize, ThpArenaError> { Ok(4096) }
            fn read_thp_enabled(&self) -> std::result::Result<String, ThpArenaError> { Ok("always [madvise] never\n".into()) }
            fn read_hpage_pmd_size(&self) -> std::result::Result<u64, ThpArenaError> { Ok(REMOTE_ARENA_THP_BYTES as u64) }
            fn read_meminfo(&self) -> std::result::Result<String, ThpArenaError> {
                Ok("MemTotal: 196608000 kB\nMemFree: 100000000 kB\nMemAvailable: 120000000 kB\nInactive(file): 30000000 kB\nCommitLimit: 200000000 kB\nCommitted_AS: 1000000 kB\n".into())
            }
            fn read_zoneinfo(&self) -> std::result::Result<String, ThpArenaError> {
                Ok("Node 0, zone Normal\n  pages free 10000\n        low 100\n        high 200\n".into())
            }
            fn read_overcommit_memory(&self) -> std::result::Result<i32, ThpArenaError> { Ok(0) }
            fn memlock_limit_bytes(&self) -> std::result::Result<Option<u64>, ThpArenaError> { Ok(None) }
            fn read_self_smaps(&self) -> std::result::Result<String, ThpArenaError> { Ok(String::new()) }
            fn read_self_smaps_for(&self, start: usize, bytes: usize) -> std::result::Result<String, ThpArenaError> {
                let kib = bytes / 1024;
                Ok(format!("{start:x}-{:x} rw-p 00000000 00:00 0\nSize: {kib} kB\nKernelPageSize: 4 kB\nMMUPageSize: 4 kB\nRss: {kib} kB\nAnonHugePages: 0 kB\nVmFlags: rd wr mr mw me ac hg\n", start + bytes))
            }
            unsafe fn collapse_huge_pages(&self, _: *mut c_void, _: usize) -> std::result::Result<(), ThpArenaError> {
                Err(ThpArenaError::SyscallFailed {
                    op: "madvise(MADV_COLLAPSE)",
                    detail: "Cannot allocate memory (os error 12)".into(),
                })
            }
        }
        let (frag_tables, frag_placement) = configure_engram_tables_with_placement(
            make_tables()?,
            shape,
            full_preload,
            &spark_decision,
            Some(Box::new(move |tables| {
                for table in tables {
                    assert!(table.cache().is_rdma_arena_backed());
                    assert!(!table.cache().is_thp());
                    assert_eq!(table.cache().backing_ptr() as usize % REMOTE_ARENA_THP_BYTES, 0);
                }
                Ok([
                    Arc::new(StubReader { cache: Arc::clone(tables[0].cache()) }) as Arc<dyn SparkEngramReader>,
                    Arc::new(StubReader { cache: Arc::clone(tables[1].cache()) }) as Arc<dyn SparkEngramReader>,
                ])
            })),
            Some(&FragmentedThp),
        )?;
        assert_eq!(frag_placement.preloaded, 0);
        for table in &frag_tables {
            assert!(table.is_spark_backed());
            assert!(table.cache().is_rdma_arena_backed());
            assert!(!table.cache().is_thp());
            assert!(Arc::ptr_eq(table.spark_reader().unwrap().cache(), table.cache()));
        }
        Ok(())
    }
}
