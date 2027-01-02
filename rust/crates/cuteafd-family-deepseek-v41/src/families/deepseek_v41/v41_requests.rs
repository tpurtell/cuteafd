//! One admission identity for persistent backbone caches and mapped engram history.
use crate::families::deepseek_v41::v41_backbone_cache::{BackboneCache, CacheBatch, CacheLease, CacheWork, CacheStage, StagedSnapshots};
use crate::families::deepseek_v41::v41_backbone_execution::BackboneExecution;
use crate::families::deepseek_v41::v41_backbone_lane::BackboneLane;
use crate::families::deepseek_v41::v41_engram::layer::EngramGate;
use crate::families::deepseek_v41::v41_engram::{EngramDeviceRows, EngramUploadPoll};
use crate::families::deepseek_v41::v41_target_embedding::TargetEmbeddingWave;
use anyhow::{ensure, Context, Result};
use cuteafd_core::{EngramHistory, EngramPrefillCursor};
mod reservation;
mod prefetch;
mod images;
pub use images::RequestImages;
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_placement::{EngramPipeline, EngramRequestTokens, EngramWave};
use cuteafd_transport::ExpertV2SourceKind;

/// The `slots` index of `lease`.
fn lease_slot(slots: &[Option<Request>], lease: CacheLease) -> Result<usize> {
    slots.iter().position(|r| r.as_ref().is_some_and(|r| r.lease == lease)).context("request history missing")
}
struct Request {
    lease: CacheLease,
    history: EngramHistory,
    /// Approximate prefix lineage ([`cuteafd_engine::prefix::PrefixFamily::approximate_from`]).
    approximate_from: Option<usize>,
    prefill: Option<EngramPrefillCursor>,
    images: RequestImages,
    /// The prompt's Engram rows being read ahead (`Requests::start_lookahead`):
    /// commits move its window; release or the prompt's last commit ends it.
    lookahead: Option<cuteafd_loader_io::LookaheadHandle>,
}
/// A request's part of a prefix snapshot besides its device mark: the backbone's frontiers and
/// the Engram lookback, as plain data.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RequestMark {
    pub backbone: crate::families::deepseek_v41::v41_backbone_cache::BackboneMark,
    /// Engram history position and compressed lookback (chronological; None: image barrier).
    pub engram_position: u64,
    pub engram_recent: Vec<Option<u32>>,
}
pub struct RequestTokens<'a> {
    pub lease: CacheLease,
    pub tokens: &'a [u32],
    pub image_mask: Option<&'a [bool]>,
    pub kind: ExpertV2SourceKind,
}
pub struct RequestBatch {
    cache: CacheBatch,
    prepared: Vec<EngramPrefillCursor>,
    engram: Option<EngramWave>,
    leases: Vec<CacheLease>,
    tokens: Vec<u32>,
    image_mask: Vec<u8>,
    finished: bool,
}
impl RequestBatch {
    pub fn cache(&self) -> Result<&CacheBatch> {
        ensure!(!self.finished, "request batch finished");
        Ok(&self.cache)
    }
    pub fn image_mask(&self) -> &[u8] {
        &self.image_mask
    }
    /// No request-bank borrow survives the I/O wait. The subsequent poll checks
    /// live request generations and lane positions before consuming its lease.
    pub async fn wait_engram_gather(&mut self, layer: usize, timeout: std::time::Duration) -> Result<()> {
        ensure!(!self.finished, "request batch finished");
        let wave = self.engram.as_mut().context("decoder replay has no engram work")?;
        tokio::time::timeout(timeout, async {
            // Worker-only waits are notified. A full pool containing any queued
            // copy also needs CUDA-thread event queries, including after cancel.
            wave.reclaim_copies()?;
            let mut backoff = cuteafd_transport::wait_policy::Backoff::new();
            while wave.copy_capacity_stalled(layer)? {
                tracing::debug!(layer, "Engram admission stalled with copy fences pending");
                tokio::task::yield_now().await;
                backoff.pause();
                wave.reclaim_copies()?;
            }
            wave.wait_gather(layer).await
        }).await.context("target engram gather timed out")?
    }
    pub fn engram_wave(&self) -> Result<&EngramWave> {
        self.engram.as_ref().context("decoder replay has no engram work")
    }
    pub fn cancel(&mut self) {
        self.finished = true;
        if let Some(engram) = &mut self.engram { engram.cancel(); }
    }
}
impl Drop for RequestBatch {
    fn drop(&mut self) {
        if let Some(engram) = &mut self.engram { engram.cancel(); }
    }
}
/// Host-only references owned by live requests and the scheduler's drained retirement queue.
#[derive(Default)]
pub struct RequestUnits {
    live: Vec<Vec<u32>>,
    released: Vec<Vec<u32>>,
}
impl RequestUnits {
    pub fn new(slots: usize) -> Self { Self { live: vec![Vec::new(); slots], released: Vec::new() } }
    pub fn detach(&mut self, slot: usize) { self.live[slot].clear(); }
    fn take(&mut self, slot: usize) -> Vec<u32> { std::mem::take(&mut self.live[slot]) }
    fn retire(&mut self, units: Vec<u32>) { if !units.is_empty() { self.released.push(units); } }
    pub fn take_released(&mut self) -> Vec<Vec<u32>> { std::mem::take(&mut self.released) }
}

#[cfg(test)]
mod unit_retirement_tests {
    use super::*;
    use cuteafd_engine::prefix::RefPagePool;
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;

    #[test]
    fn quarantined_units_survive_normal_retirement_and_pool_exhaustion() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let lib = fixture.load()?;
        fixture.immediate_copies(&lib)?;
        let mut bank = BackboneCache::new(&lib, 1, [8, 8, 8, 16], usize::MAX)?;
        bank.use_engine_pages()?;
        let mut pool = RefPagePool::new(8, 512);
        let mut units = RequestUnits::new(1);
        let quarantined = pool.alloc(3)?;
        let lease = bank.begin_request(0, 91)?;
        let pages = bank.unit_pages(&quarantined);
        bank.bind_sources(lease, [&pages[0], &pages[1], &pages[2], &pages[3]], [0; 4])?;
        units.live[0] = quarantined.clone();
        // The fatal rollback hook detaches only host ownership. Once the outstanding work
        // finally drains, normal request release must not enqueue the quarantined refs.
        units.detach(0);
        let retired = units.take(0);
        bank.release(&[lease])?;
        units.retire(retired);
        for refs in units.take_released() { pool.release(&refs); }
        assert_eq!(pool.free(), 5);
        let mut later = Vec::new();
        for id in 100..105 {
            let refs = pool.alloc(1)?;
            assert!(refs.iter().all(|page| !quarantined.contains(page)));
            let lease = bank.begin_request(0, id)?;
            let pages = bank.unit_pages(&refs);
            bank.bind_sources(lease, [&pages[0], &pages[1], &pages[2], &pages[3]], [0; 4])?;
            bank.release(&[lease])?;
            later.extend(refs);
        }
        assert!(pool.alloc(1).is_err(), "quarantine is not admission capacity");
        pool.release(&later);
        assert_eq!(pool.free(), 5);
        Ok(())
    }
}

fn decode_hint_members<'t>(members: &[(&'t [u32], &'t [u32])],
    lane_rows: usize, table_rows: usize) -> Vec<(&'t [u32], &'t [u32])> {
    crate::shared::qwen::scheduler::bounded_hint_members(members, lane_rows.min(table_rows))
}

#[test]
fn decode_hint_members_keep_anchors_under_table_and_lane_caps() {
    let prefix = [1, 2, 3];
    let rows = [4, 5, 6, 7];
    let members = vec![(prefix.as_slice(), rows.as_slice()); 64];
    for (lane, table) in [(64, 85), (128, 64), (256, 85)] {
        let hints = decode_hint_members(&members, lane, table);
        assert_eq!(hints.len(), members.len());
        assert_eq!(hints.iter().map(|(_, r)| r.len()).sum::<usize>(), lane.min(table));
        assert!(hints.iter().all(|&(p, r)| p == prefix && r[0] == 4 && rows.starts_with(r)));
    }
}

pub struct Requests<'a> {
    cache: BackboneCache<'a>,
    /// Per capture lane: the lease whose snapshot is queued.
    prefix_leases: [Option<CacheLease>; 2],
    pipeline: EngramPipeline,
    slots: Vec<Option<Request>>,
    /// Per slot: prefix-engine units (512 tokens) the slot's sources are bound to.
    units: RequestUnits,
    image_requests: usize,
    /// The next encoder unit's Engram I/O, started ahead of its reservation (#815).
    prefetched: prefetch::PrefetchSlot<CacheLease, EngramWave>,
    /// Requests released so far; admission waiters retry when it moves.
    releases: u64,
    reconciliation: FirstRequestReconciliation,
}
impl Drop for Requests<'_> {
    fn drop(&mut self) {
        // Safety net for unwind/early-exit paths: if a process-terminal transport failure was
        // recorded before `Requests` drops, ensure every active RemoteArena Engram engine runs
        // `#408` `fail_and_drain` (idempotent no-op if `scheduler::serve` already drained them).
        if let Some(reason) = cuteafd_transport::health::failure_reason() {
            self.pipeline.fail_and_drain_spark_readers(&reason);
        }
    }
}
/// Retirement only marks local state. The joined scheduler samples once after
/// completed graph observation; a lane must never sample while its peer runs.
#[derive(Default)]
struct FirstRequestReconciliation { retired: bool, sampled: bool }
impl FirstRequestReconciliation {
    fn retire(&mut self, successful: bool) { self.retired |= successful; }
    fn completed_boundary(&mut self) -> bool {
        if !self.retired || self.sampled { return false }
        self.sampled = true;
        true
    }
}
impl<'a> Requests<'a> {
    pub fn mark_retired(&mut self, successful: bool) { self.reconciliation.retire(successful); }
    pub fn reconcile_completed(&mut self) {
        if self.reconciliation.completed_boundary() {
            crate::shared::memory_report::reconcile::capture("first_request");
        }
    }
    /// Executes `#408` terminal failure drain across every active Spark RemoteArena Engram
    /// reader so pending RDMA READs are aborted/flushed and `"RemoteArena terminal failure drain
    /// complete"` (`drain_ms=...`) is emitted on terminal scheduler shutdown. Idempotent.
    pub fn fail_and_drain_remote_arenas(&self, reason: &str) {
        self.pipeline.fail_and_drain_spark_readers(reason);
    }

    pub fn engram_host_formulas(&self) -> [(&'static str, u64); 2] {
        let shape = self.pipeline.shape();
        [("v41/engram-prefill", shape.host_resident_bytes() as u64),
         ("v41/engram-decode", shape.decode_host_resident_bytes() as u64)]
    }
    /// Future host consumers: the gather workers' scratch and the row caches,
    /// whose anonymous pages fill as rows are read.
    pub fn engram_host_workspace(&self) -> [(&'static str, u64); 3] {
        let shape = self.pipeline.shape();
        [("v41/engram-prefill-worker", shape.host_workspace_bytes() as u64),
         ("v41/engram-decode-worker", shape.decode_host_workspace_bytes() as u64),
         ("v41/engram-row-cache", self.pipeline.cache_bytes() as u64)]
    }
    #[cfg(test)]
    pub fn new(
        library: &'a NativeLibrary,
        pipeline: EngramPipeline,
        slots: usize,
        pages: [usize; 4],
        cache_budget: usize,
    ) -> Result<Self> {
        Self::new_with_dmabuf(library, pipeline, slots, pages, cache_budget, false)
    }
    pub fn new_with_dmabuf(
        library: &'a NativeLibrary,
        pipeline: EngramPipeline,
        slots: usize,
        pages: [usize; 4],
        cache_budget: usize,
        dmabuf: bool,
    ) -> Result<Self> {
        Ok(Self {
            cache: BackboneCache::new_with_dmabuf(library, slots, pages, cache_budget, dmabuf)?,
            prefix_leases: [None, None],
            pipeline,
            slots: (0..slots).map(|_| None).collect(),
            units: RequestUnits::new(slots),
            image_requests: 0,
            prefetched: Default::default(),
            releases: 0,
            reconciliation: Default::default(),
        })
    }
    #[cfg(test)]
    pub fn new_distributed(
        library: &'a NativeLibrary,
        pipeline: EngramPipeline,
        slots: usize,
        pages: [usize; 4],
        map: crate::families::deepseek_v41::v41_backbone_cache::CachePlacement,
        budgets: [usize; 2],
    ) -> Result<Self> {
        Self::new_distributed_with_dmabuf(library, pipeline, slots, pages, map, budgets, false, None)
    }
    pub(super) fn new_distributed_with_dmabuf(
        library: &'a NativeLibrary,
        pipeline: EngramPipeline,
        slots: usize,
        pages: [usize; 4],
        map: crate::families::deepseek_v41::v41_backbone_cache::CachePlacement,
        budgets: [usize; 2],
        dmabuf: bool,
        staged: Option<StagedSnapshots<'a>>,
    ) -> Result<Self> {
        Ok(Self {
            cache: BackboneCache::new_distributed_with_dmabuf(library, map, slots, pages, budgets, dmabuf, staged)?,
            prefix_leases: [None, None],
            pipeline,
            slots: (0..slots).map(|_| None).collect(),
            units: RequestUnits::new(slots),
            image_requests: 0,
            prefetched: Default::default(),
            releases: 0,
            reconciliation: Default::default(),
        })
    }
    pub fn cache(&self) -> &BackboneCache<'a> {
        &self.cache
    }
    #[cfg(test)]
    pub fn new_replicated(library:&'a NativeLibrary,pipeline:EngramPipeline,slots:usize,
        pages:[usize;4],map:crate::families::deepseek_v41::v41_backbone_cache::CachePlacement,budgets:[usize;2])->Result<Self> {
        Self::new_replicated_with_dmabuf(library, pipeline, slots, pages, map, budgets, false, None)
    }
    pub(super) fn new_replicated_with_dmabuf(library:&'a NativeLibrary,pipeline:EngramPipeline,slots:usize,
        pages:[usize;4],map:crate::families::deepseek_v41::v41_backbone_cache::CachePlacement,budgets:[usize;2], dmabuf: bool,
        staged: Option<StagedSnapshots<'a>>)->Result<Self> {
        Ok(Self { cache:BackboneCache::new_replicated_with_dmabuf(library,map,slots,pages,budgets,dmabuf,staged)?,
            prefix_leases:[None,None],pipeline,slots:(0..slots).map(|_|None).collect(),units:RequestUnits::new(slots),
            image_requests:0, prefetched: Default::default(),releases:0, reconciliation: Default::default() })
    }
    fn request_identity(&self, lease: CacheLease) -> Result<&Request> {
        self.slots.iter().flatten().find(|r| r.lease == lease).context("request history missing")
    }
    /// The request's look-ahead layer-14 gate, while its look-ahead runs.
    pub(super) fn l14_gate(&self, lease: CacheLease) -> Option<std::sync::Arc<std::sync::atomic::AtomicU64>> {
        self.request(lease).ok()?.lookahead.as_ref().map(|ahead| ahead.last_table_gate())
    }
    fn request(&self, lease: CacheLease) -> Result<&Request> {
        self.cache.request_id(lease)?;
        self.slots
            .iter()
            .flatten()
            .find(|r| r.lease == lease)
            .context("request history missing")
    }
    pub fn admit(&mut self, slot: usize, id: u64) -> Result<CacheLease> {
        ensure!(
            slot < self.slots.len() && self.slots[slot].is_none(),
            "request slot occupied"
        );
        let history = self.pipeline.new_history()?;
        let lease = self.cache.begin_request(slot, id)?;
        self.slots[slot] = Some(Request { lease, history, approximate_from: None, prefill: None, images: RequestImages::default(),
            lookahead: None });
        Ok(lease)
    }
    pub fn approximate_from(&self, lease: CacheLease) -> Result<Option<usize>> {
        Ok(self.request(lease)?.approximate_from)
    }
    pub fn set_approximate_from(&mut self, lease: CacheLease, from: Option<usize>) -> Result<()> {
        let slot = lease_slot(&self.slots, lease)?;
        self.slots[slot].as_mut().expect("validated request slot").approximate_from = from;
        Ok(())
    }
    pub fn attach_images(&mut self, lease: CacheLease, images: RequestImages) -> Result<()> {
        let request = self.request(lease)?;
        ensure!(request.history.position() == 0 && self.cache.committed_end(lease)? == 0
            && request.prefill.is_none() && request.images.is_empty(),
            "request images must be attached before prefix restoration or prefill");
        self.image_requests += usize::from(!images.is_empty());
        self.slots.iter_mut().flatten().find(|r| r.lease == lease).unwrap().images = images;
        Ok(())
    }
    pub fn images(&self, lease: CacheLease) -> Result<&RequestImages> { Ok(&self.request(lease)?.images) }
    pub fn install_image_features(&mut self, lease: CacheLease, index: usize, features: Vec<u8>) -> Result<()> {
        ensure!(self.request(lease)?.prefill.is_none(), "image preparation cannot race reserved prefill");
        self.slots.iter_mut().flatten().find(|r| r.lease == lease).unwrap().images.install(index, features)
    }
    fn resolved_masks<'m>(&self, requests: &[RequestTokens<'m>], reserved: bool)
        -> Result<Option<Vec<Option<std::borrow::Cow<'m, [bool]>>>>> {
        if self.image_requests == 0 { return Ok(None); }
        requests.iter().map(|r| {
            let request = self.request(r.lease)?;
            let history = if reserved { request.prefill.as_ref().map_or(&request.history, |p| p.history()) }
                else { &request.history };
            request.images.resolve_mask(history.position(), r.tokens.len(), r.image_mask)
        }).collect::<Result<Vec<_>>>().map(Some)
    }
    /// Read the Engram rows of `prompt` past the request's committed frontier
    /// ahead of its gathers (text prompts; image rows have no table reads).
    /// `units(start)` gives the prompt's prefill units from `start` (absolute
    /// ends) and their pipeline depth.
    pub fn start_lookahead(&mut self, lease: CacheLease, prompt: &[u32],
        units: impl FnOnce(usize) -> Result<cuteafd_loader_io::TableUnitPlan>) -> Result<()> {
        let request = self.request(lease)?;
        if !request.images.is_empty() || request.lookahead.is_some() { return Ok(()); }
        let start = usize::try_from(request.history.position())?;
        if start >= prompt.len() { return Ok(()); }
        let id = self.cache.request_id(lease).unwrap_or(0);
        let handle = self.pipeline.start_lookahead(id, &request.history, &prompt[start..], units(start)?)?;
        self.slots.iter_mut().flatten().find(|r| r.lease == lease).expect("validated request").lookahead = Some(handle);
        Ok(())
    }
    /// The request's prefill is starting: its running call's rows belong to its
    /// demand gathers (a remote table's look-ahead then reads only later calls).
    pub fn lookahead_running(&self, lease: CacheLease) {
        if let Some(ahead) = self.request(lease).ok().and_then(|request| request.lookahead.as_ref()) { ahead.running(); }
    }
    /// The shared scheduler's `Backend::prefetch_decode` input is native history
    /// before the anchor, then anchor + shaped drafts. The hint has no lease or
    /// publication rights. Demand gathers retain ownership of exact history.
    /// Callers exclude image spans before batching because hints have no barrier mask.
    pub(super) fn prefetch_decode(&self, lane: usize, lane_rows: usize, members: &[(&[u32], &[u32])]) {
        if let Err(error) = self.submit_decode_hints(lane, lane_rows, members) {
            tracing::debug!(%error, "Engram draft look-ahead skipped");
        }
    }
    /// The map check needs to distinguish successful bounded submissions from skipped hints.
    pub(super) fn submit_decode_hints(&self, lane: usize, lane_rows: usize, members: &[(&[u32], &[u32])]) -> Result<usize> {
        let hints = decode_hint_members(members, lane_rows, self.pipeline.decode_hint_tokens());
        if hints.is_empty() { return Ok(0); }
        self.pipeline.prefetch_decode(lane, &hints)?;
        Ok(hints.iter().map(|(_, rows)| rows.len()).sum())
    }
    /// Before `lease`'s encoder call: cancel encoder prefetch waves other
    /// prompts hold (their I/O only; they prefetch again at their next call).
    /// Returns how many were cancelled.
    pub fn cancel_foreign_prefetch(&mut self, lease: CacheLease) -> usize {
        self.prefetched.cancel_others(&lease)
    }
    pub fn release(&mut self, lease: CacheLease) -> Result<()> {
        self.prefetched.cancel_owner(&lease);
        if self.cache.request_id(lease).is_ok() { self.cache.ensure_releasable(lease)?; }
        let slot = self
            .slots
            .iter()
            .position(|r| r.as_ref().is_some_and(|r| r.lease == lease))
            .context("request already released")?;
        // Revoke the history owner even if device-cache cleanup fails.
        if !self.slots[slot].as_ref().unwrap().images.is_empty() { self.image_requests -= 1; }
        self.slots[slot] = None;
        self.releases += 1;
        let units = self.units.take(slot);
        // Cache failure invalidation may already have revoked its root lease.
        if self.cache.request_id(lease).is_ok() {
            if let Err(error) = self.cache.release(&[lease]) {
                // A failed cleanup may leave consumers of these pages queued: never hand them out
                // again.
                tracing::error!(%error, units = units.len(), "request cleanup failed; its units stay held");
                std::mem::forget(units);
                return Err(error);
            }
        }
        self.units.retire(units);
        Ok(())
    }
    /// Moves whenever a request is released.
    pub fn release_epoch(&self) -> u64 { self.releases }
    pub fn release_if_present(&mut self, lease: CacheLease) -> Result<()> {
        if self.slots.iter().flatten().any(|r| r.lease == lease) { self.release(lease)?; }
        Ok(())
    }
    /// The prefix engine owns every request's source pages (call before admission).
    pub fn use_engine_pages(&mut self) -> Result<()> {
        self.cache.use_engine_pages()
    }
    /// Bind prefix-engine `units` (512 tokens each; their physical pages per source are
    /// `pages[i]`) to a fresh or growing request, with `rows[i]` forked rows initialized. The
    /// request owns these unit references until it is released.
    pub fn bind_units(&mut self, lease: CacheLease, units: Vec<u32>, pages: [&[u32]; 4], rows: [usize; 4]) -> Result<()> {
        self.request(lease)?;
        ensure!(units.starts_with(&self.units.live[lease_slot(&self.slots, lease)?]), "unit binding rewrites a request's units");
        self.cache.bind_sources(lease, pages, rows)?;
        let slot = lease_slot(&self.slots, lease)?;
        self.units.live[slot] = units;
        Ok(())
    }
    /// A request's committed Engram position and compressed lookback (chronological).
    pub fn engram_lookback(&self, lease: CacheLease) -> Result<(u64, Vec<Option<u32>>)> {
        let request = self.request(lease)?;
        Ok((request.history.position(), request.history.lookback()))
    }
    /// Whether a snapshot copy of this bank is queued on capture lane `lane`.
    pub fn mark_pending(&self, lane: usize) -> bool {
        self.prefix_leases.get(lane).is_some_and(Option::is_some)
    }
    /// Units a request's sources are bound to.
    pub fn units(&self, lease: CacheLease) -> Result<&[u32]> {
        self.request(lease)?;
        Ok(&self.units.live[lease_slot(&self.slots, lease)?])
    }
    /// Host-only detachment: quarantined engine references must never enter released_units.
    pub fn detach_prefix_units(&mut self, lease: CacheLease) {
        if let Ok(slot) = lease_slot(&self.slots, lease) { self.units.detach(slot); }
    }
    pub fn slot_index(&self, lease: CacheLease) -> Result<usize> {
        lease_slot(&self.slots, lease)
    }
    /// Units of released requests, for the prefix engine to unreference (after it drains).
    pub fn take_released_units(&mut self) -> Vec<Vec<u32>> {
        self.units.take_released()
    }
    fn mark_of(&self, request: &Request, backbone: crate::families::deepseek_v41::v41_backbone_cache::BackboneMark)
        -> RequestMark {
        RequestMark { backbone, engram_position: request.history.position(), engram_recent: request.history.lookback() }
    }
    /// Record exactly the initialized target state plus Engram history, never allocator padding.
    pub fn record_state(&mut self, lease: CacheLease, probe: &crate::shared::probe::ProbeRef,
        kind: &str) -> Result<()> {
        let Some(probe) = probe.as_ref().filter(|probe| probe.spec.record_state) else { return Ok(()); };
        use sha2::{Digest, Sha256};
        let request = self.request(lease)?;
        ensure!(request.prefill.is_none() && request.history.position() == self.cache.committed_end(lease)?,
            "diagnostic state has pending or inconsistent history");
        let (backbone, bytes) = self.cache.diagnostic_state(lease)?;
        let meta = self.mark_of(self.request(lease)?, backbone);
        let metadata = serde_json::to_vec(&meta)?;
        let mut hash = Sha256::new();
        hash.update(&metadata);
        hash.update(&bytes);
        probe.state(cuteafd_api::openai::probe::ProbeState {
            kind: kind.to_owned(), end: meta.backbone.end as usize,
            sha256: format!("{:x}", hash.finalize()), bytes: metadata.len() + bytes.len(),
        });
        Ok(())
    }

    /// Copy a complete request's backbone mark into `mark` (synchronously) and describe it.
    pub fn capture_mark(&mut self, lease: CacheLease, mark: cuteafd_ffi::CuteafdDeviceBuffer) -> Result<RequestMark> {
        let request = self.request(lease)?;
        ensure!(request.prefill.is_none() && request.history.position() == self.cache.committed_end(lease)?,
            "request prefix has pending or inconsistent history");
        let backbone = self.cache.capture_mark(lease, mark)?;
        Ok(self.mark_of(self.request(lease)?, backbone))
    }
    /// [`Requests::capture_mark`] queued on capture lane `lane`.
    pub fn queue_mark(&mut self, lane: usize, lease: CacheLease, mark: cuteafd_ffi::CuteafdDeviceBuffer) -> Result<RequestMark> {
        ensure!(self.prefix_leases.get(lane).context("invalid snapshot lane")?.is_none(),
            "request snapshot lane is occupied");
        let request = self.request(lease)?;
        ensure!(request.prefill.is_none() && request.history.position() == self.cache.committed_end(lease)?,
            "request prefix has pending or inconsistent history");
        let backbone = self.cache.queue_mark(lane, lease, mark)?;
        self.prefix_leases[lane] = Some(lease);
        Ok(self.mark_of(self.request_identity(lease)?, backbone))
    }
    pub fn mark_ready(&mut self, lane: usize) -> Result<bool> {
        ensure!(self.prefix_leases.get(lane).is_some_and(Option::is_some), "no request snapshot is pending");
        let ready = self.cache.mark_ready(lane)?;
        if ready { self.prefix_leases[lane] = None; }
        Ok(ready)
    }
    pub fn abort_mark(&mut self, lane: usize) -> Result<()> {
        self.cache.abort_mark(lane)?;
        self.prefix_leases[lane] = None;
        Ok(())
    }
    /// Restore an exact snapshot (`saved`, its bytes in `mark`) into a fresh request whose
    /// sources hold its rows. With `prompt_end`, the restored frontier continues the encoder
    /// over a suffix of at least 128 rows instead (decoder rings start fresh).
    pub fn restore_mark(&mut self, lease: CacheLease, saved: &RequestMark, mark: cuteafd_ffi::CuteafdDeviceBuffer,
        prompt_end: Option<u64>) -> Result<()> {
        let request = self.request(lease)?;
        ensure!(request.history.position() == 0 && request.prefill.is_none()
            && saved.engram_position == saved.backbone.end, "invalid request prefix restore");
        let history = EngramHistory::from_recent(request.history.pad_id(), saved.engram_position, &saved.engram_recent)?;
        let restored = match prompt_end {
            Some(end) => self.cache.restore_encoder_continuation(lease, &saved.backbone, mark, end),
            None => self.cache.restore_mark(lease, &saved.backbone, mark),
        };
        restored?;
        self.slots.iter_mut().flatten().find(|r| r.lease == lease)
            .expect("validated restored request").history = history;
        Ok(())
    }
    /// Roll back a drained prefix admission without revoking its identity.
    /// A cold retry binds its layout again, including after a failed mark restore. The
    /// prefix engine owns the detached units and releases them after this call succeeds.
    pub fn discard_prefix(&mut self, lease: CacheLease) -> Result<()> {
        let slot = lease_slot(&self.slots, lease)?;
        self.prefetched.cancel_owner(&lease);
        self.cache.reset_prefix(lease)?;
        self.units.detach(slot);
        let request = self.slots[slot].as_mut().expect("validated prefix request");
        request.history = self.pipeline.new_history()?;
        if !request.images.is_empty() {
            self.image_requests -= 1;
            request.images = RequestImages::default();
        }
        request.approximate_from = None;
        request.prefill = None;
        request.lookahead = None;
        Ok(())
    }
    fn encoder_history_at(&self, lease: CacheLease, start: usize, prompt: &[u32]) -> Result<EngramHistory> {
        ensure!(start <= prompt.len(), "encoder history position exceeds prompt");
        let recent_start = start.saturating_sub(3);
        let image_mask = self.request(lease)?.images.mask(recent_start as u64, start - recent_start)?
            .map(|m| m.into_iter().map(u8::from).collect::<Vec<_>>());
        self.pipeline.history_at(start as u64, &prompt[recent_start..start], image_mask.as_deref())
    }
    /// A partial hit: sources hold the snapshot's rows through the even-aligned `end`; encoder
    /// windows restart empty at the planned image-safe `start` and Engram history is rebuilt there from the
    /// prompt's native token ids. Returns the replay start.
    pub fn restore_encoder_prefix(&mut self, lease: CacheLease, end: usize, start: usize, prompt: &[u32]) -> Result<usize> {
        let request = self.request(lease)?;
        ensure!(
            request.history.position() == 0 && request.prefill.is_none() && start < end && end <= prompt.len(),
            "invalid encoder history restore"
        );
        let history = self.encoder_history_at(lease, start, prompt)?;
        self.cache.restore_encoder_prefix(lease, end as u64, start as u64, prompt.len() as u64)?;
        self.slots
            .iter_mut()
            .flatten()
            .find(|r| r.lease == lease)
            .expect("validated restored request")
            .history = history;
        Ok(start)
    }
    pub fn validate(&self, batch: &RequestBatch) -> Result<()> {
        ensure!(!batch.finished, "request batch finished");
        self.cache.validate_batch(&batch.cache)?;
        for &lease in &batch.leases {
            ensure!(
                self.request(lease)?.history.position() == self.cache.history_end(lease)?,
                "engram and backbone history differ"
            );
        }
        Ok(())
    }
    pub fn begin_encoder(&mut self, lease: CacheLease, prompt_end: u64) -> Result<()> {
        self.request(lease)?;
        self.cache.begin_encoder(lease, prompt_end)
    }
    pub fn continue_encoder(&mut self, lease: CacheLease, prompt_end: u64) -> Result<()> {
        let request = self.request(lease)?;
        ensure!(
            request.prefill.is_none() && request.history.position() == self.cache.committed_end(lease)?,
            "encoder continuation requires settled history"
        );
        self.prefetched.cancel_owner(&lease);
        self.slots
            .iter_mut()
            .flatten()
            .find(|r| r.lease == lease)
            .expect("validated request")
            .lookahead = None;
        self.cache.continue_encoder(lease, prompt_end)
    }
    pub fn begin_decoder_replay(&mut self, lease: CacheLease) -> Result<u64> {
        ensure!(self.request(lease)?.history.position() == self.cache.committed_end(lease)?,
            "encoder history differs before replay");
        let start = self.cache.begin_decoder_replay(lease)?;
        self.prefetched.cancel_owner(&lease);
        self.slots.iter_mut().flatten().find(|r| r.lease == lease)
            .expect("validated request").prefill = None;
        Ok(start)
    }
    pub fn prepare_replay(&self, work: &[CacheWork]) -> Result<RequestBatch> {
        let cache = self.cache.plan_replay(work)?;
        let rows = cache.positions().len();
        let mut image_mask = vec![0; rows];
        if self.image_requests != 0 {
            let mut offset = 0;
            for (w, chunk) in work.iter().zip(cache.window_chunks(20)?) {
                if let Some(mask) = self.request(w.lease)?.images.mask(chunk.position, chunk.tokens as usize)? {
                    for (dst, src) in image_mask[offset..offset + mask.len()].iter_mut().zip(mask) { *dst = u8::from(src); }
                }
                offset += chunk.tokens as usize;
            }
        }
        let batch = RequestBatch { cache, prepared: Vec::new(), engram: None, leases: work.iter().map(|w| w.lease).collect(),
            tokens: Vec::new(), image_mask, finished: false };
        self.validate(&batch)?;
        Ok(batch)
    }
    /// Start hashes, prefetch and bounded gather as soon as token IDs are known.
    pub fn prepare(&self, requests: &[RequestTokens<'_>]) -> Result<RequestBatch> {
        let work = requests
            .iter()
            .map(|r| {
                Ok(CacheWork {
                    lease: r.lease,
                    tokens: u32::try_from(r.tokens.len())?,
                    kind: r.kind,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let cache = self.cache.plan(&work)?;
        let masks = self.resolved_masks(requests, false)?;
        let mut inputs = Vec::with_capacity(requests.len());
        let mut tokens = Vec::new();
        let mut mask = Vec::new();
        for (i, r) in requests.iter().enumerate() {
            let image_mask = masks.as_ref().map_or(r.image_mask, |m| m[i].as_deref());
            let request = self.request(r.lease)?;
            ensure!(request.prefill.is_none(), "reserved encoder requires reservation preparation");
            let history = &request.history;
            ensure!(
                history.position() == self.cache.history_end(r.lease)?,
                "request histories differ"
            );
            ensure!(
                r.image_mask.is_none_or(|m| m.len() == r.tokens.len()),
                "image mask length differs"
            );
            inputs.push(EngramRequestTokens {
                history,
                token_ids: r.tokens,
                image_mask,
                l14_gate: (r.kind == ExpertV2SourceKind::Prefill).then(|| request.lookahead.as_ref().map(|a| a.last_table_gate())).flatten(),
            });
            tokens.extend_from_slice(r.tokens);
            mask.extend((0..r.tokens.len()).map(|i| u8::from(image_mask.is_some_and(|m| m[i]))));
        }
        let decode = requests.iter().any(|r| r.kind != ExpertV2SourceKind::Prefill);
        let engram = if decode { self.pipeline.prepare_decode(&inputs)? } else { self.pipeline.prepare(&inputs)? };
        Ok(RequestBatch {
            cache,
            prepared: Vec::new(),
            engram: Some(engram),
            leases: requests.iter().map(|r| r.lease).collect(),
            tokens,
            image_mask: mask,
            finished: false,
        })
    }
    fn embedding_features(&self, batch: &RequestBatch) -> Result<Vec<(usize, &[u8])>> {
        self.validate(batch)?;
        let mut features = Vec::new();
        let mut offset = 0;
        for (&lease, chunk) in batch.leases.iter().zip(batch.cache.window_chunks(batch.cache.stage().windows().start)?) {
            let images = &self.request(lease)?.images;
            for i in 0..chunk.tokens as usize {
                if batch.image_mask[offset+i] != 0 {
                    features.push((offset+i, images.row(chunk.position+i as u64)
                        .context("request image embedding not prepared")?));
                }
            }
            offset += chunk.tokens as usize;
        }
        Ok(features)
    }
    /// The token borrow belongs to the owned batch, not the shared request bank.
    pub fn text_embedding_input<'b>(&self, batch: &'b RequestBatch) -> Result<Option<(&'b [u32], Vec<u64>)>> {
        self.validate(batch)?;
        Ok(batch.image_mask.iter().all(|&b| b == 0)
            .then(|| (batch.tokens.as_slice(), batch.cache.positions())))
    }
    /// # Safety
    /// No external writes race embedding or lane buffers. Image rows require
    /// completed features owned by the corresponding admitted request.
    pub unsafe fn begin_input(
        &self,
        batch: &RequestBatch,
        embedding: &mut TargetEmbeddingWave<'_, '_>,
        lane: &mut BackboneLane<'_, '_>,
    ) -> Result<()> {
        self.validate(batch)?;
        let positions = batch.cache.positions();
        let embedded = if batch.image_mask.iter().all(|&b| b == 0) {
            embedding.execute(&batch.tokens, &positions)?
        } else {
            let features = self.embedding_features(batch)?;
            embedding.execute_with_images(&batch.tokens, &positions, &features)?
        };
        unsafe {
            lane.begin_embedded(&embedded)?;
        }
        Ok(())
    }
    /// A prefill unit's input hook: the embedding (text or image rows) written
    /// straight into the lane's layer-0 block planes, the lane prepared at
    /// layer 0 without its query (`BackboneLane::prepare_embedded`); the
    /// embedding's guarded scratch is released once the block's copy joined.
    /// # Safety
    /// As [`Self::begin_input`]; inside the unit's chain scope.
    pub unsafe fn prepare_unit_input(
        &self,
        batch: &RequestBatch,
        embedding: &mut TargetEmbeddingWave<'_, '_>,
        lane: &mut BackboneLane<'_, '_>,
    ) -> Result<()> {
        self.validate(batch)?;
        let positions = batch.cache.positions();
        let features = if batch.image_mask.iter().all(|&b| b == 0) { Vec::new() }
            else { self.embedding_features(batch)? };
        // SAFETY: the block planes are this unit's window, retained through
        // the unit's chain drain.
        let embedded = unsafe { embedding.execute_with_images_into(&batch.tokens, &positions, &features,
            lane.input_planes())? };
        lane.prepare_embedded(&embedded)?;
        embedding.release_scratch()
    }
    /// # Safety
    /// This lane was initialized/advanced for batch and all device producers have
    /// completed. Poll on the CUDA-owning thread. False means I/O is still pending.
    pub unsafe fn poll_engram(
        &self,
        batch: &mut RequestBatch,
        upload: &mut EngramDeviceRows<'_>,
        gate: &mut EngramGate<'_, '_>,
        lane: &mut BackboneLane<'_, '_>,
    ) -> Result<bool> {
        self.validate(batch)?;
        let (pending_layer, positions) = lane.pending_engram()?;
        let layer = cuteafd_core::ENGRAM_LAYERS
            .iter()
            .position(|&l| l as usize == pending_layer)
            .context("prepared layer has no engram")?;
        ensure!(
            positions == batch.cache.positions(),
            "engram lane positions differ"
        );
        let histories = if batch.prepared.is_empty() {
            batch.leases.iter().map(|&l| Ok(&self.request(l)?.history)).collect::<Result<Vec<_>>>()?
        } else {
            batch.prepared.iter().map(|cursor| cursor.history()).collect()
        };
        match upload.poll_wave(&self.pipeline, batch.engram.as_mut().context("decoder replay has no engram work")?, &histories, layer)? {
            EngramUploadPoll::Pending => Ok(false),
            EngramUploadPoll::Cancelled => anyhow::bail!("engram gather cancelled"),
            EngramUploadPoll::Ready(rows) => {
                unsafe {
                    lane.apply_engram(gate, &rows)?;
                }
                upload.release_scratch()?;
                Ok(true)
            }
        }
    }
    /// [`Self::poll_engram`] without applying: the gathered rows for the
    /// caller's cooperative (chain-ordered) gate.
    pub fn poll_engram_rows(&self, batch: &mut RequestBatch, upload: &mut EngramDeviceRows<'_>,
        lane: &BackboneLane<'_, '_>) -> Result<Option<crate::families::deepseek_v41::v41_engram::EngramDeviceView>> {
        self.validate(batch)?;
        let (pending_layer, positions) = lane.pending_engram()?;
        let layer = cuteafd_core::ENGRAM_LAYERS.iter().position(|&l| l as usize == pending_layer)
            .context("prepared layer has no engram")?;
        ensure!(positions == batch.cache.positions(), "engram lane positions differ");
        let histories = if batch.prepared.is_empty() {
            batch.leases.iter().map(|&l| Ok(&self.request(l)?.history)).collect::<Result<Vec<_>>>()?
        } else {
            batch.prepared.iter().map(|cursor| cursor.history()).collect()
        };
        match upload.poll_wave(&self.pipeline, batch.engram.as_mut().context("decoder replay has no engram work")?, &histories, layer)? {
            EngramUploadPoll::Pending => Ok(None),
            EngramUploadPoll::Cancelled => anyhow::bail!("engram gather cancelled"),
            EngramUploadPoll::Ready(rows) => Ok(Some(rows)),
        }
    }
    /// Poll only the I/O gather under the shared request borrow. The returned
    /// lease owns its staging so GPU upload/gating can finish outside that borrow.
    pub fn poll_engram_gather(&self, batch: &mut RequestBatch,
        lane: &BackboneLane<'_, '_>) -> Result<cuteafd_loader_placement::EngramGatherPoll> {
        self.validate(batch)?;
        let (pending_layer, positions) = lane.pending_engram()?;
        let layer = cuteafd_core::ENGRAM_LAYERS
            .iter()
            .position(|&l| l as usize == pending_layer)
            .context("prepared layer has no engram")?;
        ensure!(
            positions == batch.cache.positions(),
            "engram lane positions differ"
        );
        let histories = if batch.prepared.is_empty() {
            batch.leases.iter().map(|&l| Ok(&self.request(l)?.history)).collect::<Result<Vec<_>>>()?
        } else {
            batch.prepared.iter().map(|cursor| cursor.history()).collect()
        };
        self.pipeline.poll(batch.engram.as_mut().context("decoder replay has no engram work")?, &histories, layer)
    }
    /// Poll a future Engram layer before the lane reaches it. Generation and
    /// private preparation-frontier validation are identical to the gate poll.
    pub fn poll_engram_layer(&self, batch: &mut RequestBatch, layer: usize) -> Result<cuteafd_loader_placement::EngramGatherPoll> {
        self.validate(batch)?;
        let histories = if batch.prepared.is_empty() {
            batch.leases.iter().map(|&l| Ok(&self.request(l)?.history)).collect::<Result<Vec<_>>>()?
        } else { batch.prepared.iter().map(|cursor| cursor.history()).collect() };
        self.pipeline.poll(batch.engram.as_mut().context("decoder replay has no engram work")?, &histories, layer)
    }
    pub fn validate_acceptance(&self, batch: &RequestBatch, accepted: &[u32]) -> Result<()> {
        self.validate(batch)?;
        let counts = accepted.iter().map(|&n| n as usize).collect::<Vec<_>>();
        let histories = batch
            .leases
            .iter()
            .map(|&l| Ok(&self.request(l)?.history))
            .collect::<Result<Vec<_>>>()?;
        if let Some(engram) = &batch.engram {
            engram.validate_commit(&histories, &counts)?;
        } else {
            ensure!(batch.cache.stage() == CacheStage::Replay, "missing engram outside decoder replay");
            let chunks = batch.cache.window_chunks(20)?;
            ensure!(accepted.len() == chunks.len() && chunks.iter().zip(accepted).all(|(c, &n)| n <= c.tokens),
                "decoder acceptance exceeds proposal");
        }
        Ok(())
    }
    pub fn abort_cache_commit(&mut self, execution: &mut BackboneExecution<'_, '_>) -> Result<()> {
        execution.abort_cache_commit(&mut self.cache)
    }
    /// Invalidate every participant after a partially applied combined commit.
    pub fn revoke_batch(&mut self, batch: &mut RequestBatch) {
        batch.cancel();
        for &lease in &batch.leases {
            // An inner commit may have already released this participant.
            if self.slots.iter().flatten().any(|r| r.lease == lease) {
                if let Err(cleanup) = self.release(lease) {
                    tracing::error!(%cleanup, "releasing failed combined transaction");
                }
            }
        }
    }
    /// Preflight engram histories before any device commit. Publication failure
    /// revokes participating requests; the enclosing scheduler still owns dSpark.
    pub fn commit(
        &mut self,
        batch: &mut RequestBatch,
        execution: &mut BackboneExecution<'_, '_>,
        accepted: &[u32],
    ) -> Result<()> {
        self.commit_with(batch, accepted, |cache, batch, accepted| {
            execution.commit(cache, batch, accepted)
        })
    }
    pub fn commit_distributed(
        &mut self,
        batch: &mut RequestBatch,
        execution: &mut crate::families::deepseek_v41::v41_backbone_execution::DistributedExecution<'_, '_>,
        accepted: &[u32],
    ) -> Result<()> {
        self.commit_with(batch, accepted, |cache, batch, accepted| {
            execution.finish_cache_commit(cache, batch, accepted)
        })
    }
    pub fn abort_distributed_cache_commit(
        &mut self,
        execution: &mut crate::families::deepseek_v41::v41_backbone_execution::DistributedExecution<'_, '_>,
    ) -> Result<()> {
        execution.abort_cache_commit(&mut self.cache)
    }
    fn commit_with(
        &mut self,
        batch: &mut RequestBatch,
        accepted: &[u32],
        publish: impl FnOnce(
            &mut BackboneCache<'a>,
            &crate::families::deepseek_v41::v41_backbone_cache::CacheBatch,
            &[u32],
        ) -> Result<()>,
    ) -> Result<()> {
        self.validate_acceptance(batch, accepted)?;
        let counts = accepted.iter().map(|&n| n as usize).collect::<Vec<_>>();
        let result = (|| -> Result<()> {
            publish(&mut self.cache, &batch.cache, accepted)?;
            let mut histories = self
                .slots
                .iter_mut()
                .flatten()
                .filter_map(|r| {
                    batch
                        .leases
                        .iter()
                        .position(|&l| l == r.lease)
                        .map(|i| (i, &mut r.history))
                })
                .collect::<Vec<_>>();
            histories.sort_by_key(|(i, _)| *i);
            let mut histories = histories.into_iter().map(|(_, h)| h).collect::<Vec<_>>();
            if let Some(engram) = &mut batch.engram { engram.commit(&mut histories, &counts)?; }
            for request in self.slots.iter_mut().flatten().filter(|r| batch.leases.contains(&r.lease)) {
                if request.lookahead.as_ref().is_some_and(|ahead| !ahead.commit(request.history.position())) {
                    request.lookahead = None;
                }
            }
            Ok(())
        })();
        batch.cancel();
        if let Err(error) = result {
            for &lease in &batch.leases {
                if let Err(cleanup) = self.release(lease) {
                    tracing::error!(%cleanup,"releasing failed request transaction");
                }
            }
            return Err(error);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::deepseek_v41::v41_backbone_execution::CacheProducerWeights;
    #[test]
    fn real_request_prefetch_upload_cancel_and_failed_commit() -> Result<()> {
        let Some(path) = std::env::var_os("CUTEAFD_REQUESTS_LIBRARY") else {
            eprintln!("skip request integration GPU test: CUTEAFD_REQUESTS_LIBRARY unset");
            return Ok(());
        };
        let model = std::path::PathBuf::from(
            std::env::var_os("CUTEAFD_REQUESTS_MODEL").context("CUTEAFD_REQUESTS_MODEL required")?,
        );
        let lib = unsafe { NativeLibrary::load(path)? };
        let catalog =
            cuteafd_loader_placement::read_official_v41_catalog(&model)?;
        let map = cuteafd_loader_io::EngramTokenMap::from_file(&model.join("tokenizer.json"))?;
        let pipeline = unsafe { EngramPipeline::new(&lib, &catalog, map, cuteafd_loader_placement::EngramStagingShape::new(80, 2, 1)?, cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(0))? };
        let mut requests = Requests::new(
            &lib,
            pipeline,
            16,
            [16; 4],
            BackboneCache::device_bytes(16, [16; 4])?,
        )?;
        let leases = (0..16)
            .map(|slot| requests.admit(slot, 700 + slot as u64))
            .collect::<Result<Vec<_>>>()?;
        let tokens = [17, 29, 31, 47, 61];
        let mask = [false, false, true, false, false];
        let input = leases
            .iter()
            .map(|&lease| RequestTokens {
                lease,
                tokens: &tokens,
                image_mask: Some(&mask),
                kind: ExpertV2SourceKind::Prefill,
            })
            .collect::<Vec<_>>();
        let mut batch = requests.prepare(&input)?;
        requests.validate(&batch)?;
        assert_eq!(batch.tokens.len(), 80);
        assert_eq!(
            batch.cache.positions(),
            (0..16).flat_map(|_| 0..5).collect::<Vec<_>>()
        );
        let mut cancelled = requests.prepare(&input)?;
        cancelled.cancel();
        assert!(requests.validate(&cancelled).is_err());
        assert!(cancelled.cache().is_err());
        let mut upload = EngramDeviceRows::new(&lib, 80, EngramDeviceRows::device_bytes(80)?)?;
        for layer in 0..2 {
            let histories = batch
                .leases
                .iter()
                .map(|&l| Ok(&requests.request(l)?.history))
                .collect::<Result<Vec<_>>>()?;
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
            loop {
                match upload.poll_wave(&requests.pipeline, batch.engram.as_mut().context("decoder replay has no engram work")?, &histories, layer)? {
                    EngramUploadPoll::Ready(view) => {
                        assert_eq!(view.rows, 80);
                        assert_eq!(view.layer_index, layer);
                        let mut text_mask = vec![0; 80];
                        lib.copy_d2h_quiescent(&mut text_mask, view.text_mask)?;
                        assert_eq!(
                            text_mask,
                            batch.image_mask.iter().map(|&m| 1 - m).collect::<Vec<_>>()
                        );
                        eprintln!("PASS request batch layer={layer} mapped prefetch/gather/upload and image barriers");
                        break;
                    }
                    EngramUploadPoll::Cancelled => {
                        anyhow::bail!("live batch unexpectedly cancelled")
                    }
                    EngramUploadPoll::Pending => {
                        ensure!(
                            std::time::Instant::now() < deadline,
                            "engram gather timed out"
                        );
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                }
            }
        }
        let weights = CacheProducerWeights::load(
            &lib,
            &catalog,
            CacheProducerWeights::device_bytes(&lib, &catalog)?,
            1024 * 1024,
        )?;
        let mut execution =
            BackboneExecution::new(&weights, 80, BackboneExecution::workspace_bytes(&lib, 80)?)?;
        // Acceptance preflight must preserve a usable batch on invalid counts.
        assert!(requests
            .commit(&mut batch, &mut execution, &[6; 16])
            .is_err());
        requests.validate(&batch)?;
        // An incomplete model pass must not publish engram-only acceptance.
        assert!(requests
            .commit(&mut batch, &mut execution, &[2; 16])
            .is_err());
        assert!(requests.validate(&batch).is_err());
        for &lease in &leases {
            assert!(requests.request(lease).is_err());
        }
        for slot in 0..16 {
            let lease = requests.admit(slot, 700 + slot as u64)?;
            assert_ne!(lease, leases[slot]);
            assert_eq!(requests.request(lease)?.history.position(), 0);
            assert_eq!(requests.cache.committed_end(lease)?, 0);
            requests.release(lease)?;
        }
        let queued = (0..16).map(|slot| requests.admit(slot, 1700 + slot as u64))
            .collect::<Result<Vec<_>>>()?;
        for &lease in &queued { requests.begin_encoder(lease, 10)?; }
        let input = queued.iter().map(|&lease| RequestTokens { lease, tokens: &tokens,
            image_mask: Some(&mask), kind: ExpertV2SourceKind::Prefill }).collect::<Vec<_>>();
        let mut first = requests.reserve_encoder(&input)?;
        let mut second = requests.reserve_encoder(&input)?;
        assert!(requests.reserve_encoder(&input).is_err());
        assert!(requests.prepare(&input).is_err());
        let map = cuteafd_loader_io::EngramTokenMap::from_file(&model.join("tokenizer.json"))?;
        let all_tokens = tokens.repeat(2);
        let all_mask = mask.repeat(2);
        for (i, &lease) in queued.iter().enumerate() {
            let live = requests.request(lease)?;
            assert_eq!(live.history.position(), 0);
            assert_eq!(live.prefill.as_ref().unwrap().history().position(), 10);
            assert_eq!(requests.cache.encoder_prepared_end(lease)?, 10);
            let full = map.prepare_batch(&live.history, 0, &all_tokens, Some(&all_mask), 10)?;
            assert_eq!(first.engram.as_ref().unwrap().batches()[i].hashes(), &full.hashes()[..5]);
            assert_eq!(second.engram.as_ref().unwrap().batches()[i].hashes(), &full.hashes()[5..]);
        }
        for batch in [&mut first, &mut second] {
            requests.validate(batch)?;
            for layer in 0..2 {
                let histories = batch.prepared.iter().map(|p| p.history()).collect::<Vec<_>>();
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
                loop {
                    match upload.poll_wave(&requests.pipeline, batch.engram.as_mut().unwrap(), &histories, layer)? {
                        EngramUploadPoll::Ready(view) => { assert_eq!(view.rows, 80); break; }
                        EngramUploadPoll::Cancelled => anyhow::bail!("reserved gather cancelled"),
                        EngramUploadPoll::Pending => {
                            ensure!(std::time::Instant::now() < deadline, "reserved gather timed out");
                            std::thread::sleep(std::time::Duration::from_millis(1));
                        }
                    }
                }
            }
        }
        assert!(requests.validate_acceptance(&second, &[5; 16]).is_err());
        for &lease in &queued { requests.release(lease)?; }
        assert!(requests.validate(&first).is_err());
        assert!(requests.validate(&second).is_err());
        first.cancel(); second.cancel();
        eprintln!("PASS reserved Engram requests: 16 admissions, two chunks, exact hashes/image barriers, mapped I/O, extent rejection and release");
        eprintln!("PASS 16 request owners: cancelled batch rejected; incomplete commit revoked cache/engram admission; fresh generations recovered");
        Ok(())
    }
}

#[cfg(test)]
mod image_tests;


#[cfg(test)]
mod reconciliation_tests {
    use super::FirstRequestReconciliation;
    #[test]
    fn retirement_marks_only_and_joined_boundary_samples_once() {
        let mut state = FirstRequestReconciliation::default();
        assert!(!state.completed_boundary());
        state.retire(false);
        assert!(!state.completed_boundary());
        state.retire(true);
        assert!(!state.sampled, "retirement inside a live lane must not sample");
        assert!(state.completed_boundary());
        state.retire(true);
        assert!(!state.completed_boundary());
    }
}
