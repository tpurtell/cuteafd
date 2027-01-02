//! DeepSeek V4.1 as a prefix-cache family (`cuteafd_engine::prefix`).
//!
//! **Pages.** One engine page is a 512-token unit: one page (256 source rows) of each ratio-two
//! source (layers 2, 8, 14) and two pages of the ratio-one source (layer 20), 5 x 91,136 B =
//! 455,680 B (~890 B/token). A request's units are allocated for its whole declared lifetime at
//! admission (V4.1 admits by declared lifetime) and bound to every source's page table, so the
//! decode path never allocates; a restore shares the snapshot's full units and copies its
//! partial tail unit once (one eager copy per restore and per capture, PLAN decision 4).
//!
//! **Mark.** Arena slots hold the positional state: every window's ring rows and each source's
//! odd-frontier carry (`BackboneMark::BYTES`, 2,720,064 B, on the prefix-copy device) and, with
//! dSpark, the three drafter rings (`DRAFT_MARK_BYTES`, 202,752 B, on the drafter's
//! device): one combined mark per snapshot, so a restored request drafts warm (MiMo
//! precedent). [`V41Meta`] describes it as plain data: window spans, the frontier, the Engram
//! lookback and the drafter's frontier.
//!
//! **Exact ancestors, bounded partial replay** (`ReuseRule::V41`). A retained frontier that
//! is a prefix of the prompt restores its mark byte-exactly. Partial divergence follows
//! DeepSeek's official Encoder SWA Bounded Replay: reuse global KV, restart encoder windows
//! empty 128 tokens before the aligned common frontier, rounding before any overlapping image.
//! The plan passes that single replay start through to the encoder and Engram restore; image
//! features from there are re-encoded consistently. Approximation is scoped to the request's
//! taint row (the replay's `source_end`), which follows it into later captures: pages before it
//! are exact, and a later partial restore that shares only those pages is
//! exact. Restoring a tainted mark is byte-exact to the capture, not to cold prefill.
//! Ranking minimizes rows left to prefill or replay; an exact ancestor wins a tie. With the host
//! tier on, a retained entry's host-only mark is pinned while the entry lives; an entry without a
//! mark replays from its own pages.
//! An ancestor followed by a suffix of at least 128 tokens resumes as an
//! encoder continuation (encoder rings and carry restored, decoder rings rebuilt by the suffix's
//! final replay, which covers the whole decoder window).
//!
//! **Copy stream.** Captures, restores and tail copies run on the backbone's private prefix
//! stream ([`BackboneCache::prefix_drain`]), not on `shared::prefix::PrefixCopies`. That is safe
//! by ownership rather than by a reader fence: a capture reads only a committed request's
//! private ring/carry slots and its committed (immutable) source rows, a restore and a tail copy
//! write only a fresh placement's private slots and freshly forked pages that no kernel reads
//! until the restore drains, and the engine drains before it releases or stores anything
//! (`tests::prefix_stream_reads_only_committed_private_state` checks the argument's source;
//! moving onto the shared copy stream is #1882).
use super::*;
use super::scores::RetainedScores;
use crate::families::deepseek_v41::v41_backbone_cache::{BackboneMark, CacheLease, UNIT_BYTES, UNIT_TOKENS};
use crate::families::deepseek_v41::v41_requests::{RequestImages, RequestMark};
use crate::shared::qwen::scheduler::Prompt;
use crate::shared::memory::Tag;
use crate::shared::memory::device::{Allocation, Device};
use crate::shared::prefix::{cuda_copy::range, HostCopyEngine};
use cuteafd_engine::prefix::{
    After, BoxError, CaptureTicket, Captured, Eviction, FamilyLayout, Mark, MarkSlot, MarkStore,
    PrefixCache, PrefixConfig, PrefixError, PrefixFamily, RestoreCandidate, RestoreContext, RestorePlan, ReuseRule, TailCopy,
};
use cuteafd_hostcache::copy::DeviceRange;
use serde::{Deserialize, Serialize};
use std::cell::{Cell, RefCell};
pub use cuteafd_engine::media::MediaSpan;
/// A prompt's media-keyed token copy for the radix and its image spans (engine `MediaKeys`).
pub type ImageKeys = cuteafd_engine::media::MediaKeys;
pub use cuteafd_engine::prefix::SnapshotKind;

/// A V4.1 snapshot's metadata: what its mark's bytes mean. Plain, serializable data.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct V41Meta {
    pub request: RequestMark,
    /// The drafter rings' frontier, when the mark carries them.
    pub draft_end: Option<u64>,
}

/// One admitted request's place in the cache: its units and its lease.
pub struct V41Placement {
    pub units: Vec<u32>,
    pub lease: CacheLease,
    /// Draft request identity when dSpark runs.
    pub draft: Option<u64>,
    /// Tokens the placement holds committed state for (the commit point).
    pub len: usize,
    /// The restore plan that produced this placement, if any.
    pub plan: Option<RestorePlan>,
}

/// The family's device side, borrowing the request bank and the drafter for one call.
pub struct V41Prefix<'r, 'a, 'w, C: DraftChain<'a>> {
    requests: RefCell<&'r mut Requests<'a>>,
    draft: RefCell<Option<&'r mut DraftRuntime<'w, 'a, C>>>,
    arena: &'r Arenas<'a>,
    units: usize,
    /// Capture lane of the next queued capture (`queue_capture`'s ticket is the lane).
    lane: Cell<usize>,
    /// Optional planner mapping a restored committed source frontier (`<= plan.target_end`) to
    /// the first prefill segment target (`<= plan.target_end`), so `restore_with` configures CED
    /// encoder/replay phase targets for the first intermediate snapshot point.
    first_target: Option<&'r dyn Fn(usize) -> usize>,
}

/// The mark arenas, allocated before serving: target marks on the backbone's prefix-copy
/// device, draft marks on the drafter's.
pub struct Arenas<'a> {
    target: Option<std::rc::Rc<Allocation<'a>>>,
    draft: Option<std::rc::Rc<Allocation<'a>>>,
    slots: usize,
    /// What the marks and pages hold: snapshots of other weights never restore here.
    identity: cuteafd_core::PrefixIdentity,
}

impl<'a> Arenas<'a> {
    pub fn new(target: Device<'a>, draft: Option<Device<'a>>, slots: usize) -> Result<Self> {
        let _scope = cuteafd_ffi::memory_ledger::scope("prefix/snapshot");
        let target = if slots > 0 {
            let target_logical = slots
                .checked_mul(BackboneMark::BYTES)
                .context("V4.1 target mark size overflow")?;
            Some(std::rc::Rc::new(Allocation::dmabuf_exportable(
                target,
                target_logical,
                Tag::prefix("v41/prefix-snapshots"),
            )?))
        } else {
            None
        };
        let draft = match draft {
            Some(device) if slots > 0 => {
                let draft_logical = slots
                    .checked_mul(super::speculative::DRAFT_MARK_BYTES)
                    .context("V4.1 draft mark size overflow")?;
                Some(std::rc::Rc::new(Allocation::dmabuf_exportable(
                    device,
                    draft_logical,
                    Tag::prefix("v41/prefix-snapshots"),
                )?))
            }
            _ => None,
        };
        Ok(Self { target, draft, slots, identity: cuteafd_core::PrefixIdentity::NATIVE })
    }
    /// No marks (component fixtures).
    #[cfg(test)]
    pub fn empty() -> Self {
        Self { target: None, draft: None, slots: 0, identity: cuteafd_core::PrefixIdentity::NATIVE }
    }
    pub fn identity(&self) -> cuteafd_core::PrefixIdentity { self.identity }
    /// Name the second checkpoint whose Engram tables shaped the cached states.
    pub fn with_engram_source(mut self, source: Option<&cuteafd_loader_placement::plan::checkpoint::Companion>) -> Self {
        self.identity = self.identity.with_companion(source.map(|source| source.digest()));
        self
    }
    /// Draft marks allocated after admission placed the drafter (two-RTX
    /// dSpark loads after the solve, so its marks are admitted, not sampled).
    pub fn with_draft(mut self, draft: Device<'a>) -> Result<Self> {
        ensure!(self.draft.is_none(), "draft mark arena already allocated");
        if self.slots > 0 {
            let _scope = cuteafd_ffi::memory_ledger::scope("prefix/snapshot");
            let draft_logical = self
                .slots
                .checked_mul(super::speculative::DRAFT_MARK_BYTES)
                .context("V4.1 draft mark size overflow")?;
            self.draft = Some(std::rc::Rc::new(Allocation::dmabuf_exportable(
                draft,
                draft_logical,
                Tag::prefix("v41/prefix-snapshots"),
            )?));
        }
        Ok(self)
    }
    pub fn draft_mark_bytes(slots: usize) -> Result<usize> {
        if slots == 0 {
            return Ok(0);
        }
        let logical = slots
            .checked_mul(super::speculative::DRAFT_MARK_BYTES)
            .context("V4.1 draft mark size overflow")?;
        crate::shared::memory::dmabuf_raw_bytes(logical)
            .context("V4.1 draft mark dma-buf size overflow")
    }
    pub fn device_bytes(slots: usize, draft: bool) -> Result<usize> {
        if slots == 0 {
            return Ok(0);
        }
        let target_logical = slots
            .checked_mul(BackboneMark::BYTES)
            .context("V4.1 target mark size overflow")?;
        let target = crate::shared::memory::dmabuf_raw_bytes(target_logical)
            .context("V4.1 target mark dma-buf size overflow")?;
        let draft_bytes = if draft { Self::draft_mark_bytes(slots)? } else { 0 };
        target.checked_add(draft_bytes).context("V4.1 prefix arena size overflow")
    }
    fn target(&self, slot: MarkSlot) -> Result<cuteafd_ffi::CuteafdDeviceBuffer> {
        let arena = self.target.as_ref().context("no prefix mark arena")?;
        ensure!((slot.0 as usize) < self.slots, "mark slot {} of {}", slot.0, self.slots);
        Ok(view(arena.buffer, slot.0 as usize * BackboneMark::BYTES, BackboneMark::BYTES))
    }
    fn draft(&self, slot: MarkSlot) -> Result<Option<cuteafd_ffi::CuteafdDeviceBuffer>> {
        Ok(match &self.draft {
            Some(arena) => {
                ensure!((slot.0 as usize) < self.slots, "mark slot {} of {}", slot.0, self.slots);
                Some(view(arena.buffer, slot.0 as usize * super::speculative::DRAFT_MARK_BYTES, super::speculative::DRAFT_MARK_BYTES))
            }
            None => None,
        })
    }
    pub fn slots(&self) -> usize { self.slots }
    /// Mark slots for the launch: the shared `MarkRule` (`--prefix-cache-mark-mib`, host tier)
    /// over one complete mark, as the planner reserves them.
    pub fn slots_for(args: &crate::cli::NativeServeArgs) -> usize {
        let host_total = cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()
            .map_or(u64::MAX, |(total, _)| total);
        let geom = layout(1, args.dspark).host_geometry();
        args.prefix
            .mark_rule_for_host(args.concurrency as usize, geom, host_total)
            .slots(mark_bytes(args.dspark))
    }
    /// Mark slots for the launch after resolving `HOST_CACHE_PLACEMENT`: reserves the host-off
    /// mark slot count (clamped to at least the 2 host-tier staging slots) whenever
    /// `HOST_CACHE_PLACEMENT=auto` promoted to `Spark` (or fell back to `Off`) so live fallback to
    /// `Off` keeps full host-off GPU prefix retention while tiny `PREFIX_CACHE_MARK_MIB` budgets
    /// (`<= 5` MiB) never drop below the 2 staging slots charged by admission and needed by the
    /// active Spark host tier.
    pub fn slots_for_decision(
        args: &crate::cli::NativeServeArgs,
        decision: &cuteafd_core::remote_arena::HostCachePlacementDecision,
    ) -> usize {
        let host_total = cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()
            .map_or(u64::MAX, |(total, _)| total);
        let geom = layout(1, args.dspark).host_geometry();
        let rule = args.prefix.mark_rule_for_host(args.concurrency as usize, geom, host_total);
        cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::prefix_mark_slots_for_decision(
            rule.lanes as u64,
            rule.entries as u64,
            mark_bytes(args.dspark) as u64,
            rule.budget_bytes,
            rule.host,
            decision,
        ) as usize
    }
    pub fn owners(&self) -> Vec<std::rc::Rc<Allocation<'a>>> {
        self.target.iter().chain(&self.draft).cloned().collect()
    }
}

fn view(buffer: cuteafd_ffi::CuteafdDeviceBuffer, offset: usize, bytes: usize) -> cuteafd_ffi::CuteafdDeviceBuffer {
    debug_assert!(offset + bytes <= buffer.bytes);
    cuteafd_ffi::CuteafdDeviceBuffer { ptr: unsafe { buffer.ptr.cast::<u8>().add(offset).cast() }, bytes, ..buffer }
}

fn boxed(error: anyhow::Error) -> BoxError {
    format!("{error:#}").into()
}

/// One snapshot's mark bytes: the backbone mark plus, with dSpark, the drafter rings.
pub fn mark_bytes(draft: bool) -> usize {
    BackboneMark::BYTES + if draft { super::speculative::DRAFT_MARK_BYTES } else { 0 }
}

/// V4.1 geometry: exact ancestor marks and vendor-specified bounded partial replay.
pub fn layout(units: usize, draft: bool) -> FamilyLayout {
    FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
        page_rows: UNIT_TOKENS,
        pages: units,
        page_bytes: UNIT_BYTES,
        mark_bytes: mark_bytes(draft),
        draft_bytes: 0,
        rule: ReuseRule::V41,
        mark_store: MarkStore::Arena,
        page_owners: cuteafd_engine::prefix::PageOwners::Uniform, draft_page_bytes: 0,
    }
}

/// Preserve exact ancestor marks; partial hits reuse global KV and rebuild encoder SWA.
/// Both frontiers must be outside images. Align again after media rounding because an
/// image may start on an odd token, but ratio-two sources require complete groups.
pub fn plan(hit: RestoreCandidate<'_>) -> RestorePlan {
    RestorePlan::under(ReuseRule::V41, hit)
}

impl<'r, 'a, 'w, C: DraftChain<'a>> V41Prefix<'r, 'a, 'w, C> {
    pub fn new(requests: &'r mut Requests<'a>, draft: Option<&'r mut DraftRuntime<'w, 'a, C>>, arena: &'r Arenas<'a>)
        -> Self {
        Self::with_first_target(requests, draft, arena, None)
    }
    pub fn with_first_target(
        requests: &'r mut Requests<'a>,
        draft: Option<&'r mut DraftRuntime<'w, 'a, C>>,
        arena: &'r Arenas<'a>,
        first_target: Option<&'r dyn Fn(usize) -> usize>,
    ) -> Self {
        let units = requests.cache().unit_capacity();
        Self {
            requests: RefCell::new(requests),
            draft: RefCell::new(draft),
            arena,
            units,
            lane: Cell::new(0),
            first_target,
        }
    }
    /// Retention misses are advisory, but a failed drain or rollback must
    /// stop the scheduler before releasing any request bound to this bank.
    fn prefix_result<T>(&self, result: Result<T, PrefixError>) -> Result<T> {
        let library = self.requests.borrow().cache().prefix_library();
        let result = result.map_err(|error| {
            if error.requires_quarantine() {
                anyhow::Error::new(error).context(crate::shared::serve::lanes::UnprovenDrain)
            } else {
                error.into()
            }
        });
        crate::shared::serve::lanes::check_drain(library, result)
    }
    /// Capture lane for the next queued capture.
    pub fn on_lane(&self, lane: usize) -> &Self {
        self.lane.set(lane);
        self
    }
    fn bind_units(&self, placement: &V41Placement, rows: usize) -> Result<()> {
        let mut requests = self.requests.borrow_mut();
        let pages = requests.cache().unit_pages(&placement.units);
        let rows = requests.cache().source_rows(rows);
        let pages = [&pages[0][..], &pages[1][..], &pages[2][..], &pages[3][..]];
        requests.bind_units(placement.lease, placement.units.clone(), pages, rows)
    }
}

impl<'a, C: DraftChain<'a>> PrefixFamily<V41Meta> for V41Prefix<'_, 'a, '_, C> {
    type Placement = V41Placement;

    fn layout(&self) -> FamilyLayout {
        layout(self.units, self.arena.draft.is_some())
    }
    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        let layout = self.layout();
        cuteafd_engine::prefix::FamilyKvTierSpec::unsupported(
            "deepseek_v41",
            cuteafd_engine::prefix::KvTierPageKind::CompressedMlaHybrid,
            false,
            layout.mark_bytes > 0,
            layout.page_owners == cuteafd_engine::prefix::PageOwners::Parity,
            layout.draft_bytes > 0 || layout.draft_page_bytes > 0,
            "deepseek_v41 uses the custom V4.1 native scheduler with positional SWA/Engram/draft marks, V41Meta, and peer FP4 replicas (use HOST_CACHE_PLACEMENT=spark for retained prefix cache; #1521)",
        )
    }
    fn eviction(&self) -> Eviction {
        Eviction::FreesPages
    }
    fn approximate_from(&self, placement: &V41Placement) -> Result<Option<usize>, BoxError> {
        self.requests.borrow().approximate_from(placement.lease).map_err(boxed)
    }
    fn plan_restore(&self, hit: RestoreCandidate<'_>) -> RestorePlan { plan(hit) }
    fn record_format(&self) -> cuteafd_core::PrefixIdentity { self.arena.identity() }
    fn capture_meta(&self, placement: &V41Placement, len: usize) -> Result<V41Meta, BoxError> {
        let requests = self.requests.borrow();
        let backbone = requests.cache().mark_meta(placement.lease).map_err(boxed)?;
        if backbone.end as usize != len {
            return Err(format!("V4.1 captures its committed frontier only ({} != {len})", backbone.end).into());
        }
        let (position, recent) = requests.engram_lookback(placement.lease).map_err(boxed)?;
        let draft_end = match (placement.draft, self.draft.borrow().as_ref()) {
            (Some(id), Some(draft)) => Some(draft.committed_end(id).map_err(boxed)?),
            _ => None,
        };
        Ok(V41Meta { request: RequestMark { backbone, engram_position: position, engram_recent: recent }, draft_end })
    }
    fn bind(&self, placement: &mut V41Placement) -> Result<(), BoxError> {
        self.bind_units(placement, 0).map_err(boxed)
    }
    fn quarantine(&self, placement: &mut V41Placement) {
        self.requests.borrow_mut().detach_prefix_units(placement.lease);
    }
    fn placement_slot(&self, placement: &V41Placement) -> Option<usize> {
        self.requests.borrow().slot_index(placement.lease).ok()
    }
    fn discard(&self, placement: &mut V41Placement) -> Result<(), BoxError> {
        // Also prove draft ring writes drained before resetting either request owner.
        self.drain_rollback()?;
        self.requests.borrow_mut().discard_prefix(placement.lease).map_err(boxed)?;
        if let (Some(id), Some(draft)) = (placement.draft, self.draft.borrow_mut().as_deref_mut()) {
            draft.release(id).map_err(boxed)?;
            draft.admit(id).map_err(boxed)?;
        }
        placement.len = 0;
        placement.plan = None;
        Ok(())
    }
    fn restore_with(&self, mark: Option<&Mark>, saved: Option<&V41Meta>, placement: &mut V41Placement,
        plan: &RestorePlan, context: &RestoreContext<'_>) -> Result<(), BoxError> {
        // Install barriers before restoring the Engram cursor. A hit may skip
        // every encoder job, or start replay just after the last image.
        if !context.media.is_empty() {
            let images = RequestImages::from_media(context.media).map_err(boxed)?;
            self.requests.borrow_mut().attach_images(placement.lease, images).map_err(boxed)?;
        }
        self.bind_units(placement, plan.lag.source_end).map_err(boxed)?;
        let mut requests = self.requests.borrow_mut();
        let restored_end = if plan.restores_mark() { plan.snapshot_end } else { plan.lag.source_end };
        let segment_end = self
            .first_target
            .map_or(plan.target_end, |select| select(restored_end))
            .clamp(restored_end, plan.target_end);
        if plan.restores_mark() {
            let (Some(Mark::Slot(slot)), Some(saved)) = (mark, saved) else {
                return Err("a V4.1 ancestor restore needs its arena mark and metadata".into());
            };
            // The forked rows through the snapshot's frontier are initialized in the bound pages.
            // Tail copies of forked units were enqueued on the prefix stream; restores below read
            // the pages only through later kernels on the same stream or after its drain.
            let continuation = (segment_end - plan.snapshot_end >= 128).then_some(segment_end as u64);
            let target = self.arena.target(*slot).map_err(boxed)?;
            requests.restore_mark(placement.lease, &saved.request, target, continuation).map_err(boxed)?;
            if continuation.is_none() {
                let mut draft = self.draft.borrow_mut();
                match (placement.draft, draft.as_deref_mut(), saved.draft_end, self.arena.draft(*slot).map_err(boxed)?) {
                    (Some(id), Some(draft), Some(end), Some(ring)) => draft.restore_mark(id, end, ring).map_err(boxed)?,
                    (None, None, None, _) | (None, None, _, None) => {}
                    _ => return Err("retained execution mode differs".into()),
                }
            }
            placement.len = plan.snapshot_end;
        } else {
            requests.restore_encoder_prefix(placement.lease, plan.lag.source_end,
                plan.lag.replay_start, &context.native_tokens[..segment_end]).map_err(boxed)?;
            placement.len = plan.lag.replay_start;
        }
        requests.set_approximate_from(placement.lease, context.approximate_from).map_err(boxed)?;
        tracing::info!(fidelity = ?plan.fidelity, source_end = plan.lag.source_end,
            replay_start = plan.lag.replay_start, approximate_from = ?context.approximate_from, "V4.1 prefix restored");
        placement.plan = Some(*plan);
        Ok(())
    }
    fn pages<'p>(&self, placement: &'p V41Placement) -> &'p [u32] {
        &placement.units
    }
    /// Extends every source's page table (the slot keeps its committed rows); runs at a drained
    /// boundary, so no append is pending on the slot.
    fn extend_pages(&self, placement: &mut V41Placement, units: &[u32]) -> Result<(), BoxError> {
        let committed = self.requests.borrow().cache().committed_end(placement.lease).map_err(boxed)? as usize;
        placement.units.extend_from_slice(units);
        if let Err(error) = self.bind_units(placement, committed) {
            placement.units.truncate(placement.units.len() - units.len());
            return Err(boxed(error));
        }
        Ok(())
    }
    fn commit_point(&self, placement: &V41Placement) -> usize {
        placement.len
    }
    fn capture(&self, slot: MarkSlot, placement: &V41Placement, len: usize) -> Result<(), BoxError> {
        let target = self.arena.target(slot).map_err(boxed)?;
        let saved = self.requests.borrow_mut().capture_mark(placement.lease, target).map_err(boxed)?;
        if saved.backbone.end as usize != len {
            return Err("V4.1 captures its committed frontier only".into());
        }
        if let (Some(id), Some(draft), Some(ring)) = (placement.draft, self.draft.borrow_mut().as_deref_mut(),
            self.arena.draft(slot).map_err(boxed)?) {
            draft.capture_mark(id, len as u64, ring).map_err(boxed)?;
        }
        Ok(())
    }
    fn queue_capture(&self, slot: MarkSlot, placement: &V41Placement, len: usize, tail: Option<TailCopy>)
        -> Result<Option<CaptureTicket>, BoxError> {
        let lane = self.lane.get();
        // The tail copy runs on the prefix stream; `queue_mark` orders the lane's copies after
        // it on the device.
        if let Some(tail) = tail { self.copy_rows(tail)?; }
        let target = self.arena.target(slot).map_err(boxed)?;
        let saved = self.requests.borrow_mut().queue_mark(lane, placement.lease, target).map_err(boxed)?;
        if saved.backbone.end as usize != len {
            let _ = self.requests.borrow_mut().abort_mark(lane);
            return Err("V4.1 captures its committed frontier only".into());
        }
        if let (Some(id), Some(draft), Some(ring)) = (placement.draft, self.draft.borrow_mut().as_deref_mut(),
            self.arena.draft(slot).map_err(boxed)?) {
            if let Err(error) = draft.queue_mark(lane, id, len as u64, ring) {
                let _ = self.requests.borrow_mut().abort_mark(lane);
                return Err(boxed(error));
            }
        }
        Ok(Some(CaptureTicket(lane as u32)))
    }
    fn capture_ready(&self, ticket: CaptureTicket) -> Result<bool, BoxError> {
        let lane = ticket.0 as usize;
        let mut requests = self.requests.borrow_mut();
        let mut draft = self.draft.borrow_mut();
        // Poll both before publishing: a capture is complete only when target and drafter
        // copies both landed.
        let target = if requests.mark_pending(lane) { requests.mark_ready(lane).map_err(boxed)? } else { true };
        let rings = match draft.as_deref_mut() {
            Some(draft) if draft.mark_pending(lane) => draft.mark_ready(lane).map_err(boxed)?,
            _ => true,
        };
        Ok(target && rings)
    }
    fn abort_capture(&self, ticket: CaptureTicket) -> Result<(), BoxError> {
        let lane = ticket.0 as usize;
        let target = self.requests.borrow_mut().abort_mark(lane);
        let rings = self.draft.borrow_mut().as_deref_mut().map_or(Ok(()), |draft| draft.abort_mark(lane));
        target.and(rings).map_err(boxed)
    }
    fn host_restored(&self, pages: &[u32]) -> Result<(), BoxError> {
        self.requests.borrow().cache().publish_units(pages).map_err(boxed)
    }
    fn restore(&self, _: Option<MarkSlot>, _: &mut V41Placement, _: usize) -> Result<(), BoxError> {
        Err("V4.1 restores through its restore plan".into())
    }
    fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> {
        let requests = self.requests.borrow();
        requests.cache().copy_unit_rows(copy.from, copy.to, copy.rows).map_err(boxed)?;
        // Replicated layouts mirror the copied tail before any placement reads it.
        requests.cache().publish_units(&[copy.to]).map_err(boxed)
    }
    fn drain(&self) -> Result<(), BoxError> {
        self.requests.borrow().cache().prefix_drain().map_err(boxed)
    }
    fn drain_rollback(&self) -> Result<(), BoxError> {
        let target = self.requests.borrow().cache().prefix_drain();
        let draft = self.draft.borrow().as_deref().map_or(Ok(()), |draft| draft.drain_prefix());
        if let Err(error) = &draft { self.requests.borrow().cache().poison(error); }
        target.and(draft).map_err(boxed)
    }
    fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
        self.requests.borrow().cache().unit_segments(page).into_iter().map(range).collect()
    }
    fn mark_segments(&self, slot: MarkSlot) -> Vec<DeviceRange> {
        let mut segments = Vec::with_capacity(2);
        if let Ok(target) = self.arena.target(slot) { segments.push(range(target)); }
        if let Ok(Some(ring)) = self.arena.draft(slot) { segments.push(range(ring)); }
        segments
    }
}

/// The scheduler's prefix cache: the engine's [`PrefixCache`] with V4.1's metadata, plus the
/// family's arenas and the capture lanes' pending tickets.
pub struct V41Cache<'a> {
    cache: PrefixCache<HostCopyEngine<'a>, V41Meta>,
    arenas: Arenas<'a>,
    pending: [Option<CaptureTicket>; 2],
    capture_session: Option<String>,
}

/// What a V4.1 admission restored: the resume point and, for an exact full-prompt hit, the
/// retained scores of the first token.
pub struct Restored {
    pub source: Option<cuteafd_engine::prefix::Source>,
    pub cached: usize,
    pub scores: Option<RetainedScores>,
    pub plan: Option<RestorePlan>,
}

impl<'a> V41Cache<'a> {
    pub fn new(arenas: Arenas<'a>, config: PrefixConfig,
        host: Option<(cuteafd_hostcache::config::Config, HostCopyEngine<'a>)>, layout: FamilyLayout) -> Result<Self> {
        ensure!(layout.rule == ReuseRule::V41, "V4.1 requires its bounded replay reuse rule");
        let cache = PrefixCache::new(layout, config, host).map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(Self { cache, arenas, pending: [None, None], capture_session: None })
    }
    pub fn arenas(&self) -> &Arenas<'a> { &self.arenas }
    /// A cache that retains nothing (component fixtures).
    #[cfg(test)]
    pub fn disabled() -> Self {
        Self::configured(0)
    }
    /// A cache of `entries` per bank with no arena or host tier (CPU fixtures: nothing is
    /// captured).
    #[cfg(test)]
    pub fn configured(entries: usize) -> Self {
        let config = PrefixConfig { entries, mark_slots: 0, keep_logits: true, min_tokens: 1 };
        Self::new(Arenas::empty(), config, None, layout(1, false))
            .expect("a fixture prefix cache")
    }
    pub fn engine(&self) -> &PrefixCache<HostCopyEngine<'a>, V41Meta> { &self.cache }
    /// Executes `#408` terminal failure drain across every active Spark RemoteArena KV rank
    /// engine when the serving scheduler exits due to a terminal Spark failure. Idempotent.
    pub fn fail_and_drain_remote_arena(&mut self, reason: &str) {
        if let Some(remote) = self.cache.host_engine_mut().and_then(HostCopyEngine::as_remote_mut) {
            if !remote.fail_all_ranks(reason) {
                tracing::warn!(
                    reason,
                    "RemoteArena terminal drain finished with DMA quiescence unproven on at least one rank"
                );
            }
        }
    }
    pub fn family<'r, 'w, C: DraftChain<'a>>(&'r self, requests: &'r mut Requests<'a>,
        draft: Option<&'r mut DraftRuntime<'w, 'a, C>>) -> V41Prefix<'r, 'a, 'w, C> {
        V41Prefix::new(requests, draft, &self.arenas)
    }
    pub fn capture_session(&mut self, session: Option<String>) {
        self.capture_session = session.clone();
        self.cache.capture_session(session);
    }
    pub fn restored_session(&self) -> Option<&str> { self.cache.restored_session() }
    pub fn turn_bank_enabled(&self) -> bool { self.cache.turn_bank_enabled() }
    pub fn host_config(&self) -> Option<&cuteafd_hostcache::config::Config> { self.cache.host_config() }
    pub fn host_metrics(&self) -> Option<cuteafd_hostcache::metrics::Snapshot> { self.cache.serving_stats().host }
    pub fn stats(&self) -> cuteafd_engine::prefix::PrefixStats { self.cache.stats() }
    pub fn serving_stats(&self) -> cuteafd_engine::prefix::PrefixStats { self.cache.serving_stats() }
    pub fn prefill_hold(&mut self) -> Result<()> { self.cache.prefill_hold() }

    /// Unreference released requests' units (after the family drained) and poll the host tier.
    pub fn tick<C: DraftChain<'a>>(&mut self, requests: &mut Requests<'a>, draft: Option<&mut DraftRuntime<'_, 'a, C>>)
        -> Result<()> {
        self.reclaim(requests, draft)?;
        self.cache.tick();
        Ok(())
    }
    /// Return released requests' units to the pool, so [`V41Cache::room`] sees them.
    pub fn reclaim<C: DraftChain<'a>>(&mut self, requests: &mut Requests<'a>, draft: Option<&mut DraftRuntime<'_, 'a, C>>)
        -> Result<()> {
        let released = requests.take_released_units();
        if released.is_empty() { return Ok(()); }
        let family = V41Prefix::new(requests, draft, &self.arenas);
        for units in released {
            family.prefix_result(self.cache.release(&family, &units))?;
        }
        Ok(())
    }

    /// Admit a request leased at `lease` (fresh, its draft request admitted as `draft_id`):
    /// look up the prefill prefix of `prompt`, allocate units for `capacity` tokens
    /// (its reservation: prompt plus a decode chunk), restore. Pool pressure is
    /// `SourcePoolExhausted`; a restore that fails is a miss.
    #[allow(clippy::too_many_arguments)]
    pub fn admit<C: DraftChain<'a>>(&mut self, requests: &mut Requests<'a>, draft: Option<&mut DraftRuntime<'_, 'a, C>>,
        lease: CacheLease, draft_id: Option<u64>, prompt: &Prompt, prefill_end: usize, capacity: usize,
        cold: bool) -> Result<Restored> {
        self.admit_with_target(requests, draft, lease, draft_id, prompt, prefill_end, capacity, cold, None)
    }

    /// [`Self::admit`] with an optional segment-target planner (`first_target(restored_source_end)`)
    /// so restored requests whose prompt has an intermediate snapshot point stop their initial
    /// CED encoder/replay phase at that point instead of the end of the whole prompt.
    #[allow(clippy::too_many_arguments)]
    pub fn admit_with_target<C: DraftChain<'a>>(
        &mut self,
        requests: &mut Requests<'a>,
        mut draft: Option<&mut DraftRuntime<'_, 'a, C>>,
        lease: CacheLease,
        draft_id: Option<u64>,
        prompt: &Prompt,
        prefill_end: usize,
        capacity: usize,
        cold: bool,
        first_target: Option<&dyn Fn(usize) -> usize>,
    ) -> Result<Restored> {
        self.reclaim(requests, draft.as_deref_mut())?;
        let family = V41Prefix::with_first_target(requests, draft, &self.arenas, first_target);
        let build = |units: Vec<u32>| V41Placement { units, lease, draft: draft_id, len: 0, plan: None };
        let cold = cold || !self.cache.enabled();
        let admitted = prompt.admit_prefix(&mut self.cache, &family, prefill_end, capacity, cold, None, build);
        let admitted = match admitted {
            Err(PrefixError::Pages(pages)) => {
                return Err(crate::families::deepseek_v41::v41_compressor::SourcePoolExhausted {
                    work_index: 0, needed: pages.needed, available: pages.free }.into());
            }
            result => family.prefix_result(result)?,
        };
        // Hits attached their spans in restore_with. A cold retry has
        // discarded the failed attempt's state but kept the same lease.
        if admitted.resume == 0 && !prompt.keys.spans().is_empty() {
            requests.attach_images(lease, RequestImages::from_media(prompt.keys.spans())?)?;
        }
        let scores = match &admitted.after {
            Some(after) => {
                let logits = after.logits.as_ref().context("exact prefix has no retained logits")?;
                let bytes = logits.iter().flat_map(|v| v.to_ne_bytes()).collect();
                Some(RetainedScores::new(super::scores::VOCAB, bytes)?)
            }
            None => None,
        };
        let plan = admitted.placement.plan;
        Ok(Restored { cached: admitted.resume, scores, plan, source: admitted.source })
    }

    /// Grow a live request's units to cover `rows` tokens (a decode reservation top-up), at a
    /// drained boundary. `Ok(false)` when the pool cannot supply them now: the request stalls.
    pub fn extend<C: DraftChain<'a>>(&mut self, requests: &mut Requests<'a>, draft: Option<&mut DraftRuntime<'_, 'a, C>>,
        lease: CacheLease, rows: usize) -> Result<bool> {
        self.reclaim(requests, None::<&mut DraftRuntime<'_, 'a, C>>)?;
        let units = requests.units(lease)?.to_vec();
        let len = requests.cache().committed_end(lease)? as usize;
        let mut placement = V41Placement { units, lease, draft: None, len, plan: None };
        let family = V41Prefix::new(requests, draft, &self.arenas);
        family.prefix_result(self.cache.extend(&family, &mut placement, rows))
    }

    /// Units a reservation may still take: free units and units only retained snapshots hold.
    /// Capacity a reservation may take. Call [`V41Cache::reclaim`] after retiring requests first:
    /// a released request's units are free only once reclaimed.
    pub fn room(&self) -> cuteafd_engine::reserve::Room { self.cache.target_room() }
    /// No capture is still queued (its units return as an evictable snapshot when it lands).
    pub fn settled(&self) -> bool { self.cache.settled() }

    /// Retain an intermediate prompt snapshot point (`After::default()`, no logits payload)
    /// of `lease` at its committed `CachePhase::Full` frontier (synchronously).
    #[allow(clippy::too_many_arguments)]
    pub fn retain_point<C: DraftChain<'a>>(
        &mut self,
        requests: &mut Requests<'a>,
        draft: Option<&mut DraftRuntime<'_, 'a, C>>,
        keys: &[u32],
        media: &[MediaSpan],
        lease: CacheLease,
        draft_id: Option<u64>,
    ) -> Result<bool> {
        if !self.cache.enabled() { return Ok(false); }
        let end = requests.cache().committed_end(lease)? as usize;
        ensure!(end > 0 && end <= keys.len(), "retained token frontier differs");
        let units = requests.units(lease)?.to_vec();
        let placement = V41Placement { units, lease, draft: draft_id, len: end, plan: None };
        let family = V41Prefix::new(requests, draft, &self.arenas);
        family.prefix_result(self.cache.capture_media(
            &family, SnapshotKind::Prompt, &keys[..end], media, &placement, After::default(),
        ))
    }

    /// Retain a snapshot of `lease` at its committed frontier (synchronously).
    #[allow(clippy::too_many_arguments)]
    pub fn retain<C: DraftChain<'a>>(&mut self, requests: &mut Requests<'a>, draft: Option<&mut DraftRuntime<'_, 'a, C>>,
        kind: SnapshotKind, keys: &[u32], media: &[MediaSpan], next: &RetainedScores, lease: CacheLease, draft_id: Option<u64>)
        -> Result<()> {
        if !self.cache.enabled() { return Ok(()); }
        let end = requests.cache().committed_end(lease)? as usize;
        ensure!(end > 0 && end <= keys.len(), "retained token frontier differs");
        let units = requests.units(lease)?.to_vec();
        let placement = V41Placement { units, lease, draft: draft_id, len: end, plan: None };
        let after = After::from_logits(&next.logits()?, true);
        let family = V41Prefix::new(requests, draft, &self.arenas);
        family.prefix_result(self.cache.capture_media(&family, kind, &keys[..end], media, &placement, after)).map(drop)
    }
    /// [`V41Cache::retain`] with its copies queued on capture lane `lane`; poll it with
    /// [`V41Cache::poll_retain`]. `Ok(false)` when nothing was queued.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_retain<C: DraftChain<'a>>(&mut self, lane: usize, requests: &mut Requests<'a>,
        draft: Option<&mut DraftRuntime<'_, 'a, C>>, kind: SnapshotKind, keys: &[u32], media: &[MediaSpan],
        next: &RetainedScores, lease: CacheLease, draft_id: Option<u64>) -> Result<bool> {
        ensure!(self.pending.get(lane).context("invalid retention lane")?.is_none(), "retention lane occupied");
        if !self.cache.enabled() { return Ok(false); }
        let end = requests.cache().committed_end(lease)? as usize;
        ensure!(end > 0 && end <= keys.len(), "retained token frontier differs");
        let units = requests.units(lease)?.to_vec();
        let placement = V41Placement { units, lease, draft: draft_id, len: end, plan: None };
        let after = After::from_logits(&next.logits()?, true);
        let family = V41Prefix::new(requests, draft, &self.arenas);
        family.on_lane(lane);
        match family.prefix_result(self.cache.queue_capture(&family, kind, &keys[..end], media, &placement, after))? {
            Captured::Queued(ticket) => {
                self.pending[lane] = Some(ticket);
                Ok(true)
            }
            Captured::Done | Captured::Skipped => Ok(false),
        }
    }
    pub fn poll_retain<C: DraftChain<'a>>(&mut self, lane: usize, requests: &mut Requests<'a>,
        draft: Option<&mut DraftRuntime<'_, 'a, C>>) -> Result<bool> {
        let ticket = self.pending.get(lane).copied().flatten().context("retention is not pending")?;
        let family = V41Prefix::new(requests, draft, &self.arenas);
        let done = family.prefix_result(self.cache.poll_capture(&family, ticket))?;
        if done { self.pending[lane] = None; }
        Ok(done)
    }
    pub fn abort_retain<C: DraftChain<'a>>(&mut self, lane: usize, requests: &mut Requests<'a>,
        draft: Option<&mut DraftRuntime<'_, 'a, C>>) -> Result<()> {
        let Some(ticket) = self.pending.get(lane).copied().flatten() else { return Ok(()) };
        let family = V41Prefix::new(requests, draft, &self.arenas);
        family.prefix_result(self.cache.abort_capture(&family, ticket))?;
        self.pending[lane] = None;
        Ok(())
    }
}

/// The radix key of a request's `tokens` (its prompt then its generated tokens): the prompt's
/// media-keyed copy, then the generated tokens' native ids (images occur only in prompts).
pub fn keyed<'t>(keys: &ImageKeys, tokens: &'t [u32]) -> std::borrow::Cow<'t, [u32]> {
    if keys.spans().is_empty() { return std::borrow::Cow::Borrowed(tokens); }
    let prompt = keys.tokens();
    let mut out = prompt[..prompt.len().min(tokens.len())].to_vec();
    out.extend_from_slice(&tokens[out.len()..]);
    std::borrow::Cow::Owned(out)
}

/// The draft request identity of request `id` when a drafter runs.
pub fn draft_id<T>(draft: &Option<T>, id: u64) -> Option<u64> {
    draft.is_some().then_some(id)
}

pub fn exhausted(error: &anyhow::Error) -> bool {
    error.downcast_ref::<crate::families::deepseek_v41::v41_compressor::SourcePoolExhausted>().is_some()
}

/// The engine's media spans of a V4.1 prompt's images (full 256-bit identities) and the prompt's
/// media-keyed token copy for the radix.
pub fn media_keys(tokens: &[u32], images: &[cuteafd_loader_io::V41ImageSpan])
    -> Result<cuteafd_engine::media::MediaKeys> {
    let spans: Vec<MediaSpan> = images.iter().map(|span| MediaSpan {
        start: span.start,
        len: span.image.grid().tokens(),
        key: cuteafd_core::ImageKey(*span.image.identity()).into(),
    }).collect();
    cuteafd_engine::media::MediaKeys::new(tokens, super::scores::VOCAB as u32, &spans)
        .map_err(|e| anyhow::anyhow!("image cache keys: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    use cuteafd_engine::prefix::{RestoreCandidate, RestoreFidelity};

    /// Every hit the radix can select under V4.1's rule, planned the way the engine plans it.
    fn selected(frontiers: &[&[u32]], prompt: &[u32]) -> Option<RestorePlan> {
        let rule = layout(8, true).rule;
        let mut banks = cuteafd_core::prefix::Retention::with_rule(8, rule);
        for (i, frontier) in frontiers.iter().enumerate() {
            banks.bank_mut(SnapshotKind::Prompt).insert(frontier, i);
        }
        let (common, snapshot_end, _) = banks.lookup_reusable(prompt)?;
        let hit = RestoreCandidate { common, snapshot_end, target_end: prompt.len(),
            resume: rule.skipped(common, snapshot_end), media: &[], saved_media: &[] };
        Some(plan(hit))
    }

    #[test]
    fn aligned_snapshot_drain_failure_quarantines_the_live_request() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_placement::{EngramPipeline, EngramStagingShape};
        // A failed backbone capture publishes process-wide terminal health.
        const CHILD: &str = "CUTEAFD_V41_CAPTURE_DRAIN_CHILD";
        let Some(mode) = std::env::var_os(CHILD) else {
            for mode in ["mark", "capture", "abort"] {
                let output = std::process::Command::new(std::env::current_exe()?)
                    .args(["--exact", "families::deepseek_v41::v41_native_serve::prefix::tests::aligned_snapshot_drain_failure_quarantines_the_live_request", "--nocapture"])
                    .env(CHILD, mode).output()?;
                ensure!(output.status.success(), "{mode} failure path exited {}: {} {}",
                    output.status, String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
            }
            return Ok(());
        };
        let fixture = Fixture::build_for_tests()?;
        let lib = fixture.load()?;
        fixture.configure_memory(&lib, 0, 1 << 30)?;
        fixture.immediate_copies(&lib)?;
        let home = super::super::exl3_start_tests::engram_snapshot()?;
        let catalog = cuteafd_loader_placement::read_official_v41_catalog(home.path())?;
        let map = cuteafd_loader_io::EngramTokenMap::from_file(&home.path().join("tokenizer.json"))?;
        // SAFETY: the fixture snapshot remains immutable and outlives requests and the pipeline.
        let pipeline = unsafe { EngramPipeline::new(&lib, &catalog, map, EngramStagingShape::new(80, 2, 1)?, cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(0))? };
        let mut requests = Requests::new(&lib, pipeline, 1, [4, 4, 4, 8], usize::MAX)?;
        requests.use_engine_pages()?;
        let lease = requests.admit(0, 7)?;
        let arenas = Arenas::new(Device { library: &lib, id: 0 }, None, 1)?;
        let config = PrefixConfig { entries: 1, mark_slots: 1, keep_logits: false, min_tokens: 1 };
        let mut cache = V41Cache::new(arenas, config, None, layout(4, false))?;
        let family = V41Prefix::new(&mut requests, None::<&mut DraftRuntime>, &cache.arenas);
        let placed = cache.cache.admit_cold(&family, UNIT_TOKENS, UNIT_TOKENS, |units|
            V41Placement { units, lease, draft: None, len: 0, plan: None })?.placement;
        // Restore one complete unit. No tail copy can mask the mark's failed drain.
        family.bind_units(&placed, UNIT_TOKENS)?;
        let mark = RequestMark {
            backbone: BackboneMark { end: 512, windows: vec![(384, 512); 40] },
            engram_position: 512, engram_recent: vec![Some(509), Some(510), Some(511)],
        };
        requests.restore_mark(lease, &mark, cache.arenas.target(MarkSlot(0))?, None)?;
        let keys = (0..UNIT_TOKENS as u32).collect::<Vec<_>>();
        let scores = RetainedScores::new(1, 1f32.to_ne_bytes().to_vec())?;
        let result = if mode == "mark" {
            // Observe the original failure before a higher-level rollback
            // can attempt a second drain and mask a missing quarantine.
            fixture.configure_pack(&lib, 0, 1)?;
            let result = requests.capture_mark(lease, cache.arenas.target(MarkSlot(0))?);
            assert!(result.is_err() && lib.is_quarantined_after_failed_drain());
            assert!(cuteafd_transport::health::failure_reason().is_some_and(|s| s.contains("prefix copy drain failed")));
            return Ok(());
        } else if mode == "abort" {
            assert!(cache.queue_retain(0, &mut requests, None::<&mut DraftRuntime>, SnapshotKind::Turn,
                &keys, &[], &scores, lease, None)?);
            fixture.configure_pack(&lib, 0, 1)?;
            let result = cache.abort_retain(0, &mut requests, None::<&mut DraftRuntime>);
            assert!(requests.mark_pending(0) && cache.pending[0].is_some());
            assert_eq!(cache.stats().quarantined, 1);
            result
        } else {
            fixture.configure_pack(&lib, 0, 1)?;
            let result = cache.retain(&mut requests, None::<&mut DraftRuntime>, SnapshotKind::Prompt,
                &keys, &[], &scores, lease, None);
            assert!(cuteafd_transport::health::failure_reason().is_some_and(|s| s.contains("prefix copy drain failed")));
            result
        };
        assert!(lib.is_quarantined_after_failed_drain());
        assert!(result.unwrap_err().is::<crate::shared::serve::lanes::UnprovenDrain>());
        assert_eq!(requests.release_epoch(), 0);
        assert_eq!(cache.cache.pool().refs(placed.units[0]), 2);
        Ok(())
    }

    #[test]
    fn ordinary_prefix_drain_does_not_synchronize_draft_streams() {
        let source = include_str!("prefix.rs");
        let body = source.split_once("    fn drain(&self) -> Result<(), BoxError> {").unwrap().1
            .split_once("\n    }").unwrap().0;
        assert!(body.contains("prefix_drain()"));
        assert!(!body.contains("draft"));
        let rollback = source.split_once("    fn drain_rollback(&self) -> Result<(), BoxError> {").unwrap().1
            .split_once("\n    }").unwrap().0;
        assert!(rollback.contains("draft.drain_prefix()"));
    }

    #[test]
    fn layout_uses_official_bounded_replay() {
        for draft in [false, true] {
            let layout = layout(4, draft);
            assert_eq!(layout.rule, ReuseRule::V41);
            assert!(layout.rule.partial());
            assert_eq!(layout.mark_bytes, mark_bytes(draft));
        }
    }

    #[test]
    fn arena_device_bytes_match_loader_dmabuf_charges_and_propagate_overflow() -> Result<()> {
        use cuteafd_loader_deepseek::{placement::families::deepseek_v41::resident::draft_prefix_arena_bytes, placement::families::deepseek_v41::resident::prefix_arena_bytes};
        assert_eq!(Arenas::draft_mark_bytes(0)?, 0);
        assert_eq!(Arenas::device_bytes(0, false)?, 0);
        assert_eq!(Arenas::device_bytes(0, true)?, 0);
        for slots in [1usize, 2, 16, 42] {
            let one_no_draft = prefix_arena_bytes(slots as u64, false, 1)?;
            let one_draft = prefix_arena_bytes(slots as u64, true, 1)?;
            let two_draft = prefix_arena_bytes(slots as u64, true, 2)?;
            assert_eq!(Arenas::device_bytes(slots, false)? as u64, one_no_draft[0]);
            assert_eq!(Arenas::device_bytes(slots, true)? as u64, one_draft[0]);
            assert_eq!(Arenas::draft_mark_bytes(slots)? as u64, two_draft[1]);
            assert_eq!(
                Arenas::draft_mark_bytes(slots)? as u64,
                draft_prefix_arena_bytes(slots as u64)?
            );
        }
        assert!(Arenas::draft_mark_bytes(usize::MAX).is_err());
        assert!(Arenas::device_bytes(usize::MAX, false).is_err());
        assert!(Arenas::device_bytes(usize::MAX, true).is_err());
        Ok(())
    }

    #[test]
    fn text_partial_divergence_replays_but_ancestors_remain_exact() {
        let tokens: Vec<u32> = (0..2048).collect();
        let mut branch = tokens[..1500].to_vec();
        branch[1001] = 99_999;
        let partial = selected(&[&tokens[..1500]], &branch).unwrap();
        assert_eq!(partial.fidelity, RestoreFidelity::ApproximateReplay);
        assert_eq!((partial.lag.source_end, partial.resume()), (1000, 872));
        // The 512 ancestor saves fewer rows than the replay (872): the replay wins.
        let deeper = selected(&[&tokens[..512], &tokens[..1500]], &branch).unwrap();
        assert!(!deeper.exact());
        assert_eq!(deeper.resume(), 872);
        // A 900 ancestor saves more than the replay: it wins and stays exact.
        let ancestor = selected(&[&tokens[..900], &tokens[..1500]], &branch).unwrap();
        assert!(ancestor.exact());
        assert_eq!(ancestor.resume(), 900);
        for (prompt, end) in [(&tokens[..777], 777), (&tokens[..1001], 1001), (&tokens[..2000], 1001)] {
            let exact = selected(&[&tokens[..end]], prompt).unwrap();
            assert!(exact.exact());
            assert_eq!((exact.lag.source_end, exact.resume()), (end, end));
            exact.check(end).unwrap();
        }
    }

    #[test]
    fn image_divergence_and_replay_frontiers_never_split_a_span() {
        // #2340: end-128 was 1044, inside the image beginning at 972.
        // Include odd starts, divergence inside an image and immediately around it.
        for start in [972, 973, 289_801, 289_802] {
            let image = MediaSpan { start, len: 192, key: cuteafd_core::ImageKey([7; 32]).into() };
            let media = std::slice::from_ref(&image);
            for common in [start - 1, start, start + 1, start + 191, start + 192,
                start + 200, start + 201, start + 400] {
                let hit = RestoreCandidate { common, snapshot_end: start + 500,
                    target_end: start + 600, resume: ReuseRule::V41.skipped(common, start + 500),
                    media, saved_media: media };
                let replay = plan(hit);
                replay.check(common).unwrap();
                assert!(!replay.exact());
                assert_eq!(replay.lag.source_end % 2, 0);
                assert_eq!(replay.lag.source_end, hit.media_safe(replay.lag.source_end));
                assert_eq!(replay.resume(), hit.media_safe(replay.resume()));
                if common == start + 200 || common == start + 201 {
                    assert_eq!(replay.resume(), start);
                    assert!(replay.lag.source_end - replay.resume() > 128);
                }
                if common > start && common < start + 192 {
                    assert!(replay.lag.source_end <= start);
                }
                let exact = plan(RestoreCandidate { common: start + 500, ..hit });
                assert!(exact.exact());
                assert_eq!(exact.resume(), start + 500);
            }
        }
    }

    #[test]
    fn source_alignment_rechecks_overlapping_saved_and_incoming_media() {
        let images = [MediaSpan { start: 501, len: 190, key: cuteafd_core::ImageKey([7; 32]).into() },
            MediaSpan { start: 310, len: 192, key: cuteafd_core::ImageKey([8; 32]).into() }];
        let hit = RestoreCandidate { common: 600, snapshot_end: 800, target_end: 900,
            resume: 472, media: &images[..1], saved_media: &images[1..] };
        let replay = plan(hit);
        assert_eq!((replay.lag.source_end, replay.resume()), (310, 182));
    }

    #[test]
    fn cache_accepts_only_its_official_reuse_rule() {
        let config = PrefixConfig { entries: 4, mark_slots: 0, keep_logits: true, min_tokens: 64 };
        let mut invalid = layout(1, false);
        invalid.rule = ReuseRule::EXACT;
        assert!(V41Cache::new(Arenas::empty(), config, None, invalid).is_err());
        assert!(V41Cache::new(Arenas::empty(), config, None, layout(1, false)).is_ok());
    }

    /// The private prefix stream is safe by ownership (module docs): every function that queues
    /// work on it, or on a capture lane, reads only a committed request's private slots and
    /// immutable rows, or writes only a fresh placement. A new use must state its guard here.
    #[test]
    fn prefix_stream_reads_only_committed_private_state() {
        /// Each method of `source`: its name and its text up to its closing `    }` line.
        fn bodies(source: &str) -> Vec<(&str, &str)> {
            let mut out = Vec::new();
            for (at, _) in source.match_indices("\n    ") {
                let line = &source[at + 5..];
                let Some(fn_at) = ["pub fn ", "fn ", "pub unsafe fn ", "unsafe fn "].iter()
                    .find_map(|p| line.starts_with(p).then_some(p.len())) else { continue };
                let name = &line[fn_at..fn_at + line[fn_at..].find(['(', '<']).unwrap()];
                let end = line.find("\n    }\n").map_or(line.len(), |e| e + 6);
                out.push((name, &line[..end]));
            }
            out
        }
        let prefix = include_str!("../v41_backbone_cache/prefix.rs");
        let production = &prefix[..prefix.find("#[cfg(test)]").expect("test section")];
        // (function, the guard it must keep)
        let allowed: &[(&str, &[&str])] = &[
            ("diagnostic_state", &["self.capture_mark(lease"]),
            // Captures: a committed frontier with nothing unpublished (immutable rows).
            ("capture_mark", &["self.copy_mark(lease"]),
            ("queue_mark", &["self.copy_mark(lease", "cuda_stream_wait_event(stream, self.prefix_queued.0)"]),
            ("copy_mark", &["request.phase == CachePhase::Full && request.publication.is_empty()"]),
            // Restores: only a fresh admission, drained before it is observable.
            ("restore_retained_phase", &["request.end == 0", "request.version == 0", "self.prefix_drain()"]),
            ("prefix_drain", &["cuda_stream_synchronize(self.prefix_stream.raw)"]),
            // Tail copies: into a fresh fork's private page, drained before release.
            ("copy_unit_rows", &["`to` belongs to the caller's fresh fork and no reader"]),
            ("publish_units", &["self.prefix_drain()?"]),
        ];
        for (name, body) in bodies(production) {
            // Work is queued through a raw stream handle (the prefix stream, a capture lane's) or a
            // stream parameter; polls and lane aborts only query or drain.
            let queues = body.contains(["prefix_stream", ".raw"].concat().as_str())
                || body.contains("copies.stream.raw") || body.contains("stream: *mut");
            if !queues { continue; }
            let guards = allowed.iter().find(|(allowed, _)| *allowed == name)
                .unwrap_or_else(|| panic!("{name} queues prefix-stream work without a stated ownership guard"));
            for guard in guards.1 {
                assert!(body.contains(guard), "{name} lost its ownership guard {guard:?}");
            }
        }
        // The request layer captures only a request with no pending prefill or history.
        let requests = include_str!("../v41_requests.rs");
        for name in ["pub fn capture_mark", "pub fn queue_mark"] {
            let body = &requests[requests.find(name).expect(name)..];
            let body = &body[..body.find("\n    pub fn ").unwrap_or(body.len())];
            assert!(body.contains("request.prefill.is_none() && request.history.position() == self.cache.committed_end(lease)?"),
                "{name} captures a request with pending history");
        }
        // Nothing outside the backbone cache reaches the private stream.
        for (file, source) in [("v41_backbone_cache.rs", include_str!("../v41_backbone_cache.rs")),
            ("v41_native_serve/prefix.rs", include_str!("prefix.rs"))] {
            let production = &source[..source.find("#[cfg(test)]").unwrap_or(source.len())];
            let uses = production.matches(["prefix_stream", ".raw"].concat().as_str()).count();
            assert_eq!(uses, 0, "{file} queues on the private prefix stream outside its guarded owners");
        }
    }

    #[test]
    fn metadata_is_plain_serializable_data() {
        let meta = V41Meta {
            request: RequestMark { backbone: BackboneMark { end: 513, windows: vec![(385, 513); 40] },
                engram_position: 513, engram_recent: vec![Some(5), None, Some(7)] },
            draft_end: Some(513),
        };
        let text = serde_json::to_string(&meta).unwrap();
        assert_eq!(serde_json::from_str::<V41Meta>(&text).unwrap(), meta);
    }

    #[test]
    fn intermediate_point_capture_continue_encoder_and_target_restore_preserve_v41_invariants() -> Result<()> {
        use crate::families::deepseek_v41::v41_backbone_cache::CacheStage;
        use crate::families::deepseek_v41::v41_dspark_cache::DsparkWindow;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_placement::{EngramPipeline, EngramStagingShape};

        let fixture = Fixture::build_for_tests()?;
        let lib = fixture.load()?;
        fixture.configure_memory(&lib, 0, 1 << 30)?;
        fixture.immediate_copies(&lib)?;

        let home = super::super::exl3_start_tests::engram_snapshot()?;
        let catalog = cuteafd_loader_placement::read_official_v41_catalog(home.path())?;
        let map = cuteafd_loader_io::EngramTokenMap::from_file(&home.path().join("tokenizer.json"))?;
        // SAFETY: the fixture snapshot remains immutable and outlives requests and the pipeline.
        let pipeline = unsafe {
            EngramPipeline::new(
                &lib,
                &catalog,
                map,
                EngramStagingShape::new(80, 2, 1)?,
                cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(0),
            )?
        };
        let mut requests = Requests::new(&lib, pipeline, 2, [8, 8, 8, 16], usize::MAX)?;
        requests.use_engine_pages()?;
        let arenas = Arenas::new(Device { library: &lib, id: 0 }, None, 4)?;
        let config = PrefixConfig { entries: 4, mark_slots: 4, keep_logits: true, min_tokens: 64 };
        let mut cache = V41Cache::new(arenas, config, None, layout(8, false))?;

        // Seed a committed odd frontier (`end = 513`, exercising ratio-2 compressor carry).
        let lease0 = requests.admit(0, 1)?;
        let family = V41Prefix::new(&mut requests, None::<&mut DraftRuntime>, &cache.arenas);
        let placed = cache.cache.admit_cold(&family, 1024, 1024, |units| {
            V41Placement { units, lease: lease0, draft: None, len: 0, plan: None }
        })?.placement;
        family.bind_units(&placed, 513)?;
        let mark = RequestMark {
            backbone: BackboneMark { end: 513, windows: vec![(385, 513); 40] },
            engram_position: 513,
            engram_recent: vec![Some(510), Some(511), Some(512)],
        };
        requests.restore_mark(lease0, &mark, cache.arenas.target(MarkSlot(0))?, None)?;
        assert_eq!(requests.cache().stage(lease0)?, CacheStage::Full);

        // Capture an intermediate snapshot point at 513 (`After::default()`).
        let tokens: Vec<u32> = (0..1536).collect();
        assert!(cache.retain_point(
            &mut requests,
            None::<&mut DraftRuntime>,
            &tokens[..513],
            &[],
            lease0,
            None,
        )?);

        // `continue_encoder` rejects suffixes < 128 tokens, and transitions cleanly for >= 128.
        assert!(requests.continue_encoder(lease0, 513 + 127).is_err());
        assert_eq!(requests.cache().stage(lease0)?, CacheStage::Full);
        requests.continue_encoder(lease0, 513 + 128)?;
        assert_eq!(requests.cache().stage(lease0)?, CacheStage::Encoder);
        assert_eq!(requests.cache().committed_end(lease0)?, 513);
        assert_eq!(requests.engram_lookback(lease0)?.0, 513);

        // Restore the retained 513 snapshot for a 1536-token prompt whose first intermediate point
        // is at 563 (50 tokens away, < 128): `admit_with_target` MUST restore `CacheStage::Full`
        // (not `Encoder`), because 50 tokens cannot run a 128-row CED decoder replay!
        let (job, _rx) = crate::shared::qwen::scheduler::testing::native_request("", 16);
        let prompt = Prompt {
            job,
            tokens: tokens.clone(),
            keys: media_keys(&tokens, &[])?,
        };
        let lease1 = requests.admit(1, 2)?;
        let near_cut = |restored_end: usize| if restored_end < 563 { 563 } else { 1536 };
        let restored_near = cache.admit_with_target(
            &mut requests,
            None::<&mut DraftRuntime>,
            lease1,
            None,
            &prompt,
            1536,
            1536,
            false,
            Some(&near_cut),
        )?;
        assert_eq!(restored_near.cached, 513);
        assert_eq!(requests.cache().stage(lease1)?, CacheStage::Full);
        requests.release(lease1)?;
        cache.reclaim(&mut requests, None::<&mut DraftRuntime>)?;

        // Restore the same 513 snapshot when the first intermediate point is 1024 (>= 128 away):
        // `admit_with_target` selects `CacheStage::Encoder` targeting 1024 (not 1536).
        let lease2 = requests.admit(1, 3)?;
        let far_cut = |restored_end: usize| if restored_end < 1024 { 1024 } else { 1536 };
        let restored_far = cache.admit_with_target(
            &mut requests,
            None::<&mut DraftRuntime>,
            lease2,
            None,
            &prompt,
            1536,
            1536,
            false,
            Some(&far_cut),
        )?;
        assert_eq!(restored_far.cached, 513);
        assert_eq!(requests.cache().stage(lease2)?, CacheStage::Encoder);
        requests.release(lease2)?;
        requests.release(lease0)?;
        cache.reclaim(&mut requests, None::<&mut DraftRuntime>)?;

        // Verify `DsparkWindow::reset_unseeded` clears committed ring state so a later 128-row
        // decoder replay tail seed passes `validate_write`.
        let mut dspark = DsparkWindow::new(&lib, 1, 128, usize::MAX)?;
        let dlease = dspark.begin_request(0, 7)?;
        let saved_ring = Allocation::new(
            Device { library: &lib, id: 0 },
            cuteafd_ffi::V41DsparkCache::SLOT_BYTES,
            crate::shared::memory::TEST,
        )?;
        dspark.restore_ring(dlease, 513, saved_ring.buffer)?;
        assert_eq!(dspark.committed_end(dlease)?, Some(513));
        // Without reset, a non-contiguous 128-row tail seed at 1024 - 128 = 896 is refused.
        let tail_chunk = crate::families::deepseek_v41::v41_dspark_cache::WindowChunk {
            lease: dlease,
            position: 896,
            source_row: 0,
            tokens: 128,
        };
        assert!(dspark.validate_write(&[tail_chunk], 128).is_err());
        dspark.reset_unseeded(dlease)?;
        assert_eq!(dspark.committed_end(dlease)?, None);
        dspark.validate_write(&[tail_chunk], 128)?;
        dspark.release(dlease)?;
        Ok(())
    }
}
