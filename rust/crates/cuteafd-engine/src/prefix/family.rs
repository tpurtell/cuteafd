//! What a family tells the prefix cache, and the device work it does for it.
use super::entry::Mark;
use super::marks::MarkSlot;
use super::pages::TailCopy;
use cuteafd_core::prefix::{
    FamilyKvTierSpec, KvTierEligibility, OpenPageRows, ReuseRule,
};
use cuteafd_core::PrefixIdentity;
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_hostcache::pool::Layout;
use serde::Serialize;

pub type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Where a family keeps the positional marks of its snapshots.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub enum MarkStore {
    /// Fixed slots of a device arena the family preallocates ([`super::MarkArena`]).
    #[default]
    Arena,
    /// `pages` pages of the shared page pool per mark: taken at capture (evicting like any
    /// snapshot's rows), released with the snapshot, written and read by
    /// [`PrefixFamily::capture_pages`] and [`PrefixFamily::restore_pages`].
    ///
    /// A mark writes arbitrary bytes into its pages, whereas rows only ever hold records. The
    /// pool's first `reserved` pages are therefore never handed out, to marks or rows: a family
    /// whose kernels read page 0 as the stand-in for masked entries (GLM 5.3 Flash's decode
    /// sparse MLA reads record slot 0 for every masked candidate and weights it by zero, and
    /// 0 x NaN is NaN) keeps it as it was zeroed at start-up.
    Pool { pages: usize, reserved: usize },
}

impl MarkStore {
    /// Pool pages one mark takes (none in an arena).
    pub fn pages(self) -> usize {
        match self {
            Self::Arena => 0,
            Self::Pool { pages, .. } => pages,
        }
    }

    /// Leading pool pages no allocation hands out (none with arena marks).
    pub fn reserved(self) -> usize {
        match self {
            Self::Arena => 0,
            Self::Pool { reserved, .. } => reserved,
        }
    }
}

/// Which GPU holds a page's rows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub enum PageOwners {
    /// One GPU, or every GPU holds its own copy of every page (today's head split).
    #[default]
    Uniform,
    /// Token-split `context` attention: page id `i` lives on GPU `i & 1` at local index `i >> 1`
    /// (a [`super::RefPagePool::parity`] pool), and a sequence's page `j` has parity `j % 2`.
    /// Replicated per-page or per-mark bytes (V4's C128 records, its window marks) are stored
    /// once from GPU0 and copied to GPU1 after a host restore ([`PrefixFamily::page_replicas`]).
    Parity,
}

/// Which retained snapshot page pressure evicts first.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub enum Eviction {
    /// Least recently used, prompts before turns at equal use ([`super::victim`]).
    #[default]
    LeastRecent,
    /// The least recently used snapshot whose eviction frees a page: one with a page (or mark
    /// page) no live placement and no other snapshot holds. A snapshot every page of which a
    /// running request or a longer snapshot also holds frees nothing and stays, so its prefix
    /// stays reusable (V4.1's `Gain::Pages` rule, generalized).
    FreesPages,
}

/// Whether a restore reproduces the state a prefill of the same tokens would have.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum RestoreFidelity {
    /// The restore neither runs approximate replay nor reuses approximate lineage. Every family
    /// whose partial reuse replays approximately (V4.1, MiMo `--prefix-partial on`) reports its
    /// lineage through [`PrefixFamily::approximate_from`].
    Exact,
    /// Shared pages hold exact rows through `source_end`, but positional state restarts empty
    /// at `replay_start` and the replayed rows rebuild it approximately (a partial match),
    /// or the restore reuses state descended from such a replay ([`RestoreContext::approximate_from`]).
    ApproximateReplay,
}

/// Two frontiers of one restore: shared pages are exact through `source_end`; prefill resumes at
/// `replay_start` (<= `source_end`), rebuilding positional state from there. Equal for an exact
/// frontier. V4.1's partial match keeps compressed sources through the even-aligned common prefix
/// but rebuilds its windows from 128 rows earlier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct LaggedState {
    pub source_end: usize,
    pub replay_start: usize,
}

/// A snapshot the cache selected for a prompt, before the family plans its restore.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RestoreCandidate<'m> {
    /// Tokens the prompt and the snapshot share, raw (not yet rounded to a media boundary).
    pub common: usize,
    /// The snapshot's length.
    pub snapshot_end: usize,
    /// The prompt's length.
    pub target_end: usize,
    /// The resume the cache ranked this snapshot by: the reuse rule's, rounded down to a point
    /// outside every image of either prompt.
    pub resume: usize,
    /// Media spans of the prompt and of the snapshot.
    pub media: &'m [cuteafd_core::MediaSpan],
    pub saved_media: &'m [cuteafd_core::MediaSpan],
}

impl RestoreCandidate<'_> {
    /// `at`, rounded down to a point inside no image of either prompt.
    pub fn media_safe(&self, at: usize) -> usize {
        let mut at = at;
        loop {
            let rounded = crate::media::round_frontier(crate::media::round_frontier(at, self.media), self.saved_media);
            if rounded == at { return at; }
            at = rounded;
        }
    }
}

/// How a family restores a selected snapshot ([`PrefixFamily::plan_restore`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RestorePlan {
    pub snapshot_end: usize,
    pub target_end: usize,
    pub lag: LaggedState,
    pub fidelity: RestoreFidelity,
}

impl RestorePlan {
    /// The default plan under `rule`: an exact frontier restores its mark; a partial match
    /// resumes at the rule's replay start with no mark, its pages forked through the same point.
    pub fn under(rule: ReuseRule, hit: RestoreCandidate<'_>) -> Self {
        let exact = hit.common == hit.snapshot_end;
        let lag = if exact {
            LaggedState { source_end: hit.snapshot_end, replay_start: hit.snapshot_end }
        } else if rule == ReuseRule::V41 {
            // Source groups must be even and outside both sets of image spans.
            // Calculate this before subtracting the window, including for lookup ranking.
            let mut source_end = hit.common;
            loop {
                let safe = hit.media_safe(source_end / 2 * 2);
                if safe == source_end { break; }
                source_end = safe;
            }
            let replay_start = hit.media_safe(source_end.saturating_sub(rule.replay.unwrap_or(0)));
            LaggedState { source_end: if replay_start == 0 { 0 } else { source_end }, replay_start }
        } else {
            LaggedState { source_end: hit.resume, replay_start: hit.resume }
        };
        Self {
            snapshot_end: hit.snapshot_end,
            target_end: hit.target_end,
            lag,
            fidelity: if !exact && rule.replay.is_some() { RestoreFidelity::ApproximateReplay } else { RestoreFidelity::Exact },
        }
    }
    /// Where prefill resumes.
    pub fn resume(&self) -> usize {
        self.lag.replay_start
    }
    pub fn exact(&self) -> bool {
        self.fidelity == RestoreFidelity::Exact
    }
    /// Whether this operation copies a retained ancestor mark. This is independent
    /// of fidelity: the mark may contain approximate state from a previous replay.
    pub fn restores_mark(&self) -> bool {
        self.lag.source_end == self.snapshot_end && self.lag.replay_start == self.snapshot_end
    }
    /// The invariants every plan keeps: replay never starts past the shared source frontier,
    /// nor the source frontier past the snapshot or the prompt, and an ancestor plan resumes at the
    /// snapshot's own frontier.
    pub fn check(&self, common: usize) -> Result<(), &'static str> {
        let LaggedState { source_end, replay_start } = self.lag;
        if replay_start > source_end || source_end > common.min(self.snapshot_end) || source_end > self.target_end {
            return Err("restore plan frontiers out of order");
        }
        if common == self.snapshot_end && !self.restores_mark() {
            return Err("an ancestor restore resumes at its snapshot's frontier");
        }
        Ok(())
    }
}

/// What a restore may read besides the snapshot: the prompt's native token ids (never the radix'
/// media-keyed copy) and its media spans, so a partial restore can rebuild token-derived state
/// (V4.1's Engram lookback) at `replay_start`.
#[derive(Debug, Clone, Copy)]
pub struct RestoreContext<'t> {
    pub native_tokens: &'t [u32],
    pub media: &'t [cuteafd_core::MediaSpan],
    /// The restored placement's approximate lineage, computed by the cache: the first row whose
    /// state may differ from an exact prefill. A family that reports lineage records it for the
    /// placement and returns it from [`PrefixFamily::approximate_from`] at capture.
    pub approximate_from: Option<usize>,
}

/// A family's handle on a queued asynchronous capture ([`PrefixFamily::queue_capture`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CaptureTicket(pub u32);

/// A family's snapshot geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct FamilyLayout {
    /// Token rows per page (the sharing unit).
    pub page_rows: usize,
    /// Pages in the device pool.
    pub pages: usize,
    /// Device bytes of one page index, over every buffer that holds its rows (MiMo: one
    /// record block per full-attention layer). A family with several page geometries lists
    /// them as segments of one page index; there is one page class today.
    pub page_bytes: usize,
    /// Bytes of a positional mark (0: the pages are the whole state).
    pub mark_bytes: usize,
    /// Bytes of drafter state kept with a snapshot (0: drafters restore cold, masked by
    /// `context_valid_from`).
    pub draft_bytes: usize,
    /// Bytes of one full-context drafter page of [`super::DRAFT_PAGE_ROWS`] rows (0: no pooled
    /// draft pages). Draft pages take their own host slab class under the same quota.
    pub draft_page_bytes: usize,
    /// How partial matches are reused. Exact frontiers restore the mark byte-exactly; a partial
    /// rule (`align > 0`) resumes at `common` rounded down to `align` minus `replay` rows, with
    /// no mark: the family starts its positional state empty there and the prefill of the
    /// replayed rows rebuilds it approximately (V4.1-style).
    pub rule: ReuseRule,
    /// Where marks live: an arena of `PrefixConfig::mark_slots` (the default), or pool pages.
    pub mark_store: MarkStore,
    /// Which GPU holds each page ([`PageOwners::Parity`]: two half pools; marks in an arena).
    pub page_owners: PageOwners,
    /// Where a snapshot keeps a BMS open page's staged rows. Required of every family: one that
    /// does not carry them in its mark has every hit held to a sealed page boundary
    /// ([`FamilyLayout::reuse`]).
    pub open_page: OpenPageRows,
}

impl FamilyLayout {
    /// The reuse rule the cache applies: the family's `rule`, held to sealed page boundaries
    /// when its snapshots do not carry a BMS open page's staged rows (RFC #402 C6).
    pub fn reuse(&self) -> ReuseRule {
        self.open_page.rule(self.rule)
    }

    /// The host tier's slab sizes for this family.
    pub fn host_layout(&self) -> Layout {
        Layout::family(self.page_bytes, self.mark_bytes.max(1), self.draft_bytes).with_draft_pages(self.draft_page_bytes)
    }

    /// The host tier's four size classes, as offline admission sizes them.
    pub fn host_geometry(&self) -> cuteafd_core::prefix::HostCacheGeometry {
        cuteafd_core::prefix::HostCacheGeometry { unit_rows: self.page_rows as u64, page_bytes: self.page_bytes as u64,
            mark_bytes: self.mark_bytes as u64, draft_bytes: self.draft_bytes as u64,
            draft_page_bytes: self.draft_page_bytes as u64 }
    }
}

/// Validates that a family's declarative [`FamilyKvTierSpec`] matches its real runtime
/// [`FamilyLayout`] and satisfies every fail-closed safety invariant before `KvTierRuntime` may
/// ever admit or evict snapshots for it.
pub fn validate_family_kv_tier_spec(
    spec: &FamilyKvTierSpec,
    layout: FamilyLayout,
) -> Result<(), &'static str> {
    if spec.family.is_empty() {
        return Err("FamilyKvTierSpec::family must be non-empty");
    }
    if spec.has_positional_marks != (layout.mark_bytes > 0) {
        return Err("FamilyKvTierSpec::has_positional_marks disagrees with FamilyLayout::mark_bytes");
    }
    if spec.parity_pool != (layout.page_owners == PageOwners::Parity) {
        return Err("FamilyKvTierSpec::parity_pool disagrees with FamilyLayout::page_owners");
    }
    let layout_has_draft = layout.draft_bytes > 0 || layout.draft_page_bytes > 0;
    if spec.has_draft_state != layout_has_draft {
        return Err(
            "FamilyKvTierSpec::has_draft_state disagrees with FamilyLayout::{draft_bytes, draft_page_bytes}",
        );
    }
    match spec.eligibility {
        KvTierEligibility::Supported {
            backing,
            native_unit_rows,
            ..
        } => {
            if !spec.uses_shared_scheduler {
                return Err("Supported FamilyKvTierSpec requires uses_shared_scheduler == true");
            }
            if !backing.any() {
                return Err("Supported FamilyKvTierSpec must enable at least one backing tier");
            }
            if spec.has_draft_state || layout_has_draft {
                return Err(
                    "Supported FamilyKvTierSpec cannot carry draft pages/rings (vaulted draft payloads not implemented)",
                );
            }
            if layout.mark_store != MarkStore::Arena {
                return Err("Supported FamilyKvTierSpec requires MarkStore::Arena (no pool-backed marks)");
            }
            match layout.open_page {
                OpenPageRows::NoBmsPages => {}
                OpenPageRows::CarriedByMark => {
                    if !spec.has_positional_marks || layout.mark_bytes == 0 {
                        return Err(
                            "Supported FamilyKvTierSpec with OpenPageRows::CarriedByMark requires positional marks (mark_bytes > 0)",
                        );
                    }
                }
                OpenPageRows::NotCarried => {
                    return Err(
                        "Supported FamilyKvTierSpec cannot use OpenPageRows::NotCarried (open-page rows are not carried in positional marks)",
                    );
                }
            }
            if layout.page_rows == 0 || usize::from(native_unit_rows) != layout.page_rows {
                return Err(
                    "Supported FamilyKvTierSpec::native_unit_rows disagrees with FamilyLayout::page_rows",
                );
            }
        }
        KvTierEligibility::Unsupported { reason } => {
            if reason.is_empty() {
                return Err("Unsupported FamilyKvTierSpec must provide a non-empty reason");
            }
        }
    }
    Ok(())
}

/// The device side of snapshots for one family. Every call only enqueues work on the family's
/// stream (in stream order with its forward passes); [`PrefixFamily::drain`] waits for it. The
/// cache drains before it publishes a snapshot to the host tier and before it releases pages or
/// mark slots, so no queued copy ever reads storage someone else was handed.
///
/// `M` is the family's snapshot metadata: small host data that describes the device bytes (ring
/// frontiers, token-derived history), captured with the mark and handed back on restore. It is
/// plain data, never a device handle, so a host-tier entry stays self-describing. `()` for
/// families whose pages and mark are the whole state.
pub trait PrefixFamily<M: Clone + Default = ()> {
    type Placement;

    fn layout(&self) -> FamilyLayout;

    /// Declarative `#1521` KV-tiering specification for this family configuration.
    ///
    /// Intentionally has NO default implementation: every `PrefixFamily` must explicitly declare
    /// its canonical family ID, KV layout kind, scheduler contract, and live eligibility so new
    /// families cannot silently bypass KV-tier admission checks.
    fn kv_tier_spec(&self) -> FamilyKvTierSpec;
    /// Reserve live growth and private proposal/tail credit before request publication.
    fn admit_draft_pages(&self, placement: &mut Self::Placement, capacity: usize) -> Result<(), BoxError> {
        let _ = (placement, capacity);
        Ok(())
    }
    /// The drafter's live page reservation for `placement` (`DraftPagePool::reservation`), when
    /// the family reserves full-context draft pages with its target pages.
    fn draft_demand(&self, placement: &Self::Placement) -> Option<crate::reserve::DraftDemand> {
        let _ = placement;
        None
    }
    /// Draft pages live reservations can still claim (`DraftPagePool::reservable`); `None`
    /// without a full-context drafter.
    fn draft_reservable(&self) -> Option<usize> { None }
    /// Rows one request's reservation can ever reach in the draft pool
    /// ([`crate::reserve::draft_lifetime_rows`]); `None` without a full-context drafter.
    fn draft_lifetime_rows(&self) -> Option<usize> { None }
    /// The draft page reservation a fresh admission at `origin` starts from.
    fn draft_admission(&self, origin: usize) -> Option<crate::reserve::DraftDemand> {
        let _ = origin;
        None
    }
    /// A retired retained attachment may be reclaimed by the drafter's live admission.
    fn draft_pages_valid(&self, attachment: &super::DraftPageAttachment) -> bool {
        let _ = attachment;
        true
    }
    /// Restore leases and pending copy events must prevent draft-only LRU eviction too.
    fn draft_pages_revocable(&self, attachment: &super::DraftPageAttachment) -> bool {
        let _ = attachment;
        false
    }
    fn retain_draft_pages(&self, attachment: &super::DraftPageAttachment) -> Result<(), BoxError> {
        let _ = attachment;
        Ok(())
    }
    /// Capture returns owned immutable page references. Any tail copies are ordered
    /// before publication together with the target snapshot's copies.
    fn capture_draft_pages(&self, placement: &Self::Placement, len: usize)
        -> Result<Option<super::DraftPageAttachment>, BoxError> {
        let _ = (placement, len);
        Ok(None)
    }
    fn release_draft_pages(&self, attachment: &super::DraftPageAttachment) -> Result<(), BoxError> {
        let _ = attachment;
        Err("family has no draft page release binding".into())
    }
    fn restore_draft_pages(&self, attachment: Option<&super::DraftPageAttachment>,
        placement: &mut Self::Placement, frontier: usize) -> Result<(), BoxError> {
        let _ = (placement, frontier);
        if attachment.is_some() { return Err("family has no draft page restore binding".into()); }
        Ok(())
    }
    /// Reserve destination pages for a host promotion. The returned references
    /// stay unpublished until target and draft DMA have both completed.
    fn promote_draft_pages(&self, saved: &super::DraftPageAttachment)
        -> Result<super::DraftPageAttachment, BoxError> {
        let _ = saved;
        Err("family has no draft page restore binding".into())
    }
    fn draft_page_segments(&self, page: super::DraftPageId) -> Vec<DeviceRange> {
        let _ = page;
        Vec::new()
    }
    /// What a host snapshot's bytes are ([`PrefixIdentity`]): a snapshot restores only into a
    /// family whose identity is equal, checked before any copy. The default is for
    /// checkpoint-native caches outside the shared KV layouts (DeepSeek V4/V4.1); every family
    /// on [`cuteafd_core::KvRecords`] layouts derives its own.
    fn record_format(&self) -> PrefixIdentity {
        PrefixIdentity::NATIVE
    }
    /// Can independently computed full pages share host storage by token prefix?
    /// If prefill shape can change their bytes, share only the same allocation generation.
    fn host_pages_by_tokens(&self) -> bool {
        true
    }
    /// Earliest retained row a continuing writer may change. Lagging predictors can write
    /// before the target frontier; capture and restore must privately copy those pages.
    fn write_frontier(&self, len: usize) -> usize {
        len
    }
    /// The metadata of a snapshot of `placement` at `len`, taken with its mark.
    fn capture_meta(&self, placement: &Self::Placement, len: usize) -> Result<M, BoxError> {
        let _ = (placement, len);
        Ok(M::default())
    }
    /// The approximate lineage of `placement`, as the last restore into it set it
    /// ([`RestoreContext::approximate_from`]; `None` after a cold admission): the first row whose
    /// state may differ from an exact prefill. A capture stores it with the snapshot. Pages
    /// before it keep token-content host identities; pages from it on, and the positional mark,
    /// are approximate. A lineage does not expire: rows computed from approximate positional
    /// state are written into global pages that every later row reads.
    fn approximate_from(&self, placement: &Self::Placement) -> Result<Option<usize>, BoxError> {
        let _ = placement;
        Ok(None)
    }

    /// How to restore a selected snapshot. The default follows the layout's [`ReuseRule`]:
    /// exact frontiers restore the mark, partial matches replay. A family may resume an exact
    /// ancestor differently (V4.1 continues its encoder past a long suffix) and the engine
    /// propagates saved approximation independently of the operation.
    fn plan_restore(&self, hit: RestoreCandidate<'_>) -> RestorePlan {
        RestorePlan::under(self.layout().reuse(), hit)
    }
    /// Which snapshot page pressure evicts first.
    fn eviction(&self) -> Eviction {
        Eviction::LeastRecent
    }
    /// Install a freshly built placement's pages wherever the family's kernels read them (V4.1:
    /// every compressed source's page table). Runs once per placement, before any restore or
    /// prefill; `discard` undoes it when the cache abandons the placement.
    fn bind(&self, placement: &mut Self::Placement) -> Result<(), BoxError> {
        let _ = placement;
        Ok(())
    }
    /// Retain live/provisional pooled draft ownership without device work. Normal cleanup
    /// must not release those references after an unproved drain.
    fn quarantine_draft_pages(&self, placement: &Self::Placement) {
        let _ = placement;
        debug_assert_eq!(self.layout().draft_page_bytes, 0,
            "a pooled drafter must implement irreversible live-binding quarantine");
    }
    /// Failure cleanup may need more streams than ordinary snapshot maintenance.
    fn drain_rollback(&self) -> Result<(), BoxError> { self.drain() }
    /// Detach host-only ownership after a fatal rollback, without touching device state.
    /// The cache keeps the page references quarantined; later caller cleanup must not release
    /// those same references through a family-owned retirement queue.
    fn quarantine(&self, placement: &mut Self::Placement) {
        let _ = placement;
    }
    /// Optional request slot for fatal-rollback diagnostics (never used for ownership).
    fn placement_slot(&self, placement: &Self::Placement) -> Option<usize> {
        let _ = placement;
        None
    }
    /// The cache abandons a bound placement whose restore failed (its pages go back to the pool
    /// once the family drained): reset whatever `bind` and a partial restore installed.
    /// Success leaves the caller's slot/lease ready for a fresh cold placement, even after a
    /// partially applied bind or restore. Restore errors must not revoke outer request leases.
    /// Failure stops admission (no cold retry); the caller must release the failed request.
    fn discard(&self, placement: &mut Self::Placement) -> Result<(), BoxError> {
        let _ = placement;
        Ok(())
    }
    /// Restore a selected snapshot into a bound placement whose pages were forked through
    /// `plan.lag.source_end`. `mark` and `saved` are the snapshot's for an exact plan and `None`
    /// for a partial one, which starts positional state empty at `plan.lag.replay_start` and may
    /// rebuild token-derived state from `context`. The default restores the mark at the resume
    /// point ([`PrefixFamily::restore`] / `restore_pages`).
    fn restore_with(&self, mark: Option<&Mark>, saved: Option<&M>, placement: &mut Self::Placement,
        plan: &RestorePlan, context: &RestoreContext<'_>) -> Result<(), BoxError> {
        let _ = (saved, context);
        match mark {
            Some(Mark::Pages(pages)) => self.restore_pages(pages, placement, plan.resume()),
            Some(Mark::Slot(slot)) => self.restore(Some(*slot), placement, plan.resume()),
            None => self.restore(None, placement, plan.resume()),
        }
    }
    /// Asynchronous capture: enqueue the snapshot's tail copy (`tail`, in place of
    /// [`PrefixFamily::copy_rows`]) and the mark copy of `placement` at `len` into `slot` on a
    /// stream the scheduler does not wait on, returning a ticket to poll. `Ok(None)` (the default)
    /// before enqueueing anything: the family captures synchronously instead.
    fn queue_capture(&self, slot: MarkSlot, placement: &Self::Placement, len: usize, tail: Option<TailCopy>)
        -> Result<Option<CaptureTicket>, BoxError> {
        let _ = (slot, placement, len, tail);
        Ok(None)
    }
    /// Whether every copy of a queued capture has landed (target and drafter alike).
    fn capture_ready(&self, ticket: CaptureTicket) -> Result<bool, BoxError> {
        let _ = ticket;
        Ok(true)
    }
    /// Wait for queued copies under staging-ring pressure, preserving their captured bytes.
    /// The default drain-and-forget operation is also used by cancellation.
    fn wait_capture(&self, ticket: CaptureTicket) -> Result<(), BoxError> {
        self.abort_capture(ticket)
    }
    /// Drain a queued capture's copies and forget it; its storage returns to the cache only if
    /// this succeeds.
    fn abort_capture(&self, ticket: CaptureTicket) -> Result<(), BoxError> {
        let _ = ticket;
        Ok(())
    }
    /// The host tier wrote `pages` (and the snapshot's mark) of a restored snapshot: publish them
    /// wherever the family keeps copies of pages (V4.1's peer FP4 replicas). Runs before any
    /// placement can see the pages.
    fn host_restored(&self, pages: &[u32]) -> Result<(), BoxError> {
        let _ = pages;
        Ok(())
    }
    /// The placement's pages, in row order.
    fn pages<'p>(&self, placement: &'p Self::Placement) -> &'p [u32];
    /// Append freshly allocated pages to a live placement (a decode reservation top-up,
    /// [`PrefixCache::extend`]) and install them wherever the family keeps the placement's page
    /// list (derived page tables, a bound slot). Runs between rounds only: no queued work reads
    /// the old list. Nothing has written the new pages. On error the cache releases them.
    fn extend_pages(&self, placement: &mut Self::Placement, pages: &[u32]) -> Result<(), BoxError> {
        let _ = (placement, pages);
        Err("family cannot grow a live placement".into())
    }
    /// Committed rows: the length a snapshot of this placement may capture (a speculative
    /// family reports the rows its state is consistent at, not rows still being verified).
    fn commit_point(&self, placement: &Self::Placement) -> usize;
    /// How far behind its commit point a snapshot of `placement` can still be captured exactly
    /// (MiMo: its 256-slot rings still hold the window of any position up to 124 rows back;
    /// recurrent state: 0).
    fn capture_reach(&self) -> usize {
        0
    }
    /// Copy the positional state of `placement` at `len` (at most `capture_reach` rows before
    /// its commit point) into `slot`.
    fn capture(&self, slot: MarkSlot, placement: &Self::Placement, len: usize) -> Result<(), BoxError>;
    /// Make `placement` continue at `len`: copy `mark` back into its own positional state and
    /// set its length. `None` is a partial hit (or a mark-less family): start the positional
    /// state empty at `len`; the caller prefills from `len`, replaying the rule's window.
    /// Touches tables and buffers only, never graph shapes or workspaces.
    fn restore(&self, mark: Option<MarkSlot>, placement: &mut Self::Placement, len: usize) -> Result<(), BoxError>;
    /// Copy rows `[0, copy.rows)` of every paged buffer from page `copy.from` to page `copy.to`.
    /// Under [`PageOwners::Parity`] both pages sit at the same logical position: rows partitioned
    /// by page live on (and copy on the stream of) `copy.owner` only; replicated rows copy on
    /// every GPU that holds them.
    fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError>;
    /// Wait for every copy enqueued so far.
    fn drain(&self) -> Result<(), BoxError>;
    /// Device ranges of one page (host tier), concatenated in this order on the host. Each page's
    /// bytes are stored once: under [`PageOwners::Parity`], its partitioned rows on its owner
    /// GPU and GPU0's copy of any replicated rows. Two pages of the same parity list segments of
    /// the same lengths in the same order (a restore lands in a fresh page of that parity).
    fn page_segments(&self, page: u32) -> Vec<DeviceRange>;
    /// Device ranges of one mark slot (host tier): GPU0's copy of a mark every GPU holds.
    fn mark_segments(&self, slot: MarkSlot) -> Vec<DeviceRange>;
    /// Optional fixed-width draft state attached to an exact arena mark. The
    /// host tier transfers it in the independent draft slab on store, full
    /// promotion and mark-only promotion. Omitted for target-only families.
    fn draft_mark_segments(&self, _slot: MarkSlot) -> Option<Vec<DeviceRange>> { None }
    /// The GPU that holds `page`'s partitioned rows: `None` under [`PageOwners::Uniform`], `Some(page
    /// & 1)` under [`PageOwners::Parity`] (the cache checks it before any host copy).
    fn page_device(&self, page: u32) -> Option<u8> {
        let _ = page;
        None
    }
    /// Replicated bytes of `page` that [`PrefixFamily::page_segments`] stores from GPU0 only:
    /// `(GPU0 range, GPU1 range)` pairs of equal length, copied GPU0 -> GPU1 by
    /// [`PrefixFamily::copy_replicas`] once a host restore landed. Empty: nothing replicated.
    fn page_replicas(&self, page: u32) -> Vec<(DeviceRange, DeviceRange)> {
        let _ = page;
        Vec::new()
    }
    /// As [`PrefixFamily::page_replicas`] for a mark slot.
    fn mark_replicas(&self, slot: MarkSlot) -> Vec<(DeviceRange, DeviceRange)> {
        let _ = slot;
        Vec::new()
    }
    /// Enqueue `copies` (source on GPU0, destination on GPU1) on the destination GPU's stream,
    /// ordered before its next forward pass; [`PrefixFamily::drain`] waits for them.
    fn copy_replicas(&self, copies: &[(DeviceRange, DeviceRange)]) -> Result<(), BoxError> {
        if copies.is_empty() { Ok(()) } else { Err("this family has no replicated snapshot bytes".into()) }
    }
    /// A mark-less family's stand-in for the mark of its host snapshots (the host tier keeps a
    /// tail per snapshot): at most `max(mark_bytes, 1)` bytes of device scratch that host
    /// restores overwrite and nothing reads. Empty (the default): no host snapshots without a
    /// mark.
    fn host_tail(&self) -> Vec<DeviceRange> {
        Vec::new()
    }
    /// [`MarkStore::Pool`]: as [`PrefixFamily::capture`], into the mark's pool `pages` (whose
    /// rows the cache took for it and nothing else reads), laid out in the order
    /// [`PrefixFamily::mark_page_segments`] lists.
    fn capture_pages(&self, pages: &[u32], placement: &Self::Placement, len: usize) -> Result<(), BoxError> {
        let _ = (pages, placement, len);
        Err(POOL_MARKS_UNSUPPORTED.into())
    }
    /// [`MarkStore::Pool`]: as [`PrefixFamily::restore`] with a mark, from the mark in `pages`.
    fn restore_pages(&self, pages: &[u32], placement: &mut Self::Placement, len: usize) -> Result<(), BoxError> {
        let _ = (pages, placement, len);
        Err(POOL_MARKS_UNSUPPORTED.into())
    }
    /// [`MarkStore::Pool`]: device ranges of the mark held in `pages` (host tier), `mark_bytes`
    /// in all, concatenated in this order on the host.
    fn mark_page_segments(&self, pages: &[u32]) -> Result<Vec<DeviceRange>, BoxError> {
        let _ = pages;
        Err(POOL_MARKS_UNSUPPORTED.into())
    }
}

const POOL_MARKS_UNSUPPORTED: &str = "this family keeps its marks in a device arena, not in pool pages";
