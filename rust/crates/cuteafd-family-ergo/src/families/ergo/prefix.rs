//! Exact Ergo full-page and SWA-window ownership on the shared prefix cache.
//! Each rank owns only its admitted KV heads. The common loader's layout is
//! the sole authority for byte counts, record format and positional copies.
use crate::shared::{
    memory::{
        BmsOwner, Tag,
        device::{Allocation, Device},
    },
    prefix::{self, HostCopyEngine, PrefixArgs, Reader, Toggle},
    qwen::scheduler,
};
use anyhow::{Context, Result, ensure};
use cuteafd_engine::{
    prefix::{
        BoxError, DraftPageAttachment, DraftPageId, FamilyLayout, MarkSlot, MarkStore, PrefixCache,
        PrefixConfig, PrefixFamily, ReuseRule, TailCopy,
    },
    reserve::DraftDemand,
};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, NativeLibrary};
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_loader_ergo::{families::ergo::ErgoAttention, families::ergo::ErgoConfig, families::ergo::cache::ErgoCacheLayout, families::ergo::cache::ErgoStateLayout, families::ergo::cache::PAGE_ROWS, families::ergo::cache::StateAt};
use std::rc::Rc;

mod resume;

#[derive(Debug, Clone, Default)]
pub struct Placement {
    pub slot: usize,
    pub pages: Vec<u32>,
    pub len: usize,
}
impl scheduler::Placement for Placement {
    fn len(&self) -> usize {
        self.len
    }
    fn set_len(&mut self, len: usize) {
        self.len = len;
    }
    fn units(&self) -> &[u32] {
        &self.pages
    }
    fn slot(&self) -> i32 {
        self.slot as i32
    }
    fn spans(&self) -> &[cuteafd_core::MediaSpan] {
        &[]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LayerExtent {
    sliding: bool,
    offset: usize,
    bytes: usize,
}

fn extents(
    cfg: &ErgoConfig,
    layout: &ErgoCacheLayout,
    sequences: usize,
    pages: usize,
) -> Result<(Vec<LayerExtent>, usize, usize)> {
    ensure!(
        sequences > 0 && pages > 0,
        "Ergo cache requires admitted slots and pages"
    );
    let state = ErgoStateLayout::new(cfg, layout, sequences as u64)?;
    let full_bytes = pages
        .checked_mul(layout.page_bytes)
        .context("Ergo full layer bytes overflow")?;
    let ring_bytes = sequences
        .checked_mul(layout.ring.rows as usize)
        .and_then(|v| v.checked_mul(layout.sliding_record_bytes as usize))
        .context("Ergo sliding layer bytes overflow")?;
    let (mut full, mut ring) = (0usize, 0usize);
    let layers = cfg
        .attention
        .iter()
        .map(|kind| {
            let sliding = *kind == ErgoAttention::Sliding;
            let (cursor, bytes) = if sliding {
                (&mut ring, ring_bytes)
            } else {
                (&mut full, full_bytes)
            };
            let extent = LayerExtent {
                sliding,
                offset: *cursor,
                bytes,
            };
            *cursor = cursor
                .checked_add(bytes)
                .context("Ergo cache layer extent overflow")?;
            Ok(extent)
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        ring as u64 == state.active_bytes()?
            && full as u64
                == layout.geometry.ranks[0]
                    .persistent_unit_bytes
                    .checked_mul(pages as u64)
                    .context("Ergo KV pool overflow")?,
        "Ergo cache owners disagree with loader layout"
    );
    Ok((layers, full, ring))
}

fn staging_offset(layers: &[LayerExtent], bank: cuteafd_core::BmsStaging, layer: usize) -> Result<usize> {
    ensure!(!layers.get(layer).context("Ergo KV layer index")?.sliding, "Ergo SWA layer has no open page");
    let ordinal = layers[..layer].iter().filter(|e| !e.sliding).count();
    bank.offset(0, ordinal).context("Ergo writer outside admitted staging")
}

/// A partial fork copies just the committed records and the separate header
/// plane. The mark carries the BF16 open rows, never the uncommitted records.
fn tail_ranges(layout: &ErgoCacheLayout, rows: usize) -> [std::ops::Range<usize>; 2] {
    let record = layout.record_bytes as usize;
    let records = PAGE_ROWS as usize * record;
    if rows == 0 {
        [0..0, 0..0]
    } else if rows == PAGE_ROWS as usize {
        [0..layout.page_bytes, 0..0]
    } else {
        [0..rows * record, records..layout.page_bytes]
    }
}

/// Attention and prefix restoration share the same page, ring and optional
/// full-attention open-page allocations.
pub struct RankCache<'a> {
    pub device: Device<'a>,
    pub pool: Rc<Allocation<'a>>,
    pub rings: Rc<Allocation<'a>>,
    staging: Option<Allocation<'a>>,
    layout: ErgoCacheLayout,
    layers: Vec<LayerExtent>,
    sequences: usize,
    pages: usize,
}
impl<'a> RankCache<'a> {
    pub fn allocate(
        device: Device<'a>,
        cfg: &ErgoConfig,
        layout: &ErgoCacheLayout,
        sequences: usize,
        pages: usize,
    ) -> Result<Self> {
        let (layers, full, ring) = extents(cfg, layout, sequences, pages)?;
        let staging = layout.staging.map(|bank| -> Result<_> {
            let owner = bank.owner()?;
            ensure!(owner.name == BmsOwner::OpenPages.name(), "unexpected Ergo staging owner");
            Allocation::bms(device, BmsOwner::OpenPages, usize::try_from(owner.bytes)?,
                Tag::kv("ergo/kv-bms-open-pages"))
        }).transpose()?;
        let pool = Rc::new(Allocation::new(device, full, Tag::kv("ergo/kv-records"))?);
        let rings = Rc::new(Allocation::new(device, ring, Tag::kv("ergo/kv-rings"))?);
        Ok(Self {
            device,
            pool,
            rings,
            staging,
            layout: layout.clone(),
            layers,
            sequences,
            pages,
        })
    }
    pub(super) fn bms_layout(&self, staging: Option<cuteafd_core::BmsStaging>, pages: usize)
        -> Result<Option<cuteafd_core::GqaBmsKvLayout>>
    {
        let layout = self.layout.full_format.bms_layout();
        ensure!(staging == self.layout.staging && staging.is_some() == layout.is_some()
            && (staging.is_none() || self.pages == pages), "Ergo BMS cache and step geometry differ");
        Ok(layout)
    }
    fn bms_staging(&self, layer: usize) -> Result<Buffer> {
        let bank = self.layout.staging.context("Ergo open pages disabled")?;
        let owner = self.staging.as_ref().context("Ergo staging absent")?.buffer;
        let offset = staging_offset(&self.layers, bank, layer)?;
        prefix::view(owner, offset, owner.bytes.checked_sub(offset).context("Ergo staging extent")?)
    }

    /// Static TP1 commit views share the writer's full-layer numbering.
    pub(super) fn bms_commit_planes(&self, owner: crate::shared::bms_kernels::SealOwner)
        -> Result<Vec<Vec<crate::shared::bms_kernels::SealPlane>>>
    {
        let mut layers = Vec::new();
        for (layer, _) in self.layers.iter().enumerate().filter(|(_, e)| !e.sliding) {
            let staging = self.bms_staging(layer)?;
            let pool = self.layer(layer)?;
            // Commits are staging-only. Never retain a wave scratch pointer.
            let planes = owner.layer_planes(staging.ptr, std::ptr::null_mut(), &[pool])?;
            ensure!(planes.len() == 1 && planes[0].pages == i64::try_from(self.pages)?,
                "Ergo commit pool differs from admission");
            layers.push(planes);
        }
        ensure!(self.layout.staging.is_some_and(|b| b.layers == layers.len()),
            "Ergo commit layer count differs from staging");
        Ok(layers)
    }

    /// Prepare the exact writer against this rank's page and open-page owners.
    /// Caller supplies lane-local inputs and workspaces. A sliding layer never
    /// indexes the dense list of full-attention staging planes.
    pub(super) fn bms_post_batch(
        &self,
        layer: usize,
        mut post: cuteafd_ffi::ergo::QkvPostBatch,
        step: &super::storage::BmsStep,
        launch_rows: Buffer,
    ) -> Result<cuteafd_ffi::ergo::bms_post::Batch> {
        let bank = self.layout.staging.context("Ergo open pages disabled")?;
        let (phase, staging_slots) = step.bind(bank, &mut post)?;
        post.cache = self.layer(layer)?;
        let batch = cuteafd_ffi::ergo::bms_post::Batch {
            post, bank, phase, pages: self.pages, staging_slots, launch_rows,
            staging: self.bms_staging(layer)?,
            layout: self.layout.full_format.bms_layout().context("Ergo BMS format absent")?,
        };
        batch.validate()?;
        Ok(batch)
    }
    pub(super) fn sliding_format(&self) -> cuteafd_core::GqaRowServingLayout { self.layout.sliding_format }
    pub(super) fn bms_pages(&self) -> bool { self.layout.staging.is_some() }
    pub fn layout_ring_rows(&self) -> usize { self.layout.ring.rows as usize }
    pub fn layer(&self, index: usize) -> Result<Buffer> {
        let e = self.layers.get(index).context("Ergo KV layer index")?;
        prefix::view(
            if e.sliding {
                self.rings.buffer
            } else {
                self.pool.buffer
            },
            e.offset,
            e.bytes,
        )
    }
}

/// The pooled drafter's page operations the prefix hooks delegate to
/// (`DsparkDrafter`, `Paged { window: Some(W) }`). Ergo adds no page
/// arithmetic of its own: headroom, credit and lifetimes come from the
/// drafter's `DraftPagePool`.
pub trait DraftPages {
    fn admission(&self, origin: usize) -> Option<DraftDemand>;
    fn reservation(&self, slot: usize) -> Option<DraftDemand>;
    fn reservable(&self) -> Option<usize>;
    fn lifetime_rows(&self) -> Option<usize>;
    fn admit_pages(&self, slot: usize, end: usize) -> Result<()>;
    fn capture_pages(&self, slot: usize, frontier: usize, write_frontier: usize)
        -> Result<DraftPageAttachment>;
    fn pages_valid(&self, attachment: &DraftPageAttachment) -> bool;
    fn pages_revocable(&self, attachment: &DraftPageAttachment) -> bool;
    fn retain_pages(&self, attachment: &DraftPageAttachment) -> Result<()>;
    fn release_pages(&self, attachment: &DraftPageAttachment) -> Result<()>;
    fn promote_pages(&self, saved: &DraftPageAttachment) -> Result<DraftPageAttachment>;
    fn restore_pages(&self, slot: usize, attachment: &DraftPageAttachment, write_frontier: usize)
        -> Result<()>;
    fn reset_context(&self, slot: usize, origin: usize) -> Result<()>;
    fn discard_context(&self, slot: usize) -> Result<()>;
    fn quarantine_pages(&self, slot: usize);
    fn page_bytes(&self) -> usize;
    fn page_segments(&self, page: DraftPageId) -> Result<Vec<DeviceRange>>;
    fn draft_records(&self) -> cuteafd_core::DraftRecords;
    /// Retire every queued drafter write (failure cleanup only).
    fn drain(&self) -> Result<()>;
}

impl DraftPages for crate::shared::speculation::block_dspark::DsparkDrafter<'_> {
    fn admission(&self, origin: usize) -> Option<DraftDemand> {
        Self::admission(self, origin)
    }
    fn reservation(&self, slot: usize) -> Option<DraftDemand> {
        Self::reservation(self, slot)
    }
    fn reservable(&self) -> Option<usize> {
        Self::reservable(self)
    }
    fn lifetime_rows(&self) -> Option<usize> {
        Self::lifetime_rows(self)
    }
    fn admit_pages(&self, slot: usize, end: usize) -> Result<()> {
        Self::admit_pages(self, slot, end)
    }
    fn capture_pages(&self, slot: usize, frontier: usize, write_frontier: usize)
        -> Result<DraftPageAttachment> {
        Self::capture_pages(self, slot, frontier, write_frontier)
    }
    fn pages_valid(&self, attachment: &DraftPageAttachment) -> bool {
        Self::pages_valid(self, attachment)
    }
    fn pages_revocable(&self, attachment: &DraftPageAttachment) -> bool {
        Self::pages_revocable(self, attachment)
    }
    fn retain_pages(&self, attachment: &DraftPageAttachment) -> Result<()> {
        Self::retain_pages(self, attachment)
    }
    fn release_pages(&self, attachment: &DraftPageAttachment) -> Result<()> {
        Self::release_pages(self, attachment)
    }
    fn promote_pages(&self, saved: &DraftPageAttachment) -> Result<DraftPageAttachment> {
        Self::promote_pages(self, saved)
    }
    fn restore_pages(&self, slot: usize, attachment: &DraftPageAttachment, write_frontier: usize)
        -> Result<()> {
        Self::restore_pages(self, slot, attachment, write_frontier)
    }
    fn reset_context(&self, slot: usize, origin: usize) -> Result<()> {
        Self::reset_context(self, slot, origin)
    }
    fn discard_context(&self, slot: usize) -> Result<()> {
        Self::discard_context(self, slot)
    }
    fn quarantine_pages(&self, slot: usize) {
        Self::quarantine_pages(self, slot)
    }
    fn page_bytes(&self) -> usize {
        Self::page_bytes(self)
    }
    fn page_segments(&self, page: DraftPageId) -> Result<Vec<DeviceRange>> {
        Self::page_segments(self, page)
    }
    fn draft_records(&self) -> cuteafd_core::DraftRecords {
        Self::draft_records(self)
    }
    fn drain(&self) -> Result<()> {
        Self::drain(self)
    }
}

/// The drafter as the prefix cache holds it: its page operations, and its
/// K/V planes as retained snapshot owners of the host copy engine.
#[derive(Clone)]
pub struct PrefixDrafter<'a> {
    pub pages: Rc<dyn DraftPages + 'a>,
    pub snapshots: Rc<dyn crate::shared::prefix::cuda_copy::SnapshotOwner + 'a>,
}

impl<'a> PrefixDrafter<'a> {
    pub fn dspark(drafter: &Rc<crate::shared::speculation::block_dspark::DsparkDrafter<'a>>) -> Self {
        Self { pages: drafter.clone(), snapshots: drafter.clone() }
    }
}

/// Every `PrefixFamily` draft hook of Ergo, over the optional drafter. With
/// the drafter off each hook is the trait default's behaviour (no pages, no
/// identity), and any attachment is refused.
pub struct PrefixDraft<'d>(Option<Rc<dyn DraftPages + 'd>>);

impl<'d> PrefixDraft<'d> {
    pub fn new(drafter: Option<Rc<dyn DraftPages + 'd>>) -> Self {
        Self(drafter)
    }
    fn drafter(&self) -> Result<&(dyn DraftPages + 'd), BoxError> {
        self.0.as_deref().ok_or_else(|| "Ergo draft attachment on a launch without a drafter".into())
    }
    pub fn records(&self) -> Option<cuteafd_core::DraftRecords> {
        self.0.as_ref().map(|d| d.draft_records())
    }
    pub fn page_bytes(&self) -> usize {
        self.0.as_ref().map_or(0, |d| d.page_bytes())
    }
    pub fn admission(&self, origin: usize) -> Option<DraftDemand> {
        self.0.as_ref()?.admission(origin)
    }
    pub fn demand(&self, p: &Placement) -> Option<DraftDemand> {
        self.0.as_ref()?.reservation(p.slot)
    }
    pub fn reservable(&self) -> Option<usize> {
        self.0.as_ref()?.reservable()
    }
    pub fn lifetime_rows(&self) -> Option<usize> {
        self.0.as_ref()?.lifetime_rows()
    }
    pub fn admit(&self, p: &Placement, capacity: usize) -> Result<(), BoxError> {
        if let Some(d) = &self.0 {
            d.admit_pages(p.slot, capacity)?;
        }
        Ok(())
    }
    pub fn valid(&self, attachment: &DraftPageAttachment) -> bool {
        self.0.as_ref().is_some_and(|d| d.pages_valid(attachment))
    }
    pub fn revocable(&self, attachment: &DraftPageAttachment) -> bool {
        self.0.as_ref().is_some_and(|d| d.pages_revocable(attachment))
    }
    pub fn retain(&self, attachment: &DraftPageAttachment) -> Result<(), BoxError> {
        Ok(self.drafter()?.retain_pages(attachment)?)
    }
    /// Immutable references to `[0, len)`; the partial tail is copied private (COW).
    /// Only the committed frontier publishes: the drafter drains its producers first.
    pub fn capture(&self, p: &Placement, len: usize)
        -> Result<Option<DraftPageAttachment>, BoxError> {
        if p.len != len {
            return Err("Ergo draft capture is not at the committed frontier".into());
        }
        match &self.0 {
            None => Ok(None),
            Some(d) => Ok(Some(d.capture_pages(p.slot, len, len)?)),
        }
    }
    pub fn release(&self, attachment: &DraftPageAttachment) -> Result<(), BoxError> {
        Ok(self.drafter()?.release_pages(attachment)?)
    }
    /// C5: an attachment restores only from origin 0 at the target frontier;
    /// without one the drafter starts cold only at frontier 0.
    pub fn restore(&self, attachment: Option<&DraftPageAttachment>, p: &Placement,
        frontier: usize) -> Result<(), BoxError> {
        match (&self.0, attachment) {
            (None, None) => Ok(()),
            (None, Some(_)) => Err("Ergo draft attachment on a launch without a drafter".into()),
            (Some(d), Some(a)) => {
                if a.origin != 0 || a.frontier != frontier {
                    return Err("Ergo draft prefix differs from the target frontier or origin".into());
                }
                Ok(d.restore_pages(p.slot, a, frontier)?)
            }
            (Some(d), None) => {
                if frontier != 0 {
                    return Err("Ergo drafter requires an exact draft prefix attachment".into());
                }
                Ok(d.reset_context(p.slot, 0)?)
            }
        }
    }
    pub fn promote(&self, saved: &DraftPageAttachment)
        -> Result<DraftPageAttachment, BoxError> {
        Ok(self.drafter()?.promote_pages(saved)?)
    }
    pub fn segments(&self, page: DraftPageId) -> Vec<DeviceRange> {
        self.0.as_ref().map_or_else(Vec::new, |d| d.page_segments(page).expect("admitted Ergo draft page"))
    }
    /// A fresh placement binds the slot's draft context cold at origin 0.
    pub fn bind(&self, p: &Placement) -> Result<(), BoxError> {
        if let Some(d) = &self.0 {
            d.reset_context(p.slot, 0)?;
        }
        Ok(())
    }
    pub fn discard(&self, p: &Placement) -> Result<(), BoxError> {
        if let Some(d) = &self.0 {
            d.discard_context(p.slot)?;
        }
        Ok(())
    }
    /// Keep a live or provisional binding's pages owned forever: no device work.
    pub fn quarantine(&self, p: &Placement) {
        if let Some(d) = &self.0 {
            d.quarantine_pages(p.slot);
        }
    }
    pub fn drain(&self) -> Result<(), BoxError> {
        if let Some(d) = &self.0 {
            d.drain()?;
        }
        Ok(())
    }
}

/// All rank owners/streams stay live for the scheduler; PrefixCopies orders
/// every copy against every registered reader. Host snapshots retain owners.
pub struct ErgoPrefix<'r, 'a> {
    ranks: &'r [RankCache<'a>],
    state: ErgoStateLayout,
    marks: Vec<Rc<Allocation<'a>>>,
    mark_slots: usize,
    mark_bytes: usize,
    page_bytes: usize,
    identity: cuteafd_core::PrefixIdentity,
    copies: prefix::PrefixCopies<'a>,
    draft: PrefixDraft<'a>,
}
impl<'r, 'a> ErgoPrefix<'r, 'a> {
    pub fn new(
        cfg: &ErgoConfig,
        ranks: &'r [RankCache<'a>],
        readers: Vec<Vec<Reader>>,
        mark_slots: usize,
        draft: PrefixDraft<'a>,
    ) -> Result<Self> {
        let first = ranks.first().context("Ergo prefix rank owners absent")?;
        ensure!(
            ranks.len() == first.layout.ranks
                && readers.len() == ranks.len()
                && ranks.iter().all(|r| r.layout == first.layout
                    && r.pages == first.pages
                    && r.sequences == first.sequences)
                && ranks.iter().enumerate().all(|(i, r)| !readers[i].is_empty()
                    && readers[i].iter().all(|s| s.device == r.device.id)),
            "Ergo prefix rank/view/readers differ"
        );
        let state = ErgoStateLayout::new(cfg, &first.layout, first.sequences as u64)?;
        let mark_bytes = usize::try_from(state.mark_bytes()?)?;
        let page_bytes = usize::try_from(first.layout.geometry.ranks[0].persistent_unit_bytes)?;
        let size = mark_bytes
            .checked_mul(mark_slots)
            .context("Ergo mark arena overflow")?;
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("prefix");
        let marks = if mark_slots == 0 {
            Vec::new()
        } else {
            ranks
                .iter()
                .map(|r| {
                    Allocation::new(r.device, size, Tag::prefix("ergo/prefix-marks")).map(Rc::new)
                })
                .collect::<Result<Vec<_>>>()?
        };
        let copies = prefix::PrefixCopies::new(first.device.library, readers)?;
        Ok(Self {
            ranks,
            state,
            marks,
            mark_slots,
            mark_bytes,
            page_bytes,
            identity: first.layout.prefix_identity(cfg).with_draft(draft.records()),
            copies,
            draft,
        })
    }
    fn move_mark(&self, mark: MarkSlot, p: &Placement, len: usize, capture: bool) -> Result<()> {
        ensure!(
            (mark.0 as usize) < self.mark_slots && p.slot < self.ranks[0].sequences,
            "Ergo prefix mark/sequence outside admitted slots"
        );
        let plan = if capture {
            self.state
                .capture(p.slot as u64, len as u64, mark.0 as u64)?
        } else {
            self.state
                .restore(p.slot as u64, len as u64, mark.0 as u64)?
        };
        let mut copy = Vec::new();
        for (rank, cache) in self.ranks.iter().enumerate() {
            let at = |at: StateAt, bytes| -> Result<Buffer> {
                let (owner, offset) = match at {
                    StateAt::Ring(at) => (cache.rings.buffer, at),
                    StateAt::Mark(at) => (self.marks[rank].buffer, at),
                };
                prefix::view(owner, usize::try_from(offset)?, usize::try_from(bytes)?)
            };
            for c in &plan {
                copy.push((rank, at(c.destination, c.bytes)?, at(c.source, c.bytes)?));
            }
        }
        // Build and check every SWA and staging view before publishing any work.
        // Only the TP1 writer has open pages. No partial-rank BMS transfers.
        if let Some(bank) = self.state.staging {
            let [cache] = self.ranks else { anyhow::bail!("Ergo BMS prefix requires a single rank") };
            ensure!(cache.layout.staging == Some(bank), "Ergo prefix staging differs from the admitted bank");
            let live = cache.staging.as_ref().context("Ergo prefix staging absent")?.buffer;
            let slot = bank.offset(p.slot, 0).context("Ergo prefix staging slot")?;
            let sliding = usize::try_from(self.state.sliding_mark_bytes()?)?;
            let segment = bank.mark_segment();
            let bytes = segment.checked_bytes().context("Ergo open-page segment overflow")?;
            ensure!(sliding.checked_add(bytes) == Some(self.mark_bytes),
                "Ergo open-page segment differs from the admitted mark");
            let offset = (mark.0 as usize).checked_mul(self.mark_bytes)
                .and_then(|v| v.checked_add(sliding))
                .context("Ergo open-page mark offset")?;
            let live = prefix::view(live, slot, bytes)?;
            let saved = prefix::view(self.marks[0].buffer, offset, bytes)?;
            if capture {
                // Capture into the unpublished mark first. The shared helper
                // zeroes stale rows, and a failure prevents SWA submission.
                // SAFETY: the bank and mark stay live through the copy drain.
                unsafe { crate::shared::bms_kernels::copy_open_page(
                    &self.copies, cache.device.library, 0, segment, live, saved, len, true,
                ).context("capturing Ergo open-page staging")? };
            } else {
                // Restore the complete saved segment (including zeroed rows)
                // and the SWA windows under a single reader fence.
                copy.push((0, live, saved));
            }
        }
        // SAFETY: the disjoint views belong to retained rank owners. Each
        // source/destination pair was built with the same checked byte count.
        unsafe { self.copies.copy_d2d(&copy) }.context("copying Ergo positional state")
    }
    fn snapshot_owners(&self) -> Vec<Rc<Allocation<'a>>> {
        self.ranks
            .iter()
            .map(|r| r.pool.clone())
            .chain(self.marks.iter().cloned())
            .collect()
    }
    pub fn create_cache(
        cfg: &ErgoConfig,
        ranks: &'r [RankCache<'a>],
        readers: Vec<Vec<Reader>>,
        args: &PrefixArgs,
        lanes: usize,
        context: usize,
        admitted_host_bytes: u64,
        drafter: Option<PrefixDrafter<'a>>,
    ) -> Result<(Self, PrefixCache<HostCopyEngine<'a>, ()>)> {
        ensure!(
            args.prefix_partial == Toggle::Off,
            "Ergo restores exact committed frontiers only"
        );
        let r = ranks.first().context("Ergo prefix rank owners absent")?;
        let state = ErgoStateLayout::new(cfg, &r.layout, r.sequences as u64)?;
        let total_mark = usize::try_from(state.mark_bytes()?)?
            .checked_mul(ranks.len())
            .context("Ergo total mark overflow")?;
        let slots = args.mark_rule_with_host(lanes, admitted_host_bytes > 0).slots(total_mark);
        let family = Self::new(cfg, ranks, readers, slots,
            PrefixDraft::new(drafter.as_ref().map(|d| d.pages.clone())))?;
        let layout = family.layout();
        let mut admitted = args.clone();
        admitted.host_cache_bytes = prefix::HostBudget::Bytes(admitted_host_bytes);
        let host = admitted
            .resolve_host_config(layout, context, lanes)?
            .map(|config| {
                HostCopyEngine::registered_retained(r.device.library, family.snapshot_owners(),
                    drafter.iter().map(|d| d.snapshots.clone()).collect())
                    .map(|copy| (config, copy))
            })
            .transpose()?;
        let host_bytes = host.as_ref().map_or(0, |(config, _)| config.bytes);
        let cache = PrefixCache::new(
            layout,
            PrefixConfig {
                entries: args.prefix_cache_entries,
                mark_slots: slots,
                keep_logits: true,
                min_tokens: args.prefix_cache_min_tokens,
            },
            host,
        )?;
        let tokens = (layout.pages * layout.page_rows) as u64;
        cuteafd_bench::context::set_kv(
            tokens,
            Some(tokens),
            layout.pages as u64,
            &family.identity.to_string(),
            host_bytes,
        );
        Ok((family, cache))
    }
}
impl PrefixFamily for ErgoPrefix<'_, '_> {
    type Placement = Placement;
    /// Ergo's target identity with the drafter's records (`None` when off).
    fn record_format(&self) -> cuteafd_core::PrefixIdentity {
        self.identity
    }
    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        let layout = self.layout();
        cuteafd_engine::prefix::FamilyKvTierSpec::unsupported(
            "ergo",
            cuteafd_engine::prefix::KvTierPageKind::GqaHybridWithMarks,
            true,
            layout.mark_bytes > 0,
            layout.page_owners == cuteafd_engine::prefix::PageOwners::Parity,
            layout.draft_bytes > 0 || layout.draft_page_bytes > 0,
            "ergo carries positional SWA window marks (and optional pooled draft pages / BMS open-page marks); vaulted mark and draft payloads are not yet implemented (#1521)",
        )
    }
    fn admit_draft_pages(&self, p: &mut Placement, capacity: usize) -> Result<(), BoxError> {
        self.draft.admit(p, capacity)
    }
    fn draft_demand(&self, p: &Placement) -> Option<DraftDemand> {
        self.draft.demand(p)
    }
    fn draft_reservable(&self) -> Option<usize> {
        self.draft.reservable()
    }
    fn draft_lifetime_rows(&self) -> Option<usize> {
        self.draft.lifetime_rows()
    }
    fn draft_admission(&self, origin: usize) -> Option<DraftDemand> {
        self.draft.admission(origin)
    }
    fn draft_pages_valid(&self, attachment: &DraftPageAttachment) -> bool {
        self.draft.valid(attachment)
    }
    fn draft_pages_revocable(&self, attachment: &DraftPageAttachment) -> bool {
        self.draft.revocable(attachment)
    }
    fn retain_draft_pages(&self, attachment: &DraftPageAttachment) -> Result<(), BoxError> {
        self.draft.retain(attachment)
    }
    fn capture_draft_pages(&self, p: &Placement, len: usize)
        -> Result<Option<DraftPageAttachment>, BoxError> {
        self.draft.capture(p, len)
    }
    fn release_draft_pages(&self, attachment: &DraftPageAttachment) -> Result<(), BoxError> {
        self.draft.release(attachment)
    }
    fn restore_draft_pages(&self, attachment: Option<&DraftPageAttachment>, p: &mut Placement,
        frontier: usize) -> Result<(), BoxError> {
        self.draft.restore(attachment, p, frontier)
    }
    fn promote_draft_pages(&self, saved: &DraftPageAttachment)
        -> Result<DraftPageAttachment, BoxError> {
        self.draft.promote(saved)
    }
    fn draft_page_segments(&self, page: DraftPageId) -> Vec<DeviceRange> {
        self.draft.segments(page)
    }
    fn quarantine_draft_pages(&self, p: &Placement) {
        self.draft.quarantine(p)
    }
    fn bind(&self, p: &mut Placement) -> Result<(), BoxError> {
        self.draft.bind(p)
    }
    fn discard(&self, p: &mut Placement) -> Result<(), BoxError> {
        self.draft.discard(p)?;
        p.len = 0;
        Ok(())
    }
    fn drain_rollback(&self) -> Result<(), BoxError> {
        self.copies.drain()?;
        self.draft.drain()
    }
    fn layout(&self) -> FamilyLayout {
        FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::of(self.state.staging.is_some(), self.mark_slots > 0),
            page_rows: PAGE_ROWS as usize,
            pages: self.ranks[0].pages,
            page_bytes: self.page_bytes * self.ranks.len(),
            mark_bytes: self.mark_bytes * self.ranks.len(),
            draft_bytes: 0,
            draft_page_bytes: self.draft.page_bytes(),
            rule: ReuseRule::EXACT,
            mark_store: MarkStore::Arena,
            page_owners: Default::default(),
        }
    }
    fn capture_reach(&self) -> usize {
        0
    }
    fn pages<'p>(&self, p: &'p Placement) -> &'p [u32] {
        &p.pages
    }
    fn extend_pages(&self, p: &mut Placement, pages: &[u32]) -> Result<(), BoxError> {
        p.pages.extend_from_slice(pages);
        Ok(())
    }
    fn commit_point(&self, p: &Placement) -> usize {
        p.len
    }
    fn capture(&self, mark: MarkSlot, p: &Placement, len: usize) -> Result<(), BoxError> {
        if p.len != len {
            return Err("Ergo capture is not at the committed frontier".into());
        }
        Ok(self.move_mark(mark, p, len, true)?)
    }
    fn restore(
        &self,
        mark: Option<MarkSlot>,
        p: &mut Placement,
        len: usize,
    ) -> Result<(), BoxError> {
        if len.div_ceil(PAGE_ROWS as usize) > p.pages.len() {
            return Err("Ergo restore exceeds page table".into());
        }
        match mark {
            Some(mark) => self.move_mark(mark, p, len, false)?,
            None if len == 0 => {}
            None => return Err("Ergo exact restore requires a positional mark".into()),
        }
        p.len = len;
        Ok(())
    }
    fn copy_rows(&self, tail: TailCopy) -> Result<(), BoxError> {
        if tail.rows > PAGE_ROWS as usize
            || (tail.from as usize) >= self.ranks[0].pages
            || (tail.to as usize) >= self.ranks[0].pages
        {
            return Err("Ergo tail copy outside admitted pool".into());
        }
        // A same-page refresh preserves every byte. Never enqueue overlapping
        // source and destination ranges on the prefix copy stream.
        if tail.from == tail.to || tail.rows == 0 {
            return Ok(());
        }
        let mut copy = Vec::new();
        for (rank, r) in self.ranks.iter().enumerate() {
            let page = r.layout.page_bytes;
            let ranges = tail_ranges(&r.layout, tail.rows);
            for (layer, e) in r.layers.iter().enumerate().filter(|(_, e)| !e.sliding) {
                let b = r.layer(layer)?;
                debug_assert_eq!(b.bytes, e.bytes);
                for range in ranges.iter().filter(|range| !range.is_empty()) {
                    copy.push((
                        rank,
                        prefix::view(b, tail.to as usize * page + range.start, range.len())?,
                        prefix::view(b, tail.from as usize * page + range.start, range.len())?,
                    ));
                }
            }
        }
        // SAFETY: every view belongs to its rank and all reads are fenced.
        Ok(unsafe { self.copies.copy_d2d(&copy) }?)
    }
    fn drain(&self) -> Result<(), BoxError> {
        Ok(self.copies.drain()?)
    }
    fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
        let mut out = Vec::new();
        for r in self.ranks {
            let bytes = r.layout.page_bytes;
            for e in r.layers.iter().filter(|e| !e.sliding) {
                out.push(DeviceRange {
                    addr: r.pool.buffer.ptr as u64 + (e.offset + page as usize * bytes) as u64,
                    bytes,
                });
            }
        }
        out
    }
    fn mark_segments(&self, mark: MarkSlot) -> Vec<DeviceRange> {
        self.marks
            .iter()
            .map(|a| DeviceRange {
                addr: a.buffer.ptr as u64 + (mark.0 as usize * self.mark_bytes) as u64,
                bytes: self.mark_bytes,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bms_restore_moves_open_rows_and_headers_between_slots() -> Result<(), BoxError> {
        use crate::shared::memory::device::Stream;
        use cuteafd_core::GqaRowServingLayout::*;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.configure_device_flags(&library, 0)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let mut cfg = ErgoConfig::from_hf(&cuteafd_loader_placement::plan::testing::ergo_config())?;
        cfg.layers = 8;
        cfg.attention.truncate(cfg.layers);
        let read = |view: Buffer| -> Result<Vec<u8>> {
            let mut bytes = vec![0; view.bytes];
            stream.copy_d2h(&mut bytes, view)?;
            Ok(bytes)
        };
        for full in [I4m, I8I4m] {
            let layout = ErgoCacheLayout::for_bms_writer(&cfg, full, I8, 2, 64)?;
            let bank = layout.staging.unwrap();
            let ranks = [RankCache::allocate(device, &cfg, &layout, 2, 11)?];
            let rank = &ranks[0];
            let readers = vec![vec![Reader { device: 0, stream: stream.raw }]];
            let mut family = ErgoPrefix::new(&cfg, &ranks, readers, 2, PrefixDraft::new(None))?;
            assert_eq!(family.layout().open_page, cuteafd_core::prefix::OpenPageRows::CarriedByMark);
            assert_eq!(family.layout().mark_bytes, layout.total_mark_bytes as usize);
            assert_eq!(family.page_segments(1).iter().map(|s| s.bytes).sum::<usize>(), family.layout().page_bytes);
            let staging = rank.staging.as_ref().unwrap().buffer;
            let original = prefix::view(staging, 0, bank.slot_bytes()?)?;
            let destination = prefix::view(staging, bank.slot_bytes()?, bank.slot_bytes()?)?;
            let bytes = (0..original.bytes).map(|v| (v % 251 + 1) as u8).collect::<Vec<_>>();
            let poison = vec![0xff; destination.bytes];
            let full_layers: Vec<_> = rank.layers.iter().enumerate().filter(|(_, e)| !e.sliding)
                .map(|(index, _)| index).collect();
            assert_eq!(staging_offset(&rank.layers, bank, full_layers[1])?, bank.layer_bytes()?);
            let swa = rank.layers.iter().position(|e| e.sliding).unwrap();
            assert!(staging_offset(&rank.layers, bank, swa).is_err());
            let lane = Allocation::new(device, 6 * 32768, Tag::workspace("ergo/writer-test"))?;
            let input = |i: usize| prefix::view(lane.buffer, i * 32768, 32768);
            let post = cuteafd_ffi::ergo::QkvPostBatch {
                rows: 1, qkv: input(0)?, q_weight: input(1)?, k_weight: input(1)?,
                positions: input(2)?, slots: input(2)?, cos: input(2)?, sin: input(2)?,
                query: input(3)?, cache: Buffer::default(),
            };
            use super::super::storage::{Metadata, Sequence, StepStorage};
            let tables = cuteafd_loader_ergo::placement::families::ergo::step_tables(128, 64, 256, 1, &layout)?;
            let storage = StepStorage::allocate(device, tables, stream.raw)?;
            let sequence = Sequence { slot: 1, start: 0, rows: 1, pages: &[0], call_end: None };
            let metadata = Metadata::build(&tables, &[sequence], rank.layout_ring_rows(), 2, rank.pages, 256, true)?;
            let step = storage.upload(0, &metadata, stream.raw)?.unwrap();
            let batch = rank.bms_post_batch(full_layers[1], post, &step, input(5)?)?;
            assert_eq!(batch.staging_slots.ptr, storage.plane(0, "staging_slots")?.ptr);
            assert_eq!(read(prefix::view(batch.staging_slots, 0, 4)?)?, 1i32.to_ne_bytes());
            let longer = cuteafd_ffi::ergo::QkvPostBatch { rows: 2, ..post };
            assert!(rank.bms_post_batch(full_layers[1], longer, &step, input(5)?).is_err());
            assert_eq!(batch.post.positions.ptr, storage.plane(0, "positions")?.ptr);
            assert_eq!(batch.post.slots.ptr, storage.plane(0, "page_slots")?.ptr);
            assert_eq!(batch.post.cache.ptr, rank.layer(full_layers[1])?.ptr);
            assert_eq!(batch.staging.ptr, staging.ptr.wrapping_byte_add(bank.layer_bytes()?));
            assert!(rank.bms_post_batch(swa, post, &step, input(5)?).is_err());
            let swa_plane = rank.layer(swa)?;
            let swa_source = prefix::view(swa_plane, 0, layout.sliding_record_bytes as usize)?;
            let swa_target = prefix::view(swa_plane, swa_plane.bytes / 2, swa_source.bytes)?;
            for len in [64, 65, 77, 127] {
                library.copy_h2d(swa_source, &bytes[..swa_source.bytes])?;
                library.cuda_zero_bytes(swa_target, swa_target.bytes)?;
                library.copy_h2d(original, &bytes)?;
                library.copy_h2d(destination, &poison)?;
                let source = Placement { slot: 0, pages: vec![0, 1], len };
                let mut restored = Placement { slot: 1, pages: vec![2, 3], len: 0 };
                family.capture(MarkSlot(1), &source, len)?;
                family.drain()?;
                library.cuda_zero_bytes(original, original.bytes)?;
                family.restore(Some(MarkSlot(1)), &mut restored, len)?;
                family.drain()?;
                assert_eq!(restored.len, len);
                assert_eq!(read(swa_target)?, &bytes[..swa_source.bytes]);
                let mut expected = bytes.clone();
                for layer in expected.chunks_exact_mut(bank.layer_bytes()?) {
                    layer[len % 64 * bank.channels * 2..].fill(0);
                }
                assert_eq!(read(destination)?, expected);
            }
            // A malformed staging segment cannot partially update either
            // the live rings on restore or the saved SWA window on capture.
            let source = Placement { slot: 0, pages: vec![0, 1], len: 77 };
            let mut restored = Placement { slot: 1, pages: vec![2, 3], len: 0 };
            library.copy_h2d(original, &bytes)?;
            family.capture(MarkSlot(1), &source, source.len)?;
            family.drain()?;
            library.cuda_zero_bytes(swa_source, swa_source.bytes)?;
            library.cuda_zero_bytes(swa_target, swa_target.bytes)?;
            library.copy_h2d(destination, &poison)?;
            family.mark_bytes -= 1;
            let error = family.restore(Some(MarkSlot(1)), &mut restored, source.len).unwrap_err();
            assert!(error.to_string().contains("admitted mark"));
            assert_eq!(restored.len, 0);
            assert!(family.capture(MarkSlot(1), &source, source.len).is_err());
            family.drain()?;
            assert!(read(swa_target)?.iter().all(|&b| b == 0));
            assert_eq!(read(destination)?, poison);
            family.mark_bytes += 1;
            family.restore(Some(MarkSlot(1)), &mut restored, source.len)?;
            family.drain()?;
            assert_eq!(read(swa_target)?, &bytes[..swa_source.bytes]);
            let pool = rank.layer(full_layers[1])?;
            let source = prefix::view(pool, layout.page_bytes, layout.page_bytes)?;
            let target = prefix::view(pool, 3 * layout.page_bytes, layout.page_bytes)?;
            let records = 64 * layout.record_bytes as usize;
            assert!(records < layout.page_bytes);
            library.copy_h2d(source, &bytes[..source.bytes])?;
            family.copy_rows(TailCopy { from: 1, to: 1, rows: 63, owner: None })?;
            assert_eq!(read(source)?, &bytes[..source.bytes]);
            assert!(family.copy_rows(TailCopy { from: 11, to: 11, rows: 63, owner: None }).is_err());
            for rows in [1, 63, 64] {
                library.cuda_zero_bytes(target, target.bytes)?;
                family.copy_rows(TailCopy { from: 1, to: 3, rows, owner: None })?;
                family.drain()?;
                let mut expected = bytes[..source.bytes].to_vec();
                expected[rows * layout.record_bytes as usize..records].fill(0);
                assert_eq!(read(target)?, expected);
            }

            // Golden readback at 576+13 wraps SWA. Share nine complete pages
            // and copy the tail from physical page 1 to physical page 3.
            let source = Placement { slot: 0, pages: vec![0, 2, 4, 5, 6, 7, 8, 9, 10, 1], len: 589 };
            let mut restored = Placement { slot: 1, pages: source.pages.clone(), len: 0 };
            restored.pages[9] = 3;
            library.cuda_zero_bytes(rank.rings.buffer, rank.rings.buffer.bytes)?;
            library.cuda_zero_bytes(rank.pool.buffer, rank.pool.buffer.bytes)?;
            library.copy_h2d(swa_source, &bytes[..swa_source.bytes])?;
            let page = prefix::view(pool, layout.page_bytes, layout.page_bytes)?;
            library.copy_h2d(page, &bytes[..page.bytes])?;
            let before = family.resume_state(&source)?;
            family.capture(MarkSlot(1), &source, source.len)?;
            family.copy_rows(TailCopy { from: 1, to: 3, rows: 13, owner: None })?;
            family.restore(Some(MarkSlot(1)), &mut restored, source.len)?;
            let live = 13 * layout.record_bytes as usize;
            let open = 13 * bank.channels * 2;
            let checked = family.check_resume_state(&before, &restored)?;
            assert_eq!(checked.0, cfg.full_layers() * (live + layout.page_bytes - records + open)
                + cfg.sliding_layers() * cfg.window * swa_source.bytes);
            assert_eq!(checked.1, cfg.full_layers() * 9 * layout.page_bytes);
            let change = |buffer, offset| -> Result<_> {
                let view = prefix::view(buffer, offset, 1)?;
                let byte = read(view)?[0];
                library.copy_h2d(view, &[byte ^ 1])?;
                Ok((view, byte))
            };
            // Ignore uncommitted records, stale staging, and SWA append slack.
            change(target, live)?;
            change(destination, open)?;
            change(swa_plane, swa_plane.bytes / 2 + 13 * swa_source.bytes)?;
            assert_eq!(family.check_resume_state(&before, &restored)?, checked);
            for (view, offset, region) in [
                (pool, layout.page_bytes - 1, "complete page"),
                (target, live - 1, "Records"),
                (target, records, "Headers"),
                (destination, bank.layer_bytes()? + open - 1, "Staging"),
                (swa_target, 0, "Sliding"),
                (swa_plane, swa_plane.bytes - 1, "Sliding"),
            ] {
                let (byte_view, original) = change(view, offset)?;
                let error = family.check_resume_state(&before, &restored).unwrap_err();
                assert!(error.to_string().contains(region), "{error}");
                library.copy_h2d(byte_view, &[original])?;
            }
            restored.pages[9] = 1;
            assert!(family.check_resume_state(&before, &restored).unwrap_err().to_string().contains("aliases"));
        }
        Ok(())
    }

    #[test]
    fn rank_extents_match_planner_for_mixed_records() -> Result<()> {
        use cuteafd_core::GqaRowServingLayout::*;
        let cfg = ErgoConfig::from_hf(&cuteafd_loader_placement::plan::testing::ergo_config())?;
        for ranks in [1, 2] {
            for full in [Bf16, Fp8, I8] {
                for sliding in [Bf16, Fp8, I8] {
                    let layout = ErgoCacheLayout::with_formats(&cfg, ranks, full, sliding)?;
                    let (layers, pool, rings) = extents(&cfg, &layout, 3, 29)?;
                    assert_eq!(layers.len(), cfg.layers);
                    assert_eq!(pool, 16 * 29 * 64 * layout.record_bytes as usize);
                    assert_eq!(rings, 48 * 3 * 576 * layout.sliding_record_bytes as usize);
                    assert_eq!(
                        layers
                            .iter()
                            .filter(|e| !e.sliding)
                            .map(|e| e.bytes)
                            .sum::<usize>(),
                        pool
                    );
                    assert_eq!(
                        layers
                            .iter()
                            .filter(|e| e.sliding)
                            .map(|e| e.bytes)
                            .sum::<usize>(),
                        rings
                    );
                    let state = ErgoStateLayout::new(&cfg, &layout, 3)?;
                    for frontier in [1, 511, 512, 575, 576, 1025] {
                        let c = state.capture(2, frontier, 1)?;
                        let r = state.restore(2, frontier, 1)?;
                        assert_eq!(
                            c.iter().map(|c| c.bytes).sum::<u64>(),
                            frontier.min(512) * 48 * layout.sliding_record_bytes
                        );
                        assert!(c.iter().zip(r).all(|(c, r)| c.source == r.destination
                            && c.destination == r.source
                            && c.bytes == r.bytes));
                    }
                }
            }
        }
        Ok(())
    }

    /// The drafter's page hooks exactly as `DsparkDrafter` binds them to its
    /// `DraftPagePool` (block_dspark.rs `reset_context` .. `restore_pages`),
    /// minus the device copies, under a fixed page budget. `log` records the
    /// rollback-relevant calls in order; `fail_*` inject a failure after the
    /// real pool operation has taken effect (a partially applied stage).
    struct PoolPages {
        state: std::cell::RefCell<PoolState>,
        block: usize,
        log: std::cell::RefCell<Vec<&'static str>>,
        fail_bind: std::cell::Cell<bool>,
        fail_admit: std::cell::Cell<bool>,
        fail_drain: std::cell::Cell<bool>,
        /// Page table of each binding at the moment it was quarantined.
        quarantined: std::cell::RefCell<Vec<i32>>,
    }
    struct PoolState {
        draft_pool: cuteafd_engine::prefix::DraftPagePool,
        bindings: Vec<Option<cuteafd_engine::prefix::DraftBinding>>,
    }
    impl PoolState {
        fn binding(&self, slot: usize) -> Result<cuteafd_engine::prefix::DraftBinding> {
            self.bindings.get(slot).copied().flatten().context("unbound draft slot")
        }
        fn discard(&mut self, slot: usize) -> Result<()> {
            if let Some(binding) = self.bindings[slot].take() {
                self.draft_pool.release(binding)?;
            }
            Ok(())
        }
    }
    const LAYOUT: u64 = 0xe590;
    impl PoolPages {
        fn new(pages: usize, slots: usize, context: usize) -> Rc<Self> {
            let pool = cuteafd_engine::prefix::DraftPagePool::new(pages * 64, slots, context, LAYOUT).unwrap();
            Rc::new(Self {
                state: std::cell::RefCell::new(PoolState { draft_pool: pool, bindings: vec![None; slots] }),
                block: 8,
                log: Default::default(),
                fail_bind: Default::default(),
                fail_admit: Default::default(),
                fail_drain: Default::default(),
                quarantined: Default::default(),
            })
        }
        fn note(&self, call: &'static str) {
            self.log.borrow_mut().push(call);
        }
        fn free(&self) -> usize {
            self.state.borrow().draft_pool.free()
        }
        /// Canonical producer rows: reserve then commit every row (an accepted step).
        fn write(&self, slot: usize, rows: usize) -> Result<()> {
            let mut state = self.state.borrow_mut();
            let binding = state.binding(slot)?;
            let start = state.draft_pool.frontier(binding)?.1;
            let reservation = state.draft_pool.reserve(binding, start, rows)?;
            Ok(state.draft_pool.commit(reservation, rows)?)
        }
        fn table(&self, slot: usize) -> Vec<i32> {
            let state = self.state.borrow();
            state.draft_pool.committed_page_table(state.binding(slot).unwrap()).unwrap()
        }
    }
    impl DraftPages for PoolPages {
        fn admission(&self, origin: usize) -> Option<DraftDemand> {
            Some(DraftDemand { origin, headroom: self.block.div_ceil(cuteafd_engine::prefix::DRAFT_PAGE_ROWS) + 1, held: 0 })
        }
        fn reservation(&self, slot: usize) -> Option<DraftDemand> {
            let state = self.state.borrow();
            state.draft_pool.reservation(state.binding(slot).ok()?, self.block).ok()
        }
        fn reservable(&self) -> Option<usize> {
            Some(self.state.borrow().draft_pool.reservable())
        }
        fn lifetime_rows(&self) -> Option<usize> {
            Some(self.state.borrow().draft_pool.lifetime_rows(self.block))
        }
        fn admit_pages(&self, slot: usize, end: usize) -> Result<()> {
            let mut state = self.state.borrow_mut();
            let binding = state.binding(slot)?;
            state.draft_pool.admit(binding, end, self.block)?;
            self.note("draft.admit");
            if self.fail_admit.get() {
                self.note("!admit");
                anyhow::bail!("injected draft-admit failure after the credit was taken");
            }
            Ok(())
        }
        fn capture_pages(&self, slot: usize, frontier: usize, write_frontier: usize) -> Result<DraftPageAttachment> {
            let mut state = self.state.borrow_mut();
            let binding = state.binding(slot)?;
            ensure!(state.draft_pool.frontier(binding)?.1 == frontier, "frontier differs");
            let (snapshot, _) = state.draft_pool.capture_writable(binding, write_frontier)?;
            Ok(state.draft_pool.attachment(snapshot)?)
        }
        fn pages_valid(&self, attachment: &DraftPageAttachment) -> bool {
            self.state.borrow().draft_pool.check_attachment(attachment).is_ok()
        }
        fn pages_revocable(&self, attachment: &DraftPageAttachment) -> bool {
            self.state.borrow().draft_pool.snapshot_revocable(attachment.snapshot)
        }
        fn retain_pages(&self, attachment: &DraftPageAttachment) -> Result<()> {
            let mut state = self.state.borrow_mut();
            state.draft_pool.check_attachment(attachment)?;
            Ok(state.draft_pool.retain_snapshot(attachment.snapshot)?)
        }
        fn release_pages(&self, attachment: &DraftPageAttachment) -> Result<()> {
            let mut state = self.state.borrow_mut();
            state.draft_pool.check_attachment(attachment)?;
            Ok(state.draft_pool.release_snapshot(attachment.snapshot)?)
        }
        fn promote_pages(&self, saved: &DraftPageAttachment) -> Result<DraftPageAttachment> {
            Ok(self.state.borrow_mut().draft_pool.promote(saved)?)
        }
        fn restore_pages(&self, slot: usize, attachment: &DraftPageAttachment, write_frontier: usize) -> Result<()> {
            let mut state = self.state.borrow_mut();
            state.draft_pool.check_attachment(attachment)?;
            state.draft_pool.pin_snapshot(attachment.snapshot)?;
            state.discard(slot)?;
            let (binding, _) = match state.draft_pool.restore_writable(slot, attachment.snapshot, attachment.frontier,
                write_frontier) {
                Ok(restored) => restored,
                Err(error) => {
                    state.draft_pool.unpin_snapshot(attachment.snapshot)?;
                    return Err(error.into());
                }
            };
            state.bindings[slot] = Some(binding);
            self.note("draft.restore");
            Ok(state.draft_pool.unpin_snapshot(attachment.snapshot)?)
        }
        fn reset_context(&self, slot: usize, origin: usize) -> Result<()> {
            let mut state = self.state.borrow_mut();
            state.discard(slot)?;
            state.bindings[slot] = Some(state.draft_pool.bind(slot, origin)?);
            self.note("draft.bind");
            if self.fail_bind.get() {
                self.note("!bind");
                anyhow::bail!("injected bind failure after the slot was bound");
            }
            Ok(())
        }
        fn discard_context(&self, slot: usize) -> Result<()> {
            self.note("draft.discard");
            self.state.borrow_mut().discard(slot)
        }
        fn quarantine_pages(&self, slot: usize) {
            self.note("draft.quarantine");
            let mut state = self.state.borrow_mut();
            if let Some(binding) = state.bindings.get(slot).copied().flatten() {
                let table = state.draft_pool.committed_page_table(binding).unwrap();
                self.quarantined.borrow_mut().extend(table);
                state.draft_pool.quarantine(binding).unwrap();
            }
        }
        fn page_bytes(&self) -> usize {
            64 * 1056 * 10
        }
        fn page_segments(&self, _: DraftPageId) -> Result<Vec<DeviceRange>> {
            Ok(Vec::new())
        }
        fn draft_records(&self) -> cuteafd_core::DraftRecords {
            cuteafd_core::DraftRecords::new(cuteafd_core::DraftSpecies::BlockDspark,
                cuteafd_core::KvRecords::gqa_planes(cuteafd_core::GqaPlaneKvLayout::Fp8, 8, 128))
        }
        fn drain(&self) -> Result<()> {
            self.note("draft.drain");
            if self.fail_drain.get() {
                self.note("!drain");
                anyhow::bail!("injected drafter drain failure");
            }
            Ok(())
        }
    }

    fn drafted(pages: &Rc<PoolPages>) -> PrefixDraft<'static> {
        PrefixDraft::new(Some(pages.clone() as Rc<dyn DraftPages>))
    }
    fn placement(slot: usize, len: usize) -> Placement {
        Placement { slot, pages: Vec::new(), len }
    }
    fn exhausted(error: BoxError) -> String {
        error.to_string()
    }

    /// C1: every headroom figure is the shared helper's `block.div_ceil(64) + 1`.
    #[test]
    fn c1_headroom_and_lifetimes_come_from_the_drafter_pool() -> Result<(), BoxError> {
        let pages = PoolPages::new(64, 2, 4096);
        let draft = drafted(&pages);
        assert_eq!(draft.admission(128), Some(DraftDemand { origin: 128, headroom: 2, held: 0 }));
        assert_eq!(draft.lifetime_rows(), Some(pages.state.borrow().draft_pool.lifetime_rows(8)));
        assert_eq!(draft.reservable(), Some(64));
        let p = placement(0, 0);
        draft.bind(&p)?;
        draft.admit(&p, 1000)?;
        // pages(1000) = 16 plus the two-page proposal/tail credit.
        assert_eq!(draft.demand(&p), Some(DraftDemand { origin: 0, headroom: 2, held: 18 }));
        assert_eq!(draft.reservable(), Some(64 - 18));
        assert_eq!(draft.page_bytes(), 64 * 1056 * 10);
        let off = PrefixDraft::new(None);
        assert_eq!((off.admission(0), off.demand(&p), off.reservable(), off.lifetime_rows(), off.page_bytes()),
            (None, None, None, None, 0));
        off.admit(&p, 1000)?;
        Ok(())
    }

    /// C2 (a): one page short of `pages(end) + 2` refuses exactly as the pool does.
    #[test]
    fn c2a_underfunded_admission_refuses_with_the_helper_shortfall() -> Result<(), BoxError> {
        let short = PoolPages::new(17, 1, 4096);
        let draft = drafted(&short);
        let p = placement(0, 0);
        draft.bind(&p)?;
        let error = exhausted(draft.admit(&p, 1000).unwrap_err());
        let expected = cuteafd_engine::prefix::PoolExhausted { needed: 18, free: 17, capacity: 17 };
        assert_eq!(error, expected.to_string());
        assert_eq!(short.free(), 17);
        let funded = PoolPages::new(18, 1, 4096);
        let draft = drafted(&funded);
        draft.bind(&p)?;
        draft.admit(&p, 1000)?;
        assert_eq!(draft.reservable(), Some(0));
        Ok(())
    }

    /// C2 (b): a 64k+1 frontier captures its partial tail copy-on-write; the
    /// restored continuation drafts into its own tail page.
    #[test]
    fn c2b_partial_tail_is_copied_and_never_shared_mutable() -> Result<(), BoxError> {
        let pages = PoolPages::new(64, 2, 4096);
        let draft = drafted(&pages);
        let live = placement(0, 129);
        draft.bind(&live)?;
        draft.admit(&live, 1024)?;
        pages.write(0, 129)?;
        assert!(draft.capture(&placement(0, 128), 129).is_err(), "only the committed frontier publishes");
        let attachment = draft.capture(&live, 129)?.unwrap();
        assert_eq!((attachment.origin, attachment.frontier, attachment.pages.len()), (0, 129, 3));
        let source = pages.table(0);
        // Full pages are shared immutable; the tail is a private copy.
        assert_eq!(attachment.pages[..2].iter().map(|p| p.index as i32).collect::<Vec<_>>(), source[..2]);
        assert_ne!(attachment.pages[2].index as i32, source[2]);
        assert!(draft.valid(&attachment));
        draft.retain(&attachment)?;
        assert!(draft.revocable(&attachment));
        let restored = placement(1, 129);
        draft.restore(Some(&attachment), &restored, 129)?;
        draft.admit(&restored, 1024)?;
        let table = pages.table(1);
        assert_eq!(table[..2], source[..2]);
        assert!(table[2] != source[2] && table[2] != attachment.pages[2].index as i32);
        // Continue with drafts: a proposal block, then an accepted step.
        pages.write(1, 9)?;
        assert_eq!(pages.state.borrow().draft_pool.frontier(pages.state.borrow().binding(1)?)?, (0, 138));
        assert!(draft.valid(&attachment), "the snapshot is untouched by the continuation");
        draft.release(&attachment)?;
        assert!(!draft.valid(&attachment));
        Ok(())
    }

    /// C2 (c): concurrent admissions overrunning `reservable` by one page:
    /// the last refuses and the earlier reservations stand.
    #[test]
    fn c2c_overrun_refuses_the_last_admission_only() -> Result<(), BoxError> {
        let pages = PoolPages::new(30, 3, 4096);
        let draft = drafted(&pages);
        let (a, b, c) = (placement(0, 0), placement(1, 0), placement(2, 0));
        for p in [&a, &b, &c] {
            draft.bind(p)?;
        }
        draft.admit(&a, 640)?; // 10 + 2
        draft.admit(&b, 384)?; // 6 + 2
        let before = (draft.demand(&a), draft.demand(&b));
        assert_eq!(draft.reservable(), Some(10));
        // 9 + 2 = 11 pages: one more than reservable.
        assert!(draft.admit(&c, 576).is_err());
        assert_eq!((draft.demand(&a), draft.demand(&b)), before);
        assert_eq!(draft.reservable(), Some(10));
        draft.admit(&c, 512)?; // 8 + 2 fits exactly
        assert_eq!(draft.reservable(), Some(0));
        Ok(())
    }

    /// C2 (d): the context-limit edge and the 8-row block against 64-row pages.
    #[test]
    fn c2d_context_limit_and_block_page_edges() -> Result<(), BoxError> {
        let pages = PoolPages::new(64, 1, 1024);
        let draft = drafted(&pages);
        let p = placement(0, 0);
        draft.bind(&p)?;
        draft.admit(&p, 1024)?;
        assert_eq!(draft.demand(&p).unwrap().held, 16 + 2);
        assert!(draft.admit(&p, 1025).is_err(), "admission past the context limit");
        for (end, held) in [(64, 3), (65, 4), (128, 4), (8, 3)] {
            draft.bind(&p)?;
            draft.admit(&p, end)?;
            assert_eq!(draft.demand(&p).unwrap(), DraftDemand { origin: 0, headroom: 2, held }, "end {end}");
        }
        // A full proposal block at a page edge stays inside the credit.
        draft.bind(&p)?;
        draft.admit(&p, 64)?;
        pages.write(0, 63)?;
        pages.write(0, 9)?;
        assert_eq!(pages.table(0).len(), 2);
        Ok(())
    }

    /// Ergo's target device work (`PrefixCopies`) as a call log.
    struct TargetCopies(Rc<PoolPages>);
    impl TargetCopies {
        fn drain(&self) -> Result<()> {
            self.0.note("target.drain");
            Ok(())
        }
    }

    /// Ergo's prefix family with its device-free parts kept and its device
    /// copies logged. Every draft hook and `bind`/`discard`/`drain_rollback`
    /// is `ErgoPrefix`'s body verbatim (the C3 test checks the source), so
    /// the shared `PrefixCache` drives exactly Ergo's rollback hooks.
    struct ErgoHooks {
        pages: usize,
        draft: PrefixDraft<'static>,
        copies: TargetCopies,
        fail_copy: std::cell::Cell<bool>,
        fail_restore: std::cell::Cell<bool>,
    }
    impl PrefixFamily for ErgoHooks {
        type Placement = Placement;
        fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
            let layout = self.layout();
            cuteafd_engine::prefix::FamilyKvTierSpec::test_only(
                "ergo_hooks_test",
                layout.page_rows,
                layout.mark_bytes > 0,
                layout.page_owners == cuteafd_engine::prefix::PageOwners::Parity,
                layout.draft_bytes > 0 || layout.draft_page_bytes > 0,
            )
        }
        fn admit_draft_pages(&self, p: &mut Placement, capacity: usize) -> Result<(), BoxError> {
            self.draft.admit(p, capacity)
        }
        fn draft_demand(&self, p: &Placement) -> Option<DraftDemand> {
            self.draft.demand(p)
        }
        fn draft_reservable(&self) -> Option<usize> {
            self.draft.reservable()
        }
        fn draft_lifetime_rows(&self) -> Option<usize> {
            self.draft.lifetime_rows()
        }
        fn draft_admission(&self, origin: usize) -> Option<DraftDemand> {
            self.draft.admission(origin)
        }
        fn draft_pages_valid(&self, attachment: &DraftPageAttachment) -> bool {
            self.draft.valid(attachment)
        }
        fn draft_pages_revocable(&self, attachment: &DraftPageAttachment) -> bool {
            self.draft.revocable(attachment)
        }
        fn retain_draft_pages(&self, attachment: &DraftPageAttachment) -> Result<(), BoxError> {
            self.draft.retain(attachment)
        }
        fn capture_draft_pages(&self, p: &Placement, len: usize)
            -> Result<Option<DraftPageAttachment>, BoxError> {
            self.draft.capture(p, len)
        }
        fn release_draft_pages(&self, attachment: &DraftPageAttachment) -> Result<(), BoxError> {
            self.draft.release(attachment)
        }
        fn restore_draft_pages(&self, attachment: Option<&DraftPageAttachment>, p: &mut Placement,
            frontier: usize) -> Result<(), BoxError> {
            self.draft.restore(attachment, p, frontier)
        }
        fn promote_draft_pages(&self, saved: &DraftPageAttachment)
            -> Result<DraftPageAttachment, BoxError> {
            self.draft.promote(saved)
        }
        fn draft_page_segments(&self, page: DraftPageId) -> Vec<DeviceRange> {
            self.draft.segments(page)
        }
        fn quarantine_draft_pages(&self, p: &Placement) {
            self.draft.quarantine(p)
        }
        fn bind(&self, p: &mut Placement) -> Result<(), BoxError> {
            self.draft.bind(p)
        }
        fn discard(&self, p: &mut Placement) -> Result<(), BoxError> {
            self.draft.discard(p)?;
            p.len = 0;
            Ok(())
        }
        fn drain_rollback(&self) -> Result<(), BoxError> {
            self.copies.drain()?;
            self.draft.drain()
        }
        fn layout(&self) -> FamilyLayout {
            FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
                page_rows: PAGE_ROWS as usize,
                pages: self.pages,
                page_bytes: 64,
                mark_bytes: 64,
                draft_bytes: 0,
                draft_page_bytes: self.draft.page_bytes(),
                rule: ReuseRule::EXACT,
                mark_store: MarkStore::Arena,
                page_owners: Default::default(),
            }
        }
        fn pages<'p>(&self, p: &'p Placement) -> &'p [u32] {
            &p.pages
        }
        fn extend_pages(&self, p: &mut Placement, pages: &[u32]) -> Result<(), BoxError> {
            p.pages.extend_from_slice(pages);
            Ok(())
        }
        fn commit_point(&self, p: &Placement) -> usize {
            p.len
        }
        fn capture(&self, _: MarkSlot, p: &Placement, len: usize) -> Result<(), BoxError> {
            if p.len != len {
                return Err("Ergo capture is not at the committed frontier".into());
            }
            self.copies.0.note("capture");
            Ok(())
        }
        fn restore(&self, mark: Option<MarkSlot>, p: &mut Placement, len: usize) -> Result<(), BoxError> {
            self.copies.0.note("restore_with");
            if self.fail_restore.get() {
                self.copies.0.note("!restore");
                return Err("injected restore_with failure".into());
            }
            if len.div_ceil(PAGE_ROWS as usize) > p.pages.len() || (mark.is_none() && len != 0) {
                return Err("Ergo restore outside its page table or without a mark".into());
            }
            p.len = len;
            Ok(())
        }
        fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> {
            self.copies.0.note("copy");
            if self.fail_copy.get() {
                self.copies.0.note("!copy");
                return Err("injected COW copy failure".into());
            }
            Ok(())
        }
        fn drain(&self) -> Result<(), BoxError> {
            Ok(self.copies.drain()?)
        }
        fn page_segments(&self, _: u32) -> Vec<DeviceRange> {
            Vec::new()
        }
        fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> {
            Vec::new()
        }
    }

    /// `ErgoPrefix`'s body of `hook` in the impl after `header`, whitespace-normalised.
    fn hook_body(header: &str, hook: &str, indent: &str) -> String {
        let source = include_str!("prefix.rs");
        let family = source.split(header).nth(1).unwrap_or_else(|| panic!("{header} missing"));
        let body = family.split(hook).nth(1).unwrap_or_else(|| panic!("{hook} missing"))
            .split(&format!("\n{indent}fn ")).next().unwrap();
        body.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    /// The cleanup after each injected failure: a proved drain of the target
    /// and the drafter, then `discard`.
    fn assert_drained_then_discarded(log: &[&str]) {
        let failures: Vec<_> = log.iter().enumerate()
            .filter(|(_, c)| matches!(**c, "!bind" | "!copy" | "!restore" | "!admit")).collect();
        assert!(!failures.is_empty(), "no failure was injected: {log:?}");
        for (i, failure) in failures {
            assert_eq!(&log[i + 1..i + 4], ["target.drain", "draft.drain", "draft.discard"],
                "rollback after {failure}: {log:?}");
        }
    }

    /// C3: injected bind, COW copy, `restore_with` and draft-admit failures in
    /// the shared `PrefixCache` cold-admission and restore paths, over Ergo's
    /// hooks and a real `DraftPagePool`. A proved drain precedes `discard` and
    /// returns the target and draft free counts exactly; a failed drain
    /// quarantines the binding, whose pages are never handed out again.
    #[test]
    fn c3_refusals_roll_back_to_equal_free_counts_or_quarantine() -> Result<(), BoxError> {
        for hook in ["fn admit_draft_pages(", "fn draft_demand(", "fn draft_reservable(",
            "fn draft_lifetime_rows(", "fn draft_admission(", "fn draft_pages_valid(",
            "fn draft_pages_revocable(", "fn retain_draft_pages(", "fn capture_draft_pages(",
            "fn release_draft_pages(", "fn restore_draft_pages(", "fn promote_draft_pages(",
            "fn draft_page_segments(", "fn quarantine_draft_pages(", "fn bind(", "fn discard(",
            "fn drain_rollback(", "fn drain("] {
            assert_eq!(hook_body("impl PrefixFamily for ErgoHooks", hook, "        "),
                hook_body("impl PrefixFamily for ErgoPrefix", hook, "    "), "{hook} differs from Ergo's");
        }
        const TARGET: usize = 16;
        const CAPACITY: usize = 256;
        let pages = PoolPages::new(32, 3, 4096);
        let family = ErgoHooks {
            pages: TARGET,
            draft: drafted(&pages),
            copies: TargetCopies(pages.clone()),
            fail_copy: Default::default(),
            fail_restore: Default::default(),
        };
        type Cache = PrefixCache<cuteafd_hostcache::copy::StubCopyEngine>;
        let mut cache = Cache::new(family.layout(),
            PrefixConfig { entries: 4, mark_slots: 4, keep_logits: true, min_tokens: 1 }, None)?;
        // A retained snapshot at 70 rows: a shared full page and a partial tail on both sides.
        let prompt: Vec<u32> = (1..=70).collect();
        let mut source = cache.admit_cold(&family, prompt.len(), CAPACITY,
            |pages| Placement { slot: 0, pages, len: 0 })?.placement;
        source.len = prompt.len();
        pages.write(0, prompt.len())?;
        assert!(cache.capture(&family, cuteafd_engine::prefix::SnapshotKind::Prompt, &prompt, &source,
            cuteafd_engine::prefix::After::from_logits(&[0.0; 8], true))?);
        cache.release(&family, &source.pages)?;
        family.discard(&mut source)?;
        let (target_free, draft_free) = (cache.pool().free(), pages.free());
        assert_eq!((target_free, draft_free), (TARGET - 2, 32 - 2));
        let continued: Vec<u32> = (1..=80).collect();
        let admit = |cache: &mut Cache| cache.admit(&family, &continued, CAPACITY, false,
            |pages| Placement { slot: 1, pages, len: 0 });

        // Bind and draft-admit fail on the restore path and again on its cold retry.
        for (stage, flag, what) in [("!bind", &pages.fail_bind, "bind"),
            ("!admit", &pages.fail_admit, "admit draft pages")] {
            pages.log.borrow_mut().clear();
            let failures = cache.stats().restore_failures;
            flag.set(true);
            let error = admit(&mut cache).map(|_| ()).unwrap_err();
            flag.set(false);
            assert!(matches!(error, cuteafd_engine::prefix::PrefixError::Family { what: w, .. } if w == what),
                "{stage}: {error}");
            let log = pages.log.borrow().clone();
            assert_eq!(log.iter().filter(|c| **c == stage).count(), 2, "restore then cold: {log:?}");
            assert!(stage != "!admit" || log.contains(&"draft.restore"), "admit after the draft restore");
            assert_drained_then_discarded(&log);
            assert_eq!(cache.stats().restore_failures, failures + 1);
            assert_eq!((cache.pool().free(), pages.free()), (target_free, draft_free), "{stage}");
            assert_eq!(family.draft_demand(&placement(1, 0)), None, "{stage}: no binding survives");
        }
        // COW copy and `restore_with` fail on the restore path only; it retries cold.
        for (stage, flag) in [("!copy", &family.fail_copy), ("!restore", &family.fail_restore)] {
            pages.log.borrow_mut().clear();
            let failures = cache.stats().restore_failures;
            flag.set(true);
            let mut cold = admit(&mut cache)?;
            flag.set(false);
            assert_eq!(cold.resume, 0, "{stage}: the cold retry");
            let log = pages.log.borrow().clone();
            assert_eq!(log.iter().filter(|c| **c == stage).count(), 1, "{log:?}");
            assert_drained_then_discarded(&log);
            assert_eq!(cache.stats().restore_failures, failures + 1);
            cache.release(&family, &cold.placement.pages)?;
            family.discard(&mut cold.placement)?;
            assert_eq!((cache.pool().free(), pages.free()), (target_free, draft_free), "{stage}");
        }
        assert_eq!(cache.stats().entries_prompt, 1, "every refusal keeps the snapshot");
        // A clean restore still hits after all of that.
        let mut hit = admit(&mut cache)?;
        assert_eq!(hit.resume, prompt.len());
        cache.release(&family, &hit.placement.pages)?;
        family.discard(&mut hit.placement)?;
        assert_eq!((cache.pool().free(), pages.free()), (target_free, draft_free));

        // Draft-admit failure with an unproved drafter drain: no discard, the
        // restored binding is quarantined and admission stops.
        pages.log.borrow_mut().clear();
        let forked = std::cell::RefCell::new(Vec::new());
        pages.fail_admit.set(true);
        pages.fail_drain.set(true);
        let error = cache.admit(&family, &continued, CAPACITY, false, |p| {
            *forked.borrow_mut() = p.clone();
            Placement { slot: 1, pages: p, len: 0 }
        }).map(|_| ()).unwrap_err();
        pages.fail_admit.set(false);
        pages.fail_drain.set(false);
        assert!(matches!(error, cuteafd_engine::prefix::PrefixError::Rollback { .. }), "{error}");
        let log = pages.log.borrow().clone();
        let at = log.iter().position(|c| *c == "!admit").unwrap();
        assert_eq!(&log[at + 1..], ["target.drain", "draft.drain", "!drain", "draft.quarantine"]);
        assert_eq!(cache.stats().quarantined, 1);
        let held = pages.quarantined.borrow().clone();
        assert_eq!(held.len(), 2, "the shared full page and the private tail copy");
        assert_eq!(pages.free(), draft_free - 1);
        // Normal caller cleanup and evicting the snapshot recycle nothing it holds.
        family.discard(&mut placement(1, 0))?;
        cache.clear(&family)?;
        assert_eq!(pages.free(), 32 - held.len());
        let forked = forked.into_inner();
        assert_eq!(cache.pool().free(), TARGET - forked.len());
        assert!(forked.iter().all(|&page| cache.pool().refs(page) > 0));
        assert!(family.bind(&mut placement(1, 0)).is_err(), "the quarantined slot stays occupied");
        let mut state = pages.state.borrow_mut();
        let later = state.draft_pool.bind(2, 0)?;
        let free = state.draft_pool.free();
        let reservation = state.draft_pool.reserve(later, 0, free * 64)?;
        let rows = state.draft_pool.destinations(reservation)?;
        assert!(rows.iter().all(|row| !held.contains(&((row / 64) as i32))),
            "a quarantined draft page was recycled");
        state.draft_pool.commit(reservation, free * 64)?;
        assert!(state.draft_pool.reserve(later, free * 64, 1).is_err(), "only the unquarantined pages exist");
        Ok(())
    }

    /// C4: the drafter's records join Ergo's identity; off keeps it unchanged.
    #[test]
    fn c4_identity_carries_the_draft_records_only_when_drafting() -> Result<(), BoxError> {
        let cfg = ErgoConfig::from_hf(&cuteafd_loader_placement::plan::testing::ergo_config())?;
        let layout = ErgoCacheLayout::with_formats(&cfg, 1, cuteafd_core::GqaRowServingLayout::Fp8,
            cuteafd_core::GqaRowServingLayout::Fp8)?;
        let target = layout.prefix_identity(&cfg);
        let pages = PoolPages::new(4, 1, 1024);
        let on = drafted(&pages);
        assert_eq!(target.with_draft(PrefixDraft::new(None).records()), target);
        let drafted = target.with_draft(on.records());
        assert_ne!(drafted, target);
        assert_eq!(drafted, target.with_draft(Some(pages.draft_records())));
        let source = include_str!("prefix.rs").split("\n#[cfg(test)]").next().unwrap();
        assert!(source.contains("identity: first.layout.prefix_identity(cfg).with_draft(draft.records()),"));
        let format = source.split("fn record_format(&self)").nth(1).unwrap().split("\n    fn ").next().unwrap();
        assert!(format.contains("self.identity"));
        Ok(())
    }

    /// C5: restore needs origin 0 at the target frontier; no attachment only at 0.
    #[test]
    fn c5_incompatible_off_or_missing_attachments_refuse() -> Result<(), BoxError> {
        let pages = PoolPages::new(16, 2, 1024);
        let draft = drafted(&pages);
        let source = placement(0, 70);
        draft.bind(&source)?;
        draft.admit(&source, 128)?;
        pages.write(0, 70)?;
        let attachment = draft.capture(&source, 70)?.unwrap();
        let p = placement(1, 70);
        assert!(draft.restore(Some(&attachment), &p, 69).is_err(), "frontier differs");
        let shifted = DraftPageAttachment { origin: 6, ..attachment.clone() };
        assert!(draft.restore(Some(&shifted), &p, 70).is_err(), "nonzero origin");
        assert!(draft.restore(None, &p, 70).is_err(), "no attachment past frontier 0");
        draft.restore(None, &placement(1, 0), 0)?;
        assert_eq!(pages.state.borrow().draft_pool.frontier(pages.state.borrow().binding(1)?)?, (0, 0));
        draft.restore(Some(&attachment), &p, 70)?;
        let off = PrefixDraft::new(None);
        assert!(off.restore(Some(&attachment), &p, 70).is_err());
        off.restore(None, &p, 70)?;
        assert!(off.retain(&attachment).is_err() && off.release(&attachment).is_err());
        assert!(off.capture(&p, 70)?.is_none());
        assert!(off.segments(attachment.pages[0]).is_empty());
        Ok(())
    }

    /// Every `PrefixFamily` draft hook of Ergo delegates to `PrefixDraft`.
    #[test]
    fn every_draft_hook_delegates_to_the_drafter() {
        let source = include_str!("prefix.rs").split("\n#[cfg(test)]").next().unwrap();
        let family = source.split("impl PrefixFamily for ErgoPrefix").nth(1).unwrap();
        for (hook, call) in [
            ("fn admit_draft_pages(", "self.draft.admit(p, capacity)"),
            ("fn draft_demand(", "self.draft.demand(p)"),
            ("fn draft_reservable(", "self.draft.reservable()"),
            ("fn draft_lifetime_rows(", "self.draft.lifetime_rows()"),
            ("fn draft_admission(", "self.draft.admission(origin)"),
            ("fn draft_pages_valid(", "self.draft.valid(attachment)"),
            ("fn draft_pages_revocable(", "self.draft.revocable(attachment)"),
            ("fn retain_draft_pages(", "self.draft.retain(attachment)"),
            ("fn capture_draft_pages(", "self.draft.capture(p, len)"),
            ("fn release_draft_pages(", "self.draft.release(attachment)"),
            ("fn restore_draft_pages(", "self.draft.restore(attachment, p, frontier)"),
            ("fn promote_draft_pages(", "self.draft.promote(saved)"),
            ("fn draft_page_segments(", "self.draft.segments(page)"),
            ("fn quarantine_draft_pages(", "self.draft.quarantine(p)"),
            ("fn bind(", "self.draft.bind(p)"),
            ("fn discard(", "self.draft.discard(p)"),
            ("fn drain_rollback(", "self.draft.drain()"),
        ] {
            let body = family.split(hook).nth(1).unwrap_or_else(|| panic!("{hook} missing"))
                .split("\n    fn ").next().unwrap();
            assert!(body.contains(call), "{hook} does not delegate");
        }
        assert!(family.contains("draft_page_bytes: self.draft.page_bytes(),"));
        assert!(!family.contains("/ 64 + 1") && !family.contains("div_ceil(64)"), "no Ergo headroom arithmetic");
    }

}
