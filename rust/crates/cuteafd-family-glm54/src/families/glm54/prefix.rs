//! GLM-5.4 in the prefix cache. History pages are shared by reference, as for GLM-5.3. The second cycle's window
//! belongs to one sequence and its old rows are overwritten, so a snapshot keeps a copy of it, and a hit ends only
//! where a snapshot was taken.
use super::{engine::{Cache, mtp::MtpCache}, owners::Owner, window::WindowPool};
use crate::shared::{bms_kernels::copy_open_page, bms_mla::open_pages::page_parts, memory::{device::{Allocation, Stream}, Tag}, prefix::{view, HostCopyEngine, PrefixArgs, PrefixCopies, Reader, Toggle}};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{BmsPageLayout, KvRecords, KvSplit, PrefixIdentity};
use cuteafd_engine::{media::RequestMedia, prefix::{BoxError, FamilyLayout, MarkSlot, MarkStore, PageOwners, PrefixCache, PrefixConfig, PrefixFamily, ReuseRule, TailCopy}};
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_loader_glm54::families::glm54::{window::PAGE_ROWS, CacheLayout, GlmLoopConfig, MarkLayout};
use cuteafd_loader_io::media::rope::RopePositions;
use std::{cell::RefCell, rc::Rc};

/// A window can't be cut back to an earlier end.
pub fn check_partial(args: &PrefixArgs) -> Result<()> {
    ensure!(args.prefix_partial == Toggle::Off, "--prefix-partial on: a GLM-5.4 request can only go on where a snapshot has its window; set it to off");
    Ok(())
}

/// A request's place in the cache. Its window pages are in the [`WindowPool`], by slot.
#[derive(Debug, Clone, Default)]
pub struct Placement {
    pub slot: usize,
    pub pages: Vec<u32>,
    pub len: usize,
    /// Computed anew from the request on every admission, so a snapshot does not have it.
    pub rope: RopePositions,
    pub media: Option<RequestMedia>,
}

impl crate::shared::qwen::scheduler::Placement for Placement {
    fn len(&self) -> usize { self.len }
    fn set_len(&mut self, len: usize) { self.len = len; }
    fn units(&self) -> &[u32] { &self.pages }
    fn slot(&self) -> i32 { self.slot as i32 }
    fn spans(&self) -> &[cuteafd_core::MediaSpan] { self.media.as_ref().map_or(&[], |media| media.spans()) }
}

/// The copies between the window pages `ids` of a sequence and a snapshot: offsets in the records and in the
/// snapshot, and bytes. All looped layers have a page under the same id.
fn window_copies(layout: &CacheLayout, mark_pages: usize, ids: &[u32]) -> Vec<(usize, usize, usize)> {
    layout.looped.clone().enumerate().flat_map(|(n, bank)| ids.iter().enumerate().map(move |(at, &id)|
        (layout.bank(bank).start + id as usize * layout.page_bytes, (n * mark_pages + at) * layout.page_bytes, layout.page_bytes))).collect()
}

/// The records of a window that a row at `len` reads, itself left out: GPU, offset in a bank, and bytes. Of a page of BMS
/// records all rows in front of `len`, because its headers are made from them.
fn window_rows(layout: &CacheLayout, window: &WindowPool, slot: usize, len: usize, bms: Option<BmsPageLayout>) -> Result<Vec<(usize, usize, usize)>> {
    let (live, record) = (window.geometry().live(len, 0), layout.page_bytes / PAGE_ROWS);
    let pages = window.pages(slot)?.filter_map(|page| {
        let first = page.logical * PAGE_ROWS;
        let (start, end) = (live.start.max(first), live.end.min(first + PAGE_ROWS));
        (start < end).then(|| (page.rank, page.id as usize * layout.page_bytes + (start - first) * record, (end - start) * record))
    }).collect::<Vec<_>>();
    ensure!(pages.iter().map(|page| page.2).sum::<usize>() == live.len() * record, "GLM-5.4's window of slot {slot} lacks rows before {len}");
    if bms.is_none() { return Ok(pages); }
    Ok(window.pages(slot)?.filter(|page| page.logical * PAGE_ROWS < live.end && live.start < (page.logical + 1) * PAGE_ROWS).flat_map(|page|
        row_parts(layout, Region::Records, (len - page.logical * PAGE_ROWS).min(PAGE_ROWS), bms).into_iter()
            .map(move |(at, bytes)| (page.rank, page.id as usize * layout.page_bytes + at, bytes))).collect())
}

/// The two allocations of a [`Cache`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Region { Records, Keys }

/// Every place of a history page.
fn page_places(layout: &CacheLayout, page: usize) -> impl Iterator<Item = (Region, usize, usize)> + '_ {
    let records = (0..layout.banks).map(move |bank| (Region::Records, layout.bank(bank).start + page * layout.page_bytes, layout.page_bytes));
    let keys = (0..layout.index_banks).map(move |bank|
        (Region::Keys, layout.index_bank(bank).start + page * layout.index_page_bytes, layout.index_page_bytes));
    records.chain(keys)
}

/// The parts of a page that its first `rows` rows take, as offsets in the page and bytes: all records, or all keys and
/// behind the page's keys the scales. Behind the page's BMS records are its headers, which its first row clears and its last
/// one fills.
fn row_parts(layout: &CacheLayout, region: Region, rows: usize, bms: Option<BmsPageLayout>) -> Vec<(usize, usize)> {
    match (region, bms) {
        (Region::Records, Some(page)) => page_parts(page, rows).into(),
        (Region::Records, None) => vec![(0, rows * layout.page_bytes / PAGE_ROWS)],
        (Region::Keys, _) => {
            let scales = PAGE_ROWS * 4;
            let keys = layout.index_page_bytes - scales;
            vec![(0, rows * keys / PAGE_ROWS), (keys, rows * 4)]
        }
    }
}

pub struct Prefix<'a> {
    copies: PrefixCopies<'a>,
    /// By GPU, as are the snapshots, if any.
    pub(super) caches: Vec<Cache<'a>>,
    pub(super) mtp: Option<MtpCache<'a>>,
    marks: Vec<Rc<Allocation<'a>>>,
    window: Rc<RefCell<WindowPool>>,
    mark_pages: usize,
    /// On each GPU.
    mark_bytes: usize,
    /// BMS records: where a snapshot has the open page's rows.
    open_at: Option<usize>,
    bms: Option<BmsPageLayout>,
    slots: usize,
    identity: PrefixIdentity,
    /// By GPU. The copies wait for these.
    pub(super) readers: Vec<Rc<Stream<'a>>>,
}

impl<'a> Prefix<'a> {
    /// `slots` snapshots over the cache of every GPU and its stream, the only one of that GPU that reads or writes it.
    ///
    /// The other GPU reads history pages too, when a prefill unit gathers them, and the copies wait for this GPU's stream
    /// alone, without `PrefixCopies::pair` (#1231). The schedule orders the rest: `Op::Share` lets the two GPUs meet before
    /// the first `Op::Gather` of a unit, so a restore has landed, and an `Op::Join` follows every gather in its layer, so a
    /// later copy finds it done. Without either of the two, the copies need `pair`.
    pub fn new(cfg: &GlmLoopConfig, gpus: Vec<(Cache<'a>, Rc<Stream<'a>>)>, window: Rc<RefCell<WindowPool>>, slots: usize) -> Result<Self> {
        let (caches, readers): (Vec<_>, Vec<_>) = gpus.into_iter().unzip();
        let library = readers.first().context("GLM-5.4's prefix cache needs the engine's stream")?.device.library;
        let mark_bytes = MarkLayout::new(cfg, caches.len()).bytes()?;
        let marks = match slots.checked_mul(mark_bytes).context("GLM-5.4 snapshots overflow")? {
            0 => Vec::new(),
            bytes => readers.iter().map(|stream| Ok(Rc::new(Allocation::new(stream.device, bytes, Tag::prefix("glm54/marks"))?)))
                .collect::<Result<_>>()?,
        };
        let kv = KvRecords::Mla { layout: cfg.kv_cache, latent: cfg.kv_lora_rank, rope: cfg.qk_rope_head_dim };
        let copies = PrefixCopies::new(library, readers.iter().map(|stream| vec![Reader { device: stream.device.id, stream: stream.raw }]).collect())?;
        let mark_pages = window.borrow().geometry().mark_pages();
        let layout = &caches[0].layout;
        ensure!(caches.iter().all(|cache| cache.layout == *layout), "GLM-5.4's caches differ between the GPUs");
        let windows = layout.looped.len() * mark_pages * layout.page_bytes;
        // Behind the windows the rows of the open page, which only become records with the page's last row.
        let open = caches[0].open.as_ref().map(|open| open.segment().extend(windows).context("GLM-5.4 snapshot overflow")).transpose()?;
        ensure!(open.map_or(windows, |(_, bytes)| bytes) == mark_bytes, "GLM-5.4's snapshots differ from the plan");
        let bms = cfg.kv_cache.bms_page(cfg.qk_rope_head_dim, PAGE_ROWS);
        ensure!(bms.is_some() == open.is_some() && bms.is_none_or(|page| page.stride() == layout.page_bytes), "GLM-5.4's pages differ from their KV format");
        let split = if caches.len() == 1 { KvSplit::Whole } else { KvSplit::Tokens { ranks: caches.len() } };
        Ok(Self { copies, caches, marks, mtp: None, window, mark_pages, mark_bytes, slots, open_at: open.map(|(at, _)| at), bms,
            identity: PrefixIdentity::new("glm54_loop_window_v1", kv).with_split(split), readers })
    }

    pub(crate) fn with_mtp(mut self, mtp: Option<MtpCache<'a>>) -> Result<Self> {
        if let Some(state) = &mtp {
            ensure!(self.bms.is_some() == state.open.is_some() && state.banks.len() == self.caches.len()
                && state.open.as_ref().is_none_or(|open| open.staging.slots == state.slots + self.slots && open.staging.layers == 1)
                && (state.slots + self.slots) * state.pitch == state.pending.buffer.bytes, "native MTP prefix layout mismatch");
            let draft = cuteafd_core::DraftRecords::new(cuteafd_core::DraftSpecies::NativeMtp, self.identity.kv);
            self.identity = self.identity.with_draft(Some(draft)).with_geometry(&[state.pitch as u64]);
        }
        self.mtp = mtp;
        Ok(self)
    }

    /// The prefix cache over these, with the part in main memory that `args` ask for. It has to go before this does.
    pub fn cache(&self, args: &PrefixArgs, context: usize, lanes: usize) -> Result<PrefixCache<HostCopyEngine<'a>, ()>> {
        self.cache_with_spark(args, context, lanes, None).map(|(cache, _)| cache)
    }

    /// Builds `PrefixCache` for `KV_TIER=off`, `host-ddr5`, `spark`, or `spark-ddr5`, returning
    /// `(cache, reported_host_or_spark_bytes)`.
    pub fn cache_with_spark(
        &self,
        args: &PrefixArgs,
        context: usize,
        lanes: usize,
        spark_spec: Option<crate::shared::prefix::SparkKvTierSpec>,
    ) -> Result<(PrefixCache<HostCopyEngine<'a>, ()>, u64)> {
        let (layout, library) = (self.layout(), self.readers[0].device.library);
        let kv_tier_mode = args.kv_tier.into_mode();
        let (host, reported_bytes) = if kv_tier_mode.uses_spark() {
            ensure!(self.mtp.is_none(), "native MTP banks cannot be exported through Spark KV tiering");
            let spark_spec = spark_spec.context(
                "GLM-5.4 KV_TIER=spark|spark-ddr5 requires an admitted SparkKvTierSpec with connected Spark peers",
            )?;
            let cluster_bytes = spark_spec
                .per_rank_arena_bytes
                .saturating_mul(spark_spec.peers.len()) as u64;
            // SAFETY: `self.kv_owners()` holds strong `Rc<Allocation>` references to the 4 KiB
            // dma-buf exportable KV, indexer and scratch allocations retained through drop/quarantine.
            let engine = unsafe {
                crate::shared::prefix::HostTier::build(
                    cuteafd_core::remote_arena::HostCachePlacementMode::Spark,
                    library,
                    &[],
                    self.kv_owners(),
                    vec![],
                    Some(spark_spec),
                )?
            };
            let mut host_cfg = cuteafd_hostcache::config::Config::default();
            host_cfg.bytes = 0;
            let prepared =
                HostCopyEngine::prepare_for_kv_tier(args.kv_tier, Some((host_cfg, engine)))?;
            (prepared, cluster_bytes)
        } else {
            let host = args
                .resolve_host_config(layout, context, lanes)?
                .map(|config| {
                    HostCopyEngine::registered_owned(library, self.owners())
                        .map(|copy| (config, copy))
                })
                .transpose()?;
            let host_bytes = host.as_ref().map_or(0, |(config, _)| config.bytes);
            let host = HostCopyEngine::prepare_for_kv_tier(args.kv_tier, host)?;
            (host, host_bytes)
        };
        let config = PrefixConfig {
            entries: args.table_entries(&layout, self.slots),
            mark_slots: self.slots,
            keep_logits: true,
            min_tokens: args.prefix_cache_min_tokens,
        };
        Ok((PrefixCache::new(layout, config, host)?, reported_bytes))
    }

    /// The stream of each GPU's copies, which a test can hold up.
    #[cfg(test)]
    pub(super) fn copy_streams(&self) -> Result<Vec<*mut std::ffi::c_void>> { (0..self.caches.len()).map(|gpu| self.copies.ordered(gpu, Ok)).collect() }

    /// What the host tier copies from and to (KV + index caches and positional mark arenas).
    pub fn owners(&self) -> Vec<Rc<Allocation<'a>>> {
        let mut owners: Vec<_> = self.caches.iter().flat_map(|cache| cache.owners()).chain(self.marks.iter().cloned()).collect();
        if let Some(mtp) = &self.mtp {
            owners.extend(mtp.banks.iter().flatten().cloned());
            owners.push(mtp.pending.clone());
            if let Some(open) = &mtp.open { owners.push(open.allocation().clone()); }
        }
        owners
    }

    /// KV, indexer pages and optional compact landing allocations (4 KiB dma-buf exportable under `KV_TIER=spark|spark-ddr5`).
    pub fn kv_owners(&self) -> Vec<Rc<Allocation<'a>>> {
        self.caches.iter().flat_map(|cache| cache.owners().into_iter().chain(cache.miss.iter().map(|miss| miss.allocation.clone()))).collect()
    }

    /// Positional mark arena allocations only (registered into `mark_host_ddr5` under `KV_TIER=spark`).
    pub fn mark_owners(&self) -> Vec<Rc<Allocation<'a>>> {
        self.marks.clone()
    }

    /// The snapshots. The caches are the engine's.
    pub fn planned_owners(&self) -> Vec<Owner> {
        self.marks.iter().enumerate().map(|(gpu, marks)| Owner::device(format!("glm54.cache.{gpu}.marks"), marks.raw_buffer())).collect()
    }

    fn cache_layout(&self) -> &CacheLayout { &self.caches[0].layout }

    /// The GPU of page `page` of the pool, and its number there.
    fn place(&self, page: u32) -> (usize, usize) { (page as usize % self.caches.len(), page as usize / self.caches.len()) }

    fn mark(&self, gpu: usize, slot: MarkSlot) -> Result<cuteafd_ffi::CuteafdDeviceBuffer> {
        ensure!((slot.0 as usize) < self.slots, "GLM-5.4 has no snapshot {}", slot.0);
        view(self.marks.get(gpu).context("GLM-5.4 keeps no snapshots")?.buffer, slot.0 as usize * self.mark_bytes, self.mark_bytes)
    }

    /// The window of a sequence that ends at `len`, and with BMS records the rows of its open page.
    fn move_window(&self, mark: MarkSlot, slot: usize, len: usize, capture: bool) -> Result<()> {
        let mut copies = Vec::new();
        for (gpu, cache) in self.caches.iter().enumerate() {
            let mark = self.mark(gpu, mark)?;
            let ids = self.window.borrow().pages(slot)?.filter(|page| page.rank == gpu).map(|page| page.id).collect::<Vec<_>>();
            ensure!(ids.len() <= self.mark_pages, "GLM-5.4 window of slot {slot} has {} pages on GPU {gpu} between steps", ids.len());
            for (records, saved, bytes) in window_copies(&cache.layout, self.mark_pages, &ids) {
                let (live, saved) = (view(cache.records(), records, bytes)?, view(mark, saved, bytes)?);
                copies.push(if capture { (gpu, saved, live) } else { (gpu, live, saved) });
            }
        }
        if let Some(mtp) = &self.mtp {
            ensure!(slot < mtp.slots, "native MTP prefix slot outside admission");
            let live = view(mtp.pending.buffer, slot * mtp.pitch, mtp.pitch)?;
            let saved = view(mtp.pending.buffer, (mtp.slots + mark.0 as usize) * mtp.pitch, mtp.pitch)?;
            copies.push(if capture { (0, saved, live) } else { (0, live, saved) });
        }
        // SAFETY: this owner holds both allocations and the streams that the copies are ordered against.
        unsafe { self.copies.copy_d2d(&copies)? };
        if let Some(mtp) = &self.mtp {
            if let Some(open) = &mtp.open {
                let saved = open.slot(mtp.slots + mark.0 as usize)?;
                // SAFETY: both views belong to this prefix's single-rank staging owner.
                // The committed draft can have 63 open rows even at a full target page.
                unsafe { copy_open_page(&self.copies, self.readers[0].device.library, 0, open.segment(),
                    open.slot(slot)?, saved, len.saturating_sub(1), capture)?; }
            }
        }
        for (gpu, open) in self.caches.iter().enumerate().filter_map(|(gpu, cache)| Some((gpu, cache.open.as_ref()?))) {
            let saved = view(self.mark(gpu, mark)?, self.open_at.context("GLM-5.4's snapshots have no open page")?, open.segment().bytes())?;
            // SAFETY: as above. Rows of the page behind `len` are zero in the snapshot.
            unsafe { copy_open_page(&self.copies, self.readers[gpu].device.library, gpu, open.segment(), open.slot(slot)?, saved, len, capture)?; }
        }
        Ok(())
    }

    /// What the committed rows of `placement` have left in the cache, by layer: the first cycle's records, the index
    /// keys, and of the second cycle's window the rows that the next row reads. Each part is a GPU and a buffer on it.
    pub(super) fn rows(&self, placement: &Placement) -> Result<Vec<(String, Vec<(usize, cuteafd_ffi::CuteafdDeviceBuffer)>)>> {
        let layout = self.cache_layout();
        let mut parts = Vec::new();
        for (n, (region, _, _)) in page_places(layout, 0).enumerate() {
            let mut buffers = Vec::new();
            for (index, &page) in placement.pages[..placement.len.div_ceil(PAGE_ROWS)].iter().enumerate() {
                let (gpu, page) = self.place(page);
                let (_, at, _) = page_places(layout, page).nth(n).expect("every page has all places");
                let base = match region { Region::Records => self.caches[gpu].records(), Region::Keys => self.caches[gpu].keys() };
                for (from, bytes) in row_parts(layout, region, (placement.len - index * PAGE_ROWS).min(PAGE_ROWS), self.bms) {
                    buffers.push((gpu, view(base, at + from, bytes)?));
                }
            }
            parts.push((match region {
                Region::Records => format!("cycle 1 layer {n} records"),
                Region::Keys => format!("index {} keys", n - layout.banks),
            }, buffers));
        }
        // The last record is provisional. Only its target hidden is part of the committed state.
        if let Some(mtp) = self.mtp.as_ref().filter(|_| placement.len > 0) {
            let committed = placement.len - 1;
            for (bank, (region, stride)) in [(Region::Records, layout.page_bytes), (Region::Keys, layout.index_page_bytes)].into_iter().enumerate() {
                let mut buffers = Vec::new();
                for (n, &page) in placement.pages[..committed.div_ceil(PAGE_ROWS)].iter().enumerate() {
                    let (gpu, page) = self.place(page);
                    for (at, bytes) in row_parts(layout, region, (committed - n * PAGE_ROWS).min(PAGE_ROWS), self.bms) {
                        buffers.push((gpu, view(mtp.banks[gpu][bank].buffer, page * stride + at, bytes)?));
                    }
                }
                parts.push((["native MTP records", "native MTP index"][bank].to_owned(), buffers));
            }
            if let Some(open) = mtp.open.as_ref().filter(|_| committed % PAGE_ROWS != 0) {
                let bytes = committed % PAGE_ROWS * open.segment().bytes() / PAGE_ROWS;
                parts.push(("native MTP open page".to_owned(), vec![(0, view(open.slot(placement.slot)?, 0, bytes)?)]));
            }
            parts.push(("native MTP pending".to_owned(), vec![(0, view(mtp.pending.buffer, placement.slot * mtp.pitch, mtp.pitch)?)]));
        }
        let window = self.window.borrow();
        for bank in layout.looped.clone() {
            let buffers = window_rows(layout, &window, placement.slot, placement.len, self.bms)?.into_iter()
                .map(|(gpu, at, bytes)| Ok((gpu, view(self.caches[gpu].records(), layout.bank(bank).start + at, bytes)?))).collect::<Result<_>>()?;
            parts.push((format!("cycle 2 layer {bank} window"), buffers));
        }
        // With BMS records also the BF16 rows of the open pages, from which the last row makes the page's records.
        if let Some(open) = self.caches[0].open.as_ref().filter(|_| placement.len % PAGE_ROWS > 0) {
            let (rows, banks) = (open.slot(placement.slot)?, layout.banks + layout.looped.len());
            let bank = rows.bytes / banks;
            for n in 0..banks { parts.push((format!("open page of bank {n}"), vec![(0, view(rows, n * bank, placement.len % PAGE_ROWS * bank / PAGE_ROWS)?)])); }
        }
        Ok(parts)
    }

    fn range(&self, gpu: usize, (region, offset, bytes): (Region, usize, usize)) -> DeviceRange {
        let base = match region { Region::Records => self.caches[gpu].records(), Region::Keys => self.caches[gpu].keys() };
        DeviceRange { addr: base.ptr as u64 + offset as u64, bytes }
    }
}

impl PrefixFamily for Prefix<'_> {
    type Placement = Placement;

    fn layout(&self) -> FamilyLayout {
        let (layout, gpus) = (self.cache_layout(), self.caches.len());
        FamilyLayout {
            page_rows: PAGE_ROWS,
            pages: layout.history_pages * gpus,
            page_bytes: layout.page_stride() + layout.index_page_stride() + self.mtp.as_ref().map_or(0, |_| layout.page_bytes + layout.index_page_bytes),
            mark_bytes: self.mark_bytes * gpus + self.mtp.as_ref().map_or(0, |mtp|
                mtp.pitch + mtp.open.as_ref().map_or(0, |open| open.segment().bytes())),
            draft_bytes: 0,
            draft_page_bytes: 0,
            rule: ReuseRule::EXACT,
            mark_store: MarkStore::Arena,
            page_owners: if gpus == 1 { PageOwners::Uniform } else { PageOwners::Parity },
            open_page: cuteafd_core::prefix::OpenPageRows::of(self.open_at.is_some(), true),
        }
    }

    fn record_format(&self) -> PrefixIdentity { self.identity }
    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        let layout = self.layout();
        if layout.mark_bytes > 0 && layout.draft_bytes == 0 && layout.draft_page_bytes == 0 {
            let kind = cuteafd_engine::prefix::KvTierPageKind::MlaHybridWithMarks;
            let parity = layout.page_owners == PageOwners::Parity;
            if self.mtp.is_some() {
                cuteafd_engine::prefix::FamilyKvTierSpec::supported_with_marks_host_ddr5(
                    "glm54", kind, PAGE_ROWS as u16, parity, false)
            } else {
                cuteafd_engine::prefix::FamilyKvTierSpec::supported_with_marks_spark_and_host_ddr5(
                    "glm54", kind, PAGE_ROWS as u16, parity, false)
            }
        } else {
            cuteafd_engine::prefix::FamilyKvTierSpec::unsupported(
                "glm54",
                cuteafd_engine::prefix::KvTierPageKind::MlaHybridWithMarks,
                true,
                layout.mark_bytes > 0,
                layout.page_owners == PageOwners::Parity,
                layout.draft_bytes > 0 || layout.draft_page_bytes > 0,
                "glm54 KV tiering requires positional marks with zero draft prefix state (#1521)",
            )
        }
    }
    fn capture_reach(&self) -> usize { 0 }
    fn pages<'p>(&self, placement: &'p Placement) -> &'p [u32] { &placement.pages }

    fn extend_pages(&self, placement: &mut Placement, pages: &[u32]) -> Result<(), BoxError> {
        if pages.iter().any(|&page| self.place(page).1 >= self.cache_layout().history_pages) { return Err("GLM-5.4 page past the pool".into()); }
        placement.pages.extend_from_slice(pages);
        Ok(())
    }

    fn commit_point(&self, placement: &Placement) -> usize { placement.len }

    /// A page of BMS records is written once more when it is full, so nobody shares an open one.
    fn write_frontier(&self, len: usize) -> usize {
        let frontier = len.saturating_sub(usize::from(self.mtp.is_some()));
        if self.open_at.is_some() { cuteafd_core::bms_write_frontier(frontier) } else { frontier }
    }

    fn capture(&self, mark: MarkSlot, placement: &Placement, len: usize) -> Result<(), BoxError> {
        // Behind the frontier, rows of the window may be gone.
        if placement.len != len || self.window.borrow().len(placement.slot)? != len {
            return Err(format!("a GLM-5.4 snapshot at {len} of a sequence that ends at {}", placement.len).into());
        }
        Ok(self.move_window(mark, placement.slot, len, true)?)
    }

    fn restore(&self, mark: Option<MarkSlot>, placement: &mut Placement, len: usize) -> Result<(), BoxError> {
        if len.div_ceil(PAGE_ROWS) > placement.pages.len() { return Err(format!("{len} GLM-5.4 rows in {} pages", placement.pages.len()).into()); }
        self.window.borrow_mut().restore(placement.slot, len)?;
        if len > 0 { self.move_window(mark.ok_or("a GLM-5.4 hit without its window")?, placement.slot, len, false)?; }
        placement.len = len;
        Ok(())
    }

    fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> {
        let layout = self.cache_layout();
        let ((gpu, from), (other, to)) = (self.place(copy.from), self.place(copy.to));
        if gpu != other { return Err(format!("GLM-5.4 page tail from GPU {gpu} to GPU {other}").into()); }
        let cache = &self.caches[gpu];
        if copy.rows > PAGE_ROWS || from.max(to) >= layout.history_pages {
            return Err("GLM-5.4 page tail past the pool".into());
        }
        let mut copies = page_places(layout, from).zip(page_places(layout, to)).flat_map(|((region, from, _), (_, to, _))| {
            let base = match region { Region::Records => cache.records(), Region::Keys => cache.keys() };
            row_parts(layout, region, copy.rows, self.bms).into_iter().map(move |(at, bytes)| Ok((gpu, view(base, to + at, bytes)?, view(base, from + at, bytes)?)))
        }).collect::<Result<Vec<_>>>()?;
        if let Some(mtp) = &self.mtp {
            for (bank, (region, stride)) in mtp.banks[gpu].iter().zip([(Region::Records, layout.page_bytes), (Region::Keys, layout.index_page_bytes)]) {
                for (at, bytes) in row_parts(layout, region, copy.rows, self.bms) {
                    copies.push((gpu, view(bank.buffer, to * stride + at, bytes)?, view(bank.buffer, from * stride + at, bytes)?));
                }
            }
        }
        // SAFETY: as in `move_window`; the cache holds a reference to both pages.
        Ok(unsafe { self.copies.copy_d2d(&copies) }?)
    }

    fn drain(&self) -> Result<(), BoxError> { Ok(self.copies.drain()?) }

    fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
        let (gpu, page) = self.place(page);
        let layout = self.cache_layout();
        let mut ranges: Vec<_> = page_places(layout, page).map(|place| self.range(gpu, place)).collect();
        if let Some(mtp) = &self.mtp {
            for (bank, bytes) in mtp.banks[gpu].iter().zip([layout.page_bytes, layout.index_page_bytes]) {
                ranges.push(DeviceRange { addr: bank.buffer.ptr as u64 + (page * bytes) as u64, bytes });
            }
        }
        ranges
    }

    fn page_device(&self, page: u32) -> Option<u8> { (self.caches.len() > 1).then_some((page & 1) as u8) }

    /// Every GPU's own window pages.
    fn mark_segments(&self, slot: MarkSlot) -> Vec<DeviceRange> {
        let mut ranges: Vec<_> = self.marks.iter().map(|marks| DeviceRange {
            addr: marks.buffer.ptr as u64 + slot.0 as u64 * self.mark_bytes as u64, bytes: self.mark_bytes }).collect();
        if let Some(mtp) = &self.mtp {
            let offset = (mtp.slots + slot.0 as usize) * mtp.pitch;
            ranges.push(DeviceRange { addr: mtp.pending.buffer.ptr as u64 + offset as u64, bytes: mtp.pitch });
            if let Some(open) = &mtp.open {
                let bytes = open.segment().bytes();
                let offset = (mtp.slots + slot.0 as usize) * bytes;
                ranges.push(DeviceRange { addr: open.allocation().buffer.ptr as u64 + offset as u64, bytes });
            }
        }
        ranges
    }
}

#[cfg(test)]
mod record_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_glm54::families::glm54::{testing, WindowPages};

    fn layout(cfg: &GlmLoopConfig) -> CacheLayout { CacheLayout::new(cfg, 1, 3, 2, 128).unwrap() }

    /// Every record that a row after `len` reads, over all looped layers: its bytes stand for the row's number.
    fn window(layout: &CacheLayout, pool: &WindowPool, slot: usize, len: usize) -> Vec<(usize, usize, std::ops::Range<usize>)> {
        let record = layout.page_bytes / PAGE_ROWS;
        layout.looped.clone().flat_map(|bank| (len.saturating_sub(127)..len).map(move |position| (bank, position))).map(|(bank, position)| {
            let at = layout.bank(bank).start + pool.slot(slot, 0, position).unwrap().unwrap() as usize * record;
            (bank, position, at..at + record)
        }).collect()
    }

    /// What `Prefix::new` relies on instead of `PrefixCopies::pair`.
    #[test]
    fn the_gpus_meet_before_the_first_gather_and_after_every_one() {
        use crate::families::glm54::schedule::{Op, Phase, Schedule};
        let cfg = GlmLoopConfig::from_hf(&testing::config()).unwrap();
        let plan = cuteafd_loader_glm54::families::glm54::LayerPlan::new(&cfg);
        let ops = Schedule::pair(&cfg, &plan, &[], Phase::Prefill);
        let ordered = |ops: &Schedule| {
            let gathers = |range: std::ops::Range<usize>| range.filter(|&at| matches!(ops.ops[at], Op::Gather { .. })).collect::<Vec<_>>();
            assert_eq!(gathers(0..ops.ops.len()).len(), ops.layers.len());
            let met = ops.ops.iter().position(|op| matches!(op, Op::Share)).is_some_and(|at| at < gathers(0..ops.ops.len())[0]);
            met && ops.layers.iter().all(|layer| gathers(layer.front.clone()).iter()
                .all(|&at| ops.ops[at..layer.front.end].iter().any(|op| matches!(op, Op::Join { .. }))))
        };
        assert!(ordered(&ops));
        for lost in [|op: &Op| matches!(op, Op::Share), |op: &Op| matches!(op, Op::Join { .. })] {
            let mut ops = ops.clone();
            for op in ops.ops.iter_mut().filter(|op| lost(op)) { *op = Op::Embed; }
            assert!(!ordered(&ops));
        }
    }

    /// Through a snapshot into another slot, with the source overwritten in between.
    #[test]
    fn a_restored_window_has_every_row_the_next_one_reads() {
        let cfg = GlmLoopConfig::from_hf(&testing::config()).unwrap();
        let layout = layout(&cfg);
        let geometry = WindowPages::new(&cfg, 1);
        let value = |bank: usize, position: usize| (bank * 7 + position) as u8 | 1;
        for len in [1, 63, 64, 65, 127, 128, 129, 200] {
            let mut pool = WindowPool::new(geometry, 2, layout.window_ids().start, layout.window_pages).unwrap();
            let mut records = vec![0u8; layout.bytes().unwrap()];
            for start in (0..len).step_by(100) { pool.reserve(0, start, 100.min(len - start)).unwrap(); }
            // Rejected drafts behind the text.
            pool.commit(0, len).unwrap();
            for (bank, position, at) in window(&layout, &pool, 0, len) { records[at].fill(value(bank, position)); }

            let ids = |pool: &WindowPool, slot| pool.pages(slot).unwrap().map(|page| page.id).collect::<Vec<_>>();
            let mut mark = vec![0u8; MarkLayout::new(&cfg, 1).bytes().unwrap()];
            for (from, to, bytes) in window_copies(&layout, geometry.mark_pages(), &ids(&pool, 0)) { mark[to..to + bytes].copy_from_slice(&records[from..from + bytes]); }
            records.fill(0);
            pool.restore(1, len).unwrap();
            let copies = window_copies(&layout, geometry.mark_pages(), &ids(&pool, 1));
            let right = |records: &[u8]| window(&layout, &pool, 1, len).into_iter().all(|(bank, position, at)| records[at].iter().all(|&b| b == value(bank, position)));
            // Without the last copy, the newest rows of layer 53 are missing.
            for (skip, expected) in [(Some(copies.len() - 1), false), (None, true)] {
                for (n, &(to, from, bytes)) in copies.iter().enumerate() {
                    if Some(n) != skip { records[to..to + bytes].copy_from_slice(&mark[from..from + bytes]); }
                }
                assert_eq!(right(&records), expected, "length {len}");
            }
        }
    }

    /// What the golden check reads of a window is what the next row reads, and nothing older.
    #[test]
    fn a_window_is_read_without_the_rows_that_have_left_it() {
        let cfg = GlmLoopConfig::from_hf(&testing::config()).unwrap();
        for gpus in [1, 2] {
            let layout = CacheLayout::new(&cfg, gpus, 3, 2, 128).unwrap();
            let record = layout.page_bytes / PAGE_ROWS;
            for len in [1, 64, 127, 128, 129, 200] {
                let mut pool = WindowPool::new(WindowPages::new(&cfg, gpus), 2, layout.window_ids().start, layout.window_pages).unwrap();
                pool.reserve(1, 0, len).unwrap();
                pool.commit(1, len).unwrap();
                let found = window_rows(&layout, &pool, 1, len, None).unwrap().into_iter()
                    .flat_map(|(gpu, at, bytes)| (at..at + bytes).step_by(record).map(move |at| (gpu, at))).collect::<Vec<_>>();
                let wanted = (len.saturating_sub(127)..len).map(|position| (0..gpus).find_map(|gpu|
                    pool.slot(1, gpu, position).unwrap().map(|row| (gpu, row as usize * record))).unwrap()).collect::<Vec<_>>();
                assert_eq!(found, wanted, "{gpus} GPUs, length {len}");
            }
        }
    }

    /// A page is 78 latent and 21 index pages, none of them twice, none in the window.
    #[test]
    fn a_history_page_is_all_its_banks() {
        let cfg = GlmLoopConfig::from_hf(&testing::config()).unwrap();
        let layout = layout(&cfg);
        let mut taken = std::collections::BTreeMap::new();
        for page in 0..layout.history_pages {
            let places = page_places(&layout, page).collect::<Vec<_>>();
            assert_eq!(places.iter().map(|&(_, _, bytes)| bytes).sum::<usize>(), layout.page_stride() + layout.index_page_stride());
            for (region, at, bytes) in places { assert!(taken.insert((region == Region::Keys, at), bytes).is_none()); }
        }
        let ends = taken.iter().map(|(&(keys, at), &bytes)| (keys, at + bytes)).collect::<Vec<_>>();
        assert!(ends.iter().zip(taken.keys().skip(1)).all(|(end, next)| end.0 != next.0 || end.1 <= next.1));
        let window = layout.bank(26).start + layout.window_ids().start * layout.page_bytes;
        assert!(taken.keys().all(|&(keys, at)| keys || !(window..layout.bank(26).end).contains(&at)));
    }

    #[test]
    fn a_tail_takes_the_scales_of_its_keys_along() {
        let cfg = GlmLoopConfig::from_hf(&testing::config()).unwrap();
        let layout = layout(&cfg);
        assert_eq!(row_parts(&layout, Region::Records, 5, None), [(0, 5 * 656)]);
        assert_eq!(row_parts(&layout, Region::Keys, 5, None), [(0, 5 * 128), (64 * 128, 20)]);
        assert_eq!(row_parts(&layout, Region::Keys, 64, None), [(0, 64 * 128), (64 * 128, 256)]);
    }

    /// Of an open page the rows that are there and all headers, of a full one everything; in the window also the rows that the next
    /// one no longer reads.
    #[test]
    fn a_page_of_bms_records_has_its_headers() {
        use cuteafd_core::MlaKvLayout;
        for (kv, record, page_bytes) in [(MlaKvLayout::I4m, 416, 27_712), (MlaKvLayout::I4mRopeI8, 352, 23_616)] {
            let cfg = GlmLoopConfig::from_hf(&testing::config()).unwrap().with_kv_cache(kv);
            let (layout, bms) = (layout(&cfg), kv.bms_page(cfg.qk_rope_head_dim, PAGE_ROWS));
            assert_eq!(layout.page_bytes, page_bytes);
            assert_eq!(row_parts(&layout, Region::Records, 5, bms), [(0, 5 * record), (64 * record, page_bytes - 64 * record)]);
            assert_eq!(row_parts(&layout, Region::Records, 64, bms).iter().map(|part| part.1).sum::<usize>(), page_bytes);
            let mut pool = WindowPool::new(WindowPages::new(&cfg, 1), 1, layout.window_ids().start, layout.window_pages).unwrap();
            for start in (0..230).step_by(46) { pool.reserve(0, start, 46).unwrap(); pool.commit(0, start + 46).unwrap(); }
            // Row 230 reads from row 103 on: pages 1 to 3, the last with 38 rows.
            let found = window_rows(&layout, &pool, 0, 230, bms).unwrap();
            assert_eq!(found.iter().map(|part| part.2).collect::<Vec<_>>(), [64, 64, 38].into_iter().flat_map(|rows| [rows * record, page_bytes - 64 * record]).collect::<Vec<_>>());
        }
    }

    #[test]
    fn native_mtp_host_geometry_matches_admission() -> Result<()> {
        use crate::shared::{bms_mla::open_pages::OpenPages, memory::{device::Device, TEST}};
        use cuteafd_core::MlaKvLayout;
        use cuteafd_loader_glm54::families::glm54::{admission::{gather_mtp, Cards, FactsRequest}, Catalog, Launch, LaunchRequest, Purpose};
        use cuteafd_loader_placement::plan::{checkpoint::{Checkpoint, CheckpointView, CoreView}, fitq_decode, fitq_prefill};
        use cuteafd_loader_plan::plan::MediaMode;

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        for gpu in 0..2 { fixture.configure_memory(&library, gpu, 2 << 30)?; }
        let dir = tempfile::tempdir()?;
        let package = testing::write_planner_inputs(dir.path(), |_| "fq4");
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let checkpoint = Checkpoint::open_view(&view)?;
        for (gpus, kv) in [(1, MlaKvLayout::Fp8), (2, MlaKvLayout::Fp8), (1, MlaKvLayout::I4m)] {
            let mut catalog = Catalog::open(&view)?;
            catalog.cfg = catalog.cfg.with_kv_cache(kv);
            let programs = if kv.is_bms() {
                let path = dir.path().join("i4m");
                std::fs::create_dir(&path)?;
                testing::install(&path, &catalog.cfg, catalog.routed_programs(&view)?, testing::exported_scratch)
            } else { package.programs.clone() };
            let launch = Launch::open(&view, catalog.into(), &LaunchRequest {
                purpose: Purpose::Serve, programs: &programs, sms: &[188, 188][..gpus], sparks: 4,
                decode_rows: 64, prefill_rows: 256, waves: 1, context: 8192, sequences: 2,
                prefill: fitq_prefill::Request::Auto, decode: fitq_decode::Request::AUTO,
            })?;
            let inputs = gather_mtp(&FactsRequest {
                checkpoint: &checkpoint, launch: &launch, cards: Cards::Planned(vec![95 << 30; gpus]),
                sparks: vec![115 << 30; 4], explicit_context: true, pool_tokens: None, target_pool_tokens: None,
                draft: None, vision: MediaMode::Off, vision_replicas: 1, media_cache_bytes: None,
                host: (256 << 30, 240 << 30), host_cache_bytes: None, prefix_entries: 32, prefix_mark_budget: 1 << 30,
                prefix_slots: None, prefix_min_tokens: None, replies: Default::default(), decode_graphs: true,
                expert_usage: false, resident_weight_limit: None, kv_tier: Default::default(),
            }, 3)?;
            let (cfg, slots, layout) = (&inputs.cfg, inputs.shape.sequences, inputs.cache(3)?);
            let mut pairs = Vec::new();
            let mut banks = Vec::new();
            for gpu in 0..gpus {
                let device = Device { library: &library, id: gpu as i32 };
                let mut cache = Cache::new(device, layout.clone())?;
                if let Some(segment) = MarkLayout::new(cfg, gpus).open_rows {
                    let staging = cuteafd_core::BmsStaging::new(slots, segment.layers, segment.channels, 64)
                        .map_err(|error| anyhow::anyhow!("{error:?}"))?;
                    cache.open = Some(OpenPages::allocate(device, "glm54", staging)?);
                }
                let allocate = |bytes| Allocation::new(device, bytes, TEST).map(Rc::new);
                banks.push([allocate(layout.bank(0).len())?, allocate(layout.index_bank(0).len())?]);
                pairs.push((cache, Rc::new(Stream::new(device)?)));
            }
            let device = pairs[0].1.device;
            let draft = inputs.native_draft().unwrap();
            let pending = Rc::new(Allocation::new(device, draft.pending_bytes, TEST)?);
            let open = draft.open.map(|staging| OpenPages::allocate(device, "glm54", staging)).transpose()?;
            let window = WindowPool::new(WindowPages::new(cfg, gpus), slots, layout.window_ids().start, layout.window_pages)?;
            let prefix = Prefix::new(cfg, pairs, Rc::new(RefCell::new(window)), inputs.mark_slots)?
                .with_mtp(Some(MtpCache { pending, slots, pitch: cfg.hidden * 2, banks, open }))?;
            let live = prefix.layout().host_geometry();
            assert_eq!(inputs.host_geometry, live, "gpus={gpus} kv={kv:?}");
            // Only the lead card holds the draft mark. Other cards contribute a target mark each.
            assert_eq!(inputs.mark_bytes + (gpus - 1) as u64 * prefix.mark_bytes as u64, live.mark_bytes);
        }
        Ok(())
    }

    /// `#1521` PR 7: verifies GLM-5.4 `Prefix::kv_tier_spec()`, `Prefix::layout()`,
    /// `Cache::new_with_dmabuf`, and `PrefixFamilyPageMapper::component_specs()` 1:1 parity with
    /// `spark_kv_components_for_layout` across BOTH 1-GPU (`Uniform`) and 2-GPU (`Parity`
    /// ContextSplit), and BOTH non-BMS (`Fp8`) and real BMS (`I4m`, `OpenPageRows::CarriedByMark`).
    #[tokio::test]
    async fn glm54_kv_tier_spec_dmabuf_and_mapper_component_parity() -> Result<()> {
        use super::super::record_scratch::MissScratch;
        use cuteafd_loader_glm54::families::glm54::placement::RecordScratchPlan;
        use crate::shared::bms_mla::open_pages::OpenPages;
        use crate::shared::kv_paging::PrefixFamilyPageMapper;
        use crate::shared::memory::device::{Device, Stream};
        use cuteafd_core::prefix::OpenPageRows;
        use cuteafd_core::remote_arena::DMABUF_AFFINE_OVERALLOC_BYTES;
        use cuteafd_core::MlaKvLayout;
        use cuteafd_engine::prefix::validate_family_kv_tier_spec;
        use cuteafd_loader_glm54::families::glm54::placement::spark_kv_components_for_layout;
        use cuteafd_loader_placement::placement::bms::BmsCharges;
        use cuteafd_loader_placement::placement::planner::SM120_ALLOCATION_GRANULARITY_BYTES;

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        for gpu in 0..2 {
            fixture.configure_memory(&library, gpu, 2 << 30)?;
        }
        let base_cfg = GlmLoopConfig::from_hf(&testing::config())?;

        for (gpus, kv) in [
            (1usize, MlaKvLayout::Fp8),
            (1usize, MlaKvLayout::I4m),
            (2usize, MlaKvLayout::Fp8),
            (2usize, MlaKvLayout::I4m),
        ] {
            let cfg = base_cfg.clone().with_kv_cache(kv);
            let cache_layout = CacheLayout::new(&cfg, gpus, 3, 2, 64)?;
            let mut pairs = Vec::with_capacity(gpus);
            let mut gpu_ranges: Vec<(i32, u64, u64)> = Vec::new();
            for gpu in 0..gpus {
                let device = Device { library: &library, id: gpu as i32 };
                let mut cache = Cache::new_with_dmabuf(device, cache_layout.clone(), true)?;
                if kv.is_bms() {
                    assert!(MissScratch::new(device, &RecordScratchPlan::new(&cfg, 1)?).is_err());
                    let bms_layers = MarkLayout::new(&cfg, gpus)
                        .open_rows
                        .expect("BMS mark layout must include open_rows")
                        .layers;
                    let charges = BmsCharges::new(bms_layers as u64, 2, 64, 64)
                        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
                    cache.open = Some(OpenPages::allocate(device, "glm54", charges.staging)?);
                }
                // Verify exact dma-buf backing size matches Glm54Inputs::pool_owners!
                let want_rec = (cache_layout.bytes()? + DMABUF_AFFINE_OVERALLOC_BYTES)
                    .next_multiple_of(SM120_ALLOCATION_GRANULARITY_BYTES as usize);
                let want_idx = (cache_layout.index_bytes()? + DMABUF_AFFINE_OVERALLOC_BYTES)
                    .next_multiple_of(SM120_ALLOCATION_GRANULARITY_BYTES as usize);
                let kv_owners = cache.owners();
                assert_eq!(kv_owners[0].raw_buffer().bytes, want_rec);
                assert_eq!(kv_owners[1].raw_buffer().bytes, want_idx);
                assert_eq!(cache.records().ptr as usize % 4096, 0);
                assert_eq!(cache.keys().ptr as usize % 4096, 0);
                gpu_ranges.push((gpu as i32, cache.records().ptr as u64, cache.records().bytes as u64));
                gpu_ranges.push((gpu as i32, cache.keys().ptr as u64, cache.keys().bytes as u64));
                let stream = Rc::new(Stream::new(device)?);
                pairs.push((cache, stream));
            }
            let window = Rc::new(RefCell::new(WindowPool::new(
                WindowPages::new(&cfg, gpus),
                2,
                cache_layout.window_ids().start,
                cache_layout.window_pages,
            )?));
            let mut prefix = Prefix::new(&cfg, pairs, window, 2)?;
            let spec = prefix.kv_tier_spec();
            let fam_layout = prefix.layout();
            assert_eq!(
                fam_layout.open_page,
                if kv.is_bms() {
                    OpenPageRows::CarriedByMark
                } else {
                    OpenPageRows::NoBmsPages
                },
                "gpus={gpus} kv={kv:?} live Prefix::layout().open_page"
            );
            validate_family_kv_tier_spec(&spec, fam_layout)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            assert!(spec.has_positional_marks);
            assert_eq!(spec.parity_pool, gpus == 2);
            assert_eq!(prefix.kv_owners().len(), 2 * gpus);
            if !kv.is_bms() {
                let plan = RecordScratchPlan::new(&cfg, 1)?;
                let host_count = prefix.owners().len();
                for (rank, cache) in prefix.caches.iter_mut().enumerate() {
                    let miss = MissScratch::new(Device { library: &library, id: rank as i32 }, &plan)?;
                    assert_eq!(miss.owner(rank).bytes, plan.raw as u64);
                    assert_eq!(miss.allocation.buffer.ptr as usize % 4096, 0);
                    cache.miss = Some(miss);
                }
                assert_eq!(prefix.owners().len(), host_count);
                assert_eq!(prefix.kv_owners().len(), 3 * gpus);
            }
            assert_eq!(prefix.mark_owners().len(), gpus);

            let mapper = PrefixFamilyPageMapper::from_family_with_devices(&prefix, |r| {
                gpu_ranges
                    .iter()
                    .find(|&&(_, base, len)| r.addr >= base && r.addr + r.bytes as u64 <= base + len)
                    .map(|&(dev, _, _)| dev)
                    .ok_or_else(|| crate::shared::kv_paging::KvPagingError::Rejected("unmapped".into()))
            })?;
            let planned = spark_kv_components_for_layout(&cache_layout)?;
            assert_eq!(
                mapper.component_specs(),
                planned,
                "gpus={gpus} kv={kv:?}: live mapper must match Glm54Inputs::spark_kv_components 1:1"
            );
            assert_eq!(mapper.device_ids().len(), gpus);
            if !kv.is_bms() {
                use crate::shared::kv_paging::{BackingTier, KvTierPageMapper};
                let component = MissScratch::COMPONENT;
                assert_eq!(mapper.store_leg_specs(BackingTier::SparkRdma)[component.vault_id as usize], component);
                assert_eq!(mapper.component_specs()[component.vault_id as usize],
                    (cache_layout.banks as u32, RecordScratchPlan::new(&cfg, 1)?.page));
                super::record_tests::check_history(&mut prefix, mapper, &fixture, &RecordScratchPlan::new(&cfg, 1)?).await?;
            }

            // `#1623` R2: verify GLM-5.4 admission `HostCacheGeometry` (1x single-rank page,
            // logical `PAGE_ROWS` = 64, rank-summed marks) matches live `Prefix::layout()` on BOTH
            // 1-GPU and TP2 Parity (`HostDdr5` receipts + `Spark` mark vault parity)!
            let adm_page_bytes = (cache_layout.page_stride() + cache_layout.index_page_stride()) as u64;
            let adm_mark_bytes = (MarkLayout::new(&cfg, gpus).bytes()? as u64) * (gpus as u64);
            let adm_geom = cuteafd_core::prefix::HostCacheGeometry {
                unit_rows: PAGE_ROWS as u64,
                page_bytes: adm_page_bytes,
                mark_bytes: adm_mark_bytes,
                draft_bytes: 0,
                draft_page_bytes: 0,
            };
            assert_eq!(adm_geom.unit_rows, fam_layout.page_rows as u64, "gpus={gpus} kv={kv:?}");
            assert_eq!(adm_geom.page_bytes, fam_layout.page_bytes as u64, "gpus={gpus} kv={kv:?}");
            assert_eq!(adm_geom.mark_bytes, fam_layout.mark_bytes as u64, "gpus={gpus} kv={kv:?}");
            if gpus == 2 {
                use crate::shared::kv_paging::{
                    build_shared_kv_tier_runtime_with_plan,
                    verify_startup_allocation_receipts_against_plan, MarkSideVault,
                    OwnedCudaMarkSideVault,
                };
                use crate::shared::prefix::{CudaCopyEngine, HostCopyEngine, KvTierModeArg, PrefixArgs};
                use cuteafd_core::prefix::KvTierPlanMode;
                use cuteafd_engine::prefix::{MarkSlot, PrefixCache, PrefixConfig};
                use cuteafd_hostcache::copy::CopyEngine;

                let host_quota = 256u64 << 20;
                let ddr5_plan = cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                    KvTierPlanMode::HostDdr5,
                    host_quota,
                    true,
                    0,
                    adm_geom,
                    8,
                    Some(8192),
                )?;
                let mut prefix_args = PrefixArgs::sidecar_device_only(1);
                prefix_args.kv_tier = KvTierModeArg::HostDdr5;
                prefix_args.host_cache_bytes = crate::shared::prefix::HostBudget::Bytes(host_quota);
                prefix_args.prefix_cache_entries = 8;
                prefix_args.prefix_cache_min_tokens = 8192;
                let mut host_cfg = cuteafd_hostcache::config::Config::default();
                host_cfg.bytes = host_quota;
                let host_engine = HostCopyEngine::registered_owned(
                    &library,
                    prefix.owners(),
                )?;
                let host = HostCopyEngine::prepare_for_kv_tier(
                    prefix_args.kv_tier,
                    Some((host_cfg, host_engine)),
                )?;
                let mut cache: PrefixCache<HostCopyEngine<'_>> = PrefixCache::new(
                    fam_layout,
                    PrefixConfig {
                        entries: 8,
                        mark_slots: 2,
                        keep_logits: true,
                        min_tokens: 8192,
                    },
                    host,
                )?;
                let rt = build_shared_kv_tier_runtime_with_plan(
                    &prefix_args,
                    &prefix,
                    &mut cache,
                    Some(ddr5_plan),
                )?
                .expect("GLM-5.4 TP2 HostDdr5 KvTierRuntime");
                let report = verify_startup_allocation_receipts_against_plan(
                    &rt,
                    &cache,
                    &[0, 1],
                    &ddr5_plan,
                )?;
                assert_eq!(report.pinned_chunk_bytes, ddr5_plan.total_pinned_bytes);
                assert_eq!(report.pinned_chunk_count, ddr5_plan.total_chunk_count());

                let spark_plan = cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                    KvTierPlanMode::Spark,
                    host_quota,
                    true,
                    64,
                    adm_geom,
                    8,
                    Some(8192),
                )?;
                let mark_cuda = CudaCopyEngine::registered_owned(&library, prefix.mark_owners())?;
                mark_cuda.check_registered(&prefix.mark_segments(MarkSlot(0)))?;
                let mv = OwnedCudaMarkSideVault::new(
                    mark_cuda,
                    fam_layout.mark_bytes,
                    spark_plan.mark_quota_bytes,
                )?;
                assert_eq!(
                    <OwnedCudaMarkSideVault<'_> as MarkSideVault<HostCopyEngine<'_>>>::capacity_slots(&mv),
                    spark_plan.mark_slots()
                );
                assert_eq!(mv.total_pinned_bytes(), spark_plan.total_pinned_bytes);
                assert_eq!(mv.chunk_count(), spark_plan.total_chunk_count());
            }
        }
        Ok(())
    }
}
