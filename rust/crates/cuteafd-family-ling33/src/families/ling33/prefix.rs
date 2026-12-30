//! Ling-3.3-flash in the prefix cache, whose pages are this family's units ([`super::pools`]). What a sequence has left
//! behind is more than its units: recurrent states, convolution tails and open blocks. A snapshot keeps a copy of them, its
//! mark, so a request goes on only where a snapshot ends, and from there as if it had computed every row itself. With BMS
//! records the mark also has the BF16 rows of the open page, which only become records with the page's last row. With a
//! drafter it has the request's rings, so that a request that goes on from the snapshot drafts with the context of the
//! one that wrote it. Units and marks have copies in pinned main memory if the plan admitted some. A plan without marks
//! keeps no snapshots.
use super::{draft::Drafter, engine::{Cache, Engine}, owners::Owner, pools::{self, IndexTable, UNIT_PAGES, UNIT_ROWS}, scheduler::{Placement, Sizes, Snapshots}};
use crate::shared::{
    bms_kernels::copy_open_page,
    draft::window_marks::WindowMarks,
    bms_mla::open_pages::page_parts,
    memory::{device::{Allocation, Stream}, Tag},
    prefix::{cuda_copy::range, view, HostCopyEngine, PrefixArgs, PrefixCopies, Reader, Toggle},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{concurrency::AUTO_ENTRIES, prefix::OpenPageRows, BmsPageLayout, DraftRecords, KvRecords, KvSplit, PrefixIdentity};
use cuteafd_engine::prefix::{BoxError, FamilyLayout, MarkSlot, MarkStore, PageOwners, PrefixCache, PrefixConfig, PrefixFamily, ReuseRule, TailCopy};
use cuteafd_ffi::{ling33::{INDEX_KEY_BYTES, INDEX_PAGE_BLOCKS, INDEX_PAGE_BYTES, INDEX_SCALE_BYTES}, CuteafdDeviceBuffer as Buffer};
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_loader_ling33::families::ling33::{cache::{KdaState, StateLayout, PAGE_ROWS}, Ling33Config};
use std::{cell::{Cell, RefCell}, collections::BTreeSet, ops::Range, rc::Rc};

/// One GPU's part of every unit and of every mark, and the states of the sequences that a mark is a copy of.
struct Card<'a> {
    /// Records and index keys of this GPU's MLA layers.
    cache: Cache<'a>,
    /// The planner's: where a mark lies in the arena, and its parts in the mark.
    layout: StateLayout,
    /// BMS records: the layout of a page.
    bms: Option<BmsPageLayout>,
    /// Recurrent states, convolution tails and open blocks of all slots.
    live: [Rc<Allocation<'a>>; 3],
    /// `ling33.r{gpu}.marks`, if the plan has marks.
    arena: Option<Rc<Allocation<'a>>>,
    /// The engine's, which the copies are ordered against.
    stream: Rc<Stream<'a>>,
}

impl Card<'_> {
    /// Every part of mark `mark` with its place in slot `slot`, in the order of the mark. Behind them are the rows of the open
    /// page ([`Self::move_open_page`]).
    fn parts(&self, mark: usize, slot: usize) -> Result<Vec<(Buffer, Buffer)>> {
        let layout = &self.layout;
        // The layout would panic.
        ensure!(mark < layout.marks && slot < layout.slots, "Ling-3.3 has no prefix mark {mark} or no slot {slot} on GPU {}", layout.gpu);
        let arena = self.arena.as_ref().context("Ling-3.3 has no prefix marks")?.buffer;
        let [recurrent, conv, tails] = self.live.each_ref().map(|owner| owner.buffer);
        let pair = |saved: Range<usize>, owner: Buffer, live: Range<usize>| -> Result<(Buffer, Buffer)> {
            Ok((view(arena, saved.start, saved.len())?, view(owner, live.start, live.len())?))
        };
        let states = (0..layout.kda.layers).map(|layer| pair(layout.mark_kda_state(mark, layer), recurrent, layout.slot(layer, slot)));
        let convs = (0..layout.kda.layers).map(|layer| pair(layout.mark_kda_conv(mark, layer), conv, layout.conv_slot(layer, slot)));
        // A GPU counts the MLA layers it has.
        let blocks = (0..layout.mla_layers).map(|local| pair(layout.mark_csa_tail(mark, local), tails, layout.tail(local, slot)));
        states.chain(convs).chain(blocks).collect()
    }

    /// With BMS records, the rows of slot `slot`'s open page and their place in mark `mark`. Behind row `len` they are zero in
    /// the mark, so that the same sequence always gives the same bytes.
    fn move_open_page(&self, copies: &PrefixCopies<'_>, mark: usize, slot: usize, len: usize, capture: bool) -> Result<()> {
        let Some(open) = &self.cache.open else { return Ok(()) };
        let arena = self.arena.as_ref().context("Ling-3.3 has no prefix marks")?.buffer;
        let saved = self.layout.mark_parts(mark).bms_rows;
        let saved = view(arena, saved.start, saved.len())?;
        // SAFETY: views of allocations that the cards hold until `copies` has ended.
        unsafe { copy_open_page(copies, self.stream.device.library, self.layout.gpu, open.segment(), open.slot(slot)?, saved, len, capture) }
    }

    /// What a record page keeps of its first `rows` rows, as offsets in the page and bytes: their records, and with BMS
    /// records the headers behind all of them.
    fn records(&self, rows: usize) -> Vec<(usize, usize)> {
        self.bms.map_or_else(|| vec![(0, rows * self.cache.layout.page_bytes / PAGE_ROWS)], |page| page_parts(page, rows).into())
    }

    /// What unit `unit` holds of its first `rows` rows, in every MLA layer of this GPU: their records, and the keys and
    /// the scales of their complete blocks. An open block is in the mark. Pieces that touch are one.
    fn unit(&self, unit: u32, rows: usize) -> Result<Vec<Buffer>> {
        let layout = &self.cache.layout;
        let unit = unit as usize;
        ensure!(unit < layout.history_pages / UNIT_PAGES && rows <= UNIT_ROWS, "Ling-3.3 has no unit {unit} of {rows} rows on GPU {}", layout.gpu);
        let blocks = pools::blocks(rows);
        let mut pieces: Vec<Buffer> = Vec::new();
        for bank in 0..layout.banks {
            let page = layout.index_bank(bank).start + unit * layout.index_page_bytes;
            let first = layout.bank(bank).start + unit * UNIT_PAGES * layout.page_bytes;
            let records = (0..rows.div_ceil(PAGE_ROWS)).flat_map(|at| self.records(PAGE_ROWS.min(rows - at * PAGE_ROWS)).into_iter()
                .map(move |(part, bytes)| (first + at * layout.page_bytes + part, bytes)))
                .map(|(at, bytes)| view(self.cache.records(), at, bytes)).collect::<Result<Vec<_>>>()?;
            let keys = [view(self.cache.keys(), page, blocks * INDEX_KEY_BYTES)?,
                view(self.cache.keys(), page + INDEX_PAGE_BLOCKS * INDEX_KEY_BYTES, blocks * INDEX_SCALE_BYTES)?];
            for piece in records.into_iter().chain(keys) {
                match pieces.last_mut() {
                    Some(last) if last.ptr.wrapping_byte_add(last.bytes) == piece.ptr => last.bytes += piece.bytes,
                    _ if piece.bytes > 0 => pieces.push(piece),
                    _ => {}
                }
            }
        }
        Ok(pieces)
    }
}

/// What the prefix cache keeps on the cards. A unit is the records and index keys of 256 tokens in every MLA layer, on the
/// GPU that has the layer. A mark is what a sequence goes on from besides its units: every GPU keeps the recurrent states
/// and convolution tails of its heads and the open blocks of its MLA layers. Each GPU copies its own on a stream of its
/// own; neither reads the other's.
pub struct Cards<'a> {
    /// First, because its end waits for the copies, which use what the cards hold.
    copies: PrefixCopies<'a>,
    cards: Vec<Card<'a>>,
}

impl<'a> Cards<'a> {
    /// The units of `engine`, and an arena of `marks` marks on every GPU, whose states the plan has laid out for as many.
    pub fn new(engine: &Engine<'a>, marks: usize) -> Result<Self> {
        let cards = engine.gpus.iter().map(|gpu| {
            let layout = gpu.states.layout.clone();
            ensure!(layout.marks == marks, "Ling-3.3's states are planned for {} prefix marks on GPU {}, not {marks}", layout.marks, layout.gpu);
            let cache = gpu.cache.clone();
            ensure!(cache.layout.index_page_bytes == INDEX_PAGE_BYTES, "Ling-3.3's prefix cache copies index pages of {INDEX_PAGE_BYTES} bytes");
            // Without BMS pages a page is its records one behind the other. A mark has the open page of every MLA layer.
            let bms = cache.layout.kv_cache.bms_page(engine.cfg.qk_rope_dim, PAGE_ROWS);
            ensure!(bms.is_none_or(|page| page.stride() == cache.layout.page_bytes)
                && layout.bms_open_mark_bytes()? == cache.open.as_ref().map_or(0, |open| open.segment().bytes()) && bms.is_some() == cache.open.is_some(),
                "Ling-3.3's snapshots differ from the plan of {} pages", cache.layout.kv_cache);
            let arena = match layout.marks_bytes()? {
                0 => None,
                bytes => Some(Rc::new(Allocation::new(gpu.stream.device, bytes, Tag::prefix("ling33/marks"))?)),
            };
            Ok(Card { cache, layout, bms, live: gpu.states.saved(), arena, stream: gpu.stream.clone() })
        }).collect::<Result<Vec<_>>>()?;
        let readers = engine.gpus.iter().map(|gpu| vec![Reader { device: gpu.stream.device.id, stream: gpu.stream.raw }]).collect();
        Ok(Self { copies: PrefixCopies::new(engine.lead().stream.device.library, readers)?, cards })
    }

    pub fn marks(&self) -> usize { self.cards[0].layout.marks }

    /// Bytes of one mark on all GPUs.
    pub fn mark_bytes(&self) -> Result<usize> { self.cards.iter().map(|card| card.layout.mark_bytes()).sum() }

    /// Bytes of one unit on all GPUs.
    pub fn unit_bytes(&self) -> Result<usize> { self.cards.iter().map(|card| card.cache.layout.unit_bytes()).sum() }

    /// What copies in main memory are read from and written to: the units and the marks of every GPU.
    fn allocations(&self) -> Vec<Rc<Allocation<'a>>> {
        self.cards.iter().flat_map(|card| card.cache.owners().into_iter().chain(card.arena.clone())).collect()
    }

    /// Exportable MLA KV + CSA index buffers only (passed to Spark `RemoteArenaCopyEngine`).
    fn kv_allocations(&self) -> Vec<Rc<Allocation<'a>>> {
        self.cards.iter().flat_map(|card| card.cache.owners()).collect()
    }

    /// Positional mark arenas only (registered into `mark_host_ddr5` under `KV_TIER=spark`).
    fn mark_allocations(&self) -> Vec<Rc<Allocation<'a>>> {
        self.cards.iter().filter_map(|card| card.arena.clone()).collect()
    }

    /// The arenas of the marks under the plan's names. The units are the engine's.
    pub fn owners(&self) -> Vec<Owner> {
        self.cards.iter().filter_map(|card| Some(Owner::device(format!("ling33.r{}.marks", card.layout.gpu), card.arena.as_ref()?.raw_buffer()))).collect()
    }

    /// The states, convolution tails, open blocks and open page of slot `slot`, whose sequence ends at `len`, go into `mark`,
    /// behind the steps already queued.
    pub fn capture(&self, mark: MarkSlot, slot: usize, len: usize) -> Result<()> { self.copy(mark, slot, len, true) }

    /// `mark` replaces all that slot `slot` has of an earlier sequence, before the next step reads it.
    pub fn restore(&self, mark: MarkSlot, slot: usize, len: usize) -> Result<()> { self.copy(mark, slot, len, false) }

    fn copy(&self, mark: MarkSlot, slot: usize, len: usize, capture: bool) -> Result<()> {
        let mut copies = Vec::new();
        for (gpu, card) in self.cards.iter().enumerate() {
            copies.extend(card.parts(mark.0 as usize, slot)?.into_iter().map(|(saved, live)| if capture { (gpu, saved, live) } else { (gpu, live, saved) }));
        }
        // SAFETY: views of allocations that `cards` holds until `copies` has ended; a mark and a slot never overlap.
        unsafe { self.copies.copy_d2d(&copies)? };
        self.cards.iter().try_for_each(|card| card.move_open_page(&self.copies, mark.0 as usize, slot, len, capture))
    }

    /// The first rows of a unit go into another one, which nobody reads yet.
    pub fn copy_unit(&self, copy: TailCopy) -> Result<()> {
        ensure!(copy.from != copy.to && copy.owner.is_none(), "Ling-3.3 copies rows between two units that every GPU has its part of");
        let mut copies = Vec::new();
        for (gpu, card) in self.cards.iter().enumerate() {
            copies.extend(card.unit(copy.to, copy.rows)?.into_iter().zip(card.unit(copy.from, copy.rows)?).map(|(to, from)| (gpu, to, from)));
        }
        // SAFETY: views of the caches that `cards` holds until `copies` has ended; two units never overlap.
        unsafe { self.copies.copy_d2d(&copies) }
    }

    /// What the host copy of a unit is made of: for every GPU and each of its MLA layers the four record pages, then the
    /// index page.
    pub fn unit_segments(&self, unit: u32) -> Result<Vec<DeviceRange>> {
        Ok(self.cards.iter().map(|card| card.unit(unit, UNIT_ROWS)).collect::<Result<Vec<_>>>()?.into_iter().flatten().map(range).collect())
    }

    /// Waits for the copies queued so far.
    pub fn drain(&self) -> Result<()> { self.copies.drain() }

    /// What the host copy of `mark` is made of: one piece a GPU.
    pub fn mark_segments(&self, mark: MarkSlot) -> Result<Vec<DeviceRange>> {
        self.cards.iter().map(|card| {
            let arena = card.arena.as_ref().filter(|_| (mark.0 as usize) < card.layout.marks).with_context(|| format!("Ling-3.3 has no prefix mark {}", mark.0))?;
            let place = card.layout.mark(mark.0 as usize);
            Ok(range(view(arena.buffer, place.start, place.len())?))
        }).collect()
    }
}

/// The drafter's part of every mark, on the drafter's card: a header and one request's rings.
struct Rings<'a> {
    /// First, because its end waits for the copies into the arena.
    marks: WindowMarks<'a>,
    arena: Rc<Allocation<'a>>,
    drafter: Rc<Drafter<'a>>,
}

impl<'a> Rings<'a> {
    fn new(engine: &Engine<'a>, drafter: Rc<Drafter<'a>>, marks: usize) -> Result<Self> {
        let lead = &engine.lead().stream;
        let rings = WindowMarks::new(&drafter.common, lead.device, lead.raw, Tag::prefix("ling33/draft-mark-header"))?;
        let arena = Rc::new(Allocation::new(rings.device(), marks * rings.bytes(), Tag::prefix("ling33/draft-marks"))?);
        Ok(Self { marks: rings, arena, drafter })
    }

    fn mark(&self, mark: MarkSlot) -> Result<Buffer> { view(self.arena.buffer, mark.0 as usize * self.marks.bytes(), self.marks.bytes()) }

    /// The arena and the pinned header under the plan's names. The plan counts the drafter's card as it counts the cards.
    fn owners(&self) -> [Owner; 2] {
        let header = self.marks.header();
        [Owner::device(format!("ling33.r{}.draft_marks", usize::from(self.drafter.common.is_remote())), self.arena.raw_buffer()),
            Owner { id: "ling33.host.draft_mark_header".into(), card: None, address: header.ptr as u64, bytes: header.bytes as u64 }]
    }
}

/// A request goes on from a snapshot only where the snapshot has its states.
pub fn check_partial(args: &PrefixArgs) -> Result<()> {
    ensure!(args.prefix_partial == Toggle::Off,
        "--prefix-partial on: a Ling-3.3-flash request can only go on where a snapshot has its recurrent states; set it to off");
    Ok(())
}

/// Ling-3.3-flash's side of the prefix cache: units shared by reference, and a mark with every snapshot.
pub struct Kept<'a> {
    cards: Cards<'a>,
    layout: FamilyLayout,
    identity: PrefixIdentity,
    table: Rc<RefCell<IndexTable>>,
    /// The engine's count of the rows in every slot's states.
    state_rows: Rc<[Cell<usize>]>,
    context: usize,
    /// Main memory for copies of snapshots, as the plan admitted it.
    host_bytes: u64,
    /// A new request starts its rings empty.
    drafter: Option<Rc<Drafter<'a>>>,
    /// With a drafter and marks: the rings in every mark.
    rings: Option<Rings<'a>>,
}

/// What a snapshot's bytes are. Another engine reads them back only with the same records, the same precision of the
/// recurrent states, the same share of every GPU and the same rings of a drafter (`draft`), if its marks have some.
/// An identity without a geometry means MLA layers by turns; any other layout is named by the owner of each layer.
fn identity(cfg: &Ling33Config, states: &StateLayout, draft: Option<DraftRecords>) -> PrefixIdentity {
    let schema = match states.kda.state { KdaState::F32 => "ling33_csa_kda_f32_v1", KdaState::Bf16 => "ling33_csa_kda_bf16_v1" };
    let split = match states.gpus { 1 => KvSplit::Whole, ranks => KvSplit::Layers { ranks } };
    let identity = PrefixIdentity::new(schema, KvRecords::Mla { layout: states.kv_cache, latent: cfg.kv_lora_rank, rope: cfg.qk_rope_dim })
        .with_draft(draft).with_split(split);
    let owners = (0..cfg.mla_layers().len()).map(|n| states.owners.card(n, states.gpus) as u64).collect::<Vec<_>>();
    // Written out, and not asked of the layout: this is what the identities that exist already stand for.
    if (0..).zip(&owners).all(|(n, &owner)| owner == n % states.gpus as u64) { identity } else { identity.with_geometry(&owners) }
}

impl<'a> Kept<'a> {
    /// Over the units of `engine`, with the marks that `sizes` has from the plan. `table` is the one the steps upload.
    pub fn new(engine: &Engine<'a>, drafter: Option<Rc<Drafter<'a>>>, table: Rc<RefCell<IndexTable>>, sizes: &Sizes) -> Result<Self> {
        let cards = Cards::new(engine, sizes.marks)?;
        let rings = drafter.clone().filter(|_| sizes.marks > 0).map(|drafter| Rings::new(engine, drafter, sizes.marks)).transpose()?;
        let mark_bytes = cards.mark_bytes()? + rings.as_ref().map_or(0, |rings| rings.marks.bytes());
        let layout = FamilyLayout { page_rows: UNIT_ROWS, pages: engine.layout.units(), page_bytes: cards.unit_bytes()?, mark_bytes,
            draft_bytes: 0, draft_page_bytes: 0, rule: ReuseRule::EXACT, mark_store: MarkStore::Arena, page_owners: PageOwners::Uniform,
            open_page: cuteafd_core::prefix::OpenPageRows::of(engine.bms_pages(), true) };
        let draft = rings.as_ref().map(|rings| rings.drafter.common.draft_records());
        Ok(Self { cards, layout, identity: identity(&engine.cfg, &engine.lead().states.layout, draft), table, state_rows: engine.state_rows(),
            context: sizes.context, host_bytes: sizes.host_bytes, drafter, rings })
    }

    /// The shared cache over these units and marks, with the copies in main memory that the plan admitted. `args` have
    /// their number of entries resolved, as the plan had. The cache has to go before this does.
    pub fn cache(&self, args: &PrefixArgs) -> Result<PrefixCache<HostCopyEngine<'a>, ()>> {
        let (cache, _) = self.cache_with_spark(args, None)?;
        Ok(cache)
    }

    /// As [`Self::cache`], attaching Spark `#1519` RDMA KV tiering when `args.kv_tier` uses Spark
    /// and routing through `HostCopyEngine::prepare_for_kv_tier` for all modes.
    ///
    /// Returns `(cache, reported_bytes)` where `reported_bytes` is the Spark cluster vault bytes
    /// under `KV_TIER=spark|spark-ddr5` and the host cache quota otherwise.
    pub fn cache_with_spark(
        &self,
        args: &PrefixArgs,
        spark: Option<crate::shared::prefix::SparkKvTierSpec>,
    ) -> Result<(PrefixCache<HostCopyEngine<'a>, ()>, u64)> {
        check_partial(args)?;
        let entries = args.prefix_cache_entries;
        ensure!(entries != AUTO_ENTRIES, "Ling-3.3's prefix cache needs the number of entries that its plan was made for");
        ensure!(entries == 0 || self.cards.marks() > 0, "--prefix-cache-entries {entries}: Ling-3.3's plan has no prefix marks on the cards");
        ensure!(self.host_bytes == 0 || args.host_cache_bytes.enabled(),
            "--host-cache-bytes {}, and Ling-3.3's plan has {} bytes of main memory for snapshots", args.host_cache_bytes, self.host_bytes);
        let library = self.cards.cards[0].stream.device.library;
        let kv_tier_mode = args.kv_tier.into_mode();
        let (host, reported_bytes) = if kv_tier_mode.uses_spark() {
            let spark_spec = spark.context(
                "Ling-3.3-flash KV_TIER=spark|spark-ddr5 requires an admitted SparkKvTierSpec with connected Spark peers",
            )?;
            let cluster_bytes = spark_spec
                .per_rank_arena_bytes
                .saturating_mul(spark_spec.peers.len()) as u64;
            // SAFETY: `self.kv_allocations()` retains strong `Rc<Allocation>` references inside
            // `RemoteArenaCopyEngine` through drop/quarantine.
            let engine = unsafe {
                crate::shared::prefix::HostTier::build(
                    cuteafd_core::remote_arena::HostCachePlacementMode::Spark,
                    library,
                    &[],
                    self.kv_allocations(),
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
            let host = match (entries, self.host_bytes) {
                (0, _) | (_, 0) => None,
                (_, bytes) => {
                    let allocations = self.all_allocations();
                    Some((args.host_config_for(self.layout, self.context, bytes)?, HostCopyEngine::registered_owned(library, allocations)?))
                }
            };
            let host_bytes = host.as_ref().map_or(0, |(config, _)| config.bytes);
            let prepared = HostCopyEngine::prepare_for_kv_tier(args.kv_tier, host)?;
            (prepared, host_bytes)
        };
        let config = PrefixConfig { entries: args.table_entries(&self.layout, self.cards.marks()), mark_slots: self.cards.marks(), keep_logits: true, min_tokens: args.prefix_cache_min_tokens };
        Ok((PrefixCache::new(self.layout, config, host)?, reported_bytes))
    }

    /// Exportable MLA KV + CSA index allocations only (for Spark RDMA dma-buf export).
    pub fn kv_allocations(&self) -> Vec<Rc<Allocation<'a>>> {
        self.cards.kv_allocations()
    }

    /// Positional mark arenas only, including the dSpark drafter's `rings.arena` when attached
    /// (registered into `mark_host_ddr5` under `KV_TIER=spark`).
    pub fn mark_allocations(&self) -> Vec<Rc<Allocation<'a>>> {
        self.cards
            .mark_allocations()
            .into_iter()
            .chain(self.rings.as_ref().map(|rings| rings.arena.clone()))
            .collect()
    }

    /// All KV/index and positional mark allocations (registered into `fallback_ddr5` under `KV_TIER=spark-ddr5`).
    pub fn all_allocations(&self) -> Vec<Rc<Allocation<'a>>> {
        self.cards
            .allocations()
            .into_iter()
            .chain(self.rings.as_ref().map(|rings| rings.arena.clone()))
            .collect()
    }

    /// The arenas of the marks, and what the drafter's part of them needs, under the plan's names.
    pub fn owners(&self) -> Vec<Owner> { self.cards.owners().into_iter().chain(self.rings.iter().flat_map(Rings::owners)).collect() }

    /// The row that the drafter's part of `mark` says its rings end at, for a test to write another one there.
    #[cfg(test)]
    pub(super) fn draft_mark_row(&self, mark: MarkSlot) -> Result<Buffer> {
        view(self.rings.as_ref().context("no marks of a drafter")?.mark(mark)?, 0, 8)
    }

    /// The rings of the request's slot start empty at row `origin`.
    pub(super) fn reset_drafter(&self, placement: &Placement, origin: usize) -> Result<()> {
        self.drafter.as_ref().map_or(Ok(()), |drafter| drafter.common.reset_context(placement.slot, origin))
    }

    fn check(&self, placement: &Placement, len: usize) -> Result<()> {
        ensure!(placement.slot < self.state_rows.len() && len <= self.context && pools::units(len) <= placement.pages.len(),
            "Ling-3.3 has no slot {} of {len} rows in {} units", placement.slot, placement.pages.len());
        let mut seen = BTreeSet::new();
        ensure!(placement.pages.iter().all(|&unit| (unit as usize) < self.layout.pages && seen.insert(unit)),
            "Ling-3.3 slot {} has a unit twice or one past the pool", placement.slot);
        Ok(())
    }
}

impl PrefixFamily for Kept<'_> {
    type Placement = Placement;

    fn layout(&self) -> FamilyLayout { self.layout }
    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        if self.layout.mark_bytes == 0 {
            return cuteafd_engine::prefix::FamilyKvTierSpec::unsupported(
                "ling33",
                cuteafd_engine::prefix::KvTierPageKind::MlaHybridWithMarks,
                true,
                false,
                self.layout.page_owners == PageOwners::Parity,
                self.layout.draft_bytes > 0 || self.layout.draft_page_bytes > 0,
                "Ling-3.3-flash KV tiering requires positive positional mark storage (mark_bytes > 0) (#1521)",
            );
        }
        if self.layout.draft_bytes > 0 || self.layout.draft_page_bytes > 0 {
            return cuteafd_engine::prefix::FamilyKvTierSpec::unsupported(
                "ling33",
                cuteafd_engine::prefix::KvTierPageKind::MlaHybridWithMarks,
                true,
                true,
                self.layout.page_owners == PageOwners::Parity,
                true,
                "Ling-3.3-flash KV tiering does not support separate draft page/ring pools (#1521)",
            );
        }
        cuteafd_engine::prefix::FamilyKvTierSpec::supported_with_marks_spark_and_host_ddr5(
            "ling33",
            cuteafd_engine::prefix::KvTierPageKind::MlaHybridWithMarks,
            UNIT_ROWS as u16,
            false,
            false,
        )
    }
    fn record_format(&self) -> PrefixIdentity { self.identity }
    /// Units of the same tokens may differ with the calls that computed them, until a card shows otherwise (#1399).
    fn host_pages_by_tokens(&self) -> bool { false }
    /// The states exist where a call has ended, and nowhere behind it.
    fn capture_reach(&self) -> usize { 0 }
    fn pages<'p>(&self, placement: &'p Placement) -> &'p [u32] { &placement.pages }
    fn placement_slot(&self, placement: &Placement) -> Option<usize> { Some(placement.slot) }
    fn commit_point(&self, placement: &Placement) -> usize { placement.len }
    /// A page of BMS records is written once more when it is full, so nobody shares an open one.
    fn write_frontier(&self, len: usize) -> usize {
        if matches!(self.layout.open_page, OpenPageRows::NoBmsPages) { len } else { cuteafd_core::bms_write_frontier(len) }
    }

    fn extend_pages(&self, placement: &mut Placement, pages: &[u32]) -> Result<(), BoxError> {
        // Nothing has written the new units, so no queued work looks their index pages up in another place.
        self.table.borrow_mut().bind(placement.pages.len(), pages)?;
        placement.pages.extend_from_slice(pages);
        Ok(())
    }

    /// The first step of a sequence zeroes the slot's states, so a new placement needs nothing but its length.
    fn bind(&self, placement: &mut Placement) -> Result<(), BoxError> {
        self.check(placement, 0)?;
        self.reset_drafter(placement, 0)?;
        placement.len = 0;
        Ok(())
    }

    fn discard(&self, placement: &mut Placement) -> Result<(), BoxError> {
        if let Some(drafter) = &self.drafter { drafter.common.discard_context(placement.slot)?; }
        placement.len = 0;
        Ok(())
    }

    fn capture(&self, mark: MarkSlot, placement: &Placement, len: usize) -> Result<(), BoxError> {
        self.check(placement, len)?;
        // After rows that were final but not kept, or before a step is accepted, the states are somewhere else.
        let states = self.state_rows[placement.slot].get();
        if len == 0 || placement.len != len || states != len {
            return Err(format!("a Ling-3.3 snapshot at {len} of slot {}, which ends at {} and has its states at {states}", placement.slot, placement.len).into());
        }
        self.cards.capture(mark, placement.slot, len)?;
        // The rings are in the mark only if they end where the sequence does and began with it.
        if let Some(rings) = &self.rings { rings.marks.capture(&rings.drafter.common, rings.mark(mark)?, Some((placement.slot, len)))?; }
        Ok(())
    }

    fn restore(&self, mark: Option<MarkSlot>, placement: &mut Placement, len: usize) -> Result<(), BoxError> {
        self.check(placement, len)?;
        match mark {
            Some(mark) if len > 0 => {
                self.cards.restore(mark, placement.slot, len)?;
                self.state_rows[placement.slot].set(len);
            }
            None if len == 0 => {}
            _ => return Err(format!("a Ling-3.3 request goes on at {len} only from a snapshot's mark").into()),
        }
        // The mark's rings, or empty ones from this row on if its writer's did not hold the whole sequence.
        match &self.rings {
            Some(rings) => { rings.marks.restore(&rings.drafter.common, mark.map(|mark| rings.mark(mark)).transpose()?, placement.slot, len)?; }
            None => self.reset_drafter(placement, len)?,
        }
        placement.len = len;
        Ok(())
    }

    fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> { Ok(self.cards.copy_unit(copy)?) }
    fn drain(&self) -> Result<(), BoxError> { Ok(self.cards.drain()?) }
    fn page_segments(&self, page: u32) -> Vec<DeviceRange> { self.cards.unit_segments(page).unwrap_or_default() }
    fn mark_segments(&self, mark: MarkSlot) -> Vec<DeviceRange> {
        let rings = self.rings.as_ref().map(|rings| rings.mark(mark).map(range)).transpose();
        self.cards.mark_segments(mark).and_then(|cards| Ok(cards.into_iter().chain(rings?).collect())).unwrap_or_default()
    }
}

/// A deployment with snapshots: as many marks on the cards as its plan has.
pub struct Keep;

impl<'a> Snapshots<'a> for Keep {
    type Family = Kept<'a>;

    fn open_with_spark(
        &self,
        engine: &Engine<'a>,
        drafter: Option<Rc<Drafter<'a>>>,
        table: Rc<RefCell<IndexTable>>,
        sizes: &Sizes,
        args: &PrefixArgs,
        _: usize,
        spark: Option<crate::shared::prefix::SparkKvTierSpec>,
    ) -> Result<(Kept<'a>, PrefixCache<HostCopyEngine<'a>, ()>, Vec<Owner>, u64)> {
        let family = Kept::new(engine, drafter, table, sizes)?;
        let (cache, reported_bytes) = family.cache_with_spark(args, spark)?;
        let owners = family.owners();
        Ok((family, cache, owners, reported_bytes))
    }

    fn all_allocations(&self, family: &Kept<'a>) -> Vec<Rc<Allocation<'a>>> {
        family.all_allocations()
    }

    fn mark_allocations(&self, family: &Kept<'a>) -> Vec<Rc<Allocation<'a>>> {
        family.mark_allocations()
    }
}

#[cfg(test)]
#[path = "prefix_tests.rs"]
pub(super) mod tests;
