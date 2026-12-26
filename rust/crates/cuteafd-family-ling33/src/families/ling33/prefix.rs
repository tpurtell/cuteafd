//! Ling-3.3-flash in the prefix cache, whose pages are this family's units ([`super::pools`]). What a sequence has left
//! behind is more than its units: recurrent states, convolution tails and open blocks. A snapshot keeps a copy of them, its
//! mark, so a request goes on only where a snapshot ends ([`Keep`]), and from there as if it had computed every row itself.
//! Units and marks have copies in pinned main memory if the plan admitted some. A deployment without marks takes no snapshots and computes every request in full ([`Recompute`]).
use super::{engine::{Cache, Engine}, owners::Owner, pools::{self, IndexTable, UNIT_PAGES, UNIT_ROWS}, scheduler::{Placement, Sizes, Snapshots}};
use crate::shared::{
    memory::{device::{Allocation, Stream}, Tag},
    prefix::{cuda_copy::range, view, HostCopyEngine, PrefixArgs, PrefixCopies, Reader, Toggle},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{concurrency::AUTO_ENTRIES, prefix::OpenPageRows, KvRecords, KvSplit, PrefixIdentity};
use cuteafd_engine::prefix::{BoxError, FamilyLayout, MarkSlot, MarkStore, PageOwners, PrefixCache, PrefixConfig, PrefixFamily, ReuseRule, TailCopy};
use cuteafd_ffi::{ling33::{INDEX_KEY_BYTES, INDEX_PAGE_BLOCKS, INDEX_PAGE_BYTES, INDEX_SCALE_BYTES}, CuteafdDeviceBuffer as Buffer};
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_loader_ling33::families::ling33::{cache::{KdaState, StateLayout, PAGE_ROWS}, Ling33Config};
use std::{cell::{Cell, RefCell}, collections::BTreeSet, ops::Range, rc::Rc};

const NO_SNAPSHOTS: &str = "Ling-3.3-flash keeps no prefix snapshots yet (#1399)";

/// The cache's knobs as this family runs them: left alone they mean no cache, and a number of entries asks for one
/// that is not there.
pub fn resolve(args: &PrefixArgs) -> Result<PrefixArgs> {
    ensure!(matches!(args.prefix_cache_entries, 0 | AUTO_ENTRIES),
        "--prefix-cache-entries {}: {NO_SNAPSHOTS}; leave it out or set it to 0", args.prefix_cache_entries);
    Ok(PrefixArgs { prefix_cache_entries: 0, ..args.clone() })
}

/// One GPU's part of every unit and of every mark, and the states of the sequences that a mark is a copy of.
struct Card<'a> {
    /// Records and index keys of this GPU's MLA layers.
    cache: Cache<'a>,
    /// The planner's: where a mark lies in the arena, and its parts in the mark.
    layout: StateLayout,
    /// Recurrent states, convolution tails and open blocks of all slots.
    live: [Rc<Allocation<'a>>; 3],
    /// `ling33.r{gpu}.marks`, if the plan has marks.
    arena: Option<Rc<Allocation<'a>>>,
    /// The engine's, which the copies are ordered against.
    stream: Rc<Stream<'a>>,
}

impl Card<'_> {
    /// Every part of mark `mark` with its place in slot `slot`, in the order of the mark.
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

    /// What unit `unit` holds of its first `rows` rows, in every MLA layer of this GPU: their records, and the keys and
    /// the scales of their complete blocks. An open block is in the mark. Pieces that touch are one.
    fn unit(&self, unit: u32, rows: usize) -> Result<Vec<Buffer>> {
        let layout = &self.cache.layout;
        let unit = unit as usize;
        ensure!(unit < layout.history_pages / UNIT_PAGES && rows <= UNIT_ROWS, "Ling-3.3 has no unit {unit} of {rows} rows on GPU {}", layout.gpu);
        let (record, blocks) = (layout.page_bytes / PAGE_ROWS, pools::blocks(rows));
        let mut pieces: Vec<Buffer> = Vec::new();
        for bank in 0..layout.banks {
            let page = layout.index_bank(bank).start + unit * layout.index_page_bytes;
            for piece in [view(self.cache.records(), layout.bank(bank).start + unit * UNIT_PAGES * layout.page_bytes, rows * record)?,
                view(self.cache.keys(), page, blocks * INDEX_KEY_BYTES)?,
                view(self.cache.keys(), page + INDEX_PAGE_BLOCKS * INDEX_KEY_BYTES, blocks * INDEX_SCALE_BYTES)?] {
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
            // A page of records one behind the other, and the index page of the programs.
            ensure!(layout.bms_open_mark_bytes()? == 0 && !cache.layout.kv_cache.is_bms() && cache.layout.index_page_bytes == INDEX_PAGE_BYTES,
                "Ling-3.3's prefix cache copies no BMS pages yet, and index pages of {INDEX_PAGE_BYTES} bytes");
            let arena = match layout.marks_bytes()? {
                0 => None,
                bytes => Some(Rc::new(Allocation::new(gpu.stream.device, bytes, Tag::prefix("ling33/marks"))?)),
            };
            Ok(Card { cache, layout, live: gpu.states.saved(), arena, stream: gpu.stream.clone() })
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

    /// The arenas of the marks under the plan's names. The units are the engine's.
    pub fn owners(&self) -> Vec<Owner> {
        self.cards.iter().filter_map(|card| Some(Owner::device(format!("ling33.r{}.marks", card.layout.gpu), card.arena.as_ref()?.raw_buffer()))).collect()
    }

    /// Slot `slot`'s states, convolution tails and open blocks go into `mark`, behind the steps already queued.
    pub fn capture(&self, mark: MarkSlot, slot: usize) -> Result<()> { self.copy(mark, slot, true) }

    /// `mark` replaces all that slot `slot` has of an earlier sequence, before the next step reads it.
    pub fn restore(&self, mark: MarkSlot, slot: usize) -> Result<()> { self.copy(mark, slot, false) }

    fn copy(&self, mark: MarkSlot, slot: usize, capture: bool) -> Result<()> {
        let mut copies = Vec::new();
        for (gpu, card) in self.cards.iter().enumerate() {
            copies.extend(card.parts(mark.0 as usize, slot)?.into_iter().map(|(saved, live)| if capture { (gpu, saved, live) } else { (gpu, live, saved) }));
        }
        // SAFETY: views of allocations that `cards` holds until `copies` has ended; a mark and a slot never overlap.
        unsafe { self.copies.copy_d2d(&copies) }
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
}

/// What a snapshot's bytes are. Another engine reads them back only with the same records, the same precision of the
/// recurrent states and the same share of every GPU.
fn identity(cfg: &Ling33Config, states: &StateLayout) -> PrefixIdentity {
    let schema = match states.kda.state { KdaState::F32 => "ling33_csa_kda_f32_v1", KdaState::Bf16 => "ling33_csa_kda_bf16_v1" };
    let split = match states.gpus { 1 => KvSplit::Whole, ranks => KvSplit::Layers { ranks } };
    PrefixIdentity::new(schema, KvRecords::Mla { layout: states.kv_cache, latent: cfg.kv_lora_rank, rope: cfg.qk_rope_dim }).with_split(split)
}

impl<'a> Kept<'a> {
    /// Over the units of `engine`, with the marks that `sizes` has from the plan. `table` is the one the steps upload.
    pub fn new(engine: &Engine<'a>, table: Rc<RefCell<IndexTable>>, sizes: &Sizes) -> Result<Self> {
        let cards = Cards::new(engine, sizes.marks)?;
        let layout = FamilyLayout { page_rows: UNIT_ROWS, pages: engine.layout.units(), page_bytes: cards.unit_bytes()?, mark_bytes: cards.mark_bytes()?,
            draft_bytes: 0, draft_page_bytes: 0, rule: ReuseRule::EXACT, mark_store: MarkStore::Arena, page_owners: PageOwners::Uniform,
            open_page: OpenPageRows::NoBmsPages };
        Ok(Self { cards, layout, identity: identity(&engine.cfg, &engine.lead().states.layout), table, state_rows: engine.state_rows(),
            context: sizes.context, host_bytes: sizes.host_bytes })
    }

    /// The shared cache over these units and marks, with the copies in main memory that the plan admitted. `args` have
    /// their number of entries resolved, as the plan had. The cache has to go before this does.
    pub fn cache(&self, args: &PrefixArgs) -> Result<PrefixCache<HostCopyEngine<'a>, ()>> {
        check_partial(args)?;
        let entries = args.prefix_cache_entries;
        ensure!(entries != AUTO_ENTRIES, "Ling-3.3's prefix cache needs the number of entries that its plan was made for");
        ensure!(entries == 0 || self.cards.marks() > 0, "--prefix-cache-entries {entries}: Ling-3.3's plan has no prefix marks on the cards");
        ensure!(self.host_bytes == 0 || args.host_cache_bytes.enabled(),
            "--host-cache-bytes {}, and Ling-3.3's plan has {} bytes of main memory for snapshots", args.host_cache_bytes, self.host_bytes);
        let host = match (entries, self.host_bytes) {
            (0, _) | (_, 0) => None,
            (_, bytes) => {
                let library = self.cards.cards[0].stream.device.library;
                Some((args.host_config_for(self.layout, self.context, bytes)?, HostCopyEngine::registered_owned(library, self.cards.allocations())?))
            }
        };
        let config = PrefixConfig { entries, mark_slots: self.cards.marks(), keep_logits: true, min_tokens: args.prefix_cache_min_tokens };
        Ok(PrefixCache::new(self.layout, config, host)?)
    }

    /// The arenas of the marks under the plan's names.
    pub fn owners(&self) -> Vec<Owner> { self.cards.owners() }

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
    fn record_format(&self) -> PrefixIdentity { self.identity }
    /// Units of the same tokens may differ with the calls that computed them, until a card shows otherwise (#1399).
    fn host_pages_by_tokens(&self) -> bool { false }
    /// The states exist where a call has ended, and nowhere behind it.
    fn capture_reach(&self) -> usize { 0 }
    fn pages<'p>(&self, placement: &'p Placement) -> &'p [u32] { &placement.pages }
    fn placement_slot(&self, placement: &Placement) -> Option<usize> { Some(placement.slot) }
    fn commit_point(&self, placement: &Placement) -> usize { placement.len }

    fn extend_pages(&self, placement: &mut Placement, pages: &[u32]) -> Result<(), BoxError> {
        // Nothing has written the new units, so no queued work looks their index pages up in another place.
        self.table.borrow_mut().bind(placement.pages.len(), pages)?;
        placement.pages.extend_from_slice(pages);
        Ok(())
    }

    /// The first step of a sequence zeroes the slot's states, so a new placement needs nothing but its length.
    fn bind(&self, placement: &mut Placement) -> Result<(), BoxError> {
        self.check(placement, 0)?;
        placement.len = 0;
        Ok(())
    }

    fn discard(&self, placement: &mut Placement) -> Result<(), BoxError> {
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
        Ok(self.cards.capture(mark, placement.slot)?)
    }

    fn restore(&self, mark: Option<MarkSlot>, placement: &mut Placement, len: usize) -> Result<(), BoxError> {
        self.check(placement, len)?;
        match mark {
            Some(mark) if len > 0 => {
                self.cards.restore(mark, placement.slot)?;
                self.state_rows[placement.slot].set(len);
            }
            None if len == 0 => {}
            _ => return Err(format!("a Ling-3.3 request goes on at {len} only from a snapshot's mark").into()),
        }
        placement.len = len;
        Ok(())
    }

    fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> { Ok(self.cards.copy_unit(copy)?) }
    fn drain(&self) -> Result<(), BoxError> { Ok(self.cards.drain()?) }
    fn page_segments(&self, page: u32) -> Vec<DeviceRange> { self.cards.unit_segments(page).unwrap_or_default() }
    fn mark_segments(&self, mark: MarkSlot) -> Vec<DeviceRange> { self.cards.mark_segments(mark).unwrap_or_default() }
}

/// A deployment with snapshots: as many marks on the cards as its plan has.
pub struct Keep;

impl<'a> Snapshots<'a> for Keep {
    type Family = Kept<'a>;

    fn open(&self, engine: &Engine<'a>, table: Rc<RefCell<IndexTable>>, sizes: &Sizes, args: &PrefixArgs, _: usize)
        -> Result<(Kept<'a>, PrefixCache<HostCopyEngine<'a>, ()>, Vec<Owner>)> {
        let family = Kept::new(engine, table, sizes)?;
        let (cache, owners) = (family.cache(args)?, family.owners());
        Ok((family, cache, owners))
    }
}

/// The units of the requests, and nothing of any earlier one.
pub struct Recomputed {
    layout: FamilyLayout,
    table: Rc<RefCell<IndexTable>>,
}

impl Recomputed {
    /// `units` units, each of `unit_bytes` over all MLA layers of all GPUs. `table` is the one the steps upload.
    pub fn new(units: usize, unit_bytes: usize, table: Rc<RefCell<IndexTable>>) -> Self {
        Self { layout: FamilyLayout { page_rows: UNIT_ROWS, pages: units, page_bytes: unit_bytes, mark_bytes: 0, draft_bytes: 0, draft_page_bytes: 0,
            rule: ReuseRule::EXACT, mark_store: MarkStore::Arena, page_owners: PageOwners::Uniform, open_page: OpenPageRows::NoBmsPages }, table }
    }

    /// A cache that hands out pages and keeps none.
    pub fn cache<'a>(&self, args: &PrefixArgs) -> Result<PrefixCache<HostCopyEngine<'a>, ()>> {
        let args = resolve(args)?;
        let config = PrefixConfig { entries: args.prefix_cache_entries, mark_slots: 0, keep_logits: false, min_tokens: args.prefix_cache_min_tokens };
        Ok(PrefixCache::new(self.layout, config, None)?)
    }
}

impl PrefixFamily for Recomputed {
    type Placement = Placement;

    fn layout(&self) -> FamilyLayout { self.layout }
    fn pages<'p>(&self, placement: &'p Placement) -> &'p [u32] { &placement.pages }

    fn extend_pages(&self, placement: &mut Placement, pages: &[u32]) -> Result<(), BoxError> {
        // Nothing has written the new units, so no queued work looks their index pages up in another place.
        self.table.borrow_mut().bind(placement.pages.len(), pages)?;
        placement.pages.extend_from_slice(pages);
        Ok(())
    }

    fn commit_point(&self, placement: &Placement) -> usize { placement.len }
    fn capture(&self, _: MarkSlot, _: &Placement, _: usize) -> Result<(), BoxError> { Err(NO_SNAPSHOTS.into()) }

    fn restore(&self, mark: Option<MarkSlot>, placement: &mut Placement, len: usize) -> Result<(), BoxError> {
        if mark.is_some() || len > 0 { return Err(NO_SNAPSHOTS.into()); }
        placement.len = 0;
        Ok(())
    }

    fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> { Err(NO_SNAPSHOTS.into()) }
    /// Nothing is copied, and the steps of a GPU are ordered on its one stream.
    fn drain(&self) -> Result<(), BoxError> { Ok(()) }
    fn page_segments(&self, _: u32) -> Vec<DeviceRange> { Vec::new() }
    fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> { Vec::new() }
}

/// A deployment without snapshots.
pub struct Recompute;

impl<'a> Snapshots<'a> for Recompute {
    type Family = Recomputed;

    fn open(&self, engine: &Engine<'a>, table: Rc<RefCell<IndexTable>>, sizes: &Sizes, args: &PrefixArgs, _: usize)
        -> Result<(Recomputed, PrefixCache<HostCopyEngine<'a>, ()>, Vec<Owner>)> {
        // The plan would charge them, and the check at Ready would miss them.
        ensure!(sizes.marks == 0, "{NO_SNAPSHOTS}, and its plan has {} on the cards", sizes.marks);
        let unit = |gpu: &super::engine::Gpu<'_>| UNIT_PAGES * gpu.cache.layout.page_stride() + gpu.cache.layout.index_page_stride();
        let family = Recomputed::new(engine.layout.units(), engine.gpus.iter().map(unit).sum(), table);
        let cache = family.cache(args)?;
        Ok((family, cache, Vec::new()))
    }
}

#[cfg(test)]
#[path = "prefix_tests.rs"]
pub(super) mod tests;
