//! Ling-3.2-flash per-rank state and page owners, named and sized exactly as the
//! placement charges them (`loader/placement/families/ling3.rs`):
//!
//! | Owner | Extent | Native view |
//! |---|---|---|
//! | `ling3.r{g}.kda.state` | `CONCURRENCY` slots | `[kda_layers, slots, heads, 128, 128]` FP32 or BF16 |
//! | `ling3.r{g}.kda.conv` | `CONCURRENCY` slots | `[kda_layers, slots, 3 taps, 3 x channels]` BF16 |
//! | `ling3.r{g}.kda.marks` | retained prefix marks | per mark, per KDA layer: recurrent, then conv |
//! | `ling3.r{g}.kda.replay` | `DECODE_ROWS` | `[kda_layers, replay(DECODE_ROWS) / 4]` F32 |
//! | `ling3.r{g}.mla.pages` | pool pages | one backing per owned MLA layer, `[pages, page bytes]` |
//!
//! The state and conv pools are layer-major so one KDA core launch reads its
//! layer's `[slots, ...]` view and the verify-by-replay commit
//! (`ling3*_kda_commit_m*`) strides the whole pools. Replay exists only with a
//! drafter (the placement charges it with native MTP on).
use crate::shared::{memory::{device::{Allocation, Device, Stream}, Tag}, prefix::view};
use anyhow::{ensure, Context, Result};
use cuteafd_core::MlaKvLayout;
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_loader_ling3::{families::ling3::cache, families::ling3::cache::KdaLayout, families::ling3::cache::KdaState, families::ling3::cache::MlaPages, families::ling3::Ling3Attention, families::ling3::Ling3Config};
use std::rc::Rc;

/// The placement's owner id of `name` on coordinator rank `rank`.
pub fn owner(rank: usize, name: &str) -> &'static str {
    cuteafd_ffi::memory_ledger::intern(&format!("ling3.r{rank}.{name}"))
}

/// Ordinal of each decoder layer among the layers of `kind`.
fn ordinals(cfg: &Ling3Config, kind: Ling3Attention) -> Vec<Option<usize>> {
    let mut next = 0;
    cfg.attention.iter().map(|&attention| (attention == kind).then(|| { next += 1; next - 1 })).collect()
}

/// Byte extents of one rank's KDA owners.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KdaExtents {
    pub state: usize,
    pub conv: usize,
    pub marks: usize,
    pub replay: usize,
}

/// One coordinator rank's KDA state geometry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateLayout {
    kda: KdaLayout,
    ordinals: Vec<Option<usize>>,
    slots: usize,
    marks: usize,
    decode_rows: usize,
    replay: bool,
    /// Per KDA layer and slot.
    recurrent: usize,
    conv: usize,
}

impl StateLayout {
    pub fn new(cfg: &Ling3Config, ranks: usize, state: KdaState, slots: usize, marks: usize,
        decode_rows: usize, replay: bool) -> Result<Self> {
        let kda = KdaLayout::new(cfg, ranks, state)?;
        let max_slots = cuteafd_core::concurrency::state_slots(cuteafd_core::concurrency::MAX_CONCURRENCY) as usize;
        ensure!((1..=max_slots).contains(&slots), "Ling KDA state slots {slots} outside 1..={max_slots}");
        ensure!(matches!(decode_rows as u64, cache::DECODE_ROWS | cache::WIDE_DECODE_ROWS),
            "Ling KDA replay rows {decode_rows} have no m64 / m128 commit program");
        let per_layer = |bytes: u64| -> Result<usize> {
            usize::try_from(bytes / kda.layers).context("Ling KDA extent exceeds the address space")
        };
        let recurrent = per_layer(kda.recurrent_slot_bytes()?)?;
        let conv = per_layer(kda.conv_slot_bytes()?)?;
        let layout = Self { kda, ordinals: ordinals(cfg, Ling3Attention::Kda), slots, marks, decode_rows, replay,
            recurrent, conv };
        layout.extents()?;
        Ok(layout)
    }

    pub fn kda(&self) -> &KdaLayout { &self.kda }
    pub fn slots(&self) -> usize { self.slots }
    pub fn marks(&self) -> usize { self.marks }
    pub fn decode_rows(&self) -> usize { self.decode_rows }

    /// One mark: every KDA layer's recurrent state and conv tails of one slot.
    pub fn mark_bytes(&self) -> Result<usize> {
        usize::try_from(self.kda.slot_bytes()?).context("Ling KDA mark exceeds the address space")
    }

    pub fn extents(&self) -> Result<KdaExtents> {
        let total = |bytes: u64, count: usize| -> Result<usize> {
            usize::try_from(bytes).ok().and_then(|bytes| bytes.checked_mul(count))
                .context("Ling KDA owner exceeds the address space")
        };
        Ok(KdaExtents {
            state: total(self.kda.recurrent_slot_bytes()?, self.slots)?,
            conv: total(self.kda.conv_slot_bytes()?, self.slots)?,
            marks: total(self.kda.slot_bytes()?, self.marks)?,
            replay: if self.replay { total(self.kda.replay_bytes(self.decode_rows as u64)?, 1)? } else { 0 },
        })
    }

    fn ordinal(&self, layer: usize) -> Result<usize> {
        self.ordinals.get(layer).copied().flatten().with_context(|| format!("Ling layer {layer} has no KDA state"))
    }

    /// A layer's `[slots, ...]` recurrent and conv views and its replay view, as offsets.
    pub fn layer_ranges(&self, layer: usize) -> Result<[(usize, usize); 3]> {
        let ordinal = self.ordinal(layer)?;
        let replay = self.extents()?.replay / self.kda.layers as usize;
        let (state, conv) = (self.recurrent * self.slots, self.conv * self.slots);
        Ok([(ordinal * state, state), (ordinal * conv, conv), (ordinal * replay, replay)])
    }

    /// One slot of one layer: recurrent state and conv tails.
    pub fn slot_ranges(&self, layer: usize, slot: usize) -> Result<[(usize, usize); 2]> {
        ensure!(slot < self.slots, "Ling KDA slot {slot} outside {} admitted slots", self.slots);
        let record = self.ordinal(layer)? * self.slots + slot;
        Ok([(record * self.recurrent, self.recurrent), (record * self.conv, self.conv)])
    }

    /// One mark of one layer, in the marks arena: recurrent state, then conv tails.
    pub fn mark_ranges(&self, layer: usize, mark: usize) -> Result<[(usize, usize); 2]> {
        ensure!(mark < self.marks, "Ling KDA mark {mark} outside {} admitted marks", self.marks);
        let offset = mark * self.mark_bytes()? + self.ordinal(layer)? * (self.recurrent + self.conv);
        Ok([(offset, self.recurrent), (offset + self.recurrent, self.conv)])
    }

    /// Allocate this rank's owners on `device`, zeroed: a fresh slot's recurrent state is zero.
    pub fn allocate<'a>(&self, rank: usize, device: Device<'a>, readers: Vec<Rc<Stream<'a>>>)
        -> Result<KdaBank<'a>> {
        ensure!(!readers.is_empty() && readers.iter().all(|stream| stream.device.id == device.id
            && std::ptr::eq(stream.device.library, device.library)), "Ling KDA readers differ from the device");
        let extents = self.extents()?;
        let allocate = |bytes: usize, tag: Tag| -> Result<Option<Rc<Allocation<'a>>>> {
            if bytes == 0 { return Ok(None); }
            let allocation = Allocation::new(device, bytes, tag)?;
            ensure!(allocation.buffer.bytes == bytes && allocation.buffer.device_id == device.id,
                "Ling {} allocation differs from its admitted extent", tag.owner);
            Ok(Some(Rc::new(allocation)))
        };
        let required = |allocation: Option<_>, what| allocation.with_context(|| format!("Ling {what} is empty"));
        let state = required(allocate(extents.state, Tag::kv(owner(rank, "kda.state")))?, "KDA state")?;
        let conv = required(allocate(extents.conv, Tag::kv(owner(rank, "kda.conv")))?, "KDA conv")?;
        let marks = allocate(extents.marks, Tag::prefix(owner(rank, "kda.marks")))?;
        let replay = allocate(extents.replay, Tag::kv(owner(rank, "kda.replay")))?;
        let bank = KdaBank { stream: Stream::new(device)?, readers, state, conv, marks, replay, layout: self.clone() };
        bank.zero_live_state()?;
        Ok(bank)
    }
}

/// One KDA layer's native operands.
#[derive(Debug, Clone, Copy)]
pub struct LayerState {
    /// `[slots, heads, 128, 128]`.
    pub state: CuteafdDeviceBuffer,
    /// `[slots, 3, 3 x channels]` BF16.
    pub conv: CuteafdDeviceBuffer,
    /// The layer's replay rows at `DECODE_ROWS`, with a drafter.
    pub replay: Option<CuteafdDeviceBuffer>,
}

/// One rank's KDA owners. Every reader drains before any storage is released.
pub struct KdaBank<'a> {
    pub stream: Stream<'a>,
    readers: Vec<Rc<Stream<'a>>>,
    state: Rc<Allocation<'a>>,
    conv: Rc<Allocation<'a>>,
    marks: Option<Rc<Allocation<'a>>>,
    replay: Option<Rc<Allocation<'a>>>,
    layout: StateLayout,
}

impl Drop for KdaBank<'_> {
    fn drop(&mut self) {
        for stream in &self.readers { stream.drain_or_abort("Ling KDA reader"); }
        self.stream.drain_or_abort("Ling KDA startup zeroing");
    }
}

impl<'a> KdaBank<'a> {
    pub fn layout(&self) -> &StateLayout { &self.layout }
    pub fn readers(&self) -> &[Rc<Stream<'a>>] { &self.readers }

    /// Startup only: every reader drains, then all slots return to zero.
    fn zero_live_state(&self) -> Result<()> {
        for reader in &self.readers { reader.drain()?; }
        self.stream.device.run(|| {
            for allocation in [&self.state, &self.conv] {
                // SAFETY: every reader drained; the bank retains both destinations
                // until the zeroing stream drains below.
                unsafe { self.stream.device.library.cuda_zero_bytes_async(allocation.buffer,
                    allocation.buffer.bytes, self.stream.raw)?; }
            }
            Ok(())
        })?;
        self.stream.drain()
    }

    /// The KDA core's operands of `layer`.
    pub fn layer(&self, layer: usize) -> Result<LayerState> {
        let [(state, state_bytes), (conv, conv_bytes), (replay, replay_bytes)] = self.layout.layer_ranges(layer)?;
        Ok(LayerState { state: view(self.state.buffer, state, state_bytes)?,
            conv: view(self.conv.buffer, conv, conv_bytes)?,
            replay: self.replay.as_ref().map(|owner| view(owner.buffer, replay, replay_bytes)).transpose()? })
    }

    pub fn slot(&self, layer: usize, slot: usize) -> Result<[CuteafdDeviceBuffer; 2]> {
        let [(state, state_bytes), (conv, conv_bytes)] = self.layout.slot_ranges(layer, slot)?;
        Ok([view(self.state.buffer, state, state_bytes)?, view(self.conv.buffer, conv, conv_bytes)?])
    }

    pub fn mark(&self, layer: usize, mark: usize) -> Result<[CuteafdDeviceBuffer; 2]> {
        let [(state, state_bytes), (conv, conv_bytes)] = self.layout.mark_ranges(layer, mark)?;
        let marks = self.marks.as_ref().context("Ling prefix marks are disabled")?;
        Ok([view(marks.buffer, state, state_bytes)?, view(marks.buffer, conv, conv_bytes)?])
    }

    /// The verify-by-replay commit's pools: state, conv and replay (tables come with the step).
    pub fn commit_operands(&self) -> Result<[CuteafdDeviceBuffer; 3]> {
        let replay = self.replay.as_ref().context("Ling KDA replay needs a drafter")?;
        Ok([self.state.buffer, self.conv.buffer, replay.buffer])
    }

    pub fn mark_owner(&self) -> Option<Rc<Allocation<'a>>> { self.marks.clone() }
}

/// One rank's MLA page geometry: whole layers by `cache::mla_owner`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageLayout {
    /// Per decoder layer: this rank's backing index when it owns the layer.
    owned: Vec<Option<usize>>,
    pages: usize,
    record: MlaKvLayout,
    page_bytes: usize,
}

impl PageLayout {
    pub fn new(cfg: &Ling3Config, rank: usize, ranks: usize, record: MlaKvLayout, pages: usize) -> Result<Self> {
        ensure!(matches!(ranks, 1 | 2) && rank < ranks && pages > 0, "Ling MLA pages: rank {rank} of {ranks}, {pages} pages");
        let mut next = 0;
        let owned = (0..cfg.layers).map(|layer| (cache::mla_owner(cfg, layer, ranks) == Some(rank))
            .then(|| { next += 1; next - 1 })).collect();
        let page_bytes = usize::try_from(MlaPages::new(cfg, rank, ranks, record).layer_page_bytes())?;
        let layout = Self { owned, pages, record, page_bytes };
        layout.layer_bytes()?;
        Ok(layout)
    }

    pub fn record(&self) -> MlaKvLayout { self.record }
    pub fn pages(&self) -> usize { self.pages }
    pub fn owns(&self, layer: usize) -> bool { self.owned.get(layer).is_some_and(Option::is_some) }
    pub fn owned_layers(&self) -> impl Iterator<Item = usize> + '_ {
        self.owned.iter().enumerate().filter_map(|(layer, owned)| owned.map(|_| layer))
    }
    /// This rank's bytes per pool page, over every owned layer.
    pub fn page_bytes(&self) -> usize { self.owned_layers().count() * self.page_bytes }

    pub(super) fn open_mark_bytes(&self) -> Result<usize> {
        let pages = MlaPages { layers: self.owned_layers().count() as u64, record: self.record };
        Ok(usize::try_from(pages.mark_bytes())?)
    }

    fn layer_bytes(&self) -> Result<usize> {
        self.pages.checked_mul(self.page_bytes).context("Ling MLA page backing exceeds the address space")
    }

    /// `rows` leading records of `page` in `layer`'s backing. A partial BMS page
    /// carries block headers and staged rows; only whole BMS pages copy.
    pub fn page_range(&self, layer: usize, page: usize, rows: usize) -> Result<(usize, usize)> {
        ensure!(self.owns(layer), "Ling MLA layer {layer} is not owned here");
        ensure!(page < self.pages && (1..=cache::PAGE_ROWS as usize).contains(&rows),
            "Ling MLA page {page} rows {rows} outside the admitted pool");
        let whole = rows == cache::PAGE_ROWS as usize;
        ensure!(whole || !self.record.is_bms(), "Ling BMS pages copy whole");
        Ok((page * self.page_bytes, if whole { self.page_bytes } else { rows * self.record.record_bytes() }))
    }

    pub fn allocate<'a>(&self, rank: usize, device: Device<'a>, shape: super::scheduler::Shape,
        marks: usize) -> Result<MlaBank<'a>> {
        ensure!(shape.record == self.record, "Ling MLA rank format differs from launch");
        let bms = super::bms::Bank::target(device, rank, self.owned_layers().count(), shape)?;
        let bytes = self.layer_bytes()?;
        let backings = self.owned_layers().map(|_| -> Result<_> {
            let allocation = Allocation::new(device, bytes, Tag::kv(owner(rank, "mla.pages")))?;
            ensure!(allocation.buffer.bytes == bytes && allocation.buffer.device_id == device.id,
                "Ling MLA page backing differs from its admitted extent");
            Ok(Rc::new(allocation))
        }).collect::<Result<Vec<_>>>()?;
        let mark_bytes = self.open_mark_bytes()?.checked_mul(marks).context("Ling MLA marks overflow")?;
        let open_marks = if mark_bytes == 0 { None } else {
            let storage = Allocation::new(device, mark_bytes, Tag::prefix(owner(rank, "mla.open_marks")))?;
            ensure!(storage.buffer.bytes == mark_bytes && storage.buffer.device_id == device.id,
                "Ling MLA open marks differ from admission");
            Some(Rc::new(storage))
        };
        Ok(MlaBank { backings, bms, open_marks, layout: self.clone() })
    }
}

/// One rank's MLA page backings, one per owned layer.
pub struct MlaBank<'a> {
    backings: Vec<Rc<Allocation<'a>>>,
    pub(super) bms: Option<super::bms::Bank<'a>>,
    open_marks: Option<Rc<Allocation<'a>>>,
    layout: PageLayout,
}

impl<'a> MlaBank<'a> {
    pub fn layout(&self) -> &PageLayout { &self.layout }

    pub fn bms_binding(&self, layer: usize, wave: Option<usize>) -> Result<super::bms::Binding> {
        let ordinal = self.layout.owned.get(layer).copied().flatten().context("Ling BMS layer not owned")?;
        self.bms.as_ref().context("Ling target has no BMS staging")?.bind(ordinal, wave)
    }

    /// A layer's whole `[pages, page bytes]` backing.
    pub fn layer(&self, layer: usize) -> Result<CuteafdDeviceBuffer> {
        let index = self.layout.owned.get(layer).copied().flatten()
            .with_context(|| format!("Ling MLA layer {layer} is not owned here"))?;
        Ok(self.backings[index].buffer)
    }

    pub fn page(&self, layer: usize, page: usize, rows: usize) -> Result<CuteafdDeviceBuffer> {
        let (offset, bytes) = self.layout.page_range(layer, page, rows)?;
        view(self.layer(layer)?, offset, bytes)
    }

    pub(super) fn open_mark(&self, mark: usize) -> Result<CuteafdDeviceBuffer> {
        let storage = self.open_marks.as_ref().context("Ling MLA retained marks absent")?;
        let bytes = self.layout.open_mark_bytes()?;
        ensure!(bytes > 0 && mark < storage.buffer.bytes / bytes, "Ling MLA mark outside arena");
        view(storage.buffer, mark * bytes, bytes)
    }

    pub fn owners(&self) -> Vec<Rc<Allocation<'a>>> {
        self.backings.iter().chain(&self.open_marks).cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_ffi::projected_kda::{CommitLayout, StateDtype};

    fn cfg() -> Ling3Config { super::super::options::tests::config() }

    #[test]
    fn owner_names_are_the_placement_owner_ids() {
        assert_eq!(owner(0, "kda.state"), "ling3.r0.kda.state");
        assert_eq!(owner(1, "kda.conv"), "ling3.r1.kda.conv");
        assert_eq!(owner(1, "kda.marks"), "ling3.r1.kda.marks");
        assert_eq!(owner(0, "kda.replay"), "ling3.r0.kda.replay");
        assert_eq!(owner(0, "mla.pages"), "ling3.r0.mla.pages");
    }

    /// Every owner equals the placement's charge (`KdaLayout` times the count) and the
    /// native commit ABI's pool extents.
    #[test]
    fn kda_extents_match_the_placement_and_commit_abi() -> Result<()> {
        let cfg = cfg();
        for ranks in [1, 2] {
            for (state, dtype) in [(KdaState::F32, StateDtype::Float32), (KdaState::Bf16, StateDtype::BFloat16)] {
                for rows in [64, 128] {
                    let kda = KdaLayout::new(&cfg, ranks, state)?;
                    let layout = StateLayout::new(&cfg, ranks, state, 16, 3, rows, true)?;
                    let e = layout.extents()?;
                    assert_eq!(e.state as u64, 16 * kda.recurrent_slot_bytes()?);
                    assert_eq!(e.conv as u64, 16 * kda.conv_slot_bytes()?);
                    assert_eq!(e.marks as u64, 3 * kda.slot_bytes()?);
                    assert_eq!(e.replay as u64, kda.replay_bytes(rows as u64)?);
                    let commit = CommitLayout { heads: 64 / ranks, replay_rows: rows, state_dtype: dtype };
                    assert_eq!(Some(e.state), commit.state_pool_bytes(63, 16));
                    assert_eq!(Some(e.conv), commit.conv_pool_bytes(63, 16));
                    assert_eq!(e.replay, 63 * commit.replay_bytes());
                    assert_eq!(layout.mark_bytes()? as u64, kda.slot_bytes()?);
                    let no_drafter = StateLayout::new(&cfg, ranks, state, 16, 3, rows, false)?;
                    assert_eq!(no_drafter.extents()?.replay, 0);
                }
            }
        }
        // PLAN: 273,530,880 B per FP32 slot on one GPU.
        assert_eq!(StateLayout::new(&cfg, 1, KdaState::F32, 1, 1, 64, false)?.mark_bytes()?, 273_530_880);
        Ok(())
    }

    #[test]
    fn slot_and_mark_ranges_tile_their_owners_without_overlap() -> Result<()> {
        let cfg = cfg();
        let layout = StateLayout::new(&cfg, 2, KdaState::F32, 4, 2, 64, true)?;
        let e = layout.extents()?;
        let (mut state, mut conv) = (0, 0);
        let mut marks = 0;
        for layer in cfg.kda_layers() {
            let [(s, s_bytes), (c, c_bytes), (r, r_bytes)] = layout.layer_ranges(layer)?;
            assert_eq!((s, c), (state, conv));
            assert_eq!(r, layout.ordinal(layer)? * r_bytes);
            for slot in 0..4 {
                let [(so, sb), (co, cb)] = layout.slot_ranges(layer, slot)?;
                assert_eq!((so, co), (state, conv));
                state += sb;
                conv += cb;
            }
            assert_eq!((state - s, conv - c), (s_bytes, c_bytes));
        }
        assert_eq!((state, conv), (e.state, e.conv));
        for mark in 0..2 {
            for layer in cfg.kda_layers() {
                for (offset, bytes) in layout.mark_ranges(layer, mark)? {
                    assert_eq!(offset, marks);
                    marks += bytes;
                }
            }
        }
        assert_eq!(marks, e.marks);
        assert_eq!(cfg.kda_layers().len() * layout.layer_ranges(0)?[2].1, e.replay);
        // Conv tails: 3 taps of the q|k|v channels, BF16, per slot and layer.
        assert_eq!(layout.slot_ranges(0, 0)?[1].1, 3 * 3 * 4096 * 2);
        assert!(layout.slot_ranges(7, 0).is_err(), "layer 7 is MLA");
        assert!(layout.slot_ranges(0, 4).is_err() && layout.mark_ranges(0, 2).is_err());
        for (slots, rows) in [(0, 64), (65, 64), (4, 32), (4, 256)] {
            assert!(StateLayout::new(&cfg, 1, KdaState::F32, slots, 0, rows, true).is_err(), "{slots} {rows}");
        }
        Ok(())
    }

    #[test]
    fn mla_pages_are_whole_owned_and_agree_with_rank_geometry() -> Result<()> {
        let cfg = cfg();
        for record in <MlaKvLayout as cuteafd_core::PhysicalKvLayout>::ALL.iter().copied() {
            for ranks in [1, 2] {
                let mut layers = vec![];
                for rank in 0..ranks {
                    let pages = PageLayout::new(&cfg, rank, ranks, record, 8)?;
                    let geometry = cache::rank_geometry(&cfg, rank, ranks, record, KdaState::F32, 64)?;
                    assert_eq!(pages.page_bytes() as u64, geometry.persistent_unit_bytes, "{record} {rank}/{ranks}");
                    assert_eq!(pages.page_bytes(), pages.owned_layers().count() * kv_page(record));
                    layers.extend(pages.owned_layers());
                    let first = pages.owned_layers().next().context("every rank owns an MLA layer")?;
                    assert_eq!(pages.page_range(first, 3, 64)?, (3 * kv_page(record), kv_page(record)));
                    if record.is_bms() {
                        assert!(pages.page_range(first, 3, 10).is_err());
                    } else {
                        assert_eq!(pages.page_range(first, 3, 10)?.1, 10 * record.record_bytes());
                    }
                    assert!(pages.page_range(first, 8, 64).is_err() && pages.page_range(0, 0, 64).is_err());
                }
                layers.sort_unstable();
                assert_eq!(layers, cfg.mla_layers(), "each MLA layer has exactly one owner");
            }
        }
        // TP2: rank 0 owns MLA ordinals 0, 2, ... (5 layers), rank 1 the other 4.
        let pair = PageLayout::new(&cfg, 1, 2, MlaKvLayout::Fp8, 1)?;
        assert_eq!(pair.owned_layers().collect::<Vec<_>>(), [15, 31, 47, 63]);
        Ok(())
    }

    fn kv_page(record: MlaKvLayout) -> usize { cuteafd_ffi::ling3::kv_page_stride_bytes(record) }
}
