//! Exact Ergo full-page and SWA-window ownership on the shared prefix cache.
//! Each rank owns only its admitted KV heads. The common loader's layout is
//! the sole authority for byte counts, record format and positional copies.
use crate::shared::{
    memory::{
        Tag,
        device::{Allocation, Device},
    },
    prefix::{self, HostCopyEngine, PrefixArgs, Reader, Toggle},
    qwen::scheduler,
};
use anyhow::{Context, Result, ensure};
use cuteafd_engine::prefix::{
    BoxError, FamilyLayout, MarkSlot, MarkStore, PrefixCache, PrefixConfig, PrefixFamily,
    ReuseRule, TailCopy,
};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, NativeLibrary};
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_loader::families::ergo::{
    ErgoAttention, ErgoConfig,
    cache::{ErgoCacheLayout, ErgoStateLayout, PAGE_ROWS, StateAt},
};
use std::rc::Rc;

#[derive(Debug, Clone, Default)]
pub(crate) struct Placement {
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
        .checked_mul(PAGE_ROWS as usize)
        .and_then(|v| v.checked_mul(layout.record_bytes as usize))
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

/// Exactly the two admitted device backings. `layer()` returns the same record
/// plane to attention and prefix restoration; there is no independent cache.
pub(crate) struct RankCache<'a> {
    pub device: Device<'a>,
    pub pool: Rc<Allocation<'a>>,
    pub rings: Rc<Allocation<'a>>,
    layout: ErgoCacheLayout,
    layers: Vec<LayerExtent>,
    sequences: usize,
    pages: usize,
}
impl<'a> RankCache<'a> {
    pub(crate) fn allocate(
        device: Device<'a>,
        cfg: &ErgoConfig,
        layout: &ErgoCacheLayout,
        sequences: usize,
        pages: usize,
    ) -> Result<Self> {
        let (layers, full, ring) = extents(cfg, layout, sequences, pages)?;
        let pool = Rc::new(Allocation::new(device, full, Tag::kv("ergo/kv-records"))?);
        let rings = Rc::new(Allocation::new(device, ring, Tag::kv("ergo/kv-rings"))?);
        Ok(Self {
            device,
            pool,
            rings,
            layout: layout.clone(),
            layers,
            sequences,
            pages,
        })
    }
    pub(crate) fn layout_ring_rows(&self) -> usize { self.layout.ring.rows as usize }
    pub(crate) fn layer(&self, index: usize) -> Result<Buffer> {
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

/// All rank owners/streams stay live for the scheduler; PrefixCopies orders
/// every copy against every registered reader. Host snapshots retain owners.
pub(crate) struct ErgoPrefix<'r, 'a> {
    ranks: &'r [RankCache<'a>],
    state: ErgoStateLayout,
    marks: Vec<Rc<Allocation<'a>>>,
    mark_slots: usize,
    mark_bytes: usize,
    page_bytes: usize,
    identity: cuteafd_core::PrefixIdentity,
    copies: prefix::PrefixCopies<'a>,
}
impl<'r, 'a> ErgoPrefix<'r, 'a> {
    pub(crate) fn new(
        cfg: &ErgoConfig,
        ranks: &'r [RankCache<'a>],
        readers: Vec<Vec<Reader>>,
        mark_slots: usize,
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
            identity: first.layout.prefix_identity(cfg),
            copies,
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
        // SAFETY: the views are checked against retained rank owners and the
        // copy engine fences every reader stream before and after the copies.
        unsafe { self.copies.copy_d2d(&copy) }
    }
    fn snapshot_owners(&self) -> Vec<Rc<Allocation<'a>>> {
        self.ranks
            .iter()
            .map(|r| r.pool.clone())
            .chain(self.marks.iter().cloned())
            .collect()
    }
    pub(crate) fn create_cache(
        cfg: &ErgoConfig,
        ranks: &'r [RankCache<'a>],
        readers: Vec<Vec<Reader>>,
        args: &PrefixArgs,
        lanes: usize,
        context: usize,
        admitted_host_bytes: u64,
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
        let slots = args.mark_rule(lanes).slots(total_mark);
        let family = Self::new(cfg, ranks, readers, slots)?;
        let layout = family.layout();
        let mut admitted = args.clone();
        admitted.host_cache_bytes = prefix::HostBudget::Bytes(admitted_host_bytes);
        let host = admitted
            .resolve_host_config(layout, context, lanes)?
            .map(|config| {
                HostCopyEngine::registered_owned(r.device.library, family.snapshot_owners())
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
    fn record_format(&self) -> cuteafd_core::PrefixIdentity {
        self.identity
    }
    fn layout(&self) -> FamilyLayout {
        FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
            page_rows: PAGE_ROWS as usize,
            pages: self.ranks[0].pages,
            page_bytes: self.page_bytes * self.ranks.len(),
            mark_bytes: self.mark_bytes * self.ranks.len(),
            draft_bytes: 0,
            draft_page_bytes: 0,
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
        let mut copy = Vec::new();
        for (rank, r) in self.ranks.iter().enumerate() {
            let record = r.layout.record_bytes as usize;
            let page = record * PAGE_ROWS as usize;
            for (layer, e) in r.layers.iter().enumerate().filter(|(_, e)| !e.sliding) {
                let b = r.layer(layer)?;
                debug_assert_eq!(b.bytes, e.bytes);
                copy.push((
                    rank,
                    prefix::view(b, tail.to as usize * page, tail.rows * record)?,
                    prefix::view(b, tail.from as usize * page, tail.rows * record)?,
                ));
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
            let bytes = PAGE_ROWS as usize * r.layout.record_bytes as usize;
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
    fn rank_extents_match_planner_for_mixed_records() -> Result<()> {
        use cuteafd_core::GqaRowServingLayout::*;
        let cfg = ErgoConfig::from_hf(&cuteafd_loader::plan::testing::ergo_config())?;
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
}
