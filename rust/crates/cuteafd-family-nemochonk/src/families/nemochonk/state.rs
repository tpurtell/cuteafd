//! NemoChonk per-rank GDP state and DSA KV + FP8 indexer page owners, named and sized
//! byte-for-byte as the placement charges them (`placement/families/nemochonk.rs`):
//!
//! | Owner | Extent | Native view |
//! |---|---|---|
//! | `nemochonk.r{g}.gdp.state` | `CONCURRENCY` slots | `[gdp_layers, slots, H/rank, 64, 128]` FP32 |
//! | `nemochonk.r{g}.gdp.conv` | `CONCURRENCY` slots | `[gdp_layers, slots, 3, conv_dim/rank]` BF16 |
//! | `nemochonk.r{g}.gdp.marks` | retained prefix marks | per mark, per GDP layer: state `S`, then `conv` |
//! | `nemochonk.r{g}.gdp.replay` | `DECODE_ROWS` | `[gdp_layers, gdp_replay_layout(H/rank, DECODE_ROWS).bytes]` |
//! | `nemochonk.r{g}.dsa.pages` | pool pages | 1 KV backing per owned DSA block + 1 planar FP8 indexer backing per owned indexer block |
//!
//! CRITICAL: FP8 indexer key pages (`8448 B`) are **PLANAR**:
//! `[64 * 128 B E4M3 keys (8192 B) | 64 * 4 B FP32 scales (256 B)]`.
//! Partial-page copies (`rows < 64`) MUST copy BOTH `[0 .. rows * 128]` AND
//! `[8192 .. 8192 + rows * 4]`!
use super::programs::recurrent_geometry;
use crate::shared::{
    memory::{
        device::{Allocation, Device, Stream},
        Tag,
    },
    prefix::view,
    qwen::GdnLayout,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::GqaRowServingLayout;
use cuteafd_ffi::{
    nemochonk::{self, NemoChonkKvFormat, INDEX_HEAD_DIM, INDEX_PAGE_BYTES, PAGE_SIZE},
    CuteafdDeviceBuffer as Buffer,
};
use cuteafd_loader_nemochonk::families::nemochonk::{
    cache::{self, DsaPages, GdpLayout},
    config::NemoChonkConfig,
};
use std::rc::Rc;

/// Placement owner id of `name` on coordinator rank `rank`.
pub fn owner(rank: usize, name: &str) -> &'static str {
    cuteafd_ffi::memory_ledger::intern(&format!("nemochonk.r{rank}.{name}"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdpExtents {
    pub state: usize,
    pub conv: usize,
    pub marks: usize,
    pub replay: usize,
}

/// One coordinator rank's Rank-3 GDP state geometry, cross-validated against
/// `shared::qwen::GdnLayout::for_geometry` and `cuteafd_ffi::nemochonk::gdp_replay_layout`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GdpStateLayout {
    gdp: GdpLayout,
    /// Per logical block index: GDP ordinal `0..gdp_layers` when the block is GDP.
    ordinals: Vec<Option<usize>>,
    slots: usize,
    marks: usize,
    decode_rows: usize,
    replay: bool,
    recurrent: usize,
    conv: usize,
    replay_layer_bytes: usize,
}

impl GdpStateLayout {
    pub fn new(
        cfg: &NemoChonkConfig,
        ranks: usize,
        slots: usize,
        marks: usize,
        decode_rows: usize,
        replay: bool,
    ) -> Result<Self> {
        let gdp = GdpLayout::new(cfg, ranks)?;
        let max_slots =
            cuteafd_core::concurrency::state_slots(cuteafd_core::concurrency::MAX_CONCURRENCY) as usize;
        ensure!(
            (1..=max_slots).contains(&slots),
            "NemoChonk GDP state slots {slots} outside 1..={max_slots}"
        );
        ensure!(
            matches!(decode_rows as u64, cache::DECODE_ROWS | cache::WIDE_DECODE_ROWS),
            "NemoChonk GDP replay rows {decode_rows} have no m64 / m128 commit program"
        );
        let rgeom = recurrent_geometry(cfg, ranks);
        let shared_layout = GdnLayout::for_geometry(rgeom, decode_rows)?;
        let ffi_replay = nemochonk::gdp_replay_layout(gdp.heads as usize, decode_rows)?;
        let per_layer = |bytes: u64| -> Result<usize> {
            usize::try_from(bytes / gdp.layers).context("NemoChonk GDP extent overflow")
        };
        let recurrent = per_layer(gdp.recurrent_slot_bytes()?)?;
        let conv = per_layer(gdp.conv_slot_bytes()?)?;
        let replay_layer_bytes = per_layer(gdp.replay_bytes(decode_rows as u64)?)?;
        ensure!(
            recurrent == shared_layout.state_slot_bytes
                && conv == shared_layout.conv_slot_bytes
                && replay_layer_bytes == shared_layout.replay_layer_bytes
                && replay_layer_bytes == ffi_replay.bytes,
            "NemoChonk GDP layout disagrees with shared::qwen::GdnLayout or FFI gdp_replay_layout"
        );
        let mut next = 0usize;
        let ordinals = cfg
            .blocks
            .iter()
            .map(|b| {
                b.is_gdp().then(|| {
                    let ord = next;
                    next += 1;
                    ord
                })
            })
            .collect();
        let layout = Self {
            gdp,
            ordinals,
            slots,
            marks,
            decode_rows,
            replay,
            recurrent,
            conv,
            replay_layer_bytes,
        };
        layout.extents()?;
        Ok(layout)
    }

    pub fn gdp(&self) -> &GdpLayout {
        &self.gdp
    }
    pub fn layers(&self) -> usize {
        self.gdp.layers as usize
    }
    pub fn slots(&self) -> usize {
        self.slots
    }
    pub fn marks(&self) -> usize {
        self.marks
    }
    pub fn decode_rows(&self) -> usize {
        self.decode_rows
    }
    pub fn replay_layer_bytes(&self) -> usize {
        self.replay_layer_bytes
    }

    pub fn mark_bytes(&self) -> Result<usize> {
        usize::try_from(self.gdp.slot_bytes()?).context("NemoChonk GDP mark overflow")
    }

    pub fn extents(&self) -> Result<GdpExtents> {
        let total = |bytes: u64, count: usize| -> Result<usize> {
            usize::try_from(bytes)
                .ok()
                .and_then(|b| b.checked_mul(count))
                .context("NemoChonk GDP owner overflow")
        };
        Ok(GdpExtents {
            state: total(self.gdp.recurrent_slot_bytes()?, self.slots)?,
            conv: total(self.gdp.conv_slot_bytes()?, self.slots)?,
            marks: total(self.gdp.slot_bytes()?, self.marks)?,
            replay: if self.replay {
                total(self.gdp.replay_bytes(self.decode_rows as u64)?, 1)?
            } else {
                0
            },
        })
    }

    fn ordinal(&self, block: usize) -> Result<usize> {
        self.ordinals
            .get(block)
            .copied()
            .flatten()
            .with_context(|| format!("NemoChonk block {block} has no GDP state"))
    }

    /// One GDP block's `[slots, ...]` state, conv, and replay byte ranges.
    pub fn layer_ranges(&self, block: usize) -> Result<[(usize, usize); 3]> {
        let ord = self.ordinal(block)?;
        let state = self.recurrent * self.slots;
        let conv = self.conv * self.slots;
        let replay = if self.replay { self.replay_layer_bytes } else { 0 };
        Ok([(ord * state, state), (ord * conv, conv), (ord * replay, replay)])
    }

    pub fn slot_ranges(&self, block: usize, slot: usize) -> Result<[(usize, usize); 2]> {
        ensure!(
            slot < self.slots,
            "NemoChonk GDP slot {slot} outside {} admitted slots",
            self.slots
        );
        let record = self.ordinal(block)? * self.slots + slot;
        Ok([(record * self.recurrent, self.recurrent), (record * self.conv, self.conv)])
    }

    pub fn mark_ranges(&self, block: usize, mark: usize) -> Result<[(usize, usize); 2]> {
        ensure!(
            mark < self.marks,
            "NemoChonk GDP mark {mark} outside {} admitted marks",
            self.marks
        );
        let offset = mark * self.mark_bytes()? + self.ordinal(block)? * (self.recurrent + self.conv);
        Ok([(offset, self.recurrent), (offset + self.recurrent, self.conv)])
    }

    pub fn allocate<'a>(
        &self,
        rank: usize,
        device: Device<'a>,
        readers: Vec<Rc<Stream<'a>>>,
    ) -> Result<GdpBank<'a>> {
        ensure!(
            !readers.is_empty()
                && readers.iter().all(|s| {
                    s.device.id == device.id && std::ptr::eq(s.device.library, device.library)
                }),
            "NemoChonk GDP readers differ from device"
        );
        let extents = self.extents()?;
        let alloc = |bytes: usize, tag: Tag| -> Result<Option<Rc<Allocation<'a>>>> {
            if bytes == 0 {
                return Ok(None);
            }
            let a = Allocation::new(device, bytes, tag)?;
            ensure!(
                a.buffer.bytes == bytes && a.buffer.device_id == device.id,
                "NemoChonk {} allocation differs from admitted extent",
                tag.owner
            );
            Ok(Some(Rc::new(a)))
        };
        let req = |a: Option<_>, what| a.with_context(|| format!("NemoChonk {what} is empty"));
        let state = req(alloc(extents.state, Tag::kv(owner(rank, "gdp.state")))?, "GDP state")?;
        let conv = req(alloc(extents.conv, Tag::kv(owner(rank, "gdp.conv")))?, "GDP conv")?;
        let marks = alloc(extents.marks, Tag::prefix(owner(rank, "gdp.marks")))?;
        let replay = alloc(extents.replay, Tag::kv(owner(rank, "gdp.replay")))?;
        let bank = GdpBank {
            stream: Stream::new(device)?,
            readers,
            state,
            conv,
            marks,
            replay,
            layout: self.clone(),
        };
        bank.zero_live_state()?;
        Ok(bank)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GdpLayerState {
    pub state: Buffer,
    pub conv: Buffer,
    pub replay: Option<Buffer>,
}

pub struct GdpBank<'a> {
    pub stream: Stream<'a>,
    readers: Vec<Rc<Stream<'a>>>,
    state: Rc<Allocation<'a>>,
    conv: Rc<Allocation<'a>>,
    marks: Option<Rc<Allocation<'a>>>,
    replay: Option<Rc<Allocation<'a>>>,
    layout: GdpStateLayout,
}

impl Drop for GdpBank<'_> {
    fn drop(&mut self) {
        for s in &self.readers {
            s.drain_or_abort("NemoChonk GDP reader");
        }
        self.stream.drain_or_abort("NemoChonk GDP startup zeroing");
    }
}

impl<'a> GdpBank<'a> {
    pub fn layout(&self) -> &GdpStateLayout {
        &self.layout
    }
    pub fn readers(&self) -> &[Rc<Stream<'a>>] {
        &self.readers
    }

    fn zero_live_state(&self) -> Result<()> {
        for r in &self.readers {
            r.drain()?;
        }
        self.stream.device.run(|| {
            for a in [&self.state, &self.conv] {
                // SAFETY: all readers drained; storage retained through drain below.
                unsafe {
                    self.stream
                        .device
                        .library
                        .cuda_zero_bytes_async(a.buffer, a.buffer.bytes, self.stream.raw)?;
                }
            }
            Ok(())
        })?;
        self.stream.drain()
    }

    pub fn layer(&self, block: usize) -> Result<GdpLayerState> {
        let [(so, sb), (co, cb), (ro, rb)] = self.layout.layer_ranges(block)?;
        Ok(GdpLayerState {
            state: view(self.state.buffer, so, sb)?,
            conv: view(self.conv.buffer, co, cb)?,
            replay: self
                .replay
                .as_ref()
                .map(|r| view(r.buffer, ro, rb))
                .transpose()?,
        })
    }

    pub fn slot(&self, block: usize, slot: usize) -> Result<[Buffer; 2]> {
        let [(so, sb), (co, cb)] = self.layout.slot_ranges(block, slot)?;
        Ok([view(self.state.buffer, so, sb)?, view(self.conv.buffer, co, cb)?])
    }

    pub fn mark(&self, block: usize, mark: usize) -> Result<[Buffer; 2]> {
        let [(so, sb), (co, cb)] = self.layout.mark_ranges(block, mark)?;
        let marks = self.marks.as_ref().context("NemoChonk prefix marks are disabled")?;
        Ok([view(marks.buffer, so, sb)?, view(marks.buffer, co, cb)?])
    }

    /// Whole pools `[state, conv, replay]` for `NemoChonkGdpCommit`.
    pub fn commit_operands(&self) -> Result<[Buffer; 3]> {
        let replay = self
            .replay
            .as_ref()
            .context("NemoChonk GDP replay requires an admitted drafter")?;
        Ok([self.state.buffer, self.conv.buffer, replay.buffer])
    }

    pub fn mark_owner(&self) -> Option<Rc<Allocation<'a>>> {
        self.marks.clone()
    }
}

/// Byte `(offset, len)` slices within one `8448 B` planar FP8 indexer page for `rows` (`1..=64`)
/// leading tokens: `[0..8448]` when full, or `[0..rows*128]` + `[8192..8192+rows*4]` when partial.
pub fn indexer_page_ranges(rows: usize) -> Result<Vec<(usize, usize)>> {
    ensure!(
        (1..=PAGE_SIZE).contains(&rows),
        "NemoChonk indexer page slice invalid: rows={rows}"
    );
    if rows == PAGE_SIZE {
        return Ok(vec![(0, INDEX_PAGE_BYTES)]);
    }
    let data_bytes = rows * INDEX_HEAD_DIM;
    let scale_offset = PAGE_SIZE * INDEX_HEAD_DIM; // 8192
    let scale_bytes = rows * 4;
    Ok(vec![(0, data_bytes), (scale_offset, scale_bytes)])
}

/// Planar slice helper for one FP8 indexer page (`8448 B`):
/// `[64 * 128 B E4M3 data (8192 B) | 64 * 4 B FP32 scales (256 B)]`.
/// For whole pages (`rows == 64`), returns a single contiguous 8448 B view;
/// for partial pages (`rows < 64`), returns BOTH `[0 .. rows * 128]` AND `[8192 .. 8192 + rows * 4]`!
pub fn indexer_page_slices(page_buf: Buffer, rows: usize) -> Result<Vec<Buffer>> {
    ensure!(
        page_buf.bytes == INDEX_PAGE_BYTES,
        "NemoChonk indexer page slice invalid: rows={rows}, bytes={}",
        page_buf.bytes
    );
    indexer_page_ranges(rows)?
        .into_iter()
        .map(|(offset, len)| view(page_buf, offset, len))
        .collect()
}

/// One layer's contiguous KV operand. Target and MTP both use the native
/// row stride, including K1 scale and zero-point bytes. Indexer pages and
/// draft sidecars must never be part of this view.
#[derive(Debug, Clone, Copy)]
pub struct KvRows {
    format: NemoChonkKvFormat,
    pages: usize,
    buffer: Buffer,
}

impl KvRows {
    pub fn new(format: NemoChonkKvFormat, pages: usize, buffer: Buffer) -> Result<Self> {
        ensure!(format.bms().is_none(), "NemoChonk BMS pages require separate prefix headers");
        let page_bytes = format.page_bytes(PAGE_SIZE)?;
        ensure!(
            pages > 0 && pages.checked_mul(page_bytes) == Some(buffer.bytes),
            "NemoChonk {} KV extent {} B differs from {pages} pages of {page_bytes} B",
            format.as_str(), buffer.bytes
        );
        Ok(Self { format, pages, buffer })
    }

    pub fn pages(self) -> usize {
        self.pages
    }

    pub fn page_bytes(self) -> usize {
        PAGE_SIZE * self.format.row_bytes()
    }

    pub fn bytes(self) -> usize {
        self.buffer.bytes
    }

    /// The FFI accepts larger allocations. A narrower writer on such a pool
    /// would use the wrong stride, so check both programs before the first write.
    pub fn operand(self, writer: NemoChonkKvFormat, reader: Option<NemoChonkKvFormat>) -> Result<Buffer> {
        ensure!(
            writer == self.format && reader.is_none_or(|r| r == self.format),
            "NemoChonk KV program mismatch: pool {:?}, writer {writer:?}, reader {reader:?}",
            self.format
        );
        Ok(self.buffer)
    }

    pub fn prefix(self, page: usize, rows: usize) -> Result<Buffer> {
        ensure!(
            page < self.pages && (1..=PAGE_SIZE).contains(&rows),
            "NemoChonk KV page {page} rows {rows} outside pool"
        );
        let stride = self.format.row_bytes();
        view(self.buffer, page * self.page_bytes(), rows * stride)
    }
}

/// One rank's DSA KV + FP8 indexer page geometry (`nemochonk.r{g}.dsa.pages`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DsaPageLayout {
    owned_kv: Vec<Option<usize>>,
    owned_idx: Vec<Option<usize>>,
    pages: usize,
    kv_layout: GqaRowServingLayout,
    pub(super) target_q_heads: usize,
    program: Option<NemoChonkKvFormat>,
    dsa: DsaPages,
    kv_page_bytes: usize,
    idx_page_bytes: usize,
    total_page_bytes: usize,
}

impl DsaPageLayout {
    pub fn new(
        cfg: &NemoChonkConfig,
        rank: usize,
        ranks: usize,
        kv_layout: GqaRowServingLayout,
        pages: usize,
    ) -> Result<Self> {
        ensure!(
            matches!(ranks, 1 | 2) && rank < ranks && pages > 0,
            "NemoChonk DSA pages: rank {rank} of {ranks}, {pages} pages"
        );
        let dsa = DsaPages::new(cfg, rank, ranks, kv_layout)?;
        let kv_page_bytes = usize::try_from(dsa.kv_page_stride)?;
        // The BMS pool includes a header plane. Never expose it to a row-only K1 program.
        let program = if kv_layout.bms_layout().is_some() {
            None
        } else {
            let format = super::programs::kv_format_dsa(kv_layout)?;
            ensure!(
                dsa.kv_record_bytes == format.row_bytes() as u64 && kv_page_bytes == format.page_bytes(PAGE_SIZE)?,
                "NemoChonk DSA loader geometry differs from {} writer/reader ABI",
                format.as_str()
            );
            Some(format)
        };
        let idx_page_bytes = usize::try_from(dsa.indexer_record_bytes)? * PAGE_SIZE;
        ensure!(
            idx_page_bytes == INDEX_PAGE_BYTES,
            "NemoChonk indexer page bytes {idx_page_bytes} != {INDEX_PAGE_BYTES}"
        );
        let mut kv_ord = 0usize;
        let mut idx_ord = 0usize;
        let mut owned_kv = Vec::with_capacity(cfg.blocks.len());
        let mut owned_idx = Vec::with_capacity(cfg.blocks.len());
        for block in &cfg.blocks {
            if cache::dsa_owner(cfg, block.block_idx, ranks) == Some(rank) {
                owned_kv.push(Some(kv_ord));
                kv_ord += 1;
                if block.has_indexer() {
                    owned_idx.push(Some(idx_ord));
                    idx_ord += 1;
                } else {
                    owned_idx.push(None);
                }
            } else {
                owned_kv.push(None);
                owned_idx.push(None);
            }
        }
        let total_page_bytes = kv_ord * kv_page_bytes + idx_ord * idx_page_bytes;
        ensure!(
            total_page_bytes as u64 == dsa.page_bytes(),
            "NemoChonk DSA page bytes {total_page_bytes} != planned {}",
            dsa.page_bytes()
        );
        let layout = Self {
            owned_kv,
            owned_idx,
            pages,
            kv_layout,
            target_q_heads: cfg.n_heads,
            dsa,
            program,
            kv_page_bytes,
            idx_page_bytes,
            total_page_bytes,
        };
        layout.kv_backing_bytes()?;
        layout.idx_backing_bytes()?;
        Ok(layout)
    }

    pub fn kv_layout(&self) -> GqaRowServingLayout {
        self.kv_layout
    }
    pub fn dsa_kv(&self) -> GqaRowServingLayout {
        self.kv_layout
    }
    pub fn pages(&self) -> usize {
        self.pages
    }
    pub fn kv_page_bytes(&self) -> usize {
        self.kv_page_bytes
    }
    pub fn idx_page_bytes(&self) -> usize {
        self.idx_page_bytes
    }
    pub fn page_bytes(&self) -> usize {
        self.total_page_bytes
    }
    pub fn owns_kv(&self, block: usize) -> bool {
        self.owned_kv.get(block).is_some_and(Option::is_some)
    }
    pub fn owns_indexer(&self, block: usize) -> bool {
        self.owned_idx.get(block).is_some_and(Option::is_some)
    }
    pub fn owned_kv_blocks(&self) -> impl Iterator<Item = usize> + '_ {
        self.owned_kv.iter().enumerate().filter_map(|(b, o)| o.map(|_| b))
    }
    pub fn owned_indexer_blocks(&self) -> impl Iterator<Item = usize> + '_ {
        self.owned_idx.iter().enumerate().filter_map(|(b, o)| o.map(|_| b))
    }

    fn kv_backing_bytes(&self) -> Result<usize> {
        self.pages
            .checked_mul(self.kv_page_bytes)
            .context("NemoChonk DSA KV backing overflow")
    }

    fn idx_backing_bytes(&self) -> Result<usize> {
        self.pages
            .checked_mul(self.idx_page_bytes)
            .context("NemoChonk DSA indexer backing overflow")
    }

    pub(super) fn staging(&self, gdp: &GdpStateLayout) -> Result<Option<cuteafd_core::BmsStaging>> {
        self.dsa.staging(gdp.slots() as u64, gdp.decode_rows() as u64)
    }

    pub fn allocate<'a>(&self, rank: usize, device: Device<'a>, gdp: &GdpStateLayout) -> Result<DsaBank<'a>> {
        self.allocate_with_dmabuf(rank, device, gdp, false)
    }

    /// Allocates owned DSA KV and planar FP8 indexer pools (plus BMS open-page staging/marks when
    /// applicable). When `dmabuf == true` (`KV_TIER=spark|spark-ddr5`), each DSA KV and indexer
    /// backing uses 4 KiB dma-buf exportable storage with exact `+DMABUF_AFFINE_OVERALLOC_BYTES`
    /// raw overhead (`other_bytes == 0` matching `dsa_curve_with_dmabuf`).
    pub fn allocate_with_dmabuf<'a>(
        &self,
        rank: usize,
        device: Device<'a>,
        gdp: &GdpStateLayout,
        dmabuf: bool,
    ) -> Result<DsaBank<'a>> {
        let open = self.staging(gdp)?.map(|layout| -> Result<_> {
            let bytes = layout.slot_bytes()?.checked_mul(gdp.marks())
                .context("NemoChonk BMS mark arena overflow")?;
            let marks = (bytes > 0).then(|| {
                Allocation::new(device, bytes, Tag::prefix(owner(rank, "dsa.open-page-marks"))).map(Rc::new)
            }).transpose()?;
            let live = Allocation::bms(
                device,
                crate::shared::memory::BmsOwner::OpenPages,
                usize::try_from(layout.bytes()?)?,
                Tag::kv(owner(rank, "dsa.bms.open_pages")),
            )?;
            Ok(OpenPages { layout, live, marks, mark_count: gdp.marks(), failed: Default::default() })
        }).transpose()?;
        let kv_tag = Tag::kv(owner(rank, "dsa.kv"));
        let idx_tag = Tag::kv(owner(rank, "dsa.indexer"));
        let kv_bytes = self.kv_backing_bytes()?;
        let idx_bytes = self.idx_backing_bytes()?;
        let alloc_backing = |logical: usize, tag: Tag| -> Result<Rc<Allocation<'a>>> {
            if dmabuf {
                let raw = logical
                    .checked_add(cuteafd_core::remote_arena::DMABUF_AFFINE_OVERALLOC_BYTES)
                    .context("NemoChonk dma-buf DSA backing overflow")?;
                Ok(Rc::new(Allocation::dmabuf_exportable_exact_raw(device, logical, raw, tag)?))
            } else {
                Ok(Rc::new(Allocation::new(device, logical, tag)?))
            }
        };
        let kv_backings = self
            .owned_kv_blocks()
            .map(|_| {
                let allocation = alloc_backing(kv_bytes, kv_tag)?;
                let kv_view = view(allocation.buffer, 0, kv_bytes)?;
                let rows = self.program.map(|p| KvRows::new(p, self.pages, kv_view)).transpose()?;
                Ok((allocation, rows))
            })
            .collect::<Result<Vec<_>>>()?;
        let idx_backings = self
            .owned_indexer_blocks()
            .map(|_| alloc_backing(idx_bytes, idx_tag))
            .collect::<Result<Vec<_>>>()?;
        Ok(DsaBank {
            open,
            kv_backings,
            idx_backings,
            layout: self.clone(),
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DsaLayerPages {
    pub kv: KvRows,
    pub indexer: Option<Buffer>,
}

pub(super) struct OpenPages<'a> {
    pub(super) failed: std::cell::Cell<bool>,
    pub layout: cuteafd_core::BmsStaging,
    live: Allocation<'a>,
    pub mark_count: usize,
    marks: Option<Rc<Allocation<'a>>>,
}

impl OpenPages<'_> {
    pub fn slot(&self, slot: usize) -> Result<Buffer> {
        let offset = self.layout.offset(slot, 0).context("NemoChonk BMS slot outside arena")?;
        view(self.live.buffer, offset, self.layout.slot_bytes()?)
    }

    pub fn mark(&self, mark: usize) -> Result<Buffer> {
        let marks = self.marks.as_ref().context("NemoChonk BMS marks disabled")?;
        let width = self.layout.slot_bytes()?;
        view(marks.buffer, mark.checked_mul(width).context("BMS mark offset overflow")?, width)
    }
}

pub struct DsaBank<'a> {
    pub(super) open: Option<OpenPages<'a>>,
    kv_backings: Vec<(Rc<Allocation<'a>>, Option<KvRows>)>,
    idx_backings: Vec<Rc<Allocation<'a>>>,
    layout: DsaPageLayout,
}

impl<'a> DsaBank<'a> {
    pub fn layout(&self) -> &DsaPageLayout {
        &self.layout
    }

    pub fn layer(&self, block: usize) -> Result<DsaLayerPages> {
        let kv = self.kv_layer(block)?;
        let indexer = self
            .layout
            .owned_idx
            .get(block)
            .copied()
            .flatten()
            .map(|ord| view(self.idx_backings[ord].buffer, 0, self.layout.idx_backing_bytes()?))
            .transpose()?;
        Ok(DsaLayerPages { kv, indexer })
    }

    /// Header-bearing pages and the corresponding rank-local layer within slot zero.
    /// The remaining slots use the full inter-layer staging stride.
    pub(super) fn bms_layer(&self, block: usize) -> Result<(Buffer, Buffer)> {
        let open = self.open.as_ref().context("missing BMS open pages")?;
        let ord = self.kv_ordinal(block)?;
        let (pool, rows) = &self.kv_backings[ord];
        ensure!(rows.is_none() && !open.failed.get(), "unavailable BMS layer");
        let staging = view(open.slot(0)?, open.layout.offset(0, ord).context("BMS layer outside staging")?,
            open.layout.layer_bytes()?)?;
        Ok((view(pool.buffer, 0, self.layout.kv_backing_bytes()?)?, staging))
    }

    pub fn kv_layer(&self, block: usize) -> Result<KvRows> {
        let ord = self.kv_ordinal(block)?;
        self.kv_backings[ord].1.context("NemoChonk BMS requires a header-aware DSA program")
    }

    fn kv_ordinal(&self, block: usize) -> Result<usize> {
        self.layout
            .owned_kv
            .get(block)
            .copied()
            .flatten()
            .with_context(|| format!("NemoChonk DSA KV block {block} not owned here"))
    }

    pub fn indexer_layer(&self, block: usize) -> Result<Buffer> {
        let ord = self
            .layout
            .owned_idx
            .get(block)
            .copied()
            .flatten()
            .with_context(|| format!("NemoChonk DSA indexer block {block} not owned here"))?;
        view(self.idx_backings[ord].buffer, 0, self.layout.idx_backing_bytes()?)
    }

    /// All copy views for `rows` leading tokens of `page` across every owned DSA KV & indexer backing.
    /// Respects planar FP8 indexer layout (`[0..rows*128]` + `[8192..8192+rows*4]`) when `rows < 64`!
    pub fn page_copy_views(&self, page: usize, rows: usize) -> Result<Vec<Buffer>> {
        ensure!(
            page < self.layout.pages && (1..=PAGE_SIZE).contains(&rows),
            "NemoChonk DSA page {page} rows {rows} outside pool"
        );
        let mut out = Vec::with_capacity(self.kv_backings.len() + self.idx_backings.len() * 2);
        for (allocation, kv) in &self.kv_backings {
            if let Some(kv) = kv {
                out.push(kv.prefix(page, rows)?);
            } else {
                let stride = self.layout.kv_page_bytes;
                let whole = view(allocation.buffer, page * stride, stride)?;
                if rows == PAGE_SIZE {
                    out.push(whole);
                } else {
                    // The header plane always follows all 64 records, even on a short tail.
                    let record = usize::try_from(self.layout.dsa.kv_record_bytes)?;
                    let headers = PAGE_SIZE * record;
                    out.push(view(whole, 0, rows * record)?);
                    out.push(view(whole, headers, stride - headers)?);
                }
            }
        }
        let idx_offset = page * self.layout.idx_page_bytes;
        for b in &self.idx_backings {
            let whole = view(b.buffer, idx_offset, self.layout.idx_page_bytes)?;
            out.extend(indexer_page_slices(whole, rows)?);
        }
        Ok(out)
    }

    pub fn owners(&self) -> Vec<Rc<Allocation<'a>>> {
        self.kv_backings
            .iter()
            .map(|(allocation, _)| allocation)
            .chain(&self.idx_backings)
            .chain(self.open.iter().filter_map(|o| o.marks.as_ref()))
            .cloned()
            .collect()
    }

    /// Owned DSA KV and planar indexer backing allocations only (4 KiB dma-buf exportable under
    /// `KV_TIER=spark|spark-ddr5`; excludes BMS open-page mark arenas).
    pub fn kv_owners(&self) -> Vec<Rc<Allocation<'a>>> {
        self.kv_backings
            .iter()
            .map(|(allocation, _)| allocation)
            .chain(&self.idx_backings)
            .cloned()
            .collect()
    }

    /// Optional BMS open-page mark arena allocation on this rank.
    pub fn open_mark_owner(&self) -> Option<Rc<Allocation<'a>>> {
        self.open.as_ref().and_then(|o| o.marks.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::nemochonk::options::tests::nano_config;

    #[test]
    fn k1_target_launch_and_prefix_use_the_same_typed_pool() -> Result<()> {
        let cfg = nano_config();
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 0 };
        for (layout, fmt, row) in [
            (GqaRowServingLayout::I8, NemoChonkKvFormat::I8, 544),
            (GqaRowServingLayout::I8I4, NemoChonkKvFormat::I8I4, 416),
            (GqaRowServingLayout::I4, NemoChonkKvFormat::I4, 288),
        ] {
            let plan = DsaPageLayout::new(&cfg, 0, 1, layout, 3)?;
            let pool = plan.allocate(0, device, &GdpStateLayout::new(&cfg, 1, 2, 1, 64, true)?)?;
            let layer = pool.layer(plan.owned_kv_blocks().next().unwrap())?;
            let cache = layer.kv.operand(fmt, Some(fmt))?;
            assert_eq!(cache.bytes, 3 * PAGE_SIZE * row);
            assert!(KvRows::new(fmt, 2, cache).is_err());
            assert!(layer.kv.operand(NemoChonkKvFormat::Bf16, Some(fmt)).is_err());
            assert!(layer.kv.operand(fmt, Some(NemoChonkKvFormat::Fp8)).is_err());
            assert!(layer.kv.prefix(3, 1).is_err());
            assert!(layer.kv.prefix(0, PAGE_SIZE + 1).is_err());
            for rows in [1, 13, PAGE_SIZE] {
                let views = pool.page_copy_views(2, rows)?;
                assert_eq!(views[0].ptr as usize, cache.ptr as usize + 2 * PAGE_SIZE * row);
                assert_eq!(views[0].bytes, rows * row);
                assert_eq!(views.iter().map(|v| v.bytes).sum::<usize>(), 8 * rows * (row + 132));
            }
        }
        Ok(())
    }

    #[test]
    fn gdp_and_dsa_layouts_match_placement_and_planar_indexer_slicing() -> Result<()> {
        let cfg = nano_config();
        let gdp = GdpStateLayout::new(&cfg, 1, 16, 4, 64, true)?;
        assert_eq!(gdp.layers(), 32);
        assert_eq!(gdp.mark_bytes()?, 28_409_856);
        let e = gdp.extents()?;
        assert_eq!(e.replay, 32 * nemochonk::gdp_replay_layout(24, 64)?.bytes);

        let dsa = DsaPageLayout::new(&cfg, 0, 1, GqaRowServingLayout::Fp8, 16)?;
        assert_eq!(dsa.owned_kv_blocks().count(), 8);
        assert_eq!(dsa.owned_indexer_blocks().count(), 8);
        assert_eq!(dsa.page_bytes(), 8 * (528 + 132) * 64);

        let fake_idx = Buffer {
            ptr: 0x10000 as *mut _,
            bytes: INDEX_PAGE_BYTES,
            device_id: 0,
            flags: 0,
        };
        let full = indexer_page_slices(fake_idx, 64)?;
        assert_eq!(full.len(), 1);
        assert_eq!(full[0].bytes, 8448);
        let part = indexer_page_slices(fake_idx, 13)?;
        assert_eq!(part.len(), 2);
        assert_eq!((part[0].ptr as usize, part[0].bytes), (0x10000, 13 * 128));
        assert_eq!((part[1].ptr as usize, part[1].bytes), (0x10000 + 8192, 13 * 4));
        Ok(())
    }
}
