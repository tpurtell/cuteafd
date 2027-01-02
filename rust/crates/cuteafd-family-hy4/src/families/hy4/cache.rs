//! Pages-only committed KV and 21-full-layer IndexCache storage for Hy4 (`hy_v4_vl`).
//!
//! Layout per coordinator GPU rank:
//! - `dsa_kv`: `[78, pages, 64, record_bytes]` (RefPagePool COW physical pages)
//! - `dsa_index`: `[21, pages, 8448]` (per-token E4M3+F32 index K cache on the 21
//!   full indexer layers only: `64 * 128` E4M3 keys followed by `64 * 4` FP32 scales)
//!
//! Zero SWA rings, zero pending indexer keys. Exact prefix restore is pages-only, except a BMS
//! launch (`MLA_KV_CACHE=i4m`, `i4m:i8`; RFC #402): its open 64-token page also lives in the
//! open-page staging `[sequences, 78, 64, 512]` BF16, so its positional marks keep that slot's
//! staged rows (`marks: [mark_slots, 78 * 64 * 512 * 2]`).
pub(super) use crate::families::hy4_common::weights::slice_buf;
use crate::shared::memory::device::{Allocation, Device, Stream};
use crate::shared::memory::receipts::Inventory;
use crate::shared::memory::{BmsOwner, Tag};
use crate::shared::prefix::cuda_copy::SnapshotOwner;
use crate::shared::prefix::{PrefixCopies, Reader};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_loader_hy4::{families::hy4::execution::CacheLayout, families::hy4::execution::HOST_TAIL_BYTES};
use cuteafd_loader_hy4::families::hy4::Hy4Config;
use cuteafd_core::{BmsStaging, MlaKvLayout};
use cuteafd_loader_hy4::families::hy4_bms::BmsOwners;
use cuteafd_loader_hy4::families::hy4_common::PAGE_ROWS;
use std::collections::BTreeSet;
use std::rc::Rc;

/// Per-token E4M3 key bytes inside one 8448-byte `dsa_index` page (`64 * 128 = 8192`).
const INDEX_KEYS_PLANE_BYTES: usize = PAGE_ROWS * 128;

/// Committed per-rank pages-only KV/index storage with fenced COW tail copies.
pub struct Hy4CacheRank<'a> {
    copies: PrefixCopies<'a>,
    readers: Vec<Rc<Stream<'a>>>,
    pub device: Device<'a>,
    pub kv_format: MlaKvLayout,
    pub layout: CacheLayout,
    pub kv_layers: usize,
    pub full_index_layers: usize,
    pub pages: usize,
    pub sequences: usize,
    /// `[kv_layers, pages, 64, record_bytes]`
    pub dsa_kv: Allocation<'a>,
    /// `[full_index_layers, pages, 8448]` (`64 * 128` E4M3 keys + `64 * 4` F32 scales)
    pub dsa_index: Allocation<'a>,
    /// Mark-less host-tier stand-in tail scratch (1 byte copied on store/restore and never read
    /// by compute; `HostCache::parts_fit` requires a non-empty `tail`, #1793).
    pub host_tail: Allocation<'a>,
    /// A BMS launch's open-page staging and its marks.
    pub bms: Option<BmsState<'a>>,
}

/// The open-page staging of a BMS launch and the positional marks that keep it (RFC #402 C4, C6).
pub struct BmsState<'a> {
    pub staging: BmsStaging,
    buffer: Allocation<'a>,
    marks: Option<Allocation<'a>>,
    mark_slots: usize,
}

impl<'a> Hy4CacheRank<'a> {
    pub fn new(
        readers: Vec<Rc<Stream<'a>>>,
        cfg: &Hy4Config,
        kv_format: MlaKvLayout,
        pages: usize,
        sequences: usize,
        bms: Option<(BmsStaging, usize)>,
    ) -> Result<Self> {
        Self::new_with_dmabuf(readers, cfg, kv_format, pages, sequences, bms, false)
    }

    /// Allocates per-rank DSA KV and IndexCache pools. When `dmabuf` is `true` (strictly under
    /// `KV_TIER=spark|spark-ddr5`), allocates with `Allocation::dmabuf_exportable_exact_raw`
    /// (`+ DMABUF_AFFINE_OVERALLOC_BYTES`) so both pools are 4 KiB-aligned for GPUDirect RDMA
    /// while reconciling byte-for-byte with `Hy4Inputs::dmabuf_kv == true` (`other_bytes == 0`).
    pub fn new_with_dmabuf(
        readers: Vec<Rc<Stream<'a>>>,
        cfg: &Hy4Config,
        kv_format: MlaKvLayout,
        pages: usize,
        sequences: usize,
        bms: Option<(BmsStaging, usize)>,
        dmabuf: bool,
    ) -> Result<Self> {
        let first = readers
            .first()
            .context("Hy4 cache requires at least one reader stream")?;
        let device = first.device;
        ensure!(
            readers
                .iter()
                .all(|s| s.device.id == device.id && std::ptr::eq(s.device.library, device.library)),
            "Hy4 cache reader devices differ"
        );
        ensure!(
            pages > 0 && sequences > 0,
            "Hy4 cache requires positive pages and sequences"
        );
        let kv_layers = cfg.layers;
        let full_index_layers = cfg.index_cache.full_count();
        let layout = CacheLayout::new(kv_format, kv_layers, full_index_layers)?;

        let dsa_kv_bytes = kv_layers
            .checked_mul(pages)
            .and_then(|v| v.checked_mul(layout.kv_page_bytes))
            .context("Hy4 DSA KV pool overflow")?;
        let dsa_index_bytes = full_index_layers
            .checked_mul(pages)
            .and_then(|v| v.checked_mul(layout.index_page_bytes))
            .context("Hy4 DSA index pool overflow")?;

        let (dsa_kv, dsa_index) = if dmabuf {
            let pad = cuteafd_core::remote_arena::DMABUF_AFFINE_OVERALLOC_BYTES;
            let kv_raw = dsa_kv_bytes
                .checked_add(pad)
                .context("Hy4 DSA KV dmabuf raw overflow")?;
            let idx_raw = dsa_index_bytes
                .checked_add(pad)
                .context("Hy4 DSA index dmabuf raw overflow")?;
            (
                Allocation::dmabuf_exportable_exact_raw(
                    device,
                    dsa_kv_bytes,
                    kv_raw,
                    Tag::kv("hy4/dsa-kv"),
                )?,
                Allocation::dmabuf_exportable_exact_raw(
                    device,
                    dsa_index_bytes,
                    idx_raw,
                    Tag::kv("hy4/dsa-index"),
                )?,
            )
        } else {
            (
                Allocation::new(device, dsa_kv_bytes, Tag::kv("hy4/dsa-kv"))?,
                Allocation::new(device, dsa_index_bytes, Tag::kv("hy4/dsa-index"))?,
            )
        };
        let host_tail = Allocation::new(device, HOST_TAIL_BYTES, Tag::prefix("hy4/prefix-tail"))?;
        ensure!(bms.is_some() == kv_format.is_bms(), "Hy4 BMS staging must come with BMS pages ({kv_format})");
        let bms = bms.map(|(staging, mark_slots)| -> Result<BmsState<'a>> {
            ensure!(staging.slots >= sequences && staging.layers == kv_layers, "Hy4 BMS staging {staging:?} does not \
                stage {sequences} request slots of {kv_layers} layers");
            let buffer = Allocation::bms(device, BmsOwner::OpenPages, usize::try_from(staging.bytes()?)?,
                Tag::kv("hy4/bms-staging"))?;
            let marks = (mark_slots > 0).then(|| {
                let bytes = mark_slots.checked_mul(staging.mark_segment().bytes()).context("Hy4 BMS marks overflow")?;
                Allocation::new(device, bytes, Tag::prefix("hy4/prefix-marks"))
            }).transpose()?;
            Ok(BmsState { staging, buffer, marks, mark_slots })
        }).transpose()?;

        let copies = PrefixCopies::new(
            device.library,
            vec![readers
                .iter()
                .map(|s| Reader {
                    device: s.device.id,
                    stream: s.raw,
                })
                .collect()],
        )?;

        let owner = Self {
            copies,
            readers,
            device,
            kv_format,
            layout,
            kv_layers,
            full_index_layers,
            pages,
            sequences,
            dsa_kv,
            dsa_index,
            host_tail,
            bms,
        };
        owner.zero_all()?;
        Ok(owner)
    }

    pub fn zero_all(&self) -> Result<()> {
        self.copies.ordered(0, |stream| {
            // SAFETY: allocations live on `self.device` and readers are fenced on both sides.
            unsafe {
                self.device
                    .library
                    .cuda_zero_bytes_async(self.dsa_kv.buffer, self.dsa_kv.buffer.bytes, stream)?;
                self.device.library.cuda_zero_bytes_async(
                    self.dsa_index.buffer,
                    self.dsa_index.buffer.bytes,
                    stream,
                )?;
                self.device.library.cuda_zero_bytes_async(
                    self.host_tail.buffer,
                    self.host_tail.buffer.bytes,
                    stream,
                )?;
                if let Some(bms) = &self.bms {
                    self.device.library.cuda_zero_bytes_async(bms.buffer.buffer, bms.buffer.buffer.bytes, stream)?;
                }
            }
            Ok(())
        })?;
        self.copies.drain()
    }

    pub fn dsa_kv_layer(&self, layer: usize) -> Result<CuteafdDeviceBuffer> {
        ensure!(layer < self.kv_layers, "Hy4 KV layer {layer} out of range");
        let layer_bytes = self.pages * self.layout.kv_page_bytes;
        slice_buf(self.dsa_kv.buffer, layer * layer_bytes, layer_bytes)
    }

    pub fn dsa_kv_page(&self, layer: usize, page: usize) -> Result<CuteafdDeviceBuffer> {
        ensure!(page < self.pages, "Hy4 KV page {page} outside pool {}", self.pages);
        let bank = self.dsa_kv_layer(layer)?;
        slice_buf(bank, page * self.layout.kv_page_bytes, self.layout.kv_page_bytes)
    }

    pub fn dsa_index_layer(&self, full_idx: usize) -> Result<CuteafdDeviceBuffer> {
        ensure!(
            full_idx < self.full_index_layers,
            "Hy4 full indexer layer index {full_idx} out of range"
        );
        let layer_bytes = self.pages * self.layout.index_page_bytes;
        slice_buf(self.dsa_index.buffer, full_idx * layer_bytes, layer_bytes)
    }

    pub fn dsa_index_page(
        &self,
        full_idx: usize,
        page: usize,
    ) -> Result<CuteafdDeviceBuffer> {
        ensure!(
            page < self.pages,
            "Hy4 index page {page} outside pool {}",
            self.pages
        );
        let bank = self.dsa_index_layer(full_idx)?;
        slice_buf(bank, page * self.layout.index_page_bytes, self.layout.index_page_bytes)
    }

    /// Exact COW partial-page copy across all 78 KV layers and all 21 full IndexCache layers.
    ///
    /// Each 8448-byte `dsa_index` page stores `64 * 128` E4M3 keys followed by `64 * 4` FP32
    /// scales, so a partial-page copy of `rows` copies both `[0..rows*128]` and
    /// `[8192..8192+rows*4]`.
    pub fn copy_page_rows(&self, from: usize, to: usize, rows: usize) -> Result<()> {
        ensure!(
            from != to && (1..=PAGE_ROWS).contains(&rows),
            "Hy4 page tail copy aliases or exceeds page"
        );
        let kv_bytes = rows * self.kv_format.record_bytes();
        let idx_key_bytes = rows * 128;
        let idx_scale_bytes = rows * 4;
        // A BMS page's block headers follow its 64 records; the copy carries them (RFC #402 C4).
        let records = PAGE_ROWS * self.kv_format.record_bytes();
        let headers = self.layout.kv_page_bytes - records;
        let mut copies = Vec::with_capacity(self.kv_layers * 2 + self.full_index_layers * 2);
        for layer in 0..self.kv_layers {
            let (src_page, dst_page) = (self.dsa_kv_page(layer, from)?, self.dsa_kv_page(layer, to)?);
            copies.push((0, slice_buf(dst_page, 0, kv_bytes)?, slice_buf(src_page, 0, kv_bytes)?));
            if headers > 0 {
                copies.push((0, slice_buf(dst_page, records, headers)?, slice_buf(src_page, records, headers)?));
            }
        }
        for full_idx in 0..self.full_index_layers {
            let src_page = self.dsa_index_page(full_idx, from)?;
            let dst_page = self.dsa_index_page(full_idx, to)?;
            if rows == PAGE_ROWS {
                copies.push((0, dst_page, src_page));
            } else {
                copies.push((
                    0,
                    slice_buf(dst_page, 0, idx_key_bytes)?,
                    slice_buf(src_page, 0, idx_key_bytes)?,
                ));
                copies.push((
                    0,
                    slice_buf(dst_page, INDEX_KEYS_PLANE_BYTES, idx_scale_bytes)?,
                    slice_buf(src_page, INDEX_KEYS_PLANE_BYTES, idx_scale_bytes)?,
                ));
            }
        }
        // SAFETY: `from != to` guarantees disjoint pages; `PrefixCopies` fences all readers.
        unsafe { self.copies.copy_d2d(&copies) }
    }

    pub fn drain(&self) -> Result<()> {
        self.copies.drain()
    }

    /// One mark slot of a BMS launch's marks.
    fn bms_mark(&self, slot: usize) -> Result<(CuteafdDeviceBuffer, &BmsState<'a>)> {
        let bms = self.bms.as_ref().context("Hy4 marks belong to BMS launches")?;
        ensure!(slot < bms.mark_slots, "Hy4 mark slot {slot} outside arena {}", bms.mark_slots);
        let marks = bms.marks.as_ref().context("Hy4 BMS mark arena absent")?;
        let bytes = bms.staging.mark_segment().bytes();
        Ok((slice_buf(marks.buffer, slot * bytes, bytes)?, bms))
    }

    /// Copy request slot `seq`'s staged open page into mark `slot` (`capture`, zero-filling the
    /// rows past `len % 64` so one prefix always gives the same bytes) or back (RFC #402 C6).
    pub fn bms_mark_copy(&self, seq: usize, slot: usize, len: usize, capture: bool) -> Result<()> {
        let (mark, bms) = self.bms_mark(slot)?;
        let segment = bms.staging.mark_segment();
        let offset = bms.staging.offset(seq, 0).with_context(|| format!("Hy4 BMS staging has no slot {seq}"))?;
        let live = slice_buf(bms.buffer.buffer, offset, segment.bytes())?;
        let copy = if capture { (0, mark, live) } else { (0, live, mark) };
        // SAFETY: a mark slot and a staging slot are disjoint; `PrefixCopies` fences all readers.
        unsafe { self.copies.copy_d2d(&[copy])? };
        if capture {
            let stale = segment.stale(len).map(|range| slice_buf(mark, range.start, range.len())).collect::<Result<Vec<_>>>()?;
            self.copies.ordered(0, |stream| {
                // SAFETY: the stale rows lie inside this mark slot, after its copy on the same stream.
                unsafe {
                    for buffer in &stale { self.device.library.cuda_zero_bytes_async(*buffer, buffer.bytes, stream)?; }
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Bytes of one mark of this rank (0 without BMS pages).
    pub fn mark_bytes(&self) -> usize {
        self.bms.as_ref().map_or(0, |bms| bms.staging.mark_segment().bytes())
    }

    pub fn mark_slots(&self) -> usize {
        self.bms.as_ref().map_or(0, |bms| bms.mark_slots)
    }

    pub fn page_bytes_total(&self) -> usize {
        self.kv_layers * self.layout.kv_page_bytes
            + self.full_index_layers * self.layout.index_page_bytes
    }

    pub fn inventory(&self, inventory: &mut Inventory<'_>) -> Result<()> {
        let location = inventory.location(self.device.id)?;
        let cuteafd_loader_placement::placement::planner::Device::Coordinator(gpu) = location.device else {
            anyhow::bail!("Hy4 cache is not coordinator-owned");
        };
        self.dsa_kv
            .inventory(inventory, &format!("hy4.cache.{gpu}.dsa_kv"))?;
        self.dsa_index
            .inventory(inventory, &format!("hy4.cache.{gpu}.dsa_index"))?;
        self.host_tail
            .inventory(inventory, &format!("hy4.cache.{gpu}.host_tail"))?;
        if let Some(bms) = &self.bms {
            bms.buffer.inventory(inventory, &BmsOwners::staging_id("hy4", usize::from(gpu)))?;
            if let Some(marks) = &bms.marks {
                marks.inventory(inventory, &format!("hy4.cache.{gpu}.marks"))?;
            }
        }
        self.copies
            .allocation_receipts(inventory, &format!("hy4.cache.{gpu}.copies"))
    }

    /// Read back every committed causal state byte for `placement` on this rank for exact-restore verification.
    pub fn dump_state(
        &self,
        placement: &Hy4Placement,
        parity_rank: Option<usize>,
    ) -> Result<Hy4RankStateSnapshot> {
        self.drain()?;
        for reader in &self.readers {
            reader.drain()?;
        }
        let rec = self.kv_format.record_bytes();
        let len = placement.len;
        let owned_rows = match parity_rank {
            Some(rank) => crate::shared::peer_split::context::shard_rows(len, PAGE_ROWS, rank),
            None => len,
        };
        let mut dsa_kv = vec![0u8; self.kv_layers * owned_rows * rec];
        let mut dsa_index_keys = vec![0u8; self.full_index_layers * owned_rows * 128];
        let mut dsa_index_scales = vec![0u8; self.full_index_layers * owned_rows * 4];

        self.device.run(|| {
            for layer in 0..self.kv_layers {
                let mut row_cursor = 0usize;
                let mut out_cursor = 0usize;
                let mut page_idx = 0usize;
                while row_cursor < len {
                    let take = (len - row_cursor).min(PAGE_ROWS);
                    let include = parity_rank.is_none_or(|rank| {
                        crate::shared::peer_split::context::page_owner(page_idx) == rank
                    });
                    if include {
                        let raw_id = placement.units[page_idx] as usize;
                        let phys = if let Some(rank) = parity_rank {
                            ensure!(
                                raw_id & 1 == rank,
                                "Hy4 parity dump_state page {page_idx} id {raw_id} != rank {rank}"
                            );
                            raw_id >> 1
                        } else {
                            raw_id
                        };
                        let kv_buf = slice_buf(self.dsa_kv_page(layer, phys)?, 0, take * rec)?;
                        let dst_off = (layer * owned_rows + out_cursor) * rec;
                        self.copies
                            .copy_d2h(0, &mut dsa_kv[dst_off..dst_off + take * rec], kv_buf)?;
                        out_cursor += take;
                    }
                    row_cursor += take;
                    page_idx += 1;
                }
            }
            for full_idx in 0..self.full_index_layers {
                let mut row_cursor = 0usize;
                let mut out_cursor = 0usize;
                let mut page_idx = 0usize;
                while row_cursor < len {
                    let take = (len - row_cursor).min(PAGE_ROWS);
                    let include = parity_rank.is_none_or(|rank| {
                        crate::shared::peer_split::context::page_owner(page_idx) == rank
                    });
                    if include {
                        let raw_id = placement.units[page_idx] as usize;
                        let phys = if parity_rank.is_some() {
                            raw_id >> 1
                        } else {
                            raw_id
                        };
                        let page_buf = self.dsa_index_page(full_idx, phys)?;
                        let k_buf = slice_buf(page_buf, 0, take * 128)?;
                        let s_buf = slice_buf(page_buf, INDEX_KEYS_PLANE_BYTES, take * 4)?;
                        let k_off = (full_idx * owned_rows + out_cursor) * 128;
                        let s_off = (full_idx * owned_rows + out_cursor) * 4;
                        self.copies
                            .copy_d2h(0, &mut dsa_index_keys[k_off..k_off + take * 128], k_buf)?;
                        self.copies
                            .copy_d2h(0, &mut dsa_index_scales[s_off..s_off + take * 4], s_buf)?;
                        out_cursor += take;
                    }
                    row_cursor += take;
                    page_idx += 1;
                }
            }
            Ok(())
        })?;

        Ok(Hy4RankStateSnapshot {
            len,
            dsa_kv,
            dsa_index_keys,
            dsa_index_scales,
        })
    }
}

impl crate::families::hy4_common::bms::BmsCache for Hy4CacheRank<'_> {
    fn bms_bank(&self, layer: usize) -> Result<CuteafdDeviceBuffer> { self.dsa_kv_layer(layer) }
    fn bms_staging(&self) -> Option<(CuteafdDeviceBuffer, BmsStaging)> {
        self.bms.as_ref().map(|bms| (bms.buffer.buffer, bms.staging))
    }
}

/// Complete committed causal state read back from one coordinator GPU rank for exact restore checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hy4RankStateSnapshot {
    pub len: usize,
    pub dsa_kv: Vec<u8>,
    pub dsa_index_keys: Vec<u8>,
    pub dsa_index_scales: Vec<u8>,
}

impl Hy4RankStateSnapshot {
    pub fn total_bytes(&self) -> usize {
        self.dsa_kv.len() + self.dsa_index_keys.len() + self.dsa_index_scales.len()
    }

    pub fn diff(&self, other: &Self) -> Vec<String> {
        let mut diffs = Vec::new();
        if self.len != other.len {
            diffs.push(format!("len: {} != {}", self.len, other.len));
        }
        for (name, a, b) in [
            ("dsa_kv", &self.dsa_kv, &other.dsa_kv),
            ("dsa_index_keys", &self.dsa_index_keys, &other.dsa_index_keys),
            ("dsa_index_scales", &self.dsa_index_scales, &other.dsa_index_scales),
        ] {
            if a.len() != b.len() {
                diffs.push(format!("{name}: len {} != {}", a.len(), b.len()));
            } else if let Some(first) = a.iter().zip(b.iter()).position(|(x, y)| x != y) {
                let count = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
                diffs.push(format!(
                    "{name}: {count}/{} bytes differ (first at byte {first}: 0x{:02x} != 0x{:02x})",
                    a.len(),
                    a[first],
                    b[first]
                ));
            }
        }
        diffs
    }
}

impl SnapshotOwner for Hy4CacheRank<'_> {
    fn snapshot_buffers(&self) -> Result<Vec<CuteafdDeviceBuffer>> {
        let mut out = vec![self.dsa_kv.buffer, self.dsa_index.buffer, self.host_tail.buffer];
        // A BMS launch's marks carry the staged open pages; the host tier copies them (#421).
        if let Some(marks) = self.bms.as_ref().and_then(|bms| bms.marks.as_ref()) {
            out.push(marks.buffer);
        }
        Ok(out)
    }
}

/// Exportable DSA KV + index buffers only (exported via GPUDirect RDMA dma-buf under
/// `KV_TIER=spark|spark-ddr5`, excluding non-dmabuf `host_tail` and BMS marks).
struct Hy4KvSnapshotOwner<'a>(Rc<Hy4CacheRank<'a>>);

impl SnapshotOwner for Hy4KvSnapshotOwner<'_> {
    fn snapshot_buffers(&self) -> Result<Vec<CuteafdDeviceBuffer>> {
        Ok(vec![self.0.dsa_kv.buffer, self.0.dsa_index.buffer])
    }
}

/// Logical COW pages, active slot, causal frontier, M-RoPE coordinates, and
/// bound still-image feature spans for one Hy4 sequence.
#[derive(Clone, Debug)]
pub struct Hy4Placement {
    pub units: Vec<u32>,
    pub slot: usize,
    pub len: usize,
    pub rope: std::sync::Arc<cuteafd_loader_io::media::vision_contracts::hy4::RopePositions>,
    pub media: Option<std::sync::Arc<cuteafd_engine::media::RequestMedia>>,
}

impl Hy4Placement {
    pub fn new(units: Vec<u32>, slot: usize) -> Self {
        Self {
            units,
            slot,
            len: 0,
            rope: Default::default(),
            media: None,
        }
    }

    pub fn rope_at(&self, pos: usize) -> Result<[i64; 3]> {
        self.rope.at(pos)
    }
}

impl crate::shared::qwen::scheduler::Placement for Hy4Placement {
    fn len(&self) -> usize {
        self.len
    }
    fn set_len(&mut self, len: usize) {
        self.len = len;
    }
    fn units(&self) -> &[u32] {
        &self.units
    }
    fn slot(&self) -> i32 {
        self.slot as i32
    }
    fn spans(&self) -> &[cuteafd_core::MediaSpan] {
        self.media.as_deref().map_or(&[], cuteafd_engine::media::RequestMedia::spans)
    }
}

/// Pages-only exact prefix-cache adapter across 1 or 2 Hy4 coordinator ranks.
#[derive(Clone)]
pub struct Hy4Prefix<'a> {
    ranks: Vec<Rc<Hy4CacheRank<'a>>>,
    parity: bool,
}

impl<'a> Hy4Prefix<'a> {
    pub fn new(ranks: Vec<Rc<Hy4CacheRank<'a>>>, parity: bool) -> Result<Self> {
        ensure!(!ranks.is_empty(), "Hy4Prefix requires at least one rank");
        ensure!(
            !parity || ranks.len() == 2,
            "Hy4Prefix parity pool requires two coordinator ranks"
        );
        ensure!(
            ranks.iter().all(|r| r.pages == ranks[0].pages && r.kv_format == ranks[0].kv_format),
            "Hy4Prefix ranks must have equal local page capacities and KV formats"
        );
        if parity {
            PrefixCopies::pair([(&ranks[0].copies, 0, &ranks[0].readers), (&ranks[1].copies, 0, &ranks[1].readers)])?;
        }
        let built = Self { ranks, parity };
        let layout = cuteafd_engine::prefix::PrefixFamily::layout(&built);
        for rank in &built.ranks { rank.copies.check_layout(&layout)?; }
        Ok(built)
    }

    pub fn snapshot_owners(&self) -> Vec<Rc<dyn SnapshotOwner + 'a>> {
        self.ranks
            .iter()
            .map(|r| r.clone() as Rc<dyn SnapshotOwner>)
            .collect()
    }

    /// Exportable DSA KV + index buffers only (passed to Spark `RemoteArenaCopyEngine`).
    pub fn kv_snapshot_owners(&self) -> Vec<Rc<dyn SnapshotOwner + 'a>> {
        self.ranks
            .iter()
            .map(|r| Rc::new(Hy4KvSnapshotOwner(r.clone())) as Rc<dyn SnapshotOwner>)
            .collect()
    }

    pub fn kv_format(&self) -> MlaKvLayout {
        self.ranks[0].kv_format
    }

    fn validate(&self, placement: &Hy4Placement, len: usize) -> Result<()> {
        let r0 = &self.ranks[0];
        ensure!(
            placement.slot < r0.sequences && len.div_ceil(PAGE_ROWS) <= placement.units.len(),
            "Hy4 prefix placement outside admitted state/pages"
        );
        if self.parity {
            for (j, &id) in placement.units.iter().enumerate() {
                let owner = crate::shared::peer_split::context::page_owner(j);
                let local = (id as usize) >> 1;
                ensure!(
                    (id as usize) & 1 == owner && local < self.ranks[owner].pages,
                    "Hy4 parity page {j} id {id} outside owner {owner} pool {}",
                    self.ranks[owner].pages
                );
            }
        } else {
            ensure!(
                placement.units.iter().all(|&p| (p as usize) < r0.pages),
                "Hy4 prefix placement outside admitted pages"
            );
        }
        ensure!(
            placement.units.iter().copied().collect::<BTreeSet<_>>().len() == placement.units.len(),
            "Hy4 prefix placement aliases physical pages"
        );
        Ok(())
    }
}

impl cuteafd_engine::prefix::PrefixFamily for Hy4Prefix<'_> {
    type Placement = Hy4Placement;

    /// Hy4's 512 + 64 MLA records with its DSA index keys, layer-split or parity-split.
    fn record_format(&self) -> cuteafd_core::PrefixIdentity {
        use cuteafd_core::{KvRecords, KvSplit, PrefixIdentity};
        let ranks = self.ranks.len();
        PrefixIdentity::new("hy4_dsa_index_v1", KvRecords::mla(self.ranks[0].kv_format))
            .with_split(if self.parity { KvSplit::Tokens { ranks } } else { KvSplit::layers(ranks) })
    }

    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        use cuteafd_core::prefix::OpenPageRows;
        use cuteafd_engine::prefix::{FamilyKvTierSpec, KvTierPageKind};
        let layout = self.layout();
        if layout.mark_bytes == 0
            && layout.draft_bytes == 0
            && layout.draft_page_bytes == 0
            && layout.open_page == OpenPageRows::NoBmsPages
        {
            FamilyKvTierSpec::supported_spark_and_host_ddr5(
                "hy4",
                KvTierPageKind::MlaPagedKv,
                PAGE_ROWS as u16,
                self.parity,
                false,
            )
        } else {
            FamilyKvTierSpec::unsupported(
                "hy4",
                KvTierPageKind::MlaPagedKv,
                true,
                layout.mark_bytes > 0,
                self.parity,
                layout.draft_bytes > 0 || layout.draft_page_bytes > 0,
                "hy4 BMS open-page staging carries positional marks; family mark-vault KV-tier wiring is not yet implemented for hy4 BMS (#1521)",
            )
        }
    }

    fn layout(&self) -> cuteafd_engine::prefix::FamilyLayout {
        use cuteafd_engine::prefix::{FamilyLayout, MarkStore, PageOwners, ReuseRule};
        FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::of(self.ranks[0].bms.is_some(), true),
            page_rows: PAGE_ROWS,
            pages: if self.parity {
                self.ranks[0].pages * 2
            } else {
                self.ranks[0].pages
            },
            page_bytes: if self.parity {
                self.ranks[0].page_bytes_total()
            } else {
                self.ranks.iter().map(|r| r.page_bytes_total()).sum()
            },
            // A BMS launch's marks: every rank's open-page segment.
            mark_bytes: self.ranks.iter().map(|r| r.mark_bytes()).sum(),
            draft_bytes: 0,
            rule: ReuseRule::EXACT,
            mark_store: MarkStore::Arena,
            page_owners: if self.parity {
                PageOwners::Parity
            } else {
                PageOwners::Uniform
            }, draft_page_bytes: 0,
        }
    }

    fn pages<'p>(&self, placement: &'p Hy4Placement) -> &'p [u32] {
        &placement.units
    }

    fn bind(&self, placement: &mut Hy4Placement) -> Result<(), cuteafd_engine::prefix::BoxError> {
        self.validate(placement, placement.len)?;
        Ok(())
    }

    fn discard(&self, _placement: &mut Hy4Placement) -> Result<(), cuteafd_engine::prefix::BoxError> {
        Ok(())
    }

    fn extend_pages(
        &self,
        placement: &mut Hy4Placement,
        pages: &[u32],
    ) -> Result<(), cuteafd_engine::prefix::BoxError> {
        let mut extended = placement.clone();
        extended.units.extend_from_slice(pages);
        self.validate(&extended, extended.len)?;
        placement.units = extended.units;
        Ok(())
    }

    fn commit_point(&self, placement: &Hy4Placement) -> usize {
        placement.len
    }

    /// A BMS launch rewrites its open page when it seals (RFC #402 C6): capture and fork copy it.
    fn write_frontier(&self, len: usize) -> usize {
        if self.ranks[0].bms.is_some() { cuteafd_core::bms_write_frontier(len) } else { len }
    }

    fn capture(
        &self,
        slot: cuteafd_engine::prefix::MarkSlot,
        placement: &Hy4Placement,
        len: usize,
    ) -> Result<(), cuteafd_engine::prefix::BoxError> {
        self.validate(placement, len)?;
        if len != placement.len {
            return Err("Hy4 snapshot frontier does not match committed length".into());
        }
        if self.ranks[0].bms.is_some() {
            // A ContextSplit rank keeps the open page only when it owns it (#483): the peer's
            // staging holds stale rows, so its segment is zeros.
            for (index, rank) in self.ranks.iter().enumerate() {
                let live = crate::shared::bms_kernels::rank_mark_live_len(len, index, self.parity);
                rank.bms_mark_copy(placement.slot, slot.0 as usize, live, true)?;
            }
        }
        Ok(())
    }

    fn restore(
        &self,
        mark: Option<cuteafd_engine::prefix::MarkSlot>,
        placement: &mut Hy4Placement,
        len: usize,
    ) -> Result<(), cuteafd_engine::prefix::BoxError> {
        self.validate(placement, len)?;
        if self.ranks[0].bms.is_some() {
            match mark {
                Some(slot) => for rank in &self.ranks { rank.bms_mark_copy(placement.slot, slot.0 as usize, len, false)?; },
                // A page boundary has no open rows to restore.
                None if len % PAGE_ROWS == 0 => {}
                None => return Err(format!("Hy4 BMS restore at {len} needs its open-page mark").into()),
            }
        }
        placement.len = len;
        Ok(())
    }

    fn copy_rows(
        &self,
        copy: cuteafd_engine::prefix::TailCopy,
    ) -> Result<(), cuteafd_engine::prefix::BoxError> {
        if self.parity {
            let Some(owner) = copy.owner else {
                return Err("Hy4 parity tail copy missing owner rank".into());
            };
            let rank = usize::from(owner);
            if rank >= self.ranks.len()
                || (copy.from as usize & 1) != rank
                || (copy.to as usize & 1) != rank
            {
                return Err(format!("Hy4 parity tail copy {copy:?} crosses GPUs").into());
            }
            self.ranks[rank].copy_page_rows(
                (copy.from >> 1) as usize,
                (copy.to >> 1) as usize,
                copy.rows,
            )?;
            return Ok(());
        }
        if copy.owner.is_some() {
            return Err("Hy4 whole-rank pages have no parity owner".into());
        }
        for rank in &self.ranks {
            rank.copy_page_rows(copy.from as usize, copy.to as usize, copy.rows)?;
        }
        Ok(())
    }

    fn drain(&self) -> Result<(), cuteafd_engine::prefix::BoxError> {
        for rank in &self.ranks {
            rank.drain()?;
        }
        Ok(())
    }

    fn page_device(&self, page: u32) -> Option<u8> {
        self.parity.then_some((page & 1) as u8)
    }

    fn page_segments(&self, page: u32) -> Vec<cuteafd_hostcache::copy::DeviceRange> {
        let mut out = Vec::new();
        if self.parity {
            let owner = (page & 1) as usize;
            let local = (page >> 1) as usize;
            let rank = &self.ranks[owner];
            for layer in 0..rank.kv_layers {
                if let Ok(b) = rank.dsa_kv_page(layer, local) {
                    out.push(crate::shared::prefix::cuda_copy::range(b));
                }
            }
            for full_idx in 0..rank.full_index_layers {
                if let Ok(b) = rank.dsa_index_page(full_idx, local) {
                    out.push(crate::shared::prefix::cuda_copy::range(b));
                }
            }
            return out;
        }
        for rank in &self.ranks {
            for layer in 0..rank.kv_layers {
                if let Ok(b) = rank.dsa_kv_page(layer, page as usize) {
                    out.push(crate::shared::prefix::cuda_copy::range(b));
                }
            }
            for full_idx in 0..rank.full_index_layers {
                if let Ok(b) = rank.dsa_index_page(full_idx, page as usize) {
                    out.push(crate::shared::prefix::cuda_copy::range(b));
                }
            }
        }
        out
    }

    fn mark_segments(
        &self,
        slot: cuteafd_engine::prefix::MarkSlot,
    ) -> Vec<cuteafd_hostcache::copy::DeviceRange> {
        self.ranks.iter().filter_map(|rank| rank.bms_mark(slot.0 as usize).ok())
            .map(|(mark, _)| crate::shared::prefix::cuda_copy::range(mark)).collect()
    }

    fn host_tail(&self) -> Vec<cuteafd_hostcache::copy::DeviceRange> {
        vec![cuteafd_hostcache::copy::DeviceRange {
            addr: self.ranks[0].host_tail.buffer.ptr as u64,
            bytes: 1,
        }]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::prefix::CudaCopyEngine;
    use cuteafd_engine::prefix::{After, PrefixCache, PrefixConfig, PrefixFamily, SnapshotKind};
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_hy4::families::hy4::execution::INDEX_PAGE_BYTES;
    use cuteafd_loader_hy4::{families::hy4::Hy4IndexerKind, families::hy4::IndexCacheSchedule};

    #[test]
    fn hy4_pages_only_prefix_cache_restores_and_copies_tails_byte_identically() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let device = Device {
            library: &library,
            id: 0,
        };
        let reader = Rc::new(Stream::new(device)?);
        let cfg = Hy4Config {
            vocab_size: 120_832,
            hidden: 6144,
            layers: 4,
            intermediate: 18_432,
            max_position: 1_048_576,
            rms_norm_eps: 1e-5,
            qa_kva_eps: 1e-6,
            hc_mult: 4,
            hc_eps: 1e-6,
            hc_magnitude: 2.0,
            heads: 64,
            q_lora_rank: 2048,
            kv_lora_rank: 512,
            qk_nope_dim: 192,
            qk_rope_dim: 64,
            v_head_dim: 256,
            rope_theta: 10_000_000.0,
            indexer_heads: 32,
            indexer_head_dim: 128,
            indexer_topk: 2048,
            index_cache: IndexCacheSchedule::from_kinds(vec![
                Hy4IndexerKind::Full,
                Hy4IndexerKind::Full,
                Hy4IndexerKind::Shared,
                Hy4IndexerKind::Shared,
            ])?,
            dense_layer: vec![true, false, false, false],
            experts: 256,
            topk: 8,
            moe_intermediate: 2048,
            shared_experts: 1,
            n_group: 1,
            topk_group: 1,
            norm_topk_prob: true,
            routed_scaling_factor: 2.827,
            swiglu_limit: 10.0,
            image_token_id: 120_120,
            video_token_id: 120_124,
            eos: vec![120_025],
        };
        let rank = Rc::new(Hy4CacheRank::new(vec![reader], &cfg, MlaKvLayout::Fp8, 8, 2, None)?);
        let family = Hy4Prefix::new(vec![rank.clone()], false)?;
        assert_eq!(family.layout().mark_bytes, 0);
        assert_eq!(rank.layout.index_page_bytes, INDEX_PAGE_BYTES);

        let mut cache = PrefixCache::<CudaCopyEngine<'_>>::new(
            family.layout(),
            PrefixConfig {
                entries: 4,
                mark_slots: 0,
                keep_logits: false,
                min_tokens: 1,
            },
            None,
        )?;

        // Write 75 tokens (1 full page + 11 partial rows) with distinct KV and split-plane index bytes.
        let tokens: Vec<u32> = (10..85).collect();
        let mut p0 = cache
            .admit(&family, &tokens, 128, false, |units| Hy4Placement::new(units, 0))?
            .placement;
        p0.len = tokens.len();
        let rec = MlaKvLayout::Fp8.record_bytes();
        for layer in 0..4 {
            for (lp, &phys) in p0.units.iter().enumerate() {
                let rows = if lp == 0 { PAGE_ROWS } else { 11 };
                let kv_data: Vec<u8> = (0..rows * rec)
                    .map(|i| ((layer * 37 + lp * 13 + i) & 0xff) as u8)
                    .collect();
                library.copy_h2d(slice_buf(rank.dsa_kv_page(layer, phys as usize)?, 0, kv_data.len())?, &kv_data)?;
            }
        }
        for full_idx in 0..2 {
            for (lp, &phys) in p0.units.iter().enumerate() {
                let rows = if lp == 0 { PAGE_ROWS } else { 11 };
                let k_data: Vec<u8> = (0..rows * 128)
                    .map(|i| ((full_idx * 53 + lp * 19 + i) & 0xff) as u8)
                    .collect();
                let s_data: Vec<u8> = (0..rows * 4)
                    .map(|i| ((full_idx * 71 + lp * 23 + i) & 0xff) as u8)
                    .collect();
                let page = rank.dsa_index_page(full_idx, phys as usize)?;
                library.copy_h2d(slice_buf(page, 0, k_data.len())?, &k_data)?;
                library.copy_h2d(slice_buf(page, INDEX_KEYS_PLANE_BYTES, s_data.len())?, &s_data)?;
            }
        }
        let expected = rank.dump_state(&p0, None)?;

        let captured = cache.capture(
            &family,
            SnapshotKind::Prompt,
            &tokens,
            &p0,
            After::from_logits(&[1.0, 0.0], true),
        )?;
        assert!(captured);

        // Restore into slot 1 with an extra diverging token while p0 stays pinned so the partial tail page COW-copies.
        let mut extended = tokens.clone();
        extended.push(999);
        let restored = cache.admit(&family, &extended, 128, false, |units| Hy4Placement::new(units, 1))?;
        assert_eq!(restored.resume, tokens.len());
        let p1 = restored.placement;
        assert_eq!(p1.units[0], p0.units[0], "full page must share zero-copy");
        assert_ne!(p1.units[1], p0.units[1], "partial tail page must COW-copy while source stays pinned");
        let actual = rank.dump_state(&p1, None)?;
        assert!(
            expected.diff(&actual).is_empty(),
            "restored state differs: {:?}",
            expected.diff(&actual)
        );
        // Verify 1-byte mutations in dsa_kv and both planes of dsa_index (keys and scales) are detected.
        let mut flip_kv = actual.clone();
        flip_kv.dsa_kv[0] ^= 1;
        assert!(expected.diff(&flip_kv).iter().any(|d| d.starts_with("dsa_kv:")));
        let mut flip_idx_key = actual.clone();
        flip_idx_key.dsa_index_keys[0] ^= 1;
        assert!(expected.diff(&flip_idx_key).iter().any(|d| d.starts_with("dsa_index_keys:")));
        let mut flip_idx_scale = actual.clone();
        *flip_idx_scale.dsa_index_scales.last_mut().unwrap() ^= 1;
        assert!(expected.diff(&flip_idx_scale).iter().any(|d| d.starts_with("dsa_index_scales:")));
        cache.release(&family, &p0.units)?;
        cache.release(&family, &p1.units)?;
        Ok(())
    }

    /// The four-layer Hy4 shape of these tests.
    fn tests_cfg() -> Result<Hy4Config> {
        Ok(Hy4Config {
            vocab_size: 120_832,
            hidden: 6144,
            layers: 4,
            intermediate: 18_432,
            max_position: 1_048_576,
            rms_norm_eps: 1e-5,
            qa_kva_eps: 1e-6,
            hc_mult: 4,
            hc_eps: 1e-6,
            hc_magnitude: 2.0,
            heads: 64,
            q_lora_rank: 2048,
            kv_lora_rank: 512,
            qk_nope_dim: 192,
            qk_rope_dim: 64,
            v_head_dim: 256,
            rope_theta: 10_000_000.0,
            indexer_heads: 32,
            indexer_head_dim: 128,
            indexer_topk: 2048,
            index_cache: IndexCacheSchedule::from_kinds(vec![
                Hy4IndexerKind::Full,
                Hy4IndexerKind::Full,
                Hy4IndexerKind::Shared,
                Hy4IndexerKind::Shared,
            ])?,
            dense_layer: vec![true, false, false, false],
            experts: 256,
            topk: 8,
            moe_intermediate: 2048,
            shared_experts: 1,
            n_group: 1,
            topk_group: 1,
            norm_topk_prob: true,
            routed_scaling_factor: 2.827,
            swiglu_limit: 10.0,
            image_token_id: 120_120,
            video_token_id: 120_124,
            eos: vec![120_025],
        })
    }

    /// BMS pages (RFC #402 C4, C6): a mark keeps its slot's staged open page with the rows past
    /// the frontier zeroed, a restore copies it back, the frontier is the open page's start and
    /// a COW tail copy carries the page's block headers. K1 launches keep no marks.
    #[test]
    fn hy4_bms_marks_keep_the_open_page_and_tails_carry_headers() -> Result<()> {
        use cuteafd_core::{BmsStaging, KV_BMS_MLA_CHANNELS};
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let reader = Rc::new(Stream::new(device)?);
        let cfg = tests_cfg()?;
        let layout = MlaKvLayout::I4m;
        let staging = BmsStaging::new(2, cfg.layers, KV_BMS_MLA_CHANNELS, 64)?;
        assert!(Hy4CacheRank::new(vec![reader.clone()], &cfg, layout, 8, 2, None).is_err(), "BMS pages need staging");
        assert!(Hy4CacheRank::new(vec![reader.clone()], &cfg, MlaKvLayout::I4, 8, 2, Some((staging, 2))).is_err());
        let rank = Rc::new(Hy4CacheRank::new(vec![reader], &cfg, layout, 8, 2, Some((staging, 2)))?);
        let family = Hy4Prefix::new(vec![rank.clone()], false)?;
        let segment = 4 * 64 * 512 * 2;
        assert_eq!((family.layout().mark_bytes, rank.mark_slots()), (segment, 2));
        assert_eq!(rank.layout.kv_page_bytes, 64 * 416 + 4 * 272);
        assert_eq!((family.write_frontier(75), family.write_frontier(128)), (64, 128));
        let mut cache = PrefixCache::<CudaCopyEngine<'_>>::new(family.layout(),
            PrefixConfig { entries: 4, mark_slots: 2, keep_logits: false, min_tokens: 1 }, None)?;

        let tokens: Vec<u32> = (10..85).collect();
        let mut p0 = cache.admit(&family, &tokens, 128, false, |units| Hy4Placement::new(units, 0))?.placement;
        p0.len = tokens.len();
        // Records of both pages, page 0's sealed headers and (to see them travel) page 1's.
        for layer in 0..cfg.layers {
            for &phys in &p0.units {
                let page = rank.dsa_kv_page(layer, phys as usize)?;
                let bytes: Vec<u8> = (0..page.bytes).map(|i| ((layer * 31 + phys as usize * 7 + i) % 251 + 1) as u8).collect();
                library.copy_h2d(page, &bytes)?;
            }
        }
        let (live, _) = crate::families::hy4_common::bms::BmsCache::bms_staging(&*rank).unwrap();
        let slot0: Vec<u8> = (0..segment).map(|i| (i % 253 + 1) as u8).collect();
        library.copy_h2d(slice_buf(live, 0, segment)?, &slot0)?;
        assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &p0, After::from_logits(&[1.0, 0.0], true))?);

        let mut extended = tokens.clone();
        extended.push(999);
        let restored = cache.admit(&family, &extended, 128, false, |units| Hy4Placement::new(units, 1))?;
        assert_eq!(restored.resume, tokens.len());
        let p1 = restored.placement;
        assert_eq!(p1.units[0], p0.units[0]);
        assert_ne!(p1.units[1], p0.units[1], "the open page is past the write frontier: copied");
        rank.drain()?;
        let read = |buffer: CuteafdDeviceBuffer| -> Result<Vec<u8>> {
            let mut out = vec![0u8; buffer.bytes];
            library.copy_d2h_quiescent(&mut out, buffer)?;
            Ok(out)
        };
        // Slot 1's staging: slot 0's 11 open rows per layer, the rest zero.
        let restored_rows = read(slice_buf(live, segment, segment)?)?;
        for layer in 0..cfg.layers {
            let base = layer * 64 * 1024;
            assert_eq!(restored_rows[base..base + 11 * 1024], slot0[base..base + 11 * 1024], "layer {layer}");
            assert!(restored_rows[base + 11 * 1024..base + 64 * 1024].iter().all(|&b| b == 0), "layer {layer}");
        }
        // The tail copy: 11 records and the whole header region, nothing else.
        for layer in 0..cfg.layers {
            let (src, dst) = (read(rank.dsa_kv_page(layer, p0.units[1] as usize)?)?, read(rank.dsa_kv_page(layer, p1.units[1] as usize)?)?);
            assert_eq!(dst[..11 * 416], src[..11 * 416]);
            assert_eq!(dst[64 * 416..], src[64 * 416..], "headers travel with the tail");
        }
        cache.release(&family, &p0.units)?;
        cache.release(&family, &p1.units)?;
        Ok(())
    }

    /// BMS marks through the host tier (#421): the rank registers its mark arena with the copy
    /// engine, so a capture stores pages and the staged open page on the host, and after the
    /// device copies are evicted and zeroed a restore brings back both byte-identically.
    #[test]
    fn hy4_bms_marks_round_trip_through_the_host_tier() -> Result<()> {
        use cuteafd_core::{BmsStaging, KV_BMS_MLA_CHANNELS};
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.configure_memory(&library, 0, 2 << 30)?;
        let device = Device { library: &library, id: 0 };
        let reader = Rc::new(Stream::new(device)?);
        let cfg = tests_cfg()?;
        let staging = BmsStaging::new(2, cfg.layers, KV_BMS_MLA_CHANNELS, 64)?;
        let rank = Rc::new(Hy4CacheRank::new(vec![reader], &cfg, MlaKvLayout::I4m, 8, 2, Some((staging, 2)))?);
        let family = Hy4Prefix::new(vec![rank.clone()], false)?;
        let layout = family.layout();
        let segment = layout.mark_bytes;
        let (marks, _) = rank.bms_mark(0)?;
        assert!(SnapshotOwner::snapshot_buffers(&*rank)?.iter()
            .any(|b| b.ptr as u64 <= marks.ptr as u64 && marks.ptr as u64 + marks.bytes as u64 <= b.ptr as u64 + b.bytes as u64),
            "the mark arena is registered with the copy engine");
        let copy = CudaCopyEngine::registered_retained(&library, vec![], family.snapshot_owners())?;
        let chunk = layout.mark_bytes.max(layout.page_bytes) as u64;
        let host = cuteafd_hostcache::config::Config { bytes: 8 * chunk, chunk_bytes: chunk, min_tokens: 1,
            max_tokens: 512, copy_budget_ns: 0, restore_budget_ns: 0, ..Default::default() };
        let mut cache = PrefixCache::new(layout,
            PrefixConfig { entries: 4, mark_slots: 2, keep_logits: false, min_tokens: 1 }, Some((host, copy)))?;

        let tokens: Vec<u32> = (10..85).collect();
        let mut p0 = cache.admit(&family, &tokens, 128, false, |units| Hy4Placement::new(units, 0))?.placement;
        p0.len = tokens.len();
        let mut pages = Vec::new();
        for layer in 0..cfg.layers {
            for &phys in &p0.units {
                let page = rank.dsa_kv_page(layer, phys as usize)?;
                let bytes: Vec<u8> = (0..page.bytes).map(|i| ((layer * 31 + phys as usize * 7 + i) % 251 + 1) as u8).collect();
                library.copy_h2d(page, &bytes)?;
                pages.push(bytes);
            }
        }
        let (live, _) = crate::families::hy4_common::bms::BmsCache::bms_staging(&*rank).unwrap();
        let slot0: Vec<u8> = (0..segment).map(|i| (i % 253 + 1) as u8).collect();
        library.copy_h2d(slice_buf(live, 0, segment)?, &slot0)?;
        library.copy_h2d(rank.host_tail.buffer, &vec![0x7c; rank.host_tail.buffer.bytes])?;
        assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &p0, After::from_logits(&[1.0, 0.0], true))?);
        rank.drain()?;
        cache.tick();
        let host_metrics = cache.stats().host.expect("host stats");
        assert_eq!(cache.stats().host_store_skips, 0);
        assert_eq!(host_metrics.stores_issued, 1);
        assert_eq!(host_metrics.stores_completed, 1);
        assert_eq!(host_metrics.stores_skipped, 0);
        assert!(host_metrics.bytes_used > 0);
        cache.release(&family, &p0.units)?;
        // Only the host copy survives: drop the device snapshot and zero every device byte.
        cache.clear(&family)?;
        assert_eq!(cache.pool().free(), layout.pages);
        for buffer in SnapshotOwner::snapshot_buffers(&*rank)? {
            library.cuda_zero_bytes(buffer, buffer.bytes)?;
        }
        library.cuda_zero_bytes(live, live.bytes)?;
        library.copy_h2d(rank.host_tail.buffer, &vec![0x9e; rank.host_tail.buffer.bytes])?;

        let mut extended = tokens.clone();
        extended.push(999);
        let restored = cache.admit(&family, &extended, 128, false, |units| Hy4Placement::new(units, 1))?;
        assert_eq!(restored.resume, tokens.len());
        assert_eq!(cache.stats().host_hits, 1);
        let p1 = restored.placement;
        rank.drain()?;
        let read = |buffer: CuteafdDeviceBuffer| -> Result<Vec<u8>> {
            let mut out = vec![0u8; buffer.bytes];
            library.copy_d2h_quiescent(&mut out, buffer)?;
            Ok(out)
        };
        // BMS mode stores/restores via mark_segments, never overwriting host_tail.
        assert!(read(rank.host_tail.buffer)?.iter().all(|&b| b == 0x9e));
        // The sealed first page comes back whole, and slot 1's staging holds slot 0's 11 open rows.
        for layer in 0..cfg.layers {
            assert_eq!(read(rank.dsa_kv_page(layer, p1.units[0] as usize)?)?, pages[layer * p0.units.len()], "layer {layer}");
        }
        let restored_rows = read(slice_buf(live, segment, segment)?)?;
        for layer in 0..cfg.layers {
            let base = layer * 64 * 1024;
            assert_eq!(restored_rows[base..base + 11 * 1024], slot0[base..base + 11 * 1024], "layer {layer}");
            assert!(restored_rows[base + 11 * 1024..base + 64 * 1024].iter().all(|&b| b == 0), "layer {layer}");
        }
        cache.release(&family, &p1.units)?;
        Ok(())
    }

    #[test]
    fn hy4_heads_integer_prefix_replicates_and_restores_both_ranks() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let cfg = tests_cfg()?;
        let rank = |id, format, pages| -> Result<_> {
            let stream = Rc::new(Stream::new(Device { library: &library, id })?);
            Ok(Rc::new(Hy4CacheRank::new(vec![stream], &cfg, format, pages, 2, None)?))
        };
        let format = MlaKvLayout::I4RopeI8;
        let first = rank(0, format, 8)?;
        assert!(Hy4Prefix::new(vec![first.clone(), rank(1, MlaKvLayout::I4, 8)?], false).is_err());
        assert!(Hy4Prefix::new(vec![first.clone(), rank(1, format, 4)?], false).is_err());
        let family = Hy4Prefix::new(vec![first, rank(1, format, 8)?], false)?;
        let parity = Hy4Prefix::new(vec![rank(0, format, 4)?, rank(1, format, 4)?], true)?;
        assert_ne!(family.record_format(), parity.record_format());
        assert_eq!(family.layout().page_bytes, 2 * parity.layout().page_bytes);
        assert_eq!(family.layout().pages, 8);
        let mut cache = PrefixCache::<CudaCopyEngine<'_>>::new(family.layout(),
            PrefixConfig { entries: 4, mark_slots: 0, keep_logits: false, min_tokens: 1 }, None)?;
        let mut tokens: Vec<u32> = (10..85).collect();
        let mut src = cache.admit(&family, &tokens, 128, false, |units| Hy4Placement::new(units, 0))?.placement;
        src.len = tokens.len();
        for (i, owner) in family.ranks.iter().enumerate() {
            for &page in &src.units {
                for layer in 0..cfg.layers {
                    let kv = owner.dsa_kv_page(layer, page as usize)?;
                    library.copy_h2d(kv, &vec![1 + (i * 16 + layer) as u8; kv.bytes])?;
                }
                for index in 0..owner.full_index_layers {
                    let idx = owner.dsa_index_page(index, page as usize)?;
                    library.copy_h2d(idx, &vec![41 + (i * 16 + index) as u8; idx.bytes])?;
                }
            }
        }
        assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &src, After::from_logits(&[1.0, 0.0], true))?);
        tokens.push(999);
        let hit = cache.admit(&family, &tokens, 128, false, |units| Hy4Placement::new(units, 1))?;
        assert_eq!(hit.resume, src.len);
        assert_eq!(hit.placement.units[0], src.units[0]);
        assert_ne!(hit.placement.units[1], src.units[1]);
        for owner in &family.ranks {
            let expected = owner.dump_state(&src, None)?;
            assert!(expected.diff(&owner.dump_state(&hit.placement, None)?).is_empty());
        }
        cache.release(&family, &src.units)?;
        cache.release(&family, &hit.placement.units)?;
        Ok(())
    }

    #[test]
    fn hy4_parity_prefix_cache_exact_restore_and_cow_tail() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let dev0 = Device { library: &library, id: 0 };
        let dev1 = Device { library: &library, id: 1 };
        let r0_stream = Rc::new(Stream::new(dev0)?);
        let r1_stream = Rc::new(Stream::new(dev1)?);
        let cfg = Hy4Config {
            vocab_size: 120_832,
            hidden: 6144,
            layers: 4,
            intermediate: 18_432,
            max_position: 262_144,
            rms_norm_eps: 1e-5,
            qa_kva_eps: 1e-6,
            hc_mult: 4,
            hc_eps: 1e-6,
            hc_magnitude: 2.0,
            q_lora_rank: 2048,
            kv_lora_rank: 512,
            qk_nope_dim: 192,
            qk_rope_dim: 64,
            v_head_dim: 256,
            heads: 64,
            rope_theta: 10_000_000.0,
            indexer_heads: 32,
            indexer_head_dim: 128,
            indexer_topk: 2048,
            index_cache: IndexCacheSchedule::from_kinds(vec![
                Hy4IndexerKind::Full,
                Hy4IndexerKind::Full,
                Hy4IndexerKind::Shared,
                Hy4IndexerKind::Shared,
            ])?,
            dense_layer: vec![true, false, false, false],
            experts: 256,
            topk: 8,
            moe_intermediate: 2048,
            shared_experts: 1,
            n_group: 1,
            topk_group: 1,
            norm_topk_prob: true,
            routed_scaling_factor: 2.827,
            swiglu_limit: 10.0,
            image_token_id: 120_120,
            video_token_id: 120_124,
            eos: vec![120_025],
        };
        let rank0 = Rc::new(Hy4CacheRank::new(vec![r0_stream], &cfg, MlaKvLayout::Fp8, 16, 2, None)?);
        let rank1 = Rc::new(Hy4CacheRank::new(vec![r1_stream], &cfg, MlaKvLayout::Fp8, 16, 2, None)?);
        let family = Hy4Prefix::new(vec![rank0.clone(), rank1.clone()], true)?;
        let layout = family.layout();
        assert_eq!(layout.page_rows, PAGE_ROWS);
        assert_eq!(layout.pages, 32);
        assert_eq!(layout.mark_bytes, 0);
        assert_eq!(layout.page_owners, cuteafd_engine::prefix::PageOwners::Parity);

        let mut cache: PrefixCache<CudaCopyEngine<'_>> = PrefixCache::new(
            layout,
            PrefixConfig { entries: 4, mark_slots: 0, keep_logits: false, min_tokens: 1 },
            None,
        )?;
        let scale_plane_bytes = INDEX_PAGE_BYTES - INDEX_KEYS_PLANE_BYTES;

        // Odd-parity tail (67 tokens -> logical page 1 on rank 1) and even-parity tail (131 tokens -> logical page 2 on rank 0).
        for (base, len) in [(100u32, 67usize), (500u32, 131usize)] {
            let tokens: Vec<u32> = (base..base + len as u32).collect();
            let mut src = cache
                .admit(&family, &tokens, len + 64, false, |units| Hy4Placement::new(units, 0))?
                .placement;
            src.len = len;
            for (j, &id) in src.units.iter().enumerate() {
                assert_eq!((id as usize) & 1, j & 1, "logical page {j} must match parity owner");
                let owner = (id as usize) & 1;
                let local = (id as usize) >> 1;
                let rank = if owner == 0 { &rank0 } else { &rank1 };
                for layer in 0..cfg.layers {
                    let kv = rank.dsa_kv_page(layer, local)?;
                    library.copy_h2d(kv, &vec![(id as u8).wrapping_add(layer as u8 * 17 + 0x31); kv.bytes])?;
                }
                for full_idx in 0..cfg.full_indexer_layers().len() {
                    let idx = rank.dsa_index_page(full_idx, local)?;
                    library.copy_h2d(slice_buf(idx, 0, INDEX_KEYS_PLANE_BYTES)?, &vec![(id as u8).wrapping_add(full_idx as u8 * 19 + 0x51); INDEX_KEYS_PLANE_BYTES])?;
                    library.copy_h2d(slice_buf(idx, INDEX_KEYS_PLANE_BYTES, scale_plane_bytes)?, &vec![(id as u8).wrapping_add(full_idx as u8 * 29 + 0x71); scale_plane_bytes])?;
                }
            }
            assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &src, After::from_logits(&[1.0, 0.0], true))?);

            let mut ext = tokens.clone();
            ext.push(9999);
            // Both GPUs gather this page, wherever it lives: an earlier gather must be over before the copy, and the
            // next prefill's first gather must see it (#1231). Without a host cache nothing else drains here.
            let owner = [&rank0, &rank1][(len / PAGE_ROWS) & 1];
            let mut restored = None;
            let missing = crate::shared::peer_split::order::recorded::unfenced(&fixture, &library,
                &[&rank0.readers[0], &rank1.readers[0]], owner.copies.streams(0).0, || {
                    restored = Some(cache.admit(&family, &ext, len + 64, false, |units| Hy4Placement::new(units, 1))?);
                    Ok(())
                })?;
            assert!(missing.is_empty(), "tail page of {len} rows on GPU {}: {missing:?}", owner.device.id);
            let restored = restored.expect("restored");
            assert_eq!(restored.resume, len);
            let p1 = restored.placement;
            let tail = len / PAGE_ROWS;
            assert_ne!(p1.units[tail], src.units[tail], "partial tail page must COW-copy while source stays pinned");
            assert_eq!((p1.units[tail] as usize) & 1, tail & 1, "COW tail page must keep parity owner");
            for (r_idx, rank) in [&rank0, &rank1].into_iter().enumerate() {
                let snap_src = rank.dump_state(&src, Some(r_idx))?;
                let snap_dst = rank.dump_state(&p1, Some(r_idx))?;
                assert!(snap_src.diff(&snap_dst).is_empty(), "rank {r_idx} len {len} diffs: {:?}", snap_src.diff(&snap_dst));
            }
            cache.release(&family, &src.units)?;
            cache.release(&family, &p1.units)?;
        }

        // Either card's cache may outlive the other and the prefix: it still drains against live readers, and the pairing
        // keeps nothing beyond it (#1231).
        let gone = Rc::downgrade(&rank1.readers[0]);
        drop((cache, family, rank1));
        assert!(gone.upgrade().is_some());
        rank0.drain()?;
        drop(rank0);
        assert!(gone.upgrade().is_none());
        Ok(())
    }

    /// Regression for `#1793`: non-BMS Hy4 (`mark_bytes == 0`) must provide a registered 1-byte
    /// `host_tail()` so `HostCache::parts_fit()` accepts stores instead of skipping 100% as
    /// `SkipReason::Malformed`. Exercises 1-GPU uniform, 2-GPU Heads, and 2-GPU ContextSplit
    /// (parity) round-trips through the real `PrefixCache` + `HostCache` + `CudaCopyEngine`.
    #[test]
    fn hy4_non_bms_host_prefix_cache_stores_and_restores_byte_identically() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        for gpu in 0..2 {
            fixture.configure_memory(&library, gpu, 2 << 30)?;
        }
        let cfg = tests_cfg()?;
        let scale_plane_bytes = INDEX_PAGE_BYTES - INDEX_KEYS_PLANE_BYTES;

        for (label, gpus, parity, len, format) in [
            ("1gpu-fp8-uniform", 1usize, false, 75usize, MlaKvLayout::Fp8),
            ("2gpu-fp8-heads", 2, false, 75, MlaKvLayout::Fp8),
            ("2gpu-i8-heads", 2, false, 75, MlaKvLayout::I8),
            ("2gpu-i8:i8-heads", 2, false, 75, MlaKvLayout::I8RopeI8),
            ("2gpu-i4-heads", 2, false, 75, MlaKvLayout::I4),
            ("2gpu-i4:i8-heads", 2, false, 75, MlaKvLayout::I4RopeI8),
            ("2gpu-fp8-context-parity-odd", 2, true, 67, MlaKvLayout::Fp8),
            ("2gpu-fp8-context-parity-even", 2, true, 131, MlaKvLayout::Fp8),
        ] {
            let mut ranks = Vec::with_capacity(gpus);
            for gpu in 0..gpus {
                let device = Device { library: &library, id: gpu as i32 };
                let reader = Rc::new(Stream::new(device)?);
                ranks.push(Rc::new(Hy4CacheRank::new(
                    vec![reader],
                    &cfg,
                    format,
                    8,
                    2,
                    None,
                )?));
            }
            let family = Hy4Prefix::new(ranks.clone(), parity)?;
            let layout = family.layout();
            assert_eq!(layout.mark_bytes, 0, "{label}: non-BMS Hy4 must have mark_bytes == 0");

            let tail = family.host_tail();
            assert_eq!(tail.len(), 1, "{label}: non-BMS host_tail must expose 1 range");
            assert_eq!(tail[0].bytes, 1, "{label}: non-BMS host_tail must be 1 byte");
            assert_eq!(tail[0].addr, ranks[0].host_tail.buffer.ptr as u64, "{label}");

            let kv_bufs: usize = family
                .kv_snapshot_owners()
                .iter()
                .map(|o| o.snapshot_buffers().unwrap().len())
                .sum();
            let all_bufs: usize = family
                .snapshot_owners()
                .iter()
                .map(|o| o.snapshot_buffers().unwrap().len())
                .sum();
            assert_eq!(kv_bufs, 2 * gpus, "{label}: kv_snapshot_owners must carry dsa_kv + dsa_index only");
            assert_eq!(all_bufs, 3 * gpus, "{label}: snapshot_owners must also include host_tail");

            let copy = CudaCopyEngine::registered_retained(&library, vec![], family.snapshot_owners())?;
            let chunk = (layout.page_bytes.max(1) as u64).next_multiple_of(4096);
            let host = cuteafd_hostcache::config::Config {
                bytes: 16 * chunk,
                chunk_bytes: chunk,
                min_tokens: 1,
                max_tokens: 512,
                copy_budget_ns: 0,
                restore_budget_ns: 0,
                ..Default::default()
            };
            let mut cache = PrefixCache::new(
                layout,
                PrefixConfig { entries: 4, mark_slots: 0, keep_logits: true, min_tokens: 1 },
                Some((host, copy)),
            )?;

            let tokens: Vec<u32> = (100..100 + len as u32).collect();
            let mut src = cache
                .admit(&family, &tokens, len + 64, false, |units| Hy4Placement::new(units, 0))?
                .placement;
            src.len = len;
            for (lp, &raw_id) in src.units.iter().enumerate() {
                let target_ranks: Vec<(usize, usize)> = if parity {
                    vec![((raw_id as usize) & 1, (raw_id as usize) >> 1)]
                } else {
                    (0..gpus).map(|r| (r, raw_id as usize)).collect()
                };
                for (r_idx, phys) in target_ranks {
                    let rank = &ranks[r_idx];
                    rank.device.run(|| {
                        for layer in 0..cfg.layers {
                            let kv = rank.dsa_kv_page(layer, phys)?;
                            let data: Vec<u8> = (0..kv.bytes)
                                .map(|i| ((r_idx * 41 + layer * 19 + lp * 11 + i) % 251 + 1) as u8)
                                .collect();
                            library.copy_h2d(kv, &data)?;
                        }
                        for full_idx in 0..rank.full_index_layers {
                            let idx = rank.dsa_index_page(full_idx, phys)?;
                            let k_data: Vec<u8> = (0..INDEX_KEYS_PLANE_BYTES)
                                .map(|i| ((r_idx * 53 + full_idx * 23 + lp * 7 + i) % 251 + 1) as u8)
                                .collect();
                            let s_data: Vec<u8> = (0..scale_plane_bytes)
                                .map(|i| ((r_idx * 67 + full_idx * 29 + lp * 13 + i) % 251 + 1) as u8)
                                .collect();
                            library.copy_h2d(slice_buf(idx, 0, INDEX_KEYS_PLANE_BYTES)?, &k_data)?;
                            library.copy_h2d(slice_buf(idx, INDEX_KEYS_PLANE_BYTES, scale_plane_bytes)?, &s_data)?;
                        }
                        Ok(())
                    })?;
                }
            }
            let expected: Vec<_> = ranks
                .iter()
                .enumerate()
                .map(|(r_idx, r)| r.dump_state(&src, parity.then_some(r_idx)))
                .collect::<Result<_>>()?;

            // Seed host_tail with a recognizable pattern before capture.
            ranks[0].device.run(|| {
                library.copy_h2d(ranks[0].host_tail.buffer, &vec![0x5a; HOST_TAIL_BYTES])
            })?;

            assert!(
                cache.capture(&family, SnapshotKind::Prompt, &tokens, &src, After::from_logits(&[1.0, 0.0], true))?,
                "{label}: capture must succeed"
            );
            for r in &ranks {
                r.drain()?;
            }
            cache.tick();
            let stats = cache.stats();
            let host_stats = stats.host.expect("host stats present");
            assert_eq!(stats.host_store_skips, 0, "{label}: host_store_skips must be 0");
            assert_eq!(host_stats.stores_issued, 1, "{label}: stores_issued must be 1");
            assert_eq!(host_stats.stores_completed, 1, "{label}: stores_completed must be 1");
            assert_eq!(host_stats.stores_skipped, 0, "{label}: stores_skipped must be 0");
            assert!(host_stats.bytes_used > 0, "{label}: host cache bytes_used must be > 0");

            // Drop all device snapshots and wipe every registered device buffer so ONLY host survives.
            cache.release(&family, &src.units)?;
            cache.clear(&family)?;
            assert_eq!(cache.pool().free(), layout.pages, "{label}");
            for r in &ranks {
                r.device.run(|| {
                    for buf in SnapshotOwner::snapshot_buffers(&**r)? {
                        library.cuda_zero_bytes(buf, buf.bytes)?;
                    }
                    Ok(())
                })?;
            }
            ranks[0].device.run(|| {
                library.copy_h2d(ranks[0].host_tail.buffer, &vec![0xb3; HOST_TAIL_BYTES])
            })?;

            let mut extended = tokens.clone();
            extended.push(999);
            let restored = cache.admit(&family, &extended, len + 64, false, |units| Hy4Placement::new(units, 1))?;
            assert_eq!(restored.resume, len, "{label}");
            assert!(restored.source.as_ref().is_some_and(|s| s.host), "{label}: must promote from host");
            assert_eq!(cache.stats().host_hits, 1, "{label}");
            assert_eq!(cache.stats().host_promotions, 1, "{label}");

            let p1 = restored.placement;
            for r in &ranks {
                r.drain()?;
            }
            for (r_idx, (r, exp)) in ranks.iter().zip(&expected).enumerate() {
                let actual = r.dump_state(&p1, parity.then_some(r_idx))?;
                assert!(
                    exp.diff(&actual).is_empty(),
                    "{label} rank {r_idx}: host-restored state differs: {:?}",
                    exp.diff(&actual)
                );
            }
            // Host restore only overwrites byte 0 of host_tail, leaving bytes 1.. untouched.
            let mut tail_bytes = vec![0u8; HOST_TAIL_BYTES];
            ranks[0].device.run(|| {
                library.copy_d2h_quiescent(&mut tail_bytes, ranks[0].host_tail.buffer)
            })?;
            assert_eq!(tail_bytes[0], 0x5a, "{label}: host_tail byte 0 round-trips");
            assert!(
                tail_bytes[1..].iter().all(|&b| b == 0xb3),
                "{label}: host_tail bytes 1.. must remain untouched"
            );

            cache.release(&family, &p1.units)?;
            cache.clear(&family)?;
        }
        Ok(())
    }
}
