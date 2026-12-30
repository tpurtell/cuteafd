//! Committed KV, compressed-indexer group cache, SWA-512 rings and exact prefix marks.
//!
//! Layout per coordinator GPU rank:
//! - `dsa_kv`: `[dsa_layers, pages, 64, record_bytes]` (RefPagePool COW physical pages)
//! - `dsa_index`: `[dsa_layers, pages, 16 * 132]` (RefPagePool COW physical pages, 4-token groups)
//! - `swa_rings`: `[swa_layers, sequences * swa_ring_rows, record_bytes]` (contiguous per layer so
//!   batched `mla_swa_decode`/`mla_swa_extend` attends all sequences in one launch via page offset)
//! - `pending_keys`: `[sequences, dsa_layers, 3, 128 * 4]` (incomplete `<4` token keys per DSA layer)
//! - `marks`: `[mark_slots, mark_bytes]` (exact SWA rings + pending keys; ~16.9 MiB/mark FP8)
use crate::shared::memory::device::{Allocation, Device, Stream};
use crate::shared::memory::receipts::Inventory;
use crate::shared::memory::{BmsOwner, Tag};
use crate::shared::prefix::cuda_copy::SnapshotOwner;
use crate::shared::prefix::{PrefixCopies, Reader};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_loader_hy4::families::hy4_flash::execution::CacheLayers;
use cuteafd_loader_hy4::{families::hy4_flash::execution::CacheLayout, families::hy4_flash::execution::PAGE_ROWS, families::hy4_flash::execution::SWA_RING_PAGES, families::hy4_flash::records::KvFormats, families::hy4_flash::Hy4FlashConfig};
use crate::families::hy4_common::bms::BmsCache;
use cuteafd_core::{BmsStaging, KV_BMS_MLA_CHANNELS};
use cuteafd_loader_hy4::families::hy4_bms::BmsOwners;
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;

/// Bytes per sequence per DSA layer reserved for `0..=3` pending incomplete indexer token keys.
pub const PENDING_KEY_SLOT_BYTES: usize = 3 * 128 * 4;

pub(super) use crate::families::hy4_common::weights::slice_buf;

/// Committed per-rank KV/index/SWA storage with fenced prefix capture/restore and COW tail copies.
pub struct Hy4CacheRank<'a> {
    copies: PrefixCopies<'a>,
    readers: Vec<Rc<Stream<'a>>>,
    pub device: Device<'a>,
    /// DSA pages store `formats.dsa`; the SWA rings and their marks `formats.swa`.
    pub formats: KvFormats,
    pub layout: CacheLayout,
    pub layers: CacheLayers,
    pub dsa_layers: usize,
    pub swa_layers: usize,
    pub pages: usize,
    pub sequences: usize,
    pub swa_ring_pages: usize,
    pub swa_ring_rows: usize,
    pub swa_ring: cuteafd_core::prefix::AppendRing,
    pub mark_slots: usize,
    pub mark_bytes_per_slot: usize,
    /// `[dsa_layers, pages, 64, record_bytes]`
    pub dsa_kv: Allocation<'a>,
    /// `[dsa_layers, pages, 16 * 132]`
    pub dsa_index: Allocation<'a>,
    /// `[swa_layers, sequences * swa_ring_rows, record_bytes]`
    pub swa_rings: Allocation<'a>,
    /// `[sequences, dsa_layers, 3 * 128 * 4]`
    pub pending_keys: Allocation<'a>,
    /// Optional prefix-mark storage (`mark_slots * mark_bytes_per_slot`).
    pub marks: Option<Allocation<'a>>,
    /// Per-sequence count of pending token keys (`0..=3`) per DSA layer.
    pub pending_counts: RefCell<Vec<Vec<usize>>>,
    /// A BMS launch's open-page staging `[sequences][dsa_layers][64][512]` BF16 (RFC #402 C4).
    pub bms_staging: Option<(Allocation<'a>, BmsStaging)>,
}

impl<'a> Hy4CacheRank<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        readers: Vec<Rc<Stream<'a>>>,
        cfg: &Hy4FlashConfig,
        resident_layers: &[usize],
        formats: KvFormats,
        pages: usize,
        sequences: usize,
        max_chunk_rows: usize,
        mark_slots: usize,
        decode_rows: usize,
    ) -> Result<Self> {
        Self::new_with_dmabuf(
            readers,
            cfg,
            resident_layers,
            formats,
            pages,
            sequences,
            max_chunk_rows,
            mark_slots,
            decode_rows,
            false,
        )
    }

    /// Allocates per-rank DSA KV, compressed-indexer, SWA-512 rings, and prefix marks. When
    /// `dmabuf` is `true` (strictly under `KV_TIER=spark|spark-ddr5`), allocates `dsa_kv` and
    /// `dsa_index` with `Allocation::dmabuf_exportable_exact_raw` (`+ DMABUF_AFFINE_OVERALLOC_BYTES`)
    /// so both pools are 4 KiB-aligned for GPUDirect RDMA while reconciling byte-for-byte with
    /// `Hy4Inputs::dmabuf_kv == true` (`other_bytes == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_dmabuf(
        readers: Vec<Rc<Stream<'a>>>,
        cfg: &Hy4FlashConfig,
        resident_layers: &[usize],
        formats: KvFormats,
        pages: usize,
        sequences: usize,
        max_chunk_rows: usize,
        mark_slots: usize,
        decode_rows: usize,
        dmabuf: bool,
    ) -> Result<Self> {
        let first = readers.first().context("Hy4-flash cache requires at least one reader stream")?;
        let device = first.device;
        ensure!(
            readers.iter().all(|s| s.device.id == device.id && std::ptr::eq(s.device.library, device.library)),
            "Hy4-flash cache reader devices differ"
        );
        ensure!(pages > 0 && sequences > 0, "Hy4-flash cache requires positive pages and sequences");
        let layers = CacheLayers::new(cfg, resident_layers)?;
        let (dsa_layers, swa_layers) = (layers.dsa.len(), layers.swa.len());
        let layout = CacheLayout::for_unit(cfg, formats.dsa, formats.swa, sequences, dsa_layers, swa_layers, max_chunk_rows)?;
        let swa_ring_pages = layout.swa_ring_pages;
        let swa_ring_rows = layout.swa_ring_rows;
        let swa_ring = cuteafd_core::prefix::AppendRing {
            window: cfg.sliding_window as u64,
            step: (swa_ring_rows - cfg.sliding_window) as u64,
            rows: swa_ring_rows as u64,
        };
        let swa_rings_bytes = layout.active_swa_ring_bytes;

        let dsa_kv_bytes = dsa_layers
            .checked_mul(pages)
            .and_then(|v| v.checked_mul(layout.dsa_kv_page_bytes))
            .context("Hy4-flash DSA KV pool overflow")?;
        let dsa_index_bytes = dsa_layers
            .checked_mul(pages)
            .and_then(|v| v.checked_mul(layout.dsa_index_page_bytes))
            .context("Hy4-flash DSA index pool overflow")?;
        let pending_bytes = sequences
            .checked_mul(dsa_layers)
            .and_then(|v| v.checked_mul(PENDING_KEY_SLOT_BYTES))
            .context("Hy4-flash DSA pending keys overflow")?;
        // Exact prefix mark retains only the visible `sliding_window` (512) SWA rows per SWA layer
        // plus `3` pending indexer token keys per DSA layer (~9.63 MiB FP8), matching `CacheLayout`.
        let mark_bytes_per_slot = layout.mark_bytes_per_slot;

        let (dsa_kv, dsa_index) = if dmabuf {
            let pad = cuteafd_core::remote_arena::DMABUF_AFFINE_OVERALLOC_BYTES;
            let kv_raw = dsa_kv_bytes
                .checked_add(pad)
                .context("Hy4-flash DSA KV dmabuf raw overflow")?;
            let idx_raw = dsa_index_bytes
                .checked_add(pad)
                .context("Hy4-flash DSA index dmabuf raw overflow")?;
            (
                Allocation::dmabuf_exportable_exact_raw(
                    device,
                    dsa_kv_bytes,
                    kv_raw,
                    Tag::kv("hy4_flash/dsa-kv"),
                )?,
                Allocation::dmabuf_exportable_exact_raw(
                    device,
                    dsa_index_bytes,
                    idx_raw,
                    Tag::kv("hy4_flash/dsa-index"),
                )?,
            )
        } else {
            (
                Allocation::new(device, dsa_kv_bytes, Tag::kv("hy4_flash/dsa-kv"))?,
                Allocation::new(device, dsa_index_bytes, Tag::kv("hy4_flash/dsa-index"))?,
            )
        };
        let swa_rings = Allocation::new(device, swa_rings_bytes, Tag::kv("hy4_flash/swa-rings"))?;
        let pending_keys = Allocation::new(device, pending_bytes, Tag::kv("hy4_flash/dsa-pending-keys"))?;
        // BMS pages on the DSA layers only: the SWA-512 rings keep their own record.
        let bms_staging = if formats.dsa.is_bms() {
            // One open page per request slot and DSA layer.
            let staging = BmsStaging::new(sequences, dsa_layers, KV_BMS_MLA_CHANNELS, decode_rows)?;
            let bytes = usize::try_from(staging.bytes()?)?;
            Some((Allocation::bms(device, BmsOwner::OpenPages, bytes, Tag::kv("hy4_flash/bms-staging"))?, staging))
        } else {
            None
        };
        let marks = if mark_slots > 0 {
            let bytes = mark_slots
                .checked_mul(mark_bytes_per_slot)
                .context("Hy4-flash prefix marks overflow")?;
            Some(Allocation::new(device, bytes, Tag::prefix("hy4_flash/prefix-marks"))?)
        } else {
            None
        };

        let copies = PrefixCopies::new(
            device.library,
            vec![readers
                .iter()
                .map(|s| Reader { device: s.device.id, stream: s.raw })
                .collect()],
        )?;

        let owner = Self {
            copies,
            readers,
            device,
            formats,
            layout,
            layers,
            dsa_layers,
            swa_layers,
            pages,
            sequences,
            swa_ring_pages,
            swa_ring_rows,
            swa_ring,
            mark_slots,
            mark_bytes_per_slot,
            dsa_kv,
            dsa_index,
            swa_rings,
            pending_keys,
            marks,
            pending_counts: RefCell::new(vec![vec![0; dsa_layers]; sequences]),
            bms_staging,
        };
        owner.zero_all()?;
        Ok(owner)
    }

    pub fn zero_all(&self) -> Result<()> {
        self.copies.ordered(0, |stream| {
            // SAFETY: all allocations live on `self.device` and readers are fenced on both sides.
            unsafe {
                self.device.library.cuda_zero_bytes_async(self.dsa_kv.buffer, self.dsa_kv.buffer.bytes, stream)?;
                self.device.library.cuda_zero_bytes_async(self.dsa_index.buffer, self.dsa_index.buffer.bytes, stream)?;
                self.device.library.cuda_zero_bytes_async(self.swa_rings.buffer, self.swa_rings.buffer.bytes, stream)?;
                self.device.library.cuda_zero_bytes_async(self.pending_keys.buffer, self.pending_keys.buffer.bytes, stream)?;
                if let Some((staging, _)) = &self.bms_staging {
                    self.device.library.cuda_zero_bytes_async(staging.buffer, staging.buffer.bytes, stream)?;
                }
            }
            Ok(())
        })?;
        for seq in self.pending_counts.borrow_mut().iter_mut() {
            seq.fill(0);
        }
        self.copies.drain()
    }

    pub fn reset_sequence(&self, seq: usize) -> Result<()> {
        ensure!(seq < self.sequences, "Hy4-flash sequence {seq} out of range");
        let mut ranges = Vec::with_capacity(self.swa_layers + 1);
        for swa_idx in 0..self.swa_layers {
            ranges.push(self.swa_ring(seq, swa_idx)?);
        }
        let pending_seq_bytes = self.dsa_layers * PENDING_KEY_SLOT_BYTES;
        ranges.push(slice_buf(self.pending_keys.buffer, seq * pending_seq_bytes, pending_seq_bytes)?);
        self.copies.ordered(0, |stream| {
            // SAFETY: fenced copy stream orders all arithmetic readers before zeroing this sequence's state.
            unsafe {
                for buf in &ranges {
                    self.device.library.cuda_zero_bytes_async(*buf, buf.bytes, stream)?;
                }
            }
            Ok(())
        })?;
        self.pending_counts.borrow_mut()[seq].fill(0);
        Ok(())
    }

    pub fn dsa_kv_layer(&self, dsa_idx: usize) -> Result<CuteafdDeviceBuffer> {
        ensure!(dsa_idx < self.dsa_layers, "DSA layer index {dsa_idx} out of range");
        let layer_bytes = self.pages * self.layout.dsa_kv_page_bytes;
        slice_buf(self.dsa_kv.buffer, dsa_idx * layer_bytes, layer_bytes)
    }

    pub fn dsa_kv_page(&self, dsa_idx: usize, page: usize) -> Result<CuteafdDeviceBuffer> {
        ensure!(page < self.pages, "DSA KV page {page} outside pool {}", self.pages);
        let layer = self.dsa_kv_layer(dsa_idx)?;
        slice_buf(layer, page * self.layout.dsa_kv_page_bytes, self.layout.dsa_kv_page_bytes)
    }

    pub fn dsa_index_layer(&self, dsa_idx: usize) -> Result<CuteafdDeviceBuffer> {
        ensure!(dsa_idx < self.dsa_layers, "DSA layer index {dsa_idx} out of range");
        let layer_bytes = self.pages * self.layout.dsa_index_page_bytes;
        slice_buf(self.dsa_index.buffer, dsa_idx * layer_bytes, layer_bytes)
    }

    pub fn dsa_index_page(&self, dsa_idx: usize, page: usize) -> Result<CuteafdDeviceBuffer> {
        ensure!(page < self.pages, "DSA index page {page} outside pool {}", self.pages);
        let layer = self.dsa_index_layer(dsa_idx)?;
        slice_buf(layer, page * self.layout.dsa_index_page_bytes, self.layout.dsa_index_page_bytes)
    }

    /// Contiguous `[sequences * swa_ring_rows, record_bytes]` bank for one SWA layer (batched attention).
    pub fn swa_layer_bank(&self, swa_idx: usize) -> Result<CuteafdDeviceBuffer> {
        ensure!(swa_idx < self.swa_layers, "SWA layer index {swa_idx} out of range");
        let layer_bytes = self.sequences * self.swa_ring_rows * self.formats.swa.record_bytes();
        slice_buf(self.swa_rings.buffer, swa_idx * layer_bytes, layer_bytes)
    }

    /// One sequence's `[swa_ring_rows, record_bytes]` ring slice inside `swa_layer_bank(swa_idx)`.
    pub fn swa_ring(&self, seq: usize, swa_idx: usize) -> Result<CuteafdDeviceBuffer> {
        ensure!(seq < self.sequences && swa_idx < self.swa_layers, "SWA ring ({seq}, {swa_idx}) out of range");
        let ring_bytes = self.swa_ring_rows * self.formats.swa.record_bytes();
        let bank = self.swa_layer_bank(swa_idx)?;
        slice_buf(bank, seq * ring_bytes, ring_bytes)
    }

    pub fn pending_key_slot(&self, seq: usize, dsa_idx: usize) -> Result<CuteafdDeviceBuffer> {
        ensure!(seq < self.sequences && dsa_idx < self.dsa_layers, "pending key ({seq}, {dsa_idx}) out of range");
        let seq_stride = self.dsa_layers * PENDING_KEY_SLOT_BYTES;
        slice_buf(self.pending_keys.buffer, seq * seq_stride + dsa_idx * PENDING_KEY_SLOT_BYTES, PENDING_KEY_SLOT_BYTES)
    }

    pub fn mark(&self, slot: usize) -> Result<CuteafdDeviceBuffer> {
        ensure!(slot < self.mark_slots, "Hy4-flash mark slot {slot} outside arena {}", self.mark_slots);
        let arena = self.marks.as_ref().context("Hy4-flash prefix mark arena absent")?;
        slice_buf(arena.buffer, slot * self.mark_bytes_per_slot, self.mark_bytes_per_slot)
    }

    /// `bms_live`: the open page's rows a capture keeps (`len`, or fewer on a ContextSplit rank
    /// that does not own the open page, [`crate::shared::bms_kernels::rank_mark_live_len`]).
    fn state_copy(&self, seq: usize, mark_slot: usize, len: usize, bms_live: usize, capture: bool) -> Result<()> {
        let mark = self.mark(mark_slot)?;
        let rec = self.formats.swa.record_bytes();
        let swa_mark_layer_bytes = (self.swa_ring.window as usize) * rec;
        let runs = self.swa_ring.visible(len as u64);
        let mut copies = Vec::with_capacity(self.swa_layers * runs.len() + 1);
        for swa_idx in 0..self.swa_layers {
            let live_ring = self.swa_ring(seq, swa_idx)?;
            let mark_layer_base = swa_idx * swa_mark_layer_bytes;
            for run in &runs {
                let bytes = (run.rows as usize) * rec;
                let live = slice_buf(live_ring, (run.slot as usize) * rec, bytes)?;
                let saved = slice_buf(mark, mark_layer_base + (run.offset as usize) * rec, bytes)?;
                copies.push(if capture { (0, saved, live) } else { (0, live, saved) });
            }
        }
        let pending_offset = self.swa_layers * swa_mark_layer_bytes;
        let pending_bytes = self.dsa_layers * PENDING_KEY_SLOT_BYTES;
        let live_pending = slice_buf(self.pending_keys.buffer, seq * pending_bytes, pending_bytes)?;
        let saved_pending = slice_buf(mark, pending_offset, pending_bytes)?;
        copies.push(if capture { (0, saved_pending, live_pending) } else { (0, live_pending, saved_pending) });
        // BMS: the open page's staged rows of every DSA layer, fixed width (RFC #402 C6). A capture
        // zero-fills the rows past the committed ones, so one prefix always gives one mark.
        let mut stale = Vec::new();
        if let (Some((staging, layout)), Some((segment, offset))) = (&self.bms_staging, self.layout.bms_marks) {
            let bytes = layout.slot_bytes()?;
            ensure!(bytes == segment.bytes(), "Hy4-flash BMS mark segment differs from the staging slot");
            let live = slice_buf(staging.buffer, seq * bytes, bytes)?;
            let saved = slice_buf(mark, offset, bytes)?;
            copies.push(if capture { (0, saved, live) } else { (0, live, saved) });
            if capture {
                stale = segment.stale(bms_live).map(|range| slice_buf(saved, range.start, range.len())).collect::<Result<_>>()?;
            }
        }
        // SAFETY: disjoint active/mark regions fenced across all registered readers.
        unsafe { self.copies.copy_d2d(&copies)? };
        if stale.is_empty() { return Ok(()); }
        self.copies.ordered(0, |stream| {
            // SAFETY: the stale rows belong to this mark slot, ordered after its capture copy.
            unsafe {
                for range in &stale { self.device.library.cuda_zero_bytes_async(*range, range.bytes, stream)?; }
            }
            Ok(())
        })
    }

    pub fn capture(&self, seq: usize, mark_slot: usize, len: usize) -> Result<()> {
        self.state_copy(seq, mark_slot, len, len, true)
    }

    /// [`Self::capture`] on ContextSplit rank `rank` of a parity launch (#483).
    pub fn capture_rank(&self, seq: usize, mark_slot: usize, len: usize, rank: usize, parity: bool) -> Result<()> {
        let live = crate::shared::bms_kernels::rank_mark_live_len(len, rank, parity);
        self.state_copy(seq, mark_slot, len, live, true)
    }

    pub fn restore(&self, mark_slot: usize, seq: usize, len: usize) -> Result<()> {
        self.state_copy(seq, mark_slot, len, len, false)?;
        self.pending_counts.borrow_mut()[seq].fill(len % 4);
        Ok(())
    }

    /// Exact COW partial-page copy: copies `rows` KV rows and `rows / 4` complete indexer groups across resident DSA layers.
    pub fn copy_page_rows(&self, from: usize, to: usize, rows: usize) -> Result<()> {
        ensure!(from != to && (1..=PAGE_ROWS).contains(&rows), "Hy4-flash page tail copy aliases or exceeds page");
        let kv_bytes = rows * self.formats.dsa.record_bytes();
        let idx_groups = rows / 4;
        let idx_bytes = idx_groups * (self.layout.dsa_index_page_bytes / (PAGE_ROWS / 4));
        // BMS pages: the block headers after the 64 records travel with the rows (RFC #402 C4).
        let records = PAGE_ROWS * self.formats.dsa.record_bytes();
        let headers = self.layout.dsa_kv_page_bytes - records;
        let mut copies = Vec::with_capacity(self.dsa_layers * 3);
        for dsa_idx in 0..self.dsa_layers {
            let src_kv = slice_buf(self.dsa_kv_page(dsa_idx, from)?, 0, kv_bytes)?;
            let dst_kv = slice_buf(self.dsa_kv_page(dsa_idx, to)?, 0, kv_bytes)?;
            copies.push((0, dst_kv, src_kv));
            if headers > 0 {
                let src = slice_buf(self.dsa_kv_page(dsa_idx, from)?, records, headers)?;
                let dst = slice_buf(self.dsa_kv_page(dsa_idx, to)?, records, headers)?;
                copies.push((0, dst, src));
            }
            if idx_bytes > 0 {
                let src_idx = slice_buf(self.dsa_index_page(dsa_idx, from)?, 0, idx_bytes)?;
                let dst_idx = slice_buf(self.dsa_index_page(dsa_idx, to)?, 0, idx_bytes)?;
                copies.push((0, dst_idx, src_idx));
            }
        }
        // SAFETY: `from != to` guarantees disjoint pages; `PrefixCopies` fences all readers.
        unsafe { self.copies.copy_d2d(&copies) }
    }

    pub fn drain(&self) -> Result<()> {
        self.copies.drain()
    }

    pub fn page_bytes_total(&self) -> usize {
        self.dsa_layers * (self.layout.dsa_kv_page_bytes + self.layout.dsa_index_page_bytes)
    }

    pub fn inventory(&self, inventory: &mut Inventory<'_>) -> Result<()> {
        let location = inventory.location(self.device.id)?;
        let cuteafd_loader_placement::placement::planner::Device::Coordinator(gpu) = location.device else {
            anyhow::bail!("Hy4-flash cache is not coordinator-owned");
        };
        self.dsa_kv.inventory(inventory, &format!("hy4_flash.cache.{gpu}.dsa_kv"))?;
        self.dsa_index.inventory(inventory, &format!("hy4_flash.cache.{gpu}.dsa_index"))?;
        self.swa_rings.inventory(inventory, &format!("hy4_flash.cache.{gpu}.swa_rings"))?;
        self.pending_keys.inventory(inventory, &format!("hy4_flash.cache.{gpu}.pending_keys"))?;
        if let Some(marks) = &self.marks {
            marks.inventory(inventory, &format!("hy4_flash.cache.{gpu}.marks"))?;
        }
        if let Some((staging, _)) = &self.bms_staging {
            staging.inventory(inventory, &BmsOwners::staging_id("hy4_flash", usize::from(gpu)))?;
        }
        self.copies.allocation_receipts(inventory, &format!("hy4_flash.cache.{gpu}.copies"))
    }

    pub const fn page_rows() -> usize {
        PAGE_ROWS
    }

    pub const fn swa_ring_pages() -> usize {
        SWA_RING_PAGES
    }

    /// Read back every committed causal state byte for `placement` on this rank for exact-restore verification.
    /// Under ContextSplit (`parity_rank = Some(rank)`), reads back only logical pages owned by `rank`.
    pub fn dump_state(&self, placement: &Hy4Placement, parity_rank: Option<usize>) -> Result<Hy4RankStateSnapshot> {
        self.drain()?;
        for reader in &self.readers {
            reader.drain()?;
        }
        let rec = self.formats.dsa.record_bytes();
        let swa_rec = self.formats.swa.record_bytes();
        let len = placement.len;
        let idx_group_bytes = self.layout.dsa_index_page_bytes / (PAGE_ROWS / 4);

        let owned_rows = match parity_rank {
            Some(rank) => crate::shared::peer_split::context::shard_rows(len, PAGE_ROWS, rank),
            None => len,
        };
        let owned_groups = match parity_rank {
            Some(rank) => crate::shared::peer_split::context::shard_rows(len / 4, PAGE_ROWS / 4, rank),
            None => len / 4,
        };
        let mut dsa_kv = vec![0u8; self.dsa_layers * owned_rows * rec];
        let mut dsa_index = vec![0u8; self.dsa_layers * owned_groups * idx_group_bytes];
        let pending_n = len % 4;
        let pending_tok_bytes = pending_n * 128 * 2;
        let mut pending_keys = vec![0u8; self.dsa_layers * pending_tok_bytes];
        let vis_start = len.saturating_sub(self.swa_ring.window as usize);
        let vis_rows = len - vis_start;
        let mut swa_visible = vec![0u8; self.swa_layers * vis_rows * swa_rec];

        self.device.run(|| {
            for d in 0..self.dsa_layers {
                let mut row_cursor = 0usize;
                let mut out_row_cursor = 0usize;
                let mut out_group_cursor = 0usize;
                let mut page_idx = 0usize;
                while row_cursor < len {
                    let take = (len - row_cursor).min(PAGE_ROWS);
                    let take_groups = take / 4;
                    let include = parity_rank.is_none_or(|rank| crate::shared::peer_split::context::page_owner(page_idx) == rank);
                    if include {
                        let raw_id = placement.units[page_idx] as usize;
                        let phys = if let Some(rank) = parity_rank {
                            ensure!(raw_id & 1 == rank, "parity dump_state page {page_idx} id {raw_id} != rank {rank}");
                            raw_id >> 1
                        } else {
                            raw_id
                        };
                        let kv_buf = slice_buf(self.dsa_kv_page(d, phys)?, 0, take * rec)?;
                        let dst_off = (d * owned_rows + out_row_cursor) * rec;
                        self.copies.copy_d2h(0, &mut dsa_kv[dst_off..dst_off + take * rec], kv_buf)?;
                        if take_groups > 0 {
                            let idx_buf = slice_buf(self.dsa_index_page(d, phys)?, 0, take_groups * idx_group_bytes)?;
                            let g_off = (d * owned_groups + out_group_cursor) * idx_group_bytes;
                            self.copies.copy_d2h(
                                0,
                                &mut dsa_index[g_off..g_off + take_groups * idx_group_bytes],
                                idx_buf,
                            )?;
                        }
                        out_row_cursor += take;
                        out_group_cursor += take_groups;
                    }
                    row_cursor += take;
                    page_idx += 1;
                }
                if pending_tok_bytes > 0 {
                    let p_buf = slice_buf(self.pending_key_slot(placement.slot, d)?, 0, pending_tok_bytes)?;
                    let p_off = d * pending_tok_bytes;
                    self.copies.copy_d2h(0, &mut pending_keys[p_off..p_off + pending_tok_bytes], p_buf)?;
                }
            }
            let runs = self.swa_ring.visible(len as u64);
            for s in 0..self.swa_layers {
                let ring = self.swa_ring(placement.slot, s)?;
                for run in &runs {
                    let bytes = (run.rows as usize) * swa_rec;
                    let src = slice_buf(ring, (run.slot as usize) * swa_rec, bytes)?;
                    let dst_off = (s * vis_rows + run.offset as usize) * swa_rec;
                    self.copies.copy_d2h(0, &mut swa_visible[dst_off..dst_off + bytes], src)?;
                }
            }
            Ok(())
        })?;

        Ok(Hy4RankStateSnapshot {
            len,
            dsa_kv,
            dsa_index,
            pending_keys,
            pending_counts: self.pending_counts.borrow()[placement.slot].clone(),
            swa_visible,
            engram_tail: placement.engram_tail,
        })
    }
}

/// Complete committed causal state read back from one coordinator GPU rank for byte-exact restore checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hy4RankStateSnapshot {
    pub len: usize,
    pub dsa_kv: Vec<u8>,
    pub dsa_index: Vec<u8>,
    pub pending_keys: Vec<u8>,
    pub pending_counts: Vec<usize>,
    pub swa_visible: Vec<u8>,
    pub engram_tail: [u32; 2],
}

impl Hy4RankStateSnapshot {
    pub fn total_bytes(&self) -> usize {
        self.dsa_kv.len() + self.dsa_index.len() + self.pending_keys.len() + self.swa_visible.len()
    }

    pub fn diff(&self, other: &Self) -> Vec<String> {
        let mut diffs = Vec::new();
        if self.len != other.len {
            diffs.push(format!("len: {} != {}", self.len, other.len));
        }
        if self.engram_tail != other.engram_tail {
            diffs.push(format!("engram_tail: {:?} != {:?}", self.engram_tail, other.engram_tail));
        }
        if self.pending_counts != other.pending_counts {
            diffs.push(format!("pending_counts: {:?} != {:?}", self.pending_counts, other.pending_counts));
        }
        for (name, a, b) in [
            ("dsa_kv", &self.dsa_kv, &other.dsa_kv),
            ("dsa_index", &self.dsa_index, &other.dsa_index),
            ("pending_keys", &self.pending_keys, &other.pending_keys),
            ("swa_visible", &self.swa_visible, &other.swa_visible),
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

impl BmsCache for Hy4CacheRank<'_> {
    /// BMS layers are the DSA layers in order; each bank is `[pages, page stride]`.
    fn bms_bank(&self, layer: usize) -> Result<CuteafdDeviceBuffer> { self.dsa_kv_layer(layer) }

    fn bms_staging(&self) -> Option<(CuteafdDeviceBuffer, BmsStaging)> {
        self.bms_staging.as_ref().map(|(allocation, staging)| (allocation.buffer, *staging))
    }
}

impl SnapshotOwner for Hy4CacheRank<'_> {
    fn snapshot_buffers(&self) -> Result<Vec<CuteafdDeviceBuffer>> {
        let mut out = vec![self.dsa_kv.buffer, self.dsa_index.buffer];
        if let Some(marks) = &self.marks {
            out.push(marks.buffer);
        }
        Ok(out)
    }
}

/// Exportable KV + compressed-indexer buffers only (exported via GPUDirect RDMA dma-buf under
/// `KV_TIER=spark|spark-ddr5`, excluding the non-dmabuf positional mark arena).
struct Hy4KvSnapshotOwner<'a>(Rc<Hy4CacheRank<'a>>);

impl SnapshotOwner for Hy4KvSnapshotOwner<'_> {
    fn snapshot_buffers(&self) -> Result<Vec<CuteafdDeviceBuffer>> {
        Ok(vec![self.0.dsa_kv.buffer, self.0.dsa_index.buffer])
    }
}

/// Positional mark arena buffer only (registered into `mark_host_ddr5` under `KV_TIER=spark`).
struct Hy4MarkSnapshotOwner<'a>(Rc<Hy4CacheRank<'a>>);

impl SnapshotOwner for Hy4MarkSnapshotOwner<'_> {
    fn snapshot_buffers(&self) -> Result<Vec<CuteafdDeviceBuffer>> {
        Ok(self.0.marks.as_ref().into_iter().map(|m| m.buffer).collect())
    }
}

/// Logical COW pages, active slot, causal frontier and Engram rolling tail for one Hy4-flash sequence.
#[derive(Clone, Debug)]
pub struct Hy4Placement {
    pub units: Vec<u32>,
    pub slot: usize,
    pub len: usize,
    pub state_len: usize,
    /// Last 2 committed token IDs (`[t_{len-2}, t_{len-1}]`, left-padded with `engram_pad_id`)
    /// so Engram 3-gram hashing resumes byte-identically from any prefix mark or decode step.
    pub engram_tail: [u32; 2],
    /// Interleaved M-RoPE coordinates; text-only requests keep equal axes.
    pub rope: std::sync::Arc<cuteafd_loader_io::media::vision_contracts::hy4_flash::RopePositions>,
    /// Image spans and their cached features, injected into prompt rows.
    pub media: Option<std::sync::Arc<cuteafd_engine::media::RequestMedia>>,
}

impl Hy4Placement {
    pub fn new(units: Vec<u32>, slot: usize, pad_id: u32) -> Self {
        Self {
            units,
            slot,
            len: 0,
            state_len: 0,
            engram_tail: [pad_id, pad_id],
            rope: Default::default(),
            media: None,
        }
    }

    /// Rope coordinates of a sequence row (prompt, decode, verify or draft).
    pub fn rope_at(&self, row: usize) -> anyhow::Result<[i64; 3]> {
        self.rope.at(row)
    }

    pub fn set_engram_tail_from_prefix(&mut self, prefix: &[u32], pad_id: u32) {
        self.engram_tail = match prefix.len() {
            0 => [pad_id, pad_id],
            1 => [pad_id, prefix[0]],
            n => [prefix[n - 2], prefix[n - 1]],
        };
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
        self.media.as_ref().map_or(&[], |media| media.spans())
    }
}

/// Exact prefix-cache adapter across 1 or 2 Hy4-flash coordinator ranks.
/// When `parity` is true (2-GPU ContextSplit), logical page `j` lives on GPU `j & 1`
/// at local physical page `id >> 1` using `RefPagePool::parity(2 * local_pages, 64, 0)`.
#[derive(Clone)]
pub struct Hy4Prefix<'a> {
    ranks: Vec<Rc<Hy4CacheRank<'a>>>,
    pad_id: u32,
    parity: bool,
    engram_source: Option<[u8; 32]>,
    identity: cuteafd_core::PrefixIdentity,
}

impl<'a> Hy4Prefix<'a> {
    /// Rank `rank`'s prefix copy stream.
    #[cfg(test)]
    pub(super) fn copy_stream(&self, rank: usize) -> *mut std::ffi::c_void { self.ranks[rank].copies.streams(0).0 }

    pub fn new(ranks: Vec<Rc<Hy4CacheRank<'a>>>, pad_id: u32, parity: bool) -> Result<Self> {
        ensure!(!ranks.is_empty(), "Hy4Prefix requires at least one rank");
        ensure!(!parity || ranks.len() == 2, "Hy4Prefix parity pool requires two coordinator ranks");
        if parity {
            ensure!(
                ranks[0].pages == ranks[1].pages,
                "Hy4Prefix parity ranks must have equal local page capacities ({} != {})",
                ranks[0].pages,
                ranks[1].pages
            );
            PrefixCopies::pair([(&ranks[0].copies, 0, &ranks[0].readers), (&ranks[1].copies, 0, &ranks[1].readers)])?;
        }
        // Heads historically uses KvSplit::layers(2) for its replicated records.
        // Keep that key and bind only disjoint layouts to their ordered cache planes.
        let mut identity = prefix_identity(ranks[0].formats, ranks.len(), parity);
        let first = &ranks[0].layers;
        if !parity && ranks.iter().skip(1).any(|r| r.layers.dsa != first.dsa || r.layers.swa != first.swa) {
            let mut geometry = Vec::new();
            for rank in &ranks {
                for plane in [&rank.layers.dsa, &rank.layers.swa] {
                    geometry.push(plane.len() as u64);
                    geometry.extend(plane.iter().map(|&layer| layer as u64));
                }
            }
            identity = identity.with_geometry(&geometry);
        }
        let built = Self { ranks, pad_id, parity, identity, engram_source: None };
        let layout = cuteafd_engine::prefix::PrefixFamily::layout(&built);
        for rank in &built.ranks { rank.copies.check_layout(&layout)?; }
        Ok(built)
    }

    /// Name the second checkpoint (its companion digest) whose Engram tables shaped the cached states.
    pub fn with_engram_source(mut self, digest: Option<[u8; 32]>) -> Self {
        self.engram_source = digest;
        self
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

    /// Positional mark arena buffers only (registered into `mark_host_ddr5` under `KV_TIER=spark`).
    pub fn mark_snapshot_owners(&self) -> Vec<Rc<dyn SnapshotOwner + 'a>> {
        self.ranks
            .iter()
            .map(|r| Rc::new(Hy4MarkSnapshotOwner(r.clone())) as Rc<dyn SnapshotOwner>)
            .collect()
    }

    /// DSA KV record format of this prefix cache.
    pub fn kv_format(&self) -> cuteafd_core::MlaKvLayout {
        self.ranks[0].formats.dsa
    }

    fn validate(&self, placement: &Hy4Placement, len: usize) -> Result<()> {
        let r0 = &self.ranks[0];
        ensure!(
            placement.slot < r0.sequences && len.div_ceil(PAGE_ROWS) <= placement.units.len(),
            "Hy4-flash prefix placement outside admitted state/pages"
        );
        if self.parity {
            for (j, &id) in placement.units.iter().enumerate() {
                let owner = crate::shared::peer_split::context::page_owner(j);
                let local = (id as usize) >> 1;
                ensure!(
                    (id as usize) & 1 == owner && local < self.ranks[owner].pages,
                    "Hy4-flash parity page {j} id {id} outside owner {owner} pool {}",
                    self.ranks[owner].pages
                );
            }
        } else {
            ensure!(
                placement.units.iter().all(|&p| (p as usize) < r0.pages),
                "Hy4-flash prefix placement outside admitted pages"
            );
        }
        ensure!(
            placement.units.iter().copied().collect::<BTreeSet<_>>().len() == placement.units.len(),
            "Hy4-flash prefix placement aliases physical pages"
        );
        Ok(())
    }
}

/// Snapshots of one DSA and SWA record pair restore only under the same pair.
fn prefix_identity(formats: KvFormats, ranks: usize, parity: bool) -> cuteafd_core::PrefixIdentity {
    use cuteafd_core::{KvRecords, KvSplit, PrefixIdentity};
    PrefixIdentity::new("hy4_flash_swa_rings_v1", KvRecords::mla(formats.dsa))
        .with_swa(KvRecords::mla(formats.swa))
        .with_split(if parity { KvSplit::Tokens { ranks } } else { KvSplit::layers(ranks) })
}

impl cuteafd_engine::prefix::PrefixFamily for Hy4Prefix<'_> {
    type Placement = Hy4Placement;

    /// Hy4-flash's 512 + 64 MLA records, its SWA-512 rings in the marks, layer-split or
    /// parity-split.
    fn record_format(&self) -> cuteafd_core::PrefixIdentity {
        self.identity.with_companion(self.engram_source)
    }

    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        let layout = self.layout();
        if layout.mark_bytes == 0 {
            return cuteafd_engine::prefix::FamilyKvTierSpec::unsupported(
                "hy4_flash",
                cuteafd_engine::prefix::KvTierPageKind::MlaHybridWithMarks,
                true,
                false,
                self.parity,
                layout.draft_bytes > 0 || layout.draft_page_bytes > 0,
                "Hy4-flash KV tiering requires positive positional mark storage (mark_bytes > 0) (#1521)",
            );
        }
        if layout.draft_bytes > 0 || layout.draft_page_bytes > 0 {
            return cuteafd_engine::prefix::FamilyKvTierSpec::unsupported(
                "hy4_flash",
                cuteafd_engine::prefix::KvTierPageKind::MlaHybridWithMarks,
                true,
                true,
                self.parity,
                true,
                "Hy4-flash KV tiering does not support stateful draft rings/pages (#1521)",
            );
        }
        cuteafd_engine::prefix::FamilyKvTierSpec::supported_with_marks_spark_and_host_ddr5(
            "hy4_flash",
            cuteafd_engine::prefix::KvTierPageKind::MlaHybridWithMarks,
            PAGE_ROWS as u16,
            self.parity,
            false,
        )
    }

    fn layout(&self) -> cuteafd_engine::prefix::FamilyLayout {
        use cuteafd_engine::prefix::{FamilyLayout, MarkStore, PageOwners, ReuseRule};
        FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::of(self.ranks[0].formats.dsa.is_bms(), true),
            page_rows: PAGE_ROWS,
            pages: if self.parity { self.ranks[0].pages * 2 } else { self.ranks[0].pages },
            page_bytes: if self.parity {
                self.ranks[0].page_bytes_total()
            } else {
                self.ranks.iter().map(|r| r.page_bytes_total()).sum()
            },
            mark_bytes: self.ranks.iter().map(|r| r.mark_bytes_per_slot).sum(),
            draft_bytes: 0,
            rule: ReuseRule::EXACT,
            mark_store: MarkStore::Arena,
            page_owners: if self.parity { PageOwners::Parity } else { PageOwners::Uniform }, draft_page_bytes: 0,
        }
    }

    fn pages<'p>(&self, placement: &'p Hy4Placement) -> &'p [u32] {
        &placement.units
    }

    fn bind(&self, placement: &mut Hy4Placement) -> Result<(), cuteafd_engine::prefix::BoxError> {
        self.validate(placement, placement.len)?;
        for rank in &self.ranks {
            rank.reset_sequence(placement.slot)?;
        }
        placement.state_len = 0;
        placement.engram_tail = [self.pad_id, self.pad_id];
        Ok(())
    }

    fn discard(&self, placement: &mut Hy4Placement) -> Result<(), cuteafd_engine::prefix::BoxError> {
        for rank in &self.ranks {
            rank.reset_sequence(placement.slot)?;
        }
        placement.state_len = 0;
        placement.engram_tail = [self.pad_id, self.pad_id];
        Ok(())
    }

    fn extend_pages(&self, placement: &mut Hy4Placement, pages: &[u32]) -> Result<(), cuteafd_engine::prefix::BoxError> {
        let mut extended = placement.clone();
        extended.units.extend_from_slice(pages);
        self.validate(&extended, extended.len)?;
        placement.units = extended.units;
        Ok(())
    }

    fn commit_point(&self, placement: &Hy4Placement) -> usize {
        placement.len.min(placement.state_len)
    }

    /// A BMS launch rewrites the open page when it seals, so capture and fork copy it privately.
    fn write_frontier(&self, len: usize) -> usize {
        if self.ranks[0].formats.dsa.is_bms() { cuteafd_core::bms_write_frontier(len) } else { len }
    }

    fn capture(
        &self,
        slot: cuteafd_engine::prefix::MarkSlot,
        placement: &Hy4Placement,
        len: usize,
    ) -> Result<(), cuteafd_engine::prefix::BoxError> {
        self.validate(placement, len)?;
        if len != placement.len || len != placement.state_len {
            return Err("Hy4-flash snapshot frontier does not match committed causal state".into());
        }
        for (index, rank) in self.ranks.iter().enumerate() {
            rank.capture_rank(placement.slot, slot.0 as usize, len, index, self.parity)?;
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
        let slot = mark.context("Hy4-flash exact restore requires its SWA/pending-key mark")?;
        for rank in &self.ranks {
            rank.restore(slot.0 as usize, placement.slot, len)?;
        }
        placement.len = len;
        placement.state_len = len;
        Ok(())
    }

    fn copy_rows(&self, copy: cuteafd_engine::prefix::TailCopy) -> Result<(), cuteafd_engine::prefix::BoxError> {
        if self.parity {
            let Some(owner) = copy.owner else {
                return Err("Hy4-flash parity tail copy missing owner rank".into());
            };
            let rank = usize::from(owner);
            if rank >= self.ranks.len() || (copy.from as usize & 1) != rank || (copy.to as usize & 1) != rank {
                return Err(format!("Hy4-flash parity tail copy {copy:?} crosses GPUs").into());
            }
            self.ranks[rank].copy_page_rows((copy.from >> 1) as usize, (copy.to >> 1) as usize, copy.rows)?;
            return Ok(());
        }
        if copy.owner.is_some() {
            return Err("Hy4-flash whole-rank pages have no parity owner".into());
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
            for d in 0..rank.dsa_layers {
                if let Ok(b) = rank.dsa_kv_page(d, local) {
                    out.push(crate::shared::prefix::cuda_copy::range(b));
                }
                if let Ok(b) = rank.dsa_index_page(d, local) {
                    out.push(crate::shared::prefix::cuda_copy::range(b));
                }
            }
            return out;
        }
        for rank in &self.ranks {
            for d in 0..rank.dsa_layers {
                if let Ok(b) = rank.dsa_kv_page(d, page as usize) {
                    out.push(crate::shared::prefix::cuda_copy::range(b));
                }
                if let Ok(b) = rank.dsa_index_page(d, page as usize) {
                    out.push(crate::shared::prefix::cuda_copy::range(b));
                }
            }
        }
        out
    }

    fn mark_segments(&self, slot: cuteafd_engine::prefix::MarkSlot) -> Vec<cuteafd_hostcache::copy::DeviceRange> {
        self.ranks
            .iter()
            .filter_map(|rank| rank.mark(slot.0 as usize).ok())
            .map(crate::shared::prefix::cuda_copy::range)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::MlaKvLayout;

    /// DSA and SWA records of one size, and of different sizes with either one larger: a copy at
    /// the other layer kind's size then moves too few bytes for at least one pair.
    const FORMATS: [KvFormats; 6] = [
        KvFormats { dsa: MlaKvLayout::Fp8, swa: MlaKvLayout::Fp8 },
        KvFormats { dsa: MlaKvLayout::Fp8, swa: MlaKvLayout::I8 },
        KvFormats { dsa: MlaKvLayout::I8, swa: MlaKvLayout::Bf16 },
        KvFormats { dsa: MlaKvLayout::I4, swa: MlaKvLayout::I8 },
        KvFormats { dsa: MlaKvLayout::I4RopeI8, swa: MlaKvLayout::I8RopeI8 },
        KvFormats { dsa: MlaKvLayout::Bf16, swa: MlaKvLayout::I8 },
    ];
    use crate::shared::prefix::CudaCopyEngine;
    use cuteafd_core::PhysicalKvLayout;
    use cuteafd_engine::prefix::{After, PrefixCache, PrefixConfig, PrefixFamily, SnapshotKind};
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;

    #[test]
    fn hy4_exact_prefix_cache_restores_swa_pending_and_dsa_pages_byte_identically() -> Result<()> {
        FORMATS.into_iter().try_for_each(exact_restore)
    }

    /// A two-layer Hy4-flash: one DSA layer, one SWA-512 layer.
    fn test_cfg() -> Hy4FlashConfig {
        Hy4FlashConfig {
            vocab_size: 120_832,
            hidden: 3072,
            layers: 2,
            intermediate: 13_824,
            max_position: 262_144,
            rms_norm_eps: 1e-5,
            hc_mult: 4,
            hc_eps: 1e-6,
            hc_magnitude: 2.0,
            q_lora_rank: 1024,
            kv_lora_rank: 512,
            qk_nope_dim: 192,
            qk_rope_dim: 64,
            v_head_dim: 256,
            sparse_heads: 32,
            swa_heads: 64,
            swa_qk_nope_dim: 192,
            swa_qk_rope_dim: 64,
            swa_v_head_dim: 256,
            sliding_window: 512,
            sparse_rope_theta: 10_000.0,
            swa_rope_theta: 10_000.0,
            sparse_layer: vec![true, false],
            indexer_heads: 16,
            indexer_head_dim: 128,
            indexer_compress_ratio: 4,
            indexer_group_topk: 512,
            indexer_candidate_topk: 2048,
            dense_layer: vec![true, false],
            experts: 512,
            topk: 16,
            moe_intermediate: 1536,
            routed_expert_hidden: 1536,
            shared_experts: 1,
            n_group: 1,
            topk_group: 1,
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
            swiglu_limit: 10.0,
            engram_layers: Vec::new(),
            engram_vocab_sizes: std::collections::BTreeMap::new(),
            engram_max_ngram_size: 3,
            engram_n_embed_per_ngram: 768,
            engram_n_head_per_ngram: 8,
            engram_pad_id: 120_002,
            engram_seed: 0,
            engram_fp8_embedding: true,
            engram_lookup_table_size: 120_818,
            image_token_id: 120_120,
            video_token_id: 120_124,
            eos: vec![120_025],
        }
    }

    /// BMS pages (#421): only the DSA layer stages, a mark grows by its fixed-width open-page
    /// segment (a capture keeps the committed rows and zero-fills the rest, a restore puts them
    /// back), a COW tail carries the page's headers and the open page is rewritten by its seal.
    #[test]
    fn hy4_flash_bms_marks_carry_the_open_page_and_tails_carry_headers() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let reader = Rc::new(Stream::new(device)?);
        let cfg = test_cfg();
        let plain = KvFormats { dsa: MlaKvLayout::I4, swa: MlaKvLayout::I8 };
        let bms = KvFormats { dsa: MlaKvLayout::I4m, swa: MlaKvLayout::I8 };
        let base = Rc::new(Hy4CacheRank::new(vec![reader.clone()], &cfg, &(0..cfg.layers).collect::<Vec<_>>(), plain, 32, 2, 64, 3, 64)?);
        let rank = Rc::new(Hy4CacheRank::new(vec![reader], &cfg, &(0..cfg.layers).collect::<Vec<_>>(), bms, 32, 2, 64, 3, 64)?);
        assert!(base.bms_staging.is_none() && BmsCache::bms_staging(&*base).is_none());
        let (staging, layout) = BmsCache::bms_staging(&*rank).context("BMS staging")?;
        // One open page per request slot: two slots, whatever the launch width.
        assert_eq!((layout.slots, layout.layers, layout.channels), (2, 1, 512));
        let slot_bytes = 64 * 512 * 2;
        assert_eq!(staging.bytes, 2 * slot_bytes);
        // The SWA ring and pending keys keep their bytes; DSA pages gain four 272 B headers.
        assert_eq!((rank.swa_rings.buffer.bytes, rank.pending_keys.buffer.bytes),
            (base.swa_rings.buffer.bytes, base.pending_keys.buffer.bytes));
        assert_eq!(rank.layout.dsa_kv_page_bytes, base.layout.dsa_kv_page_bytes + 4 * 272);
        let pad = cfg.engram_pad_id;
        let (family, plain_family) = (Hy4Prefix::new(vec![rank.clone()], pad, false)?, Hy4Prefix::new(vec![base.clone()], pad, false)?);
        assert_eq!(family.layout().mark_bytes, plain_family.layout().mark_bytes.div_ceil(16) * 16 + slot_bytes);
        assert_eq!(family.layout().page_bytes, plain_family.layout().page_bytes + 4 * 272);
        assert_eq!((family.write_frontier(100), family.write_frontier(128), plain_family.write_frontier(100)), (64, 128, 100));

        // Capture at 100: rows 64..100 of the open page (36) are kept, the rest zero-filled.
        let staged: Vec<u8> = (0..slot_bytes).map(|i| (i % 251) as u8 + 1).collect();
        library.copy_h2d(slice_buf(staging, 0, slot_bytes)?, &staged)?;
        rank.capture(0, 1, 100)?;
        rank.drain()?;
        let (_, offset) = rank.layout.bms_marks.context("BMS marks")?;
        let mut mark = vec![0u8; slot_bytes];
        library.copy_d2h_quiescent(&mut mark, slice_buf(rank.mark(1)?, offset, slot_bytes)?)?;
        let live = 36 * 512 * 2;
        assert_eq!(&mark[..live], &staged[..live]);
        assert!(mark[live..].iter().all(|&b| b == 0));
        rank.restore(1, 1, 100)?;
        rank.drain()?;
        let mut restored = vec![0u8; slot_bytes];
        library.copy_d2h_quiescent(&mut restored, slice_buf(staging, slot_bytes, slot_bytes)?)?;
        assert_eq!(restored, mark);

        // A COW tail of 10 rows copies those records and the whole header region.
        let page = rank.dsa_kv_page(0, 3)?;
        let bytes: Vec<u8> = (0..page.bytes).map(|i| (i % 253) as u8 + 1).collect();
        library.copy_h2d(page, &bytes)?;
        rank.copy_page_rows(3, 5, 10)?;
        rank.drain()?;
        let mut copied = vec![0u8; page.bytes];
        library.copy_d2h_quiescent(&mut copied, rank.dsa_kv_page(0, 5)?)?;
        let (rows, records) = (10 * 416, 64 * 416);
        assert_eq!(&copied[..rows], &bytes[..rows]);
        assert!(copied[rows..records].iter().all(|&b| b == 0));
        assert_eq!(&copied[records..], &bytes[records..]);
        Ok(())
    }

    fn exact_restore(formats: KvFormats) -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let reader = Rc::new(Stream::new(device)?);
        let cfg = test_cfg();
        let rank = Rc::new(Hy4CacheRank::new(vec![reader], &cfg, &(0..cfg.layers).collect::<Vec<_>>(), formats, 32, 2, 64, 3, 64)?);
        assert_eq!(rank.mark_bytes_per_slot, rank.layout.mark_bytes_per_slot);
        let family = Hy4Prefix::new(vec![rank.clone()], cfg.engram_pad_id, false)?;
        let mut cache: PrefixCache<CudaCopyEngine<'_>> = PrefixCache::new(
            family.layout(),
            PrefixConfig { entries: 3, mark_slots: 3, keep_logits: true, min_tokens: 1 },
            None,
        )?;
        // The rings' stride; a capture or restore at the DSA stride moves other bytes.
        let rec = formats.swa.record_bytes();
        assert_eq!(rank.swa_ring(0, 0)?.bytes, rank.swa_ring_rows * rec);
        assert_eq!(rank.dsa_kv_page(0, 0)?.bytes, PAGE_ROWS * formats.dsa.record_bytes());

        // Case 1: non-wrapped frontier (67 tokens -> 2 pages, partial tail = 3 rows, pending = 3).
        let tokens: Vec<u32> = (10..77).collect();
        let mut src = cache
            .admit(&family, &tokens, 128, false, |units| Hy4Placement::new(units, 0, cfg.engram_pad_id))?
            .placement;
        let swa0 = rank.swa_ring(0, 0)?;
        let swa_bytes: Vec<u8> = (0..swa0.bytes).map(|i| ((i / rec) as u8).wrapping_mul(13).wrapping_add(7)).collect();
        library.copy_h2d(swa0, &swa_bytes)?;
        let pend0 = rank.pending_key_slot(0, 0)?;
        let pend_bytes = vec![0xA5u8; pend0.bytes];
        library.copy_h2d(pend0, &pend_bytes)?;
        for &pg in &src.units {
            let kv = rank.dsa_kv_page(0, pg as usize)?;
            library.copy_h2d(kv, &vec![(pg as u8).wrapping_add(0x21); kv.bytes])?;
            let idx = rank.dsa_index_page(0, pg as usize)?;
            library.copy_h2d(idx, &vec![(pg as u8).wrapping_add(0x41); idx.bytes])?;
        }
        src.len = tokens.len();
        src.state_len = tokens.len();
        assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &src, After::from_logits(&[1.0, 0.0], true))?);
        cache.release(&family, &src.units)?;

        let mut ext_tokens = tokens.clone();
        ext_tokens.push(999);
        let restored = cache.admit(&family, &ext_tokens, 128, false, |units| {
            Hy4Placement::new(units, 1, cfg.engram_pad_id)
        })?;
        assert_eq!(restored.resume, tokens.len());
        assert_eq!(restored.placement.len, tokens.len());
        assert_eq!(rank.pending_counts.borrow()[1][0], tokens.len() % 4);
        let mut got_swa = vec![0u8; swa0.bytes];
        library.copy_d2h_quiescent(&mut got_swa, rank.swa_ring(1, 0)?)?;
        assert_eq!(&got_swa[..tokens.len() * rec], &swa_bytes[..tokens.len() * rec]);
        assert!(got_swa[tokens.len() * rec..].iter().all(|&b| b == 0));
        let mut got_pend = vec![0u8; pend0.bytes];
        library.copy_d2h_quiescent(&mut got_pend, rank.pending_key_slot(1, 0)?)?;
        assert_eq!(got_pend, pend_bytes);
        cache.release(&family, &restored.placement.units)?;

        // Case 2: wrapped frontier (> swa_ring_rows) restores all 512 visible rows across the wrap boundary.
        let wrap_len = rank.swa_ring_rows + 137;
        let wrap_tokens: Vec<u32> = (0..wrap_len as u32).map(|i| 1000 + i).collect();
        let mut wrap_src = cache
            .admit(&family, &wrap_tokens, wrap_len + 64, false, |units| Hy4Placement::new(units, 0, cfg.engram_pad_id))?
            .placement;
        library.copy_h2d(rank.swa_ring(0, 0)?, &swa_bytes)?;
        library.copy_h2d(rank.pending_key_slot(0, 0)?, &pend_bytes)?;
        rank.pending_counts.borrow_mut()[0].fill(wrap_len % 4);
        wrap_src.len = wrap_len;
        wrap_src.state_len = wrap_len;
        assert!(cache.capture(&family, SnapshotKind::Prompt, &wrap_tokens, &wrap_src, After::from_logits(&[0.0, 1.0], true))?);
        cache.release(&family, &wrap_src.units)?;

        let wrap_restored = cache.admit(&family, &wrap_tokens, wrap_len + 64, false, |units| {
            Hy4Placement::new(units, 1, cfg.engram_pad_id)
        })?;
        assert_eq!(wrap_restored.resume, wrap_len);
        assert_eq!(rank.pending_counts.borrow()[1][0], wrap_len % 4);
        library.copy_d2h_quiescent(&mut got_swa, rank.swa_ring(1, 0)?)?;
        for pos in (wrap_len - cfg.sliding_window)..wrap_len {
            let slot = pos % rank.swa_ring_rows;
            let lo = slot * rec;
            assert_eq!(&got_swa[lo..lo + rec], &swa_bytes[lo..lo + rec], "wrapped visible SWA row {pos} (slot {slot})");
        }
        // State snapshot oracle: restored state matches captured state with 0 differing bytes,
        // and any 1-byte mutation in any component is detected.
        let mut wrap_restored_p = wrap_restored.placement.clone();
        wrap_src.set_engram_tail_from_prefix(&wrap_tokens, cfg.engram_pad_id);
        wrap_restored_p.set_engram_tail_from_prefix(&wrap_tokens, cfg.engram_pad_id);
        let snap_src = rank.dump_state(&wrap_src, None)?;
        let snap_dst = rank.dump_state(&wrap_restored_p, None)?;
        assert!(snap_src.diff(&snap_dst).is_empty(), "diffs: {:?}", snap_src.diff(&snap_dst));
        assert_eq!(snap_src.dsa_kv.len(), wrap_len * formats.dsa.record_bytes());
        assert_eq!(snap_src.swa_visible.len(), cfg.sliding_window * rec);
        let mut flipped = snap_dst.clone();
        flipped.swa_visible[0] ^= 1;
        assert!(snap_src.diff(&flipped).iter().any(|d| d.starts_with("swa_visible:")));
        let mut flipped_p = snap_dst.clone();
        flipped_p.pending_keys[0] ^= 1;
        assert!(snap_src.diff(&flipped_p).iter().any(|d| d.starts_with("pending_keys:")));
        let mut flipped_e = snap_dst.clone();
        flipped_e.engram_tail[0] ^= 1;
        assert!(snap_src.diff(&flipped_e).iter().any(|d| d.starts_with("engram_tail:")));
        cache.release(&family, &wrap_restored.placement.units)?;
        Ok(())
    }

    #[test]
    fn layers_and_heads_decline_each_others_snapshots() -> Result<()> {
        use cuteafd_core::{KvRecords, KvSplit, PrefixIdentity};

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let mut cfg = test_cfg();
        cfg.layers = 4;
        cfg.sparse_layer = vec![true, false, true, false];
        cfg.dense_layer.resize(cfg.layers, false);
        let formats = KvFormats { dsa: MlaKvLayout::I8, swa: MlaKvLayout::I8 };
        let rank = |id, layers: &[usize]| {
            let stream = Rc::new(Stream::new(Device { library: &library, id })?);
            Hy4CacheRank::new(vec![stream], &cfg, layers, formats, 8, 2, 64, 3, 64).map(Rc::new)
        };
        let both = vec![rank(0, &[0, 1, 2, 3])?, rank(1, &[0, 1, 2, 3])?];
        let tp1 = Hy4Prefix::new(vec![both[0].clone()], cfg.engram_pad_id, false)?;
        let heads = Hy4Prefix::new(both.clone(), cfg.engram_pad_id, false)?;
        let context = Hy4Prefix::new(both, cfg.engram_pad_id, true)?;
        let layers = Hy4Prefix::new(vec![rank(0, &[0, 1])?, rank(1, &[2, 3])?], cfg.engram_pad_id, false)?;
        let legacy = PrefixIdentity::new("hy4_flash_swa_rings_v1", KvRecords::mla(formats.dsa))
            .with_swa(KvRecords::mla(formats.swa));
        assert_eq!(tp1.record_format(), legacy.with_split(KvSplit::Whole));
        assert_eq!(heads.record_format(), legacy.with_split(KvSplit::Layers { ranks: 2 }));
        assert_eq!(context.record_format(), legacy.with_split(KvSplit::Tokens { ranks: 2 }));
        assert_ne!(layers.record_format(), heads.record_format());

        let tokens: Vec<u32> = (0..71).collect();
        for (source, other) in [(&heads, &layers), (&layers, &heads)] {
            let mut cache: PrefixCache<CudaCopyEngine<'_>> = PrefixCache::new(
                source.layout(), PrefixConfig { entries: 3, mark_slots: 3, keep_logits: true, min_tokens: 1 }, None,
            )?;
            let mut src = cache.admit_cold(source, tokens.len(), 128, |units| {
                Hy4Placement::new(units, 0, cfg.engram_pad_id)
            })?.placement;
            src.len = tokens.len();
            src.state_len = tokens.len();
            assert!(cache.capture(source, SnapshotKind::Prompt, &tokens, &src, After::from_logits(&[1.0, 0.0], true))?);
            cache.release(source, &src.units)?;
            // The incompatible lookup must leave the compatible entry reusable.
            for (family, expected) in [(other, 0), (source, tokens.len())] {
                let admitted = cache.admit(family, &tokens, 128, false, |units| {
                    Hy4Placement::new(units, 1, cfg.engram_pad_id)
                })?;
                assert_eq!(admitted.resume, expected);
                cache.release(family, &admitted.placement.units)?;
            }
        }
        Ok(())
    }

    #[test]
    fn disjoint_layer_owners_restore_marks_and_copy_partial_pages() -> Result<()> {
        use crate::shared::prefix::cuda_copy::range;
        use cuteafd_engine::prefix::{MarkSlot, PageOwners};

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let mut cfg = test_cfg();
        cfg.layers = 4;
        cfg.sparse_layer = vec![true, false, true, false];
        cfg.dense_layer.resize(cfg.layers, false);
        let formats = KvFormats { dsa: MlaKvLayout::I8, swa: MlaKvLayout::I8 };
        let mut ranks = Vec::new();
        for (id, layers) in [[0, 1], [2, 3]].into_iter().enumerate() {
            let stream = Rc::new(Stream::new(Device { library: &library, id: id as i32 })?);
            let rank = Rc::new(Hy4CacheRank::new(vec![stream], &cfg, &layers, formats, 8, 2, 64, 3, 64)?);
            assert_eq!(rank.layers.dsa_index(layers[0])?, 0);
            assert_eq!(rank.layers.swa_index(layers[1])?, 0);
            assert!(rank.layers.dsa_index(layers[0] ^ 2).is_err());
            assert!(rank.layers.swa_index(layers[1] ^ 2).is_err());
            ranks.push(rank);
        }
        let family = Hy4Prefix::new(ranks.clone(), cfg.engram_pad_id, false)?;
        let layout = family.layout();
        assert_eq!(layout.page_owners, PageOwners::Uniform);
        assert_eq!((layout.pages, layout.page_rows), (8, PAGE_ROWS));
        assert_eq!(family.page_device(1), None);
        let mut pages = Vec::new();
        let mut marks = Vec::new();
        for rank in &ranks {
            pages.extend([range(rank.dsa_kv_page(0, 1)?), range(rank.dsa_index_page(0, 1)?)]);
            marks.push(range(rank.mark(0)?));
        }
        assert_eq!(family.page_segments(1), pages);
        assert_eq!(family.mark_segments(MarkSlot(0)), marks);
        assert_eq!(layout.page_bytes, pages.iter().map(|p| p.bytes).sum::<usize>());
        assert_eq!(layout.mark_bytes, marks.iter().map(|m| m.bytes).sum::<usize>());

        let mut cache: PrefixCache<CudaCopyEngine<'_>> = PrefixCache::new(
            layout, PrefixConfig { entries: 3, mark_slots: 3, keep_logits: true, min_tokens: 1 }, None,
        )?;
        // Seven tail rows include one complete index group and three pending keys.
        let len = PAGE_ROWS + 7;
        let mut tokens: Vec<u32> = (0..len as u32).collect();
        let mut src = cache.admit(&family, &tokens, 128, false, |units| {
            Hy4Placement::new(units, 0, cfg.engram_pad_id)
        })?.placement;
        for (id, rank) in ranks.iter().enumerate() {
            rank.device.run(|| {
                let fill = |buf: CuteafdDeviceBuffer, tag: u8| {
                    library.copy_h2d(buf, &vec![tag + id as u8; buf.bytes])
                };
                for (j, &page) in src.units.iter().enumerate() {
                    fill(rank.dsa_kv_page(0, page as usize)?, 0x10 + 2 * j as u8)?;
                    fill(rank.dsa_index_page(0, page as usize)?, 0x20 + 2 * j as u8)?;
                }
                fill(rank.swa_ring(0, 0)?, 0x30)?;
                fill(rank.pending_key_slot(0, 0)?, 0x40)?;
                Ok(())
            })?;
            rank.pending_counts.borrow_mut()[0].fill(len % 4);
        }
        src.len = len;
        src.state_len = len;
        src.set_engram_tail_from_prefix(&tokens, cfg.engram_pad_id);
        let expected = ranks.iter().map(|r| r.dump_state(&src, None)).collect::<Result<Vec<_>>>()?;
        assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &src, After::from_logits(&[1.0, 0.0], true))?);
        tokens.push(999);
        let restored = cache.admit(&family, &tokens, 128, false, |units| {
            Hy4Placement::new(units, 1, cfg.engram_pad_id)
        })?;
        assert_eq!(restored.resume, len);
        let mut dst = restored.placement;
        dst.set_engram_tail_from_prefix(&tokens[..len], cfg.engram_pad_id);
        assert_eq!(src.units[0], dst.units[0]);
        assert_ne!(src.units[1], dst.units[1]);
        for (id, rank) in ranks.iter().enumerate() {
            let diffs = expected[id].diff(&rank.dump_state(&dst, None)?);
            assert!(diffs.is_empty(), "rank {id}: {diffs:?}");
        }
        cache.release(&family, &src.units)?;
        cache.release(&family, &dst.units)?;
        Ok(())
    }

    #[test]
    fn hy4_parity_prefix_cache_exact_restore_and_cow_tail() -> Result<()> {
        FORMATS.into_iter().try_for_each(parity_restore)
    }

    #[test]
    fn prefix_identity_names_both_records() {
        let mut seen = std::collections::BTreeSet::new();
        for &dsa in MlaKvLayout::ALL {
            for &swa in MlaKvLayout::ALL {
                for parity in [false, true] {
                    let identity = prefix_identity(KvFormats { dsa, swa }, 2, parity);
                    assert_eq!((identity.kv, identity.swa),
                        (cuteafd_core::KvRecords::mla(dsa), Some(cuteafd_core::KvRecords::mla(swa))));
                    assert!(seen.insert(identity.to_string()), "{identity}");
                }
            }
        }
    }

    fn parity_restore(formats: KvFormats) -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let dev0 = Device { library: &library, id: 0 };
        let dev1 = Device { library: &library, id: 1 };
        let r0_stream = Rc::new(Stream::new(dev0)?);
        let r1_stream = Rc::new(Stream::new(dev1)?);
        let cfg = Hy4FlashConfig {
            vocab_size: 120_832,
            hidden: 3072,
            layers: 2,
            intermediate: 13_824,
            max_position: 262_144,
            rms_norm_eps: 1e-5,
            hc_mult: 4,
            hc_eps: 1e-6,
            hc_magnitude: 2.0,
            q_lora_rank: 1024,
            kv_lora_rank: 512,
            qk_nope_dim: 192,
            qk_rope_dim: 64,
            v_head_dim: 256,
            sparse_heads: 32,
            swa_heads: 64,
            swa_qk_nope_dim: 192,
            swa_qk_rope_dim: 64,
            swa_v_head_dim: 256,
            sliding_window: 512,
            sparse_rope_theta: 10_000.0,
            swa_rope_theta: 10_000.0,
            sparse_layer: vec![true, false],
            indexer_heads: 16,
            indexer_head_dim: 128,
            indexer_compress_ratio: 4,
            indexer_group_topk: 512,
            indexer_candidate_topk: 2048,
            dense_layer: vec![true, false],
            experts: 512,
            topk: 16,
            moe_intermediate: 1536,
            routed_expert_hidden: 1536,
            shared_experts: 1,
            n_group: 1,
            topk_group: 1,
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
            swiglu_limit: 10.0,
            engram_layers: Vec::new(),
            engram_vocab_sizes: std::collections::BTreeMap::new(),
            engram_max_ngram_size: 3,
            engram_n_embed_per_ngram: 768,
            engram_n_head_per_ngram: 8,
            engram_pad_id: 120_002,
            engram_seed: 0,
            engram_fp8_embedding: true,
            engram_lookup_table_size: 120_818,
            image_token_id: 120_120,
            video_token_id: 120_124,
            eos: vec![120_025],
        };
        let rank0 = Rc::new(Hy4CacheRank::new(vec![r0_stream], &cfg, &(0..cfg.layers).collect::<Vec<_>>(), formats, 16, 2, 64, 3, 64)?);
        let rank1 = Rc::new(Hy4CacheRank::new(vec![r1_stream], &cfg, &(0..cfg.layers).collect::<Vec<_>>(), formats, 16, 2, 64, 3, 64)?);
        let family = Hy4Prefix::new(vec![rank0.clone(), rank1.clone()], cfg.engram_pad_id, true)?;
        let layout = family.layout();
        assert_eq!(layout.page_rows, PAGE_ROWS);
        assert_eq!(layout.pages, 32);
        assert_eq!(layout.page_owners, cuteafd_engine::prefix::PageOwners::Parity);
        let sourced = |digest| family.clone().with_engram_source(digest).record_format();
        assert_eq!(sourced(None), family.record_format());
        assert_ne!(sourced(Some([1; 32])), family.record_format());
        assert_ne!(sourced(Some([1; 32])), sourced(Some([2; 32])));
        assert_eq!(family.page_device(0), Some(0));
        assert_eq!(family.page_device(1), Some(1));
        // Parity page segments target only the single owning rank (2 segments per DSA layer: kv + index).
        assert_eq!(family.page_segments(0).len(), 2);
        assert_eq!(family.page_segments(1).len(), 2);

        let mut cache: PrefixCache<CudaCopyEngine<'_>> = PrefixCache::new(
            layout,
            PrefixConfig { entries: 3, mark_slots: 3, keep_logits: true, min_tokens: 1 },
            None,
        )?;

        // Exercise both odd-parity tail (67 tokens -> logical page 1 on rank 1) and even-parity tail
        // (131 tokens -> logical page 2 on rank 0) to verify COW TailCopy stays on the owning GPU.
        for (base, len) in [(100u32, 67usize), (500u32, 131usize)] {
            let tokens: Vec<u32> = (base..base + len as u32).collect();
            let mut src = cache
                .admit(&family, &tokens, len + 64, false, |units| {
                    Hy4Placement::new(units, 0, cfg.engram_pad_id)
                })?
                .placement;
            for (j, &id) in src.units.iter().enumerate() {
                assert_eq!((id as usize) & 1, j & 1, "logical page {j} must match parity owner");
                let owner = (id as usize) & 1;
                let local = (id as usize) >> 1;
                let rank = if owner == 0 { &rank0 } else { &rank1 };
                let kv = rank.dsa_kv_page(0, local)?;
                library.copy_h2d(kv, &vec![(id as u8).wrapping_add(0x31); kv.bytes])?;
                let idx = rank.dsa_index_page(0, local)?;
                library.copy_h2d(idx, &vec![(id as u8).wrapping_add(0x51); idx.bytes])?;
            }
            for (r_idx, rank) in [&rank0, &rank1].into_iter().enumerate() {
                let swa = rank.swa_ring(0, 0)?;
                library.copy_h2d(swa, &vec![0x11u8.wrapping_add(r_idx as u8); swa.bytes])?;
                let pend = rank.pending_key_slot(0, 0)?;
                library.copy_h2d(pend, &vec![0xA0u8.wrapping_add(r_idx as u8); pend.bytes])?;
                rank.pending_counts.borrow_mut()[0].fill(len % 4);
            }
            src.len = len;
            src.state_len = len;
            src.set_engram_tail_from_prefix(&tokens, cfg.engram_pad_id);
            assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &src, After::from_logits(&[1.0, 0.0], true))?);

            // Restore with an extra token forcing a COW TailCopy on the partial tail page (owner = (len/64)&1).
            let mut ext = tokens.clone();
            ext.push(9999);
            // Both GPUs gather this page, wherever it lives: an earlier gather must be over before the copy, and the
            // next prefill's first gather must see it (#1231). Without a host cache nothing else drains here.
            let owner = [&rank0, &rank1][(len / PAGE_ROWS) & 1];
            let mut restored = None;
            let missing = crate::shared::peer_split::order::recorded::unfenced(&fixture, &library,
                &[&rank0.readers[0], &rank1.readers[0]], owner.copies.streams(0).0, || {
                    restored = Some(cache.admit(&family, &ext, len + 64, false, |units| {
                Hy4Placement::new(units, 1, cfg.engram_pad_id)
            })?);
                    Ok(())
                })?;
            assert!(missing.is_empty(), "tail page of {len} rows on GPU {}: {missing:?}", owner.device.id);
            let restored = restored.expect("restored");
            assert_eq!(restored.resume, len);
            let mut restored_p = restored.placement.clone();
            restored_p.set_engram_tail_from_prefix(&tokens, cfg.engram_pad_id);
            assert_ne!(
                restored_p.units[len / PAGE_ROWS],
                src.units[len / PAGE_ROWS],
                "partial tail page must COW-copy while source stays pinned"
            );
            assert_eq!(
                (restored_p.units[len / PAGE_ROWS] as usize) & 1,
                (len / PAGE_ROWS) & 1,
                "COW tail page must keep parity owner"
            );
            for (r_idx, rank) in [&rank0, &rank1].into_iter().enumerate() {
                let snap_src = rank.dump_state(&src, Some(r_idx))?;
                let snap_dst = rank.dump_state(&restored_p, Some(r_idx))?;
                assert!(snap_src.diff(&snap_dst).is_empty(), "rank {r_idx} len {len} diffs: {:?}", snap_src.diff(&snap_dst));
            }
            cache.release(&family, &src.units)?;
            cache.release(&family, &restored.placement.units)?;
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

    /// `#1521` PR 8: verifies `Hy4CacheRank::new_with_dmabuf`, `kv_tier_spec`, live
    /// `PrefixFamilyPageMapper::from_family_with_devices` 1:1 parity with `Hy4Inputs::spark_kv_components`
    /// across 1-GPU Uniform, 2-GPU Parity ContextSplit, 2-GPU Heads, and 2-GPU Layers (non-BMS & BMS),
    /// plus real `KvTierRuntime` (`HostDdr5`) vaulted positional-mark round-trip & corruption fail-closed.
    #[test]
    fn hy4_flash_kv_tier_dmabuf_mapper_parity_and_vaulted_marks_round_trip() -> Result<()> {
        use crate::shared::kv_paging::{
            build_shared_kv_tier_runtime, BeginRestoreOutcome, EvictStepResult,
            PrefixFamilyPageMapper, RestoreCompletion,
        };
        use crate::shared::prefix::{HostCopyEngine, KvTierModeArg, PrefixArgs};
        use cuteafd_core::prefix::{KvTierEligibility, OpenPageRows};
        use cuteafd_core::remote_arena::DMABUF_AFFINE_OVERALLOC_BYTES;
        use cuteafd_core::unqualified_work::{UNQUALIFIED_WORK_MARKER, UNQUALIFIED_WORK_TARGET};
        use cuteafd_engine::reserve::{KvReserve, ReserveConfig};
        use cuteafd_engine::prefix::{
            validate_family_kv_tier_spec, MarkSlot, RestoreCandidate, RestoreContext, RestorePlan,
        };
        use cuteafd_loader_hy4::families::hy4_flash::weight_layout::CoordinatorWeights;
        use cuteafd_loader_hy4::placement::families::hy4_flash as hy4_place;
        use cuteafd_loader_placement::placement::{AttentionPlacement, PoolFacts, PoolMemory};
        use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
        use std::collections::BTreeMap;
        use std::sync::{Arc, Mutex};

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let mut cfg = test_cfg();
        cfg.layers = 4;
        cfg.sparse_layer = vec![true, false, true, false];
        cfg.dense_layer = vec![true, false, false, false];

        // 1. Live dmabuf allocation sizes, alignment, owner split, spec validation, and 1:1 mapper parity.
        let layout_cases = [
            (1usize, AttentionPlacement::Heads, false, KvFormats { dsa: MlaKvLayout::Fp8, swa: MlaKvLayout::Fp8 }),
            (1, AttentionPlacement::Heads, false, KvFormats { dsa: MlaKvLayout::I4m, swa: MlaKvLayout::I8 }),
            (2, AttentionPlacement::Context, true, KvFormats { dsa: MlaKvLayout::I4mRopeI8, swa: MlaKvLayout::I8RopeI8 }),
            (2, AttentionPlacement::Heads, false, KvFormats { dsa: MlaKvLayout::Fp8, swa: MlaKvLayout::Fp8 }),
            (2, AttentionPlacement::Heads, false, KvFormats { dsa: MlaKvLayout::I8, swa: MlaKvLayout::I8 }),
            (2, AttentionPlacement::Heads, false, KvFormats { dsa: MlaKvLayout::I4RopeI8, swa: MlaKvLayout::I8RopeI8 }),
            (2, AttentionPlacement::Layers, false, KvFormats { dsa: MlaKvLayout::I8, swa: MlaKvLayout::I8 }),
        ];
        for (gpus, attention, parity, formats) in layout_cases {
            let modes = hy4_place::layer_modes(&cfg, gpus, attention);
            let mut ranks = Vec::new();
            let mut targets = Vec::new();
            let mut gpu_ranges: Vec<(i32, u64, u64)> = Vec::new();
            let pages = 8usize;
            for gpu in 0..gpus {
                let layers: Vec<usize> = if attention == AttentionPlacement::Layers {
                    if gpu == 0 { vec![0, 1] } else { vec![2, 3] }
                } else {
                    (0..cfg.layers).collect()
                };
                let dev = Device { library: &library, id: gpu as i32 };
                let stream = Rc::new(Stream::new(dev)?);
                let rank = Rc::new(Hy4CacheRank::new_with_dmabuf(
                    vec![stream],
                    &cfg,
                    &layers,
                    formats,
                    pages,
                    2,
                    64,
                    3,
                    64,
                    true,
                )?);
                let kv_logical = rank.dsa_layers * pages * rank.layout.dsa_kv_page_bytes;
                let idx_logical = rank.dsa_layers * pages * rank.layout.dsa_index_page_bytes;
                assert_eq!(rank.dsa_kv.raw_buffer().bytes, kv_logical + DMABUF_AFFINE_OVERALLOC_BYTES);
                assert_eq!(rank.dsa_index.raw_buffer().bytes, idx_logical + DMABUF_AFFINE_OVERALLOC_BYTES);
                assert_eq!(rank.dsa_kv.buffer.ptr as usize % 4096, 0);
                assert_eq!(rank.dsa_index.buffer.ptr as usize % 4096, 0);
                gpu_ranges.push((gpu as i32, rank.dsa_kv.buffer.ptr as u64, rank.dsa_kv.buffer.bytes as u64));
                gpu_ranges.push((gpu as i32, rank.dsa_index.buffer.ptr as u64, rank.dsa_index.buffer.bytes as u64));
                targets.push(CoordinatorWeights {
                    rank: gpu,
                    layers,
                    arena: WeightArenaLayout::new(format!("hy4_flash/target/gpu{gpu}"), vec![("w".into(), 4096)])?,
                    core: BTreeMap::new(),
                    fp8: BTreeMap::new(),
                });
                ranks.push(rank);
            }
            let prefix = Hy4Prefix::new(ranks.clone(), cfg.engram_pad_id, parity)?;
            let spec = prefix.kv_tier_spec();
            let fam_layout = prefix.layout();
            validate_family_kv_tier_spec(&spec, fam_layout).map_err(|e| anyhow::anyhow!("{e}"))?;
            assert!(matches!(spec.eligibility, KvTierEligibility::Supported { .. }));
            assert!(spec.has_positional_marks);
            assert_eq!(spec.parity_pool, parity);
            assert_eq!(
                fam_layout.open_page,
                if formats.dsa.is_bms() { OpenPageRows::CarriedByMark } else { OpenPageRows::NoBmsPages }
            );
            // Owner split: kv_snapshot_owners has 2 buffers/rank (no marks), mark_snapshot_owners has 1/rank.
            let kv_bufs: usize = prefix.kv_snapshot_owners().iter().map(|o| o.snapshot_buffers().unwrap().len()).sum();
            let mark_bufs: usize = prefix.mark_snapshot_owners().iter().map(|o| o.snapshot_buffers().unwrap().len()).sum();
            let all_bufs: usize = prefix.snapshot_owners().iter().map(|o| o.snapshot_buffers().unwrap().len()).sum();
            assert_eq!((kv_bufs, mark_bufs, all_bufs), (2 * gpus, gpus, 3 * gpus));

            // Mapper 1:1 parity with Hy4Inputs::spark_kv_components!
            let mapper = PrefixFamilyPageMapper::from_family_with_devices(&prefix, |r| {
                gpu_ranges
                    .iter()
                    .find(|&&(_, base, len)| r.addr >= base && r.addr + r.bytes as u64 <= base + len)
                    .map(|&(dev, _, _)| dev)
                    .ok_or_else(|| crate::shared::kv_paging::KvPagingError::Rejected("unmapped".into()))
            })?;
            let context = cuteafd_loader_placement::placement::planner::Context::resolve(4096, None);
            let mut pfacts = PoolFacts::new(context, None, PAGE_ROWS as u64);
            pfacts.memory = vec![PoolMemory { available_bytes: 96u64 << 30, bytes_per_unit: 64 * 1024 }; gpus];
            let inputs = hy4_place::Hy4Inputs {
                cfg: cfg.clone(),
                kv_format: formats.dsa,
                swa_format: formats.swa,
                gpus,
                spark_ranks: 1,
                context,
                pool: cuteafd_loader_placement::placement::prepare_pool(pfacts)?,
                prefill: cuteafd_loader_placement::placement::planner::PrefillShape { rows: 64, waves: 1 },
                decode_rows: 64,
                sequences: 2,
                prefix_mark_slots: 3,
                targets,
                fused_mul1_head: false,
                target_prefill: None,
                fitq2: None,
                target_mount_load: Default::default(),
                draft: None,
                placement: attention,
                modes,
                routed: vec![1, 2, 3],
                expert_usage: None,
                local: hy4_place::LocalPackage::Missing("test".into()),
                spark: vec![Vec::new(); 4],
                links: Vec::new(),
                budgets: Vec::new(),
                code: vec![0; gpus],
                graph_reserve: vec![0; gpus],
                host_prefix: cuteafd_loader_placement::placement::planner::serving::HostPrefixOwners {
                    quota_bytes: 0,
                    chunk_bytes: 1,
                },
                raw_host_quota_bytes: 0,
                host_geometry: cuteafd_core::prefix::HostCacheGeometry {
                    unit_rows: 64,
                    page_bytes: 0,
                    mark_bytes: 0,
                    draft_bytes: 0,
                    draft_page_bytes: 0,
                },
                prefix_entries: 0,
                prefix_min_tokens: None,
                kv_tier_host: None,
                engram_mapped: Default::default(),
                engram_row_cache_bytes: 0,
                engram_scratch_bytes: 0,
                engram_staging_bytes: 0,
                resident_weight_limit: None,
                vision: None,
                bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
                partial_expert_cache: None,
                dmabuf_kv: true,
            };
            assert_eq!(
                mapper.component_specs(),
                inputs.spark_kv_components()?,
                "gpus={gpus} attn={attention:?} formats={formats:?}: live mapper must match spark_kv_components 1:1"
            );
        }

        // 2. Real `KvTierRuntime` (HostDdr5) vaulted positional-mark round-trip (BMS + non-BMS):
        //    capture -> evict/vault -> poison GPU -> restore -> byte-exact match + [UNQUALIFIED_WORK] check.
        for formats in [
            KvFormats { dsa: MlaKvLayout::Fp8, swa: MlaKvLayout::Fp8 },
            KvFormats { dsa: MlaKvLayout::I4m, swa: MlaKvLayout::I8 },
        ] {
            let dev = Device { library: &library, id: 0 };
            let stream = Rc::new(Stream::new(dev)?);
            let rank = Rc::new(Hy4CacheRank::new(
                vec![stream],
                &cfg,
                &(0..cfg.layers).collect::<Vec<_>>(),
                formats,
                8,
                2,
                64,
                3,
                64,
            )?);
            let family = Hy4Prefix::new(vec![rank.clone()], cfg.engram_pad_id, false)?;
            let mut prefix_args = PrefixArgs::sidecar_device_only(1);
            prefix_args.kv_tier = KvTierModeArg::HostDdr5;
            let mut host_cfg = cuteafd_hostcache::config::Config::default();
            host_cfg.bytes = 512 << 20;
            let host_engine = HostCopyEngine::registered_retained(&library, vec![], family.snapshot_owners())?;
            let host = HostCopyEngine::prepare_for_kv_tier(prefix_args.kv_tier, Some((host_cfg, host_engine)))?;
            let mut cache: PrefixCache<HostCopyEngine<'_>> = PrefixCache::new(
                family.layout(),
                PrefixConfig { entries: 4, mark_slots: 3, keep_logits: true, min_tokens: 1 },
                host,
            )?;

            // Off emits 0 [UNQUALIFIED_WORK] warnings; HostDdr5 emits exactly 1.
            let mut off_args = PrefixArgs::sidecar_device_only(1);
            off_args.kv_tier = KvTierModeArg::Off;
            let off_events = Arc::new(Mutex::new(Vec::<String>::new()));
            struct Capture(Arc<Mutex<Vec<String>>>);
            impl tracing::Subscriber for Capture {
                fn enabled(&self, _: &tracing::Metadata<'_>) -> bool { true }
                fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id { tracing::span::Id::from_u64(1) }
                fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
                fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
                fn event(&self, event: &tracing::Event<'_>) {
                    if event.metadata().target() == UNQUALIFIED_WORK_TARGET {
                        self.0.lock().unwrap().push(format!("{event:?}"));
                    }
                }
                fn enter(&self, _: &tracing::span::Id) {}
                fn exit(&self, _: &tracing::span::Id) {}
            }
            let off_rt = cuteafd_core::test_tracing::with_default(Capture(Arc::clone(&off_events)), || {
                build_shared_kv_tier_runtime(&off_args, &family, &mut cache)
            })?;
            assert!(off_rt.is_none());
            assert!(off_events.lock().unwrap().is_empty());

            let on_events = Arc::new(Mutex::new(Vec::<String>::new()));
            let mut rt = cuteafd_core::test_tracing::with_default(Capture(Arc::clone(&on_events)), || {
                build_shared_kv_tier_runtime(&prefix_args, &family, &mut cache)
            })?
            .expect("HostDdr5 KvTierRuntime");
            assert_eq!(on_events.lock().unwrap().len(), 1);
            assert!(on_events.lock().unwrap()[0].contains(UNQUALIFIED_WORK_MARKER));

            // Fill 75 tokens (1 full page + 11 open-page rows + 3 pending indexer keys + SWA rings + BMS staging).
            let len = PAGE_ROWS + 11;
            let tokens: Vec<u32> = (100..100 + len as u32).collect();
            let mut src = cache
                .admit_cold(&family, tokens.len(), 256, |units| Hy4Placement::new(units, 0, cfg.engram_pad_id))?
                .placement;
            for d in 0..rank.dsa_layers {
                for (j, &pg) in src.units.iter().enumerate() {
                    let kv = rank.dsa_kv_page(d, pg as usize)?;
                    library.copy_h2d(kv, &vec![0x21 + d as u8 + 7 * j as u8; kv.bytes])?;
                    let idx = rank.dsa_index_page(d, pg as usize)?;
                    library.copy_h2d(idx, &vec![0x51 + d as u8 + 5 * j as u8; idx.bytes])?;
                }
                let pend = rank.pending_key_slot(0, d)?;
                library.copy_h2d(pend, &vec![0xA1u8 + d as u8; pend.bytes])?;
            }
            for s in 0..rank.swa_layers {
                let swa = rank.swa_ring(0, s)?;
                let data: Vec<u8> = (0..swa.bytes).map(|i| ((i + s * 17) % 251) as u8 + 1).collect();
                library.copy_h2d(swa, &data)?;
            }
            let expected_bms_live = if let Some((staging, layout)) = &rank.bms_staging {
                let slot_bytes = layout.slot_bytes()?;
                let data: Vec<u8> = (0..slot_bytes).map(|i| ((i * 7 + 3) % 251) as u8 + 1).collect();
                library.copy_h2d(slice_buf(staging.buffer, 0, slot_bytes)?, &data)?;
                Some(data)
            } else {
                None
            };
            rank.pending_counts.borrow_mut()[0].fill(len % 4);
            src.len = len;
            src.state_len = len;
            src.set_engram_tail_from_prefix(&tokens, cfg.engram_pad_id);
            let snap_before = rank.dump_state(&src, None)?;
            assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &src, After::from_logits(&[1.0, 0.0], true))?);
            cache.release(&family, &src.units)?;

            // Force eviction of ALL 8 GPU pages -> snapshot + positional mark vaulted to Host DDR5!
            assert_eq!(rt.ensure_free_pages(&mut cache, &family, 8, None)?, EvictStepResult::Sufficient);
            assert_eq!(rt.coordinator().vaulted_snapshots().len(), 1);
            assert_eq!(cache.stats().entries_prompt + cache.stats().entries_turn, 0);

            // Poison ALL GPU buffers (KV, index, SWA rings, pending keys, BMS staging, and mark arena).
            rank.zero_all()?;
            if let Some(marks) = &rank.marks {
                library.copy_h2d(marks.buffer, &vec![0xEEu8; marks.buffer.bytes])?;
            }

            // Restore from Host DDR5 vault -> verify bit-identical causal state + BMS open page!
            let mut query = tokens.clone();
            query.push(999);
            let hit = rt
                .match_vaulted_prefix(&query, &[], true, &family.record_format(), None)
                .expect("vaulted snapshot match");
            let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 256).unwrap(), PAGE_ROWS);
            let lease = reserve.lease(query.len(), 16, 1, 256).unwrap();
            let BeginRestoreOutcome::Admitted {
                conversation_id,
                mut placement,
                ..
            } = rt.begin_vaulted_restore(
                &mut cache,
                &family,
                &mut reserve,
                &[],
                &lease,
                None,
                false,
                hit.snapshot_id,
                |units| Hy4Placement::new(units, 1, cfg.engram_pad_id),
            )?
            else {
                anyhow::bail!("expected Admitted restore");
            };
            let mut ready = None;
            for _ in 0..8 {
                let rep = rt.poll_and_step(&mut cache, &family)?;
                if let Some(c) = rep.completions.into_iter().next() {
                    ready = Some(c);
                    break;
                }
            }
            let Some(RestoreCompletion::Ready { conversation_id: done_id, resume, meta, .. }) = ready
            else {
                anyhow::bail!("expected Ready completion");
            };
            assert_eq!((done_id, resume), (conversation_id, len));
            let plan = RestorePlan::under(
                cache.layout().reuse(),
                RestoreCandidate {
                    common: resume,
                    snapshot_end: resume,
                    target_end: query.len(),
                    resume,
                    media: &[],
                    saved_media: &[],
                },
            );
            let ctx = RestoreContext {
                native_tokens: &query,
                media: &[],
                approximate_from: None,
            };
            rt.apply_ready_restore(
                conversation_id,
                &mut cache,
                &family,
                &mut placement,
                meta.as_ref(),
                &plan,
                &ctx,
            )?;
            let mut dst = placement;
            dst.set_engram_tail_from_prefix(&tokens, cfg.engram_pad_id);
            let snap_after = rank.dump_state(&dst, None)?;
            assert!(
                snap_before.diff(&snap_after).is_empty(),
                "formats={formats:?} vaulted restore diffs: {:?}",
                snap_before.diff(&snap_after)
            );
            if let (Some((staging, layout)), Some(expected)) = (&rank.bms_staging, expected_bms_live) {
                let slot_bytes = layout.slot_bytes()?;
                let mut restored_bms = vec![0u8; slot_bytes];
                library.copy_d2h_quiescent(&mut restored_bms, slice_buf(staging.buffer, slot_bytes, slot_bytes)?)?;
                let seg = layout.mark_segment();
                let live_rows = len % PAGE_ROWS;
                let row_bytes = seg.channels * 2;
                let live_bytes = live_rows * row_bytes;
                let layer_stride = PAGE_ROWS * row_bytes;
                for layer in 0..seg.layers {
                    let base = layer * layer_stride;
                    assert_eq!(&restored_bms[base..base + live_bytes], &expected[base..base + live_bytes]);
                    assert!(restored_bms[base + live_bytes..base + layer_stride].iter().all(|&b| b == 0));
                }
            }
            cache.release(&family, &dst.units)?;

            // 3. Corruption / truncation / length-mismatch / non-quiescent fault fail-closed checks.
            let segs = family.mark_segments(MarkSlot(0));
            let mark_bytes = family.layout().mark_bytes;
            let mut vault = crate::shared::kv_paging::InMemoryMarkSideVault::new(
                mark_bytes,
                (mark_bytes * 2) as u64,
                |r| Ok(vec![0x7Au8; r.bytes]),
                |_, _| Ok(()),
            )?;
            use crate::shared::kv_paging::{KvPagingError, MarkSideVault, MarkVaultFault, TierHealth};
            let handle = vault.capture_mark(&mut cache, &segs)?;
            assert!(matches!(vault.capture_mark(&mut cache, &[]), Err(KvPagingError::Rejected(_))));
            let mut trunc = segs.clone();
            trunc[0].bytes -= 1;
            assert!(matches!(vault.capture_mark(&mut cache, &trunc), Err(KvPagingError::Rejected(_))));
            let mut over = segs.clone();
            over[0].bytes += 1;
            assert!(matches!(vault.capture_mark(&mut cache, &over), Err(KvPagingError::Rejected(_))));
            let mut bad_len = handle;
            bad_len.bytes -= 1;
            assert!(matches!(vault.restore_mark(&mut cache, bad_len, &segs), Err(KvPagingError::Rejected(_))));
            let mut stale = handle;
            stale.generation = stale.generation.wrapping_add(1);
            assert!(matches!(vault.restore_mark(&mut cache, stale, &segs), Err(KvPagingError::Rejected(_))));
            assert!(matches!(vault.restore_mark(&mut cache, handle, &trunc), Err(KvPagingError::Rejected(_))));
            *vault.fault_handle().lock().unwrap() = Some(MarkVaultFault::FailNextRestore {
                quiescent: false,
                reason: "injected Hy4-flash mark DMA fault".into(),
            });
            assert!(matches!(
                vault.restore_mark(&mut cache, handle, &segs),
                Err(KvPagingError::Transport { quiescent: false, .. })
            ));
            assert!(matches!(
                <crate::shared::kv_paging::InMemoryMarkSideVault as MarkSideVault<HostCopyEngine<'_>>>::health(&vault),
                TierHealth::Down { quiescent: false, .. }
            ));
            assert_eq!(
                <crate::shared::kv_paging::InMemoryMarkSideVault as MarkSideVault<HostCopyEngine<'_>>>::stats(&vault).quarantined_slots,
                1
            );
        }
        Ok(())
    }

    /// `#1623` R2 Finding 1: verifies exact host geometry parity between
    /// `cuteafd_loader_hy4::families::hy4_flash::admission::host_cache_geometry` and runtime
    /// `Hy4Prefix::layout()` across 1-GPU, TP2 `Layers`, TP2 `Heads`, and TP2 `Context` (both
    /// non-BMS and BMS), and exercises BOTH `HostDdr5` (`build_shared_kv_tier_runtime_with_plan`
    /// + `verify_startup_allocation_receipts_against_plan`) and `Spark` (`OwnedCudaMarkSideVault`
    /// receipts + `plan_kv_tier_host_vault` parity) on TP2 `Heads` and TP2 `Context` with default
    /// and non-default (`min_tokens = 8192`) mark sizing!
    #[test]
    fn hy4_flash_tp2_heads_and_context_host_geometry_and_receipt_parity() -> Result<()> {
        use crate::shared::kv_paging::{
            build_shared_kv_tier_runtime_with_plan, verify_startup_allocation_receipts_against_plan,
            MarkSideVault, OwnedCudaMarkSideVault,
        };
        use crate::shared::memory::receipts::Inventory;
        use crate::shared::prefix::{CudaCopyEngine, HostCopyEngine, KvTierModeArg, PrefixArgs};
        use cuteafd_core::memory_layout::Category;
        use cuteafd_core::prefix::{
            plan_kv_tier_host_vault, KvTierHostVaultRequest, KvTierPlanMode,
        };
        use cuteafd_engine::prefix::MarkSlot;
        use cuteafd_hostcache::copy::CopyEngine;
        use cuteafd_loader_hy4::families::hy4_flash::admission;
        use cuteafd_loader_hy4::families::hy4_flash::weight_layout::CoordinatorWeights;
        use cuteafd_loader_hy4::placement::families::hy4_flash as hy4_place;
        use cuteafd_loader_placement::placement::{
            planner::{CoordinatorDevices, Lifetime, Location},
            AttentionPlacement,
        };
        use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
        use std::collections::BTreeMap;

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let mut cfg = test_cfg();
        cfg.layers = 4;
        cfg.sparse_layer = vec![true, false, true, false];
        cfg.dense_layer = vec![true, false, false, false];

        let geometry_cases = [
            (1usize, AttentionPlacement::Heads, false, KvFormats { dsa: MlaKvLayout::Fp8, swa: MlaKvLayout::Fp8 }),
            (1, AttentionPlacement::Heads, false, KvFormats { dsa: MlaKvLayout::I4m, swa: MlaKvLayout::I8 }),
            (2, AttentionPlacement::Layers, false, KvFormats { dsa: MlaKvLayout::Fp8, swa: MlaKvLayout::Fp8 }),
            (2, AttentionPlacement::Layers, false, KvFormats { dsa: MlaKvLayout::I4m, swa: MlaKvLayout::I8 }),
            (2, AttentionPlacement::Heads, false, KvFormats { dsa: MlaKvLayout::Fp8, swa: MlaKvLayout::Fp8 }),
            (2, AttentionPlacement::Heads, false, KvFormats { dsa: MlaKvLayout::I8, swa: MlaKvLayout::I8 }),
            (2, AttentionPlacement::Heads, false, KvFormats { dsa: MlaKvLayout::I4RopeI8, swa: MlaKvLayout::I8RopeI8 }),
            (2, AttentionPlacement::Heads, false, KvFormats { dsa: MlaKvLayout::I4m, swa: MlaKvLayout::I8 }),
            (2, AttentionPlacement::Context, true, KvFormats { dsa: MlaKvLayout::Fp8, swa: MlaKvLayout::Fp8 }),
            (2, AttentionPlacement::Context, true, KvFormats { dsa: MlaKvLayout::I4mRopeI8, swa: MlaKvLayout::I8RopeI8 }),
        ];

        for (gpus, attention, parity, formats) in geometry_cases {
            let modes = hy4_place::layer_modes(&cfg, gpus, attention);
            let pages = 8usize;
            let sequences = 2usize;
            let unit_rows = 64usize;
            let mut ranks = Vec::with_capacity(gpus);
            let mut targets = Vec::with_capacity(gpus);
            for gpu in 0..gpus {
                let layers: Vec<usize> = if attention == AttentionPlacement::Layers {
                    if gpu == 0 { vec![0, 1] } else { vec![2, 3] }
                } else {
                    (0..cfg.layers).collect()
                };
                let dev = Device { library: &library, id: gpu as i32 };
                let stream = Rc::new(Stream::new(dev)?);
                let rank = Rc::new(Hy4CacheRank::new(
                    vec![stream],
                    &cfg,
                    &layers,
                    formats,
                    pages,
                    sequences,
                    unit_rows,
                    3,
                    64,
                )?);
                targets.push(CoordinatorWeights {
                    rank: gpu,
                    layers,
                    arena: WeightArenaLayout::new(format!("hy4_flash/target/gpu{gpu}"), vec![("w".into(), 4096)])?,
                    core: BTreeMap::new(),
                    fp8: BTreeMap::new(),
                });
                ranks.push(rank);
            }
            let family = Hy4Prefix::new(ranks.clone(), cfg.engram_pad_id, parity)?;
            let fam_layout = family.layout();
            let adm_geom = admission::host_cache_geometry(
                &cfg,
                formats.dsa,
                formats.swa,
                &targets,
                &modes,
                sequences,
                unit_rows,
            )?;

            assert_eq!(
                adm_geom.unit_rows, fam_layout.page_rows as u64,
                "gpus={gpus} attn={attention:?} formats={formats:?}: unit_rows mismatch"
            );
            assert_eq!(
                adm_geom.page_bytes, fam_layout.page_bytes as u64,
                "gpus={gpus} attn={attention:?} formats={formats:?}: page_bytes mismatch"
            );
            assert_eq!(
                adm_geom.mark_bytes, fam_layout.mark_bytes as u64,
                "gpus={gpus} attn={attention:?} formats={formats:?}: mark_bytes mismatch"
            );
            let rank0_page = ranks[0].page_bytes_total() as u64;
            let rank0_mark = ranks[0].layout.mark_bytes_per_slot as u64;
            if gpus == 2 && attention == AttentionPlacement::Heads {
                assert_eq!(adm_geom.page_bytes, 2 * rank0_page);
                assert_eq!(adm_geom.mark_bytes, 2 * rank0_mark);
            } else if gpus == 2 && attention == AttentionPlacement::Context {
                assert_eq!(adm_geom.unit_rows, PAGE_ROWS as u64);
                assert_eq!(adm_geom.page_bytes, rank0_page);
                assert_eq!(adm_geom.mark_bytes, 2 * rank0_mark);
            }

            // Exercise TP2 Heads AND TP2 Context end-to-end under BOTH HostDdr5 and Spark.
            if gpus == 2 && matches!(attention, AttentionPlacement::Heads | AttentionPlacement::Context) {
                let device_ids = [0i32, 1i32];
                for min_tokens in [64usize, 8192usize] {
                    let host_quota = 256u64 << 20;
                    let entries = 16usize;

                    // (a) HostDdr5: planner plan -> build_shared_kv_tier_runtime_with_plan -> receipt verifier!
                    let ddr5_plan = cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                        KvTierPlanMode::HostDdr5,
                        host_quota,
                        true,
                        0,
                        adm_geom,
                        entries as u64,
                        Some(min_tokens as u64),
                    )?;
                    let mut prefix_args = PrefixArgs::sidecar_device_only(1);
                    prefix_args.kv_tier = KvTierModeArg::HostDdr5;
                    prefix_args.host_cache_bytes = crate::shared::prefix::HostBudget::Bytes(host_quota);
                    prefix_args.prefix_cache_entries = entries;
                    prefix_args.prefix_cache_min_tokens = min_tokens;
                    let mut host_cfg = cuteafd_hostcache::config::Config::default();
                    host_cfg.bytes = host_quota;
                    let host_engine = HostCopyEngine::registered_retained(
                        &library,
                        vec![],
                        family.snapshot_owners(),
                    )?;
                    let host = HostCopyEngine::prepare_for_kv_tier(
                        prefix_args.kv_tier,
                        Some((host_cfg, host_engine)),
                    )?;
                    let mut cache: PrefixCache<HostCopyEngine<'_>> = PrefixCache::new(
                        fam_layout,
                        PrefixConfig {
                            entries,
                            mark_slots: 3,
                            keep_logits: true,
                            min_tokens,
                        },
                        host,
                    )?;
                    let rt = build_shared_kv_tier_runtime_with_plan(
                        &prefix_args,
                        &family,
                        &mut cache,
                        Some(ddr5_plan),
                    )?
                    .expect("HostDdr5 KvTierRuntime");
                    let receipt_report = verify_startup_allocation_receipts_against_plan(
                        &rt,
                        &cache,
                        &device_ids,
                        &ddr5_plan,
                    )?;
                    assert_eq!(receipt_report.pinned_chunk_bytes, ddr5_plan.total_pinned_bytes);
                    assert_eq!(receipt_report.pinned_chunk_count, ddr5_plan.total_chunk_count());

                    // (b) Spark: verify planner plan == runtime plan over `family.layout()`,
                    //     mark_segments byte sum == rank-summed mark_bytes, AND live
                    //     `OwnedCudaMarkSideVault` receipts match exact slots/bytes/chunk sizes!
                    for spark_vault_units in [32u64, 4096u64] {
                        let spark_plan = cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                            KvTierPlanMode::Spark,
                            host_quota,
                            true,
                            spark_vault_units,
                            adm_geom,
                            entries as u64,
                            Some(min_tokens as u64),
                        )?;
                        let runtime_spark_plan = plan_kv_tier_host_vault(KvTierHostVaultRequest {
                            mode: KvTierPlanMode::Spark,
                            host_quota_bytes: host_quota,
                            explicit_host_budget: true,
                            spark_vault_units,
                            native_unit_rows: fam_layout.page_rows as u16,
                            min_tokens: min_tokens as u64,
                            page_bytes: fam_layout.page_bytes as u64,
                            mark_bytes: fam_layout.mark_bytes as u64,
                            cache_max_entries: entries as u64,
                        })?;
                        assert_eq!(
                            spark_plan, runtime_spark_plan,
                            "TP2 {attention:?} Spark plan mismatch (formats={formats:?} min_tokens={min_tokens} units={spark_vault_units})"
                        );
                        let mark_segs = family.mark_segments(MarkSlot(0));
                        let seg_bytes: usize = mark_segs.iter().map(|s| s.bytes).sum();
                        assert_eq!(seg_bytes, fam_layout.mark_bytes);
                        let mark_cuda = CudaCopyEngine::registered_retained(
                            &library,
                            vec![],
                            family.mark_snapshot_owners(),
                        )?;
                        mark_cuda.check_registered(&mark_segs)?;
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
                        let coord = CoordinatorDevices::new(&device_ids)
                            .map_err(|e| anyhow::anyhow!("{e}"))?;
                        let mut inv = Inventory::new(
                            coord,
                            "host.prefix",
                            Lifetime::RESIDENT,
                            Category::Prefix,
                            "host prefix cache",
                        );
                        <OwnedCudaMarkSideVault<'_> as MarkSideVault<HostCopyEngine<'_>>>::allocation_receipts(
                            &mv,
                            &mut inv,
                            "kv_tier_marks",
                        )?;
                        let mut pinned_chunks: Vec<u64> = inv
                            .receipts
                            .into_iter()
                            .filter(|r| r.allocation.location == Location::PINNED)
                            .map(|r| r.allocation.bytes)
                            .collect();
                        pinned_chunks.sort_unstable();
                        let mut expected_chunks = spark_plan.pinned_chunk_sizes();
                        expected_chunks.sort_unstable();
                        assert_eq!(pinned_chunks, expected_chunks);
                    }
                }
            }
        }
        Ok(())
    }
}
