//! Row metadata for E2's ordinary HCA prefill/decode writers and reader.
//! New SWA rows remain disjoint until attention and pool emission complete;
//! only the final 128 rows of each span are then committed to its ring.
use anyhow::{ensure, Context, Result};
use cuteafd_loader::families::ernie55_flash::kv::HCA_SOURCE_PAGE;
use cuteafd_loader::families::ernie55_flash::execution::TargetCacheGeometry;
use cuteafd_engine::prefix::{FamilyLayout, MarkStore, PageOwners};
use cuteafd_core::prefix::ReuseRule;

const WINDOW: usize = 128;

pub(crate) fn prefix_layout(ranks: &[TargetCacheGeometry]) -> Result<FamilyLayout> {
    let first = ranks.first().context("ERNIE prefix needs a coordinator")?;
    ensure!(ranks.iter().all(|r| r.pages == first.pages && r.slots == first.slots && r.marks == first.marks),
        "ERNIE prefix geometry differs across coordinator ranks");
    Ok(FamilyLayout {
        page_rows: HCA_SOURCE_PAGE, pages: first.pages,
        page_bytes: ranks.iter().map(|r| r.page_bytes() as usize).sum(),
        mark_bytes: ranks.iter().map(|r| r.mark_bytes() as usize).sum(),
        draft_bytes: 0, draft_page_bytes: 0,
        rule: ReuseRule::EXACT, mark_store: MarkStore::Arena,
        page_owners: PageOwners::Uniform,
    })
}

pub(crate) struct Span<'a> {
    /// Stable slot in the pending planes and SWA ring.
    pub slot: usize,
    pub start: usize,
    pub rows: usize,
    /// Physical compressed pages indexed by source position / 256.
    pub pages: &'a [u32],
}

/// E2 metadata for one ordered prefill unit (or ordinary decode batch).
/// All input spans use distinct state slots. Positions are absolute; compressed
/// page ownership is the shared prefix allocation, never a ring index.
pub(crate) struct HcaBatch {
    pub positions: Vec<i32>,
    pub sequence_ids: Vec<i32>,
    pub compressed_pages: Vec<i32>,
    pub table_stride: usize,
    pub compressor: Vec<[i32; 5]>,
    pub swa_write_slots: Vec<i32>,
    pub swa_read_slots: Vec<[i32; WINDOW]>,
    /// (temporary record, committed ring record), applied after all reads.
    pub swa_commit: Vec<(i32, i32)>,
}

impl HcaBatch {
    /// Convert the shared prefill executor's packed unit to E2 row metadata.
    /// The initial frontier is fixed at call entry, independent of how many
    /// older units have completed; the shared schedule enforces causal layer
    /// order. Singleton unit offsets are relative to the submitted span.
    pub fn for_unit(unit: &crate::shared::prefill_pipeline::Unit, placements: &[Placement],
        initial: &[usize], state_slots: usize, table_stride: usize,
        pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Self> {
        let span = |seq: usize, start: usize, rows: usize| -> Result<Span<'_>> {
            let p = placements.get(seq).context("ERNIE prefill sequence")?;
            ensure!(start >= *initial.get(seq).context("ERNIE prefill initial frontier")?,
                "ERNIE unit precedes submission origin");
            Self::check_pages(&p.units, start, rows, pool)?;
            Ok(Span { slot: p.slot, start, rows, pages: &p.units })
        };
        let spans = if unit.segments.is_empty() {
            let start = initial.get(unit.sequence).context("ERNIE prefill initial frontier")?
                .checked_add(unit.rows.start).context("ERNIE prefill source position")?;
            vec![span(unit.sequence, start, unit.rows.len())?]
        } else {
            let mut spans = Vec::new();
            let mut offset = 0;
            for segment in &unit.segments {
                ensure!(segment.rows.start == offset && segment.rows.len() == segment.tokens.len(),
                    "ERNIE packed unit row origins");
                spans.push(span(segment.sequence, segment.tokens.start, segment.tokens.len())?);
                offset = segment.rows.end;
            }
            ensure!(offset == unit.rows.len(), "ERNIE packed unit extent");
            spans
        };
        Self::new(&spans, state_slots, table_stride)
    }

    /// Shared Qwen scheduler's ordinary append/verify input after prefix COW.
    /// No frontier is published here: the completed forward owns that commit.
    pub fn for_decode(sequences: &[(&mut Placement, &[u32])],
        pool: &cuteafd_engine::prefix::RefPagePool, state_slots: usize, table_stride: usize) -> Result<Self> {
        let spans = sequences.iter().map(|(p, tokens)| {
            ensure!(!p.pending && p.len == p.state_len && !tokens.is_empty(), "ERNIE ordinary append frontier");
            Self::check_pages(&p.units, p.len, tokens.len(), pool)?;
            Ok(Span { slot: p.slot, start: p.len, rows: tokens.len(), pages: &p.units })
        }).collect::<Result<Vec<_>>>()?;
        Self::new(&spans, state_slots, table_stride)
    }

    fn check_pages(units: &[u32], start: usize, rows: usize,
        pool: &cuteafd_engine::prefix::RefPagePool) -> Result<()> {
        ensure!(!pool.is_parity() && rows > 0, "ERNIE uses uniform ordinary prefix pages");
        let end = start.checked_add(rows).context("ERNIE append extent")?;
        let pages = end.div_ceil(HCA_SOURCE_PAGE);
        ensure!(pages <= units.len(), "ERNIE append page table");
        for &page in &units[..pages] {
            ensure!((page as usize) < pool.capacity() + pool.reserved() && pool.refs(page) > 0,
                "ERNIE visible page ownership");
        }
        for &page in &units[start / HCA_SOURCE_PAGE..pages] {
            ensure!(pool.refs(page) == 1, "ERNIE append requires private writable pages");
        }
        Ok(())
    }

    pub fn new(spans: &[Span<'_>], state_slots: usize, table_stride: usize) -> Result<Self> {
        ensure!(!spans.is_empty() && state_slots > 0 && table_stride > 0, "ERNIE HCA batch geometry");
        let mut batch = Self {
            positions: Vec::new(), sequence_ids: Vec::new(),
            compressed_pages: vec![-1; spans.len() * table_stride], table_stride,
            compressor: Vec::new(), swa_write_slots: Vec::new(), swa_read_slots: Vec::new(),
            swa_commit: Vec::new(),
        };
        let mut seen = vec![false; state_slots];
        let ring_records = state_slots * WINDOW;
        let narrow = |v: usize| -> Result<i32> { Ok(i32::try_from(v)?) };
        for (seq, span) in spans.iter().enumerate() {
            ensure!(span.slot < state_slots && !seen[span.slot] && span.rows > 0,
                "ERNIE HCA requires one nonempty span per state slot");
            seen[span.slot] = true;
            let end = span.start.checked_add(span.rows).context("ERNIE span extent")?;
            let live_pages = end.div_ceil(HCA_SOURCE_PAGE);
            ensure!(live_pages <= span.pages.len() && live_pages <= table_stride,
                "ERNIE HCA span has insufficient page table");
            let first = batch.positions.len();
            let last = first + span.rows;
            for (dst, &page) in batch.compressed_pages[seq * table_stride..].iter_mut().zip(&span.pages[..live_pages]) {
                *dst = i32::try_from(page)?;
            }
            for pos in span.start..end {
                let row = first + pos - span.start;
                let transient = narrow(ring_records + row)?;
                let compressed = if pos % WINDOW == WINDOW - 1 {
                    let page = span.pages[pos / HCA_SOURCE_PAGE] as usize;
                    narrow(page * 2 + (pos % HCA_SOURCE_PAGE) / WINDOW)?
                } else { -1 };
                batch.positions.push(narrow(pos)?);
                batch.sequence_ids.push(narrow(seq)?);
                batch.compressor.push([narrow(pos)?, narrow(span.slot)?, narrow(first)?, narrow(last)?, compressed]);
                batch.swa_write_slots.push(transient);
                let mut slots = [-1; WINDOW];
                let begin = (pos + 1).saturating_sub(WINDOW);
                for (i, key) in (begin..=pos).enumerate() {
                    slots[i] = if key < span.start {
                        narrow(span.slot * WINDOW + key % WINDOW)?
                    } else {
                        narrow(ring_records + first + key - span.start)?
                    };
                }
                batch.swa_read_slots.push(slots);
                if pos >= end.saturating_sub(WINDOW) {
                    batch.swa_commit.push((transient, narrow(span.slot * WINDOW + pos % WINDOW)?));
                }
            }
        }
        Ok(batch)
    }
}

/// MLA uses the very same ordinary causal span/page schedule as HCA. Only
/// the producer write slot is separate from the nonnegative phase position.
pub(crate) struct MlaBatch {
    pub positions: Vec<i32>,
    pub sequence_ids: Vec<i32>,
    pub pages: Vec<i32>,
    pub slots: Vec<i32>,
    pub table_stride: usize,
    pub width: usize,
}

impl MlaBatch {
    pub fn from_hca(batch: &HcaBatch, pool_pages: usize, context: usize) -> Result<Self> {
        ensure!(!batch.positions.is_empty() && batch.positions.len() == batch.sequence_ids.len(), "ERNIE MLA ordinary rows");
        let mut slots = Vec::with_capacity(batch.positions.len());
        let mut width = 1;
        for (&pos, &seq) in batch.positions.iter().zip(&batch.sequence_ids) {
            let pos = usize::try_from(pos)?;
            let seq = usize::try_from(seq)?;
            ensure!(pos < context && pos / HCA_SOURCE_PAGE < batch.table_stride, "ERNIE MLA phase/page extent");
            let page = usize::try_from(*batch.compressed_pages.get(seq * batch.table_stride + pos / HCA_SOURCE_PAGE)
                .context("ERNIE MLA page mapping")?)?;
            ensure!(page < pool_pages, "ERNIE MLA physical page");
            slots.push(i32::try_from(page * HCA_SOURCE_PAGE + pos % HCA_SOURCE_PAGE)?);
            let prefix = (pos + 1).saturating_sub(WINDOW);
            if prefix > 2048 { width = width.max(prefix); }
        }
        Ok(Self { positions: batch.positions.clone(), sequence_ids: batch.sequence_ids.clone(),
            pages: batch.compressed_pages.clone(), slots, table_stride: batch.table_stride, width })
    }

    /// A padded row is a duplicate read of a visible ordinary record. It
    /// must still rotate using a valid absolute phase and must never write
    /// into either cache bank. No sentinel phase IDs.
    pub fn pad_to(&mut self, rows: usize) -> Result<()> {
        ensure!(rows >= self.positions.len(), "ERNIE MLA padding extent");
        let pos = *self.positions.last().context("ERNIE MLA padding row")?;
        let seq = *self.sequence_ids.last().context("ERNIE MLA padding sequence")?;
        self.positions.resize(rows, pos);
        self.sequence_ids.resize(rows, seq);
        self.slots.resize(rows, -1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_chunk_boundary_and_ring_wrap() -> Result<()> {
        let pages = [4, 7];
        let batch = HcaBatch::new(&[Span { slot: 1, start: 126, rows: 4, pages: &pages }], 2, 2)?;
        assert_eq!(batch.positions, [126, 127, 128, 129]);
        assert_eq!(batch.compressor, [[126, 1, 0, 4, -1], [127, 1, 0, 4, 8],
            [128, 1, 0, 4, -1], [129, 1, 0, 4, -1]]);
        assert_eq!(batch.swa_read_slots[1][127], 257);
        assert_eq!(batch.swa_read_slots[2][0], 129);
        assert_eq!(batch.swa_read_slots[2][127], 258);
        assert_eq!(batch.swa_commit, [(256, 254), (257, 255), (258, 128), (259, 129)]);
        Ok(())
    }

    #[test]
    fn ordinary_prefix_restores_pending_planes_and_completed_hca_group() -> Result<()> {
        use crate::shared::prefix::CudaCopyEngine;
        use cuteafd_engine::prefix::{After, PrefixCache, PrefixConfig, SnapshotKind};
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader::families::ernie55_flash::{Ernie55FlashConfig, KvFormats};
        // CPU-only native fixture: test exact storage movement, not model
        // arithmetic. A committed 129-token prefix has one complete HCA
        // group and one new pending token.
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let device = crate::shared::memory::device::Device { library: &library, id: 0 };
        let stream = Rc::new(Stream::new(device)?);
        let config = Ernie55FlashConfig::from_hf(&serde_json::from_str(include_str!(concat!(env!("CARGO_MANIFEST_DIR"),
            "/../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json"
        )))?)?;
        let geometry = TargetCacheGeometry::new(&config, 0, 1, 8, 2, 2, KvFormats::DEFAULT)?;
        let rank = Rc::new(CacheRank::new(vec![stream], geometry, 256)?);
        let family = TargetPrefix::new(vec![rank.clone()])?;
        let mut cache: PrefixCache<CudaCopyEngine<'_>> = PrefixCache::new(family.layout(),
            PrefixConfig { entries: 2, mark_slots: 2, keep_logits: true, min_tokens: 1 }, None)?;
        let tokens: Vec<u32> = (1..=129).collect();
        let mut source = cache.admit(&family, &tokens, 256, false, |units| Placement {
            units, slot: 0, len: 0, state_len: 0, pending: false,
        })?.placement;
        rank.copies.drain()?;
        // Ordinary initialized F32 pending values for a single current token.
        // The rest of the slot retains its normal initialized state.
        let (kv, score) = rank.pending_planes(0)?;
        let value = 0.25f32.to_le_bytes().repeat(512);
        let gate = 0.125f32.to_le_bytes().repeat(512);
        let row = 128 * 512 * 4;
        library.copy_h2d(slice_buf(kv, row, value.len())?, &value)?;
        library.copy_h2d(slice_buf(score, row, gate.len())?, &gate)?;
        let page = rank.compressed_bank(0)?;
        let source_page = source.units[0] as usize * hca_page_bytes(WINDOW);
        let record = 0x3cu8; // ordinary finite E4M3 payload
        let payload = vec![record; 448];
        library.copy_h2d(slice_buf(page, source_page, payload.len())?, &payload)?;
        let scales = vec![127u8; 7];
        library.copy_h2d(slice_buf(page, source_page + 1152, 7)?, &scales)?;
        let (mla, index) = rank.mla_banks(0)?;
        assert_eq!(mla.bytes, 8 * HCA_SOURCE_PAGE * 656);
        assert_eq!(index.bytes, 8 * HCA_SOURCE_PAGE * 132);
        // Ordinary finite FP8 records with native F32 scale and BF16 rope.
        let mut mla_record = vec![0x3cu8;512];
        mla_record.extend(0.25f32.to_le_bytes().repeat(4));
        mla_record.extend(0x3e80u16.to_le_bytes().repeat(64));
        let mut index_record = vec![0x3cu8;128];
        index_record.extend(0.5f32.to_le_bytes());
        let token_slot = source.units[0] as usize * HCA_SOURCE_PAGE + 128;
        library.copy_h2d(slice_buf(mla, token_slot * 656, 656)?, &mla_record)?;
        library.copy_h2d(slice_buf(index, token_slot * 132, 132)?, &index_record)?;
        source.len = tokens.len();
        source.state_len = tokens.len();
        source.pending = true;
        assert_eq!(family.commit_point(&source), 0);
        source.pending = false;
        assert_eq!(family.commit_point(&source), tokens.len());
        assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &source,
            After::from_logits(&[1.0, 0.0], true))?);
        let mut continuation = tokens.clone();
        continuation.push(130);
        let restored = cache.admit(&family, &continuation, 256, false, |units| Placement {
            units, slot: 1, len: 0, state_len: 0, pending: false,
        })?;
        assert_eq!(restored.resume, 129);
        assert_eq!(restored.placement.state_len, 129);
        rank.copies.drain()?;
        let mut actual = vec![0u8; value.len()];
        library.copy_d2h_quiescent(&mut actual, slice_buf(kv, STATE_PLANE_BYTES + row, value.len())?)?;
        assert_eq!(actual, value);
        library.copy_d2h_quiescent(&mut actual, slice_buf(score, STATE_PLANE_BYTES + row, gate.len())?)?;
        assert_eq!(actual, gate);
        let restored_page = restored.placement.units[0] as usize * hca_page_bytes(WINDOW);
        let mut actual_payload = vec![0; payload.len()];
        library.copy_d2h_quiescent(&mut actual_payload, slice_buf(page, restored_page, payload.len())?)?;
        assert_eq!(actual_payload, payload);
        let mut actual_scale = vec![0; scales.len()];
        library.copy_d2h_quiescent(&mut actual_scale, slice_buf(page, restored_page + 1152, scales.len())?)?;
        assert_eq!(actual_scale, scales);
        let token_slot = restored.placement.units[0] as usize * HCA_SOURCE_PAGE + 128;
        for (bank, bytes, expected) in [(mla, 656, mla_record), (index, 132, index_record)] {
            let mut actual = vec![0u8; bytes];
            library.copy_d2h_quiescent(&mut actual, slice_buf(bank, token_slot * bytes, bytes)?)?;
            assert_eq!(actual, expected);
        }
        cache.release(&family, &restored.placement.units)?;
        cache.release(&family, &source.units)?;
        Ok(())
    }

    #[test]
    fn packed_shared_prefill_uses_absolute_segment_positions() -> Result<()> {
        use crate::shared::prefill_pipeline::{Unit, UnitSegment};
        let mut pool = cuteafd_engine::prefix::RefPagePool::new(16, HCA_SOURCE_PAGE);
        let placements = [
            Placement { units: pool.alloc(2)?, slot: 0, len: 128, state_len: 128, pending: false },
            Placement { units: pool.alloc(1)?, slot: 1, len: 10, state_len: 10, pending: false },
        ];
        let unit = Unit { index: 0, sequence: 0, rows: 0..4, layers: 0..43,
            slot: 0, barrier: false, segments: vec![
                UnitSegment { sequence: 0, rows: 0..2, tokens: 128..130, prompt_end: true,
                    snapshot: true, head: true },
                UnitSegment { sequence: 1, rows: 2..4, tokens: 10..12, prompt_end: true,
                    snapshot: true, head: true },
            ] };
        let batch = HcaBatch::for_unit(&unit, &placements, &[128, 10], 2, 2, &pool)?;
        assert_eq!(batch.positions, [128,129,10,11]);
        assert_eq!(batch.sequence_ids, [0,0,1,1]);
        Ok(())
    }

    #[test]
    fn multirow_prefill_reads_its_own_staged_window() -> Result<()> {
        let batch = HcaBatch::new(&[
            Span { slot: 0, start: 0, rows: 257, pages: &[4, 7] },
            Span { slot: 1, start: 128, rows: 1, pages: &[3] },
        ], 2, 2)?;
        assert_eq!(batch.compressor[255], [255, 0, 0, 257, 9]);
        assert_eq!(batch.compressor[257], [128, 1, 257, 258, -1]);
        assert_eq!(batch.swa_read_slots[256][0], 385);
        assert_eq!(batch.swa_read_slots[256][127], 512);
        assert_eq!(batch.swa_commit.len(), 129);
        assert_eq!(batch.compressed_pages, [4, 7, 3, -1]);
        Ok(())
    }
}

use crate::shared::memory::{device::{Allocation, Stream}, Tag};
use crate::shared::prefix::{PrefixCopies, Reader};
use crate::families::hy4_common::weights::slice_buf;
use cuteafd_engine::prefix::{BoxError, MarkSlot, PrefixFamily, TailCopy};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader::families::ernie55_flash::kv::{hca_page_bytes, HCA_RECORD_BYTES, INDEXER_KEY_BYTES};
use std::rc::Rc;

const STATE_PLANE_BYTES: usize = 256 * 512 * 4;
const RING_BYTES: usize = WINDOW * HCA_RECORD_BYTES;

/// Named physical owners on one rank. Stage records are adjacent to each
/// layer's committed SWA bank because E2 uses a single SWA base address.
pub(crate) struct CacheRank<'a> {
    copies: PrefixCopies<'a>,
    _readers: Vec<Rc<Stream<'a>>>,
    geometry: TargetCacheGeometry,
    stage_rows: usize,
    mla: Allocation<'a>,
    index: Allocation<'a>,
    compressed: Allocation<'a>,
    swa: Allocation<'a>,
    pending_kv: Allocation<'a>,
    pending_score: Allocation<'a>,
    marks: Option<Allocation<'a>>,
}

impl<'a> CacheRank<'a> {
    pub fn new(readers: Vec<Rc<Stream<'a>>>, geometry: TargetCacheGeometry, stage_rows: usize) -> Result<Self> {
        let device = readers.first().context("ERNIE cache requires a reader stream")?.device;
        ensure!(readers.iter().all(|s| s.device.id == device.id && std::ptr::eq(s.device.library, device.library)),
            "ERNIE cache rank readers differ");
        ensure!(stage_rows > 0, "ERNIE SWA staging requires rows");
        let k = geometry.kv;
        let allocate = |bytes: u64, name| Allocation::new(device, usize::try_from(bytes)?, Tag::kv(name));
        let tokens = geometry.pages as u64 * HCA_SOURCE_PAGE as u64;
        let mla = allocate(k.mla_bytes(tokens), "ernie55_flash/mla")?;
        let index = allocate(k.indexer_bytes(tokens), "ernie55_flash/index")?;
        let compressed = allocate(k.hca_bytes(tokens), "ernie55_flash/hca")?;
        let swa = allocate(k.swa_ring_bytes() * geometry.slots as u64
            + geometry.swa_stage_bytes(stage_rows), "ernie55_flash/swa")?;
        let pending = k.pending_bytes() * geometry.slots as u64 / 2;
        let pending_kv = allocate(pending, "ernie55_flash/pending-kv")?;
        let pending_score = allocate(pending, "ernie55_flash/pending-score")?;
        let marks = if geometry.marks > 0 {
            Some(Allocation::new(device, usize::try_from(geometry.snapshot_bytes())?, Tag::prefix("ernie55_flash/marks"))?)
        } else { None };
        let copies = PrefixCopies::new(device.library, vec![readers.iter()
            .map(|s| Reader { device: s.device.id, stream: s.raw }).collect()])?;
        copies.ordered(0, |stream| {
            for a in [&mla, &index, &compressed, &swa, &pending_kv, &pending_score].into_iter().chain(marks.iter()) {
                // SAFETY: newly allocated owned device storage, ordered before reader use.
                unsafe { device.library.cuda_zero_bytes_async(a.buffer, a.buffer.bytes, stream)? };
            }
            Ok(())
        })?;
        Ok(Self { copies, _readers: readers, geometry, stage_rows, mla, index, compressed,
            swa, pending_kv, pending_score, marks })
    }

    pub fn mla_format(&self) -> cuteafd_core::MlaKvLayout { self.geometry.kv.formats.mla }

    /// Native contiguous per-token records; identical physical page numbering
    /// in both banks and in ordinary prefix snapshots/tail copies.
    pub fn mla_banks(&self, owned_layer: usize) -> Result<(Buffer, Buffer)> {
        ensure!(owned_layer < self.geometry.kv.owned_mla_layers, "ERNIE owned MLA layer");
        let tokens = self.geometry.pages * HCA_SOURCE_PAGE;
        let mla = tokens * self.geometry.kv.formats.mla.record_bytes();
        let index = tokens * INDEXER_KEY_BYTES;
        Ok((slice_buf(self.mla.buffer, owned_layer * mla, mla)?,
            slice_buf(self.index.buffer, owned_layer * index, index)?))
    }

    pub fn mla_batch(&self, batch: &HcaBatch, context: usize) -> Result<MlaBatch> {
        MlaBatch::from_hca(batch, self.geometry.pages, context)
    }

    pub fn swa_bank(&self, layer: usize) -> Result<Buffer> {
        ensure!(layer < self.geometry.kv.hca_layers, "ERNIE HCA layer");
        let bytes = self.geometry.slots * RING_BYTES + self.stage_rows * HCA_RECORD_BYTES;
        slice_buf(self.swa.buffer, layer * bytes, bytes)
    }

    /// Commit the latest ordinary rows only after their attention has read
    /// the staging area. No host wait, and the next unit on the same stream
    /// sees the resulting ring.
    pub fn commit_swa(&self, layer: usize, batch: &HcaBatch, stream: &Stream<'_>) -> Result<()> {
        let bank = self.swa_bank(layer)?;
        ensure!(batch.positions.len() <= self.stage_rows, "ERNIE SWA unit exceeds staging capacity");
        let ring_records = self.geometry.slots * WINDOW;
        let mut runs = batch.swa_commit.iter().peekable();
        while let Some(&(from,to)) = runs.next() {
            let (from, to) = (usize::try_from(from)?, usize::try_from(to)?);
            let mut count = 1usize;
            while runs.peek().is_some_and(|&&(next_from, next_to)|
                next_from as usize == from + count && next_to as usize == to + count) {
                runs.next();
                count += 1;
            }
            ensure!(from >= ring_records && to + count <= ring_records, "ERNIE SWA copy geometry");
            let bytes = count * HCA_RECORD_BYTES;
            let src = slice_buf(bank, from * HCA_RECORD_BYTES, bytes)?;
            let dst = slice_buf(bank, to * HCA_RECORD_BYTES, bytes)?;
            // SAFETY: disjoint ring and staging views of the retained owner;
            // contiguous runs stop at every wrap or noncontiguous span.
            unsafe { stream.device.library.copy_d2d_async(dst, src, bytes, stream.raw)? };
        }
        Ok(())
    }

    pub fn pending_planes(&self, layer: usize) -> Result<(Buffer, Buffer)> {
        ensure!(layer < self.geometry.kv.hca_layers, "ERNIE HCA layer");
        let bytes = self.geometry.slots * STATE_PLANE_BYTES;
        Ok((slice_buf(self.pending_kv.buffer, layer * bytes, bytes)?,
            slice_buf(self.pending_score.buffer, layer * bytes, bytes)?))
    }

    pub fn compressed_bank(&self, layer: usize) -> Result<Buffer> {
        ensure!(layer < self.geometry.kv.hca_layers, "ERNIE HCA layer");
        let bytes = self.geometry.pages * hca_page_bytes(WINDOW);
        slice_buf(self.compressed.buffer, layer * bytes, bytes)
    }

    fn live_state(&self, slot: usize) -> Result<Vec<Buffer>> {
        ensure!(slot < self.geometry.slots, "ERNIE cache slot");
        let mut views = Vec::new();
        for layer in 0..self.geometry.kv.hca_layers {
            views.push(slice_buf(self.swa_bank(layer)?, slot * RING_BYTES, RING_BYTES)?);
            let (kv, score) = self.pending_planes(layer)?;
            for plane in [kv, score] {
                views.push(slice_buf(plane, slot * STATE_PLANE_BYTES, STATE_PLANE_BYTES)?);
            }
        }
        Ok(views)
    }

    fn mark(&self, slot: usize) -> Result<Buffer> {
        ensure!(slot < self.geometry.marks, "ERNIE snapshot slot");
        let bytes = usize::try_from(self.geometry.mark_bytes())?;
        slice_buf(self.marks.as_ref().context("ERNIE mark arena")?.buffer, slot * bytes, bytes)
    }

    fn reset(&self, slot: usize) -> Result<()> {
        let views = self.live_state(slot)?;
        let device = self._readers[0].device;
        self.copies.ordered(0, |stream| {
            for view in &views {
                // SAFETY: views are owned by this rank; PrefixCopies orders all readers.
                unsafe { device.library.cuda_zero_bytes_async(*view, view.bytes, stream)? };
            }
            Ok(())
        })
    }

    fn state_copy(&self, slot: usize, mark_slot: usize, capture: bool) -> Result<()> {
        let mark = self.mark(mark_slot)?;
        let mut offset = 0;
        let mut copies = Vec::new();
        for live in self.live_state(slot)? {
            let saved = slice_buf(mark, offset, live.bytes)?;
            copies.push(if capture { (0, saved, live) } else { (0, live, saved) });
            offset += live.bytes;
        }
        ensure!(offset == mark.bytes, "ERNIE mark extent");
        // SAFETY: active and mark arenas are distinct, retained and reader-fenced.
        unsafe { self.copies.copy_d2d(&copies) }
    }

    /// Segments of one physical logical page, ordered identically for host
    /// snapshots and exact tail copies. Index keys have no compression.
    fn page_views(&self, page: usize) -> Result<Vec<Buffer>> {
        ensure!(page < self.geometry.pages, "ERNIE cache page");
        let mut views = Vec::new();
        for layer in 0..self.geometry.kv.owned_mla_layers {
            for (bank, bytes) in [(self.mla.buffer, HCA_SOURCE_PAGE * self.geometry.kv.formats.mla.record_bytes()),
                (self.index.buffer, HCA_SOURCE_PAGE * INDEXER_KEY_BYTES)] {
                views.push(slice_buf(bank, (layer * self.geometry.pages + page) * bytes, bytes)?);
            }
        }
        for layer in 0..self.geometry.kv.hca_layers {
            let bytes = hca_page_bytes(WINDOW);
            views.push(slice_buf(self.compressed_bank(layer)?, page * bytes, bytes)?);
        }
        Ok(views)
    }

    fn copy_tail(&self, from: usize, to: usize, rows: usize) -> Result<()> {
        ensure!(from != to && (1..=HCA_SOURCE_PAGE).contains(&rows), "ERNIE prefix tail geometry");
        let mut copies = Vec::new();
        for (index, (src, dst)) in self.page_views(from)?.into_iter().zip(self.page_views(to)?).enumerate() {
            let segments = if index < 2 * self.geometry.kv.owned_mla_layers {
                vec![(0, rows * (src.bytes / HCA_SOURCE_PAGE))]
            } else {
                TargetCacheGeometry::hca_tail_segments(rows).into_iter().collect()
            };
            for (offset, bytes) in segments {
                if bytes > 0 {
                    copies.push((0, slice_buf(dst, offset, bytes)?, slice_buf(src, offset, bytes)?));
                }
            }
        }
        // SAFETY: distinct pages, with order against all registered readers.
        unsafe { self.copies.copy_d2d(&copies) }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Placement {
    pub units: Vec<u32>,
    pub slot: usize,
    pub len: usize,
    pub state_len: usize,
    /// Live SWA/compressor planes have uncommitted writes for a submission.
    pub pending: bool,
}

impl crate::shared::qwen::scheduler::Placement for Placement {
    fn len(&self) -> usize { self.len }
    fn set_len(&mut self, len: usize) { self.len = len; }
    fn units(&self) -> &[u32] { &self.units }
    fn slot(&self) -> i32 { self.slot as i32 }
    fn spans(&self) -> &[cuteafd_core::MediaSpan] { &[] }
}

/// An exact target-only PrefixFamily for the shared Qwen scheduler. Causal
/// frontier publication remains the forward executor's responsibility.
#[derive(Clone)]
pub(crate) struct TargetPrefix<'a> {
    ranks: Vec<Rc<CacheRank<'a>>>,
    layout: FamilyLayout,
}

impl<'a> TargetPrefix<'a> {
    pub fn new(ranks: Vec<Rc<CacheRank<'a>>>) -> Result<Self> {
        let layout = prefix_layout(&ranks.iter().map(|r| r.geometry).collect::<Vec<_>>())?;
        ensure!(matches!(ranks.len(), 1 | 2) && ranks.iter().all(|r| r.geometry.kv.formats == ranks[0].geometry.kv.formats),
            "ERNIE prefix requires matching rank formats");
        Ok(Self { ranks, layout })
    }
    fn validate(&self, p: &Placement, len: usize) -> Result<()> {
        ensure!(p.slot < self.ranks[0].geometry.slots && len.div_ceil(HCA_SOURCE_PAGE) <= p.units.len()
            && p.units.iter().all(|&page| (page as usize) < self.layout.pages)
            && p.units.iter().collect::<std::collections::BTreeSet<_>>().len() == p.units.len(),
            "ERNIE placement differs from admitted capacity");
        Ok(())
    }
}

impl PrefixFamily for TargetPrefix<'_> {
    type Placement = Placement;
    fn record_format(&self) -> cuteafd_core::PrefixIdentity {
        use cuteafd_core::{KvRecords, KvSplit, PrefixIdentity};
        PrefixIdentity::new("ernie55_flash_hca_c128_v1", KvRecords::mla(self.ranks[0].geometry.kv.formats.mla))
            .with_split(KvSplit::layers(self.ranks.len()))
    }
    fn layout(&self) -> FamilyLayout { self.layout }
    fn pages<'p>(&self, p: &'p Placement) -> &'p [u32] { &p.units }
    fn bind(&self, p: &mut Placement) -> std::result::Result<(), BoxError> {
        self.validate(p, p.len)?;
        for rank in &self.ranks { rank.reset(p.slot)?; }
        p.state_len = 0;
        p.pending = false;
        Ok(())
    }
    fn discard(&self, p: &mut Placement) -> std::result::Result<(), BoxError> {
        for rank in &self.ranks { rank.reset(p.slot)?; }
        p.state_len = 0;
        p.pending = false;
        Ok(())
    }
    fn extend_pages(&self, p: &mut Placement, pages: &[u32]) -> std::result::Result<(), BoxError> {
        let mut next = p.clone();
        next.units.extend_from_slice(pages);
        self.validate(&next, next.len)?;
        p.units = next.units;
        Ok(())
    }
    fn commit_point(&self, p: &Placement) -> usize {
        if p.pending { 0 } else { p.len.min(p.state_len) }
    }
    fn capture(&self, mark: MarkSlot, p: &Placement, len: usize) -> std::result::Result<(), BoxError> {
        self.validate(p, len)?;
        if p.pending || len != p.len || len != p.state_len { return Err("ERNIE mark is not a committed frontier".into()); }
        for rank in &self.ranks { rank.state_copy(p.slot, mark.0 as usize, true)?; }
        Ok(())
    }
    fn restore(&self, mark: Option<MarkSlot>, p: &mut Placement, len: usize) -> std::result::Result<(), BoxError> {
        self.validate(p, len)?;
        let mark = mark.context("ERNIE exact prefix requires SWA and pending state")?;
        for rank in &self.ranks { rank.state_copy(p.slot, mark.0 as usize, false)?; }
        p.len = len;
        p.state_len = len;
        p.pending = false;
        Ok(())
    }
    fn copy_rows(&self, copy: TailCopy) -> std::result::Result<(), BoxError> {
        if copy.owner.is_some() { return Err("ERNIE pages are uniform across ranks".into()); }
        for rank in &self.ranks { rank.copy_tail(copy.from as usize, copy.to as usize, copy.rows)?; }
        Ok(())
    }
    fn drain(&self) -> std::result::Result<(), BoxError> {
        for rank in &self.ranks { rank.copies.drain()?; }
        Ok(())
    }
    fn page_segments(&self, page: u32) -> Vec<cuteafd_hostcache::copy::DeviceRange> {
        self.ranks.iter().flat_map(|rank| rank.page_views(page as usize).unwrap_or_default())
            .map(crate::shared::prefix::cuda_copy::range).collect()
    }
    fn mark_segments(&self, mark: MarkSlot) -> Vec<cuteafd_hostcache::copy::DeviceRange> {
        self.ranks.iter().filter_map(|rank| rank.mark(mark.0 as usize).ok())
            .map(crate::shared::prefix::cuda_copy::range).collect()
    }
}

#[test]
fn ordinary_mla_metadata_uses_prefix_pages_and_valid_padding() -> Result<()> {
    let pages: Vec<u32> = (10..20).rev().collect();
    let batch = HcaBatch::new(&[
        Span { slot: 2, start: 2175, rows: 3, pages: &pages },
        Span { slot: 0, start: 127, rows: 2, pages: &[3] },
    ], 4, 10)?;
    let mut mla = MlaBatch::from_hca(&batch, 32, 4096)?;
    assert_eq!(mla.positions, [2175,2176,2177,127,128]);
    assert_eq!(mla.sequence_ids, [0,0,0,1,1]);
    assert_eq!(mla.width, 2050);
    assert_eq!(mla.slots, [pages[8] as i32 * 256 + 127, pages[8] as i32 * 256 + 128,
        pages[8] as i32 * 256 + 129, 3*256+127, 3*256+128]);
    mla.pad_to(8)?;
    assert_eq!(&mla.positions[5..], &[128;3]);
    assert_eq!(&mla.sequence_ids[5..], &[1;3]);
    assert_eq!(&mla.slots[5..], &[-1;3]);
    Ok(())
}

#[test]
fn ordinary_decode_metadata_from_shared_prefix_pool() -> Result<()> {
    let mut pool = cuteafd_engine::prefix::RefPagePool::new(32, HCA_SOURCE_PAGE);
    let mut a = Placement { units: pool.alloc(10)?, slot: 4, len: 2176, state_len: 2176, pending: false };
    let mut b = Placement { units: pool.alloc(2)?, slot: 1, len: 255, state_len: 255, pending: false };
    let slots = [a.units[8] as i32 * 256 + 128, b.units[0] as i32 * 256 + 255, b.units[1] as i32 * 256];
    let batch = HcaBatch::for_decode(&[(&mut a, &[11]), (&mut b, &[12,13])], &pool, 8, 16)?;
    let mla = MlaBatch::from_hca(&batch, 32, 4096)?;
    assert_eq!(mla.positions, [2176,255,256]);
    assert_eq!(mla.slots, slots);
    assert_eq!(mla.width, 2049);
    assert_eq!((a.len,a.state_len,b.len,b.state_len), (2176,2176,255,255));
    Ok(())
}
