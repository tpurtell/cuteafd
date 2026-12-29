//! Row metadata for E2's ordinary HCA prefill/decode writers and reader.
//! New SWA rows remain disjoint until attention and pool emission complete;
//! only the final 128 rows of each span are then committed to its ring.
use anyhow::{ensure, Context, Result};
use cuteafd_loader_ernie55_flash::families::ernie55_flash::kv::HCA_SOURCE_PAGE;
use cuteafd_loader_ernie55_flash::families::ernie55_flash::execution::TargetCacheGeometry;
use cuteafd_engine::prefix::{FamilyLayout, MarkStore, PageOwners};
use cuteafd_core::prefix::ReuseRule;

const WINDOW: usize = 128;

pub fn prefix_layout(ranks: &[TargetCacheGeometry]) -> Result<FamilyLayout> {
    let first = ranks.first().context("ERNIE prefix needs a coordinator")?;
    let host = TargetCacheGeometry::host_geometry_for_ranks(ranks)?;
    Ok(FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::of(first.kv.formats.mla.is_bms(), true),
        page_rows: usize::try_from(host.unit_rows)?, pages: first.pages,
        page_bytes: usize::try_from(host.page_bytes)?,
        mark_bytes: usize::try_from(host.mark_bytes)?,
        draft_bytes: usize::try_from(host.draft_bytes)?, draft_page_bytes: 0,
        rule: ReuseRule::EXACT, mark_store: MarkStore::Arena,
        page_owners: if first.kv.context_rank.is_some() { PageOwners::Parity } else { PageOwners::Uniform },
    })
}

pub struct Span<'a> {
    /// Stable slot in the pending planes and SWA ring.
    pub slot: usize,
    pub start: usize,
    pub rows: usize,
    /// Physical compressed pages indexed by source position / 256.
    pub pages: &'a [u32],
}

/// One member of a batch as BMS pages see it (RFC #402 C4): its rows `start..start + rows` at
/// `first_row` of the launch, of a call ending at `end` (a prefill call; a decode or verify
/// window ends with its rows), on pool `units`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BmsMember {
    pub slot: usize,
    pub start: usize,
    pub rows: usize,
    pub end: usize,
    pub first_row: usize,
    pub units: Vec<u32>,
}

/// E2 metadata for one ordered prefill unit (or ordinary decode batch).
/// All input spans use distinct state slots. Positions are absolute; compressed
/// page ownership is the shared prefix allocation, never a ring index.
#[derive(Clone)]
pub struct HcaBatch {
    pub positions: Vec<i32>,
    pub sequence_ids: Vec<i32>,
    pub compressed_pages: Vec<i32>,
    pub table_stride: usize,
    pub compressor: Vec<[i32; 5]>,
    pub swa_write_slots: Vec<i32>,
    pub swa_read_slots: Vec<[i32; WINDOW]>,
    /// (temporary record, committed ring record), applied after all reads.
    pub swa_commit: Vec<(i32, i32)>,
    /// Members for BMS pages: their staging rows and, in prefill, their page seals.
    pub members: Vec<BmsMember>,
    /// A prefill unit (seals complete pages around attention); decode and verify seal at commit.
    pub prefill: bool,
}

impl HcaBatch {
    /// Convert the shared prefill executor's packed unit to E2 row metadata.
    /// The initial frontier is fixed at call entry, independent of how many
    /// older units have completed; the shared schedule enforces causal layer
    /// order. Singleton unit offsets are relative to the submitted span.
    /// `ends`: each sequence's prefill call end (its whole call, every unit).
    pub fn for_unit(unit: &crate::shared::prefill_pipeline::Unit, placements: &[Placement],
        initial: &[usize], ends: &[usize], state_slots: usize, table_stride: usize,
        pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Self> {
        let span = |seq: usize, start: usize, rows: usize| -> Result<Span<'_>> {
            let p = placements.get(seq).context("ERNIE prefill sequence")?;
            ensure!(start >= *initial.get(seq).context("ERNIE prefill initial frontier")?,
                "ERNIE unit precedes submission origin");
            Self::check_pages(&p.units, start, rows, pool)?;
            Ok(Span { slot: p.slot, start, rows, pages: &p.units })
        };
        let (spans, sequences) = if unit.segments.is_empty() {
            let start = initial.get(unit.sequence).context("ERNIE prefill initial frontier")?
                .checked_add(unit.rows.start).context("ERNIE prefill source position")?;
            (vec![span(unit.sequence, start, unit.rows.len())?], vec![unit.sequence])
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
            (spans, unit.segments.iter().map(|segment| segment.sequence).collect())
        };
        let mut batch = Self::new(&spans, state_slots, table_stride)?;
        for (member, sequence) in batch.members.iter_mut().zip(sequences) {
            member.end = *ends.get(sequence).context("ERNIE prefill call end")?;
            ensure!(member.end >= member.start + member.rows, "ERNIE prefill unit past its call");
        }
        batch.prefill = true;
        Ok(batch)
    }

    /// Each row's open-page staging slot: its request slot, or `-1` for a row of a page its
    /// prefill unit seals from the launch's own latent rows
    /// ([`crate::shared::bms_kernels::mla_staging_slots`]).
    pub fn staging_slots(&self) -> Result<Vec<i32>> {
        crate::shared::bms_kernels::mla_staging_slots(self.members.iter().map(|m|
            (m.slot, m.start..m.start + m.rows, self.prefill.then_some(m.end))))
    }

    /// Whether this launch seals BMS pages around attention, which a captured graph cannot
    /// replay: such a unit runs eagerly (decode and verify seal at commit, outside graphs).
    pub fn seals_pages(&self) -> bool {
        self.prefill && self.members.iter().any(|m| cuteafd_core::prefill_seals(m.start..m.start + m.rows, m.end)
            .map_or(true, |seals| !seals.is_empty()))
    }

    /// The page seals this launch runs around each MLA layer's attention (none outside prefill).
    pub fn prefill_seals(&self) -> Result<crate::shared::bms_seal::PrefillSealer> {
        let mut seals = crate::shared::bms_seal::PrefillSealer::default();
        if self.prefill {
            for m in &self.members {
                seals.member(i32::try_from(m.slot)?, &m.units, HCA_SOURCE_PAGE, m.start..m.start + m.rows, m.end, m.first_row)?;
            }
        }
        Ok(seals)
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

    /// Crop complete request spans to one native verify wave (up to `max_rows` total rows,
    /// at most 64 sequences). Compressor source rows and sequence numbers are local to the launch;
    /// transient SWA indices stay relative to the **whole** transaction.
    pub(super) fn verify_wave(
        &self,
        members: std::ops::Range<usize>,
        rows: std::ops::Range<usize>,
        max_rows: usize,
    ) -> Result<Self> {
        ensure!(!members.is_empty() && members.len() <= 64 && !rows.is_empty() && rows.end <= self.positions.len()
            && self.positions.len() <= max_rows && self.swa_commit.len() == self.positions.len()
            && self.sequence_ids[rows.start] == members.start as i32 && self.sequence_ids[rows.end - 1] == members.end as i32 - 1
            && self.compressor[rows.start][2] == rows.start as i32 && self.compressor[rows.end - 1][3] == rows.end as i32,
            "ERNIE deferred physical wave span");
        let tables = members.start * self.table_stride..members.end * self.table_stride;
        Ok(Self { positions: self.positions[rows.clone()].to_vec(),
            sequence_ids: self.sequence_ids[rows.clone()].iter().map(|seq| seq - members.start as i32).collect(),
            compressed_pages: self.compressed_pages.get(tables).context("ERNIE verify wave page table")?.to_vec(),
            table_stride: self.table_stride,
            compressor: self.compressor[rows.clone()].iter().map(|r| [r[0], r[1], r[2]-rows.start as i32, r[3]-rows.start as i32, r[4]]).collect(),
            swa_write_slots: self.swa_write_slots[rows.clone()].to_vec(),
            swa_read_slots: self.swa_read_slots[rows.clone()].to_vec(), swa_commit: self.swa_commit[rows.clone()].to_vec(),
            members: self.members[members].iter().map(|m| BmsMember { first_row: m.first_row - rows.start, ..m.clone() }).collect(),
            prefill: self.prefill })
    }

    fn check_pages(units: &[u32], start: usize, rows: usize,
        pool: &cuteafd_engine::prefix::RefPagePool) -> Result<()> {
        ensure!(rows > 0, "ERNIE empty ordinary append");
        let end = start.checked_add(rows).context("ERNIE append extent")?;
        let pages = end.div_ceil(HCA_SOURCE_PAGE);
        ensure!(pages <= units.len(), "ERNIE append page table");
        for (logical, &page) in units[..pages].iter().enumerate() {
            ensure!(!pool.is_parity() || page as usize % 2 == logical % 2, "ERNIE MLA context page parity");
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
            swa_commit: Vec::new(), members: Vec::with_capacity(spans.len()), prefill: false,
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
            batch.members.push(BmsMember { slot: span.slot, start: span.start, rows: span.rows, end,
                first_row: first, units: span.pages.to_vec() });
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

    /// Pad HCA metadata rows for graph bucket reuse while keeping `swa_commit`
    /// unchanged and preserving valid nonnegative phase indices for all padded rows.
    /// Write-suppressing sentinels (`-1`) disable cache, SWA and compressor updates.
    pub fn pad_to(&mut self, rows: usize) -> Result<()> {
        let live = self.positions.len();
        ensure!(
            live > 0
                && rows >= live
                && self.sequence_ids.len() == live
                && self.compressor.len() == live
                && self.swa_write_slots.len() == live
                && self.swa_read_slots.len() == live,
            "ERNIE HCA padding extent"
        );
        if rows == live {
            return Ok(());
        }
        let pos = *self.positions.last().context("ERNIE HCA padding row")?;
        let seq = *self.sequence_ids.last().context("ERNIE HCA padding sequence")?;
        let read = *self.swa_read_slots.last().context("ERNIE HCA padding SWA slots")?;
        self.positions.resize(rows, pos);
        self.sequence_ids.resize(rows, seq);
        self.compressor.resize(rows, [0, -1, 0, 0, -1]);
        self.swa_write_slots.resize(rows, -1);
        self.swa_read_slots.resize(rows, read);
        Ok(())
    }
}

/// MLA uses the very same ordinary causal span/page schedule as HCA. Only
/// the producer write slot is separate from the nonnegative phase position.
pub struct MlaBatch {
    pub positions: Vec<i32>,
    pub sequence_ids: Vec<i32>,
    pub pages: Vec<i32>,
    pub slots: Vec<i32>,
    /// Each row's BMS staging slot (`-1`: a padded row; uploaded only for BMS pages).
    pub staging: Vec<i32>,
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
        let mut staging = batch.staging_slots()?;
        staging.resize(slots.len(), -1);
        Ok(Self { positions: batch.positions.clone(), sequence_ids: batch.sequence_ids.clone(),
            pages: batch.compressed_pages.clone(), slots, staging, table_stride: batch.table_stride, width })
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
        self.staging.resize(rows, -1);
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
    fn draft_snapshot_registration_excludes_active_state_and_retains_each_rank() -> Result<()> {
        use crate::shared::prefix::cuda_copy::SnapshotOwner;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_ernie55_flash::{families::ernie55_flash::Ernie55FlashConfig, families::ernie55_flash::KvFormats};
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let config = Ernie55FlashConfig::from_hf(&serde_json::from_str(include_str!("../../../../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json"))?)?;
        for id in 0..2 {
            let device = crate::shared::memory::device::Device { library: &library, id };
            let stream = Rc::new(Stream::new(device)?);
            let geometry = TargetCacheGeometry::new(&config, id as usize, 2, 2, 1, 1, true, KvFormats::DEFAULT)?;
            let rank = CacheRank::new(vec![stream], geometry, 128)?;
            let registered = rank.snapshot_buffers()?;
            let expected = [rank.mla.buffer, rank.index.buffer, rank.compressed.buffer,
                rank.marks.as_ref().unwrap().buffer, rank.draft_marks.as_ref().unwrap().buffer];
            assert!(registered.iter().map(|b| (b.ptr, b.bytes, b.device_id))
                .eq(expected.iter().map(|b| (b.ptr, b.bytes, b.device_id))));
            assert_eq!(registered[4].bytes as u64, geometry.draft_mark_bytes());
            assert!(registered.iter().all(|b| b.device_id == id));
        }
        Ok(())
    }

    #[test]
    fn ordinary_prefix_restores_pending_planes_and_completed_hca_group() -> Result<()> {
        use crate::shared::prefix::CudaCopyEngine;
        use cuteafd_engine::prefix::{After, PrefixCache, PrefixConfig, SnapshotKind};
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_ernie55_flash::{families::ernie55_flash::Ernie55FlashConfig, families::ernie55_flash::KvFormats};
        // CPU-only native fixture: test exact storage movement, not model
        // arithmetic. A committed 129-token prefix has one complete HCA
        // group and one new pending token.
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let device = crate::shared::memory::device::Device { library: &library, id: 0 };
        let stream = Rc::new(Stream::new(device)?);
        let config = Ernie55FlashConfig::from_hf(&serde_json::from_str(include_str!("../../../../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json"))?)?;
        let formats = KvFormats { mla: cuteafd_core::MlaKvLayout::Fp8, ..KvFormats::DEFAULT };
        let geometry = TargetCacheGeometry::new(&config, 0, 1, 8, 2, 2, false, formats)?;
        let rank = Rc::new(CacheRank::new(vec![stream], geometry, 256)?);
        let family = TargetPrefix::new(vec![rank.clone()])?;
        let owners = family.snapshot_owners();
        assert_eq!(owners.len(), 1);
        let registered = owners[0].snapshot_buffers()?;
        let expected = [rank.mla.buffer, rank.index.buffer, rank.compressed.buffer, rank.marks.as_ref().unwrap().buffer];
        assert!(registered.iter().map(|b| (b.ptr, b.bytes, b.device_id))
                .eq(expected.iter().map(|b| (b.ptr, b.bytes, b.device_id))));
        assert_eq!(family.page_segments(0).iter().map(|s| s.bytes).sum::<usize>(), family.layout().page_bytes);
        assert_eq!(family.mark_segments(MarkSlot(0)).iter().map(|s| s.bytes).sum::<usize>(), family.layout().mark_bytes);
        assert!(family.draft_mark_segments(MarkSlot(0)).is_none());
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
        let cancellation = super::super::executor::spark::SparkCancellation::new(std::sync::Weak::new());
        let spark = TargetPrefix::for_spark(rank.clone(), cancellation.clone())?;
        let mut placement = restored.placement.clone();
        cancellation.cancel();
        assert_eq!(spark.commit_point(&placement), 0);
        assert!(spark.capture(MarkSlot(0), &placement, 129).unwrap_err().to_string().contains("terminal"));
        assert!(spark.restore(Some(MarkSlot(0)), &mut placement, 0).unwrap_err().to_string().contains("terminal"));
        assert_eq!((placement.len, placement.state_len), (129, 129));
        cache.release(&family, &restored.placement.units)?;
        cache.release(&family, &source.units)?;
        Ok(())
    }

    #[test]
    fn retained_host_roundtrip_restores_both_target_ranks_and_draft_cursor() -> Result<()> {
        for context in [false, true] {
            retained_host_roundtrip(context)?;
        }
        Ok(())
    }

    fn retained_host_roundtrip(context: bool) -> Result<()> {
        use crate::shared::{memory::device::{Allocation, Device}, prefix::CudaCopyEngine};
        use cuteafd_engine::prefix::{After, PrefixCache, PrefixConfig, SnapshotKind};
        use cuteafd_ffi::{memory_ledger::Tag, native_library_lifetime_fixture::Fixture};
        use cuteafd_loader_ernie55_flash::{families::ernie55_flash::Ernie55FlashConfig, families::ernie55_flash::KvFormats, families::ernie55_flash::fit::draft_context_arena, families::ernie55_flash::fit::draft_ring_arena};
        // Physical copy fixture only: the published checkpoint config supplies
        // distinct initialized bytes, not an invented model-output oracle.
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        for id in 0..2 { fixture.configure_memory(&library, id, 2 << 30)?; }
        let seed = include_bytes!("../../../../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json");
        let config = Ernie55FlashConfig::from_hf(&serde_json::from_slice(seed)?)?;
        let formats = KvFormats { mla: cuteafd_core::MlaKvLayout::Fp8, ..KvFormats::DEFAULT };
        let mut ranks = Vec::new();
        let mut contexts = Vec::new();
        for id in 0..2 {
            let device = Device { library: &library, id };
            let stream = Rc::new(Stream::new(device)?);
            let geometry = TargetCacheGeometry::for_rank(&config,id as usize,2,8,2,2,true,formats,context)?;
            let rank = Rc::new(CacheRank::new(vec![stream.clone()],geometry,128)?);
            let ctx = DraftContext::new(stream,id as usize,&draft_context_arena(id as usize, 128, 1, geometry.slots)?,
                &draft_ring_arena(id as usize, geometry.slots, geometry.kv.formats.draft)?,geometry.kv.formats.draft,cuteafd_ffi::V41DsparkCache::descriptor_bytes(geometry.slots)?,geometry.slots)?;
            ranks.push(rank);
            contexts.push(Rc::new(RefCell::new(ctx)));
        }
        let family = TargetPrefix::with_draft(ranks.clone(), CoreView::K8Compact, contexts.clone(), None)?;
        let layout = family.layout();
        assert_eq!(layout.host_geometry(), TargetCacheGeometry::host_geometry(&config,2,true,formats)?);
        assert_eq!(layout.page_owners, if context { PageOwners::Parity } else { PageOwners::Uniform });
        // Each rank's one reader stream, and the other GPU's for split pages, before and after the copies (#1231).
        let before = fixture.events()?.len();
        family.drain_ranks()?;
        assert_eq!(fixture.events()?[before..].matches('W').count(), if context { 8 } else { 4 });
        let copy = CudaCopyEngine::registered_retained(&library,vec![],family.snapshot_owners())?;
        // Use a fixed, small-enough fixture chunk covering each real slab.
        // Production quota/chunk resolution remains the shared Config path.
        let chunk = layout.mark_bytes.max(layout.page_bytes).max(layout.draft_bytes) as u64;
        let host = cuteafd_hostcache::config::Config { bytes: 4*chunk,chunk_bytes:chunk,min_tokens:1,
            max_tokens:512,copy_budget_ns:0,restore_budget_ns:0,..Default::default() };
        let mut cache = PrefixCache::new(layout,
            PrefixConfig { entries:2,mark_slots:2,keep_logits:true,min_tokens:1 },Some((host,copy)))?;
        let tokens: Vec<u32> = (1..=385).collect();
        let mut source = cache.admit(&family,&tokens,512,false,|units| Placement {
            units,slot:0,len:0,state_len:0,pending:false,
        })?.placement;
        family.drain_ranks()?;
        let end = tokens.len() as u64;
        let mut fixtures = Vec::new();
        let pending_row = 128*512*4;
        for (id,(rank,ctx)) in ranks.iter().zip(&contexts).enumerate() {
            let device = Device { library:&library,id:id as i32 };
            let (kv,gate)=rank.pending_planes(0)?;
            let payload = (0.25f32 + id as f32*0.125).to_le_bytes().repeat(512);
            let score = (0.125f32 + id as f32*0.125).to_le_bytes().repeat(512);
            let hca = rank.compressed_bank(0)?;
            let compressed = vec![0x3c + id as u8;448];
            let (mla,index) = rank.mla_banks(0)?;
            let page = source.units[if context { id } else { 0 }] as usize;
            let token = if context {
                assert_eq!(page % 2, id);
                (page / 2) * HCA_SOURCE_PAGE + 128
            } else { page * HCA_SOURCE_PAGE + 128 };
            let mut record = vec![0x3c + id as u8;512];
            record.extend(0.25f32.to_le_bytes().repeat(4));
            record.extend(0x3e80u16.to_le_bytes().repeat(64));
            let mut key = vec![0x3c + id as u8;128];
            key.extend(0.5f32.to_le_bytes());
            let mark = rank.draft_mark(0)?;
            let mut ring = seed.iter().cycle().skip(id*29).take(mark.bytes-16).copied().collect::<Vec<_>>();
            ring.extend(end.to_le_bytes());
            ring.extend((end.min(128) as u32).to_le_bytes());
            ring.extend(((end % 128) as u32).to_le_bytes());
            device.run(|| {
                library.copy_h2d(slice_buf(kv,pending_row,payload.len())?,&payload)?;
                library.copy_h2d(slice_buf(gate,pending_row,score.len())?,&score)?;
                library.copy_h2d(slice_buf(hca,source.units[0] as usize*hca_page_bytes(WINDOW),compressed.len())?,&compressed)?;
                library.copy_h2d(slice_buf(mla,token*656,656)?,&record)?;
                library.copy_h2d(slice_buf(index,token*132,132)?,&key)?;
                library.copy_h2d(mark,&ring)
            })?;
            ctx.borrow_mut().transfer_mark(0,end,mark,false)?;
            fixtures.push((payload,score,compressed,record,key,ring));
        }
        source.len=tokens.len();
        source.state_len=tokens.len();
        assert_eq!(family.commit_point(&source),tokens.len());
        assert!(cache.capture(&family,SnapshotKind::Prompt,&tokens,&source,After::from_logits(&[1.0,0.0],true))?);
        family.drain_ranks()?;
        cache.tick();
        cache.release(&family,&source.units)?;
        // Evict ordinary resident snapshot pages/marks, but keep the exact
        // shared host-tier snapshot. No approximate replay is permitted.
        cache.clear(&family)?;
        assert_eq!(cache.pool().free(),layout.pages);
        // Remove every resident page/mark byte after host eviction. A stale
        // slot at the same physical address must not satisfy the restore test.
        for rank in &ranks {
            let device = rank._readers[0].device;
            device.run(|| {
                for buffer in crate::shared::prefix::cuda_copy::SnapshotOwner::snapshot_buffers(&**rank)? {
                    library.cuda_zero_bytes(buffer, buffer.bytes)?;
                }
                Ok(())
            })?;
        }
        let mut continuation=tokens.clone(); continuation.push(386);
        let restored=cache.admit(&family,&continuation,512,false,|units| Placement {
            units,slot:1,len:0,state_len:0,pending:false,
        })?;
        assert_eq!(restored.resume,385);
        assert_eq!(restored.placement.state_len,385);
        assert_eq!(cache.stats().host_hits,1);
        assert_eq!(cache.stats().host_promotions,1);
        family.drain_ranks()?;
        for (id,((rank,ctx),(payload,score,compressed,record,key,ring))) in
            ranks.iter().zip(&contexts).zip(&fixtures).enumerate() {
            let device=Device { library:&library,id:id as i32 };
            let (kv,gate)=rank.pending_planes(0)?;
            let page=restored.placement.units[0] as usize;
            let hca=rank.compressed_bank(0)?;
            let (mla,index)=rank.mla_banks(0)?;
            let mla_page = restored.placement.units[if context { id } else { 0 }] as usize;
            let token = if context {
                assert_eq!(mla_page % 2, id);
                (mla_page / 2) * HCA_SOURCE_PAGE + 128
            } else { mla_page * HCA_SOURCE_PAGE + 128 };
            let read=|buffer,expected:&[u8]| -> Result<()> {
                let mut actual=vec![0;expected.len()];
                device.run(|| library.copy_d2h_quiescent(&mut actual,buffer))?;
                assert_eq!(actual,expected);
                Ok(())
            };
            read(slice_buf(kv,STATE_PLANE_BYTES+pending_row,payload.len())?,payload)?;
            read(slice_buf(gate,STATE_PLANE_BYTES+pending_row,score.len())?,score)?;
            read(slice_buf(hca,page*hca_page_bytes(WINDOW),compressed.len())?,compressed)?;
            read(slice_buf(mla,token*656,656)?,record)?;
            read(slice_buf(index,token*132,132)?,key)?;
            assert_eq!(ctx.borrow().frontier(1)?,Some(end));
            let mark=Allocation::new(device,ring.len(),Tag::prefix("ernie55_flash/test-host-draft-result"))?;
            ctx.borrow_mut().transfer_mark(1,end,mark.buffer,true)?;
            read(mark.buffer,ring)?;
        }
        cache.release(&family,&restored.placement.units)?;
        cache.clear(&family)?;
        assert_eq!(cache.pool().free(),layout.pages);
        // Either card's cache may outlive the other and the prefix: it still drains against live readers, and the pairing
        // keeps nothing beyond it (#1231).
        if context {
            let gone = Rc::downgrade(&ranks[1]._readers[0]);
            let survivor = ranks.remove(0);
            drop((cache, family, contexts, ranks));
            assert!(gone.upgrade().is_some());
            survivor.drain()?;
            drop(survivor);
            assert!(gone.upgrade().is_none());
        }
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
        let batch = HcaBatch::for_unit(&unit, &placements, &[128, 10], &[130, 12], 2, 2, &pool)?;
        assert_eq!(batch.positions, [128,129,10,11]);
        assert_eq!(batch.sequence_ids, [0,0,1,1]);
        Ok(())
    }

    /// RFC #402 C4 on ERNIE's 256-row pool pages: each prefill unit seals the pages it
    /// completes before attention (from the launch's own latent rows, which it does not stage)
    /// and the call's final page after it (from the request slot), and decode never seals in
    /// the forward.
    #[test]
    fn bms_prefill_seals_and_staging_follow_the_whole_call() -> Result<()> {
        use crate::shared::bms_seal::{BmsSeal, RecordingSealer, SealSite, FROM_STAGING};
        use crate::shared::prefill_pipeline::Unit;
        for (prompt, unit_rows) in [(64usize, 64usize), (65, 128), (128, 128), (8192, 2048)] {
            let mut pool = cuteafd_engine::prefix::RefPagePool::new(64, HCA_SOURCE_PAGE);
            let units = pool.alloc(prompt.div_ceil(HCA_SOURCE_PAGE))?;
            let placements = [Placement { units: units.clone(), slot: 3, len: 0, state_len: 0, pending: false }];
            let sealer = RecordingSealer::default();
            for (index, start) in (0..prompt).step_by(unit_rows).enumerate() {
                let rows = start..(start + unit_rows).min(prompt);
                let unit = Unit { index, sequence: 0, rows: rows.clone(), layers: 0..43, slot: 0, barrier: false, segments: vec![] };
                let batch = HcaBatch::for_unit(&unit, &placements, &[0], &[prompt], 4, units.len(), &pool)?;
                let seals = batch.prefill_seals()?;
                assert_eq!(batch.seals_pages(), !seals.is_empty());
                seals.before_attention(&sealer, 5)?;
                seals.after_attention(&sealer, 5)?;
                // The call's last page stages in the request slot; every other page seals from
                // the launch's rows and is not staged.
                let expected = rows.clone().map(|row| if row / 64 == (prompt - 1) / 64 { 3 } else { -1 }).collect::<Vec<_>>();
                assert_eq!(batch.staging_slots()?, expected, "prompt {prompt} unit {index}");
            }
            let page = |p: usize, start| BmsSeal { slot: 3, unit: units[p / 4], row: (p % 4 * 64) as u32, start };
            let launched = |pages: std::ops::Range<usize>, start: usize| pages.map(|p|
                page(p, (p * 64 - start) as i32)).collect::<Vec<_>>();
            let expected = match prompt {
                64 => vec![(SealSite::PrefillAfter { layer: 5 }, vec![page(0, FROM_STAGING)])],
                65 => vec![(SealSite::PrefillBefore { layer: 5 }, launched(0..1, 0))],
                128 => vec![(SealSite::PrefillBefore { layer: 5 }, launched(0..1, 0)),
                    (SealSite::PrefillAfter { layer: 5 }, vec![page(1, FROM_STAGING)])],
                _ => (0..4).map(|u| (SealSite::PrefillBefore { layer: 5 }, launched(u * 32..(u * 32 + 32).min(127), u * 2048)))
                    .chain([(SealSite::PrefillAfter { layer: 5 }, vec![page(127, FROM_STAGING)])]).collect(),
            };
            assert_eq!(sealer.launches.into_inner(), expected, "prompt {prompt}");
        }
        // Decode and verify stage every row (the clamp keeps a window in one page) and seal at commit.
        let mut pool = cuteafd_engine::prefix::RefPagePool::new(4, HCA_SOURCE_PAGE);
        let mut placement = Placement { units: pool.alloc(1)?, slot: 2, len: 60, state_len: 60, pending: false };
        let window = 1 + cuteafd_core::max_verify_drafts(60);
        let tokens = vec![7; window];
        let batch = HcaBatch::for_decode(&[(&mut placement, &tokens)], &pool, 4, 1)?;
        assert_eq!((window, batch.staging_slots()?), (4, vec![2; 4]));
        assert!(!batch.seals_pages() && batch.prefill_seals()?.is_empty());
        let mut mla = MlaBatch::from_hca(&batch, 4, 4096)?;
        mla.pad_to(8)?;
        assert_eq!(mla.staging, [2, 2, 2, 2, -1, -1, -1, -1]);
        Ok(())
    }

    /// #482: under ContextSplit the layer owner seals every page of the layer, each through the
    /// sealer of its page's parity bank at that bank's own page id (pool unit `u` is local unit
    /// `u / 2`, four 64-row pages each): a prefill resuming mid-page seals that page from staging
    /// before attention, the unit holding whole pages seals them from its launch rows, and every
    /// page lands in exactly one parity list.
    #[test]
    fn context_split_seals_reach_each_page_through_its_parity_bank() -> Result<()> {
        use crate::shared::bms_kernels::{encode, SealPages};
        use crate::shared::bms_seal::{PrefillSealer, RecordingSealer, SealSite, FROM_STAGING};
        let units = [10u32, 11, 12];
        let sealer = RecordingSealer::default();
        for (unit, first_row) in [(230..256, 0), (256..600, 0)] {
            let mut seals = PrefillSealer::default();
            seals.member(3, &units, HCA_SOURCE_PAGE, unit, 600, first_row)?;
            seals.before_attention(&sealer, 1)?;
            seals.after_attention(&sealer, 1)?;
        }
        let launches = sealer.launches.into_inner();
        assert!(launches.iter().all(|(site, _)| *site == SealSite::PrefillBefore { layer: 1 }), "{launches:?}");
        let parity = |rank| SealPages::Parity { pool_rows: HCA_SOURCE_PAGE, rank, ranks: 2, family: "ernie55_flash",
            layout: cuteafd_core::MlaKvLayout::I4m, sync: None };
        let lists = |seals: &[_]| (0..2).map(|rank| encode(seals, 16, &parity(rank))).collect::<Result<Vec<_>>>();
        // The resumed page 3 (rows 192..256 of unit 10, parity 0): from staging, local page 5 * 4 + 3.
        let resumed = lists(&launches[0].1)?;
        assert_eq!(launches[0].1[0].start, FROM_STAGING);
        assert_eq!((resumed[0].staged.clone(), resumed[0].launched, resumed[1].staged.len(), resumed[1].launched), (vec![23], 0, 0, 0));
        // Pages 4..=8 from the launch rows: 4..=7 on unit 11 (parity 1, local pages 20..24), 8 on unit 12
        // (parity 0, local page 24); page 9 (576..600) stays open.
        let whole = lists(&launches[1].1)?;
        assert_eq!((whole[0].launched, whole[1].launched, launches[1].1.len()), (1, 4, 5));
        let ids = |lists: &crate::shared::bms_kernels::SealLists, count| lists.bytes[3 * 16 * 4..].chunks(4).take(count)
            .map(|w| i32::from_le_bytes(w.try_into().unwrap())).collect::<Vec<_>>();
        assert_eq!((ids(&whole[0], 1), ids(&whole[1], 4)), (vec![24], vec![20, 21, 22, 23]));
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

use crate::shared::memory::{device::{Allocation, Stream}, BmsOwner, Tag};
use crate::shared::prefix::{PrefixCopies, Reader};
use crate::shared::memory::slice_buf;
use cuteafd_engine::prefix::{BoxError, MarkSlot, PrefixFamily, TailCopy};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader_ernie55_flash::{families::ernie55_flash::kv::hca_page_bytes, families::ernie55_flash::kv::mla_tail_segments, families::ernie55_flash::kv::mla_token_bytes, families::ernie55_flash::kv::HCA_RECORD_BYTES, families::ernie55_flash::kv::INDEXER_KEY_BYTES};
use std::{cell::RefCell, rc::Rc};
use cuteafd_loader_placement::plan::checkpoint::CoreView;
use super::draft_context::DraftContext;

const STATE_PLANE_BYTES: usize = 256 * 512 * 4;
const RING_BYTES: usize = WINDOW * HCA_RECORD_BYTES;

/// Named physical owners on one rank. Stage records are adjacent to each
/// layer's committed SWA bank because E2 uses a single SWA base address.
pub struct CacheRank<'a> {
    /// The rank's BMS open-page writer and seal launches ([`Self::bind_bms`]), declared before
    /// the storage they write so they drop first (`RankSealer::mla`'s contract).
    bound: std::cell::OnceCell<BmsBound<'a>>,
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
    draft_marks: Option<Allocation<'a>>,
    /// BMS pages' open-page staging and seal list (RFC #402 C4), each its own named owner.
    bms: Option<BmsOwners<'a>>,
}

/// One rank's bound BMS launches ([`CacheRank::bind_bms`]): the open-page writer, the seals
/// and, under ContextSplit, the peer's parity bank of every layer this rank owns, mapped once.
struct BmsBound<'a> {
    open_write: crate::shared::bms_kernels::MlaOpenWrite<'a>,
    sealer: crate::shared::bms_kernels::ProgramSealer<'a>,
    peer_banks: Vec<Option<crate::shared::bms_kernels::PeerBank>>,
}

/// One rank's BMS owners: the open-page staging (one open page per request slot and staged MLA
/// layer) and the seal lists (one per bank the rank seals, `list_bytes` each).
struct BmsOwners<'a> {
    staging: cuteafd_core::BmsStaging,
    buffer: Allocation<'a>,
    seal_list: Allocation<'a>,
    list_bytes: usize,
}

/// The [`SplitPageSync`](crate::shared::bms_kernels::SplitPageSync) of ERNIE's ContextSplit
/// seals. A layer's owner rank seals its pages in both parity banks on its own stream, and in
/// prefill that owner is the only rank whose attention reads the layer: it gathers the pages by
/// P2P on the same stream, after the seal. A resumed page therefore owes no transfer. The peer
/// reads its bank only in decode partials, ordered after the owner's seals by the layer's
/// exchange (prefill) or the post-commit fence (`PairExecutor::seal`).
struct OwnerGathers;

impl crate::shared::bms_kernels::SplitPageSync for OwnerGathers {
    fn sync(&self, _layer: usize, _pages: &[i32]) -> Result<()> { Ok(()) }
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
        let draft_size = geometry.marks.checked_mul(usize::try_from(geometry.draft_mark_bytes())?)
            .context("ERNIE draft mark arena size")?;
        let draft_marks = if draft_size > 0 {
            Some(Allocation::new(device, draft_size, Tag::prefix("ernie55_flash/dspark-marks"))?)
        } else { None };
        let bms = match (geometry.bms_staging()?, geometry.bms_seal_list(stage_rows)?) {
            (Some(staging), Some(list)) => {
                let owned = |bytes: u64, owner: BmsOwner| -> Result<Allocation<'a>> {
                    Allocation::bms(device, owner, usize::try_from(bytes)?, Tag::kv(owner.name()))
                };
                Some(BmsOwners { staging,
                    buffer: owned(staging.bytes()?, BmsOwner::OpenPages)?,
                    seal_list: owned(geometry.bms_seal_list_bytes(stage_rows)?, BmsOwner::SealList)?,
                    list_bytes: usize::try_from(list.bytes()?)? })
            }
            _ => None,
        };
        let copies = PrefixCopies::new(device.library, vec![readers.iter()
            .map(|s| Reader { device: s.device.id, stream: s.raw }).collect()])?;
        copies.ordered(0, |stream| {
            for a in [&mla, &index, &compressed, &swa, &pending_kv, &pending_score].into_iter().chain(marks.iter())
                .chain(draft_marks.iter()).chain(bms.iter().map(|bms| &bms.buffer)) {
                // SAFETY: newly allocated owned device storage, ordered before reader use.
                unsafe { device.library.cuda_zero_bytes_async(a.buffer, a.buffer.bytes, stream)? };
            }
            Ok(())
        })?;
        Ok(Self { bound: Default::default(), copies, _readers: readers, geometry, stage_rows, mla, index, compressed,
            swa, pending_kv, pending_score, marks, draft_marks, bms })
    }

    pub fn state_slots(&self) -> usize { self.geometry.slots }

    pub fn page_count(&self) -> usize { self.geometry.pages }

    pub fn context_rank(&self) -> Option<usize> { self.geometry.kv.context_rank }

    pub fn drain(&self) -> Result<()> { self.copies.drain() }

    pub fn mla_format(&self) -> cuteafd_core::MlaKvLayout { self.geometry.kv.formats.mla }

    pub fn owned_mla_layers(&self) -> usize { self.geometry.kv.owned_mla_layers }

    /// `owned_layer`'s open-page staging `[slot][64][512]` BF16 (its slots `staging_stride`
    /// elements apart), on a BMS launch. Under ContextSplit only the layer's owner stages it
    /// (`KvAdmission::staged_layer`).
    pub fn bms_staging(&self, owned_layer: usize) -> Result<Buffer> {
        let bms = self.bms.as_ref().context("ERNIE BMS staging on a non-BMS cache")?;
        let staged = self.geometry.kv.staged_layer(owned_layer)
            .with_context(|| format!("ERNIE BMS staging of MLA layer {owned_layer}, which this rank does not own"))?;
        let offset = bms.staging.offset(0, staged).context("ERNIE BMS staging layer")?;
        slice_buf(bms.buffer.buffer, offset, bms.buffer.buffer.bytes - offset)
    }

    /// BF16 elements between two slots of one layer's staging.
    pub fn bms_staging_stride(&self) -> Result<i64> {
        let bms = self.bms.as_ref().context("ERNIE BMS staging on a non-BMS cache")?;
        Ok(i64::try_from(bms.staging.slot_bytes()? / 2)?)
    }

    /// Bind this rank's BMS programs through the shared MLA binding
    /// ([`crate::shared::bms_kernels::bind_mla`]): the open-page writer, and the staging and
    /// launch-row seals over the MLA layers it stages, on `stream`; nothing without BMS pages.
    /// `launch_rows` is the section's BF16 latent `[rows, 512]` the pre-pass leaves, which the
    /// launch-row seal reads.
    ///
    /// Without ContextSplit a bank's pages are whole 256-row pool pages (`peer` is `None`).
    /// Under ContextSplit (`peer`: the other rank's cache) this rank is the owner of every layer
    /// it stages and seals that layer's pages in both parity banks, the peer's by P2P: one
    /// [`RankSealer`](crate::shared::bms_kernels::RankSealer) per parity, each with its own seal
    /// list and `SealPages::Parity` map, both on `stream`.
    pub fn bind_bms(&self, programs: &cuteafd_ffi::programs::Programs<'a>, stream: &Stream<'a>, launch_rows: Option<Buffer>,
        peer: Option<&CacheRank<'a>>) -> Result<()> {
        use crate::shared::bms_kernels::{bind_mla, MlaPeerSealLayer, MlaPrograms, MlaSealLayer, PeerBank, ProgramSealer,
            RankSealer, SealPages};
        let Some(bms) = &self.bms else { return Ok(()) };
        let format = self.mla_format();
        let (names, owner) = cuteafd_loader_ernie55_flash::families::ernie55_flash::kv::mla_bms_programs(format)
            .zip(cuteafd_loader_ernie55_flash::families::ernie55_flash::kv::mla_bms_owner(format)).context("ERNIE BMS owners on a non-BMS record")?;
        let rows = launch_rows.context("ERNIE BMS seals without the section's latent rows")?;
        ensure!(rows.device_id == stream.device.id && rows.bytes >= self.stage_rows * cuteafd_core::KV_BMS_MLA_CHANNELS * 2,
            "ERNIE BMS launch rows are not this rank's {}-row latent", self.stage_rows);
        // The banks this rank's seals write, by parity: its own, or both under ContextSplit.
        let banks: Vec<(Option<usize>, &CacheRank<'a>)> = match (self.context_rank(), peer) {
            (None, None) => vec![(None, self)],
            (Some(rank), Some(peer)) => {
                ensure!(peer.context_rank() == Some(1 - rank) && peer.mla_format() == format
                    && peer.owned_mla_layers() == self.owned_mla_layers(), "ERNIE BMS ContextSplit peer cache");
                (0..2).map(|parity| (Some(parity), if parity == rank { self } else { peer })).collect()
            }
            _ => anyhow::bail!("ERNIE BMS ContextSplit seals need exactly the peer cache"),
        };
        ensure!(bms.seal_list.buffer.bytes == bms.list_bytes * banks.len(), "ERNIE BMS seal lists of {} B", bms.seal_list.buffer.bytes);
        // Under ContextSplit, the peer's bank of every layer this rank owns, mapped for its device.
        let peer_banks = (0..self.owned_mla_layers()).map(|layer| match (self.geometry.kv.staged_layer(layer), peer) {
            // SAFETY: the peer's admitted bank of this pair: both caches live in the pair and its
            // prefix family, every launch naming it is on `stream`, which the pair drains (before
            // either cache drops) in `PairExecutor::terminate`, and the peer's own readers of the
            // pages this rank writes are ordered by the layer's exchange or the post-commit fence.
            (Some(_), Some(peer)) => Ok(Some(unsafe { PeerBank::map(stream.device, peer.mla_banks(layer)?.0)? })),
            _ => Ok(None),
        }).collect::<Result<Vec<_>>>()?;
        let mut open_write = None;
        let mut sealers = Vec::new();
        for (index, (parity, bank)) in banks.into_iter().enumerate() {
            let MlaPrograms { open_write: writer, seals } = bind_mla(stream.device, programs, &names, owner, self.stage_rows)?;
            open_write.get_or_insert(writer);
            let pages = match parity {
                None => SealPages::Whole { pool_rows: HCA_SOURCE_PAGE },
                Some(rank) => SealPages::Parity { pool_rows: HCA_SOURCE_PAGE, rank, ranks: 2, family: "ernie55_flash",
                    layout: format, sync: Some(Box::new(OwnerGathers)) },
            };
            let list = slice_buf(bms.seal_list.buffer, index * bms.list_bytes, bms.list_bytes)?;
            let stride = self.bms_staging_stride()?;
            // SAFETY: the seal list, staging and own banks are this cache's admitted allocations on
            // `stream`'s device, sized by the owners the sealer is given, and the sealer lives in
            // this cache, so it never outlives them; a peer bank is mapped above under its contract.
            // The latent rows are the rank's section workspace, which the rank executor holds
            // beside this cache for as long as it launches.
            let sealer = if std::ptr::eq(bank, self) {
                let layers = (0..self.owned_mla_layers()).map(|layer| match self.geometry.kv.staged_layer(layer) {
                    Some(_) => Ok(Some(MlaSealLayer { staging: self.bms_staging(layer)?.ptr, rows: rows.ptr,
                        bank: self.mla_banks(layer)?.0 })),
                    None => Ok(None),
                }).collect::<Result<Vec<_>>>()?;
                unsafe { RankSealer::mla(stream.device, stream.raw, seals, list, stride, layers, pages)? }
            } else {
                let layers = peer_banks.iter().enumerate().map(|(layer, bank)| match bank {
                    Some(bank) => Ok(Some(MlaPeerSealLayer { staging: self.bms_staging(layer)?.ptr, rows: rows.ptr, bank: *bank })),
                    None => Ok(None),
                }).collect::<Result<Vec<_>>>()?;
                unsafe { RankSealer::mla_peer(stream.device, stream.raw, seals, list, stride, layers, pages)? }
            };
            sealers.push(sealer);
        }
        let open_write = open_write.context("ERNIE BMS writer without a bank")?;
        self.bound.set(BmsBound { open_write, sealer: ProgramSealer::new(sealers), peer_banks })
            .map_err(|_| anyhow::anyhow!("ERNIE BMS programs bound twice"))
    }

    /// This rank's BMS seal (`None` without BMS pages).
    pub fn bms_sealer(&self) -> Option<&crate::shared::bms_kernels::ProgramSealer<'a>> { self.bound.get().map(|bound| &bound.sealer) }

    /// The open-page writer of `owned_layer` (the shared MLA `mla_bms_open_write`): the
    /// pre-pass's `latent` and `rope` rows into the layer's bank and staging, at each row's
    /// `i64` `physical_slots` and `staging_slots` entry.
    ///
    /// # Safety
    /// The four operands are this rank's admitted section views on `stream`, the pre-pass and
    /// the slot uploads ordered before this launch.
    pub unsafe fn bms_open_write(&self, owned_layer: usize, [latent, rope, physical_slots, staging_slots]: [Buffer; 4],
        rows: usize, stream: &Stream<'_>) -> Result<()> {
        let open_write = &self.bound.get().context("ERNIE BMS writer without its bound programs")?.open_write;
        ensure!((1..=self.stage_rows).contains(&rows) && [latent, rope, physical_slots, staging_slots].iter()
            .all(|buffer| buffer.device_id == stream.device.id), "ERNIE BMS writer rows or operand device");
        // SAFETY: forwarded from this function's contract; bank and staging are this cache's.
        unsafe { open_write.launch(latent.ptr, rope.ptr, self.mla_banks(owned_layer)?.0, self.bms_staging(owned_layer)?.ptr,
            physical_slots.ptr, staging_slots.ptr, self.bms_staging_stride()?, rows, stream.raw) }
    }

    /// The ContextSplit open-page writer of `owned_layer`, which this rank owns: each row's record
    /// into its page's parity bank (rank 0's, then rank 1's; the peer's through its mapped
    /// [`PeerBank`](crate::shared::bms_kernels::PeerBank)) at that bank's `i64` slot in
    /// `physical_slots` (`[2][rows]`, `-1` for the other parity), and each open-page row into this
    /// rank's staging once, in the launch of its parity.
    ///
    /// # Safety
    /// As [`Self::bms_open_write`], ordered after the context handshake that releases the peer's
    /// readers of its bank.
    pub unsafe fn bms_open_write_split(&self, owned_layer: usize, [latent, rope, physical_slots, staging_slots]: [Buffer; 4],
        rows: usize, stream: &Stream<'_>) -> Result<()> {
        let bound = self.bound.get().context("ERNIE BMS writer without its bound programs")?;
        let rank = self.context_rank().context("ERNIE BMS split writer without ContextSplit")?;
        let peer = bound.peer_banks.get(owned_layer).copied().flatten()
            .with_context(|| format!("ERNIE BMS split writer of MLA layer {owned_layer}, which this rank does not own"))?;
        ensure!((1..=self.stage_rows).contains(&rows) && physical_slots.bytes >= 2 * rows * 8
            && [latent, rope, physical_slots, staging_slots].iter().all(|buffer| buffer.device_id == stream.device.id),
            "ERNIE BMS split writer rows or operand device");
        let (staging, stride) = (self.bms_staging(owned_layer)?.ptr, self.bms_staging_stride()?);
        for parity in 0..2 {
            let slots = slice_buf(physical_slots, parity * rows * 8, rows * 8)?.ptr;
            // SAFETY: forwarded from this function's contract; staging and the own bank are this
            // cache's, the peer bank is mapped under its contract (`bind_bms`).
            unsafe {
                if parity == rank {
                    bound.open_write.launch(latent.ptr, rope.ptr, self.mla_banks(owned_layer)?.0, staging, slots,
                        staging_slots.ptr, stride, rows, stream.raw)?;
                } else {
                    bound.open_write.launch_peer(latent.ptr, rope.ptr, &peer, staging, slots, staging_slots.ptr, stride,
                        rows, stream.raw)?;
                }
            }
        }
        Ok(())
    }

    /// Native contiguous per-token records; identical physical page numbering
    /// in both banks and in ordinary prefix snapshots/tail copies.
    pub fn mla_banks(&self, owned_layer: usize) -> Result<(Buffer, Buffer)> {
        ensure!(owned_layer < self.geometry.kv.owned_mla_layers, "ERNIE owned MLA layer");
        let tokens = self.geometry.mla_pages() * HCA_SOURCE_PAGE;
        let mla = tokens * mla_token_bytes(self.geometry.kv.formats.mla);
        let index = tokens * INDEXER_KEY_BYTES;
        Ok((slice_buf(self.mla.buffer, owned_layer * mla, mla)?,
            slice_buf(self.index.buffer, owned_layer * index, index)?))
    }

    pub fn mla_batch(&self, batch: &HcaBatch, context: usize) -> Result<MlaBatch> {
        MlaBatch::from_hca(batch, self.geometry.pages, context)
    }

    pub fn check_stage_rows(&self, rows: usize) -> Result<()> {
        ensure!(rows > 0 && rows <= self.stage_rows, "ERNIE SWA unit exceeds staging capacity");
        Ok(())
    }

    pub fn swa_bank(&self, layer: usize) -> Result<Buffer> {
        ensure!(layer < self.geometry.kv.hca_layers, "ERNIE HCA layer");
        let bytes = self.geometry.slots * RING_BYTES + self.stage_rows * HCA_RECORD_BYTES;
        slice_buf(self.swa.buffer, layer * bytes, bytes)
    }

    /// Commit the latest ordinary rows only after their attention has read
    /// the staging area. No host wait, and the next unit on the same stream
    /// sees the resulting ring.
    pub fn commit_swa(&self, layer: usize, copies: &[(i32, i32)], stream: &Stream<'_>) -> Result<()> {
        let bank = self.swa_bank(layer)?;
        let ring_records = self.geometry.slots * WINDOW;
        let mut runs = copies.iter().peekable();
        while let Some(&(from,to)) = runs.next() {
            let (from, to) = (usize::try_from(from)?, usize::try_from(to)?);
            let mut count = 1usize;
            while runs.peek().is_some_and(|&&(next_from, next_to)|
                next_from as usize == from + count && next_to as usize == to + count) {
                runs.next();
                count += 1;
            }
            ensure!(from >= ring_records && from + count <= ring_records + self.stage_rows && to + count <= ring_records, "ERNIE SWA copy geometry");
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

    fn draft_mark(&self, slot: usize) -> Result<Buffer> {
        ensure!(slot < self.geometry.marks, "ERNIE draft snapshot slot");
        let bytes = usize::try_from(self.geometry.draft_mark_bytes())?;
        slice_buf(self.draft_marks.as_ref().context("ERNIE draft mark arena")?.buffer, slot * bytes, bytes)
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

    /// Capture (`capture`) or restore the live state of `slot` at frontier `len`: the HCA SWA
    /// rings and pending planes, then on BMS pages the slot's open-page staging (RFC #402 C6),
    /// whose rows past `len % 64` a capture zero-fills so one prefix is always the same bytes.
    fn state_copy(&self, slot: usize, mark_slot: usize, capture: bool, len: usize) -> Result<()> {
        let mark = self.mark(mark_slot)?;
        let mut offset = 0;
        let mut copies = Vec::new();
        for live in self.live_state(slot)? {
            let saved = slice_buf(mark, offset, live.bytes)?;
            copies.push(if capture { (0, saved, live) } else { (0, live, saved) });
            offset += live.bytes;
        }
        let mut stale = Vec::new();
        if let Some(bms) = &self.bms {
            let at = self.geometry.bms_mark_offset().context("ERNIE BMS mark segment")?;
            let segment = bms.staging.mark_segment();
            let live = slice_buf(bms.buffer.buffer, bms.staging.offset(slot, 0).context("ERNIE BMS staging slot")?,
                segment.bytes())?;
            let saved = slice_buf(mark, at, segment.bytes())?;
            copies.push(if capture { (0, saved, live) } else { (0, live, saved) });
            if capture {
                stale = segment.stale(len).map(|range| slice_buf(saved, range.start, range.len())).collect::<Result<_>>()?;
            }
            offset = at + segment.bytes();
        }
        ensure!(offset == mark.bytes, "ERNIE mark extent");
        // SAFETY: active and mark arenas are distinct, retained and reader-fenced.
        unsafe { self.copies.copy_d2d(&copies)? };
        if stale.is_empty() { return Ok(()); }
        let device = self._readers[0].device;
        self.copies.ordered(0, |stream| {
            for view in &stale {
                // SAFETY: this rank's mark arena, ordered after the copy above on the same queue.
                unsafe { device.library.cuda_zero_bytes_async(*view, view.bytes, stream)? };
            }
            Ok(())
        })
    }

    /// Segments of one physical logical page, ordered identically for host
    /// snapshots and exact tail copies. Index keys have no compression.
    fn page_views(&self, page: usize) -> Result<Vec<Buffer>> {
        ensure!(page < self.geometry.pages, "ERNIE cache page");
        let mut views = Vec::new();
        if let Some(local_page) = self.local_mla_page(page) {
            for layer in 0..self.geometry.kv.owned_mla_layers {
                let (mla, index) = self.mla_banks(layer)?;
                for (bank, bytes) in [(mla, HCA_SOURCE_PAGE * mla_token_bytes(self.geometry.kv.formats.mla)),
                    (index, HCA_SOURCE_PAGE * INDEXER_KEY_BYTES)] {
                    views.push(slice_buf(bank, local_page * bytes, bytes)?);
                }
            }
        }
        for layer in 0..self.geometry.kv.hca_layers {
            let bytes = hca_page_bytes(WINDOW);
            views.push(slice_buf(self.compressed_bank(layer)?, page * bytes, bytes)?);
        }
        Ok(views)
    }

    fn local_mla_page(&self, page: usize) -> Option<usize> {
        match self.geometry.kv.context_rank {
            Some(rank) => (page % 2 == rank).then_some(page / 2),
            None => Some(page),
        }
    }

    fn copy_tail(&self, from: usize, to: usize, rows: usize) -> Result<()> {
        ensure!(from != to && (1..=HCA_SOURCE_PAGE).contains(&rows), "ERNIE prefix tail geometry");
        let owns_mla = self.local_mla_page(from).is_some();
        ensure!(owns_mla == self.local_mla_page(to).is_some(), "ERNIE COW page parity");
        let mla_segments = if owns_mla { 2 * self.geometry.kv.owned_mla_layers } else { 0 };
        let mut copies = Vec::new();
        for (index, (src, dst)) in self.page_views(from)?.into_iter().zip(self.page_views(to)?).enumerate() {
            let segments = if index < mla_segments && index % 2 == 0 {
                mla_tail_segments(self.geometry.kv.formats.mla, rows)
            } else if index < mla_segments {
                vec![(0, rows * INDEXER_KEY_BYTES)]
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
pub struct Placement {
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
pub struct TargetPrefix<'a> {
    ranks: Vec<Rc<CacheRank<'a>>>,
    layout: FamilyLayout,
    spark: Option<super::executor::spark::SparkCancellation>,
    draft: Option<(CoreView, Vec<Rc<RefCell<DraftContext<'a>>>>)>,
}

fn drain_ranks(ranks: impl Iterator<Item = Result<()>>) -> Result<()> {
    ranks.fold(Ok(()), Result::and)
}

#[test]
fn cancelled_prefix_attempts_every_rank_and_propagates_any_failure() {
    for failure in [Some(0), Some(1), None] {
        let mut attempted = Vec::new();
        let result = drain_ranks((0..2).map(|rank| {
            attempted.push(rank);
            ensure!(failure != Some(rank), "rank failed to drain");
            Ok(())
        }));
        assert_eq!(attempted, [0, 1]);
        assert_eq!(result.is_err(), failure.is_some());
    }
}

// Keep exactly the immutable prefix-copy arenas alive while registered host
// DMA drains. Active SWA, pending and temporary staging are never host slabs.
impl crate::shared::prefix::cuda_copy::SnapshotOwner for CacheRank<'_> {
    fn snapshot_buffers(&self) -> Result<Vec<Buffer>> {
        let mut buffers = vec![self.mla.buffer, self.index.buffer, self.compressed.buffer];
        buffers.extend(self.marks.iter().map(|mark| mark.buffer));
        buffers.extend(self.draft_marks.iter().map(|mark| mark.buffer));
        let actual = buffers.iter().try_fold(0u64, |bytes, buffer| {
            bytes.checked_add(u64::try_from(buffer.bytes)?).context("ERNIE snapshot arena extent")
        })?;
        let expected = self.geometry.pool_bytes().checked_add(self.geometry.snapshot_bytes())
            .and_then(|bytes| self.geometry.draft_mark_bytes().checked_mul(self.geometry.marks as u64)
                .and_then(|marks| bytes.checked_add(marks)))
            .context("ERNIE registered prefix owner size overflow")?;
        let device = self._readers[0].device.id;
        ensure!(actual == expected && buffers.iter().all(|b| b.device_id == device
            && b.bytes > 0 && !b.ptr.is_null()), "ERNIE retained prefix owner extent or device differs");
        Ok(buffers)
    }
}

impl<'a> TargetPrefix<'a> {
    pub fn new(ranks: Vec<Rc<CacheRank<'a>>>) -> Result<Self> {
        Self::from_parts(ranks, None, None)
    }

    pub(super) fn with_draft(ranks: Vec<Rc<CacheRank<'a>>>, view: CoreView, contexts: Vec<Rc<RefCell<DraftContext<'a>>>>,
        spark: Option<super::executor::spark::SparkCancellation>) -> Result<Self> {
        Self::from_parts(ranks, Some((view, contexts)), spark)
    }

    fn from_parts(ranks: Vec<Rc<CacheRank<'a>>>, draft: Option<(CoreView, Vec<Rc<RefCell<DraftContext<'a>>>>)>,
        spark: Option<super::executor::spark::SparkCancellation>) -> Result<Self> {
        let layout = prefix_layout(&ranks.iter().map(|r| r.geometry).collect::<Vec<_>>())?;
        ensure!((layout.draft_bytes > 0) == draft.is_some(), "ERNIE prefix draft admission differs");
        if let Some((_, contexts)) = &draft {
            let draft_ranks = ranks.iter().filter(|r| r.geometry.kv.dspark_stages > 0);
            ensure!(contexts.len() == draft_ranks.clone().count(), "ERNIE prefix draft rank count");
            for (context, rank) in contexts.iter().zip(draft_ranks) {
                let ctx = context.try_borrow()?;
                ensure!(ctx.device_id() == rank._readers[0].device.id && ctx.stream() == rank._readers[0].raw
                    && ctx.ring_layout() == rank.geometry.kv.formats.draft,
                    "ERNIE prefix context requires the retained target stream");
            }
        }
        ensure!(matches!(ranks.len(), 1 | 2) && ranks.iter().all(|r| r.geometry.kv.formats == ranks[0].geometry.kv.formats),
            "ERNIE prefix requires matching rank formats");
        if layout.page_owners == PageOwners::Parity {
            ensure!(ranks.len() == 2, "ERNIE page-split prefix requires two ranks");
            PrefixCopies::pair([(&ranks[0].copies, 0, &ranks[0]._readers), (&ranks[1].copies, 0, &ranks[1]._readers)])?;
        }
        for rank in &ranks { rank.copies.check_layout(&layout)?; }
        Ok(Self { ranks, layout, spark, draft })
    }

    pub(super) fn for_spark(rank: Rc<CacheRank<'a>>, cancellation: super::executor::spark::SparkCancellation) -> Result<Self> {
        Self::with_spark(vec![rank], cancellation)
    }

    pub(super) fn with_spark(ranks: Vec<Rc<CacheRank<'a>>>, cancellation: super::executor::spark::SparkCancellation) -> Result<Self> {
        Self::from_parts(ranks, None, Some(cancellation))
    }

    fn draft_committed(&self, slot: usize, len: usize) -> bool {
        self.draft.as_ref().is_none_or(|(_, contexts)| contexts.iter().all(|c| {
            match c.try_borrow().map_err(anyhow::Error::from).and_then(|ctx| ctx.frontier(slot)) {
                Ok(frontier) => frontier == Some(len as u64),
                Err(error) => {
                    tracing::warn!(slot, len, %error, "ERNIE draft frontier unavailable; refusing prefix publication");
                    false
                }
            }
        }))
    }

    fn reset_slot(&self, slot: usize) -> Result<()> {
        for rank in &self.ranks { rank.reset(slot)?; }
        if let Some((_, contexts)) = &self.draft {
            for ctx in contexts { ctx.try_borrow_mut()?.reset_slot(slot)?; }
        }
        Ok(())
    }

    fn transfer_draft(&self, slot: usize, mark: MarkSlot, len: usize, capture: bool) -> Result<()> {
        if let Some((_, contexts)) = &self.draft {
            for (rank, ctx) in self.ranks.iter().filter(|r| r.geometry.kv.dspark_stages > 0).zip(contexts) {
                ctx.try_borrow_mut()?.transfer_mark(slot, len as u64, rank.draft_mark(mark.0 as usize)?, capture)?;
            }
        }
        Ok(())
    }

    fn spark_publication(&self) -> Result<()> {
        if let Some(spark) = &self.spark {
            self.drain_ranks()?;
            spark.check()?;
        }
        Ok(())
    }
    pub(super) fn rank_count(&self) -> usize { self.ranks.len() }
    pub fn snapshot_owners(&self) -> Vec<Rc<dyn crate::shared::prefix::cuda_copy::SnapshotOwner + 'a>> {
        self.ranks.iter().cloned().map(|rank| rank as Rc<dyn crate::shared::prefix::cuda_copy::SnapshotOwner>).collect()
    }


    pub fn drain_ranks(&self) -> Result<()> {
        // Attempt every stream even if an earlier one fails. The scheduler
        // quarantines the placement when any drain returns an error.
        drain_ranks(self.ranks.iter().map(|rank| rank.drain()))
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
        let kv = KvRecords::mla(self.ranks[0].geometry.kv.formats.mla);
        let split = match self.layout.page_owners {
            PageOwners::Parity => KvSplit::Tokens { ranks: self.ranks.len() },
            PageOwners::Uniform => KvSplit::layers(self.ranks.len()),
        };
        match self.draft.as_ref().map(|(view, _)| view) {
            None => PrefixIdentity::new("ernie55_flash_hca_c128_v1", kv).with_split(split),
            Some(view) => {
                use cuteafd_core::{DraftRecords, DraftSpecies};
                let view_id = match view { CoreView::Original => 1, CoreView::K8Compact => 2,
                    CoreView::K6Compact => 3, CoreView::Fp8Compact => 4 };
                let name = if self.ranks.len() == 2 && self.ranks[1].geometry.kv.dspark_stages == 0 {
                    "ernie55_flash_hca_c128_dspark_whole_lead_v3"
                } else { "ernie55_flash_hca_c128_dspark_v3" };
                use cuteafd_core::{DsparkRingKvLayout, PhysicalKvLayout};
                let layout = self.ranks[0].geometry.kv.formats.draft;
                let world = self.ranks.iter().filter(|rank| rank.geometry.kv.dspark_stages > 0).count();
                PrefixIdentity::new(name, kv).with_split(split)
                    .with_draft(Some(DraftRecords::new(DraftSpecies::BlockDspark, KvRecords::Native)))
                    .with_geometry(&[view_id, DsparkRingKvLayout::STAGES as u64, DsparkRingKvLayout::ROWS as u64,
                        layout.record_id() as u64, layout.version() as u64, layout.record_bytes() as u64,
                        TargetCacheGeometry::DRAFT_CURSOR_BYTES as u64, world as u64])
            }
        }
    }
    fn layout(&self) -> FamilyLayout { self.layout }
    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        cuteafd_engine::prefix::FamilyKvTierSpec::unsupported(
            "ernie55_flash",
            cuteafd_engine::prefix::KvTierPageKind::MlaHybridWithMarks,
            true,
            self.layout.mark_bytes > 0,
            self.layout.page_owners == PageOwners::Parity,
            self.layout.draft_bytes > 0 || self.layout.draft_page_bytes > 0,
            "ernie55_flash carries positional SWA marks (and optional fixed draft rings / BMS open-page marks); vaulted mark and draft payloads are not yet implemented (#1521)",
        )
    }
    /// BMS pages rewrite the open page when it seals (RFC #402 C6), so capture and fork copy it.
    fn write_frontier(&self, len: usize) -> usize {
        if self.ranks[0].mla_format().is_bms() { cuteafd_core::bms_write_frontier(len) } else { len }
    }
    fn pages<'p>(&self, p: &'p Placement) -> &'p [u32] { &p.units }
    fn bind(&self, p: &mut Placement) -> std::result::Result<(), BoxError> {
        self.validate(p, p.len)?;
        self.reset_slot(p.slot)?;
        p.state_len = 0;
        p.pending = false;
        Ok(())
    }
    fn discard(&self, p: &mut Placement) -> std::result::Result<(), BoxError> {
        self.reset_slot(p.slot)?;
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
        if p.pending || !self.draft_committed(p.slot, p.len) || self.spark.as_ref().is_some_and(|spark| spark.check().is_err()) { 0 } else { p.len.min(p.state_len) }
    }
    fn capture(&self, mark: MarkSlot, p: &Placement, len: usize) -> std::result::Result<(), BoxError> {
        self.spark_publication()?;
        self.validate(p, len)?;
        if p.pending || len != p.len || len != p.state_len || !self.draft_committed(p.slot, len) { return Err("ERNIE mark is not a committed frontier".into()); }
        for rank in &self.ranks { rank.state_copy(p.slot, mark.0 as usize, true, len)?; }
        self.transfer_draft(p.slot, mark, len, true)?;
        self.spark_publication()?;
        Ok(())
    }
    fn restore(&self, mark: Option<MarkSlot>, p: &mut Placement, len: usize) -> std::result::Result<(), BoxError> {
        self.spark_publication()?;
        self.validate(p, len)?;
        let mark = mark.context("ERNIE exact prefix requires SWA and pending state")?;
        for rank in &self.ranks { rank.state_copy(p.slot, mark.0 as usize, false, len)?; }
        self.transfer_draft(p.slot, mark, len, false)?;
        self.spark_publication()?;
        p.len = len;
        p.state_len = len;
        p.pending = false;
        Ok(())
    }
    fn page_device(&self, page: u32) -> Option<u8> {
        match self.layout.page_owners {
            PageOwners::Parity => Some((page & 1) as u8),
            PageOwners::Uniform => None,
        }
    }
    fn copy_rows(&self, copy: TailCopy) -> std::result::Result<(), BoxError> {
        let owner = self.page_device(copy.from);
        if copy.owner != owner || (owner.is_some() && copy.from % 2 != copy.to % 2) {
            return Err("ERNIE COW owner and page parity differ".into());
        }
        for rank in &self.ranks { rank.copy_tail(copy.from as usize, copy.to as usize, copy.rows)?; }
        Ok(())
    }
    fn drain(&self) -> std::result::Result<(), BoxError> {
        self.drain_ranks()?;
        Ok(())
    }
    fn page_segments(&self, page: u32) -> Vec<cuteafd_hostcache::copy::DeviceRange> {
        // PrefixFamily supplies validated admitted page/mark indices. A missing
        // rank segment is an internal invariant violation, never a partial DMA.
        let segments: Vec<_> = self.ranks.iter().flat_map(|rank|
            rank.page_views(page as usize).expect("ERNIE admitted prefix page segments"))
            .map(crate::shared::prefix::cuda_copy::range).collect();
        assert_eq!(segments.iter().map(|s| s.bytes).sum::<usize>(), self.layout.page_bytes,
            "ERNIE prefix page segments must cover every retained rank");
        segments
    }
    fn draft_mark_segments(&self, mark: MarkSlot) -> Option<Vec<cuteafd_hostcache::copy::DeviceRange>> {
        self.draft.as_ref().map(|_| {
            let segments: Vec<_> = self.ranks.iter().filter(|r| r.geometry.kv.dspark_stages > 0).map(|rank|
                rank.draft_mark(mark.0 as usize).expect("ERNIE admitted draft mark segments"))
                .map(crate::shared::prefix::cuda_copy::range).collect();
            assert_eq!(segments.iter().map(|s| s.bytes).sum::<usize>(), self.layout.draft_bytes,
                "ERNIE draft mark must cover every retained rank");
            segments
        })
    }
    fn mark_segments(&self, mark: MarkSlot) -> Vec<cuteafd_hostcache::copy::DeviceRange> {
        let segments: Vec<_> = self.ranks.iter().map(|rank|
            rank.mark(mark.0 as usize).expect("ERNIE admitted target mark segments"))
            .map(crate::shared::prefix::cuda_copy::range).collect();
        assert_eq!(segments.iter().map(|s| s.bytes).sum::<usize>(), self.layout.mark_bytes,
            "ERNIE target mark must cover every retained rank");
        segments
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

#[test]
fn hca_batch_padding_preserves_real_rows_and_suppresses_cache_writes() -> Result<()> {
    let mut batch = HcaBatch::new(
        &[
            Span { slot: 2, start: 127, rows: 2, pages: &[5] },
            Span { slot: 0, start: 255, rows: 1, pages: &[9, 11] },
        ],
        4,
        4,
    )?;
    let expected_swa_commit = batch.swa_commit.clone();
    let expected_pages = batch.compressed_pages.clone();
    let last_pos = *batch.positions.last().unwrap();
    let last_seq = *batch.sequence_ids.last().unwrap();
    let last_read = *batch.swa_read_slots.last().unwrap();
    let orig_positions = batch.positions.clone();
    let orig_seqs = batch.sequence_ids.clone();
    let orig_compressor = batch.compressor.clone();
    let orig_swa_write = batch.swa_write_slots.clone();
    let orig_swa_read = batch.swa_read_slots.clone();

    batch.pad_to(8)?;
    assert_eq!(batch.positions.len(), 8);
    assert_eq!(&batch.positions[..3], &orig_positions);
    assert_eq!(&batch.positions[3..], &[last_pos; 5]);
    assert_eq!(&batch.sequence_ids[..3], &orig_seqs);
    assert_eq!(&batch.sequence_ids[3..], &[last_seq; 5]);
    assert_eq!(&batch.compressor[..3], &orig_compressor);
    assert_eq!(&batch.compressor[3..], &[[0, -1, 0, 0, -1]; 5]);
    assert_eq!(&batch.swa_write_slots[..3], &orig_swa_write);
    assert!(batch.swa_write_slots[..3].iter().all(|slot| *slot >= 0));
    assert_eq!(&batch.swa_write_slots[3..], &[-1; 5]);
    assert_eq!(&batch.swa_read_slots[..3], &orig_swa_read);
    assert_eq!(&batch.swa_read_slots[3..], &[last_read; 5]);
    assert_eq!(batch.swa_commit, expected_swa_commit);
    assert_eq!(batch.compressed_pages, expected_pages);
    assert!(batch.pad_to(7).is_err());
    Ok(())
}
