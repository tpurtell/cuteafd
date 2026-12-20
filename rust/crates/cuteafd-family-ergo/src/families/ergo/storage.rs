//! Allocating views of the admitted Ergo LanePlanes and StepTables. One backing
//! each; the planner owns every extent. Wave slots preserve the five span
//! planes, while the other scratch planes are reused by the shared pipeline.
use crate::shared::{
    bms_kernels::{CommitSeals, WaveSeals}, bms_seal::{BmsSeal, PrefillSealer, commit_seals},
    memory::{
        Tag,
        device::{Allocation, Device},
    },
    prefix::view,
};
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, ergo::bms_post::Phase};
use cuteafd_loader_ergo::{families::ergo::cache::PAGE_ROWS, families::ergo::cache::SWA_RING_STEP, families::ergo::lane::ALIGN, families::ergo::lane::LanePlanes, families::ergo::lane::STEP_HEADER_BYTES, families::ergo::lane::STEP_HEADER_PLANE, families::ergo::lane::StepTables};
use std::{
    collections::{BTreeMap, HashSet},
    ffi::c_void,
};

pub struct LaneStorage<'a> {
    backing: Allocation<'a>,
    layout: LanePlanes,
    at: BTreeMap<&'static str, usize>,
}
impl<'a> LaneStorage<'a> {
    pub fn allocate(device: Device<'a>, layout: LanePlanes) -> Result<Self> {
        let mut offset = 0usize;
        let mut at = BTreeMap::new();
        for (&name, &bytes) in &layout.planes {
            at.insert(name, offset);
            offset = offset
                .checked_add(bytes.next_multiple_of(ALIGN))
                .context("Ergo lane extent overflow")?;
        }
        ensure!(
            offset == layout.bytes()?,
            "Ergo lane backing differs from planner"
        );
        Ok(Self {
            backing: Allocation::new(device, offset, Tag::workspace("ergo/lane"))?,
            layout,
            at,
        })
    }
    /// A wave's plane as the plane its prefill requests are sent from.
    ///
    /// # Safety
    /// As [`crate::shared::spark_waves::RequestPlane::new`], for this lane's backing.
    pub unsafe fn request_plane(&self, name: &str, wave: usize) -> Result<crate::shared::spark_waves::RequestPlane> {
        // SAFETY: forwarded; the plane lies in this lane's one backing.
        unsafe { crate::shared::spark_waves::RequestPlane::new(self.plane(name, wave)?, self.backing.buffer) }
    }
    pub fn plane(&self, name: &str, wave: usize) -> Result<Buffer> {
        ensure!(wave < self.layout.waves, "Ergo wave outside allocated span");
        let base = *self
            .at
            .get(name)
            .with_context(|| format!("Ergo lane has no {name} plane"))?;
        let total = self.layout.planes[name];
        let (offset, bytes) = if LanePlanes::SPAN.contains(&name) {
            ensure!(
                total % self.layout.waves == 0,
                "Ergo span extent differs from wave count"
            );
            let unit = total / self.layout.waves;
            (base + wave * unit, unit)
        } else {
            (base, total)
        };
        view(self.backing.buffer, offset, bytes)
    }
}

/// One token-contiguous sequence in the step. Pages are reserved by the common
/// cache before scheduling (COW already resolved). No allocation or policy here.
#[derive(Clone, Copy, Debug)]
pub struct Sequence<'p> {
    /// Whole prefill call end for a pipelined unit. Packed members end in this launch.
    pub call_end: Option<usize>,
    pub slot: usize,
    pub start: usize,
    pub rows: usize,
    pub pages: &'p [u32],
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Metadata {
    staging_slots: Option<Vec<i32>>,
    seals: PrefillSealer,
    commits: Vec<BmsSeal>,
    pool_pages: usize,
    positions: Vec<i64>,
    ring_slots: Vec<i64>,
    seq_first: Vec<i32>,
    page_slots: Vec<i64>,
    step_slots: Vec<i64>,
    page_table: Vec<i32>,
    // The positive admitted pitch is the physical extent in both modes.
    // Ordinary attention maps shared prefill to native address pitch zero.
    table_stride: usize,
    shared: bool,
}
impl Metadata {
    pub fn build(
        layout: &StepTables,
        sequences: &[Sequence<'_>],
        ring_rows: usize,
        slots: usize,
        pages: usize,
        context: usize,
        prefill: bool,
    ) -> Result<Self> {
        ensure!(
            !sequences.is_empty()
                && ring_rows > 0
                && (!prefill || sequences.len() == 1 || sequences.len() <= layout.decode_rows),
            "Ergo step geometry"
        );
        let count = sequences
            .iter()
            .try_fold(0usize, |sum, s| sum.checked_add(s.rows))
            .context("Ergo step row overflow")?;
        ensure!(
            (1..=if prefill {
                layout.rows
            } else {
                layout.decode_rows
            })
                .contains(&count),
            "Ergo step exceeds admitted rows"
        );
        let mut out = Self {
            seals: PrefillSealer::default(),
            commits: Vec::new(),
            pool_pages: pages,
            staging_slots: layout.staging.map(|_| Vec::with_capacity(count)),
            positions: Vec::with_capacity(count),
            ring_slots: Vec::with_capacity(count),
            seq_first: Vec::with_capacity(count),
            page_slots: Vec::with_capacity(count),
            step_slots: Vec::with_capacity(count),
            page_table: Vec::new(),
            table_stride: layout.stride,
            shared: prefill,
        };
        let mut seen = HashSet::new();
        for s in sequences {
            ensure!(
                s.rows > 0 && s.slot < slots && seen.insert(s.slot),
                "Ergo sequence slot invalid/repeated"
            );
            ensure!(
                prefill || s.rows <= SWA_RING_STEP as usize,
                "Ergo decode exceeds rollback storage"
            );
            let end = s
                .start
                .checked_add(s.rows)
                .context("Ergo frontier overflow")?;
            ensure!(
                end <= context
                    && end.div_ceil(PAGE_ROWS as usize) <= s.pages.len()
                    && s.pages.len() <= layout.stride
                    && s.pages.iter().all(|&p| (p as usize) < pages),
                "Ergo step extends past admitted page table/context"
            );
            if let (Some(bank), Some(ids)) = (layout.staging, &mut out.staging_slots) {
                ensure!(s.slot < bank.slots, "Ergo BMS slot outside admitted bank");
                let slot = i32::try_from(s.slot)?;
                let unit = s.start..end;
                if prefill {
                    let call_end = s.call_end.unwrap_or(end);
                    // The reader subtracts position % 64 from the launch row for -1.
                    // Validate each member independently. Only whole interior pages
                    // can use launch rows, never a neighbour's prefix or suffix.
                    out.seals.member(slot, s.pages, PAGE_ROWS as usize, unit.clone(), call_end, out.positions.len())?;
                    ids.extend(unit.clone().map(|p| {
                        if cuteafd_core::prefill_stages(p, &unit, call_end) { slot } else { -1 }
                    }));
                } else {
                    ensure!(cuteafd_core::seal_page(s.start) == cuteafd_core::seal_page(end - 1),
                        "Ergo BMS verify crosses an open page");
                    out.commits.extend(commit_seals(slot, s.pages, PAGE_ROWS as usize, s.start, end)?);
                    ids.resize(ids.len() + s.rows, slot);
                }
            }
            let base = s
                .slot
                .checked_mul(ring_rows)
                .context("Ergo ring base overflow")?;
            let first = i32::try_from(out.positions.len())?;
            let mut table = s
                .pages
                .iter()
                .map(|&p| i32::try_from(p))
                .collect::<Result<Vec<_>, _>>()?;
            table.resize(layout.stride, -1);
            for p in s.start..end {
                out.positions.push(i64::try_from(p)?);
                out.ring_slots.push(i64::try_from(
                    base.checked_add(p % ring_rows)
                        .context("Ergo ring offset overflow")?,
                )?);
                out.seq_first.push(first);
                out.page_slots.push(
                    i64::from(s.pages[p / PAGE_ROWS as usize]) * PAGE_ROWS as i64
                        + (p % PAGE_ROWS as usize) as i64,
                );
                out.step_slots.push(i64::try_from(out.step_slots.len())?);
                if !prefill || layout.staging.is_some() {
                    out.page_table.extend_from_slice(&table);
                }
            }
            if prefill && layout.staging.is_none() {
                out.page_table.extend_from_slice(&table);
            }
        }
        Ok(out)
    }
    /// Validate against the destination bank before the first ordered copy.
    /// A packed page starts at launch row r - position % 64, which need not
    /// be a multiple of 64 when another request precedes this one.
    fn check_staging(&self, staging: Option<cuteafd_core::BmsStaging>) -> Result<()> {
        let (Some(bank), Some(ids)) = (staging, &self.staging_slots) else {
            ensure!(staging.is_none() && self.staging_slots.is_none(), "Ergo BMS bank mismatch");
            return Ok(());
        };
        ensure!((1..=64).contains(&bank.slots), "Ergo BMS staging bank outside writer ABI");
        let page = cuteafd_core::KV_BMS_SEAL_ROWS;
        ensure!(ids.len() == self.rows() && self.seq_first.len() == self.rows(),
            "Ergo BMS staging row count mismatch");
        let mut row = 0;
        while row < ids.len() {
            let slot = ids[row];
            if slot != -1 {
                ensure!(slot >= 0 && (slot as usize) < bank.slots, "Ergo BMS slot outside admitted bank");
                row += 1;
                continue;
            }
            let first = self.positions[row];
            ensure!(self.shared && first >= 0 && first as usize % page == 0 && ids.len() - row >= page
                && (row..row + page).all(|r| ids[r] == -1 && self.seq_first[r] == self.seq_first[row]
                    && self.positions[r] == first + (r - row) as i64),
                "Ergo BMS launch rows must cover one complete page of one sequence");
            row += page;
        }
        Ok(())
    }

    pub fn rows(&self) -> usize {
        self.positions.len()
    }
    /// Pad a decode/verify batch up to its bucket row count with inactive sentinels.
    /// Live prefix state (`positions < 0`, `ring_slots = -1`, `page_slots = -1`,
    /// `step_slots = -1`, `page_table = -1`) is untouched while `seq_first[r] = r`
    /// keeps the SWA ring offset index strictly within `0..target_rows`.
    pub fn pad_to(&mut self, target_rows: usize) -> Result<()> {
        let live = self.positions.len();
        ensure!(
            self.staging_slots.is_none() && !self.shared && target_rows >= live && live > 0,
            "Ergo decode metadata pad extent invalid"
        );
        if target_rows == live {
            return Ok(());
        }
        self.positions.resize(target_rows, -1);
        self.ring_slots.resize(target_rows, -1);
        self.page_slots.resize(target_rows, -1);
        self.step_slots.resize(target_rows, -1);
        for row in live..target_rows {
            self.seq_first.push(i32::try_from(row)?);
        }
        self.page_table
            .resize(target_rows * self.table_stride, -1);
        Ok(())
    }
}

/// Both attention kernels take their addresses from the same ordered upload.
pub(super) struct BmsStep {
    pub(super) staging: cuteafd_core::BmsStaging,
    phase: Phase,
    pub(super) seals: Option<WaveSeals>,
    pub(super) commit: Option<CommitSeals>,
    pub(super) pool_pages: usize,
    rows: usize,
    positions: Buffer,
    page_slots: Buffer,
    staging_slots: Buffer,
    pub(super) page_table: Buffer,
    pub(super) table_stride: usize,
}

impl BmsStep {
    pub(super) fn bind(
        &self,
        bank: cuteafd_core::BmsStaging,
        post: &mut cuteafd_ffi::ergo::QkvPostBatch,
    ) -> Result<(Phase, Buffer)> {
        ensure!(bank == self.staging && self.rows == post.rows, "Ergo BMS step/cache mismatch");
        post.positions = self.positions;
        post.slots = self.page_slots;
        Ok((self.phase, self.staging_slots))
    }
}

pub struct StepStorage<'a> {
    backing: Allocation<'a>,
    layout: StepTables,
    stream: *mut c_void,
}
impl<'a> StepStorage<'a> {
    pub fn layout(&self) -> StepTables { self.layout }

    pub fn allocate(
        device: Device<'a>,
        layout: StepTables,
        stream: *mut c_void,
    ) -> Result<Self> {
        ensure!(
            !stream.is_null(),
            "Ergo metadata requires its compute stream"
        );
        let owned = Self {
            backing: Allocation::new(device, layout.bytes(), Tag::workspace("ergo/step-metadata"))?,
            layout,
            stream,
        };
        device.run(|| {
            let mut bytes = 0;
            for bank in 0..owned.layout.banks() {
                for (name, _, extent) in owned.layout.planes(bank) {
                    let plane = owned.plane(bank, name)?;
                    // SAFETY: live rank-local destination and bound stream, no work queued yet.
                    unsafe {
                        device.library.reserve_h2d_ordered(plane, stream)?;
                    }
                    bytes += extent;
                }
            }
            ensure!(
                bytes == owned.layout.ordered_upload_bytes(),
                "Ergo metadata staging differs from planner"
            );
            Ok(())
        })?;
        Ok(owned)
    }
    pub fn plane(&self, bank: usize, name: &str) -> Result<Buffer> {
        ensure!(
            bank < self.layout.banks(),
            "Ergo metadata bank outside admission"
        );
        let (_, at, bytes) = self
            .layout
            .planes(bank)
            .into_iter()
            .find(|(n, _, _)| *n == name)
            .with_context(|| format!("Ergo step has no {name} plane"))?;
        view(
            self.backing.buffer,
            self.layout.bank_offset(bank) + at,
            bytes,
        )
    }
    /// The decode bank's `DecodeStepHeader`: its first word is the stable
    /// `*d_live_rows` address bucketed decode sections capture.
    pub fn live_rows_ptr(&self) -> Result<*const u32> {
        let plane = self.plane(self.layout.decode_bank(), STEP_HEADER_PLANE)?;
        ensure!(plane.bytes == STEP_HEADER_BYTES && plane.ptr as usize % 16 == 0,
            "Ergo step header plane differs from the decode step ABI");
        Ok(plane.ptr.cast_const().cast())
    }
    /// Orders `header` on the rank stream before every later launch of the
    /// step. The next step's upload is ordered after this step's kernels on
    /// the same stream, so a replay never reads another step's live count.
    pub fn upload_header(&self, header: &cuteafd_ffi::DecodeStepHeader, stream: *mut c_void) -> Result<()> {
        ensure!(stream == self.stream, "Ergo step header stream differs from its metadata stream");
        let plane = self.plane(self.layout.decode_bank(), STEP_HEADER_PLANE)?;
        let device = self.backing.device;
        device.run(|| {
            // SAFETY: rank-local admitted plane reserved at allocation; the
            // ordered upload retains its source until the stream reaches it.
            unsafe { device.library.copy_h2d_reserved(plane, header.as_bytes(), stream) }
        })
    }
    /// The ordered helper retains source until completion; all device readers
    /// see the table before compute. No new device backing per request.
    pub(super) fn upload(&self, bank: usize, m: &Metadata, stream: *mut c_void) -> Result<Option<BmsStep>> {
        ensure!(
            stream == self.stream && m.shared == (bank != self.layout.decode_bank()),
            "Ergo metadata bank/phase mismatch"
        );
        m.check_staging(self.layout.staging)?;
        let mut seals = None;
        let mut commit = None;
        let mut prepared = None;
        if let Some(staging) = self.layout.staging {
            let limit = cuteafd_core::KV_BMS_SEAL_ROWS;
            ensure!(m.positions.iter().all(|&p| (0..limit as i64).contains(&p)),
                "Ergo BMS needs prior-page reads");
            ensure!(m.table_stride == self.layout.stride && m.page_table.len() == m.rows() * m.table_stride,
                "Ergo BMS requires one page table per query");
            let mut owners = HashSet::new();
            for (row, &first) in m.seq_first.iter().enumerate() {
                if first as usize == row {
                    ensure!(owners.insert(m.page_table[row * m.table_stride]),
                        "Ergo BMS sequences share a writable page");
                }
            }
            if !m.seals.is_empty() {
                let list = self.plane(bank, "prefill_seals")?;
                let (plan, bytes) = WaveSeals::prepare(&m.seals, list, staging.slots, m.pool_pages, m.rows())?;
                seals = Some(plan);
                prepared = Some((list, bytes));
            } else if !m.commits.is_empty() {
                let list = self.plane(bank, "commit_seals")?;
                let (plan, bytes) = CommitSeals::prepare(&m.commits, list, staging.slots, m.pool_pages)?;
                commit = Some(plan);
                prepared = Some((list, bytes));
            }
        }
        let device = self.backing.device;
        device.run(|| {
            let mut i64_bytes = Vec::new();
            let mut i32_bytes = Vec::new();
            for (name, values) in [
                ("positions", &m.positions),
                ("ring_slots", &m.ring_slots),
                ("page_slots", &m.page_slots),
                ("step_slots", &m.step_slots),
            ] {
                i64_bytes.clear();
                i64_bytes.extend(values.iter().flat_map(|v| v.to_ne_bytes()));
                let buffer = self.plane(bank, name)?;
                ensure!(
                    i64_bytes.len() <= buffer.bytes,
                    "Ergo metadata source exceeds plane"
                );
                // SAFETY: rank-local admitted buffer, ordered upload retains its source.
                unsafe {
                    device
                        .library
                        .copy_h2d_reserved(buffer, &i64_bytes, stream)?;
                }
            }
            let page_table_bank = if self.layout.staging.is_none() && m.shared && m.page_table.len() > m.table_stride {
                self.layout.decode_bank()
            } else {
                bank
            };
            for (name, target_bank, values) in [
                ("seq_first", bank, &m.seq_first),
                ("page_table", page_table_bank, &m.page_table),
            ].into_iter().chain(m.staging_slots.as_ref().map(|ids| ("staging_slots", bank, ids))) {
                i32_bytes.clear();
                i32_bytes.extend(values.iter().flat_map(|v| v.to_ne_bytes()));
                let buffer = self.plane(target_bank, name)?;
                ensure!(
                    i32_bytes.len() <= buffer.bytes,
                    "Ergo metadata source exceeds plane"
                );
                // SAFETY: as above, checked extent of the selected metadata bank.
                unsafe {
                    device
                        .library
                        .copy_h2d_reserved(buffer, &i32_bytes, stream)?;
                }
            }
            if let Some((list, bytes)) = prepared {
                // SAFETY: this wave owns its reserved plane until its last
                // layer. The next reuse is ordered on the same rank stream.
                unsafe { device.library.copy_h2d_reserved(list, &bytes, stream)? };
            }
            self.layout.staging.map(|staging| Ok(BmsStep {
                seals,
                commit,
                pool_pages: m.pool_pages,
                staging,
                phase: if m.shared { Phase::Prefill } else { Phase::Decode },
                rows: m.rows(),
                positions: self.plane(bank, "positions")?,
                page_slots: self.plane(bank, "page_slots")?,
                staging_slots: self.plane(bank, "staging_slots")?,
                page_table: self.plane(bank, "page_table")?,
                table_stride: self.layout.stride,
            })).transpose()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn swa_precommit_never_overwrites_visible_committed_window() -> Result<()> {
        // Test actual loader ring geometry, not numerical CUDA behavior. Native
        // MimoRingCommit writes only the newest step row per slot for long
        // prefill; short decode append preserves all old visible ring rows.
        let cfg = cuteafd_loader_ergo::families::ergo::ErgoConfig::from_hf(
            &cuteafd_loader_placement::plan::testing::ergo_config(),
        )?;
        let ring = cuteafd_loader_ergo::families::ergo::cache::swa_ring(&cfg)?;
        assert_eq!((ring.window, ring.step, ring.rows), (512, 64, 576));
        let slots = |runs: Vec<cuteafd_core::prefix::RingRun>| {
            runs.into_iter()
                .flat_map(|r| r.slot..r.slot + r.rows)
                .collect::<HashSet<_>>()
        };
        for base in [0u64, 1, 63, 64, 511, 512, 575, 576, 577, 1024, 1 << 20] {
            let visible = slots(ring.visible(base));
            for rows in 1..=64 {
                let future = slots(ring.proposal(base, rows).unwrap());
                assert!(visible.is_disjoint(&future));
                for kept in 0..=rows {
                    let rejected = slots(ring.proposal(base + kept, rows - kept).unwrap());
                    assert!(slots(ring.visible(base + kept)).is_disjoint(&rejected));
                }
            }
        }
        Ok(())
    }
    #[test]
    fn one_million_context_sixteen_slots_has_exact_decode_metadata_bank() -> Result<()> {
        use cuteafd_loader_ergo::families::ergo::lane::MAX_DECODE_ROWS;
        let slots=16;
        let context=1<<20;
        let pages=(0..16384u32).collect::<Vec<_>>();
        // Verify exact runtime metadata widths, including
        // uneven member extents at 65 rather than rounding to the native cover.
        for decode_rows in [64usize, 65, 96, MAX_DECODE_ROWS] {
            let expected_table_bytes = decode_rows * 16384 * 4;
            let layout=StepTables::new(2752,decode_rows,context,3)?;
            assert_eq!(layout.stride,16384);
            let decode=layout.planes(layout.decode_bank());
            let size=|name|decode.iter().find(|(n,_,_)|*n==name).unwrap().2;
            assert_eq!(size("page_table"),expected_table_bytes);
            assert_eq!(layout.planes(0).iter().find(|(n,_,_)|*n=="page_table").unwrap().2,64<<10);
            assert_eq!(size("positions"),decode_rows*8);
            assert_eq!(size("seq_first"),decode_rows*4);
            let sequences=(0..slots)
                .map(|slot| {
                    let rows = decode_rows / slots + usize::from(slot < decode_rows % slots);
                    Sequence { call_end: None, slot, start: context as usize - rows, rows, pages: &pages }
                })
                .collect::<Vec<_>>();
            let meta=Metadata::build(&layout,&sequences,576,slots,layout.stride,context as usize,false)?;
            assert_eq!(meta.rows(),decode_rows);
            assert_eq!(meta.page_table.len()*4,size("page_table"));
            assert_eq!(meta.positions.len()*8,size("positions"));
            assert_eq!(meta.seq_first.len()*4,size("seq_first"));
        }
        // Single sequence past per-sequence SWA rollback tail (64) still fails closed even at decode_rows=128.
        let wide=StepTables::new(2752,MAX_DECODE_ROWS,context,3)?;
        assert!(Metadata::build(&wide,&[Sequence{call_end:None,slot:0,start:0,rows:65,pages:&pages}],576,slots,wide.stride,context as usize,false).is_err());
        assert!(StepTables::new(2752,MAX_DECODE_ROWS+1,context,3).is_err());
        // Reduced resolved scheduler capacity reduces every decode plane.
        let smaller=StepTables::new(2752,32,context,3)?;
        assert_eq!(smaller.planes(smaller.decode_bank()).iter().find(|(n,_,_)|*n=="page_table").unwrap().2,2<<20);
        let sixty_four=(0..slots).map(|slot|Sequence{call_end:None,slot,start:context as usize-4,rows:4,pages:&pages}).collect::<Vec<_>>();
        assert!(Metadata::build(&smaller,&sixty_four,576,slots,smaller.stride,context as usize,false).is_err());
        Ok(())
    }

    #[test]
    fn bms_upload_checks_each_packed_member_against_the_destination_bank() -> Result<()> {
        use cuteafd_core::GqaRowServingLayout::{I4m, I8};
        use cuteafd_loader_ergo::families::ergo::{ErgoConfig, cache::ErgoCacheLayout};
        let cfg = ErgoConfig::from_hf(&cuteafd_loader_placement::plan::testing::ergo_config())?;
        let cache = ErgoCacheLayout::for_bms_writer(&cfg, I4m, I8, 2, 64)?;
        let layout = cuteafd_loader_ergo::placement::families::ergo::step_tables(128, 64, 256, 2, &cache)?;
        let build = |seqs: &[Sequence<'_>], prefill| {
            Metadata::build(&layout, seqs, cache.ring.rows as usize, 3, 4, 256, prefill)
        };
        let a = Sequence { slot: 1, start: 63, rows: 1, pages: &[0, 1], call_end: None };
        let b = Sequence { slot: 0, start: 64, rows: 65, pages: &[1, 2, 3], call_end: None };
        let packed = build(&[a, b], true)?;
        packed.check_staging(cache.staging)?;
        let ids = packed.staging_slots.as_ref().unwrap();
        assert_eq!(ids[0], 1);
        assert_eq!(ids[1..65], [-1; 64]);
        assert_eq!(ids[65], 0);
        for (row, invalid) in [(0, -1), (1, -2), (64, 0), (65, -1), (65, 2)] {
            let mut bad = packed.clone();
            bad.staging_slots.as_mut().unwrap()[row] = invalid;
            assert!(bad.check_staging(cache.staging).is_err());
        }
        let mut split = packed.clone();
        split.seq_first[64] = 64;
        assert!(split.check_staging(cache.staging).is_err());
        let intermediate = build(&[Sequence { rows: 64, call_end: Some(129), ..b }], true)?;
        assert_eq!(intermediate.staging_slots.unwrap(), [-1; 64]);
        assert!(build(&[Sequence { slot: 2, ..a }], true).is_err());
        assert!(build(&[Sequence { rows: 2, ..a }], true).is_err());
        assert!(build(&[Sequence { rows: 2, ..a }], false).is_err());
        let mut decode = build(&[Sequence { rows: 64, ..b }], false)?;
        assert_eq!(decode.staging_slots.as_ref().unwrap(), &[0; 64]);
        decode.staging_slots.as_mut().unwrap().fill(-1);
        assert!(decode.check_staging(cache.staging).is_err());
        Ok(())
    }

    #[test]
    fn decode_metadata_has_stable_pitch_and_ring_addresses() -> Result<()> {
        let cfg = cuteafd_loader_ergo::families::ergo::ErgoConfig::from_hf(
            &cuteafd_loader_placement::plan::testing::ergo_config(),
        )?;
        let layout = StepTables::new(2752, 64, 4096, 3)?;
        let ring = cuteafd_loader_ergo::families::ergo::cache::swa_ring(&cfg)?.rows as usize;
        let a = (0..12).collect::<Vec<_>>();
        let b = (20..40).collect::<Vec<_>>();
        let meta = Metadata::build(
            &layout,
            &[
                Sequence {
                    call_end: None,
                    slot: 1,
                    start: 575,
                    rows: 4,
                    pages: &a,
                },
                Sequence {
                    call_end: None,
                    slot: 3,
                    start: 63,
                    rows: 2,
                    pages: &b,
                },
            ],
            ring,
            4,
            64,
            4096,
            false,
        )?;
        assert_eq!(meta.positions, [575, 576, 577, 578, 63, 64]);
        assert_eq!(meta.seq_first, [0, 0, 0, 0, 4, 4]);
        assert_eq!(meta.ring_slots, [1151, 576, 577, 578, 1791, 1792]);
        assert_eq!(meta.page_slots, [575, 576, 577, 578, 1343, 1344]);
        assert_eq!(meta.table_stride, 64);
        assert_eq!(meta.page_table.len(), 64 * 6);
        assert_eq!(
            &meta.page_table[4 * 64..4 * 64 + b.len()],
            &b.iter().map(|&p| p as i32).collect::<Vec<_>>()
        );
        let mut padded = meta.clone();
        padded.pad_to(8)?;
        assert_eq!(padded.rows(), 8);
        assert_eq!(&padded.positions[..6], &meta.positions[..]);
        assert_eq!(&padded.positions[6..], &[-1, -1]);
        assert_eq!(&padded.ring_slots[6..], &[-1, -1]);
        assert_eq!(&padded.page_slots[6..], &[-1, -1]);
        assert_eq!(&padded.step_slots[6..], &[-1, -1]);
        assert_eq!(&padded.seq_first[6..], &[6, 7]);
        assert!(padded.page_table[6 * 64..].iter().all(|&p| p == -1));
        assert!(padded.pad_to(7).is_err());
        let single = Metadata::build(
            &layout,
            &[Sequence {
                call_end: None,
                slot: 1,
                start: 575,
                rows: 4,
                pages: &a,
            }],
            ring,
            4,
            64,
            4096,
            true,
        )?;
        assert_eq!(single.positions, &meta.positions[..4]);
        assert_eq!(single.ring_slots, &meta.ring_slots[..4]);
        assert_eq!(single.page_slots, &meta.page_slots[..4]);
        assert_eq!(single.page_table.len(), 64);
        assert!(
            Metadata::build(
                &layout,
                &[Sequence {
                    call_end: None,
                    slot: 2,
                    start: 0,
                    rows: 65,
                    pages: &a
                }],
                ring,
                4,
                64,
                4096,
                false
            )
            .is_err()
        );
        assert!(
            Metadata::build(
                &layout,
                &[Sequence {
                    call_end: None,
                    slot: 2,
                    start: 0,
                    rows: 1,
                    pages: &[64]
                }],
                ring,
                4,
                64,
                4096,
                false
            )
            .is_err()
        );
        // Packed multi-sequence prefill retains per-sequence seq_first and one row per sequence in page_table.
        let packed = Metadata::build(
            &layout,
            &[
                Sequence {
                    call_end: None,
                    slot: 0,
                    start: 10,
                    rows: 100,
                    pages: &a,
                },
                Sequence {
                    call_end: None,
                    slot: 2,
                    start: 511,
                    rows: 70,
                    pages: &b,
                },
            ],
            ring,
            4,
            64,
            4096,
            true,
        )?;
        assert!(packed.shared);
        assert_eq!(packed.rows(), 170);
        assert!(packed.seq_first[..100].iter().all(|&v| v == 0));
        assert!(packed.seq_first[100..].iter().all(|&v| v == 100));
        assert_eq!(packed.page_table.len(), 2 * 64);
        assert_eq!(&packed.page_table[..a.len()], &a.iter().map(|&p| p as i32).collect::<Vec<_>>());
        assert_eq!(&packed.page_table[64..64 + b.len()], &b.iter().map(|&p| p as i32).collect::<Vec<_>>());
        Ok(())
    }
}
