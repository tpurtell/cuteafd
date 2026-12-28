//! Spark-side host-backed PushDestination for RemoteArena Engram loads (Decision #163).
//!
//! `HostArenaPushDestination` maps the entire logical destination into the host tail
//! (`device_bytes() == 0`, `logical_bytes() == arena_bytes`), letting SparkNest stream
//! checkpoint rows directly into a Spark host arena (`ThpHostArena` or owned buffer in tests)
//! via `push_consumer::consume` with zero SparkNest wire-protocol changes and zero GPU DMA.

use super::{
    device::Device,
    push_consumer::PushDestination,
    weight_arena::{Coverage, ExpectedCoverage},
};
use anyhow::{Context, Result, bail, ensure};
use cuteafd_core::remote_arena::REMOTE_ARENA_THP_BYTES;
use cuteafd_ffi::{CuteafdDeviceBuffer, thp_arena::ThpHostArena};
use cuteafd_loader_placement::push_load::builder::CheckedPlan;

/// Host-resident arena storage backing a [`HostArenaPushDestination`].
///
/// Supports both production 2 MiB THP arenas (`ThpHostArena`) and plain owned byte buffers
/// (`Vec<u8>`) for deterministic CPU unit tests without requiring hugepages.
pub enum HostArenaBacking {
    Thp(ThpHostArena),
    #[cfg(any(test, feature = "test-support"))]
    Owned(Vec<u8>),
}

impl HostArenaBacking {
    /// Wraps a strictly 2 MiB THP-backed host arena after checking base and length alignment.
    pub fn from_thp(arena: ThpHostArena) -> Result<Self> {
        let addr = arena.as_ptr() as usize;
        let len = arena.len();
        ensure!(len > 0, "ThpHostArena backing must be nonzero");
        ensure!(
            addr % REMOTE_ARENA_THP_BYTES == 0 && len % REMOTE_ARENA_THP_BYTES == 0,
            "ThpHostArena backing [{addr:#x}, +{len}) is not 2 MiB THP-aligned"
        );
        Ok(Self::Thp(arena))
    }

    /// Wraps an owned host byte buffer (deterministic unit tests).
    #[cfg(any(test, feature = "test-support"))]
    pub fn from_owned(bytes: Vec<u8>) -> Self {
        Self::Owned(bytes)
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Thp(arena) => arena.len(),
            #[cfg(any(test, feature = "test-support"))]
            Self::Owned(buf) => buf.len(),
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn is_thp(&self) -> bool {
        matches!(self, Self::Thp(_))
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Thp(arena) => arena.as_slice(),
            Self::Owned(buf) => buf.as_slice(),
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Thp(arena) => arena.as_mut_slice(),
            #[cfg(any(test, feature = "test-support"))]
            Self::Owned(buf) => buf.as_mut_slice(),
        }
    }

    pub fn into_thp(self) -> Result<ThpHostArena> {
        match self {
            Self::Thp(arena) => Ok(arena),
            #[cfg(any(test, feature = "test-support"))]
            Self::Owned(_) => bail!("host arena backing is an owned Vec, not a ThpHostArena"),
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn into_vec(self) -> Result<Vec<u8>> {
        match self {
            Self::Owned(buf) => Ok(buf),
            Self::Thp(_) => bail!("host arena backing is a ThpHostArena, not an owned Vec"),
        }
    }
}

/// Completed, coverage-verified host arena returned by [`HostArenaPushDestination::done`].
pub struct DeliveredHostArena {
    backing: HostArenaBacking,
    delivered_bytes: u64,
}

impl DeliveredHostArena {
    pub fn into_backing(self) -> HostArenaBacking {
        self.backing
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn as_slice(&self) -> &[u8] {
        self.backing.as_slice()
    }

    pub fn delivered_bytes(&self) -> u64 {
        self.delivered_bytes
    }
}

/// Spark-side host-backed [`PushDestination`] (`device_bytes() == 0`, entire arena in host tail).
///
/// Enforces:
/// - Exact bounds and checked-plan footprint membership in `check_fragment`.
/// - Strictly disjoint (zero-overlap) writes and bounded host memcpy in `copy_validation`.
/// - Complete coverage verification in `done()` before returning [`DeliveredHostArena`].
pub struct HostArenaPushDestination<'a> {
    device: Device<'a>,
    backing: HostArenaBacking,
    expected: ExpectedCoverage,
    coverage: Coverage,
}

impl<'a> HostArenaPushDestination<'a> {
    pub fn new(
        device: Device<'a>,
        backing: HostArenaBacking,
        expected: ExpectedCoverage,
    ) -> Result<Self> {
        ensure!(
            expected.end() <= backing.len() as u64,
            "expected host arena footprint ({} B) exceeds backing length ({} B)",
            expected.end(),
            backing.len()
        );
        Ok(Self {
            device,
            backing,
            expected,
            coverage: Coverage::default(),
        })
    }

    /// Builds a [`HostArenaPushDestination`] directly from a checked SparkNest push plan for `rank`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn from_plan(
        device: Device<'a>,
        backing: HostArenaBacking,
        plan: &CheckedPlan,
        rank: u32,
    ) -> Result<Self> {
        let planned_arena = *plan
            .arenas
            .get(rank as usize)
            .with_context(|| format!("push plan lacks arena entry for rank {rank}"))?;
        ensure!(
            planned_arena == backing.len() as u64,
            "host arena backing length {} B differs from planned rank {rank} arena {planned_arena} B",
            backing.len()
        );
        let expected = ExpectedCoverage::from_plan(plan, rank)?;
        Self::new(device, backing, expected)
    }
}

impl PushDestination for HostArenaPushDestination<'_> {
    type Delivered = DeliveredHostArena;

    fn belongs_to(&self, device: Device<'_>) -> bool {
        self.device.id == device.id && std::ptr::eq(self.device.library, device.library)
    }

    fn logical_bytes(&self) -> usize {
        self.backing.len()
    }

    fn device_bytes(&self) -> usize {
        0
    }

    fn check_fragment(&self, offset: u64, bytes: u64) -> Result<()> {
        ensure!(bytes > 0, "empty host arena push fragment");
        let end = offset
            .checked_add(bytes)
            .context("host arena push fragment end overflow")?;
        ensure!(
            end <= self.backing.len() as u64,
            "host arena push fragment [{offset}, +{bytes}) exceeds arena length {}",
            self.backing.len()
        );
        ensure!(
            !self.expected.overlaps_coverage(&self.coverage, offset, bytes)?,
            "overlapping host arena push fragment [{offset}, +{bytes})"
        );
        Ok(())
    }

    fn destination(&self, _offset: usize, _bytes: usize) -> Result<CuteafdDeviceBuffer> {
        bail!("HostArenaPushDestination has zero device bytes")
    }

    fn inspect_device_fragment(&mut self, _offset: u64, _bytes: &[u8]) -> Result<()> {
        bail!("HostArenaPushDestination has zero device bytes")
    }

    fn copy_validation(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        ensure!(!bytes.is_empty(), "empty host arena push fragment");
        let len_u64 = bytes.len() as u64;
        let start = usize::try_from(offset).context("host arena push offset exceeds usize")?;
        let end = start
            .checked_add(bytes.len())
            .context("host arena push end overflow")?;
        let target = self
            .backing
            .as_mut_slice()
            .get_mut(start..end)
            .context("host arena push fragment exceeds host arena backing")?;
        // Single disjoint footprint + overlap check & coverage record before copying bytes
        // so standalone callers remain fully protected without duplicating preflight work.
        self.expected
            .record_disjoint(&mut self.coverage, offset, len_u64)?;
        super::load_timing::push(bytes.len(), || target.copy_from_slice(bytes));
        ensure!(
            self.coverage.bytes() <= self.expected.bytes(),
            "host arena unique delivery exceeds checked plan"
        );
        Ok(())
    }

    fn deliver_host_fragment(&mut self, offset: u64, bytes: &[u8]) -> Result<()> {
        // `copy_validation` performs bounds checking and a single disjoint coverage update
        // before copying, so skip a redundant `check_fragment` preflight per strided field.
        self.copy_validation(offset, bytes)
    }

    fn copied(&mut self, _offset: u64, _bytes: u64) -> Result<()> {
        bail!("HostArenaPushDestination has zero device bytes")
    }

    fn done(self) -> Result<DeliveredHostArena> {
        ensure!(
            self.expected.complete(&self.coverage),
            "host arena push Done before all planned bytes completed (delivered {} of {} bytes)",
            self.coverage.bytes(),
            self.expected.bytes()
        );
        Ok(DeliveredHostArena {
            backing: self.backing,
            delivered_bytes: self.expected.bytes(),
        })
    }
}

/// Validates a multi-pass host-arena push sequence (e.g. OG non-strided Engram weights pass +
/// scales pass targeting the same Spark host arena) for `rank`:
/// - Every pass matches `arena_bytes` and fits within `[0, arena_bytes)`.
/// - Every pair of passes writes strictly disjoint byte sets (zero cross-pass overlap).
/// - The union of delivered bytes across all passes equals `expected_total_bytes`.
pub fn expected_coverages_for_passes(
    passes: &[&CheckedPlan],
    rank: u32,
    arena_bytes: u64,
    expected_total_bytes: u64,
) -> Result<Vec<ExpectedCoverage>> {
    if passes.is_empty() {
        ensure!(
            expected_total_bytes == 0,
            "host arena push has zero passes for nonzero expected total {expected_total_bytes} B"
        );
        return Ok(Vec::new());
    }
    let mut coverages: Vec<ExpectedCoverage> = Vec::with_capacity(passes.len());
    let mut total = 0u64;
    for (idx, pass) in passes.iter().enumerate() {
        let planned_arena = *pass
            .arenas
            .get(rank as usize)
            .with_context(|| format!("pass {idx} lacks arena entry for rank {rank}"))?;
        ensure!(
            planned_arena == arena_bytes,
            "pass {idx} rank {rank} arena {planned_arena} B differs from host arena {arena_bytes} B"
        );
        let cov = ExpectedCoverage::from_plan(pass, rank)?;
        ensure!(
            cov.end() <= arena_bytes,
            "pass {idx} rank {rank} footprint ({} B) exceeds host arena {arena_bytes} B",
            cov.end()
        );
        for (prev_idx, prev) in coverages.iter().enumerate() {
            ensure!(
                prev.disjoint_from(&cov),
                "host arena push passes {prev_idx} and {idx} write overlapping bytes on rank {rank}"
            );
        }
        total = total
            .checked_add(cov.bytes())
            .context("multi-pass host arena coverage overflow")?;
        coverages.push(cov);
    }
    ensure!(
        total == expected_total_bytes,
        "host arena multi-pass coverage {total} B differs from expected {expected_total_bytes} B on rank {rank}"
    );
    Ok(coverages)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::memory::push_consumer::{self, RankEvents};
    use cuteafd_core::DType;
    use cuteafd_core::remote_arena::{
        ENGRAM_FP8_ROW_BYTES, ENGRAM_NVFP4_ROW_BYTES, EngramColumnMap, RemoteArenaOwner,
    };
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_ffi::push_ring::RegisteredRing;
    use cuteafd_ffi::thp_arena::{ThpArenaError, ThpSystem};
    use cuteafd_loader_placement::{push_load::builder::Builder, push_load::builder::Destination, push_load::builder::EngramLayerSource, push_load::builder::EngramPushPassKind, push_load::builder::Source, push_load::builder::build_engram_host_push_plan, push_load::builder::interleave_rank_paired_blocks_parallel};
    use cuteafd_loader_placement::{push_load::Conn, push_load::Poll, push_load::proto::Event, push_load::proto::Request, push_load::slot};
    use cuteafd_loader_io::{MappedTable, RowFormat, TablePart};
    use cuteafd_loader_placement::{EngramEncoding, EngramTable};
    use std::ffi::c_void;
    use std::os::fd::AsRawFd;
    use std::path::Path;
    use std::time::Duration;

    struct SocketRank(Conn);
    impl RankEvents for SocketRank {
        fn fd(&self) -> Option<std::os::fd::BorrowedFd<'_>> {
            Some(self.0.fd())
        }
        fn next(&self) -> std::io::Result<Event> {
            self.0
                .event()?
                .ok_or_else(|| std::io::Error::other("closed"))
        }
        fn try_next(&self) -> std::io::Result<Poll> {
            self.0.try_event()
        }
        fn release(&self, slot: u32) -> std::io::Result<()> {
            self.0.request(&Request::Release { slot }, None)
        }
    }

    /// Packs a CheckedPlan's entries for `rank` into `slot_bytes` SparkNest slots.
    fn pack_rank_slots(
        mount: &Path,
        plan: &CheckedPlan,
        rank: u32,
        slot_bytes: usize,
    ) -> Vec<Vec<u8>> {
        let mut slots = Vec::new();
        let mut packer = slot::Packer::new(vec![0u8; slot_bytes]);
        for entry in plan.plan.entries.iter().filter(|e| e.rank == rank) {
            let source = std::fs::read(mount.join(&plan.plan.files[entry.file as usize])).unwrap();
            let pattern = &plan.plan.patterns[entry.pattern as usize];
            for (src, dst) in pattern.runs() {
                let mut data = &source[(entry.src_base + src) as usize
                    ..(entry.src_base + src + u64::from(pattern.run)) as usize];
                let mut offset = entry.dst_base + dst;
                while !data.is_empty() {
                    let n = packer.push(offset, data);
                    if n == 0 {
                        slots.push(packer.finish().0);
                        packer = slot::Packer::new(vec![0u8; slot_bytes]);
                        continue;
                    }
                    offset += n as u64;
                    data = &data[n..];
                }
            }
        }
        if !packer.is_empty() {
            slots.push(packer.finish().0);
        }
        slots
    }

    /// Drives a real `push_consumer::consume` session over `Conn::pair` + `RegisteredRing`
    /// streaming `slot_payloads` into `destination`.
    fn run_consume_session(
        device: Device<'_>,
        destination: HostArenaPushDestination<'_>,
        slot_payloads: Vec<Vec<u8>>,
        slot_bytes: usize,
    ) -> Result<DeliveredHostArena> {
        let slots = 4usize;
        let ring = RegisteredRing::new(device.library, slots, slot_bytes, crate::shared::memory::TEST)?;
        let fd = ring.fd().as_raw_fd();
        let (client, server) = Conn::pair()?;
        client.set_timeout(Some(Duration::from_secs(5)))?;
        server.set_timeout(Some(Duration::from_secs(5)))?;

        std::thread::scope(|scope| {
            let sender = scope.spawn(move || -> Result<()> {
                // SAFETY: `ring` stays mapped until `consume` finishes and `sender` joins.
                let mapped = unsafe {
                    libc::mmap(
                        std::ptr::null_mut(),
                        slots * slot_bytes,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED,
                        fd,
                        0,
                    )
                };
                ensure!(mapped != libc::MAP_FAILED, "fake ring mmap failed");
                let res = (|| -> Result<()> {
                    for (idx, payload) in slot_payloads.iter().enumerate() {
                        ensure!(payload.len() == slot_bytes, "slot length mismatch");
                        let slot_idx = idx % slots;
                        // SAFETY: single-credit handoff; slot is free until Filled is sent.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                payload.as_ptr(),
                                mapped.cast::<u8>().add(slot_idx * slot_bytes),
                                slot_bytes,
                            );
                        }
                        server.send_event(&Event::Filled {
                            slot: slot_idx as u32,
                            len: slot_bytes as u32,
                        })?;
                        let Some((req, _)) = server.next_request()? else {
                            return Ok(());
                        };
                        ensure!(
                            matches!(req, Request::Release { slot } if slot == slot_idx as u32),
                            "unexpected release request {req:?}"
                        );
                    }
                    server.send_event(&Event::Done)?;
                    Ok(())
                })();
                // SAFETY: `mapped` was created above and no references outlive `res`.
                unsafe {
                    libc::munmap(mapped, slots * slot_bytes);
                }
                res
            });
            let consumed = push_consumer::consume(device, destination, ring, SocketRank(client), slots);
            let sender_res = sender.join().expect("fake push sender panicked");
            match consumed {
                Ok(delivered) => {
                    sender_res?;
                    Ok(delivered)
                }
                Err(err) => Err(err),
            }
        })
    }

    #[test]
    fn end_to_end_consume_og_fp8_and_nvfp4_multi_rank_matches_m2c_row_packer() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = Device {
            library: &library,
            id: 0,
        };
        let dir = tempfile::tempdir()?;
        let layer_cols: [&[u64]; 2] = [&[5, 7, 3, 6], &[4, 8, 2, 5]];
        let num_ranks = 3usize;
        let slot_bytes = 4096usize;

        for (encoding, row_bytes, w_dtype, s_dtype) in [
            (
                EngramEncoding::Fp8,
                ENGRAM_FP8_ROW_BYTES,
                DType::F8E4M3,
                DType::F8E8M0,
            ),
            (
                EngramEncoding::Nvfp4,
                ENGRAM_NVFP4_ROW_BYTES,
                DType::U8,
                DType::F8E4M3,
            ),
        ] {
            let map = EngramColumnMap::from_layer_columns(&layer_cols, row_bytes, num_ranks)?;
            let w_bytes = encoding.weight_bytes();
            let s_bytes = encoding.scale_bytes();
            let mut tables = Vec::new();
            let mut sources = Vec::new();
            for layer in 0..2 {
                let rows = map.layer_rows(layer).unwrap();
                let w_path = dir.path().join(format!("{encoding:?}_l{layer}_w.bin"));
                let s_path = dir.path().join(format!("{encoding:?}_l{layer}_s.bin"));
                let mut w_data = vec![0u8; rows as usize * w_bytes];
                let mut s_data = vec![0u8; rows as usize * s_bytes];
                for r in 0..rows as usize {
                    for b in 0..w_bytes {
                        w_data[r * w_bytes + b] = ((layer * 73 + r * 29 + b * 5 + 3) % 251) as u8;
                    }
                    for b in 0..s_bytes {
                        s_data[r * s_bytes + b] = ((layer * 41 + r * 17 + b * 11 + 7) % 241) as u8;
                    }
                }
                std::fs::write(&w_path, &w_data)?;
                std::fs::write(&s_path, &s_data)?;
                // SAFETY: immutable temp files live through this test.
                let wt = unsafe {
                    MappedTable::single(&w_path, 0, rows, RowFormat::of(w_dtype.clone(), w_bytes)?)?
                };
                let st = unsafe {
                    MappedTable::single(&s_path, 0, rows, RowFormat::of(s_dtype.clone(), s_bytes)?)?
                };
                let table = match encoding {
                    EngramEncoding::Fp8 => EngramTable::new(wt, st)?,
                    EngramEncoding::Nvfp4 => EngramTable::new_nvfp4(wt, st, 0.25)?,
                    EngramEncoding::Int8Row => EngramTable::new_int8row(wt, st)?,
                    EngramEncoding::PackedRowFq6 => EngramTable::new_packedrow_fq6(
                        wt,
                        st,
                        cuteafd_loader_io::formats::fitq2::FITQ2_FQ6_UNIT_BITS,
                    )?,
                };
                sources.push(EngramLayerSource::from_engram_table(&table));
                tables.push(table);
            }

            let push_plan = build_engram_host_push_plan(dir.path(), &map, &sources)?;
            let EngramPushPassKind::PairedBlocks { block_rows } = push_plan.kind else {
                bail!("expected PairedBlocks pass kind for OG {encoding:?}");
            };
            let arena_bytes = map.per_rank_arena_bytes();

            // Stream the single contiguous bulk pass into each Spark rank's HostArenaPushDestination,
            // then run multi-core in-place block interleave.
            let mut rank_arenas = Vec::with_capacity(num_ranks);
            for rank in 0..num_ranks {
                let rank_u32 = rank as u32;
                let expected_total = map.rank_used_bytes(rank).unwrap();
                let coverages = expected_coverages_for_passes(
                    &[&push_plan.plan],
                    rank_u32,
                    arena_bytes as u64,
                    expected_total,
                )?;
                let backing = HostArenaBacking::from_owned(vec![0xA5u8; arena_bytes]);
                let dest = HostArenaPushDestination::new(
                    device,
                    backing,
                    coverages.into_iter().next().unwrap(),
                )?;
                assert_eq!(dest.device_bytes(), 0);
                assert_eq!(dest.logical_bytes(), arena_bytes);
                let slots = pack_rank_slots(dir.path(), &push_plan.plan, rank_u32, slot_bytes);
                let delivered = run_consume_session(device, dest, slots, slot_bytes)?;
                assert_eq!(delivered.delivered_bytes(), expected_total);
                let mut backing = delivered.into_backing();
                interleave_rank_paired_blocks_parallel(
                    backing.as_mut_slice(),
                    &map,
                    rank,
                    encoding.weight_bytes(),
                    encoding.scale_bytes(),
                    block_rows,
                    4,
                )?;
                // Trailing THP slack past `rank_used_bytes` remained untouched (never written!).
                assert!(
                    backing.as_slice()[expected_total as usize..].iter().all(|&b| b == 0xA5),
                    "trailing slack past rank_used_bytes was unexpectedly modified"
                );
                rank_arenas.push(backing.into_vec()?);
            }

            // Byte-for-byte comparison against M2c's `EngramTable::pack_row_range` at every `locate(layer, row)`.
            for layer in 0..2 {
                let rows = map.layer_rows(layer).unwrap();
                let mut expected_rows = vec![0u8; rows as usize * row_bytes];
                tables[layer].pack_row_range(0, rows as usize, &mut expected_rows, false)?;
                for row in 0..rows {
                    let loc = map.locate(layer, row)?;
                    let off = loc.remote_offset as usize;
                    assert_eq!(
                        &rank_arenas[loc.rank][off..off + row_bytes],
                        &expected_rows[row as usize * row_bytes..(row as usize + 1) * row_bytes],
                        "{encoding:?} layer {layer} row {row} mismatch"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn end_to_end_consume_pre_interleaved_and_empty_rank_roundtrip() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = Device {
            library: &library,
            id: 0,
        };
        let dir = tempfile::tempdir()?;
        // 2 columns across 3 ranks -> rank 2 receives 0 assigned bytes (empty-selection rank!).
        let layer_cols: [&[u64]; 1] = [&[6, 5]];
        let map = EngramColumnMap::from_layer_columns(&layer_cols, ENGRAM_FP8_ROW_BYTES, 3)?;
        assert_eq!(map.rank_used_bytes(2), Some(0));

        let path = dir.path().join("strided.bin");
        let rows = 11usize;
        let mut raw = vec![0u8; rows * ENGRAM_FP8_ROW_BYTES];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = ((i * 19 + 11) % 251) as u8;
        }
        std::fs::write(&path, &raw)?;
        // SAFETY: immutable temp file lives for this test.
        let mt = unsafe {
            MappedTable::single(&path, 0, rows as u64, RowFormat::of(DType::U8, ENGRAM_FP8_ROW_BYTES)?)?
        };
        let table = EngramTable::new_strided(mt)?;
        let sources = vec![EngramLayerSource::from_engram_table(&table)];
        let plan = build_engram_host_push_plan(dir.path(), &map, &sources)?;
        assert_eq!(plan.kind, EngramPushPassKind::Interleaved);
        let arena_bytes = map.per_rank_arena_bytes();

        let mut rank_arenas = Vec::new();
        for rank in 0..3u32 {
            let dest = HostArenaPushDestination::from_plan(
                device,
                HostArenaBacking::from_owned(vec![0u8; arena_bytes]),
                &plan.plan,
                rank,
            )?;
            let slots = pack_rank_slots(dir.path(), &plan.plan, rank, 4096);
            if rank == 2 {
                assert!(slots.is_empty(), "empty-selection rank must produce zero slots");
            }
            let delivered = run_consume_session(device, dest, slots, 4096)?;
            assert_eq!(delivered.delivered_bytes(), map.rank_used_bytes(rank as usize).unwrap());
            rank_arenas.push(delivered.into_backing().into_vec()?);
        }

        for row in 0..rows as u64 {
            let loc = map.locate(0, row)?;
            let off = loc.remote_offset as usize;
            assert_eq!(
                &rank_arenas[loc.rank][off..off + ENGRAM_FP8_ROW_BYTES],
                &raw[row as usize * ENGRAM_FP8_ROW_BYTES..(row as usize + 1) * ENGRAM_FP8_ROW_BYTES]
            );
        }
        Ok(())
    }

    #[test]
    fn thp_host_arena_backing_works_end_to_end_through_push_consumer() -> Result<()> {
        let _telemetry_lock = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        struct SyntheticThpSystem;
        impl ThpSystem for SyntheticThpSystem {
            fn base_page_size(&self) -> std::result::Result<usize, ThpArenaError> { Ok(4096) }
            fn read_thp_enabled(&self) -> std::result::Result<String, ThpArenaError> {
                Ok("always [madvise] never\n".into())
            }
            fn read_hpage_pmd_size(&self) -> std::result::Result<u64, ThpArenaError> {
                Ok(REMOTE_ARENA_THP_BYTES as u64)
            }
            fn read_meminfo(&self) -> std::result::Result<String, ThpArenaError> {
                Ok("\
MemTotal:       196608000 kB\n\
MemFree:        100000000 kB\n\
MemAvailable:   120000000 kB\n\
Inactive(file):  30000000 kB\n\
CommitLimit:     98304000 kB\n\
Committed_AS:    10000000 kB\n"
                    .into())
            }
            fn read_zoneinfo(&self) -> std::result::Result<String, ThpArenaError> {
                Ok("  low 31\n  high 48\n".into())
            }
            fn read_overcommit_memory(&self) -> std::result::Result<i32, ThpArenaError> { Ok(0) }
            fn memlock_limit_bytes(&self) -> std::result::Result<Option<u64>, ThpArenaError> {
                Ok(None)
            }
            fn read_self_status(&self) -> std::result::Result<Option<String>, ThpArenaError> {
                Ok(Some("VmLck:\t       0 kB\nVmPin:\t       0 kB\n".into()))
            }
            fn read_self_smaps(&self) -> std::result::Result<String, ThpArenaError> {
                Ok(String::new())
            }
            fn read_self_smaps_for(
                &self,
                start: usize,
                bytes: usize,
            ) -> std::result::Result<String, ThpArenaError> {
                let end = start + bytes;
                let kib = bytes / 1024;
                Ok(format!(
                    "{start:x}-{end:x} rw-p 00000000 00:00 0\n\
                     Rss:                {kib} kB\n\
                     AnonHugePages:      {kib} kB\n\
                     KernelPageSize:        4 kB\n\
                     MMUPageSize:           4 kB\n\
                     VmFlags: rd wr mr mw me ac hg\n"
                ))
            }
            unsafe fn collapse_huge_pages(
                &self,
                _ptr: *mut c_void,
                _bytes: usize,
            ) -> std::result::Result<(), ThpArenaError> {
                Ok(())
            }
        }

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = Device {
            library: &library,
            id: 0,
        };
        let dir = tempfile::tempdir()?;
        let cols: [&[u64]; 1] = [&[4]];
        let map = EngramColumnMap::from_layer_columns(&cols, ENGRAM_FP8_ROW_BYTES, 1)?;
        let path = dir.path().join("strided_thp.bin");
        let payload: Vec<u8> = (0..4 * ENGRAM_FP8_ROW_BYTES)
            .map(|i| ((i * 23 + 7) % 251) as u8)
            .collect();
        std::fs::write(&path, &payload)?;
        let sources = vec![EngramLayerSource::SinglePlane {
            row_bytes: ENGRAM_FP8_ROW_BYTES,
            parts: vec![TablePart {
                path,
                offset: 0,
                rows: 4,
            }],
        }];
        let plan = build_engram_host_push_plan(dir.path(), &map, &sources)?;

        let thp = ThpHostArena::allocate_with_system(
            RemoteArenaOwner::Engram.tag(),
            map.per_rank_arena_bytes(),
            &SyntheticThpSystem,
        )?;
        let backing = HostArenaBacking::from_thp(thp)?;
        assert!(backing.is_thp());
        let dest = HostArenaPushDestination::from_plan(device, backing, &plan.plan, 0)?;
        let slots = pack_rank_slots(dir.path(), &plan.plan, 0, 4096);
        let delivered = run_consume_session(device, dest, slots, 4096)?;
        assert_eq!(delivered.delivered_bytes(), payload.len() as u64);
        assert_eq!(&delivered.as_slice()[..payload.len()], &payload[..]);
        let thp_back = delivered.into_backing().into_thp()?;
        assert_eq!(thp_back.len(), REMOTE_ARENA_THP_BYTES);
        Ok(())
    }

    #[test]
    fn fail_closed_on_oob_incomplete_overlap_and_cross_pass_overlap() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = Device {
            library: &library,
            id: 0,
        };
        let other_device = Device {
            library: &library,
            id: 1,
        };
        let slot_bytes = 4096usize;

        // 1. Out-of-bounds fragment past arena length AND inside trailing slack outside ExpectedCoverage.
        let expected = ExpectedCoverage::spans(&[(0, 512)]);
        let mut dest = HostArenaPushDestination::new(
            device,
            HostArenaBacking::from_owned(vec![0u8; 1024]),
            expected,
        )?;
        assert!(!dest.belongs_to(other_device));
        assert!(dest.destination(0, 16).is_err());
        assert!(dest.inspect_device_fragment(0, &[1, 2]).is_err());
        assert!(dest.copied(0, 16).is_err());
        // Past arena length (1024):
        assert!(dest.check_fragment(1000, 64).is_err());
        // Inside arena length (1024) but outside planned footprint [0, 512):
        assert!(dest.check_fragment(512, 64).is_err());
        assert!(dest.copy_validation(512, &[1u8; 64]).is_err());
        // Zero-length fragment:
        assert!(dest.check_fragment(0, 0).is_err());
        assert!(dest.copy_validation(0, &[]).is_err());
        // Standalone `copy_validation` past arena backing also fails closed without mutating bytes:
        assert!(dest.copy_validation(1000, &[0x99u8; 64]).is_err());
        assert!(dest.backing.as_slice().iter().all(|&b| b == 0));

        // 2. Overlapping fragment inside a single pass fails closed (both exact duplicate and partial overlap).
        dest.copy_validation(0, &[0x11u8; 256])?;
        assert!(
            dest.check_fragment(0, 256).is_err(),
            "duplicate fragment must be rejected"
        );
        assert!(
            dest.copy_validation(128, &[0x22u8; 256]).is_err(),
            "partially overlapping fragment must be rejected"
        );
        // Rejected overlapping write must not have modified either the covered or uncovered bytes:
        assert!(dest.backing.as_slice()[..256].iter().all(|&b| b == 0x11));
        assert!(dest.backing.as_slice()[256..].iter().all(|&b| b == 0));

        // 3. Incomplete coverage fails closed on `done()` (only 256 of 512 delivered).
        let err = dest
            .done()
            .err()
            .expect("incomplete delivery must fail closed on done()");
        assert!(
            err.to_string().contains("before all planned bytes completed"),
            "{err:#}"
        );

        // 4. End-to-end `consume` with truncated slots (Done arrives early) fails closed.
        let dest_incomplete = HostArenaPushDestination::new(
            device,
            HostArenaBacking::from_owned(vec![0u8; 1024]),
            ExpectedCoverage::spans(&[(0, 512)]),
        )?;
        let mut packer = slot::Packer::new(vec![0u8; slot_bytes]);
        assert_eq!(packer.push(0, &[0x33u8; 256]), 256);
        let err = run_consume_session(device, dest_incomplete, vec![packer.finish().0], slot_bytes)
            .err()
            .expect("early Done must fail closed");
        assert!(format!("{err:#}").contains("before all planned bytes completed"));

        // 5. End-to-end `consume` with overlapping second slot fails closed.
        let dest_overlap = HostArenaPushDestination::new(
            device,
            HostArenaBacking::from_owned(vec![0u8; 1024]),
            ExpectedCoverage::spans(&[(0, 512)]),
        )?;
        let mut p1 = slot::Packer::new(vec![0u8; slot_bytes]);
        p1.push(0, &[0x44u8; 300]);
        let mut p2 = slot::Packer::new(vec![0u8; slot_bytes]);
        p2.push(256, &[0x55u8; 256]);
        let err = run_consume_session(
            device,
            dest_overlap,
            vec![p1.finish().0, p2.finish().0],
            slot_bytes,
        )
        .err()
        .expect("overlapping slot fragments must fail closed");
        assert!(format!("{err:#}").contains("overlapping"), "{err:#}");

        // 6. Cross-pass overlapping plans (Pass 1 writes [0..256) strided 264; bad Pass 2 writes
        //    [255..263) strided 264 -> 1-byte overlap!) are rejected fail-closed!
        let dir = tempfile::tempdir()?;
        let file = dir.path().join("cross.bin");
        std::fs::write(&file, vec![0u8; 4096])?;
        let src = Source {
            path: file,
            offset: 0,
            bytes: 4096,
        };
        let mut b1 = Builder::new(dir.path(), vec![4096]);
        b1.rows(&src, 0, 4, 256, 256, 264, Destination { rank: 0, offset: 0, bytes: 3 * 264 + 256 })?;
        let p1 = b1.finish()?;

        let mut b2_bad = Builder::new(dir.path(), vec![4096]);
        b2_bad.rows(&src, 0, 4, 8, 8, 264, Destination { rank: 0, offset: 255, bytes: 3 * 264 + 8 })?;
        let p2_bad = b2_bad.finish()?;
        let err = expected_coverages_for_passes(&[&p1, &p2_bad], 0, 4096, 4 * 264)
            .err()
            .expect("overlapping cross-pass strided fields must fail closed");
        assert!(format!("{err:#}").contains("overlapping"), "{err:#}");

        // Exact non-overlapping companion pass ([256..264) strided 264) succeeds!
        let mut b2_ok = Builder::new(dir.path(), vec![4096]);
        b2_ok.rows(&src, 0, 4, 8, 8, 264, Destination { rank: 0, offset: 256, bytes: 3 * 264 + 8 })?;
        let p2_ok = b2_ok.finish()?;
        let ok_covs = expected_coverages_for_passes(&[&p1, &p2_ok], 0, 4096, 4 * 264)?;
        assert_eq!(ok_covs.len(), 2);
        Ok(())
    }
}
