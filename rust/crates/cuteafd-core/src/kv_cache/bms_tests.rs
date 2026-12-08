use super::*;
use crate::prefix::HostCacheGeometry;

/// The prefill seals of a call `start..end` split into units ending at `ends` (the last is `end`).
fn units(start: usize, ends: &[usize]) -> Vec<(Range<usize>, PrefillSeals)> {
    let end = *ends.last().unwrap();
    let mut from = start;
    ends.iter().map(|&to| {
        let unit = from..to;
        from = to;
        (unit.clone(), prefill_seals(unit, end).unwrap())
    }).collect()
}

/// The unit ends a family plans for a call `start..end` of units of at most `rows` rows.
fn unit_ends(start: usize, end: usize, rows: usize) -> Vec<usize> {
    let mut ends = vec![prefill_unit_end(start, end, rows).unwrap()];
    while *ends.last().unwrap() < end { ends.push(prefill_unit_end(*ends.last().unwrap(), end, rows).unwrap()); }
    ends
}

#[test]
fn prefill_seals_follow_the_worked_examples() {
    // prompt_len 64: nothing before attention, page 0 after it (row 63 saw page 0 open).
    assert_eq!(prefill_seals(0..64, 64), Ok(PrefillSeals { before: 0..0, after: Some(0) }));
    // prompt_len 65: page 0 before attention (row 64 sees it sealed), page 1 stays open.
    assert_eq!(prefill_seals(0..65, 65), Ok(PrefillSeals { before: 0..1, after: None }));
    // prompt_len 128: page 0 before, page 1 after (row 127 sees its own page open).
    assert_eq!(prefill_seals(0..128, 128), Ok(PrefillSeals { before: 0..1, after: Some(1) }));
    // prompt_len 8192 in one unit, and in four 2048-row units: the same pages, once each.
    assert_eq!(prefill_seals(0..8192, 8192), Ok(PrefillSeals { before: 0..127, after: Some(127) }));
    let split = units(0, &[2048, 4096, 6144, 8192]);
    let expected = [(0..32, None), (32..64, None), (64..96, None), (96..127, Some(127))];
    for ((_, seals), (before, after)) in split.iter().zip(expected) {
        assert_eq!(*seals, PrefillSeals { before, after });
    }
    // Small prompts seal nothing before attention; a final partial page stays open.
    for end in 1..64 { assert!(prefill_seals(0..end, end).unwrap().is_empty(), "{end}"); }
    assert_eq!(prefill_seals(0..130, 130), Ok(PrefillSeals { before: 0..2, after: None }));
}

#[test]
fn prefill_seals_scope_end_to_the_call_and_reject_unaligned_units() {
    // A call resuming mid-page (an exact restore at 100) completes page 1 from staged rows in a
    // first unit ending at the page's end; later units start on page boundaries.
    assert_eq!(prefill_seals(100..128, 300), Ok(PrefillSeals { before: 1..2, after: None }));
    assert_eq!(prefill_seals(128..300, 300), Ok(PrefillSeals { before: 2..4, after: None }));
    assert_eq!(prefill_seals(128..320, 320), Ok(PrefillSeals { before: 2..4, after: Some(4) }));
    assert_eq!(prefill_seals(100..128, 128), Ok(PrefillSeals { before: 1..1, after: Some(1) }));
    assert_eq!(prefill_seals(100..120, 120), Ok(PrefillSeals { before: 1..1, after: None }));
    // Running past the resumed page would stage a later page's rows over the resumed page's
    // staged rows before it seals.
    assert_eq!(prefill_seals(100..300, 300), Err(BmsError::StraddlingUnit { start: 100, end: 300 }));
    assert_eq!(prefill_seals(100..192, 300), Err(BmsError::StraddlingUnit { start: 100, end: 192 }));
    // A non-final unit ends on a page boundary; a unit lies inside its call.
    assert_eq!(prefill_seals(0..100, 300), Err(BmsError::UnalignedUnit { start: 0, end: 100, call_end: 300 }));
    assert!(matches!(prefill_seals(0..400, 300), Err(BmsError::UnitOutsideCall { .. })));
    assert!(matches!(prefill_seals(64..64, 300), Err(BmsError::UnitOutsideCall { .. })));
    // Scoping `end` to a unit would seal page 31 after unit 0's attention; the call scope
    // seals it before, so golden N=1 and N agree.
    assert_eq!(prefill_seals(0..2048, 2048).unwrap().after, Some(31));
    assert_eq!(prefill_seals(0..2048, 8192).unwrap(), PrefillSeals { before: 0..32, after: None });
}

#[test]
fn every_prefill_page_seals_exactly_once_and_unit_splits_agree() {
    for end in [1, 63, 64, 65, 127, 128, 129, 1000, 4096, 8192, 8193] {
        for start in [0, 1, 63, 64, 100] {
            if start >= end { continue; }
            // Units of at most 512 rows as a family plans them.
            let ends = unit_ends(start, end, 512);
            let mut sealed = vec![0usize; end / KV_BMS_SEAL_ROWS + 1];
            for (_, seals) in units(start, &ends) {
                for page in seals.before.clone().chain(seals.after) { sealed[page] += 1; }
            }
            // One unit seals the same pages (a mid-page call: its resumed page, then the rest).
            let mut once = vec![0usize; sealed.len()];
            let whole = if start % KV_BMS_SEAL_ROWS == 0 { vec![start..end] }
                else { let page_end = ((start / KV_BMS_SEAL_ROWS + 1) * KV_BMS_SEAL_ROWS).min(end);
                    [start..page_end, page_end..end].into_iter().filter(|unit| !unit.is_empty()).collect() };
            for unit in whole {
                let seals = prefill_seals(unit, end).unwrap();
                for page in seals.before.chain(seals.after) { once[page] += 1; }
            }
            assert_eq!(sealed, once, "{start}..{end}");
            // Exactly the pages that complete in the call: first page reaching 64 rows on.
            for (page, &count) in sealed.iter().enumerate() {
                let complete = (page + 1) * KV_BMS_SEAL_ROWS <= end && (page + 1) * KV_BMS_SEAL_ROWS > start;
                assert_eq!(count, usize::from(complete), "{start}..{end} page {page}");
            }
        }
    }
}

#[test]
fn commits_seal_the_page_they_complete() {
    assert_eq!(committed_seals(63, 64), 0..1);
    assert_eq!(committed_seals(60, 63), 0..0);
    assert_eq!(committed_seals(64, 65), 1..1);
    assert_eq!(committed_seals(100, 128), 1..2);
    assert_eq!(committed_seals(128, 128), 2..2);
    // A teacher-forced append across two boundaries completes both.
    assert_eq!(committed_seals(60, 200), 0..3);
    assert_eq!(write_frontier(0), 0);
    assert_eq!(write_frontier(63), 0);
    assert_eq!(write_frontier(64), 64);
    assert_eq!(write_frontier(130), 128);
}

#[test]
fn verify_clamp_keeps_every_window_in_its_page() {
    for position in 0..4 * KV_BMS_SEAL_ROWS {
        let drafts = max_verify_drafts(position);
        assert_eq!(drafts, 63 - position % 64, "{position}");
        // The anchor and its drafts all sit in the anchor's page; one more crosses it.
        assert_eq!(seal_page(position + drafts), seal_page(position));
        assert_eq!(seal_page(position + drafts + 1), seal_page(position) + 1);
    }
    assert_eq!((max_verify_drafts(0), max_verify_drafts(47), max_verify_drafts(62), max_verify_drafts(63)), (63, 16, 1, 0));
}

/// A small deterministic generator for acceptance draws.
struct Lcg(u64);
impl Lcg {
    fn next(&mut self, bound: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % bound.max(1)
    }
}

/// Replays prefill then speculative rounds of up to `decode_rows` rows per step against the
/// seal rules, and returns every row whose attention saw a view other than C5's (pages below
/// its own sealed, its own open).
fn mismatched_rows(prompt: usize, decode_rows: usize, clamp: bool, seed: u64) -> Vec<usize> {
    let mut sealed = vec![false; (prompt + 600) / KV_BMS_SEAL_ROWS + 2];
    let mut bad = Vec::new();
    let view = |sealed: &[bool], row: usize| (0..seal_page(row)).all(|page| sealed[page]) && !sealed[seal_page(row)];
    // Prefill in 64-aligned units: per layer, seal `before`, run attention, seal `after`.
    let mut ends: Vec<usize> = (256..prompt).step_by(256).collect();
    ends.push(prompt);
    for (unit, seals) in units(0, &ends) {
        for page in seals.before { sealed[page] = true; }
        // Only the row producing the first generated logit is held to the decode view.
        if unit.end == prompt && !view(&sealed, prompt - 1) { bad.push(prompt - 1); }
        if let Some(page) = seals.after { sealed[page] = true; }
    }
    let mut rng = Lcg(seed);
    let mut committed = prompt;
    while committed < prompt + 500 {
        let budget = decode_rows - 1;
        let drafts = if clamp { budget.min(max_verify_drafts(committed)) } else { budget };
        let drafts = rng.next(drafts + 1);
        // Every verify row runs attention in this one step, against the current seals.
        for row in committed..=committed + drafts {
            if !view(&sealed, row) { bad.push(row); }
        }
        // The host accepts a prefix (the anchor always), then seals what the commit completed.
        let accepted = 1 + rng.next(drafts + 1);
        let after = committed + accepted;
        for page in committed_seals(committed, after) { sealed[page] = true; }
        committed = after;
    }
    bad
}

#[test]
fn clamped_verify_sees_exactly_the_decode_view() {
    for prompt in [1, 63, 64, 65, 127, 128, 8192] {
        for decode_rows in [1, 2, 7, 16, 63, 64] {
            for seed in 0..8 {
                assert_eq!(mismatched_rows(prompt, decode_rows, true, seed), Vec::<usize>::new(),
                    "prompt {prompt} DECODE_ROWS {decode_rows} seed {seed}");
            }
        }
    }
}

#[test]
fn unclamped_verify_crosses_a_page_and_mismatches() {
    // Without the clamp a window past a page end reads that page unsealed: a decode/verify split.
    let crossing: usize = (0..8).map(|seed| mismatched_rows(100, 64, false, seed).len()).sum();
    assert!(crossing > 0);
    // Plain decode (one row a step) needs no clamp.
    assert!(mismatched_rows(100, 1, false, 0).is_empty());
}

#[test]
fn staging_is_one_named_owner_sized_by_slots_layers_and_channels() {
    // GQA 8 x (128 + 128): 256 KiB per request per layer; MLA latent: 64 KiB.
    let gqa = crate::GqaBmsKvLayout::I4m.channels(8, 128, 128);
    assert_eq!(BmsStaging::new(1, 1, gqa, 64).unwrap().bytes(), Ok(256 << 10));
    assert_eq!(BmsStaging::new(1, 1, crate::GqaBmsKvLayout::I8I4m.channels(8, 128, 128), 64).unwrap().bytes(),
        Ok(128 << 10));
    assert_eq!(BmsStaging::new(1, 1, KV_BMS_MLA_CHANNELS, 64).unwrap().bytes(), Ok(64 << 10));
    // An MLA model with 61 BMS layers at C64: 244 MiB, charged as one owner.
    let mla = BmsStaging::new(64, 61, KV_BMS_MLA_CHANNELS, 64).unwrap();
    assert_eq!(mla.bytes(), Ok(244 << 20));
    assert_eq!(mla.owner(), Ok(ReserveComponent { name: "kv bms open pages".into(), bytes: 244 << 20 }));
    // Slots are contiguous `[layer][64][C]` slices: a mark copies one slot's slice.
    assert_eq!(mla.offset(0, 0), Some(0));
    assert_eq!(mla.offset(0, 1), Some(64 << 10));
    assert_eq!(mla.offset(1, 0), Some(61 * (64 << 10)));
    assert_eq!(mla.offset(64, 0), None);
    assert_eq!(mla.offset(0, 61), None);
    assert_eq!(mla.mark_segment().bytes(), mla.slot_bytes().unwrap());
    // A verify step past one page's rows is outside the contract.
    assert_eq!(BmsStaging::new(1, 1, gqa, 65), Err(BmsError::DecodeRows(65)));
    assert!(matches!(BmsStaging::new(usize::MAX, 2, gqa, 64), Err(BmsError::Overflow { .. })));
}

#[test]
fn marks_grow_by_the_fixed_open_page_segment() {
    // 64 BMS layers x GQA 8 x (128 + 128): 16 MiB per mark.
    let segment = BmsMarkSegment { layers: 64, channels: crate::GqaBmsKvLayout::I4m.channels(8, 128, 128) };
    assert_eq!(segment.bytes(), 16 << 20);
    assert_eq!(segment.extend(140), Some((144, 144 + (16 << 20))));
    assert_eq!(segment.extend(0), Some((0, 16 << 20)));
    assert_eq!(segment.extend(usize::MAX), None);
    assert_eq!(segment.checked_bytes(), Some(16 << 20));
    let huge = BmsMarkSegment { layers: usize::MAX, channels: 2048 };
    assert_eq!((huge.checked_bytes(), huge.extend(0)), (None, None));
    let host = HostCacheGeometry { unit_rows: 64, page_bytes: 75_072, mark_bytes: 140, draft_bytes: 0, draft_page_bytes: 0 };
    let bms = host.with_bms_marks(segment).unwrap();
    assert_eq!(bms, HostCacheGeometry { mark_bytes: 144 + (16 << 20), ..host });
    // Host admission stays slabs x mark_bytes: each conversation's two marks pay the segment.
    let chunk = bms.chunk_bytes();
    assert!(bms.required_bytes(8192, 4, chunk).unwrap() > host.required_bytes(8192, 4, chunk).unwrap());
    // Stale rows: every layer's rows past `len % 64`.
    let small = BmsMarkSegment { layers: 2, channels: 4 };
    assert_eq!(small.bytes(), 2 * 64 * 8);
    assert_eq!(small.stale(0).collect::<Vec<_>>(), [0..512, 512..1024]);
    assert_eq!(small.stale(65).collect::<Vec<_>>(), [8..512, 520..1024]);
    assert_eq!(small.stale(127).collect::<Vec<_>>(), [504..512, 1016..1024]);
    assert_eq!(small.stale(128).collect::<Vec<_>>(), [0..512, 512..1024]);
}

#[test]
fn a_mark_restores_the_open_page_exactly() {
    let staging = BmsStaging::new(3, 2, 4, 64).unwrap();
    let segment = staging.mark_segment();
    let slot_bytes = staging.slot_bytes().unwrap();
    let mut rng = Lcg(7);
    let mut live: Vec<u8> = (0..staging.bytes().unwrap()).map(|_| rng.next(256) as u8).collect();
    for len in [64 * 3, 64 * 3 + 1, 64 * 3 + 37, 64 * 4 - 1] {
        // Capture slot 1 at `len`: its slice whole, stale rows zeroed.
        let slot = staging.offset(1, 0).unwrap();
        let mut mark = live[slot..slot + slot_bytes].to_vec();
        for range in segment.stale(len) { mark[range].fill(0); }
        // A second capture of the same prefix after stale rows changed is the same bytes.
        let mut noisy = live.clone();
        for range in segment.stale(len) { for byte in &mut noisy[slot + range.start..slot + range.end] { *byte ^= 0x5a; } }
        let mut again = noisy[slot..slot + slot_bytes].to_vec();
        for range in segment.stale(len) { again[range].fill(0); }
        assert_eq!(mark, again, "{len}");
        // Restore into slot 2 of a fresh buffer, then both continue with the same rows.
        let mut restored = vec![0xffu8; live.len()];
        let into = staging.offset(2, 0).unwrap();
        restored[into..into + slot_bytes].copy_from_slice(&mark);
        let layer = staging.layer_bytes().unwrap();
        let row = 4 * 2;
        for l in 0..2 {
            for r in len % 64..64 {
                let bytes: Vec<u8> = (0..row).map(|_| rng.next(256) as u8).collect();
                let at = l * layer + r * row;
                live[slot + at..slot + at + row].copy_from_slice(&bytes);
                restored[into + at..into + at + row].copy_from_slice(&bytes);
            }
        }
        // The seal reads all 64 rows of every layer: bit-identical.
        assert_eq!(live[slot..slot + slot_bytes], restored[into..into + slot_bytes], "{len}");
    }
}

#[test]
fn units_end_on_pages_and_resumed_pages_first() {
    assert_eq!(unit_ends(0, 8192, 2048), [2048, 4096, 6144, 8192]);
    assert_eq!(unit_ends(0, 100, 2752), [100]);
    // A width off the page grid rounds each unit down to a page boundary.
    assert_eq!(unit_ends(0, 300, 100), [64, 128, 192, 256, 300]);
    // A mid-page resume finishes its page first, then runs page-aligned units.
    assert_eq!(unit_ends(100, 300, 2048), [128, 300]);
    assert_eq!(unit_ends(100, 120, 2048), [120]);
    assert_eq!(unit_ends(100, 5000, 2048), [128, 2176, 4224, 5000]);
    assert!(prefill_unit_end(0, 300, 63).is_err(), "a unit holds at least one page");
    // The last page of the address space ends at usize::MAX, not past it.
    let (start, end) = (usize::MAX - 1, usize::MAX);
    assert_eq!(prefill_unit_end(start, end, 64).unwrap(), end);
    assert!(prefill_seals(start..end, end).is_ok(), "a mid-page unit ending at usize::MAX stays in its page");
    assert!(prefill_unit_end(300, 300, 64).is_err(), "nothing left to prefill");
    for start in [0, 1, 63, 64, 100, 4095] {
        for end in [start + 1, start + 63, start + 64, start + 65, start + 4097] {
            for rows in [64, 100, 512, 2752, 4096] {
                let mut from = start;
                for to in unit_ends(start, end, rows) {
                    assert!(to - from <= rows && prefill_seals(from..to, end).is_ok(), "{from}..{to} of {start}..{end} by {rows}");
                    from = to;
                }
            }
        }
    }
}

#[test]
fn prefill_stages_exactly_the_pages_sealed_from_staging() {
    // One unit 0..200: pages 0..2 seal from the launch's rows, page 3 (the last) is staged.
    let unit = 0..200;
    assert_eq!((0..200).filter(|&p| prefill_stages(p, &unit, 200)).collect::<Vec<_>>(), (192..200).collect::<Vec<_>>());
    assert_eq!((0..3).map(|page| prefill_seal_rows(page, &unit, 200)).collect::<Vec<_>>(), [Some(0), Some(64), Some(128)]);
    // 0..256: page 3 seals after attention, from staging.
    assert_eq!(prefill_seals(0..256, 256).unwrap().after, Some(3));
    assert_eq!(prefill_seal_rows(3, &(0..256), 256), None);
    assert!(prefill_stages(255, &(0..256), 256) && !prefill_stages(191, &(0..256), 256));
    // A resumed page 1 (unit 100..128) stages its new rows; the next unit starts on page 2.
    assert!((100..128).all(|p| prefill_stages(p, &(100..128), 300)));
    assert_eq!(prefill_seal_rows(1, &(100..128), 300), None);
    assert_eq!(prefill_seal_rows(2, &(128..300), 300), Some(0));
    assert_eq!(prefill_seal_rows(3, &(128..300), 300), Some(64));
    // Every unit of every call: a page sealed before attention reads the launch iff not staged,
    // and the staged rows of one unit all lie in one page (one staging slot, nothing overwritten).
    for (start, end) in [(0, 8192), (100, 300), (100, 120), (63, 4097), (64, 640)] {
        let mut from = start;
        for to in unit_ends(start, end, 512) {
            let unit = from..to;
            let seals = prefill_seals(unit.clone(), end).unwrap();
            let staged: Vec<usize> = unit.clone().filter(|&p| prefill_stages(p, &unit, end)).map(seal_page).collect();
            assert!(staged.windows(2).all(|pair| pair[0] == pair[1]), "{unit:?} stages one page");
            for page in seals.before.clone() {
                let launch = prefill_seal_rows(page, &unit, end);
                let whole = page * 64 >= unit.start && (page + 1) * 64 <= unit.end;
                assert_eq!(launch.is_some(), whole && !staged.contains(&page), "{unit:?} page {page}");
            }
            if let Some(page) = seals.after { assert_eq!(prefill_seal_rows(page, &unit, end), None); }
            from = to;
        }
    }
}

#[test]
fn seal_lists_cover_a_commit_and_a_prefill_launch() {
    let list = BmsSealList::new(16, 4096).unwrap();
    assert_eq!(list.entries, 16 + 64);
    assert_eq!(list.bytes(), Ok(80 * 16));
    assert_eq!(list.owner(), Ok(ReserveComponent { name: "kv bms seal list".into(), bytes: 1280 }));
    assert!(BmsSealList::new(usize::MAX, 64).is_err());
    // A 4096-row launch of GQA 8 x (128 + 128): 16 MiB of BF16 rows, its own owner.
    let rows = BmsLaunchRows { rows: 4096, channels: crate::GqaBmsKvLayout::I4m.channels(8, 128, 128) };
    assert_eq!(rows.owner(), Ok(ReserveComponent { name: "kv bms launch rows".into(), bytes: 16 << 20 }));
    assert!(BmsLaunchRows { rows: usize::MAX, channels: 2 }.bytes().is_err());
}

/// MLA BMS, Option (a): a writer stages exactly the rows a staging seal reads (the request's
/// one slot), and every page a prefill unit seals from the launch's own rows is left unstaged.
#[test]
fn mla_writers_stage_only_the_rows_a_staging_seal_reads() {
    use crate::{MlaKvLayout, PhysicalKvLayout};
    for (start, end) in [(0, 8192), (100, 300), (100, 120), (0, 65), (0, 64), (64, 640)] {
        let mut from = start;
        let mut unit_ends = vec![prefill_unit_end(start, end, 2048).unwrap()];
        while *unit_ends.last().unwrap() < end { unit_ends.push(prefill_unit_end(*unit_ends.last().unwrap(), end, 2048).unwrap()); }
        for to in unit_ends {
            let unit = from..to;
            let slots: Vec<Option<usize>> = unit.clone().map(|p| mla_staging_slot(3, p, Some((&unit, end)))).collect();
            let seals = prefill_seals(unit.clone(), end).unwrap();
            let mut sealed = vec![false; unit.len()];
            for page in seals.before.clone().chain(seals.after) {
                let from_rows = prefill_seal_rows(page, &unit, end);
                for p in (page * 64).max(unit.start)..((page + 1) * 64).min(unit.end) {
                    // A page read from the launch rows is whole in the unit and never staged.
                    assert_eq!(slots[p - unit.start], if from_rows.is_some() { None } else { Some(3) }, "{unit:?} page {page} row {p}");
                    sealed[p - unit.start] = true;
                }
                if let Some(row) = from_rows { assert!(page * 64 >= unit.start && row + 64 <= unit.len(), "{unit:?} page {page}"); }
            }
            // Rows of a page still open after the unit stay staged for the next writer.
            for (row, slot) in slots.iter().enumerate().filter(|&(row, _)| !sealed[row]) { assert_eq!(*slot, Some(3), "{unit:?} row {row}"); }
            from = to;
        }
    }
    // Decode and verify rows stage in the request slot.
    assert_eq!(mla_staging_slot(5, 63, None), Some(5));
    // The page fields every MLA BMS program records: 27,712 / 23,616 B strides, BF16 or I8 RoPE.
    assert_eq!(mla_program_geometry(MlaKvLayout::I4m).unwrap(),
        serde_json::json!({"page_rows": 64, "page_stride_bytes": 27_712, "rope_fmt": "bf16"}));
    assert_eq!(mla_program_geometry(MlaKvLayout::I4mRopeI8).unwrap()["rope_fmt"], "i8");
    for layout in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
        let geometry = mla_program_geometry(layout).unwrap();
        layout.require_program_record("ernie55_mla_bms_seal", &geometry).unwrap();
        assert!(MlaKvLayout::I4m.require_program_record("x", &mla_program_geometry(MlaKvLayout::I4mRopeI8).unwrap()).is_err());
    }
    for &layout in MlaKvLayout::ALL { assert_eq!(mla_program_geometry(layout), None); }
    // GQA and MLA seal lists cost the same 16 B an entry.
    assert_eq!(BmsSealList::new(16, 4096).unwrap().owner().unwrap().bytes, 80 * 16);
}

/// One [`MlaSealOwner`] names, describes and checks the three Option (a) programs of each
/// latent page geometry (sparkinfer `1a2dfed6` `mla_bms.py`).
#[test]
fn mla_seal_owners_name_and_describe_the_three_option_a_programs() {
    use crate::{MlaKvLayout, PhysicalKvLayout};
    use MlaBmsProgram::{OpenWrite, Seal, SealFrom};
    for &layout in MlaKvLayout::ALL { assert_eq!(MlaSealOwner::new(layout, true), None, "{layout:?}"); }
    let owner = |layout, rope| MlaSealOwner::new(layout, rope).unwrap();
    let (bf16, i8, nope) = (owner(MlaKvLayout::I4m, true), owner(MlaKvLayout::I4mRopeI8, true), owner(MlaKvLayout::I4mRopeI8, false));
    // The #411 page table: record, 272 B headers, stride.
    assert_eq!([bf16, i8, nope].map(|o| (o.page().record, o.page().header, o.page().stride(), o.rope_fmt(), o.tag())),
        [(416, 272, 27_712, Some("bf16"), "i4m"), (352, 272, 23_616, Some("i8"), "i4m_i8"), (288, 272, 19_520, None, "i4m")]);
    assert_eq!(nope.page(), owner(MlaKvLayout::I4m, false).page(), "a NoPE page stores no RoPE key");
    assert_eq!(bf16.names("glm", MlaBmsNames::Kv { mixed: false }),
        ["glm_mla_bms_open_write_kvi4m", "glm_mla_bms_seal_kvi4m", "glm_mla_bms_seal_from_kvi4m"]);
    assert_eq!(nope.names("ml4", MlaBmsNames::Kv { mixed: true }),
        ["ml4_mla_bms_open_write_nope_kvi4m", "ml4_mla_bms_seal_nope_kvi4m", "ml4_mla_bms_seal_from_nope_kvi4m"]);
    assert_eq!(nope.name("glmf", Seal, MlaBmsNames::Kv { mixed: false }), "glmf_mla_bms_seal_kvi4m");
    assert_eq!(i8.names("hy4f2", MlaBmsNames::Tag),
        ["hy4f2_mla_bms_open_write_i4m_i8", "hy4f2_mla_bms_seal_i4m_i8", "hy4f2_mla_bms_seal_from_i4m_i8"]);
    // The writer and the staging seal take `lli`, the launch-row seal `li` and `token_starts`.
    assert_eq!(MlaBmsProgram::ALL.map(|program| String::from_utf8(program.scalar_kinds()).unwrap()), ["lli", "lli", "li"]);
    assert_eq!(OpenWrite.scalars(), [("staging_slot_stride", "int64"), ("num_pages", "int64"), ("rows", "int32")]);
    assert_eq!((Seal.scalars(), SealFrom.scalars()), (KV_BMS_SEAL_SCALARS, KV_BMS_SEAL_FROM_SCALARS));
    assert_eq!(SealFrom.pointers(), ["launch_rows", "cache", "token_starts", "page_ids"]);
    assert_eq!(MlaBmsProgram::ALL.map(MlaBmsProgram::mode), ["open_write", "staging", "launch_rows"]);
    assert_eq!(i8.geometry(SealFrom), serde_json::json!({"kv_cache": "i4m:i8", "kv_cache_tag": "i4m_i8", "bms_version": 1,
        "kv_bms_page_version": 1, "page_rows": 64, "block_rows": 16, "record_bytes": 352, "header_bytes": 272,
        "page_stride_bytes": 23_616, "rope_fmt": "i8", "staging_channels": 512, "staging_row_bytes": 1024, "mode": "launch_rows"}));
    assert_eq!((nope.geometry(Seal)["kv_cache"].clone(), nope.geometry(Seal)["rope_fmt"].clone()),
        (serde_json::json!("i4m"), serde_json::Value::Null));
    // An entry passes only as its own program for its own pages.
    let entry = |owner: MlaSealOwner, program: MlaBmsProgram| serde_json::json!({"name": "p",
        "pointers": program.pointers().iter().map(|name| serde_json::json!({"name": name})).collect::<Vec<_>>(),
        "scalars": program.scalars().iter().map(|(name, kind)| serde_json::json!({"name": name, "type": kind})).collect::<Vec<_>>(),
        "geometry": owner.geometry(program)});
    for program in MlaBmsProgram::ALL {
        for owner in [bf16, i8, nope] {
            let exported = entry(owner, program);
            assert_eq!(owner.check_entry(program, &exported), Ok(()));
            for other in [bf16, i8, nope].into_iter().filter(|other| *other != owner) {
                assert!(matches!(other.check_entry(program, &exported), Err(MlaBmsAbiError::Geometry { .. })), "{owner:?} as {other:?}");
            }
            for other in MlaBmsProgram::ALL.into_iter().filter(|other| *other != program) {
                assert!(owner.check_entry(other, &exported).is_err(), "{program:?} as {other:?}");
            }
            // ERNIE's and Hy4's exports also name the record as `kv_format`.
            let mut named = exported.clone();
            named["geometry"]["kv_format"] = named["geometry"]["kv_cache"].clone();
            assert_eq!(owner.check_entry(program, &named), Ok(()));
            named["geometry"]["kv_format"] = "i4".into();
            assert!(matches!(owner.check_entry(program, &named), Err(MlaBmsAbiError::Geometry { .. })));
            for key in ["kv_cache", "kv_cache_tag", "bms_version", "kv_bms_page_version", "page_rows", "block_rows", "record_bytes",
                "header_bytes", "page_stride_bytes", "rope_fmt", "staging_channels", "staging_row_bytes", "mode"] {
                let mut wrong = exported.clone();
                wrong["geometry"].as_object_mut().unwrap().remove(key);
                assert!(matches!(owner.check_entry(program, &wrong), Err(MlaBmsAbiError::Geometry { .. })), "{program:?} without {key}");
                wrong["geometry"][key] = 7.into();
                assert!(matches!(owner.check_entry(program, &wrong), Err(MlaBmsAbiError::Geometry { .. })), "{program:?} {key}");
            }
            let mut wrong = exported.clone();
            wrong["scalars"].as_array_mut().unwrap().swap(0, 1);
            assert!(matches!(owner.check_entry(program, &wrong), Err(MlaBmsAbiError::Scalars { .. })));
            let mut wrong = exported.clone();
            wrong["pointers"].as_array_mut().unwrap().swap(2, 3);
            assert!(matches!(owner.check_entry(program, &wrong), Err(MlaBmsAbiError::Pointers { .. })));
        }
    }
    // The pre-Option (a) `li` writer and staging seal no longer bind.
    let mut old = entry(i8, Seal);
    old["scalars"] = serde_json::json!([{"name": "staging_slot_stride", "type": "int64"}, {"name": "count", "type": "int32"}]);
    assert_eq!(i8.check_entry(Seal, &old).unwrap_err().to_string(), "p: BMS scalars differ from SparkInfer's mla_bms_seal \
        ([(\"staging_slot_stride\", \"int64\"), (\"num_pages\", \"int64\"), (\"count\", \"int32\")])");
}

/// The host scalar rules of `mla_bms.py`: the writer may disable staging with stride 0, the
/// staging seal only when it seals nothing; any other stride spans a whole 64 x 512 slot.
#[test]
fn mla_scalars_follow_the_exports_host_validators() {
    use MlaBmsProgram::{OpenWrite, Seal, SealFrom};
    assert_eq!(KV_BMS_MLA_SLOT_ELEMENTS, 32_768);
    for (program, scalars, valid) in [(OpenWrite, &[0i64, 4, 64][..], true), (OpenWrite, &[32_768, 4, 0], true),
        (OpenWrite, &[32_760, 4, 64], false), (OpenWrite, &[32_772, 4, 64], false), (OpenWrite, &[512, 4, 64], false),
        (OpenWrite, &[32_768, -1, 64], false), (OpenWrite, &[32_768, 4, -1], false), (OpenWrite, &[32_768, 4], false),
        (Seal, &[0, 4, 0], true), (Seal, &[0, 4, 1], false), (Seal, &[32_768, 4, 1], true), (Seal, &[78 * 32_768, 4, 16], true),
        (Seal, &[512, 4, 1], false), (Seal, &[32_768, -1, 1], false), (Seal, &[32_768, 4, -1], false), (Seal, &[32_776, 0, 0], true),
        (SealFrom, &[4, 1], true), (SealFrom, &[0, 0], true), (SealFrom, &[-1, 1], false), (SealFrom, &[4, -1], false),
        (SealFrom, &[32_768, 4, 1], false)] {
        assert_eq!(program.scalars_valid(scalars), valid, "{program:?} {scalars:?}");
    }
}

/// A ContextSplit BMS launch resuming inside a page is refused until its family wires the
/// owner's staged seal and the full-page synchronization; every other launch passes.
#[test]
fn context_split_resumes_inside_a_page_need_the_page_synchronization() {
    use crate::{MlaKvLayout, PhysicalKvLayout};
    let bms = MlaKvLayout::I4mRopeI8;
    for start in [1, 63, 100, 4095] {
        let error = require_split_resume_sync("kimi_k3", bms, true, false, start).unwrap_err();
        assert_eq!(error, BmsSplitResumeNotSynced { family: "kimi_k3", choice: "i4m:i8" });
        let message = error.to_string();
        assert!(message.starts_with("kimi_k3 MLA_KV_CACHE=i4m:i8: a ContextSplit prefill that resumes inside a 64-token page")
            && message.contains("full-page synchronization before any peer's gathered attention"), "{message}");
        // Wired, unsplit, or another record: allowed.
        assert_eq!(require_split_resume_sync("kimi_k3", bms, true, true, start), Ok(()));
        assert_eq!(require_split_resume_sync("kimi_k3", bms, false, false, start), Ok(()));
        for &layout in MlaKvLayout::ALL { assert_eq!(require_split_resume_sync("kimi_k3", layout, true, false, start), Ok(())); }
    }
    for start in [0, 64, 4096] { assert_eq!(require_split_resume_sync("kimi_k3", bms, true, false, start), Ok(())); }
}


#[test]
fn prepared_seal_banks_charge_two_compact_disjoint_extents() {
    let banks = BmsPreparedSealBanks::new(3, 129).unwrap();
    assert_eq!(banks.prefill_bytes, 40);
    assert_eq!(banks.commit_bytes, 24);
    assert_eq!(banks.bytes().unwrap(), 64);
    assert_eq!(banks.owner().unwrap().bytes, 64);
    let narrow = BmsPreparedSealBanks::new(1, 16384).unwrap();
    assert_eq!(narrow.prefill_bytes, 2056);
    assert_eq!(narrow.commit_bytes, 8);
    assert!(BmsPreparedSealBanks::new(0, 64).is_err());
    assert!(BmsPreparedSealBanks::new(1, 0).is_err());
    assert!(BmsPreparedSealBanks::new(usize::MAX, 64).is_err());
}
