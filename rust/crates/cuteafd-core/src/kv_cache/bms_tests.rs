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
    // A call resuming mid-page (an exact restore at 100) completes page 1 with staged rows.
    assert_eq!(prefill_seals(100..300, 300), Ok(PrefillSeals { before: 1..4, after: None }));
    assert_eq!(prefill_seals(100..320, 320), Ok(PrefillSeals { before: 1..4, after: Some(4) }));
    assert_eq!(prefill_seals(100..120, 120), Ok(PrefillSeals { before: 1..1, after: None }));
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
            // Units: 64-aligned boundaries at every 512 rows past the start's page.
            let mut ends: Vec<usize> = ((start / 512 + 1) * 512..end).step_by(512).collect();
            ends.push(end);
            let mut sealed = vec![0usize; end / KV_BMS_SEAL_ROWS + 1];
            for (_, seals) in units(start, &ends) {
                for page in seals.before.clone().chain(seals.after) { sealed[page] += 1; }
            }
            let whole = prefill_seals(start..end, end).unwrap();
            let mut once = vec![0usize; sealed.len()];
            for page in whole.before.chain(whole.after) { once[page] += 1; }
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
