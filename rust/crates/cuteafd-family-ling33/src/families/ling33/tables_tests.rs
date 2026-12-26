use super::*;
use crate::families::ling33::pools::IndexPool;

const LAYOUT: Layout = Layout { history_pages: 4096, index_pages: 1040, context: 1 << 20, decode_rows: 128 };

fn span<'p>(slot: usize, pages: &'p [u32], index_pages: &'p [u32], start: usize, positions: &'p [i64]) -> Span<'p> {
    Span { slot, pages, index_pages, start, rows: positions.len() / 3, positions }
}

/// A sequence of `len` tokens on record pages `base..` and index pages `base..`.
fn pages(base: u32, len: usize) -> (Vec<u32>, Vec<u32>) {
    ((base..).take(len.div_ceil(PAGE_ROWS)).collect(), (base..).take(pools::pages(len)).collect())
}

#[test]
fn a_row_writes_a_key_when_it_completes_a_block_and_selects_among_complete_ones() {
    let (records, index) = pages(7, 262);
    let positions = text_positions(253, 9);
    let tables = StepTables::decode(&LAYOUT, &[span(3, &records, &index, 253, &positions)], 9, true).unwrap();
    assert_eq!(tables.seq_positions, (253..262).collect::<Vec<i64>>());
    // Tokens 252..256 are block 63, the last of the first index page; 256..260 are the first of the second.
    assert_eq!(tables.pool_slots, [-1, -1, 7 * 64 + 63, -1, -1, -1, 8 * 64, -1, -1]);
    assert_eq!(tables.pool_lengths, [63, 63, 64, 64, 64, 64, 65, 65, 65]);
    assert_eq!(tables.kv_slots[..4], [10 * 64 + 61, 10 * 64 + 62, 10 * 64 + 63, 11 * 64]);
    assert_eq!((tables.kda_slots.clone(), tables.seq_first.clone()), (vec![3; 9], vec![0; 9]));
    assert!(tables.fresh.is_empty() && tables.whole().spec);
}

#[test]
fn positions_stay_signed_and_as_given() {
    let (records, index) = pages(0, 4);
    let positions = [5, -3, -7, 5, -3, -6, 6, 6, 6, -1 << 40, 1 << 40, 0];
    let tables = StepTables::prefill(&LAYOUT, &[span(0, &records, &index, 0, &positions)]).unwrap();
    assert_eq!(tables.positions_3d, positions);
    assert_eq!(tables.seq_positions, [0, 1, 2, 3], "a row's place in its sequence is not its T");
    assert!(StepTables::prefill(&LAYOUT, &[Span { rows: 5, ..span(0, &records, &index, 0, &positions) }]).is_err());
}

#[test]
fn every_row_of_a_decode_step_has_tables_of_its_own() {
    let ((a, ai), (b, bi)) = (pages(0, 1200), pages(100, 300));
    let (pa, pb) = (text_positions(1198, 2), text_positions(299, 1));
    let spans = [span(0, &a, &ai, 1198, &pa), span(1, &b, &bi, 299, &pb)];
    let tables = StepTables::decode(&LAYOUT, &spans, 4, false).unwrap();
    // 19 record pages and 5 index pages, in tables of 64 and 8 columns.
    let shape = tables.sequences[0];
    assert_eq!((tables.rows, tables.live, tables.sequences.len()), (4, 3, 1));
    assert_eq!((shape.pages, shape.pools), (Table { offset: 0, width: 64, stride: 64 }, Table { offset: 0, width: 8, stride: 8 }));
    assert_eq!(tables.page_table[..20], (0..19).chain([4096]).collect::<Vec<i32>>()[..]);
    assert_eq!(tables.page_table[64..84], tables.page_table[..20]);
    assert_eq!(tables.page_table[128..134], [100, 101, 102, 103, 104, 4096]);
    assert_eq!(tables.pool_table, [0, 1, 2, 3, 4, 1040, 1040, 1040, 0, 1, 2, 3, 4, 1040, 1040, 1040,
        100, 101, 1040, 1040, 1040, 1040, 1040, 1040, 1040, 1040, 1040, 1040, 1040, 1040, 1040, 1040]);
    assert_eq!(tables.seq_first, [0, 0, 2, 3]);
    // The row that fills the step up.
    assert_eq!((tables.seq_positions[3], tables.kda_slots[3], tables.pool_slots[3], tables.pool_lengths[3]), (-1, -1, -1, 0));
    assert_eq!(tables.kv_slots[3], 4096 * 64);
    assert_eq!(tables.positions_3d.len(), 12);
}

#[test]
fn the_shape_of_a_decode_step_depends_on_its_bucket_and_strides_alone() {
    let (records, index) = pages(0, 70);
    let positions = text_positions(60, 10);
    let tables = StepTables::decode(&LAYOUT, &[span(0, &records, &index, 60, &positions)], 16, true).unwrap();
    assert_eq!(LAYOUT.strides(70), (64, 1));
    assert_eq!(tables.sequences, StepTables::extents(16, (64, 1), true).sequences);
    assert_eq!(LAYOUT.strides(1 << 20), (4096, 1040), "no wider than the pools");
    let small = Layout { history_pages: 40, index_pages: 12, ..LAYOUT };
    assert_eq!(small.strides(70), (40, 1));
}

#[test]
fn a_prefill_unit_launches_once_for_each_sequence() {
    let ((a, ai), (b, bi)) = (pages(0, 3), pages(9, 262));
    let (pa, pb) = (text_positions(0, 3), text_positions(250, 12));
    let tables = StepTables::prefill(&LAYOUT, &[span(4, &a, &ai, 0, &pa), span(6, &b, &bi, 250, &pb)]).unwrap();
    assert_eq!((tables.rows, tables.live, tables.fresh.clone()), (15, 15, vec![4]));
    let [first, second] = tables.sequences[..] else { panic!("two sequences") };
    assert_eq!((first.first, first.rows, second.first, second.rows), (0, 3, 3, 12));
    assert!(!first.spec && !second.spec);
    // Three tokens complete no block: the one entry is the page nobody selects from.
    assert_eq!((first.pages, first.pools), (Table { offset: 0, width: 1, stride: 0 }, Table { offset: 0, width: 1, stride: 0 }));
    assert_eq!((second.pages, second.pools), (Table { offset: 1, width: 5, stride: 0 }, Table { offset: 1, width: 2, stride: 0 }));
    assert_eq!((tables.page_table.clone(), tables.pool_table.clone()), (vec![0, 9, 10, 11, 12, 13], vec![1040, 9, 10]));
    assert_eq!(tables.seq_first, [0; 15], "counted from the first row of the sequence's own launch");
    assert_eq!(tables.kda_slots[2..4], [4, 6]);
}

/// A block that begins in one unit and ends in the next: the first unit's last row names the slot of the open block, so the
/// producer leaves the block's first position and its keys there, and the row that completes the block writes the key
/// to the place its first row decided.
#[test]
fn a_block_across_two_units_is_left_open_and_completed_in_place() {
    let (records, index) = pages(20, 4096 + 2752);
    for cut in [4093, 4094, 4095] {
        let (pa, pb) = (text_positions(0, cut), text_positions(cut, 2752));
        let head = StepTables::prefill(&LAYOUT, &[span(5, &records, &index, 0, &pa)]).unwrap();
        let tail = StepTables::prefill(&LAYOUT, &[span(5, &records, &index, cut, &pb)]).unwrap();
        assert_eq!((head.kda_slots[cut - 1], tail.kda_slots[0], tail.seq_first[0]), (5, 5, 0));
        assert_eq!(head.pool_slots[cut - 1], -1, "the block is still open at the end of the first unit");
        assert_eq!(tail.seq_positions[0] as usize % INDEX_RATIO, cut % INDEX_RATIO, "rows the open block already holds");
        let completes = 4095 - cut;
        let block = 4095 / INDEX_RATIO;
        assert_eq!(tail.pool_slots[completes], (20 + block / 64) as i64 * 64 + (block % 64) as i64);
        assert!(tail.pool_slots[..completes].iter().all(|&slot| slot == -1));
        assert_eq!(tail.pool_lengths[completes], 1024);
    }
}

#[test]
fn pages_past_the_pools_or_short_tables_are_refused() {
    let (records, index) = pages(0, 300);
    let positions = text_positions(290, 10);
    let step = |records: &[u32], index: &[u32], bucket| StepTables::decode(&LAYOUT, &[span(0, records, index, 290, &positions)], bucket, true);
    assert!(step(&records, &index, 10).is_ok());
    assert!(step(&records[..4], &index, 10).unwrap_err().to_string().contains("4 record pages"));
    assert!(step(&records, &[], 10).unwrap_err().to_string().contains("0 index pages"));
    assert!(step(&[0, 1, 2, 3, 4096], &index, 10).unwrap_err().to_string().contains("record page 4096"));
    assert!(step(&records, &[0, 1040], 10).unwrap_err().to_string().contains("index page 1040"));
    assert!(step(&records, &index, 9).is_err() && step(&records, &index, 129).is_err());
}

#[test]
fn the_tables_follow_the_index_pool_through_a_rejection() {
    let mut pool = IndexPool::new(2, 8).unwrap();
    let records = pages(0, 300).0;
    pool.reserve(0, 0, 250).unwrap();
    pool.commit(0, 250).unwrap();
    pool.reserve(0, 250, 12).unwrap();
    let positions = text_positions(250, 12);
    let step = StepTables::decode(&LAYOUT, &[span(0, &records, pool.pages(0).unwrap(), 250, &positions)], 12, true).unwrap();
    assert_eq!((step.pool_slots[5], step.pool_slots[9]), (63, 64), "token 259 completes the first block of a second page");
    pool.commit(0, 252).unwrap();
    assert_eq!(pool.pages(0).unwrap(), [0]);
    pool.reserve(0, 252, 4).unwrap();
    let positions = text_positions(252, 4);
    let again = StepTables::decode(&LAYOUT, &[span(0, &records, pool.pages(0).unwrap(), 252, &positions)], 4, true).unwrap();
    assert_eq!((again.pool_slots.clone(), again.pool_lengths.clone()), (vec![-1, -1, -1, 63], vec![63, 63, 63, 64]));
}

#[test]
fn the_commit_table_has_a_line_of_slots_of_first_rows_and_of_accepted_rows() {
    let kept = [Kept { slot: 2, first_row: 0, rows: 4, kept: Some(3) }, Kept { slot: 5, first_row: 4, rows: 1, kept: None },
        Kept { slot: 7, first_row: 5, rows: 2, kept: Some(0) }];
    assert_eq!(commit(&kept, 7).unwrap(), [2, 7, 0, 5, 3, 0], "a sequence that ends commits nothing; one that keeps no row does");
    assert!(commit(&kept, 6).is_err());
    assert!(commit(&[Kept { slot: 0, first_row: 0, rows: 2, kept: Some(3) }], 4).is_err());
}
