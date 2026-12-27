use super::*;

#[test]
fn a_unit_is_four_record_pages_and_one_index_page() {
    assert_eq!((UNIT_ROWS, UNIT_PAGES), (256, 4));
    assert_eq!((units(0), units(1), units(256), units(257)), (0, 1, 1, 2));
    assert_eq!((pages(3), pages(4), pages(256), pages(259), pages(260)), (0, 1, 1, 1, 2));
    let sequence = [7, 2];
    assert_eq!((0..8).map(|page| record_page(&sequence, page)).collect::<Vec<_>>(), [28, 29, 30, 31, 8, 9, 10, 11]);
}

#[test]
fn a_unit_has_the_place_of_the_sequence_that_was_bound_last() {
    let mut table = IndexTable::new(4, 5).unwrap();
    table.uploaded();
    table.bind(0, &[2, 0]).unwrap();
    assert_eq!(table.changed().unwrap(), [1, 0, 0, 0, 0]);
    table.uploaded();
    // A second sequence shares the first unit and goes on in one of its own.
    table.bind(0, &[2]).unwrap();
    assert!(table.changed().is_none(), "the same place: nothing to upload");
    table.bind(1, &[3]).unwrap();
    assert_eq!(table.changed().unwrap(), [1, 0, 0, 1, 0]);
    table.check(&[2, 3], 0..2).unwrap();
    assert!(table.check(&[2, 0], 1..2).is_ok() && table.check(&[0, 2], 0..2).is_err() && table.check(&[2], 1..2).is_err());
    // The page behind the units belongs to no sequence.
    assert!(table.bind(0, &[4]).is_err() && IndexTable::new(5, 5).is_err());
}
