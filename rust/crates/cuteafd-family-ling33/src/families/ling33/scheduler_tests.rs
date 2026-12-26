use super::*;

/// A step writes only to units that are the request's alone and bound in its places.
#[test]
fn rows_go_to_units_of_the_request_alone() {
    let mut pool = RefPagePool::new(4, UNIT_ROWS);
    let mut table = IndexTable::new(4, 5).unwrap();
    let pages = pool.alloc(2).unwrap();
    table.bind(0, &pages).unwrap();
    let placement = Placement { pages: pages.clone(), len: 250, ..Default::default() };
    check_append(&placement, 6, &pool, &table).unwrap();
    check_append(&placement, 262, &pool, &table).unwrap();
    assert!(check_append(&placement, 263, &pool, &table).unwrap_err().to_string().contains("no unit for row 512"));
    assert!(check_append(&placement, 0, &pool, &table).is_err());
    // A snapshot holds the second unit: rows up to its edge are fine, the next one is not.
    pool.share(&pages[1..]);
    check_append(&placement, 6, &pool, &table).unwrap();
    assert!(check_append(&placement, 7, &pool, &table).unwrap_err().to_string().contains("would write unit 1, which others read"));
    // A request at row 256 writes nothing into the first unit, whoever shares it.
    pool.share(&pages[..1]);
    pool.release(&pages[1..]);
    check_append(&Placement { len: 256, ..placement.clone() }, 5, &pool, &table).unwrap();
    // Another sequence took the unit as its first.
    table.bind(0, &pages[1..]).unwrap();
    assert!(check_append(&Placement { len: 256, ..placement.clone() }, 5, &pool, &table).unwrap_err().to_string().contains("not bound"));
    // Pages of 64 rows are another cache's.
    assert!(check_append(&placement, 1, &RefPagePool::new(4, 64), &table).is_err());
}

#[test]
fn taps_and_logits_find_their_rows_in_every_unit() {
    let set = Rowset { tokens: (0..300).collect(), parts: vec![(0..300, 64, None)], logit_rows: 20, taps: vec![Rows { first: 250, rows: 50, to: 0 }] };
    let unit = |rows: Range<usize>| set.job(&Unit::single(rows, 72), false).unwrap();
    let (first, last) = (unit(0..256), unit(256..300));
    assert_eq!((first.tokens.len(), first.heads.len(), first.taps.clone()), (256, 0, vec![Rows { first: 250, rows: 6, to: 0 }]));
    assert_eq!((last.heads.clone(), last.taps.clone()), (vec![Rows { first: 24, rows: 20, to: 0 }], vec![Rows { first: 0, rows: 44, to: 6 }]));
}

#[test]
fn text_rows_have_their_place_on_all_axes() {
    let placement = Placement::default();
    assert_eq!(placement.positions(7, 2).unwrap(), [7, 7, 7, 8, 8, 8]);
}
