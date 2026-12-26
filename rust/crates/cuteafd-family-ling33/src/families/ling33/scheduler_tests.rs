use super::*;

/// The last sequence finds no room: the others keep the pages they had. Rows nobody accepted are given up.
#[test]
fn index_pages_are_reserved_for_all_sequences_or_for_none() {
    let mut pool = IndexPool::new(3, 3).unwrap();
    reserve(&mut pool, &[(0, 0, 200), (1, 0, 200)]).unwrap();
    pool.commit(0, 200).unwrap();
    pool.commit(1, 200).unwrap();
    assert!(reserve(&mut pool, &[(0, 200, 64), (1, 200, 64), (2, 0, 4)]).is_err());
    assert_eq!((pool.free(), pool.len(0).unwrap(), pool.len(1).unwrap(), pool.len(2).unwrap()), (1, 200, 200, 0));
    reserve(&mut pool, &[(0, 200, 64)]).unwrap();
    reserve(&mut pool, &[(0, 200, 1)]).unwrap();
    assert_eq!((pool.free(), pool.len(0).unwrap()), (1, 201));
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
