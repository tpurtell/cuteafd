use super::*;

#[test]
fn a_page_is_taken_when_its_first_block_completes() {
    let mut pool = IndexPool::new(2, 4).unwrap();
    pool.reserve(0, 0, 3).unwrap();
    assert!(pool.pages(0).unwrap().is_empty(), "three tokens complete no block");
    pool.commit(0, 3).unwrap();
    pool.reserve(0, 3, 1).unwrap();
    assert_eq!(pool.pages(0).unwrap(), [0]);
    pool.commit(0, 4).unwrap();
    pool.reserve(0, 4, 255).unwrap();
    assert_eq!(pool.pages(0).unwrap(), [0], "blocks 1..64 lie on the same page, and tokens 256..259 complete none");
    pool.commit(0, 259).unwrap();
    pool.reserve(0, 259, 1).unwrap();
    assert_eq!(pool.pages(0).unwrap(), [0, 1]);
}

#[test]
fn rejected_rows_give_their_pages_back() {
    let mut pool = IndexPool::new(2, 3).unwrap();
    pool.reserve(0, 0, 250).unwrap();
    pool.commit(0, 250).unwrap();
    pool.reserve(0, 250, 16).unwrap();
    assert_eq!((pool.pages(0).unwrap().to_vec(), pool.free()), (vec![0, 1], 1));
    pool.commit(0, 255).unwrap();
    assert_eq!((pool.pages(0).unwrap().to_vec(), pool.free(), pool.len(0).unwrap()), (vec![0], 2, 255));
    // The other sequence takes the page that came back; the first one then gets the next.
    pool.reserve(1, 0, 4).unwrap();
    pool.reserve(0, 255, 5).unwrap();
    assert_eq!((pool.pages(1).unwrap(), pool.pages(0).unwrap()), (&[1][..], &[0, 2][..]));
    assert_eq!(pool.changed().unwrap(), [0, 0, 1, 0], "page 1 is the first of its sequence now, page 2 the second of its own");
}

#[test]
fn a_refused_reservation_changes_nothing() {
    let mut pool = IndexPool::new(2, 1).unwrap();
    pool.reserve(0, 0, 8).unwrap();
    pool.uploaded();
    assert!(pool.reserve(1, 0, 8).unwrap_err().to_string().contains("0 pages for 1"));
    assert!(pool.reserve(0, 9, 1).unwrap_err().to_string().contains("ends at 8, not 9"));
    assert!(pool.commit(0, 9).is_err() && pool.reserve(7, 0, 1).is_err());
    assert_eq!((pool.len(0).unwrap(), pool.len(1).unwrap(), pool.free()), (8, 0, 0));
    assert!(pool.changed().is_none());
    pool.commit(0, 3).unwrap();
    assert!(pool.commit(0, 2).is_err(), "tokens in front of the last reservation are final");
}

#[test]
fn a_restored_sequence_has_the_pages_of_its_length() {
    let mut pool = IndexPool::new(1, 8).unwrap();
    pool.reserve(0, 0, 100).unwrap();
    pool.restore(0, 600).unwrap();
    assert_eq!((pool.pages(0).unwrap().len(), pool.len(0).unwrap(), pool.free()), (3, 600, 5));
    assert!(pool.commit(0, 599).is_err());
    pool.release(0).unwrap();
    assert_eq!((pool.free(), pool.table_entries()), (8, 9));
}
