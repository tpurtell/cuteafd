use super::*;
use cuteafd_engine::prefix::{After, SnapshotKind};

/// The settings of a server that sets none.
pub(in crate::families::ling33) fn served() -> PrefixArgs {
    #[derive(clap::Parser)]
    struct Line { #[command(flatten)] prefix: PrefixArgs }
    <Line as clap::Parser>::try_parse_from(["ling33"]).unwrap().prefix
}

#[test]
fn a_cache_is_off_unless_asked_for_and_then_refused_by_name() {
    assert_eq!(served().prefix_cache_entries, AUTO_ENTRIES);
    assert_eq!(resolve(&served()).unwrap().prefix_cache_entries, 0);
    assert_eq!(resolve(&PrefixArgs { prefix_cache_entries: 0, ..served() }).unwrap().prefix_cache_entries, 0);
    let asked = PrefixArgs { prefix_cache_entries: 8, ..served() };
    let error = resolve(&asked).unwrap_err().to_string();
    assert_eq!(error, "--prefix-cache-entries 8: Ling-3.3-flash keeps no prefix snapshots yet (#1399); leave it out or set it to 0");
    assert_eq!(family().cache(&asked).err().map(|error| error.to_string()), Some(error));
}

/// Eight units of 1 KiB and their table.
fn family() -> Recomputed { Recomputed::new(8, 1024, Rc::new(RefCell::new(IndexTable::new(8, 9).unwrap()))) }

/// The same prompt twice: the second one starts at its first row, in units that nobody else holds.
#[test]
fn a_prompt_seen_before_is_computed_in_full() {
    let family = family();
    let mut cache = family.cache(&served()).unwrap();
    assert_eq!(cache.pool().page_rows(), 256);
    let tokens = (0..400).collect::<Vec<u32>>();
    let mut first = cache.admit(&family, &tokens, 512, false, |pages| Placement { pages, ..Default::default() }).unwrap();
    assert_eq!((first.resume, first.placement.pages.len(), cache.pool().free()), (0, 2, 6));
    first.placement.len = tokens.len();
    for kind in [SnapshotKind::Prompt, SnapshotKind::Turn] {
        assert!(!cache.capture(&family, kind, &tokens, &first.placement, After::default()).unwrap());
    }
    let second = cache.admit(&family, &tokens, 512, false, |pages| Placement { pages, slot: 1, ..Default::default() }).unwrap();
    assert_eq!((second.resume, second.placement.len, second.after.is_none(), cache.pool().free()), (0, 0, true, 4));
    assert!(second.placement.pages.iter().all(|page| !first.placement.pages.contains(page) && cache.pool().refs(*page) == 1));
    cache.release(&family, &first.placement.pages).unwrap();
    assert_eq!((cache.pool().free(), cache.stats().hits), (6, 0));
}

/// Whoever calls the family past the cache gets the reason, not a state that is half there.
#[test]
fn the_family_saves_and_restores_nothing() {
    let family = family();
    let mut placement = Placement { pages: vec![0, 1], len: 100, ..Default::default() };
    let refused = |result: Result<(), BoxError>| result.unwrap_err().to_string() == NO_SNAPSHOTS;
    assert!(refused(family.capture(MarkSlot(0), &placement, 100)));
    assert!(refused(family.restore(Some(MarkSlot(0)), &mut placement, 100)));
    assert!(refused(family.restore(None, &mut placement, 64)));
    assert!(refused(family.copy_rows(TailCopy { from: 0, to: 1, rows: 36, owner: None })));
    assert_eq!(placement.len, 100);
    assert!(family.extend_pages(&mut placement, &[8]).is_err());
    family.extend_pages(&mut placement, &[7]).unwrap();
    assert_eq!(placement.pages, [0, 1, 7]);
    // The new unit is the sequence's third on the cards too.
    assert_eq!(family.table.borrow().changed().unwrap()[7], 2);
}
