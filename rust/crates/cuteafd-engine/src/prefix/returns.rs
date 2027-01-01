//! How long a snapshot lies idle before its conversation comes back to it, in uses of the cache.
use super::entry::Entry;
use crate::media::verify_media;
use cuteafd_core::{MediaSpan, PrefixIdentity};
use std::collections::VecDeque;

/// The idle times of the latest follow-ups, also of those whose snapshot was gone by then: without them only the short
/// ones would count.
#[derive(Debug, Default)]
pub(crate) struct Returns {
    pub recent: VecDeque<u64>,
    /// The snapshots evicted last. Their tokens never exceed what the pool holds.
    gone: VecDeque<Gone>,
}

#[derive(Debug)]
struct Gone {
    tokens: Vec<u32>,
    media: Vec<MediaSpan>,
    identity: PrefixIdentity,
    /// Unknown stays unknown ([`super::entry::Order::since`]).
    since: Option<u64>,
}

impl Returns {
    /// Whether every one of the latest follow-ups came sooner than after `idle`.
    pub fn overdue(&self, idle: u64) -> bool {
        self.recent.iter().max().is_some_and(|&longest| idle > longest)
    }

    pub fn came_back(&mut self, idle: u64, keep: usize) {
        self.recent.push_back(idle);
        while self.recent.len() > keep { self.recent.pop_front(); }
    }

    pub fn evicted<M>(&mut self, entry: Entry<M>, keep: usize, pool_tokens: usize) {
        self.gone.push_back(Gone { tokens: entry.tokens, media: entry.media, identity: entry.identity, since: entry.order.since });
        while self.gone.len() > keep || self.gone.iter().map(|g| g.tokens.len()).sum::<usize>() > pool_tokens { self.gone.pop_front(); }
    }

    /// `entry` is retained again: since when it has been idle, if that is known.
    pub fn stored<M>(&mut self, entry: &Entry<M>) -> Option<u64> {
        let at = self.gone.iter().rposition(|g| g.tokens == entry.tokens && g.media == entry.media && g.identity == entry.identity)?;
        self.gone.remove(at)?.since
    }

    /// The longest evicted snapshot that `prompt` goes on from, if it is longer than `than`: since when it has been idle.
    /// `Some(None)` when that is unknown. A shorter one's time does not stand in for it.
    pub fn longer<M>(&self, prompt: &Entry<M>, than: usize) -> Option<Option<u64>> {
        self.gone.iter().filter(|g| g.tokens.len() > than && g.tokens.len() < prompt.len()
            && begins(&g.tokens, &g.media, &g.identity, prompt)).max_by_key(|g| g.tokens.len()).map(|g| g.since)
    }
}

/// Whether `prompt` goes on from a snapshot of these: equal placeholders of other images do not count.
pub(crate) fn begins<M>(tokens: &[u32], media: &[MediaSpan], identity: &PrefixIdentity, prompt: &Entry<M>) -> bool {
    *identity == prompt.identity && prompt.tokens.starts_with(tokens) && verify_media(tokens.len(), media, &prompt.media)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix::After;
    use cuteafd_core::{prefix::SnapshotKind, ImageKey};

    fn entry(tokens: &[u32], since: impl Into<Option<u64>>) -> Entry<()> {
        let since = since.into();
        let mut entry = Entry { resident_ids: Default::default(), session: None, tokens: tokens.to_vec(), media: vec![], kind: SnapshotKind::Prompt, pages: vec![],
            mark: None, after: After::default(), meta: (), approximate_from: None, draft: None, last_use: 99,
            order: Default::default(), ticket: None, host_mark: None, host_mirrored: false, identity: PrefixIdentity::NATIVE };
        entry.order.since = since;
        entry
    }

    #[test]
    fn only_the_latest_follow_ups_and_no_more_tokens_than_the_pool_holds() {
        let mut returns = Returns::default();
        assert!(!returns.overdue(u64::MAX), "nothing is known yet");
        for idle in [9, 2, 3] { returns.came_back(idle, 2); }
        assert!(returns.overdue(4) && !returns.overdue(3));
        returns.evicted(entry(&[1, 2], 5), 4, 6);
        returns.evicted(entry(&[1, 2, 3, 4], 6), 4, 6);
        let (long, short) = (entry(&[1, 2, 3, 4, 5], 0), entry(&[1, 2, 3], 0));
        assert_eq!((returns.longer(&long, 0), returns.longer(&short, 0)), (Some(Some(6)), Some(Some(5))));
        assert_eq!((returns.longer(&long, 4), returns.longer(&entry(&[1, 2], 0), 0)), (None, None));
        returns.evicted(entry(&[7], 7), 4, 6);
        assert_eq!(returns.longer(&short, 0), None, "seven tokens are more than six");
        assert_eq!((returns.stored(&entry(&[7], 0)), returns.stored(&entry(&[7], 0))), (Some(7), None));
        returns.evicted(entry(&[8; 9], 8), 4, 6);
        assert!(returns.gone.is_empty());
    }

    #[test]
    fn an_unknown_time_stays_unknown_and_hides_a_shorter_known_one() {
        let mut returns = Returns::default();
        returns.evicted(entry(&[1, 2], 5), 4, 99);
        returns.evicted(entry(&[1, 2, 3], None), 4, 99);
        assert_eq!(returns.longer(&entry(&[1, 2, 3, 4], 0), 0), Some(None));
        assert_eq!(returns.stored(&entry(&[1, 2, 3], 0)), None);
        assert_eq!(returns.longer(&entry(&[1, 2, 3, 4], 0), 0), Some(Some(5)), "stored again: no longer among the evicted");
        returns.evicted(entry(&[1, 2], 8), 4, 99);
        assert_eq!(returns.stored(&entry(&[1, 2], 0)), Some(8), "the latest of two copies");
    }

    #[test]
    fn a_snapshot_of_other_images_or_another_format_did_not_come_back() {
        let with = |tokens: &[u32], image: u8| {
            let media = vec![MediaSpan { start: 1, len: 2, key: ImageKey([image; 32]).into() }];
            Entry { media, ..entry(tokens, 5) }
        };
        let mut returns = Returns::default();
        returns.evicted(with(&[1, 2, 3], 1), 4, 99);
        assert_eq!((returns.longer(&with(&[1, 2, 3, 4], 2), 0), returns.stored(&with(&[1, 2, 3], 2))), (None, None));
        let mut other = with(&[1, 2, 3, 4], 1);
        assert_eq!(returns.longer(&other, 0), Some(Some(5)));
        other.identity.geometry += 1;
        assert_eq!(returns.longer(&other, 0), None);
        assert_eq!(returns.stored(&with(&[1, 2, 3], 1)), Some(5));
    }
}
