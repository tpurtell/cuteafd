//! How long a snapshot lies idle before its conversation comes back to it, in uses of the cache.
use std::collections::VecDeque;

/// The idle times of the latest follow-ups, also of those whose snapshot was gone by then: without them only the short
/// ones would count.
#[derive(Debug, Default)]
pub(crate) struct Returns {
    recent: VecDeque<u64>,
    /// The snapshots evicted last, with their last use. Their tokens never exceed what the pool holds.
    gone: VecDeque<(Vec<u32>, u64)>,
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

    pub fn evicted(&mut self, tokens: Vec<u32>, last_use: u64, keep: usize, pool_tokens: usize) {
        self.gone.push_back((tokens, last_use));
        while self.gone.len() > keep || self.gone.iter().map(|(t, _)| t.len()).sum::<usize>() > pool_tokens { self.gone.pop_front(); }
    }

    /// The snapshot of `tokens` is retained again.
    pub fn stored(&mut self, tokens: &[u32]) -> Option<u64> {
        let at = self.gone.iter().position(|(t, _)| t == tokens)?;
        self.gone.remove(at).map(|(_, last_use)| last_use)
    }

    /// The last use of the longest evicted snapshot that `tokens` goes on from, if it is longer than `than`.
    pub fn longer(&self, tokens: &[u32], than: usize) -> Option<u64> {
        self.gone.iter().filter(|(t, _)| t.len() > than && t.len() < tokens.len() && tokens.starts_with(t))
            .max_by_key(|(t, _)| t.len()).map(|&(_, last_use)| last_use)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_latest_follow_ups_and_no_more_tokens_than_the_pool_holds() {
        let mut returns = Returns::default();
        assert!(!returns.overdue(u64::MAX), "nothing is known yet");
        for idle in [9, 2, 3] { returns.came_back(idle, 2); }
        assert!(returns.overdue(4) && !returns.overdue(3));
        returns.evicted(vec![1, 2], 5, 4, 6);
        returns.evicted(vec![1, 2, 3, 4], 6, 4, 6);
        assert_eq!((returns.longer(&[1, 2, 3, 4, 5], 0), returns.longer(&[1, 2, 3], 0)), (Some(6), Some(5)));
        assert_eq!((returns.longer(&[1, 2, 3, 4, 5], 4), returns.longer(&[1, 2], 0)), (None, None));
        returns.evicted(vec![7], 7, 4, 6);
        assert_eq!(returns.longer(&[1, 2, 3], 0), None, "seven tokens are more than six");
        assert_eq!((returns.stored(&[7]), returns.stored(&[7])), (Some(7), None));
        returns.evicted(vec![8; 9], 8, 4, 6);
        assert!(returns.gone.is_empty());
    }
}
