//! Saves the decode use of the experts for the next start (#1744).
//!
//! The step boundary only copies the counts of the swap policy, at most once a minute. A thread of its own adds them to
//! what the server found at its start and writes the file. The engine waits for it only when it ends, and not for long.

use super::policy::AdaptivePerLayerPolicy;
use anyhow::Result;
use cuteafd_loader_placement::placement::saved_use::SavedUse;
use std::{
    collections::BTreeMap,
    sync::{atomic::{AtomicBool, Ordering}, mpsc, Arc},
    time::Duration,
};

/// What a crash loses at most, in time spent stepping.
const EVERY_NS: u64 = 60_000_000_000;
/// Below the 30 s that a stopped container has to end.
const LAST_WAIT: Duration = Duration::from_secs(5);

/// Per layer the waves and each expert's appearances since the start.
type Counts = Vec<(usize, u64, Vec<u64>)>;

pub(super) struct UseWriter {
    counts: mpsc::Sender<Counts>,
    /// A write runs or waits; the next copy then has the counts of the one left out.
    busy: Arc<AtomicBool>,
    ended: mpsc::Receiver<()>,
    next_ns: u64,
}

impl UseWriter {
    /// `None` if there is no thread to be had: the server runs without saving then.
    pub fn start(saved: &SavedUse, now: u64) -> Option<Self> {
        Self::start_with(saved.clone(), now, SavedUse::write)
    }

    fn start_with(mut saved: SavedUse, now: u64, mut write: impl FnMut(&mut SavedUse) -> Result<()> + Send + 'static) -> Option<Self> {
        let (counts, arriving) = mpsc::channel::<Counts>();
        let (end, ended) = mpsc::channel();
        let busy = Arc::new(AtomicBool::new(false));
        let writing = busy.clone();
        let spawned = std::thread::Builder::new().name("expert-use".into()).spawn(move || {
            let mut before = BTreeMap::<usize, (u64, Vec<u64>)>::new();
            let mut failed = false;
            for counts in arriving {
                let mut news = false;
                for (layer, waves, uses) in counts {
                    let (old_waves, old) = before.entry(layer).or_insert_with(|| (0, vec![0; uses.len()]));
                    let added: Vec<u64> = uses.iter().zip(&*old).map(|(now, old)| now.saturating_sub(*old)).collect();
                    let new_waves = waves.saturating_sub(*old_waves);
                    news |= new_waves > 0;
                    saved.add(layer, new_waves, &added);
                    (*old_waves, *old) = (waves, uses);
                }
                // A server that decoded nothing leaves the file alone. After a failure the sum still has to be written.
                if news || failed {
                    let result = write(&mut saved);
                    if let (Err(error), false) = (&result, failed) {
                        tracing::warn!("expert paging can't save its use and keeps trying: {error:#}");
                    }
                    failed = result.is_err();
                }
                writing.store(false, Ordering::Release);
            }
            let _ = end.send(());
        });
        match spawned {
            Ok(_) => Some(Self { counts, busy, ended, next_ns: now.saturating_add(EVERY_NS) }),
            Err(error) => {
                tracing::warn!("expert paging runs without saving its use: {error}");
                None
            }
        }
    }

    /// At the step boundary: copies the counts if the time has come and the writer is free.
    pub fn tick(&mut self, now: u64, policy: &AdaptivePerLayerPolicy) {
        if now < self.next_ns || self.busy.swap(true, Ordering::Acquire) { return; }
        self.next_ns = now.saturating_add(EVERY_NS);
        let _ = self.counts.send(policy.counts());
    }

    /// The counts up to the end, and the one wait for the file.
    pub fn finish(self, policy: &AdaptivePerLayerPolicy) { self.finish_within(policy.counts(), LAST_WAIT); }

    fn finish_within(self, counts: Counts, wait: Duration) {
        let _ = self.counts.send(counts);
        drop(self.counts);
        if self.ended.recv_timeout(wait) == Err(mpsc::RecvTimeoutError::Timeout) {
            tracing::warn!("expert paging ends without its last minute of use: the file is still being written after {wait:?}");
        }
    }
}

#[cfg(test)]
#[path = "save_use_tests.rs"]
mod tests;
