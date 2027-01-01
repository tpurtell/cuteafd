//! Saves the decode use of the experts for the next start (#1744, #1752).
//!
//! With `on` the step boundary copies the counts of the swap policy, at most once a minute ([`UseWriter`]). With `static`
//! nothing runs at the step boundary: the Spark exchange worker counts, and the thread that writes looks at the counts
//! once a minute ([`FixedMapUse`]). Either way a thread of its own adds them to what the server found at its start and
//! writes the file. The engine waits for it only when it ends, and not for long.

use super::{policy::AdaptivePerLayerPolicy, WaveRouteObserver};
use anyhow::Result;
use cuteafd_loader_placement::placement::{expert_cache::Fitq2PartialCacheAdmission, saved_use::SavedUse};
use std::{
    collections::BTreeMap,
    sync::{atomic::{AtomicBool, Ordering}, mpsc, Arc},
    time::Duration,
};

/// What a crash loses at most, with `on` in time spent stepping.
const EVERY_NS: u64 = 60_000_000_000;
/// Below the 30 s that a stopped container has to end.
const LAST_WAIT: Duration = Duration::from_secs(5);

/// Per layer the waves and each expert's appearances since the start.
pub(super) type Counts = Vec<(usize, u64, Vec<u64>)>;

/// Writes after each of `copies` what came since the one before, on a thread of its own. `None` if there is none to be
/// had: the server runs without saving then. The receiver hears when the last copy is done.
fn spawn(
    mut saved: SavedUse,
    copies: impl Iterator<Item = Counts> + Send + 'static,
    mut write: impl FnMut(&mut SavedUse) -> Result<()> + Send + 'static,
    done: impl Fn() + Send + 'static,
) -> Option<mpsc::Receiver<()>> {
    let (end, ended) = mpsc::channel();
    let spawned = std::thread::Builder::new().name("expert-use".into()).spawn(move || {
        let mut before = BTreeMap::<usize, (u64, Vec<u64>)>::new();
        let mut failed = false;
        for counts in copies {
            let mut news = false;
            for (layer, waves, uses) in counts {
                let (old_waves, old) = before.entry(layer).or_insert_with(|| (0, vec![0; uses.len()]));
                let new_waves = waves.saturating_sub(*old_waves);
                // A copy can have experts of a wave that it doesn't count yet. They stay for the copy that has the wave.
                if new_waves == 0 { continue; }
                let added: Vec<u64> = uses.iter().zip(&*old).map(|(now, old)| now.saturating_sub(*old).min(new_waves)).collect();
                old.iter_mut().zip(&added).for_each(|(old, added)| *old += added);
                *old_waves = waves;
                saved.add(layer, new_waves, &added);
                news = true;
            }
            // A server that decoded nothing leaves the file alone. After a failure the sum still has to be written.
            if news || failed {
                let result = write(&mut saved);
                if let (Err(error), false) = (&result, failed) {
                    tracing::warn!("expert paging can't save its use and keeps trying: {error:#}");
                }
                failed = result.is_err();
            }
            done();
        }
        let _ = end.send(());
    });
    spawned.map(|_| ended).inspect_err(|error| tracing::warn!("expert paging runs without saving its use: {error}")).ok()
}

/// The one wait for the file, when the server ends.
fn wait_for_last(ended: &mpsc::Receiver<()>, wait: Duration) {
    if ended.recv_timeout(wait) == Err(mpsc::RecvTimeoutError::Timeout) {
        tracing::warn!("expert paging ends without its last minute of use: the file is still being written after {wait:?}");
    }
}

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

    fn start_with(saved: SavedUse, now: u64, write: impl FnMut(&mut SavedUse) -> Result<()> + Send + 'static) -> Option<Self> {
        let (counts, arriving) = mpsc::channel::<Counts>();
        let busy = Arc::new(AtomicBool::new(false));
        let writing = busy.clone();
        let ended = spawn(saved, arriving.into_iter(), write, move || writing.store(false, Ordering::Release))?;
        Some(Self { counts, busy, ended, next_ns: now.saturating_add(EVERY_NS) })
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
        wait_for_last(&self.ended, wait);
    }
}

/// Counts and saves the decode use of a map that stays as it is (`static`). Nothing is decided by it and no step knows of
/// it; its owner only keeps it until the server ends.
pub struct FixedMapUse {
    observer: Arc<WaveRouteObserver>,
    /// Dropped, it asks the thread for the last copy.
    running: Option<mpsc::Sender<()>>,
    ended: mpsc::Receiver<()>,
}

impl FixedMapUse {
    /// A paired map has a single exchange and file. Include even the remote layers that
    /// won no slots this time, so new demand there is visible at the next admission.
    pub fn start_for_cache(
        cache: &Fitq2PartialCacheAdmission,
        layers: &BTreeMap<usize, (usize, bool)>,
        experts: usize,
    ) -> Option<Self> {
        if cache.rtx_world() != 2 || cache.plan.boundary != cuteafd_core::expert_cache::ExpertSwapBoundary::Static {
            return Self::start(cache.saved_use.as_ref(), layers, experts);
        }
        let saved = cache.saved_use.as_deref()?;
        let remote = cache.plan.layers.iter().filter(|l| l.spark_backed && !l.skip_spark_wave)
            .map(|l| l.layer_id).collect();
        Self::start_counting(saved, remote, experts, cache.rtx_world(), Duration::from_nanos(EVERY_NS), SavedUse::write)
    }

    /// `layers` as in a partial cache: with `true` the card has every expert and no wave is split. `None` without such a
    /// wave or without a place to save.
    pub fn start(saved: Option<&Arc<SavedUse>>, layers: &BTreeMap<usize, (usize, bool)>, experts: usize) -> Option<Self> {
        Self::start_with(saved?, layers, experts, Duration::from_nanos(EVERY_NS), SavedUse::write)
    }

    fn start_with(
        saved: &SavedUse,
        layers: &BTreeMap<usize, (usize, bool)>,
        experts: usize,
        every: Duration,
        write: impl FnMut(&mut SavedUse) -> Result<()> + Send + 'static,
    ) -> Option<Self> {
        let split: Vec<usize> = layers.iter().filter(|(_, (_, complete))| !complete).map(|(&layer, _)| layer).collect();
        Self::start_counting(saved, split, experts, 1, every, write)
    }

    fn start_counting(
        saved: &SavedUse,
        split: Vec<usize>,
        experts: usize,
        cards: usize,
        every: Duration,
        write: impl FnMut(&mut SavedUse) -> Result<()> + Send + 'static,
    ) -> Option<Self> {
        if split.is_empty() { return None; }
        let observer = WaveRouteObserver::new(split, experts).and_then(|o| o.with_cards(cards))
            .inspect_err(|error| tracing::warn!("expert paging runs without saving its use: {error:#}")).ok()?;
        let observer = Arc::new(observer.counting_only());
        let (running, asked) = mpsc::channel::<()>();
        let (counted, mut last) = (observer.clone(), false);
        let copies = std::iter::from_fn(move || {
            if last { return None; }
            last = asked.recv_timeout(every) != Err(mpsc::RecvTimeoutError::Timeout);
            Some(counted.counts())
        });
        let ended = spawn(saved.clone(), copies, write, || ())?;
        Some(Self { observer, running: Some(running), ended })
    }

    /// For the link to the Sparks, which counts.
    pub fn observer(&self) -> Arc<WaveRouteObserver> { Arc::clone(&self.observer) }

    fn finish_within(&mut self, wait: Duration) {
        self.running = None;
        wait_for_last(&self.ended, wait);
    }
}

impl Drop for FixedMapUse {
    fn drop(&mut self) { self.finish_within(LAST_WAIT); }
}

#[cfg(test)]
#[path = "save_use_tests.rs"]
mod tests;
