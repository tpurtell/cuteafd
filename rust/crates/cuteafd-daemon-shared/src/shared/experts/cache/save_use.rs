//! Saves the decode use of the experts for the next start (#1744, #1752, #1765).
//!
//! The Spark exchange worker counts, with `on` for the swaps and with `static` for this alone ([`FixedMapUse`]). A thread
//! of its own ([`UseWriter`]) looks at the counts once a minute, when the signal to stop arrives and when the engine ends,
//! adds them to what the server found at its start and writes the file. No step knows of it. The engine waits for it only
//! when it ends, and not for long.

use super::WaveRouteObserver;
use anyhow::Result;
use cuteafd_loader_placement::placement::{expert_cache::Fitq2PartialCacheAdmission, saved_use::SavedUse};
use std::{
    collections::BTreeMap,
    sync::{atomic::{AtomicU64, Ordering::{Acquire, Release}}, mpsc, Arc},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// What a crash loses at most.
const EVERY: Duration = Duration::from_secs(60);
/// Below the 30 s that a stopped container has to end.
const LAST_WAIT: Duration = Duration::from_secs(5);

/// Per layer the waves and each expert's appearances since the start.
pub(super) type Counts = Vec<(usize, u64, Vec<u64>)>;

/// Writes after each of `copies`, which come with their time, what came since the one before, on a thread of its own, and tells
/// in `saved_at` up to when the file has everything. `None` if there is no thread to be had: the server runs without saving
/// then. The receiver hears when the last copy is done.
fn spawn(
    mut saved: SavedUse,
    copies: impl Iterator<Item = (u64, Counts)> + Send + 'static,
    saved_at: Arc<AtomicU64>,
    mut write: impl FnMut(&mut SavedUse) -> Result<()> + Send + 'static,
) -> Option<mpsc::Receiver<()>> {
    let (end, ended) = mpsc::channel();
    let spawned = std::thread::Builder::new().name("expert-use".into()).spawn(move || {
        let mut before = BTreeMap::<usize, (u64, Vec<u64>)>::new();
        let mut failed = false;
        for (copied_at, counts) in copies {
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
            // Without a file nothing is saved, however often it is asked for.
            if !failed && saved.saved_at() > 0 { saved_at.store(copied_at, Release); }
        }
        let _ = end.send(());
    });
    spawned.map(|_| ended).inspect_err(|error| tracing::warn!("expert paging runs without saving its use: {error}")).ok()
}

/// Saves what an observer counts until it is dropped.
pub(super) struct UseWriter {
    /// Asks for a copy now; `true` for the last one.
    wake: mpsc::Sender<bool>,
    ended: mpsc::Receiver<()>,
    saved_at: Arc<AtomicU64>,
}

/// Has the writer save at once, from any thread.
pub(super) struct SaveNow {
    wake: mpsc::Sender<bool>,
    saved_at: Arc<AtomicU64>,
}

impl SaveNow {
    /// Whether the writer still runs. It saves on its own thread, and [`Self::saved_at_ms`] tells when it has.
    pub fn ask(&self) -> bool { self.wake.send(false).is_ok() }

    /// Up to when the file has all use, in milliseconds since 1970; `None` without a file: nothing was
    /// counted yet.
    pub fn saved_at_ms(&self) -> Option<u64> { Some(self.saved_at.load(Acquire)).filter(|&at| at > 0) }
}

impl UseWriter {
    /// `None` if there is no thread to be had: the server runs without saving then.
    pub fn start(saved: &SavedUse, observer: Arc<WaveRouteObserver>) -> Option<Self> {
        Self::start_with(saved, observer, EVERY, SavedUse::write)
    }

    fn start_with(
        saved: &SavedUse,
        observer: Arc<WaveRouteObserver>,
        every: Duration,
        write: impl FnMut(&mut SavedUse) -> Result<()> + Send + 'static,
    ) -> Option<Self> {
        let (wake, woken) = mpsc::channel();
        let mut last = false;
        let copies = std::iter::from_fn(move || {
            if last { return None; }
            last = woken.recv_timeout(every).unwrap_or_else(|error| error == mpsc::RecvTimeoutError::Disconnected);
            let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
            Some((now.as_millis() as u64, observer.counts()))
        });
        let saved_at = Arc::new(AtomicU64::new(saved.saved_at().saturating_mul(1000)));
        let ended = spawn(saved.clone(), copies, Arc::clone(&saved_at), write)?;
        let stop = wake.clone();
        cuteafd_bench::at_stop(move || { let _ = stop.send(false); });
        Some(Self { wake, ended, saved_at })
    }

    pub fn save_now(&self) -> SaveNow { SaveNow { wake: self.wake.clone(), saved_at: Arc::clone(&self.saved_at) } }

    fn finish_within(&self, wait: Duration) {
        let _ = self.wake.send(true);
        if self.ended.recv_timeout(wait) == Err(mpsc::RecvTimeoutError::Timeout) {
            tracing::warn!("expert paging ends without its last use: the file is still being written after {wait:?}");
        }
    }
}

impl Drop for UseWriter {
    fn drop(&mut self) { self.finish_within(LAST_WAIT); }
}

/// Counts and saves the decode use of a map that stays as it is (`static`). Nothing is decided by it and no step knows of
/// it; its owner only keeps it until the server ends.
pub struct FixedMapUse {
    observer: Arc<WaveRouteObserver>,
    _writer: UseWriter,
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
        Self::start_counting(saved, remote, experts, cache.rtx_world())
    }

    /// `layers` as in a partial cache: with `true` the card has every expert and no wave is split. `None` without such a
    /// wave or without a place to save.
    pub fn start(saved: Option<&Arc<SavedUse>>, layers: &BTreeMap<usize, (usize, bool)>, experts: usize) -> Option<Self> {
        let saved = saved?;
        let split: Vec<usize> = layers.iter().filter(|(_, (_, complete))| !complete).map(|(&layer, _)| layer).collect();
        Self::start_counting(saved, split, experts, 1)
    }

    fn start_counting(
        saved: &SavedUse,
        split: Vec<usize>,
        experts: usize,
        cards: usize,
    ) -> Option<Self> {
        if split.is_empty() { return None; }
        let observer = WaveRouteObserver::new(split, experts).and_then(|o| o.with_cards(cards))
            .inspect_err(|error| tracing::warn!("expert paging runs without saving its use: {error:#}")).ok()?;
        let observer = Arc::new(observer.counting_only());
        Some(Self { _writer: UseWriter::start(saved, Arc::clone(&observer))?, observer })
    }

    /// For the link to the Sparks, which counts.
    pub fn observer(&self) -> Arc<WaveRouteObserver> { Arc::clone(&self.observer) }
}

#[cfg(test)]
#[path = "save_use_tests.rs"]
mod tests;
