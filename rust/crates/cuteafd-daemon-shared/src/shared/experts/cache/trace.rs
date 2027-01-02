//! Diagnostic trace of expert paging (`CUTEAFD_EXPERT_SWAP_TRACE=path`, #1648). Off by default.
//!
//! JSON lines, times in nanoseconds of the process clock ([`now_ns`]) unless a name says otherwise:
//! - `swap`: one committed swap, from its order to its publication, and its bytes.
//! - `value`: what a swap was worth, once it matured: appearances of the promoted against the evicted expert. Its time is the
//!   policy's, which stands still while no request is served ([`ServedNs`](super::ServedNs)).
//! - `step`, `tick`: host cost at the step boundary.
//! - `waves`: a block of consecutive masked waves (`static` and `on`), with the time on the card at which
//!   the staged copies, the card's own part of the layer and the wait for the Sparks ended, and what the balancing
//!   loop was told of it (`on`; empty if it wasn't told yet).
//! - `pull_reads`: every completed data read. A split piece has bytes < piece_bytes, including the
//!   resumed tail. Elapsed time runs from the final pre-submit check through observing completion,
//!   including host delays. posts_after is sampled with that completion time. The scheduler uses
//!   the earlier pass-start view for its own late counts, so a racing post may appear only here.
//!   Pressure at grant is 0 dedicated, 1 shared active, 2 congested. Only budgeted reads are traced.
//!   Join waves with posts_before < wave <= posts_after. Idle starts count separately.
//! - `pull_replies`: while expert pull is attached, every landing in dispatch order, including prefill,
//!   with the worker's time spent posting and then waiting for replies. Layer is present for masked
//!   decode. Worker resets can leave holes in wave numbers. Count reply records, one per landed wave.
//! - `usage`: per layer, how many waves each expert appeared in since the start.
//! - `pull`: every second while experts are pulled, the transport's counters since the start and what it expects of gaps,
//!   pieces and round trips.
//! - `mode`, `map`: the control file's mode and the resident experts at that moment.
//!
//! With the trace on, the first word of `path.mode` steers the swaps of a running server, so that several arms run on
//! one residency: `run` (default), `hold` (no new pulls), `freeze` (no work at the boundary at all) and
//! `pull` (pulls and repacks run, nothing is published). `run` and `pull` take a rate as a second word (swaps/s).
use crate::shared::experts::pull::now_ns;
use crate::shared::speculation_trace::Trace;
use anyhow::Result;
use super::finish::{Finished, Told};
use cuteafd_core::expert_balance::Finish;
use cuteafd_ffi::NativeLibrary;
use cuteafd_transport::ExpertProtocolV2RouteEntry;
use serde_json::json;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::*};
use std::sync::{Mutex, OnceLock};

pub const ENV: &str = "CUTEAFD_EXPERT_SWAP_TRACE";
/// Of every `PERIOD` masked waves the first `BLOCK` are timed on the card: more than one step of any family.
const BLOCK: usize = 128;
const PERIOD: u64 = 512;
const STAMPS: usize = 2 * PERIOD as usize;
const USAGE_EVERY_NS: u64 = 10_000_000_000;
const MODE_EVERY_NS: u64 = 100_000_000;

/// The worker's half of one wave.
#[derive(Default)]
struct WaveStamp {
    sequence: AtomicU32, layer: AtomicU32, rows: AtomicU32, hot: AtomicU32, cold: AtomicU32, distinct_hot: AtomicU32,
    distinct_cold: AtomicU32, staged_ns: AtomicU64, posted_ns: AtomicU64, landed_ns: AtomicU64,
    /// The distinct experts, one bit each: on the card, then on the Sparks.
    sets: [[AtomicU64; 16]; 2],
    /// What the balancing loop was told (`on` only), to be held against the card's own clock.
    finish: Mutex<Option<(Finish, Told)>>,
}
#[derive(Default)]
struct Usage { layers: BTreeMap<u32, Vec<u64>>, written_ns: u64 }

pub struct SwapTrace { out: Trace, mode_path: PathBuf, waves: Vec<WaveStamp>, usage: Mutex<Usage> }

/// One producer-local block per worker. Only the writer thread builds JSON.
pub struct Timing<T: serde::Serialize + Send + 'static> {
    out: Trace,
    kind: &'static str,
    columns: &'static [&'static str],
    rows: Vec<T>,
}
impl<T: serde::Serialize + Send + 'static> Timing<T> {
    fn new(out: &Trace, kind: &'static str, columns: &'static [&'static str]) -> Self {
        Self { out: out.clone(), kind, columns, rows: Vec::with_capacity(BLOCK) }
    }
    pub(crate) fn push(&mut self, row: T) {
        self.rows.push(row);
        if self.rows.len() == BLOCK { self.flush(); self.rows = Vec::with_capacity(BLOCK); }
    }
    fn flush(&mut self) {
        if self.rows.is_empty() { return; }
        let (kind, columns, rows) = (self.kind, self.columns, std::mem::take(&mut self.rows));
        if let Err(error) = self.out.defer(move || Ok(json!({"type": kind, "columns": columns, "rows": rows}))) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(%error, "expert pull timing write failed"));
        }
    }
}
impl<T: serde::Serialize + Send + 'static> Drop for Timing<T> {
    fn drop(&mut self) { self.flush(); }
}

pub type Reads = Timing<(u64, u64, usize, usize, usize, usize, bool, u64, u64, u8)>;
pub(crate) type Replies = Timing<(u64, u64, u32, Option<u32>, usize, u64, u64)>;

/// The process's trace; `None` while it is off.
pub fn get() -> Option<&'static SwapTrace> {
    static TRACE: OnceLock<Option<SwapTrace>> = OnceLock::new();
    TRACE.get_or_init(|| {
        let path = std::env::var(ENV).ok().filter(|path| !path.is_empty())?;
        match SwapTrace::open(Path::new(&path)) {
            Ok(trace) => { tracing::warn!(path, "expert swap trace is on (diagnostic)"); Some(trace) }
            Err(error) => { tracing::error!(%error, path, "{ENV}: the trace cannot be written; it stays off"); None }
        }
    }).as_ref()
}

/// A set of experts as one hexadecimal number, bit `n` for expert `n`.
fn experts(set: &[AtomicU64; 16]) -> String {
    let text: String = set.iter().rev().map(|word| format!("{:016x}", word.load(Relaxed))).collect();
    text.trim_start_matches('0').to_owned()
}

fn unix_s() -> f64 { std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64()) }

impl SwapTrace {
    pub(crate) fn open(path: &Path) -> std::io::Result<Self> {
        let mut mode_path = path.as_os_str().to_owned();
        mode_path.push(".mode");
        Ok(Self { out: Trace::open_path(path)?, mode_path: mode_path.into(),
            waves: (0..STAMPS).map(|_| WaveStamp::default()).collect(), usage: Mutex::default() })
    }

    pub(crate) fn reads(&self) -> Reads {
        Timing::new(&self.out, "pull_reads", &["started_ns", "elapsed_ns", "rank", "piece_bytes", "offset", "bytes", "in_gap", "posts_before", "posts_after", "pressure"])
    }
    pub(crate) fn replies(&self) -> Replies {
        Timing::new(&self.out, "pull_replies", &["landed_ns", "wave", "sequence", "layer", "rows", "post_ns", "reply_ns"])
    }

    pub fn write(&self, record: serde_json::Value) {
        if let Err(error) = self.out.write(record) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(%error, "expert swap trace write failed"));
        }
    }

    /// The exchange worker posted a masked wave whose staging it saw complete at `staged_ns`.
    pub fn posted(&self, sequence: u32, layer: u32, topk: usize, routes: &[ExpertProtocolV2RouteEntry], masks: &[u32], staged_ns: u64) {
        let now = now_ns();
        let (mut cold, mut seen) = (0u32, [[0u64; 16]; 2]);
        let mut usage = self.usage.lock().unwrap_or_else(|p| p.into_inner());
        for (row, &mask) in masks.iter().enumerate() {
            for (k, route) in routes.iter().skip(row * topk).take(topk).enumerate() {
                let (expert, side) = (route.expert_id as usize, (mask >> k & 1) as usize);
                cold += side as u32;
                if expert < 1024 { seen[side][expert / 64] |= 1 << (expert % 64); }
            }
        }
        let counts = usage.layers.entry(layer).or_default();
        for (word, bits) in seen[0].iter().zip(&seen[1]).map(|(hot, cold)| hot | cold).enumerate() {
            let mut bits = bits;
            while bits != 0 {
                let expert = word * 64 + bits.trailing_zeros() as usize;
                if counts.len() <= expert { counts.resize(expert + 1, 0); }
                counts[expert] += 1;
                bits &= bits - 1;
            }
        }
        if now.saturating_sub(usage.written_ns) >= USAGE_EVERY_NS {
            usage.written_ns = now;
            self.write(json!({"type": "usage", "ns": now, "unix_s": unix_s(), "layers": usage.layers}));
        }
        drop(usage);
        let [hot_distinct, cold_distinct] = seen.map(|words| words.iter().map(|w| w.count_ones()).sum::<u32>());
        let stamp = &self.waves[sequence as usize % STAMPS];
        for (field, value) in [(&stamp.layer, layer), (&stamp.rows, masks.len() as u32), (&stamp.cold, cold),
            (&stamp.hot, (masks.len() * topk) as u32 - cold), (&stamp.distinct_hot, hot_distinct), (&stamp.distinct_cold, cold_distinct)] {
            field.store(value, Relaxed);
        }
        for (set, words) in stamp.sets.iter().zip(&seen) {
            for (word, bits) in set.iter().zip(words) { word.store(*bits, Relaxed); }
        }
        stamp.staged_ns.store(staged_ns, Relaxed);
        stamp.posted_ns.store(now, Relaxed);
        stamp.landed_ns.store(0, Relaxed);
        *stamp.finish.lock().unwrap_or_else(|p| p.into_inner()) = None;
        stamp.sequence.store(sequence, Release);
    }

    /// The last Spark's rows of a wave arrived. Waves that were not masked keep no stamp.
    pub fn landed(&self, sequence: u32) {
        let stamp = &self.waves[sequence as usize % STAMPS];
        if stamp.sequence.load(Relaxed) == sequence { stamp.landed_ns.store(now_ns(), Release); }
    }

    pub fn finished(&self, closed: &Finished) {
        let stamp = &self.waves[closed.sequence as usize % STAMPS];
        if stamp.sequence.load(Relaxed) == closed.sequence {
            *stamp.finish.lock().unwrap_or_else(|p| p.into_inner()) = Some((closed.wave.finish, closed.told));
        }
    }

    /// The control file's words when they changed since `last`.
    fn mode(&self, last: &str) -> Option<String> {
        let text = std::fs::read_to_string(&self.mode_path).unwrap_or_default();
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        let text = if text.is_empty() { "run".to_owned() } else { text };
        (text != last).then_some(text)
    }
}

/// How the trace steers the swaps ([module docs](self)). The default is what serving does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Controls {
    /// New pulls are ordered.
    pub order: bool,
    /// Finished repacks are published.
    pub publish: bool,
    /// No work at the boundary once nothing is in flight.
    pub freeze: bool,
    /// Shortest time between two orders.
    pub interval_ns: u64,
}
impl Default for Controls {
    fn default() -> Self { Self { order: true, publish: true, freeze: false, interval_ns: 0 } }
}
impl Controls {
    pub fn parse(text: &str) -> Option<Self> {
        let mut words = text.split_whitespace();
        let base = match words.next()? {
            "run" => Self::default(),
            "hold" => Self { order: false, ..Self::default() },
            "freeze" => Self { order: false, freeze: true, ..Self::default() },
            "pull" => Self { publish: false, ..Self::default() },
            _ => return None,
        };
        let interval_ns = match words.next() {
            None => 0,
            Some(rate) => (1e9 / rate.parse::<f64>().ok().filter(|rate| *rate > 0.0 && base.order)?) as u64,
        };
        words.next().is_none().then_some(Self { interval_ns, ..base })
    }
    /// When the next swap may be ordered, after one at `now` that was allowed from `due` on. An order less than
    /// one interval late keeps the rate; a longer pause is not made up for.
    pub fn next_order(&self, due: Option<u64>, now: u64) -> u64 {
        let from = due.filter(|due| now.saturating_sub(*due) < self.interval_ns).unwrap_or(now);
        from.saturating_add(self.interval_ns)
    }
}

/// Reads the control file every [`MODE_EVERY_NS`].
pub struct ModeFile { trace: &'static SwapTrace, last: String, next_ns: u64 }
impl ModeFile {
    pub fn new(trace: &'static SwapTrace) -> Self { Self { trace, last: "run".into(), next_ns: 0 } }
    /// The new controls when the mode changed; an unknown mode is logged and changes nothing.
    pub fn poll(&mut self, now: u64) -> Option<Controls> {
        if now < self.next_ns { return None; }
        self.next_ns = now + MODE_EVERY_NS;
        self.last = self.trace.mode(&self.last)?;
        let controls = Controls::parse(&self.last);
        self.trace.write(json!({"type": "mode", "ns": now, "unix_s": unix_s(), "mode": self.last, "known": controls.is_some()}));
        if controls.is_none() { tracing::warn!(mode = self.last, "expert swap trace: unknown mode"); }
        controls
    }
}

/// The card's timing events as [`WaveClock`] uses them, so that it runs without a card in tests. Private: only the
/// clock calls it, with events it created on `device_id` and has not destroyed, and with streams on `device_id`.
trait CardEvents {
    fn create(&self, device_id: i32) -> Result<*mut c_void>;
    fn record(&self, device_id: i32, event: *mut c_void, stream: *mut c_void) -> Result<()>;
    fn done(&self, device_id: i32, event: *mut c_void) -> bool;
    fn elapsed_us(&self, device_id: i32, from: *mut c_void, to: *mut c_void) -> Option<f64>;
    fn destroy(&self, device_id: i32, event: *mut c_void);
}
impl CardEvents for NativeLibrary {
    fn create(&self, device_id: i32) -> Result<*mut c_void> {
        crate::shared::memory::device::Device { library: self, id: device_id }
            .run(|| self.cuda_event_create())
    }
    fn record(&self, device_id: i32, event: *mut c_void, stream: *mut c_void) -> Result<()> {
        crate::shared::memory::device::Device { library: self, id: device_id }
            // SAFETY: a live event created on `device_id` and a live stream on `device_id`.
            .run(|| unsafe { self.cuda_event_record(event, stream) })
    }
    fn done(&self, device_id: i32, event: *mut c_void) -> bool {
        crate::shared::memory::device::Device { library: self, id: device_id }
            // SAFETY: a live event created on `device_id`.
            .run(|| unsafe { self.cuda_event_query(event) })
            .unwrap_or(false)
    }
    fn elapsed_us(&self, device_id: i32, from: *mut c_void, to: *mut c_void) -> Option<f64> {
        crate::shared::memory::device::Device { library: self, id: device_id }
            // SAFETY: live events created on the same `device_id`; unrecorded or incomplete events error.
            .run(|| unsafe { self.cuda_event_elapsed_ms(from, to) })
            .ok()
            .map(|ms| f64::from(ms) * 1e3)
    }
    fn destroy(&self, device_id: i32, event: *mut c_void) {
        // SAFETY: created on `device_id` by the clock and destroyed once; CUDA completes release itself.
        let _ = crate::shared::memory::device::Device { library: self, id: device_id }
            .run(|| unsafe { self.cuda_event_destroy(event) });
    }
}

/// One wave entry inside a [`WaveClock`] timing block (`sequence`, `staged_recorded`, `landed`).
#[derive(Debug, Clone, Copy)]
struct ClockWave {
    sequence: u32,
    staged_recorded: bool,
    landed: bool,
}

/// Device-local CUDA timing events of one block of masked waves on one card (`device_id`): up to three
/// events per wave (`staged`, `waiting`, `waited`), strictly on `device_id` with ZERO cross-device
/// `cudaEventRecord` or `cudaEventElapsedTime` calls (Review `#6124` BLOCKER #1b).
///
/// When a 2× RTX wave stages on a peer card (`stream_device != device_id`), `staged_on_device`
/// tracks the wave without recording a cross-device event (`card_staged_us` emits `null`), while
/// `waiting_on_device` and `waited_on_device` still record device-local timings on `device_id`.
pub struct WaveClock<'a> {
    events_of: &'a dyn CardEvents,
    device_id: i32,
    trace: &'static SwapTrace,
    events: Vec<*mut c_void>,
    block: Vec<ClockWave>,
    seen: u64,
}

impl<'a> WaveClock<'a> {
    pub fn new(library: &'a NativeLibrary, trace: &'static SwapTrace) -> Result<Self> {
        let device_id = library.cuda_get_device()?;
        Self::new_on_device(library, device_id, trace)
    }

    pub fn new_on_device(library: &'a NativeLibrary, device_id: i32, trace: &'static SwapTrace) -> Result<Self> {
        Self::with_events(library, device_id, trace)
    }

    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    fn with_events(events_of: &'a dyn CardEvents, device_id: i32, trace: &'static SwapTrace) -> Result<Self> {
        let mut clock = Self {
            events_of,
            device_id,
            trace,
            events: Vec::with_capacity(3 * BLOCK),
            block: Vec::with_capacity(BLOCK),
            seen: 0,
        };
        for _ in 0..3 * BLOCK {
            clock.events.push(events_of.create(device_id)?);
        }
        Ok(clock)
    }

    fn mark(&self, wave: usize, point: usize, stream: *mut c_void) -> Result<()> {
        self.events_of.record(self.device_id, self.events[3 * wave + point], stream)
    }

    /// A masked wave's staging copies are queued on `stream` of [`Self::device_id`].
    ///
    /// # Safety
    /// `stream` is a live stream of [`Self::device_id`], as for [`Self::waiting`] and [`Self::waited`].
    pub unsafe fn staged(&mut self, sequence: u32, stream: *mut c_void) -> Result<()> {
        // SAFETY: forwarded caller contract (`stream` belongs to `self.device_id`).
        unsafe { self.staged_on_device(sequence, self.device_id, stream) }
    }

    /// A masked wave's staging copies are queued on `stream` belonging to `stream_device`.
    /// When `stream_device != self.device_id`, skips cross-device event recording cleanly so
    /// `waiting`/`waited` on `self.device_id` still record without cross-card CUDA UB.
    ///
    /// # Safety
    /// `stream` is a live stream of `stream_device`.
    pub unsafe fn staged_on_device(&mut self, sequence: u32, stream_device: i32, stream: *mut c_void) -> Result<()> {
        let at = self.seen % PERIOD;
        self.seen += 1;
        // Written as soon as the card is done with it: the writer may close before the clock is dropped.
        if at == 0 || at >= BLOCK as u64 && self.block_done() {
            self.flush();
        }
        if at < BLOCK as u64 {
            let staged_recorded = if stream_device == self.device_id {
                self.mark(self.block.len(), 0, stream)?;
                true
            } else {
                false
            };
            self.block.push(ClockWave {
                sequence,
                staged_recorded,
                landed: false,
            });
        }
        Ok(())
    }

    /// `stream` (on [`Self::device_id`]) is about to wait for the wave: the card's own part of the layer is queued.
    ///
    /// # Safety
    /// As [`Self::staged`].
    pub unsafe fn waiting(&mut self, sequence: u32, stream: *mut c_void) -> Result<()> {
        // SAFETY: forwarded caller contract (`stream` belongs to `self.device_id`).
        unsafe { self.waiting_on_device(sequence, self.device_id, stream) }
    }

    /// Device-checked [`Self::waiting`]: refuses recording onto a stream from a different device.
    ///
    /// # Safety
    /// `stream` is a live stream of `stream_device`.
    pub unsafe fn waiting_on_device(&mut self, sequence: u32, stream_device: i32, stream: *mut c_void) -> Result<()> {
        anyhow::ensure!(
            stream_device == self.device_id,
            "WaveClock::waiting_on_device stream device {stream_device} != clock device {}",
            self.device_id
        );
        let Some(wave) = self.block.iter().rposition(|wave| wave.sequence == sequence) else {
            return Ok(());
        };
        self.mark(wave, 1, stream)
    }

    /// The wait is queued on `stream` (on [`Self::device_id`]).
    ///
    /// # Safety
    /// As [`Self::staged`].
    pub unsafe fn waited(&mut self, sequence: u32, stream: *mut c_void) -> Result<()> {
        // SAFETY: forwarded caller contract (`stream` belongs to `self.device_id`).
        unsafe { self.waited_on_device(sequence, self.device_id, stream) }
    }

    /// Device-checked [`Self::waited`]: refuses recording onto a stream from a different device.
    ///
    /// # Safety
    /// `stream` is a live stream of `stream_device`.
    pub unsafe fn waited_on_device(&mut self, sequence: u32, stream_device: i32, stream: *mut c_void) -> Result<()> {
        anyhow::ensure!(
            stream_device == self.device_id,
            "WaveClock::waited_on_device stream device {stream_device} != clock device {}",
            self.device_id
        );
        let Some(wave) = self.block.iter().rposition(|wave| wave.sequence == sequence) else {
            return Ok(());
        };
        self.block[wave].landed = true;
        self.mark(wave, 2, stream)
    }

    fn block_done(&self) -> bool {
        self.block.last().is_some_and(|wave| wave.landed)
            && self.events_of.done(self.device_id, self.events[3 * self.block.len() - 1])
    }

    fn flush(&mut self) {
        let block = std::mem::take(&mut self.block);
        // Pick the earliest recorded event on `self.device_id` as the block's timing origin.
        // If wave 0 staged on a peer card (`!staged_recorded`), its `waiting` event (`3*w + 1`)
        // on `self.device_id` is the earliest device-local event.
        let origin = block.iter().enumerate().find_map(|(wave, entry)| {
            if entry.staged_recorded {
                Some(self.events[3 * wave])
            } else if entry.landed {
                Some(self.events[3 * wave + 1])
            } else {
                None
            }
        });
        let us = |event: usize| {
            origin.and_then(|o| self.events_of.elapsed_us(self.device_id, o, self.events[event]))
        };
        let done = |event: usize| self.events_of.done(self.device_id, self.events[event]);
        let rows: Vec<_> = block
            .iter()
            .enumerate()
            .filter(|(wave, entry)| entry.landed && done(3 * wave + 2))
            .filter_map(|(wave, entry)| {
                let sequence = entry.sequence;
                let stamp = &self.trace.waves[sequence as usize % STAMPS];
                if stamp.sequence.load(Acquire) != sequence {
                    return None;
                }
                let word = |field: &AtomicU32| field.load(Relaxed);
                let finish = match *stamp.finish.lock().unwrap_or_else(|p| p.into_inner()) {
                    None => json!([null, null, null]),
                    Some((Finish::Both { card_ns, spark_ns }, told)) => json!([told.name(), card_ns, spark_ns]),
                    Some((Finish::NoSparkRoute { card_ns }, _)) => json!(["no_spark_route", card_ns, null]),
                    Some((Finish::Missing, told)) => json!([told.name(), null, null]),
                };
                let staged_us = entry.staged_recorded.then(|| us(3 * wave)).flatten();
                Some(json!([
                    sequence,
                    word(&stamp.layer),
                    word(&stamp.rows),
                    word(&stamp.hot),
                    word(&stamp.cold),
                    word(&stamp.distinct_hot),
                    word(&stamp.distinct_cold),
                    stamp.staged_ns.load(Relaxed),
                    stamp.posted_ns.load(Relaxed),
                    stamp.landed_ns.load(Acquire),
                    staged_us,
                    us(3 * wave + 1),
                    us(3 * wave + 2),
                    experts(&stamp.sets[0]),
                    experts(&stamp.sets[1]),
                    finish[0],
                    finish[1],
                    finish[2]
                ]))
            })
            .collect();
        if !rows.is_empty() {
            self.trace.write(json!({
                "type": "waves",
                "columns": [
                    "sequence", "layer", "rows", "hot", "cold", "distinct_hot", "distinct_cold",
                    "staged_ns", "posted_ns", "landed_ns", "card_staged_us", "card_done_us", "card_go_us",
                    "hot_experts", "cold_experts", "finish", "finish_card_ns", "finish_spark_ns"
                ],
                "rows": rows
            }));
        }
        self.block = block;
        self.block.clear();
    }
}
impl Drop for WaveClock<'_> {
    fn drop(&mut self) {
        // The link's owner has drained its streams: the last block is complete.
        self.flush();
        for event in self.events.drain(..) {
            self.events_of.destroy(self.device_id, event);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::expert_balance::Observation;

    #[test]
    fn reply_batches_keep_the_last_short_block() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trace.jsonl");
        let trace = SwapTrace::open(&path).unwrap();
        let mut replies = trace.replies();
        for sequence in 1..=BLOCK as u32 + 1 {
            replies.push((100, u64::from(sequence) + 2, sequence, (sequence == 1).then_some(7), 8, 9, 12));
        }
        drop(replies);
        trace.out.close_for_test().unwrap();
        let blocks: Vec<serde_json::Value> = std::fs::read_to_string(path).unwrap().lines().map(|line| serde_json::from_str(line).unwrap()).collect();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0]["type"], "pull_replies");
        assert_eq!(blocks[0]["rows"].as_array().unwrap().len(), BLOCK);
        assert_eq!(blocks[0]["rows"][0], json!([100, 3, 1, 7, 8, 9, 12]));
        assert_eq!(blocks[1]["rows"], json!([[100, BLOCK + 3, BLOCK + 1, null, 8, 9, 12]]));
    }

    #[test]
    fn modes_parse_and_unknown_ones_are_refused() {
        assert_eq!(Controls::parse("run"), Some(Controls::default()));
        assert_eq!(Controls::parse("pull 50").map(|c| (c.publish, c.interval_ns)), Some((false, 20_000_000)));
        assert_eq!(Controls::parse("freeze").map(|c| (c.order, c.freeze)), Some((false, true)));
        for bad in ["", "stop", "run 0", "run x", "hold 5", "run 5 5"] { assert_eq!(Controls::parse(bad), None, "{bad}"); }
    }

    #[test]
    fn a_rate_holds_from_the_first_order_and_never_overflows() {
        const S: u64 = 1_000_000_000;
        let controls = Controls::parse("run 1").unwrap();
        assert_eq!(controls.next_order(None, 10 * S), 11 * S, "a second after the first order, whatever the clock says");
        assert_eq!(controls.next_order(Some(11 * S), 11 * S + S / 5), 12 * S, "a late order keeps the rate");
        assert_eq!(controls.next_order(Some(11 * S), 20 * S), 21 * S, "a pause is not made up for");
        let slow = Controls::parse("pull 1e-30").unwrap();
        assert_eq!(slow.next_order(None, 10 * S), u64::MAX);
        assert_eq!(slow.next_order(Some(u64::MAX), u64::MAX), u64::MAX);
        assert_eq!(Controls::default().next_order(None, 7), 7, "no rate, no wait");
    }

    /// SAFETY of the calls: the fake events never use the stream.
    fn mark<'a>(clock: &mut WaveClock<'a>, point: unsafe fn(&mut WaveClock<'a>, u32, *mut c_void) -> Result<()>, sequence: u32) {
        unsafe { point(clock, sequence, std::ptr::null_mut()) }.unwrap();
    }

    /// Events that are complete when recorded, one microsecond after the one before.
    /// Tracks each event's owning `device_id` and panics on any cross-device record/query/elapsed/destroy!
    #[derive(Default)]
    struct FakeEvents {
        at: std::cell::RefCell<BTreeMap<usize, u64>>,
        owners: std::cell::RefCell<BTreeMap<usize, i32>>,
        clock: std::cell::Cell<u64>,
        made: std::cell::Cell<usize>,
        open: std::cell::Cell<usize>,
    }
    impl CardEvents for FakeEvents {
        fn create(&self, device_id: i32) -> Result<*mut c_void> {
            self.made.set(self.made.get() + 1);
            self.open.set(self.open.get() + 1);
            let id = self.made.get();
            self.owners.borrow_mut().insert(id, device_id);
            Ok(id as *mut c_void)
        }
        fn record(&self, device_id: i32, event: *mut c_void, _: *mut c_void) -> Result<()> {
            let owner = self.owners.borrow().get(&(event as usize)).copied();
            assert_eq!(owner, Some(device_id), "cross-device event record");
            self.clock.set(self.clock.get() + 1);
            self.at.borrow_mut().insert(event as usize, self.clock.get());
            Ok(())
        }
        fn done(&self, device_id: i32, event: *mut c_void) -> bool {
            let owner = self.owners.borrow().get(&(event as usize)).copied();
            assert_eq!(owner, Some(device_id), "cross-device event query");
            self.at.borrow().contains_key(&(event as usize))
        }
        fn elapsed_us(&self, device_id: i32, from: *mut c_void, to: *mut c_void) -> Option<f64> {
            let owners = self.owners.borrow();
            assert_eq!(owners.get(&(from as usize)).copied(), Some(device_id), "cross-device elapsed(from)");
            assert_eq!(owners.get(&(to as usize)).copied(), Some(device_id), "cross-device elapsed(to)");
            let at = self.at.borrow();
            Some(at.get(&(to as usize))?.abs_diff(*at.get(&(from as usize))?) as f64)
        }
        fn destroy(&self, device_id: i32, event: *mut c_void) {
            let owner = self.owners.borrow_mut().remove(&(event as usize));
            assert_eq!(owner, Some(device_id), "cross-device event destroy");
            self.open.set(self.open.get() - 1);
        }
    }

    #[test]
    fn a_run_shorter_than_one_period_keeps_its_wave_times() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trace.jsonl");
        let trace: &'static SwapTrace = Box::leak(Box::new(SwapTrace::open(&path).unwrap()));
        let events = FakeEvents::default();
        let mut clock = WaveClock::with_events(&events, 0, trace).unwrap();
        for sequence in 1..=3 {
            let route = ExpertProtocolV2RouteEntry { row_index: 0, expert_id: 3, gate_weight: 1.0 };
            mark(&mut clock, WaveClock::staged, sequence);
            trace.posted(sequence, 7, 1, &[route], &[0], 5);
            if sequence < 3 {
                mark(&mut clock, WaveClock::waiting, sequence);
                mark(&mut clock, WaveClock::waited, sequence);
                trace.landed(sequence);
                let wave = Observation { layer: 0, rows: 1, card_experts: 1, spark_experts: 1, finish: Finish::Both { card_ns: 8, spark_ns: 9 } };
                if sequence == 2 { trace.finished(&Finished { now_ns: 1, sequence, wave, told: Told::Bounded }); }
            }
        }
        drop(clock);
        assert_eq!(events.open.get(), 0, "every event is destroyed");
        trace.out.close_for_test().unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let waves: Vec<serde_json::Value> = text.lines().map(|line| serde_json::from_str(line).unwrap())
            .filter(|record: &serde_json::Value| record["type"] == "waves").collect();
        assert_eq!(waves.len(), 1);
        let rows = waves[0]["rows"].as_array().unwrap();
        assert_eq!(rows.iter().map(|row| row[0].as_u64().unwrap()).collect::<Vec<_>>(), [1, 2], "the open wave is left out");
        assert_eq!(rows[1].as_array().unwrap()[10..13], [json!(3.0), json!(4.0), json!(5.0)]);
        assert_eq!(rows[0].as_array().unwrap()[15..], [json!(null), json!(null), json!(null)]);
        assert_eq!(rows[1].as_array().unwrap()[15..], [json!("bounded"), json!(8), json!(9)]);
    }

    #[test]
    fn a_full_block_is_written_once_the_card_is_done_with_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trace.jsonl");
        let trace: &'static SwapTrace = Box::leak(Box::new(SwapTrace::open(&path).unwrap()));
        let events = FakeEvents::default();
        let mut clock = WaveClock::with_events(&events, 0, trace).unwrap();
        for sequence in 1..=BLOCK as u32 + 1 {
            mark(&mut clock, WaveClock::staged, sequence);
            trace.posted(sequence, 7, 1, &[ExpertProtocolV2RouteEntry { row_index: 0, expert_id: 3, gate_weight: 1.0 }], &[0], 5);
            mark(&mut clock, WaveClock::waiting, sequence);
            mark(&mut clock, WaveClock::waited, sequence);
            trace.landed(sequence);
        }
        assert!(clock.block.is_empty(), "written at the first wave after it, not one period later");
        trace.out.close_for_test().unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        let waves: Vec<serde_json::Value> = text.lines().map(|line| serde_json::from_str(line).unwrap())
            .filter(|record: &serde_json::Value| record["type"] == "waves").collect();
        assert_eq!(waves.iter().map(|record| record["rows"].as_array().unwrap().len()).collect::<Vec<_>>(), [BLOCK]);
    }

    #[test]
    fn a_posted_wave_is_counted_per_side_and_its_mode_file_is_read_once_per_change() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trace.jsonl");
        let trace: &'static SwapTrace = Box::leak(Box::new(SwapTrace::open(&path).unwrap()));
        let route = |expert_id| ExpertProtocolV2RouteEntry { row_index: 0, expert_id, gate_weight: 0.5 };
        // Expert 2 is on the card in both rows, 7 and 9 are not.
        trace.posted(5, 3, 2, &[route(2), route(7), route(2), route(9)], &[0b10, 0b10], 1);
        trace.landed(5);
        trace.landed(6);
        let stamp = &trace.waves[5];
        let word = |field: &AtomicU32| field.load(Relaxed);
        assert_eq!((word(&stamp.hot), word(&stamp.cold), word(&stamp.distinct_hot), word(&stamp.distinct_cold)), (2, 2, 1, 2));
        assert_eq!((experts(&stamp.sets[0]), experts(&stamp.sets[1])), ("4".into(), "280".into()));
        assert!(stamp.landed_ns.load(Relaxed) >= stamp.posted_ns.load(Relaxed));
        assert_eq!(trace.waves[6].landed_ns.load(Relaxed), 0);
        assert_eq!(trace.usage.lock().unwrap().layers[&3], [0, 0, 1, 0, 0, 0, 0, 1, 0, 1]);

        let mut mode = ModeFile::new(trace);
        assert_eq!(mode.poll(0), None);
        std::fs::write(dir.path().join("trace.jsonl.mode"), "hold\n").unwrap();
        assert_eq!(mode.poll(MODE_EVERY_NS / 2), None, "not before the next look");
        assert_eq!(mode.poll(MODE_EVERY_NS), Controls::parse("hold"));
        assert_eq!(mode.poll(2 * MODE_EVERY_NS), None);
    }

    #[test]
    fn wave_clock_is_strictly_device_local_and_skips_cross_device_staged_events() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trace.jsonl");
        let trace: &'static SwapTrace = Box::leak(Box::new(SwapTrace::open(&path).unwrap()));
        let events = FakeEvents::default();
        // Landing GPU 1 (as on 2x RTX V4.1): layers 0..19 stage on GPU 0, layers 20..39 stage on GPU 1.
        let mut clock = WaveClock::with_events(&events, 1, trace).unwrap();
        assert_eq!(clock.device_id(), 1);
        let make_route = || ExpertProtocolV2RouteEntry {
            row_index: 0,
            expert_id: 3,
            gate_weight: 1.0,
        };

        // Wave 1: staged on GPU 0 (cross-device -> skipped without touching CUDA events),
        // waited on GPU 1 (same device -> recorded on GPU 1).
        unsafe {
            clock.staged_on_device(1, 0, std::ptr::null_mut()).unwrap();
            trace.posted(1, 5, 1, &[make_route()], &[0], 1);
            // Wrong-device waiting/waited must fail closed rather than recording cross-device!
            assert!(clock.waiting_on_device(1, 0, std::ptr::null_mut()).is_err());
            assert!(clock.waited_on_device(1, 0, std::ptr::null_mut()).is_err());
            clock.waiting_on_device(1, 1, std::ptr::null_mut()).unwrap();
            clock.waited_on_device(1, 1, std::ptr::null_mut()).unwrap();
            trace.landed(1);
        }

        // Wave 2: staged on GPU 1 (same device -> recorded on GPU 1), waited on GPU 1.
        unsafe {
            clock.staged_on_device(2, 1, std::ptr::null_mut()).unwrap();
            trace.posted(2, 25, 1, &[make_route()], &[0], 1);
            clock.waiting_on_device(2, 1, std::ptr::null_mut()).unwrap();
            clock.waited_on_device(2, 1, std::ptr::null_mut()).unwrap();
            trace.landed(2);
        }

        drop(clock);
        assert_eq!(events.open.get(), 0, "every GPU-1 event destroyed cleanly on device 1");
        trace.out.close_for_test().unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        let waves: Vec<serde_json::Value> = text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .filter(|record: &serde_json::Value| record["type"] == "waves")
            .collect();
        assert_eq!(waves.len(), 1);
        let rows = waves[0]["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 2);
        // Wave 1 (GPU-0 staged): card_staged_us is null; card_done_us & card_go_us are GPU-1 local.
        assert_eq!(rows[0][0], json!(1));
        assert_eq!(rows[0][10], json!(null));
        assert_eq!(rows[0][11], json!(0.0));
        assert_eq!(rows[0][12], json!(1.0));
        // Wave 2 (GPU-1 staged): all three timings are finite numeric GPU-1 values.
        assert_eq!(rows[1][0], json!(2));
        assert_eq!(rows[1][10], json!(2.0));
        assert_eq!(rows[1][11], json!(3.0));
        assert_eq!(rows[1][12], json!(4.0));
    }
}
