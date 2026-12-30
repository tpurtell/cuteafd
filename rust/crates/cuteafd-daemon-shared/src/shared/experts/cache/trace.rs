//! Diagnostic trace of expert paging (`CUTEAFD_EXPERT_SWAP_TRACE=path`, #1648). Off by default.
//!
//! JSON lines, times in nanoseconds of the process clock ([`now_ns`]) unless a name says otherwise:
//! - `swap`: one committed swap, from its order to its publication, and its bytes.
//! - `value`: what a swap was worth, once it matured: appearances of the promoted against the evicted expert.
//! - `step`, `tick`: host cost at the step boundary.
//! - `waves`: a block of consecutive masked waves (`static` and `on`), with the time on the card at which
//!   the staged copies, the card's own part of the layer and the wait for the Sparks ended.
//! - `usage`: per layer, how many waves each expert appeared in since the start.
//! - `mode`, `map`: the control file's mode and the resident experts at that moment.
//!
//! With the trace on, the first word of `path.mode` steers the swaps of a running server, so that several arms run on
//! one residency: `run` (default), `hold` (no new pulls), `freeze` (no work at the boundary at all) and
//! `pull` (pulls and repacks run, nothing is published). `run` and `pull` take a rate as a second word (swaps/s).
use crate::shared::experts::pull::now_ns;
use crate::shared::speculation_trace::Trace;
use anyhow::Result;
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
}
#[derive(Default)]
struct Usage { layers: BTreeMap<u32, Vec<u64>>, written_ns: u64 }

pub struct SwapTrace { out: Trace, mode_path: PathBuf, waves: Vec<WaveStamp>, usage: Mutex<Usage> }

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
    fn open(path: &Path) -> std::io::Result<Self> {
        let mut mode_path = path.as_os_str().to_owned();
        mode_path.push(".mode");
        Ok(Self { out: Trace::open_path(path)?, mode_path: mode_path.into(),
            waves: (0..STAMPS).map(|_| WaveStamp::default()).collect(), usage: Mutex::default() })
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
        stamp.sequence.store(sequence, Release);
    }

    /// The last Spark's rows of a wave arrived. Waves that were not masked keep no stamp.
    pub fn landed(&self, sequence: u32) {
        let stamp = &self.waves[sequence as usize % STAMPS];
        if stamp.sequence.load(Relaxed) == sequence { stamp.landed_ns.store(now_ns(), Release); }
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

/// CUDA timing events of one block of masked waves, on the engine's stream: three per wave. They sit outside
/// every captured graph (the Spark exchange is never captured) and are read when the next block starts.
pub struct WaveClock<'a> { library: &'a NativeLibrary, trace: &'static SwapTrace, events: Vec<*mut c_void>, block: Vec<(u32, bool)>, seen: u64 }

impl<'a> WaveClock<'a> {
    pub fn new(library: &'a NativeLibrary, trace: &'static SwapTrace) -> Result<Self> {
        let mut clock = Self { library, trace, events: Vec::new(), block: Vec::with_capacity(BLOCK), seen: 0 };
        for _ in 0..3 * BLOCK { clock.events.push(library.cuda_event_create()?); }
        Ok(clock)
    }
    fn mark(&self, wave: usize, point: usize, stream: *mut c_void) -> Result<()> {
        // SAFETY: an event of this clock and the exchange's live stream on the current device.
        unsafe { self.library.cuda_event_record(self.events[3 * wave + point], stream) }
    }
    /// A masked wave's staging copies are queued on `stream`.
    pub fn staged(&mut self, sequence: u32, stream: *mut c_void) -> Result<()> {
        let at = self.seen % PERIOD;
        self.seen += 1;
        if at == 0 { self.flush(); }
        if at < BLOCK as u64 {
            self.mark(self.block.len(), 0, stream)?;
            self.block.push((sequence, false));
        }
        Ok(())
    }
    /// `stream` is about to wait for the wave: the card's own part of the layer is queued.
    pub fn waiting(&mut self, sequence: u32, stream: *mut c_void) -> Result<()> {
        let Some(wave) = self.block.iter().rposition(|wave| wave.0 == sequence) else { return Ok(()) };
        self.mark(wave, 1, stream)
    }
    /// The wait is queued.
    pub fn waited(&mut self, sequence: u32, stream: *mut c_void) -> Result<()> {
        let Some(wave) = self.block.iter().rposition(|wave| wave.0 == sequence) else { return Ok(()) };
        self.block[wave].1 = true;
        self.mark(wave, 2, stream)
    }
    fn flush(&mut self) {
        let block = std::mem::take(&mut self.block);
        let us = |event: usize| {
            // SAFETY: both events were recorded for this block and queried complete below.
            unsafe { self.library.cuda_event_elapsed_ms(self.events[0], self.events[event]) }.ok().map(|ms| f64::from(ms) * 1e3)
        };
        // SAFETY: a live event of this clock.
        let done = |event: usize| unsafe { self.library.cuda_event_query(self.events[event]) }.unwrap_or(false);
        let rows: Vec<_> = block.iter().enumerate().filter(|(wave, (_, landed))| *landed && done(3 * wave + 2)).filter_map(|(wave, &(sequence, _))| {
            let stamp = &self.trace.waves[sequence as usize % STAMPS];
            if stamp.sequence.load(Acquire) != sequence { return None; }
            let word = |field: &AtomicU32| field.load(Relaxed);
            Some(json!([sequence, word(&stamp.layer), word(&stamp.rows), word(&stamp.hot), word(&stamp.cold), word(&stamp.distinct_hot),
                word(&stamp.distinct_cold), stamp.staged_ns.load(Relaxed), stamp.posted_ns.load(Relaxed), stamp.landed_ns.load(Acquire),
                us(3 * wave), us(3 * wave + 1), us(3 * wave + 2), experts(&stamp.sets[0]), experts(&stamp.sets[1])]))
        }).collect();
        if !rows.is_empty() {
            self.trace.write(json!({"type": "waves", "columns": ["sequence", "layer", "rows", "hot", "cold", "distinct_hot", "distinct_cold",
                "staged_ns", "posted_ns", "landed_ns", "card_staged_us", "card_done_us", "card_go_us", "hot_experts", "cold_experts"], "rows": rows}));
        }
        self.block = block;
        self.block.clear();
    }
}
impl Drop for WaveClock<'_> {
    fn drop(&mut self) {
        for event in self.events.drain(..) {
            // SAFETY: created by this clock and destroyed once; CUDA completes a recorded event's release itself.
            let _ = unsafe { self.library.cuda_event_destroy(event) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes_parse_and_unknown_ones_are_refused() {
        assert_eq!(Controls::parse("run"), Some(Controls::default()));
        assert_eq!(Controls::parse("pull 50").map(|c| (c.publish, c.interval_ns)), Some((false, 20_000_000)));
        assert_eq!(Controls::parse("freeze").map(|c| (c.order, c.freeze)), Some((false, true)));
        for bad in ["", "stop", "run 0", "run x", "hold 5", "run 5 5"] { assert_eq!(Controls::parse(bad), None, "{bad}"); }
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
}
