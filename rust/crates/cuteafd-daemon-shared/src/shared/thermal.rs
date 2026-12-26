//! Sampler for the GPU throttle report (every serving role).
//!
//! One thread, off every request path. Source, in order of preference:
//!
//! 1. gpu-powerd's realtime stream (github.com/tpurtell/gpu-powerd): a Unix socket
//!    (`CUTEAFD_POWER_GOVERNOR_STREAM`, default `/run/gpu-powerd/stream.sock`) that
//!    publishes one JSON line per sample with every GPU's readings and plan. With the
//!    stream connected the engine makes no NVML reads at all.
//! 2. NVML at [`thermal::SAMPLE_HZ`] (about 0.1 ms per GPU) when the socket is absent,
//!    the stream has been silent for [`STALL`] or dropped, or a connected stream emits
//!    only null GPU readings for longer than [`GPU_NULL_STALL`]. The thread keeps polling
//!    the socket and goes back to the stream when it reconnects (and, after a null-GPU
//!    stall, only once a non-null GPU reading resumes).
//!
//! Samples go to `cuteafd_core::thermal`, which `/v1/stats` (current values) and
//! `/v1/thermal` (interval summaries for the bench) read. Throttle seconds per cause are
//! estimated from the reason bits in both modes. In NVML mode the governor's state file
//! (`CUTEAFD_POWER_GOVERNOR_STATE`, default `/run/gpu-powerd/state.json`) is still attached
//! as `governor` when readable. A periodic log line puts current values on the console.
//! `CUTEAFD_THERMAL=off` disables it.
//!
//! GPUs: the devices `CUDA_VISIBLE_DEVICES` names (UUIDs or indices); all when unset.
//! The stream's indices are the host's NVML order.
use cuteafd_core::thermal::{self, GpuInfo, Reading, Source};
use serde_json::Value;
use std::io::{BufRead, BufReader};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const LOG_EVERY: Duration = Duration::from_secs(30);
const STATE_FILE: &str = "/run/gpu-powerd/state.json";
const STREAM_SOCKET: &str = "/run/gpu-powerd/stream.sock";
/// A stream silent this long counts as dropped (gpu-powerd publishes every second by default).
const STALL: Duration = Duration::from_secs(3);
/// A connected stream emitting only null GPU readings past this duration triggers NVML fallback.
const GPU_NULL_STALL: Duration = Duration::from_secs(10);
const RECONNECT_EVERY: Duration = Duration::from_secs(2);
/// Minimum interval between stream recovery probes while in NVML fallback after [`GPU_NULL_STALL`].
const NULL_RETRY_EVERY: Duration = Duration::from_secs(5);
const MAX_PROBE_LINE_BYTES: usize = 256 * 1024;
const MAX_PROBE_LINES_PER_POLL: usize = 8;

/// Which devices to sample: those named by `CUDA_VISIBLE_DEVICES` (UUIDs or indices), else all.
fn selected(visible: Option<&str>, uuid: &str, index: u32) -> bool {
    let Some(visible) = visible.map(str::trim).filter(|v| !v.is_empty()) else { return true };
    visible.split(',').map(str::trim).any(|entry| {
        if entry.starts_with("GPU-") { uuid.starts_with(entry) } else { entry.parse::<u32>().is_ok_and(|i| i == index) }
    })
}

fn governor_note() -> Option<Value> {
    let path = std::env::var("CUTEAFD_POWER_GOVERNOR_STATE").unwrap_or_else(|_| STATE_FILE.into());
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

/// One stream message mapped to the selected GPUs' identities and readings.
struct Message {
    gpus: Vec<(GpuInfo, Reading)>,
    note: Value,
}

fn number(value: &Value) -> Option<f64> { value.as_f64().filter(|v| v.is_finite()) }

fn milli(watts: Option<f64>) -> Option<u32> { watts.map(|w| (w.max(0.0) * 1000.0).round() as u32) }

/// Parse one line of gpu-powerd's stream (its state JSON), keeping the GPUs `visible` names.
/// `None` for a malformed line or one from a daemon that has exited (`running: false`).
fn parse_message(line: &str, visible: Option<&str>) -> Option<Message> {
    let note: Value = serde_json::from_str(line).ok()?;
    if note["running"].as_bool() == Some(false) { return None; }
    let mut gpus = Vec::new();
    for g in note["gpus"].as_array()? {
        let uuid = g["uuid"].as_str()?.to_string();
        let index = g["index"].as_u64()? as u32;
        if !selected(visible, &uuid, index) { continue; }
        let r = &g["reading"];
        let info = GpuInfo { index, uuid, pci_bus_id: g["pci"].as_str().unwrap_or_default().to_string(),
            name: g["name"].as_str().unwrap_or_default().to_string(), ..GpuInfo::default() };
        let reading = Reading {
            temperature_c: number(&r["temperature_c"]).map(|v| v.round() as i32),
            tlimit_margin_c: number(&r["tlimit_c"]).map(|v| v.round() as i32),
            power_mw: milli(number(&r["power_w"])),
            power_limit_mw: milli(number(&r["limit_w"]).or_else(|| number(&g["limit_w"]))),
            sm_clock_mhz: number(&r["sm_clock_mhz"]).map(|v| v.round() as u32),
            mem_clock_mhz: number(&r["mem_clock_mhz"]).map(|v| v.round() as u32),
            utilization_pct: number(&r["utilization_pct"]).map(|v| v.round() as u32),
            fan_pct: number(&r["fan_pct"]).map(|v| v.round() as u32),
            reasons: r["throttle_mask"].as_u64(),
        };
        gpus.push((info, reading));
    }
    if gpus.is_empty() { return None; }
    Some(Message { gpus, note })
}

/// Whether a parsed `Reading` carries at least one live primary GPU telemetry metric.
/// Deliberately excludes `power_limit_mw` (which `parse_message` can populate from the outer
/// `gpus[].limit_w` even when `gpus[].reading` is `null`) and secondary/cached fields
/// (`tlimit_margin_c`, `mem_clock_mhz`, `utilization_pct`, `fan_pct`, `reasons`).
fn has_valid_gpu_reading(reading: &Reading) -> bool {
    reading.temperature_c.is_some()
        || reading.power_mw.is_some()
        || reading.sm_clock_mhz.is_some()
}

/// Whether every selected GPU in `message` has a valid live GPU reading.
fn has_valid_gpu_readings(message: &Message) -> bool {
    !message.gpus.is_empty() && message.gpus.iter().all(|(_, reading)| has_valid_gpu_reading(reading))
}

struct Config {
    socket: PathBuf,
    visible: Option<String>,
    period: Duration,
    stall: Duration,
    null_stall: Duration,
    reconnect_every: Duration,
    null_retry: Duration,
}

impl Config {
    fn from_env() -> Self {
        Self {
            socket: std::env::var("CUTEAFD_POWER_GOVERNOR_STREAM").unwrap_or_else(|_| STREAM_SOCKET.into()).into(),
            visible: std::env::var("CUDA_VISIBLE_DEVICES").ok(),
            period: Duration::from_secs(1) / thermal::SAMPLE_HZ,
            stall: STALL,
            null_stall: GPU_NULL_STALL,
            reconnect_every: RECONNECT_EVERY,
            null_retry: NULL_RETRY_EVERY,
        }
    }

    fn connect(&self) -> Option<UnixStream> {
        let stream = UnixStream::connect(&self.socket).ok()?;
        stream.set_read_timeout(Some(self.stall)).ok()?;
        Some(stream)
    }
}

/// A connected stream ready for [`stream_phase`], optionally carrying a first verified
/// message already read while probing for recovery after a null-GPU stall.
struct ConnectedStream {
    reader: BufReader<UnixStream>,
    first: Option<Message>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamExit {
    Stopped,
    Disconnected,
    NullGpuStall,
}

struct PendingProbe {
    reader: BufReader<UnixStream>,
    line: String,
    started: Instant,
}

/// Periodic stream reconnect / recovery probe used from NVML fallback.
///
/// After a normal disconnect, reconnects once `reconnect_every` has elapsed. After a
/// [`StreamExit::NullGpuStall`], probes the socket non-blockingly at most once every
/// `null_retry` and hands control back to [`stream_phase`] only once a frame with valid
/// non-null GPU readings arrives, preventing thrashing against a permanently-null stream.
struct StreamReconnector<'a> {
    config: &'a Config,
    require_valid: bool,
    pending: Option<PendingProbe>,
    next_attempt: Instant,
}

impl<'a> StreamReconnector<'a> {
    fn new(config: &'a Config, require_valid: bool, now: Instant) -> Self {
        let delay = if require_valid { config.null_retry } else { config.reconnect_every };
        Self { config, require_valid, pending: None, next_attempt: now + delay }
    }

    fn poll(&mut self, now: Instant) -> Option<ConnectedStream> {
        if !self.require_valid {
            if now < self.next_attempt { return None; }
            self.next_attempt = now + self.config.reconnect_every;
            return self.config.connect().map(|stream| ConnectedStream {
                reader: BufReader::new(stream),
                first: None,
            });
        }

        if self.pending.is_none() {
            if now < self.next_attempt { return None; }
            let Ok(stream) = UnixStream::connect(&self.config.socket) else {
                self.next_attempt = now + self.config.null_retry;
                return None;
            };
            if stream.set_nonblocking(true).is_err() {
                self.next_attempt = now + self.config.null_retry;
                return None;
            }
            self.pending = Some(PendingProbe {
                reader: BufReader::new(stream),
                line: String::new(),
                started: now,
            });
        }

        let mut saw_complete_line = false;
        let mut drop_probe = false;
        let mut recovered: Option<Message> = None;

        if let Some(probe) = self.pending.as_mut() {
            for _ in 0..MAX_PROBE_LINES_PER_POLL {
                match probe.reader.read_line(&mut probe.line) {
                    Ok(0) => {
                        drop_probe = true;
                        break;
                    }
                    Ok(_) => {
                        let eof_fragment = !probe.line.ends_with('\n');
                        saw_complete_line = true;
                        let valid = parse_message(&probe.line, self.config.visible.as_deref())
                            .filter(has_valid_gpu_readings);
                        probe.line.clear();
                        if let Some(msg) = valid {
                            recovered = Some(msg);
                            break;
                        }
                        if eof_fragment {
                            drop_probe = true;
                            break;
                        }
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        if probe.line.len() > MAX_PROBE_LINE_BYTES
                            || saw_complete_line
                            || now.saturating_duration_since(probe.started) >= self.config.stall
                        {
                            drop_probe = true;
                        }
                        break;
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => {
                        drop_probe = true;
                        break;
                    }
                }
            }
            if recovered.is_none() && saw_complete_line {
                drop_probe = true;
            }
        }

        if let Some(msg) = recovered {
            let probe = self.pending.take().unwrap();
            let stream = probe.reader.get_ref();
            if stream.set_nonblocking(false).is_err()
                || stream.set_read_timeout(Some(self.config.stall)).is_err()
            {
                self.next_attempt = now + self.config.null_retry;
                return None;
            }
            return Some(ConnectedStream { reader: probe.reader, first: Some(msg) });
        }

        if drop_probe {
            self.pending = None;
            self.next_attempt = now + self.config.null_retry;
        }
        None
    }
}

fn push_stream_message(message: Message) {
    let uuids: Vec<String> = message.gpus.iter().map(|(info, _)| info.uuid.clone()).collect();
    if thermal::uuids() != uuids {
        thermal::install(message.gpus.iter().map(|(info, _)| info.clone()).collect());
    }
    let readings: Vec<Reading> = message.gpus.iter().map(|(_, r)| *r).collect();
    thermal::push(thermal::now_s(), Source::GpuPowerd, &readings);
    thermal::set_note(Some(message.note));
}

/// Consume `connected` until it ends, stalls, or emits only null GPU readings for longer
/// than `config.null_stall`. Returns `(valid_samples_pushed, exit_reason)`.
fn stream_phase(
    config: &Config,
    mut connected: ConnectedStream,
    stop: &AtomicBool,
    role: &'static str,
    now: &dyn Fn() -> Instant,
) -> (usize, StreamExit) {
    let mut samples = 0;
    let mut last_valid_gpu_reading = now();
    if let Some(first) = connected.first.take() {
        if has_valid_gpu_readings(&first) {
            push_stream_message(first);
            samples += 1;
            last_valid_gpu_reading = now();
        }
    }
    let mut line = String::new();
    while !stop.load(Ordering::Relaxed) {
        line.clear();
        match connected.reader.read_line(&mut line) {
            Ok(0) | Err(_) => return (samples, StreamExit::Disconnected),
            Ok(_) => {}
        }
        let sample_now = now();
        if let Some(message) = parse_message(&line, config.visible.as_deref()) {
            if has_valid_gpu_readings(&message) {
                push_stream_message(message);
                samples += 1;
                last_valid_gpu_reading = sample_now;
                continue;
            }
            // Keep governor/monitor metadata (e.g. `reading_error`) visible during the grace
            // window without overwriting the last valid GPU reading in the sample ring.
            thermal::set_note(Some(message.note));
        }
        if sample_now.saturating_duration_since(last_valid_gpu_reading) > config.null_stall {
            tracing::warn!(
                role,
                samples,
                null_stall_s = config.null_stall.as_secs_f64(),
                "GPU throttle report: stream emitted only null GPU readings; falling back to NVML"
            );
            return (samples, StreamExit::NullGpuStall);
        }
    }
    (samples, StreamExit::Stopped)
}

trait NvmlSamplerDevice {
    fn identity(&self) -> &GpuInfo;
    fn read_sample(&self) -> Reading;
}

impl NvmlSamplerDevice for cuteafd_ffi::nvml::NvmlDevice<'_> {
    fn identity(&self) -> &GpuInfo { &self.identity }
    fn read_sample(&self) -> Reading { self.read() }
}

/// Align enumerated NVML devices to the currently installed thermal UUID order.
///
/// When a stream has already registered GPUs (`installed` non-empty), every installed UUID
/// keeps its exact slot position with `None` for any device NVML did not enumerate, so
/// readings from later GPUs are never shifted into an absent GPU's slot. When nothing is
/// installed yet, selects visible NVML devices and installs them.
fn align_nvml_slots<D: NvmlSamplerDevice>(visible: Option<&str>, devices: Vec<D>) -> Vec<Option<D>> {
    let installed = thermal::uuids();
    if installed.is_empty() {
        let selected_devices: Vec<D> = devices
            .into_iter()
            .filter(|d| selected(visible, &d.identity().uuid, d.identity().index))
            .collect();
        if !selected_devices.is_empty() {
            thermal::install(selected_devices.iter().map(|d| d.identity().clone()).collect());
        }
        selected_devices.into_iter().map(Some).collect()
    } else {
        let mut by_uuid: Vec<Option<D>> = devices.into_iter().map(Some).collect();
        installed
            .iter()
            .map(|uuid| {
                by_uuid
                    .iter_mut()
                    .find(|d| d.as_ref().is_some_and(|d| &d.identity().uuid == uuid))
                    .and_then(Option::take)
            })
            .collect()
    }
}

/// Sample one tick from aligned NVML device slots, emitting `None` for absent slots so each
/// reading is attributed strictly to its own GPU UUID without recording bogus empty samples.
fn sample_nvml_tick<D: NvmlSamplerDevice>(
    slots: &[Option<D>],
    t: f64,
    tick: u32,
    note: impl FnOnce() -> Option<Value>,
) {
    if !slots.iter().any(Option::is_some) { return; }
    let readings: Vec<Option<Reading>> = slots
        .iter()
        .map(|slot| slot.as_ref().map(NvmlSamplerDevice::read_sample))
        .collect();
    thermal::push_slots(t, Source::Nvml, &readings);
    if tick % thermal::GOVERNOR_EVERY == 0 {
        thermal::set_note(note());
    }
}

/// Sample NVML once per period until `poll` reports a connected stream (returned) or `stop` is set.
fn nvml_phase(config: &Config, poll: &mut dyn FnMut() -> Option<ConnectedStream>, stop: &AtomicBool,
    role: &'static str) -> Option<ConnectedStream> {
    let nvml = match cuteafd_ffi::nvml::Nvml::open() {
        Ok(nvml) => Some(nvml),
        Err(error) => {
            tracing::info!(role, error = %format!("{error:#}"), "GPU throttle report: no NVML");
            None
        }
    };
    let devices = nvml.as_ref().and_then(|nvml| match nvml.devices() {
        Ok(devices) => Some(devices),
        Err(error) => {
            tracing::warn!(role, error = %format!("{error:#}"), "GPU throttle report: no NVML devices");
            None
        }
    }).unwrap_or_default();
    let slots = align_nvml_slots(config.visible.as_deref(), devices);
    let mut tick = 0u32;
    let mut next = Instant::now();
    while !stop.load(Ordering::Relaxed) {
        if let Some(stream) = poll() { return Some(stream); }
        sample_nvml_tick(&slots, thermal::now_s(), tick, governor_note);
        tick = tick.wrapping_add(1);
        next += config.period;
        let now = Instant::now();
        if next > now { std::thread::sleep(next - now); } else { next = now; }
    }
    None
}

/// The fallback phase: sample until `poll` yields a connected stream, which it returns.
type Fallback<'a> = dyn FnMut(&Config, &mut dyn FnMut() -> Option<ConnectedStream>) -> Option<ConnectedStream> + 'a;

fn run(config: &Config, stop: &AtomicBool, role: &'static str, now: &dyn Fn() -> Instant, nvml: &mut Fallback) {
    let mut stream = config.connect().map(|s| ConnectedStream { reader: BufReader::new(s), first: None });
    let mut require_valid = false;
    while !stop.load(Ordering::Relaxed) {
        if let Some(connected) = stream.take() {
            tracing::info!(role, socket = %config.socket.display(), "GPU throttle report: reading gpu-powerd's stream");
            let (samples, exit) = stream_phase(config, connected, stop, role, now);
            if exit == StreamExit::Stopped || stop.load(Ordering::Relaxed) { return; }
            require_valid = exit == StreamExit::NullGpuStall;
            if exit == StreamExit::Disconnected {
                tracing::warn!(role, samples, "GPU throttle report: gpu-powerd stream ended; sampling NVML");
            }
        } else {
            tracing::info!(role, "GPU throttle report: sampling NVML");
        }
        let mut reconnector = StreamReconnector::new(config, require_valid, now());
        stream = nvml(config, &mut || reconnector.poll(now()));
        if stream.is_none() && !stop.load(Ordering::Relaxed) {
            // NVML phase ended without a stream (cannot happen unless stopped); avoid a hot loop.
            std::thread::sleep(config.period);
        }
    }
}

/// Start the sampler thread for `role` (`coordinator`, `expertd`). Never fails the caller.
pub fn monitor(role: &'static str) {
    if std::env::var("CUTEAFD_THERMAL").is_ok_and(|v| v == "off" || v == "0") {
        tracing::info!(role, "GPU throttle report off (CUTEAFD_THERMAL=off)");
        return;
    }
    let spawned = std::thread::Builder::new().name("thermal".into()).spawn(move || {
        let config = Config::from_env();
        let stop = AtomicBool::new(false);
        let logger = std::thread::Builder::new().name("thermal-log".into()).spawn(move || {
            let mut logged = Instant::now() - LOG_EVERY;
            loop {
                std::thread::sleep(Duration::from_secs(1));
                if thermal::active() && logged.elapsed() >= LOG_EVERY {
                    logged = Instant::now();
                    let t = thermal::now_s();
                    let since = (t - LOG_EVERY.as_secs_f64()).max(0.0);
                    tracing::info!(target: "cuteafd::thermal", role, current = %thermal::current(),
                        "GPU throttle (last 30 s): {}", thermal::describe(&thermal::window(since, t)));
                }
            }
        });
        if let Err(error) = logger { tracing::warn!(%error, "GPU throttle log thread not started"); }
        run(&config, &stop, role, &Instant::now, &mut |config, poll| nvml_phase(config, poll, &stop, role));
    });
    if let Err(error) = spawned { tracing::warn!(%error, "GPU throttle report thread not started"); }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::os::unix::net::UnixListener;
    use std::sync::atomic::{AtomicU64, AtomicUsize};
    use std::sync::{Arc, Mutex, OnceLock};

    struct RingReset;
    impl Drop for RingReset {
        fn drop(&mut self) {
            thermal::install(Vec::new());
            thermal::set_note(None);
        }
    }

    fn lock_ring() -> (std::sync::MutexGuard<'static, ()>, RingReset) {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        let guard = LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|e| e.into_inner());
        thermal::install(Vec::new());
        thermal::set_note(None);
        (guard, RingReset)
    }

    struct TempSocketDir {
        dir: PathBuf,
        socket: PathBuf,
    }

    impl TempSocketDir {
        fn new() -> Self {
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            // /tmp, not temp_dir(): a Unix socket path is capped near 108 bytes and a
            // deep TMPDIR (as the CPU gate sets) exceeds it.
            let dir = std::path::Path::new("/tmp").join(format!("cuteafd-th-{}-{id}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let socket = dir.join("stream.sock");
            Self { dir, socket }
        }
    }

    impl Drop for TempSocketDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// Deterministic virtual clock anchored to a real `Instant`, notifying whenever `now()` is read.
    struct FakeClock {
        base: Instant,
        offset_ms: AtomicU64,
        reads: AtomicUsize,
    }

    impl FakeClock {
        fn new() -> Self {
            Self { base: Instant::now(), offset_ms: AtomicU64::new(0), reads: AtomicUsize::new(0) }
        }
        fn now(&self) -> Instant {
            let offset_ms = self.offset_ms.load(Ordering::Acquire);
            self.reads.fetch_add(1, Ordering::Release);
            self.base + Duration::from_millis(offset_ms)
        }
        fn set(&self, elapsed: Duration) {
            self.offset_ms.store(elapsed.as_millis() as u64, Ordering::Release);
        }
        fn wait_reads(&self, expected: usize) {
            let until = Instant::now() + Duration::from_secs(5);
            while self.reads.load(Ordering::Acquire) < expected {
                assert!(Instant::now() < until, "timed out waiting for clock reads >= {expected}");
                std::thread::yield_now();
            }
        }
    }

    fn accept_within(listener: &UnixListener, timeout: Duration, what: &str) -> UnixStream {
        listener.set_nonblocking(true).unwrap();
        let until = Instant::now() + timeout;
        loop {
            match listener.accept() {
                Ok((stream, _)) => {
                    stream.set_nonblocking(false).unwrap();
                    return stream;
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    assert!(Instant::now() < until, "timed out waiting to accept {what}");
                    std::thread::sleep(Duration::from_millis(2));
                }
                Err(e) => panic!("accept failed ({what}): {e}"),
            }
        }
    }

    fn monitor_valid_line(temp_c: f64, power_w: f64, sm_clock_mhz: f64, tlimit_c: f64) -> String {
        let mut text = serde_json::json!({
            "version": 1,
            "running": true,
            "mode": "monitor",
            "reason": "monitor",
            "cap_active": false,
            "budget_w": null,
            "gpus": [{
                "index": 0,
                "uuid": "GPU-gb10-emu",
                "name": "NVIDIA GB10",
                "pci": "0000000F:01:00.0",
                "mem_unified": true,
                "cap_active": false,
                "limit_w": null,
                "reading_error": null,
                "reading": {
                    "temperature_c": temp_c,
                    "power_w": power_w,
                    "utilization_pct": 42.0,
                    "limit_w": null,
                    "sm_clock_mhz": sm_clock_mhz,
                    "mem_clock_mhz": null,
                    "throttle_mask": 0,
                    "fan_pct": null,
                    "tlimit_c": tlimit_c
                },
                "plan": null
            }]
        }).to_string();
        text.push('\n');
        text
    }

    fn monitor_null_reading_line() -> String {
        let mut text = serde_json::json!({
            "version": 1,
            "running": true,
            "mode": "monitor",
            "reason": "monitor",
            "cap_active": false,
            "budget_w": null,
            "gpus": [{
                "index": 0,
                "uuid": "GPU-gb10-emu",
                "name": "NVIDIA GB10",
                "pci": "0000000F:01:00.0",
                "mem_unified": true,
                "cap_active": false,
                "limit_w": null,
                "reading_error": "GPU temperature or power unavailable",
                "reading": null,
                "plan": null
            }]
        }).to_string();
        text.push('\n');
        text
    }

    fn monitor_driver_open_error_line() -> String {
        let mut text = serde_json::json!({
            "version": 1,
            "running": true,
            "mode": "monitor",
            "reason": "monitor",
            "cap_active": false,
            "budget_w": null,
            "gpus": [{
                "index": 0,
                "reading": null,
                "reading_error": "NVML init failed",
                "cap_active": false,
                "limit_w": null,
                "mem_unified": true
            }]
        }).to_string();
        text.push('\n');
        text
    }

    #[test]
    fn visible_devices_select_by_uuid_prefix_or_index() {
        assert!(selected(None, "GPU-a", 0));
        assert!(selected(Some(""), "GPU-a", 3));
        assert!(selected(Some("GPU-fe5b,GPU-95f8"), "GPU-95f8f212-9131", 1));
        assert!(!selected(Some("GPU-fe5b"), "GPU-95f8f212-9131", 1));
        assert!(selected(Some("1"), "GPU-x", 1));
        assert!(!selected(Some("0"), "GPU-x", 1));
    }

    fn line(power_w: f64, mask: u64, running: bool) -> String {
        let gpu = |index: u32, uuid: &str| serde_json::json!({
            "index": index, "uuid": uuid, "name": "NVIDIA RTX PRO 6000", "pci": "E1:00.0", "limit_w": 450,
            "reading": {"temperature_c": 71.0, "power_w": power_w, "utilization_pct": 99.0, "mem_utilization_pct": 40.0,
                "limit_w": 450.0, "sm_clock_mhz": 2400.0, "mem_clock_mhz": 14000.0, "throttle_mask": mask,
                "fan_pct": 55.0, "tlimit_c": 12.0},
            "plan": {"bound": "budget", "reason": "share"}});
        let mut text = serde_json::json!({"version": 1, "running": running, "budget_w": 900.0,
            "gpus": [gpu(0, "GPU-aaaa-1"), gpu(1, "GPU-bbbb-2")]}).to_string();
        text.push('\n');
        text
    }

    #[test]
    fn stream_lines_map_to_readings_and_the_uuid_filter_applies() {
        let both = parse_message(&line(400.0, 0x4, true), None).unwrap();
        assert_eq!(both.gpus.len(), 2);
        let (info, r) = &both.gpus[1];
        assert_eq!((info.index, info.uuid.as_str(), info.pci_bus_id.as_str()), (1, "GPU-bbbb-2", "E1:00.0"));
        assert_eq!((r.temperature_c, r.tlimit_margin_c, r.power_mw, r.power_limit_mw), (Some(71), Some(12), Some(400_000), Some(450_000)));
        assert_eq!((r.sm_clock_mhz, r.mem_clock_mhz, r.utilization_pct, r.fan_pct, r.reasons),
            (Some(2400), Some(14000), Some(99), Some(55), Some(0x4)));
        let one = parse_message(&line(400.0, 0, true), Some("GPU-bbbb")).unwrap();
        assert_eq!(one.gpus.len(), 1);
        assert_eq!(one.gpus[0].0.uuid, "GPU-bbbb-2");
        assert!(parse_message(&line(400.0, 0, true), Some("GPU-cccc")).is_none());
        assert!(parse_message(&line(400.0, 0, false), None).is_none(), "an exited daemon's last line is not a sample");
        assert!(parse_message("not json", None).is_none());
    }

    #[test]
    fn null_gpu_readings_are_distinguished_from_valid_readings() {
        let valid = parse_message(&monitor_valid_line(50.0, 5.05, 208.0, 46.0), None).unwrap();
        assert!(has_valid_gpu_readings(&valid));

        // Monitor-mode null `reading` (Card::sample failure in gpu-powerd-monitor).
        let monitor_null = parse_message(&monitor_null_reading_line(), None).unwrap();
        assert!(!has_valid_gpu_readings(&monitor_null));

        // All-null reading object with explicit null fields.
        let all_null_obj = serde_json::json!({
            "version": 1, "running": true, "mode": "monitor", "cap_active": false,
            "gpus": [{
                "index": 0, "uuid": "GPU-gb10-emu", "name": "NVIDIA GB10", "pci": "0000000F:01:00.0",
                "reading": {"temperature_c": null, "power_w": null, "sm_clock_mhz": null,
                    "tlimit_c": null, "utilization_pct": null, "throttle_mask": null}
            }]
        }).to_string();
        let parsed = parse_message(&all_null_obj, None).unwrap();
        assert!(!has_valid_gpu_readings(&parsed));

        // Control-mode null reading with outer `limit_w` still counts as null live GPU telemetry.
        let control_null = serde_json::json!({
            "version": 1, "running": true, "budget_w": 900.0,
            "gpus": [{"index": 0, "uuid": "GPU-rtx", "limit_w": 450, "reading": null}]
        }).to_string();
        let parsed = parse_message(&control_null, None).unwrap();
        assert_eq!(parsed.gpus[0].1.power_limit_mw, Some(450_000));
        assert!(!has_valid_gpu_readings(&parsed));

        // Driver::open() failure stub (no uuid) parses to None and is handled by the stall timer.
        assert!(parse_message(&monitor_driver_open_error_line(), None).is_none());

        // Any primary live sensor metric alone counts as valid.
        assert!(has_valid_gpu_reading(&Reading { temperature_c: Some(50), ..Reading::default() }));
        assert!(has_valid_gpu_reading(&Reading { power_mw: Some(5_000), ..Reading::default() }));
        assert!(has_valid_gpu_reading(&Reading { sm_clock_mhz: Some(208), ..Reading::default() }));
        assert!(!has_valid_gpu_reading(&Reading {
            power_limit_mw: Some(450_000),
            tlimit_margin_c: Some(46),
            utilization_pct: Some(0),
            reasons: Some(0),
            ..Reading::default()
        }));
    }

    #[test]
    fn sustained_null_gpu_frames_from_stream_start_fall_back_to_nvml() {
        let _ring = lock_ring();
        // Exercise both #1366 null shapes: `reading: null` with UUID, and Driver::open() stub without UUID.
        for null_frame in [monitor_null_reading_line(), monitor_driver_open_error_line()] {
            thermal::install(Vec::new());
            thermal::set_note(None);
            let (mut writer, reader) = UnixStream::pair().unwrap();
            let clock = FakeClock::new();
            let times: Arc<Mutex<std::collections::VecDeque<Duration>>> = Arc::new(Mutex::new(
                // Entry at 0s, then 11 null frames at 1s..=11s; 10s is still within GPU_NULL_STALL, 11s exceeds it.
                (0..=11).map(Duration::from_secs).collect(),
            ));
            for _ in 0..11 {
                writer.write_all(null_frame.as_bytes()).unwrap();
            }
            let stop = AtomicBool::new(false);
            let config = Config {
                socket: PathBuf::new(),
                visible: None,
                period: Duration::from_millis(10),
                stall: Duration::from_secs(3),
                null_stall: GPU_NULL_STALL,
                reconnect_every: Duration::from_secs(2),
                null_retry: NULL_RETRY_EVERY,
            };
            let connected = ConnectedStream { reader: BufReader::new(reader), first: None };
            let (samples, exit) = stream_phase(&config, connected, &stop, "test", &|| {
                let d = times.lock().unwrap().pop_front().unwrap();
                clock.base + d
            });
            assert_eq!(samples, 0);
            assert_eq!(exit, StreamExit::NullGpuStall);
            assert!(times.lock().unwrap().is_empty(), "must wait until strictly past GPU_NULL_STALL (11s), not earlier");
            assert!(!thermal::active(), "all-null frames must not install/push empty GPU readings");
        }
    }

    #[test]
    fn valid_frames_followed_by_sustained_null_frames_fall_back_to_nvml() {
        let _ring = lock_ring();
        let (mut writer, reader) = UnixStream::pair().unwrap();
        let base = Instant::now();
        // Timeline:
        //   0s: enter stream_phase
        //   1s, 2s: valid readings -> last_valid = 2s
        //   3s..=7s: 5s transient null burst (< GPU_NULL_STALL) -> stays on stream
        //   8s: valid reading -> resets last_valid = 8s
        //   9s..=18s: 10s of null readings (elapsed == 10s == GPU_NULL_STALL) -> still on stream
        //   19s: null reading (elapsed == 11s > GPU_NULL_STALL) -> triggers NullGpuStall
        let mut schedule: std::collections::VecDeque<Duration> = (0..=19).map(Duration::from_secs).collect();
        writer.write_all(monitor_valid_line(50.0, 5.5, 208.0, 46.0).as_bytes()).unwrap();
        writer.write_all(monitor_valid_line(51.0, 6.0, 210.0, 45.0).as_bytes()).unwrap();
        for _ in 0..5 {
            writer.write_all(monitor_null_reading_line().as_bytes()).unwrap();
        }
        writer.write_all(monitor_valid_line(53.0, 7.0, 300.0, 43.0).as_bytes()).unwrap();
        for _ in 0..11 {
            writer.write_all(monitor_null_reading_line().as_bytes()).unwrap();
        }
        let times = Mutex::new(std::mem::take(&mut schedule));
        let stop = AtomicBool::new(false);
        let config = Config {
            socket: PathBuf::new(),
            visible: None,
            period: Duration::from_millis(10),
            stall: Duration::from_secs(3),
            null_stall: GPU_NULL_STALL,
            reconnect_every: Duration::from_secs(2),
            null_retry: NULL_RETRY_EVERY,
        };
        let connected = ConnectedStream { reader: BufReader::new(reader), first: None };
        let (samples, exit) = stream_phase(&config, connected, &stop, "test", &|| {
            base + times.lock().unwrap().pop_front().unwrap()
        });
        assert_eq!(samples, 3, "only the 3 valid frames should be pushed to the ring");
        assert_eq!(exit, StreamExit::NullGpuStall);
        assert!(times.lock().unwrap().is_empty(), "must trigger at 19s (11s after last valid at 8s)");
        let w = thermal::window(0.0, thermal::now_s() + 1.0);
        assert_eq!(w["governor_mode"], "monitor");
        assert_eq!(w["governor_name"], "gpu-powerd-monitor");
        assert_eq!(w["gpus"][0]["samples"], 3);
        assert_eq!(w["gpus"][0]["source"], "gpu-powerd");
    }

    #[test]
    fn null_stall_falls_back_to_nvml_avoids_thrashing_and_recovers_on_valid_readings() {
        let _ring = lock_ring();
        let tmp = TempSocketDir::new();
        let listener = UnixListener::bind(&tmp.socket).unwrap();
        listener.set_nonblocking(true).unwrap();
        let clock = Arc::new(FakeClock::new());
        let stop = Arc::new(AtomicBool::new(false));
        let (fb_entered_tx, fb_entered_rx) = std::sync::mpsc::channel::<usize>();
        let (fb_step_tx, fb_step_rx) = std::sync::mpsc::channel::<()>();
        let (fb_done_tx, fb_done_rx) = std::sync::mpsc::channel::<bool>();

        let config = Config {
            socket: tmp.socket.clone(),
            visible: None,
            period: Duration::from_millis(5),
            stall: Duration::from_secs(3),
            null_stall: GPU_NULL_STALL,
            reconnect_every: Duration::from_secs(2),
            null_retry: NULL_RETRY_EVERY,
        };

        let driver = {
            let (clock, stop) = (clock.clone(), stop.clone());
            std::thread::spawn(move || {
                let mut entries = 0usize;
                let mut fallback = |_config: &Config, poll: &mut dyn FnMut() -> Option<ConnectedStream>| {
                    entries += 1;
                    fb_entered_tx.send(entries).unwrap();
                    if thermal::uuids().is_empty() {
                        thermal::install(vec![GpuInfo {
                            index: 0,
                            uuid: "GPU-gb10-emu".into(),
                            name: "NVIDIA GB10".into(),
                            ..GpuInfo::default()
                        }]);
                    }
                    while !stop.load(Ordering::Relaxed) {
                        if fb_step_rx.recv().is_err() { return None; }
                        if stop.load(Ordering::Relaxed) { return None; }
                        let reconnected = poll();
                        let got_stream = reconnected.is_some();
                        if !got_stream {
                            thermal::push(thermal::now_s(), Source::Nvml, &[Reading {
                                temperature_c: Some(49),
                                power_mw: Some(5_000),
                                sm_clock_mhz: Some(208),
                                ..Reading::default()
                            }]);
                            thermal::set_note(None);
                        }
                        fb_done_tx.send(got_stream).unwrap();
                        if let Some(stream) = reconnected {
                            return Some(stream);
                        }
                    }
                    None
                };
                run(&config, &stop, "test", &|| clock.now(), &mut fallback);
            })
        };

        // 1. Initial connection emits only all-null GPU frames from t = 0..=11s.
        let mut initial_client = accept_within(&listener, Duration::from_secs(2), "initial stream");
        clock.wait_reads(1); // stream_phase entry at t = 0s
        for sec in 1..=11 {
            clock.set(Duration::from_secs(sec));
            initial_client.write_all(monitor_null_reading_line().as_bytes()).unwrap();
            clock.wait_reads(1 + sec as usize);
        }
        // Fallback entered cleanly after > GPU_NULL_STALL (10s).
        let entry_num = fb_entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        assert_eq!(entry_num, 1);
        drop(initial_client);

        // Step fallback immediately (t = 12s < 11s + 5s null_retry): stays on NVML, no probe connect.
        clock.set(Duration::from_secs(12));
        fb_step_tx.send(()).unwrap();
        assert!(!fb_done_rx.recv_timeout(Duration::from_secs(5)).unwrap());
        assert_eq!(thermal::window(0.0, thermal::now_s() + 1.0)["gpus"][0]["source"], "nvml");

        // 2. Advance past null_retry (t = 16s): probe connects, receives all-null frame, closes probe,
        //    and stays in NVML fallback without thrashing back into stream_phase.
        clock.set(Duration::from_secs(16));
        fb_step_tx.send(()).unwrap();
        assert!(!fb_done_rx.recv_timeout(Duration::from_secs(5)).unwrap());
        let mut null_probe_client = accept_within(&listener, Duration::from_secs(2), "null recovery probe");
        null_probe_client.write_all(monitor_null_reading_line().as_bytes()).unwrap();

        clock.set(Duration::from_secs(17));
        fb_step_tx.send(()).unwrap();
        assert!(!fb_done_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
            "still-null stream must not re-enter stream_phase");
        drop(null_probe_client);

        // Verify retry backoff is honored (t = 19s < 17s + 5s): listener sees no early connect.
        clock.set(Duration::from_secs(19));
        fb_step_tx.send(()).unwrap();
        assert!(!fb_done_rx.recv_timeout(Duration::from_secs(5)).unwrap());
        assert!(matches!(listener.accept(), Err(e) if e.kind() == std::io::ErrorKind::WouldBlock),
            "must honor null_retry backoff instead of thrashing the socket");

        // 3. Recovery: advance to t = 22s (17s + 5s), probe connects, publisher sends valid GPU frame.
        clock.set(Duration::from_secs(22));
        fb_step_tx.send(()).unwrap();
        assert!(!fb_done_rx.recv_timeout(Duration::from_secs(5)).unwrap());
        let mut recovered_client = accept_within(&listener, Duration::from_secs(2), "recovery stream");
        recovered_client.write_all(monitor_valid_line(54.0, 12.5, 1800.0, 42.0).as_bytes()).unwrap();

        let reads_before_recovery = clock.reads.load(Ordering::Acquire);
        clock.set(Duration::from_secs(23));
        fb_step_tx.send(()).unwrap();
        assert!(fb_done_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
            "valid non-null GPU frame must trigger recovery back to stream mode");

        // Wait for stream_phase to push `first` (calls now() at entry and after pushing `first`).
        clock.wait_reads(reads_before_recovery + 3);
        let w = thermal::window(0.0, thermal::now_s() + 1.0);
        assert_eq!(w["source"], "gpu-powerd");
        assert_eq!(w["governor_mode"], "monitor");
        assert_eq!(w["governor_name"], "gpu-powerd-monitor");
        assert_eq!(w["gpus"][0]["source"], "gpu-powerd");
        assert_eq!(w["gpus"][0]["tlimit_margin_c"]["min"], 42.0);
        // Must NOT have re-entered fallback during recovery.
        assert!(fb_entered_rx.try_recv().is_err());

        // Subsequent valid frames continue streaming normally.
        clock.set(Duration::from_secs(24));
        recovered_client.write_all(monitor_valid_line(55.0, 15.0, 2100.0, 41.0).as_bytes()).unwrap();
        let until = Instant::now() + Duration::from_secs(5);
        while thermal::current()["gpus"][0]["temperature_c"] != 55 {
            assert!(Instant::now() < until, "timed out waiting for post-recovery stream frame");
            std::thread::yield_now();
        }

        stop.store(true, Ordering::Relaxed);
        drop(recovered_client);
        let _ = fb_step_tx.send(());
        driver.join().unwrap();
    }

    #[test]
    fn normal_valid_stream_readings_stay_on_stream_without_spurious_fallback() {
        let _ring = lock_ring();
        let (mut writer, reader) = UnixStream::pair().unwrap();
        let base = Instant::now();
        // 25 valid monitor frames spaced 1s apart (> 2x GPU_NULL_STALL) followed by clean EOF.
        for i in 0..25u32 {
            writer.write_all(monitor_valid_line(50.0 + f64::from(i) * 0.5, 10.0 + f64::from(i), 1500.0, 45.0).as_bytes()).unwrap();
        }
        drop(writer);
        let times = Mutex::new((0..=25).map(Duration::from_secs).collect::<std::collections::VecDeque<_>>());
        let stop = AtomicBool::new(false);
        let config = Config {
            socket: PathBuf::new(),
            visible: None,
            period: Duration::from_millis(10),
            stall: Duration::from_secs(3),
            null_stall: GPU_NULL_STALL,
            reconnect_every: Duration::from_secs(2),
            null_retry: NULL_RETRY_EVERY,
        };
        let connected = ConnectedStream { reader: BufReader::new(reader), first: None };
        let (samples, exit) = stream_phase(&config, connected, &stop, "test", &|| {
            base + times.lock().unwrap().pop_front().unwrap()
        });
        assert_eq!(samples, 25);
        assert_eq!(exit, StreamExit::Disconnected, "valid stream should never exit with NullGpuStall");
        let w = thermal::window(0.0, thermal::now_s() + 1.0);
        assert_eq!(w["gpus"][0]["samples"], 25);
        assert_eq!(w["gpus"][0]["source"], "gpu-powerd");
        assert_eq!(w["governor_mode"], "monitor");
        assert_eq!(w["governor_name"], "gpu-powerd-monitor");
    }

    struct FakeNvmlDevice {
        identity: GpuInfo,
        reading: Reading,
    }

    impl NvmlSamplerDevice for FakeNvmlDevice {
        fn identity(&self) -> &GpuInfo { &self.identity }
        fn read_sample(&self) -> Reading { self.reading }
    }

    fn dual_gpu_stream_line(a_temp: Option<f64>, b_temp: Option<f64>) -> String {
        let gpu = |index: u32, uuid: &str, temp: Option<f64>| {
            let reading = match temp {
                Some(t) => serde_json::json!({
                    "temperature_c": t,
                    "power_w": 250.0,
                    "utilization_pct": 90.0,
                    "sm_clock_mhz": 2400.0,
                    "throttle_mask": 0
                }),
                None => Value::Null,
            };
            serde_json::json!({
                "index": index,
                "uuid": uuid,
                "name": "NVIDIA RTX PRO 6000",
                "pci": format!("0000:0{}:00.0", index + 1),
                "cap_active": false,
                "limit_w": null,
                "reading": reading,
                "plan": null
            })
        };
        let mut text = serde_json::json!({
            "version": 1,
            "running": true,
            "mode": "monitor",
            "reason": "monitor",
            "cap_active": false,
            "budget_w": null,
            "gpus": [gpu(0, "GPU-aaaa-1", a_temp), gpu(1, "GPU-bbbb-2", b_temp)]
        }).to_string();
        text.push('\n');
        text
    }

    #[test]
    fn align_nvml_slots_preserves_uuid_order_when_first_gpu_is_missing_or_reordered() {
        let _ring = lock_ring();

        // Startup with no stream yet and NVML seeing only GPU-B installs [GPU-B];
        // once the stream arrives with [GPU-A, GPU-B], stream order [A, B] is restored.
        let initial_slots = align_nvml_slots(None, vec![FakeNvmlDevice {
            identity: GpuInfo { index: 0, uuid: "GPU-bbbb-2".into(), name: "B".into(), ..GpuInfo::default() },
            reading: Reading { temperature_c: Some(64), ..Reading::default() },
        }]);
        assert_eq!(thermal::uuids(), ["GPU-bbbb-2"]);
        sample_nvml_tick(&initial_slots, 1.0, 0, || None);
        let msg = parse_message(&dual_gpu_stream_line(Some(70.0), Some(65.0)), None).unwrap();
        push_stream_message(msg);
        assert_eq!(thermal::uuids(), ["GPU-aaaa-1", "GPU-bbbb-2"]);
        assert_eq!(thermal::current()["gpus"][0]["temperature_c"], 70);
        assert_eq!(thermal::current()["gpus"][1]["temperature_c"], 65);

        // Fresh install of [GPU-A, GPU-B] before any samples:
        thermal::install(vec![
            GpuInfo { index: 0, uuid: "GPU-aaaa-1".into(), name: "A".into(), ..GpuInfo::default() },
            GpuInfo { index: 1, uuid: "GPU-bbbb-2".into(), name: "B".into(), ..GpuInfo::default() },
        ]);

        // NVML only enumerates GPU-B (first GPU absent): slot 0 stays None, slot 1 gets GPU-B.
        let b_dev = FakeNvmlDevice {
            identity: GpuInfo { index: 0, uuid: "GPU-bbbb-2".into(), name: "B".into(), ..GpuInfo::default() },
            reading: Reading { temperature_c: Some(68), power_mw: Some(240_000), sm_clock_mhz: Some(2100), ..Reading::default() },
        };
        let slots = align_nvml_slots(None, vec![b_dev]);
        assert_eq!(slots.len(), 2);
        assert!(slots[0].is_none(), "missing GPU-A must occupy slot 0 as None");
        assert_eq!(slots[1].as_ref().unwrap().identity.uuid, "GPU-bbbb-2");

        sample_nvml_tick(&slots, 10.0, 0, || None);
        let c = thermal::current();
        assert_eq!(c["gpus"][0]["uuid"], "GPU-aaaa-1");
        assert!(c["gpus"][0]["sampled_s"].is_null(), "absent GPU-A must not get GPU-B's sample or a blank sample");
        assert!(c["gpus"][0]["temperature_c"].is_null());
        assert_eq!(c["gpus"][1]["uuid"], "GPU-bbbb-2");
        assert_eq!(c["gpus"][1]["sampled_s"].as_f64(), Some(10.0));
        assert_eq!(c["gpus"][1]["source"], "nvml");
        assert_eq!(c["gpus"][1]["temperature_c"], 68);

        // NVML enumerates [B, A] in reversed order: slots still align to installed [A, B].
        let slots = align_nvml_slots(None, vec![
            FakeNvmlDevice {
                identity: GpuInfo { index: 0, uuid: "GPU-bbbb-2".into(), name: "B".into(), ..GpuInfo::default() },
                reading: Reading { temperature_c: Some(66), ..Reading::default() },
            },
            FakeNvmlDevice {
                identity: GpuInfo { index: 1, uuid: "GPU-aaaa-1".into(), name: "A".into(), ..GpuInfo::default() },
                reading: Reading { temperature_c: Some(71), ..Reading::default() },
            },
        ]);
        sample_nvml_tick(&slots, 11.0, 1, || None);
        let c = thermal::current();
        assert_eq!(c["gpus"][0]["temperature_c"], 71);
        assert_eq!(c["gpus"][1]["temperature_c"], 66);
    }

    #[test]
    fn nvml_fallback_missing_first_gpu_preserves_slot_attribution_and_restores_stream_order() {
        let _ring = lock_ring();
        let tmp = TempSocketDir::new();
        let listener = UnixListener::bind(&tmp.socket).unwrap();
        let clock = Arc::new(FakeClock::new());
        let stop = Arc::new(AtomicBool::new(false));
        let (fb_entered_tx, fb_entered_rx) = std::sync::mpsc::channel::<usize>();
        let (fb_step_tx, fb_step_rx) = std::sync::mpsc::channel::<()>();
        let (fb_done_tx, fb_done_rx) = std::sync::mpsc::channel::<bool>();

        let config = Config {
            socket: tmp.socket.clone(),
            visible: None,
            period: Duration::from_millis(5),
            stall: Duration::from_secs(3),
            null_stall: GPU_NULL_STALL,
            reconnect_every: Duration::from_secs(2),
            null_retry: NULL_RETRY_EVERY,
        };

        let driver = {
            let (clock, stop) = (clock.clone(), stop.clone());
            std::thread::spawn(move || {
                let mut entries = 0usize;
                let mut fallback = |config: &Config, poll: &mut dyn FnMut() -> Option<ConnectedStream>| {
                    entries += 1;
                    fb_entered_tx.send(entries).unwrap();
                    // NVML fallback enumerates ONLY GPU-B (first GPU-A is absent from NVML).
                    let slots = align_nvml_slots(config.visible.as_deref(), vec![FakeNvmlDevice {
                        identity: GpuInfo {
                            index: 0,
                            uuid: "GPU-bbbb-2".into(),
                            name: "NVIDIA RTX PRO 6000".into(),
                            ..GpuInfo::default()
                        },
                        reading: Reading {
                            temperature_c: Some(68),
                            power_mw: Some(240_000),
                            sm_clock_mhz: Some(2100),
                            ..Reading::default()
                        },
                    }]);
                    let mut tick = 0u32;
                    while !stop.load(Ordering::Relaxed) {
                        if fb_step_rx.recv().is_err() { return None; }
                        if stop.load(Ordering::Relaxed) { return None; }
                        let reconnected = poll();
                        let got_stream = reconnected.is_some();
                        if !got_stream {
                            sample_nvml_tick(&slots, thermal::now_s(), tick, || None);
                            tick = tick.wrapping_add(1);
                        }
                        fb_done_tx.send(got_stream).unwrap();
                        if let Some(stream) = reconnected {
                            return Some(stream);
                        }
                    }
                    None
                };
                run(&config, &stop, "test", &|| clock.now(), &mut fallback);
            })
        };

        // 1. Stream starts healthy with [GPU-A (70C), GPU-B (65C)] at t = 1s.
        let mut initial_client = accept_within(&listener, Duration::from_secs(2), "initial dual-GPU stream");
        clock.wait_reads(1); // stream_phase entry at t = 0s
        clock.set(Duration::from_secs(1));
        initial_client.write_all(dual_gpu_stream_line(Some(70.0), Some(65.0)).as_bytes()).unwrap();
        let until = Instant::now() + Duration::from_secs(5);
        while thermal::current()["gpus"][1]["temperature_c"] != 65 {
            assert!(Instant::now() < until, "timed out waiting for initial dual-GPU stream frame");
            std::thread::yield_now();
        }
        assert_eq!(thermal::uuids(), ["GPU-aaaa-1", "GPU-bbbb-2"]);
        let a_pre_stall_sampled_s = thermal::current()["gpus"][0]["sampled_s"].as_f64().unwrap();

        // 2. GPU-A goes null while GPU-B stays valid for > GPU_NULL_STALL (t = 2..=12s) -> NVML fallback.
        for sec in 2..=12 {
            clock.set(Duration::from_secs(sec));
            initial_client.write_all(dual_gpu_stream_line(None, Some(66.0)).as_bytes()).unwrap();
            clock.wait_reads(1 + sec as usize);
        }
        assert_eq!(fb_entered_rx.recv_timeout(Duration::from_secs(5)).unwrap(), 1);
        drop(initial_client);

        // 3. In NVML fallback (only GPU-B enumerated): GPU-B receives 68C (nvml); GPU-A keeps its
        //    pre-stall sample untouched (never overwritten by GPU-B or bogus empty samples).
        clock.set(Duration::from_secs(13));
        fb_step_tx.send(()).unwrap();
        assert!(!fb_done_rx.recv_timeout(Duration::from_secs(5)).unwrap());
        let c = thermal::current();
        assert_eq!(thermal::uuids(), ["GPU-aaaa-1", "GPU-bbbb-2"]);
        assert_eq!(c["gpus"][0]["uuid"], "GPU-aaaa-1");
        assert_eq!(c["gpus"][0]["source"], "gpu-powerd");
        assert_eq!(c["gpus"][0]["temperature_c"], 70);
        assert_eq!(c["gpus"][0]["sampled_s"].as_f64(), Some(a_pre_stall_sampled_s));
        assert_eq!(c["gpus"][1]["uuid"], "GPU-bbbb-2");
        assert_eq!(c["gpus"][1]["source"], "nvml");
        assert_eq!(c["gpus"][1]["temperature_c"], 68);
        let w = thermal::window(0.0, thermal::now_s() + 1.0);
        assert_eq!(w["gpus"][0]["samples"], 1, "absent GPU-A must not accumulate GPU-B or blank samples");
        assert_eq!(w["gpus"][1]["samples"], 2);

        // 4. Probe while GPU-A is still null (t = 17s = 12s + 5s null_retry): stays on NVML.
        clock.set(Duration::from_secs(17));
        fb_step_tx.send(()).unwrap();
        assert!(!fb_done_rx.recv_timeout(Duration::from_secs(5)).unwrap());
        let mut partial_probe = accept_within(&listener, Duration::from_secs(2), "partial-null probe");
        partial_probe.write_all(dual_gpu_stream_line(None, Some(66.0)).as_bytes()).unwrap();
        clock.set(Duration::from_secs(18));
        fb_step_tx.send(()).unwrap();
        assert!(!fb_done_rx.recv_timeout(Duration::from_secs(5)).unwrap(),
            "stream with GPU-A still null must not recover prematurely");
        drop(partial_probe);

        // 5. Stream recovers with both [GPU-A (72C), GPU-B (67C)] at t = 23s (18s + 5s null_retry):
        //    restores stream mode in exact [GPU-A, GPU-B] order with clean per-GPU history.
        clock.set(Duration::from_secs(23));
        fb_step_tx.send(()).unwrap();
        assert!(!fb_done_rx.recv_timeout(Duration::from_secs(5)).unwrap());
        let mut recovered_client = accept_within(&listener, Duration::from_secs(2), "dual-GPU recovery stream");
        recovered_client.write_all(dual_gpu_stream_line(Some(72.0), Some(67.0)).as_bytes()).unwrap();

        let reads_before_recovery = clock.reads.load(Ordering::Acquire);
        clock.set(Duration::from_secs(24));
        fb_step_tx.send(()).unwrap();
        assert!(fb_done_rx.recv_timeout(Duration::from_secs(5)).unwrap());
        clock.wait_reads(reads_before_recovery + 3);

        assert_eq!(thermal::uuids(), ["GPU-aaaa-1", "GPU-bbbb-2"]);
        let c = thermal::current();
        assert_eq!(c["gpus"][0]["uuid"], "GPU-aaaa-1");
        assert_eq!(c["gpus"][0]["source"], "gpu-powerd");
        assert_eq!(c["gpus"][0]["temperature_c"], 72);
        assert_eq!(c["gpus"][1]["uuid"], "GPU-bbbb-2");
        assert_eq!(c["gpus"][1]["source"], "gpu-powerd");
        assert_eq!(c["gpus"][1]["temperature_c"], 67);
        let w = thermal::window(0.0, thermal::now_s() + 1.0);
        assert_eq!(w["governor_mode"], "monitor");
        assert_eq!(w["governor_name"], "gpu-powerd-monitor");
        assert_eq!(w["gpus"][0]["samples"], 2, "GPU-A has only its pre-stall (70C) and post-recovery (72C) samples");
        assert_eq!(w["gpus"][0]["temperature_c"]["mean"], 71.0);
        assert_eq!(w["gpus"][1]["samples"], 6, "GPU-B has pre-stall (65C) + 4 NVML ticks (68C) + post-recovery (67C)");
        assert_eq!(w["gpus"][1]["temperature_c"]["max"], 68.0);

        stop.store(true, Ordering::Relaxed);
        drop(recovered_client);
        let _ = fb_step_tx.send(());
        driver.join().unwrap();
    }

    /// Stream, then fallback when the publisher goes away, then the stream again on reconnect.
    #[test]
    fn stream_falls_back_to_nvml_and_returns() {
        let _ring = lock_ring();
        let tmp = TempSocketDir::new();
        let socket = tmp.socket.clone();
        // The publisher leaves by closing (EOF), so the stall bound is only a
        // hang guard: a short one would end a stream descheduled under load.
        let config = Config {
            socket: socket.clone(),
            visible: Some("GPU-bbbb".into()),
            period: Duration::from_millis(20),
            stall: Duration::from_secs(30),
            null_stall: GPU_NULL_STALL,
            reconnect_every: Duration::from_millis(20),
            null_retry: NULL_RETRY_EVERY,
        };
        let stop = Arc::new(AtomicBool::new(false));
        let sources: Arc<Mutex<Vec<&'static str>>> = Arc::default();
        let driver = {
            let (stop, sources) = (stop.clone(), sources.clone());
            std::thread::spawn(move || {
                let mut fallback = |config: &Config, poll: &mut dyn FnMut() -> Option<ConnectedStream>| {
                    sources.lock().unwrap().push("fallback");
                    while !stop.load(Ordering::Relaxed) {
                        // A fake NVML sample for the GPU the stream registered.
                        thermal::push(thermal::now_s(), Source::Nvml, &[Reading { power_limit_mw: Some(325_000), ..Reading::default() }]);
                        if let Some(stream) = poll() { return Some(stream); }
                        std::thread::sleep(config.period);
                    }
                    None
                };
                run(&config, &stop, "test", &Instant::now, &mut fallback);
            })
        };
        let wait = |what: &str, ok: &dyn Fn() -> bool| {
            let until = Instant::now() + Duration::from_secs(30);
            while !ok() { assert!(Instant::now() < until, "timed out: {what}"); std::thread::sleep(Duration::from_millis(20)); }
        };
        // No socket yet: the fallback runs (no GPUs registered, so nothing to push into).
        wait("first fallback", &|| !sources.lock().unwrap().is_empty());
        assert_eq!(sources.lock().unwrap().as_slice(), ["fallback"]);

        // The daemon appears: the loop reconnects and reads the stream. The
        // publisher stays connected after its lines until the test lets it go,
        // so the stream's state is checked while it is still the source.
        let serve = |lines: &'static [(f64, u64)]| {
            let listener = UnixListener::bind(&socket).unwrap();
            let socket = socket.clone();
            let (leave, held) = std::sync::mpsc::channel::<()>();
            let publisher = std::thread::spawn(move || {
                let (mut client, _) = listener.accept().unwrap();
                for &(power, mask) in lines {
                    client.write_all(line(power, mask, true).as_bytes()).unwrap();
                    std::thread::sleep(Duration::from_millis(50));
                }
                // Released by the test (or by its unwinding dropping `leave`).
                let _ = held.recv();
                drop(client);
                drop(listener);
                let _ = std::fs::remove_file(&socket);
            });
            (publisher, leave)
        };
        let (first, leave) = serve(&[(300.0, 0), (310.0, 0x4), (320.0, 0x4), (330.0, 0)]);
        let window = || thermal::window(0.0, thermal::now_s() + 1.0);
        wait("stream samples", &|| window()["gpus"][0]["source"] == "gpu-powerd");
        assert_eq!(thermal::uuids(), ["GPU-bbbb-2"], "only the visible GPU is registered");
        assert_eq!(window()["source"], "gpu-powerd");
        assert_eq!(window()["governor_budget_w"], 900.0);
        drop(leave);
        first.join().unwrap();

        // The publisher is gone: back to the fallback, which records NVML samples.
        wait("fallback", &|| window()["gpus"][0]["source"] == "nvml");

        // And it returns to the stream when the socket comes back.
        let (second, leave) = serve(&[(340.0, 0x4), (350.0, 0x4), (360.0, 0x4)]);
        wait("stream again", &|| window()["gpus"][0]["source"] == "gpu-powerd");
        let w = window();
        // Throttle seconds come from the reason bits: four stream samples then three more,
        // sw_power_cap active in five of them, at 1 s per sample only when spaced 1 s apart;
        // here the spacing is ~50 ms, so the estimate is the summed holds (small, positive).
        assert!(w["gpus"][0]["throttle_s"]["sw_power_cap"].as_f64().unwrap() > 0.0);
        assert_eq!(w["gpus"][0]["tlimit_margin_c"]["min"], 12.0);
        drop(leave);
        second.join().unwrap();
        stop.store(true, Ordering::Relaxed);
        driver.join().unwrap();
    }
}
