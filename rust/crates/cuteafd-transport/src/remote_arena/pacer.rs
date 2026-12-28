//! Off-path shared-port RDMA ingress monitor and adaptive pacing state machine (#852).
//!
//! When two workloads share one coordinator RoCEv2 port (for example two co-tenant servers on
//! `raptor`'s single 400 GbE `mlx5_0` port), idle-port 3-rank Spark prefix-cache restores
//! (`3 × 100 Gb/s = 300 Gb/s`) can collide with co-tenant Spark traffic, tripping coordinator
//! RX PFC pauses (`tx_prio3_pause`) and RoCE adaptive retransmits (`roce_adp_retrans`) that
//! inflate 25 MiB restores from ~0.9 ms to 50–102 ms.
//!
//! Reading two mlx5 sysfs counters takes ~370 µs, so this monitor runs off-path on one niced
//! background thread per attached port (`poll_interval = 25 ms`) and publishes a single
//! `AtomicU8` [`SharedPortState`]. Hot-path `RemoteArenaCopyEngine` submissions and CQE refills
//! read that state with one relaxed atomic load (~1 ns, zero syscalls, zero locks).
//!
//! To avoid false positives on single-server decode/prefill/restore bursts (where NIC hardware
//! `port_rcv_data` can lag in-process byte accounting at the start edge `a` due to mlx5 counter
//! caching, or lead in-process `verbs` CQE accounting at the end edge `b`), foreign RX attribution
//! evaluates `[a, b]` symmetrically once tick `c` (`b + poll_interval`) arrives using `a_prev`
//! (`a - poll_interval`):
//!
//! ```text
//! confirmed_foreign_rx(a -> b) =
//!     (nic_rx[b] - nic_rx[a])
//!   - ((own_rx_posted[c] - own_rx_completed[a_prev]) + overhead(own_rx, own_tx))
//! ```
//!
//! Any single-server verbs or RemoteArena wave crossing either edge `a` or `b` completes well
//! within `poll_interval` (`25 ms`), so the symmetric `[a_prev, c]` bound absorbs both hardware
//! counter caching lag and verbs CQE lag with zero false throttling on dedicated-port restores.
//!
//! ### Detection floor and scope
//! - **Idle own server**: external co-tenant RX above `short_foreign_rx_bytes` (`512 KiB` per
//!   `25 ms` tick, ~`168 Mb/s`) is confirmed in 3 ticks (`~75 ms`).
//! - **Busy own server**: because the symmetric `[a_prev, c]` subtraction spans 2 extra ticks of
//!   own RX plus `1/8` own RX and `1/16` own TX header/ack allowance, a *constant-rate* co-tenant
//!   is detected on foreign RX alone above ~`1.2–1.5 Gb/s` at `4 Gb/s` own RX, ~`2.9–3.6 Gb/s` at
//!   `10 Gb/s` own RX, and ~`5.5–6.9 Gb/s` at `19 Gb/s` own RX. Bursty LLM traffic (e.g. Spark
//!   reply waves) trips the short/rolling checks at lower average rates (verified live at
//!   `3.02 Gb/s` co-tenant vs `11.50 Gb/s` own RX). Below this foreign-RX floor, hardware
//!   `roce_adp_retrans` increments still escalate immediately (`Congested`) with zero confirmation
//!   delay.
//! - **Other-priority port RX**: sysfs `port_rcv_data` counts all priorities on the HCA port, so
//!   non-RoCE-prio3 ingress on the same port (for example shared-storage / SparkNest reads) is also
//!   attributed as foreign RX and briefly paces restores for `shared_hold` (`1 s`).

use crate::traffic::{local_port_own_bytes, LocalPortOwnBytes};
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Observed fabric-sharing state on a coordinator RDMA port.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum SharedPortState {
    /// Port is effectively dedicated to this process: use full idle-port derived pacing.
    Dedicated = 0,
    /// Confirmed foreign/co-tenant RDMA RX traffic observed on the same port: pace down
    /// concurrent Spark reading ranks and in-flight READ bytes to stay clear of PFC watermarks.
    SharedActive = 1,
    /// Hardware RoCE adaptive retransmit (`roce_adp_retrans`) incremented on this port: apply
    /// strictest single-rank, single-chunk read pacing until the congestion hold window clears.
    Congested = 2,
}

impl SharedPortState {
    #[inline]
    pub const fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::SharedActive,
            2 => Self::Congested,
            _ => Self::Dedicated,
        }
    }
}

/// Lock-free shared handle carrying the latest [`SharedPortState`] into hot-path copy engines.
#[derive(Debug)]
pub struct SharedPortPressure {
    state: AtomicU8,
}

impl SharedPortPressure {
    pub fn new(initial: SharedPortState) -> Self {
        Self {
            state: AtomicU8::new(initial as u8),
        }
    }

    /// Reads the current shared-port state with one relaxed atomic load (~1 ns).
    #[inline]
    pub fn state(&self) -> SharedPortState {
        SharedPortState::from_u8(self.state.load(Ordering::Relaxed))
    }

    /// Updates the published shared-port state.
    #[inline]
    pub fn set(&self, state: SharedPortState) {
        self.state.store(state as u8, Ordering::Relaxed);
    }
}

impl Default for SharedPortPressure {
    fn default() -> Self {
        Self::new(SharedPortState::Dedicated)
    }
}

/// Configuration for [`SharedPortPressureTracker`] and [`SharedPortMonitor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedPortPacerConfig {
    /// Background sysfs polling period (`25 ms` > mlx5 `10 ms` hw_counters lifespan, < 1.5% of 1 core).
    pub poll_interval: Duration,
    /// Number of prior ticks retained for the medium rolling window (`12` ticks × 25 ms = 300 ms).
    pub history_len: usize,
    /// Confirmed foreign RX threshold over one short tick (`512 KiB` / 25 ms ≈ 168 Mb/s).
    pub short_foreign_rx_bytes: u64,
    /// Confirmed foreign RX threshold over the medium rolling window (`1 MiB` / 300 ms ≈ 27 Mb/s).
    pub window_foreign_rx_bytes: u64,
    /// Hold duration after the last confirmed foreign RX activity before returning to `Dedicated`.
    /// Covers ~200–350 ms dense-attention gaps between co-tenant MoE prefill waves (#852).
    pub shared_hold: Duration,
    /// Hold duration after a `roce_adp_retrans` increment before leaving `Congested`.
    pub congested_hold: Duration,
}

impl Default for SharedPortPacerConfig {
    fn default() -> Self {
        Self {
            poll_interval: Duration::from_millis(25),
            history_len: 12,
            short_foreign_rx_bytes: 512 * 1024,
            window_foreign_rx_bytes: 1024 * 1024,
            shared_hold: Duration::from_millis(1_000),
            congested_hold: Duration::from_millis(2_000),
        }
    }
}

/// Minimal sysfs counter snapshot needed by the shared-port pressure tracker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SysfsPortCounters {
    /// Cumulative port RX bytes (`4 * counters/port_rcv_data`).
    pub nic_rx_bytes: u64,
    /// Cumulative `hw_counters/roce_adp_retrans` count when exposed by the driver.
    pub roce_adp_retrans: Option<u64>,
}

/// One combined timestamped observation of NIC sysfs counters and this process's own RDMA bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PortPressureSample {
    pub at: Instant,
    pub nic_rx_bytes: u64,
    pub own: LocalPortOwnBytes,
    pub roce_adp_retrans: Option<u64>,
}

/// Output of one [`SharedPortPressureTracker::observe`] step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedPortObservation {
    pub state: SharedPortState,
    pub confirmed_foreign_rx_bytes: u64,
    pub adp_retrans_delta: u64,
    pub counter_reset: bool,
}

fn valid_sysfs_component(name: &str) -> bool {
    !name.is_empty()
        && name != "."
        && name != ".."
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains('\0')
}

fn read_u64_file(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

fn sysfs_port_paths(sys_root: &Path, device: &str, port: u32) -> Option<(PathBuf, PathBuf)> {
    if !valid_sysfs_component(device) || port == 0 {
        return None;
    }
    let port_dir = sys_root
        .join("class/infiniband")
        .join(device)
        .join("ports")
        .join(port.to_string());
    Some((
        port_dir.join("counters/port_rcv_data"),
        port_dir.join("hw_counters/roce_adp_retrans"),
    ))
}

/// Reads `counters/port_rcv_data` (converted from 4-byte IB words to bytes) and optional
/// `hw_counters/roce_adp_retrans` for `(device, port)` under `sys_root`.
pub fn read_sysfs_port_counters(
    sys_root: &Path,
    device: &str,
    port: u32,
) -> Option<SysfsPortCounters> {
    let (rcv_path, adp_path) = sysfs_port_paths(sys_root, device, port)?;
    let rcv_words = read_u64_file(&rcv_path)?;
    let roce_adp_retrans = read_u64_file(&adp_path);
    Some(SysfsPortCounters {
        nic_rx_bytes: rcv_words.saturating_mul(4),
        roce_adp_retrans,
    })
}

/// Pure deterministic shared-port pressure state machine (no threads, clocks, or sysfs I/O).
#[derive(Debug, Clone)]
pub struct SharedPortPressureTracker {
    config: SharedPortPacerConfig,
    history: VecDeque<PortPressureSample>,
    shared_until: Option<Instant>,
    congested_until: Option<Instant>,
}

impl SharedPortPressureTracker {
    pub fn new(config: SharedPortPacerConfig) -> Self {
        let cap = config.history_len.max(1).saturating_add(3);
        Self {
            config,
            history: VecDeque::with_capacity(cap),
            shared_until: None,
            congested_until: None,
        }
    }

    /// Computes symmetrically lag-confirmed foreign RX bytes over `[a, b]` given `a_prev` (1 tick
    /// before `a`) and `c` (1 tick after `b`).
    ///
    /// Uses `c.own.rx_posted_bytes - a_prev.own.rx_completed_bytes` as an upper bound on this
    /// process's own payload ingress during `[a, b]`, plus conservative header/ACK allowance
    /// (`1/8` own RX + `1/16` own TX), absorbing both mlx5 sysfs counter-cache lag at edge `a`
    /// and verbs CQE lag at edge `b` so single-server bursts never false-trigger.
    fn confirmed_foreign_rx(
        a_prev: &PortPressureSample,
        a: &PortPressureSample,
        b: &PortPressureSample,
        c: &PortPressureSample,
    ) -> u64 {
        let d_nic_rx = b.nic_rx_bytes.saturating_sub(a.nic_rx_bytes);
        if d_nic_rx == 0 {
            return 0;
        }
        let own_rx_upper = c
            .own
            .rx_posted_bytes
            .saturating_sub(a_prev.own.rx_completed_bytes);
        let own_tx_upper = c.own.tx_bytes.saturating_sub(a_prev.own.tx_bytes);
        let own_overhead = (own_rx_upper / 8).saturating_add(own_tx_upper / 16);
        let own_allowed = own_rx_upper.saturating_add(own_overhead);
        d_nic_rx.saturating_sub(own_allowed)
    }

    fn extend_deadline(slot: &mut Option<Instant>, candidate: Instant) {
        *slot = Some(match *slot {
            Some(existing) => existing.max(candidate),
            None => candidate,
        });
    }

    /// Evaluates active hold timers at `now` without pushing a new counter sample (used when a
    /// transient sysfs read fails so stale hold timers still expire cleanly).
    pub fn expire(&mut self, now: Instant) -> SharedPortState {
        if self.congested_until.is_some_and(|until| now < until) {
            SharedPortState::Congested
        } else if self.shared_until.is_some_and(|until| now < until) {
            SharedPortState::SharedActive
        } else {
            SharedPortState::Dedicated
        }
    }

    /// Processes one timestamped sample and returns the resulting [`SharedPortObservation`].
    pub fn observe(&mut self, sample: PortPressureSample) -> SharedPortObservation {
        let mut adp_retrans_delta = 0u64;
        let mut confirmed_foreign_rx_bytes = 0u64;
        let mut counter_reset = false;

        if let Some(&prev) = self.history.back() {
            if sample.at < prev.at {
                return SharedPortObservation {
                    state: self.expire(prev.at),
                    confirmed_foreign_rx_bytes: 0,
                    adp_retrans_delta: 0,
                    counter_reset: false,
                };
            }
            if let (Some(prev_adp), Some(cur_adp)) = (prev.roce_adp_retrans, sample.roce_adp_retrans)
            {
                if cur_adp > prev_adp {
                    adp_retrans_delta = cur_adp - prev_adp;
                    Self::extend_deadline(
                        &mut self.congested_until,
                        sample.at + self.config.congested_hold,
                    );
                    Self::extend_deadline(
                        &mut self.shared_until,
                        sample.at + self.config.shared_hold,
                    );
                }
            }
            let reset = sample.nic_rx_bytes < prev.nic_rx_bytes
                || sample.own.rx_completed_bytes < prev.own.rx_completed_bytes
                || sample.own.rx_posted_bytes < prev.own.rx_posted_bytes
                || sample.own.tx_bytes < prev.own.tx_bytes;
            if reset {
                self.history.clear();
                counter_reset = true;
            }
        }

        self.history.push_back(sample);
        let max_len = self.config.history_len.max(1).saturating_add(3);
        while self.history.len() > max_len {
            self.history.pop_front();
        }

        if self.history.len() >= 4 {
            let len = self.history.len();
            let a_short_prev = self.history[len - 4];
            let a_short = self.history[len - 3];
            let b = self.history[len - 2];
            let c = self.history[len - 1];

            let short_foreign = Self::confirmed_foreign_rx(&a_short_prev, &a_short, &b, &c);
            confirmed_foreign_rx_bytes = short_foreign;
            let mut foreign_detected = short_foreign >= self.config.short_foreign_rx_bytes;

            // Medium rolling window catches sustained co-tenant traffic overlapping local decode,
            // but only refreshes the hold timer while the port is still actively receiving bytes
            // so hold recovery expires promptly once the co-tenant goes idle.
            if !foreign_detected && len >= 5 && b.nic_rx_bytes > a_short.nic_rx_bytes {
                let a_win_prev = self.history[0];
                let a_win = self.history[1];
                let win_foreign = Self::confirmed_foreign_rx(&a_win_prev, &a_win, &b, &c);
                confirmed_foreign_rx_bytes = confirmed_foreign_rx_bytes.max(win_foreign);
                if win_foreign >= self.config.window_foreign_rx_bytes {
                    foreign_detected = true;
                }
            }

            if foreign_detected {
                Self::extend_deadline(&mut self.shared_until, c.at + self.config.shared_hold);
            }
        }

        SharedPortObservation {
            state: self.expire(sample.at),
            confirmed_foreign_rx_bytes,
            adp_retrans_delta,
            counter_reset,
        }
    }
}

/// RAII background monitor polling one coordinator RDMA port off-path and updating a shared
/// [`SharedPortPressure`] atomic handle. Stops and joins its thread cleanly on [`Drop`].
pub struct SharedPortMonitor {
    pressure: Arc<SharedPortPressure>,
    stop: Arc<(Mutex<bool>, Condvar)>,
    join: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for SharedPortMonitor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedPortMonitor")
            .field("state", &self.pressure.state())
            .field("running", &self.join.is_some())
            .finish()
    }
}

impl SharedPortMonitor {
    /// Starts an off-path sysfs monitor for coordinator RDMA `(device, port)`.
    ///
    /// Returns `None` (without spawning a thread) when `counters/port_rcv_data` is unavailable
    /// under `/sys/class/infiniband/<device>/ports/<port>`, failing safe to idle-port pacing.
    pub fn start_sysfs(device: &str, port: u32, config: SharedPortPacerConfig) -> Option<Self> {
        let sys_root = Path::new("/sys");
        if read_sysfs_port_counters(sys_root, device, port).is_none() {
            tracing::warn!(
                device,
                port,
                "RemoteArena shared-port sysfs counters unavailable; retaining static idle-port pacing"
            );
            return None;
        }
        let (rcv_path, adp_path) = sysfs_port_paths(sys_root, device, port)?;
        let dev_owned = device.to_string();
        let dev_label = dev_owned.clone();
        Self::spawn_with_reader(dev_label, port, config, move || {
            // Bracket the sysfs read with before/after own-process counters so a fast restore
            // completing during the ~370 us sysfs read can never make `rx_completed` appear
            // newer than `port_rcv_data`.
            let own_before = local_port_own_bytes(&dev_owned, port);
            let rcv_words = read_u64_file(&rcv_path)?;
            let roce_adp_retrans = read_u64_file(&adp_path);
            let own_after = local_port_own_bytes(&dev_owned, port);
            let own = LocalPortOwnBytes {
                tx_bytes: own_after.tx_bytes,
                rx_completed_bytes: own_before.rx_completed_bytes,
                rx_posted_bytes: own_after.rx_posted_bytes.max(own_before.rx_completed_bytes),
            };
            Some(PortPressureSample {
                at: Instant::now(),
                nic_rx_bytes: rcv_words.saturating_mul(4),
                own,
                roce_adp_retrans,
            })
        })
    }

    /// Spawns a monitor driven by a custom sample reader (used by production sysfs polling and
    /// deterministic unit tests).
    pub fn spawn_with_reader<F>(
        device: String,
        port: u32,
        config: SharedPortPacerConfig,
        mut read_sample: F,
    ) -> Option<Self>
    where
        F: FnMut() -> Option<PortPressureSample> + Send + 'static,
    {
        let pressure = Arc::new(SharedPortPressure::new(SharedPortState::Dedicated));
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let poll_interval = config.poll_interval.max(Duration::from_millis(1));

        let pressure_bg = Arc::clone(&pressure);
        let stop_bg = Arc::clone(&stop);
        let join = thread::Builder::new()
            .name("ra-port-pacer".into())
            .spawn(move || {
                crate::traffic::background_priority();
                let mut tracker = SharedPortPressureTracker::new(config);
                let mut last_state = SharedPortState::Dedicated;
                loop {
                    let (next_state, foreign_rx, adp_delta) = match read_sample() {
                        Some(sample) => {
                            let obs = tracker.observe(sample);
                            (
                                obs.state,
                                obs.confirmed_foreign_rx_bytes,
                                obs.adp_retrans_delta,
                            )
                        }
                        None => (tracker.expire(Instant::now()), 0, 0),
                    };
                    if next_state != last_state {
                        pressure_bg.set(next_state);
                        tracing::info!(
                            device = %device,
                            port,
                            from = ?last_state,
                            to = ?next_state,
                            confirmed_foreign_rx_bytes = foreign_rx,
                            adp_retrans_delta = adp_delta,
                            "RemoteArena shared-port pacing state changed"
                        );
                        last_state = next_state;
                    }
                    let (mu, cv) = &*stop_bg;
                    let guard = mu.lock().unwrap_or_else(|e| e.into_inner());
                    if *guard {
                        break;
                    }
                    let (guard, _) = cv
                        .wait_timeout(guard, poll_interval)
                        .unwrap_or_else(|e| e.into_inner());
                    if *guard {
                        break;
                    }
                }
            })
            .ok()?;

        Some(Self {
            pressure,
            stop,
            join: Some(join),
        })
    }

    /// Returns the lock-free [`SharedPortPressure`] handle updated by this monitor.
    pub fn pressure(&self) -> Arc<SharedPortPressure> {
        Arc::clone(&self.pressure)
    }

    /// Reads the latest observed [`SharedPortState`].
    #[inline]
    pub fn state(&self) -> SharedPortState {
        self.pressure.state()
    }
}

impl Drop for SharedPortMonitor {
    fn drop(&mut self) {
        let (mu, cv) = &*self.stop;
        {
            let mut stopped = mu.lock().unwrap_or_else(|e| e.into_inner());
            *stopped = true;
            cv.notify_all();
        }
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
        // The process-wide port budget may outlive the last attached engine. A later
        // attach without readable counters must not inherit a frozen congestion signal.
        self.pressure.set(SharedPortState::Dedicated);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    fn mk_sample(
        base: Instant,
        ms: u64,
        nic_rx_bytes: u64,
        own_rx_completed: u64,
        own_rx_posted: u64,
        own_tx: u64,
        adp: Option<u64>,
    ) -> PortPressureSample {
        PortPressureSample {
            at: base + Duration::from_millis(ms),
            nic_rx_bytes,
            own: LocalPortOwnBytes {
                tx_bytes: own_tx,
                rx_completed_bytes: own_rx_completed,
                rx_posted_bytes: own_rx_posted,
            },
            roce_adp_retrans: adp,
        }
    }

    #[test]
    fn single_server_decode_prefill_and_restore_never_false_trigger() {
        let cfg = SharedPortPacerConfig::default();
        let mut tracker = SharedPortPressureTracker::new(cfg);
        let t0 = Instant::now();

        let mut nic_rx = 1_000_000u64;
        let mut own_rx_c = 0u64;
        let mut own_rx_p = 0u64;
        let mut own_tx = 0u64;

        // Baseline tick.
        let obs = tracker.observe(mk_sample(t0, 0, nic_rx, own_rx_c, own_rx_p, own_tx, Some(10)));
        assert_eq!(obs.state, SharedPortState::Dedicated);

        // 1) Continuous single-server C6 decode (~4 Gb/s = 12.5 MiB / 25 ms, ~2% headers + ACKs).
        for step in 1..=20u64 {
            let payload = 12 * 1024 * 1024 + 512 * 1024;
            let hdr_and_ack = payload / 25; // 4% total NIC overhead
            nic_rx += payload + hdr_and_ack;
            own_rx_c += payload;
            own_rx_p += payload;
            own_tx += payload;
            let obs = tracker.observe(mk_sample(
                t0,
                step * 25,
                nic_rx,
                own_rx_c,
                own_rx_p,
                own_tx,
                Some(10),
            ));
            assert_eq!(
                obs.state,
                SharedPortState::Dedicated,
                "single-server decode step {step} false-triggered (foreign={})",
                obs.confirmed_foreign_rx_bytes
            );
        }

        // 2) Single-server 30 MiB 4K prefill wave landing RIGHT across tick 21 (NIC sees 15 MiB
        //    before verbs CQE calls traffic.received(); full 30 MiB completes before tick 22).
        let half_wave = 15 * 1024 * 1024;
        let full_wave = 30 * 1024 * 1024;
        own_tx += full_wave;
        nic_rx += half_wave + half_wave / 40;
        let obs21 = tracker.observe(mk_sample(t0, 21 * 25, nic_rx, own_rx_c, own_rx_p, own_tx, Some(10)));
        assert_eq!(obs21.state, SharedPortState::Dedicated);

        nic_rx += half_wave + half_wave / 40;
        own_rx_c += full_wave;
        own_rx_p += full_wave;
        let obs22 = tracker.observe(mk_sample(t0, 22 * 25, nic_rx, own_rx_c, own_rx_p, own_tx, Some(10)));
        assert_eq!(obs22.state, SharedPortState::Dedicated);

        // 3) Single-server 25 MiB RemoteArena restore crossing tick 23 (4 MiB posted ahead of NIC,
        //    remaining 21 MiB completes in tick 24).
        let posted_ahead = 4 * 1024 * 1024;
        let landed_first = 2 * 1024 * 1024;
        let restore_total = 25 * 1024 * 1024;
        own_rx_p += posted_ahead;
        nic_rx += landed_first + landed_first / 50;
        let obs23 = tracker.observe(mk_sample(t0, 23 * 25, nic_rx, own_rx_c, own_rx_p, own_tx, Some(10)));
        assert_eq!(obs23.state, SharedPortState::Dedicated);

        own_rx_p += restore_total - posted_ahead;
        own_rx_c += restore_total;
        nic_rx += (restore_total - landed_first) + (restore_total - landed_first) / 50;
        let obs24 = tracker.observe(mk_sample(t0, 24 * 25, nic_rx, own_rx_c, own_rx_p, own_tx, Some(10)));
        assert_eq!(obs24.state, SharedPortState::Dedicated);

        // Next quiet ticks after the restore also remain Dedicated.
        for step in 25..=30u64 {
            let obs = tracker.observe(mk_sample(
                t0,
                step * 25,
                nic_rx,
                own_rx_c,
                own_rx_p,
                own_tx,
                Some(10),
            ));
            assert_eq!(obs.state, SharedPortState::Dedicated);
        }

        // 4) mlx5 sysfs start-edge lag: our own 25 MiB restore finishes BEFORE tick 31 so
        //    own_rx_completed jumps at tick 31, while cached sysfs port_rcv_data only flushes
        //    at tick 32. Symmetric [a_prev, c] bound must absorb this with ZERO false triggers.
        own_rx_p += restore_total;
        own_rx_c += restore_total;
        assert_eq!(
            tracker
                .observe(mk_sample(t0, 31 * 25, nic_rx, own_rx_c, own_rx_p, own_tx, Some(10)))
                .state,
            SharedPortState::Dedicated
        );
        nic_rx += restore_total + restore_total / 50;
        for step in 32..=36u64 {
            let obs = tracker.observe(mk_sample(
                t0,
                step * 25,
                nic_rx,
                own_rx_c,
                own_rx_p,
                own_tx,
                Some(10),
            ));
            assert_eq!(
                obs.state,
                SharedPortState::Dedicated,
                "mlx5 sysfs start-edge lag step {step} false-triggered (foreign={})",
                obs.confirmed_foreign_rx_bytes
            );
        }
    }

    #[test]
    fn cotenant_foreign_rx_triggers_shared_active_holds_across_gaps_and_recovers() {
        let cfg = SharedPortPacerConfig::default();
        let mut tracker = SharedPortPressureTracker::new(cfg);
        let t0 = Instant::now();

        // Ticks 0..1: quiet baseline (a_prev and a).
        assert_eq!(
            tracker
                .observe(mk_sample(t0, 0, 10_000, 0, 0, 0, Some(0)))
                .state,
            SharedPortState::Dedicated
        );
        assert_eq!(
            tracker
                .observe(mk_sample(t0, 25, 10_000, 0, 0, 0, Some(0)))
                .state,
            SharedPortState::Dedicated
        );
        // Tick 2 (50 ms): co-tenant 1x3 decode (~2 Gb/s = 6 MiB in 25 ms).
        let burst = 6 * 1024 * 1024;
        assert_eq!(
            tracker
                .observe(mk_sample(t0, 50, 10_000 + burst, 0, 0, 0, Some(0)))
                .state,
            SharedPortState::Dedicated
        );
        // Tick 3 (75 ms): 1-tick confirmation proves 6 MiB foreign RX -> SharedActive!
        let obs3 = tracker.observe(mk_sample(t0, 75, 10_000 + burst, 0, 0, 0, Some(0)));
        assert_eq!(obs3.state, SharedPortState::SharedActive);
        assert_eq!(obs3.confirmed_foreign_rx_bytes, burst);

        // Co-tenant goes quiet for 350+ ms (dense-attention gap): stays SharedActive throughout.
        let mut ms = 100;
        while ms < 1_075 {
            let obs = tracker.observe(mk_sample(t0, ms, 10_000 + burst, 0, 0, 0, Some(0)));
            assert_eq!(obs.state, SharedPortState::SharedActive, "dropped early at {ms} ms");
            ms += 25;
        }
        // At 1075 ms (exact 1000 ms after tick 3 confirmation at 75 ms): recovers cleanly to Dedicated!
        let recovered = tracker.observe(mk_sample(t0, 1_075, 10_000 + burst, 0, 0, 0, Some(0)));
        assert_eq!(recovered.state, SharedPortState::Dedicated);
    }

    #[test]
    fn cotenant_overlapping_active_local_decode_triggers_via_rolling_window() {
        let cfg = SharedPortPacerConfig::default();
        let mut tracker = SharedPortPressureTracker::new(cfg);
        let t0 = Instant::now();

        let mut nic_rx = 0u64;
        let mut own_rx = 0u64;
        let mut own_tx = 0u64;

        // Both this server and a co-tenant run 4 Gb/s decode simultaneously (12.5 MiB/tick each).
        let local_tick = 12 * 1024 * 1024 + 512 * 1024;
        let foreign_tick = 12 * 1024 * 1024 + 512 * 1024;
        let mut triggered_step = None;
        for step in 0..=15u64 {
            let obs = tracker.observe(mk_sample(t0, step * 25, nic_rx, own_rx, own_rx, own_tx, Some(0)));
            if obs.state == SharedPortState::SharedActive && triggered_step.is_none() {
                triggered_step = Some(step);
            }
            nic_rx += local_tick + foreign_tick + (local_tick + foreign_tick) / 50;
            own_rx += local_tick;
            own_tx += local_tick;
        }
        assert!(
            triggered_step.is_some_and(|s| s <= 6),
            "expected prompt SharedActive detection during dual-server decode, got {triggered_step:?}"
        );
    }

    #[test]
    fn adp_retrans_escalates_immediately_and_counter_reset_never_false_triggers() {
        let cfg = SharedPortPacerConfig::default();
        let mut tracker = SharedPortPressureTracker::new(cfg);
        let t0 = Instant::now();

        assert_eq!(
            tracker
                .observe(mk_sample(t0, 0, 500_000, 0, 0, 0, Some(5)))
                .state,
            SharedPortState::Dedicated
        );
        // Hardware retransmit increments immediately on tick 1 -> Congested with zero lag.
        let obs1 = tracker.observe(mk_sample(t0, 25, 500_000, 0, 0, 0, Some(7)));
        assert_eq!(obs1.state, SharedPortState::Congested);
        assert_eq!(obs1.adp_retrans_delta, 2);

        // Counter reset while congested resets history cleanly without panicking or fabricating delta.
        let obs_reset = tracker.observe(mk_sample(t0, 50, 1_000, 0, 0, 0, Some(0)));
        assert!(obs_reset.counter_reset);
        assert_eq!(obs_reset.adp_retrans_delta, 0);
        assert_eq!(obs_reset.state, SharedPortState::Congested);

        // Still Congested at 2000 ms, then drops to Dedicated at 2025 ms (2000 ms after tick 1).
        assert_eq!(tracker.expire(t0 + Duration::from_millis(2_000)), SharedPortState::Congested);
        assert_eq!(tracker.expire(t0 + Duration::from_millis(2_025)), SharedPortState::Dedicated);
    }

    #[test]
    fn sysfs_reader_parses_words_optional_adp_retrans_and_rejects_bad_device_names() {
        let root = std::env::temp_dir().join(format!("ra-pacer-sysfs-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let port = root.join("class/infiniband/mlx5_0/ports/1");
        fs::create_dir_all(port.join("counters")).unwrap();
        fs::create_dir_all(port.join("hw_counters")).unwrap();
        fs::write(port.join("counters/port_rcv_data"), "1234567890123\n").unwrap();
        fs::write(port.join("hw_counters/roce_adp_retrans"), "42\n").unwrap();

        let snap = read_sysfs_port_counters(&root, "mlx5_0", 1).unwrap();
        assert_eq!(snap.nic_rx_bytes, 1_234_567_890_123u64 * 4);
        assert_eq!(snap.roce_adp_retrans, Some(42));

        // Missing hw_counters/roce_adp_retrans stays None rather than failing or fabricating 0.
        fs::remove_file(port.join("hw_counters/roce_adp_retrans")).unwrap();
        let snap2 = read_sysfs_port_counters(&root, "mlx5_0", 1).unwrap();
        assert_eq!(snap2.nic_rx_bytes, 1_234_567_890_123u64 * 4);
        assert_eq!(snap2.roce_adp_retrans, None);

        // Invalid device names and port 0 fail closed.
        assert!(read_sysfs_port_counters(&root, "../etc", 1).is_none());
        assert!(read_sysfs_port_counters(&root, "", 1).is_none());
        assert!(read_sysfs_port_counters(&root, "mlx5_0", 0).is_none());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn monitor_thread_publishes_state_and_stops_cleanly_on_drop() {
        let cfg = SharedPortPacerConfig {
            poll_interval: Duration::from_millis(5),
            shared_hold: Duration::from_millis(500),
            congested_hold: Duration::from_millis(500),
            ..SharedPortPacerConfig::default()
        };
        let tick = Arc::new(AtomicUsize::new(0));
        let tick_bg = Arc::clone(&tick);
        let monitor = SharedPortMonitor::spawn_with_reader(
            "mock_ib0".into(),
            1,
            cfg,
            move || {
                let n = tick_bg.fetch_add(1, AtomicOrdering::Relaxed);
                let nic_rx = if n < 2 { 0 } else { 4 * 1024 * 1024 };
                Some(PortPressureSample {
                    at: Instant::now(),
                    nic_rx_bytes: nic_rx,
                    own: LocalPortOwnBytes::default(),
                    roce_adp_retrans: Some(0),
                })
            },
        )
        .expect("spawn_with_reader should start");

        let pressure = monitor.pressure();
        let deadline = Instant::now() + Duration::from_secs(5);
        while pressure.state() != SharedPortState::SharedActive {
            assert!(Instant::now() < deadline, "monitor did not publish SharedActive");
            thread::sleep(Duration::from_millis(5));
        }

        // Dropping the monitor wakes the condvar and joins cleanly without hanging.
        let drop_start = Instant::now();
        drop(monitor);
        let drop_elapsed = drop_start.elapsed();
        assert!(
            drop_elapsed < Duration::from_secs(5),
            "monitor drop took too long ({drop_elapsed:?})"
        );
    }
}
