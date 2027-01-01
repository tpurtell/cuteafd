//! `cuteafd bench smoke --matrix FILE`: release prep. For each matrix entry
//! (family, checkpoint/quant, hardware, launcher options) it writes a config,
//! launches it with ./run.sh, waits for readiness, runs the Release smoke
//! profile through the server's own runner, exports the report, tears the
//! launch down and moves on, past failures. Entries on disjoint hardware run
//! side by side (taking the shared lock files for the hardware they use, unless
//! a parent names locks it already holds in CUTEAFD_HW_LOCKS_HELD). Prelaunch
//! hooks still run immediately before each entry launches under those locks.
//! Finished entries are remembered per build so an interrupted matrix resumes.
//! SIGTERM, SIGINT or SIGHUP cancels the run: every launched entry's launcher
//! is stopped and its containers removed (bounded, see [`CANCEL_TEARDOWN_S`])
//! before the process exits non-zero and its hardware locks are released.
use crate::report::Report;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::os::unix::process::CommandExt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, clap::Args)]
pub struct SmokeArgs {
    /// The matrix (JSON): {"build", "profile", "defaults": {...}, "entries": [{...}]}.
    #[arg(long)]
    pub matrix: PathBuf,
    /// Repository root: ./run.sh lives here and reports go to <out-root>/benchmarks/....
    #[arg(long, default_value = ".")]
    pub repo: PathBuf,
    /// Where `benchmarks/` is written (default: --repo).
    #[arg(long)]
    pub out_root: Option<PathBuf>,
    /// State, generated configs and logs (resume reads it).
    #[arg(long, default_value = "~/.cache/cuteafd/bench/smoke")]
    pub state: String,
    /// Entries run at once on disjoint hardware.
    #[arg(long, default_value_t = 2)]
    pub parallel: usize,
    /// Build label the entries run (default: the matrix's "build", else the repo HEAD).
    #[arg(long)]
    pub build: Option<String>,
    /// Run only these entries (comma-separated names).
    #[arg(long, value_delimiter = ',')]
    pub only: Option<Vec<String>>,
    /// Re-run entries already done for this build.
    #[arg(long)]
    pub force: bool,
    /// Print the plan and exit.
    #[arg(long)]
    pub dry_run: bool,
    /// Print the hardware lock set these entries would take, then exit without
    /// launching anything. Under an enclosing `hwlock.py` hold this is the set
    /// the hold must already cover.
    #[arg(long)]
    pub print_locks: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Matrix {
    #[serde(default)]
    pub build: Option<String>,
    #[serde(default)]
    pub profile: Option<String>,
    #[serde(default)]
    pub defaults: Entry,
    pub entries: Vec<Entry>,
    /// Historical exports only; never scheduled as launches.
    #[serde(default)]
    pub retired: Vec<crate::publish::Retired>,
}

/// One launch. Unset fields come from the matrix defaults.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Entry {
    #[serde(default)]
    pub name: String,
    /// Family id (deepseek_v41 launches through run.sh's own path and runs alone).
    #[serde(default)]
    pub family: Option<String>,
    /// Base config file (relative to --repo).
    #[serde(default)]
    pub config: Option<String>,
    /// Config keys set on top of the base (MODEL_ID, SPARK_COUNT, ADDR, ...).
    #[serde(default)]
    pub set: BTreeMap<String, String>,
    /// Extra ./run.sh arguments (e.g. ["--wip", "bench"]).
    #[serde(default)]
    pub run_args: Option<Vec<String>>,
    /// Coordinator GPUs (host indices) and Spark hosts the launch uses.
    #[serde(default)]
    pub gpus: Option<Vec<u32>>,
    #[serde(default)]
    pub sparks: Option<Vec<String>>,
    /// Seconds allowed for the launch to become ready.
    #[serde(default)]
    pub timeout_s: Option<u64>,
    /// Seconds allowed for the benchmark run once ready (default 900), per
    /// same-server pass when `sweep_passes` is above 1.
    #[serde(default)]
    pub run_timeout_s: Option<u64>,
    /// A saved expert use (`expert-use-*.json`) to start from; each start gets its own copy. Without it, none. The run keeps
    /// a copy in its state folder and refuses to go on with another content.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_use: Option<PathBuf>,
    /// Runs with nothing else at once (default: deepseek_v41 entries).
    #[serde(default)]
    pub exclusive: Option<bool>,
    /// A profile name, or `panels:a,b` for those panels alone.
    #[serde(default)]
    pub profile: Option<String>,
    /// Collect fabric telemetry; release cards enable it unless explicitly disabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fabric: Option<bool>,
    /// Optional argv hooks, run only while smoke owns this card's locks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precheck: Option<Hook>,
    /// Bounded setup after acquiring hardware locks, before the launcher starts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prelaunch: Option<Hook>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observer: Option<Hook>,
    /// Client-side code-decode sweep after the profile (`[1, 16]`), written to
    /// `sweep.json` beside the report; see `crate::sweep`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub levels: Option<Vec<usize>>,
    /// Re-measure C1 after the widest sweep level (post-load C1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_load_c1: Option<bool>,
    /// Make that post-load C1 re-send the levels C1's exact prompts (needs
    /// `PREFIX_CACHE_ENTRIES=0`: the sweep fails if a repeat hits the cache).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub post_load_repeat: Option<bool>,
    /// Cold prefill at these prompt lengths, in the same sweep (`[8192]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_lengths: Option<Vec<u64>>,
    /// Each prefill point's timed request re-sends its warm-up's corpus behind
    /// a fresh nonce (nominal warm: the same table rows, no prefix-cache reuse).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_repeat: Option<bool>,
    /// Idle seconds between each ordinary prefill warm-up and timed request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_idle_seconds: Option<f64>,
    /// A cold purge run before each prefill point's warm-up and again before its
    /// timed request (e.g. `nest drop-caches`); the window's own hooks are untouched.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_purge: Option<Hook>,
    /// Output tokens per sweep decode request (default `crate::sweep::TOKENS`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sweep_tokens: Option<u64>,
    /// Cold C1 prose cells with explicit contexts and corpus seeds (default seed 4242).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sweep_c1: Option<crate::sweep::C1Options>,
    /// Warmed verify-only exact-shape timing (`crate::sweep_verify`) instead of decode levels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sweep_verify: Option<crate::sweep_verify::VerifyOptions>,
    /// `false` runs explicit panels without the server's baseline (basic card
    /// + quick quality); default true. Needs a server build that honours it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline: Option<bool>,
    /// Attest a panel-only matched run on either a current or a frozen server.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_panel_window: Option<bool>,
    /// A measurement window around the timed part of the sweep (needs levels or
    /// prefill_lengths), e.g. a profiler's capture range.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<Window>,
    /// A `spec_lossless_set` case file (absolute, or relative to --repo); default: the shipped set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lossless_set: Option<String>,
    /// Opt-in full-vocabulary row dumps for selected lossless cases (needs PROBE_DUMP_ROOT).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lossless_dump: Option<crate::panels::lossless::RowDump>,
    /// `spec_lossless_set` cases in flight at once per arm (default 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lossless_concurrency: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_lengths: Option<Vec<u64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_levels: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_suffix: Option<u64>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub panel_config: crate::panel_config::PanelConfigs,
    /// Same-server passes (default 1): the client-side sweep runs this many
    /// times against one launch, and the server's `context_load` panel runs
    /// this many passes (`RunOptions::passes`). `sweep.json` keeps every pass
    /// under `passes`; its top level is the final pass.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sweep_passes: Option<u32>,
    /// Per-window contamination thresholds (CPU PSI, graph captures), bounded
    /// dirty-window retries, and per-level repeats for decode/prefill sweeps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sweep_window: Option<crate::sweep::WindowPolicy>,
}

/// Most same-server passes an entry may ask for (the server caps panel passes at 20).
pub const MAX_SWEEP_PASSES: u32 = 20;

/// `open` runs once after the sweep's first warm-up, just before its first
/// timed request; `close` runs when the sweep ends (passed or failed) and again
/// before teardown if it has not succeeded yet. Both run to completion while
/// the server is up; a failure fails the entry.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Window {
    pub open: Hook,
    pub close: Hook,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Hook {
    pub argv: Vec<String>,
    pub timeout_s: u64,
    /// Grace after the observer stop signal, still bounded by the total timeout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_timeout_s: Option<u64>,
    /// Observer errors are diagnostic unless explicitly required.
    #[serde(default)]
    pub required: bool,
    /// Optional bounded cleanup for external resources (e.g. sampler containers).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cleanup: Option<Vec<String>>,
}

// Each hook gets a process group so subprocesses cannot survive lock release.
struct HookChild {
    child: Child,
    deadline: Instant,
    finish_timeout: Duration,
    stop: PathBuf,
    cleanup: Option<Vec<String>>,
    inflight: Arc<Inflight>,
}

impl HookChild {
    fn spawn(hook: &Hook, url: &str, config: &Path, log: &Path, kind: &str, inflight: &Arc<Inflight>) -> Result<Self> {
        if hook.argv.is_empty() || hook.timeout_s == 0 || hook.timeout_s > 7200 {
            bail!("{kind} hook needs argv and timeout_s in 1..=7200");
        }
        let finish_timeout = Duration::from_secs(hook.finish_timeout_s.unwrap_or(5));
        if finish_timeout.is_zero() || finish_timeout.as_secs() > 7200 {
            bail!("{kind} hook finish_timeout_s must be in 1..=7200");
        }
        let stop = log.with_extension(format!("{kind}.stop"));
        let _ = std::fs::remove_file(&stop);
        let output = File::create(log.with_extension(format!("{kind}.log")))?;
        // Registered under the lock a cancellation snapshots, so none is missed.
        let mut hooks = inflight.hooks.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(signal) = inflight.cancelled() {
            bail!("{kind} hook not started: {}", Cancelled(signal));
        }
        let child = Command::new("timeout").args(["--kill-after=1s", &format!("{}s", hook.timeout_s)])
            .args(&hook.argv)
            .env("CUTEAFD_SMOKE_URL", url).env("CUTEAFD_SMOKE_CONFIG", config)
            .env("CUTEAFD_SMOKE_STOP", &stop)
            .stdout(output.try_clone()?).stderr(output).process_group(0).spawn()
            .with_context(|| format!("starting {kind} hook"))?;
        hooks.insert(child.id(), hook.cleanup.clone());
        drop(hooks);
        Ok(Self { child, deadline: Instant::now() + Duration::from_secs(hook.timeout_s), finish_timeout, stop,
            cleanup: hook.cleanup.clone(), inflight: inflight.clone() })
    }

    fn wait(&mut self) -> Result<()> {
        loop {
            if let Some(status) = self.child.try_wait()? {
                if !status.success() { bail!("hook exited {status}"); }
                return Ok(());
            }
            if Instant::now() >= self.deadline { bail!("hook timed out"); }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn finish(&mut self) -> Result<()> {
        if let Some(status) = self.child.try_wait()? {
            if !status.success() { bail!("observer exited {status}"); }
            return Ok(());
        }
        if Instant::now() >= self.deadline { bail!("observer timed out"); }
        std::fs::write(&self.stop, b"stop\n")?;
        self.deadline = self.deadline.min(Instant::now() + self.finish_timeout);
        self.wait()
    }
}

impl Drop for HookChild {
    fn drop(&mut self) {
        // Unregistered before it is reaped: a cancellation never signals a reused pid.
        self.inflight.hooks.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.child.id());
        // Kill the group, including an exited hook's descendants, before locks release.
        kill_group(self.child.id(), "KILL");
        let _ = self.child.wait();
        hook_cleanup(&self.cleanup);
    }
}

/// A hook's bounded cleanup command (idempotent: a cancellation may run it too).
fn hook_cleanup(cleanup: &Option<Vec<String>>) {
    if let Some(argv) = cleanup.as_ref().filter(|argv| !argv.is_empty()) {
        let _ = Command::new("timeout").args(["--kill-after=1s", "10s"]).args(argv)
            .stdout(Stdio::null()).stderr(Stdio::null()).status();
    }
}

/// Sends SIG (a `kill` name, e.g. TERM) to process group `pgid`.
fn kill_group(pgid: u32, signal: &str) {
    let _ = Command::new("/bin/kill").args([&format!("-{signal}"), "--", &format!("-{pgid}")])
        .stdout(Stdio::null()).stderr(Stdio::null()).status();
}

/// A smoke run stopped by SIGTERM, SIGINT or SIGHUP (the signal number). The
/// CLI exits 128 + the signal once every launched entry is torn down.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("cancelled by {}", signal_name(*.0))]
pub struct Cancelled(pub i32);

fn signal_name(signal: i32) -> String {
    match signal {
        signal_hook::consts::SIGTERM => "SIGTERM".into(),
        signal_hook::consts::SIGINT => "SIGINT".into(),
        signal_hook::consts::SIGHUP => "SIGHUP".into(),
        other => format!("signal {other}"),
    }
}

/// Wall-clock bound (seconds) on a cancelled run's cleanup: hooks killed,
/// launchers stopped, then every launched entry's coordinator and Spark
/// workers removed, all in parallel and each command bounded. It stays under
/// systemd's default TimeoutStopSec (90 s) and hwlock.py's stop grace (80 s),
/// so the hardware locks are released only after the containers are gone.
const CANCEL_TEARDOWN_S: u64 = 60;
/// How long a signalled launcher (./run.sh) may take to exit before SIGKILL.
const LAUNCHER_GRACE_S: u64 = 5;
/// Bounds (seconds) on each cancelled-teardown step: `docker inspect`, the
/// graceful `docker stop -t`, `docker logs` and `docker rm -f`; `timeout`
/// adds [`KILL_AFTER_S`] to each.
const INSPECT_S: u64 = 4;
/// Launch-time marker checks in flight at once.
const MARKER_CHECKS: usize = 16;
const STOP_S: u64 = 12;
const LOGS_S: u64 = 5;
const RM_S: u64 = 10;
/// After a failed `rm` or a still-present container, absence is re-polled for
/// at most this long in total (dockerd keeps removing in the background under
/// host load); an iteration starts only if it can finish inside the budget.
const ABSENT_POLL_S: u64 = 60;
const POLL_SLEEP_S: u64 = 3;
const KILL_AFTER_S: u64 = 1;
// Cancellation shares its original deadline with polling; do not extend the
// 60/75/80/90 s smoke/parent/hwlock/systemd stop chain for a slow daemon.
const _: () = assert!(LAUNCHER_GRACE_S + INSPECT_S + (STOP_S + 5) + LOGS_S + RM_S + 4 * KILL_AFTER_S < CANCEL_TEARDOWN_S);

/// Programs teardown runs (tests substitute logging fakes).
#[derive(Debug, Clone)]
struct Tools {
    docker: PathBuf,
    ssh: PathBuf,
    instances: PathBuf,
    absence_window: Duration,
    poll_interval: Duration,
    ps: Option<(PathBuf, PathBuf)>,
}

impl Default for Tools {
    fn default() -> Self {
        Self { docker: "docker".into(), ssh: "ssh".into(), instances: expand("~/.cache/cuteafd/instances"),
            absence_window: Duration::from_secs(ABSENT_POLL_S), poll_interval: Duration::from_secs(POLL_SLEEP_S),
            ps: None }
    }
}

/// An entry whose launcher started: its containers exist until teardown.
struct Launch {
    launcher: Child,
    config: PathBuf,
    log: PathBuf,
    lease_env: Option<LeaseEnv>,
    spark_hosts: Option<Vec<String>>,
}

/// What a cancellation must undo, shared by the scheduler and entry threads:
/// the signal that cancelled the run (0 while running), launched entries (an
/// entry stays here until its own teardown finished) and live hook process
/// groups with their cleanup commands.
#[derive(Default)]
struct Inflight {
    signal: Arc<AtomicUsize>,
    launches: Mutex<BTreeMap<String, Launch>>,
    hooks: Mutex<BTreeMap<u32, Option<Vec<String>>>>,
    drained: std::sync::atomic::AtomicBool,
    tools: Tools,
}

impl Inflight {
    /// Routes SIGTERM, SIGINT and SIGHUP to the cancel flag (the first one
    /// wins; repeats, e.g. systemd's cgroup-wide SIGTERM plus a parent
    /// forwarding its own, change nothing).
    fn install(&self) -> Result<()> {
        use signal_hook::consts::{SIGHUP, SIGINT, SIGTERM};
        self.register(&[SIGTERM, SIGINT, SIGHUP])
    }

    fn register(&self, signals: &[i32]) -> Result<()> {
        for &signal in signals {
            // A plain flag, never the default action: a repeated signal must not
            // cut a running teardown short (systemd's own SIGKILL bounds it).
            signal_hook::flag::register_usize(signal, self.signal.clone(), signal as usize)
                .with_context(|| format!("installing the {} handler", signal_name(signal)))?;
        }
        Ok(())
    }

    fn cancelled(&self) -> Option<i32> {
        match self.signal.load(Ordering::SeqCst) {
            0 => None,
            signal => Some(signal as i32),
        }
    }

    #[cfg(test)]
    fn cancel(&self, signal: i32) {
        let _ = self.signal.compare_exchange(0, signal as usize, Ordering::SeqCst, Ordering::SeqCst);
    }

    /// Starts `command` as entry `name`'s launcher, in its own process group
    /// so a cancellation can stop it and everything it started. Refused once
    /// cancelled: a launch never begins after the cancellation's snapshot.
    #[cfg(test)]
    fn launch(&self, name: &str, command: &mut Command, config: &Path, log: &Path, lease_env: Option<LeaseEnv>) -> Result<()> {
        self.launch_with_hosts(name, command, config, log, lease_env, None)
    }

    fn launch_with_hosts(
        &self,
        name: &str,
        command: &mut Command,
        config: &Path,
        log: &Path,
        lease_env: Option<LeaseEnv>,
        spark_hosts: Option<Vec<String>>,
    ) -> Result<()> {
        let mut launches = self.launches.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(signal) = self.cancelled() {
            return Err(Cancelled(signal).into());
        }
        let launcher = command.process_group(0).spawn().context("starting ./run.sh")?;
        launches.insert(name.into(), Launch { launcher, config: config.into(), log: log.into(), lease_env, spark_hosts });
        Ok(())
    }

    /// The launcher's exit status, once it exited.
    fn launcher_status(&self, name: &str) -> Result<Option<std::process::ExitStatus>> {
        let mut launches = self.launches.lock().unwrap_or_else(|e| e.into_inner());
        let launch = launches.get_mut(name).context("launcher not registered")?;
        Ok(launch.launcher.try_wait()?)
    }

    /// Stops entry `name`'s launcher and its process group (TERM, then KILL).
    fn stop_launcher(&self, name: &str) {
        let pgid = {
            let mut launches = self.launches.lock().unwrap_or_else(|e| e.into_inner());
            let Some(launch) = launches.get_mut(name) else { return };
            if !matches!(launch.launcher.try_wait(), Ok(None)) {
                return;
            }
            launch.launcher.id()
        };
        kill_group(pgid, "TERM");
        let deadline = Instant::now() + Duration::from_secs(LAUNCHER_GRACE_S);
        while Instant::now() < deadline && matches!(self.launcher_status(name), Ok(None)) {
            std::thread::sleep(Duration::from_millis(50));
        }
        kill_group(pgid, "KILL");
        if let Some(launch) = self.launches.lock().unwrap_or_else(|e| e.into_inner()).get_mut(name) {
            let _ = launch.launcher.wait();
        }
    }

    /// The entry's own teardown finished: nothing of it is left to undo.
    fn finished(&self, name: &str) {
        self.launches.lock().unwrap_or_else(|e| e.into_inner()).remove(name);
    }

    /// Undoes everything in flight, bounded by [`CANCEL_TEARDOWN`]: kills hook
    /// groups (running their cleanups), stops launchers, then tears down every
    /// launched entry in parallel. Returns the entries torn down.
    fn cancel_all(&self) -> Vec<String> {
        let deadline = Instant::now() + Duration::from_secs(CANCEL_TEARDOWN_S);
        self.drained.store(true, Ordering::SeqCst);
        let hooks: Vec<(u32, Option<Vec<String>>)> = self.hooks.lock().unwrap_or_else(|e| e.into_inner())
            .iter().map(|(pid, cleanup)| (*pid, cleanup.clone())).collect();
        let names: Vec<(String, PathBuf, PathBuf, Option<LeaseEnv>, Option<Vec<String>>)> = self.launches.lock().unwrap_or_else(|e| e.into_inner())
            .iter()
            .map(|(name, launch)| (name.clone(), launch.config.clone(), launch.log.clone(), launch.lease_env.clone(), launch.spark_hosts.clone()))
            .collect();
        std::thread::scope(|scope| {
            for (pid, cleanup) in &hooks {
                scope.spawn(move || {
                    kill_group(*pid, "KILL");
                    hook_cleanup(cleanup);
                });
            }
            for (name, config, log, lease_env, spark_hosts) in &names {
                scope.spawn(move || {
                    self.stop_launcher(name);
                    let mut log = match File::options().create(true).append(true).open(log) {
                        Ok(file) => file,
                        Err(_) => match File::create("/dev/null") { Ok(file) => file, Err(_) => return },
                    };
                    let _ = writeln!(log, "cancelled: tearing down {name}");
                    match read_config(config) {
                        Ok(config) => match teardown_until_with_lease_and_hosts(
                            name,
                            &config,
                            &mut log,
                            &self.tools,
                            Some(deadline),
                            lease_env.as_ref(),
                            spark_hosts.as_deref(),
                        ) {
                            Ok(()) => self.finished(name),
                            Err(error) => {
                                let _ = writeln!(log, "cancel teardown: {error:#}");
                                eprintln!("smoke: {name}: {error:#}");
                            }
                        },
                        Err(error) => { let _ = writeln!(log, "cancel teardown: {error:#}"); }
                    }
                });
            }
        });
        let remaining = self.launches.lock().unwrap_or_else(|e| e.into_inner());
        names.into_iter().map(|(name, _, _, _, _)| name).filter(|name| !remaining.contains_key(name)).collect()
    }
}

/// Declared after the scheduler's locks, so errors and unwinding drain all
/// registered launches before those locks are dropped.
struct ServingCleanup(Arc<Inflight>);

impl Drop for ServingCleanup {
    fn drop(&mut self) {
        // Block late launches even if an entry thread has not registered yet.
        let _ = self.0.signal.compare_exchange(0, signal_hook::consts::SIGTERM as usize,
            Ordering::SeqCst, Ordering::SeqCst);
        if !self.0.drained.load(Ordering::SeqCst) {
            self.0.cancel_all();
        }
    }
}

impl Entry {
    fn merged(&self, defaults: &Entry) -> Entry {
        let mut set = defaults.set.clone();
        set.extend(self.set.clone());
        Entry {
            name: self.name.clone(),
            family: self.family.clone().or_else(|| defaults.family.clone()),
            config: self.config.clone().or_else(|| defaults.config.clone()),
            set,
            run_args: self.run_args.clone().or_else(|| defaults.run_args.clone()),
            gpus: self.gpus.clone().or_else(|| defaults.gpus.clone()),
            sparks: self.sparks.clone().or_else(|| defaults.sparks.clone()),
            timeout_s: self.timeout_s.or(defaults.timeout_s),
            run_timeout_s: self.run_timeout_s.or(defaults.run_timeout_s),
            expert_use: self.expert_use.clone().or_else(|| defaults.expert_use.clone()),
            exclusive: self.exclusive.or(defaults.exclusive),
            profile: self.profile.clone().or_else(|| defaults.profile.clone()),
            fabric: self.fabric.or(defaults.fabric),
            precheck: self.precheck.clone().or_else(|| defaults.precheck.clone()),
            prelaunch: self.prelaunch.clone().or_else(|| defaults.prelaunch.clone()),
            observer: self.observer.clone().or_else(|| defaults.observer.clone()),
            levels: self.levels.clone().or_else(|| defaults.levels.clone()),
            post_load_c1: self.post_load_c1.or(defaults.post_load_c1),
            post_load_repeat: self.post_load_repeat.or(defaults.post_load_repeat),
            prefill_lengths: self.prefill_lengths.clone().or_else(|| defaults.prefill_lengths.clone()),
            prefill_repeat: self.prefill_repeat.or(defaults.prefill_repeat),
            prefill_idle_seconds: self.prefill_idle_seconds.or(defaults.prefill_idle_seconds),
            prefill_purge: self.prefill_purge.clone().or_else(|| defaults.prefill_purge.clone()),
            sweep_tokens: self.sweep_tokens.or(defaults.sweep_tokens),
            sweep_c1: self.sweep_c1.clone().or_else(|| defaults.sweep_c1.clone()),
            sweep_verify: self.sweep_verify.clone().or_else(|| defaults.sweep_verify.clone()),
            baseline: self.baseline.or(defaults.baseline),
            matched_panel_window: self.matched_panel_window.or(defaults.matched_panel_window),
            window: self.window.clone().or_else(|| defaults.window.clone()),
            lossless_set: self.lossless_set.clone().or_else(|| defaults.lossless_set.clone()),
            lossless_dump: self.lossless_dump.clone().or_else(|| defaults.lossless_dump.clone()),
            lossless_concurrency: self.lossless_concurrency.or(defaults.lossless_concurrency),
            context_lengths: self.context_lengths.clone().or_else(|| defaults.context_lengths.clone()),
            context_levels: self.context_levels.clone().or_else(|| defaults.context_levels.clone()),
            context_suffix: self.context_suffix.or(defaults.context_suffix),
            panel_config: defaults.panel_config.iter().chain(self.panel_config.iter())
                .map(|(k, v)| (k.clone(), v.clone())).collect(),
            sweep_passes: self.sweep_passes.or(defaults.sweep_passes),
            sweep_window: self.sweep_window.clone().or_else(|| defaults.sweep_window.clone()),
        }
    }

    /// Same-server passes of the sweep and of `context_load` (default 1).
    fn passes(&self) -> u32 {
        self.sweep_passes.unwrap_or(1)
    }

    /// V4.1 runs with nothing else at once (one entry at a time, no parallel
    /// neighbour). This is a scheduling rule inside a smoke run only: the
    /// locks a launch takes come from its resolved GPUs and Spark hosts, so an
    /// entry resolving GPU0 alone still locks only GPU0 (#2364).
    fn exclusive(&self) -> bool {
        self.exclusive.unwrap_or(self.family.as_deref() == Some("deepseek_v41"))
    }

    /// Whether a client-side sweep runs (decode levels, prefill lengths or verify shapes).
    fn sweeps(&self) -> bool {
        self.levels.is_some() || self.prefill_lengths.is_some() || self.sweep_verify.is_some()
    }

    /// API port from ADDR (default 8000).
    fn port(&self, base: &HashMap<String, String>) -> u16 {
        let addr = self.set.get("ADDR").or_else(|| base.get("ADDR")).cloned().unwrap_or_else(|| "0.0.0.0:8000".into());
        addr.rsplit(':').next().and_then(|p| p.parse().ok()).unwrap_or(8000)
    }

    /// A key of everything that defines the launch (resume compares it).
    fn key(&self) -> String {
        use sha2::{Digest, Sha256};
        let digest = Sha256::digest(serde_json::to_vec(self).unwrap_or_default());
        digest.iter().take(8).map(|b| format!("{b:02x}")).collect()
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Outcome {
    pub key: String,
    pub build: String,
    pub status: String,
    #[serde(default)]
    pub dir: Option<String>,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub launch_s: Option<f64>,
    /// The usage folder made for this start, and the saved expert use put into it; without one it was empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage_dir: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_use: Option<PathBuf>,
    /// What the server says it started from, asked only with `expert_use`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_start: Option<Value>,
    #[serde(default)]
    pub readiness_s: Option<f64>,
    #[serde(default)]
    pub code_tok_s: Option<f64>,
    #[serde(default)]
    pub prefill_tok_s: Option<f64>,
    #[serde(default)]
    pub quality: Option<String>,
    #[serde(default)]
    pub total_s: Option<f64>,
    pub finished: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hooks: Option<BTreeMap<String, String>>,
    /// The client-side sweep, when the entry asked for one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sweep: Option<crate::sweep::Sweep>,
    #[serde(default)]
    pub fabric: Vec<crate::fabric::Phase>,
    #[serde(default)]
    pub caveats: Vec<String>,
    #[serde(default)]
    pub ab_verdict: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_panel_window: Option<MatchedPanelWindow>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchedPanelWindow {
    pub start_unix_s: f64,
    pub end_unix_s: f64,
    pub prelude_path: String,
}

fn unix_seconds() -> Result<f64> {
    Ok(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs_f64())
}

fn expand(path: &str) -> PathBuf {
    match path.strip_prefix("~/") {
        Some(rest) => PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/root".into())).join(rest),
        None => PathBuf::from(path),
    }
}

/// The flock lock directory (and its `hwq/` fair queue): one fixed place per user,
/// the same default as quantization's lease checks. Never `cache_root()`: runs with
/// different `CUTEAFD_CACHE_ROOT` or `PEERSWARM_CACHES` must still exclude each other.
fn flock_dir() -> PathBuf {
    expand(&format!("~/{}", cuteafd_core::paths::HOME_CACHE_ROOT))
}

/// KEY=VALUE lines of a config file.
fn read_config(path: &Path) -> Result<HashMap<String, String>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("{}", path.display()))?;
    Ok(text.lines().filter_map(|line| {
        let (key, value) = line.split_once('=')?;
        let key = key.trim();
        (!key.is_empty() && key.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
            .then(|| (key.to_string(), value.trim().to_string()))
    }).collect())
}

/// First-come turn order for the hardware locks, the same protocol as
/// scripts/hw/hwlock.py: numbered tickets in `<lock dir>/hwq`, each flocked by
/// its live owner; a ticket whose flock is free is stale and removed.
mod fair {
    use anyhow::Result;
    use std::fs::File;
    use std::io::{Read, Write};
    use std::path::{Path, PathBuf};

    pub(super) struct Ticket {
        queue: PathBuf,
        seq: u64,
        path: PathBuf,
        locks: Vec<String>,
        _file: File,
    }

    /// Whether this process runs inside a live `hwlock.py --gate` ticket
    /// (`CUTEAFD_HW_GATE_TICKETS`), which already holds this job's turn.
    pub(super) fn inside_gate(dir: &Path) -> bool {
        let queue = dir.join("hwq");
        std::env::var("CUTEAFD_HW_GATE_TICKETS").unwrap_or_default().split(':')
            .filter_map(|s| s.parse::<u64>().ok())
            .any(|seq| live(&queue, seq))
    }

    fn live(queue: &Path, seq: u64) -> bool {
        let prefix = format!("{seq:012}.");
        std::fs::read_dir(queue).into_iter().flatten().flatten().any(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            name.starts_with(&prefix) && name.ends_with(".ticket")
                && File::open(entry.path()).is_ok_and(|f| matches!(f.try_lock(), Err(std::fs::TryLockError::WouldBlock)))
        })
    }

    impl Ticket {
        pub(super) fn take(dir: &Path, locks: &[&str]) -> Result<Self> {
            let queue = dir.join("hwq");
            std::fs::create_dir_all(&queue)?;
            let seq = {
                let guard = File::options().create(true).append(true).open(queue.join(".seq.lock"))?;
                guard.lock()?;
                let counter = queue.join("seq");
                let next = std::fs::read_to_string(&counter).ok().and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(0) + 1;
                std::fs::write(&counter, next.to_string())?;
                next
            };
            let locks: Vec<String> = locks.iter().map(|n| n.trim_end_matches(".lock").to_string()).collect();
            let pid = std::process::id();
            let staged = queue.join(format!(".{seq:012}.{pid}.tmp"));
            let mut file = File::create(&staged)?;
            // Locked before it becomes visible, so it is never mistaken for stale.
            file.lock()?;
            file.write_all(serde_json::json!({"locks": locks, "pid": pid, "argv": ["cuteafd", "bench", "smoke"]}).to_string().as_bytes())?;
            let path = queue.join(format!("{seq:012}.{pid}.ticket"));
            std::fs::rename(&staged, &path)?;
            Ok(Self { queue, seq, path, locks, _file: file })
        }

        /// Whether a live, older ticket wants any of our locks (prunes stale ones).
        /// Tickets of `hwlock.py --gate` ancestors (`CUTEAFD_HW_GATE_TICKETS`)
        /// hold the turn for this process, so they never block it.
        pub(super) fn older_conflict(&self) -> Result<bool> {
            let ancestors: Vec<u64> = std::env::var("CUTEAFD_HW_GATE_TICKETS").unwrap_or_default()
                .split(':').filter_map(|s| s.parse().ok()).collect();
            self.older_conflict_except(&ancestors)
        }

        fn older_conflict_except(&self, ancestors: &[u64]) -> Result<bool> {
            let mut names: Vec<_> = std::fs::read_dir(&self.queue)?.flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| n.ends_with(".ticket")).collect();
            names.sort();
            for name in names {
                let Some(seq) = name.split('.').next().and_then(|s| s.parse::<u64>().ok()) else { continue };
                let path = self.queue.join(&name);
                let Ok(mut other) = File::open(&path) else { continue };
                match other.try_lock() {
                    Ok(()) => { let _ = std::fs::remove_file(&path); continue; } // owner gone
                    Err(std::fs::TryLockError::WouldBlock) => {}
                    Err(_) => continue,
                }
                if seq >= self.seq || ancestors.contains(&seq) {
                    continue;
                }
                let mut text = String::new();
                let _ = other.read_to_string(&mut text);
                let theirs: Vec<String> = serde_json::from_str::<serde_json::Value>(&text).ok()
                    .and_then(|v| v["locks"].as_array().cloned()).unwrap_or_default()
                    .into_iter().filter_map(|v| v.as_str().map(str::to_string)).collect();
                if theirs.iter().any(|l| self.locks.contains(l)) {
                    return Ok(true);
                }
            }
            Ok(false)
        }
    }

    impl Drop for Ticket {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    #[cfg(test)]
    mod tests {
        use super::Ticket;

        #[test]
        fn older_live_ticket_blocks_and_stale_ones_are_pruned() {
            let dir = tempfile::tempdir().unwrap();
            let older = Ticket::take(dir.path(), &["gpu0.lock", "gpu1.lock"]).unwrap();
            let newer = Ticket::take(dir.path(), &["gpu1.lock"]).unwrap();
            let disjoint = Ticket::take(dir.path(), &["sparks.lock"]).unwrap();
            assert!(newer.older_conflict().unwrap());
            assert!(!disjoint.older_conflict().unwrap());
            assert!(!older.older_conflict().unwrap());
            drop(older);
            assert!(!newer.older_conflict().unwrap());
            let stale = dir.path().join("hwq").join("000000000001.4242.ticket");
            std::fs::write(&stale, r#"{"locks":["gpu1"]}"#).unwrap();
            assert!(!newer.older_conflict().unwrap());
            assert!(!stale.exists());
        }

        #[test]
        fn a_child_of_a_live_gate_takes_no_ticket_of_its_own() {
            let dir = tempfile::tempdir().unwrap();
            let gate = Ticket::take(dir.path(), &["sparks.lock", "gpu0.lock"]).unwrap();
            assert!(super::live(&dir.path().join("hwq"), gate.seq));
            assert!(!super::live(&dir.path().join("hwq"), gate.seq + 1));
            drop(gate);
            assert!(!super::live(&dir.path().join("hwq"), 1));
        }

        #[test]
        fn a_gated_parent_ticket_does_not_block_its_child() {
            let dir = tempfile::tempdir().unwrap();
            let gate = Ticket::take(dir.path(), &["sparks.lock", "gpu0.lock", "gpu1.lock"]).unwrap();
            let child = Ticket::take(dir.path(), &["sparks.lock", "gpu1.lock"]).unwrap();
            assert!(child.older_conflict_except(&[]).unwrap());
            assert!(!child.older_conflict_except(&[gate.seq]).unwrap());
            // Another job's older ticket still blocks the child.
            let other = Ticket::take(dir.path(), &["gpu1.lock"]).unwrap();
            let late = Ticket::take(dir.path(), &["gpu1.lock"]).unwrap();
            assert!(late.older_conflict_except(&[gate.seq]).unwrap());
            drop(other);
        }
    }
}

/// Lock order: Spark pool, GPU0, GPU1, then the two out-of-pool hosts.
///
/// The set follows the entry's resolved layout only: every coordinator GPU it
/// names, `sparks` when it attaches a pool host (ostrich/dodo/emu/kiwi), and
/// rhea/moa when those out-of-pool hosts are used. `exclusive` never widens it
/// (#2364). GPU0 no longer implies `sparks`: that dated from the launcher
/// defaulting an unset SPARK_COUNT to every available Spark, and matrix entries
/// and example configs now resolve the Spark count explicitly (a 0-Spark entry
/// sets SPARK_COUNT=0). `wip_cards.serving_locks` in scripts/bench/wip-cards.py
/// mirrors this; tests/fixtures/serving-locks.json is the shared parity table.
fn locks_for(entry: &Entry) -> Vec<&'static str> {
    let gpus = entry.gpus.clone().unwrap_or_else(|| vec![0]);
    let hosts = entry.sparks.clone().unwrap_or_default();
    let mut locks = Vec::new();
    if hosts.iter().any(|h| matches!(h.as_str(), "ostrich" | "dodo" | "emu" | "kiwi")) {
        locks.push("sparks.lock");
    }
    for (gpu, lock) in [(0, "gpu0.lock"), (1, "gpu1.lock")] {
        if gpus.contains(&gpu) {
            locks.push(lock);
        }
    }
    for (host, lock) in [("rhea", "rhea.lock"), ("moa", "moa.lock"), ("kakapo", "kakapo.lock"), ("cassowary", "cassowary.lock")] {
        if hosts.iter().any(|h| h == host) {
            locks.push(lock);
        }
    }
    for (host, gpu_lock) in [("kakapo", "kakapo-gpu.lock"), ("cassowary", "cassowary-gpu.lock")] {
        if hosts.iter().any(|h| h == host) {
            locks.push(gpu_lock);
        }
    }
    locks
}

/// Canonical order of the serving locks a run takes (`locks_for`'s order).
const SERVING_LOCK_ORDER: [&str; 9] = [
    "sparks.lock", "gpu0.lock", "gpu1.lock", "rhea.lock", "moa.lock",
    "kakapo.lock", "cassowary.lock", "kakapo-gpu.lock", "cassowary-gpu.lock",
];
const LEGACY_SPARK_HOSTS: [&str; 4] = ["ostrich", "dodo", "emu", "kiwi"];
const FABRIC_SPARK_HOSTS: [&str; 6] = ["ostrich", "dodo", "emu", "kiwi", "rhea", "moa"];
const LAN_SEED_HOSTS: [&str; 2] = ["kakapo", "cassowary"];

fn is_lan_seed(host: &str) -> bool {
    LAN_SEED_HOSTS.contains(&host)
}

fn seed_exclusive_token(host: &str) -> Option<&'static str> {
    match host {
        "kakapo" => Some("kakapo(exclusive)"),
        "cassowary" => Some("cassowary(exclusive)"),
        _ => None,
    }
}

fn proc_ppid(pid: u32) -> Option<u32> {
    let raw = std::fs::read(format!("/proc/{pid}/stat")).ok()?;
    let rparen = raw.iter().rposition(|&b| b == b')')?;
    let tail = std::str::from_utf8(&raw[rparen + 1..]).ok()?;
    tail.split_whitespace().nth(1)?.parse::<u32>().ok()
}

fn ancestor_pids() -> Vec<u32> {
    let mut ancestors = Vec::new();
    let mut pid = Some(std::process::id());
    while let Some(p) = pid {
        if p <= 1 || ancestors.contains(&p) {
            break;
        }
        ancestors.push(p);
        pid = proc_ppid(p);
    }
    ancestors
}

fn lineage_allows_holder(holder: &serde_json::Map<String, Value>, ancestors: &[u32]) -> bool {
    let Some(holder_pid_u64) = holder.get("pid").and_then(Value::as_u64) else {
        return false;
    };
    let Ok(holder_pid) = u32::try_from(holder_pid_u64) else {
        return false;
    };
    if holder_pid <= 1 {
        return false;
    }
    if ancestors.contains(&holder_pid) {
        return true;
    }
    if holder.get("command").and_then(Value::as_str) == Some("peerswarm resource hold") {
        if let Some(holder_ppid) = proc_ppid(holder_pid) {
            if holder_ppid == std::process::id() {
                return true;
            }
            if ancestors.contains(&holder_ppid) {
                if let Some(grandparent) = proc_ppid(holder_ppid) {
                    if grandparent > 1 {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn holder_exclusively_owns_resource(
    row: &serde_json::Map<String, Value>,
    ticket: u64,
    ancestors: &[u32],
) -> bool {
    let Some(cap_u64) = row.get("capacity").and_then(Value::as_u64) else {
        return false;
    };
    let Ok(cap) = usize::try_from(cap_u64) else {
        return false;
    };
    if cap < 1 {
        return false;
    }
    let Some(holders) = row.get("holders").and_then(Value::as_array) else {
        return false;
    };
    if holders.len() != 1 {
        return false;
    }
    let Some(holder) = holders[0].as_object() else {
        return false;
    };
    if holder.get("seq").and_then(Value::as_u64) != Some(ticket) {
        return false;
    }
    if !lineage_allows_holder(holder, ancestors) {
        return false;
    }
    let Some(raw_slots) = holder.get("slots").and_then(Value::as_array) else {
        return false;
    };
    if raw_slots.len() != cap {
        return false;
    }
    let mut slots: Vec<u64> = Vec::with_capacity(cap);
    for v in raw_slots {
        let Some(s) = v.as_u64() else {
            return false;
        };
        slots.push(s);
    }
    slots.sort_unstable();
    slots.iter().enumerate().all(|(idx, &val)| val == idx as u64)
}

fn verified_exclusive_seeds_from_status(
    held: &[String],
    ticket: Option<u64>,
    status_json: Option<&Value>,
    ancestors: &[u32],
) -> Vec<&'static str> {
    let Some(ticket) = ticket.filter(|&t| t > 0) else {
        return Vec::new();
    };
    let has = |lock: &str| {
        let needle = lock.trim_end_matches(".lock");
        held.iter().any(|h| h.trim_end_matches(".lock") == needle)
    };
    let candidates: Vec<&'static str> = LAN_SEED_HOSTS.iter().copied()
        .filter(|seed| has(seed) && has(&format!("{seed}-gpu")))
        .collect();
    if candidates.is_empty() {
        return Vec::new();
    }
    let Some(resources) = status_json
        .and_then(Value::as_object)
        .and_then(|o| o.get("resources"))
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    let mut by_name: HashMap<&str, &serde_json::Map<String, Value>> = HashMap::new();
    for item in resources {
        if let Some(obj) = item.as_object() {
            if let Some(name) = obj.get("name").and_then(Value::as_str) {
                by_name.insert(name, obj);
            }
        }
    }
    let mut verified = Vec::new();
    for seed in candidates {
        let gpu_name = format!("{seed}-gpu");
        let seed_ok = by_name.get(seed)
            .is_some_and(|row| holder_exclusively_owns_resource(row, ticket, ancestors));
        let gpu_ok = by_name.get(gpu_name.as_str())
            .is_some_and(|row| holder_exclusively_owns_resource(row, ticket, ancestors));
        if seed_ok && gpu_ok {
            verified.push(seed);
        }
    }
    verified
}

fn query_peerswarm_status(ps: Option<&(PathBuf, PathBuf)>) -> Option<Value> {
    let (ps_bin, ps_root) = ps?;
    let out = Command::new(ps_bin)
        .arg("--root").arg(ps_root)
        .args(["--json", "resource", "status"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    serde_json::from_slice::<Value>(&out.stdout).ok()
}

fn parent_ticket() -> Option<u64> {
    std::env::var("PEERSWARM_RESOURCE_TICKET").ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&v| v > 0)
}

fn verify_exclusive_seeds_for_candidates(
    candidates: &[&str],
    held: &[String],
    ps: Option<&(PathBuf, PathBuf)>,
    ticket: Option<u64>,
) -> Vec<&'static str> {
    let has = |lock: &str| {
        let needle = lock.trim_end_matches(".lock");
        held.iter().any(|h| h.trim_end_matches(".lock") == needle)
    };
    let needs_check = candidates.iter().any(|h| is_lan_seed(h) && has(h) && has(&format!("{h}-gpu")));
    if !needs_check {
        return Vec::new();
    }
    let status = query_peerswarm_status(ps);
    let ancestors = ancestor_pids();
    verified_exclusive_seeds_from_status(held, ticket, status.as_ref(), &ancestors)
}

fn effective_entry_config(entry: &Entry, repo: Option<&Path>) -> HashMap<String, String> {
    let base_path = match (&entry.config, repo) {
        (Some(c), Some(r)) => Some(r.join(c)),
        (Some(c), None) if Path::new(c).is_absolute() => Some(PathBuf::from(c)),
        (None, Some(r)) => Some(r.join("cuteafd.config")),
        (Some(_), None) | (None, None) => None,
    };
    let mut cfg = base_path
        .and_then(|p| read_config(&p).ok())
        .unwrap_or_default();
    for (k, v) in &entry.set {
        cfg.insert(k.clone(), v.clone());
    }
    cfg
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct ConfigSparkRequirement {
    /// Minimum serving Spark hosts required by config (`SPARK_COUNT` / `SPARK_HOSTS`).
    required_count: usize,
    /// With neither count nor CSV, some families can use all indexed or leased hosts.
    use_all_available: bool,
    /// Explicit hostnames named in `SPARK_HOSTS`, truncated to `SPARK_COUNT` when set.
    explicit_hosts: Option<Vec<String>>,
    /// Indexed `SPARK_0_HOST..` hosts from config (when `SPARK_HOSTS` is unset).
    indexed_hosts: Vec<String>,
}

fn config_spark_requirement(
    config: &HashMap<String, String>,
    family: Option<&str>,
    env_spark_count: Option<&str>,
    env_spark_hosts: Option<&str>,
) -> ConfigSparkRequirement {
    if config.get("EXPERT_BACKEND").map(String::as_str) == Some("local")
        || rtx_only_family(family)
    {
        return ConfigSparkRequirement::default();
    }
    let count: Option<usize> = env_spark_count
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .or_else(|| config.get("SPARK_COUNT").map(|v| v.trim()).filter(|v| !v.is_empty()))
        .filter(|v| v.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|v| v.parse().ok());
    if count == Some(0) {
        return ConfigSparkRequirement::default();
    }
    let explicit_csv = env_spark_hosts
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .or_else(|| config.get("SPARK_HOSTS").map(|v| v.trim()).filter(|v| !v.is_empty()));
    if let Some(csv) = explicit_csv {
        let mut hosts: Vec<String> = csv
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        if let Some(c) = count {
            hosts.truncate(c);
        }
        let required_count = count.unwrap_or(hosts.len());
        return ConfigSparkRequirement {
            required_count,
            use_all_available: false,
            explicit_hosts: Some(hosts),
            indexed_hosts: Vec::new(),
        };
    }
    // Like run-family.sh, require an explicit count or CSV to offload Glimmer vision.
    // A site inventory or a larger enclosing lease alone never starts its encoder.
    if family == Some("muse_glimmer") && count.is_none() {
        return ConfigSparkRequirement::default();
    }
    let indexed_hosts: Vec<String> = (0..8)
        .map_while(|r| config.get(&format!("SPARK_{r}_HOST")).map(|v| v.trim()).filter(|v| !v.is_empty()).map(str::to_string))
        .collect();
    ConfigSparkRequirement {
        required_count: count.unwrap_or(0),
        use_all_available: count.is_none(),
        explicit_hosts: None,
        indexed_hosts,
    }
}

fn verified_exclusive_seeds_for_enclosing(
    entries: &[Entry],
    repo: Option<&Path>,
    held: &[String],
    ps: Option<&(PathBuf, PathBuf)>,
    ticket: Option<u64>,
    lease_env: Option<&LeaseEnv>,
    env_spark_count: Option<&str>,
    env_spark_hosts: Option<&str>,
) -> Vec<&'static str> {
    let mut candidates: Vec<&str> = Vec::new();
    let mut push_seed = |host: &str| {
        if let Some(&canonical) = LAN_SEED_HOSTS.iter().find(|&&s| s == host) {
            if !candidates.contains(&canonical) {
                candidates.push(canonical);
            }
        }
    };
    let mut any_entry_wants_sparks = false;
    for entry in entries {
        for h in entry.sparks.as_deref().unwrap_or(&[]) {
            push_seed(h);
        }
        let cfg = effective_entry_config(entry, repo);
        let req = config_spark_requirement(&cfg, entry.family.as_deref(), env_spark_count, env_spark_hosts);
        if req.required_count > 0 || req.explicit_hosts.is_some() {
            any_entry_wants_sparks = true;
        }
        if let Some(explicit) = &req.explicit_hosts {
            for h in explicit {
                push_seed(h);
            }
        } else if req.required_count > 0 {
            for h in req.indexed_hosts.iter().take(req.required_count) {
                push_seed(h);
            }
        }
    }
    if let Some(lease) = lease_env {
        for h in lease.spark_hosts.iter().chain(lease.exclusive_seeds.iter()).chain(lease.rejected_seeds.iter()) {
            push_seed(h);
        }
    }
    if any_entry_wants_sparks {
        for &seed in &LAN_SEED_HOSTS {
            push_seed(seed);
        }
    }
    verify_exclusive_seeds_for_candidates(&candidates, held, ps, ticket)
}

fn valid_contiguous_slots(val: Option<&Value>) -> bool {
    let Some(raw) = val.and_then(Value::as_array) else {
        return false;
    };
    if raw.is_empty() {
        return false;
    }
    let mut slots: Vec<u64> = Vec::with_capacity(raw.len());
    for item in raw {
        let Some(s) = item.as_u64() else {
            return false;
        };
        slots.push(s);
    }
    slots.sort_unstable();
    slots.iter().enumerate().all(|(idx, &v)| v == idx as u64)
}

fn ready_json_exclusive_seeds(obj: &serde_json::Map<String, Value>, granted: &[String]) -> Vec<String> {
    if obj.get("exclusive").and_then(Value::as_bool) != Some(true) {
        return Vec::new();
    }
    let has_slots = obj.get("slots").is_some_and(|v| !v.is_null());
    let slots_obj = obj.get("slots").and_then(Value::as_object);
    let mut verified = Vec::new();
    for &seed in &LAN_SEED_HOSTS {
        let gpu = format!("{seed}-gpu");
        if !granted.iter().any(|g| g == seed) || !granted.iter().any(|g| g == &gpu) {
            continue;
        }
        if has_slots {
            let Some(map) = slots_obj else {
                continue;
            };
            if !valid_contiguous_slots(map.get(seed)) || !valid_contiguous_slots(map.get(gpu.as_str())) {
                continue;
            }
        }
        verified.push(seed.to_string());
    }
    verified
}

fn concrete_spark_lock(host: &str) -> Option<&'static str> {
    match host {
        "ostrich" => Some("ostrich.lock"),
        "dodo" => Some("dodo.lock"),
        "emu" => Some("emu.lock"),
        "kiwi" => Some("kiwi.lock"),
        "rhea" => Some("rhea.lock"),
        "moa" => Some("moa.lock"),
        "kakapo" => Some("kakapo.lock"),
        "cassowary" => Some("cassowary.lock"),
        _ => None,
    }
}

fn is_fabric_spark(host: &str) -> bool {
    FABRIC_SPARK_HOSTS.contains(&host)
}

/// Active serving lease metadata (either inherited from an enclosing PeerSwarm
/// lease or acquired directly by `Locks::take_for_entry` via `--ready-file`).
///
/// Dual-use LAN seeds (`kakapo`/`cassowary`) are admitted to `spark_hosts` ONLY
/// when all-slot exclusive ownership of both `seed` and `seed-gpu` is verified
/// (`exclusive_seeds`); unverified seeds encountered in inherited or ready-file
/// metadata are filtered out and recorded in `rejected_seeds`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct LeaseEnv {
    ticket: Option<u64>,
    locks_held: Vec<String>,
    spark_hosts: Vec<String>,
    gpu_devices: Vec<u32>,
    exclusive_seeds: Vec<String>,
    rejected_seeds: Vec<String>,
}

impl LeaseEnv {
    #[cfg(test)]
    fn from_env() -> Option<Self> {
        let ps = discover_peerswarm();
        Self::from_env_with(ps.as_ref())
    }

    fn from_env_with(ps: Option<&(PathBuf, PathBuf)>) -> Option<Self> {
        let ticket_raw = std::env::var("PEERSWARM_RESOURCE_TICKET").ok().unwrap_or_default();
        let locks_raw = std::env::var("PEERSWARM_LOCKS_HELD").ok().unwrap_or_default();
        let compat_locks_raw = std::env::var("CUTEAFD_HW_LOCKS_HELD").ok().unwrap_or_default();
        let spark_env = std::env::var("PEERSWARM_SPARK_HOSTS").ok();
        let gpu_dev_env = std::env::var("PEERSWARM_GPU_DEVICES").ok();
        let gpu_lock_env = std::env::var("PEERSWARM_GPU_LOCKS").ok();
        Self::from_env_inputs(
            &ticket_raw,
            &locks_raw,
            &compat_locks_raw,
            spark_env.as_deref(),
            gpu_dev_env.as_deref(),
            gpu_lock_env.as_deref(),
            ps,
        )
    }

    fn from_env_inputs(
        ticket_raw: &str,
        locks_raw: &str,
        compat_locks_raw: &str,
        spark_env: Option<&str>,
        gpu_dev_env: Option<&str>,
        gpu_lock_env: Option<&str>,
        ps: Option<&(PathBuf, PathBuf)>,
    ) -> Option<Self> {
        let ticket_str = ticket_raw.trim();
        let locks_str = locks_raw.trim();
        let has_serving_lock = locks_str.split(',').map(str::trim).any(|tok| {
            let t = tok.trim_end_matches(".lock");
            t == "sparks"
                || is_fabric_spark(t)
                || t.strip_suffix("-gpu").is_some_and(is_lan_seed)
                || t.strip_prefix("gpu").is_some_and(|r| !r.is_empty() && r.chars().all(|c| c.is_ascii_digit()))
        });
        if !has_serving_lock && spark_env.is_none() && gpu_dev_env.is_none() && gpu_lock_env.is_none() {
            return None;
        }
        let ticket = ticket_str.parse::<u64>().ok().filter(|&v| v > 0);
        let locks_held: Vec<String> = locks_str.split(',').map(str::trim).filter(|s| !s.is_empty())
            .map(|s| s.trim_end_matches(".lock").to_string()).collect();
        let held_norm = normalized_parent_locks(compat_locks_raw, locks_raw);
        let mut gpu_devices: Vec<u32> = Vec::new();
        if let Some(raw) = gpu_dev_env {
            for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                if let Ok(g) = tok.parse::<u32>() {
                    if !gpu_devices.contains(&g) { gpu_devices.push(g); }
                }
            }
        } else if let Some(raw) = gpu_lock_env {
            for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                if let Some(rest) = tok.strip_prefix("gpu") {
                    if let Ok(g) = rest.parse::<u32>() {
                        if !gpu_devices.contains(&g) { gpu_devices.push(g); }
                    }
                }
            }
        } else {
            for tok in &locks_held {
                if let Some(rest) = tok.strip_prefix("gpu") {
                    if let Ok(g) = rest.parse::<u32>() {
                        if !gpu_devices.contains(&g) { gpu_devices.push(g); }
                    }
                }
            }
        }
        let mut raw_spark_hosts: Vec<String> = Vec::new();
        if let Some(raw) = spark_env {
            for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                if !raw_spark_hosts.iter().any(|s| s == tok) {
                    raw_spark_hosts.push(tok.to_string());
                }
            }
        } else {
            for tok in &locks_held {
                if tok == "sparks" {
                    for h in LEGACY_SPARK_HOSTS {
                        if !raw_spark_hosts.iter().any(|s| s == h) { raw_spark_hosts.push(h.to_string()); }
                    }
                } else if is_fabric_spark(tok) && !raw_spark_hosts.iter().any(|s| s == tok) {
                    raw_spark_hosts.push(tok.clone());
                } else if is_lan_seed(tok)
                    && held_norm.iter().any(|h| h == &format!("{tok}-gpu.lock"))
                    && !raw_spark_hosts.iter().any(|s| s == tok)
                {
                    raw_spark_hosts.push(tok.clone());
                }
            }
        }
        let seed_candidates: Vec<&str> = LAN_SEED_HOSTS.iter().copied()
            .filter(|&seed| {
                raw_spark_hosts.iter().any(|h| h == seed)
                    || (held_norm.iter().any(|h| h == &format!("{seed}.lock"))
                        && held_norm.iter().any(|h| h == &format!("{seed}-gpu.lock")))
            })
            .collect();
        let verified_seeds = verify_exclusive_seeds_for_candidates(&seed_candidates, &held_norm, ps, ticket);
        let exclusive_seeds: Vec<String> = verified_seeds.iter().map(|s| (*s).to_string()).collect();
        let mut spark_hosts: Vec<String> = Vec::new();
        let mut rejected_seeds: Vec<String> = Vec::new();
        for host in raw_spark_hosts {
            if is_lan_seed(&host) && !exclusive_seeds.iter().any(|s| s == &host) {
                if !rejected_seeds.iter().any(|s| s == &host) {
                    rejected_seeds.push(host);
                }
                continue;
            }
            if !spark_hosts.iter().any(|s| s == &host) {
                spark_hosts.push(host);
            }
        }
        Some(Self { ticket, locks_held, spark_hosts, gpu_devices, exclusive_seeds, rejected_seeds })
    }

    fn from_ready_json(val: &Value) -> Option<Self> {
        let obj = val.as_object()?;
        let ticket = obj.get("ticket_seq").and_then(Value::as_u64).filter(|&v| v > 0);
        let raw_granted = obj.get("granted_locks")
            .or_else(|| obj.get("resources"))
            .or_else(|| obj.get("locks"))
            .and_then(Value::as_array)?;
        let granted: Vec<String> = raw_granted.iter().filter_map(Value::as_str)
            .map(|s| s.trim().trim_end_matches(".lock").to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let env_map = obj.get("env").and_then(Value::as_object);
        let locks_held: Vec<String> = if let Some(arr) = obj.get("locks_held").and_then(Value::as_array) {
            arr.iter().filter_map(Value::as_str).map(|s| s.trim().trim_end_matches(".lock").to_string())
                .filter(|s| !s.is_empty()).collect()
        } else if let Some(csv) = env_map.and_then(|e| e.get("PEERSWARM_LOCKS_HELD")).and_then(Value::as_str) {
            csv.split(',').map(str::trim).filter(|s| !s.is_empty())
                .map(|s| s.trim_end_matches(".lock").to_string()).collect()
        } else {
            granted.clone()
        };
        let exclusive_seeds = ready_json_exclusive_seeds(obj, &granted);
        let mut raw_spark_hosts: Vec<String> = Vec::new();
        if let Some(csv) = env_map.and_then(|e| e.get("PEERSWARM_SPARK_HOSTS")).and_then(Value::as_str) {
            for h in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                if !raw_spark_hosts.iter().any(|s| s == h) { raw_spark_hosts.push(h.to_string()); }
            }
        } else {
            if let Some(pool) = obj.get("pool_grants").and_then(|p| p.get("sparks")) {
                let members = pool.as_array()
                    .or_else(|| pool.get("members").and_then(Value::as_array))
                    .or_else(|| pool.get("hosts").and_then(Value::as_array));
                if let Some(arr) = members {
                    for h in arr.iter().filter_map(Value::as_str).map(str::trim).filter(|s| !s.is_empty()) {
                        if !raw_spark_hosts.iter().any(|s| s == h) { raw_spark_hosts.push(h.to_string()); }
                    }
                }
            }
            for tok in granted.iter().chain(locks_held.iter()) {
                if tok == "sparks" {
                    for h in LEGACY_SPARK_HOSTS {
                        if !raw_spark_hosts.iter().any(|s| s == h) { raw_spark_hosts.push(h.to_string()); }
                    }
                } else if is_fabric_spark(tok) && !raw_spark_hosts.iter().any(|s| s == tok) {
                    raw_spark_hosts.push(tok.clone());
                } else if is_lan_seed(tok)
                    && exclusive_seeds.iter().any(|s| s == tok)
                    && !raw_spark_hosts.iter().any(|s| s == tok)
                {
                    raw_spark_hosts.push(tok.clone());
                }
            }
        }
        let mut spark_hosts: Vec<String> = Vec::new();
        let mut rejected_seeds: Vec<String> = Vec::new();
        for host in raw_spark_hosts {
            if is_lan_seed(&host) && !exclusive_seeds.iter().any(|s| s == &host) {
                if !rejected_seeds.iter().any(|s| s == &host) {
                    rejected_seeds.push(host);
                }
                continue;
            }
            if !spark_hosts.iter().any(|s| s == &host) {
                spark_hosts.push(host);
            }
        }
        let mut gpu_devices: Vec<u32> = Vec::new();
        let mut push_gpu = |tok: &str| {
            let trimmed = tok.trim();
            let parsed = trimmed.strip_prefix("gpu").unwrap_or(trimmed).parse::<u32>().ok();
            if let Some(g) = parsed {
                if !gpu_devices.contains(&g) { gpu_devices.push(g); }
            }
        };
        if let Some(csv) = env_map.and_then(|e| e.get("PEERSWARM_GPU_DEVICES")).and_then(Value::as_str) {
            for t in csv.split(',') { push_gpu(t); }
        } else if let Some(csv) = env_map.and_then(|e| e.get("PEERSWARM_GPU_LOCKS")).and_then(Value::as_str) {
            for t in csv.split(',') { push_gpu(t); }
        } else {
            if let Some(pool) = obj.get("pool_grants").and_then(|p| p.get("gpu")) {
                let members = pool.as_array()
                    .or_else(|| pool.get("members").and_then(Value::as_array))
                    .or_else(|| pool.get("devices").and_then(Value::as_array));
                if let Some(arr) = members {
                    for t in arr.iter().filter_map(Value::as_str) { push_gpu(t); }
                }
            }
            for tok in granted.iter().chain(locks_held.iter()) {
                if tok.strip_prefix("gpu").is_some_and(|r| !r.is_empty() && r.chars().all(|c| c.is_ascii_digit())) {
                    push_gpu(tok);
                }
            }
        }
        Some(Self { ticket, locks_held, spark_hosts, gpu_devices, exclusive_seeds, rejected_seeds })
    }

    /// Verified serving Spark hosts: every non-seed host in `spark_hosts`, plus
    /// only those dual-use LAN seeds proven exclusively owned in `exclusive_seeds`.
    fn verified_spark_hosts(&self) -> Vec<String> {
        self.spark_hosts.iter()
            .filter(|h| !is_lan_seed(h) || self.exclusive_seeds.iter().any(|e| e == *h))
            .cloned()
            .collect()
    }

    /// Dual-use LAN seeds that appeared in inherited/grant Spark hosts without
    /// verified all-slot exclusivity.
    fn unverified_seeds(&self) -> Vec<String> {
        let mut out = self.rejected_seeds.clone();
        for h in &self.spark_hosts {
            if is_lan_seed(h) && !self.exclusive_seeds.iter().any(|e| e == h) && !out.iter().any(|s| s == h) {
                out.push(h.clone());
            }
        }
        out
    }

    fn launch_defaults(&self) -> (String, u16, u16) {
        let (instance, slot) = if let Some(ticket) = self.ticket {
            (format!("ps-t{ticket}"), (ticket % 200) as u16)
        } else {
            let mut gpus = self.gpu_devices.clone();
            let mut sparks = self.verified_spark_hosts();
            gpus.sort_unstable();
            gpus.dedup();
            sparks.sort();
            sparks.dedup();
            let spec = format!(
                "g={};s={}",
                gpus.iter().map(u32::to_string).collect::<Vec<_>>().join(","),
                sparks.join(",")
            );
            let digest = {
                use sha2::Digest;
                sha2::Sha256::digest(spec.as_bytes())
            };
            let h8 = format!("{:02x}{:02x}{:02x}{:02x}", digest[0], digest[1], digest[2], digest[3]);
            let h_int = u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]);
            let slot = match gpus.as_slice() {
                [0] => (h_int % 64) as u16,
                [1] => (64 + (h_int % 64)) as u16,
                s if s.len() >= 2 => (128 + (h_int % 32)) as u16,
                _ => (160 + (h_int % 40)) as u16,
            };
            (format!("ps-{h8}"), slot)
        };
        (instance, 18000 + slot, 20000 + slot * 200)
    }

    fn apply_to_command(&self, command: &mut Command) {
        if let Some(t) = self.ticket {
            command.env("PEERSWARM_RESOURCE_TICKET", t.to_string());
        }
        if !self.locks_held.is_empty() {
            let csv = self.locks_held.join(",");
            command.env("PEERSWARM_LOCKS_HELD", &csv);
            command.env("CUTEAFD_HW_LOCKS_HELD", &csv);
        }
        command.env("PEERSWARM_SPARK_HOSTS", self.verified_spark_hosts().join(","));
        let gpu_devs: Vec<String> = self.gpu_devices.iter().map(u32::to_string).collect();
        let gpu_locks: Vec<String> = self.gpu_devices.iter().map(|g| format!("gpu{g}")).collect();
        command.env("PEERSWARM_GPU_DEVICES", gpu_devs.join(","));
        command.env("PEERSWARM_GPU_LOCKS", gpu_locks.join(","));
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_entry_sparks_against_lease_with(
    entry: &Entry,
    config: &HashMap<String, String>,
    lease: Option<&LeaseEnv>,
    held: &[String],
    ps: Option<&(PathBuf, PathBuf)>,
    ticket: Option<u64>,
    env_spark_count: Option<&str>,
    env_spark_hosts: Option<&str>,
) -> Result<()> {
    let req = config_spark_requirement(config, entry.family.as_deref(), env_spark_count, env_spark_hosts);
    if entry.family.as_deref() == Some("muse_glimmer") && req.required_count > 1 {
        bail!("{}: Muse-Glimmer supports at most one encoder-only Spark", entry.name);
    }
    if let Some(lease) = lease {
        let verified = lease.verified_spark_hosts();
        let unverified = lease.unverified_seeds();
        for host in entry.sparks.as_deref().unwrap_or(&[]) {
            if is_lan_seed(host) && !lease.exclusive_seeds.iter().any(|s| s == host) {
                let tok = seed_exclusive_token(host).unwrap_or(host);
                bail!(
                    "{}: entry requires dual-use seed {host} without verified all-slot exclusivity ({tok}); \
                     rerun under `peerswarm resource exec --exclusive --locks ...`",
                    entry.name
                );
            }
        }
        if let Some(explicit) = &req.explicit_hosts {
            for host in explicit {
                if is_lan_seed(host) && !lease.exclusive_seeds.iter().any(|s| s == host) {
                    let tok = seed_exclusive_token(host).unwrap_or(host);
                    bail!(
                        "{}: config SPARK_HOSTS requires dual-use seed {host} without verified all-slot exclusivity ({tok}); \
                         rerun under `peerswarm resource exec --exclusive --locks ...`",
                        entry.name
                    );
                }
                if !verified.iter().any(|v| v == host) {
                    bail!(
                        "{}: config SPARK_HOSTS requires {host}, which is not in verified leased Spark hosts {verified:?}",
                        entry.name
                    );
                }
            }
            if explicit.len() < req.required_count {
                bail!(
                    "{}: config requires SPARK_COUNT={} Spark(s), but SPARK_HOSTS only lists {}",
                    entry.name,
                    req.required_count,
                    explicit.len()
                );
            }
        } else if req.required_count > 0 && verified.len() < req.required_count {
            if !unverified.is_empty() {
                let tokens: Vec<&str> = unverified.iter().filter_map(|s| seed_exclusive_token(s)).collect();
                bail!(
                    "{}: config requires SPARK_COUNT={} Spark(s), but verified leased Spark hosts={verified:?} \
                     cannot satisfy it without unverified dual-use seed(s) {tokens:?}; \
                     rerun under `peerswarm resource exec --exclusive --locks ...`",
                    entry.name,
                    req.required_count
                );
            }
            bail!(
                "{}: config requires SPARK_COUNT={} Spark(s), but managed lease only provides {} verified Spark host(s) ({verified:?})",
                entry.name,
                req.required_count,
                verified.len()
            );
        }
        return Ok(());
    }
    if !held.is_empty() {
        let mut config_seeds: Vec<&str> = Vec::new();
        let cfg_hosts: &[String] = if let Some(explicit) = &req.explicit_hosts {
            explicit.as_slice()
        } else if req.required_count > 0 {
            &req.indexed_hosts[..req.required_count.min(req.indexed_hosts.len())]
        } else {
            req.indexed_hosts.as_slice()
        };
        for host in cfg_hosts {
            if let Some(&canonical) = LAN_SEED_HOSTS.iter().find(|&&s| s == host.as_str()) {
                if !config_seeds.contains(&canonical) {
                    config_seeds.push(canonical);
                }
            }
        }
        if !config_seeds.is_empty() {
            let excl = verify_exclusive_seeds_for_candidates(&config_seeds, held, ps, ticket);
            let missing_tokens: Vec<&str> = config_seeds.iter()
                .filter(|seed| !excl.contains(seed))
                .filter_map(|seed| seed_exclusive_token(seed))
                .collect();
            if !missing_tokens.is_empty() {
                bail!(
                    "{}: effective config requires dual-use seed(s) {missing_tokens:?} without verified all-slot exclusivity; \
                     rerun under `peerswarm resource exec --exclusive --locks ...`",
                    entry.name
                );
            }
        }
    }
    Ok(())
}

/// The union of every entry's locks, in canonical order.
fn run_locks(entries: &[Entry]) -> Vec<&'static str> {
    let needed: std::collections::HashSet<&str> = entries.iter().flat_map(locks_for).collect();
    SERVING_LOCK_ORDER.iter().copied().filter(|lock| needed.contains(lock)).collect()
}

/// `--print-locks` output: the run's set in `hwlock.py --locks` spelling.
fn print_locks_line(entries: &[Entry]) -> String {
    run_locks(entries).iter().map(|lock| lock.trim_end_matches(".lock")).collect::<Vec<_>>().join(",")
}

/// Locks `entries` need beyond an enclosing PeerSwarm/hwlock hold.
///
/// Accepts concrete Spark locks (`ostrich.lock`, `dodo.lock`, `emu.lock`,
/// `kiwi.lock`, ...) matching every requested Spark host as well as legacy
/// `sparks.lock` covering `ostrich..kiwi`. Never infers full 4-Spark ownership
/// from a partial concrete grant, and fails closed for dual-use LAN seeds
/// (`kakapo`/`cassowary`) unless all-slot exclusive ownership of both `seed`
/// and `seed-gpu` is authoritatively verified via `exclusive_seeds`.
#[cfg(test)]
fn uncovered_locks(entries: &[Entry], held: &[String]) -> Vec<&'static str> {
    uncovered_locks_with_exclusive_seeds(entries, held, &[])
}

fn uncovered_locks_with_exclusive_seeds(
    entries: &[Entry],
    held: &[String],
    exclusive_seeds: &[&str],
) -> Vec<&'static str> {
    let has = |lock: &str| held.iter().any(|h| h == lock);
    let mut missing: Vec<&'static str> = Vec::new();
    let mut push_unique = |lock: &'static str| {
        if !missing.contains(&lock) {
            missing.push(lock);
        }
    };

    let mut pool_hosts: Vec<&'static str> = Vec::new();
    let mut gpus: Vec<u32> = Vec::new();
    let mut dedicated_hosts: Vec<&'static str> = Vec::new();
    let mut seed_hosts: Vec<&'static str> = Vec::new();
    let held_gpus: Vec<u32> = [0u32, 1u32].into_iter()
        .filter(|g| has(&format!("gpu{g}.lock")))
        .collect();
    for entry in entries {
        let entry_gpus: Vec<u32> = match entry.gpus.as_deref() {
            Some([0]) if !entry.set.contains_key("COORDINATOR_GPUS") && held_gpus.len() == 1 => {
                // Adopt the single leased GPU (e.g. `gpu:1` granting `gpu1`) when
                // the entry did not explicitly pin COORDINATOR_GPUS.
                vec![held_gpus[0]]
            }
            Some(list) => list.to_vec(),
            None if !entry.set.contains_key("COORDINATOR_GPUS") && held_gpus.len() == 1 => {
                vec![held_gpus[0]]
            }
            None => vec![0],
        };
        for gpu in entry_gpus {
            if !gpus.contains(&gpu) {
                gpus.push(gpu);
            }
        }
        for host in entry.sparks.as_deref().unwrap_or(&[]) {
            if let Some(&canonical) = LEGACY_SPARK_HOSTS.iter().find(|&&h| h == host.as_str()) {
                if !pool_hosts.contains(&canonical) {
                    pool_hosts.push(canonical);
                }
            } else if let Some(lock) = concrete_spark_lock(host) {
                if !dedicated_hosts.contains(&lock) {
                    dedicated_hosts.push(lock);
                }
                if host == "kakapo" {
                    if !dedicated_hosts.contains(&"kakapo-gpu.lock") {
                        dedicated_hosts.push("kakapo-gpu.lock");
                    }
                    if !seed_hosts.contains(&"kakapo") {
                        seed_hosts.push("kakapo");
                    }
                } else if host == "cassowary" {
                    if !dedicated_hosts.contains(&"cassowary-gpu.lock") {
                        dedicated_hosts.push("cassowary-gpu.lock");
                    }
                    if !seed_hosts.contains(&"cassowary") {
                        seed_hosts.push("cassowary");
                    }
                }
            }
        }
    }

    if !pool_hosts.is_empty() && !has("sparks.lock") {
        let missing_concrete: Vec<&'static str> = pool_hosts.iter()
            .filter_map(|h| concrete_spark_lock(h))
            .filter(|lock| !has(lock))
            .collect();
        if !missing_concrete.is_empty() {
            if missing_concrete.len() == pool_hosts.len() {
                push_unique("sparks.lock");
            } else {
                for lock in missing_concrete {
                    push_unique(lock);
                }
            }
        }
    }
    for (gpu, lock) in [(0, "gpu0.lock"), (1, "gpu1.lock")] {
        if gpus.contains(&gpu) && !has(lock) {
            push_unique(lock);
        }
    }
    for lock in dedicated_hosts {
        if !has(lock) {
            push_unique(lock);
        }
    }
    // For inherited leases, also verify all-slot exclusive ownership of both seed resources.
    for seed in seed_hosts {
        if has(&format!("{seed}.lock"))
            && has(&format!("{seed}-gpu.lock"))
            && !exclusive_seeds.contains(&seed)
        {
            if let Some(tok) = seed_exclusive_token(seed) {
                push_unique(tok);
            }
        }
    }
    missing
}

/// A nested `hwlock.py` hold names its locks in CUTEAFD_HW_LOCKS_HELD. An inner
/// ticket for a lock the hold does not cover queues behind tickets waiting on
/// the outer hold itself and cannot be granted (#2364): fail at once instead.
fn normalized_parent_locks(compat: &str, peerswarm: &str) -> Vec<String> {
    let mut held: Vec<String> = [compat, peerswarm].into_iter().flat_map(|csv| csv.split(','))
        .map(str::trim).filter(|s| !s.is_empty())
        .map(|s| format!("{}.lock", s.trim_end_matches(".lock"))).collect();
    held.sort();
    held.dedup();
    held
}

fn parent_locks() -> Vec<String> {
    normalized_parent_locks(
        &std::env::var("CUTEAFD_HW_LOCKS_HELD").unwrap_or_default(),
        &std::env::var("PEERSWARM_LOCKS_HELD").unwrap_or_default(),
    )
}

fn check_nested_holds(entries: &[Entry], repo: Option<&Path>) -> Result<()> {
    let ps = discover_peerswarm();
    let lease_env = LeaseEnv::from_env_with(ps.as_ref());
    check_nested_holds_full(entries, repo, &parent_locks(), ps.as_ref(), parent_ticket(), lease_env.as_ref())
}

#[cfg(test)]
fn check_nested_holds_with(
    entries: &[Entry],
    held: &[String],
    ps: Option<&(PathBuf, PathBuf)>,
    ticket: Option<u64>,
) -> Result<()> {
    check_nested_holds_full(entries, None, held, ps, ticket, None)
}

fn check_nested_holds_full(
    entries: &[Entry],
    repo: Option<&Path>,
    held: &[String],
    ps: Option<&(PathBuf, PathBuf)>,
    ticket: Option<u64>,
    lease_env: Option<&LeaseEnv>,
) -> Result<()> {
    let env_count = std::env::var("SPARK_COUNT").ok();
    let env_hosts = std::env::var("SPARK_HOSTS").ok();
    if !held.is_empty() {
        let excl_seeds = verified_exclusive_seeds_for_enclosing(
            entries,
            repo,
            held,
            ps,
            ticket,
            lease_env,
            env_count.as_deref(),
            env_hosts.as_deref(),
        );
        let missing = uncovered_locks_with_exclusive_seeds(entries, held, &excl_seeds);
        if !missing.is_empty() {
            let wanted: Vec<&str> = run_locks(entries).iter().map(|lock| lock.trim_end_matches(".lock")).collect();
            let needs_exclusive = entries.iter()
                .flat_map(|e| e.sparks.as_deref().unwrap_or(&[]))
                .any(|h| LAN_SEED_HOSTS.contains(&h.as_str()));
            let excl_flag = if needs_exclusive { " --exclusive" } else { "" };
            bail!("nested resource lock: this run needs {missing:?} beyond enclosing locks (CUTEAFD_HW_LOCKS_HELD/PEERSWARM_LOCKS_HELD)={}; \
                   an inner ticket cannot be granted while the outer hold waits; \
                   rerun under `peerswarm resource exec{excl_flag} --locks {} -- ...`", held.join(","), wanted.join(","));
        }
    }
    if !held.is_empty() || lease_env.is_some() {
        for entry in entries {
            let cfg = effective_entry_config(entry, repo);
            validate_entry_sparks_against_lease_with(
                entry,
                &cfg,
                lease_env,
                held,
                ps,
                ticket,
                env_count.as_deref(),
                env_hosts.as_deref(),
            )?;
        }
    }
    Ok(())
}

fn disjoint(a: &Entry, b: &Entry, base: &HashMap<String, String>) -> bool {
    if a.exclusive() || b.exclusive() || a.port(base) == b.port(base) {
        return false;
    }
    let (ga, gb) = (a.gpus.clone().unwrap_or_else(|| vec![0]), b.gpus.clone().unwrap_or_else(|| vec![0]));
    let (sa, sb) = (a.sparks.clone().unwrap_or_default(), b.sparks.clone().unwrap_or_default());
    !ga.iter().any(|g| gb.contains(g)) && !sa.iter().any(|s| sb.contains(s))
}

/// Locate the PeerSwarm binary & repo root when running inside a PeerSwarm-configured checkout.
fn discover_peerswarm() -> Option<(PathBuf, PathBuf)> {
    let start = std::env::var_os("PEERSWARM_ROOT")
        .map(PathBuf::from)
        .or_else(|| std::env::current_dir().ok())?;
    let mut cur = start.as_path();
    let repo_root = loop {
        if cur.join("peerswarm.toml").is_file() {
            break cur.to_path_buf();
        }
        cur = cur.parent()?;
    };
    let bin = std::env::var_os("PEERSWARM_BIN")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| {
            let local = repo_root.join("peerswarm/target/release/peerswarm");
            local.is_file().then_some(local)
        })
        .or_else(|| {
            Command::new("which").arg("peerswarm").output().ok()
                .filter(|o| o.status.success())
                .map(|o| PathBuf::from(String::from_utf8_lossy(&o.stdout).trim()))
                .filter(|p| p.is_file())
        })?;
    Some((bin, repo_root))
}

/// A PeerSwarm hold is atomic across its entire granted lock set. Keep it
/// until the last entry using any of those locks completes.
struct PsLease {
    child: Child,
    _ready_dir: tempfile::TempDir,
    refs: HashMap<&'static str, usize>,
    grant: Option<LeaseEnv>,
}

impl PsLease {
    fn stderr_detail(&self) -> String {
        // Resource hold emits a small terminal diagnostic. Keep it out of the
        // scheduler's normal log (especially expected --wait 0 misses), but
        // include a bounded tail when the hold fails unexpectedly.
        let path = self._ready_dir.path().join("stderr.log");
        let Ok(mut f) = File::open(path) else { return String::new(); };
        use std::io::{Read, Seek, SeekFrom};
        let len = f.metadata().map(|m| m.len()).unwrap_or(0);
        let _ = f.seek(SeekFrom::Start(len.saturating_sub(4096)));
        let mut bytes = Vec::new();
        let _ = f.take(4096).read_to_end(&mut bytes);
        let detail = String::from_utf8_lossy(&bytes);
        if detail.trim().is_empty() { String::new() } else { format!(": {}", detail.trim()) }
    }
}

impl Drop for PsLease {
    fn drop(&mut self) {
        stop_ps_holder(&mut self.child);
    }
}

/// Allow the holder to release its SQLite ticket on SIGTERM before reaping it.
fn stop_ps_holder(child: &mut Child) {
    if !matches!(child.try_wait(), Ok(None)) {
        return;
    }
    let _ = Command::new("/bin/kill").args(["-TERM", "--", &child.id().to_string()])
        .stdout(Stdio::null()).stderr(Stdio::null()).status();
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if !matches!(child.try_wait(), Ok(None)) {
            return;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    // Bounded shutdown of our own stuck child; stale tickets are reaped by
    // PeerSwarm via its process-identity fence.
    let _ = child.kill();
    let _ = child.wait();
}

/// Resource leases this process holds, backed by PeerSwarm SQLite holds when
/// available (falling back to flock files in isolated containers/tests).
#[derive(Default)]
struct Locks {
    held: HashMap<&'static str, (File, usize)>,
    ps_leases: Vec<PsLease>,
    ps: Option<(PathBuf, PathBuf)>,
}

impl Locks {
    fn new() -> Self {
        // Pin the scheduler backend for the run: disappearance of a previously
        // discovered CLI is a launch error, never a switch to fallback locks.
        Self { ps: discover_peerswarm(), ..Self::default() }
    }

    fn check_alive(&mut self) -> Result<()> {
        for lease in &mut self.ps_leases {
            if let Some(status) = lease.child.try_wait()? {
                bail!("active peerswarm smoke resource hold exited ({status}); stopping run{}", lease.stderr_detail());
            }
        }
        Ok(())
    }

    fn acquire_refs(&mut self, names: &[&'static str]) {
        for name in names {
            if let Some((_, count)) = self.held.get_mut(name) { *count += 1; }
            for lease in &mut self.ps_leases {
                if let Some(count) = lease.refs.get_mut(name) { *count += 1; }
            }
        }
    }

    /// Takes locks for `entry`, honoring concrete Spark locks in an enclosing
    /// PeerSwarm lease without requiring literal `"sparks"`.
    fn take_for_entry(&mut self, entry: &Entry, repo: Option<&Path>, wait: bool, cancelled: &dyn Fn() -> Option<i32>) -> Result<bool> {
        let wait_secs = ["CUTEAFD_SMOKE_LOCK_WAIT_S", "CUTEAFD_HW_LOCK_WAIT_S"].iter()
            .find_map(|k| std::env::var(k).ok().and_then(|s| s.parse().ok())).unwrap_or(21600u64);
        let ps = self.ps.clone();
        let lease_env = LeaseEnv::from_env_with(ps.as_ref());
        self.take_for_entry_with_context(entry, repo, wait, wait_secs, cancelled, ps.as_ref(),
            &flock_dir(), &parent_locks(), parent_ticket(), lease_env.as_ref())
    }

    /// Resolve the active serving `LeaseEnv` covering `entry`, preferring an
    /// enclosing PeerSwarm lease env and falling back to the `PsLease` acquired
    /// directly by `smoke`.
    fn lease_env_for(&self, entry: &Entry) -> Option<LeaseEnv> {
        if let Some(parent_env) = LeaseEnv::from_env_with(self.ps.as_ref()) {
            return Some(parent_env);
        }
        let names = locks_for(entry);
        let matching: Vec<&LeaseEnv> = self.ps_leases.iter()
            .filter(|lease| names.iter().any(|n| lease.refs.contains_key(n)))
            .filter_map(|lease| lease.grant.as_ref())
            .collect();
        if matching.is_empty() {
            return None;
        }
        let mut merged = LeaseEnv { ticket: matching[0].ticket, ..LeaseEnv::default() };
        for g in matching {
            if merged.ticket.is_none() { merged.ticket = g.ticket; }
            for l in &g.locks_held {
                if !merged.locks_held.contains(l) { merged.locks_held.push(l.clone()); }
            }
            for h in &g.spark_hosts {
                if !merged.spark_hosts.contains(h) { merged.spark_hosts.push(h.clone()); }
            }
            for d in &g.gpu_devices {
                if !merged.gpu_devices.contains(d) { merged.gpu_devices.push(*d); }
            }
            for s in &g.exclusive_seeds {
                if !merged.exclusive_seeds.contains(s) { merged.exclusive_seeds.push(s.clone()); }
            }
            for s in &g.rejected_seeds {
                if !merged.rejected_seeds.contains(s) { merged.rejected_seeds.push(s.clone()); }
            }
        }
        Some(merged)
    }

    #[cfg(test)]
    fn take_for_entry_in(
        &mut self, entry: &Entry, wait: bool, wait_secs: u64,
        cancelled: &dyn Fn() -> Option<i32>, ps: Option<&(PathBuf, PathBuf)>,
        dir: &Path, parent: &[String],
    ) -> Result<bool> {
        self.take_for_entry_with_context(entry, None, wait, wait_secs, cancelled, ps, dir, parent, parent_ticket(), None)
    }

    #[cfg(test)]
    fn take_for_entry_with_ticket(
        &mut self, entry: &Entry, wait: bool, wait_secs: u64,
        cancelled: &dyn Fn() -> Option<i32>, ps: Option<&(PathBuf, PathBuf)>,
        dir: &Path, parent: &[String], ticket: Option<u64>,
    ) -> Result<bool> {
        self.take_for_entry_with_context(entry, None, wait, wait_secs, cancelled, ps, dir, parent, ticket, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn take_for_entry_with_context(
        &mut self, entry: &Entry, repo: Option<&Path>, wait: bool, wait_secs: u64,
        cancelled: &dyn Fn() -> Option<i32>, ps: Option<&(PathBuf, PathBuf)>,
        dir: &Path, parent: &[String], ticket: Option<u64>, lease_env: Option<&LeaseEnv>,
    ) -> Result<bool> {
        let names = locks_for(entry);
        if !parent.is_empty() || lease_env.is_some() {
            self.check_alive()?;
            let entries = std::slice::from_ref(entry);
            let env_count = std::env::var("SPARK_COUNT").ok();
            let env_hosts = std::env::var("SPARK_HOSTS").ok();
            if !parent.is_empty() {
                let excl_seeds = verified_exclusive_seeds_for_enclosing(
                    entries,
                    repo,
                    parent,
                    ps,
                    ticket,
                    lease_env,
                    env_count.as_deref(),
                    env_hosts.as_deref(),
                );
                let missing = uncovered_locks_with_exclusive_seeds(entries, parent, &excl_seeds);
                if !missing.is_empty() {
                    bail!("nested resource lock: enclosing hold does not cover {missing:?}");
                }
            }
            let cfg = effective_entry_config(entry, repo);
            validate_entry_sparks_against_lease_with(
                entry,
                &cfg,
                lease_env,
                parent,
                ps,
                ticket,
                env_count.as_deref(),
                env_hosts.as_deref(),
            )?;
            if !parent.is_empty() {
                self.acquire_refs(&names);
                return Ok(true);
            }
        }
        self.take_in(&names, wait, wait_secs, cancelled, ps, dir, parent)
    }

    /// Takes names through PeerSwarm whenever configured, even with an entry
    /// already running. A zero-wait request still goes through the FIFO queue.
    #[cfg(test)]
    fn take(&mut self, names: &[&'static str], wait: bool, cancelled: &dyn Fn() -> Option<i32>) -> Result<bool> {
        let wait_secs = ["CUTEAFD_SMOKE_LOCK_WAIT_S", "CUTEAFD_HW_LOCK_WAIT_S"].iter()
            .find_map(|k| std::env::var(k).ok().and_then(|s| s.parse().ok())).unwrap_or(21600u64);
        let ps = self.ps.clone();
        self.take_in(names, wait, wait_secs, cancelled, ps.as_ref(),
            &flock_dir(), &parent_locks())
    }

    fn take_in(
        &mut self, names: &[&'static str], wait: bool, wait_secs: u64,
        cancelled: &dyn Fn() -> Option<i32>, ps: Option<&(PathBuf, PathBuf)>,
        dir: &Path, parent: &[String],
    ) -> Result<bool> {
        self.check_alive()?;
        let mut wanted: Vec<&'static str> = names.iter().copied()
            .filter(|n| !self.held.contains_key(n)
                && !self.ps_leases.iter().any(|lease| lease.refs.contains_key(n))
                && !parent.iter().any(|p| p == n))
            .collect();
        wanted.sort_by_key(|n| SERVING_LOCK_ORDER.iter().position(|x| x == n).unwrap_or(usize::MAX));
        wanted.dedup();
        if !parent.is_empty() {
            let needed_seeds: Vec<&'static str> = LAN_SEED_HOSTS.iter().copied()
                .filter(|seed| {
                    let seed_lock = format!("{seed}.lock");
                    let gpu_lock = format!("{seed}-gpu.lock");
                    names.iter().any(|&n| n == seed_lock || n == gpu_lock)
                })
                .collect();
            if !needed_seeds.is_empty() {
                let status = query_peerswarm_status(ps);
                let ancestors = ancestor_pids();
                let excl = verified_exclusive_seeds_from_status(parent, parent_ticket(), status.as_ref(), &ancestors);
                for seed in needed_seeds {
                    let seed_lock = concrete_spark_lock(seed).unwrap();
                    let gpu_lock = if seed == "kakapo" { "kakapo-gpu.lock" } else { "cassowary-gpu.lock" };
                    let has_seed = parent.iter().any(|p| p == seed_lock);
                    let has_gpu = parent.iter().any(|p| p == gpu_lock);
                    if !has_seed && !wanted.contains(&seed_lock) {
                        wanted.push(seed_lock);
                    }
                    if !has_gpu && !wanted.contains(&gpu_lock) {
                        wanted.push(gpu_lock);
                    }
                    if has_seed && has_gpu && !excl.contains(&seed) {
                        if let Some(tok) = seed_exclusive_token(seed) {
                            if !wanted.contains(&tok) {
                                wanted.push(tok);
                            }
                        }
                    }
                }
            }
        }
        if wanted.is_empty() {
            self.acquire_refs(names);
            return Ok(true);
        }
        if !parent.is_empty() {
            bail!("nested resource lock: enclosing hold does not cover {wanted:?}");
        }
        if let Some((ps_bin, ps_root)) = ps {
            if !self.held.is_empty() {
                bail!("PeerSwarm became available while fallback smoke locks were held; refusing to mix backends");
            }
            let lock_csv = wanted.iter().map(|n| n.trim_end_matches(".lock")).collect::<Vec<_>>().join(",");
            let ready_dir = tempfile::Builder::new().prefix("cuteafd-smoke-lock-").tempdir()?;
            let ready_file = ready_dir.path().join("granted.json");
            let stderr = File::create(ready_dir.path().join("stderr.log"))?;
            let wait_secs = if wait { wait_secs } else { 0 };
            let needs_exclusive = wanted.iter().any(|n| matches!(*n, "kakapo.lock" | "cassowary.lock"));
            let mut cmd = Command::new(ps_bin);
            cmd.arg("--root").arg(ps_root).args(["resource", "hold", "--locks", &lock_csv]);
            if needs_exclusive {
                cmd.arg("--exclusive");
            }
            let child = cmd.args(["--wait", &wait_secs.to_string(), "--owner", "cuteafd-bench-smoke", "--ready-file"])
                // The holder must survive a signal to the smoke process group
                // until ServingCleanup has stopped the hardware it protects.
                .arg(&ready_file).process_group(0).stderr(Stdio::from(stderr)).spawn()
                .with_context(|| format!("spawning {} resource hold", ps_bin.display()))?;
            let mut lease = PsLease { child, _ready_dir: ready_dir,
                refs: wanted.iter().map(|&name| (name, 0)).collect(), grant: None };
            let deadline = Instant::now() + Duration::from_secs(wait_secs.saturating_add(5));
            loop {
                if let Some(sig) = cancelled() {
                    return Err(Cancelled(sig).into());
                }
                if let Some(status) = lease.child.try_wait()? {
                    // PeerSwarm's defined WAIT_TIMEOUT is 75. Other failures
                    // are fatal, not an excuse to bypass the lease scheduler.
                    if !wait && status.code() == Some(75) {
                        return Ok(false);
                    }
                    bail!("peerswarm resource hold for {lock_csv} exited early ({status}){}", lease.stderr_detail());
                }
                if ready_file.is_file() {
                    if let Ok(raw) = std::fs::read_to_string(&ready_file) {
                        if let Ok(val) = serde_json::from_str::<Value>(&raw) {
                            lease.grant = LeaseEnv::from_ready_json(&val);
                        }
                    }
                    break;
                }
                if Instant::now() >= deadline {
                    bail!("timed out after {wait_secs} s waiting for peerswarm locks {lock_csv}{}", lease.stderr_detail());
                }
                std::thread::sleep(Duration::from_millis(25));
            }
            self.ps_leases.push(lease);
            self.acquire_refs(names);
            return Ok(true);
        }
        if !self.ps_leases.is_empty() {
            bail!("PeerSwarm unavailable while smoke leases are held; refusing fallback locks");
        }
        if !wait {
            return self.try_take_in(dir, names, &parent.join(","));
        }
        std::fs::create_dir_all(dir)?;
        let deadline = Instant::now() + Duration::from_secs(wait_secs);
        let ticket = if fair::inside_gate(&dir) { None } else { Some(fair::Ticket::take(&dir, &wanted)?) };
        loop {
            if !ticket.as_ref().map_or(Ok(false), |t| t.older_conflict())? {
                let mut taken = Vec::new();
                for &name in &wanted {
                    let file = File::options().create(true).append(true).open(dir.join(name))?;
                    match file.try_lock() {
                        Ok(()) => taken.push((name, file)),
                        Err(std::fs::TryLockError::WouldBlock) => break,
                        Err(error) => bail!("locking {name}: {error}"),
                    }
                }
                if taken.len() == wanted.len() {
                    for (name, file) in taken {
                        self.held.insert(name, (file, 0));
                    }
                    break;
                }
            }
            if let Some(signal) = cancelled() {
                return Err(Cancelled(signal).into());
            }
            if Instant::now() >= deadline {
                bail!("timed out after {wait_secs} s waiting for a fair turn on {}", wanted.join(","));
            }
            std::thread::sleep(Duration::from_secs(2));
        }
        drop(ticket);
        self.acquire_refs(names);
        Ok(true)
    }

    fn try_take_in(&mut self, dir: &Path, names: &[&'static str], parent: &str) -> Result<bool> {
        std::fs::create_dir_all(dir)?;
        let mut taken = Vec::new();
        for &name in names {
            if self.held.contains_key(name) || parent.split(',').any(|p| p.trim_end_matches(".lock") == name.trim_end_matches(".lock")) {
                continue;
            }
            let file = File::options().create(true).append(true).open(dir.join(name))?;
            match file.try_lock() {
                Ok(()) => taken.push((name, file)),
                Err(_) => {
                    // Give back what this attempt took; another agent holds the hardware.
                    for (_, file) in taken {
                        let _ = file.unlock();
                    }
                    return Ok(false);
                }
            }
        }
        for (name, file) in taken {
            self.held.insert(name, (file, 0));
        }
        for name in names {
            if let Some((_, count)) = self.held.get_mut(name) {
                *count += 1;
            }
        }
        Ok(true)
    }

    fn release(&mut self, names: &[&'static str]) {
        for name in names {
            let drop_it = match self.held.get_mut(name) {
                Some((_, count)) => {
                    *count = count.saturating_sub(1);
                    *count == 0
                }
                None => false,
            };
            if drop_it {
                if let Some((file, _)) = self.held.remove(name) {
                    let _ = file.unlock();
                }
            }
            for lease in &mut self.ps_leases {
                if let Some(count) = lease.refs.get_mut(name) {
                    *count = count.saturating_sub(1);
                }
            }
        }
        self.ps_leases.retain(|lease| lease.refs.values().any(|&count| count != 0));
    }
}

/// The build label entries are expected to run.
fn expected_build(args: &SmokeArgs, matrix: &Matrix) -> String {
    if let Some(build) = args.build.clone().or_else(|| matrix.build.clone()) {
        return build;
    }
    let git = |a: &[&str]| Command::new("git").arg("-C").arg(&args.repo).args(a).output().ok()
        .filter(|o| o.status.success()).map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
    match git(&["rev-parse", "HEAD"]) {
        Some(head) => {
            let dirty = git(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
            format!("{}{}", &head[..head.len().min(12)], if dirty { "+dirty" } else { "" })
        }
        None => "unknown".into(),
    }
}

const STATE_LOCK_NAME: &str = ".smoke.lock";

#[derive(Debug)]
struct StateLock {
    // Kept open for the advisory flock; dropped without unlinking so
    // concurrent processes keep locking the same inode.
    file: File,
}

impl StateLock {
    fn acquire(state_dir: &Path, matrix: &str, build: Option<&str>, command: &str) -> Result<Self> {
        use std::io::{Read, Seek, SeekFrom};
        use std::os::unix::fs::OpenOptionsExt;

        std::fs::create_dir_all(state_dir).with_context(|| format!("creating {}", state_dir.display()))?;
        let lock_path = state_dir.join(STATE_LOCK_NAME);
        match std::fs::symlink_metadata(&lock_path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                bail!("refusing symlink state lock: {}", lock_path.display());
            }
            Ok(meta) if !meta.file_type().is_file() => {
                bail!("refusing non-regular state lock: {}", lock_path.display());
            }
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => return Err(err).with_context(|| format!("inspecting {}", lock_path.display())),
        }
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .mode(0o644)
            .open(&lock_path)
            .with_context(|| format!("opening {}", lock_path.display()))?;
        match file.try_lock() {
            Ok(()) => {}
            Err(std::fs::TryLockError::WouldBlock) => {
                let mut raw = Vec::new();
                let _ = file.seek(SeekFrom::Start(0));
                let _ = (&file).take(16 * 1024).read_to_end(&mut raw);
                let holder = format_lock_holder(&String::from_utf8_lossy(&raw));
                let detail = if holder.is_empty() { String::new() } else { format!(" ({holder})") };
                bail!(
                    "{} is already locked by another live smoke run{detail}; \
                     use a fresh --state directory or wait for the active run to finish",
                    state_dir.display(),
                );
            }
            Err(std::fs::TryLockError::Error(err)) => {
                return Err(err).with_context(|| format!("locking {}", lock_path.display()));
            }
        }
        let mut meta = serde_json::Map::new();
        meta.insert("pid".into(), Value::from(std::process::id()));
        if let Some(host) = std::fs::read_to_string("/proc/sys/kernel/hostname")
            .ok()
            .map(|h| h.trim().to_string())
            .filter(|h| !h.is_empty())
        {
            meta.insert("host".into(), Value::from(host));
        }
        if !matrix.is_empty() {
            meta.insert("matrix".into(), Value::from(matrix));
        }
        if let Some(build) = build.filter(|b| !b.is_empty()) {
            meta.insert("build".into(), Value::from(build));
        }
        meta.insert("started_at".into(), Value::from(crate::report::now_rfc3339()));
        if !command.is_empty() {
            meta.insert("command".into(), Value::from(command));
        }
        let mut payload = serde_json::to_vec_pretty(&Value::Object(meta))?;
        payload.push(b'\n');
        // Truncate only after acquiring the flock so a contending run never clears the holder's info.
        file.set_len(0).with_context(|| format!("truncating {}", lock_path.display()))?;
        file.seek(SeekFrom::Start(0)).with_context(|| format!("seeking {}", lock_path.display()))?;
        file.write_all(&payload).with_context(|| format!("writing {}", lock_path.display()))?;
        file.sync_all().with_context(|| format!("syncing {}", lock_path.display()))?;
        Ok(Self { file })
    }
}

impl Drop for StateLock {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

fn format_lock_holder(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(trimmed) {
        let mut parts = Vec::new();
        if let Some(pid) = map.get("pid").and_then(Value::as_u64) {
            parts.push(format!("pid={pid}"));
        }
        for key in ["host", "matrix", "build", "started_at"] {
            if let Some(val) = map.get(key).and_then(Value::as_str).filter(|s| !s.is_empty()) {
                parts.push(format!("{key}={val}"));
            }
        }
        if let Some(cmd) = map.get("command").and_then(Value::as_str).filter(|s| !s.is_empty()) {
            parts.push(format!("cmd={cmd}"));
        }
        if !parts.is_empty() {
            return parts.join("; ");
        }
    }
    trimmed.chars().take(200).collect()
}

fn smoke_command() -> String {
    std::env::args_os()
        .map(|arg| {
            let s = arg.to_string_lossy();
            if !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_./:=@,+".contains(&b)) {
                s.into_owned()
            } else {
                format!("'{}'", s.replace('\'', "'\\''"))
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

struct Paths {
    state: PathBuf,
    configs: PathBuf,
    logs: PathBuf,
}

fn load_state(path: &Path) -> BTreeMap<String, Outcome> {
    std::fs::read_to_string(path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
}

fn save_state(path: &Path, state: &BTreeMap<String, Outcome>) -> Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(state)?)?;
    std::fs::rename(tmp, path)?;
    Ok(())
}

/// `post_load_c1` runs after the widest level; `post_load_repeat` replays the levels C1.
fn check_post_load(entry: &Entry) -> Result<()> {
    if let Some(options) = &entry.sweep_verify {
        options.validate().with_context(|| format!("{}: sweep_verify", entry.name))?;
        anyhow::ensure!(entry.levels.is_none() && entry.prefill_lengths.is_none() && entry.sweep_c1.is_none()
            && entry.post_load_c1 != Some(true), "{}: sweep_verify runs alone (no levels, prefill lengths or C1 sweep)", entry.name);
    }
    if let Some(options) = &entry.sweep_c1 {
        options.validate()?;
        anyhow::ensure!(entry.levels.as_deref() == Some(&[1]) && entry.prefill_lengths.is_none()
            && entry.post_load_c1 != Some(true), "C1 corpus sweep needs levels=[1], no prefill lengths or post-load C1");
    }
    if entry.post_load_c1 == Some(true) && entry.levels.is_none() {
        bail!("{}: post_load_c1 needs levels (it runs after the widest one)", entry.name);
    }
    if entry.post_load_repeat == Some(true) && entry.post_load_c1 != Some(true) {
        bail!("{}: post_load_repeat needs post_load_c1 (it replays the levels C1 there)", entry.name);
    }
    Ok(())
}

/// `sweep_passes` is 1..=[`MAX_SWEEP_PASSES`] and has something to repeat:
/// a client-side sweep or a profile that runs `context_load`.
fn check_sweep_passes(entry: &Entry, profile: &str) -> Result<()> {
    let passes = entry.passes();
    anyhow::ensure!((1..=MAX_SWEEP_PASSES).contains(&passes), "{}: sweep_passes must be 1..={MAX_SWEEP_PASSES}, got {passes}", entry.name);
    if passes > 1 && !entry.sweeps() && !runs_context_load(profile) {
        bail!("{}: sweep_passes repeats the client-side sweep and context_load; this entry runs neither", entry.name);
    }
    Ok(())
}

/// `sweep_window` applies to decode/prefill client sweeps (`levels`, `prefill_lengths`, `sweep_c1`).
fn check_sweep_window(entry: &Entry) -> Result<()> {
    let Some(policy) = &entry.sweep_window else { return Ok(()) };
    policy.validate().with_context(|| format!("{}: sweep_window", entry.name))?;
    if entry.sweep_verify.is_some() {
        bail!("{}: sweep_window applies to decode/prefill sweeps, not sweep_verify", entry.name);
    }
    if entry.levels.is_none() && entry.prefill_lengths.is_none() && entry.sweep_c1.is_none() {
        bail!("{}: sweep_window needs levels, prefill_lengths or sweep_c1", entry.name);
    }
    if policy.level_repeats > 1 && entry.sweep_c1.is_some() {
        bail!(
            "{}: sweep_window.level_repeats > 1 is not supported with sweep_c1 (got level_repeats={}; use level_repeats=1 or distinct C1 corpus seeds)",
            entry.name,
            policy.level_repeats,
        );
    }
    if policy.level_repeats > 1 && entry.levels.as_deref().is_none_or(<[usize]>::is_empty) {
        bail!("{}: sweep_window.level_repeats > 1 needs levels", entry.name);
    }
    if entry.set.get("API_KEY_FILE").is_some_and(|v| v.trim().is_empty()) {
        if let Some(reason) = policy.cold_auth_reason(entry.post_load_repeat == Some(true)) {
            bail!(
                "{}: sweep_window ({reason}) can send {}: 1, which requires an authorised server; \
                remove the empty API_KEY_FILE override (smoke assigns an API key automatically) \
                or use dirty_retries=0 (and level_repeats=1 for post_load_repeat)",
                entry.name,
                crate::client::COLD_HEADER,
            );
        }
    }
    Ok(())
}

fn check_panel_config(entry: &Entry, profile: &str) -> Result<()> {
    crate::panel_config::validate(&entry.panel_config)?;
    if entry.panel_config.get("concurrency").is_some_and(crate::panel_config::c64_receipts)
        && (entry.sweeps() || profile != "panels:concurrency")
    {
        bail!("{}: C64 receipts require panels:concurrency without external sweeps", entry.name);
    }
    Ok(())
}

/// Whether a profile (a built-in name or `panels:a,b`) includes `context_load`.
fn runs_context_load(profile: &str) -> bool {
    match profile.strip_prefix("panels:") {
        Some(list) => list.split(',').any(|id| id.trim() == "context_load"),
        None => crate::profiles::builtin().iter().any(|p| p.name == profile && p.panels.iter().any(|p| p.id == "context_load")),
    }
}

pub fn run(args: SmokeArgs) -> Result<()> {
    let matrix: Matrix = serde_json::from_str(&std::fs::read_to_string(&args.matrix)
        .with_context(|| format!("{}", args.matrix.display()))?).context("parsing the matrix")?;
    crate::publish::validate_retired(&matrix.retired)?;
    let repo = args.repo.canonicalize().context("--repo")?;
    // ./run.sh runs inside --repo: every path handed to it must be absolute.
    let out_root = std::path::absolute(args.out_root.clone().unwrap_or_else(|| repo.clone())).context("--out-root")?;
    let state_dir = std::path::absolute(expand(&args.state)).context("--state")?;
    let read_only = args.dry_run || args.print_locks;
    let _state_lock = if read_only {
        None
    } else {
        Some(StateLock::acquire(
            &state_dir,
            &args.matrix.display().to_string(),
            args.build.as_deref().or(matrix.build.as_deref()),
            &smoke_command(),
        )?)
    };
    let paths = Paths { state: state_dir.join("state.json"), configs: state_dir.join("configs"), logs: state_dir.join("logs") };
    if !read_only {
        std::fs::create_dir_all(&paths.configs)?;
        std::fs::create_dir_all(&paths.logs)?;
    }
    let build = expected_build(&args, &matrix);
    let mut names = std::collections::HashSet::new();
    let mut entries = Vec::new();
    for raw in &matrix.entries {
        let mut entry = raw.merged(&matrix.defaults);
        if entry.name.is_empty() || !entry.name.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c)) {
            bail!("matrix entry names must be non-empty [A-Za-z0-9._-]: {:?}", entry.name);
        }
        if !names.insert(entry.name.clone()) {
            bail!("duplicate matrix entry {}", entry.name);
        }
        if args.only.as_ref().is_some_and(|only| !only.contains(&entry.name)) {
            continue;
        }
        let profile = entry.profile.as_deref().or(matrix.profile.as_deref()).unwrap_or("smoke");
        crate::profiles::validate_selection(profile).map_err(anyhow::Error::msg)?;
        if let Some(levels) = &entry.levels {
            let text = levels.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
            crate::sweep::parse_levels(&text).map_err(|e| anyhow::anyhow!("{}: {e}", entry.name))?;
        }
        if let Some(lengths) = &entry.prefill_lengths {
            let text = lengths.iter().map(u64::to_string).collect::<Vec<_>>().join(",");
            crate::sweep::parse_lengths(&text).map_err(|e| anyhow::anyhow!("{}: {e}", entry.name))?;
        }
        check_post_load(&entry)?;
        check_sweep_passes(&entry, profile)?;
        check_sweep_window(&entry)?;
        if entry.window.is_some() && !entry.sweeps() {
            bail!("{}: window needs levels, prefill_lengths or sweep_verify (it frames the sweep's timed requests)", entry.name);
        }
        if (entry.prefill_repeat == Some(true) || entry.prefill_purge.is_some() || entry.prefill_idle_seconds.is_some()) && entry.prefill_lengths.is_none() {
            bail!("{}: prefill_repeat, prefill_purge and prefill_idle_seconds need prefill_lengths", entry.name);
        }
        crate::sweep::PrefillOptions { idle_seconds: entry.prefill_idle_seconds.unwrap_or(0.0), ..Default::default() }
            .idle_duration().with_context(|| format!("{}: prefill_idle_seconds", entry.name))?;
        let set = entry.lossless_set.as_ref().map(|path| crate::panels::lossless::CaseSet::load(&args.repo.join(path))
            .with_context(|| format!("{}: lossless_set", entry.name))).transpose()?;
        if let Some(dump) = &entry.lossless_dump {
            dump.validate(&set.unwrap_or_else(crate::panels::lossless::CaseSet::default_set))
                .map_err(|e| anyhow::anyhow!("{}: lossless_dump: {e}", entry.name))?;
        }
        check_panel_config(&entry, profile)?;
        let defaults = crate::panels::context_load::Options::default();
        crate::panels::context_load::Options {
            lengths: entry.context_lengths.clone().unwrap_or(defaults.lengths),
            levels: entry.context_levels.clone().unwrap_or(defaults.levels),
            suffix_tokens: entry.context_suffix.unwrap_or(defaults.suffix_tokens),
        }.validate().map_err(|e| anyhow::anyhow!("{}: {e}", entry.name))?;
        if let Some(source) = &entry.expert_use {
            entry.expert_use = Some(keep_expert_use(&state_dir, &entry.name, source, !args.dry_run && !args.print_locks)?);
        }
        entries.push(entry);
    }
    // Benchmark controls and inference on the launched servers take an API key:
    // an entry's own API_KEY_FILE is used unchanged, else one private key per
    // state directory (created on the first real run, never printed).
    let smoke_key = assign_api_keys(&mut entries, &state_dir);
    if !read_only && entries.iter().any(|e| e.set.get("API_KEY_FILE").is_some_and(|f| Path::new(f) == smoke_key)) {
        ensure_key_file(&smoke_key)?;
        eprintln!("smoke API key file: {}", smoke_key.display());
    }
    let mut state = load_state(&paths.state);
    let pending: Vec<Entry> = entries.iter().filter(|e| {
        let done = state.get(&e.name).is_some_and(|o| o.status == "done" && o.key == e.key() && o.build == build);
        if done && !args.force {
            eprintln!("skip {} (done for build {build})", e.name);
        }
        args.force || !done
    }).cloned().collect();
    eprintln!("{} entries, {} to run, build {build}, up to {} at once", entries.len(), pending.len(), args.parallel);
    if args.print_locks {
        println!("{}", print_locks_line(&pending));
        return Ok(());
    }
    check_nested_holds(&pending, Some(&repo))?;
    if args.dry_run {
        for e in &pending {
            eprintln!("  {} api_key_file={} family={} gpus={:?} sparks={:?} locks={:?} levels={:?} post_load_c1={} post_load_repeat={} prefill_lengths={:?} prefill_repeat={} prefill_idle_seconds={} prefill_purge={} sweep_tokens={} baseline={} window={} lossless_set={} lossless_dump={:?} lossless_concurrency={} context_lengths={:?} context_levels={:?} context_suffix={} panel_config={} fabric={} worker_stop={} warm_prelude=server-v1 matched_panel_window={} sweep_verify={} sweep_passes={} sweep_window={} set={:?}",
                e.name, e.set.get("API_KEY_FILE").map_or("-", String::as_str), e.family.as_deref().unwrap_or("?"), e.gpus, e.sparks, locks_for(e), e.levels,
                e.post_load_c1.unwrap_or(false), e.post_load_repeat.unwrap_or(false), e.prefill_lengths,
                e.prefill_repeat.unwrap_or(false), e.prefill_idle_seconds.unwrap_or(0.0), e.prefill_purge.is_some(),
                e.sweep_tokens.unwrap_or(crate::sweep::TOKENS), e.baseline.unwrap_or(true), e.window.is_some(),
                e.lossless_set.as_deref().unwrap_or("default"), e.lossless_dump, e.lossless_concurrency.unwrap_or(1), e.context_lengths, e.context_levels, e.context_suffix.unwrap_or(0), serde_json::json!(e.panel_config), e.fabric.unwrap_or(true),
                WORKER_STOP, e.matched_panel_window.unwrap_or(false),
                e.sweep_verify.as_ref().map_or("-".into(), |v| serde_json::json!(v).to_string()), e.passes(),
                e.sweep_window.as_ref().map_or("-".into(), |w| serde_json::json!(w).to_string()), e.set);
        }
        return Ok(());
    }
    let profile = matrix.profile.clone().unwrap_or_else(|| "smoke".into());
    let inflight = Arc::new(Inflight::default());
    inflight.install()?;
    let mut queue: std::collections::VecDeque<Entry> = pending.into();
    let mut running: Vec<Entry> = Vec::new();
    let mut locks = Locks::new();
    let _cleanup = ServingCleanup(inflight.clone());
    let (done_tx, done_rx) = mpsc::channel::<(String, Outcome)>();
    let started = Instant::now();
    let mut waiting_note = Instant::now() - Duration::from_secs(600);
    while !queue.is_empty() || !running.is_empty() {
        if let Some(signal) = inflight.cancelled() {
            return cancel_run(&inflight, signal, &running, &mut state, &paths, &state_dir, &entries, &build, started);
        }
        locks.check_alive()?;
        // Start whatever fits beside the running entries.
        let mut started_one = false;
        if running.len() < args.parallel.max(1) {
            let base_of = |e: &Entry| e.config.as_ref().map(|c| repo.join(c)).and_then(|p| read_config(&p).ok())
                .unwrap_or_default();
            if let Some(index) = queue.iter().position(|e| running.iter().all(|r| disjoint(e, r, &base_of(e)))) {
                let entry = queue[index].clone();
                let needed = locks_for(&entry);
                if running.is_empty() {
                    eprintln!("{}: waiting in line for {needed:?}", entry.name);
                }
                if locks.take_for_entry(&entry, Some(&repo), running.is_empty(), &|| inflight.cancelled())? {
                    let lease_env = locks.lease_env_for(&entry);
                    queue.remove(index);
                    running.push(entry.clone());
                    started_one = true;
                    let (tx, repo, out_root, profile, build) = (done_tx.clone(), repo.clone(), out_root.clone(),
                        entry.profile.clone().unwrap_or_else(|| profile.clone()), build.clone());
                    let (configs, logs) = (paths.configs.clone(), paths.logs.clone());
                    let parallel = args.parallel > 1;
                    let inflight = inflight.clone();
                    std::thread::spawn(move || {
                        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(||
                            run_entry(&entry, &repo, &out_root, &configs, &logs, &profile, &build, parallel, &inflight, lease_env.as_ref())))
                        {
                            Ok(outcome) => { let _ = tx.send((entry.name.clone(), outcome)); }
                            Err(_) => {
                                // Wake the scheduler's bounded cancellation path rather
                                // than leaving this entry and its locks waiting forever.
                                let _ = inflight.signal.compare_exchange(0, signal_hook::consts::SIGTERM as usize,
                                    Ordering::SeqCst, Ordering::SeqCst);
                            }
                        }
                    });
                } else if waiting_note.elapsed() > Duration::from_secs(120) {
                    eprintln!("waiting for {needed:?} (held by another agent) for {}", entry.name);
                    waiting_note = Instant::now();
                }
            }
        }
        if started_one {
            continue;
        }
        match done_rx.recv_timeout(Duration::from_secs(1)) {
            Ok((name, outcome)) => {
                // A signal can arrive while recv_timeout waits; cancelled entries
                // leave their teardown registered for cancel_run, not lock release.
                if let Some(signal) = inflight.cancelled() {
                    return cancel_run(&inflight, signal, &running, &mut state, &paths, &state_dir, &entries, &build, started);
                }
                if let Some(index) = running.iter().position(|e| e.name == name) {
                    let entry = running.remove(index);
                    locks.release(&locks_for(&entry));
                }
                eprintln!("{name}: {}{}", outcome.status, outcome.error.as_deref().map(|e| format!(" ({e})")).unwrap_or_default());
                state.insert(name, outcome);
                save_state(&paths.state, &state)?;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    if let Some(signal) = inflight.cancelled() {
        return cancel_run(&inflight, signal, &running, &mut state, &paths, &state_dir, &entries, &build, started);
    }
    let summary = summary(&entries, &state, &build, started.elapsed().as_secs_f64());
    std::fs::write(state_dir.join("summary.md"), &summary)?;
    println!("{summary}");
    let failed = entries.iter().filter(|e| state.get(&e.name).is_none_or(|o| o.status != "done")).count();
    if failed > 0 {
        bail!("{failed} of {} entries did not finish (see {})", entries.len(), state_dir.join("summary.md").display());
    }
    Ok(())
}

/// A signal cancelled the run: tear down everything launched (bounded), record
/// the running entries as cancelled and return [`Cancelled`]. The caller's
/// locks are released only after this returns, once the containers are gone.
#[allow(clippy::too_many_arguments)]
fn cancel_run(inflight: &Inflight, signal: i32, running: &[Entry], state: &mut BTreeMap<String, Outcome>, paths: &Paths,
    state_dir: &Path, entries: &[Entry], build: &str, started: Instant) -> Result<()> {
    let reason = Cancelled(signal);
    eprintln!("smoke: {reason}; tearing down {} running entr{}", running.len(), if running.len() == 1 { "y" } else { "ies" });
    let torn = inflight.cancel_all();
    for entry in running {
        let error = if torn.contains(&entry.name) { format!("{reason}; its containers were torn down") }
            else { format!("{reason}; container cleanup unconfirmed; inspect instance unconfirmed-containers.json markers") };
        state.insert(entry.name.clone(), Outcome { key: entry.key(), build: build.to_string(), status: "cancelled".into(),
            error: Some(error), finished: crate::report::now_rfc3339(), ..Outcome::default() });
    }
    let _ = save_state(&paths.state, state);
    let summary = summary(entries, state, build, started.elapsed().as_secs_f64());
    let _ = std::fs::write(state_dir.join("summary.md"), &summary);
    println!("{summary}");
    Err(reason.into())
}

fn summary(entries: &[Entry], state: &BTreeMap<String, Outcome>, build: &str, seconds: f64) -> String {
    let mut out = format!("# Release smoke · build {build} · {}\n\n", crate::render::seconds(seconds));
    out.push_str("| Entry | Status | Ready | C1 code | 8K prefill | Quality | Report |\n");
    out.push_str("| --- | --- | ---: | ---: | ---: | --- | --- |\n");
    for e in entries {
        let Some(o) = state.get(&e.name) else {
            out.push_str(&format!("| {} | not run | | | | | |\n", e.name));
            continue;
        };
        let opt = |v: Option<f64>, f: fn(f64) -> String| v.map(f).unwrap_or_default();
        out.push_str(&format!("| {} | {}{} | {} | {} | {} | {} | {} |\n", e.name, o.status,
            o.error.as_deref().map(|e| format!(": {}", e.chars().take(80).collect::<String>())).unwrap_or_default(),
            opt(o.launch_s, crate::render::seconds), opt(o.code_tok_s, crate::render::rate),
            opt(o.prefill_tok_s, crate::render::rate), o.quality.clone().unwrap_or_default(),
            o.dir.clone().unwrap_or_default()));
    }
    for e in entries {
        if let Some(o) = state.get(&e.name) {
            for phase in &o.fabric {
                out.push_str(&format!("\nFabric {} / {} ({}): NIC / engine / SparkNest / headers estimate (engine lower bound) / residual bytes (tx+rx per host; ACK/retry/skew remain residual)\n", e.name, phase.name, if phase.timed { "timed" } else { "envelope" }));
                for p in &phase.ports {
                    let pair = |a: Option<u64>, b: Option<u64>| a.zip(b).map(|(a,b)| a.saturating_add(b).to_string()).unwrap_or_else(|| "unknown".into());
                    out.push_str(&format!("- {} {}/{}: {} / {} / {} / {} / {}\n", p.host, p.device, p.port,
                        pair(p.sent_bytes,p.received_bytes), pair(p.engine_sent_bytes,p.engine_received_bytes),
                        pair(p.sparknest_sent_bytes,p.sparknest_received_bytes), pair(p.estimated_header_sent_bytes,p.estimated_header_received_bytes),
                        pair(p.foreign_sent_bytes,p.foreign_received_bytes)));
                }
            }
            if let Some(line) = o.sweep.as_ref().and_then(|sweep| graph_band_line(&sweep.pass_graph_bands())) {
                out.push_str(&format!("\nGraph captures {}: {line}\n", e.name));
            }
            for caveat in &o.caveats { out.push_str(&format!("\nNote {}: {caveat}\n",e.name)); }
        }
    }
    out
}

/// One summary line for a sweep's timed graph bands: all capture-free, or
/// each band that captured or had no comparable counters.
fn graph_band_line(bands: &[Value]) -> Option<String> {
    if bands.is_empty() { return None; }
    let flagged: Vec<String> = bands.iter().filter(|band| band["zero_captures"] != true).map(|band| {
        let name = match band["pass"].as_u64() {
            Some(pass) => format!("pass {pass} {}", band["band"].as_str().unwrap_or("?")),
            None => band["band"].as_str().unwrap_or("?").to_string(),
        };
        if band["available"] == true {
            format!("{name} {} process / {} device-cache captures", band["captures"], band["device_captures"])
        } else {
            format!("{name} unavailable ({})", band["reason"].as_str().unwrap_or("?"))
        }
    }).collect();
    Some(if flagged.is_empty() {
        format!("all {} timed bands capture-free", bands.len())
    } else {
        format!("{} of {} timed bands not capture-free: {}", flagged.len(), bands.len(), flagged.join("; "))
    })
}

/// Every entry serves an API key: its own API_KEY_FILE, else `<state>/api-key`
/// (returned). Keys only; the file is created by [`ensure_key_file`].
fn assign_api_keys(entries: &mut [Entry], state_dir: &Path) -> PathBuf {
    let smoke_key = state_dir.join("api-key");
    for entry in entries {
        entry.set.entry("API_KEY_FILE".into()).or_insert_with(|| smoke_key.display().to_string());
    }
    smoke_key
}

/// A private (0600) random key at `path`, created once and then reused; refuses a
/// symlink or a file other users can read.
fn ensure_key_file(path: &Path) -> Result<()> {
    use std::io::Write;
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    match std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(path) {
        Ok(mut file) => {
            let key = format!("{}{}", uuid::Uuid::new_v4().simple(), uuid::Uuid::new_v4().simple());
            file.write_all(format!("{key}\n").as_bytes())?;
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(error).with_context(|| format!("{}", path.display())),
    }
    let meta = std::fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() || meta.permissions().mode() & 0o077 != 0 {
        bail!("{} must be a private (0600) regular file", path.display());
    }
    Ok(())
}

#[cfg(test)]
fn managed_launch_defaults_from_env() -> Option<(String, u16, u16)> {
    LeaseEnv::from_env().map(|env| env.launch_defaults())
}

fn managed_parallel_instance(derived_instance: &str, entry_name: &str) -> String {
    let clean: String = entry_name.chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') { c } else { '-' })
        .collect();
    let candidate = format!("{derived_instance}-{clean}");
    if candidate.len() <= 41 {
        return candidate;
    }
    let digest = {
        use sha2::Digest;
        sha2::Sha256::digest(entry_name.as_bytes())
    };
    let suffix = format!("{:02x}{:02x}{:02x}", digest[0], digest[1], digest[2]);
    let prefix_max = 41usize.saturating_sub(derived_instance.len() + 2 + suffix.len());
    if prefix_max > 0 {
        let prefix: String = clean.chars().take(prefix_max).collect();
        let trimmed = prefix.trim_end_matches(['-', '_', '.']);
        if !trimmed.is_empty() {
            return format!("{derived_instance}-{trimmed}-{suffix}");
        }
    }
    format!("{derived_instance}-{suffix}")
}

/// Families that never use a Spark. Their launch refuses the keys of the Spark workers, such as `EXPERT_PORT`
/// (`_family_allowed_keys` in `scripts/lib/family-keys.sh`).
fn rtx_only_family(family: Option<&str>) -> bool {
    matches!(family, Some("qwen3_5" | "lfm3"))
}

fn parallel_entry_subslot(entry: &Entry) -> u16 {
    match entry.gpus.as_deref() {
        Some([gpu, ..]) if *gpu > 0 => (*gpu).min(7) as u16,
        _ => 0,
    }
}

fn write_config_with_lease(
    entry: &Entry,
    repo: &Path,
    configs: &Path,
    parallel: bool,
    lease_env: Option<&LeaseEnv>,
) -> Result<PathBuf> {
    let managed_defaults = lease_env.map(LeaseEnv::launch_defaults);
    let leased_gpus = lease_env.map(|l| l.gpu_devices.as_slice());
    write_config_inner(entry, repo, configs, parallel, managed_defaults, leased_gpus)
}

#[cfg(test)]
fn write_config_with_defaults(
    entry: &Entry,
    repo: &Path,
    configs: &Path,
    parallel: bool,
    managed_defaults: Option<(String, u16, u16)>,
) -> Result<PathBuf> {
    write_config_inner(entry, repo, configs, parallel, managed_defaults, None)
}

fn write_config_inner(
    entry: &Entry,
    repo: &Path,
    configs: &Path,
    parallel: bool,
    managed_defaults: Option<(String, u16, u16)>,
    leased_gpus: Option<&[u32]>,
) -> Result<PathBuf> {
    let base = entry.config.as_ref().map(|c| repo.join(c)).unwrap_or_else(|| repo.join("cuteafd.config"));
    let mut text = std::fs::read_to_string(&base).with_context(|| format!("{}", base.display()))?;
    let base_map = read_config(&base).unwrap_or_default();
    text.push_str(&format!("\n# bench smoke entry {}\n", entry.name));
    let mut set = entry.set.clone();
    // Smoke drives the run through /v1/bench, which the launcher serves only on request.
    set.insert("ENABLE_BENCH".into(), "on".into());
    // Decide operator-pinned INSTANCE strictly from base config and entry.set,
    // before any auto-inserted parallel container name.
    let operator_pinned_instance = base_map.get("INSTANCE").is_some_and(|v| !v.is_empty())
        || entry.set.get("INSTANCE").is_some_and(|v| !v.is_empty());
    if let Some((derived_instance, derived_api_port, derived_expert_port)) = managed_defaults {
        if !operator_pinned_instance {
            if parallel && entry.family.as_deref() != Some("deepseek_v41") {
                set.insert("INSTANCE".into(), managed_parallel_instance(&derived_instance, &entry.name));
            } else {
                set.insert("INSTANCE".into(), derived_instance);
            }
        }
        let sub = if parallel { parallel_entry_subslot(entry) } else { 0 };
        let api_port = if sub == 0 { derived_api_port } else { derived_api_port + 200 };
        let expert_port = if sub == 0 { derived_expert_port } else { derived_expert_port + 20 };
        // Always separate default ports (:8000 / 19441) under managed leases even when INSTANCE is explicit.
        let base_addr = base_map.get("ADDR").map(String::as_str).unwrap_or("");
        let base_addr_default = base_addr.is_empty() || base_addr.ends_with(":8000");
        if !entry.set.contains_key("ADDR") && base_addr_default {
            let default_host = if entry.family.as_deref() == Some("ergo") { "127.0.0.1" } else { "0.0.0.0" };
            let host = base_addr.rsplit_once(':').map(|(h, _)| h).filter(|h| !h.is_empty()).unwrap_or(default_host);
            set.insert("ADDR".into(), format!("{host}:{api_port}"));
        }
        let base_ep = base_map.get("EXPERT_PORT").map(String::as_str).unwrap_or("");
        let base_ep_default = base_ep.is_empty() || base_ep == "19441";
        if !entry.set.contains_key("EXPERT_PORT") && base_ep_default && !rtx_only_family(entry.family.as_deref()) {
            set.insert("EXPERT_PORT".into(), expert_port.to_string());
        }
        // Adopt leased GPU(s) (e.g. `gpu:1` granting `gpu1`) when neither base config
        // nor entry.set explicitly pinned COORDINATOR_GPUS.
        let base_has_coord = base_map.get("COORDINATOR_GPUS").is_some_and(|v| !v.is_empty());
        if !base_has_coord && !entry.set.contains_key("COORDINATOR_GPUS") {
            if let Some(gpus) = leased_gpus.filter(|g| !g.is_empty()) {
                let chosen: Vec<String> = match entry.gpus.as_deref() {
                    Some(eg) if !eg.is_empty() && eg.iter().all(|g| gpus.contains(g)) => {
                        eg.iter().map(u32::to_string).collect()
                    }
                    Some(eg) if eg.len() > 1 => gpus.iter().take(eg.len()).map(u32::to_string).collect(),
                    _ => vec![gpus[0].to_string()],
                };
                set.insert("COORDINATOR_GPUS".into(), chosen.join(","));
            }
        }
    } else if parallel && entry.family.as_deref() != Some("deepseek_v41") {
        // Distinct coordinator containers for launches side by side.
        set.entry("INSTANCE".into()).or_insert_with(|| entry.name.clone());
    }
    for (key, value) in &set {
        if matches!(key.as_str(), "BENCH_SIMULATED" | "BENCH_HARDWARE_CLASS") {
            continue;
        }
        text.push_str(&format!("{key}={value}\n"));
    }
    let path = configs.join(format!("{}.config", entry.name));
    std::fs::write(&path, text)?;
    Ok(path)
}

/// A config for the entry: the base file plus the entry's keys (later lines win).
#[cfg(test)]
fn write_config(entry: &Entry, repo: &Path, configs: &Path, parallel: bool) -> Result<PathBuf> {
    let env = LeaseEnv::from_env();
    write_config_with_lease(entry, repo, configs, parallel, env.as_ref())
}

/// The path of an open log file (Linux: through /proc).
fn log_path(log: &File) -> std::io::Result<PathBuf> {
    use std::os::fd::AsRawFd;
    std::fs::read_link(format!("/proc/self/fd/{}", log.as_raw_fd()))
}

/// `program args`, under `timeout` when bounded (a cancellation must finish
/// within [`CANCEL_TEARDOWN_S`]); unbounded otherwise, since a profiled
/// container's own stop timeout may be long.
fn tool(program: &Path, args: &[&str], bound: Option<u64>) -> Command {
    let mut command = match bound {
        Some(seconds) => {
            let mut command = Command::new("timeout");
            command.args([format!("--kill-after={KILL_AFTER_S}s"), format!("{seconds}s")]).arg(program);
            command
        }
        None => Command::new(program),
    };
    command.args(args);
    command
}

fn teardown_tool(program: &Path, args: &[&str], seconds: u64, deadline: Option<Instant>) -> Command {
    let Some(deadline) = deadline else { return tool(program, args, None) };
    let remaining = deadline.saturating_duration_since(Instant::now());
    let run = remaining.saturating_sub(Duration::from_millis(100)).min(Duration::from_secs(seconds));
    let mut command = Command::new("timeout");
    command.args(["--kill-after=0.1s".to_string(), format!("{:.3}s", run.as_secs_f64().max(0.001))])
        .arg(program).args(args);
    command
}

#[cfg(test)]
fn leased_sparks_from_env() -> Option<Vec<String>> {
    LeaseEnv::from_env().map(|env| env.verified_spark_hosts())
}

/// Authoritative resolved Spark host list for an entry's preflight markers,
/// worker log rotation, launch retention, normal teardown, `ServingCleanup`,
/// and `Inflight::cancel_all`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct ResolvedSparkHosts {
    hosts: Vec<String>,
    warnings: Vec<String>,
}

/// Pure effective Spark host selection matching `scripts/lib/release-common.sh`
/// (`release-common.sh:1886-1913,1985-2068`) and `run-family.sh:marker_launch_hosts`:
/// - `EXPERT_BACKEND=local` or RTX-only families (`qwen3_5`, `lfm3`) -> `[]`.
/// - Muse-Glimmer without an explicit `SPARK_COUNT` or `SPARK_HOSTS` -> `[]`.
/// - Non-empty `SPARK_COUNT` / `SPARK_HOSTS` env overrides win over the config file.
/// - Effective `SPARK_COUNT=0` -> `[]` (never widens to leased hosts).
/// - Under a managed lease (`leased = Some(verified_leased_hosts)`):
///   - Explicit `SPARK_HOSTS` -> those hosts present in `verified_leased_hosts`
///     (truncated to `SPARK_COUNT` when set).
///   - Otherwise -> `want_n = count.unwrap_or(verified_leased_hosts.len()).min(verified_leased_hosts.len())`,
///     keeping `SPARK_0..want_n-1_HOST` when all are leased, else taking
///     `verified_leased_hosts[..want_n]` (so unset count/CSV/indexed hosts
///     default to ALL verified leased hosts, matching `release-common.sh:2008-2026`).
/// - Without a managed lease (`leased = None`):
///   - Explicit `SPARK_HOSTS`, else contiguous `SPARK_0_HOST..`, truncated to
///     `SPARK_COUNT` when set.
fn select_effective_spark_hosts(
    config: &HashMap<String, String>,
    family: Option<&str>,
    env_spark_count: Option<&str>,
    env_spark_hosts: Option<&str>,
    leased: Option<&[String]>,
) -> Vec<String> {
    let req = config_spark_requirement(config, family, env_spark_count, env_spark_hosts);
    let count = (!req.use_all_available).then_some(req.required_count);
    if count == Some(0) {
        return Vec::new();
    }
    let explicit_hosts = req.explicit_hosts;
    let cfg_indexed = req.indexed_hosts;
    let Some(leased_hosts) = leased else {
        let mut hosts = explicit_hosts.unwrap_or(cfg_indexed);
        if let Some(c) = count {
            hosts.truncate(c);
        }
        return hosts;
    };
    if leased_hosts.is_empty() {
        return Vec::new();
    }
    if let Some(hosts) = explicit_hosts {
        return hosts
            .into_iter()
            .filter(|h| leased_hosts.iter().any(|l| l == h))
            .collect();
    }
    let want_n = count.unwrap_or(leased_hosts.len()).min(leased_hosts.len());
    if want_n == 0 {
        return Vec::new();
    }
    let all_cfg_leased = cfg_indexed.len() >= want_n
        && cfg_indexed[..want_n]
            .iter()
            .all(|h| leased_hosts.iter().any(|l| l == h));
    if all_cfg_leased {
        cfg_indexed[..want_n].to_vec()
    } else {
        leased_hosts[..want_n].to_vec()
    }
}

/// Fail-closed dual-use LAN seed (`kakapo`/`cassowary`) verification guard:
/// never admit an unverified seed into launch markers or SSH teardown.
fn filter_verified_spark_hosts(
    candidates: &[String],
    lease: Option<&LeaseEnv>,
    held: &[String],
    ps: Option<&(PathBuf, PathBuf)>,
    ticket: Option<u64>,
    warnings: &mut Vec<String>,
) -> Vec<String> {
    let mut verified_hosts = Vec::with_capacity(candidates.len());
    for host in candidates {
        if !is_lan_seed(host) {
            verified_hosts.push(host.clone());
            continue;
        }
        let verified = match lease {
            Some(active_lease) => active_lease.exclusive_seeds.iter().any(|s| s == host),
            None => {
                let excl = verify_exclusive_seeds_for_candidates(&[host.as_str()], held, ps, ticket);
                excl.contains(&host.as_str())
            }
        };
        if verified {
            verified_hosts.push(host.clone());
        } else {
            warnings.push(format!(
                "refusing unscoped SSH worker removal on unverified dual-use seed {host} (all-slot exclusivity not verified)"
            ));
        }
    }
    verified_hosts
}

/// Single authoritative resolver for effective verified Spark hosts from
/// `(config + env overrides, family, active_lease)`.
#[allow(clippy::too_many_arguments)]
fn resolve_effective_verified_spark_hosts(
    config: &HashMap<String, String>,
    family: Option<&str>,
    env_spark_count: Option<&str>,
    env_spark_hosts: Option<&str>,
    lease: Option<&LeaseEnv>,
    held: &[String],
    ps: Option<&(PathBuf, PathBuf)>,
    ticket: Option<u64>,
) -> ResolvedSparkHosts {
    let mut warnings = Vec::new();
    let effective_leased = lease.map(LeaseEnv::verified_spark_hosts);
    if let Some(active_lease) = lease {
        let dropped = active_lease.unverified_seeds();
        if !dropped.is_empty() {
            let req = config_spark_requirement(config, family, env_spark_count, env_spark_hosts);
            let would_use_dropped = req.required_count > 0
                || req.explicit_hosts.as_deref().unwrap_or(&[]).iter().any(|h| dropped.iter().any(|d| d == h))
                || req.indexed_hosts.iter().any(|h| dropped.iter().any(|d| d == h));
            if would_use_dropped {
                warnings.push(format!(
                    "skipping unscoped SSH worker removal on unverified dual-use seed(s) {dropped:?} (all-slot exclusivity not verified)"
                ));
            }
        }
    }
    let selected = select_effective_spark_hosts(
        config,
        family,
        env_spark_count,
        env_spark_hosts,
        effective_leased.as_deref(),
    );
    let hosts = filter_verified_spark_hosts(&selected, lease, held, ps, ticket, &mut warnings);
    ResolvedSparkHosts { hosts, warnings }
}

fn launch_hosts_from_spark_hosts(spark_hosts: &[String]) -> BTreeSet<String> {
    let mut hosts = BTreeSet::from(["raptor".to_string()]);
    hosts.extend(spark_hosts.iter().cloned());
    hosts
}

#[cfg(test)]
fn worker_hosts_with_lease(config: &HashMap<String, String>, leased: Option<&[String]>) -> Vec<String> {
    let env_count = std::env::var("SPARK_COUNT").ok();
    let env_hosts = std::env::var("SPARK_HOSTS").ok();
    select_effective_spark_hosts(config, None, env_count.as_deref(), env_hosts.as_deref(), leased)
}

#[cfg(test)]
fn worker_hosts(config: &HashMap<String, String>) -> Vec<String> {
    let leased = leased_sparks_from_env();
    worker_hosts_with_lease(config, leased.as_deref())
}

/// Rotate before launch, never during teardown: a cancellation can repeat teardown
/// and the second attempt must not erase a complete log from the first one.
fn rotate_worker_logs_for_hosts(base: &Path, hosts: &[String]) -> Result<()> {
    let generation = uuid::Uuid::new_v4().simple();
    for host in hosts {
        let path = base.with_extension(format!("{host}.log"));
        // Archive even when the preceding run produced no complete log.
        for suffix in ["previous", "partial-1", "partial-2"] {
            let old = path.with_extension(format!("log.{suffix}"));
            let archive = path.with_extension(format!("log.archive-{generation}.{suffix}"));
            match std::fs::rename(old, archive) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
                _ => {}
            }
        }
        match std::fs::rename(&path, path.with_extension("log.previous")) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
            _ => {}
        }
    }
    Ok(())
}

#[cfg(test)]
fn rotate_worker_logs(base: &Path, config: &HashMap<String, String>) -> Result<()> {
    let hosts = worker_hosts(config);
    rotate_worker_logs_for_hosts(base, &hosts)
}

/// A transient SSH failure or an empty Docker response is recoverable only
/// before removal. Keep attempts separate so an interrupted transfer cannot
/// duplicate records in the successful log. Never spend removal's time budget.
fn collect_worker_log(path: &Path, deadline: Option<Instant>, logs: impl Fn() -> Command) -> Result<()> {
    let mut errors = Vec::new();
    for attempt in 1..=2 {
        if path.is_file() {
            return Ok(()); // Another teardown already published this launch's log.
        }
        if attempt == 2 && deadline.is_some_and(|end| {
            end.saturating_duration_since(Instant::now()) < Duration::from_secs(LOGS_S + STOP_S + RM_S + 5 + 2 * KILL_AFTER_S)
        }) {
            break;
        }
        let file = tempfile::NamedTempFile::new_in(path.parent().context("worker log directory")?)?;
        let status = logs().stdout(file.as_file().try_clone()?).stderr(file.as_file().try_clone()?).status();
        let bytes = file.as_file().metadata()?.len();
        if bytes != 0 && matches!(&status, Ok(exit) if exit.success()) {
            file.persist(path)?;
            return Ok(());
        }
        if bytes != 0 {
            let partial = path.with_extension(format!("log.partial-{attempt}"));
            if let Err(error) = file.persist_noclobber(partial) {
                if error.error.kind() != std::io::ErrorKind::AlreadyExists {
                    return Err(error.into());
                }
                // A repeated teardown cannot overwrite an earlier interrupted transfer.
                let id = uuid::Uuid::new_v4().simple();
                error.file.persist(path.with_extension(format!("log.archive-{id}.partial-{attempt}")))?;
            }
        }
        errors.push(format!("attempt {attempt}: {status:?}, {bytes} bytes"));
    }
    if path.is_file() { return Ok(()); }
    bail!("{}", errors.join(", "))
}

/// Removes the entry's coordinator and expert containers; the Spark workers in
/// parallel with the coordinator. `cancelled` bounds every step (see
/// [`CANCEL_TEARDOWN_S`]), including a graceful stop's own timeout.
fn teardown_with_lease_and_hosts(
    name: &str,
    config: &HashMap<String, String>,
    log: &mut File,
    tools: &Tools,
    cancelled: bool,
    lease_env: Option<&LeaseEnv>,
    retained_spark_hosts: Option<&[String]>,
) -> Result<()> {
    teardown_until_with_lease_and_hosts(
        name,
        config,
        log,
        tools,
        cancelled.then(|| Instant::now() + Duration::from_secs(CANCEL_TEARDOWN_S)),
        lease_env,
        retained_spark_hosts,
    )
}

#[cfg(test)]
fn teardown_with_lease(
    name: &str,
    config: &HashMap<String, String>,
    log: &mut File,
    tools: &Tools,
    cancelled: bool,
    lease_env: Option<&LeaseEnv>,
) -> Result<()> {
    teardown_with_lease_and_hosts(name, config, log, tools, cancelled, lease_env, None)
}

#[cfg(test)]
fn teardown(name: &str, config: &HashMap<String, String>, log: &mut File, tools: &Tools, cancelled: bool) -> Result<()> {
    teardown_with_lease_and_hosts(name, config, log, tools, cancelled, None, None)
}

#[cfg(test)]
fn teardown_until(name: &str, config: &HashMap<String, String>, log: &mut File, tools: &Tools,
    deadline: Option<Instant>) -> Result<()> {
    teardown_until_with_lease_and_hosts(name, config, log, tools, deadline, None, None)
}

/// Under a managed lease, refuse to stop/remove a local coordinator container
/// whose `io.peerswarm.ticket_seq` / `io.peerswarm.gpu_devices` labels prove it
/// belongs to another lease outside our exclusively leased GPUs.
fn coordinator_owned_by_lease(
    coordinator: &str,
    lease: &LeaseEnv,
    tools: &Tools,
    deadline: Option<Instant>,
) -> bool {
    let out = teardown_tool(
        &tools.docker,
        &[
            "inspect", "-f",
            "{{index .Config.Labels \"io.peerswarm.ticket_seq\"}}|{{index .Config.Labels \"io.peerswarm.gpu_devices\"}}",
            coordinator,
        ],
        INSPECT_S,
        deadline,
    ).stderr(Stdio::null()).output();
    let Ok(output) = out else { return true; };
    if !output.status.success() {
        return true;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let trimmed = text.trim();
    let Some((raw_ticket, raw_gpus)) = trimmed.split_once('|') else {
        return true;
    };
    fn clean(s: &str) -> &str {
        let t = s.trim();
        if t.is_empty() || t == "<no value>" { "" } else { t }
    }
    let label_ticket = clean(raw_ticket);
    let label_gpus = clean(raw_gpus);
    if !label_ticket.is_empty() && lease.ticket.is_some_and(|t| label_ticket == t.to_string()) {
        return true;
    }
    if !label_gpus.is_empty() {
        let mut parsed_any = false;
        let mut all_leased = true;
        for tok in label_gpus.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let Ok(g) = tok.parse::<u32>() else { all_leased = false; break; };
            parsed_any = true;
            if !lease.gpu_devices.contains(&g) {
                all_leased = false;
                break;
            }
        }
        return parsed_any && all_leased;
    }
    if !label_ticket.is_empty() {
        return false;
    }
    true
}

fn teardown_until_with_lease_and_hosts(
    name: &str,
    config: &HashMap<String, String>,
    log: &mut File,
    tools: &Tools,
    deadline: Option<Instant>,
    lease_env: Option<&LeaseEnv>,
    retained_spark_hosts: Option<&[String]>,
) -> Result<()> {
    let stop_timeout = deadline.map(|_| STOP_S);
    let instance = config.get("INSTANCE").filter(|v| !v.is_empty());
    let coordinator = match instance {
        Some(instance) => format!("cuteafd-coordinator-{instance}"),
        None => "cuteafd-coordinator".into(),
    };
    let base = log_path(log).ok();
    let port = config.get("EXPERT_PORT").cloned().unwrap_or_else(|| "19441".into());
    let ssh = |host: &str, remote: &[&str], seconds: u64| {
        let mut args = vec!["-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host];
        args.extend_from_slice(remote);
        teardown_tool(&tools.ssh, &args, seconds, deadline)
    };
    let marker = cleanup_marker(config, &tools.instances);
    // The marker generation before the probes: their verdicts apply to it alone (#2273).
    let seen = marker_generation(&marker);
    let failures = Mutex::new(Vec::<Value>::new());
    let log_warnings = Mutex::new(Vec::new());
    let ps = tools.ps.clone().or_else(discover_peerswarm);
    let env_lease = if lease_env.is_none() { LeaseEnv::from_env_with(ps.as_ref()) } else { None };
    let active_lease = lease_env.or(env_lease.as_ref());
    let parent_held = parent_locks();
    let ticket = parent_ticket();
    let teardown_hosts: Vec<String> = if let Some(retained) = retained_spark_hosts {
        let mut warnings = log_warnings.lock().unwrap();
        filter_verified_spark_hosts(retained, active_lease, &parent_held, ps.as_ref(), ticket, &mut warnings)
    } else {
        let env_count = std::env::var("SPARK_COUNT").ok();
        let env_hosts = std::env::var("SPARK_HOSTS").ok();
        let resolved = resolve_effective_verified_spark_hosts(
            config,
            None,
            env_count.as_deref(),
            env_hosts.as_deref(),
            active_lease,
            &parent_held,
            ps.as_ref(),
            ticket,
        );
        log_warnings.lock().unwrap().extend(resolved.warnings);
        resolved.hosts
    };
    std::thread::scope(|scope| {
        for host in teardown_hosts {
            let log_warnings = &log_warnings;
            let (base, port, ssh, failures) = (&base, &port, &ssh, &failures);
            scope.spawn(move || {
                let host = host.as_str();
                let worker = format!("cuteafd-spark-expert-{host}-{port}");
                let capture = base.as_ref().context("entry log path unavailable").and_then(|p| {
                    collect_worker_log(&p.with_extension(format!("{host}.log")), deadline,
                        || ssh(host, &["docker", "logs", &worker], LOGS_S))
                });
                if let Err(error) = capture {
                    log_warnings.lock().unwrap().push(format!("worker log unavailable for {host} ({worker}): {error:#}"));
                }
                let script = worker_teardown_script(&worker, stop_timeout);
                let removed = ssh(host, &[&script], STOP_S + RM_S + 5)
                    .stdout(Stdio::null()).stderr(Stdio::null()).status();
                let absent = wait_container_absent(host, &worker, tools, deadline);
                if !is_absent(&absent) {
                    failures.lock().unwrap().push(serde_json::json!({"host": host, "container": worker,
                        "error": format!("removal unconfirmed: {removed:?}; verification: {absent:?}")}));
                }
            });
        }
        // Under a managed lease, never remove a coordinator owned by another lease (B1).
        if let Some(lease) = active_lease {
            if !coordinator_owned_by_lease(&coordinator, lease, tools, deadline) {
                log_warnings.lock().unwrap().push(format!(
                    "refusing to remove foreign-lease coordinator {coordinator} (lease ticket {:?}, gpus {:?})",
                    lease.ticket, lease.gpu_devices
                ));
                return;
            }
        }
        // A launcher that labels its coordinator cuteafd.graceful-stop=1 (a process
        // that writes output at exit, e.g. under a profiler) gets `docker stop`, with
        // the container's own stop signal and timeout, before the forced removal.
        let label = teardown_tool(&tools.docker, &["inspect", "-f", "{{index .Config.Labels \"cuteafd.graceful-stop\"}}", &coordinator], INSPECT_S, deadline)
            .stderr(Stdio::null()).output().ok().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
        if label.as_deref() == Some("1") {
            let timeout = stop_timeout.map(|t| t.to_string());
            let mut args = vec!["stop"];
            if let Some(timeout) = &timeout {
                args.extend(["-t", timeout]);
            }
            args.push(&coordinator);
            let stopped = teardown_tool(&tools.docker, &args, STOP_S + 5, deadline).stdout(Stdio::null()).stderr(Stdio::null()).status();
            let _ = writeln!(log, "graceful stop {coordinator}: {}", stopped.map(|s| s.to_string()).unwrap_or_else(|e| e.to_string()));
        }
        // The coordinator's own log goes next to the entry's (failures and warnings outlive the container).
        if let Some(file) = base.as_ref().and_then(|p| File::create(p.with_extension("coordinator.log")).ok()) {
            let _ = teardown_tool(&tools.docker, &["logs", &coordinator], LOGS_S, deadline).stdout(file.try_clone().map(Stdio::from)
                .unwrap_or(Stdio::null())).stderr(Stdio::from(file)).status();
        }
        let removed = teardown_tool(&tools.docker, &["rm", "-f", &coordinator], RM_S,
            Some(deadline.unwrap_or_else(|| Instant::now() + Duration::from_secs(RM_S + KILL_AFTER_S))))
            .stdout(Stdio::null()).stderr(Stdio::null()).status();
        let absent = wait_container_absent("raptor", &coordinator, tools, deadline);
        if !is_absent(&absent) {
            failures.lock().unwrap().push(serde_json::json!({"host": "raptor", "container": coordinator,
                "error": format!("removal unconfirmed: {removed:?}; verification: {absent:?}")}));
        }
    });
    for warning in log_warnings.into_inner().unwrap() {
        let _ = writeln!(log, "warning: {warning}");
        eprintln!("smoke: {warning}");
    }
    let failures = failures.into_inner().unwrap();
    let parent = marker.parent().context("cleanup marker parent")?;
    if failures.is_empty() {
        if marker.exists() {
            let _lock = lock_marker_dir(parent)?;
            // Only the generation this teardown saw is cleared. A concurrent teardown that
            // rewrote it meanwhile (possibly with a fresh failure for the same container)
            // keeps it whole for the next launch's preflight to re-probe (#692).
            if marker_generation(&marker) == seen {
                match std::fs::remove_file(&marker) {
                    Err(error) if error.kind() != std::io::ErrorKind::NotFound => return Err(error.into()),
                    _ => {}
                }
            } else {
                let _ = writeln!(log, "kept {}: rewritten during this teardown", marker.display());
            }
        }
        let _ = writeln!(log, "teardown {name} ({coordinator})");
        Ok(())
    } else {
        std::fs::create_dir_all(parent)?;
        let _lock = lock_marker_dir(parent)?;
        write_marker_atomic(&marker, &failures)?;
        bail!("unconfirmed container teardown: {} (marker {})", serde_json::to_string(&failures)?, marker.display());
    }
}

fn cleanup_marker(config: &HashMap<String, String>, root: &Path) -> PathBuf {
    root.join(config.get("INSTANCE").map(String::as_str).filter(|s| !s.is_empty()).unwrap_or("default"))
        .join("unconfirmed-containers.json")
}

fn is_absent(output: &std::io::Result<std::process::Output>) -> bool {
    matches!(output, Ok(output) if output.status.success() && output.stdout.is_empty())
}

fn container_absence(host: &str, container: &str, tools: &Tools, budget: Duration)
    -> std::io::Result<std::process::Output> {
    // Reserve timeout's kill grace inside the caller's absolute deadline.
    let grace = Duration::from_millis(100);
    let Some(run) = budget.checked_sub(grace).filter(|run| !run.is_zero()) else {
        return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "absence-check deadline expired"));
    };
    let filter = format!("name=^{container}$");
    let mut command = Command::new("timeout");
    command.args(["--kill-after=0.1s".to_string(), format!("{:.3}s", run.as_secs_f64().max(0.001))]);
    if host == "raptor" {
        command.arg(&tools.docker).args(["ps", "-aq", "--filter", &filter]);
    } else {
        command.arg(&tools.ssh).args(["-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host,
            "docker", "ps", "-aq", "--filter", &filter]);
    }
    command.stderr(Stdio::null()).output()
}

fn wait_container_absent(host: &str, container: &str, tools: &Tools, deadline: Option<Instant>)
    -> std::io::Result<std::process::Output> {
    let end = Instant::now() + tools.absence_window;
    let end = deadline.map_or(end, |deadline| deadline.min(end));
    let mut output;
    loop {
        let remaining = end.saturating_duration_since(Instant::now());
        output = container_absence(host, container, tools, remaining.min(Duration::from_secs(INSPECT_S)));
        if is_absent(&output) { return output; }
        let remaining = end.saturating_duration_since(Instant::now());
        let Some(sleep) = remaining.checked_sub(Duration::from_millis(100)).filter(|sleep| !sleep.is_zero()) else {
            return output;
        };
        std::thread::sleep(tools.poll_interval.min(sleep));
    }
}

/// Serializes marker rewrites (teardown, launch-time pruning) on the instance
/// directory's flock: a prune re-reads under it, so a concurrent teardown's
/// entries are never lost.
fn lock_marker_dir(dir: &Path) -> Result<File> {
    let lock = File::open(dir).with_context(|| format!("{}", dir.display()))?;
    lock.lock()?;
    Ok(lock)
}

/// Replaces the marker in one rename (readers never see a partial file).
fn write_marker_atomic(marker: &Path, entries: &[Value]) -> Result<()> {
    let mut temporary = tempfile::NamedTempFile::new_in(marker.parent().context("cleanup marker parent")?)?;
    temporary.write_all(&serde_json::to_vec_pretty(entries)?)?;
    temporary.as_file().sync_all()?;
    temporary.persist(marker)?;
    Ok(())
}

fn read_marker(marker: &Path) -> Option<Vec<Value>> {
    std::fs::read_to_string(marker).ok().and_then(|text| serde_json::from_str(&text).ok())
}

fn marker_entry_key(entry: &Value) -> Option<(String, String)> {
    let host = entry["host"].as_str().filter(|h| !h.is_empty())?;
    let container = entry["container"].as_str().filter(|c| !c.is_empty())?;
    Some((host.to_string(), container.to_string()))
}

/// Which write of the marker this is: every writer replaces it by rename.
fn marker_generation(marker: &Path) -> Option<(u64, u64, i64, i64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::metadata(marker).ok()?;
    Some((meta.dev(), meta.ino(), meta.mtime(), meta.mtime_nsec(), meta.size()))
}

/// Drops the verified-absent entries from the marker, re-read under the lock;
/// deletes an emptied marker. The verdicts apply only to the generation they
/// were probed against: a teardown that rewrote the marker since (possibly with
/// a fresh failure for the same container) keeps it whole. Returns what remains
/// (`None`: unreadable).
fn prune_marker(marker: &Path, absent: &BTreeSet<(String, String)>, probed: Option<(u64, u64, i64, i64, u64)>)
    -> Result<Option<Vec<Value>>> {
    let _lock = lock_marker_dir(marker.parent().context("cleanup marker parent")?)?;
    if !marker.exists() { return Ok(Some(Vec::new())); }
    let Some(entries) = read_marker(marker) else { return Ok(None) };
    if marker_generation(marker) != probed { return Ok(Some(entries)); }
    let count = entries.len();
    let remaining: Vec<Value> = entries.into_iter()
        .filter(|entry| marker_entry_key(entry).is_none_or(|key| !absent.contains(&key))).collect();
    if remaining.is_empty() {
        std::fs::remove_file(marker)?;
    } else if remaining.len() != count {
        write_marker_atomic(marker, &remaining)?;
    }
    Ok(Some(remaining))
}

/// The hosts a launch of `config` may use: raptor (its coordinator) plus every
/// Spark it may select, a superset of the planner's pick. Delegates to the
/// single authoritative [`select_effective_spark_hosts`] resolver.
#[cfg(test)]
fn launch_hosts_with_lease(
    config: &HashMap<String, String>,
    family: Option<&str>,
    leased: Option<&[String]>,
) -> BTreeSet<String> {
    let env_count = std::env::var("SPARK_COUNT").ok();
    let env_hosts = std::env::var("SPARK_HOSTS").ok();
    launch_hosts_from_spark_hosts(&select_effective_spark_hosts(
        config,
        family,
        env_count.as_deref(),
        env_hosts.as_deref(),
        leased,
    ))
}

#[cfg(test)]
fn launch_hosts(config: &HashMap<String, String>, family: Option<&str>) -> BTreeSet<String> {
    let leased = leased_sparks_from_env();
    launch_hosts_with_lease(config, family, leased.as_deref())
}

/// Launch preflight over every instance's unconfirmed-teardown marker. Each
/// listed container is re-checked (in parallel, bounded; a failed check never
/// counts as absence) and a verifiably absent one is cleared from its marker.
/// A remaining entry refuses the launch only when its host is in `hosts` (an
/// unreadable marker or an entry without a host refuses every launch).
fn check_cleanup_markers(tools: &Tools, hosts: &BTreeSet<String>) -> Result<()> {
    let root = &tools.instances;
    if !root.exists() { return Ok(()); }
    let mut markers = Vec::new();
    for instance in std::fs::read_dir(root)? {
        let marker = instance?.path().join("unconfirmed-containers.json");
        if marker.exists() { markers.push(marker); }
    }
    markers.sort();
    let probed: Vec<_> = markers.iter().map(|marker| marker_generation(marker)).collect();
    let keys: Vec<(String, String)> = markers.iter().filter_map(|marker| read_marker(marker)).flatten()
        .filter_map(|entry| marker_entry_key(&entry)).collect::<BTreeSet<_>>().into_iter().collect();
    // Bounded checks, at most MARKER_CHECKS at a time.
    let mut absent = BTreeSet::new();
    for batch in keys.chunks(MARKER_CHECKS) {
        std::thread::scope(|scope| {
            let checks: Vec<_> = batch.iter().map(|key| (key, scope.spawn(move ||
                is_absent(&container_absence(&key.0, &key.1, tools, Duration::from_secs(INSPECT_S + 5)))))).collect();
            absent.extend(checks.into_iter().filter_map(|(key, check)| check.join().unwrap_or(false).then(|| key.clone())));
        });
    }
    let mut refusals = Vec::new();
    for (marker, probed) in markers.iter().zip(probed) {
        let instance = marker.parent().and_then(Path::file_name).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let Some(remaining) = prune_marker(marker, &absent, probed)? else {
            refusals.push(format!("instance {instance}: unreadable teardown marker {}", marker.display()));
            continue;
        };
        if remaining.is_empty() {
            eprintln!("cleared cleanup marker {}: its containers are verifiably gone", marker.display());
            continue;
        }
        for entry in &remaining {
            match marker_entry_key(entry) {
                None => refusals.push(format!("instance {instance}: malformed entry {entry} in {}", marker.display())),
                Some((host, container)) if hosts.contains(&host) => refusals.push(format!(
                    "instance {instance}: container {container} on host {host} (removal unconfirmed; marker {})", marker.display())),
                Some((host, container)) => eprintln!(
                    "note: instance {instance} has unconfirmed container {container} on host {host}, which this launch does not use"),
            }
        }
    }
    if !refusals.is_empty() {
        bail!("refusing launch on {}: unconfirmed container teardown: {}",
            hosts.iter().cloned().collect::<Vec<_>>().join(", "), refusals.join("; "));
    }
    Ok(())
}

/// Advertised by `--dry-run` (`worker_stop=graceful`): wip-cards refuses a
/// PROFILE_SPARK card on an older binary that would `rm -f` a profiled worker.
const WORKER_STOP: &str = "graceful";

/// Removes one Spark worker. A worker labelled cuteafd.graceful-stop=1 (a
/// profiled worker, PROFILE_SPARK) first gets `docker stop`, with its own stop
/// signal and timeout (or `stop_timeout` seconds, on a cancellation), so the
/// profiler writes its report before the removal.
fn worker_teardown_script(worker: &str, stop_timeout: Option<u64>) -> String {
    let stop = stop_timeout.map(|t| format!("-t {t} ")).unwrap_or_default();
    format!("ids=$(docker ps -aq --filter name=^{worker}$); \
        if [ -n \"$ids\" ] && [ \"$(docker inspect -f '{{{{index .Config.Labels \"cuteafd.graceful-stop\"}}}}' {worker} 2>/dev/null)\" = 1 ]; then \
        docker stop {stop}{worker} >/dev/null 2>&1 || true; fi; \
        [ -z \"$ids\" ] || timeout --kill-after={KILL_AFTER_S}s {RM_S}s docker rm -f $ids >/dev/null 2>&1 || true")
}

/// Private and writable, whatever the original is: the server replaces it.
fn copy_private(from: &Path, to: &Path) -> Result<()> {
    let bytes = std::fs::read(from).with_context(|| format!("expert_use {}", from.display()))?;
    put_private(to, |file| file.write_all(&bytes)).with_context(|| format!("expert_use copy {}", to.display()))
}

/// `to` is there whole or not at all: half a copy would look like another content to every resume.
fn put_private(to: &Path, write: impl FnOnce(&mut File) -> std::io::Result<()>) -> std::io::Result<()> {
    use std::os::unix::fs::OpenOptionsExt;
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    let new = to.with_extension(format!("{}-{now}-0.new", std::process::id()));
    let mut file = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&new)?;
    let put = write(&mut file).and_then(|()| file.sync_all()).and_then(|()| std::fs::rename(&new, to));
    if put.is_err() { let _ = std::fs::remove_file(&new); }
    put
}

/// The run's own copy of a saved expert use, which every start of the entry is given: the original may change between two
/// starts or before a resume, and then the results would not belong together. With `save` false it is only looked at.
fn keep_expert_use(state_dir: &Path, entry: &str, source: &Path, save: bool) -> Result<PathBuf> {
    let name = source.file_name().filter(|name| {
        let name = name.to_string_lossy();
        name.starts_with("expert-use-") && name.ends_with(".json")
    }).with_context(|| format!("{entry}: expert_use must name an expert-use-*.json: {}", source.display()))?;
    let kept = state_dir.join("expert-use").join(entry).join(name);
    if kept.exists() {
        anyhow::ensure!(std::fs::read(&kept)? == std::fs::read(source).with_context(|| format!("expert_use {}", source.display()))?,
            "{entry}: expert_use {} is not what this run began with ({}); take a new --state", source.display(), kept.display());
    } else if save {
        std::fs::create_dir_all(kept.parent().unwrap())?;
        copy_private(source, &kept)?;
    }
    Ok(kept)
}

/// A server that leaves the file out only warns about it, so it has to say what it started from.
fn check_expert_start(given: &Path, start: &Value) -> Result<()> {
    let saved_at = std::fs::read(given).ok().and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .map_or(Value::Null, |record| record["saved_at"].clone());
    anyhow::ensure!(start["from"] == "saved_use" && start["saved_at"] == saved_at,
        "the server did not start from expert_use {} but says {start}; its log has the reason", given.display());
    Ok(())
}

/// A new usage folder for one start: a measured server must not start from the expert use of an earlier one.
fn new_usage_dir(logs: &Path, entry: &Entry) -> Result<PathBuf> {
    use std::os::unix::fs::DirBuilderExt;
    for n in 1.. {
        let dir = logs.join(format!("{}-usage-{n}", entry.name));
        match std::fs::DirBuilder::new().mode(0o700).create(&dir) {
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            made => made.with_context(|| format!("usage folder {}", dir.display()))?,
        }
        if let Some(from) = &entry.expert_use {
            copy_private(from, &dir.join(from.file_name().context("expert_use names no file")?))?;
        }
        return Ok(dir);
    }
    unreachable!()
}

#[allow(clippy::too_many_arguments)]
fn run_entry(entry: &Entry, repo: &Path, out_root: &Path, configs: &Path, logs: &Path, profile: &str, build: &str,
    parallel: bool, inflight: &Arc<Inflight>, lease_env: Option<&LeaseEnv>) -> Outcome {
    let started = Instant::now();
    let mut outcome = Outcome { key: entry.key(), build: build.to_string(), status: "failed".into(),
        finished: String::new(), ..Outcome::default() };
    let log_path = logs.join(format!("{}.log", entry.name));
    let mut log = match File::create(&log_path) {
        Ok(file) => file,
        Err(error) => {
            outcome.error = Some(format!("log {}: {error}", log_path.display()));
            return outcome;
        }
    };
    let mut observer = None;
    let mut launcher_started = false;
    let mut hook_results = BTreeMap::new();
    // The window's state: opened and not yet closed successfully.
    let window_open = std::cell::Cell::new(false);
    let window_results = std::cell::RefCell::new(BTreeMap::<String, String>::new());
    let window_hook = |kind: &str, hook: &Hook, url: &str, config: &Path| -> Result<()> {
        let checked = HookChild::spawn(hook, url, config, &log_path, kind, inflight).and_then(|mut child| child.wait());
        window_results.borrow_mut().insert(kind.into(), checked.as_ref().map(|_| "pass".into())
            .unwrap_or_else(|error| format!("{error:#}")));
        checked.with_context(|| format!("{kind} hook"))
    };
    let close_window = |url: &str, config: &Path| -> Result<()> {
        match entry.window.as_ref().filter(|_| window_open.get()) {
            Some(window) => {
                window_hook("window-close", &window.close, url, config)?;
                window_open.set(false);
                Ok(())
            }
            None => Ok(()),
        }
    };
    let ps = inflight.tools.ps.clone().or_else(discover_peerswarm);
    let env_lease = if lease_env.is_none() { LeaseEnv::from_env_with(ps.as_ref()) } else { None };
    let active_lease = lease_env.or(env_lease.as_ref());
    let mut written_coord_name = coordinator_name(entry, parallel);
    let mut retained_spark_hosts: Option<Vec<String>> = None;
    let result = (|| -> Result<Option<Report>> {
        let config_path = write_config_with_lease(entry, repo, configs, parallel, active_lease)?;
        let config = read_config(&config_path)?;
        if let Some(inst) = config.get("INSTANCE").filter(|v| !v.is_empty()) {
            written_coord_name = format!("cuteafd-coordinator-{inst}");
        }
        let env_spark_count = std::env::var("SPARK_COUNT").ok();
        let env_spark_hosts = std::env::var("SPARK_HOSTS").ok();
        let parent_held = parent_locks();
        let ticket = parent_ticket();
        validate_entry_sparks_against_lease_with(
            entry,
            &config,
            active_lease,
            &parent_held,
            ps.as_ref(),
            ticket,
            env_spark_count.as_deref(),
            env_spark_hosts.as_deref(),
        )?;
        let resolved_spark_hosts = resolve_effective_verified_spark_hosts(
            &config,
            entry.family.as_deref(),
            env_spark_count.as_deref(),
            env_spark_hosts.as_deref(),
            active_lease,
            &parent_held,
            ps.as_ref(),
            ticket,
        );
        retained_spark_hosts = Some(resolved_spark_hosts.hosts.clone());
        check_cleanup_markers(&inflight.tools, &launch_hosts_from_spark_hosts(&resolved_spark_hosts.hosts))?;
        rotate_worker_logs_for_hosts(&log_path, &resolved_spark_hosts.hosts)?;
        let port = entry.port(&config);
        let mut command = Command::new(repo.join("run.sh"));
        command.arg("--config").arg(&config_path).arg("--restart").args(entry.run_args.clone().unwrap_or_default())
            .current_dir(repo).stdin(Stdio::null()).stdout(log.try_clone()?).stderr(log.try_clone()?);
        let usage_dir = new_usage_dir(logs, entry)?;
        command.env("CUTEAFD_USAGE_DIR", &usage_dir);
        (outcome.usage_dir, outcome.expert_use) = (Some(usage_dir), entry.expert_use.clone());
        if let Some(lease) = active_lease {
            lease.apply_to_command(&mut command);
        }
        let url = format!("http://127.0.0.1:{port}");
        if let Some(hook) = &entry.prelaunch {
            let checked = (|| -> Result<()> {
                let mut child = HookChild::spawn(hook, &url, &config_path, &log_path, "prelaunch", inflight)?;
                child.wait()
            })();
            hook_results.insert("prelaunch".into(), checked.as_ref().map(|_| "pass".into())
                .unwrap_or_else(|error| format!("{error:#}")));
            checked.context("prelaunch hook failed before launcher")?;
        }
        let launch = Instant::now();
        if let Some(hook) = &entry.observer {
            match HookChild::spawn(hook, &url, &config_path, &log_path, "observer", inflight) {
                Ok(child) => observer = Some(child),
                Err(error) => {
                    hook_results.insert("observer".into(), format!("{error:#}"));
                    if hook.required { return Err(error.context("required observer hook")); }
                }
            }
        }
        // Registered before it starts: a cancellation tears down the exact
        // effective verified hosts resolved for preflight and launch.
        inflight.launch_with_hosts(
            &entry.name,
            &mut command,
            &config_path,
            &log_path,
            active_lease.cloned(),
            Some(resolved_spark_hosts.hosts.clone()),
        )?;
        launcher_started = true;
        let timeout = Duration::from_secs(entry.timeout_s.unwrap_or(900));
        // run.sh waits for readiness itself; poll /health too in case it returns early.
        loop {
            if let Some(signal) = inflight.cancelled() {
                return Err(Cancelled(signal).into());
            }
            if let Some(status) = inflight.launcher_status(&entry.name)? {
                if !status.success() {
                    bail!("./run.sh exited {status} (log {})", log_path.display());
                }
                if health(&url) {
                    break;
                }
            }
            if launch.elapsed() > timeout {
                inflight.stop_launcher(&entry.name);
                bail!("not ready within {} s", timeout.as_secs());
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        outcome.launch_s = Some(launch.elapsed().as_secs_f64());
        if let Some(hook) = &entry.precheck {
            let checked = (|| -> Result<()> {
                let mut child = HookChild::spawn(hook, &url, &config_path, &log_path, "precheck", inflight)?;
                child.wait()
            })();
            hook_results.insert("precheck".into(), checked.as_ref().map(|_| "pass".into())
                .unwrap_or_else(|error| format!("{error:#}")));
            checked.context("precheck hook failed before workload")?;
        }
        // `panels:a,b` runs those panels instead of a profile; a bare `panels:`
        // runs no server-side profile at all (the sweep alone, when set).
        let (profile, panels): (Option<String>, Option<Vec<String>>) = match profile.strip_prefix("panels:") {
            Some(list) => (None, Some(list.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect())),
            None => (Some(profile.to_string()), None),
        };
        // An explicit CUTEAFD_API_KEY wins; otherwise the key file this launch serves.
        let api_key = std::env::var("CUTEAFD_API_KEY").ok().or_else(|| config.get("API_KEY_FILE")
            .and_then(|file| std::fs::read_to_string(file).ok()).map(|key| key.trim().to_string()).filter(|k| !k.is_empty()));
        let sweeping = entry.sweeps();
        let (prelude, prelude_path) = {
            let key = api_key.as_deref().map(cuteafd_api::openai::auth::ApiKey::new).transpose().map_err(anyhow::Error::msg)?;
            let mut client = crate::client::Client::new(&url, None, Arc::new(AtomicBool::new(false))).with_api_key(key);
            verify_build_identity(&client.get("/v1/bench/status").context("verify server build identity via /v1/bench/status")?)?;
            let tokens = entry.sweep_tokens.unwrap_or(crate::sweep::TOKENS);
            let tokens = if tokens == 0 { crate::sweep::TOKENS } else { tokens };
            if entry.matched_panel_window == Some(true) {
                anyhow::ensure!(!sweeping && panels.as_ref().is_some_and(|list| !list.is_empty()) && entry.baseline == Some(false),
                    "matched panel windows require explicit standalone panels, without a baseline or sweep");
                client.matched_prelude(tokens)?
            } else {
                (client.warm_prelude(tokens)?, "server-v1")
            }
        };
        // After the prelude: the server counts its card's experts from the first decoded token on.
        if let Some(given) = &entry.expert_use {
            let key = api_key.as_deref().map(cuteafd_api::openai::auth::ApiKey::new).transpose().map_err(anyhow::Error::msg)?;
            let stats = crate::client::Client::new(&url, None, Arc::new(AtomicBool::new(false))).with_api_key(key).stats()?;
            let start = stats.pointer("/expert_cache/start").cloned().unwrap_or_default();
            outcome.expert_start = Some(start.clone());
            check_expert_start(given, &start)?;
        }
        // One pass of the sweep. The window opens before the first pass's first
        // timed request and closes after the last pass (or a failed one).
        let sweep_pass = |pass: u32, last: bool| -> Result<crate::sweep::Sweep> {
            let open: crate::sweep::OnTimed = entry.window.as_ref().filter(|_| pass == 1).map(|window| -> Box<dyn FnOnce() -> Result<()> + '_> {
                Box::new(|| {
                    window_open.set(true);
                    window_hook("window-open", &window.open, &url, &config_path)
                })
            });
            let (purge_url, purge_config) = (&url, &config_path);
            let purge = entry.prefill_purge.as_ref()
                .map(|hook| move || window_hook("prefill-purge", hook, purge_url, purge_config));
            let prefill = crate::sweep::PrefillOptions { repeat: entry.prefill_repeat.unwrap_or(false),
                idle_seconds: entry.prefill_idle_seconds.unwrap_or(0.0),
                purge: purge.as_ref().map(|purge| purge as &dyn Fn() -> Result<()>) };
            let window_policy = entry.sweep_window.clone().unwrap_or_default();
            let sweep = if let Some(options) = &entry.sweep_verify {
                crate::sweep::run_verify_windowed(&url, api_key.as_deref(), options, entry.fabric.unwrap_or(true), open)
            } else if let Some(options) = &entry.sweep_c1 {
                crate::sweep::run_c1_windowed_with_policy(&url, api_key.as_deref(), pass, options,
                    entry.fabric.unwrap_or(true), entry.sweep_tokens.unwrap_or(crate::sweep::TOKENS), open, &window_policy)
            } else {
                let concurrency = entry.panel_config.get("concurrency").map(crate::sustained::Options::parse).transpose()?.unwrap_or_default();
                crate::sweep::run_concurrency_windowed_with_policy(&url, api_key.as_deref(), pass, entry.levels.as_deref().unwrap_or(&[]),
                    entry.post_load_c1.unwrap_or(false), entry.post_load_repeat.unwrap_or(false), entry.prefill_lengths.as_deref().unwrap_or(&[]),
                    &prefill, entry.fabric.unwrap_or(true), entry.sweep_tokens.unwrap_or(crate::sweep::TOKENS), open, &concurrency, &window_policy)
            };
            if !last && sweep.is_ok() {
                return sweep;
            }
            let closed = close_window(&url, &config_path);
            let sweep = sweep?;
            closed?;
            Ok(sweep)
        };
        // Every pass against this one launch; the final pass is the headline.
        let run_sweep = || -> Result<crate::sweep::Sweep> {
            let passes = entry.passes();
            let mut sweeps = Vec::new();
            for pass in 1..=passes {
                if passes > 1 { eprintln!("{}: sweep pass {pass} of {passes} on the same server", entry.name); }
                sweeps.push(sweep_pass(pass, pass == passes)?);
            }
            crate::sweep::Sweep::from_passes(sweeps).context("sweep ran no pass")
        };
        if sweeping && panels.as_ref().is_some_and(Vec::is_empty) {
            let sweep = run_sweep()?;
            let dir = out_root.join("sweep-only").join(&entry.name);
            std::fs::create_dir_all(&dir)?;
            std::fs::write(dir.join("sweep.json"), serde_json::to_vec_pretty(&sweep)?)?;
            outcome.dir = Some(dir.display().to_string());
            outcome.fabric.extend(sweep.fabric_phases());
            outcome.sweep = Some(sweep);
            return Ok(None);
        }
        // context_load repeats on this launch; the server ignores the override
        // when the profile does not plan the panel.
        let passes = if entry.passes() > 1 { vec![("context_load".to_string(), entry.passes())] } else { vec![] };
        let options = crate::cli::RunOptions { url: url.clone(), profile, panels, passes, baseline: entry.baseline, fabric: Some(entry.fabric.unwrap_or(true)),
            export: vec!["svg".into(), "card".into(), "json".into()], out: None, label: Some(entry.name.clone()),
            root: out_root.to_path_buf(),
            api_key: api_key.clone(), quiet: true,
            // run_timeout_s bounds each same-server pass of the profile.
            deadline: Some(Duration::from_secs(entry.run_timeout_s.unwrap_or(900) * u64::from(entry.passes()))),
            lossless_set: entry.lossless_set.as_ref().map(|p| crate::panels::lossless::CaseSet::load(&repo.join(p)))
                .transpose()?, lossless_dump: entry.lossless_dump.clone(), lossless_concurrency: entry.lossless_concurrency, context_lengths: entry.context_lengths.clone(), context_levels: entry.context_levels.clone(), context_suffix: entry.context_suffix, panel_config: entry.panel_config.clone() };
        let (mut report, dir) = if entry.matched_panel_window == Some(true) {
            let start_unix_s = unix_seconds()?;
            let result = crate::cli::run_conditioned(&options, Some((&prelude, prelude_path)));
            outcome.matched_panel_window = Some(MatchedPanelWindow {
                start_unix_s, end_unix_s: unix_seconds()?, prelude_path: prelude_path.into(),
            });
            result?
        } else {
            crate::cli::run(&options)?
        };
        anyhow::ensure!(report.prelude.as_ref() == Some(&prelude), "server changed warm prelude receipt before timing");
        // Publication markers are runner metadata, not serving defaults. This
        // also works against images built before these markers existed.
        for (key, name) in [("BENCH_SIMULATED", "simulated"), ("BENCH_HARDWARE_CLASS", "hardware.class")] {
            if let Some(value) = entry.set.get(key).filter(|v| !v.is_empty()) {
                report.server.configuration.settings.retain(|s| s.name != name);
                report.server.configuration.settings.push(crate::report::Setting {
                    name: name.into(), value: Some(value.clone()), default: None, source: "publication".into(),
                });
            }
        }
        crate::cli::write_exports(&report, &dir, &options.export)?;
        outcome.dir = Some(dir.display().to_string());
        if sweeping {
            let sweep = run_sweep()?;
            std::fs::write(dir.join("sweep.json"), serde_json::to_vec_pretty(&sweep)?)?;
            report.fabric.extend(sweep.fabric_phases());
            crate::cli::write_exports(&report, &dir, &options.export)?;
            outcome.sweep = Some(sweep);
        }
        Ok(Some(report))
    })();
    // A window still open (its close failed, or the sweep stopped between the
    // two) gets one more close while the server is still up.
    if launcher_started && window_open.get() {
        if let Ok(config_path) = write_config_with_lease(entry, repo, configs, parallel, active_lease) {
            let url = format!("http://127.0.0.1:{}", read_config(&config_path).map(|c| entry.port(&c)).unwrap_or(8000));
            if let Err(error) = close_window(&url, &config_path) {
                let _ = writeln!(log, "warning: window close before teardown failed: {error:#}");
            }
        }
    }
    hook_results.extend(window_results.into_inner());
    if let Some(mut child) = observer.take() {
        let observed = child.finish();
        hook_results.insert("observer".into(), observed.as_ref().map(|_| "pass".into())
            .unwrap_or_else(|error| format!("{error:#}")));
        if let Err(error) = observed {
            if entry.observer.as_ref().is_some_and(|h| h.required) {
                outcome.error = Some(format!("required observer hook failed: {error:#}"));
            }
        }
    }
    if !hook_results.is_empty() {
        outcome.hooks = Some(hook_results);
        // Failure diagnostics exist even when no benchmark report was produced.
        let _ = std::fs::write(log_path.with_extension("hooks.json"), serde_json::to_vec_pretty(&outcome.hooks).unwrap_or_default());
    }
    // Mapped-table backend findings come from the report's per-phase stats,
    // which the outcome does not otherwise retain.
    let mut table_caveats = Vec::new();
    let mut table_contaminated = false;
    match result {
        Ok(None) => {
            outcome.status = if outcome.error.is_some() { "failed" } else { "done" }.into();
            outcome.code_tok_s = outcome.sweep.as_ref().and_then(|s| s.rate(1, "levels"));
            let running = tool(&inflight.tools.docker, &["inspect", "-f", "{{.State.Running}}", &written_coord_name], Some(INSPECT_S))
                .output().ok().map(|o| String::from_utf8_lossy(&o.stdout).trim() == "true");
            if running == Some(false) {
                outcome.error = Some("the server exited during or after the run (see its coordinator log)".into());
                outcome.status = "failed".into();
            }
        }
        Ok(Some(report)) => {
            outcome.status = if outcome.error.is_some() { "failed" } else { "done" }.into();
            let tables = crate::tables::report_findings(&report);
            table_contaminated = tables.contaminated;
            table_caveats = tables.caveats;
            if let (Some(hooks), Some(dir)) = (&outcome.hooks, &outcome.dir) {
                let path = Path::new(dir).join("report.json");
                if let Ok(mut value) = serde_json::to_value(&report) {
                    value["smoke_hooks"] = serde_json::to_value(hooks).unwrap_or_default();
                    let _ = std::fs::write(path, serde_json::to_vec_pretty(&value).unwrap_or_default());
                }
            }
            outcome.fabric.extend(report.fabric.iter().cloned());
            outcome.readiness_s = report.server.readiness_s;
            if let Some(b) = &report.baseline {
                outcome.code_tok_s = b.card.decode_of("code").map(|d| d.tok_s);
                outcome.prefill_tok_s = b.card.prefill.as_ref().map(|p| p.tok_s);
                outcome.quality = Some(if report.quality_failed() { format!("FAILED: {}", crate::render::bodies::quality_line(b)) }
                    else { b.quality.badge() });
            }
            outcome.build = build.to_string();
            let _ = writeln!(log, "server build {}", report.server.build.label());
            // A server that died after finishing the run still fails the entry's serving check.
            let running = tool(&inflight.tools.docker, &["inspect", "-f", "{{.State.Running}}", &written_coord_name], Some(INSPECT_S))
                .output().ok().map(|o| String::from_utf8_lossy(&o.stdout).trim() == "true");
            if running == Some(false) {
                outcome.error = Some("the server exited during or after the run (see its coordinator log)".into());
                let _ = writeln!(log, "warning: the coordinator is not running any more");
            }
        }
        Err(error) => {
            outcome.error = Some(format!("{error:#}"));
            let _ = writeln!(log, "error: {error:#}");
            // Only collect serving diagnostics after this entry launched containers
            // (not on a cancellation: the bounded teardown collects the logs).
            if launcher_started && inflight.cancelled().is_none() {
                let tail = tool(&inflight.tools.docker, &["logs", "--tail", "40", &written_coord_name], Some(LOGS_S)).output();
                if let Ok(tail) = tail {
                    let _ = log.write_all(&tail.stdout);
                    let _ = log.write_all(&tail.stderr);
                }
            }
        }
    }
    if outcome.hooks.is_some() && outcome.dir.is_none() {
        let failure = serde_json::json!({"entry": entry.name, "status": outcome.status,
            "error": outcome.error, "smoke_hooks": outcome.hooks});
        let _ = std::fs::write(log_path.with_extension("report.json"), serde_json::to_vec_pretty(&failure).unwrap_or_default());
    }
    // A rejected prelaunch hook never owns any serving containers.
    // A cancelled run's teardown belongs to the scheduler (Inflight::cancel_all,
    // bounded, all entries at once): the entry stays registered for it. A
    // cancellation arriving during this teardown repeats it there, bounded.
    if launcher_started && inflight.cancelled().is_none() {
        inflight.stop_launcher(&entry.name);
        let cleaned = read_config(&configs.join(format!("{}.config", entry.name)))
            .and_then(|config| teardown_with_lease_and_hosts(
                &entry.name,
                &config,
                &mut log,
                &inflight.tools,
                true,
                active_lease,
                retained_spark_hosts.as_deref(),
            ));
        match cleaned {
            Ok(()) => inflight.finished(&entry.name),
            Err(error) => {
                let message = format!("serving cleanup failed for {}: {error:#}", entry.name);
                eprintln!("smoke: {message}");
                let _ = writeln!(log, "{message}");
                outcome.status = "failed".into();
                outcome.error = Some(message);
                let _ = inflight.signal.compare_exchange(0, signal_hook::consts::SIGTERM as usize,
                    Ordering::SeqCst, Ordering::SeqCst);
            }
        }
    }
    if let Some(signal) = inflight.cancelled().filter(|_| outcome.status != "done") {
        outcome.status = "cancelled".into();
        outcome.error.get_or_insert_with(|| Cancelled(signal).to_string());
    }
    outcome.caveats = crate::fabric::caveats(&outcome.fabric);
    outcome.caveats.extend(table_caveats);
    outcome.ab_verdict = if table_contaminated || outcome.fabric.iter().any(|p| !crate::fabric::rerun_reasons(p).is_empty()) {
        "rerun"
    } else {
        "eligible"
    }.into();
    for caveat in &outcome.caveats { let _ = writeln!(log, "note: {caveat}"); }
    outcome.total_s = Some(started.elapsed().as_secs_f64());
    outcome.finished = crate::report::now_rfc3339();
    outcome
}

fn coordinator_name(entry: &Entry, parallel: bool) -> String {
    match entry.set.get("INSTANCE") {
        Some(instance) => format!("cuteafd-coordinator-{instance}"),
        None if parallel && entry.family.as_deref() != Some("deepseek_v41") => format!("cuteafd-coordinator-{}", entry.name),
        None => "cuteafd-coordinator".into(),
    }
}

fn health(url: &str) -> bool {
    ureq::AgentBuilder::new().timeout(Duration::from_secs(5)).build().get(&format!("{url}/health")).call().is_ok()
}

fn verify_build_identity(status: &Value) -> Result<()> {
    let Some(identity) = status.get("build_identity").filter(|v| !v.is_null()) else { return Ok(()) };
    let commit = identity.get("commit").and_then(Value::as_str).map(str::trim).unwrap_or("");
    if commit.is_empty() || commit.eq_ignore_ascii_case("unknown") {
        bail!("/v1/bench/status build_identity reported unknown build commit ({commit:?}); missing COMPILER_PROVENANCE.json?");
    }
    Ok(())
}

/// The matrix entries as JSON (for `--dry-run` tooling).
pub fn describe(matrix: &Matrix) -> Value {
    serde_json::to_value(matrix).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    #[test]
    fn sweep_passes_merge_validate_and_name_the_pass() {
        use serde_json::json;
        let defaults = Entry { sweep_passes: Some(2), ..Entry::default() };
        let sweep = Entry { name: "s".into(), levels: Some(vec![1, 16]), ..Entry::default() }.merged(&defaults);
        assert_eq!(sweep.passes(), 2);
        check_sweep_passes(&sweep, "panels:").unwrap();
        assert_ne!(sweep.key(), Entry { sweep_passes: None, ..sweep.clone() }.key(), "passes change the resume key");
        let encoded = serde_json::to_value(&sweep).unwrap();
        assert_eq!(encoded["sweep_passes"], 2);
        assert_eq!(serde_json::from_value::<Entry>(encoded).unwrap(), sweep);
        assert!(serde_json::to_value(Entry::default()).unwrap().get("sweep_passes").is_none());
        assert_eq!(Entry::default().passes(), 1);
        // context_load alone repeats inside the server run.
        let context = Entry { name: "c".into(), sweep_passes: Some(2), ..Entry::default() };
        check_sweep_passes(&context, "panels:context_load").unwrap();
        check_sweep_passes(&context, "long").unwrap();
        let err = check_sweep_passes(&context, "panels:baseline").unwrap_err().to_string();
        assert!(err.contains("runs neither"), "{err}");
        assert!(check_sweep_passes(&context, "smoke").is_err());
        for bad in [0, MAX_SWEEP_PASSES + 1] {
            assert!(check_sweep_passes(&Entry { sweep_passes: Some(bad), ..sweep.clone() }, "panels:").is_err());
        }
        let band = json!({"band": "levels C1", "pass": 1, "available": true, "captures": 4, "device_captures": 2, "zero_captures": false});
        let clean = json!({"band": "levels C1", "pass": 2, "available": true, "captures": 0, "device_captures": 0, "zero_captures": true});
        assert_eq!(super::graph_band_line(&[band, clean]).unwrap(),
            "1 of 2 timed bands not capture-free: pass 1 levels C1 4 process / 2 device-cache captures");
    }

    #[test]
    fn sweep_window_merges_validates_and_changes_resume_key() {
        let policy = crate::sweep::WindowPolicy {
            cpu_psi_max_pct: Some(5.0),
            captures_max: None,
            dirty_retries: 2,
            level_repeats: 3,
        };
        let defaults = Entry { sweep_window: Some(policy.clone()), ..Entry::default() };
        let sweep = Entry { name: "s".into(), levels: Some(vec![1, 16]), ..Entry::default() }.merged(&defaults);
        assert_eq!(sweep.sweep_window.as_ref(), Some(&policy));
        check_sweep_window(&sweep).unwrap();
        assert_ne!(sweep.key(), Entry { sweep_window: None, ..sweep.clone() }.key(), "window policy changes resume key");
        let encoded = serde_json::to_value(&sweep).unwrap();
        assert!(encoded["sweep_window"]["captures_max"].is_null());
        assert_eq!(serde_json::from_value::<Entry>(encoded).unwrap(), sweep);
        assert!(serde_json::to_value(Entry::default()).unwrap().get("sweep_window").is_none());
        // Needs a decode/prefill sweep, and level_repeats > 1 needs levels.
        assert!(check_sweep_window(&Entry { name: "x".into(), sweep_window: Some(policy.clone()), ..Entry::default() }).is_err());
        assert!(check_sweep_window(&Entry { name: "p".into(), prefill_lengths: Some(vec![8192]),
            sweep_window: Some(policy), ..Entry::default() }).is_err());
        let prefill_ok = crate::sweep::WindowPolicy { dirty_retries: 2, level_repeats: 1, ..Default::default() };
        check_sweep_window(&Entry { name: "p".into(), prefill_lengths: Some(vec![8192]),
            sweep_window: Some(prefill_ok), ..Entry::default() }).unwrap();
        // sweep_c1 sets levels=[1] per check_post_load, so check_sweep_window must still
        // reject level_repeats > 1 on sweep_c1 while allowing level_repeats == 1.
        let c1_opts = crate::sweep::C1Options { contexts: vec![64], seeds: vec![4242] };
        let c1_bad = Entry {
            name: "c1-bad-repeats".into(),
            levels: Some(vec![1]),
            sweep_c1: Some(c1_opts.clone()),
            sweep_window: Some(crate::sweep::WindowPolicy { dirty_retries: 2, level_repeats: 3, ..Default::default() }),
            ..Entry::default()
        };
        check_post_load(&c1_bad).unwrap();
        let err = check_sweep_window(&c1_bad).unwrap_err().to_string();
        assert!(err.contains("level_repeats > 1") && err.contains("sweep_c1") && err.contains("level_repeats=3"), "{err}");
        let c1_ok = Entry {
            name: "c1-ok".into(),
            levels: Some(vec![1]),
            sweep_c1: Some(c1_opts),
            sweep_window: Some(crate::sweep::WindowPolicy { dirty_retries: 2, level_repeats: 1, ..Default::default() }),
            ..Entry::default()
        };
        check_post_load(&c1_ok).unwrap();
        check_sweep_window(&c1_ok).unwrap();
        // Clearing API_KEY_FILE fails fast when sweep_window can send COLD_HEADER,
        // while keeping keyless configs without COLD_HEADER valid.
        let keyless_set: BTreeMap<String, String> = [("API_KEY_FILE".into(), " ".into())].into();
        let err = check_sweep_window(&Entry {
            name: "keyless-retry".into(),
            levels: Some(vec![1]),
            set: keyless_set.clone(),
            sweep_window: Some(crate::sweep::WindowPolicy { dirty_retries: 1, level_repeats: 1, ..Default::default() }),
            ..Entry::default()
        }).unwrap_err().to_string();
        assert!(err.contains("API_KEY_FILE") && err.contains(crate::client::COLD_HEADER) && err.contains("dirty_retries=1"), "{err}");
        let err = check_sweep_window(&Entry {
            name: "keyless-repeat".into(),
            levels: Some(vec![1]),
            post_load_c1: Some(true),
            post_load_repeat: Some(true),
            set: keyless_set.clone(),
            sweep_window: Some(crate::sweep::WindowPolicy { dirty_retries: 0, level_repeats: 2, ..Default::default() }),
            ..Entry::default()
        }).unwrap_err().to_string();
        assert!(err.contains("API_KEY_FILE") && err.contains(crate::client::COLD_HEADER)
            && err.contains("post_load_repeat with level_repeats=2"), "{err}");
        check_sweep_window(&Entry {
            name: "keyless-levels-k3".into(),
            levels: Some(vec![1, 4]),
            set: keyless_set.clone(),
            sweep_window: Some(crate::sweep::WindowPolicy { dirty_retries: 0, level_repeats: 3, ..Default::default() }),
            ..Entry::default()
        }).unwrap();
        check_sweep_window(&Entry {
            name: "keyless-post-load-repeat-k1".into(),
            levels: Some(vec![1]),
            post_load_c1: Some(true),
            post_load_repeat: Some(true),
            set: keyless_set,
            sweep_window: Some(crate::sweep::WindowPolicy { dirty_retries: 0, level_repeats: 1, ..Default::default() }),
            ..Entry::default()
        }).unwrap();
        check_sweep_window(&Entry {
            name: "keyed-post-load-repeat-k2".into(),
            levels: Some(vec![1]),
            post_load_c1: Some(true),
            post_load_repeat: Some(true),
            set: [("API_KEY_FILE".into(), "/operator/key".into())].into(),
            sweep_window: Some(crate::sweep::WindowPolicy { dirty_retries: 2, level_repeats: 2, ..Default::default() }),
            ..Entry::default()
        }).unwrap();
    }

    #[test]
    fn graph_band_line_names_only_bands_that_captured() {
        use serde_json::json;
        assert_eq!(super::graph_band_line(&[]), None);
        let clean = json!({"band": "levels C1", "available": true, "captures": 0, "device_captures": 0, "zero_captures": true});
        assert_eq!(super::graph_band_line(&[clean.clone(), clean.clone()]).unwrap(), "all 2 timed bands capture-free");
        let dirty = json!({"band": "levels C16", "available": true, "captures": 3, "device_captures": 1, "zero_captures": false});
        let gone = json!({"band": "prefill 8192", "available": false, "reason": "no start sample", "zero_captures": null});
        assert_eq!(super::graph_band_line(&[clean, dirty, gone]).unwrap(),
            "2 of 3 timed bands not capture-free: levels C16 3 process / 1 device-cache captures; prefill 8192 unavailable (no start sample)");
    }

    #[test]
    fn release_smoke_entries_all_serve_an_api_key() {
        use super::*;
        let root = cuteafd_core::paths::crate_manifest_dir("cuteafd-bench").join("../../..");
        for matrix in ["scripts/bench/release-smoke-v3.json", "scripts/bench/release-smoke-v4.json", "scripts/bench/release-smoke.example.json"] {
            let matrix: Matrix = serde_json::from_str(&std::fs::read_to_string(root.join(matrix)).unwrap()).unwrap();
            let mut entries: Vec<Entry> = matrix.entries.iter().map(|e| e.merged(&matrix.defaults)).collect();
            let state = tempfile::tempdir().unwrap();
            let key = assign_api_keys(&mut entries, state.path());
            assert!(!entries.is_empty());
            for entry in &entries {
                assert_eq!(entry.set.get("API_KEY_FILE").map(PathBuf::from), Some(key.clone()), "{}", entry.name);
            }
            // An entry's own key file is kept.
            let mut own = entries[0].clone();
            own.set.insert("API_KEY_FILE".into(), "/operator/key".into());
            assign_api_keys(std::slice::from_mut(&mut own), state.path());
            assert_eq!(own.set["API_KEY_FILE"], "/operator/key");
            ensure_key_file(&key).unwrap();
            let first = std::fs::read_to_string(&key).unwrap();
            ensure_key_file(&key).unwrap();
            assert_eq!(std::fs::read_to_string(&key).unwrap(), first, "reused, not rotated");
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&key).unwrap().permissions().mode() & 0o777, 0o600);
        }
    }

    #[test]
    fn c1_corpus_options_merge_and_require_c1_only() {
        let options = crate::sweep::C1Options { contexts: vec![256, 42000], seeds: vec![4244, 4247] };
        let defaults = Entry { sweep_c1: Some(options.clone()), ..Entry::default() };
        let mut entry = Entry { name: "c1".into(), levels: Some(vec![1]), ..Entry::default() }.merged(&defaults);
        assert_eq!(entry.sweep_c1, Some(options));
        check_post_load(&entry).unwrap();
        entry.levels = Some(vec![1, 4]);
        assert!(check_post_load(&entry).is_err());
        entry.levels = Some(vec![1]);
        entry.prefill_lengths = Some(vec![8192]);
        assert!(check_post_load(&entry).is_err());
    }

    #[test]
    fn verify_shape_sweep_merges_round_trips_and_runs_alone() {
        let options: crate::sweep_verify::VerifyOptions = serde_json::from_value(serde_json::json!({
            "shapes": ["4x8", "5,4x7", "4x8@64"], "context": 2048, "repeats": 10})).unwrap();
        let defaults = Entry { sweep_verify: Some(options.clone()), ..Entry::default() };
        let mut entry = Entry { name: "verify".into(), ..Entry::default() }.merged(&defaults);
        assert_eq!(entry.sweep_verify, Some(options));
        assert!(entry.sweeps(), "a window may frame the verify sweep");
        check_post_load(&entry).unwrap();
        let value = serde_json::to_value(&entry).unwrap();
        assert_eq!(value["sweep_verify"]["shapes"], serde_json::json!(["4x8", "5,4x7", "4x8@64"]));
        assert_eq!(serde_json::from_value::<Entry>(value).unwrap().sweep_verify, entry.sweep_verify);
        entry.levels = Some(vec![8]);
        assert!(check_post_load(&entry).is_err(), "decode levels and verify shapes do not share a sweep");
        entry.levels = None;
        entry.sweep_verify.as_mut().unwrap().repeats = 0;
        assert!(check_post_load(&entry).is_err());
        assert!(serde_json::to_value(Entry::default()).unwrap().get("sweep_verify").is_none());
    }

    #[test]
    fn prefill_idle_seconds_merge_and_preserve_explicit_zero() {
        let defaults = Entry { prefill_idle_seconds: Some(1.5), ..Entry::default() };
        assert_eq!(Entry::default().merged(&defaults).prefill_idle_seconds, Some(1.5));
        let entry = Entry { prefill_idle_seconds: Some(0.0), ..Entry::default() }.merged(&defaults);
        assert_eq!(entry.prefill_idle_seconds, Some(0.0));
    }

    #[test]
    fn post_load_repeat_needs_post_load_c1_and_merges() {
        let named = |name: &str| Entry { name: name.into(), levels: Some(vec![1, 16]), ..Entry::default() };
        let bad = Entry { post_load_repeat: Some(true), ..named("a") };
        assert!(check_post_load(&bad).unwrap_err().to_string().contains("needs post_load_c1"));
        let good = Entry { post_load_c1: Some(true), post_load_repeat: Some(true), ..named("a") };
        check_post_load(&good).unwrap();
        check_post_load(&named("a")).unwrap();
        let defaults = Entry { post_load_repeat: Some(true), ..Entry::default() };
        assert_eq!(Entry::default().merged(&defaults).post_load_repeat, Some(true));
        let own = Entry { post_load_repeat: Some(false), ..Entry::default() };
        assert_eq!(own.merged(&defaults).post_load_repeat, Some(false));
    }

    use super::*;

    fn entry(name: &str, gpus: &[u32], sparks: &[&str], port: u16) -> Entry {
        Entry { name: name.into(), family: Some("glm5_flash".into()), gpus: Some(gpus.to_vec()),
            sparks: Some(sparks.iter().map(|s| s.to_string()).collect()),
            set: [("ADDR".to_string(), format!("0.0.0.0:{port}"))].into(), ..Entry::default() }
    }

    #[test]
    fn cache_overrides_cannot_move_the_lock_directory() {
        // The deleted legacy quant launchers (quantization/core_launch.py, glm5/core_k6/launch.py at
        // f7d709ce88, #451) defaulted to the same path.
        let home = PathBuf::from(std::env::var("HOME").unwrap());
        assert_eq!(flock_dir(), home.join("Developer/cuteafd/peerswarm.state/caches"));
        // Set the overrides only in a child: other tests read this process's environment.
        const CHILD: &str = "CUTEAFD_TEST_LOCK_DIR_CHILD";
        if std::env::var_os(CHILD).is_some() {
            return;
        }
        let elsewhere = tempfile::tempdir().unwrap();
        let mut child = rerun_test("cache_overrides_cannot_move_the_lock_directory");
        child.env(CHILD, "1");
        for key in ["CUTEAFD_CACHE_ROOT", "PEERSWARM_CACHES", "CUTEAFD_BUILD_ROOT", "PEERSWARM_ROOT"] {
            child.env(key, elsewhere.path());
        }
        let output = child.output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        // `1 passed`: a name that matched nothing would also exit 0.
        assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr));
    }

    /// This test binary running only the named test of this module. The thread name
    /// is no substitute: with one test thread libtest runs tests on `main`.
    fn rerun_test(name: &str) -> Command {
        let module = module_path!().split_once("::").unwrap().1;
        let mut child = Command::new(std::env::current_exe().unwrap());
        child.args(["--exact", &format!("{module}::{name}"), "--nocapture"]);
        child
    }

    #[test]
    fn take_locks_only_in_the_fixed_directory_under_cache_overrides() {
        const CHILD: &str = "CUTEAFD_TEST_LOCK_TAKE_CHILD";
        const OVERRIDES: [&str; 4] = ["CUTEAFD_CACHE_ROOT", "PEERSWARM_CACHES", "CUTEAFD_BUILD_ROOT", "PEERSWARM_ROOT"];
        if let Some(root) = std::env::var_os(CHILD).map(PathBuf::from) {
            // Before any lock: both the fixed directory and every override are inside
            // the private tree, so even a wrong lock directory cannot be the real one.
            let home = root.join("home");
            let dir = home.join("Developer/cuteafd/peerswarm.state/caches");
            assert_eq!(std::env::var_os("HOME"), Some(home.clone().into_os_string()));
            assert_eq!(flock_dir(), dir);
            for key in OVERRIDES {
                assert!(PathBuf::from(std::env::var_os(key).unwrap()).starts_with(&root));
            }
            let parent = parent_locks();
            assert!(parent.is_empty(), "inherited locks: {parent:?}");
            let mut locks = Locks::default(); // no PeerSwarm backend: the file locks
            assert!(locks.ps.is_none());
            for (name, wait) in [("rhea.lock", false), ("moa.lock", true)] {
                assert!(locks.take(&[name], wait, &|| None).unwrap());
                let path = dir.join(name);
                assert!(path.is_file(), "take({name}, wait={wait}) did not lock in {}", dir.display());
                let other = File::options().append(true).open(&path).unwrap();
                assert!(matches!(other.try_lock(), Err(std::fs::TryLockError::WouldBlock)), "{name} is not held");
                assert_eq!(dir.join("hwq").is_dir(), wait, "only a waiting take queues a ticket");
                locks.release(&[name]);
                assert!(other.try_lock().is_ok(), "{name} was not released");
            }
            return;
        }
        let root = tempfile::tempdir().unwrap();
        let (home, tmp) = (root.path().join("home"), root.path().join("tmp"));
        std::fs::create_dir(&home).unwrap();
        std::fs::create_dir(&tmp).unwrap();
        let mut child = rerun_test("take_locks_only_in_the_fixed_directory_under_cache_overrides");
        for (key, _) in std::env::vars_os() {
            if key.to_str().is_some_and(|k| k.starts_with("CUTEAFD_") || k.starts_with("PEERSWARM_")) {
                child.env_remove(key);
            }
        }
        child.env("HOME", &home).env("TMPDIR", &tmp).env(CHILD, root.path());
        for key in OVERRIDES {
            let dir = root.path().join(key);
            std::fs::create_dir(&dir).unwrap();
            child.env(key, dir);
        }
        let output = child.output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr));
        for empty in OVERRIDES.iter().map(|key| root.path().join(key)).chain([tmp]) {
            assert_eq!(std::fs::read_dir(&empty).unwrap().count(), 0, "{} was used", empty.display());
        }
        let path = root.path().to_path_buf();
        root.close().unwrap();
        assert!(!path.exists());
    }

    #[test]
    fn nonblocking_locks_skip_parent_held_locks_and_release_only_own() {
        let dir = tempfile::tempdir().unwrap();
        let parent = File::options().create(true).append(true).open(dir.path().join("gpu1.lock")).unwrap();
        parent.lock().unwrap();
        let mut locks = Locks::default();
        assert!(locks.try_take_in(dir.path(), &["gpu1.lock", "rhea.lock"], "gpu1").unwrap());
        assert!(!locks.held.contains_key("gpu1.lock"));
        assert_eq!(locks.held["rhea.lock"].1, 1);
        assert!(locks.try_take_in(dir.path(), &["gpu1.lock", "rhea.lock"], "gpu1.lock").unwrap());
        assert_eq!(locks.held["rhea.lock"].1, 2);
        locks.release(&["gpu1.lock", "rhea.lock"]);
        assert_eq!(locks.held["rhea.lock"].1, 1);
        locks.release(&["gpu1.lock", "rhea.lock"]);
        assert!(locks.held.is_empty());
        let check = File::options().read(true).write(true).open(dir.path().join("gpu1.lock")).unwrap();
        assert!(matches!(check.try_lock(), Err(std::fs::TryLockError::WouldBlock)));
        assert!(File::options().read(true).write(true).open(dir.path().join("rhea.lock")).unwrap().try_lock().is_ok());
        parent.unlock().unwrap();
        drop(parent);
        assert!(check.try_lock().is_ok());
    }

    #[test]
    fn parallel_smoke_uses_peerswarm_nonblocking_and_keeps_shared_lease() {
        use std::os::unix::fs::PermissionsExt;
        let root = tempfile::tempdir().unwrap();
        let fake_bin = root.path().join("bin");
        let legacy = root.path().join("legacy");
        std::fs::create_dir(&fake_bin).unwrap();
        std::fs::create_dir(&legacy).unwrap();
        let ps_bin = fake_bin.join("peerswarm");
        // A fixture CLI, injected as the discovered executable. No PATH/env
        // mutation across concurrent tests and no real resource scheduler.
        std::fs::write(&ps_bin, r#"#!/usr/bin/python3
import os, pathlib, signal, sys, time
root = pathlib.Path(__file__).parent
args = sys.argv[1:]
def arg(key):
    return args[args.index(key) + 1]
locks, wait = arg('--locks'), arg('--wait')
with (root / 'attempts').open('a') as f:
    f.write(f'{locks} {wait}\n')
with (root / 'groups').open('a') as f:
    f.write(f'{os.getpid()} {os.getpgrp()}\n')
if 'gpu1' in locks and (root / 'occupied').exists():
    sys.stderr.write('fixture busy (expected to stay quiet)\n')
    sys.exit(75)
if (root / 'refused').exists():
    sys.stderr.write('fixture nesting refused\n')
    sys.exit(77)
def stop(sig, frame):
    with (root / 'released').open('a') as f:
        f.write(locks + '\n')
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
pathlib.Path(arg('--ready-file')).write_text('{}')
while True:
    if (root / 'die').exists():
        sys.stderr.write('fixture holder exited unexpectedly\n')
        sys.exit(9)
    time.sleep(0.1)
"#).unwrap();
        std::fs::set_permissions(&ps_bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        let ps = (ps_bin, root.path().to_path_buf());
        std::fs::write(fake_bin.join("occupied"), "").unwrap();
        let free = File::options().create(true).append(true).open(legacy.join("gpu1.lock")).unwrap();
        assert!(free.try_lock().is_ok(), "legacy gpu1 lock is free despite PeerSwarm occupancy");
        free.unlock().unwrap();

        let mut locks = Locks::default();
        let a = ["sparks.lock", "gpu0.lock"];
        let b = ["sparks.lock", "gpu1.lock"];
        let attempt = |locks: &mut Locks, names: &[&'static str], wait| {
            locks.take_in(names, wait, 5, &|| None, Some(&ps), &legacy, &[])
        };
        assert!(attempt(&mut locks, &a, true).unwrap());
        assert_eq!(locks.ps_leases[0].refs["sparks.lock"], 1);
        assert!(!attempt(&mut locks, &b, false).unwrap());
        assert_eq!(locks.ps_leases.len(), 1);
        assert_eq!(locks.ps_leases[0].refs["sparks.lock"], 1, "failed attempts do not borrow shared locks");
        assert!(locks.held.is_empty(), "no fallback even though legacy file is free");

        std::fs::remove_file(fake_bin.join("occupied")).unwrap();
        assert!(attempt(&mut locks, &b, false).unwrap());
        assert_eq!(locks.ps_leases[0].refs["sparks.lock"], 2);
        assert_eq!(locks.ps_leases[1].refs["gpu1.lock"], 1);
        assert_eq!(std::fs::read_to_string(fake_bin.join("attempts")).unwrap(),
            "sparks,gpu0 5\ngpu1 0\ngpu1 0\n");
        locks.release(&a);
        assert_eq!(locks.ps_leases[0].refs["sparks.lock"], 1);
        assert_eq!(locks.ps_leases[0].refs["gpu0.lock"], 0);
        assert!(!fake_bin.join("released").exists(), "atomic shared hold still covers the second entry");
        locks.release(&b);
        assert!(locks.ps_leases.is_empty());
        let mut released: Vec<String> = std::fs::read_to_string(fake_bin.join("released")).unwrap()
            .lines().map(str::to_string).collect();
        released.sort();
        assert_eq!(released, ["gpu1", "sparks,gpu0"]);

        std::fs::write(fake_bin.join("refused"), "").unwrap();
        let err = attempt(&mut locks, &b, false).unwrap_err().to_string();
        assert!(err.contains("fixture nesting refused"), "fatal holder diagnostics must be preserved: {err}");
        assert!(locks.held.is_empty());
        assert!(locks.ps_leases.is_empty());
        std::fs::remove_file(fake_bin.join("refused")).unwrap();
        assert!(attempt(&mut locks, &a, true).unwrap());
        std::fs::write(fake_bin.join("die"), "").unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            match locks.check_alive() {
                Err(err) => {
                    assert!(err.to_string().contains("fixture holder exited unexpectedly"));
                    break;
                }
                Ok(()) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(25)),
                Ok(()) => panic!("fixture holder did not exit"),
            }
        }
        locks.release(&a);
        assert!(locks.ps_leases.is_empty());
        for line in std::fs::read_to_string(fake_bin.join("groups")).unwrap().lines() {
            let mut ids = line.split_whitespace();
            assert_eq!(ids.next(), ids.next(), "holder needs its own process group");
        }
    }

    #[test]
    fn smoke_parent_holds_normalize_both_schedulers() {
        let parent = normalized_parent_locks("gpu1.lock,rhea", "rhea,moa,gpu1");
        assert_eq!(parent, ["gpu1.lock", "moa.lock", "rhea.lock"]);
        let dir = tempfile::tempdir().unwrap();
        let mut locks = Locks::default();
        // Even if the discovery path is unavailable, an outer complete hold
        // needs no new child or fallback file. An incomplete hold fails closed.
        let missing_bin = (dir.path().join("missing-peerswarm"), dir.path().to_path_buf());
        assert!(locks.take_in(&["gpu1.lock", "rhea.lock"], false, 0, &|| None,
            Some(&missing_bin), dir.path(), &parent).unwrap());
        assert!(locks.take_in(&["gpu0.lock", "gpu1.lock"], false, 0, &|| None,
            Some(&missing_bin), dir.path(), &parent).is_err());
        assert!(locks.take_in(&["gpu0.lock"], false, 0, &|| None,
            Some(&missing_bin), dir.path(), &[]).is_err(),
            "a missing discovered backend cannot fall back to flock");
        assert!(locks.ps_leases.is_empty());
        assert!(locks.held.is_empty());
    }

    #[test]
    fn c64_receipts_require_a_standalone_concurrency_panel() {
        let profile = "panels:concurrency";
        let entry = Entry { panel_config: std::collections::BTreeMap::from([
            ("concurrency".into(), serde_json::json!({"c64_receipts": true}))]), ..Entry::default() };
        check_panel_config(&entry, profile).unwrap();
        for other in ["smoke", "panels:", "panels:concurrency,decode_content"] {
            assert!(check_panel_config(&entry, other).is_err());
        }
        let verify = serde_json::from_value(serde_json::json!({"shapes":["4x8"]})).unwrap();
        for sweep in [
            Entry { levels: Some(vec![64]), ..entry.clone() },
            Entry { prefill_lengths: Some(vec![128]), ..entry.clone() },
            Entry { sweep_verify: Some(verify), ..entry },
        ] {
            assert!(check_panel_config(&sweep, profile).is_err());
        }
    }

    #[test]
    fn panel_configs_merge_by_panel_and_roundtrip() {
        let defaults = Entry { panel_config: std::collections::BTreeMap::from([("decode_content".into(),
            serde_json::json!({"temperature":1.0,"top_p":0.95}))]), ..Entry::default() };
        assert_eq!(Entry::default().merged(&defaults).panel_config, defaults.panel_config);
        let own = Entry { panel_config: std::collections::BTreeMap::from([("decode_content".into(),
            serde_json::json!({"contents":["code"],"temperature":0}))]), ..Entry::default() };
        assert_eq!(own.merged(&defaults).panel_config, own.panel_config);
        let encoded = serde_json::to_value(&own).unwrap();
        assert_eq!(serde_json::from_value::<Entry>(encoded).unwrap(), own);
        assert!(serde_json::to_value(Entry::default()).unwrap().get("panel_config").is_none());
    }

    #[test]
    fn context_options_merge_and_roundtrip() {
        let defaults = Entry { context_lengths: Some(vec![32768, 131072]), context_levels: Some(vec![1, 8, 16]), context_suffix: Some(512), ..Entry::default() };
        let own = Entry { context_levels: Some(vec![1, 8]), ..Entry::default() };
        let merged = own.merged(&defaults);
        assert_eq!(merged.context_lengths, defaults.context_lengths);
        assert_eq!(merged.context_levels, Some(vec![1, 8]));
        assert_eq!(merged.context_suffix, Some(512));
        assert_eq!(Entry { context_suffix: Some(0), ..Entry::default() }.merged(&defaults).context_suffix, Some(0));
        let encoded = serde_json::to_value(&merged).unwrap();
        assert_eq!(encoded["context_lengths"], serde_json::json!([32768, 131072]));
        assert_eq!(serde_json::from_value::<Entry>(encoded).unwrap(), merged);
    }

    #[test]
    fn absent_hooks_preserve_serialized_keys_and_outputs() {
        let original = serde_json::json!({"name":"legacy","family":null,"config":null,"set":{},
            "run_args":null,"gpus":null,"sparks":null,"timeout_s":null,"run_timeout_s":null,
            "exclusive":null,"profile":null});
        let entry: Entry = serde_json::from_value(original.clone()).unwrap();
        assert_eq!(serde_json::to_value(&entry).unwrap(), original);
        assert_eq!(entry.merged(&Entry::default()), entry);
        let outcome = Outcome::default();
        assert!(serde_json::to_value(outcome).unwrap().get("hooks").is_none());
    }

    #[test]
    fn prelaunch_hook_merges_and_changes_resume_key() {
        let hook = Hook { argv: vec!["true".into()], timeout_s: 2, required: true,
            cleanup: None, finish_timeout_s: None };
        let original = entry("table", &[1], &[], 8000);
        let defaults = Entry { prelaunch: Some(hook.clone()), ..Entry::default() };
        let merged = original.merged(&defaults);
        assert_eq!(merged.prelaunch, Some(hook));
        assert_ne!(original.key(), merged.key());
        assert_eq!(serde_json::from_value::<Entry>(serde_json::to_value(&merged).unwrap()).unwrap(), merged);
        let override_hook = Hook { argv: vec!["false".into()], ..merged.prelaunch.clone().unwrap() };
        let override_entry = Entry { prelaunch: Some(override_hook.clone()), ..original };
        assert_eq!(override_entry.merged(&defaults).prelaunch, Some(override_hook));
    }

    #[test]
    fn worker_teardown_stops_a_labelled_worker_before_removing_it() {
        let dir = std::env::temp_dir().join(format!("cuteafd-teardown-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let docker = dir.join("docker");
        // A fake docker: logs each call; `ps` finds the worker, `inspect` prints LABEL.
        std::fs::write(&docker, "#!/bin/sh\necho \"$*\" >>\"$LOG\"\ncase \"$1\" in ps) echo id1;; inspect) printf '%s\\n' \"$LABEL\";; esac\n").unwrap();
        std::fs::set_permissions(&docker, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        for (label, stopped, bound) in [("1", true, None), ("", false, None), ("1", true, Some(15))] {
            let script = worker_teardown_script("cuteafd-spark-expert-kiwi-19441", bound);
            let log = dir.join(format!("log-{stopped}-{bound:?}"));
            let status = Command::new("sh").arg("-c").arg(&script)
                .env("PATH", format!("{}:/usr/bin:/bin", dir.display())).env("LOG", &log).env("LABEL", label)
                .status().unwrap();
            assert!(status.success());
            let calls = std::fs::read_to_string(&log).unwrap();
            let lines: Vec<&str> = calls.lines().collect();
            assert!(lines.iter().any(|l| l.starts_with("inspect -f {{index .Config.Labels \"cuteafd.graceful-stop\"}} cuteafd-spark-expert-kiwi-19441")), "{calls}");
            let stop = match bound { Some(t) => format!("stop -t {t} cuteafd-spark-expert-kiwi-19441"), None => "stop cuteafd-spark-expert-kiwi-19441".into() };
            assert_eq!(lines.iter().any(|l| *l == stop), stopped, "{calls}");
            assert_eq!(lines.last(), Some(&"rm -f id1"), "{calls}");
            if stopped {
                let stop = lines.iter().position(|l| l.starts_with("stop ")).unwrap();
                assert!(stop < lines.len() - 1);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Fakes for teardown: `docker` and `ssh` append their argv to `log`.
    fn fake_tools(dir: &Path, log: &Path) -> Tools {
        for name in ["docker", "ssh"] {
            let path = dir.join(name);
            std::fs::write(&path, format!("#!/bin/sh\necho \"{name} $*\" >>'{}'\n", log.display())).unwrap();
            std::fs::set_permissions(&path, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        }
        Tools { docker: dir.join("docker"), ssh: dir.join("ssh"), instances: dir.join("instances"),
            absence_window: Duration::from_millis(300), poll_interval: Duration::from_millis(20), ps: None }
    }

    fn wait_until(what: &str, done: impl Fn() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(20);
        while !done() {
            assert!(Instant::now() < deadline, "{what}");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// #1744: two starts of one INSTANCE don't inherit from each other, nor from a prepared file that the first one changed.
    #[test]
    fn every_start_gets_a_usage_folder_of_its_own() {
        let root = tempfile::tempdir().unwrap();
        let (configs, logs) = (root.path().join("configs"), root.path().join("logs"));
        for dir in [&configs, &logs] { std::fs::create_dir_all(dir).unwrap(); }
        std::fs::write(root.path().join("run.sh"), "#!/bin/sh\ncd \"$CUTEAFD_USAGE_DIR\" && echo found: $(cat *.json) && echo used >expert-use-m.json; exit 1\n").unwrap();
        std::fs::set_permissions(root.path().join("run.sh"), std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        std::fs::write(root.path().join("base.config"), "ADDR=127.0.0.1:9\nINSTANCE=same\nSPARK_COUNT=0\n").unwrap();
        let prepared = root.path().join("expert-use-m.json");
        std::fs::write(&prepared, "prepared").unwrap();
        // A read-only original: its copy has to be writable, or the server couldn't save.
        let mode = |path: &Path| std::os::unix::fs::PermissionsExt::mode(&std::fs::metadata(path).unwrap().permissions()) & 0o777;
        std::fs::set_permissions(&prepared, std::os::unix::fs::PermissionsExt::from_mode(0o400)).unwrap();
        let inflight = Arc::new(Inflight { tools: fake_tools(root.path(), &root.path().join("calls.log")), ..Inflight::default() });
        let mut seen = std::collections::HashSet::new();
        for (expert_use, found) in [(None, "found:"), (None, "found:"), (Some(&prepared), "found: prepared"), (Some(&prepared), "found: prepared")] {
            let entry = Entry { name: "card".into(), config: Some("base.config".into()), expert_use: expert_use.cloned(), ..Entry::default() };
            let outcome = run_entry(&entry, root.path(), root.path(), &configs, &logs, "smoke", "test", false, &inflight, None);
            let log = std::fs::read_to_string(logs.join("card.log")).unwrap();
            assert!(log.lines().any(|line| line == found), "{found:?} is not in {log}");
            assert_eq!(outcome.expert_use.as_ref(), expert_use);
            let dir = outcome.usage_dir.unwrap();
            if expert_use.is_some() { assert_eq!(mode(&dir.join("expert-use-m.json")), 0o600); }
            assert!(seen.insert(dir), "a folder twice");
        }
        assert_eq!((std::fs::read_to_string(&prepared).unwrap().as_str(), mode(&prepared)), ("prepared", 0o400));
    }

    /// #1744: the repeats of a run and its resumes start from the same bytes.
    #[test]
    fn a_run_keeps_to_the_expert_use_it_began_with() {
        let root = tempfile::tempdir().unwrap();
        let (state, source) = (root.path().join("state"), root.path().join("expert-use-m.json"));
        std::fs::write(&source, "first").unwrap();
        // A dry run leaves nothing behind that a later run would have to match.
        let kept = keep_expert_use(&state, "card", &source, false).unwrap();
        assert!(!state.exists());
        assert_eq!(keep_expert_use(&state, "card", &source, true).unwrap(), kept);
        assert_eq!(std::fs::read_to_string(&kept).unwrap(), "first");
        assert_eq!(keep_expert_use(&state, "card", &source, true).unwrap(), kept);
        std::fs::write(&source, "later").unwrap();
        for save in [true, false] {
            let error = keep_expert_use(&state, "card", &source, save).unwrap_err().to_string();
            assert!(error.contains("not what this run began with"), "{error}");
        }
        assert_eq!(std::fs::read_to_string(&kept).unwrap(), "first");
        assert!(keep_expert_use(&state, "card", &root.path().join("run.sh"), true).is_err());
        assert!(keep_expert_use(&state, "new", &root.path().join("expert-use-missing.json"), true).is_err());

        // A copy that failed half way leaves nothing, and what a killed run left is in nobody's way.
        let folder = state.join("expert-use/full");
        let (full, files) = (folder.join("expert-use-m.json"), || std::fs::read_dir(&folder).unwrap().count());
        std::fs::create_dir_all(&folder).unwrap();
        put_private(&full, |file| { file.write_all(b"la")?; Err(std::io::Error::other("disk full")) }).unwrap_err();
        assert_eq!((full.exists(), files()), (false, 0));
        std::fs::write(folder.join("expert-use-m.7-1-0.new"), "la").unwrap();
        assert_eq!(keep_expert_use(&state, "full", &source, true).unwrap(), full);
        assert_eq!((std::fs::read_to_string(&full).unwrap().as_str(), files()), ("later", 2));
        assert_eq!(keep_expert_use(&state, "full", &source, true).unwrap(), full);

        // The whole command, as a resume calls it: refused before anything starts.
        #[derive(clap::Parser)]
        struct SmokeArgsCli {
            #[command(flatten)]
            smoke: SmokeArgs,
        }
        let matrix = root.path().join("matrix.json");
        std::fs::write(&matrix, serde_json::json!({"entries": [{"name": "card", "family": "ling33", "expert_use": source}]}).to_string()).unwrap();
        let args = <SmokeArgsCli as clap::Parser>::parse_from(["smoke", "--matrix", matrix.to_str().unwrap(),
            "--repo", root.path().to_str().unwrap(), "--state", state.to_str().unwrap()]);
        let error = format!("{:#}", run(args.smoke).unwrap_err());
        assert!(error.contains("not what this run began with"), "{error}");
    }

    /// #1744: a server that left the named file out measures something else, so nothing is timed.
    #[test]
    fn a_server_that_did_not_take_the_expert_use_is_no_result() {
        use std::io::{BufRead, Read};
        let root = tempfile::tempdir().unwrap();
        let (configs, logs) = (root.path().join("configs"), root.path().join("logs"));
        for dir in [&configs, &logs] { std::fs::create_dir_all(dir).unwrap(); }
        std::fs::write(root.path().join("run.sh"), "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(root.path().join("run.sh"), std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        let prepared = root.path().join("expert-use-m.json");
        std::fs::write(&prepared, r#"{"saved_at": 7}"#).unwrap();
        for (start, taken) in [
            (r#"{"start":{"from":"saved_use","saved_at":7}}"#, true),
            (r#"{"start":{"from":"saved_use","saved_at":8}}"#, false),
            (r#"{"start":{"from":"none"}}"#, false),
            (r#"{"start":{"from":"ranking"}}"#, false),
            // No partial layer, or a server from before this field.
            ("null", false),
            ("{}", false),
        ] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            std::fs::write(root.path().join("base.config"), format!("ADDR={address}\nINSTANCE=start\nSPARK_COUNT=0\n")).unwrap();
            let (stats, prelude) = (format!(r#"{{"expert_cache":{start}}}"#), serde_json::json!({"schema": crate::prelude::SCHEMA, "complete": true,
                "server_instance": "one", "requests": vec![serde_json::json!({}); crate::prelude::ROUNDS * 3]}).to_string());
            let server = std::thread::spawn(move || {
                let mut asked = Vec::new();
                for socket in listener.incoming() {
                    let mut reader = std::io::BufReader::new(socket.unwrap());
                    let (mut line, mut length) = (String::new(), 0);
                    reader.read_line(&mut line).unwrap();
                    loop {
                        let mut header = String::new();
                        reader.read_line(&mut header).unwrap();
                        if let Some(n) = header.to_ascii_lowercase().strip_prefix("content-length:") { length = n.trim().parse().unwrap(); }
                        if header.trim().is_empty() { break; }
                    }
                    reader.read_exact(&mut vec![0; length]).unwrap();
                    let path = line.split(' ').nth(1).unwrap_or("").to_owned();
                    let (code, body) = match path.as_str() {
                        "/health" => ("200 OK", "{}"),
                        "/v1/bench/status" => ("200 OK", r#"{"server_instance":"one"}"#),
                        "/v1/bench/prelude" => ("200 OK", prelude.as_str()),
                        "/v1/stats" => ("200 OK", stats.as_str()),
                        _ => ("404 Not Found", "{}"),
                    };
                    let _ = write!(reader.get_mut(), "HTTP/1.1 {code}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                    if path == "/end" { return asked; }
                    asked.push(path);
                }
                unreachable!()
            });
            let entry = Entry { name: "card".into(), config: Some("base.config".into()), expert_use: Some(prepared.clone()), ..Entry::default() };
            let inflight = Arc::new(Inflight { tools: fake_tools(root.path(), &root.path().join("calls.log")), ..Inflight::default() });
            let outcome = run_entry(&entry, root.path(), root.path(), &configs, &logs, "smoke", "test", false, &inflight, None);
            let _ = ureq::get(&format!("http://{address}/end")).call();
            let asked = server.join().unwrap();
            let error = outcome.error.unwrap_or_default();
            assert_eq!(error.contains("did not start from expert_use"), !taken, "{start}: {error}");
            // The stub has no benchmark, so a taken file fails only there.
            assert_eq!(asked.last().unwrap() != "/v1/stats", taken, "{start}: {asked:?}");
            assert_eq!((outcome.status.as_str(), outcome.expert_start.is_some()), ("failed", true));
        }
    }

    #[test]
    fn a_signal_tears_down_the_launched_entry_before_smoke_returns() {
        let root = tempfile::tempdir().unwrap();
        let (configs, logs) = (root.path().join("configs"), root.path().join("logs"));
        std::fs::create_dir_all(&configs).unwrap();
        std::fs::create_dir_all(&logs).unwrap();
        let calls = root.path().join("calls.log");
        // A launcher that never becomes ready (and records that it was stopped).
        let launcher_pid = root.path().join("launcher.pid");
        std::fs::write(root.path().join("run.sh"), format!(
            "#!/bin/sh\necho $$ >'{}'\ntrap 'echo launcher stopped >>\"{}\"; exit 143' TERM\nwhile :; do sleep 0.05; done\n",
            launcher_pid.display(), calls.display())).unwrap();
        std::fs::set_permissions(root.path().join("run.sh"), std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        std::fs::write(root.path().join("base.config"),
            "ADDR=127.0.0.1:9\nINSTANCE=cancel-test\nEXPERT_PORT=19441\nSPARK_COUNT=2\nSPARK_0_HOST=kiwi\nSPARK_1_HOST=rhea\n").unwrap();
        let entry = Entry { name: "cancel".into(), config: Some("base.config".into()), ..Entry::default() };
        let inflight = Arc::new(Inflight { tools: fake_tools(root.path(), &calls), ..Inflight::default() });
        inflight.register(&[signal_hook::consts::SIGUSR2]).unwrap();
        let worker = {
            let (entry, repo, configs, logs, inflight) = (entry.clone(), root.path().to_path_buf(), configs.clone(), logs.clone(), inflight.clone());
            std::thread::spawn(move || run_entry(&entry, &repo, &repo, &configs, &logs, "smoke", "test", false, &inflight, None))
        };
        wait_until("launcher registered", || launcher_pid.exists() && inflight.launches.lock().unwrap().contains_key("cancel"));
        // A real signal through the installed handler, as systemd's stop sends one
        // (SIGUSR2 stands in for SIGTERM, which would reach the whole test binary).
        signal_hook::low_level::raise(signal_hook::consts::SIGUSR2).unwrap();
        wait_until("cancel flag", || inflight.cancelled().is_some());
        let outcome = worker.join().unwrap();
        assert_eq!(outcome.status, "cancelled");
        assert!(outcome.error.as_deref().unwrap().contains("cancelled by signal"), "{:?}", outcome.error);
        // The entry left its teardown to the scheduler and is still registered for it.
        assert!(inflight.launches.lock().unwrap().contains_key("cancel"));
        assert!(!std::fs::read_to_string(&calls).unwrap_or_default().contains("rm -f"));
        let started = Instant::now();
        assert_eq!(inflight.cancel_all(), vec!["cancel".to_string()]);
        assert!(started.elapsed() < Duration::from_secs(CANCEL_TEARDOWN_S));
        let calls = std::fs::read_to_string(&calls).unwrap();
        assert!(calls.contains("launcher stopped"), "{calls}");
        assert!(calls.contains("docker rm -f cuteafd-coordinator-cancel-test"), "{calls}");
        for host in ["kiwi", "rhea"] {
            assert!(calls.lines().any(|l| l.starts_with("ssh ") && l.contains(host) && l.contains("docker rm -f") && l.contains(&format!("cuteafd-spark-expert-{host}-19441"))), "{calls}");
        }
        assert!(std::fs::read_to_string(logs.join("cancel.log")).unwrap().contains("teardown cancel (cuteafd-coordinator-cancel-test)"));
        // A cancelled registry refuses new launches and hooks.
        let mut command = Command::new("true");
        assert!(inflight.launch("late", &mut command, &configs, &logs, None).unwrap_err().downcast_ref::<Cancelled>().is_some());
        let hook = Hook { argv: vec!["true".into()], timeout_s: 2, required: false, cleanup: None, finish_timeout_s: None };
        assert!(HookChild::spawn(&hook, "http://127.0.0.1", &logs.join("x.log"), &logs.join("x.log"), "precheck", &inflight).is_err());
    }

    #[test]
    fn failed_precheck_tears_down_every_container_before_release() {
        use std::net::TcpListener;
        use std::io::Read;
        let root = tempfile::tempdir().unwrap();
        let (configs, logs) = (root.path().join("configs"), root.path().join("logs"));
        std::fs::create_dir_all(&configs).unwrap();
        std::fs::create_dir_all(&logs).unwrap();
        let calls = root.path().join("calls.log");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let ready = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut request = [0; 4096];
            socket.read(&mut request).unwrap();
            socket.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}").unwrap();
        });
        std::fs::write(root.path().join("run.sh"), "#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(root.path().join("run.sh"), std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        std::fs::write(root.path().join("base.config"), format!(
            "ADDR=127.0.0.1:{port}\nINSTANCE=precheck-test\nEXPERT_PORT=19441\nSPARK_COUNT=2\nSPARK_0_HOST=kiwi\nSPARK_1_HOST=rhea\n")).unwrap();
        let entry = Entry { name: "ready".into(), config: Some("base.config".into()),
            precheck: Some(Hook { argv: vec!["false".into()], timeout_s: 2, required: true,
                cleanup: None, finish_timeout_s: None }), ..Entry::default() };
        let inflight = Arc::new(Inflight { tools: fake_tools(root.path(), &calls), ..Inflight::default() });
        let outcome = run_entry(&entry, root.path(), root.path(), &configs, &logs, "smoke", "test", false, &inflight, None);
        ready.join().unwrap();
        // The scheduler releases an entry's locks only after run_entry returns.
        writeln!(File::options().append(true).open(&calls).unwrap(), "release").unwrap();
        assert_eq!(outcome.status, "failed");
        assert!(outcome.error.unwrap().contains("precheck hook failed before workload"));
        assert!(inflight.launches.lock().unwrap().is_empty());
        let calls = std::fs::read_to_string(&calls).unwrap();
        let before_release = calls.split("release").next().unwrap();
        assert!(before_release.contains("docker rm -f cuteafd-coordinator-precheck-test"), "{calls}");
        for host in ["kiwi", "rhea"] {
            assert!(before_release.lines().any(|line| line.starts_with("ssh ") && line.contains("docker rm -f")
                && line.contains(&format!("cuteafd-spark-expert-{host}-19441"))), "{calls}");
        }
    }

    #[test]
    fn scheduler_error_drains_launches_before_lock_drop() {
        let root = tempfile::tempdir().unwrap();
        let calls = root.path().join("calls.log");
        let config = root.path().join("base.config");
        std::fs::write(&config, "INSTANCE=scheduler-error\nSPARK_COUNT=0\n").unwrap();
        let log = root.path().join("entry.log");
        let inflight = Arc::new(Inflight { tools: fake_tools(root.path(), &calls), ..Inflight::default() });
        struct Release(PathBuf);
        impl Drop for Release {
            fn drop(&mut self) {
                writeln!(File::options().append(true).open(&self.0).unwrap(), "release").unwrap();
            }
        }
        let result = (|| -> Result<()> {
            let _locks = Release(calls.clone());
            let _cleanup = ServingCleanup(inflight.clone());
            inflight.launch("error", &mut Command::new("sleep").arg("30"), &config, &log, None)?;
            bail!("scheduler failed");
        })();
        assert!(result.is_err());
        let calls = std::fs::read_to_string(&calls).unwrap();
        assert!(calls.split("release").next().unwrap().contains("docker rm -f cuteafd-coordinator-scheduler-error"), "{calls}");
        assert!(inflight.launches.lock().unwrap().is_empty());
        assert!(inflight.cancelled().is_some());
    }

    #[test]
    fn unconfirmed_teardown_retains_ownership_and_blocks_next_launch() {
        let root = tempfile::tempdir().unwrap();
        let calls = root.path().join("calls.log");
        let config_path = root.path().join("base.config");
        std::fs::write(&config_path, "INSTANCE=unconfirmed\nSPARK_COUNT=1\nSPARK_0_HOST=kiwi\n").unwrap();
        let config = read_config(&config_path).unwrap();
        let tools = fake_tools(root.path(), &calls);
        // Emulate an unreachable Spark; the local coordinator still cleans up.
        std::fs::write(&tools.ssh, "#!/bin/sh\nexit 255\n").unwrap();
        let inflight = Arc::new(Inflight { tools, ..Inflight::default() });
        let log_path = root.path().join("entry.log");
        let mut log = File::create(&log_path).unwrap();
        inflight.launch("failed", &mut Command::new("true"), &config_path, &log_path, None).unwrap();
        let error = teardown("failed", &config, &mut log, &inflight.tools, true).unwrap_err().to_string();
        assert!(error.contains("kiwi") && error.contains("cuteafd-spark-expert-kiwi-19441"), "{error}");
        let marker = cleanup_marker(&config, &inflight.tools.instances);
        assert!(marker.exists());
        assert!(check_cleanup_markers(&inflight.tools, &launch_hosts(&config, None)).unwrap_err().to_string().contains("kiwi"));
        // The bounded retry cannot silently unregister a still-unconfirmed host.
        assert!(inflight.cancel_all().is_empty());
        assert!(inflight.launches.lock().unwrap().contains_key("failed"));
        assert!(marker.exists());
        let attempted = std::fs::read_to_string(&calls).unwrap();
        drop(ServingCleanup(inflight.clone()));
        assert_eq!(std::fs::read_to_string(&calls).unwrap(), attempted, "scope exit must not restart the cancellation budget");
        // Once cleanup can confirm absence, it clears the marker and ownership.
        std::fs::write(&inflight.tools.ssh, "#!/bin/sh\nexit 0\n").unwrap();
        inflight.cancel_all();
        assert!(inflight.launches.lock().unwrap().is_empty());
        assert!(!marker.exists());
        check_cleanup_markers(&inflight.tools, &launch_hosts(&config, None)).unwrap();
    }

    #[test]
    fn timed_out_coordinator_removal_is_marked_unconfirmed() {
        let root = tempfile::tempdir().unwrap();
        let tools = fake_tools(root.path(), &root.path().join("calls.log"));
        // timeout(1)'s status, including failed verification: never treat its
        // empty stdout as evidence of absence.
        std::fs::write(&tools.docker, "#!/bin/sh\nexit 124\n").unwrap();
        let config = HashMap::from([("INSTANCE".into(), "timed-out".into())]);
        let mut log = File::create(root.path().join("entry.log")).unwrap();
        let error = teardown("timeout", &config, &mut log, &tools, true).unwrap_err().to_string();
        assert!(error.contains("raptor") && error.contains("cuteafd-coordinator-timed-out"), "{error}");
        let marker = cleanup_marker(&config, &tools.instances);
        assert!(std::fs::read_to_string(marker).unwrap().contains("raptor"));
    }

    /// A docker whose `rm` times out (124) and whose `ps` lists the container
    /// until `present_until` polls have happened.
    fn slow_docker(tools: &Tools, dir: &Path, present_polls: usize) {
        let counter = dir.join("ps-count");
        std::fs::write(&tools.docker, format!(
            "#!/bin/sh\ncase \"$1\" in\n rm) exit 124;;\n ps) n=$(cat '{c}' 2>/dev/null || echo 0); echo $((n+1)) >'{c}'; [ \"$n\" -lt {p} ] && echo abc123; exit 0;;\nesac\nexit 0\n",
            c = counter.display(), p = present_polls)).unwrap();
    }

    #[test]
    fn slow_coordinator_removal_that_finishes_leaves_no_marker() {
        let root = tempfile::tempdir().unwrap();
        let mut tools = fake_tools(root.path(), &root.path().join("calls.log"));
        tools.absence_window = Duration::from_secs(5);
        slow_docker(&tools, root.path(), 2);
        let config = HashMap::from([("INSTANCE".into(), "slow-rm".into())]);
        let mut log = File::create(root.path().join("entry.log")).unwrap();
        teardown("slow", &config, &mut log, &tools, true).unwrap();
        assert!(!cleanup_marker(&config, &tools.instances).exists());
    }

    #[test]
    fn worker_logs_retry_empty_or_interrupted_transfer_without_duplicate_records() {
        for first in ["exit 0", "exit 255", "spawn-error", "echo partial; exit 255"] {
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("entry.kiwi.log");
            let calls = std::cell::Cell::new(0);
            collect_worker_log(&path, None, || {
                let mut cmd = Command::new("sh");
                let call = calls.get();
                calls.set(call + 1);
                if call == 0 && first == "spawn-error" {
                    return Command::new(root.path().join("missing-ssh"));
                }
                cmd.args(["-c", if call == 0 { first } else { "echo complete >&2" }]);
                cmd
            }).unwrap();
            assert_eq!(calls.get(), 2);
            collect_worker_log(&path, None, || panic!("recaptured after successful teardown")).unwrap();
            let partial = path.with_extension("log.partial-1");
            if first.starts_with("echo") {
                assert_eq!(std::fs::read_to_string(partial).unwrap(), "partial\n");
            } else {
                assert!(!partial.exists());
            }
            assert_eq!(std::fs::read_to_string(path).unwrap(), "complete\n");
        }
    }

    #[test]
    fn worker_log_rotation_archives_stale_evidence_after_failed_runs() {
        let root = tempfile::tempdir().unwrap();
        let config = HashMap::from([("SPARK_COUNT".into(), "1".into()), ("SPARK_0_HOST".into(), "kiwi".into())]);
        let base = root.path().join("entry.log");
        let path = base.with_extension("kiwi.log");
        std::fs::write(path.with_extension("log.previous"), "old complete").unwrap();
        for message in ["interrupted transfer", "container gone"] {
            collect_worker_log(&path, None, || {
                let mut cmd = Command::new("sh");
                cmd.args(["-c", r#"echo "$1"; exit 1"#, "sh", message]);
                cmd
            }).unwrap_err();
            for attempt in 1..=2 {
                let partial = path.with_extension(format!("log.partial-{attempt}"));
                assert_eq!(std::fs::read_to_string(partial).unwrap(), "interrupted transfer\n");
            }
        }
        rotate_worker_logs(&base, &config).unwrap();
        let mut contents = root.path().read_dir().unwrap().map(|entry| {
            let entry = entry.unwrap();
            assert!(entry.file_name().to_string_lossy().contains(".log.archive-"));
            std::fs::read_to_string(entry.path()).unwrap()
        }).collect::<Vec<_>>();
        contents.sort();
        assert_eq!(contents, ["container gone\n", "container gone\n", "interrupted transfer\n",
            "interrupted transfer\n", "old complete"]);
    }

    #[test]
    fn worker_log_retry_reserves_time_for_removal() {
        let root = tempfile::tempdir().unwrap();
        let calls = std::cell::Cell::new(0);
        let deadline = Instant::now() + Duration::from_secs(STOP_S + RM_S);
        let error = collect_worker_log(&root.path().join("worker.log"), Some(deadline), || {
            calls.set(calls.get() + 1);
            Command::new("false")
        }).unwrap_err();
        assert_eq!(calls.get(), 1);
        assert!(error.to_string().contains("0 bytes"));
    }

    #[test]
    fn worker_log_failure_is_reported_without_blocking_removal() {
        let root = tempfile::tempdir().unwrap();
        let calls = root.path().join("calls.log");
        let tools = fake_tools(root.path(), &calls);
        let config = HashMap::from([("SPARK_COUNT".into(), "1".into()), ("SPARK_0_HOST".into(), "kiwi".into())]);
        let path = root.path().join("entry.log");
        let mut log = File::create(&path).unwrap();
        let worker = path.with_extension("kiwi.log");
        std::fs::write(&worker, "old record").unwrap();
        rotate_worker_logs(&path, &config).unwrap();
        teardown("empty-worker", &config, &mut log, &tools, true).unwrap();
        assert!(!worker.exists());
        assert_eq!(std::fs::read_to_string(worker.with_extension("log.previous")).unwrap(), "old record");
        let trace = std::fs::read_to_string(calls).unwrap();
        assert_eq!(trace.matches("docker logs cuteafd-spark-expert-kiwi").count(), 2);
        assert!(trace.contains("docker rm -f"));
        assert!(std::fs::read_to_string(path).unwrap().contains("worker log unavailable for kiwi"));
        assert!(!cleanup_marker(&config, &tools.instances).exists());
    }

    #[test]
    fn slow_worker_removal_that_finishes_leaves_no_marker() {
        let root = tempfile::tempdir().unwrap();
        let mut tools = fake_tools(root.path(), &root.path().join("calls.log"));
        tools.absence_window = Duration::from_secs(5);
        let counter = root.path().join("worker-ps-count");
        std::fs::write(&tools.ssh, format!(
            "#!/bin/sh\ncase \"$*\" in\n *'ids='*) exit 124;;\n *'docker ps -aq --filter'*) n=$(cat '{c}' 2>/dev/null || echo 0); echo $((n+1)) >'{c}'; [ \"$n\" -lt 2 ] && echo abc123;;\nesac\nexit 0\n",
            c = counter.display())).unwrap();
        let config = HashMap::from([("INSTANCE".into(), "slow-worker".into()),
            ("SPARK_COUNT".into(), "1".into()), ("SPARK_0_HOST".into(), "kiwi".into())]);
        let mut log = File::create(root.path().join("entry.log")).unwrap();
        teardown("slow-worker", &config, &mut log, &tools, false).unwrap();
        assert_eq!(std::fs::read_to_string(counter).unwrap().trim(), "3");
        assert!(!cleanup_marker(&config, &tools.instances).exists());
    }

    #[test]
    fn cancellation_absence_poll_keeps_the_shared_deadline() {
        let root = tempfile::tempdir().unwrap();
        let mut tools = fake_tools(root.path(), &root.path().join("calls.log"));
        tools.absence_window = Duration::from_secs(ABSENT_POLL_S);
        tools.poll_interval = Duration::from_millis(20);
        slow_docker(&tools, root.path(), 1_000_000);
        let config = HashMap::from([("INSTANCE".into(), "cancel-slow".into())]);
        let mut log = File::create(root.path().join("entry.log")).unwrap();
        let started = Instant::now();
        // Model the end of cancel_all's shared 60 s budget: even the normal 60 s
        // absence window must not restart the remaining cancellation deadline.
        assert!(teardown_until("cancel-slow", &config, &mut log, &tools,
            Some(started + Duration::from_millis(150))).is_err());
        // Far inside the 60 s window a restarted poll would take; the slack
        // past the 150 ms deadline only absorbs descheduling under load.
        assert!(started.elapsed() < Duration::from_secs(20));
        assert!(started.elapsed() < Duration::from_secs(CANCEL_TEARDOWN_S));
    }

    #[test]
    fn hung_absence_check_cannot_overrun_the_cancellation_deadline() {
        let root = tempfile::tempdir().unwrap();
        let tools = fake_tools(root.path(), &root.path().join("calls.log"));
        std::fs::write(&tools.docker, "#!/bin/sh\nexec sleep 30\n").unwrap();
        let started = Instant::now();
        let absent = wait_container_absent("raptor", "hung", &tools,
            Some(started + Duration::from_millis(250)));
        assert!(!is_absent(&absent));
        // Well short of the hung 30 s check; slack is for descheduling.
        assert!(started.elapsed() < Duration::from_secs(10));
    }

    #[test]
    fn marker_rewritten_during_a_successful_teardown_is_kept() {
        // #692: a concurrent teardown of the same instance rewrites the marker (here: while this
        // one verifies its coordinator absent). This teardown succeeds, but its verdicts predate
        // that generation, so the fresh failure survives for the next launch preflight.
        let root = tempfile::tempdir().unwrap();
        let tools = fake_tools(root.path(), &root.path().join("calls.log"));
        let config = HashMap::from([("INSTANCE".into(), "rewritten".into())]);
        let marker = cleanup_marker(&config, &tools.instances);
        std::fs::create_dir_all(marker.parent().unwrap()).unwrap();
        let fresh = serde_json::json!([{"host": "kiwi", "container": "cuteafd-spark-expert-kiwi-19441"}]);
        write_marker_atomic(&marker, fresh.as_array().unwrap()).unwrap();
        let staged = root.path().join("fresh.json");
        std::fs::write(&staged, serde_json::to_vec(&fresh).unwrap()).unwrap();
        std::fs::write(&tools.docker, format!(
            "#!/bin/sh\ncase \"$1\" in\n ps) cp '{s}' '{m}.tmp' && mv '{m}.tmp' '{m}';;\nesac\nexit 0\n",
            s = staged.display(), m = marker.display())).unwrap();
        let mut log = File::create(root.path().join("entry.log")).unwrap();
        teardown("rewritten", &config, &mut log, &tools, false).unwrap();
        let kept: Vec<Value> = serde_json::from_slice(&std::fs::read(&marker).unwrap()).unwrap();
        assert_eq!(Value::from(kept), fresh);
        // The generation this teardown saw is cleared as before.
        std::fs::write(&tools.docker, "#!/bin/sh\nexit 0\n").unwrap();
        teardown("rewritten", &config, &mut log, &tools, false).unwrap();
        assert!(!marker.exists());
    }

    fn write_marker(tools: &Tools, entries: Value) -> PathBuf {
        let marker = tools.instances.join("stale").join("unconfirmed-containers.json");
        std::fs::create_dir_all(marker.parent().unwrap()).unwrap();
        std::fs::write(&marker, serde_json::to_vec(&entries).unwrap()).unwrap();
        marker
    }

    #[test]
    fn stale_marker_with_absent_containers_is_cleared() {
        let root = tempfile::tempdir().unwrap();
        let tools = fake_tools(root.path(), &root.path().join("calls.log"));
        let marker = write_marker(&tools, serde_json::json!([
            {"host": "raptor", "container": "cuteafd-coordinator-stale"},
            {"host": "kiwi", "container": "cuteafd-spark-expert-kiwi-19441"}]));
        check_cleanup_markers(&tools, &hosts(&["raptor", "kiwi"])).unwrap();
        assert!(!marker.exists());
    }

    #[test]
    fn mixed_marker_prunes_absent_entries_but_keeps_unverified_workers() {
        let root = tempfile::tempdir().unwrap();
        let tools = fake_tools(root.path(), &root.path().join("calls.log"));
        std::fs::write(&tools.ssh, "#!/bin/sh\nexit 255\n").unwrap();
        let worker = serde_json::json!({"host": "kiwi", "container": "cuteafd-spark-expert-kiwi-19441"});
        let marker = write_marker(&tools, serde_json::json!([
            {"host": "raptor", "container": "cuteafd-coordinator-stale"}, worker]));
        assert!(check_cleanup_markers(&tools, &hosts(&["raptor", "kiwi"])).is_err());
        let remaining: Vec<Value> = serde_json::from_slice(&std::fs::read(&marker).unwrap()).unwrap();
        assert_eq!(remaining, vec![worker]);
    }

    #[test]
    fn marker_with_present_container_or_failed_verification_still_refuses() {
        let root = tempfile::tempdir().unwrap();
        let tools = fake_tools(root.path(), &root.path().join("calls.log"));
        let marker = write_marker(&tools, serde_json::json!([{"host": "raptor", "container": "cuteafd-coordinator-stale"}]));
        std::fs::write(&tools.docker, "#!/bin/sh\necho abc123\n").unwrap();
        assert!(check_cleanup_markers(&tools, &hosts(&["raptor"])).unwrap_err().to_string().contains("refusing launch"));
        assert!(marker.exists());
        // Failed verification (ssh unreachable) is not evidence of absence.
        let marker = write_marker(&tools, serde_json::json!([{"host": "kiwi", "container": "cuteafd-spark-expert-kiwi-19441"}]));
        std::fs::write(&tools.ssh, "#!/bin/sh\nexit 255\n").unwrap();
        assert!(check_cleanup_markers(&tools, &hosts(&["raptor", "kiwi"])).is_err());
        assert!(marker.exists());
        // A reachable Spark that still lists the container keeps the refusal.
        std::fs::write(&tools.ssh, "#!/bin/sh\necho abc123\n").unwrap();
        assert!(check_cleanup_markers(&tools, &hosts(&["raptor", "kiwi"])).is_err());
        assert!(marker.exists());
    }

    fn hosts(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|name| name.to_string()).collect()
    }

    fn config_of(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs.iter().map(|(key, value)| (key.to_string(), value.to_string())).collect()
    }

    #[test]
    fn launch_hosts_follow_the_launchers_spark_selection() {
        let pool = [("SPARK_0_HOST", "ostrich"), ("SPARK_1_HOST", "dodo"), ("SPARK_2_HOST", "emu")];
        let with = |extra: &[(&str, &str)]| launch_hosts(&config_of(&[&pool[..], extra].concat()), None);
        assert_eq!(with(&[]), hosts(&["raptor", "ostrich", "dodo", "emu"]));
        assert_eq!(with(&[("SPARK_COUNT", "0")]), hosts(&["raptor"]));
        assert_eq!(with(&[("SPARK_COUNT", "1")]), hosts(&["raptor", "ostrich"]));
        assert_eq!(with(&[("EXPERT_BACKEND", "local")]), hosts(&["raptor"]));
        assert_eq!(with(&[("SPARK_HOSTS", "emu,kiwi"), ("SPARK_COUNT", "2")]), hosts(&["raptor", "emu", "kiwi"]));
        assert_eq!(launch_hosts(&config_of(&pool), Some("lfm3")), hosts(&["raptor"]));
    }

    #[test]
    fn unconfirmed_container_on_an_unused_host_does_not_block_other_launches() {
        let root = tempfile::tempdir().unwrap();
        let tools = fake_tools(root.path(), &root.path().join("calls.log"));
        // dodo is down: its container can be neither removed nor checked.
        std::fs::write(&tools.ssh, "#!/bin/sh\nexit 255\n").unwrap();
        let worker = serde_json::json!({"host": "dodo", "container": "cuteafd-spark-expert-dodo-24530"});
        let marker = write_marker(&tools, serde_json::json!([worker.clone()]));
        let pool = [("SPARK_0_HOST", "ostrich"), ("SPARK_1_HOST", "dodo")];
        // A 1-RTX card (no Sparks) and a card on ostrich alone launch.
        let rtx_only = launch_hosts(&config_of(&[&pool[..], &[("SPARK_COUNT", "0"), ("EXPERT_BACKEND", "local")]].concat()), None);
        check_cleanup_markers(&tools, &rtx_only).unwrap();
        check_cleanup_markers(&tools, &launch_hosts(&config_of(&[&pool[..], &[("SPARK_COUNT", "1")]].concat()), None)).unwrap();
        assert!(marker.exists(), "an unverified entry is kept for the launches that use its host");
        // A card that may use dodo is refused, naming the instance, host and container.
        let error = check_cleanup_markers(&tools, &launch_hosts(&config_of(&pool), None)).unwrap_err().to_string();
        assert!(error.contains("instance stale") && error.contains("host dodo")
            && error.contains("cuteafd-spark-expert-dodo-24530"), "{error}");
        // A teardown that rewrote the marker after the probe keeps its entries:
        // verdicts apply only to the generation they were probed against.
        std::fs::write(&tools.ssh, "#!/bin/sh\nexit 0\n").unwrap();
        let absent = BTreeSet::from([("dodo".to_string(), "cuteafd-spark-expert-dodo-24530".to_string())]);
        let probed = marker_generation(&marker);
        write_marker_atomic(&marker, &[worker.clone()]).unwrap();
        assert_eq!(prune_marker(&marker, &absent, probed).unwrap().unwrap(), vec![worker.clone()]);
        assert!(marker.exists());
        // dodo is back and the container is gone: the next launch clears the marker.
        std::fs::write(&tools.ssh, "#!/bin/sh\nexit 0\n").unwrap();
        check_cleanup_markers(&tools, &rtx_only).unwrap();
        assert!(!marker.exists());
    }

    #[test]
    fn cancel_all_kills_hook_groups_and_runs_their_cleanup() {
        let root = tempfile::tempdir().unwrap();
        let log = root.path().join("hook.log");
        let cleaned = root.path().join("cleaned");
        let hook = Hook { argv: vec!["sleep".into(), "30".into()], timeout_s: 60, required: false,
            cleanup: Some(vec!["touch".into(), cleaned.display().to_string()]), finish_timeout_s: None };
        let inflight = Arc::new(Inflight::default());
        let mut child = HookChild::spawn(&hook, "http://127.0.0.1", &log, &log, "observer", &inflight).unwrap();
        inflight.cancel(signal_hook::consts::SIGTERM);
        let started = Instant::now();
        assert!(inflight.cancel_all().is_empty());
        assert!(cleaned.exists());
        assert!(child.wait().is_err(), "the hook was killed");
        assert!(started.elapsed() < Duration::from_secs(10));
        drop(child);
        assert!(inflight.hooks.lock().unwrap().is_empty());
    }

    #[test]
    fn window_merges_round_trips_and_absent_keeps_legacy_shape() {
        let hook = |cmd: &str| Hook { argv: vec![cmd.into()], timeout_s: 60, required: true, cleanup: None, finish_timeout_s: None };
        let window = Window { open: hook("open"), close: hook("close") };
        let defaults = Entry { window: Some(window.clone()), ..Entry::default() };
        let merged = Entry { name: "a".into(), ..Entry::default() }.merged(&defaults);
        assert_eq!(merged.window, Some(window.clone()));
        let value = serde_json::to_value(&merged).unwrap();
        assert_eq!(value["window"]["open"]["argv"][0], "open");
        let back: Entry = serde_json::from_value(value).unwrap();
        assert_eq!(back.window, Some(window));
        assert_ne!(back.key(), Entry { name: "a".into(), ..Entry::default() }.key());
        assert!(serde_json::to_value(Entry::default()).unwrap().get("window").is_none());
    }

    #[test]
    fn failed_prelaunch_hook_never_starts_launcher() {
        let root = tempfile::tempdir().unwrap();
        let configs = root.path().join("configs");
        let logs = root.path().join("logs");
        std::fs::create_dir_all(&configs).unwrap();
        std::fs::create_dir_all(&logs).unwrap();
        let config = root.path().join("base.config");
        std::fs::write(&config, "SPARK_COUNT=0\nINSTANCE=smoke-prelaunch-negative-test\n").unwrap();
        let e = Entry { name: "cold".into(), config: Some(config.display().to_string()),
            prelaunch: Some(Hook { argv: vec!["false".into()], timeout_s: 2, required: true,
                cleanup: None, finish_timeout_s: None }), ..Entry::default() };
        // No run.sh exists: the hook failure must precede any spawn attempt. Fake tools keep
        // the cleanup-marker check off the host's real instances directory.
        let inflight = Arc::new(Inflight { tools: fake_tools(root.path(), &root.path().join("calls.log")), ..Inflight::default() });
        let outcome = run_entry(&e, root.path(), root.path(), &configs, &logs, "smoke", "test", false, &inflight, None);
        assert_eq!(outcome.status, "failed");
        assert!(outcome.error.unwrap().contains("prelaunch hook failed before launcher"));
        assert!(outcome.launch_s.is_none());
        assert!(outcome.hooks.unwrap()["prelaunch"].contains("exited"));
        assert!(!std::fs::read_to_string(logs.join("cold.log")).unwrap().contains("teardown"));
    }

    #[test]
    fn hooks_are_bounded_and_fail_clearly() {
        let root = std::env::temp_dir().join(format!("cuteafd-smoke-hook-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let log = root.join("test.log");
        let hook = Hook { argv: vec!["false".into()], timeout_s: 2, required: false, cleanup: None, finish_timeout_s: None };
        let inflight = Arc::new(Inflight::default());
        let mut child = HookChild::spawn(&hook, "http://127.0.0.1", &log, &log, "precheck", &inflight).unwrap();
        assert!(child.wait().unwrap_err().to_string().contains("exited"));
        drop(child);
        let hook = Hook { argv: vec!["sleep".into(), "20".into()], timeout_s: 1, required: false, cleanup: None, finish_timeout_s: None };
        let mut child = HookChild::spawn(&hook, "http://127.0.0.1", &log, &log, "observer", &inflight).unwrap();
        assert!(child.deadline <= Instant::now() + Duration::from_secs(2));
        child.deadline = Instant::now() + Duration::from_millis(120);
        let started = Instant::now();
        assert!(child.wait().is_err());
        drop(child);
        // Well short of the 20 s hook; slack is for descheduling.
        assert!(started.elapsed() < Duration::from_secs(10));
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn observer_finish_grace_is_configurable_but_cannot_extend_total_deadline() {
        let root = std::env::temp_dir().join(format!("cuteafd-smoke-finish-hook-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let log = root.join("test.log");
        let mut hook: Hook = serde_json::from_value(serde_json::json!({
            "argv": ["sleep", "20"], "timeout_s": 30, "finish_timeout_s": 300
        })).unwrap();
        let inflight = Arc::new(Inflight::default());
        let mut child = HookChild::spawn(&hook, "http://127.0.0.1", &log, &log, "observer", &inflight).unwrap();
        assert_eq!(child.finish_timeout, Duration::from_secs(300));
        child.deadline = Instant::now() + Duration::from_millis(100);
        let total_deadline = child.deadline;
        assert!(child.finish().unwrap_err().to_string().contains("timed out"));
        assert_eq!(child.deadline, total_deadline);
        assert!(child.stop.exists());
        drop(child);
        for invalid in [0, 7201] {
            hook.finish_timeout_s = Some(invalid);
            assert!(HookChild::spawn(&hook, "http://127.0.0.1", &log, &log, "observer", &inflight).is_err());
        }
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn disjoint_hardware_runs_together() {
        let base = HashMap::new();
        let a = entry("a", &[0], &["ostrich", "dodo", "emu", "kiwi"], 8000);
        let b = entry("b", &[1], &["rhea", "moa"], 8001);
        let c = entry("c", &[1], &[], 8000);
        assert!(disjoint(&a, &b, &base));
        assert!(!disjoint(&a, &c, &base), "same port");
        assert!(!disjoint(&b, &entry("d", &[1], &[], 8002), &base), "same GPU");
        let v41 = Entry { family: Some("deepseek_v41".into()), ..entry("v", &[1], &[], 8009) };
        assert!(!disjoint(&a, &v41, &base), "V4.1 runs alone");
        assert_eq!(locks_for(&a), vec!["sparks.lock", "gpu0.lock"]);
        assert_eq!(locks_for(&b), vec!["gpu1.lock", "rhea.lock", "moa.lock"]);
        assert!(!locks_for(&a).iter().any(|lock| locks_for(&b).contains(lock)));
        assert!(!a.sparks.as_ref().unwrap().iter().any(|host| b.sparks.as_ref().unwrap().contains(host)));
        assert_eq!(locks_for(&entry("max", &[0, 1], &["ostrich", "rhea", "moa"], 8003)),
            vec!["sparks.lock", "gpu0.lock", "gpu1.lock", "rhea.lock", "moa.lock"]);
        assert_eq!(locks_for(&c), vec!["gpu1.lock"]);
    }

    #[test]
    fn locks_follow_the_resolved_layout_not_exclusive() {
        for gpus in [vec![0], vec![1], vec![0, 1]] {
            for hosts in [vec![], vec!["ostrich", "dodo", "emu", "kiwi"], vec!["rhea"], vec!["moa"], vec!["rhea", "moa"], vec!["ostrich", "rhea"]] {
                for exclusive in [None, Some(false), Some(true)] {
                    let mut e = entry("test", &gpus, &hosts, 8000);
                    e.exclusive = exclusive;
                    // exclusivity never widens (nor narrows) the lock set
                    assert_eq!(locks_for(&e), locks_for(&{ let mut plain = e.clone(); plain.exclusive = None; plain }));
                    let pool = hosts.iter().any(|h| matches!(*h, "ostrich" | "dodo" | "emu" | "kiwi"));
                    assert_eq!(locks_for(&e).contains(&"sparks.lock"), pool, "{gpus:?} {hosts:?}");
                    assert_eq!(locks_for(&e).contains(&"gpu0.lock"), gpus.contains(&0), "{gpus:?} {hosts:?}");
                    assert_eq!(locks_for(&e).contains(&"gpu1.lock"), gpus.contains(&1), "{gpus:?} {hosts:?}");
                    for host in ["rhea", "moa"] {
                        let lock = if host == "rhea" { "rhea.lock" } else { "moa.lock" };
                        assert_eq!(locks_for(&e).contains(&lock), hosts.contains(&host), "{gpus:?} {hosts:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn lock_cases_match_the_shared_parity_fixture() {
        // scripts/tests/test_wip_cards.py reads the same table for wip_cards.serving_locks.
        let fixture: serde_json::Value = serde_json::from_str(include_str!("../tests/fixtures/serving-locks.json")).unwrap();
        for case in fixture["cases"].as_array().unwrap() {
            let e = Entry {
                name: case["name"].as_str().unwrap().into(),
                family: case["family"].as_str().map(str::to_string),
                gpus: Some(case["gpus"].as_array().unwrap().iter().map(|g| g.as_u64().unwrap() as u32).collect()),
                sparks: Some(case["sparks"].as_array().unwrap().iter().map(|h| h.as_str().unwrap().to_string()).collect()),
                exclusive: case["exclusive"].as_bool(),
                ..Entry::default()
            };
            let expected: Vec<String> = case["locks"].as_array().unwrap().iter().map(|l| l.as_str().unwrap().to_string()).collect();
            assert_eq!(locks_for(&e), expected, "{}", case["name"]);
            // A run's print-lock set is the union, in canonical order.
            assert_eq!(run_locks(std::slice::from_ref(&e)), expected, "{}", case["name"]);
            let names: Vec<&str> = expected.iter().map(|l| l.trim_end_matches(".lock")).collect();
            assert_eq!(print_locks_line(std::slice::from_ref(&e)), names.join(","), "{}", case["name"]);
        }
    }

    #[test]
    fn a_nested_hold_must_cover_the_whole_lock_set() {
        let entries = vec![entry("v41", &[0], &["ostrich", "dodo", "emu"], 8000)];
        let held = |names: &[&str]| names.iter().map(|n| format!("{n}.lock")).collect::<Vec<_>>();
        assert!(uncovered_locks(&entries, &held(&["sparks", "gpu0"])).is_empty());
        assert!(uncovered_locks(&entries, &held(&["sparks", "gpu0", "gpu1"])).is_empty());
        // A hold covering only part of the inner set is never queued.
        assert_eq!(uncovered_locks(&entries, &held(&["sparks"])), vec!["gpu0.lock"]);
        assert_eq!(uncovered_locks(&entries, &held(&["gpu0"])), vec!["sparks.lock"]);
        let max = vec![entry("max", &[0, 1], &["ostrich", "rhea", "moa"], 8001)];
        assert_eq!(uncovered_locks(&max, &held(&["sparks", "gpu0"])).len(), 3);
        assert!(uncovered_locks(&max, &held(&["sparks", "gpu0", "gpu1", "rhea", "moa"])).is_empty());
        // Concrete Spark locks matching requested hosts are accepted without literal "sparks".
        assert!(uncovered_locks(&entries, &held(&["ostrich", "dodo", "emu", "gpu0"])).is_empty());
        assert!(uncovered_locks(&max, &held(&["ostrich", "rhea", "moa", "gpu0", "gpu1"])).is_empty());
        // Insufficient partial concrete grants MUST fail closed (never infer full 4-Spark ownership).
        assert_eq!(uncovered_locks(&entries, &held(&["ostrich", "dodo", "gpu0"])), vec!["emu.lock"]);
        let four = vec![entry("four", &[0], &["ostrich", "dodo", "emu", "kiwi"], 8002)];
        assert_eq!(uncovered_locks(&four, &held(&["ostrich", "dodo", "emu", "gpu0"])), vec!["kiwi.lock"]);
        assert!(uncovered_locks(&four, &held(&["ostrich", "dodo", "emu", "kiwi", "gpu0"])).is_empty());
        // Locks::take_for_entry_in honors concrete parent grants and rejects partial grants without spawning peerswarm.
        let dir = tempfile::tempdir().unwrap();
        let mut locks = Locks::default();
        assert!(locks.take_for_entry_in(&entries[0], false, 0, &|| None, None, dir.path(),
            &held(&["ostrich", "dodo", "emu", "gpu0"])).unwrap());
        let err = locks.take_for_entry_in(&entries[0], false, 0, &|| None, None, dir.path(),
            &held(&["ostrich", "dodo", "gpu0"])).unwrap_err();
        assert!(err.to_string().contains("emu.lock"), "{err:#}");
        // worker_hosts honors SPARK_HOSTS alongside indexed SPARK_i_HOST keys and respects managed lease isolation.
        let sh_cfg = HashMap::from([("SPARK_HOSTS".into(), "emu,kiwi".into()), ("SPARK_COUNT".into(), "2".into())]);
        assert_eq!(worker_hosts_with_lease(&sh_cfg, None), vec!["emu".to_string(), "kiwi".to_string()]);
        let default_cfg = HashMap::from([
            ("SPARK_COUNT".into(), "2".into()),
            ("SPARK_0_HOST".into(), "ostrich".into()),
            ("SPARK_1_HOST".into(), "dodo".into()),
        ]);
        // GPU-only managed lease -> ZERO remote Spark hosts even if config names SPARK_0..1_HOST.
        assert!(worker_hosts_with_lease(&default_cfg, Some(&[])).is_empty());
        // Split-Spark managed lease (emu,kiwi) -> tears down ONLY emu,kiwi (never unleased ostrich,dodo!).
        assert_eq!(
            worker_hosts_with_lease(&default_cfg, Some(&["emu".into(), "kiwi".into()])),
            vec!["emu".to_string(), "kiwi".to_string()]
        );
        // launch_hosts_with_lease mirrors launcher lease substitution while keeping raptor & superset semantics.
        assert_eq!(
            launch_hosts_with_lease(&default_cfg, Some("glm5_flash"), Some(&["emu".into(), "kiwi".into()])),
            BTreeSet::from(["raptor".to_string(), "emu".to_string(), "kiwi".to_string()])
        );
        assert_eq!(
            launch_hosts_with_lease(&default_cfg, Some("glm5_flash"), Some(&[])),
            BTreeSet::from(["raptor".to_string()])
        );
        // locks_for / run_locks include kakapo and cassowary plus their -gpu companions in canonical SERVING_LOCK_ORDER.
        let seed_entry = entry("seed", &[0], &["kakapo", "cassowary"], 8004);
        assert_eq!(locks_for(&seed_entry), vec!["gpu0.lock", "kakapo.lock", "cassowary.lock", "kakapo-gpu.lock", "cassowary-gpu.lock"]);
        assert_eq!(run_locks(std::slice::from_ref(&seed_entry)), vec!["gpu0.lock", "kakapo.lock", "cassowary.lock", "kakapo-gpu.lock", "cassowary-gpu.lock"]);
        assert_eq!(uncovered_locks(std::slice::from_ref(&seed_entry), &held(&["gpu0", "kakapo", "cassowary"])), vec!["kakapo-gpu.lock", "cassowary-gpu.lock"]);
        // Unverified seed + -gpu lock names alone MUST fail closed (never assume all-slot exclusivity).
        assert_eq!(
            uncovered_locks(std::slice::from_ref(&seed_entry), &held(&["gpu0", "kakapo", "cassowary", "kakapo-gpu", "cassowary-gpu"])),
            vec!["kakapo(exclusive)", "cassowary(exclusive)"],
        );
        assert!(uncovered_locks_with_exclusive_seeds(
            std::slice::from_ref(&seed_entry),
            &held(&["gpu0", "kakapo", "cassowary", "kakapo-gpu", "cassowary-gpu"]),
            &["kakapo", "cassowary"],
        ).is_empty());
    }

    #[test]
    fn enclosing_seed_lease_requires_verified_all_slot_exclusivity() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("ws");
        std::fs::create_dir_all(&root).unwrap();
        let ps_bin = dir.path().join("fake-peerswarm");
        let ps = (ps_bin.clone(), root.clone());
        let seed_entry = entry("seed-serve", &[0], &["kakapo"], 8005);
        let parent: Vec<String> = ["gpu0", "kakapo", "kakapo-gpu"]
            .into_iter().map(|n| format!("{n}.lock")).collect();
        let my_pid = std::process::id();

        let write_stub = |body: &str| {
            std::fs::write(&ps_bin, body).unwrap();
            std::fs::set_permissions(&ps_bin, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        };

        // 1. 1/3 build-slot kakapo ([0]) + kakapo-gpu ([0]) enclosing lease MUST fail closed!
        let partial_json = serde_json::json!({
            "resources": [
                {"name": "kakapo", "capacity": 3, "holders": [{"seq": 42, "pid": my_pid, "slots": [0]}]},
                {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 42, "pid": my_pid, "slots": [0]}]},
            ]
        });
        write_stub(&format!("#!/bin/sh\nprintf '%s\\n' '{}'\n", partial_json));
        let mut locks = Locks::default();
        let err = locks.take_for_entry_with_ticket(
            &seed_entry, false, 0, &|| None, Some(&ps), dir.path(), &parent, Some(42),
        ).unwrap_err();
        assert!(err.to_string().contains("kakapo(exclusive)"), "{err:#}");
        let nested_err = check_nested_holds_with(
            std::slice::from_ref(&seed_entry), &parent, Some(&ps), Some(42),
        ).unwrap_err();
        assert!(nested_err.to_string().contains("kakapo(exclusive)"), "{nested_err:#}");
        assert!(nested_err.to_string().contains("--exclusive"), "{nested_err:#}");

        // 2. Unavailable, failing, malformed, incomplete, wrong-ticket, foreign-PID, or bad-slot status fails closed!
        let err_no_ps = locks.take_for_entry_with_ticket(
            &seed_entry, false, 0, &|| None, None, dir.path(), &parent, Some(42),
        ).unwrap_err();
        assert!(err_no_ps.to_string().contains("kakapo(exclusive)"), "{err_no_ps:#}");

        for bad_script in [
            "#!/bin/sh\nexit 1\n".to_string(),
            "#!/bin/sh\nexit 0\n".to_string(),
            "#!/bin/sh\necho '{not-json'\n".to_string(),
            format!("#!/bin/sh\nprintf '%s\\n' '{}'\n", serde_json::json!({
                "resources": [
                    {"name": "kakapo", "capacity": 3, "holders": [{"seq": 42, "pid": my_pid, "slots": [0, 1, 2]}]},
                ]
            })),
            format!("#!/bin/sh\nprintf '%s\\n' '{}'\n", serde_json::json!({
                "resources": [
                    {"name": "kakapo", "capacity": 3, "holders": [{"seq": 99, "pid": my_pid, "slots": [0, 1, 2]}]},
                    {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 99, "pid": my_pid, "slots": [0]}]},
                ]
            })),
            format!("#!/bin/sh\nprintf '%s\\n' '{}'\n", serde_json::json!({
                "resources": [
                    {"name": "kakapo", "capacity": 3, "holders": [{"seq": 42, "pid": 999_999_999, "slots": [0, 1, 2]}]},
                    {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 42, "pid": 999_999_999, "slots": [0]}]},
                ]
            })),
            format!("#!/bin/sh\nprintf '%s\\n' '{}'\n", serde_json::json!({
                "resources": [
                    {"name": "kakapo", "capacity": 3, "holders": [{"seq": 42, "pid": my_pid, "slots": [0, 1, 2]}]},
                    {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 42, "pid": my_pid, "slots": [99]}]},
                ]
            })),
            format!("#!/bin/sh\nprintf '%s\\n' '{}'\n", serde_json::json!({
                "resources": [
                    {"name": "kakapo", "capacity": 3, "holders": [{"seq": 42, "pid": my_pid, "slots": [0, 1, 2]}]},
                    {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 42, "pid": my_pid, "slots": [true]}]},
                ]
            })),
            format!("#!/bin/sh\nprintf '%s\\n' '{}'\n", serde_json::json!({
                "resources": [
                    {"name": "kakapo", "capacity": 3, "holders": [
                        {"seq": 42, "pid": my_pid, "slots": [0, 1]},
                        {"seq": 43, "pid": my_pid, "slots": [2]},
                    ]},
                    {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 42, "pid": my_pid, "slots": [0]}]},
                ]
            })),
        ] {
            write_stub(&bad_script);
            let err = locks.take_for_entry_with_ticket(
                &seed_entry, false, 0, &|| None, Some(&ps), dir.path(), &parent, Some(42),
            ).unwrap_err();
            assert!(err.to_string().contains("kakapo(exclusive)"), "{bad_script} -> {err:#}");
        }

        // 3. Full 3/3 kakapo ([0,1,2]) + kakapo-gpu ([0]) owned by our ticket & process lineage IS accepted!
        let full_json = serde_json::json!({
            "resources": [
                {"name": "kakapo", "capacity": 3, "holders": [{"seq": 42, "pid": my_pid, "slots": [2, 0, 1]}]},
                {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 42, "pid": my_pid, "slots": [0]}]},
            ]
        });
        write_stub(&format!("#!/bin/sh\nprintf '%s\\n' '{}'\n", full_json));
        // Missing ticket still fails closed even with valid status!
        assert!(locks.take_for_entry_with_ticket(
            &seed_entry, false, 0, &|| None, Some(&ps), dir.path(), &parent, None,
        ).is_err());
        // Matching ticket + full slots + valid lineage succeeds without acquiring a new hold!
        assert!(locks.take_for_entry_with_ticket(
            &seed_entry, false, 0, &|| None, Some(&ps), dir.path(), &parent, Some(42),
        ).unwrap());
        check_nested_holds_with(
            std::slice::from_ref(&seed_entry), &parent, Some(&ps), Some(42),
        ).unwrap();
    }

    #[test]
    fn inherited_seed_without_explicit_entry_sparks_fails_closed_across_launch_and_teardown() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("repo");
        let configs = dir.path().join("configs");
        let logs = dir.path().join("logs");
        let ws = dir.path().join("ws");
        std::fs::create_dir_all(&repo).unwrap();
        std::fs::create_dir_all(&configs).unwrap();
        std::fs::create_dir_all(&logs).unwrap();
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(ws.join("peerswarm.toml"), "[workspace]\n").unwrap();
        std::fs::write(
            repo.join("one-spark.config"),
            "ADDR=0.0.0.0:8000\nEXPERT_PORT=19441\nSPARK_COUNT=1\nSPARK_0_HOST=ostrich\n",
        ).unwrap();
        let run_ran = dir.path().join("run-sh-ran");
        std::fs::write(
            repo.join("run.sh"),
            format!("#!/bin/sh\necho ran > '{}'\nexit 1\n", run_ran.display()),
        ).unwrap();
        std::fs::set_permissions(repo.join("run.sh"), std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();

        let ps_bin = dir.path().join("fake-peerswarm");
        let ps = (ps_bin.clone(), ws.clone());
        let my_pid = std::process::id();
        let write_stub = |json: Value| {
            std::fs::write(&ps_bin, format!("#!/bin/sh\nprintf '%s\\n' '{}'\n", json)).unwrap();
            std::fs::set_permissions(&ps_bin, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        };

        // Entry with NO explicit entry.sparks and config SPARK_COUNT=1.
        let implicit_entry = Entry {
            name: "implicit-1spark".into(),
            family: Some("glm5_flash".into()),
            config: Some("one-spark.config".into()),
            gpus: Some(vec![0]),
            sparks: None,
            ..Entry::default()
        };
        let parent_seed: Vec<String> = ["gpu0", "kakapo", "kakapo-gpu"]
            .into_iter().map(|n| format!("{n}.lock")).collect();

        // 1. Partial 1/3 kakapo build slot + kakapo-gpu + inherited PEERSWARM_SPARK_HOSTS=kakapo.
        write_stub(serde_json::json!({
            "resources": [
                {"name": "kakapo", "capacity": 3, "holders": [{"seq": 42, "pid": my_pid, "slots": [0]}]},
                {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 42, "pid": my_pid, "slots": [0]}]},
            ]
        }));
        let partial_lease = LeaseEnv::from_env_inputs(
            "42",
            "gpu0,kakapo,kakapo-gpu",
            "",
            Some("kakapo"),
            Some("0"),
            Some("gpu0"),
            Some(&ps),
        ).unwrap();
        assert!(partial_lease.spark_hosts.is_empty(), "partial kakapo must be filtered out: {partial_lease:?}");
        assert!(partial_lease.verified_spark_hosts().is_empty());
        assert!(partial_lease.exclusive_seeds.is_empty());
        assert_eq!(partial_lease.rejected_seeds, vec!["kakapo".to_string()]);

        let cfg = effective_entry_config(&implicit_entry, Some(&repo));
        assert!(worker_hosts_with_lease(&cfg, Some(&partial_lease.verified_spark_hosts())).is_empty());
        assert_eq!(
            launch_hosts_with_lease(&cfg, implicit_entry.family.as_deref(), Some(&partial_lease.verified_spark_hosts())),
            BTreeSet::from(["raptor".to_string()])
        );

        let nested_err = check_nested_holds_full(
            std::slice::from_ref(&implicit_entry),
            Some(&repo),
            &parent_seed,
            Some(&ps),
            Some(42),
            Some(&partial_lease),
        ).unwrap_err();
        assert!(nested_err.to_string().contains("kakapo(exclusive)"), "{nested_err:#}");
        assert!(nested_err.to_string().contains("--exclusive"), "{nested_err:#}");

        let mut locks = Locks { ps: Some(ps.clone()), ..Locks::default() };
        let take_err = locks.take_for_entry_with_context(
            &implicit_entry,
            Some(&repo),
            false,
            0,
            &|| None,
            Some(&ps),
            dir.path(),
            &parent_seed,
            Some(42),
            Some(&partial_lease),
        ).unwrap_err();
        assert!(take_err.to_string().contains("kakapo(exclusive)"), "{take_err:#}");

        // run_entry fails closed before launching run.sh or touching kakapo (both filtered & raw unverified LeaseEnv).
        let calls = dir.path().join("partial-calls.log");
        let mut tools = fake_tools(dir.path(), &calls);
        tools.ps = Some(ps.clone());
        let inflight = Arc::new(Inflight { tools: tools.clone(), ..Inflight::default() });
        let outcome = run_entry(
            &implicit_entry, &repo, &repo, &configs, &logs, "smoke", "test", false, &inflight, Some(&partial_lease),
        );
        assert_eq!(outcome.status, "failed");
        assert!(outcome.error.as_deref().unwrap().contains("kakapo(exclusive)"), "{:?}", outcome.error);
        assert!(!run_ran.exists(), "run.sh must not spawn when SPARK_COUNT=1 cannot be met by verified hosts");
        assert!(!std::fs::read_to_string(&calls).unwrap_or_default().contains("ssh "));

        let raw_unverified_lease = LeaseEnv {
            ticket: Some(42),
            locks_held: vec!["gpu0".into(), "kakapo".into(), "kakapo-gpu".into()],
            spark_hosts: vec!["kakapo".into()],
            gpu_devices: vec![0],
            exclusive_seeds: vec![],
            rejected_seeds: vec![],
        };
        let raw_outcome = run_entry(
            &implicit_entry, &repo, &repo, &configs, &logs, "smoke", "test", false, &inflight, Some(&raw_unverified_lease),
        );
        assert_eq!(raw_outcome.status, "failed");
        assert!(raw_outcome.error.as_deref().unwrap().contains("kakapo(exclusive)"), "{:?}", raw_outcome.error);
        assert!(!run_ran.exists());

        // Teardown helper and Inflight::cancel_all fallback refuse unscoped SSH worker removal on unverified kakapo.
        let td_calls = dir.path().join("teardown-partial.log");
        let mut td_tools = fake_tools(dir.path(), &td_calls);
        td_tools.ps = Some(ps.clone());
        let td_log_path = logs.join("td-partial.log");
        let mut td_log = File::create(&td_log_path).unwrap();
        let td_cfg = HashMap::from([
            ("INSTANCE".into(), "ps-t42".into()),
            ("EXPERT_PORT".into(), "28400".into()),
            ("SPARK_COUNT".into(), "1".into()),
            ("SPARK_0_HOST".into(), "kakapo".into()),
        ]);
        teardown_with_lease("partial", &td_cfg, &mut td_log, &td_tools, true, Some(&partial_lease)).unwrap();
        teardown_with_lease("raw-unverified", &td_cfg, &mut td_log, &td_tools, true, Some(&raw_unverified_lease)).unwrap();
        // Cleanup fallback with lease_env=None on a config naming kakapo also refuses unscoped SSH!
        teardown_with_lease("fallback-none", &td_cfg, &mut td_log, &td_tools, true, None).unwrap();
        let td_trace = std::fs::read_to_string(&td_calls).unwrap();
        assert!(!td_trace.contains("ssh "), "unverified kakapo must never receive SSH teardown: {td_trace}");
        assert!(td_trace.contains("docker rm -f cuteafd-coordinator-ps-t42"), "{td_trace}");
        let td_log_text = std::fs::read_to_string(&td_log_path).unwrap();
        assert!(td_log_text.contains("unverified dual-use seed"), "{td_log_text}");

        // Inflight::cancel_all cleanup fallback with raw unverified LeaseEnv or None also refuses SSH to kakapo.
        let cancel_calls = dir.path().join("cancel-fallback.log");
        let mut cancel_tools = fake_tools(dir.path(), &cancel_calls);
        cancel_tools.ps = Some(ps.clone());
        let cancel_cfg_path = configs.join("cancel-kakapo.config");
        std::fs::write(&cancel_cfg_path, "INSTANCE=ps-t42\nEXPERT_PORT=28400\nSPARK_COUNT=1\nSPARK_0_HOST=kakapo\n").unwrap();
        let cancel_log = logs.join("cancel-kakapo.log");
        let cancel_inflight = Arc::new(Inflight { tools: cancel_tools, ..Inflight::default() });
        cancel_inflight.launch("unverified-raw", &mut Command::new("true"), &cancel_cfg_path, &cancel_log, Some(raw_unverified_lease)).unwrap();
        cancel_inflight.launch("fallback-none", &mut Command::new("true"), &cancel_cfg_path, &cancel_log, None).unwrap();
        assert_eq!(cancel_inflight.cancel_all().len(), 2);
        let cancel_trace = std::fs::read_to_string(&cancel_calls).unwrap();
        assert!(!cancel_trace.contains("ssh "), "cancel_all cleanup fallback must not SSH unverified kakapo: {cancel_trace}");

        // from_ready_json filters partial kakapo even if env.PEERSWARM_SPARK_HOSTS lists it,
        // and promotes kakapo when exclusive=true with valid contiguous slots.
        let partial_ready = LeaseEnv::from_ready_json(&serde_json::json!({
            "ticket_seq": 42,
            "granted_locks": ["gpu0", "kakapo", "kakapo-gpu"],
            "exclusive": false,
            "slots": {"kakapo": [0], "kakapo-gpu": [0]},
            "env": {"PEERSWARM_SPARK_HOSTS": "kakapo"},
        })).unwrap();
        assert!(partial_ready.spark_hosts.is_empty());
        assert!(partial_ready.exclusive_seeds.is_empty());
        assert_eq!(partial_ready.rejected_seeds, vec!["kakapo".to_string()]);

        let excl_ready = LeaseEnv::from_ready_json(&serde_json::json!({
            "ticket_seq": 43,
            "resources": ["gpu0", "kakapo", "kakapo-gpu"],
            "exclusive": true,
            "slots": {"gpu0": [0], "kakapo": [0, 1, 2], "kakapo-gpu": [0]},
        })).unwrap();
        assert_eq!(excl_ready.spark_hosts, vec!["kakapo".to_string()]);
        assert_eq!(excl_ready.exclusive_seeds, vec!["kakapo".to_string()]);
        assert!(excl_ready.rejected_seeds.is_empty());

        // 2. Mixed inherited PEERSWARM_SPARK_HOSTS=kakapo,moa (partial kakapo + dedicated moa):
        // filters out kakapo and selects moa for SPARK_COUNT=1, rejects SPARK_COUNT=2.
        let mixed_lease = LeaseEnv::from_env_inputs(
            "42",
            "gpu0,moa,kakapo,kakapo-gpu",
            "",
            Some("kakapo,moa"),
            Some("0"),
            Some("gpu0"),
            Some(&ps),
        ).unwrap();
        assert_eq!(mixed_lease.spark_hosts, vec!["moa".to_string()]);
        assert_eq!(mixed_lease.rejected_seeds, vec!["kakapo".to_string()]);
        assert_eq!(worker_hosts_with_lease(&cfg, Some(&mixed_lease.verified_spark_hosts())), vec!["moa".to_string()]);
        let parent_mixed: Vec<String> = ["gpu0", "moa", "kakapo", "kakapo-gpu"]
            .into_iter().map(|n| format!("{n}.lock")).collect();
        check_nested_holds_full(
            std::slice::from_ref(&implicit_entry), Some(&repo), &parent_mixed, Some(&ps), Some(42), Some(&mixed_lease),
        ).unwrap();
        let mut two_spark_entry = implicit_entry.clone();
        two_spark_entry.set.insert("SPARK_COUNT".into(), "2".into());
        let two_err = check_nested_holds_full(
            std::slice::from_ref(&two_spark_entry), Some(&repo), &parent_mixed, Some(&ps), Some(42), Some(&mixed_lease),
        ).unwrap_err();
        assert!(two_err.to_string().contains("kakapo(exclusive)"), "{two_err:#}");

        // 3. Verified all-slot [0,1,2] kakapo + [0] kakapo-gpu succeeds cleanly across checks, selection & teardown!
        write_stub(serde_json::json!({
            "resources": [
                {"name": "kakapo", "capacity": 3, "holders": [{"seq": 42, "pid": my_pid, "slots": [0, 1, 2]}]},
                {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 42, "pid": my_pid, "slots": [0]}]},
            ]
        }));
        let verified_seed_lease = LeaseEnv::from_env_inputs(
            "42",
            "gpu0,kakapo,kakapo-gpu",
            "",
            Some("kakapo"),
            Some("0"),
            Some("gpu0"),
            Some(&ps),
        ).unwrap();
        assert_eq!(verified_seed_lease.spark_hosts, vec!["kakapo".to_string()]);
        assert_eq!(verified_seed_lease.exclusive_seeds, vec!["kakapo".to_string()]);
        assert!(verified_seed_lease.rejected_seeds.is_empty());
        assert_eq!(worker_hosts_with_lease(&cfg, Some(&verified_seed_lease.verified_spark_hosts())), vec!["kakapo".to_string()]);
        assert_eq!(
            launch_hosts_with_lease(&cfg, implicit_entry.family.as_deref(), Some(&verified_seed_lease.verified_spark_hosts())),
            BTreeSet::from(["raptor".to_string(), "kakapo".to_string()])
        );
        check_nested_holds_full(
            std::slice::from_ref(&implicit_entry), Some(&repo), &parent_seed, Some(&ps), Some(42), Some(&verified_seed_lease),
        ).unwrap();
        assert!(locks.take_for_entry_with_context(
            &implicit_entry, Some(&repo), false, 0, &|| None, Some(&ps), dir.path(), &parent_seed, Some(42), Some(&verified_seed_lease),
        ).unwrap());
        let ok_seed_calls = dir.path().join("teardown-verified-kakapo.log");
        let ok_seed_tools = fake_tools(dir.path(), &ok_seed_calls);
        let mut ok_seed_log = File::create(logs.join("td-verified-kakapo.log")).unwrap();
        teardown_with_lease("verified-kakapo", &cfg, &mut ok_seed_log, &ok_seed_tools, true, Some(&verified_seed_lease)).unwrap();
        let ok_seed_trace = std::fs::read_to_string(&ok_seed_calls).unwrap();
        assert!(ok_seed_trace.contains("kakapo") && ok_seed_trace.contains("cuteafd-spark-expert-kakapo-19441"), "{ok_seed_trace}");

        // 4. Dedicated Spark (moa) succeeds cleanly without seed exclusivity checks!
        let moa_lease = LeaseEnv::from_env_inputs(
            "44",
            "gpu0,moa",
            "",
            Some("moa"),
            Some("0"),
            Some("gpu0"),
            None,
        ).unwrap();
        assert_eq!(moa_lease.spark_hosts, vec!["moa".to_string()]);
        assert_eq!(worker_hosts_with_lease(&cfg, Some(&moa_lease.verified_spark_hosts())), vec!["moa".to_string()]);
        let parent_moa: Vec<String> = ["gpu0", "moa"].into_iter().map(|n| format!("{n}.lock")).collect();
        check_nested_holds_full(
            std::slice::from_ref(&implicit_entry), Some(&repo), &parent_moa, None, Some(44), Some(&moa_lease),
        ).unwrap();
        let ok_moa_calls = dir.path().join("teardown-moa.log");
        let ok_moa_tools = fake_tools(dir.path(), &ok_moa_calls);
        let mut ok_moa_log = File::create(logs.join("td-moa.log")).unwrap();
        teardown_with_lease("verified-moa", &cfg, &mut ok_moa_log, &ok_moa_tools, true, Some(&moa_lease)).unwrap();
        let ok_moa_trace = std::fs::read_to_string(&ok_moa_calls).unwrap();
        assert!(ok_moa_trace.contains("moa") && ok_moa_trace.contains("cuteafd-spark-expert-moa-19441"), "{ok_moa_trace}");
    }

    #[test]
    fn inherited_env_seed_exclusivity_end_to_end_including_cleanup_fallback() {
        const CHILD: &str = "CUTEAFD_TEST_INHERITED_SEED_CHILD";
        if let Some(root_raw) = std::env::var_os(CHILD) {
            let root = PathBuf::from(root_raw);
            let repo = root.join("repo");
            let configs = root.join("configs");
            let logs = root.join("logs");
            let ps_bin = root.join("fake-peerswarm");
            let my_pid = std::process::id();
            let write_stub = |json: Value| {
                std::fs::write(&ps_bin, format!("#!/bin/sh\nprintf '%s\\n' '{}'\n", json)).unwrap();
                std::fs::set_permissions(&ps_bin, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
            };

            let entry = Entry {
                name: "env-implicit-1spark".into(),
                family: Some("glm5_flash".into()),
                config: Some("one-spark.config".into()),
                gpus: Some(vec![0]),
                sparks: None,
                ..Entry::default()
            };
            let cfg = effective_entry_config(&entry, Some(&repo));

            // Phase A: partial 1/3 kakapo build slot + kakapo-gpu + inherited PEERSWARM_SPARK_HOSTS=kakapo.
            write_stub(serde_json::json!({
                "resources": [
                    {"name": "kakapo", "capacity": 3, "holders": [{"seq": 42, "pid": my_pid, "slots": [0]}]},
                    {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 42, "pid": my_pid, "slots": [0]}]},
                ]
            }));
            let env_lease = LeaseEnv::from_env().unwrap();
            assert!(env_lease.spark_hosts.is_empty(), "from_env must filter unverified kakapo: {env_lease:?}");
            assert_eq!(env_lease.rejected_seeds, vec!["kakapo".to_string()]);
            let mut locks = Locks::new();
            let resolved = locks.lease_env_for(&entry).unwrap();
            assert!(resolved.spark_hosts.is_empty(), "lease_env_for must filter unverified kakapo: {resolved:?}");
            assert!(leased_sparks_from_env().unwrap().is_empty());
            assert!(worker_hosts(&cfg).is_empty());
            assert_eq!(launch_hosts(&cfg, entry.family.as_deref()), BTreeSet::from(["raptor".to_string()]));

            let err = check_nested_holds(std::slice::from_ref(&entry), Some(&repo)).unwrap_err();
            assert!(err.to_string().contains("kakapo(exclusive)"), "{err:#}");
            let take_err = locks.take_for_entry(&entry, Some(&repo), false, &|| None).unwrap_err();
            assert!(take_err.to_string().contains("kakapo(exclusive)"), "{take_err:#}");

            // Direct run_entry(..., None) reading inherited env fails closed before run.sh.
            let run_calls = root.join("env-partial-run.log");
            let inflight = Arc::new(Inflight { tools: fake_tools(&root, &run_calls), ..Inflight::default() });
            let outcome = run_entry(&entry, &repo, &repo, &configs, &logs, "smoke", "test", false, &inflight, None);
            assert_eq!(outcome.status, "failed");
            assert!(outcome.error.as_deref().unwrap().contains("kakapo(exclusive)"), "{:?}", outcome.error);
            assert!(!root.join("run-sh-ran").exists());
            assert!(!std::fs::read_to_string(&run_calls).unwrap_or_default().contains("ssh "));

            // Teardown & Inflight::cancel_all cleanup fallback (lease_env=None) read env, filter kakapo, run 0 SSH.
            let fb_calls = root.join("env-partial-fallback.log");
            let fb_tools = fake_tools(&root, &fb_calls);
            let mut fb_log = File::create(logs.join("fb-partial.log")).unwrap();
            teardown_with_lease("env-partial-fb", &cfg, &mut fb_log, &fb_tools, true, None).unwrap();
            let cancel_cfg_path = configs.join("env-cancel.config");
            std::fs::write(&cancel_cfg_path, "INSTANCE=ps-t42\nEXPERT_PORT=19441\nSPARK_COUNT=1\nSPARK_0_HOST=ostrich\n").unwrap();
            let fb_inflight = Arc::new(Inflight { tools: fb_tools, ..Inflight::default() });
            fb_inflight.launch("env-cancel", &mut Command::new("true"), &cancel_cfg_path, &logs.join("fb-cancel.log"), None).unwrap();
            assert_eq!(fb_inflight.cancel_all(), vec!["env-cancel".to_string()]);
            let fb_trace = std::fs::read_to_string(&fb_calls).unwrap();
            assert!(!fb_trace.contains("ssh "), "env cleanup fallback must not SSH unverified kakapo: {fb_trace}");

            // Phase B: verified all-slot [0,1,2] kakapo + [0] kakapo-gpu succeeds across all real env paths!
            write_stub(serde_json::json!({
                "resources": [
                    {"name": "kakapo", "capacity": 3, "holders": [{"seq": 42, "pid": my_pid, "slots": [0, 1, 2]}]},
                    {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 42, "pid": my_pid, "slots": [0]}]},
                ]
            }));
            let ok_lease = LeaseEnv::from_env().unwrap();
            assert_eq!(ok_lease.spark_hosts, vec!["kakapo".to_string()]);
            assert_eq!(ok_lease.exclusive_seeds, vec!["kakapo".to_string()]);
            assert_eq!(locks.lease_env_for(&entry).unwrap().spark_hosts, vec!["kakapo".to_string()]);
            assert_eq!(worker_hosts(&cfg), vec!["kakapo".to_string()]);
            assert_eq!(launch_hosts(&cfg, entry.family.as_deref()), BTreeSet::from(["raptor".to_string(), "kakapo".to_string()]));
            check_nested_holds(std::slice::from_ref(&entry), Some(&repo)).unwrap();
            assert!(locks.take_for_entry(&entry, Some(&repo), false, &|| None).unwrap());
            let ok_calls = root.join("env-verified-fallback.log");
            let ok_tools = fake_tools(&root, &ok_calls);
            let mut ok_log = File::create(logs.join("fb-verified.log")).unwrap();
            teardown_with_lease("env-verified-fb", &cfg, &mut ok_log, &ok_tools, true, None).unwrap();
            let ok_trace = std::fs::read_to_string(&ok_calls).unwrap();
            assert!(ok_trace.contains("kakapo") && ok_trace.contains("cuteafd-spark-expert-kakapo-19441"), "{ok_trace}");
            return;
        }

        let root = tempfile::tempdir().unwrap();
        let repo = root.path().join("repo");
        let configs = root.path().join("configs");
        let logs = root.path().join("logs");
        std::fs::create_dir_all(&repo).unwrap();
        std::fs::create_dir_all(&configs).unwrap();
        std::fs::create_dir_all(&logs).unwrap();
        std::fs::write(root.path().join("peerswarm.toml"), "[workspace]\n").unwrap();
        std::fs::write(
            repo.join("one-spark.config"),
            "ADDR=0.0.0.0:8000\nEXPERT_PORT=19441\nSPARK_COUNT=1\nSPARK_0_HOST=ostrich\n",
        ).unwrap();
        std::fs::write(
            repo.join("run.sh"),
            format!("#!/bin/sh\necho ran > '{}'\nexit 1\n", root.path().join("run-sh-ran").display()),
        ).unwrap();
        std::fs::set_permissions(repo.join("run.sh"), std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        let ps_bin = root.path().join("fake-peerswarm");
        std::fs::write(&ps_bin, "#!/bin/sh\nexit 1\n").unwrap();
        std::fs::set_permissions(&ps_bin, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();

        let mut child = rerun_test("inherited_env_seed_exclusivity_end_to_end_including_cleanup_fallback");
        for (key, _) in std::env::vars_os() {
            if key.to_str().is_some_and(|k| k.starts_with("CUTEAFD_") || k.starts_with("PEERSWARM_") || k == "SPARK_COUNT" || k == "SPARK_HOSTS") {
                child.env_remove(key);
            }
        }
        child
            .env(CHILD, root.path())
            .env("PEERSWARM_ROOT", root.path())
            .env("PEERSWARM_BIN", &ps_bin)
            .env("PEERSWARM_RESOURCE_TICKET", "42")
            .env("PEERSWARM_LOCKS_HELD", "gpu0,kakapo,kakapo-gpu")
            .env("PEERSWARM_SPARK_HOSTS", "kakapo")
            .env("PEERSWARM_GPU_DEVICES", "0")
            .env("PEERSWARM_GPU_LOCKS", "gpu0");
        let output = child.output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}\n{stderr}");
    }

    #[test]
    fn write_config_managed_parallel_and_ergo_loopback() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("repo");
        let configs = dir.path().join("configs");
        std::fs::create_dir_all(&repo).unwrap();
        std::fs::create_dir_all(&configs).unwrap();
        std::fs::write(repo.join("stock.config"), "ADDR=0.0.0.0:8000\nEXPERT_PORT=19441\n").unwrap();
        std::fs::write(repo.join("ergo.config"), "MODEL_ID=org/ergo\n").unwrap();

        // 1. Two separate leases running the same parallel matrix entry get disjoint INSTANCE and ports.
        let e0 = Entry {
            name: "very-long-matrix-entry-name-that-exceeds-forty-one-chars".into(),
            config: Some("stock.config".into()),
            gpus: Some(vec![0]),
            ..Entry::default()
        };
        let p_a = write_config_with_defaults(&e0, &repo, &configs, true, Some(("ps-t101".into(), 18101, 40200))).unwrap();
        let m_a = read_config(&p_a).unwrap();
        let p_b = write_config_with_defaults(&e0, &repo, &configs, true, Some(("ps-t102".into(), 18102, 40400))).unwrap();
        let m_b = read_config(&p_b).unwrap();
        assert!(m_a["INSTANCE"].starts_with("ps-t101-") && m_a["INSTANCE"].len() <= 41);
        assert!(m_b["INSTANCE"].starts_with("ps-t102-") && m_b["INSTANCE"].len() <= 41);
        assert_ne!(m_a["INSTANCE"], m_b["INSTANCE"]);
        assert_eq!(m_a["ADDR"], "0.0.0.0:18101");
        assert_eq!(m_b["ADDR"], "0.0.0.0:18102");
        assert_eq!(m_a["EXPERT_PORT"], "40200");
        assert_eq!(m_b["EXPERT_PORT"], "40400");

        // 2. Two parallel entries (gpu0 vs gpu1) within ONE lease get distinct ports and instances.
        let e1 = Entry {
            name: "second-entry".into(),
            config: Some("stock.config".into()),
            gpus: Some(vec![1]),
            ..Entry::default()
        };
        let p_a1 = write_config_with_defaults(&e1, &repo, &configs, true, Some(("ps-t101".into(), 18101, 40200))).unwrap();
        let m_a1 = read_config(&p_a1).unwrap();
        assert_eq!(m_a1["INSTANCE"], "ps-t101-second-entry");
        assert_eq!(m_a1["ADDR"], "0.0.0.0:18301");
        assert_eq!(m_a1["EXPERT_PORT"], "40220");

        // 3. Ergo config with no ADDR defaults fallback host to 127.0.0.1 (never 0.0.0.0).
        let e_ergo = Entry {
            name: "ergo-card".into(),
            family: Some("ergo".into()),
            config: Some("ergo.config".into()),
            gpus: Some(vec![0]),
            ..Entry::default()
        };
        let p_ergo = write_config_with_defaults(&e_ergo, &repo, &configs, false, Some(("ps-t105".into(), 18105, 41000))).unwrap();
        let m_ergo = read_config(&p_ergo).unwrap();
        assert_eq!(m_ergo["ADDR"], "127.0.0.1:18105");
        assert_eq!(m_ergo["EXPERT_PORT"], "41000");

        // 4. Explicit INSTANCE still separates default :8000 / 19441 under managed leases (I2)
        // and adopts leased gpu1 when COORDINATOR_GPUS is unset (I6).
        std::fs::write(repo.join("named.config"), "INSTANCE=team-custom\nADDR=0.0.0.0:8000\nEXPERT_PORT=19441\n").unwrap();
        let e_named = Entry {
            name: "named-card".into(),
            config: Some("named.config".into()),
            gpus: Some(vec![0]),
            ..Entry::default()
        };
        let lease_gpu1 = LeaseEnv {
            ticket: Some(207),
            locks_held: vec!["gpu1".into(), "kakapo".into()],
            spark_hosts: vec![],
            gpu_devices: vec![1],
            ..LeaseEnv::default()
        };
        let p_named = write_config_with_lease(&e_named, &repo, &configs, false, Some(&lease_gpu1)).unwrap();
        let m_named = read_config(&p_named).unwrap();
        assert_eq!(m_named["INSTANCE"], "team-custom");
        assert_eq!(m_named["ADDR"], "0.0.0.0:18007");
        assert_eq!(m_named["EXPERT_PORT"], "21400");
        assert_eq!(m_named["COORDINATOR_GPUS"], "1");

        // 5. Parallel entry with gpus=[1] under a 2-GPU lease preserves card 1 (does not clobber with 0).
        let lease_both = LeaseEnv {
            ticket: Some(208),
            locks_held: vec!["gpu0".into(), "gpu1".into()],
            spark_hosts: vec![],
            gpu_devices: vec![0, 1],
            ..LeaseEnv::default()
        };
        let p_card1 = write_config_with_lease(&e1, &repo, &configs, true, Some(&lease_both)).unwrap();
        let m_card1 = read_config(&p_card1).unwrap();
        assert_eq!(m_card1["COORDINATOR_GPUS"], "1");

        // 6. Explicit COORDINATOR_GPUS in entry.set is never silently overwritten.
        let mut e_pinned = e_named.clone();
        e_pinned.set.insert("COORDINATOR_GPUS".into(), "0".into());
        let p_pinned = write_config_with_lease(&e_pinned, &repo, &configs, false, Some(&lease_gpu1)).unwrap();
        assert_eq!(read_config(&p_pinned).unwrap()["COORDINATOR_GPUS"], "0");
    }

    /// Under a lease the written config names a worker port exactly for the families whose launch reads one: any other key
    /// ends the launch with "unused configuration key" (#1728).
    #[test]
    fn write_config_managed_names_an_expert_port_only_where_the_launch_reads_it() {
        let keys = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../scripts/lib/family-keys.sh");
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("cuteafd.config"), "ADDR=0.0.0.0:8000\n").unwrap();
        let mut without = Vec::new();
        for family in ["deepseek_v4", "ergo", "ernie55_flash", "glm5", "glm54", "glm5_flash", "hy4", "hy4_flash", "inkling2", "inkling2_mini",
            "kimi_k3", "lfm3", "ling33", "mimo_v2", "minimax_m3", "muse_glimmer", "muse_spark", "nemochonk", "qwen3_5", "qwen4", "qwen4_moe", "step5"] {
            let output = Command::new("bash").args(["-c", "source \"$1\" && _family_allowed_keys \"$2\"", "bash"]).arg(&keys).arg(family).output().unwrap();
            assert!(output.status.success(), "{family}: {}", String::from_utf8_lossy(&output.stderr));
            let allowed = String::from_utf8(output.stdout).unwrap();
            let reads_port = allowed.lines().any(|key| key == "EXPERT_PORT");
            if !reads_port { without.push(family); }
            for (parallel, gpu, port) in [(false, 0, "40200"), (true, 1, "40220")] {
                let entry = Entry { name: family.into(), family: Some(family.into()), gpus: Some(vec![gpu]), ..Entry::default() };
                let path = write_config_with_defaults(&entry, dir.path(), dir.path(), parallel, Some(("ps-t101".into(), 18101, 40200))).unwrap();
                let config = read_config(&path).unwrap();
                assert_eq!(config.get("EXPERT_PORT").map(String::as_str), reads_port.then_some(port), "{family}");
                assert!(config["INSTANCE"].starts_with("ps-t101") && !config["ADDR"].ends_with(":8000"), "{family}: {config:?}");
                for key in config.keys() { assert!(allowed.lines().any(|known| known == key), "{family}: the launch refuses {key}"); }
            }
        }
        assert_eq!(without, ["lfm3", "qwen3_5"]);
    }

    #[test]
    fn lease_env_ready_json_ignores_build_seed_and_propagates_to_run_entry() {
        // B2 + B5 + I6: from_ready_json parses ticket_seq, pool_grants, gpu1, ignores kakapo build seed.
        let ready = serde_json::json!({
            "ticket_seq": 312,
            "granted_locks": ["gpu1", "kakapo"],
            "pool_grants": {"gpu": ["gpu1"]},
        });
        let lease = LeaseEnv::from_ready_json(&ready).unwrap();
        assert_eq!(lease.ticket, Some(312));
        assert_eq!(lease.gpu_devices, vec![1]);
        assert!(lease.spark_hosts.is_empty(), "kakapo build slot must not become a serving Spark: {:?}", lease.spark_hosts);

        // Explicit pool_grants.sparks includes concrete granted fabric Sparks.
        let ready_sparks = serde_json::json!({
            "ticket_seq": 313,
            "granted_locks": ["gpu1", "emu", "kiwi"],
            "pool_grants": {"gpu": ["gpu1"], "sparks": ["emu", "kiwi"]},
        });
        let lease_sparks = LeaseEnv::from_ready_json(&ready_sparks).unwrap();
        assert_eq!(lease_sparks.spark_hosts, vec!["emu", "kiwi"]);
        assert_eq!(lease_sparks.gpu_devices, vec![1]);

        // uncovered_locks adopts single leased gpu1 for default single-GPU entry (I6),
        // while rejecting explicit COORDINATOR_GPUS=0.
        let held_gpu1 = vec!["gpu1.lock".to_string()];
        let default_e = entry("single", &[0], &[], 8000);
        assert!(uncovered_locks(std::slice::from_ref(&default_e), &held_gpu1).is_empty());
        let mut pinned_e = default_e.clone();
        pinned_e.set.insert("COORDINATOR_GPUS".into(), "0".into());
        assert_eq!(uncovered_locks(std::slice::from_ref(&pinned_e), &held_gpu1), vec!["gpu0.lock"]);

        // run_entry propagates acquired LeaseEnv into run.sh child env AND writes managed config (B5).
        let root = tempfile::tempdir().unwrap();
        let (configs, logs) = (root.path().join("configs"), root.path().join("logs"));
        std::fs::create_dir_all(&configs).unwrap();
        std::fs::create_dir_all(&logs).unwrap();
        let env_dump = root.path().join("child.env");
        let calls = root.path().join("calls.log");
        std::fs::write(root.path().join("run.sh"), format!(
            "#!/bin/sh\nenv | sort > '{}'\nexit 1\n",
            env_dump.display(),
        )).unwrap();
        std::fs::set_permissions(root.path().join("run.sh"), std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        std::fs::write(root.path().join("base.config"), "ADDR=0.0.0.0:8000\nEXPERT_PORT=19441\nSPARK_COUNT=0\n").unwrap();
        let e = Entry { name: "prop".into(), config: Some("base.config".into()), gpus: Some(vec![0]), ..Entry::default() };
        let inflight = Arc::new(Inflight { tools: fake_tools(root.path(), &calls), ..Inflight::default() });
        let outcome = run_entry(&e, root.path(), root.path(), &configs, &logs, "smoke", "test", false, &inflight, Some(&lease));
        assert_eq!(outcome.status, "failed");
        let child_env = std::fs::read_to_string(&env_dump).unwrap();
        assert!(child_env.contains("PEERSWARM_RESOURCE_TICKET=312\n"), "{child_env}");
        assert!(child_env.contains("PEERSWARM_GPU_DEVICES=1\n"), "{child_env}");
        assert!(child_env.contains("PEERSWARM_GPU_LOCKS=gpu1\n"), "{child_env}");
        assert!(child_env.contains("PEERSWARM_SPARK_HOSTS=\n"), "{child_env}");
        let written = read_config(&configs.join("prop.config")).unwrap();
        assert_eq!(written["INSTANCE"], "ps-t312");
        assert_eq!(written["ADDR"], "0.0.0.0:18112");
        assert_eq!(written["COORDINATOR_GPUS"], "1");

        // B1: teardown_with_lease refuses to delete a foreign-lease coordinator sharing explicit INSTANCE.
        let foreign_calls = root.path().join("foreign-calls.log");
        let foreign_tools = fake_tools(root.path(), &foreign_calls);
        std::fs::write(&foreign_tools.docker, format!(
            "#!/bin/sh\necho \"docker $*\" >> '{}'\n\
             if [ \"$1\" = \"inspect\" ] && [ \"$2\" = \"-f\" ]; then\n\
               case \"$3\" in *ticket_seq*) echo '101|0'; exit 0 ;; esac\n\
             fi\nexit 0\n",
            foreign_calls.display(),
        )).unwrap();
        std::fs::set_permissions(&foreign_tools.docker, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        let foreign_cfg = HashMap::from([("INSTANCE".into(), "shared-inst".into()), ("SPARK_COUNT".into(), "0".into())]);
        let mut foreign_log = File::create(root.path().join("foreign.log")).unwrap();
        teardown_with_lease("foreign", &foreign_cfg, &mut foreign_log, &foreign_tools, true, Some(&lease)).unwrap();
        let fcalls = std::fs::read_to_string(&foreign_calls).unwrap();
        assert!(!fcalls.contains("rm -f cuteafd-coordinator-shared-inst"), "foreign coordinator must not be removed: {fcalls}");
        // Previous crashed ticket on our OWN leased GPU (gpu1) IS cleaned up (B3).
        std::fs::write(&foreign_tools.docker, format!(
            "#!/bin/sh\necho \"docker $*\" >> '{}'\n\
             if [ \"$1\" = \"inspect\" ] && [ \"$2\" = \"-f\" ]; then\n\
               case \"$3\" in *ticket_seq*) echo '101|1'; exit 0 ;; esac\n\
             fi\nexit 0\n",
            foreign_calls.display(),
        )).unwrap();
        teardown_with_lease("owned", &foreign_cfg, &mut foreign_log, &foreign_tools, true, Some(&lease)).unwrap();
        let ocalls = std::fs::read_to_string(&foreign_calls).unwrap();
        assert!(ocalls.contains("rm -f cuteafd-coordinator-shared-inst"), "crashed earlier ticket on our own leased GPU should be cleaned: {ocalls}");
    }

    #[test]
    fn entries_merge_defaults_and_keys_change_with_settings() {
        let defaults = Entry { config: Some("base.config".into()), set: [("CONCURRENCY".to_string(), "8".to_string())].into(),
            timeout_s: Some(600), ..Entry::default() };
        let mut e = entry("a", &[1], &[], 8001);
        let merged = e.merged(&defaults);
        assert_eq!(merged.config.as_deref(), Some("base.config"));
        assert_eq!(merged.set.get("CONCURRENCY").map(String::as_str), Some("8"));
        let key = merged.key();
        e.set.insert("MODEL_ID".into(), "x/y".into());
        assert_ne!(e.merged(&defaults).key(), key);
    }

    #[test]
    fn configs_append_overrides() {
        let repo = tempfile::tempdir().unwrap();
        std::fs::write(repo.path().join("cuteafd.config"), "MODEL_ID=a/b\nADDR=0.0.0.0:8000\n").unwrap();
        let mut e = entry("one", &[1], &[], 8123);
        e.set.insert("BENCH_SIMULATED".into(), "5090".into());
        e.set.insert("BENCH_HARDWARE_CLASS".into(), "5090".into());
        let path = write_config(&e, repo.path(), repo.path(), true).unwrap();
        let config = read_config(&path).unwrap();
        assert_eq!(config.get("ADDR").map(String::as_str), Some("0.0.0.0:8123"));
        assert_eq!(config.get("INSTANCE").map(String::as_str), Some("one"));
        assert!(!config.contains_key("BENCH_SIMULATED"));
        assert!(!config.contains_key("BENCH_HARDWARE_CLASS"));
        assert_eq!(config.get("MODEL_ID").map(String::as_str), Some("a/b"));
        assert_eq!(config.get("ENABLE_BENCH").map(String::as_str), Some("on"));
    }

    #[test]
    fn verify_build_identity_allows_absent_and_known_and_rejects_unknown() {
        use serde_json::json;
        verify_build_identity(&json!({"server_instance": "v8"})).unwrap();
        verify_build_identity(&json!({"build_identity": null})).unwrap();
        verify_build_identity(&json!({
            "build_identity": {"commit": "0ed03836808c660bef30dc8078928d065b66c913", "dirty": "0"}
        })).unwrap();
        for bad in [
            json!({"build_identity": {"commit": "unknown", "dirty": "unknown"}}),
            json!({"build_identity": {"commit": "", "dirty": "0"}}),
            json!({"build_identity": {"commit": "   ", "dirty": "0"}}),
            json!({"build_identity": {}}),
        ] {
            assert!(verify_build_identity(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn muse_glimmer_only_uses_an_explicit_encoder_spark_within_the_lease() {
        let entry = Entry { name: "glimmer".into(), family: Some("muse_glimmer".into()), ..Entry::default() };
        let family = entry.family.as_deref();
        let inventory = config_of(&[("SPARK_0_HOST", "moa"), ("SPARK_1_HOST", "kiwi")]);
        let lease = LeaseEnv { spark_hosts: vec!["rhea".into(), "moa".into()], ..LeaseEnv::default() };
        let validate = |lease: &LeaseEnv, count: Option<&str>, hosts: Option<&str>| {
            validate_entry_sparks_against_lease_with(&entry, &inventory, Some(lease), &[], None, None, count, hosts)
        };
        let select = |config: &HashMap<String, String>, count: Option<&str>, hosts: Option<&str>| {
            select_effective_spark_hosts(config, family, count, hosts, Some(&lease.spark_hosts))
        };

        assert_eq!(config_spark_requirement(&inventory, family, None, None), ConfigSparkRequirement::default());
        assert!(select_effective_spark_hosts(&inventory, family, None, None, None).is_empty());
        assert!(select(&inventory, None, None).is_empty());
        validate(&LeaseEnv::default(), None, None).unwrap();

        let one = config_of(&[("SPARK_COUNT", "1"), ("SPARK_0_HOST", "kiwi")]);
        assert_eq!(select(&one, None, None), vec!["rhea"]);
        assert!(select(&one, Some("0"), None).is_empty());
        assert_eq!(select(&inventory, Some("1"), None), vec!["moa"]);
        assert_eq!(select(&inventory, None, Some("rhea")), vec!["rhea"]);
        assert_eq!(select(&config_of(&[("SPARK_HOSTS", "moa")]), None, None), vec!["moa"]);
        validate(&lease, Some("1"), None).unwrap();
        validate(&lease, None, Some("rhea")).unwrap();
        assert!(validate(&LeaseEnv::default(), Some("1"), None).is_err());
        assert!(validate(&lease, None, Some("kiwi")).is_err());
        assert!(validate(&lease, Some("2"), None).is_err());
        assert!(validate(&lease, None, Some("moa,rhea")).is_err());
    }

    #[test]
    fn effective_verified_spark_hosts_matches_release_common_across_unset_override_and_explicit_zero() {
        let verified_kakapo = LeaseEnv {
            ticket: Some(42),
            locks_held: vec!["gpu0".into(), "kakapo".into(), "kakapo-gpu".into()],
            spark_hosts: vec!["kakapo".into()],
            gpu_devices: vec![0],
            exclusive_seeds: vec!["kakapo".into()],
            rejected_seeds: vec![],
        };
        let partial_kakapo = LeaseEnv {
            ticket: Some(42),
            locks_held: vec!["gpu0".into(), "kakapo".into(), "kakapo-gpu".into()],
            spark_hosts: vec![],
            gpu_devices: vec![0],
            exclusive_seeds: vec![],
            rejected_seeds: vec!["kakapo".into()],
        };
        let empty_cfg = config_of(&[("ADDR", "0.0.0.0:8000"), ("EXPERT_PORT", "19441")]);
        let zero_cfg = config_of(&[("ADDR", "0.0.0.0:8000"), ("EXPERT_PORT", "19441"), ("SPARK_COUNT", "0")]);
        let one_cfg = config_of(&[("ADDR", "0.0.0.0:8000"), ("EXPERT_PORT", "19441"), ("SPARK_COUNT", "1")]);

        // (a) No SPARK_COUNT / SPARK_HOSTS / SPARK_i_HOST + verified exclusive kakapo -> defaults to all leased hosts.
        let unset = resolve_effective_verified_spark_hosts(
            &empty_cfg, Some("glm5_flash"), None, None, Some(&verified_kakapo), &[], None, Some(42),
        );
        assert_eq!(unset.hosts, vec!["kakapo".to_string()]);
        assert!(unset.warnings.is_empty());
        assert_eq!(launch_hosts_from_spark_hosts(&unset.hosts), hosts(&["raptor", "kakapo"]));

        // Partial unverified kakapo with same empty config -> never selected.
        let unset_partial = resolve_effective_verified_spark_hosts(
            &empty_cfg, Some("glm5_flash"), None, None, Some(&partial_kakapo), &[], None, Some(42),
        );
        assert!(unset_partial.hosts.is_empty());

        // Local backend / RTX-only family still yields zero Sparks even under verified kakapo lease.
        let local_cfg = config_of(&[("EXPERT_BACKEND", "local")]);
        assert!(resolve_effective_verified_spark_hosts(
            &local_cfg, Some("glm5_flash"), None, None, Some(&verified_kakapo), &[], None, Some(42),
        ).hosts.is_empty());
        assert!(resolve_effective_verified_spark_hosts(
            &empty_cfg, Some("lfm3"), None, None, Some(&verified_kakapo), &[], None, Some(42),
        ).hosts.is_empty());
        assert!(resolve_effective_verified_spark_hosts(
            &empty_cfg, Some("muse_glimmer"), None, None, Some(&verified_kakapo), &[], None, Some(42),
        ).hosts.is_empty());
        assert_eq!(resolve_effective_verified_spark_hosts(
            &empty_cfg, Some("muse_glimmer"), Some("1"), None, Some(&verified_kakapo), &[], None, Some(42),
        ).hosts, vec!["kakapo"]);
        assert!(resolve_effective_verified_spark_hosts(
            &empty_cfg, Some("muse_glimmer"), Some("1"), None, Some(&partial_kakapo), &[], None, Some(42),
        ).hosts.is_empty());

        // (b) File SPARK_COUNT=0 overridden by env SPARK_COUNT=1 + verified exclusive kakapo -> resolves kakapo.
        let overridden = resolve_effective_verified_spark_hosts(
            &zero_cfg, Some("glm5_flash"), Some("1"), None, Some(&verified_kakapo), &[], None, Some(42),
        );
        assert_eq!(overridden.hosts, vec!["kakapo".to_string()]);
        assert!(overridden.warnings.is_empty());
        assert_eq!(launch_hosts_from_spark_hosts(&overridden.hosts), hosts(&["raptor", "kakapo"]));

        // Same override with partial unverified kakapo -> empty + warning (never sweeps kakapo).
        let overridden_partial = resolve_effective_verified_spark_hosts(
            &zero_cfg, Some("glm5_flash"), Some("1"), None, Some(&partial_kakapo), &[], None, Some(42),
        );
        assert!(overridden_partial.hosts.is_empty());
        assert!(overridden_partial.warnings.iter().any(|w| w.contains("unverified dual-use seed")), "{:?}", overridden_partial.warnings);

        // (c) Explicit file SPARK_COUNT=0 without env override + verified exclusive kakapo -> zero Sparks.
        let explicit_zero = resolve_effective_verified_spark_hosts(
            &zero_cfg, Some("glm5_flash"), None, None, Some(&verified_kakapo), &[], None, Some(42),
        );
        assert!(explicit_zero.hosts.is_empty());
        assert!(explicit_zero.warnings.is_empty());
        assert_eq!(launch_hosts_from_spark_hosts(&explicit_zero.hosts), hosts(&["raptor"]));

        // Env SPARK_COUNT=0 overrides file SPARK_COUNT=1 down to zero Sparks.
        assert!(resolve_effective_verified_spark_hosts(
            &one_cfg, Some("glm5_flash"), Some("0"), None, Some(&verified_kakapo), &[], None, Some(42),
        ).hosts.is_empty());

        // Env SPARK_HOSTS overrides file SPARK_HOSTS.
        let csv_cfg = config_of(&[("SPARK_HOSTS", "ostrich")]);
        assert_eq!(
            resolve_effective_verified_spark_hosts(
                &csv_cfg, Some("glm5_flash"), None, Some("kakapo"), Some(&verified_kakapo), &[], None, Some(42),
            ).hosts,
            vec!["kakapo".to_string()],
        );
    }

    #[test]
    fn effective_verified_spark_hosts_retained_across_preflight_launch_teardown_and_cancellation() {
        const MODE: &str = "CUTEAFD_TEST_EFFECTIVE_SPARK_MODE";
        const ROOT: &str = "CUTEAFD_TEST_EFFECTIVE_SPARK_ROOT";
        if let (Some(mode), Some(root_raw)) = (std::env::var(MODE).ok(), std::env::var_os(ROOT)) {
            let root = PathBuf::from(root_raw);
            let repo = root.join("repo");
            let configs = root.join("configs");
            let logs = root.join("logs");
            let ps_bin = root.join("fake-peerswarm");
            let my_pid = std::process::id();
            let write_stub = |json: Value| {
                std::fs::write(&ps_bin, format!("#!/bin/sh\nprintf '%s\\n' '{}'\n", json)).unwrap();
                std::fs::set_permissions(&ps_bin, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
            };
            let verified_status = serde_json::json!({
                "resources": [
                    {"name": "kakapo", "capacity": 3, "holders": [{"seq": 42, "pid": my_pid, "slots": [0, 1, 2]}]},
                    {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 42, "pid": my_pid, "slots": [0]}]},
                ]
            });
            let partial_status = serde_json::json!({
                "resources": [
                    {"name": "kakapo", "capacity": 3, "holders": [{"seq": 42, "pid": my_pid, "slots": [0]}]},
                    {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 42, "pid": my_pid, "slots": [0]}]},
                ]
            });
            let write_run_sh = |script: &str| {
                std::fs::write(repo.join("run.sh"), script).unwrap();
                std::fs::set_permissions(repo.join("run.sh"), std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
            };
            let marker_entry = serde_json::json!([{"host": "kakapo", "container": "cuteafd-spark-expert-kakapo-28400"}]);
            let assert_kakapo_teardown = |trace: &str, expect_kakapo: bool, label: &str| {
                let hit = trace.lines().any(|l| {
                    l.starts_with("ssh ")
                        && l.contains("kakapo")
                        && l.contains("docker rm -f")
                        && l.contains("cuteafd-spark-expert-kakapo-28400")
                });
                assert_eq!(hit, expect_kakapo, "{label}: {trace}");
                assert!(trace.contains("docker rm -f cuteafd-coordinator-ps-t42"), "{label}: {trace}");
            };
            let run_cancelled = |entry: &Entry, case: &str, lease: Option<&LeaseEnv>, use_drop: bool, expect_kakapo: bool| {
                let calls = root.join(format!("cancel-{case}.calls"));
                let pid_file = root.join(format!("cancel-{case}.pid"));
                let _ = std::fs::remove_file(&pid_file);
                write_run_sh(&format!(
                    "#!/bin/sh\necho $$ > '{}'\ntrap 'exit 143' TERM\nwhile :; do sleep 0.05; done\n",
                    pid_file.display(),
                ));
                let inflight = Arc::new(Inflight { tools: fake_tools(&root, &calls), ..Inflight::default() });
                let worker = {
                    let (entry, repo, configs, logs, inflight, lease) = (
                        entry.clone(), repo.clone(), configs.clone(), logs.clone(), inflight.clone(), lease.cloned(),
                    );
                    std::thread::spawn(move || {
                        run_entry(&entry, &repo, &repo, &configs, &logs, "smoke", "test", false, &inflight, lease.as_ref())
                    })
                };
                wait_until(case, || pid_file.exists() && inflight.launches.lock().unwrap().contains_key(&entry.name));
                let retained = inflight.launches.lock().unwrap().get(&entry.name).unwrap().spark_hosts.clone();
                let expected_hosts = if expect_kakapo { vec!["kakapo".to_string()] } else { Vec::new() };
                assert_eq!(retained, Some(expected_hosts), "{case}: Launch must retain effective verified hosts");
                if use_drop {
                    drop(ServingCleanup(inflight.clone()));
                    let outcome = worker.join().unwrap();
                    assert_eq!(outcome.status, "cancelled", "{case}");
                } else {
                    inflight.cancel(signal_hook::consts::SIGTERM);
                    let outcome = worker.join().unwrap();
                    assert_eq!(outcome.status, "cancelled", "{case}");
                    assert_eq!(inflight.cancel_all(), vec![entry.name.clone()], "{case}");
                }
                let trace = std::fs::read_to_string(&calls).unwrap();
                assert_kakapo_teardown(&trace, expect_kakapo, case);
            };

            if mode == "no-env-override" {
                write_stub(verified_status.clone());
                let verified_lease = LeaseEnv::from_env().unwrap();
                assert_eq!(verified_lease.verified_spark_hosts(), vec!["kakapo".to_string()]);

                // Case (a): Config with NO SPARK_COUNT, SPARK_HOSTS, or SPARK_i_HOST + verified exclusive kakapo.
                let unset_entry = Entry {
                    name: "unset-sparks".into(),
                    family: Some("glm5_flash".into()),
                    config: Some("unset.config".into()),
                    gpus: Some(vec![0]),
                    sparks: None,
                    ..Entry::default()
                };
                let unset_cfg = effective_entry_config(&unset_entry, Some(&repo));
                assert_eq!(worker_hosts(&unset_cfg), vec!["kakapo".to_string()]);
                assert_eq!(launch_hosts(&unset_cfg, unset_entry.family.as_deref()), hosts(&["raptor", "kakapo"]));

                // Preflight marker check MUST see kakapo and refuse launch when kakapo has an unconfirmed container!
                let preflight_calls = root.join("unset-preflight.calls");
                let preflight_tools = fake_tools(&root, &preflight_calls);
                std::fs::write(&preflight_tools.ssh, "#!/bin/sh\necho stuck123\n").unwrap();
                let marker = write_marker(&preflight_tools, marker_entry.clone());
                let ran_flag = root.join("unset-preflight.ran");
                write_run_sh(&format!("#!/bin/sh\necho ran > '{}'\nexit 1\n", ran_flag.display()));
                let preflight_inflight = Arc::new(Inflight { tools: preflight_tools, ..Inflight::default() });
                let refused = run_entry(
                    &unset_entry, &repo, &repo, &configs, &logs, "smoke", "test", false, &preflight_inflight, Some(&verified_lease),
                );
                assert_eq!(refused.status, "failed");
                assert!(refused.error.as_deref().unwrap().contains("kakapo"), "{:?}", refused.error);
                assert!(!ran_flag.exists(), "preflight must block run.sh when kakapo marker is active");
                std::fs::remove_file(&marker).unwrap();

                // Normal teardown + worker log rotation MUST target kakapo!
                let old_worker_log = logs.join("unset-sparks.kakapo.log");
                std::fs::write(&old_worker_log, "prior kakapo log\n").unwrap();
                let td_calls = root.join("unset-teardown.calls");
                write_run_sh("#!/bin/sh\nexit 1\n");
                let td_inflight = Arc::new(Inflight { tools: fake_tools(&root, &td_calls), ..Inflight::default() });
                let outcome = run_entry(
                    &unset_entry, &repo, &repo, &configs, &logs, "smoke", "test", false, &td_inflight, Some(&verified_lease),
                );
                assert_eq!(outcome.status, "failed");
                assert_eq!(std::fs::read_to_string(logs.join("unset-sparks.kakapo.log.previous")).unwrap(), "prior kakapo log\n");
                assert_kakapo_teardown(&std::fs::read_to_string(&td_calls).unwrap(), true, "unset-normal-teardown");

                // Cancellation (cancel_all and ServingCleanup::drop) MUST tear down kakapo!
                run_cancelled(&unset_entry, "unset-cancel-all", Some(&verified_lease), false, true);
                run_cancelled(&unset_entry, "unset-serving-cleanup", Some(&verified_lease), true, true);

                // Contrast: partial unverified kakapo with same empty Spark config NEVER touches kakapo!
                write_stub(partial_status.clone());
                let partial_lease = LeaseEnv::from_env().unwrap();
                assert!(partial_lease.verified_spark_hosts().is_empty());
                let partial_calls = root.join("unset-partial.calls");
                let partial_env_dump = root.join("unset-partial.env");
                write_run_sh(&format!("#!/bin/sh\nenv | sort > '{}'\nexit 1\n", partial_env_dump.display()));
                let partial_inflight = Arc::new(Inflight { tools: fake_tools(&root, &partial_calls), ..Inflight::default() });
                let partial_outcome = run_entry(
                    &unset_entry, &repo, &repo, &configs, &logs, "smoke", "test", false, &partial_inflight, Some(&partial_lease),
                );
                assert_eq!(partial_outcome.status, "failed");
                assert!(std::fs::read_to_string(&partial_env_dump).unwrap().contains("PEERSWARM_SPARK_HOSTS=\n"));
                assert!(!std::fs::read_to_string(&partial_calls).unwrap().contains("ssh "));
                run_cancelled(&unset_entry, "unset-partial-cancel", Some(&partial_lease), false, false);

                // Case (c): Explicit config SPARK_COUNT=0 WITHOUT env override + verified exclusive kakapo -> 0 Sparks!
                write_stub(verified_status);
                let zero_entry = Entry {
                    name: "explicit-zero".into(),
                    family: Some("glm5_flash".into()),
                    config: Some("zero.config".into()),
                    gpus: Some(vec![0]),
                    sparks: None,
                    ..Entry::default()
                };
                let zero_cfg = effective_entry_config(&zero_entry, Some(&repo));
                assert!(worker_hosts(&zero_cfg).is_empty());
                assert_eq!(launch_hosts(&zero_cfg, zero_entry.family.as_deref()), hosts(&["raptor"]));

                // Unconfirmed kakapo marker must NOT block explicit SPARK_COUNT=0 launch, and teardown must NOT SSH kakapo!
                let zero_calls = root.join("zero-normal.calls");
                let zero_tools = fake_tools(&root, &zero_calls);
                std::fs::write(&zero_tools.ssh, format!(
                    "#!/bin/sh\necho \"ssh $*\" >> '{}'\necho stuck123\n",
                    zero_calls.display(),
                )).unwrap();
                let zero_marker = write_marker(&zero_tools, marker_entry);
                let zero_ran = root.join("zero-normal.ran");
                write_run_sh(&format!("#!/bin/sh\necho ran > '{}'\nexit 1\n", zero_ran.display()));
                let untouched_worker_log = logs.join("explicit-zero.kakapo.log");
                std::fs::write(&untouched_worker_log, "must stay untouched\n").unwrap();
                let zero_inflight = Arc::new(Inflight { tools: zero_tools, ..Inflight::default() });
                let zero_outcome = run_entry(
                    &zero_entry, &repo, &repo, &configs, &logs, "smoke", "test", false, &zero_inflight, Some(&verified_lease),
                );
                assert_eq!(zero_outcome.status, "failed");
                assert!(zero_ran.exists(), "explicit SPARK_COUNT=0 must not be blocked by kakapo marker");
                assert!(untouched_worker_log.is_file(), "explicit SPARK_COUNT=0 must not rotate kakapo log");
                let zero_trace = std::fs::read_to_string(&zero_calls).unwrap();
                assert_kakapo_teardown(&zero_trace, false, "explicit-zero-normal");
                std::fs::remove_file(&zero_marker).unwrap();

                // Cancellation (cancel_all and ServingCleanup::drop) for explicit SPARK_COUNT=0 -> 0 SSH!
                run_cancelled(&zero_entry, "explicit-zero-cancel-all", Some(&verified_lease), false, false);
                run_cancelled(&zero_entry, "explicit-zero-serving-cleanup", Some(&verified_lease), true, false);
            } else if mode == "env-spark-count-1" {
                // Case (b): Config file SPARK_COUNT=0 overridden by process env SPARK_COUNT=1 + verified exclusive kakapo!
                assert_eq!(std::env::var("SPARK_COUNT").as_deref(), Ok("1"));
                write_stub(verified_status);
                let verified_lease = LeaseEnv::from_env().unwrap();
                assert_eq!(verified_lease.verified_spark_hosts(), vec!["kakapo".to_string()]);

                let env_entry = Entry {
                    name: "env-override-zero".into(),
                    family: Some("glm5_flash".into()),
                    config: Some("zero.config".into()),
                    gpus: Some(vec![0]),
                    sparks: None,
                    ..Entry::default()
                };
                let file_cfg = effective_entry_config(&env_entry, Some(&repo));
                assert_eq!(file_cfg.get("SPARK_COUNT").map(String::as_str), Some("0"));
                assert_eq!(worker_hosts(&file_cfg), vec!["kakapo".to_string()]);
                assert_eq!(launch_hosts(&file_cfg, env_entry.family.as_deref()), hosts(&["raptor", "kakapo"]));
                check_nested_holds(std::slice::from_ref(&env_entry), Some(&repo)).unwrap();

                // Preflight marker check MUST see kakapo and refuse launch!
                let pf_calls = root.join("env-preflight.calls");
                let pf_tools = fake_tools(&root, &pf_calls);
                std::fs::write(&pf_tools.ssh, "#!/bin/sh\necho stuck123\n").unwrap();
                let pf_marker = write_marker(&pf_tools, marker_entry);
                let pf_ran = root.join("env-preflight.ran");
                write_run_sh(&format!("#!/bin/sh\necho ran > '{}'\nexit 1\n", pf_ran.display()));
                let pf_inflight = Arc::new(Inflight { tools: pf_tools, ..Inflight::default() });
                let refused = run_entry(
                    &env_entry, &repo, &repo, &configs, &logs, "smoke", "test", false, &pf_inflight, Some(&verified_lease),
                );
                assert_eq!(refused.status, "failed");
                assert!(refused.error.as_deref().unwrap().contains("kakapo"), "{:?}", refused.error);
                assert!(!pf_ran.exists(), "preflight must block env-overridden SPARK_COUNT=1 when kakapo marker is active");
                std::fs::remove_file(&pf_marker).unwrap();

                // Normal teardown + worker log rotation MUST target kakapo even though written config file has SPARK_COUNT=0!
                let old_log = logs.join("env-override-zero.kakapo.log");
                std::fs::write(&old_log, "prior env-override kakapo log\n").unwrap();
                let td_calls = root.join("env-teardown.calls");
                write_run_sh("#!/bin/sh\nexit 1\n");
                let td_inflight = Arc::new(Inflight { tools: fake_tools(&root, &td_calls), ..Inflight::default() });
                let outcome = run_entry(
                    &env_entry, &repo, &repo, &configs, &logs, "smoke", "test", false, &td_inflight, Some(&verified_lease),
                );
                assert_eq!(outcome.status, "failed");
                let written_cfg = read_config(&configs.join("env-override-zero.config")).unwrap();
                assert_eq!(written_cfg.get("SPARK_COUNT").map(String::as_str), Some("0"), "config file itself keeps SPARK_COUNT=0");
                assert_eq!(std::fs::read_to_string(logs.join("env-override-zero.kakapo.log.previous")).unwrap(), "prior env-override kakapo log\n");
                assert_kakapo_teardown(&std::fs::read_to_string(&td_calls).unwrap(), true, "env-override-normal-teardown");

                // Cancellation (cancel_all and ServingCleanup::drop) MUST tear down kakapo!
                run_cancelled(&env_entry, "env-override-cancel-all", Some(&verified_lease), false, true);
                run_cancelled(&env_entry, "env-override-serving-cleanup", Some(&verified_lease), true, true);

                // Direct fallback teardown_with_lease (without retained hosts) ALSO honors env SPARK_COUNT=1!
                let fb_calls = root.join("env-fallback.calls");
                let fb_tools = fake_tools(&root, &fb_calls);
                let mut fb_log = File::create(logs.join("env-fallback.log")).unwrap();
                teardown_with_lease("env-fallback", &written_cfg, &mut fb_log, &fb_tools, true, None).unwrap();
                assert_kakapo_teardown(&std::fs::read_to_string(&fb_calls).unwrap(), true, "env-override-fallback-teardown");

                // Contrast: partial unverified kakapo with file SPARK_COUNT=0 + env SPARK_COUNT=1 fails closed before run.sh!
                write_stub(partial_status);
                let partial_lease = LeaseEnv::from_env().unwrap();
                assert!(partial_lease.verified_spark_hosts().is_empty());
                let partial_ran = root.join("env-partial.ran");
                let partial_calls = root.join("env-partial.calls");
                write_run_sh(&format!("#!/bin/sh\necho ran > '{}'\nexit 1\n", partial_ran.display()));
                let partial_inflight = Arc::new(Inflight { tools: fake_tools(&root, &partial_calls), ..Inflight::default() });
                let partial_err = run_entry(
                    &env_entry, &repo, &repo, &configs, &logs, "smoke", "test", false, &partial_inflight, Some(&partial_lease),
                );
                assert_eq!(partial_err.status, "failed");
                assert!(partial_err.error.as_deref().unwrap().contains("kakapo(exclusive)"), "{:?}", partial_err.error);
                assert!(!partial_ran.exists(), "partial kakapo must fail closed before run.sh under env SPARK_COUNT=1");
                assert!(!std::fs::read_to_string(&partial_calls).unwrap_or_default().contains("ssh "));
            } else {
                panic!("unexpected test mode: {mode}");
            }
            return;
        }

        for (mode, env_spark_count) in [("no-env-override", None), ("env-spark-count-1", Some("1"))] {
            let root = tempfile::tempdir().unwrap();
            let repo = root.path().join("repo");
            let configs = root.path().join("configs");
            let logs = root.path().join("logs");
            std::fs::create_dir_all(&repo).unwrap();
            std::fs::create_dir_all(&configs).unwrap();
            std::fs::create_dir_all(&logs).unwrap();
            std::fs::write(root.path().join("peerswarm.toml"), "[workspace]\n").unwrap();
            std::fs::write(repo.join("unset.config"), "ADDR=0.0.0.0:8000\nEXPERT_PORT=19441\n").unwrap();
            std::fs::write(repo.join("zero.config"), "ADDR=0.0.0.0:8000\nEXPERT_PORT=19441\nSPARK_COUNT=0\n").unwrap();
            let ps_bin = root.path().join("fake-peerswarm");
            std::fs::write(&ps_bin, "#!/bin/sh\nexit 1\n").unwrap();
            std::fs::set_permissions(&ps_bin, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();

            let mut child = rerun_test("effective_verified_spark_hosts_retained_across_preflight_launch_teardown_and_cancellation");
            for (key, _) in std::env::vars_os() {
                if key.to_str().is_some_and(|k| {
                    k.starts_with("CUTEAFD_") || k.starts_with("PEERSWARM_") || k == "SPARK_COUNT" || k == "SPARK_HOSTS"
                }) {
                    child.env_remove(key);
                }
            }
            child
                .env(MODE, mode)
                .env(ROOT, root.path())
                .env("PEERSWARM_ROOT", root.path())
                .env("PEERSWARM_BIN", &ps_bin)
                .env("PEERSWARM_RESOURCE_TICKET", "42")
                .env("PEERSWARM_LOCKS_HELD", "gpu0,kakapo,kakapo-gpu")
                .env("PEERSWARM_SPARK_HOSTS", "kakapo")
                .env("PEERSWARM_GPU_DEVICES", "0")
                .env("PEERSWARM_GPU_LOCKS", "gpu0");
            if let Some(val) = env_spark_count {
                child.env("SPARK_COUNT", val);
            }
            let output = child.output().unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success() && stdout.contains("1 passed"), "mode={mode}\n{stdout}\n{stderr}");
        }
    }

    fn write_smoke_test_matrix(dir: &Path) -> PathBuf {
        let path = dir.join("matrix.json");
        std::fs::write(&path, r#"{"build":"b2","entries":[{"name":"one","gpus":[0]}]}"#).unwrap();
        path
    }

    fn smoke_test_args(matrix: PathBuf, repo: PathBuf, state: &Path, dry_run: bool, print_locks: bool) -> SmokeArgs {
        SmokeArgs {
            matrix,
            repo,
            out_root: None,
            state: state.display().to_string(),
            parallel: 1,
            build: Some("b2".into()),
            only: None,
            force: false,
            dry_run,
            print_locks,
        }
    }

    #[test]
    fn state_lock_blocks_second_live_smoke_run_and_preserves_state_and_file() {
        let root = tempfile::tempdir().unwrap();
        let repo = root.path().join("repo");
        let state_dir = root.path().join("state");
        std::fs::create_dir_all(&repo).unwrap();
        std::fs::create_dir_all(&state_dir).unwrap();
        let matrix = write_smoke_test_matrix(root.path());
        let state_bytes = br#"{"one":{"key":"k","build":"b1","status":"done"}}"#;
        std::fs::write(state_dir.join("state.json"), state_bytes).unwrap();

        let lock = StateLock::acquire(
            &state_dir,
            "first-matrix.json",
            Some("b1"),
            "cuteafd bench smoke --matrix first-matrix.json",
        ).unwrap();
        let lock_path = state_dir.join(STATE_LOCK_NAME);
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(&lock_path).unwrap()).unwrap();
        assert_eq!(meta["pid"], std::process::id());
        assert_eq!(meta["matrix"], "first-matrix.json");
        assert_eq!(meta["build"], "b1");
        assert_eq!(meta["command"], "cuteafd bench smoke --matrix first-matrix.json");
        assert!(meta["started_at"].as_str().is_some_and(|s| !s.is_empty()));

        let err = run(smoke_test_args(matrix, repo, &state_dir, false, false)).unwrap_err().to_string();
        assert!(err.contains(&state_dir.display().to_string()), "{err}");
        assert!(err.contains("already locked"), "{err}");
        assert!(err.contains(&format!("pid={}", std::process::id())), "{err}");
        assert!(err.contains("first-matrix.json"), "{err}");
        assert!(err.contains("build=b1"), "{err}");
        assert!(err.contains("cuteafd bench smoke --matrix first-matrix.json"), "{err}");
        assert_eq!(std::fs::read(state_dir.join("state.json")).unwrap(), state_bytes);
        for name in ["configs", "logs", "api-key", "summary.md"] {
            assert!(!state_dir.join(name).exists(), "{name} should not be created on lock contention");
        }

        drop(lock);
        assert!(lock_path.is_file(), "state lock file must not be unlinked on drop");
        drop(StateLock::acquire(&state_dir, "after.json", Some("b2"), "after").unwrap());
        assert!(lock_path.is_file());

        // Empty and non-JSON lock contents degrade gracefully.
        let empty = tempfile::tempdir().unwrap();
        let empty_file = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true)
            .open(empty.path().join(STATE_LOCK_NAME)).unwrap();
        empty_file.try_lock().unwrap();
        let empty_err = StateLock::acquire(empty.path(), "m", None, "c").unwrap_err().to_string();
        assert!(empty_err.contains("already locked") && !empty_err.contains("()"), "{empty_err}");
        drop(empty_file);

        let mut text_file = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true)
            .open(empty.path().join(STATE_LOCK_NAME)).unwrap();
        text_file.write_all(b"legacy holder\n").unwrap();
        text_file.try_lock().unwrap();
        let text_err = StateLock::acquire(empty.path(), "m", None, "c").unwrap_err().to_string();
        assert!(text_err.contains("legacy holder"), "{text_err}");
        drop(text_file);

        // Symlinks (live or dangling) are refused without touching the target.
        let sym_dir = tempfile::tempdir().unwrap();
        let target = root.path().join("target.txt");
        std::fs::write(&target, b"keep").unwrap();
        std::os::unix::fs::symlink(&target, sym_dir.path().join(STATE_LOCK_NAME)).unwrap();
        let sym_err = StateLock::acquire(sym_dir.path(), "m", None, "c").unwrap_err().to_string();
        assert!(sym_err.contains("symlink"), "{sym_err}");
        assert_eq!(std::fs::read(&target).unwrap(), b"keep");
    }

    #[test]
    fn state_lock_released_after_normal_exit_and_sigkill() {
        const MODE: &str = "CUTEAFD_TEST_STATE_LOCK_MODE";
        const DIR: &str = "CUTEAFD_TEST_STATE_LOCK_DIR";
        if let (Ok(mode), Ok(dir)) = (std::env::var(MODE), std::env::var(DIR)) {
            let _lock = StateLock::acquire(
                Path::new(&dir),
                "child.json",
                Some("child-b"),
                "cuteafd bench smoke --matrix child.json",
            ).unwrap();
            println!("READY");
            let _ = std::io::stdout().flush();
            if mode == "hold" {
                std::thread::sleep(Duration::from_secs(30));
            }
            return;
        }

        use std::io::{BufRead, BufReader};
        let root = tempfile::tempdir().unwrap();
        let lock_path = root.path().join(STATE_LOCK_NAME);

        // Normal exit releases lock without unlinking.
        let out = rerun_test("state_lock_released_after_normal_exit_and_sigkill")
            .env(MODE, "exit").env(DIR, root.path()).output().unwrap();
        assert!(out.status.success(), "{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        assert!(lock_path.is_file());
        drop(StateLock::acquire(root.path(), "reacquire.json", None, "reacquire").unwrap());

        // SIGKILL releases lock immediately without unlinking.
        let mut child = rerun_test("state_lock_released_after_normal_exit_and_sigkill")
            .env(MODE, "hold").env(DIR, root.path()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        let child_pid = child.id();
        let mut stdout = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        while !line.contains("READY") {
            line.clear();
            assert!(stdout.read_line(&mut line).unwrap() > 0, "child exited before READY");
        }
        let contended = StateLock::acquire(root.path(), "contender.json", None, "contender");
        let _ = child.kill();
        let _ = child.wait();
        let err = contended.unwrap_err().to_string();
        assert!(err.contains(&format!("pid={child_pid}")), "{err}");
        assert!(err.contains("child.json") && err.contains("build=child-b"), "{err}");
        assert!(lock_path.is_file());
        drop(StateLock::acquire(root.path(), "after-kill.json", None, "after-kill").unwrap());
    }

    #[test]
    fn smoke_dry_run_and_print_locks_skip_state_lock_and_writes() {
        const CHILD: &str = "CUTEAFD_TEST_SMOKE_READONLY_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let root = tempfile::tempdir().unwrap();
            let repo = root.path().join("repo");
            std::fs::create_dir_all(&repo).unwrap();
            let matrix = write_smoke_test_matrix(root.path());

            let dry_dir = root.path().join("missing-dry");
            let locks_dir = root.path().join("missing-locks");
            run(smoke_test_args(matrix.clone(), repo.clone(), &dry_dir, true, false)).unwrap();
            run(smoke_test_args(matrix.clone(), repo.clone(), &locks_dir, false, true)).unwrap();
            assert!(!dry_dir.exists(), "dry-run must not create --state");
            assert!(!locks_dir.exists(), "print-locks must not create --state");

            let locked_dir = root.path().join("locked");
            std::fs::create_dir_all(&locked_dir).unwrap();
            let state_bytes = br#"{"one":{"key":"k","build":"b1","status":"done"}}"#;
            std::fs::write(locked_dir.join("state.json"), state_bytes).unwrap();
            let _lock = StateLock::acquire(&locked_dir, "active.json", Some("b1"), "active").unwrap();
            let lock_before = std::fs::read(locked_dir.join(STATE_LOCK_NAME)).unwrap();
            run(smoke_test_args(matrix.clone(), repo.clone(), &locked_dir, true, false)).unwrap();
            run(smoke_test_args(matrix, repo, &locked_dir, false, true)).unwrap();
            assert_eq!(std::fs::read(locked_dir.join("state.json")).unwrap(), state_bytes);
            assert_eq!(std::fs::read(locked_dir.join(STATE_LOCK_NAME)).unwrap(), lock_before);
            for name in ["configs", "logs", "api-key", "summary.md"] {
                assert!(!locked_dir.join(name).exists(), "{name} should not be created by read-only modes");
            }
            return;
        }
        let mut child = rerun_test("smoke_dry_run_and_print_locks_skip_state_lock_and_writes");
        for (key, _) in std::env::vars_os() {
            if key.to_str().is_some_and(|k| k.starts_with("CUTEAFD_") || k.starts_with("PEERSWARM_")) {
                child.env_remove(key);
            }
        }
        child.env(CHILD, "1");
        let output = child.output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}\n{stderr}");
    }
}
