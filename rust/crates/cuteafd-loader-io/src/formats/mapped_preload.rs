//! All-or-nothing host residency policy for mapped lookup tables under one
//! cap: every table (rows and scales) when all of them fit, else the separate
//! per-row scales when those fit.
use anyhow::Result;
use serde::{Deserialize, Serialize};

/// Minimum host `MemTotal` (`60 GiB`, representing `64 GB` of RAM installed
/// after Linux firmware/kernel reservations, e.g. `~62.5 GiB` on a 64 GB host)
/// required for `MAPPED_SCALE_PRELOAD_GIB=auto` to preload separate split
/// mapped-table scale tensors into anonymous host RAM (`ResidentBytes`) when
/// mapped tables stay local (Item #1684, TJ #55453/#55476).
pub const AUTO_HOST_RAM_THRESHOLD_BYTES: u64 = 60 << 30;

/// Default scale-only preload cap (8 GiB) applied under `MAPPED_SCALE_PRELOAD_GIB=auto`
/// when mapped tables stay local and `host_total >= 60 GiB` (64 GB installed)
/// (Item #1684, TJ #55476).
pub const AUTO_SCALE_PRELOAD_CAP_BYTES: u64 = 8 << 30;

/// Explicit disabled cap (0 bytes); CLI/planner default is [`ScalePreloadPolicy::Auto`].
pub const DEFAULT_CAP_BYTES: u64 = 0;

/// Policy for preloading mapped lookup tables / separate per-row scale tensors
/// into anonymous host RAM (`ResidentBytes`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScalePreloadPolicy {
    /// Default (`auto`): when mapped tables stay local and `host_total >= 60 GiB`
    /// (`64 GB` of RAM installed), applies an effective `8 GiB` cap
    /// (`AUTO_SCALE_PRELOAD_CAP_BYTES`) to preload ONLY separate split per-row
    /// scale tensors (`scales > 0`, `scale_bytes <= 8 GiB`, and `scale_bytes <=
    /// host_budget_bytes` as well as remaining host headroom after fixed owners
    /// and local host cache). Never promotes full row tables in
    /// [`MappedPlacement::admit_tables`], never blocks `ENGRAM_PLACEMENT=auto`
    /// Spark offload, never pushes `HOST_CACHE_PLACEMENT=auto` to Sparks, and is
    /// allowed alongside explicit `ENGRAM_PLACEMENT=spark`.
    #[default]
    Auto,
    /// Explicit host-RAM cap in bytes: `0` keeps all tables mapped; `N > 0`
    /// preloads every table (rows and scales) when all fit `N` and available
    /// host RAM, else all separate per-row scales when they fit `N`.
    CapBytes(u64),
}

impl ScalePreloadPolicy {
    pub const fn is_auto(self) -> bool {
        matches!(self, Self::Auto)
    }

    pub const fn explicit_cap_bytes(self) -> Option<u64> {
        match self {
            Self::Auto => None,
            Self::CapBytes(bytes) => Some(bytes),
        }
    }

    pub const fn explicit_nonzero_cap_bytes(self) -> Option<u64> {
        match self {
            Self::CapBytes(bytes) if bytes > 0 => Some(bytes),
            _ => None,
        }
    }
}

impl std::fmt::Display for ScalePreloadPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::CapBytes(bytes) => write!(f, "{bytes} B"),
        }
    }
}

/// Positioned readers a preload runs, one table at a time.
pub const PRELOAD_READERS: usize = 8;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MappedPlacement {
    pub mapped: usize,
    pub preloaded: usize,
    pub scale_bytes: u64,
    pub preloaded_bytes: u64,
    pub cap_bytes: u64,
    /// True when resolved under `MAPPED_SCALE_PRELOAD_GIB=auto` (scale-only
    /// auto preload when local and `host_total >= 60 GiB` / `64 GB` installed;
    /// never promotes full row tables in [`Self::admit_tables`]). Omitted when
    /// false to keep JSON output backwards compatible for explicit numeric caps.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub auto_scale_preload: bool,
    /// Every table's bytes, rows and scales, where the runtime can preload
    /// them all ([`Self::admit_tables`]) or reports a mapped-only payload; 0 otherwise.
    #[serde(default)]
    pub table_bytes: u64,
    pub host_budget_bytes: u64,
    pub reason: String,
}

impl MappedPlacement {
    pub fn resolve(tables: usize, scales: usize, scale_bytes: u64, cap_bytes: u64, host_budget_bytes: u64) -> Self {
        Self::resolve_with_policy(
            tables,
            scales,
            scale_bytes,
            ScalePreloadPolicy::CapBytes(cap_bytes),
            host_budget_bytes,
            0,
        )
    }

    pub fn resolve_with_policy(
        tables: usize,
        scales: usize,
        scale_bytes: u64,
        policy: ScalePreloadPolicy,
        host_budget_bytes: u64,
        host_total_bytes: u64,
    ) -> Self {
        match policy {
            ScalePreloadPolicy::CapBytes(cap_bytes) => {
                let reason = if scales == 0 { "no separate per-row scales" }
                    else if cap_bytes == 0 { "disabled" }
                    else if scale_bytes > cap_bytes { "all scale tensors exceed preload cap" }
                    else if scale_bytes > host_budget_bytes { "all scale tensors exceed available host budget" }
                    else { "all scale tensors admitted" };
                let preloaded = if scales > 0 && cap_bytes > 0 && scale_bytes <= cap_bytes && scale_bytes <= host_budget_bytes { scales } else { 0 };
                Self {
                    mapped: tables.saturating_sub(preloaded),
                    preloaded,
                    scale_bytes,
                    preloaded_bytes: if preloaded > 0 { scale_bytes } else { 0 },
                    cap_bytes,
                    auto_scale_preload: false,
                    table_bytes: 0,
                    host_budget_bytes,
                    reason: reason.into(),
                }
            }
            ScalePreloadPolicy::Auto => {
                let (preloaded, cap_bytes, reason) = if scales == 0 || scale_bytes == 0 {
                    (0, 0, "no separate per-row scales")
                } else if host_total_bytes < AUTO_HOST_RAM_THRESHOLD_BYTES {
                    (0, 0, "host MemTotal below 60 GiB (64 GB installed) auto scale preload threshold")
                } else if scale_bytes > AUTO_SCALE_PRELOAD_CAP_BYTES {
                    (0, AUTO_SCALE_PRELOAD_CAP_BYTES, "all scale tensors exceed 8 GiB auto scale preload cap")
                } else if scale_bytes > host_budget_bytes {
                    (0, AUTO_SCALE_PRELOAD_CAP_BYTES, "all scale tensors exceed available host budget")
                } else {
                    (scales, AUTO_SCALE_PRELOAD_CAP_BYTES, "auto scale preload admitted (8 GiB cap, host MemTotal >= 60 GiB / 64 GB installed)")
                };
                Self {
                    mapped: tables.saturating_sub(preloaded),
                    preloaded,
                    scale_bytes,
                    preloaded_bytes: if preloaded > 0 { scale_bytes } else { 0 },
                    cap_bytes,
                    auto_scale_preload: true,
                    table_bytes: 0,
                    host_budget_bytes,
                    reason: reason.into(),
                }
            }
        }
    }

    /// Preload every table instead, rows and scales (`table_bytes` in all), when
    /// they fit the same explicit cap and the host budget. Under
    /// [`ScalePreloadPolicy::Auto`], full row tables are never promoted; only
    /// `table_bytes` is recorded and the scale decision stands. Otherwise a cap
    /// that holds the tables but a budget that does not says so.
    pub fn admit_tables(mut self, table_bytes: u64) -> Self {
        self.table_bytes = table_bytes;
        if self.auto_scale_preload
            || self.cap_bytes == 0
            || table_bytes == 0
            || table_bytes > self.cap_bytes
            || self.mapped + self.preloaded == 0
        {
            return self;
        }
        if table_bytes > self.host_budget_bytes {
            self.reason = format!("all tables exceed available host budget; {}", self.reason);
            return self;
        }
        self.preloaded += std::mem::take(&mut self.mapped);
        self.preloaded_bytes = table_bytes;
        self.reason = "all tables admitted".into();
        self
    }

    /// Every table (rows and scales) is held in host memory.
    pub fn tables_preloaded(&self) -> bool {
        !self.auto_scale_preload
            && self.table_bytes > 0
            && self.mapped == 0
            && self.preloaded > 0
            && self.preloaded_bytes == self.table_bytes
    }

    pub fn label(&self) -> String {
        if self.preloaded == 0 { format!("PLE {} mapped", self.mapped) }
        else if self.mapped == 0 { format!("PLE {} preloaded", self.preloaded) }
        else { format!("PLE {} mapped / {} preloaded", self.mapped, self.preloaded) }
    }

    pub fn fallback(&mut self, error: &impl std::fmt::Display) {
        let what = if self.tables_preloaded() { "table" } else { "scale" };
        self.mapped += self.preloaded;
        self.preloaded = 0;
        self.preloaded_bytes = 0;
        self.reason = format!("{what} preload unavailable: {error}");
    }

    /// Suppress local host preload (e.g. when Spark RemoteArena Engram serves the tables),
    /// returning any preloaded entries to `mapped`, zeroing `preloaded_bytes`, and recording
    /// `reason` unconditionally so admission and runtime always produce identical state.
    pub fn suppress_preload(&mut self, reason: &str) {
        if self.preloaded > 0 {
            self.mapped += std::mem::take(&mut self.preloaded);
            self.preloaded_bytes = 0;
        }
        self.reason = reason.into();
    }
}

/// Startup admission: live available RAM, bounded by every cgroup ancestor,
/// with the same ten-percent headroom used by the host prefix-cache budget.
/// Once allocated, the anonymous buffers are charged by the OS to subsequent
/// prefix-cache admission, not subtracted a second time.
pub fn host_budget_bytes() -> Result<u64> {
    let (total, available) = host_memory()?;
    Ok(available.saturating_sub(total / 10))
}

pub fn injected_host_memory() -> Result<Option<(u64, u64)>> {
    #[cfg(feature = "test-support")]
    if let Some(value) = std::env::var_os("CUTEAFD_TEST_HOST") {
        use anyhow::{ensure, Context};
        #[derive(serde::Deserialize)]
        struct InjectedHost {
            host_ram: (u64, u64),
        }
        let host: InjectedHost =
            serde_json::from_str(value.to_str().context("CUTEAFD_TEST_HOST must be UTF-8")?)
                .context("invalid CUTEAFD_TEST_HOST")?;
        ensure!(
            host.host_ram.0 > 0 && host.host_ram.1 <= host.host_ram.0,
            "CUTEAFD_TEST_HOST requires positive total RAM and available <= total"
        );
        return Ok(Some(host.host_ram));
    }
    Ok(None)
}

/// Live host/cgroup capacity before coordinator allocations.
pub fn host_memory() -> Result<(u64, u64)> {
    if let Some(memory) = injected_host_memory()? { return Ok(memory); }
    cuteafd_ffi::host_memory()
}

/// Credit this process's anonymous RSS when a recipe charges its full envelope.
/// File-backed RSS may already be reclaimable in MemAvailable; shared memory is
/// conservatively left in the occupied baseline.
pub fn host_memory_before_process() -> Result<(u64, u64)> {
    if let Some(memory) = injected_host_memory()? { return Ok(memory); }
    let memory = host_memory()?;
    let status = std::fs::read_to_string("/proc/self/status")?;
    normalize_process_rss(memory, &status)
}

fn normalize_process_rss((total, available): (u64, u64), status: &str) -> Result<(u64, u64)> {
    use anyhow::{Context, ensure};
    ensure!(available <= total, "host available exceeds total");
    let mut value = status.lines().find_map(|line| line.strip_prefix("RssAnon:"))
        .context("process status missing RssAnon")?.split_whitespace();
    let rss = value.next().context("process RSS missing value")?.parse::<u64>()?
        .checked_mul(1024).context("process RSS overflow")?;
    ensure!(value.next() == Some("kB") && value.next().is_none(), "invalid process RSS units");
    let external_occupied = total.saturating_sub(available).saturating_sub(rss);
    Ok((total, total - external_occupied))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn live_host_probe_without_test_override() {
        const CHILD: &str = "CUTEAFD_HOST_PROBE_CHILD";
        if std::env::var_os(CHILD).is_some() {
            let (total, available) = host_memory().expect("live host/cgroup probe");
            assert!(available <= total);
            let (total, available) = host_memory_before_process().expect("live whole-process probe");
            assert!(available <= total);
            return;
        }
        // Isolate environment changes from parallel tests. A non-test-support build
        // must also ignore even malformed injection rather than parsing it.
        for injected in [false, true] {
            if injected && cfg!(feature = "test-support") { continue; }
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command.args(["--exact", "formats::mapped_preload::tests::live_host_probe_without_test_override"])
                .env(CHILD, "1").env_remove("CUTEAFD_TEST_HOST");
            if injected { command.env("CUTEAFD_TEST_HOST", "invalid and ignored outside test-support"); }
            let output = command.output().unwrap();
            assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
        }
    }

    #[test]
    fn whole_process_recipe_credits_only_existing_anonymous_rss() {
        let mixed = "VmRSS: 12 kB\nRssAnon: 4 kB\nRssFile: 6 kB\nRssShmem: 2 kB\n";
        assert_eq!(normalize_process_rss((16384, 4096), mixed).unwrap(), (16384, 8192));
        let reclaimable = "VmRSS: 12 kB\nRssAnon: 0 kB\nRssFile: 10 kB\nRssShmem: 2 kB\n";
        assert_eq!(normalize_process_rss((16384, 4096), reclaimable).unwrap(), (16384, 4096));
        assert_eq!(normalize_process_rss((16384, 12288), "RssAnon: 8 kB\n").unwrap(), (16384, 16384));
        assert!(normalize_process_rss((16384, 4096), "RssAnon: 4 bytes\n").is_err());
        assert!(normalize_process_rss((16384, 4096), "VmRSS: 4 kB\n").is_err());
    }
    #[test]
    fn all_or_nothing_cap_and_host_admission() {
        let bytes = 6 << 30;
        let cap = 8 << 30;
        let admitted = MappedPlacement::resolve(4, 2, bytes, cap, bytes);
        assert_eq!(admitted.label(), "PLE 2 mapped / 2 preloaded");
        assert_eq!(admitted.preloaded_bytes, bytes);
        for (cap, host) in [(DEFAULT_CAP_BYTES, bytes), (bytes - 1, bytes), (cap, bytes - 1)] {
            let rejected = MappedPlacement::resolve(4, 2, bytes, cap, host);
            assert_eq!(rejected.label(), "PLE 4 mapped");
            assert_eq!(rejected.preloaded_bytes, 0);
        }
        assert_eq!(MappedPlacement::resolve(2, 0, 0, DEFAULT_CAP_BYTES, 0).label(), "PLE 2 mapped");
    }

    #[test]
    fn one_cap_takes_every_table_when_all_fit_else_the_scales() {
        let (scales, tables) = (6u64 << 30, 200u64 << 30);
        let place = |cap: u64, host: u64| MappedPlacement::resolve(4, 2, scales, cap, host).admit_tables(tables);
        let all = place(tables, tables);
        assert_eq!((all.label().as_str(), all.preloaded_bytes, all.reason.as_str()),
            ("PLE 4 preloaded", tables, "all tables admitted"));
        assert!(all.tables_preloaded());
        // A cap below the tables keeps today's scale decision, unchanged.
        let scale_only = place(tables - 1, tables);
        assert_eq!((scale_only.label().as_str(), scale_only.preloaded_bytes, scale_only.reason.as_str()),
            ("PLE 2 mapped / 2 preloaded", scales, "all scale tensors admitted"));
        assert!(!scale_only.tables_preloaded());
        // A cap that holds the tables but a host that cannot falls back to the scales and says why.
        let short = place(tables, tables - 1);
        assert_eq!((short.label().as_str(), short.preloaded_bytes), ("PLE 2 mapped / 2 preloaded", scales));
        assert_eq!(short.reason, "all tables exceed available host budget; all scale tensors admitted");
        let off = place(DEFAULT_CAP_BYTES, tables);
        assert_eq!((off.label().as_str(), off.reason.as_str()), ("PLE 4 mapped", "disabled"));
        // A runtime that cannot preload rows passes no table bytes: the scale policy alone.
        let unsupported = MappedPlacement::resolve(4, 2, scales, tables, tables).admit_tables(0);
        assert_eq!(unsupported.label(), "PLE 2 mapped / 2 preloaded");
        let mut failed = all;
        failed.fallback(&"injected");
        assert_eq!((failed.label().as_str(), failed.preloaded_bytes), ("PLE 4 mapped", 0));
        assert_eq!(failed.reason, "table preload unavailable: injected");

        // `suppress_preload` clears preloaded bytes and sets the reason identically whether
        // entries were previously preloaded or already mapped (idempotent across admission/runtime).
        let mut suppressed_from_preloaded = place(tables, tables);
        suppressed_from_preloaded.suppress_preload("suppressed by ENGRAM_PLACEMENT=spark");
        assert_eq!(
            (
                suppressed_from_preloaded.mapped,
                suppressed_from_preloaded.preloaded,
                suppressed_from_preloaded.preloaded_bytes,
                suppressed_from_preloaded.reason.as_str(),
            ),
            (4, 0, 0, "suppressed by ENGRAM_PLACEMENT=spark")
        );
        let mut suppressed_from_mapped = off;
        suppressed_from_mapped.suppress_preload("suppressed by ENGRAM_PLACEMENT=spark");
        assert_eq!(
            (
                suppressed_from_mapped.mapped,
                suppressed_from_mapped.preloaded,
                suppressed_from_mapped.preloaded_bytes,
                suppressed_from_mapped.reason.as_str(),
            ),
            (4, 0, 0, "suppressed by ENGRAM_PLACEMENT=spark")
        );
    }

    #[test]
    fn auto_policy_preloads_only_separate_scales_up_to_8_gib_at_or_above_60_gib() {
        let (scales, tables) = (6u64 << 30, 189u64 << 30);
        let host_48g = 48u64 << 30;
        let below_60g = AUTO_HOST_RAM_THRESHOLD_BYTES - (100 << 20); // ~59.9 GiB
        let exact_60g = AUTO_HOST_RAM_THRESHOLD_BYTES;
        let real_64gb_host = (62u64 << 30) + (512 << 20); // ~62.5 GiB MemTotal on a 64 GB machine
        let host_63_9g = (64u64 << 30) - (100 << 20);
        let host_512g = 512u64 << 30;

        // Below 60 GiB (48 GiB, 59.9 GiB, and 60 GiB - 1 B): stays mapped-only with cap_bytes = 0.
        for total in [host_48g, below_60g, exact_60g - 1] {
            let p = MappedPlacement::resolve_with_policy(
                4,
                2,
                scales,
                ScalePreloadPolicy::Auto,
                total,
                total,
            )
            .admit_tables(tables);
            assert!(p.auto_scale_preload);
            assert_eq!((p.mapped, p.preloaded, p.preloaded_bytes, p.cap_bytes, p.table_bytes), (4, 0, 0, 0, tables));
            assert!(!p.tables_preloaded());
            assert_eq!(p.reason, "host MemTotal below 60 GiB (64 GB installed) auto scale preload threshold");
        }

        // At 60 GiB, real 64 GB host (~62.5 GiB MemTotal), and 63.9 GiB: effective cap is 8 GiB,
        // admitting 6 GiB separate scale tensors only.
        for total in [exact_60g, real_64gb_host, host_63_9g] {
            let admitted = MappedPlacement::resolve_with_policy(
                4,
                2,
                scales,
                ScalePreloadPolicy::Auto,
                50u64 << 30,
                total,
            )
            .admit_tables(tables);
            assert!(admitted.auto_scale_preload);
            assert_eq!(
                (admitted.mapped, admitted.preloaded, admitted.preloaded_bytes, admitted.cap_bytes, admitted.table_bytes),
                (2, 2, scales, AUTO_SCALE_PRELOAD_CAP_BYTES, tables)
            );
            assert!(!admitted.tables_preloaded());
            assert_eq!(admitted.reason, "auto scale preload admitted (8 GiB cap, host MemTotal >= 60 GiB / 64 GB installed)");
        }

        // Exact 8 GiB scale boundary is admitted; 8 GiB + 1 B and 9 GiB scales are REJECTED by
        // the 8 GiB auto cap even on a 512 GiB host, while an explicit 12 GiB cap admits them.
        let exact_8g = MappedPlacement::resolve_with_policy(
            4,
            2,
            AUTO_SCALE_PRELOAD_CAP_BYTES,
            ScalePreloadPolicy::Auto,
            460u64 << 30,
            host_512g,
        )
        .admit_tables(tables);
        assert_eq!(
            (exact_8g.mapped, exact_8g.preloaded, exact_8g.preloaded_bytes, exact_8g.cap_bytes),
            (2, 2, AUTO_SCALE_PRELOAD_CAP_BYTES, AUTO_SCALE_PRELOAD_CAP_BYTES)
        );
        for oversize_scales in [AUTO_SCALE_PRELOAD_CAP_BYTES + 1, 9u64 << 30] {
            let rejected = MappedPlacement::resolve_with_policy(
                4,
                2,
                oversize_scales,
                ScalePreloadPolicy::Auto,
                460u64 << 30,
                host_512g,
            )
            .admit_tables(tables);
            assert!(rejected.auto_scale_preload);
            assert_eq!(
                (rejected.mapped, rejected.preloaded, rejected.preloaded_bytes, rejected.cap_bytes),
                (4, 0, 0, AUTO_SCALE_PRELOAD_CAP_BYTES)
            );
            assert_eq!(rejected.reason, "all scale tensors exceed 8 GiB auto scale preload cap");

            let explicit_12g = MappedPlacement::resolve_with_policy(
                4,
                2,
                oversize_scales,
                ScalePreloadPolicy::CapBytes(12u64 << 30),
                460u64 << 30,
                host_512g,
            )
            .admit_tables(tables);
            assert!(!explicit_12g.auto_scale_preload);
            assert_eq!(
                (explicit_12g.mapped, explicit_12g.preloaded, explicit_12g.preloaded_bytes),
                (2, 2, oversize_scales)
            );
        }

        // Even on 512 GiB host RAM (and even when total table_bytes < 8 GiB!), `auto` NEVER
        // promotes full row tables in `admit_tables`.
        for small_or_large_tables in [7u64 << 30, tables] {
            let ample_512g = MappedPlacement::resolve_with_policy(
                4,
                2,
                scales,
                ScalePreloadPolicy::Auto,
                460u64 << 30,
                host_512g,
            )
            .admit_tables(small_or_large_tables);
            assert!(ample_512g.auto_scale_preload);
            assert_eq!(
                (ample_512g.mapped, ample_512g.preloaded, ample_512g.preloaded_bytes, ample_512g.table_bytes),
                (2, 2, scales, small_or_large_tables)
            );
            assert!(!ample_512g.tables_preloaded());
        }
        let ample_512g = MappedPlacement::resolve_with_policy(
            4,
            2,
            scales,
            ScalePreloadPolicy::Auto,
            460u64 << 30,
            host_512g,
        )
        .admit_tables(tables);

        // Host >= 60 GiB but available budget cannot hold scales: stays mapped-only.
        let tight_budget = MappedPlacement::resolve_with_policy(
            4,
            2,
            scales,
            ScalePreloadPolicy::Auto,
            scales - 1,
            exact_60g,
        )
        .admit_tables(tables);
        assert_eq!(
            (tight_budget.mapped, tight_budget.preloaded, tight_budget.preloaded_bytes),
            (4, 0, 0)
        );
        assert_eq!(tight_budget.reason, "all scale tensors exceed available host budget");

        // Interleaved format (`scales == 0`, e.g. StridedPLE): stays mapped-only even on 512 GiB.
        let interleaved = MappedPlacement::resolve_with_policy(
            2,
            0,
            0,
            ScalePreloadPolicy::Auto,
            460u64 << 30,
            host_512g,
        )
        .admit_tables(tables);
        assert_eq!(
            (interleaved.mapped, interleaved.preloaded, interleaved.preloaded_bytes, interleaved.table_bytes),
            (2, 0, 0, tables)
        );
        assert_eq!(interleaved.reason, "no separate per-row scales");
        assert!(!interleaved.tables_preloaded());

        // Explicit CapBytes(0) disables even on 512 GiB host.
        let disabled = MappedPlacement::resolve_with_policy(
            4,
            2,
            scales,
            ScalePreloadPolicy::CapBytes(0),
            460u64 << 30,
            host_512g,
        )
        .admit_tables(tables);
        assert!(!disabled.auto_scale_preload);
        assert_eq!((disabled.mapped, disabled.preloaded, disabled.preloaded_bytes), (4, 0, 0));
        assert_eq!(disabled.reason, "disabled");

        // Suppress clears auto preload cleanly.
        let mut suppressed = ample_512g.clone();
        suppressed.suppress_preload("suppressed by ENGRAM_PLACEMENT=spark");
        assert_eq!(
            (suppressed.mapped, suppressed.preloaded, suppressed.preloaded_bytes),
            (4, 0, 0)
        );

        // Serde backwards compatibility: explicit JSON omits `auto_scale_preload`; old JSON without
        // it deserializes with `auto_scale_preload == false`; auto JSON roundtrips cleanly.
        let explicit_json = serde_json::to_value(&disabled).unwrap();
        assert!(explicit_json.get("auto_scale_preload").is_none());
        let restored_explicit: MappedPlacement = serde_json::from_value(explicit_json).unwrap();
        assert_eq!(restored_explicit, disabled);
        let auto_json = serde_json::to_value(&ample_512g).unwrap();
        assert_eq!(auto_json["auto_scale_preload"], serde_json::Value::Bool(true));
        let restored_auto: MappedPlacement = serde_json::from_value(auto_json).unwrap();
        assert_eq!(restored_auto, ample_512g);
    }
}
