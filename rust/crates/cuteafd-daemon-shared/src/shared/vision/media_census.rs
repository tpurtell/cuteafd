//! Cold-path diagnostics only. /proc counters are sequential, host-wide witnesses,
//! never a substitute for the worker's admission read or the allocation ledger.
use cuteafd_ffi::memory_ledger::{self, Space};
use std::{fs, sync::LazyLock, time::Instant};

fn now_ns() -> u64 {
    static START: LazyLock<Instant> = LazyLock::new(Instant::now);
    START.elapsed().as_nanos() as u64
}

// Preserve unavailable counters as null. In particular, older kernels may
// expose only a subset of the direct/kswapd and anon/file breakdowns.
fn counter(text: &str, key: &str, kib: bool) -> Option<u64> {
    let mut matches = text
        .lines()
        .map(str::split_whitespace)
        .filter(|fields| fields.clone().next() == Some(key));
    let mut fields = matches.next()?;
    let raw = fields.nth(1)?.parse::<u64>().ok()?;
    let value = if kib {
        if fields.next()? != "kB" {
            return None;
        }
        raw.checked_mul(1024)?
    } else {
        raw
    };
    (fields.next().is_none() && matches.next().is_none()).then_some(value)
}

fn counters() -> serde_json::Value {
    let mem = fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let vm = fs::read_to_string("/proc/vmstat").unwrap_or_default();
    let groups = cuteafd_ffi::cgroup_memory_census().ok().map(|groups| {
        groups.into_iter().filter(|group| group.version == 2).map(|group| {
            let stat = fs::read_to_string(std::path::Path::new(&group.path).join("memory.stat")).unwrap_or_default();
            serde_json::json!({
                "path": group.path, "current_bytes": group.current_bytes,
                "anon_bytes": counter(&stat, "anon", false), "file_bytes": counter(&stat, "file", false),
            })
        }).collect::<Vec<_>>()
    });
    let mut pages = serde_json::Map::new();
    for key in [
        "pgscan_kswapd",
        "pgscan_direct",
        "pgsteal_kswapd",
        "pgsteal_direct",
        "pgscan_anon",
        "pgscan_file",
        "pgsteal_anon",
        "pgsteal_file",
    ] {
        pages.insert(key.into(), counter(&vm, key, false).into());
    }
    serde_json::json!({
        "available_bytes": counter(&mem, "MemAvailable:", true),
        "cached_bytes": counter(&mem, "Cached:", true),
        "anon_bytes": counter(&mem, "AnonPages:", true),
        "vmstat_pages": pages, "cgroup_v2": groups,
    })
}

pub(crate) struct Probe {
    pub enabled: bool,
    pub device: Option<i32>,
    pub worker: Option<(usize, u64)>,
}

impl Probe {
    pub(super) fn vision(device: i32) -> Self {
        Self {
            enabled: std::env::var("CUTEAFD_GRAPH_CENSUS").is_ok_and(|v| v == "1"),
            device: Some(device),
            worker: None,
        }
    }

    pub fn mark(&self, phase: &str, reserved_bytes: Option<u64>) {
        if self.enabled {
            self.log(phase, reserved_bytes, None);
        }
    }

    pub fn read<E>(
        &self,
        phase: &str,
        reserved_bytes: Option<u64>,
        query: impl FnOnce() -> Result<(usize, usize), E>,
    ) -> Result<(usize, usize), E> {
        if !self.enabled {
            return query();
        }
        let start = now_ns();
        let sample = query()?;
        self.log(phase, reserved_bytes, Some((start, sample.0)));
        Ok(sample)
    }

    fn log(&self, phase: &str, reserved_bytes: Option<u64>, sample: Option<(u64, usize)>) {
        let at = now_ns();
        let host = counters();
        let ledger = memory_ledger::snapshot();
        let record = serde_json::json!({
            "phase": phase, "pid": std::process::id(), "device": self.device,
            "rank": self.worker.map(|w| w.0), "worker_session_id": self.worker.map(|w| w.1),
            "query_start_ns": sample.map(|s| s.0), "boundary_ns": at, "end_ns": now_ns(),
            "allocatable_free_bytes": sample.map(|s| s.1), "reserved_bytes": reserved_bytes,
            "tracked_device_bytes": self.device.map(|d| ledger.total(Space::Device, d)),
            "tracked_pinned_bytes": ledger.total(Space::Pinned, -1), "host": host,
        });
        tracing::info!(target: "cuteafd::spark_memory", %record, "Media memory boundary");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_counters_keep_units_and_missing_data() {
        let mem = "Cached: 12 kB\nSwapCached: 21 kB\n";
        assert_eq!(counter(mem, "Cached:", true), Some(12288));
        assert_eq!(counter(mem, "Cached:", false), None);
        assert_eq!(
            counter("Cached: 18446744073709551615 kB", "Cached:", true),
            None
        );
        let vm = "pgsteal_file 4\npgsteal_anon 0\n";
        assert_eq!(counter(vm, "pgsteal_file", false), Some(4));
        assert_eq!(counter(vm, "pgsteal_anon", false), Some(0));
        assert_eq!(counter(vm, "pgscan_file", false), None);
        assert_eq!(counter("file 1\nfile 2", "file", false), None);
    }

    #[test]
    fn admission_is_always_one_live_read() {
        for enabled in [false, true] {
            let probe = Probe {
                enabled,
                device: Some(0),
                worker: Some((1, 3)),
            };
            let mut reads = 0;
            let result = probe.read("pre_media", None, || {
                reads += 1;
                Ok::<_, ()>((123, 456))
            });
            assert_eq!(result, Ok((123, 456)));
            assert_eq!(reads, 1);
            assert_eq!(
                probe.read("rendezvous", Some(64), || Err("failed")),
                Err("failed")
            );
        }
    }
}
