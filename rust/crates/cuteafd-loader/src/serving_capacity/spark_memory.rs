//! Idle GB10 unified-memory capacity. Never substitute CUDA free or MemFree.
use anyhow::{bail, Context, Result};
use std::sync::OnceLock;

pub const INVENTORY: &str = include_str!("spark_memory.json");
pub const SERVING_HOSTS: [&str; 6] = ["ostrich", "dodo", "emu", "kiwi", "rhea", "moa"];

/// Normalizes a Spark endpoint or host string (`HOST`, `HOST:PORT`, `[IPV6]:PORT`, or
/// canonical `10.55.{0,1}.{1..6}` fabric IP) into a physical host identity so both
/// census lookup and `--vision-peers` -> `--peers` matching agree across lanes and ports.
pub fn normalize_host_identity(endpoint: &str) -> Result<String> {
    let trimmed = endpoint.trim();
    anyhow::ensure!(!trimmed.is_empty(), "missing physical Spark host identity");
    let host = if let Some(rest) = trimmed.strip_prefix('[') {
        let (addr, _) = rest
            .split_once(']')
            .with_context(|| format!("invalid bracketed Spark host identity {endpoint:?}"))?;
        addr
    } else if trimmed.matches(':').count() == 1 {
        trimmed.split_once(':').map_or(trimmed, |(h, _)| h)
    } else {
        trimmed
    };
    let host = host.trim();
    anyhow::ensure!(!host.is_empty(), "missing physical Spark host identity");
    let lower = host.to_ascii_lowercase();
    let canonical = (0..6)
        .find(|rank| {
            lower == format!("10.55.0.{}", rank + 1) || lower == format!("10.55.1.{}", rank + 1)
        })
        .map_or(lower, |rank| SERVING_HOSTS[rank].to_owned());
    Ok(canonical)
}

fn raw_census_parts(host: &str) -> Result<(u64, u64)> {
    static TABLE: OnceLock<serde_json::Value> = OnceLock::new();
    let table = TABLE.get_or_init(|| serde_json::from_str(INVENTORY).expect("checked-in Spark inventory"));
    let host = normalize_host_identity(host)?;
    anyhow::ensure!(table["hosts"][&host]["serving"] != false,
        "Spark {host} is build-only (serving_capacity/spark_memory.json)");
    let kib = table["hosts"][&host]["mem_available_kib"].as_u64()
        .with_context(|| format!("missing idle MemAvailable measurement for Spark {host} in serving_capacity/spark_memory.json; supply --spark-memory-cap"))?;
    let bytes = kib.checked_mul(1024).context("Spark MemAvailable bytes overflow")?;
    if bytes == 0 { bail!("empty MemAvailable measurement for Spark {host}"); }
    capacity_parts(bytes, &table["hosts"][&host]["carveout_bytes"])
}

/// Idle `(MemAvailable, carveout)` from the checked-in Spark census; `carveout` is `0` when
/// `--spark-carveout off` is active.
pub fn census_parts(host: &str) -> Result<(u64, u64)> {
    measured_parts_for(host, 0, 1)
}

/// Idle `(MemAvailable, carveout)` for physical `rank` among `expert_ranks` expert-holding ranks:
/// non-expert ranks (`rank >= expert_ranks`) and `--spark-carveout off` receive `carveout = 0`.
pub fn measured_parts_for(host: &str, rank: usize, expert_ranks: usize) -> Result<(u64, u64)> {
    Ok(effective_parts(raw_census_parts(host)?, rank, expert_ranks))
}

pub fn measured_bytes(host: &str) -> Result<u64> {
    measured_bytes_for(host, 0, 1)
}

pub fn measured_bytes_for(host: &str, rank: usize, expert_ranks: usize) -> Result<u64> {
    Ok(credited(raw_census_parts(host)?, rank, expert_ranks))
}

pub fn serving_parts() -> Vec<(u64, u64)> {
    serving_parts_for(SERVING_HOSTS.len())
}

pub fn serving_parts_for(expert_ranks: usize) -> Vec<(u64, u64)> {
    SERVING_HOSTS.iter().enumerate().map(|(rank, host)|
        measured_parts_for(host, rank, expert_ranks).expect("measured serving pool")).collect()
}

pub fn serving_bytes() -> Vec<u64> {
    serving_bytes_for(SERVING_HOSTS.len())
}

pub fn serving_bytes_for(expert_ranks: usize) -> Vec<u64> {
    SERVING_HOSTS.iter().enumerate().map(|(rank, host)|
        measured_bytes_for(host, rank, expert_ranks).expect("measured serving pool")).collect()
}

static LIVE: OnceLock<Vec<(u64, u64)>> = OnceLock::new();

fn effective_parts((available, carveout): (u64, u64), rank: usize, expert_ranks: usize) -> (u64, u64) {
    let carveout = if rank < expert_ranks && cuteafd_ffi_attic_enabled() { carveout } else { 0 };
    (available, carveout)
}

/// Capacity of physical rank `rank` among `expert_ranks` expert-holding ranks:
/// only those hold a routed-expert arena, the one owner the carveout backs, so
/// a media-only rank past the expert world gets `MemAvailable` alone.
fn credited(parts: (u64, u64), rank: usize, expert_ranks: usize) -> u64 {
    let (available, carveout) = effective_parts(parts, rank, expert_ranks);
    available.saturating_add(carveout)
}

/// Per-rank capacities with the carveout credited to the first `expert_ranks`.
pub fn sample_bytes_for(samples: &str, expert_ranks: usize) -> Result<Vec<u64>> {
    Ok(raw_sample_parts(samples)?.into_iter().enumerate()
        .map(|(rank, parts)| credited(parts, rank, expert_ranks)).collect())
}

/// Per-rank `(MemAvailable, carveout)` with the carveout credited to the first `expert_ranks`
/// while enabled (`--spark-carveout off` zeroes every rank's carveout).
pub fn sample_parts_for(samples: &str, expert_ranks: usize) -> Result<Vec<(u64, u64)>> {
    Ok(raw_sample_parts(samples)?.into_iter().enumerate()
        .map(|(rank, parts)| effective_parts(parts, rank, expert_ranks)).collect())
}

/// Per-rank Spark capacity: idle `MemAvailable` plus the GB10 display carveout
/// a validated spark-attic would lend this host's routed-expert arena
/// (`carveout_bytes`, absent or 0 where none is reachable; #2546). The
/// carveout lies outside `MemAvailable`, so the two never overlap; the worker
/// maps it only into its routed-expert arena, so it never backs another owner.
pub fn sample_bytes(samples: &str) -> Result<Vec<u64>> {
    sample_bytes_for(samples, usize::MAX)
}

/// `(MemAvailable, carveout)` per rank; the carveout counts only while enabled.
pub fn sample_parts(samples: &str) -> Result<Vec<(u64, u64)>> {
    sample_parts_for(samples, usize::MAX)
}

// CLI parsing can install the measurements before the family's final policy is resolved.
fn raw_sample_parts(samples: &str) -> Result<Vec<(u64, u64)>> {
    let rows: Vec<serde_json::Value> = serde_json::from_str(samples)?;
    anyhow::ensure!(!rows.is_empty() && rows.len() <= 8, "Spark samples require 1..8 ranks");
    rows.iter().map(|row| {
        let bytes = row["bytes"].as_u64().filter(|bytes| *bytes > 0)
            .context("missing positive idle MemAvailable sample")?;
        anyhow::ensure!(row["boot_id"].as_str().is_some_and(|id| !id.is_empty())
            && row["age_seconds"].as_f64().is_some_and(|age| age >= 0.0),
            "Spark sample requires boot_id and age_seconds");
        // Idle pre-vision sample invariant: fail closed if a caller supplies a non-idle sample
        // so Spark vision tower / expert deductions never double-count occupied memory.
        if let Some(idle) = row.get("idle").filter(|value| !value.is_null()) {
            anyhow::ensure!(
                idle.as_bool() == Some(true),
                "Spark sample must be an idle pre-vision measurement (idle={idle})"
            );
        }
        if let Some(source) = row.get("source").filter(|value| !value.is_null()) {
            let text = source.as_str().context("Spark sample source must be a string")?;
            anyhow::ensure!(
                text.to_ascii_lowercase().contains("idle"),
                "Spark sample source must be an idle pre-vision MemAvailable measurement, got {text:?}"
            );
        }
        capacity_parts(bytes, &row["carveout_bytes"])
    }).collect()
}

fn capacity_parts(bytes: u64, carveout: &serde_json::Value) -> Result<(u64, u64)> {
    let carveout = match carveout {
        serde_json::Value::Null => 0,
        value => value.as_u64().context("carveout_bytes must be a byte count")?,
    };
    anyhow::ensure!(carveout % (2 << 20) == 0, "carveout_bytes must be whole 2 MiB slices");
    Ok((bytes, carveout))
}

/// `--spark-carveout off` (process-wide) plans without the carveout.
fn cuteafd_ffi_attic_enabled() -> bool { CARVEOUT_ENABLED.load(std::sync::atomic::Ordering::SeqCst) }
static CARVEOUT_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
pub fn set_carveout_enabled(enabled: bool) { CARVEOUT_ENABLED.store(enabled, std::sync::atomic::Ordering::SeqCst); }

pub fn install_samples(samples: &str) -> Result<()> {
    let bytes = raw_sample_parts(samples)?;
    if let Some(current) = LIVE.get() {
        anyhow::ensure!(*current == bytes, "Spark samples already installed with different capacities");
        return Ok(());
    }
    LIVE.set(bytes).map_err(|_| anyhow::anyhow!("Spark samples already installed"))
}

/// Live capacities of the first `ranks` physical ranks, all of them expert ranks.
pub fn live_bytes(ranks: usize) -> Result<Option<Vec<u64>>> { live_bytes_for(ranks, ranks) }

/// Live `(MemAvailable, carveout)` parts of the first `ranks` physical ranks, all expert ranks.
pub fn live_parts(ranks: usize) -> Result<Option<Vec<(u64, u64)>>> { live_parts_for(ranks, ranks) }

/// Live `(MemAvailable, carveout)` parts of `ranks` physical ranks, the first `expert_ranks`
/// credited the carveout while enabled.
pub fn live_parts_for(ranks: usize, expert_ranks: usize) -> Result<Option<Vec<(u64, u64)>>> {
    LIVE.get().map(|bytes| {
        anyhow::ensure!(bytes.len() >= ranks, "missing live Spark rank measurement: need {ranks}, have {}", bytes.len());
        Ok(bytes[..ranks].iter().enumerate().map(|(rank, parts)| effective_parts(*parts, rank, expert_ranks)).collect())
    }).transpose()
}

/// Live capacities of `ranks` physical ranks, the first `expert_ranks` credited the carveout.
pub fn live_bytes_for(ranks: usize, expert_ranks: usize) -> Result<Option<Vec<u64>>> {
    Ok(live_parts_for(ranks, expert_ranks)?.map(|parts| {
        parts.into_iter().map(|(available, carveout)| available.saturating_add(carveout)).collect()
    }))
}

pub fn apply_rank_budgets(budgets: &mut [crate::placement::planner::Budget], bytes: &[u64]) -> Result<()> {
    for budget in budgets {
        if let Some(rank) = budget.locations.iter().find_map(|location| match location.device {
            crate::placement::planner::Device::Spark(rank) => Some(rank as usize), _ => None,
        }) {
            let capacity = *bytes.get(rank).filter(|bytes| **bytes > 0)
                .with_context(|| format!("missing measured capacity for Spark rank {rank}"))?;
            budget.physical_bytes = capacity;
            budget.logical_bytes = capacity;
        }
    }
    Ok(())
}

/// Resolve every physical role; non-expert ranks require a live sample or endpoint identity.
pub fn runtime_physical_bytes(peers: &[String], ranks: usize) -> Result<Vec<u64>> {
    if let Some(bytes) = cuteafd_core::memory_policy::MemoryPolicy::current().spark_cap {
        return Ok(vec![bytes; ranks]);
    }
    if let Some(bytes) = live_bytes_for(ranks, peers.len().min(ranks))? { return Ok(bytes); }
    anyhow::ensure!(peers.len() >= ranks, "missing host identity for physical Spark rank {}", peers.len());
    runtime_bytes(&peers[..ranks])
}

/// Per-rank `(MemAvailable, carveout)` parts for runtime coordinators.
///
/// Under explicit `SPARK_MEMORY_CAP` or `--spark-carveout off`, `carveout` is strictly `0` so
/// explicit caps are never double-credited with GB10 display carveout.
pub fn runtime_parts(peers: &[String]) -> Result<Vec<(u64, u64)>> {
    let explicit = cuteafd_core::memory_policy::MemoryPolicy::current().spark_cap;
    if let Some(bytes) = explicit { return Ok(vec![(bytes, 0); peers.len()]); }
    if let Some(parts) = live_parts(peers.len())? { return Ok(parts); }
    peers.iter().map(|peer| census_parts(peer)).collect()
}

/// Runtime coordinators consume the same measured capacities as their launch plan.
pub fn runtime_bytes(peers: &[String]) -> Result<Vec<u64>> {
    Ok(runtime_parts(peers)?.into_iter()
        .map(|(available, carveout)| available.saturating_add(carveout))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_samples_are_per_rank_and_missing_measurements_fail_closed() {
        let samples = r#"[{"bytes":123,"boot_id":"a","age_seconds":0},
            {"bytes":456,"boot_id":"b","age_seconds":17}]"#;
        assert_eq!(sample_bytes(samples).unwrap(), vec![123, 456]);
        for invalid in ["[]", r#"[{"bytes":0,"boot_id":"a","age_seconds":0}]"#,
            r#"[{"bytes":123,"age_seconds":0}]"#, r#"[{"bytes":123,"boot_id":"a"}]"#] {
            assert!(sample_bytes(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn carveout_is_added_per_rank_and_validated() {
        let samples = r#"[{"bytes":1000,"boot_id":"a","age_seconds":0,"carveout_bytes":2143289344},
            {"bytes":2000,"boot_id":"b","age_seconds":1},{"bytes":3000,"boot_id":"c","age_seconds":1,"carveout_bytes":0}]"#;
        assert_eq!(sample_parts(samples).unwrap(), vec![(1000, 2143289344), (2000, 0), (3000, 0)]);
        assert_eq!(sample_bytes(samples).unwrap(), vec![2143290344, 2000, 3000]);
        // A media-only rank past the expert world holds no routed-expert arena.
        assert_eq!(sample_bytes_for(samples, 0).unwrap(), vec![1000, 2000, 3000]);
        assert_eq!(credited((5, 2 << 20), 1, 1), 5);
        assert_eq!(credited((5, 2 << 20), 0, 1), 5 + (2 << 20));
        for invalid in [r#"[{"bytes":1,"boot_id":"a","age_seconds":0,"carveout_bytes":3}]"#,
            r#"[{"bytes":1,"boot_id":"a","age_seconds":0,"carveout_bytes":"x"}]"#] {
            assert!(sample_bytes(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn runtime_unknown_hosts_and_short_rank_inventory_fail_closed() {
        assert!(runtime_bytes(&["unknown:19441".into()]).is_err());
        assert!(runtime_physical_bytes(&["rhea:19441".into()], 2).is_err());
        let mut budgets = vec![crate::placement::families::muse_spark::spark_budget(1, 100)];
        assert!(apply_rank_budgets(&mut budgets, &[123]).is_err());
        apply_rank_budgets(&mut budgets, &[123, 456]).unwrap();
        assert_eq!(budgets[0].physical_bytes, 456);
    }

    #[test]
    fn offline_and_live_samples_credit_only_expert_ranks() {
        let samples = SERVING_HOSTS.iter().map(|host| {
            let (bytes, carveout_bytes) = census_parts(host).unwrap();
            serde_json::json!({"bytes": bytes, "carveout_bytes": carveout_bytes,
                "age_seconds": 0, "boot_id": "fixture"})
        }).collect::<Vec<_>>();
        for experts in [0, 3, SERVING_HOSTS.len()] {
            let offline = serving_bytes_for(experts);
            assert_eq!(offline, sample_bytes_for(&serde_json::to_string(&samples).unwrap(), experts).unwrap());
            for (rank, host) in SERVING_HOSTS.iter().enumerate() {
                let (ordinary, carveout) = census_parts(host).unwrap();
                assert_eq!(offline[rank], ordinary + if rank < experts { carveout } else { 0 });
            }
        }
    }

    #[test]
    fn exact_per_host_measurements_and_missing_fail_closed() {
        assert_eq!(measured_bytes("dodo").unwrap(), 121_171_588 * 1024 + 2_143_289_344);
        assert_eq!(measured_bytes("10.55.0.2:19441").unwrap(), measured_bytes("dodo").unwrap());
        assert_ne!(measured_bytes("ostrich").unwrap(), measured_bytes("rhea").unwrap());
        assert!(measured_bytes("unknown").is_err());
        assert!(measured_bytes("kakapo").is_err());
        assert!(measured_bytes("cassowary").is_err());
    }

    #[test]
    fn normalize_host_identity_handles_hostnames_ports_brackets_and_fabric_lanes() {
        assert_eq!(normalize_host_identity("ostrich").unwrap(), "ostrich");
        assert_eq!(normalize_host_identity("OSTRICH:19441").unwrap(), "ostrich");
        assert_eq!(normalize_host_identity("10.55.0.1:19441").unwrap(), "ostrich");
        assert_eq!(normalize_host_identity("10.55.1.1:19541").unwrap(), "ostrich");
        assert_eq!(normalize_host_identity("[10.55.1.2]:19541").unwrap(), "dodo");
        assert_eq!(normalize_host_identity("10.55.1.5:19441").unwrap(), "rhea");
        assert_eq!(normalize_host_identity("[::1]:19441").unwrap(), "::1");
        assert!(normalize_host_identity("").is_err());
        assert!(normalize_host_identity("   ").is_err());
        assert!(normalize_host_identity(":19441").is_err());
        assert!(normalize_host_identity("[10.55.0.1").is_err());
    }

    #[test]
    fn sample_parts_rejects_non_idle_samples_fail_closed() {
        let valid = r#"[{"bytes":1000,"boot_id":"a","age_seconds":0,"idle":true,"source":"idle MemAvailable","carveout_bytes":2097152}]"#;
        assert_eq!(sample_parts(valid).unwrap(), vec![(1000, 2097152)]);
        for invalid in [
            r#"[{"bytes":1000,"boot_id":"a","age_seconds":0,"idle":false}]"#,
            r#"[{"bytes":1000,"boot_id":"a","age_seconds":0,"idle":"true"}]"#,
            r#"[{"bytes":1000,"boot_id":"a","age_seconds":0,"source":"live-post-vision"}]"#,
            r#"[{"bytes":1000,"boot_id":"a","age_seconds":0,"source":123}]"#,
        ] {
            assert!(sample_parts(invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn runtime_parts_zeroes_carveout_under_explicit_spark_cap() {
        let peers = vec!["ostrich:19441".to_owned(), "dodo:19441".to_owned()];
        let cap = 64u64 << 30;
        let parts = cuteafd_core::memory_policy::MemoryPolicy {
            spark_cap: Some(cap),
            ..Default::default()
        }
        .scoped(|| runtime_parts(&peers).unwrap());
        assert_eq!(parts, vec![(cap, 0), (cap, 0)]);
        assert_eq!(
            cuteafd_core::memory_policy::MemoryPolicy {
                spark_cap: Some(cap),
                ..Default::default()
            }
            .scoped(|| runtime_bytes(&peers).unwrap()),
            vec![cap, cap]
        );
    }
}
