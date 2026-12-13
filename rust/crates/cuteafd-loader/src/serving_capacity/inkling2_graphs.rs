//! Measured lag-8 graph working sets, shared by Inkling admission and runtime.
use crate::placement::graph_reserve::{self, Error, Resolved};

const MIB: u64 = 1 << 20;
const GRAPH_CHUNK: u64 = 2 * MIB;

fn working_set(rank: usize, ranks: usize) -> Option<u64> {
    // EXL3 K4 MC original, 1 RTX + 4 Sparks / 2 RTX + 6 Sparks (#2643).
    match (ranks, rank) {
        (1, 0) => Some(302 * MIB),
        (2, 0) => Some(358 * MIB),
        (2, 1) => Some(144 * MIB),
        _ => None,
    }
}

/// Whether `--decode-graph-buckets auto` buckets Inkling 2 (#650): bitwise `spec == decode`,
/// lossless, fidelity, graph-memory and ABBA qualification passed on inkling2-exl3-min.
pub const BUCKETS_QUALIFIED: bool = true;

/// Zero-waste bucketed sections (#650) key the shared rung instead of the exact row count.
/// EXL3 K4 MC original, 1 RTX + 4 Sparks, dSpark, i8/i8 KV, C16, 64 decode rows: the 16-case
/// C16 lossless set with drafts on and off charged 152 MiB (23 of the 29 section, mode and
/// rung sets C16 can reach, at most 7.4 MiB each). All 29 are bounded by 213 MiB, inside the
/// 248 MiB this resolves to. C64 adds 6 decode sets (257 MiB), where the bank may evict. 2 RTX
/// has no bucketed census and charges the exact-row table (an upper bound).
fn bucketed_working_set(rank: usize, ranks: usize) -> Option<u64> {
    match (ranks, rank) {
        (1, 0) => Some(152 * MIB),
        _ => None,
    }
}

fn resolve(rank: usize, ranks: usize, enabled: bool, buckets: bool, total: Option<&str>,
    extra: Option<&str>, cap: Option<&str>) -> Result<Resolved, Error> {
    if !enabled { return Ok(graph_reserve::disabled(rank)); }
    let measured = buckets.then(|| bucketed_working_set(rank, ranks)).flatten().or_else(|| working_set(rank, ranks));
    let Some(base) = measured else {
        return graph_reserve::resolve_envelope(total, extra, cap, rank,
            graph_reserve::envelope_bytes(graph_reserve::GraphFamily::Inkling2, ranks, rank));
    };
    let mut policy = graph_reserve::resolve_with_extra(total, extra, cap, rank, false, base, 0)?;
    // Keep explicit totals and the shared override/selector rules. An implicit
    // extra has a cap (the working set by default); use the census margin
    // instead of the shared 500 MB default. No separate allocation tail.
    if let Some(cap_bytes) = policy.cap_bytes.filter(|_| policy.extra_source == policy.base_source) {
        let margin = base.div_ceil(5).max(100_000_000).next_multiple_of(GRAPH_CHUNK);
        policy.source = "Inkling measured working set plus margin";
        policy.extra_bytes = margin;
        policy.effective_extra_bytes = margin.min(cap_bytes);
        policy.bytes = policy.base_bytes + policy.effective_extra_bytes;
    }
    Ok(policy)
}

/// `decode_graphs` is `--decode-graphs` (default on); off charges nothing. `buckets` (from
/// [`crate::families::inkling2::buckets_resolved`], or the engine's startup decision) charges
/// the bucketed census where one was measured for the layout and rank.
pub fn policy(rank: usize, ranks: usize, decode_graphs: bool, buckets: bool) -> Result<Resolved, Error> {
    if !decode_graphs {
        return resolve(rank, ranks, false, buckets, None, None, None);
    }
    let read = |key: &'static str| match std::env::var(format!("CUTEAFD_{key}")) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(_) => Err(Error::Environment { key }),
    };
    resolve(rank, ranks, true, buckets, read("GPU_GRAPH_RESERVE")?.as_deref(),
        read("GPU_GRAPH_RESERVE_EXTRA")?.as_deref(), read("GPU_GRAPH_RESERVE_EXTRA_CAP")?.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measured_working_sets_charge_one_margin() {
        for (ranks, rank, base, total) in [(1, 0, 302, 398), (2, 0, 358, 454), (2, 1, 144, 240)] {
            let policy = resolve(rank, ranks, true, false, None, None, None).unwrap();
            assert_eq!(policy.base_bytes, base * MIB);
            assert_eq!(policy.effective_extra_bytes, 96 * MIB);
            assert_eq!(policy.bytes, total * MIB);
        }
    }

    #[test]
    fn bucketed_census_charges_where_measured_and_exact_rows_elsewhere() {
        let bucketed = resolve(0, 1, true, true, None, None, None).unwrap();
        assert_eq!(bucketed.base_bytes, 152 * MIB);
        assert_eq!(bucketed.bytes, (152 + 96) * MIB);
        // Every set C16 can reach: 7 route rungs, and 4 decode + 7 verify rungs of both other sections.
        assert!(bucketed.bytes > (7 + 2 * (4 + 7)) * 48 * 160_215);
        assert!(bucketed.bytes < resolve(0, 1, true, false, None, None, None).unwrap().bytes);
        for rank in 0..2 {
            assert_eq!(resolve(rank, 2, true, true, None, None, None).unwrap(),
                resolve(rank, 2, true, false, None, None, None).unwrap(), "2 RTX has no bucketed census");
        }
        assert_eq!(resolve(0, 1, false, true, None, None, None).unwrap().bytes, 0);
        assert_eq!(resolve(0, 1, true, true, Some("62MiB"), None, None).unwrap().bytes, 62 * MIB);
    }

    #[test]
    fn graph_off_and_user_overrides_keep_shared_semantics() {
        let pick = |rank, enabled, total, extra, cap| resolve(rank, 2, enabled, false, total, extra, cap).unwrap().bytes / MIB;
        assert_eq!(pick(0, false, Some("4GiB"), None, None), 0);
        assert_eq!(pick(0, true, Some("0"), None, None), 0);
        assert_eq!(pick(1, true, Some("gpu0=0,gpu1=62MiB"), None, None), 62);
        assert_eq!(pick(0, true, Some("gpu1=62MiB"), None, None), 454);
        assert_eq!(pick(0, true, None, Some("gpu1=20MiB"), Some("10MiB")), 368);
        assert_eq!(pick(1, true, None, Some("20MiB"), Some("15MiB")), 159);
        assert!(resolve(0, 1, true, false, Some("0"), Some("30MiB"), None).is_err());
        // A rank count without a census charges the family envelope, never 0.
        assert_eq!(resolve(2, 3, true, false, None, None, None).unwrap().bytes, 454 * MIB);
    }
}
