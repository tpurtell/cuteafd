//! Shared #2697 working-set soft-cap graph reserve for Inkling 2 Mini (TP1).
//!
//! Soft cap = `W1 + max(20% W1, 100 MB, 2 * step_growth)`, rounded up to 2 MiB;
//! hard cap = `soft + 2 * capture_growth` (clamped to <= soft).
use crate::placement::graph_reserve::{self, Error, Resolved, WorkingSet};

const MIB: u64 = 1 << 20;

/// Measured per-key working set from the boot-`CONCURRENCY=64` RTX PRO 6000
/// census (`inkling2_mini.step`, monolithic 48-visit kernel-only graph,
/// `GPU_GRAPH_RESERVE=2GiB`, shipping default `SPECULATOR=dflash2`, `128/128`
/// keys prewarmed, `0` evictions, `0` misses/eager runs at C1 and C48):
/// - Decode `1..=64` (64 keys): `508 MiB` (`7.9375 MiB/key`, 3,037–3,125 nodes)
/// - Verify `1..=64` (64 keys): `506 MiB` (`7.90625 MiB/key`, 3,037–3,125 nodes)
/// - Exact 128-key union: `1,014 MiB` (`1,063,256,064 B` = `8,306,688 B/key`)
/// - Largest single capture and step growth: `10 MiB` (`10,485,760 B`; 20 of
///   128 keys crossed five 2 MiB slabs, 83 crossed four, 25 crossed three).
pub const PER_KEY_BYTES: u64 = 1_063_256_064 / 128;

/// Whether `--decode-graph-buckets auto` buckets Inkling 2 Mini (#650). Buckets pass bitwise
/// `spec == decode`, lossless and fidelity, but C1 decode on inkling2-mini-1x-rtx is 2.3%
/// slower (three matched pairs) for 0.8% more KV pool, so only `on` buckets.
pub const BUCKETS_QUALIFIED: bool = false;
pub const STEP_GROWTH_BYTES: u64 = 10 * MIB;
pub const CAPTURE_GROWTH_BYTES: u64 = 10 * MIB;

/// Resolved exact-row monolithic graph key space for Inkling 2 Mini.
///
/// Shared by admission (`cuteafd plan` and serving startup) and startup prewarm
/// so the reserve scales with `CONCURRENCY` and active verify rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeySpace {
    /// Plain decode row keys `1..=decode_keys` (`CONCURRENCY` clamped to `1..=decode_rows`).
    pub decode_keys: usize,
    /// Speculative verify row keys `1..=verify_keys` (`decode_rows` with drafter, `0` without).
    pub verify_keys: usize,
    /// Zero-waste buckets (#650): the bank captures one key per distinct rung of the shared
    /// ladder (clamped at `decode_rows`) those rows map to, not one per row.
    pub buckets: Option<usize>,
}

impl KeySpace {
    /// Exact-row keys for this configuration.
    pub const fn for_config(max_sequences: u64, decode_rows: usize, has_draft: bool) -> Self {
        let cap = if decode_rows == 0 { 1 } else { decode_rows };
        let decode_keys = if max_sequences == 0 {
            1
        } else if max_sequences > cap as u64 {
            cap
        } else {
            max_sequences as usize
        };
        Self {
            decode_keys,
            verify_keys: if has_draft { decode_rows } else { 0 },
            buckets: None,
        }
    }

    /// The same rows keyed on zero-waste buckets when `buckets` (the bank's mode).
    pub fn bucketed(self, decode_rows: usize, buckets: bool) -> Self {
        Self { buckets: buckets.then_some(decode_rows.max(1)), ..self }
    }

    /// Graph keys the bank captures: every exact row key, or each distinct rung.
    pub fn total_keys(self) -> usize {
        let Some(decode_rows) = self.buckets else { return self.decode_keys + self.verify_keys };
        let rungs = |keys: usize| (1..=keys.min(decode_rows))
            .map(|rows| super::decode_graph_buckets::zero_waste_row_bucket(rows, decode_rows))
            .collect::<std::collections::BTreeSet<_>>().len();
        rungs(self.decode_keys) + rungs(self.verify_keys)
    }
}

/// Derive the `#2697` working-set seed from the resolved key space, chunk-aligned
/// to `GRAPH_CHUNK` (`2 MiB`).
pub fn working_set(keys: KeySpace) -> WorkingSet {
    let total = keys.total_keys().max(1) as u64;
    let w1 = total
        .saturating_mul(PER_KEY_BYTES)
        .next_multiple_of(graph_reserve::GRAPH_CHUNK);
    WorkingSet {
        w1,
        step_growth: STEP_GROWTH_BYTES,
        capture_growth: CAPTURE_GROWTH_BYTES,
    }
}

fn resolve(
    rank: usize,
    keys: KeySpace,
    enabled: bool,
    total: Option<&str>,
    extra: Option<&str>,
    cap: Option<&str>,
) -> Result<Resolved, Error> {
    if !enabled { return Ok(graph_reserve::disabled(rank)); }
    graph_reserve::resolve_working_set(total, extra, cap, rank, working_set(keys))
}

/// `decode_graphs` is `--decode-graphs` (default on); off charges nothing. The
/// key-space formula covers every admitted concurrency and speculator input
/// (`KeySpace::for_config` clamps to at least one key), so it never yields 0.
pub fn policy(rank: usize, keys: KeySpace, decode_graphs: bool) -> Result<Resolved, Error> {
    if !decode_graphs {
        return resolve(rank, keys, false, None, None, None);
    }
    let read = |key: &'static str| match std::env::var(format!("CUTEAFD_{key}")) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(_) => Err(Error::Environment { key }),
    };
    resolve(
        rank,
        keys,
        true,
        read("GPU_GRAPH_RESERVE")?.as_deref(),
        read("GPU_GRAPH_RESERVE_EXTRA")?.as_deref(),
        read("GPU_GRAPH_RESERVE_EXTRA_CAP")?.as_deref(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mini_working_set_scales_with_concurrency_and_verify_rows() {
        // Every measured and scaled configuration uses #2697 soft = ceil2M(W1 + max(20% W1, 100 MB, 20 MiB)),
        // hard = soft + 20 MiB (capture_growth = 10 MiB).
        for (sequences, decode_rows, has_draft, total_keys, w1_mib, soft_mib, hard_mib) in [
            (1, 64, false, 1, 8, 104, 124),
            (16, 64, false, 16, 128, 224, 244),
            (64, 64, false, 64, 508, 610, 630),
            (1, 64, true, 65, 516, 620, 640),
            (16, 64, true, 80, 634, 762, 782),
            (32, 64, true, 96, 762, 916, 936),
            (48, 64, true, 112, 888, 1066, 1086),
            (64, 64, true, 128, 1014, 1218, 1238),
            (64, 128, false, 64, 508, 610, 630),
            (64, 128, true, 192, 1522, 1828, 1848),
        ] {
            let keys = KeySpace::for_config(sequences, decode_rows, has_draft);
            assert_eq!(keys.total_keys(), total_keys);
            if sequences == 64 && decode_rows == 128 && has_draft {
                assert_eq!(keys, KeySpace { decode_keys: 64, verify_keys: 128, buckets: None });
                assert_eq!(keys.total_keys() as u64 * PER_KEY_BYTES, 1_594_884_096);
            }
            if sequences == 64 && decode_rows == 128 && !has_draft {
                assert_eq!(keys, KeySpace { decode_keys: 64, verify_keys: 0, buckets: None });
            }
            let ws = working_set(keys);
            assert_eq!(ws.w1, w1_mib * MIB, "seq={sequences} rows={decode_rows} draft={has_draft}");
            assert_eq!(ws.step_growth, 10 * MIB);
            assert_eq!(ws.capture_growth, 10 * MIB);
            let p = resolve(0, keys, true, None, None, None).unwrap();
            assert_eq!(p.base_bytes, soft_mib * MIB, "seq={sequences} rows={decode_rows} draft={has_draft}");
            assert_eq!(p.growth_headroom, Some(20 * MIB));
            assert_eq!(p.bytes, hard_mib * MIB, "seq={sequences} rows={decode_rows} draft={has_draft}");
        }
    }

    /// Bucketed banks capture one key per rung: C16 with a drafter is 4 decode rungs
    /// (1, 4, 8, 16) plus 7 verify rungs, the 11 graphs the #650 qualification captured
    /// (69.2 MB charged, under this 88 MiB W1).
    #[test]
    fn bucketed_key_space_counts_rungs() {
        for (sequences, decode_rows, has_draft, keys, w1_mib, hard_mib) in [
            (16, 64, true, 11, 88, 204),
            (1, 64, true, 8, 64, 180),
            (64, 64, true, 14, 112, 228),
            (16, 64, false, 4, 32, 148),
            (24, 24, true, 10, 80, 196),
        ] {
            let space = KeySpace::for_config(sequences, decode_rows, has_draft).bucketed(decode_rows, true);
            assert_eq!(space.total_keys(), keys, "seq={sequences} rows={decode_rows} draft={has_draft}");
            assert_eq!(working_set(space).w1, w1_mib * MIB);
            assert_eq!(resolve(0, space, true, None, None, None).unwrap().bytes, hard_mib * MIB);
            let exact = KeySpace::for_config(sequences, decode_rows, has_draft);
            assert_eq!(exact.bucketed(decode_rows, false), exact);
            assert!(space.total_keys() <= exact.total_keys());
        }
    }

    #[test]
    fn mini_working_set_clamps_sequences_and_honors_overrides() {
        assert_eq!(KeySpace::for_config(0, 64, true), KeySpace { decode_keys: 1, verify_keys: 64, buckets: None });
        assert_eq!(KeySpace::for_config(128, 64, true), KeySpace { decode_keys: 64, verify_keys: 64, buckets: None });
        let keys = KeySpace::for_config(64, 64, true);
        assert_eq!(resolve(0, keys, false, Some("2GiB"), None, None).unwrap().bytes, 0);
        assert_eq!(resolve(0, keys, true, Some("0"), None, None).unwrap().bytes, 0);
        assert_eq!(resolve(0, keys, true, Some("gpu0=256MiB"), None, None).unwrap().bytes, 256 * MIB);
        assert!(resolve(0, keys, true, None, Some("10MB"), None).is_err());
    }
}
