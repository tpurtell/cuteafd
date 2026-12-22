//! Muse-Glimmer bucketed decode/verify graphs (#1085 I2): the family's use of
//! the shared `--decode-graph-buckets` switch (`shared::decode_graph`), its
//! route-threshold registry, and its live-row vocabulary head contract.
//!
//! Bucketed (`DECODE_GRAPH_BUCKETS=on`, or `auto` on qualified 1× RTX TP1):
//! - Decode/verify body graphs are keyed on the shared clamped ladder
//!   `[1, 4, 8, 16, 32, 48, 64]` (plus `[96, 128]` for wide decode), capturing
//!   `Key::Body(bucket_rows)` on TP1 (one whole-body graph) or
//!   `Key::Attention(l, bucket_rows)` / `Key::FeedForward(l, bucket_rows)` on
//!   TP2. Only rows `live_rows..bucket_rows` carry `Row::PAD` sentinels, so
//!   C=1/4/8/16/32/48/64 steps execute zero padded rows.
//! - Every projection in the body uses a row-invariant arithmetic contract:
//!   BF16 `draft_bf16_*_static` uses ordered-K16 MMA across all row counts,
//!   and FITQ2-K6 `FitqDecode` preserves exact K128 `fma_rn_f32` + ascending
//!   K1024 split-sum order with all route edges (`[8, 16, 32, 48]`) sitting
//!   directly on ladder rungs.
//! - The vocabulary head (`lm_head` + softcap `Logits`, plus TP2 layer-51
//!   reduction/`PostAddFinal` and logit gather) executes **outside** the body
//!   graph at exact `live_rows` ([`TAIL_CAPTURE_POLICY`]). Because `lm_head`
//!   is always BF16 `ProjectionSchedule::Static` ordered-K16 MMA, projecting
//!   exact `live_rows` is bitwise identical to projecting `bucket_rows` or
//!   `width`.
use crate::shared::decode_graph::{
    check_bucket_thresholds, effective_zero_waste_row_buckets,
    resolve_decode_graph_buckets_with_preflight, zero_waste_row_bucket, BucketReason,
    BucketedTailCapturePolicy, DecodeGraphBuckets, DecodeGraphState, LiveDecodeRequirements,
    ProjectionThreshold,
};
use anyhow::Result;

/// Family name the shared resolver logs and errors with.
pub const FAMILY: &str = "muse_glimmer";

/// Whether Muse-Glimmer bucketed decode graphs have cleared live hardware
/// qualification; the loader (`admission::BUCKETS_QUALIFIED`) owns the single flag.
pub const QUALIFIED: bool = cuteafd_loader_muse_glimmer::plan::admission::BUCKETS_QUALIFIED;

/// The vocabulary head (`lm_head` + softcap) stays outside the body graph at exact `live_rows`.
pub const TAIL_CAPTURE_POLICY: BucketedTailCapturePolicy =
    BucketedTailCapturePolicy::ExactRowOutsideGraph;

/// Effective bucket ladder for a decode workspace bounded by `max_rows`.
pub fn ladder(max_rows: usize) -> Vec<usize> {
    effective_zero_waste_row_buckets(max_rows)
}

/// Effective decode/verify body row count for `live_rows` within `max_rows`.
/// Returns the smallest shared ladder rung `>= live_rows` when `bucketed` is
/// active, or the fixed masked width `max_rows` when unbucketed.
pub fn bucket_rows(live_rows: usize, max_rows: usize, bucketed: bool) -> usize {
    if max_rows == 0 {
        return 0;
    }
    if bucketed {
        zero_waste_row_bucket(live_rows.clamp(1, max_rows), max_rows)
    } else {
        max_rows
    }
}

/// Build the shared threshold list from loaded BF16 static projection edges and
/// FITQ2-K6 dense trellis decode route thresholds.
pub fn thresholds(bf16_edges: &[usize], dense_edges: &[usize]) -> Vec<ProjectionThreshold> {
    bf16_edges
        .iter()
        .map(|&skinny_rows| ProjectionThreshold {
            name: "muse_glimmer.bf16_projection",
            skinny_rows,
        })
        .chain(dense_edges.iter().map(|&skinny_rows| ProjectionThreshold {
            name: "muse_glimmer.fitq_dense_projection",
            skinny_rows,
        }))
        .collect()
}

/// Resolve `--decode-graph-buckets` through the shared resolver on the banks'
/// effective [`DecodeGraphState`]. `on` fails closed on `--decode-graphs false`,
/// a zero graph reserve on every rank, an ineligible launch, or a straddled
/// projection route edge; `auto` enables bucketed graphs on qualified 1× RTX
/// (`world == 1`) launches and keeps single-graph fixed-width mode on 2× RTX
/// (`world == 2`) until TP2 golden and census pass (`#1086`).
pub fn resolve(
    requested: DecodeGraphBuckets,
    world: usize,
    qualified: bool,
    graphs: impl Into<DecodeGraphState>,
    decode_rows: usize,
    requirements: impl FnOnce() -> LiveDecodeRequirements,
    thresholds: &[ProjectionThreshold],
) -> Result<bool> {
    let qualified_for_world = qualified && world == 1;
    let unqualified_auto = requested == DecodeGraphBuckets::Auto && !qualified_for_world;
    if unqualified_auto {
        tracing::info!(
            family = FAMILY,
            world,
            ?requested,
            "decode graph buckets: auto keeps fixed-width masked graph on TP{world} until qualified"
        );
    }
    let active = resolve_decode_graph_buckets_with_preflight(
        FAMILY,
        requested,
        graphs,
        &ladder(decode_rows.max(1)),
        unqualified_auto.then_some(BucketReason::FamilyUnqualified),
        requirements,
        |buckets| check_bucket_thresholds(buckets, thresholds),
    )?;
    if active {
        TAIL_CAPTURE_POLICY.validate("muse_glimmer head/logits", None)?;
    }
    Ok(active)
}

/// Verify that runtime bucket resolution matches what admission charged.
/// Running bucketed graphs inside the tiny unbucketed 4 MiB TP1 reserve would
/// refuse captures or thrash ARC; running fixed-width inside a larger bucketed
/// charge only wastes reserve (warn).
pub fn check_charged(active: bool, charged: bool) -> Result<()> {
    anyhow::ensure!(
        !active || charged,
        "Muse-Glimmer decode graphs resolved bucketed on the bound programs, but admission \
         charged the fixed-width reserve; pass --decode-graph-buckets on consistently"
    );
    if active != charged {
        tracing::warn!(
            active,
            charged,
            "Muse-Glimmer fixed-width decode graphs run inside the bucketed reserve admission charged"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_muse_glimmer::plan::admission::{decode_graph_rungs, resolve_buckets};
    use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;

    fn ready() -> LiveDecodeRequirements {
        LiveDecodeRequirements::checked(Vec::new(), Vec::new())
    }

    #[test]
    fn bucket_rows_maps_onto_shared_ladder_or_fixed_width() {
        for (live, rung) in [
            (1, 1),
            (2, 4),
            (4, 4),
            (5, 8),
            (8, 8),
            (9, 16),
            (16, 16),
            (17, 32),
            (32, 32),
            (33, 48),
            (48, 48),
            (49, 64),
            (64, 64),
        ] {
            assert_eq!(bucket_rows(live, 64, true), rung, "live={live}");
            assert_eq!(bucket_rows(live, 64, false), 64, "fixed live={live}");
        }
        assert_eq!(bucket_rows(65, 128, true), 96);
        assert_eq!(bucket_rows(97, 128, true), 128);
        assert_eq!(bucket_rows(17, 24, true), 24);
        assert_eq!(bucket_rows(0, 64, true), 1);
        assert_eq!(bucket_rows(0, 0, true), 0);
        for max_rows in [1, 4, 16, 24, 64, 128] {
            assert_eq!(ladder(max_rows), decode_graph_rungs(max_rows, true));
            assert_eq!(decode_graph_rungs(max_rows, false), vec![max_rows]);
        }
    }

    #[test]
    fn fitq_and_bf16_thresholds_align_with_ladder_and_straddled_edges_fail_closed() {
        // FITQ2-K6 decode edges are [8, 16, 32, 48]; BF16 static has no row edges.
        let fitq_edges = thresholds(&[], &[8, 16, 32, 48]);
        for max_rows in [1, 4, 8, 16, 24, 32, 48, 64, 128] {
            let active_edges: Vec<usize> = [8, 16, 32, 48]
                .into_iter()
                .filter(|&e| e < max_rows)
                .collect();
            assert!(resolve(
                DecodeGraphBuckets::On,
                1,
                QUALIFIED,
                true,
                max_rows,
                ready,
                &thresholds(&[], &active_edges),
            )
            .unwrap());
        }
        assert!(resolve(
            DecodeGraphBuckets::On,
            1,
            QUALIFIED,
            true,
            64,
            ready,
            &fitq_edges,
        )
        .unwrap());

        // An unaligned edge (e.g. 24 between 16 and 32) fails closed under `on` and falls back under qualified `auto`.
        let straddled = thresholds(&[], &[24]);
        let err = resolve(
            DecodeGraphBuckets::On,
            1,
            QUALIFIED,
            true,
            64,
            ready,
            &straddled,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("24") && err.contains("fitq_dense_projection"), "{err}");
        assert!(!resolve(
            DecodeGraphBuckets::Auto,
            1,
            true,
            true,
            64,
            ready,
            &straddled,
        )
        .unwrap());
    }

    #[test]
    fn resolver_enforces_shared_contract_and_matches_planner() {
        assert!(QUALIFIED);
        assert!(!TAIL_CAPTURE_POLICY.captures_in_bucketed_graph());

        // Off, TP2 Auto, and unqualified Auto never probe.
        for (mode, world, qualified) in [
            (DecodeGraphBuckets::Off, 1, true),
            (DecodeGraphBuckets::Off, 2, true),
            (DecodeGraphBuckets::Off, 1, false),
            (DecodeGraphBuckets::Auto, 1, false),
            (DecodeGraphBuckets::Auto, 2, true),
        ] {
            assert!(!resolve(mode, world, qualified, true, 64, || panic!("{mode:?} TP{world} probed"), &[]).unwrap());
        }

        // Graphs off or zero reserve fails closed on `on`, stays off on `auto`.
        for state in [DecodeGraphState::Off, DecodeGraphState::NoReserve] {
            assert!(resolve(DecodeGraphBuckets::On, 1, QUALIFIED, state, 64, ready, &[]).is_err());
            assert!(resolve(DecodeGraphBuckets::On, 2, QUALIFIED, state, 64, ready, &[]).is_err());
            assert!(!resolve(DecodeGraphBuckets::Auto, 1, true, state, 64, ready, &[]).unwrap());
        }

        // Planner (`resolve_buckets`) and runtime (`live_rows::resolve`) agree across all TP1 & TP2 cells.
        for world in [1usize, 2] {
            for mode in [
                DecodeGraphBuckets::Off,
                DecodeGraphBuckets::Auto,
                DecodeGraphBuckets::On,
            ] {
                for graphs in [false, true] {
                    for rows in [1usize, 16, 64, 128] {
                        let planned =
                            resolve_buckets(BucketsMode::from(mode), world, graphs, rows as u32);
                        let runtime = resolve(mode, world, QUALIFIED, graphs, rows, ready, &[]);
                        match (planned, runtime) {
                            (Ok(p), Ok(r)) => assert_eq!(
                                p, r,
                                "world={world} {mode:?} graphs={graphs} rows={rows}"
                            ),
                            (Err(_), Err(_)) => {}
                            (p, r) => panic!(
                                "world={world} {mode:?} graphs={graphs} rows={rows}: {p:?} vs {r:?}"
                            ),
                        }
                    }
                }
            }
        }

        assert!(check_charged(true, false).is_err());
        check_charged(true, true).unwrap();
        check_charged(false, false).unwrap();
        check_charged(false, true).unwrap();
    }
}
