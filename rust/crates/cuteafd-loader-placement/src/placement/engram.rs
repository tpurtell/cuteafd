//! Shared `ENGRAM_PLACEMENT` resolution across all per-token table families
//! (DeepSeek V4.1 Engram, Qwen4 / Qwen4 MoE PLE, Hy4 Flash Engram; RFC #425 R2, Item #954).

use anyhow::Result;
use cuteafd_core::remote_arena::{
    plan_spark_remote_arenas, EngramColumnMap, EngramPlacementDecision, EngramPlacementMode,
    RemoteArenaDecision, ResolvedEngramPlacement, SparkEngramPlan, SparkRemoteArenaPlan,
};

/// Resolves `ENGRAM_PLACEMENT=auto|local|spark` against a HostCache-first [`SparkRemoteArenaPlan`]
/// and optional two-phase cluster commit decision for `remote-arena/engram` (Decision #163 A2).
///
/// Precedence of `unavailable_reason`:
/// - When `spark_plan.engram` is `SparkEngramPlan::Granted` (Spark RAM capacity fits after
///   HostCache), `unavailable_reason` is forwarded to [`resolve_engram_placement`] and used when
///   `engram_commit` is `None`.
/// - When `spark_plan.engram` is `SparkEngramPlan::Insufficient`,
///   `spark_plan.engram_unavailable_reason()` always takes precedence (ignoring `unavailable_reason`
///   and any stale `engram_commit`) so the HostCache-shortfall diagnosis is always surfaced:
///   - HostCache retains its full grant in `spark_plan.kv`.
///   - `ENGRAM_PLACEMENT=auto` falls back cleanly to `local` with the HostCache-shortfall reason.
///   - `ENGRAM_PLACEMENT=spark` refuses startup fail-closed with a clear error naming the short rank
///     and remaining bytes after HostCache.
pub fn resolve_engram_placement_for_spark_plan(
    requested: EngramPlacementMode,
    engram_warm: bool,
    tables_preloaded: bool,
    spark_plan: &SparkRemoteArenaPlan,
    engram_commit: Option<&RemoteArenaDecision>,
    unavailable_reason: Option<&str>,
) -> Result<EngramPlacementDecision> {
    let spark_ranks = spark_plan.per_rank_remaining_bytes.len();
    match &spark_plan.engram {
        SparkEngramPlan::Granted { .. } => resolve_engram_placement(
            requested,
            engram_warm,
            tables_preloaded,
            spark_ranks,
            engram_commit,
            unavailable_reason,
        ),
        SparkEngramPlan::Insufficient {
            rank,
            required_bytes,
            remaining_after_kv_bytes,
        } => {
            let reason = spark_plan.engram_unavailable_reason();
            // Never admit Engram on Spark when remaining RAM after HostCache is insufficient,
            // even if a caller passes a stale commit decision. Under explicit
            // `ENGRAM_PLACEMENT=spark`, return a typed Spark `Refusal::Capacity` wrapped with
            // the diagnostic reason so callers (such as `EXPERT_SWAP_BOUNDARY` admission) can
            // classify Spark capacity shortfalls without string matching while preserving exact
            // error messages.
            if requested == EngramPlacementMode::Spark && !engram_warm && spark_ranks > 0 {
                return Err(anyhow::Error::new(super::planner::Refusal::Capacity {
                    budget: format!("spark{rank}"),
                    phase: super::planner::Phase::Ready,
                    required: *required_bytes,
                    available: *remaining_after_kv_bytes,
                    owners: vec![cuteafd_core::remote_arena::OWNER_REMOTE_ARENA_ENGRAM.into()],
                })
                .context(format!(
                    "ENGRAM_PLACEMENT=spark refused: {}",
                    reason
                        .as_deref()
                        .unwrap_or("Spark RemoteArena Engram grant unavailable")
                )));
            }
            resolve_engram_placement(
                requested,
                engram_warm,
                tables_preloaded,
                spark_ranks,
                None,
                reason.as_deref(),
            )
        }
    }
}

/// Resolves `ENGRAM_PLACEMENT=auto|local|spark` according to RFC #425 R2 §§ 2 & 5 and Item #954:
/// - `local` always stays local.
/// - `spark` refuses `ENGRAM_WARM=on`, requires `spark_ranks > 0`, and requires every Spark rank to
///   commit (`RemoteArenaDecision::Commit`), failing closed otherwise.
/// - `auto` resolves to `local` whenever `tables_preloaded` is true (V4.1 full coordinator-RAM
///   preload) or `engram_warm` is true or `spark_ranks == 0`, and resolves to `spark` ONLY when
///   every Spark rank commits; otherwise `local` with one clear reason string.
pub fn resolve_engram_placement(
    requested: EngramPlacementMode,
    engram_warm: bool,
    tables_preloaded: bool,
    spark_ranks: usize,
    spark_commit: Option<&RemoteArenaDecision>,
    unavailable_reason: Option<&str>,
) -> Result<EngramPlacementDecision> {
    let decision = match requested {
        EngramPlacementMode::Local => EngramPlacementDecision {
            requested,
            resolved: ResolvedEngramPlacement::Local,
            reason: "explicit ENGRAM_PLACEMENT=local".into(),
        },
        EngramPlacementMode::Spark => {
            anyhow::ensure!(
                !engram_warm,
                "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on"
            );
            anyhow::ensure!(
                spark_ranks > 0,
                "ENGRAM_PLACEMENT=spark requires at least one Spark rank"
            );
            match spark_commit {
                Some(RemoteArenaDecision::Commit) => EngramPlacementDecision {
                    requested,
                    resolved: ResolvedEngramPlacement::Spark,
                    reason: format!(
                        "explicit ENGRAM_PLACEMENT=spark committed across all {spark_ranks} Spark ranks"
                    ),
                },
                Some(RemoteArenaDecision::Abort {
                    failed_ranks,
                    missing_ranks,
                    duplicate_ranks,
                    mismatched_ranks,
                }) => {
                    anyhow::bail!(
                        "ENGRAM_PLACEMENT=spark refused: two-phase Spark arena admission aborted (failed={}, missing={:?}, duplicate={:?}, mismatched={:?})",
                        failed_ranks.len(),
                        missing_ranks,
                        duplicate_ranks,
                        mismatched_ranks
                    );
                }
                None => {
                    anyhow::bail!(
                        "ENGRAM_PLACEMENT=spark refused: {}",
                        unavailable_reason.unwrap_or("Spark RemoteArena Engram grant unavailable")
                    );
                }
            }
        }
        EngramPlacementMode::Auto => {
            if tables_preloaded {
                EngramPlacementDecision {
                    requested,
                    resolved: ResolvedEngramPlacement::Local,
                    reason: "all Engram table bytes preloaded in coordinator host RAM".into(),
                }
            } else if engram_warm {
                EngramPlacementDecision {
                    requested,
                    resolved: ResolvedEngramPlacement::Local,
                    reason: "ENGRAM_WARM=on requests local page-cache warming".into(),
                }
            } else if spark_ranks == 0 {
                EngramPlacementDecision {
                    requested,
                    resolved: ResolvedEngramPlacement::Local,
                    reason: "no Spark ranks available".into(),
                }
            } else {
                match spark_commit {
                    Some(RemoteArenaDecision::Commit) => EngramPlacementDecision {
                        requested,
                        resolved: ResolvedEngramPlacement::Spark,
                        reason: format!(
                            "local preload left Engram bytes un-preloaded and all {spark_ranks} Spark ranks committed"
                        ),
                    },
                    Some(RemoteArenaDecision::Abort {
                        failed_ranks,
                        missing_ranks,
                        ..
                    }) => EngramPlacementDecision {
                        requested,
                        resolved: ResolvedEngramPlacement::Local,
                        reason: format!(
                            "Spark RemoteArena Engram two-phase admission aborted (failed={}, missing={:?}); staying local",
                            failed_ranks.len(),
                            missing_ranks
                        ),
                    },
                    None => EngramPlacementDecision {
                        requested,
                        resolved: ResolvedEngramPlacement::Local,
                        reason: unavailable_reason
                            .unwrap_or("Spark RemoteArena Engram grant not committed; staying local")
                            .into(),
                    },
                }
            }
        }
    };
    tracing::info!(
        requested = %decision.requested,
        resolved = %decision.resolved,
        reason = %decision.reason,
        spark_ranks,
        tables_preloaded,
        "Engram placement resolved"
    );
    Ok(decision)
}

/// Plans Spark RemoteArenas in `[Kv, Engram]` order (`plan_spark_remote_arenas`) and resolves
/// `ENGRAM_PLACEMENT` against the resulting plan in one shared entry point for non-V4.1 and V4.1
/// callers alike.
#[allow(clippy::too_many_arguments)]
pub fn plan_and_resolve_engram_placement(
    requested: EngramPlacementMode,
    engram_warm: bool,
    tables_preloaded: bool,
    spark_leftovers: &[u64],
    kv_quota_bytes: u64,
    column_map: &EngramColumnMap,
    base_page_bytes: u64,
    engram_commit: Option<&RemoteArenaDecision>,
    unavailable_reason: Option<&str>,
) -> Result<(Option<SparkRemoteArenaPlan>, EngramPlacementDecision)> {
    if spark_leftovers.is_empty() {
        let decision = resolve_engram_placement(
            requested,
            engram_warm,
            tables_preloaded,
            0,
            None,
            unavailable_reason,
        )?;
        return Ok((None, decision));
    }
    let spark_plan =
        plan_spark_remote_arenas(spark_leftovers, kv_quota_bytes, column_map, base_page_bytes)?;
    let decision = resolve_engram_placement_for_spark_plan(
        requested,
        engram_warm,
        tables_preloaded,
        &spark_plan,
        engram_commit,
        unavailable_reason,
    )?;
    Ok((Some(spark_plan), decision))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::remote_arena::{ENGRAM_QWEN4_MOE_FP8_ROW_BYTES, REMOTE_ARENA_THP_BYTES};

    #[test]
    fn shared_engram_placement_enforces_order_warm_conflict_and_kv_first_budget() -> Result<()> {
        let cols = [1000u64; 16];
        let layer_slices: [&[u64]; 1] = [&cols];
        let map = EngramColumnMap::from_layer_columns(
            &layer_slices,
            ENGRAM_QWEN4_MOE_FP8_ROW_BYTES,
            4,
        )?;
        let engram_cost = map.per_rank_accounting(4096)?.total_bytes();
        let commit = RemoteArenaDecision::Commit;

        // 1. Explicit spark + warm fails closed even before Spark check.
        let err = resolve_engram_placement(
            EngramPlacementMode::Spark,
            true,
            false,
            4,
            Some(&commit),
            None,
        )
        .expect_err("spark + warm must fail closed");
        assert!(err.to_string().contains("cannot be combined with ENGRAM_WARM=on"));

        // 2. Explicit spark + 0 Sparks fails closed.
        let err = plan_and_resolve_engram_placement(
            EngramPlacementMode::Spark,
            false,
            false,
            &[],
            0,
            &map,
            4096,
            Some(&commit),
            None,
        )
        .expect_err("spark + 0 sparks must fail closed");
        assert!(err.to_string().contains("at least one Spark rank"));

        // 3. Auto + warm stays local.
        let (_, warm_auto) = plan_and_resolve_engram_placement(
            EngramPlacementMode::Auto,
            true,
            false,
            &[engram_cost * 2; 4],
            0,
            &map,
            4096,
            Some(&commit),
            None,
        )?;
        assert_eq!(warm_auto.resolved, ResolvedEngramPlacement::Local);

        // 4. Auto + preloaded stays local.
        let (_, preloaded_auto) = plan_and_resolve_engram_placement(
            EngramPlacementMode::Auto,
            false,
            true,
            &[engram_cost * 2; 4],
            0,
            &map,
            4096,
            Some(&commit),
            None,
        )?;
        assert_eq!(preloaded_auto.resolved, ResolvedEngramPlacement::Local);

        // 5. Auto + fits + commit promotes to Spark.
        let (plan, auto_spark) = plan_and_resolve_engram_placement(
            EngramPlacementMode::Auto,
            false,
            false,
            &[engram_cost; 4],
            0,
            &map,
            4096,
            Some(&commit),
            None,
        )?;
        assert!(plan.expect("spark plan").engram_granted());
        assert_eq!(auto_spark.resolved, ResolvedEngramPlacement::Spark);

        // 6. HostCache-first budget enforcement: each rank has strictly enough room for Engram
        //    alone (> engram_cost), but a nonzero KV quota reserves 1 stripe per rank FIRST,
        //    leaving < engram_cost for Engram. Assert that:
        //    - without KV quota, Engram alone is granted;
        //    - with nonzero KV quota, the KV grant survives intact while Auto falls back to Local
        //      and explicit Spark rejects even when passed a stale Commit.
        let kv_stripe = REMOTE_ARENA_THP_BYTES as u64;
        let kv_quota_bytes = 4 * kv_stripe; // 1 stripe (2 MiB) per rank across 4 ranks
        let per_rank_with_headroom = [engram_cost + (kv_stripe / 2); 4];

        let (engram_only_plan, engram_only_auto) = plan_and_resolve_engram_placement(
            EngramPlacementMode::Auto,
            false,
            false,
            &per_rank_with_headroom,
            0,
            &map,
            4096,
            Some(&commit),
            None,
        )?;
        assert!(engram_only_plan.expect("engram-only plan").engram_granted());
        assert_eq!(engram_only_auto.resolved, ResolvedEngramPlacement::Spark);

        let (plan, tight_auto) = plan_and_resolve_engram_placement(
            EngramPlacementMode::Auto,
            false,
            false,
            &per_rank_with_headroom,
            kv_quota_bytes,
            &map,
            4096,
            Some(&commit), // stale commit must be ignored when plan is Insufficient after KV
            None,
        )?;
        let plan = plan.expect("spark plan");
        assert_eq!(plan.kv.granted_cluster_bytes, kv_quota_bytes);
        assert!(plan.kv.per_rank_grant.is_some());
        assert!(plan.kv.per_rank_accounting.total_bytes() > 0);
        assert!(!plan.engram_granted());
        assert!(matches!(
            plan.engram,
            SparkEngramPlan::Insufficient {
                required_bytes,
                remaining_after_kv_bytes,
                ..
            } if required_bytes == engram_cost && remaining_after_kv_bytes < engram_cost
        ));
        assert_eq!(tight_auto.resolved, ResolvedEngramPlacement::Local);
        assert_eq!(
            Some(tight_auto.reason.as_str()),
            plan.engram_unavailable_reason().as_deref()
        );

        let spark_err = plan_and_resolve_engram_placement(
            EngramPlacementMode::Spark,
            false,
            false,
            &per_rank_with_headroom,
            kv_quota_bytes,
            &map,
            4096,
            Some(&commit), // stale commit must still fail closed under explicit Spark
            None,
        )
        .expect_err("explicit Spark must reject when HostCache quota leaves insufficient room for Engram");
        assert!(
            spark_err.to_string().contains("ENGRAM_PLACEMENT=spark refused"),
            "{spark_err:#}"
        );
        assert!(
            super::super::expert_cache::is_capacity_shortfall(&spark_err)
                && super::super::expert_cache::is_spark_capacity_shortfall(&spark_err),
            "ENGRAM_PLACEMENT=spark capacity failure must carry typed Spark Refusal::Capacity: {spark_err:#}"
        );

        // Non-capacity ENGRAM_PLACEMENT=spark errors (warm conflict, 0 Sparks) MUST NOT carry
        // Refusal::Capacity so callers never mistake configuration errors for capacity shortfalls.
        let warm_err = resolve_engram_placement(
            EngramPlacementMode::Spark,
            true,
            false,
            4,
            Some(&commit),
            None,
        )
        .unwrap_err();
        assert!(!super::super::expert_cache::is_capacity_shortfall(&warm_err));
        let zero_sparks_err = plan_and_resolve_engram_placement(
            EngramPlacementMode::Spark,
            false,
            false,
            &[],
            0,
            &map,
            4096,
            Some(&commit),
            None,
        )
        .unwrap_err();
        assert!(!super::super::expert_cache::is_capacity_shortfall(&zero_sparks_err));

        Ok(())
    }
}
