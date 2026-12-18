//! Qwen4 (`qwen4` Flash Next & `qwen4_moe` 35B MoE) runtime `ENGRAM_PLACEMENT` & `ENGRAM_WARM`
//! CLI validation, live Spark admission, and startup lifecycle (Item #954 PR 2).
//!
//! Mirrors DeepSeek V4.1's live lifecycle (`start -> wait_with_engram_admission ->
//! SparkEngramServingSession::attach_native_outcome -> into_table_reader_factory ->
//! MappedTableDevice::new_with_spark`), while keeping `--peers` strictly for routed experts and
//! supporting both table-only Sparks (`--local-experts --engram-peers ...`) and hybrid Sparks
//! (`--peers ... --engram-peers ...`, requiring identical endpoint lists in order).
use std::collections::BTreeSet;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use cuteafd_core::remote_arena::{
    EngramPlacementDecision, EngramPlacementMode, RemoteArenaDecision, RemoteArenaOwner,
    ResolvedEngramPlacement, SparkRemoteArenaPlan,
};
use cuteafd_core::unqualified_work::UnqualifiedWorkWarning;
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_placement::placement::{
    plan_and_resolve_engram_placement, resolve_engram_placement,
};
use cuteafd_loader_qwen4::families::qwen4::Qwen4Config;
use cuteafd_loader_qwen4::families::qwen4::ple_engram::{
    engram_unqualified_warning, prepare_qwen4_ple_engram,
};
use cuteafd_loader_qwen4::placement::families::qwen4::host::{
    PleHost, QWEN4_ENGRAM_DECODE_LANES, QwenHost,
};
use cuteafd_transport::remote_arena::{
    DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT, POST_COMMIT_RELEASE_DEADLINE, RemoteArenaBackend,
    SparkControlPeer, release_remote_arena_peers_with_deadline,
};

use super::EngineArgs;
use crate::shared::memory::push_engram::EngramLoadCoordinatorPlan;
use crate::shared::placement::preweight::SparkPreweight;
use crate::shared::placement::{CompletedEngramAdmission, PendingSparkAdmission};
use crate::shared::remote_arena_session::{
    SparkEngramAttachOutcome, SparkEngramServingSession, resolve_coordinator_rdma_selection,
};

/// Parsed and cross-checked Spark peer lists separating routed-expert peers (`--peers`) from
/// PLE Remote Engram peers (`--engram-peers`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ValidatedEngramPeers {
    pub expert_peers: Vec<SocketAddr>,
    pub engram_peers: Vec<SocketAddr>,
    /// True when Sparks host ONLY the PLE table (`--local-experts --engram-peers ...`).
    pub table_only: bool,
}

fn parse_socket_list(raw: Option<&str>, flag: &str) -> Result<Vec<SocketAddr>> {
    let Some(raw) = raw else {
        return Ok(Vec::new());
    };
    ensure!(!raw.trim().is_empty(), "{flag} must not be empty");
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for entry in raw.split(',') {
        let trimmed = entry.trim();
        ensure!(
            !trimmed.is_empty() && trimmed == entry,
            "{flag} contains empty or whitespace-padded endpoint {entry:?}"
        );
        let addr: SocketAddr = trimmed
            .parse()
            .with_context(|| format!("{flag} invalid Spark endpoint {trimmed:?}"))?;
        ensure!(
            seen.insert(addr),
            "{flag} contains duplicate Spark endpoint {addr}"
        );
        out.push(addr);
    }
    Ok(out)
}

/// Validates `--engram-placement`, `--engram-warm`, `--peers`, and `--engram-peers` before any
/// allocation or Spark RPC (Reviews #3295 & #3296).
pub(super) fn validate_engram_cli(args: &EngineArgs) -> Result<ValidatedEngramPeers> {
    let expert_peers = parse_socket_list(args.peers.as_deref(), "--peers")?;
    let explicit_engram_peers = parse_socket_list(args.engram_peers.as_deref(), "--engram-peers")?;
    if !expert_peers.is_empty() && !explicit_engram_peers.is_empty() {
        ensure!(
            explicit_engram_peers == expert_peers,
            "Qwen4 hybrid --engram-peers ({explicit_engram_peers:?}) must match --peers ({expert_peers:?}) identically in order"
        );
    }
    let engram_peers = if !explicit_engram_peers.is_empty() {
        explicit_engram_peers
    } else {
        expert_peers.clone()
    };
    ensure!(
        engram_peers.len() <= cuteafd_core::MAX_SPARK_WORLD,
        "Spark Remote Engram supports at most {} Spark ranks, got {}",
        cuteafd_core::MAX_SPARK_WORLD,
        engram_peers.len()
    );
    let mode = args.engram_placement.into_mode();
    if args.shared_only {
        ensure!(
            args.engram_peers.is_none() && mode != EngramPlacementMode::Spark,
            "Spark Remote Engram is unsupported with --shared-only"
        );
    }
    if mode == EngramPlacementMode::Spark {
        ensure!(
            !args.engram_warm,
            "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on"
        );
        ensure!(
            !engram_peers.is_empty(),
            "ENGRAM_PLACEMENT=spark requires at least one Spark peer"
        );
    }
    let table_only = expert_peers.is_empty() && !engram_peers.is_empty();
    Ok(ValidatedEngramPeers {
        expert_peers,
        engram_peers,
        table_only,
    })
}

/// Resolved live runtime plan for Qwen4 / Qwen4 MoE PLE Remote Engram.
#[derive(Debug)]
pub(super) struct RuntimeEngramPlan {
    pub requested: EngramPlacementMode,
    pub decision: EngramPlacementDecision,
    pub spark_plan: Option<SparkRemoteArenaPlan>,
    pub warning: Option<UnqualifiedWorkWarning>,
    pub coordinator_plan: Option<EngramLoadCoordinatorPlan>,
    pub engram_peers: Vec<SocketAddr>,
    pub engram_sessions: Option<Vec<u64>>,
    pub table_only: bool,
    pub row_bytes: usize,
}

impl RuntimeEngramPlan {
    pub fn is_spark(&self) -> bool {
        self.decision.resolved == ResolvedEngramPlacement::Spark
    }

    /// Demotes an `ENGRAM_PLACEMENT=auto` promotion cleanly back to `local` when coordinator host
    /// admission cannot fit the THP `RowCache` and registered scratch pool.
    pub fn demote_auto_to_local(&mut self, reason: String) {
        debug_assert_eq!(self.requested, EngramPlacementMode::Auto);
        self.decision.resolved = ResolvedEngramPlacement::Local;
        self.decision.reason = reason;
        self.warning = None;
        self.coordinator_plan = None;
    }
}

/// Publishes the resolved `engram-placement` setting (`"local"` or `"spark"`) to bench context.
pub(super) fn publish_engram_placement(resolved: ResolvedEngramPlacement) {
    cuteafd_bench::context::set_resolved("engram-placement", resolved.as_str());
}

/// Probes live pre-weight free RAM on Spark peers, reconciling any planned Spark vision encoder,
/// applying `SPARK_MEMORY_CAP`, and deducting `reserve::spark()`.
/// Returns `(per_rank_leftovers, worker_session_ids)`.
pub(super) fn probe_spark_leftovers(
    peers: &[SocketAddr],
    serving_encoder: Option<&cuteafd_loader_plan::plan::encoder::EncoderPlacement>,
) -> Result<(Vec<u64>, Vec<u64>)> {
    use crate::shared::placement::preweight::{MediaOwner, PostMedia};
    use cuteafd_loader_qwen4::placement::families::qwen4::encoder;

    let peer_strings: Vec<String> = peers.iter().map(SocketAddr::to_string).collect();
    let preweight = SparkPreweight::probe(&peer_strings, Duration::from_secs(30))?;
    let policy = cuteafd_core::memory_policy::MemoryPolicy::current();
    let spark_reserve = cuteafd_loader_placement::placement::reserve::spark();
    let media_owners: Vec<(usize, encoder::SparkPlannedVision, Box<dyn Fn(PostMedia) -> Result<u64>>)> =
        if let Some(enc) = serving_encoder.filter(|enc| !enc.spark_ranks().is_empty()) {
            let mut owners = Vec::new();
            for rank in enc.spark_ranks() {
                let planned = encoder::spark_planned_vision(enc, rank)?;
                let placement = enc.clone();
                owners.push((
                    rank,
                    planned,
                    Box::new(move |sample: PostMedia| {
                        Ok(encoder::reconcile_spark_post_media_preweight_free(
                            &placement,
                            rank,
                            sample.physical_bytes,
                            sample.pre_media_free,
                            sample.post_media_free,
                            sample.media_reserved_bytes,
                        )?
                        .reconciled_pre_media_free)
                    }) as Box<dyn Fn(PostMedia) -> Result<u64>>,
                ));
            }
            owners
        } else {
            Vec::new()
        };
    let media_refs: Vec<MediaOwner<'_>> = media_owners
        .iter()
        .map(|(rank, planned, reconcile)| MediaOwner {
            rank: *rank,
            planned_vision_bytes: Some(planned.total_resident_bytes()),
            planned_native_ledger_bytes: Some(planned.native_ledger_bytes()),
            planned_blas_bytes: Some(planned.blas_bytes),
            reconcile: reconcile.as_ref(),
        })
        .collect();
    let (budgets, _) = preweight.budgets_with_witness(
        peers.len(),
        &media_refs,
        policy.spark_cap,
        spark_reserve,
    )?;
    let mut leftovers = Vec::with_capacity(budgets.len());
    for (rank, budget) in budgets.iter().enumerate() {
        let mut avail = budget.available()?;
        if let Some((_, planned, _)) = media_owners.iter().find(|(r, _, _)| *r == rank) {
            avail = avail.saturating_sub(planned.total_resident_bytes());
        }
        leftovers.push(avail);
    }
    Ok((leftovers, preweight.sessions()))
}

/// Extracts exact per-rank Spark remaining headroom from a solved `ResolvedPlan` (`spark0..spark{N-1}`),
/// taking the tightest phase across Load/DraftLoad/Serve/Growth.
pub(super) fn spark_leftovers_from_solved(
    solved: &cuteafd_loader_placement::placement::planner::ResolvedPlan,
    spark_ranks: usize,
) -> Vec<u64> {
    (0..spark_ranks)
        .map(|rank| {
            let id = format!("spark{rank}");
            solved
                .phases
                .iter()
                .filter(|row| row.budget == id)
                .map(|row| row.available.saturating_sub(row.owned).saturating_sub(row.opaque))
                .min()
                .unwrap_or(0)
        })
        .collect()
}

/// Extracts the tightest remaining coordinator host headroom from a solved `ResolvedPlan`.
pub(super) fn host_headroom_from_solved(
    solved: &cuteafd_loader_placement::placement::planner::ResolvedPlan,
) -> u64 {
    solved
        .phases
        .iter()
        .filter(|row| row.budget == cuteafd_loader_qwen4::placement::families::qwen4::host::HOST_BUDGET)
        .map(|row| row.available.saturating_sub(row.owned).saturating_sub(row.opaque))
        .min()
        .unwrap_or(0)
}

/// Upgrades `host.ple` to the Spark Remote Engram THP `RowCache` + registered scratch pool when
/// `plan.is_spark()`, checking the incremental delta against `host_headroom`.
/// Under `Auto`, insufficient coordinator host RAM cleanly demotes `plan` to `Local`; under
/// `Spark`, startup fails closed.
#[allow(clippy::too_many_arguments)]
pub(super) fn upgrade_host_for_spark_engram(
    plan: &mut RuntimeEngramPlan,
    host: &mut QwenHost,
    host_headroom: u64,
    cfg: &Qwen4Config,
    unit_rows: u64,
    waves: u64,
    row_bytes: u64,
    decode_rows: usize,
) -> Result<()> {
    if !plan.is_spark() {
        return Ok(());
    }
    let Some(old_ple) = host.ple else {
        return Ok(());
    };
    let new_ple = PleHost::new_for_placement(
        cfg,
        unit_rows,
        waves,
        row_bytes,
        decode_rows,
        QWEN4_ENGRAM_DECODE_LANES,
        true,
    )?;
    let delta = new_ple
        .row_cache
        .saturating_sub(old_ple.row_cache)
        .saturating_add(new_ple.engram_scratch.saturating_sub(old_ple.engram_scratch));
    if delta > host_headroom {
        let reason = format!(
            "coordinator host headroom ({host_headroom} B) cannot fit Spark Remote Engram THP RowCache + registered scratch delta ({delta} B)"
        );
        match plan.requested {
            EngramPlacementMode::Auto => {
                plan.demote_auto_to_local(reason);
                return Ok(());
            }
            EngramPlacementMode::Spark => {
                anyhow::bail!("ENGRAM_PLACEMENT=spark refused: {reason}");
            }
            EngramPlacementMode::Local => return Ok(()),
        }
    }
    host.ple = Some(new_ple);
    Ok(())
}

/// Resolves live `ENGRAM_PLACEMENT` against checkpoint PLE geometry, RDMA single-endpoint routing,
/// and live per-rank Spark leftover RAM (`tables_preloaded = false`, `kv_quota_bytes = 0`).
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_runtime_engram_plan(
    args: &EngineArgs,
    checkpoint: &Checkpoint,
    cfg: &Qwen4Config,
    rtx_gpus: usize,
    spark_leftovers: Option<&[u64]>,
    engram_sessions: Option<Vec<u64>>,
    probe_error: Option<&str>,
) -> Result<RuntimeEngramPlan> {
    resolve_runtime_engram_plan_with(
        args,
        checkpoint,
        cfg,
        rtx_gpus,
        spark_leftovers,
        engram_sessions,
        probe_error,
        |peers| resolve_coordinator_rdma_selection(peers).map(|_| ()),
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_runtime_engram_plan_with(
    args: &EngineArgs,
    checkpoint: &Checkpoint,
    cfg: &Qwen4Config,
    rtx_gpus: usize,
    spark_leftovers: Option<&[u64]>,
    engram_sessions: Option<Vec<u64>>,
    probe_error: Option<&str>,
    preflight_rdma: impl FnOnce(&[SocketAddr]) -> Result<()>,
) -> Result<RuntimeEngramPlan> {
    let validated = validate_engram_cli(args)?;
    let requested = args.engram_placement.into_mode();
    let ranks = validated.engram_peers.len();

    if cfg.ple_layers.is_empty() {
        let decision = resolve_engram_placement(
            requested,
            args.engram_warm,
            false,
            ranks,
            None,
            Some("checkpoint declares no PLE table"),
        )?;
        return Ok(RuntimeEngramPlan {
            requested,
            decision,
            spark_plan: None,
            warning: None,
            coordinator_plan: None,
            engram_peers: validated.engram_peers,
            engram_sessions,
            table_only: validated.table_only,
            row_bytes: 0,
        });
    }

    if requested == EngramPlacementMode::Local
        || ranks == 0
        || (requested == EngramPlacementMode::Auto && args.engram_warm)
    {
        let decision = resolve_engram_placement(
            requested,
            args.engram_warm,
            false,
            ranks,
            None,
            None,
        )?;
        return Ok(RuntimeEngramPlan {
            requested,
            decision,
            spark_plan: None,
            warning: None,
            coordinator_plan: None,
            engram_peers: validated.engram_peers,
            engram_sessions,
            table_only: validated.table_only,
            row_bytes: 0,
        });
    }

    if let Some(reason) = probe_error {
        let decision = resolve_engram_placement(
            requested,
            args.engram_warm,
            false,
            ranks,
            None,
            Some(reason),
        )?;
        return Ok(RuntimeEngramPlan {
            requested,
            decision,
            spark_plan: None,
            warning: None,
            coordinator_plan: None,
            engram_peers: validated.engram_peers,
            engram_sessions,
            table_only: validated.table_only,
            row_bytes: 0,
        });
    }

    let ple_layout = match prepare_qwen4_ple_engram(checkpoint, ranks) {
        Ok(layout) => layout,
        Err(error) => {
            let reason = format!("{error:#}");
            let decision = resolve_engram_placement(
                requested,
                args.engram_warm,
                false,
                ranks,
                None,
                Some(&reason),
            )?;
            return Ok(RuntimeEngramPlan {
                requested,
                decision,
                spark_plan: None,
                warning: None,
                coordinator_plan: None,
                engram_peers: validated.engram_peers,
                engram_sessions,
                table_only: validated.table_only,
                row_bytes: 0,
            });
        }
    };

    if let Err(error) = preflight_rdma(&validated.engram_peers) {
        let reason = format!("coordinator RDMA preflight unavailable for Spark Remote Engram: {error:#}");
        let decision = resolve_engram_placement(
            requested,
            args.engram_warm,
            false,
            ranks,
            None,
            Some(&reason),
        )?;
        return Ok(RuntimeEngramPlan {
            requested,
            decision,
            spark_plan: None,
            warning: None,
            coordinator_plan: None,
            engram_peers: validated.engram_peers,
            engram_sessions,
            table_only: validated.table_only,
            row_bytes: ple_layout.row_bytes,
        });
    }

    let leftovers = match spark_leftovers {
        Some(leftovers) => {
            ensure!(
                leftovers.len() == ranks,
                "Spark leftover count ({}) differs from Engram peer count ({ranks})",
                leftovers.len()
            );
            leftovers
        }
        None => {
            let decision = resolve_engram_placement(
                requested,
                args.engram_warm,
                false,
                ranks,
                None,
                Some("Spark pre-weight leftover telemetry unavailable"),
            )?;
            return Ok(RuntimeEngramPlan {
                requested,
                decision,
                spark_plan: None,
                warning: None,
                coordinator_plan: None,
                engram_peers: validated.engram_peers,
                engram_sessions,
                table_only: validated.table_only,
                row_bytes: ple_layout.row_bytes,
            });
        }
    };

    let commit = RemoteArenaDecision::Commit;
    let (spark_plan, decision) = plan_and_resolve_engram_placement(
        requested,
        args.engram_warm,
        false,
        leftovers,
        0,
        &ple_layout.column_map,
        4096,
        Some(&commit),
        None,
    )?;

    let (coordinator_plan, warning) = if decision.resolved == ResolvedEngramPlacement::Spark {
        let plan = EngramLoadCoordinatorPlan::for_layers(
            &checkpoint.snapshot,
            ple_layout.column_map,
            &[ple_layout.source],
        )?;
        let warning = (requested == EngramPlacementMode::Auto).then(|| {
            engram_unqualified_warning(
                cfg.family_id(),
                rtx_gpus,
                ranks,
                ple_layout.row_bytes,
                validated.table_only,
            )
        });
        (Some(plan), warning)
    } else {
        (None, None)
    };

    Ok(RuntimeEngramPlan {
        requested,
        decision,
        spark_plan,
        warning,
        coordinator_plan,
        engram_peers: validated.engram_peers,
        engram_sessions,
        table_only: validated.table_only,
        row_bytes: ple_layout.row_bytes,
    })
}

/// Waits for `PendingSparkAdmission` and executes the live two-phase `ENGRAM_SERVING` RDMA attach
/// lifecycle (NEVER `SparkAdmission::select()`, which discards `CompletedEngramAdmission`).
pub(super) fn complete_spark_engram_admission(
    library: Arc<NativeLibrary>,
    peers: &[SocketAddr],
    pending: PendingSparkAdmission,
) -> SparkEngramAttachOutcome {
    let completed = match pending.wait_with_engram_admission() {
        Ok(completed) => completed,
        Err(err) => return SparkEngramAttachOutcome::Fatal(err),
    };
    SparkEngramServingSession::attach_native_outcome(
        library,
        peers,
        completed,
        DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT,
    )
}

/// Enforces that a non-Engram Spark admission wait returned `CompletedEngramAdmission::Inactive`,
/// issuing a bounded `discard_prepopulated` release before failing closed if an invariant bug ever
/// left a Spark Engram arena live.
pub(super) fn ensure_inactive_spark_engram_admission(
    peers: &[SocketAddr],
    completed: CompletedEngramAdmission,
) -> Result<()> {
    match completed {
        CompletedEngramAdmission::Inactive => Ok(()),
        CompletedEngramAdmission::Declined { reason } => {
            anyhow::bail!(
                "Spark admission returned Declined Remote Engram while Qwen PLE admission kept Engram local: {reason}"
            );
        }
        CompletedEngramAdmission::SparkPrepopulated { .. } => {
            let reason = "unexpected active Remote Engram while Qwen PLE admission kept Engram local";
            let mut control_peers = Vec::with_capacity(peers.len());
            for (rank, &addr) in peers.iter().enumerate() {
                if let Ok(Some(worker_session_id)) =
                    cuteafd_transport::worker_selection::peer_worker_session_id(addr)
                {
                    control_peers.push(SparkControlPeer {
                        rank,
                        addr,
                        worker_session_id,
                    });
                }
            }
            if !control_peers.is_empty() {
                let _ = release_remote_arena_peers_with_deadline(
                    &control_peers,
                    RemoteArenaOwner::Engram,
                    reason,
                    true,
                    POST_COMMIT_RELEASE_DEADLINE,
                );
            }
            anyhow::bail!("{reason}");
        }
    }
}

/// Resolves a live [`SparkEngramAttachOutcome`] BEFORE `PleTable::load_with_options`:
/// - `Attached(session)`: emits any `[UNQUALIFIED_WORK]` warning, publishes
///   `engram-placement = spark`, and returns `Ok(Some(session))`.
/// - `DeclinedAndReleased { reason }`:
///   - under `Auto`: reverts `host.ple` to non-THP `RowCache` + `0` scratch, updates
///     `plan.decision` to `Local`, publishes `engram-placement = local`, and returns `Ok(None)`;
///   - under `Spark`: fails startup closed.
/// - `Fatal(err)`: ALWAYS fails startup closed under both `auto` and `spark`.
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_live_engram_outcome<B: RemoteArenaBackend + 'static>(
    plan: &mut RuntimeEngramPlan,
    host: &mut QwenHost,
    cfg: &Qwen4Config,
    unit_rows: u64,
    waves: u64,
    row_bytes: u64,
    decode_rows: usize,
    outcome: SparkEngramAttachOutcome<B>,
) -> Result<Option<SparkEngramServingSession<B>>> {
    match outcome {
        SparkEngramAttachOutcome::Inactive => {
            ensure!(
                !plan.is_spark(),
                "Spark worker admission returned Inactive Remote Engram while Qwen admission activated Spark Engram"
            );
            publish_engram_placement(ResolvedEngramPlacement::Local);
            Ok(None)
        }
        SparkEngramAttachOutcome::Attached(session) => {
            ensure!(
                plan.is_spark(),
                "Spark worker admission attached Remote Engram session while Qwen admission kept Engram local"
            );
            if let Some(warning) = &plan.warning {
                warning.emit();
            }
            publish_engram_placement(ResolvedEngramPlacement::Spark);
            Ok(Some(session))
        }
        SparkEngramAttachOutcome::DeclinedAndReleased { reason } => match plan.requested {
            EngramPlacementMode::Auto => {
                if host.ple.is_some() {
                    host.ple = Some(PleHost::new_for_placement(
                        cfg,
                        unit_rows,
                        waves,
                        row_bytes,
                        decode_rows,
                        QWEN4_ENGRAM_DECODE_LANES,
                        false,
                    )?);
                }
                plan.demote_auto_to_local(format!(
                    "Spark Remote Engram declined and released pre-commit ({reason}); falling back to local"
                ));
                tracing::warn!(
                    %reason,
                    "Qwen4 ENGRAM_PLACEMENT=auto fell back to mapped-only local after confirmed all-rank Spark cleanup"
                );
                publish_engram_placement(ResolvedEngramPlacement::Local);
                Ok(None)
            }
            EngramPlacementMode::Spark => {
                anyhow::bail!("ENGRAM_PLACEMENT=spark refused during live Spark startup: {reason}")
            }
            EngramPlacementMode::Local => {
                anyhow::bail!(
                    "unexpected Spark Remote Engram decline under ENGRAM_PLACEMENT=local: {reason}"
                )
            }
        },
        SparkEngramAttachOutcome::Fatal(err) => Err(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::cli::{EngramPlacementArg, test_cli};
    use crate::shared::memory_report::reconcile;
    use cuteafd_core::remote_arena::{
        ENGRAM_QWEN4_FP8_ROW_BYTES, ENGRAM_QWEN4_MOE_FP8_ROW_BYTES,
    };
    use cuteafd_ffi::thp_arena::ThpHostArena;
    use cuteafd_loader_io::formats::mapped_table::token_table::TokenTable;
    use cuteafd_loader_qwen4::families::qwen4::NgramHasher;
    use cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture;
    use cuteafd_transport::remote_arena::control::SparkRemoteArenaHost;
    use cuteafd_transport::remote_arena::control::test_fabric::{
        LoopbackSparkControlServer, MockControlFabric, MockFabricBackend, SyntheticThpSystem,
    };
    use std::io::Write;
    use std::path::Path;

    fn parse_engine(argv: &[&str]) -> clap::error::Result<EngineArgs> {
        let (_global, args) = test_cli::parse_subcommand::<EngineArgs>("serve-qwen4", argv)?;
        Ok(args)
    }

    fn base_argv<'a>(extra: &'a [&'a str]) -> Vec<&'a str> {
        let mut argv = vec![
            "cuteafd",
            "serve-qwen4",
            "--snapshot",
            "/tmp/fake-qwen4",
            "--native-lib",
            "/tmp/fake-lib.so",
        ];
        argv.extend_from_slice(extra);
        argv
    }

    #[test]
    fn cli_engram_peers_preserves_local_exl3_tp1_tp2_and_validates_hybrid_endpoints() -> Result<()> {
        // 1. TP1 table-only Sparks: `--local-experts --engram-peers ...` parses cleanly while
        //    leaving `--peers == None` and `--local-experts == true` (so `local_exl3`, expert
        //    placement, decode-graph sizing, and speculation defaults are 100% preserved).
        let tp1_local_only = parse_engine(&base_argv(&["--local-experts"]))?;
        let tp1_table_only = parse_engine(&base_argv(&[
            "--local-experts",
            "--engram-peers",
            "10.0.0.1:9100,10.0.0.2:9100",
            "--engram-placement",
            "auto",
        ]))?;
        assert!(tp1_table_only.local_experts);
        assert!(tp1_table_only.peers.is_none());
        assert_eq!(tp1_table_only.engram_placement, EngramPlacementArg::Auto);
        assert!(!tp1_table_only.engram_warm);
        assert!(tp1_table_only.decode_graphs);
        assert_eq!(tp1_table_only.mtp, 0);
        let v_tp1 = validate_engram_cli(&tp1_table_only)?;
        assert!(v_tp1.table_only);
        assert!(v_tp1.expert_peers.is_empty());
        assert_eq!(v_tp1.engram_peers.len(), 2);

        // 2. TP2 table-only Sparks: `--split-device 1 --local-experts --engram-peers ...` parses cleanly.
        let tp2_local_only = parse_engine(&base_argv(&["--split-device", "1", "--local-experts"]))?;
        let tp2_table_only = parse_engine(&base_argv(&[
            "--split-device",
            "1",
            "--local-experts",
            "--engram-peers",
            "10.0.0.1:9100,10.0.0.2:9100,10.0.0.3:9100,10.0.0.4:9100",
            "--engram-placement",
            "spark",
        ]))?;
        assert_eq!(tp2_table_only.split_device, Some(1));
        assert!(tp2_table_only.local_experts);
        assert!(tp2_table_only.peers.is_none());
        let v_tp2 = validate_engram_cli(&tp2_table_only)?;
        assert!(v_tp2.table_only);
        assert_eq!(v_tp2.engram_peers.len(), 4);

        // 2b. Verify end-to-end startup admission invariants (`flash_decode_shape`,
        //     `validate_moe_startup_args`) are byte-for-byte identical between local-only and
        //     table-only Sparks across BOTH TP1 and TP2!
        let tmp = tempfile::tempdir()?;
        let (fn_ckpt, _fn_cfg, _) =
            write_small_qwen_ple_snapshot(tmp.path(), Qwen4Architecture::FlashNext)?;
        let moe_dir = tmp.path().join("moe");
        std::fs::create_dir_all(&moe_dir)?;
        let (_moe_ckpt, moe_cfg, _) =
            write_small_qwen_ple_snapshot(&moe_dir, Qwen4Architecture::Moe)?;
        let prefill_local = tp1_local_only.resolved_prefill()?;
        let prefill_table = tp1_table_only.resolved_prefill()?;
        assert_eq!(prefill_table, prefill_local);
        let decode_local = tp1_local_only.flash_decode_shape(&fn_ckpt, None, prefill_local, 64);
        let decode_table = tp1_table_only.flash_decode_shape(&fn_ckpt, None, prefill_table, 64);
        assert_eq!(
            (
                decode_table.local_exl3,
                decode_table.kv,
                decode_table.decode_rows,
                decode_table.prefill_rows,
                decode_table.prefill_waves,
                decode_table.slots,
                decode_table.mtp_depth,
                decode_table.fp8_projections,
                decode_table.fp8_head,
            ),
            (
                decode_local.local_exl3,
                decode_local.kv,
                decode_local.decode_rows,
                decode_local.prefill_rows,
                decode_local.prefill_waves,
                decode_local.slots,
                decode_local.mtp_depth,
                decode_local.fp8_projections,
                decode_local.fp8_head,
            ),
        );
        assert!(
            tp1_table_only.local_experts
                && tp1_table_only.peers.is_none()
                && tp1_table_only.expert_window.is_none()
                && tp1_table_only.layers.is_none()
                && !tp1_table_only.shared_only,
            "table-only --engram-peers must preserve every local_exl3 precondition"
        );
        use cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MountMode;
        let moe_tp1_local =
            super::super::validate_moe_startup_args(&tp1_local_only, &moe_cfg, MountMode::DirectMount)?;
        let moe_tp1_table =
            super::super::validate_moe_startup_args(&tp1_table_only, &moe_cfg, MountMode::DirectMount)?;
        assert_eq!(moe_tp1_table.shape, moe_tp1_local.shape);
        assert_eq!(moe_tp1_table.decode_rows, moe_tp1_local.decode_rows);
        assert_eq!(moe_tp1_table.prefill, moe_tp1_local.prefill);
        assert_eq!(moe_tp1_table.mtp, moe_tp1_local.mtp);
        assert_eq!((moe_tp1_table.shape.rtx, moe_tp1_table.shape.sparks), (1, 0));

        let moe_tp2_local =
            super::super::validate_moe_startup_args(&tp2_local_only, &moe_cfg, MountMode::DirectMount)?;
        let moe_tp2_table =
            super::super::validate_moe_startup_args(&tp2_table_only, &moe_cfg, MountMode::DirectMount)?;
        assert_eq!(moe_tp2_table.shape, moe_tp2_local.shape);
        assert_eq!(moe_tp2_table.decode_rows, moe_tp2_local.decode_rows);
        assert_eq!(moe_tp2_table.prefill, moe_tp2_local.prefill);
        assert_eq!(moe_tp2_table.mtp, moe_tp2_local.mtp);
        assert_eq!((moe_tp2_table.shape.rtx, moe_tp2_table.shape.sparks), (2, 0));

        // 3. `--peers` still conflicts with `--local-experts` (Review #3295 invariant!).
        assert!(
            parse_engine(&base_argv(&[
                "--local-experts",
                "--peers",
                "10.0.0.1:9100,10.0.0.2:9100",
            ]))
            .is_err(),
            "--peers must retain conflicts_with_all = [local_experts, shared_only]"
        );

        // 4. Hybrid identical ordered `--peers == --engram-peers` passes!
        let hybrid_ok = parse_engine(&base_argv(&[
            "--peers",
            "10.0.0.1:9100,10.0.0.2:9100",
            "--engram-peers",
            "10.0.0.1:9100,10.0.0.2:9100",
            "--engram-placement",
            "auto",
        ]))?;
        let v_hyb = validate_engram_cli(&hybrid_ok)?;
        assert!(!v_hyb.table_only);
        assert_eq!(v_hyb.expert_peers, v_hyb.engram_peers);

        // 5. Hybrid strict prefix, superset, or reordered `--engram-peers` fails closed before launch!
        for bad_engram in [
            "10.0.0.1:9100",                             // strict prefix
            "10.0.0.2:9100,10.0.0.1:9100",               // reordered
            "10.0.0.1:9100,10.0.0.2:9100,10.0.0.3:9100", // superset
            "10.0.0.1:9100,10.0.0.9:9100",               // different peer
        ] {
            let bad = parse_engine(&base_argv(&[
                "--peers",
                "10.0.0.1:9100,10.0.0.2:9100",
                "--engram-peers",
                bad_engram,
            ]))?;
            let err = validate_engram_cli(&bad).expect_err("mismatched hybrid endpoints must fail closed");
            assert!(err.to_string().contains("must match --peers"), "{bad_engram}: {err:#}");
        }

        // 6. Explicit `spark` + `--engram-warm` fails closed; explicit `spark` + 0 peers fails closed.
        let spark_warm = parse_engine(&base_argv(&[
            "--local-experts",
            "--engram-peers",
            "10.0.0.1:9100",
            "--engram-placement",
            "spark",
            "--engram-warm",
        ]))?;
        assert!(
            validate_engram_cli(&spark_warm)
                .unwrap_err()
                .to_string()
                .contains("ENGRAM_WARM=on")
        );

        let spark_no_peers = parse_engine(&base_argv(&[
            "--local-experts",
            "--engram-placement",
            "spark",
        ]))?;
        assert!(
            validate_engram_cli(&spark_no_peers)
                .unwrap_err()
                .to_string()
                .contains("at least one Spark peer")
        );
        Ok(())
    }

    fn write_small_qwen_ple_snapshot(
        dir: &Path,
        arch: Qwen4Architecture,
    ) -> Result<(Checkpoint, Qwen4Config, Vec<u8>)> {
        let (model_type, text_type, arch_name, layers, hidden, ple_dim, width) = match arch {
            Qwen4Architecture::Moe => (
                "qwen4_moe",
                "qwen4_moe_text",
                "Qwen4MoeForConditionalGeneration",
                40,
                2048,
                2048,
                ENGRAM_QWEN4_MOE_FP8_ROW_BYTES,
            ),
            Qwen4Architecture::FlashNext => (
                "qwen4_exp",
                "qwen4_exp_text",
                "Qwen4ExpForConditionalGeneration",
                48,
                2560,
                2560,
                ENGRAM_QWEN4_FP8_ROW_BYTES,
            ),
        };
        let layer_types: Vec<&str> = (0..layers)
            .map(|l| if l % 4 == 3 { "full_attention" } else { "linear_attention" })
            .collect();
        let cfg_json = serde_json::json!({
            "model_type": model_type,
            "architectures": [arch_name],
            "text_config": {
                "model_type": text_type,
                "vocab_size": 248320,
                "hidden_size": hidden,
                "num_hidden_layers": layers,
                "layer_types": layer_types,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "rms_norm_eps": 1e-6,
                "hc_count": 4,
                "hc_lowrank": 256,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "rope_parameters": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000,
                    "rope_type": "default"
                },
                "indexer_n_heads": 4,
                "indexer_head_dim": 128,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "ple_layer_ids": [2],
                "ngram_size": 3,
                "heads_per_ngram": 8,
                "ple_embed_dim": ple_dim,
                "ple_conv_kernel_size": 4,
                "ngram_vocab_size_base": 100,
                "seed": 1234,
                "eos_token_id": 248044,
                "output_gate_type": "sigmoid",
                "mtp_num_hidden_layers": 1
            }
        });
        std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg_json)?)?;
        let hasher = NgramHasher::from_config(248_320, 100, 3, 8, 0, 1234, 248_044);
        let stored_rows = usize::try_from(hasher.rows())? + 11;
        let mut table = vec![0u8; stored_rows * width];
        for r in 0..stored_rows {
            for b in 0..width {
                table[r * width + b] = ((r * 17 + b * 13) & 0xFF) as u8;
            }
        }
        let prefix = "model.language_model.layers.1.ple.ple_embedding.";
        let m_bytes: Vec<u8> = hasher.multipliers.iter().flat_map(|v| v.to_le_bytes()).collect();
        let s_bytes: Vec<u8> = hasher.sizes.iter().flat_map(|v| v.to_le_bytes()).collect();
        let o_bytes: Vec<u8> = hasher.offsets.iter().flat_map(|v| v.to_le_bytes()).collect();

        let tensors: [(&str, &str, &[usize], &[u8]); 4] = [
            (&format!("{prefix}layer_multipliers"), "I64", &[3], &m_bytes),
            (&format!("{prefix}ngram_heads_vocab_sizes"), "I64", &[16], &s_bytes),
            (&format!("{prefix}ngram_heads_offsets"), "I64", &[16], &o_bytes),
            (&format!("{prefix}ngram_embedding.shard_0.weight"), "F8_E4M3", &[stored_rows, width], &table),
        ];
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for &(name, dtype, shape, data) in &tensors {
            let end = offset + data.len();
            header.insert(
                name.to_owned(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}),
            );
            offset = end;
        }
        let hbytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        let mut f = std::fs::File::create(dir.join("model.safetensors"))?;
        f.write_all(&(hbytes.len() as u64).to_le_bytes())?;
        f.write_all(&hbytes)?;
        for &(_, _, _, data) in &tensors {
            f.write_all(data)?;
        }
        f.flush()?;
        let ckpt = Checkpoint::open(dir)?;
        let cfg = Qwen4Config::from_config(&ckpt.config)?;
        Ok((ckpt, cfg, table))
    }

    #[test]
    fn runtime_startup_lifecycle_handles_committed_spark_arena_and_auto_decline_fallback() -> Result<()> {
        let _lock = reconcile::test_remote_arena_lock();
        let dir = tempfile::tempdir()?;
        let (ckpt, cfg, table) = write_small_qwen_ple_snapshot(dir.path(), Qwen4Architecture::Moe)?;

        // Build a table-only 2-Spark runtime Engram plan (`--local-experts --engram-peers ...`).
        let args = parse_engine(&base_argv(&[
            "--local-experts",
            "--engram-peers",
            "127.0.0.1:9100,127.0.0.1:9101",
            "--engram-placement",
            "auto",
        ]))?;
        let mut plan = resolve_runtime_engram_plan_with(
            &args,
            &ckpt,
            &cfg,
            1,
            Some(&[64 << 30, 64 << 30]),
            None,
            None,
            |_| Ok(()),
        )?;
        assert!(plan.is_spark());
        assert!(plan.table_only);
        assert!(plan.warning.is_some());
        let column_map = plan
            .coordinator_plan
            .as_ref()
            .expect("coordinator plan")
            .column_map
            .clone();
        let rank_bytes = column_map.per_rank_arena_bytes() as usize;
        let width = column_map.row_bytes();

        // Populate two synthetic prepopulated THP arenas directly from the Qwen PLE checkpoint
        // table (mirroring SparkNestPush / SparkLocalMount worker fill).
        let populate_rank = |rank: usize| -> Result<ThpHostArena> {
            let mut arena = ThpHostArena::allocate_with_system(
                RemoteArenaOwner::Engram.tag(),
                rank_bytes,
                &SyntheticThpSystem,
            )?;
            for col in column_map.all_columns().filter(|c| c.rank == rank) {
                let src_start = col.row_start as usize * width;
                let byte_len = col.byte_len as usize;
                let dst_start = col.remote_base_offset as usize;
                arena.as_mut_slice()[dst_start..dst_start + byte_len]
                    .copy_from_slice(&table[src_start..src_start + byte_len]);
            }
            Ok(arena)
        };

        // 1. Committed 2-Spark arena lifecycle via `LoopbackSparkControlServer` +
        //    `SparkEngramServingSession::attach_with_driver_outcome` + `resolve_live_engram_outcome`
        //    -> `into_table_reader_factory` (real 1,024-row spot-check + drop_cached + THP RowCache
        //    + registered scratch pool!).
        let fabric_ok = MockControlFabric::new();
        let s0_ok = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            6100,
            fabric_ok.responder_driver(0, false),
            Some(populate_rank(0)?),
        )));
        let s1_ok = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            1,
            6101,
            fabric_ok.responder_driver(1, false),
            Some(populate_rank(1)?),
        )));
        let init_ok = fabric_ok.initiator_driver();
        let peers_ok = [
            SparkControlPeer { rank: 0, addr: s0_ok.addr, worker_session_id: 6100 },
            SparkControlPeer { rank: 1, addr: s1_ok.addr, worker_session_id: 6101 },
        ];
        let outcome_ok = SparkEngramServingSession::attach_with_driver_outcome(
            Arc::clone(&init_ok),
            Arc::clone(&init_ok),
            None,
            &peers_ok,
            CompletedEngramAdmission::SparkPrepopulated {
                column_map: column_map.clone(),
            },
            Duration::from_secs(5),
        );
        // Keep the unit-test prefill fixture compact (`256` unit rows -> 1.75 MiB raw -> single
        // 2 MiB THP RowCache backing, well under Docker's default 8 MiB `RLIMIT_MEMLOCK`) while
        // still exercising non-trivial 2 MiB THP rounding (`thp_cache_bytes > local_cache_bytes`),
        // nonzero scratch sizing, 1,024-row spot-checking, and `Auto` decline fallback.
        const TEST_UNIT_ROWS: usize = 256;
        let mut host_committed = QwenHost::ample(&cfg, 1, TEST_UNIT_ROWS)?;
        host_committed.ple = Some(PleHost::new_for_placement(
            &cfg,
            TEST_UNIT_ROWS as u64,
            1,
            ENGRAM_QWEN4_MOE_FP8_ROW_BYTES as u64,
            64,
            QWEN4_ENGRAM_DECODE_LANES,
            true,
        )?);
        let thp_cache_bytes = host_committed.ple.unwrap().row_cache;
        let scratch_bytes = host_committed.ple.unwrap().engram_scratch;
        assert!(scratch_bytes > 0);
        let attached = resolve_live_engram_outcome(
            &mut plan,
            &mut host_committed,
            &cfg,
            TEST_UNIT_ROWS as u64,
            1,
            ENGRAM_QWEN4_MOE_FP8_ROW_BYTES as u64,
            64,
            outcome_ok,
        )?;
        let session = attached.expect("committed Spark Engram session must attach");
        assert!(s0_ok.host.has_committed_engram());
        assert!(s1_ok.host.has_committed_engram());
        assert_eq!(host_committed.ple.unwrap().row_cache, thp_cache_bytes);
        assert_eq!(host_committed.ple.unwrap().engram_scratch, scratch_bytes);
        // Attach the session to the real Qwen PLE `TokenTable` via `into_table_reader_factory`,
        // exercising the mandatory 1,024-row per-column byte-exact spot-check!
        let (scratch_lanes, scratch_slot_bytes) = PleHost::spark_scratch_geometry(
            &cfg,
            TEST_UNIT_ROWS as u64,
            width as u64,
            64,
            QWEN4_ENGRAM_DECODE_LANES,
        )?;
        let factory = session.into_table_reader_factory(scratch_lanes, scratch_slot_bytes);
        let ple_tensor = ckpt
            .tensors
            .iter()
            .find(|t| t.meta.name.ends_with("ngram_embedding.shard_0.weight"))
            .expect("PLE shard 0");
        let mapped = unsafe {
            cuteafd_loader_io::MappedTable::from_tensors(
                &ckpt.snapshot,
                &[(ple_tensor.shard.as_str(), &ple_tensor.meta)],
            )?
        };
        let shares = TokenTable::shares(TEST_UNIT_ROWS, 1, 64, cfg.ple_rows());
        assert!(
            thp_cache_bytes > TokenTable::cache_bytes(ENGRAM_QWEN4_MOE_FP8_ROW_BYTES, shares) as u64,
            "fixture shares must still exercise 2 MiB THP rounding over plain RowCache bytes"
        );
        let token_table = TokenTable::new_with_thp_system(
            mapped,
            shares,
            cfg.ple_rows(),
            cuteafd_core::memory_layout::Tag::staging("mapped-table/row-cache"),
            &SyntheticThpSystem,
        )?;
        assert_eq!(
            token_table.cache().backing_bytes(),
            cuteafd_core::remote_arena::REMOTE_ARENA_THP_BYTES,
        );
        assert!(token_table.cache().is_rdma_arena_backed());
        let readers = factory(&[&*token_table])?;
        assert_eq!(readers.len(), 1);
        drop(readers);
        drop(token_table);

        // 2. Live pre-commit `DeclinedAndReleased` under `Auto`: rank 1 has NO prepopulated arena
        //    so `attach_with_driver_outcome` rolls back rank 0 (`discard_prepopulated=true`) and
        //    returns `DeclinedAndReleased`; `resolve_live_engram_outcome` reverts `host.ple` to
        //    non-THP `RowCache` + `0` scratch BEFORE `PleTable` allocates!
        let fabric_dec = MockControlFabric::new();
        let s0_dec = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            6200,
            fabric_dec.responder_driver(0, false),
            Some(populate_rank(0)?),
        )));
        let s1_dec = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            1,
            6201,
            fabric_dec.responder_driver(1, false),
            None,
        )));
        let init_dec = fabric_dec.initiator_driver();
        let peers_dec = [
            SparkControlPeer { rank: 0, addr: s0_dec.addr, worker_session_id: 6200 },
            SparkControlPeer { rank: 1, addr: s1_dec.addr, worker_session_id: 6201 },
        ];
        let outcome_dec = SparkEngramServingSession::attach_with_driver_outcome(
            Arc::clone(&init_dec),
            Arc::clone(&init_dec),
            None,
            &peers_dec,
            CompletedEngramAdmission::SparkPrepopulated {
                column_map: column_map.clone(),
            },
            Duration::from_secs(5),
        );
        assert!(matches!(
            outcome_dec,
            SparkEngramAttachOutcome::DeclinedAndReleased { .. }
        ));
        assert!(!s0_dec.host.has_committed_engram());
        assert!(!s0_dec.host.has_prepopulated_engram());

        let mut plan_auto = resolve_runtime_engram_plan_with(
            &args,
            &ckpt,
            &cfg,
            1,
            Some(&[64 << 30, 64 << 30]),
            None,
            None,
            |_| Ok(()),
        )?;
        let mut host_fallback = QwenHost::ample(&cfg, 1, TEST_UNIT_ROWS)?;
        host_fallback.ple = Some(PleHost::new_for_placement(
            &cfg,
            TEST_UNIT_ROWS as u64,
            1,
            ENGRAM_QWEN4_MOE_FP8_ROW_BYTES as u64,
            64,
            QWEN4_ENGRAM_DECODE_LANES,
            true,
        )?);
        let fallback_session = resolve_live_engram_outcome(
            &mut plan_auto,
            &mut host_fallback,
            &cfg,
            TEST_UNIT_ROWS as u64,
            1,
            ENGRAM_QWEN4_MOE_FP8_ROW_BYTES as u64,
            64,
            outcome_dec,
        )?;
        assert!(fallback_session.is_none());
        assert_eq!(plan_auto.decision.resolved, ResolvedEngramPlacement::Local);
        assert!(plan_auto.warning.is_none());
        let expected_local_ple = PleHost::new_for_placement(
            &cfg,
            TEST_UNIT_ROWS as u64,
            1,
            ENGRAM_QWEN4_MOE_FP8_ROW_BYTES as u64,
            64,
            QWEN4_ENGRAM_DECODE_LANES,
            false,
        )?;
        assert_eq!(host_fallback.ple, Some(expected_local_ple));
        assert_eq!(host_fallback.ple.unwrap().engram_scratch, 0);
        assert_eq!(
            host_fallback.ple.unwrap().row_cache,
            TokenTable::cache_bytes(ENGRAM_QWEN4_MOE_FP8_ROW_BYTES, shares) as u64
        );

        // 3. Explicit `ENGRAM_PLACEMENT=spark` MUST refuse on `DeclinedAndReleased`!
        let spark_args = parse_engine(&base_argv(&[
            "--local-experts",
            "--engram-peers",
            "127.0.0.1:9100,127.0.0.1:9101",
            "--engram-placement",
            "spark",
        ]))?;
        let mut plan_spark = resolve_runtime_engram_plan_with(
            &spark_args,
            &ckpt,
            &cfg,
            1,
            Some(&[64 << 30, 64 << 30]),
            None,
            None,
            |_| Ok(()),
        )?;
        let mut host_spark = host_fallback.clone();
        let spark_declined: SparkEngramAttachOutcome<MockFabricBackend> =
            SparkEngramAttachOutcome::DeclinedAndReleased {
                reason: "rank 0 arena declined".into(),
            };
        let err = resolve_live_engram_outcome(
            &mut plan_spark,
            &mut host_spark,
            &cfg,
            TEST_UNIT_ROWS as u64,
            1,
            ENGRAM_QWEN4_MOE_FP8_ROW_BYTES as u64,
            64,
            spark_declined,
        )
        .err()
        .expect("explicit spark must fail closed on DeclinedAndReleased");
        assert!(
            err.to_string().contains("ENGRAM_PLACEMENT=spark refused"),
            "{err:#}"
        );

        // 4. Native outcome wrapper maps `CompletedEngramAdmission::Declined` cleanly to
        //    `DeclinedAndReleased` without touching RDMA!
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = Arc::new(fixture.load()?);
        let outcome = SparkEngramServingSession::attach_native_outcome(
            library,
            &[],
            CompletedEngramAdmission::Declined {
                reason: "pre-offer Spark decline".into(),
            },
            DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT,
        );
        assert!(matches!(
            outcome,
            SparkEngramAttachOutcome::DeclinedAndReleased { .. }
        ));
        Ok(())
    }
}
