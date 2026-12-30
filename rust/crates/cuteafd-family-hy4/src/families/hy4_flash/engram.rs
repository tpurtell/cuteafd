//! Hy4-flash (`hy4_flash`) runtime `ENGRAM_PLACEMENT` & `ENGRAM_WARM` CLI validation, live Spark
//! admission, and startup lifecycle (Item #954 PR 3).
//!
//! Mirrors DeepSeek V4.1 and Qwen4's live lifecycle (`start -> wait_with_engram_admission ->
//! SparkEngramServingSession::attach_native_outcome -> into_table_reader_factory ->
//! Hy4EngramTable::attach_spark_reader`), while keeping `--peers` strictly for routed experts (so
//! bundled `dfly2` defaults gated on `args.peers.is_empty()` stay intact on table-only Sparks!)
//! and supporting both table-only Sparks (`--peers` empty + `--engram-peers ...`) and hybrid
//! Sparks (`--peers ... --engram-peers ...`, requiring identical endpoint lists in order).
use std::collections::BTreeSet;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use cuteafd_core::remote_arena::{
    EngramPlacementDecision, EngramPlacementMode,
    RemoteArenaDecision, RemoteArenaOwner, ResolvedEngramPlacement, SparkRemoteArenaPlan,
};
use cuteafd_core::unqualified_work::UnqualifiedWorkWarning;
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_hy4::families::hy4_flash::Hy4FlashConfig;
use cuteafd_loader_hy4::families::hy4_flash::engram_remote::{
    engram_unqualified_warning, prepare_hy4_flash_engram,
};
use cuteafd_loader_hy4::placement::families::hy4_flash::{AdmittedHy4, Hy4Inputs};
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_placement::placement::{
    plan_and_resolve_engram_placement, resolve_engram_placement,
};
use cuteafd_transport::remote_arena::{
    DEFAULT_REMOTE_ARENA_CONTROL_TIMEOUT, POST_COMMIT_RELEASE_DEADLINE, RemoteArenaBackend,
    SparkControlPeer, release_remote_arena_peers_with_deadline,
};

use super::serve::ServeArgs;
use crate::shared::memory::push_engram::EngramLoadCoordinatorPlan;
use crate::shared::placement::preweight::SparkPreweight;
use crate::shared::placement::{CompletedEngramAdmission, PendingSparkAdmission};
use crate::shared::remote_arena_session::{
    SparkEngramAttachOutcome, SparkEngramServingSession, resolve_coordinator_rdma_selection,
};

/// Parsed and cross-checked Spark peer lists separating routed-expert peers (`--peers`) from
/// FP8 Remote Engram peers (`--engram-peers`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ValidatedEngramPeers {
    pub expert_peers: Vec<SocketAddr>,
    pub engram_peers: Vec<SocketAddr>,
    /// True when Sparks host ONLY the 4 FP8 Engram tables (`--peers` empty + `--engram-peers ...`).
    pub table_only: bool,
}

fn ensure_distinct_peers(peers: &[SocketAddr], flag: &str) -> Result<()> {
    let mut seen = BTreeSet::new();
    for &addr in peers {
        ensure!(seen.insert(addr), "{flag} contains duplicate Spark endpoint {addr}");
    }
    Ok(())
}

/// Validates `--engram-placement`, `--engram-warm`, `--peers`, and `--engram-peers` before any
/// checkpoint I/O, GPU allocation, or Spark RPC.
pub(super) fn validate_engram_cli(args: &ServeArgs) -> Result<ValidatedEngramPeers> {
    ensure!(
        args.peers.len() <= cuteafd_core::MAX_SPARK_WORLD,
        "Hy4-flash supports 0..={} distinct Spark peer endpoints for routed experts, got {}",
        cuteafd_core::MAX_SPARK_WORLD,
        args.peers.len()
    );
    ensure_distinct_peers(&args.peers, "--peers")?;
    ensure_distinct_peers(&args.engram_peers, "--engram-peers")?;
    if !args.peers.is_empty() && !args.engram_peers.is_empty() {
        ensure!(
            args.engram_peers == args.peers,
            "Hy4-flash hybrid --engram-peers ({:?}) must match --peers ({:?}) identically in order",
            args.engram_peers,
            args.peers
        );
    }
    let engram_peers = if !args.engram_peers.is_empty() {
        args.engram_peers.clone()
    } else {
        args.peers.clone()
    };
    ensure!(
        engram_peers.len() <= cuteafd_core::MAX_SPARK_WORLD,
        "Spark Remote Engram supports at most {} Spark ranks, got {}",
        cuteafd_core::MAX_SPARK_WORLD,
        engram_peers.len()
    );
    let mode = args.engram_placement.into_mode();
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
    let table_only = args.peers.is_empty() && !engram_peers.is_empty();
    Ok(ValidatedEngramPeers {
        expert_peers: args.peers.clone(),
        engram_peers,
        table_only,
    })
}

/// Resolved live runtime plan for Hy4-flash 4-layer FP8 Remote Engram.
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

    /// Demotes an `ENGRAM_PLACEMENT=auto` promotion cleanly back to `local`.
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

/// Probes live pre-weight free RAM on table-only Spark peers (where no routed experts and no Spark
/// vision encoder are placed), applying `SPARK_MEMORY_CAP` and deducting `reserve::spark()`.
/// Returns `(per_rank_leftovers, worker_session_ids)`.
pub(super) fn probe_spark_leftovers(peers: &[SocketAddr]) -> Result<(Vec<u64>, Vec<u64>)> {
    let peer_strings: Vec<String> = peers.iter().map(SocketAddr::to_string).collect();
    let preweight = SparkPreweight::probe(&peer_strings, Duration::from_secs(30))?;
    let policy = cuteafd_core::memory_policy::MemoryPolicy::current();
    let spark_reserve = cuteafd_loader_placement::placement::reserve::spark();
    let (budgets, _) = preweight.budgets_with_witness(
        peers.len(),
        &[],
        policy.spark_cap,
        spark_reserve,
    )?;
    let mut leftovers = Vec::with_capacity(budgets.len());
    for budget in &budgets {
        leftovers.push(budget.available()?);
    }
    Ok((leftovers, preweight.sessions()))
}

/// Extracts exact per-rank Spark remaining headroom from a solved `ResolvedPlan` (`spark0..spark{N-1}`),
/// taking the tightest phase across Load/DraftLoad/Serve/Growth (already accounting for routed
/// experts, Spark owners, Spark vision if placed, and `reserve::spark()`).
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

/// Resolves live `ENGRAM_PLACEMENT` against checkpoint 4-layer FP8 Engram geometry, RDMA
/// single-endpoint routing, and live per-rank Spark leftover RAM (`tables_preloaded = false`,
/// `kv_quota_bytes = 0`).
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_runtime_engram_plan(
    args: &ServeArgs,
    checkpoint: &Checkpoint,
    cfg: &Hy4FlashConfig,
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
    args: &ServeArgs,
    checkpoint: &Checkpoint,
    cfg: &Hy4FlashConfig,
    rtx_gpus: usize,
    spark_leftovers: Option<&[u64]>,
    engram_sessions: Option<Vec<u64>>,
    probe_error: Option<&str>,
    preflight_rdma: impl FnOnce(&[SocketAddr]) -> Result<()>,
) -> Result<RuntimeEngramPlan> {
    let validated = validate_engram_cli(args)?;
    let requested = args.engram_placement.into_mode();
    let ranks = validated.engram_peers.len();

    if cfg.engram_layers.is_empty() {
        let decision = resolve_engram_placement(
            requested,
            args.engram_warm,
            false,
            ranks,
            None,
            Some("checkpoint declares no Engram layers"),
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
            row_bytes: cfg.engram_table_rows().bytes(),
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
            row_bytes: cfg.engram_table_rows().bytes(),
        });
    }

    let layout = match prepare_hy4_flash_engram(checkpoint, cfg, ranks) {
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
                row_bytes: cfg.engram_table_rows().bytes(),
            });
        }
    };

    let row_bytes = layout.column_map.row_bytes();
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
            row_bytes,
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
                row_bytes,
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
        &layout.column_map,
        4096,
        Some(&commit),
        None,
    )?;

    let (coordinator_plan, warning) = if decision.resolved == ResolvedEngramPlacement::Spark {
        let plan = EngramLoadCoordinatorPlan::for_layers(
            &checkpoint.snapshot,
            layout.column_map,
            &layout.sources,
        )?;
        let warning = (requested == EngramPlacementMode::Auto)
            .then(|| engram_unqualified_warning(rtx_gpus, ranks, validated.table_only));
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
        row_bytes,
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
                "Spark admission returned Declined Remote Engram while Hy4-flash admission kept Engram local: {reason}"
            );
        }
        CompletedEngramAdmission::SparkPrepopulated { .. } => {
            let reason = "unexpected active Remote Engram while Hy4-flash admission kept Engram local";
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

/// Resolves a live [`SparkEngramAttachOutcome`] BEFORE logging the final memory plan, recording
/// provenance, or allocating any GPU / THP / `Hy4EngramHost` resources:
/// - `Attached(session)`: emits any `[UNQUALIFIED_WORK]` warning, publishes
///   `engram-placement = spark`, keeps the Spark-upgraded `(inputs, admitted)` plan/ledger, and
///   returns `Ok(Some(session))`.
/// - `DeclinedAndReleased { reason }`:
///   - under `Auto`: reconciles BOTH `inputs` and `admitted` back to `local_backup` (non-THP
///     `RowCache`s + `0` scratch bytes, so the logged/reported memory plan and host ledger stay
///     100% consistent), updates `plan.decision` to `Local`, publishes `engram-placement = local`,
///     and returns `Ok(None)`;
///   - under `Spark`: fails startup closed.
/// - `Fatal(err)`: ALWAYS fails startup closed under both `auto` and `spark`.
pub(super) fn resolve_live_engram_outcome<B: RemoteArenaBackend + 'static>(
    plan: &mut RuntimeEngramPlan,
    inputs: &mut Hy4Inputs,
    admitted: &mut AdmittedHy4,
    local_backup: Option<(Hy4Inputs, AdmittedHy4)>,
    outcome: SparkEngramAttachOutcome<B>,
) -> Result<Option<SparkEngramServingSession<B>>> {
    match outcome {
        SparkEngramAttachOutcome::Inactive => {
            ensure!(
                !plan.is_spark(),
                "Spark worker admission returned Inactive Remote Engram while Hy4-flash admission activated Spark Engram"
            );
            publish_engram_placement(ResolvedEngramPlacement::Local);
            Ok(None)
        }
        SparkEngramAttachOutcome::Attached(session) => {
            ensure!(
                plan.is_spark(),
                "Spark worker admission attached Remote Engram session while Hy4-flash admission kept Engram local"
            );
            if let Some(warning) = &plan.warning {
                warning.emit();
            }
            publish_engram_placement(ResolvedEngramPlacement::Spark);
            Ok(Some(session))
        }
        SparkEngramAttachOutcome::DeclinedAndReleased { reason } => match plan.requested {
            EngramPlacementMode::Auto => {
                let (local_inputs, local_admitted) = local_backup.context(
                    "Hy4-flash ENGRAM_PLACEMENT=auto fallback missing local pre-upgrade solved plan",
                )?;
                ensure!(
                    local_inputs.engram_scratch_bytes == 0,
                    "Hy4-flash local fallback backup must charge 0 Engram scratch bytes"
                );
                *inputs = local_inputs;
                *admitted = local_admitted;
                plan.demote_auto_to_local(format!(
                    "Spark Remote Engram declined and released pre-commit ({reason}); falling back to local"
                ));
                tracing::warn!(
                    %reason,
                    "Hy4-flash ENGRAM_PLACEMENT=auto fell back to mapped-only local after confirmed all-rank Spark cleanup"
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
    use crate::shared::cli::EngramPlacementArg;
    use crate::shared::memory_report::reconcile;
    use clap::Parser;
    use cuteafd_core::MlaKvLayout;
    use cuteafd_ffi::thp_arena::ThpHostArena;
    use cuteafd_loader_hy4::families::hy4_flash::engram::{
        Hy4EngramHasher, Hy4EngramLookahead, Hy4EngramShape, Hy4EngramTable, read_lookup_table,
    };
    use cuteafd_loader_hy4::families::hy4_flash::engram_remote::test_fixture::{
        LAYER_PRIMES, write_hy4_fp8_engram_snapshot,
    };
    use cuteafd_loader_hy4::families::hy4_flash::weight_layout::CoordinatorWeights;
    use cuteafd_loader_hy4::families::hy4_flash::HY4_ENGRAM_DECODE_LANES;
    use cuteafd_loader_hy4::placement::families::hy4_flash as hy4_place;
    use cuteafd_loader_hy4::placement::families::hy4_flash::{LocalBacking, LocalPackage, SparkCharge};
    use cuteafd_loader_hy4::serving_capacity::hy4_graphs::Hy4GraphLayout;
    use cuteafd_loader_io::formats::mapped_preload::MappedPlacement;
    use cuteafd_loader_io::formats::mapped_table::ReadPriority;
    use cuteafd_loader_io::formats::mapped_warm::TableWarm;
    use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
    use cuteafd_loader_placement::placement::planner::{
        Baseline, Budget, Context as PlanContext, Location, Operation, PrefillShape,
    };
    use cuteafd_loader_placement::placement::{
        AttentionPlacement, Onboard, PoolFacts, PoolMemory,
    };
    use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
    use cuteafd_transport::remote_arena::control::SparkRemoteArenaHost;
    use cuteafd_transport::remote_arena::control::test_fabric::{
        LoopbackSparkControlServer, MockControlFabric, MockFabricBackend, SyntheticThpSystem,
    };
    use std::collections::BTreeMap;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn parse_serve(extra: &[&str]) -> clap::error::Result<ServeArgs> {
        let mut argv = vec![
            "cuteafd",
            "serve-hy4f",
            "--snapshot",
            "/tmp/fake-hy4-flash",
            "--native-lib",
            "/tmp/fake-lib.so",
        ];
        argv.extend_from_slice(extra);
        let cli = crate::cli::Cli::try_parse_from(argv)?;
        let crate::cli::Commands::ServeHy4f(args) = cli.command else {
            unreachable!("expected ServeHy4f");
        };
        Ok(args)
    }

    fn build_synthetic_hy4_inputs(cfg: &Hy4FlashConfig, prefill: PrefillShape, decode_rows: u32) -> Result<Hy4Inputs> {
        let context = PlanContext::resolve(262_144, None);
        let modes = hy4_place::layer_modes(cfg, 1, AttentionPlacement::Heads);
        let routed = cfg.routed_layers();
        let mut facts = PoolFacts::new(context, None, 64);
        facts.memory = vec![PoolMemory {
            available_bytes: 96u64 << 30,
            bytes_per_unit: 12 * 64 * 1024,
        }];
        let pool = cuteafd_loader_placement::placement::prepare_pool(facts)?;
        let target = CoordinatorWeights {
            rank: 0,
            layers: (0..42).collect(),
            arena: WeightArenaLayout::new(
                "hy4_flash/target/gpu0",
                vec![("lm_head.weight".to_string(), 120_832 * 3072 * 2)],
            )?,
            core: BTreeMap::new(),
            fp8: BTreeMap::new(),
        };
        let shape = Hy4EngramShape::new(
            prefill.rows as usize,
            prefill.waves as usize,
            decode_rows as usize,
            cfg.engram_layers.len(),
            cfg.engram_table_rows(),
        )?;
        let backings: Vec<Vec<LocalBacking>> = (0..=routed.len())
            .map(|count| {
                if count == 0 {
                    Vec::new()
                } else {
                    vec![LocalBacking {
                        gpu: 0,
                        layers: routed[..count].to_vec(),
                        arena: WeightArenaLayout::new(
                            "hy4_flash/experts/gpu0",
                            vec![("experts".to_string(), count * (128usize << 20))],
                        )
                        .expect("arena"),
                        workspace: vec![("exl3_ws".to_string(), 16u64 << 20)],
                        tp2_rows: None,
                    }]
                }
            })
            .collect();
        Ok(Hy4Inputs {
            vision: None,
            cfg: cfg.clone(),
            kv_format: MlaKvLayout::I8,
            swa_format: MlaKvLayout::I8,
            gpus: 1,
            spark_ranks: 0,
            context,
            pool,
            prefill,
            decode_rows,
            sequences: 16,
            prefix_mark_slots: 16,
            targets: vec![target],
            target_mount_load: Default::default(),
            draft: None,
            placement: AttentionPlacement::Heads,
            modes,
            routed: routed.clone(),
            expert_usage: None,
            local: LocalPackage::Installed { backings },
            spark: vec![
                vec![SparkCharge {
                    experts: 0,
                    owners: 0,
                    runtime: 0,
                    load: Ok(0),
                }];
                routed.len() + 1
            ],
            links: Vec::new(),
            budgets: vec![
                hy4_place::planned_budget(0, 96u64 << 30, 96u64 << 30, 1u64 << 30),
                Budget {
                    id: "host".into(),
                    locations: vec![Location::HOST, Location::PINNED],
                    physical_bytes: 512u64 << 30,
                    logical_bytes: 512u64 << 30,
                    baseline: Baseline::Forecast {
                        occupied: 0,
                        source: "host".into(),
                        assumed: false,
                    },
                    headroom: 16u64 << 30,
                },
            ],
            code: vec![256u64 << 20],
            graph_reserve: vec![0],
            host_prefix: cuteafd_loader_placement::placement::planner::serving::HostPrefixOwners {
                quota_bytes: 0,
                chunk_bytes: 1,
            },
            raw_host_quota_bytes: 0,
            host_geometry: cuteafd_core::prefix::HostCacheGeometry {
                unit_rows: 64,
                page_bytes: 0,
                mark_bytes: 0,
                draft_bytes: 0,
                draft_page_bytes: 0,
            },
            prefix_entries: 0,
            prefix_min_tokens: None,
            kv_tier_host: None,
            engram_mapped: MappedPlacement {
                mapped: 4,
                ..Default::default()
            },
            engram_row_cache_bytes: shape.cache_bytes() as u64,
            engram_staging_bytes: shape.staging_bytes() as u64,
            engram_scratch_bytes: 0,
            resident_weight_limit: None,
            fused_mul1_head: false,
            bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
            target_prefill: None,
            fitq2: None,
            partial_expert_cache: None,
            dmabuf_kv: false,
        })
    }

    #[test]
    fn cli_engram_peers_preserves_dfly2_defaults_tp1_tp2_and_validates_hybrid_endpoints() -> Result<()> {
        // 1. TP1 table-only Sparks: `--engram-peers ...` with empty `--peers` keeps
        //    `args.peers.is_empty() == true` so bundled `dfly2` auto-enable, `prefill()`,
        //    `Hy4GraphLayout`, and `decode_rows` stay 100% identical to local-only serving!
        let tp1_local = parse_serve(&[])?;
        let tp1_table = parse_serve(&[
            "--engram-peers",
            "10.55.0.1:19441,10.55.0.2:19441",
            "--engram-placement",
            "auto",
        ])?;
        assert!(tp1_table.peers.is_empty());
        assert_eq!(tp1_table.engram_peers.len(), 2);
        assert_eq!(tp1_table.engram_placement, EngramPlacementArg::Auto);
        assert!(!tp1_table.engram_warm);
        assert!(tp1_table.dfly2.is_none() && tp1_table.peers.is_empty());
        assert_eq!(tp1_table.prefill()?, tp1_local.prefill()?);
        assert_eq!(
            Hy4GraphLayout::resolve(1, tp1_table.peers.len()),
            Hy4GraphLayout::resolve(1, tp1_local.peers.len())
        );
        let v_tp1 = validate_engram_cli(&tp1_table)?;
        assert!(v_tp1.table_only);
        assert!(v_tp1.expert_peers.is_empty());
        assert_eq!(v_tp1.engram_peers.len(), 2);

        // 2. TP2 table-only Sparks: `--split-device 1 --engram-peers ...` with empty `--peers`
        //    preserves `dfly2` auto-enable, `tp2_dflash`, `prefill()`, and `Hy4GraphLayout`!
        let tp2_local = parse_serve(&["--split-device", "1"])?;
        let tp2_table = parse_serve(&[
            "--split-device",
            "1",
            "--engram-peers",
            "10.55.0.1:19441,10.55.0.2:19441,10.55.0.3:19441,10.55.0.4:19441",
            "--engram-placement",
            "spark",
        ])?;
        assert_eq!(tp2_table.split_device, Some(1));
        assert!(tp2_table.peers.is_empty());
        assert!(tp2_table.dfly2.is_none() && tp2_table.peers.is_empty());
        assert_eq!(tp2_table.prefill()?, tp2_local.prefill()?);
        assert_eq!(
            Hy4GraphLayout::resolve(2, tp2_table.peers.len()),
            Hy4GraphLayout::resolve(2, tp2_local.peers.len())
        );
        let v_tp2 = validate_engram_cli(&tp2_table)?;
        assert!(v_tp2.table_only);
        assert_eq!(v_tp2.engram_peers.len(), 4);

        // 3. Hybrid identical ordered `--peers == --engram-peers` passes!
        let hybrid_ok = parse_serve(&[
            "--peers",
            "10.55.0.1:19441,10.55.0.2:19441",
            "--engram-peers",
            "10.55.0.1:19441,10.55.0.2:19441",
            "--engram-placement",
            "auto",
        ])?;
        let v_hyb = validate_engram_cli(&hybrid_ok)?;
        assert!(!v_hyb.table_only);
        assert_eq!(v_hyb.expert_peers, v_hyb.engram_peers);

        // 4. Hybrid strict prefix, reordered, superset, or different endpoint fails closed!
        for bad_engram in [
            "10.55.0.1:19441",
            "10.55.0.2:19441,10.55.0.1:19441",
            "10.55.0.1:19441,10.55.0.2:19441,10.55.0.3:19441",
            "10.55.0.1:19441,10.55.0.9:19441",
        ] {
            let bad = parse_serve(&[
                "--peers",
                "10.55.0.1:19441,10.55.0.2:19441",
                "--engram-peers",
                bad_engram,
            ])?;
            let err = validate_engram_cli(&bad)
                .expect_err("mismatched hybrid endpoints must fail closed");
            assert!(err.to_string().contains("must match --peers"), "{bad_engram}: {err:#}");
        }

        // 5. Duplicate endpoints, `spark + warm`, and `spark + 0 peers` fail closed!
        let dup = parse_serve(&["--engram-peers", "10.55.0.1:19441,10.55.0.1:19441"])?;
        assert!(validate_engram_cli(&dup).unwrap_err().to_string().contains("duplicate"));

        let spark_warm = parse_serve(&[
            "--engram-peers",
            "10.55.0.1:19441",
            "--engram-placement",
            "spark",
            "--engram-warm",
        ])?;
        assert!(
            validate_engram_cli(&spark_warm)
                .unwrap_err()
                .to_string()
                .contains("ENGRAM_WARM=on")
        );

        let spark_no_peers = parse_serve(&["--engram-placement", "spark"])?;
        assert!(
            validate_engram_cli(&spark_no_peers)
                .unwrap_err()
                .to_string()
                .contains("at least one Spark peer")
        );

        // 6. FITQ 2.0 any-Sparks (#1505, OCR #5596): 7 and 8 routed-expert Spark peers pass,
        //    while 9 (> MAX_SPARK_WORLD) fails closed.
        for count in [7usize, 8] {
            let peers = (1..=count)
                .map(|i| format!("10.55.0.{i}:19441"))
                .collect::<Vec<_>>()
                .join(",");
            let ok = parse_serve(&["--peers", &peers])?;
            let v = validate_engram_cli(&ok)?;
            assert!(!v.table_only);
            assert_eq!(v.expert_peers.len(), count);
            assert_eq!(v.engram_peers.len(), count);
        }
        let nine_peers = (1..=9)
            .map(|i| format!("10.55.0.{i}:19441"))
            .collect::<Vec<_>>()
            .join(",");
        let too_many = parse_serve(&["--peers", &nine_peers])?;
        let err = validate_engram_cli(&too_many)
            .expect_err("9 routed-expert Spark peers must fail closed");
        assert!(
            err.to_string().contains(&format!("0..={}", cuteafd_core::MAX_SPARK_WORLD)),
            "unexpected 9-peer error: {err:#}"
        );
        Ok(())
    }

    /// Sparks cannot open the second checkpoint that a FITQ 2.0 package takes its tables from. With peers for the
    /// tables alone, `auto` keeps the tables on the coordinator, so the start asks no Spark for expert layers.
    #[test]
    fn peers_for_the_tables_alone_leave_a_fitq2_package_local() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let view = cuteafd_loader_hy4::families::hy4_flash::fitq2::fixture::install(dir.path(), |_| None).view;
        let checkpoint = Checkpoint::open_view(&view)?;
        let cfg = Hy4FlashConfig::from_hf(&checkpoint.config)?;
        let resolve = |placement| {
            let args = parse_serve(&["--engram-peers", "127.0.0.1:19441,127.0.0.1:19442", "--engram-placement", placement])?;
            assert!(args.peers.is_empty());
            resolve_runtime_engram_plan_with(&args, &checkpoint, &cfg, 1, Some(&[64 << 30, 64 << 30]), None, None, |_| Ok(()))
        };
        let plan = resolve("auto")?;
        assert!(plan.table_only && !plan.is_spark() && plan.coordinator_plan.is_none());
        assert!(plan.decision.reason.contains("second checkpoint"), "{}", plan.decision.reason);
        let error = format!("{:#}", resolve("spark").err().context("Sparks got the tables")?);
        assert!(error.contains("second checkpoint"), "{error}");
        Ok(())
    }

    #[test]
    fn runtime_startup_lifecycle_handles_4_layer_spark_attach_spot_check_auto_decline_reconcile_and_warm() -> Result<()> {
        let _lock = reconcile::test_remote_arena_lock();
        let dir = tempfile::tempdir()?;
        let (cfg, layer_tables) = write_hy4_fp8_engram_snapshot(dir.path(), &LAYER_PRIMES, 3)?;
        let view = CheckpointView::select(dir.path(), CoreView::K8Compact)?;
        let ckpt = Checkpoint::open_view(&view)?;

        // Resolve a table-only 2-Spark runtime Engram plan (`--peers` empty, `--engram-peers` set).
        let args = parse_serve(&[
            "--engram-peers",
            "127.0.0.1:19441,127.0.0.1:19442",
            "--engram-placement",
            "auto",
        ])?;
        let mut plan = resolve_runtime_engram_plan_with(
            &args,
            &ckpt,
            &cfg,
            2,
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
        assert_eq!(column_map.num_layers(), 4);
        assert_eq!(column_map.all_columns().count(), 64);
        assert_eq!(column_map.row_bytes(), cuteafd_core::remote_arena::ENGRAM_HY4_FLASH_FP8_ROW_BYTES);
        let rank_bytes = column_map.per_rank_arena_bytes() as usize;
        let width = column_map.row_bytes();

        // Populate two synthetic prepopulated THP arenas directly from the 4-layer Hy4 FP8 tables.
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
                    .copy_from_slice(&layer_tables[col.layer][src_start..src_start + byte_len]);
            }
            Ok(arena)
        };

        // Keep the unit-test prefill fixture compact (`256` unit rows -> 1.37 MiB raw -> single
        // 2 MiB THP RowCache backing per layer, down from 10 MiB/layer) and inject
        // `SyntheticThpSystem` so the test never depends on live host `RLIMIT_MEMLOCK` while still
        // exercising 2 MiB THP rounding, 4-layer spot-check/gather, and `Auto` decline fallback.
        const TEST_PREFILL_ROWS: u64 = 256;
        let prefill = PrefillShape { rows: TEST_PREFILL_ROWS, waves: 1 };
        let decode_rows = 64u32;
        let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();
        let shape = Hy4EngramShape::new(TEST_PREFILL_ROWS as usize, 1, decode_rows as usize, 4, cfg.engram_table_rows())?;
        let expected_local_cache = shape.cache_bytes() as u64;
        let expected_thp_cache = shape.cache_bytes_thp() as u64;
        assert!(
            expected_thp_cache > expected_local_cache,
            "fixture shares must still exercise 2 MiB THP rounding over plain RowCache bytes"
        );
        let expected_scratch = shape.spark_scratch_total_bytes(HY4_ENGRAM_DECODE_LANES)? as u64;

        let local_inputs = build_synthetic_hy4_inputs(&cfg, prefill, decode_rows)?;
        let solve_req = hy4_place::request(
            local_inputs.context,
            None,
            Onboard::Layers(cfg.routed_layers().len()),
            prefill,
            Operation::Serving,
            None,
            replies,
        );
        let local_admitted = local_inputs.admit(solve_req.clone())?;
        let mut spark_inputs = local_inputs.with_spark_engram(true)?;
        assert_eq!(spark_inputs.engram_row_cache_bytes, expected_thp_cache);
        assert_eq!(spark_inputs.engram_scratch_bytes, expected_scratch);
        let mut spark_admitted = spark_inputs.admit(solve_req.clone())?;
        assert!(
            spark_admitted
                .solved
                .facts
                .allocations
                .iter()
                .any(|a| a.id == "hy4_flash.engram.engram_scratch" && a.bytes == expected_scratch)
        );

        // 1. Committed 2-Spark arena lifecycle via `LoopbackSparkControlServer` +
        //    `SparkEngramServingSession::attach_with_driver_outcome` + `resolve_live_engram_outcome`
        //    -> `into_table_reader_factory` across all 4 layers (64 columns, real 1,024-row
        //    per-column byte-exact spot-check + `drop_cached` + 4 THP RowCaches + 4 RegisteredScratchPools
        //    + `Hy4EngramLookahead` + live RDMA gather verification!).
        let fabric_ok = MockControlFabric::new();
        let s0_ok = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            7100,
            fabric_ok.responder_driver(0, false),
            Some(populate_rank(0)?),
        )));
        let s1_ok = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            1,
            7101,
            fabric_ok.responder_driver(1, false),
            Some(populate_rank(1)?),
        )));
        let init_ok = fabric_ok.initiator_driver();
        let peers_ok = [
            SparkControlPeer { rank: 0, addr: s0_ok.addr, worker_session_id: 7100 },
            SparkControlPeer { rank: 1, addr: s1_ok.addr, worker_session_id: 7101 },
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
        let session = resolve_live_engram_outcome(
            &mut plan,
            &mut spark_inputs,
            &mut spark_admitted,
            Some((local_inputs.clone(), local_admitted)),
            outcome_ok,
        )?
        .expect("committed Spark Engram session must attach");
        assert!(s0_ok.host.has_committed_engram());
        assert!(s1_ok.host.has_committed_engram());
        assert_eq!(spark_inputs.engram_row_cache_bytes, expected_thp_cache);
        assert_eq!(spark_inputs.engram_scratch_bytes, expected_scratch);

        // Open all 4 THP-backed `Hy4EngramTable`s, attach all 4 Spark readers via
        // `into_table_reader_factory` BEFORE `Hy4EngramLookahead::new`, and verify byte-exact
        // decoded BF16 gathers against local mapped tables!
        let (scratch_lanes, scratch_slot_bytes) =
            shape.spark_scratch_geometry(HY4_ENGRAM_DECODE_LANES)?;
        let factory = session.into_table_reader_factory(scratch_lanes, scratch_slot_bytes);
        let shares = shape.cache_shares();
        let mut spark_tables = Vec::with_capacity(4);
        let mut local_tables = Vec::with_capacity(4);
        let mut hashers = Vec::with_capacity(4);
        for &layer in &cfg.engram_layers {
            let lookup = read_lookup_table(&ckpt, layer, cfg.engram_lookup_table_size)?;
            hashers.push(Arc::new(Hy4EngramHasher::new(&cfg, layer, lookup)?));
            let spark_t = Arc::new(unsafe {
                Hy4EngramTable::open_with_thp_system(
                    &ckpt,
                    &cfg,
                    layer,
                    shares,
                    cuteafd_core::memory_layout::Tag::staging("mapped-table/row-cache"),
                    &SyntheticThpSystem,
                )?
            });
            assert_eq!(
                spark_t.token_table().cache().backing_bytes(),
                cuteafd_core::remote_arena::REMOTE_ARENA_THP_BYTES,
            );
            assert!(spark_t.token_table().cache().is_rdma_arena_backed());
            let local_t = Arc::new(unsafe { Hy4EngramTable::open(&ckpt, &cfg, layer, shares)? });
            spark_tables.push(spark_t);
            local_tables.push(local_t);
        }
        let spot_tables: Vec<&dyn cuteafd_loader_io::SpotCheckTable> = spark_tables
            .iter()
            .map(|t| t.token_table().as_ref() as &dyn cuteafd_loader_io::SpotCheckTable)
            .collect();
        let readers = factory(&spot_tables)?;
        assert_eq!(readers.len(), 4);
        for (table, reader) in spark_tables.iter().zip(readers) {
            table.attach_spark_reader(reader)?;
            assert!(table.is_spark_backed());
        }
        let token_tables: Vec<_> = spark_tables
            .iter()
            .map(|t| Arc::clone(t.token_table()))
            .collect();
        let _lookahead = Hy4EngramLookahead::new(token_tables, hashers)?;
        // Spot-verify live RDMA-backed gather matches local mapped gather bit-for-bit across all 4 layers.
        for li in 0..4 {
            let total_rows = spark_tables[li].rows() as u64;
            let row_ids: Vec<u64> = (0..16u64).map(|i| (i * 97 + li as u64 * 13) % total_rows).collect();
            let mut dst_spark = vec![0u8; row_ids.len() * 96 * 2];
            let mut dst_local = vec![0u8; row_ids.len() * 96 * 2];
            spark_tables[li].gather_decoded_bf16_into(&row_ids, ReadPriority::Decode, li == 0, &mut dst_spark)?;
            local_tables[li].gather_decoded_bf16_into(&row_ids, ReadPriority::Decode, li == 0, &mut dst_local)?;
            assert_eq!(dst_spark, dst_local, "layer index {li} Spark RDMA gather must match local bit-for-bit");
        }
        drop(_lookahead);
        for table in &spark_tables {
            table.fail_and_drain_spark_reader("test teardown");
        }
        drop(spark_tables);

        // 2. Local `ENGRAM_WARM=on` (`TableWarm` with 8 readers across all 4 `Hy4EngramTable`s)
        //    starts after readiness flips true and stops cleanly on drop!
        let ready_flag = Arc::new(AtomicBool::new(false));
        let ready_check = Arc::clone(&ready_flag);
        let local_arc = Arc::new(local_tables);
        let warm = TableWarm::start(
            "hy4-engram",
            Arc::clone(&local_arc),
            |ts| ts.iter().map(|t| t.mapped()).collect(),
            super::super::weights::ENGRAM_WARM_READERS,
            move || ready_check.load(Ordering::Acquire),
        )?;
        ready_flag.store(true, Ordering::Release);
        std::thread::sleep(Duration::from_millis(20));
        drop(warm);
        drop(local_arc);

        // 3. Live pre-commit `DeclinedAndReleased` under `Auto`: rank 1 has NO prepopulated arena
        //    so `attach_with_driver_outcome` rolls back rank 0 (`discard_prepopulated=true`) and
        //    returns `DeclinedAndReleased`. `resolve_live_engram_outcome` reconciles BOTH
        //    `RuntimeEngramPlan` AND `(inputs, admitted)` back to non-THP `RowCache`s + `0` scratch
        //    BEFORE logging/allocating!
        let fabric_dec = MockControlFabric::new();
        let s0_dec = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            0,
            7200,
            fabric_dec.responder_driver(0, false),
            Some(populate_rank(0)?),
        )));
        let s1_dec = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
            1,
            7201,
            fabric_dec.responder_driver(1, false),
            None,
        )));
        let init_dec = fabric_dec.initiator_driver();
        let peers_dec = [
            SparkControlPeer { rank: 0, addr: s0_dec.addr, worker_session_id: 7200 },
            SparkControlPeer { rank: 1, addr: s1_dec.addr, worker_session_id: 7201 },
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
            2,
            Some(&[64 << 30, 64 << 30]),
            None,
            None,
            |_| Ok(()),
        )?;
        let local_inputs_fb = build_synthetic_hy4_inputs(&cfg, prefill, decode_rows)?;
        let local_admitted_fb = local_inputs_fb.admit(solve_req.clone())?;
        let mut active_inputs = local_inputs_fb.with_spark_engram(true)?;
        let mut active_admitted = active_inputs.admit(solve_req.clone())?;
        let fallback_session = resolve_live_engram_outcome(
            &mut plan_auto,
            &mut active_inputs,
            &mut active_admitted,
            Some((local_inputs_fb, local_admitted_fb)),
            outcome_dec,
        )?;
        assert!(fallback_session.is_none());
        assert_eq!(plan_auto.decision.resolved, ResolvedEngramPlacement::Local);
        assert!(plan_auto.warning.is_none());
        // Verify solved plan AND `Hy4Inputs` reconciled back to local non-THP + 0 scratch!
        assert_eq!(active_inputs.engram_row_cache_bytes, expected_local_cache);
        assert_eq!(active_inputs.engram_scratch_bytes, 0);
        assert!(
            !active_admitted
                .solved
                .facts
                .allocations
                .iter()
                .any(|a| a.id == "hy4_flash.engram.engram_scratch"),
            "fallback solved plan must not retain remote-arena/engram-scratch"
        );
        let row_cache_alloc = active_admitted
            .solved
            .facts
            .allocations
            .iter()
            .find(|a| a.id == "hy4_flash.engram.row_cache")
            .expect("local row_cache allocation");
        assert_eq!(row_cache_alloc.bytes, expected_local_cache);
        assert_eq!(row_cache_alloc.location, Location::HOST);

        // 4. Explicit `ENGRAM_PLACEMENT=spark` MUST refuse on `DeclinedAndReleased`!
        let spark_args = parse_serve(&[
            "--engram-peers",
            "127.0.0.1:19441,127.0.0.1:19442",
            "--engram-placement",
            "spark",
        ])?;
        let mut plan_spark = resolve_runtime_engram_plan_with(
            &spark_args,
            &ckpt,
            &cfg,
            2,
            Some(&[64 << 30, 64 << 30]),
            None,
            None,
            |_| Ok(()),
        )?;
        let mut spark_only_inputs = active_inputs.with_spark_engram(true)?;
        let mut spark_only_admitted = spark_only_inputs.admit(solve_req)?;
        let spark_declined: SparkEngramAttachOutcome<MockFabricBackend> =
            SparkEngramAttachOutcome::DeclinedAndReleased {
                reason: "rank 0 arena declined".into(),
            };
        let err = resolve_live_engram_outcome(
            &mut plan_spark,
            &mut spark_only_inputs,
            &mut spark_only_admitted,
            None,
            spark_declined,
        )
        .err()
        .expect("explicit spark must fail closed on DeclinedAndReleased");
        assert!(
            err.to_string().contains("ENGRAM_PLACEMENT=spark refused"),
            "{err:#}"
        );

        // 5. Native outcome wrapper maps `CompletedEngramAdmission::Declined` cleanly to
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

        // 6. Post-commit rollback protection (Review #3308 Finding #2):
        //    (a) If `attach_tables` fails (e.g., layer-count / spot-check mismatch after Spark
        //        commit), `SparkEngramServingSession` MUST release every committed Spark arena
        //        before returning `Err` so no Spark leaks 61.5 GiB across admissions.
        //    (b) If a session is dropped before `attach_tables`, its `Drop` guard MUST likewise
        //        release every committed Spark arena.
        {
            let fabric_rb = MockControlFabric::new();
            let s0_rb = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
                0,
                7300,
                fabric_rb.responder_driver(0, false),
                Some(populate_rank(0)?),
            )));
            let s1_rb = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
                1,
                7301,
                fabric_rb.responder_driver(1, false),
                Some(populate_rank(1)?),
            )));
            let init_rb = fabric_rb.initiator_driver();
            let peers_rb = [
                SparkControlPeer { rank: 0, addr: s0_rb.addr, worker_session_id: 7300 },
                SparkControlPeer { rank: 1, addr: s1_rb.addr, worker_session_id: 7301 },
            ];
            let session_rb = match SparkEngramServingSession::attach_with_driver_outcome(
                Arc::clone(&init_rb),
                Arc::clone(&init_rb),
                None,
                &peers_rb,
                CompletedEngramAdmission::SparkPrepopulated {
                    column_map: column_map.clone(),
                },
                Duration::from_secs(5),
            ) {
                SparkEngramAttachOutcome::Attached(s) => s,
                _ => anyhow::bail!("expected Attached session for rollback test"),
            };
            assert!(s0_rb.host.has_committed_engram());
            assert!(s1_rb.host.has_committed_engram());
            let (lanes, slot_bytes) = shape.spark_scratch_geometry(HY4_ENGRAM_DECODE_LANES)?;
            let factory_rb = session_rb.into_table_reader_factory(lanes, slot_bytes);
            // Pass empty slice -> fails layer-count check inside `attach_tables` after commit!
            let attach_err = factory_rb(&[])
                .err()
                .expect("mismatched table slice must fail attach_tables");
            assert!(attach_err.to_string().contains("differs from column map layers"), "{attach_err:#}");
            assert!(!s0_rb.host.has_committed_engram(), "rank 0 committed arena leaked after attach_tables error");
            assert!(!s0_rb.host.has_prepopulated_engram(), "rank 0 prepopulated arena leaked after attach_tables error");
            assert!(!s1_rb.host.has_committed_engram(), "rank 1 committed arena leaked after attach_tables error");
            assert!(!s1_rb.host.has_prepopulated_engram(), "rank 1 prepopulated arena leaked after attach_tables error");
        }
        {
            let fabric_drop = MockControlFabric::new();
            let s0_drop = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
                0,
                7400,
                fabric_drop.responder_driver(0, false),
                Some(populate_rank(0)?),
            )));
            let s1_drop = LoopbackSparkControlServer::spawn(Arc::new(SparkRemoteArenaHost::new(
                1,
                7401,
                fabric_drop.responder_driver(1, false),
                Some(populate_rank(1)?),
            )));
            let init_drop = fabric_drop.initiator_driver();
            let peers_drop = [
                SparkControlPeer { rank: 0, addr: s0_drop.addr, worker_session_id: 7400 },
                SparkControlPeer { rank: 1, addr: s1_drop.addr, worker_session_id: 7401 },
            ];
            let session_drop = match SparkEngramServingSession::attach_with_driver_outcome(
                Arc::clone(&init_drop),
                Arc::clone(&init_drop),
                None,
                &peers_drop,
                CompletedEngramAdmission::SparkPrepopulated {
                    column_map: column_map.clone(),
                },
                Duration::from_secs(5),
            ) {
                SparkEngramAttachOutcome::Attached(s) => s,
                _ => anyhow::bail!("expected Attached session for drop rollback test"),
            };
            assert!(s0_drop.host.has_committed_engram());
            assert!(s1_drop.host.has_committed_engram());
            drop(session_drop);
            assert!(!s0_drop.host.has_committed_engram(), "rank 0 leaked on unattached session drop");
            assert!(!s1_drop.host.has_committed_engram(), "rank 1 leaked on unattached session drop");
        }
        Ok(())
    }
}
