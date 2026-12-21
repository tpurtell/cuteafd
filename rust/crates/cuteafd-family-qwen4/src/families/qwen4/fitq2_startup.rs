//! Qwen4 MoE native FITQ 2.0 daemon preflight checks and Spark/RTX package contract
//! verification (#930).
//!
//! Enforces fail-closed before CUDA library load or allocation:
//! - Single quantized dense core (`fq6`), `rot_in = rot_out = 128`, NO MC views
//!   (`CORE_VIEW != original` refused).
//! - Validated `Qwen4Fitq2Catalog` (exact pair/half-step resolution, `<= 2` routed codes).
//! - Three-state `a8_block_size` + `#31367` Spark A16/A8 policy + `SPARK_PREFILL_REPLY_FORMAT=bf16`.
//! - Strict batch-invariant decode contract (`decode_rows == 64`, exact-row decode graphs,
//!   decode capacities `<= 128` strictly A16).
//! - Installed Spark (`1, 2, 4, 8` Sparks) and RTX (`1, 2` RTX) EXL3 program bank keys +
//!   `PROGRAMS.json` compact-core stages + dense `fq6` `fitq_srow_bytes=4` programs.
//! - Zero `"other"` arena bytes and an **arena/weight-and-workspace lower-bound estimate**
//!   (quantized core/routed arenas + `Kind::Exact` checkpoint tensors + listed workspaces;
//!   excludes KV-cache capacity and coordinator serving overhead, which remain gated on
//!   `#1061` and coordinator KV-pool admission).

use super::{engine, EngineArgs};
use crate::shared::{
    experts::{
        exl3::{
            execution::{Exl3Execution, Exl3Prefill},
            fitq2 as shared_exl3_fitq2,
        },
        rtx::exl3::fitq2::fitq2_rtx_workspace_requests,
    },
    placement::{Fitq2RemoteSparkRankInput, Fitq2SparkRankInput, SparkAdmission},
    prefix::HostBudget,
    token_io::EmbedPlacement,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    memory_layout::Category,
    remote_arena::EngramPlacementMode,
    DType, Exl3RowPolicy, ExpertGeometry, SparkReplyFormat,
};
use cuteafd_loader_io::formats::{
    exl3_contract::mtp,
    fitq2::Kind,
    mapped_preload::{host_memory_before_process, MappedPlacement},
    mapped_table::table_reactor_workspace_bytes,
};
use cuteafd_loader_placement::{
    formats::fitq2::{RoutedLayerStaging, RtxWorkspace},
    placement::{
        attention,
        planner::{
            assess, Allocation, ComponentKind, Facts, Lifetime, Location, Phase, PhaseOrder,
        },
        reserve, AttentionPlacement, Onboard, SparkWorkingSet,
    },
    plan::checkpoint::{Checkpoint, CheckpointTensor, CheckpointView, CoreView},
    serving_capacity::spark_host_transport,
    V41Exl3Layer,
};
use cuteafd_loader_plan::plan::spark_executions::SparkBackend;
use cuteafd_loader_qwen4::{
    families::qwen4::{
        config::Qwen4Architecture,
        fitq2::{
            package_root_beside, solve_fitq2_memory_layout_with_live,
            spark_census_workspace_bound, verify_program_bank,
            Fitq2LiveRtxSample, Fitq2LiveSamples, Fitq2LiveSparkSample, ProgramBankVerification,
            Qwen4Fitq2Catalog, Qwen4Fitq2MemoryTable, Qwen4Fitq2StagingPlan, Qwen4Fitq2Topology,
        },
        packs_prefill, Qwen4Config,
    },
    placement::families::qwen4::{
        host::{
            mtp_pinned_logits_bytes, pinned_logits_bytes_rows, prefix_geometry_for_moe_rht128,
            prefix_quota, scoring_logits_bytes_rows, units_of, HostMemory, PleHost, QwenHost,
            UploadInputs, QWEN4_ENGRAM_DECODE_LANES,
        },
        moe_plan::{is_public_rht128_i4mr, MountMode},
    },
};
use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
};

/// Pure-CPU preflight validation and arena/weight-and-workspace lower-bound estimate inputs
/// for a Qwen4 MoE native FITQ 2.0 launch.
///
/// `rtx_budgets` and `spark_budgets` are checked against the weight-and-workspace lower-bound
/// estimate (including quantized core/routed arenas, `Kind::Exact` checkpoint tensors, and
/// listed workspaces); full KV-cache and coordinator serving admission remains gated on `#1061`.
pub struct Fitq2PreflightEstimateRequest<'a> {
    pub args: &'a EngineArgs,
    pub rtx_budgets: &'a [u64],
    pub spark_budgets: &'a [u64],
    pub spark_reply: SparkReplyFormat,
    pub mount_mode: MountMode,
    pub rank_sms: &'a [usize],
}

/// Validated preflight state and arena/weight-and-workspace lower-bound table produced
/// without touching CUDA.
#[derive(Debug)]
pub struct ValidatedFitq2PreflightEstimate {
    pub catalog: Qwen4Fitq2Catalog,
    pub topology: Qwen4Fitq2Topology,
    pub bank: ProgramBankVerification,
    pub memory: Qwen4Fitq2MemoryTable,
}

/// Validate CLI flags, `CORE_VIEW`, batch-invariant decode invariants, and the FITQ 2.0
/// checkpoint catalog + topology.
pub fn validate_qwen4_fitq2_cli_and_catalog(
    args: &EngineArgs,
    cfg: &Qwen4Config,
    view: &CheckpointView,
    mount_mode: MountMode,
) -> Result<(Qwen4Fitq2Catalog, Qwen4Fitq2Topology)> {
    ensure!(
        cfg.architecture == Qwen4Architecture::Moe,
        "expected Qwen4Architecture::Moe for native FITQ 2.0"
    );
    ensure!(
        args.core_view == CoreView::Original,
        "Qwen4 MoE FITQ 2.0 checkpoints have one quantized core; CORE_VIEW={} is not accepted (no MC views)",
        args.core_view.name()
    );
    ensure!(
        args.mtp == 0,
        "Qwen4 MoE native FITQ 2.0 checkpoints leave stored MTP weights inactive; set SPECULATOR=dflash2 or off"
    );
    ensure!(
        !args.shared_only && args.expert_window.is_none(),
        "Qwen4 MoE FITQ 2.0 requires admitted resident/Spark routed experts; --shared-only and --expert-window are unsupported"
    );
    ensure!(
        args.layers.is_none_or(|n| n == cfg.layers),
        "Qwen4 MoE FITQ 2.0 startup requires all {} layers",
        cfg.layers
    );
    ensure!(
        !args.fp8_decode && !args.fp8_prefill_w8a8 && !args.mtp_fp8_head,
        "Qwen4 MoE FITQ 2.0 uses its single native fq6 dense core; disable --fp8-decode / --mtp-fp8-head"
    );
    let requested_attn = attention::parse(&args.attention_placement).map_err(anyhow::Error::msg)?;
    ensure!(
        requested_attn.is_none() || requested_attn == Some(AttentionPlacement::Layers),
        "Qwen4 MoE FITQ 2.0 supports whole-layer attention only (ATTENTION_PLACEMENT=auto or layers)"
    );
    ensure!(
        args.engram_placement.into_mode() != EngramPlacementMode::Spark,
        "Qwen4 MoE native FITQ 2.0 does not enable Spark Remote Engram (use local or auto engram placement)"
    );

    let mut devices = vec![args.device];
    if let Some(peer) = args.split_device {
        ensure!(peer != args.device, "Qwen4 MoE dual devices must differ");
        devices.push(peer);
    }
    let rtx = devices.len();
    let sparks = args
        .peers
        .as_deref()
        .map_or(0, |peers| peers.split(',').filter(|p| !p.is_empty()).count());
    ensure!(
        sparks > 0 || args.local_experts,
        "Qwen4 MoE FITQ 2.0 requires --peers (1, 2, 4 or 8 Spark ranks) or --local-experts"
    );

    // Strict batch-invariant decode contract: fixed 64-row decode slot, exact-row graphs
    // (trellis dense core does not use live-bucketed decode graphs).
    let decode_rows = args.resolved_decode_rows_for(cfg.family_id(), args.slots.max(1) as u64)?;
    ensure!(
        decode_rows == engine::DECODE_ROWS,
        "Qwen4 MoE FITQ 2.0 strict batch-invariant decode requires decode_rows={} (resolved {decode_rows})",
        engine::DECODE_ROWS
    );
    ensure!(
        args.decode_graph_buckets != crate::shared::decode_graph::DecodeGraphBuckets::On,
        "Qwen4 MoE FITQ 2.0 trellis core requires exact-row decode graphs (disable --decode-graph-buckets=on)"
    );

    let prefill = args.resolved_prefill_for(Qwen4Architecture::Moe)?;
    let onboard = match args.onboard.map(|s| s.resolve(cfg.layers)) {
        Some(Onboard::Layers(count)) => count,
        None | Some(Onboard::Auto) => {
            if sparks == 0 {
                cfg.layers
            } else {
                0
            }
        }
    };

    let catalog = Qwen4Fitq2Catalog::open(view)?;
    let topology = Qwen4Fitq2Topology::new(
        rtx,
        sparks,
        onboard,
        cfg.layers,
        usize::try_from(prefill.unit_rows)?,
        usize::try_from(prefill.waves)?,
        decode_rows,
        mount_mode,
    )?;
    Ok((catalog, topology))
}

/// Fail-closed pure-CPU preflight validation and **arena/weight-and-workspace lower-bound
/// estimate** for Qwen4 MoE native FITQ 2.0: validates `CORE_VIEW`, checkpoint catalog,
/// Spark/RTX topology (`1/2/4/8` Sparks, `1/2` RTX), `PROGRAMS.json` compact-core + dense
/// `fq6` (`fitq_srow_bytes=4`) + EXL3 program bank keys, `#31367` + `a8_block_size` prefill
/// policy, zero `"other"` arena bytes, and the RTX/Spark weight-and-workspace lower-bound
/// budget check (including `Kind::Exact` checkpoint tensors; NOT full physical KV-cache +
/// coordinator serving admission, which awaits `#1061` and coordinator KV-pool admission).
pub fn validate_qwen4_fitq2_preflight_estimate(
    req: &Fitq2PreflightEstimateRequest<'_>,
) -> Result<ValidatedFitq2PreflightEstimate> {
    ensure!(
        req.args.core_view == CoreView::Original,
        "Qwen4 MoE FITQ 2.0 checkpoints have one quantized core; CORE_VIEW={} is not accepted (no MC views)",
        req.args.core_view.name()
    );
    let cfg = Qwen4Config::read(&req.args.snapshot)?;
    let view = CheckpointView::select(&req.args.snapshot, req.args.core_view)?;
    let (catalog, topology) =
        validate_qwen4_fitq2_cli_and_catalog(req.args, &cfg, &view, req.mount_mode)?;
    let bank = verify_program_bank(
        &catalog,
        &topology,
        &req.args.manifest,
        req.args.fitq_prefill,
        req.spark_reply,
        req.rank_sms,
    )?;
    let memory = Qwen4Fitq2MemoryTable::build(
        &catalog,
        &topology,
        None,
        req.args.fitq_prefill,
        Some(&req.args.manifest),
        req.spark_reply,
    )?;
    for rank in &memory.rtx_ranks {
        ensure!(
            rank.other_bytes() == 0,
            "Qwen4 MoE FITQ 2.0 RTX rank {} has non-zero 'other' arena bytes ({})",
            rank.partition.rank,
            rank.other_bytes()
        );
    }
    for rank in &memory.spark_ranks {
        ensure!(
            rank.other_bytes() == 0,
            "Qwen4 MoE FITQ 2.0 Spark rank {} has non-zero 'other' arena bytes ({})",
            rank.partition.rank,
            rank.other_bytes()
        );
    }
    memory.check_weight_and_workspace_lower_bound_budgets(req.rtx_budgets, req.spark_budgets)?;
    Ok(ValidatedFitq2PreflightEstimate {
        catalog,
        topology,
        bank,
        memory,
    })
}

/// Validated native FITQ 2.0 checkpoint state held on [`super::Opened`], with ZERO
/// legacy `Exl3Catalog` dependency and verified Option-C / `fitq_srow_bytes == 4` bank.
#[derive(Debug, Clone)]
pub struct OpenedFitq2 {
    pub view: CheckpointView,
    pub catalog: Qwen4Fitq2Catalog,
    pub topology: Qwen4Fitq2Topology,
    pub bank: ProgramBankVerification,
    pub staging: Qwen4Fitq2StagingPlan,
    pub spark_reply: SparkReplyFormat,
}

/// Preflighted Option-C RTX routed-expert plan for one coordinator rank (`Whole` or `Tp2`),
/// verified via [`fitq2_rtx_workspace_requests`], single rank-wide [`rank_arena_layout`], and
/// [`Exl3Execution::validate_planned_residencies`] BEFORE any GPU allocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitq2RtxRoutedPreflight {
    pub rank: usize,
    pub package: PathBuf,
    pub arena_bytes: usize,
    pub workspace: RtxWorkspace,
    pub required_budget_bytes: usize,
    pub layer_ids: Vec<usize>,
}

impl Fitq2RtxRoutedPreflight {
    pub(super) fn verify_mount(
        &self,
        rank: usize,
        rows: usize,
        policy: cuteafd_loader_placement::plan::fitq_prefill::Policy,
        layers: &[usize],
    ) -> Result<()> {
        ensure!(
            self.rank == rank && self.workspace.rows == rows
                && self.workspace.policy == policy && self.layer_ids == layers,
            "Qwen4 FITQ 2.0 RTX rank {rank} mount differs from preflight rank, rows, policy or layers"
        );
        Ok(())
    }
}

/// Bind each live package to the exact two workspace requests and packed arena admitted
/// for this rank. An equal total cannot compensate for a change in either allocation.
pub(super) fn preflight_admitted_rtx(
    fitq2: &OpenedFitq2,
    table: &Qwen4Fitq2MemoryTable,
    manifest: &Path,
    device_ids: &[i32],
) -> Result<Vec<Fitq2RtxRoutedPreflight>> {
    ensure!(table.topology == fitq2.topology, "Qwen4 FITQ 2.0 RTX admission topology changed");
    let budgets = table.rtx_ranks.iter()
        .map(|rank| rank.routed_budget_bytes())
        .collect::<Result<Vec<_>>>()?;
    let plans = preflight_fitq2_rtx_routed(
        &fitq2.view, &fitq2.catalog, &fitq2.topology, &fitq2.bank, &fitq2.staging,
        manifest, device_ids, &budgets,
    )?;
    for (rank, admitted) in table.rtx_ranks.iter().enumerate() {
        let plan = plans.get(rank);
        ensure!(
            admitted.partition.rank == rank
                && admitted.routed_workspace == plan.map(|p| p.workspace)
                && admitted.routed_arena.as_ref().map(|a| a.bytes()) == plan.map(|p| p.arena_bytes),
            "Qwen4 FITQ 2.0 RTX rank {rank} workspace or arena differs from admission"
        );
    }
    Ok(plans)
}

/// Preflight RTX routed-expert packages, single rank-wide arena layouts, and Option-C
/// residencies for `1x` (`rtx-tp1`, `Whole`) or `2x` (`rtx-tp2`, `Tp2`) coordinator ranks
/// strictly BEFORE any GPU allocation or upload.
#[allow(clippy::too_many_arguments)]
pub fn preflight_fitq2_rtx_routed(
    view: &CheckpointView,
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    bank: &ProgramBankVerification,
    staging: &Qwen4Fitq2StagingPlan,
    manifest_path: &Path,
    device_ids: &[i32],
    rtx_routed_budgets: &[usize],
) -> Result<Vec<Fitq2RtxRoutedPreflight>> {
    staging.verify_binding(view, catalog, topology, bank)?;
    ensure!(
        device_ids.len() == topology.rtx_ranks && rtx_routed_budgets.len() == topology.rtx_ranks,
        "Qwen4 FITQ 2.0 RTX routed preflight device/budget counts ({}/{}) differ from rtx_ranks ({})",
        device_ids.len(),
        rtx_routed_budgets.len(),
        topology.rtx_ranks
    );
    if topology.onboard_layers == 0 {
        return Ok(Vec::new());
    }

    let geometry = ExpertGeometry::QWEN4_MOE;
    let row_policy = Exl3RowPolicy::for_geometry(geometry);
    let max_rows = topology.bound_rows();
    let policy = bank.resolved_prefill.rtx_routed;
    let exl3_prefill = Exl3Prefill::from(policy);
    let pkg_root = package_root_beside(manifest_path, &catalog.package_name())?;
    let capacities = row_policy.capacities(max_rows)?;

    let mut out = Vec::with_capacity(topology.rtx_ranks);
    for rank in 0..topology.rtx_ranks {
        let part = topology.rtx_partition(&catalog.geometry, rank)?;
        let package = pkg_root.join(&part.layout_name);
        let requests = fitq2_rtx_workspace_requests(
            geometry,
            &package,
            topology.rtx_ranks,
            max_rows,
            policy,
            bank.tile_order,
        )?;
        let workspace_bytes = requests[0].checked_add(requests[1])
            .context("Qwen4 FITQ 2.0 RTX workspace overflow")?;
        let rank_layers = &staging.rtx_routed[rank];
        ensure!(
            rank_layers.len() == topology.onboard_layers,
            "Qwen4 FITQ 2.0 RTX rank {rank} routed layer count ({}) != onboard_layers ({})",
            rank_layers.len(),
            topology.onboard_layers
        );
        let mut residencies = Vec::with_capacity(rank_layers.len());
        let mut plan_refs = Vec::with_capacity(rank_layers.len());
        let mut layer_ids = Vec::with_capacity(rank_layers.len());
        for (layer, layer_plan) in rank_layers {
            ensure!(
                !layer_plan.spark,
                "Qwen4 FITQ 2.0 RTX rank {rank} layer {layer} ({}) requires spark=false staging plan",
                layer_plan.layer_prefix
            );
            shared_exl3_fitq2::verify_fitq2_layer_identity(
                V41Exl3Layer::Backbone(*layer),
                layer_plan,
                Some(view),
            )?;
            residencies.push(shared_exl3_fitq2::residency_for_fitq2_layer(
                V41Exl3Layer::Backbone(*layer),
                layer_plan,
            )?);
            plan_refs.push(layer_plan);
            layer_ids.push(*layer);
        }
        let arena = shared_exl3_fitq2::rank_arena_layout(device_ids[rank], "fitq2", &plan_refs)?;
        let residency_refs: Vec<&_> = residencies.iter().collect();
        for &cap in &capacities {
            Exl3Execution::validate_planned_residencies(
                &exl3_prefill.directory(&package, cap),
                &residency_refs,
                geometry,
            )?;
        }
        let required_budget_bytes = arena
            .bytes()
            .checked_add(workspace_bytes)
            .context("Qwen4 FITQ 2.0 RTX routed budget overflow")?;
        ensure!(
            required_budget_bytes <= rtx_routed_budgets[rank],
            "Qwen4 FITQ 2.0 RTX rank {rank} routed arena ({}) + workspace ({workspace_bytes}) = \
             {required_budget_bytes} bytes exceeds admitted budget {} bytes",
            arena.bytes(),
            rtx_routed_budgets[rank]
        );
        out.push(Fitq2RtxRoutedPreflight {
            rank,
            package,
            arena_bytes: arena.bytes(),
            workspace: RtxWorkspace {
                rows: max_rows, policy, requests,
            },
            required_budget_bytes,
            layer_ids,
        });
    }
    Ok(out)
}

/// Catalog-free native FITQ 2.0 Spark admission plan built directly from ONE unified
/// [`SparkAdmission::plan_fitq2`] call across `1/2/4` pure-TP Sparks (`ep_world == 1`) AND
/// `8` EP2 x TP4 Sparks (`world == 8, ep_world == 2, tp_world == 4`, contiguous `0..128` /
/// `128..256` global experts per rank).
pub struct Fitq2SparkAdmissionPlan {
    pub ep_world: usize,
    pub tp_world: usize,
    pub layers: Vec<usize>,
    pub admission: SparkAdmission,
}

impl Fitq2SparkAdmissionPlan {
    /// Total Spark rank count (`ep_world * tp_world`).
    pub fn total_ranks(&self) -> usize {
        self.ep_world * self.tp_world
    }

    /// Header-derived per-rank Spark bytes across all `0..total_ranks()` Spark ranks
    /// (resident expert arena, driver page tables, transport I/O, and SM121 execution owners).
    pub fn planned_rank_bytes(&self) -> Vec<u64> {
        self.admission.planned_rank_bytes()
    }

    /// Bind probed worker session IDs (`0..total_ranks()`) to the unified
    /// [`SparkAdmission`] so restarted/swapped Spark workers fail closed.
    pub fn with_expected_worker_sessions(mut self, sessions: &[u64]) -> Result<Self> {
        ensure!(
            sessions.len() == self.total_ranks(),
            "Qwen4 FITQ 2.0 probed Spark session count ({}) differs from admitted Spark ranks ({})",
            sessions.len(),
            self.total_ranks()
        );
        self.admission = self.admission.with_expected_worker_sessions(sessions.to_vec())?;
        Ok(self)
    }

    /// Start and reconcile the unified [`SparkAdmission`] against `peers` (`0..total_ranks()`).
    pub fn start_and_wait(self, peers: &[SocketAddr]) -> Result<()> {
        ensure!(
            peers.len() == self.total_ranks(),
            "Qwen4 FITQ 2.0 Spark peer count ({}) differs from admitted Spark ranks ({})",
            peers.len(),
            self.total_ranks()
        );
        let pending = self.admission.start(peers)?;
        let completed = pending.wait_with_engram_admission()?;
        super::engram::ensure_inactive_spark_engram_admission(peers, completed)?;
        Ok(())
    }
}

/// Build catalog-free native FITQ 2.0 Spark admission via ONE unified
/// [`SparkAdmission::plan_fitq2`] call across `1/2/4` pure-TP Sparks AND `8` EP2 x TP4
/// Sparks (`world = 8, routed_tp = 4, ep_groups = 2`, contiguous `0..128` / `128..256`
/// global experts at width 128), enforcing `spark == true`, non-positional layer identity,
/// disjoint global expert coverage, `other_bytes == 0`, strict SM121 non-segment Option-C
/// `fitq2_routed_layout`, `fitq_srow_bytes == 4`, and exact SM121 `execution_owners`.
pub fn plan_fitq2_spark_admissions(
    view: &CheckpointView,
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    bank: &ProgramBankVerification,
    staging: &Qwen4Fitq2StagingPlan,
    manifest_path: &Path,
    spark_budgets: &[usize],
) -> Result<Fitq2SparkAdmissionPlan> {
    staging.verify_binding(view, catalog, topology, bank)?;
    ensure!(
        topology.has_spark_layers(),
        "plan_fitq2_spark_admissions requires a topology with remote Spark layers"
    );
    ensure!(
        spark_budgets.len() == topology.spark_ranks,
        "Qwen4 FITQ 2.0 Spark budget count ({}) differs from spark_ranks ({})",
        spark_budgets.len(),
        topology.spark_ranks
    );

    let spark_prefill = bank
        .resolved_prefill
        .spark_routed
        .context("Qwen4 FITQ 2.0 Spark topology missing resolved prefill policy")?;
    let part0 = topology.spark_partition(&catalog.geometry, 0)?;
    let ep_world = part0.ep_world;
    let tp_world = part0.tp_world;
    let world = topology.spark_ranks;
    ensure!(
        ep_world * tp_world == world,
        "Qwen4 FITQ 2.0 Spark partition ep={ep_world} x tp={tp_world} != {world}"
    );

    let geometry = ExpertGeometry::QWEN4_MOE;
    let backend = SparkBackend::Exl3(Exl3RowPolicy::for_geometry(geometry));
    let model = super::admission::moe_exl3_spark_model(
        backend,
        topology.bound_rows(),
        topology.prefill_waves as u64,
        topology.decode_rows,
    )?;

    let rtx_layers: Vec<usize> = (0..topology.onboard_layers).collect();
    let spark_layers: Vec<usize> = (topology.onboard_layers..topology.total_layers).collect();
    let working = SparkWorkingSet {
        rtx_layers,
        spark_layers: spark_layers.clone(),
        spark_ranks: world,
        prefill_lanes: 1,
    };
    let pkg_root = package_root_beside(manifest_path, &catalog.package_name())?;
    // Honor the verification mode recorded during `verify_program_bank` rather than re-scanning
    // disk, so missing/removed local Spark artifacts fail admission closed instead of silently
    // switching a locally verified bank to census-only remote admission.
    let local_spark_bank = bank.spark_bank_verified_locally;

    let mut owned_plans: Vec<Vec<RoutedLayerStaging>> = Vec::with_capacity(world);
    let mut owned_pkgs: Vec<PathBuf> = Vec::with_capacity(world);
    let mut remote_bounds: Vec<cuteafd_core::expert_geometry::SparkWorkspaceBytes> =
        Vec::with_capacity(world);
    for global_rank in 0..world {
        let expected_ep = global_rank / tp_world;
        let expected_tp = global_rank % tp_world;
        let part = topology.spark_partition(&catalog.geometry, global_rank)?;
        ensure!(
            part.ep_world == ep_world
                && part.tp_world == tp_world
                && part.ep_rank == expected_ep
                && part.tp_rank == expected_tp
                && part.expert_count == part0.expert_count
                && part.expert_start == expected_ep * part0.expert_count
                && part.width == part0.width,
            "Qwen4 FITQ 2.0 Spark rank {global_rank} partition disagrees with EP{ep_world}xTP{tp_world}"
        );
        let rank_layers = &staging.spark_routed[global_rank];
        ensure!(
            rank_layers.len() == spark_layers.len(),
            "Qwen4 FITQ 2.0 Spark rank {global_rank} layer count ({}) != assigned layers ({})",
            rank_layers.len(),
            spark_layers.len()
        );
        let mut plans = Vec::with_capacity(rank_layers.len());
        for (&expected_layer, (layer, plan)) in spark_layers.iter().zip(rank_layers.iter()) {
            ensure!(
                *layer == expected_layer,
                "Qwen4 FITQ 2.0 Spark rank {global_rank} layer {layer} != expected {expected_layer}"
            );
            ensure!(
                plan.spark,
                "Qwen4 FITQ 2.0 Spark rank {global_rank} layer {layer} ({}) requires spark=true staging plan",
                plan.layer_prefix
            );
            plans.push(plan.clone());
        }
        owned_plans.push(plans);
        if local_spark_bank {
            owned_pkgs.push(pkg_root.join(&part.layout_name));
        } else {
            remote_bounds.push(spark_census_workspace_bound(
                &part,
                &model.executions,
                spark_prefill,
            )?);
        }
    }

    let admission = if local_spark_bank {
        let inputs: Vec<Fitq2SparkRankInput<'_>> = (0..world)
            .map(|rank| Fitq2SparkRankInput {
                plans: &owned_plans[rank],
                package: &owned_pkgs[rank],
                device_budget: spark_budgets[rank],
            })
            .collect();
        SparkAdmission::plan_fitq2(
            view,
            geometry,
            &working,
            world,
            model,
            spark_prefill,
            &inputs,
        )
        .with_context(|| {
            format!(
                "Qwen4 FITQ 2.0 SparkAdmission::plan_fitq2 failed (world={world}, EP{ep_world}xTP{tp_world})"
            )
        })?
    } else {
        let inputs: Vec<Fitq2RemoteSparkRankInput<'_>> = (0..world)
            .map(|rank| Fitq2RemoteSparkRankInput {
                plans: &owned_plans[rank],
                workspace_bound: remote_bounds[rank],
                device_budget: spark_budgets[rank],
            })
            .collect();
        SparkAdmission::plan_fitq2_remote_workers(
            view,
            geometry,
            &working,
            world,
            model,
            spark_prefill,
            &inputs,
        )
        .with_context(|| {
            format!(
                "Qwen4 FITQ 2.0 SparkAdmission::plan_fitq2_remote_workers failed (world={world}, EP{ep_world}xTP{tp_world})"
            )
        })?
    };

    Ok(Fitq2SparkAdmissionPlan {
        ep_world,
        tp_world,
        layers: spark_layers,
        admission,
    })
}

/// Verified bank + staging-plan + Option-C RTX/Spark execution gate run strictly BEFORE
/// `NativeLibrary::load` or any GPU allocation during Qwen4 MoE native FITQ 2.0 startup.
pub fn prepare_fitq2_execution_gate(
    args: &EngineArgs,
    cfg: &Qwen4Config,
    view: CheckpointView,
    mount_mode: MountMode,
    rank_sms: &[usize],
) -> Result<OpenedFitq2> {
    let (catalog, topology) =
        validate_qwen4_fitq2_cli_and_catalog(args, cfg, &view, mount_mode)?;
    let spark_reply = SparkReplyFormat::resolve(
        cuteafd_core::spark_reply::requested().prefill,
        false,
    );
    let bank = verify_program_bank(
        &catalog,
        &topology,
        &args.manifest,
        args.fitq_prefill,
        spark_reply,
        rank_sms,
    )?;
    let staging = Qwen4Fitq2StagingPlan::build(
        &view,
        &catalog,
        &topology,
        None,
        bank.resolved_prefill,
        bank.tile_order,
    )?;
    staging.verify_binding(&view, &catalog, &topology, &bank)?;

    let mut device_ids = vec![args.device];
    if let Some(peer) = args.split_device {
        device_ids.push(peer);
    }
    if topology.onboard_layers > 0 {
        let rtx_ceilings = vec![usize::MAX; topology.rtx_ranks];
        preflight_fitq2_rtx_routed(
            &view,
            &catalog,
            &topology,
            &bank,
            &staging,
            &args.manifest,
            &device_ids,
            &rtx_ceilings,
        )?;
    }
    if topology.has_spark_layers() {
        let spark_ceilings = vec![usize::MAX; topology.spark_ranks];
        plan_fitq2_spark_admissions(
            &view,
            &catalog,
            &topology,
            &bank,
            &staging,
            &args.manifest,
            &spark_ceilings,
        )?;
    }

    Ok(OpenedFitq2 {
        view,
        catalog,
        topology,
        bank,
        staging,
        spark_reply,
    })
}

/// Sample post-program-load, pre-weight allocatable `(free, total)` VRAM plus measured
/// loaded module bytes and tracked device allocations on each RTX coordinator rank.
pub fn sample_fitq2_rtx_live_memory(
    devices: &[crate::shared::memory::device::Device<'_>],
    inventory: &crate::shared::inventory::RuntimeInventory,
) -> Result<Vec<Fitq2LiveRtxSample>> {
    ensure!(
        inventory.gpus.len() == devices.len(),
        "Qwen4 FITQ 2.0 runtime inventory rank count ({}) != device count ({})",
        inventory.gpus.len(),
        devices.len()
    );
    let ledger = cuteafd_ffi::memory_ledger::snapshot();
    let mut samples = Vec::with_capacity(devices.len());
    for (rank, &device) in devices.iter().enumerate() {
        let (free, total) = device.run(|| device.library.cuda_allocatable_memory_info())?;
        let tracked = ledger.total(cuteafd_ffi::memory_ledger::Space::Device, device.id) as u64;
        samples.push(Fitq2LiveRtxSample::with_startup_measurements(
            free as u64,
            total as u64,
            tracked,
            inventory.gpus[rank].module_bytes,
        ));
    }
    Ok(samples)
}

/// Solve and enforce Qwen4 MoE native FITQ 2.0 live per-rank memory admission from
/// post-program-load RTX `(free_bytes, total_bytes)` samples (and optional live Spark
/// samples), strictly BEFORE any weight upload or KV allocation.
pub fn admit_fitq2_live_memory(
    args: &EngineArgs,
    live_fitq2: &OpenedFitq2,
    table: &Qwen4Fitq2MemoryTable,
    rtx_samples: &[Fitq2LiveRtxSample],
    spark_samples: Option<&[Fitq2LiveSparkSample]>,
) -> Result<cuteafd_core::memory_layout::MemoryLayout> {
    ensure!(
        rtx_samples.len() == live_fitq2.topology.rtx_ranks,
        "Qwen4 FITQ 2.0 live RTX sample count ({}) != topology.rtx_ranks ({})",
        rtx_samples.len(),
        live_fitq2.topology.rtx_ranks
    );
    let rtx_bytes: Vec<u64> = rtx_samples.iter().map(|s| s.total_bytes).collect();
    let spark_rank_bytes: Vec<u64> = spark_samples
        .map(|samples| samples.iter().map(|s| s.total_bytes).collect())
        .unwrap_or_default();
    let host_cache_bytes = match &args.planner_host_prefix {
        Some((prefix, _))
            if prefix.prefix_cache_entries == 0 || !prefix.host_cache_bytes.enabled() =>
        {
            Some(0)
        }
        Some((prefix, _)) => match prefix.host_cache_bytes {
            crate::shared::prefix::HostBudget::Bytes(bytes) => Some(bytes),
            crate::shared::prefix::HostBudget::Auto => None,
        },
        None => Some(0),
    };
    let layout_opts = cuteafd_loader_plan::plan::layout::LayoutOptions {
        rtx_bytes,
        spark_rank_bytes,
        prefill_rows: live_fitq2.topology.prefill_rows as u64,
        prefill_unit_rows: Some(live_fitq2.topology.prefill_rows as u64),
        prefill_waves: live_fitq2.topology.prefill_waves as u64,
        decode_rows: u32::try_from(live_fitq2.topology.decode_rows)?,
        fitq_prefill: args.fitq_prefill,
        pool_tokens: (args.pool_tokens > 0).then_some(args.pool_tokens as u64),
        context_tokens: args.max_context as u64,
        concurrency: args.slots.max(1) as u64,
        state_slots: Some(args.slots.max(1) as u64),
        decode_graphs: args.decode_graphs,
        qwen_kv: args.kv_format,
        host_cache_bytes,
        workspace_manifest: Some(args.manifest.clone()),
        ..Default::default()
    };
    let (memory_layout, fits, hints) = solve_fitq2_memory_layout_with_live(
        &live_fitq2.catalog,
        &live_fitq2.topology,
        &live_fitq2.bank,
        table,
        &live_fitq2.staging,
        &layout_opts,
        &args.manifest,
        None,
        Fitq2LiveSamples {
            rtx: Some(rtx_samples),
            spark: spark_samples,
        },
    )?;
    if !fits {
        let reasons: Vec<String> = hints.into_iter().map(|h| h.what).collect();
        anyhow::bail!(
            "Qwen4 MoE native FITQ 2.0 admission refused launch: {}",
            reasons.join("; ")
        );
    }
    Ok(memory_layout)
}

/// Build a logical [`Checkpoint`] indexing every active `Kind::Exact` record of a native
/// FITQ 2.0 checkpoint under its logical record name (pointing to its opaque physical
/// shard/offset/length from `fitq_manifest.json`), with ZERO legacy `Family::open` or
/// `Exl3Catalog`. Enables `Opened::embed_source()` and `PleTable::load_with_options`
/// directly on native FITQ 2.0 snapshots.
pub fn fitq2_exact_checkpoint(view: &CheckpointView, num_layers: usize) -> Result<Checkpoint> {
    let manifest = view
        .fitq2()
        .context("fitq2_exact_checkpoint requires a native FITQ 2.0 CheckpointView")?;
    let mut checkpoint = Checkpoint::open_view(view)?;
    let mut tensors = Vec::new();
    for (record_name, record) in &manifest.records {
        if record.kind != Kind::Exact || mtp(record_name, num_layers) {
            continue;
        }
        let part = record
            .parts
            .get("data")
            .with_context(|| format!("{record_name}: FITQ 2.0 exact record missing data part"))?;
        let mut logical_meta = part.clone();
        logical_meta.name = record_name.clone();
        tensors.push(CheckpointTensor {
            shard: record.shard.clone(),
            meta: logical_meta,
        });
    }
    tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
    checkpoint.tensors = tensors;
    Ok(checkpoint)
}

/// Pre-allocation admitted coordinator host contract for Qwen4 MoE native FITQ 2.0:
/// binds the solved [`QwenHost`] owner geometry (mapped PLE staging/worker/cache, table
/// read reactor, per-owner retained step upload bounds, pinned/scoring logits, host prefix
/// quota, and Spark transport rings/egress/intake) and validates every lifecycle phase
/// (including `#1061` transient load staging) against the sampled coordinator host budget
/// BEFORE any GPU weight mount or lazy host allocation.
#[derive(Debug, Clone)]
pub struct Fitq2AdmittedHost {
    pub host: QwenHost,
    pub mapped_placement: Option<MappedPlacement>,
    pub pool_units: u64,
    pub load_staging_peak_bytes: u64,
    pub peak_required_bytes: u64,
    pub budget_available_bytes: u64,
}

/// Inspect exact mapped PLE shard headers (`ngram_embedding.shard_{0..}.weight`) on a
/// native FITQ 2.0 checkpoint without touching payload bytes, returning
/// `Ok(Some((row_bytes, total_table_bytes)))` when an active PLE layer is configured.
fn fitq2_ple_table_info(checkpoint: &Checkpoint, cfg: &Qwen4Config) -> Result<Option<(u64, u64)>> {
    let Some(&layer) = cfg.ple_layers.first().filter(|&&layer| layer < cfg.layers) else {
        return Ok(None);
    };
    let prefix = format!(
        "{}layers.{layer}.ple.ple_embedding.ngram_embedding.shard_",
        super::weights::PREFIX
    );
    let mut expected_header: Option<(DType, usize, u64)> = None;
    let mut total_bytes = 0u64;
    let mut total_rows = 0u64;
    for shard in 0.. {
        let name = format!("{prefix}{shard}.weight");
        let Some(tensor) = checkpoint.tensors.iter().find(|t| t.meta.name == name) else {
            break;
        };
        let elem_bytes: u64 = match &tensor.meta.dtype {
            DType::Bf16 => 2,
            DType::F8E4M3 => 1,
            other => anyhow::bail!(
                "Qwen4 MoE FITQ 2.0 PLE table {name} dtype {other:?} is not BF16 or E4M3"
            ),
        };
        ensure!(
            tensor.meta.shape.len() == 2,
            "Qwen4 MoE FITQ 2.0 PLE table {name} requires rank-2 shards, got {:?}",
            tensor.meta.shape
        );
        let rows = u64::try_from(tensor.meta.shape[0])?;
        let width = tensor.meta.shape[1];
        ensure!(
            rows > 0,
            "Qwen4 MoE FITQ 2.0 PLE table {name} has zero rows"
        );
        ensure!(
            width * cfg.ple_rows() == cfg.ple_dim,
            "Qwen4 MoE FITQ 2.0 PLE table {name} width {width} does not tile ple_dim {}",
            cfg.ple_dim
        );
        let row_bytes = u64::try_from(width)?
            .checked_mul(elem_bytes)
            .context("Qwen4 MoE FITQ 2.0 PLE row bytes overflow")?;
        let expected_len = rows
            .checked_mul(row_bytes)
            .context("Qwen4 MoE FITQ 2.0 PLE shard byte length overflow")?;
        ensure!(
            tensor.meta.byte_length == expected_len,
            "Qwen4 MoE FITQ 2.0 PLE table {name} byte_length {} != expected {expected_len}",
            tensor.meta.byte_length
        );
        if let Some((ref first_dtype, first_width, _)) = expected_header {
            ensure!(
                tensor.meta.dtype == *first_dtype && width == first_width,
                "Qwen4 MoE FITQ 2.0 PLE shard {name} ({:?}, width {width}) disagrees with shard_0 ({first_dtype:?}, width {first_width})",
                tensor.meta.dtype
            );
        } else {
            expected_header = Some((tensor.meta.dtype.clone(), width, row_bytes));
        }
        total_rows = total_rows
            .checked_add(rows)
            .context("Qwen4 MoE FITQ 2.0 PLE row count overflow")?;
        total_bytes = total_bytes
            .checked_add(expected_len)
            .context("Qwen4 MoE FITQ 2.0 PLE table byte sum overflow")?;
    }
    let (_, _, row_bytes) = expected_header.with_context(|| {
        format!(
            "Qwen4 MoE FITQ 2.0 mapped PLE layer {layer} missing {}0.weight",
            prefix
        )
    })?;
    ensure!(
        total_rows > 0 && total_bytes > 0,
        "Qwen4 MoE FITQ 2.0 mapped PLE layer {layer} has empty table extent"
    );
    Ok(Some((row_bytes, total_bytes)))
}

/// Sample live coordinator host memory before allocations and enforce the complete Qwen4 MoE
/// native FITQ 2.0 host contract across all lifecycle phases.
pub fn admit_fitq2_host_memory(
    args: &EngineArgs,
    cfg: &Qwen4Config,
    checkpoint: &Checkpoint,
    live_fitq2: &OpenedFitq2,
    pool_tokens: usize,
    max_context: usize,
) -> Result<Fitq2AdmittedHost> {
    let (total, available) = host_memory_before_process()?;
    admit_fitq2_host_memory_with_sample(
        args,
        cfg,
        checkpoint,
        live_fitq2,
        pool_tokens,
        max_context,
        HostMemory { total, available },
    )
}

/// Deterministic coordinator host admission for Qwen4 MoE native FITQ 2.0 over a supplied
/// pre-allocation [`HostMemory`] sample. Charges every honest FITQ 2.0 host owner (mapped
/// PLE staging/worker/row-cache, table read reactor, per-owner prefill/decode retained
/// uploads, pinned and FP32 scoring logits, optional host prefix cache quota, Spark
/// transport rings/egress/intake, and `#1061` transient load staging) through the shared
/// phase-aware [`assess`] solver before any GPU/host allocation runs.
pub fn admit_fitq2_host_memory_with_sample(
    args: &EngineArgs,
    cfg: &Qwen4Config,
    checkpoint: &Checkpoint,
    live_fitq2: &OpenedFitq2,
    pool_tokens: usize,
    max_context: usize,
    memory: HostMemory,
) -> Result<Fitq2AdmittedHost> {
    ensure!(
        cfg.architecture == Qwen4Architecture::Moe,
        "admit_fitq2_host_memory requires Qwen4Architecture::Moe"
    );
    ensure!(
        args.mtp == 0,
        "Qwen4 MoE native FITQ 2.0 leaves stored MTP weights inactive"
    );
    ensure!(
        args.draft.is_none(),
        "Qwen4 MoE native FITQ 2.0 does not enable external DFlash2 drafting"
    );
    ensure!(
        args.serving_encoder.is_none()
            && args.planner_media_weights.is_none()
            && args.planner_media_cache_bytes == 0,
        "Qwen4 MoE native FITQ 2.0 does not enable bundled vision serving"
    );
    ensure!(
        args.token_io.embed_placement == EmbedPlacement::Gpu,
        "Qwen4 MoE native FITQ 2.0 keeps embed_tokens on coordinator GPU 0"
    );
    ensure!(
        args.engram_placement.into_mode() != EngramPlacementMode::Spark,
        "Qwen4 MoE native FITQ 2.0 does not enable Spark Remote Engram"
    );
    ensure!(
        pool_tokens > 0 && max_context > 0,
        "Qwen4 MoE native FITQ 2.0 host admission requires positive pool ({pool_tokens}) and context ({max_context})"
    );
    if let Some((prefix, _)) = &args.planner_host_prefix {
        prefix.reject_spark_placement("Qwen4 MoE FITQ 2.0 host prefix cache")?;
    }

    let topology = &live_fitq2.topology;
    let waves = topology.prefill_waves.max(1);
    let unit_rows = u64::try_from(topology.bound_rows())?;
    let span_rows = u64::try_from(topology.prefill_rows)?
        .checked_mul(waves as u64)
        .context("Qwen4 MoE FITQ 2.0 prefill span rows overflow")?;
    let remote = topology.has_spark_layers();

    let (ple, mapped_placement, table_reactor, ple_ids) =
        match fitq2_ple_table_info(checkpoint, cfg)? {
            Some((row_bytes, table_bytes)) => {
                let ple_host = PleHost::new_for_placement(
                    cfg,
                    unit_rows,
                    waves as u64,
                    row_bytes,
                    topology.decode_rows,
                    QWEN4_ENGRAM_DECODE_LANES,
                    false,
                )?;
                let mut placement = MappedPlacement::resolve(1, 0, 0, 0, 0).admit_tables(table_bytes);
                placement.reason = "Qwen4 MoE PLE is mapped".into();
                (
                    Some(ple_host),
                    Some(placement),
                    table_reactor_workspace_bytes(1) as u64,
                    false,
                )
            }
            None => (None, None, 0, true),
        };

    let (bounds, mtp_upload) = UploadInputs {
        prefill_rows: topology.prefill_rows,
        waves,
        spark: remote,
        mtp: false,
        ple_ids,
        packed_decode_tables: packs_prefill(cfg.architecture, topology.rtx_ranks, remote, false),
    }
    .bounds_for_unit_prefill(cfg, topology.decode_rows, true)?;
    ensure!(
        mtp_upload.is_none(),
        "Qwen4 MoE native FITQ 2.0 must not admit an MTP upload bound"
    );

    let vocab = u64::try_from(cfg.vocab_size)?;
    let pinned_logits = pinned_logits_bytes_rows(topology.rtx_ranks, vocab, topology.decode_rows)?;
    let mtp_pinned_logits = mtp_pinned_logits_bytes(true, false, vocab)?;
    let scoring_logits = scoring_logits_bytes_rows(span_rows, vocab, topology.decode_rows)?;

    let (prefix_quota_bytes, prefix_chunk_bytes) = match &args.planner_host_prefix {
        Some((prefix, concurrency))
            if prefix.prefix_cache_entries != 0 && prefix.host_cache_bytes.enabled() =>
        {
            let allow_rotated_i4mr =
                is_public_rht128_i4mr(topology.rtx_ranks, topology.spark_ranks, args.kv_format);
            let geometry = prefix_geometry_for_moe_rht128(
                cfg,
                cfg.layers,
                false,
                args.kv_format,
                allow_rotated_i4mr,
            )?;
            let explicit = match prefix.host_cache_bytes {
                HostBudget::Bytes(bytes) => Some(bytes),
                HostBudget::Auto => None,
            };
            prefix_quota(
                geometry,
                explicit,
                u64::try_from(max_context)?,
                u64::try_from(*concurrency)?,
                memory.total,
            )?
        }
        _ => (0, 0),
    };

    let spark = if remote {
        let intake_rows = if waves == 1 {
            unit_rows
        } else {
            span_rows.max(topology.decode_rows as u64)
        };
        spark_host_transport(
            ExpertGeometry::QWEN4_MOE,
            1,
            topology.spark_ranks,
            false,
            true,
            true,
            unit_rows,
            intake_rows,
            waves as u64,
            None,
        )?
    } else {
        [0; 3]
    };

    let host = QwenHost {
        memory,
        ple,
        uploads: vec![bounds; topology.rtx_ranks],
        mtp_upload,
        pinned_logits,
        mtp_pinned_logits,
        scoring_logits,
        prefix_quota: prefix_quota_bytes,
        prefix_chunk: prefix_chunk_bytes,
        loaded_media_cache: 0,
        host_embedding: 0,
        table_reactor,
        preloaded_tables: 0,
        spark,
    };

    let pool_units = units_of(u64::try_from(pool_tokens)?).max(1);
    let mut host_budget = host.budget("qwen4_moe")?;
    let host_floor = args.planner_host_prefix.as_ref().map_or(
        reserve::DEFAULT_HOST_FLOOR,
        |(prefix, _)| prefix.host_cache_headroom_bytes.max(reserve::DEFAULT_HOST_FLOOR),
    );
    host_budget.headroom = reserve::host(memory.total, host_floor);
    let budget_available_bytes = host_budget.available().with_context(|| {
        format!(
            "Qwen4 MoE native FITQ 2.0 coordinator host memory below reserve (available {} / total {}, reserve {})",
            memory.available, memory.total, host_budget.headroom
        )
    })?;

    let mut facts = Facts {
        phase_order: PhaseOrder::TARGET_THEN_DRAFT,
        resident_weights: Vec::new(),
        allocations: Vec::new(),
        deferred: Vec::new(),
        sequential: Vec::new(),
        reservations: Vec::new(),
        allowances: Vec::new(),
        driver_page_tables: Vec::new(),
        allocation_granularity: Vec::new(),
    };
    for component in host.components(pool_units)? {
        let bytes = component.bytes.at(pool_units)?;
        match component.kind {
            ComponentKind::Allocation {
                mut template,
                deferred,
                ..
            } => {
                template.bytes = bytes;
                if deferred {
                    facts.deferred.push(template);
                } else {
                    facts.allocations.push(template);
                }
            }
            ComponentKind::Allowance(mut allowance)
            | ComponentKind::PhysicalAllowance(mut allowance) => {
                allowance.bytes = bytes;
                facts.allowances.push(allowance);
            }
            ComponentKind::Reservation(mut reservation) => {
                reservation.bytes = bytes;
                facts.reservations.push(reservation);
            }
            other => anyhow::bail!(
                "unexpected QwenHost component kind during FITQ 2.0 host admission: {other:?}"
            ),
        }
    }

    // Charge #1061 transient coordinator weight-staging peak during Phase::Load (released
    // before target KV / warmup / ready).
    let load_staging_peak_bytes = live_fitq2
        .staging
        .rtx_accounting
        .iter()
        .map(|a| a.peak_transient_staging_bytes)
        .max()
        .unwrap_or(0);
    if load_staging_peak_bytes > 0 {
        facts.allocations.push(Allocation::buffer(
            "qwen.host.fitq2.load_staging",
            Location::HOST,
            load_staging_peak_bytes,
            Lifetime {
                first: Phase::Load,
                last: Phase::Load,
            },
            Category::Staging,
            "staging/fitq2-load",
        ));
    }

    let assessment = assess(&facts, &[host_budget])?;
    if !assessment.over_budget.is_empty() {
        let details: Vec<String> = assessment
            .over_budget
            .iter()
            .map(ToString::to_string)
            .collect();
        anyhow::bail!(
            "Qwen4 MoE native FITQ 2.0 coordinator host admission refused launch: {}",
            details.join("; ")
        );
    }
    let peak_required_bytes = assessment
        .rows
        .iter()
        .map(|row| row.owned.saturating_add(row.opaque))
        .max()
        .unwrap_or(0);
    tracing::info!(
        pool_units,
        peak_required_bytes,
        budget_available_bytes,
        prefix_quota_bytes,
        load_staging_peak_bytes,
        ple_mapped = mapped_placement.is_some(),
        spark_transport_bytes = spark.iter().sum::<u64>(),
        "Qwen4 MoE native FITQ 2.0 coordinator host memory admitted"
    );

    Ok(Fitq2AdmittedHost {
        host,
        mapped_placement,
        pool_units,
        load_staging_peak_bytes,
        peak_required_bytes,
        budget_available_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use cuteafd_loader_io::formats::{
        exl3_storage::{FITQ_FQ2, FITQ_FQ3, FITQ_Q2K3P5, FITQ_Q3K2P5, FITQ_Q3K4P5},
        fitq2::{fixture::generate as generate_io_fitq2_fixture, A8Block, MANIFEST},
    };
    use cuteafd_loader_placement::plan::fitq_prefill::Policy;
    use cuteafd_loader_qwen4::families::qwen4::fitq2::{
        test_fixture::{
            install_fitq2_program_bank, write_qwen4_fitq2_snapshot, Qwen4Fitq2FixtureSpec,
        },
        QWEN4_FITQ2_3BPW_PAIR, QWEN4_FITQ2_3P25_PAIR, QWEN4_FITQ2_3P75_PAIR,
        QWEN4_FITQ2_4BPW_PAIR, QWEN4_FITQ2_FLAT_3P5_PAIR,
    };
    use std::fs;
    use std::path::Path;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        engine: EngineArgs,
    }

    fn make_args(snapshot: &Path, manifest: &Path, extra: &[&str]) -> Result<EngineArgs> {
        let mut argv = vec![
            "qwen".to_string(),
            "--snapshot".into(),
            snapshot.display().to_string(),
            "--native-lib".into(),
            "/missing/libcuteafd_native.so".into(),
            "--manifest".into(),
            manifest.display().to_string(),
        ];
        argv.extend(extra.iter().map(|s| (*s).to_string()));
        Ok(Cli::try_parse_from(argv)?.engine)
    }

    fn spark_peers(count: usize) -> String {
        (0..count)
            .map(|r| format!("10.0.0.{}:9870", r + 1))
            .collect::<Vec<_>>()
            .join(",")
    }

    #[test]
    fn io_fitq2_fixture_enforces_core_view_refusal_and_a8_block_size_states() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut manifest = generate_io_fitq2_fixture(dir.path(), true);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        assert_eq!(view.fitq2().unwrap().a8, A8Block::Default);
        assert!(view.fitq2().unwrap().a8.require_a8().is_ok());

        for non_orig in [CoreView::K6Compact, CoreView::K8Compact, CoreView::Fp8Compact] {
            let err = CheckpointView::select(dir.path(), non_orig)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("CORE_VIEW") || err.contains("FITQ"),
                "expected CORE_VIEW refusal for {non_orig:?}, got: {err}"
            );
        }

        // WholeToken (`null`) refuses A8.
        manifest["meta"]["a8_block_size"] = serde_json::Value::Null;
        fs::write(dir.path().join(MANIFEST), serde_json::to_vec(&manifest)?)?;
        let view_null = CheckpointView::select(dir.path(), CoreView::Original)?;
        assert_eq!(view_null.fitq2().unwrap().a8, A8Block::WholeToken);
        assert!(view_null.fitq2().unwrap().a8.require_a8().is_err());

        // Block(64) refuses A8; Block(128) permits A8.
        manifest["meta"]["a8_block_size"] = serde_json::json!(64);
        fs::write(dir.path().join(MANIFEST), serde_json::to_vec(&manifest)?)?;
        assert!(CheckpointView::select(dir.path(), CoreView::Original)?
            .fitq2()
            .unwrap()
            .a8
            .require_a8()
            .is_err());

        manifest["meta"]["a8_block_size"] = serde_json::json!(128);
        fs::write(dir.path().join(MANIFEST), serde_json::to_vec(&manifest)?)?;
        assert!(CheckpointView::select(dir.path(), CoreView::Original)?
            .fitq2()
            .unwrap()
            .a8
            .require_a8()
            .is_ok());
        Ok(())
    }

    #[test]
    fn qwen4_fitq2_startup_1_2_4_8_sparks_and_1_2_rtx_across_all_target_pairs() -> Result<()> {
        // Test all required Ask #333 mixes, flat half-steps, and legacy Q pair.
        let cases: &[(&str, Qwen4Fitq2FixtureSpec, [usize; 2], bool, Policy)] = &[
            (
                "3bpw fq2p5+fq3p5",
                Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
                QWEN4_FITQ2_3BPW_PAIR,
                false,
                Policy::Exact, // #31367: general FITQ pair auto -> Spark A16
            ),
            (
                "4bpw fq3p5+fq4p5",
                Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_4BPW_PAIR),
                QWEN4_FITQ2_4BPW_PAIR,
                false,
                Policy::Exact,
            ),
            (
                "flat 3.5 fq3p5",
                Qwen4Fitq2FixtureSpec::for_flat(FITQ_Q2K3P5),
                QWEN4_FITQ2_FLAT_3P5_PAIR,
                false,
                Policy::Exact,
            ),
            (
                "3.25bpw fq3+fq3p5",
                Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3P25_PAIR),
                QWEN4_FITQ2_3P25_PAIR,
                false,
                Policy::Exact,
            ),
            (
                "3.75bpw fq3p5+fq4",
                Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3P75_PAIR),
                QWEN4_FITQ2_3P75_PAIR,
                false,
                Policy::Exact,
            ),
            (
                "legacy fq2+fq3",
                Qwen4Fitq2FixtureSpec::for_pair([FITQ_FQ2, FITQ_FQ3]),
                [FITQ_FQ2, FITQ_FQ3],
                true,
                Policy::Int8, // #31367: legacy Q pair preserves Spark A8 when shipped
            ),
        ];

        for (label, spec, expected_pair, spark_ship_a8, expected_spark_auto) in cases {
            let snap_dir = tempfile::tempdir()?;
            write_qwen4_fitq2_snapshot(snap_dir.path(), spec)?;
            let bank_dir = tempfile::tempdir()?;
            let manifest = install_fitq2_program_bank(
                bank_dir.path(),
                *expected_pair,
                true,
                *spark_ship_a8,
                4,
                true,
            )?;

            // 1x RTX & 2x RTX local (0 Sparks).
            for rtx in [1usize, 2] {
                let extra: Vec<&str> = if rtx == 1 {
                    vec!["--local-experts"]
                } else {
                    vec!["--local-experts", "--split-device", "1"]
                };
                let args = make_args(snap_dir.path(), &manifest, &extra)?;
                let validated = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
                    args: &args,
                    rtx_budgets: &vec![96 << 30; rtx],
                    spark_budgets: &[],
                    spark_reply: SparkReplyFormat::Bf16,
                    mount_mode: MountMode::DirectMount,
                    rank_sms: &vec![188; rtx],
                })?;
                assert_eq!(validated.catalog.routed_pair, *expected_pair, "{label} {rtx}rtx");
                assert_eq!(validated.topology.decode_rows, 64, "{label} {rtx}rtx");
                assert_eq!(validated.memory.rtx_ranks.len(), rtx, "{label} {rtx}rtx");
                assert!(validated.memory.spark_ranks.is_empty(), "{label} {rtx}rtx");
                assert_eq!(validated.bank.resolved_prefill.core, Policy::Int8, "{label} {rtx}rtx");
                assert_eq!(validated.bank.resolved_prefill.rtx_routed, Policy::Int8, "{label} {rtx}rtx");
                assert_eq!(validated.bank.compact_stage_programs.len(), 7, "{label} {rtx}rtx");
                for r in &validated.memory.rtx_ranks {
                    assert_eq!(r.other_bytes(), 0, "{label} {rtx}rtx rank {}", r.partition.rank);
                }
            }

            // 1, 2, 4, 8 Sparks (with 1 RTX coordinator).
            for sparks in [1usize, 2, 4, 8] {
                let peers = spark_peers(sparks);
                let args = make_args(snap_dir.path(), &manifest, &["--peers", &peers])?;
                let validated = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
                    args: &args,
                    rtx_budgets: &[96 << 30],
                    spark_budgets: &vec![128 << 30; sparks],
                    spark_reply: SparkReplyFormat::Bf16,
                    mount_mode: MountMode::DirectMount,
                    rank_sms: &[188],
                })?;
                assert_eq!(validated.catalog.routed_pair, *expected_pair, "{label} {sparks}sparks");
                assert_eq!(
                    validated.bank.resolved_prefill.spark_routed,
                    Some(*expected_spark_auto),
                    "{label} {sparks}sparks"
                );
                assert_eq!(validated.bank.spark_layouts.len(), sparks, "{label} {sparks}sparks");
                assert_eq!(validated.memory.spark_ranks.len(), sparks, "{label} {sparks}sparks");
                for s in &validated.memory.spark_ranks {
                    assert_eq!(s.other_bytes(), 0, "{label} {sparks}sparks rank {}", s.partition.rank);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn qwen4_fitq2_startup_refuses_forced_a8_core_view_missing_spark_keys_and_contract_violations(
    ) -> Result<()> {
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let peers2 = spark_peers(2);
        let peers8 = spark_peers(8);

        // 1. #31367: forced EXL3_PREFILL=int8 refused on fq2p5+fq3p5 Sparks.
        let forced_a8 = make_args(
            snap_dir.path(),
            &manifest,
            &["--peers", &peers2, "--exl3-prefill", "int8"],
        )?;
        let err = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &forced_a8,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[128 << 30; 2],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("A16") || err.contains("int8"), "{err}");

        // 2. Non-original CORE_VIEW refused (no MC-view fallback).
        for view_name in ["k6-compact", "k8-compact", "fp8-compact"] {
            let cv_args = make_args(
                snap_dir.path(),
                &manifest,
                &["--peers", &peers2, "--core-view", view_name],
            )?;
            let err = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
                args: &cv_args,
                rtx_budgets: &[96 << 30],
                spark_budgets: &[128 << 30; 2],
                spark_reply: SparkReplyFormat::Bf16,
                mount_mode: MountMode::DirectMount,
                rank_sms: &[188],
            })
            .unwrap_err()
            .to_string();
            assert!(err.contains("CORE_VIEW") && err.contains("no MC views"), "{view_name}: {err}");
        }

        // 3. Uneven Spark worlds (3, 5, 6, 7) and 9 refused.
        for bad_sparks in [3usize, 5, 6, 7, 9] {
            let peers = spark_peers(bad_sparks);
            let args = make_args(snap_dir.path(), &manifest, &["--peers", &peers])?;
            assert!(
                validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
                    args: &args,
                    rtx_budgets: &[96 << 30],
                    spark_budgets: &vec![128 << 30; bad_sparks],
                    spark_reply: SparkReplyFormat::Bf16,
                    mount_mode: MountMode::DirectMount,
                    rank_sms: &[188],
                })
                .is_err(),
                "sparks={bad_sparks} must be refused"
            );
        }

        // 4. Strict batch-invariant decode: --decode-graph-buckets=on and --mtp=3 refused.
        let live_args = make_args(
            snap_dir.path(),
            &manifest,
            &["--peers", &peers2, "--decode-graph-buckets", "on"],
        )?;
        assert!(validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &live_args,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[128 << 30; 2],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })
        .is_err());

        let mtp_args = make_args(snap_dir.path(), &manifest, &["--peers", &peers2, "--mtp", "3"])?;
        assert!(validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &mtp_args,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[128 << 30; 2],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })
        .is_err());

        // 5. Compressed SparkReplyFormat::Fp8 refused for FITQ 2.0.
        let ok_args = make_args(snap_dir.path(), &manifest, &["--peers", &peers2])?;
        assert!(validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &ok_args,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[128 << 30; 2],
            spark_reply: SparkReplyFormat::Fp8,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })
        .is_err());

        // 6. Insufficient Spark budget fails closed.
        assert!(validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &ok_args,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[1 << 30; 2],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })
        .is_err());

        // 7. Missing Spark program key for 8 Sparks (`tp8-rank7/m2752`) fails closed.
        let missing_dir = tempfile::tempdir()?;
        let missing_manifest = install_fitq2_program_bank(
            missing_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let pkg = cuteafd_loader_qwen4::families::qwen4::fitq2::package_name(QWEN4_FITQ2_3BPW_PAIR);
        fs::remove_dir_all(missing_dir.path().join("exl3").join(&pkg).join("tp8-rank7/m2752"))?;
        let args8 = make_args(snap_dir.path(), &missing_manifest, &["--peers", &peers8])?;
        let err = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &args8,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[128 << 30; 8],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("tp8-rank7") && err.contains("m2752"), "{err}");

        // 8. Wrong experts=256 inside `tp8-rank0` (8 Sparks must use EP2xTP4 experts=128) fails closed.
        let bad_ep = tempfile::tempdir()?;
        let bad_ep_manifest = install_fitq2_program_bank(
            bad_ep.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let m1_path = bad_ep.path().join("exl3").join(&pkg).join("tp8-rank0/m1/v41_exl3.json");
        let mut m1: serde_json::Value = serde_json::from_slice(&fs::read(&m1_path)?)?;
        m1["experts"] = serde_json::json!(256);
        fs::write(&m1_path, serde_json::to_vec(&m1)?)?;
        let args8_bad = make_args(snap_dir.path(), &bad_ep_manifest, &["--peers", &peers8])?;
        assert!(validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &args8_bad,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[128 << 30; 8],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })
        .is_err());

        // 9. a8_block_size = null (WholeToken) refuses forced A8 even on legacy fq2+fq3,
        //    while auto downgrades cleanly to A16 for both dense core and Sparks.
        let legacy_null_dir = tempfile::tempdir()?;
        let mut null_spec = Qwen4Fitq2FixtureSpec::for_pair([FITQ_FQ2, FITQ_FQ3]);
        null_spec.a8_block_size = Some(None);
        write_qwen4_fitq2_snapshot(legacy_null_dir.path(), &null_spec)?;
        let legacy_bank = tempfile::tempdir()?;
        let legacy_manifest = install_fitq2_program_bank(
            legacy_bank.path(),
            [FITQ_FQ2, FITQ_FQ3],
            true,
            true,
            4,
            true,
        )?;
        let auto_null = make_args(legacy_null_dir.path(), &legacy_manifest, &["--peers", &peers2])?;
        let validated_null = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &auto_null,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[128 << 30; 2],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })?;
        assert_eq!(validated_null.bank.resolved_prefill.core, Policy::Exact);
        assert_eq!(validated_null.bank.resolved_prefill.spark_routed, Some(Policy::Exact));

        let forced_null = make_args(
            legacy_null_dir.path(),
            &legacy_manifest,
            &["--peers", &peers2, "--exl3-prefill", "int8"],
        )?;
        let err = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &forced_null,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[128 << 30; 2],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("a8_block_size=128"), "{err}");

        // 10. 3+ routed codes fail closed (#1053).
        let three_dir = tempfile::tempdir()?;
        let mut three_spec = Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR);
        three_spec.routed_codes = vec![FITQ_Q3K2P5, FITQ_Q2K3P5, FITQ_Q3K4P5];
        write_qwen4_fitq2_snapshot(three_dir.path(), &three_spec)?;
        let args_three = make_args(three_dir.path(), &manifest, &["--peers", &peers2])?;
        let err = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &args_three,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[128 << 30; 2],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("#1053"), "{err}");
        Ok(())
    }

    #[test]
    fn fitq2_rtx_table_matches_mounted_arena_and_both_workspace_requests() -> Result<()> {
        use cuteafd_loader_placement::plan::fitq_prefill::Request;
        let snap = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap.path(), &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let view = CheckpointView::select(snap.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;
        let kit = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            kit.path(), QWEN4_FITQ2_3BPW_PAIR, true, false, 4, true,
        )?;
        let reply = SparkReplyFormat::Bf16;
        for (ranks, layers, rows) in [
            (1, 40, 2048), (1, 8, 2048), (2, 40, 4096), (2, 8, 4096),
            (1, 0, 2752), (2, 0, 2752),
        ] {
            let sparks = if layers == 40 { 0 } else { 2 };
            let topology = Qwen4Fitq2Topology::new(
                ranks, sparks, layers, 40, rows, 1, 64, MountMode::DirectMount,
            )?;
            let bank = verify_program_bank(
                &catalog, &topology, &manifest, Request::Auto, reply, &vec![188; ranks],
            )?;
            let staging = Qwen4Fitq2StagingPlan::build(
                &view, &catalog, &topology, None, bank.resolved_prefill, bank.tile_order,
            )?;
            let mut table = Qwen4Fitq2MemoryTable::build(
                &catalog, &topology, None, Request::Auto, Some(&manifest), reply,
            )?;
            let opened = OpenedFitq2 {
                view: view.clone(), catalog: catalog.clone(), topology, bank, staging, spark_reply: reply,
            };
            let ids = &[0, 1][..ranks];
            let plans = preflight_admitted_rtx(&opened, &table, &manifest, ids)?;
            if layers == 0 {
                assert!(plans.is_empty());
                for rank in &table.rtx_ranks {
                    assert!(rank.routed_arena.is_none() && rank.routed_workspace.is_none());
                    assert_eq!(rank.routed_budget_bytes()?, 0);
                }
                continue;
            }
            assert_eq!(plans.len(), ranks);
            let local: Vec<_> = (0..layers).collect();
            for (rank, plan) in plans.iter().enumerate() {
                let admitted = &table.rtx_ranks[rank];
                let [scratch, output] = plan.workspace.requests;
                assert_eq!(output, rows * catalog.geometry.hidden * 4);
                assert_eq!(admitted.routed_budget_bytes()?, plan.arena_bytes + scratch + output);
                let policy = opened.bank.resolved_prefill.rtx_routed;
                plan.verify_mount(rank, rows, policy, &local)?;
                assert!(plan.verify_mount(rank ^ 1, rows, policy, &local).is_err());
                assert!(plan.verify_mount(rank, rows - 1, policy, &local).is_err());
                let wrong = if policy == Policy::Exact { Policy::Int8 } else { Policy::Exact };
                assert!(plan.verify_mount(rank, rows, wrong, &local).is_err());
                assert!(plan.verify_mount(rank, rows, policy, &local[1..]).is_err());
            }
            // Equal total, different physical requests must fail before mounting any rank.
            let requests = &mut table.rtx_ranks[ranks - 1].routed_workspace.as_mut().unwrap().requests;
            requests[0] += 1;
            requests[1] -= 1;
            assert!(preflight_admitted_rtx(&opened, &table, &manifest, ids).is_err());
        }
        Ok(())
    }

    /// `#930` Part 3: `qwen4::open` on a native FITQ 2.0 checkpoint verifies CLI, catalog,
    /// Option-C (`fitq2_routed_layout`) + `fitq_srow_bytes == 4` program bank, `#1061` staging
    /// plan, RTX routed preflight, and `SparkAdmission::plan_fitq2` strictly BEFORE loading
    /// `NativeLibrary`, returning `Opened { experts: None, moe: None, fitq2: Some(_) }` with
    /// ZERO legacy `Exl3Catalog` and a working `embed_source()` backed by `fitq2_exact_checkpoint`.
    #[test]
    fn qwen4_open_fitq2_opens_verified_bank_without_exl3_catalog_via_cpu_fixture() -> Result<()> {
        const CHILD: &str = "CUTEAFD_TEST_QWEN4_OPEN_FITQ2_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "families::qwen4::fitq2_startup::tests::qwen4_open_fitq2_opens_verified_bank_without_exl3_catalog_via_cpu_fixture",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()?;
            ensure!(
                output.status.success(),
                "qwen4::open FITQ 2.0 child failed: status={}\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return Ok(());
        }

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let snap_dir = tempfile::tempdir_in(fixture.directory())?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir_in(fixture.directory())?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let peers8 = spark_peers(8);
        let mut args = make_args(
            snap_dir.path(),
            &manifest,
            &["--split-device", "1", "--peers", &peers8],
        )?;
        args.native_lib = fixture.module_path().to_path_buf();

        let opened = crate::families::qwen4::open(&args)?;
        assert!(opened.experts.is_none(), "FITQ 2.0 must never construct legacy Exl3Catalog");
        assert!(opened.moe.is_none(), "FITQ 2.0 must never construct FP8 ExpertSources");
        let fitq2 = opened.fitq2.as_ref().context("expected Opened::fitq2")?;
        assert_eq!(fitq2.topology.rtx_ranks, 2);
        assert_eq!(fitq2.topology.spark_ranks, 8);
        assert_eq!(fitq2.staging.accounting.other_bytes, 0);
        assert_eq!(
            fitq2.bank.tile_order,
            cuteafd_loader_placement::formats::fitq2::ExpertTileOrder::InputMajor
        );
        // Logical exact checkpoint supplies `embed_tokens.weight` cleanly with ZERO legacy loader.
        let embed = opened.embed_source()?;
        assert_eq!(embed.vocab, opened.cfg.vocab_size);
        assert_eq!(embed.hidden, opened.cfg.hidden);
        Ok(())
    }

    /// `#930` Part 3: exercise the full Qwen4 FITQ 2.0 execution gate
    /// (`verify_program_bank` -> `Qwen4Fitq2StagingPlan::build`/`verify_binding` ->
    /// `preflight_fitq2_rtx_routed` -> `plan_fitq2_spark_admissions` via
    /// `SparkAdmission::plan_fitq2`) across `1x RTX`, `2x RTX`, `1x RTX + 2 Sparks`
    /// (both all-Spark and partial onboarding), and `2x RTX + 8 Sparks (EP2 x TP4)`,
    /// including exact half-expert EP2 per-rank charging vs 4-Spark TP4 and N64Major tile order.
    #[test]
    fn qwen4_fitq2_execution_gate_covers_1x_2x_rtx_and_2_8_sparks_ep2_tp4() -> Result<()> {
        use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;
        use cuteafd_loader_qwen4::families::qwen4::fitq2::test_fixture::install_fitq2_program_bank_with_tile_order;

        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let cfg = Qwen4Config::read(snap_dir.path())?;

        for tile_order in [ExpertTileOrder::InputMajor, ExpertTileOrder::N64Major] {
            let bank_dir = tempfile::tempdir()?;
            let manifest = install_fitq2_program_bank_with_tile_order(
                bank_dir.path(),
                QWEN4_FITQ2_3BPW_PAIR,
                "fq6",
                true,
                false,
                4,
                true,
                tile_order,
            )?;

            // 1. 1x RTX all-local (`RtxShard::Whole`, `rtx-tp1`).
            let args_1rtx = make_args(snap_dir.path(), &manifest, &["--local-experts"])?;
            let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
            let gate_1rtx =
                prepare_fitq2_execution_gate(&args_1rtx, &cfg, view, MountMode::DirectMount, &[188])?;
            assert_eq!(gate_1rtx.bank.tile_order, tile_order);
            assert_eq!(gate_1rtx.staging.accounting.other_bytes, 0);
            let pre_1rtx = preflight_fitq2_rtx_routed(
                &gate_1rtx.view,
                &gate_1rtx.catalog,
                &gate_1rtx.topology,
                &gate_1rtx.bank,
                &gate_1rtx.staging,
                &manifest,
                &[0],
                &[usize::MAX],
            )?;
            assert_eq!(pre_1rtx.len(), 1);
            assert_eq!(pre_1rtx[0].layer_ids, (0..40).collect::<Vec<_>>());
            assert!(pre_1rtx[0].package.ends_with("rtx-tp1"));
            assert!(pre_1rtx[0].arena_bytes > 0 && pre_1rtx[0].workspace.requests.iter().all(|&bytes| bytes > 0));
            // Undersized RTX routed budget fails closed BEFORE any allocation.
            assert!(preflight_fitq2_rtx_routed(
                &gate_1rtx.view,
                &gate_1rtx.catalog,
                &gate_1rtx.topology,
                &gate_1rtx.bank,
                &gate_1rtx.staging,
                &manifest,
                &[0],
                &[pre_1rtx[0].required_budget_bytes - 1],
            )
            .is_err());

            // 2. 2x RTX all-local (`RtxShard::Tp2`, `rtx-tp2`).
            let args_2rtx = make_args(
                snap_dir.path(),
                &manifest,
                &["--local-experts", "--split-device", "1"],
            )?;
            let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
            let gate_2rtx = prepare_fitq2_execution_gate(
                &args_2rtx,
                &cfg,
                view,
                MountMode::DirectMount,
                &[188, 188],
            )?;
            let pre_2rtx = preflight_fitq2_rtx_routed(
                &gate_2rtx.view,
                &gate_2rtx.catalog,
                &gate_2rtx.topology,
                &gate_2rtx.bank,
                &gate_2rtx.staging,
                &manifest,
                &[0, 1],
                &[usize::MAX, usize::MAX],
            )?;
            assert_eq!(pre_2rtx.len(), 2);
            assert_eq!(pre_2rtx[0].arena_bytes, pre_2rtx[1].arena_bytes);
            assert!(pre_2rtx[0].package.ends_with("rtx-tp2"));
            assert!(
                pre_2rtx[0].arena_bytes * 100 < pre_1rtx[0].arena_bytes * 55,
                "2x RTX TP2 routed arena ({}) should be ~half of 1x RTX Whole ({})",
                pre_2rtx[0].arena_bytes,
                pre_1rtx[0].arena_bytes
            );

            // 3. 1x RTX + 2 Sparks (all-Spark AND partial 8-layer RTX onboarding).
            let peers2 = spark_peers(2);
            let args_1rtx_2sp = make_args(
                snap_dir.path(),
                &manifest,
                &["--peers", &peers2, "--rtx-expert-layers", "8"],
            )?;
            let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
            let gate_hybrid = prepare_fitq2_execution_gate(
                &args_1rtx_2sp,
                &cfg,
                view,
                MountMode::DirectMount,
                &[188],
            )?;
            let pre_hybrid_rtx = preflight_fitq2_rtx_routed(
                &gate_hybrid.view,
                &gate_hybrid.catalog,
                &gate_hybrid.topology,
                &gate_hybrid.bank,
                &gate_hybrid.staging,
                &manifest,
                &[0],
                &[usize::MAX],
            )?;
            assert_eq!(pre_hybrid_rtx[0].layer_ids, (0..8).collect::<Vec<_>>());
            let sp_hybrid = plan_fitq2_spark_admissions(
                &gate_hybrid.view,
                &gate_hybrid.catalog,
                &gate_hybrid.topology,
                &gate_hybrid.bank,
                &gate_hybrid.staging,
                &manifest,
                &[128usize << 30; 2],
            )?;
            assert_eq!((sp_hybrid.ep_world, sp_hybrid.tp_world, sp_hybrid.total_ranks()), (1, 2, 2));
            assert_eq!(sp_hybrid.layers, (8..40).collect::<Vec<_>>());
            assert_eq!(sp_hybrid.planned_rank_bytes().len(), 2);
            assert!(sp_hybrid.with_expected_worker_sessions(&[101, 102]).is_ok());
            // Session count mismatch fails closed.
            let sp_hybrid_2 = plan_fitq2_spark_admissions(
                &gate_hybrid.view,
                &gate_hybrid.catalog,
                &gate_hybrid.topology,
                &gate_hybrid.bank,
                &gate_hybrid.staging,
                &manifest,
                &[128usize << 30; 2],
            )?;
            assert!(sp_hybrid_2.with_expected_worker_sessions(&[101]).is_err());

            // 4. 2x RTX + 4 Sparks (TP4) vs 2x RTX + 8 Sparks (EP2 x TP4):
            //    verify exact 2-EP-group `SparkAdmission::plan_fitq2` AND ~half-expert charging!
            let peers4 = spark_peers(4);
            let args_2rtx_4sp = make_args(
                snap_dir.path(),
                &manifest,
                &["--split-device", "1", "--peers", &peers4],
            )?;
            let view4 = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
            let gate_4sp = prepare_fitq2_execution_gate(
                &args_2rtx_4sp,
                &cfg,
                view4,
                MountMode::DirectMount,
                &[188, 188],
            )?;
            let sp4 = plan_fitq2_spark_admissions(
                &gate_4sp.view,
                &gate_4sp.catalog,
                &gate_4sp.topology,
                &gate_4sp.bank,
                &gate_4sp.staging,
                &manifest,
                &[128usize << 30; 4],
            )?;
            assert_eq!((sp4.ep_world, sp4.tp_world, sp4.total_ranks()), (1, 4, 4));
            let sp4_bytes = sp4.planned_rank_bytes();

            let peers8 = spark_peers(8);
            let args_2rtx_8sp = make_args(
                snap_dir.path(),
                &manifest,
                &["--split-device", "1", "--peers", &peers8],
            )?;
            let view8 = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
            let gate_8sp = prepare_fitq2_execution_gate(
                &args_2rtx_8sp,
                &cfg,
                view8,
                MountMode::DirectMount,
                &[188, 188],
            )?;
            assert_eq!(gate_8sp.staging.accounting.other_bytes, 0);
            let sp8 = plan_fitq2_spark_admissions(
                &gate_8sp.view,
                &gate_8sp.catalog,
                &gate_8sp.topology,
                &gate_8sp.bank,
                &gate_8sp.staging,
                &manifest,
                &[128usize << 30; 8],
            )?;
            assert_eq!((sp8.ep_world, sp8.tp_world, sp8.total_ranks()), (2, 4, 8));
            assert_eq!(sp8.admission.assignments_for_test().len(), 8);
            assert_eq!(
                sp8.admission
                    .execution_owners()
                    .context("unified EP2xTP4 SparkAdmission must carry 8 SM121 execution owners")?
                    .len(),
                8
            );
            assert_eq!(sp8.layers, (0..40).collect::<Vec<_>>());
            let sp8_bytes = sp8.planned_rank_bytes();
            assert_eq!(sp8_bytes.len(), 8);
            assert!(
                sp8_bytes.iter().all(|&b| b == sp8_bytes[0]),
                "all 8 EP2xTP4 Spark ranks should have symmetric admitted bytes: {sp8_bytes:?}"
            );
            let sp4_res = sp4.admission.assignments_for_test()[0].resident_bytes;
            let sp8_res = sp8.admission.assignments_for_test()[0].resident_bytes;
            assert!(
                sp8_res * 2 <= sp4_res + 4096 * 40 && sp8_res * 2 + 4096 * 40 >= sp4_res,
                "8-Spark EP2xTP4 resident ({sp8_res}) must be ~half of 4-Spark TP4 resident ({sp4_res})"
            );
            assert!(
                sp8_bytes[0] < sp4_bytes[0] * 60 / 100,
                "8-Spark EP2xTP4 rank bytes ({}) must be ~half of 4-Spark TP4 ({}) (tile_order={tile_order:?})",
                sp8_bytes[0],
                sp4_bytes[0]
            );
            // Verify contiguous EP0 (`0..128`) vs EP1 (`128..256`) global expert sets match
            // `plan_routed_layer_staging_ep` and `spark == true` across all 8 ranks.
            for rank in 0..8usize {
                let p0 = &gate_8sp.staging.spark_routed[rank][0].1;
                assert!(p0.spark);
                let globals = shared_exl3_fitq2::fitq2_plan_global_experts(p0)?;
                let expected: std::collections::BTreeSet<usize> = if rank < 4 {
                    (0..128).collect()
                } else {
                    (128..256).collect()
                };
                assert_eq!(globals, expected, "8-Spark rank {rank} global expert partition");
            }
            // Session binding across the single unified 8-rank `SparkAdmission` succeeds for 8
            // sessions and fails for 4.
            assert!(sp8
                .with_expected_worker_sessions(&[10, 11, 12, 13, 14, 15, 16, 17])
                .is_ok());
            let sp8_bad_sess = plan_fitq2_spark_admissions(
                &gate_8sp.view,
                &gate_8sp.catalog,
                &gate_8sp.topology,
                &gate_8sp.bank,
                &gate_8sp.staging,
                &manifest,
                &[128usize << 30; 8],
            )?;
            assert!(sp8_bad_sess.with_expected_worker_sessions(&[10, 11, 12, 13]).is_err());

            // Undersized Spark budget fails closed inside `SparkAdmission::plan_fitq2`.
            assert!(plan_fitq2_spark_admissions(
                &gate_8sp.view,
                &gate_8sp.catalog,
                &gate_8sp.topology,
                &gate_8sp.bank,
                &gate_8sp.staging,
                &manifest,
                &[1usize << 20; 8],
            )
            .is_err());
        }
        Ok(())
    }

    /// `#930` Part 3 fail-closed regressions: pre-C5/C6 (`fitq_srow_bytes == 2` / omitted),
    /// missing Option-C `fitq2_routed_layout`, and mixed tile order fail closed strictly
    /// BEFORE `NativeLibrary::load` or any GPU allocation.
    #[test]
    fn qwen4_fitq2_execution_gate_fails_closed_on_missing_option_c_and_tile_mismatch() -> Result<()> {
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let pkg = cuteafd_loader_qwen4::families::qwen4::fitq2::package_name(QWEN4_FITQ2_3BPW_PAIR);

        // 1. Missing Option-C `fitq2_routed_layout` on RTX `rtx-tp1/m80` fails closed in `qwen4::open`.
        let no_opt_c_rtx = tempfile::tempdir()?;
        let manifest_rtx = install_fitq2_program_bank(
            no_opt_c_rtx.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let rtx_m80 = no_opt_c_rtx
            .path()
            .join("exl3")
            .join(&pkg)
            .join("rtx-tp1/m80/v41_exl3.json");
        let mut doc: serde_json::Value = serde_json::from_slice(&fs::read(&rtx_m80)?)?;
        doc.as_object_mut().unwrap().remove("fitq2_routed_layout");
        fs::write(&rtx_m80, serde_json::to_vec(&doc)?)?;
        let args_rtx = make_args(snap_dir.path(), &manifest_rtx, &["--local-experts"])?;
        let err = match crate::families::qwen4::open(&args_rtx) {
            Ok(_) => anyhow::bail!("missing Option-C fitq2_routed_layout on RTX must fail closed"),
            Err(e) => format!("{e:#}"),
        };
        assert!(err.contains("fitq2_routed_layout"), "unexpected error: {err}");

        // 2. Missing Option-C `fitq2_routed_layout` on Spark `tp8-rank7/m128` fails closed in `qwen4::open`.
        let no_opt_c_sp = tempfile::tempdir()?;
        let manifest_sp = install_fitq2_program_bank(
            no_opt_c_sp.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let sp_m128 = no_opt_c_sp
            .path()
            .join("exl3")
            .join(&pkg)
            .join("tp8-rank7/m128/v41_exl3.json");
        let mut sp_doc: serde_json::Value = serde_json::from_slice(&fs::read(&sp_m128)?)?;
        sp_doc.as_object_mut().unwrap().remove("fitq2_routed_layout");
        fs::write(&sp_m128, serde_json::to_vec(&sp_doc)?)?;
        let peers8 = spark_peers(8);
        let args_sp = make_args(snap_dir.path(), &manifest_sp, &["--peers", &peers8])?;
        let err = match crate::families::qwen4::open(&args_sp) {
            Ok(_) => anyhow::bail!("missing Option-C fitq2_routed_layout on Spark must fail closed"),
            Err(e) => format!("{e:#}"),
        };
        assert!(err.contains("fitq2_routed_layout"), "unexpected error: {err}");

        // 3. Omitted `fitq_srow_bytes` (pre-C5/C6 routed manifest) fails closed.
        let omitted_srow = tempfile::tempdir()?;
        let manifest_srow = install_fitq2_program_bank(
            omitted_srow.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let rtx_m128 = omitted_srow
            .path()
            .join("exl3")
            .join(&pkg)
            .join("rtx-tp1/m128/v41_exl3.json");
        let mut srow_doc: serde_json::Value = serde_json::from_slice(&fs::read(&rtx_m128)?)?;
        srow_doc.as_object_mut().unwrap().remove("fitq_srow_bytes");
        fs::write(&rtx_m128, serde_json::to_vec(&srow_doc)?)?;
        let args_srow = make_args(snap_dir.path(), &manifest_srow, &["--local-experts"])?;
        let err = match crate::families::qwen4::open(&args_srow) {
            Ok(_) => anyhow::bail!("omitted fitq_srow_bytes must fail closed"),
            Err(e) => format!("{e:#}"),
        };
        assert!(err.contains("FitqF32") || err.contains("fitq_srow_bytes"), "unexpected error: {err}");

        // 4. Mixed tile orders across manifests (`option_c_n64_major` vs `option_c_input_major`) fail closed.
        let mixed_bank = tempfile::tempdir()?;
        let manifest_mixed = install_fitq2_program_bank(
            mixed_bank.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let rtx_m80_mix = mixed_bank
            .path()
            .join("exl3")
            .join(&pkg)
            .join("rtx-tp1/m80/v41_exl3.json");
        let mut mix_doc: serde_json::Value = serde_json::from_slice(&fs::read(&rtx_m80_mix)?)?;
        mix_doc["fitq2_routed_layout"] = serde_json::json!("option_c_n64_major");
        fs::write(&rtx_m80_mix, serde_json::to_vec(&mix_doc)?)?;
        let args_mix = make_args(snap_dir.path(), &manifest_mixed, &["--local-experts"])?;
        let err = match crate::families::qwen4::open(&args_mix) {
            Ok(_) => anyhow::bail!("mixed tile orders across bank manifests must fail closed"),
            Err(e) => format!("{e:#}"),
        };
        assert!(err.contains("tile order"), "unexpected error: {err}");

        // 5. Strict #1042 / #3792 non-segment contract: installing a row-addressed segments
        //    program beside a Spark package (`m{SEGMENT_MAX_ROWS}-segments`) fails closed!
        let seg_bank = tempfile::tempdir()?;
        let manifest_seg = install_fitq2_program_bank(
            seg_bank.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let seg_rows = cuteafd_core::spark_executions::SEGMENT_MAX_ROWS;
        let tp8_r0 = seg_bank.path().join("exl3").join(&pkg).join("tp8-rank0");
        let seg_dir = tp8_r0.join(format!("m{seg_rows}-segments"));
        fs::create_dir_all(&seg_dir)?;
        let mut seg_doc: serde_json::Value =
            serde_json::from_slice(&fs::read(tp8_r0.join("m2752/v41_exl3.json"))?)?;
        seg_doc["capacity"] = serde_json::json!(seg_rows);
        seg_doc["decode_capacity"] = serde_json::json!(false);
        seg_doc["row_addresses"] = serde_json::json!(true);
        fs::write(seg_dir.join("v41_exl3.json"), serde_json::to_vec(&seg_doc)?)?;
        let args_seg = make_args(snap_dir.path(), &manifest_seg, &["--peers", &peers8])?;
        let err = match crate::families::qwen4::open(&args_seg) {
            Ok(_) => anyhow::bail!("row-addressed segments program must fail closed"),
            Err(e) => format!("{e:#}"),
        };
        assert!(err.contains("segments"), "unexpected error: {err}");

        // 6. Strict #1042 / #3792 compute & row_addresses checks:
        //    (a) `row_addresses: true` on an RTX manifest fails closed.
        let ra_bank = tempfile::tempdir()?;
        let manifest_ra = install_fitq2_program_bank(
            ra_bank.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let rtx_m80_ra = ra_bank
            .path()
            .join("exl3")
            .join(&pkg)
            .join("rtx-tp1/m80/v41_exl3.json");
        let mut ra_doc: serde_json::Value = serde_json::from_slice(&fs::read(&rtx_m80_ra)?)?;
        ra_doc["row_addresses"] = serde_json::json!(true);
        fs::write(&rtx_m80_ra, serde_json::to_vec(&ra_doc)?)?;
        let args_ra = make_args(snap_dir.path(), &manifest_ra, &["--local-experts"])?;
        let err = match crate::families::qwen4::open(&args_ra) {
            Ok(_) => anyhow::bail!("row_addresses=true manifest must fail closed"),
            Err(e) => format!("{e:#}"),
        };
        assert!(err.contains("row_addresses"), "unexpected error: {err}");

        //    (b) Omitted `compute` on RTX manifest (or SM121 `[12, 1]` on RTX / SM120 `[12, 0]` on Spark) fails closed.
        for (label, rel_path, extra, new_compute) in [
            (
                "omitted RTX compute",
                "rtx-tp1/m80/v41_exl3.json",
                vec!["--local-experts"],
                None,
            ),
            (
                "SM121 on RTX",
                "rtx-tp1/m80/v41_exl3.json",
                vec!["--local-experts"],
                Some(serde_json::json!([12, 1])),
            ),
            (
                "SM120 on Spark",
                "tp8-rank0/m128/v41_exl3.json",
                vec!["--peers", peers8.as_str()],
                Some(serde_json::json!([12, 0])),
            ),
        ] {
            let cc_bank = tempfile::tempdir()?;
            let manifest_cc = install_fitq2_program_bank(
                cc_bank.path(),
                QWEN4_FITQ2_3BPW_PAIR,
                true,
                false,
                4,
                true,
            )?;
            let target = cc_bank.path().join("exl3").join(&pkg).join(rel_path);
            let mut cc_doc: serde_json::Value = serde_json::from_slice(&fs::read(&target)?)?;
            match new_compute {
                Some(val) => {
                    cc_doc["compute"] = val;
                }
                None => {
                    cc_doc.as_object_mut().unwrap().remove("compute");
                }
            }
            fs::write(&target, serde_json::to_vec(&cc_doc)?)?;
            let args_cc = make_args(snap_dir.path(), &manifest_cc, &extra)?;
            let err = match crate::families::qwen4::open(&args_cc) {
                Ok(_) => anyhow::bail!("{label}: compute mismatch must fail closed"),
                Err(e) => format!("{e:#}"),
            };
            assert!(
                err.contains("compute") || err.contains("SM120") || err.contains("SM121"),
                "{label}: unexpected error: {err}"
            );
        }

        // 7. BLOCKER 1 (`spark` provenance) + IMPORTANT 3 (non-positional layer identity):
        //    tampered `spark` flag or swapped layer plans fail closed in BOTH RTX preflight and Spark admission.
        let clean_bank = tempfile::tempdir()?;
        let manifest_clean = install_fitq2_program_bank(
            clean_bank.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let cfg = Qwen4Config::read(snap_dir.path())?;
        let args_1rtx = make_args(snap_dir.path(), &manifest_clean, &["--local-experts"])?;
        let view_rtx = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let gate_rtx =
            prepare_fitq2_execution_gate(&args_1rtx, &cfg, view_rtx, MountMode::DirectMount, &[188])?;
        let mut bad_rtx_spark = gate_rtx.staging.clone();
        bad_rtx_spark.rtx_routed[0][0].1.spark = true;
        assert!(preflight_fitq2_rtx_routed(
            &gate_rtx.view,
            &gate_rtx.catalog,
            &gate_rtx.topology,
            &gate_rtx.bank,
            &bad_rtx_spark,
            &manifest_clean,
            &[0],
            &[usize::MAX],
        )
        .is_err());
        let mut swapped_rtx = gate_rtx.staging.clone();
        let l0_p = swapped_rtx.rtx_routed[0][0].1.clone();
        let l1_p = swapped_rtx.rtx_routed[0][1].1.clone();
        swapped_rtx.rtx_routed[0][0].1 = l1_p;
        swapped_rtx.rtx_routed[0][1].1 = l0_p;
        assert!(preflight_fitq2_rtx_routed(
            &gate_rtx.view,
            &gate_rtx.catalog,
            &gate_rtx.topology,
            &gate_rtx.bank,
            &swapped_rtx,
            &manifest_clean,
            &[0],
            &[usize::MAX],
        )
        .is_err());

        let args_8sp = make_args(snap_dir.path(), &manifest_clean, &["--peers", &peers8])?;
        let view_sp = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let gate_sp =
            prepare_fitq2_execution_gate(&args_8sp, &cfg, view_sp, MountMode::DirectMount, &[188])?;
        let mut bad_sp_flag = gate_sp.staging.clone();
        bad_sp_flag.spark_routed[0][0].1.spark = false;
        assert!(plan_fitq2_spark_admissions(
            &gate_sp.view,
            &gate_sp.catalog,
            &gate_sp.topology,
            &gate_sp.bank,
            &bad_sp_flag,
            &manifest_clean,
            &[128usize << 30; 8],
        )
        .is_err());
        let mut swapped_sp = gate_sp.staging.clone();
        let s0_p = swapped_sp.spark_routed[0][0].1.clone();
        let s1_p = swapped_sp.spark_routed[0][1].1.clone();
        swapped_sp.spark_routed[0][0].1 = s1_p;
        swapped_sp.spark_routed[0][1].1 = s0_p;
        assert!(plan_fitq2_spark_admissions(
            &gate_sp.view,
            &gate_sp.catalog,
            &gate_sp.topology,
            &gate_sp.bank,
            &swapped_sp,
            &manifest_clean,
            &[128usize << 30; 8],
        )
        .is_err());
        Ok(())
    }

    /// Review #3727 Findings 3 & 4: preflight lower-bound estimate accounts for `Kind::Exact`
    /// checkpoint tensors on RTX (rejecting a quantized-only RTX budget with an explicit
    /// lower-bound diagnostic) and handles asymmetric Spark A8 banks consistently in Auto mode.
    #[test]
    fn qwen4_fitq2_preflight_charges_exact_tensors_and_handles_asymmetric_spark_a8() -> Result<()> {
        // 1. Exact checkpoint tensors are charged on RTX; a quantized-only budget fails closed.
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let peers2 = spark_peers(2);
        let args = make_args(snap_dir.path(), &manifest, &["--peers", &peers2])?;
        let baseline = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &args,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[128 << 30; 2],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })?;
        let r0 = &baseline.memory.rtx_ranks[0];
        assert!(r0.exact_weight_bytes > 0);
        assert_eq!(r0.exact_weight_bytes, baseline.catalog.stored_exact_bytes);

        let quantized_only_budget =
            r0.weight_and_workspace_lower_bound_bytes() - r0.exact_weight_bytes;
        let err = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &args,
            rtx_budgets: &[quantized_only_budget],
            spark_budgets: &[128 << 30; 2],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("weight-and-workspace lower-bound estimate")
                && err.contains("exact checkpoint tensor bytes")
                && err.contains("excludes KV cache")
                && err.contains("#1061"),
            "expected explicit lower-bound diagnostic, got: {err}"
        );

        // Exact lower-bound budget passes the lower-bound preflight check.
        validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &args,
            rtx_budgets: &[r0.weight_and_workspace_lower_bound_bytes()],
            spark_budgets: &[128 << 30; 2],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })?;

        // 2. Asymmetric Spark ranks (rank 0 ships A8 + A16, rank 1 ships A16-only) on legacy
        //    fq2+fq3 pass Auto mode consistently with A16 in both bank verification & memory sizing.
        let legacy_snap = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            legacy_snap.path(),
            &Qwen4Fitq2FixtureSpec::for_pair([FITQ_FQ2, FITQ_FQ3]),
        )?;
        let asym_bank = tempfile::tempdir()?;
        let asym_manifest = install_fitq2_program_bank(
            asym_bank.path(),
            [FITQ_FQ2, FITQ_FQ3],
            true,
            true,
            4,
            true,
        )?;
        let pkg = cuteafd_loader_qwen4::families::qwen4::fitq2::package_name([FITQ_FQ2, FITQ_FQ3]);
        let rank1_dir = asym_bank.path().join("exl3").join(&pkg).join("tp2-rank1");
        for entry in fs::read_dir(&rank1_dir)? {
            let entry = entry?;
            if entry
                .file_name()
                .to_str()
                .is_some_and(|n| n.ends_with("-a8"))
            {
                fs::remove_dir_all(entry.path())?;
            }
        }
        let asym_args = make_args(legacy_snap.path(), &asym_manifest, &["--peers", &peers2])?;
        let asym = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
            args: &asym_args,
            rtx_budgets: &[96 << 30],
            spark_budgets: &[128 << 30; 2],
            spark_reply: SparkReplyFormat::Bf16,
            mount_mode: MountMode::DirectMount,
            rank_sms: &[188],
        })?;
        assert_eq!(asym.bank.resolved_prefill.spark_routed, Some(Policy::Exact));
        assert_eq!(asym.memory.resolved_prefill.spark_routed, Some(Policy::Exact));
        Ok(())
    }

    #[test]
    fn qwen4_open_fitq2_refuses_pre_c5_c6_program_banks_before_executor_gate() -> Result<()> {
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let peers2 = spark_peers(2);

        // 1. Pre-C5/C6 dense `fitq_srow_bytes = 2` bank must fail in `verify_program_bank`
        //    BEFORE reaching the live C5/C6 executor gate.
        let old_dense_bank = tempfile::tempdir()?;
        let old_dense_manifest = install_fitq2_program_bank(
            old_dense_bank.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            2,
            true,
        )?;
        let args_old_dense = make_args(snap_dir.path(), &old_dense_manifest, &["--peers", &peers2])?;
        let err = match crate::families::qwen4::open(&args_old_dense) {
            Ok(_) => anyhow::bail!("pre-C5/C6 dense bank must fail closed"),
            Err(e) => format!("{e:#}"),
        };
        assert!(
            err.contains("row-scale width") && !err.contains("program-bank checks passed"),
            "expected pre-C5/C6 dense bank refusal, got: {err}"
        );

        // 2. Pre-C5/C6 routed `v41_exl3.json` with `fitq_srow_bytes = 2` must fail closed.
        let old_routed_bank = tempfile::tempdir()?;
        let old_routed_manifest = install_fitq2_program_bank(
            old_routed_bank.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let pkg = cuteafd_loader_qwen4::families::qwen4::fitq2::package_name(QWEN4_FITQ2_3BPW_PAIR);
        let routed_path = old_routed_bank
            .path()
            .join("exl3")
            .join(&pkg)
            .join("tp2-rank0/m128/v41_exl3.json");
        let mut doc: serde_json::Value = serde_json::from_slice(&fs::read(&routed_path)?)?;
        doc["fitq_srow_bytes"] = serde_json::json!(2);
        fs::write(&routed_path, serde_json::to_vec(&doc)?)?;
        let args_old_routed = make_args(snap_dir.path(), &old_routed_manifest, &["--peers", &peers2])?;
        let err = match crate::families::qwen4::open(&args_old_routed) {
            Ok(_) => anyhow::bail!("pre-C5/C6 routed bank must fail closed"),
            Err(e) => format!("{e:#}"),
        };
        assert!(
            err.contains("FitqF32") && !err.contains("program-bank checks passed"),
            "expected pre-C5/C6 routed bank refusal, got: {err}"
        );
        Ok(())
    }

    /// Review #3813 Finding 2: daemon-side `admit_fitq2_live_memory` and
    /// `sample_fitq2_rtx_live_memory` incorporate post-program-load live free VRAM per rank
    /// without double-charging already-resident startup bytes, across 1x RTX and 2x RTX.
    #[test]
    fn admit_fitq2_live_memory_respects_busy_rtx_idle_startup_and_multi_gpu_per_rank_samples()
    -> Result<()> {
        use cuteafd_loader_qwen4::families::qwen4::fitq2::{
            fitq2_rtx_modeled_startup_bytes, solve_fitq2_memory_layout,
        };

        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let cfg = Qwen4Config::read(snap_dir.path())?;
        let total = 96u64 << 30;

        // --- 1. 1x RTX local ---
        let mut args1 = make_args(
            snap_dir.path(),
            &manifest,
            &[
                "--local-experts",
                "--max-context-tokens",
                "32768",
                "--pool-tokens",
                "0",
            ],
        )?;
        args1.prefill_rows = 4096;
        let view1 = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let live1 =
            prepare_fitq2_execution_gate(&args1, &cfg, view1, MountMode::DirectMount, &[188])?;
        let table1 = Qwen4Fitq2MemoryTable::build(
            &live1.catalog,
            &live1.topology,
            None,
            args1.fitq_prefill,
            Some(&args1.manifest),
            live1.spark_reply,
        )?;
        let (ctx1, code1) = fitq2_rtx_modeled_startup_bytes(total, 1, 0);
        let startup1 = ctx1 + code1;

        // Clean offline reference layout.
        let clean_opts = cuteafd_loader_plan::plan::layout::LayoutOptions {
            rtx_bytes: vec![total],
            prefill_rows: 4096,
            prefill_unit_rows: Some(4096),
            prefill_waves: 1,
            decode_rows: 64,
            fitq_prefill: args1.fitq_prefill,
            context_tokens: 32_768,
            concurrency: args1.slots.max(1) as u64,
            state_slots: Some(args1.slots.max(1) as u64),
            decode_graphs: args1.decode_graphs,
            qwen_kv: args1.kv_format,
            host_cache_bytes: Some(0),
            workspace_manifest: Some(args1.manifest.clone()),
            ..Default::default()
        };
        let (clean_layout, clean_fits, _) = solve_fitq2_memory_layout(
            &live1.catalog,
            &live1.topology,
            &live1.bank,
            &table1,
            &live1.staging,
            &clean_opts,
            &args1.manifest,
            None,
        )?;
        assert!(clean_fits);

        // (b) Idle GPU (`free == total - startup_resident`): zero double-charging of startup bytes!
        let idle_layout = admit_fitq2_live_memory(
            &args1,
            &live1,
            &table1,
            &[Fitq2LiveRtxSample::with_startup_measurements(
                total - startup1,
                total,
                0,
                code1,
            )],
            None,
        )?;
        assert_eq!(idle_layout.pool_tokens, clean_layout.pool_tokens);
        assert_eq!(
            idle_layout.devices[0].used_bytes(),
            clean_layout.devices[0].used_bytes()
        );

        // (a) Busy GPU (another CUDA process leaves only 16 GiB free): MUST refuse!
        let busy_err = admit_fitq2_live_memory(
            &args1,
            &live1,
            &table1,
            &[Fitq2LiveRtxSample::with_startup_measurements(
                16 << 30,
                total,
                0,
                code1,
            )],
            None,
        )
        .err()
        .context("busy 1x RTX with 16 GiB free must be refused")?;
        assert!(
            format!("{busy_err:#}").contains("admission refused launch")
                && format!("{busy_err:#}").contains("RTX rank 0"),
            "unexpected busy-RTX refusal error: {busy_err:#}"
        );

        // --- 2. 2x RTX local: GPU 0 idle, GPU 1 busy ---
        let mut args2 = make_args(
            snap_dir.path(),
            &manifest,
            &[
                "--local-experts",
                "--split-device",
                "1",
                "--max-context-tokens",
                "32768",
                "--pool-tokens",
                "0",
            ],
        )?;
        args2.prefill_rows = 4096;
        let view2 = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let live2 = prepare_fitq2_execution_gate(
            &args2,
            &cfg,
            view2,
            MountMode::DirectMount,
            &[188, 188],
        )?;
        let table2 = Qwen4Fitq2MemoryTable::build(
            &live2.catalog,
            &live2.topology,
            None,
            args2.fitq_prefill,
            Some(&args2.manifest),
            live2.spark_reply,
        )?;
        let (ctx2_0, code2_0) = fitq2_rtx_modeled_startup_bytes(total, 2, 0);
        let (ctx2_1, code2_1) = fitq2_rtx_modeled_startup_bytes(total, 2, 1);
        let idle2_samples = [
            Fitq2LiveRtxSample::with_startup_measurements(
                total - ctx2_0 - code2_0,
                total,
                0,
                code2_0,
            ),
            Fitq2LiveRtxSample::with_startup_measurements(
                total - ctx2_1 - code2_1,
                total,
                0,
                code2_1,
            ),
        ];
        let idle2_layout = admit_fitq2_live_memory(&args2, &live2, &table2, &idle2_samples, None)?;
        assert!(idle2_layout.pool_tokens >= 32_768);

        // (c) GPU 0 idle, GPU 1 busy -> MUST refuse naming RTX rank 1!
        let gpu1_busy_err = admit_fitq2_live_memory(
            &args2,
            &live2,
            &table2,
            &[
                idle2_samples[0],
                Fitq2LiveRtxSample::with_startup_measurements(8 << 30, total, 0, code2_1),
            ],
            None,
        )
        .err()
        .context("2x RTX with busy GPU 1 must be refused")?;
        assert!(
            format!("{gpu1_busy_err:#}").contains("RTX rank 1"),
            "expected RTX rank 1 refusal, got: {gpu1_busy_err:#}"
        );

        // --- 3. Live `sample_fitq2_rtx_live_memory` on lifetime fixture (`2x RTX`) ---
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        for gpu in [0, 1] {
            fixture.configure_memory(&library, gpu, total as usize)?;
        }
        let devices = [
            crate::shared::memory::device::Device {
                library: &library,
                id: 0,
            },
            crate::shared::memory::device::Device {
                library: &library,
                id: 1,
            },
        ];
        let inventory = crate::shared::inventory::RuntimeInventory::measure(
            &library,
            &[0, 1],
            crate::shared::inventory::InventoryPhase::PreWeight,
            |_| Ok(()),
        )?;
        // Idle cards pass `sample_fitq2_rtx_live_memory` -> `admit_fitq2_live_memory`.
        let sampled_idle = sample_fitq2_rtx_live_memory(&devices, &inventory)?;
        let sampled_idle_layout =
            admit_fitq2_live_memory(&args2, &live2, &table2, &sampled_idle, None)?;
        assert!(sampled_idle_layout.pool_tokens >= 32_768);

        // Simulate 88 GiB occupied on GPU 1 -> live sample reflects 8 GiB free and refuses!
        let mut gpu1_occupied = devices[1].run(|| {
            library.alloc_device_buffer((88u64 << 30) as usize, crate::shared::memory::TEST)
        })?;
        let sampled_busy = sample_fitq2_rtx_live_memory(&devices, &inventory)?;
        assert_eq!(sampled_busy[0].free_bytes, total);
        assert_eq!(sampled_busy[1].free_bytes, 8 << 30);
        let sampled_busy_err = admit_fitq2_live_memory(&args2, &live2, &table2, &sampled_busy, None)
            .err()
            .context("sampled busy GPU 1 must refuse FITQ 2.0 admission")?;
        assert!(
            format!("{sampled_busy_err:#}").contains("RTX rank 1"),
            "expected RTX rank 1 refusal from live sample, got: {sampled_busy_err:#}"
        );
        devices[1].run(|| library.free_device_buffer(&mut gpu1_occupied))?;
        Ok(())
    }

    fn make_prefix_args(extra: &[&str]) -> Result<crate::shared::prefix::PrefixArgs> {
        #[derive(Parser)]
        struct PrefixCli {
            #[command(flatten)]
            prefix: crate::shared::prefix::PrefixArgs,
        }
        let mut argv = vec!["prefix".to_string()];
        argv.extend(extra.iter().map(|s| (*s).to_string()));
        Ok(PrefixCli::try_parse_from(argv)?.prefix)
    }

    fn attach_ple_shards(
        checkpoint: &mut Checkpoint,
        layer: usize,
        dtype: DType,
        shard_rows: &[usize],
        width: usize,
    ) {
        let elem_bytes = match dtype {
            DType::Bf16 => 2u64,
            DType::F8E4M3 => 1u64,
            DType::F32 => 4u64,
            _ => 2u64,
        };
        for (shard, &rows) in shard_rows.iter().enumerate() {
            let name = format!(
                "{}layers.{layer}.ple.ple_embedding.ngram_embedding.shard_{shard}.weight",
                crate::families::qwen4::weights::PREFIX
            );
            checkpoint.tensors.push(CheckpointTensor {
                shard: format!("ple-shard-{shard}.safetensors"),
                meta: cuteafd_loader_io::SafetensorsTensorMetadata {
                    name,
                    dtype: dtype.clone(),
                    shape: vec![rows, width],
                    byte_offset: 0,
                    byte_length: rows as u64 * width as u64 * elem_bytes,
                },
            });
        }
    }

    /// Wave 50 host-admission contract for Qwen4 MoE native FITQ 2.0:
    /// verifies honest `QwenHost` construction (mapped PLE staging/worker/cache in both E4M3 and
    /// BF16, table read reactor, per-owner unit-prefill/decode upload bounds, pinned/scoring
    /// logits, host prefix cache quota, Spark transport rings/egress/intake, and `#1061`
    /// transient load staging), exact reconciliation against `engine::validate_admitted_host`,
    /// and fail-closed enforcement on insufficient host RAM, missing/bad PLE headers,
    /// `HOST_CACHE_PLACEMENT=spark`, and `ENGRAM_PLACEMENT=spark`.
    #[test]
    fn admit_fitq2_host_memory_reconciles_with_validate_admitted_host_and_enforces_budget()
    -> Result<()> {
        use crate::families::qwen4::admission::HostWorkspaceBytes;
        use crate::families::qwen4::engine::{
            validate_admitted_host, HostUploadFlags, UNIT_PAGES, UNIT_ROWS,
        };

        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let cfg = Qwen4Config::read(snap_dir.path())?;
        let ample_host = HostMemory {
            total: 256 << 30,
            available: 200 << 30,
        };
        let pool_tokens = 131_072usize;
        let max_context = 65_536usize;
        let pool_pages = pool_tokens / UNIT_ROWS;
        let pages = pool_pages * UNIT_PAGES;

        let peers2 = spark_peers(2);
        let peers8 = spark_peers(8);
        let cases: &[(&str, Vec<&str>, usize, usize, DType, u64)] = &[
            ("1x RTX local (E4M3 PLE)", vec!["--local-experts"], 1, 0, DType::F8E4M3, 128),
            (
                "2x RTX local (BF16 PLE)",
                vec!["--local-experts", "--split-device", "1"],
                2,
                0,
                DType::Bf16,
                256,
            ),
            (
                "1x RTX + 2 Sparks (E4M3 PLE)",
                vec!["--peers", peers2.as_str()],
                1,
                2,
                DType::F8E4M3,
                128,
            ),
            (
                "2x RTX + 8 Sparks EP2xTP4 (E4M3 PLE)",
                vec!["--split-device", "1", "--peers", peers8.as_str()],
                2,
                8,
                DType::F8E4M3,
                128,
            ),
        ];

        for (label, extra, expected_rtx, expected_sparks, ple_dtype, expected_row_bytes) in cases {
            let mut args = make_args(snap_dir.path(), &manifest, extra)?;
            let mut prefix = make_prefix_args(&["--host-cache-bytes", "2GiB"])?;
            prefix.resolve_entries(16);
            args.planner_host_prefix = Some((prefix, 4));

            let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
            let live = prepare_fitq2_execution_gate(
                &args,
                &cfg,
                view,
                MountMode::DirectMount,
                &vec![188; *expected_rtx],
            )?;
            let mut checkpoint = fitq2_exact_checkpoint(&live.view, cfg.layers)?;

            // Missing PLE shard_0 on a PLE-configured checkpoint must fail closed!
            let missing_err = admit_fitq2_host_memory_with_sample(
                &args,
                &cfg,
                &checkpoint,
                &live,
                pool_tokens,
                max_context,
                ample_host,
            )
            .unwrap_err();
            assert!(
                format!("{missing_err:#}").contains("ngram_embedding.shard_0.weight"),
                "{label}: expected missing PLE shard refusal, got: {missing_err:#}"
            );

            // Attach 2 mapped PLE shards and verify exact accounting.
            attach_ple_shards(&mut checkpoint, cfg.ple_layers[0], ple_dtype.clone(), &[1024, 512], 128);
            let admitted = admit_fitq2_host_memory_with_sample(
                &args,
                &cfg,
                &checkpoint,
                &live,
                pool_tokens,
                max_context,
                ample_host,
            )?;

            assert_eq!(admitted.pool_units, pool_pages as u64, "{label}");
            assert_eq!(admitted.host.uploads.len(), *expected_rtx, "{label}");
            assert!(admitted.host.mtp_upload.is_none(), "{label}");
            assert_eq!(admitted.host.mtp_pinned_logits, 0, "{label}");
            assert_eq!(admitted.host.host_embedding, 0, "{label}");
            assert_eq!(admitted.host.loaded_media_cache, 0, "{label}");
            assert_eq!(admitted.host.preloaded_tables, 0, "{label}");
            assert_eq!(admitted.host.prefix_quota, 2 << 30, "{label}");
            assert!(admitted.host.prefix_chunk > 0, "{label}");
            assert_eq!(
                admitted.host.table_reactor,
                table_reactor_workspace_bytes(1) as u64,
                "{label}"
            );
            assert!(admitted.load_staging_peak_bytes > 0, "{label}");
            assert!(
                admitted.peak_required_bytes > (2 << 30),
                "{label}: peak must include host prefix quota + PLE + logits + uploads"
            );

            // Verify mapped PLE extent & exact PleHost formula.
            let expected_ple = PleHost::new_for_placement(
                &cfg,
                live.topology.bound_rows() as u64,
                live.topology.prefill_waves.max(1) as u64,
                *expected_row_bytes,
                live.topology.decode_rows,
                QWEN4_ENGRAM_DECODE_LANES,
                false,
            )?;
            assert_eq!(admitted.host.ple, Some(expected_ple), "{label}");
            assert_eq!(expected_ple.engram_scratch, 0, "{label}");
            let mapped = admitted
                .mapped_placement
                .as_ref()
                .context("expected mapped PLE placement")?;
            assert_eq!(
                (mapped.mapped, mapped.preloaded, mapped.preloaded_bytes, mapped.table_bytes),
                (1, 0, 0, (1024 + 512) * *expected_row_bytes),
                "{label}"
            );

            // Verify Spark transport host rings/egress/intake.
            if *expected_sparks == 0 {
                assert_eq!(admitted.host.spark, [0; 3], "{label}");
            } else {
                assert!(
                    admitted.host.spark.iter().all(|&b| b > 0),
                    "{label}: Spark host transport must charge rings, egress, and intake: {:?}",
                    admitted.host.spark
                );
            }

            // Reconcile the exact future_host_workspaces demand list against validate_admitted_host.
            let remote = *expected_sparks > 0;
            let flags = HostUploadFlags::new(cfg.architecture, *expected_rtx, remote, false, false);
            let mut tables = vec![
                ("staging/mapped-table-worker".to_owned(), expected_ple.worker),
                ("mapped-table/row-cache".to_owned(), expected_ple.row_cache),
            ];
            for owner in 0..*expected_rtx {
                for decode in [false, true] {
                    let rows = if decode {
                        live.topology.decode_rows
                    } else {
                        live.topology.prefill_rows
                    };
                    let logits = if decode { live.topology.decode_rows } else { 1 };
                    let ws = flags.workspace(
                        &cfg,
                        rows,
                        decode,
                        pages,
                        pool_pages,
                        if decode { 0 } else { live.topology.prefill_waves },
                        logits,
                    )?;
                    if decode && *expected_rtx == 2 && !remote {
                        let unpacked = HostWorkspaceBytes::new(
                            &cfg, rows, true, pages, pool_pages, 0, false, false, false, logits, false,
                        )?;
                        assert!(
                            ws.staging > unpacked.staging,
                            "{label}: 2-RTX local decode arena must include packed refill tables"
                        );
                    }
                    let kind = if decode { "decode" } else { "prefill" };
                    tables.push((format!("qwen4/owner-{owner}/{kind}/staging"), ws.staging));
                    tables.push((format!("qwen4/owner-{owner}/{kind}/pinned-logits"), ws.logits));
                }
            }
            validate_admitted_host(
                &admitted.host,
                &tables,
                admitted.host.prefix_quota,
                admitted.pool_units,
            )
            .with_context(|| format!("{label}: validate_admitted_host failed"))?;

            // Any +1 byte overrun on host prefix, PLE cache, or pinned logits must fail closed!
            assert!(
                validate_admitted_host(
                    &admitted.host,
                    &tables,
                    admitted.host.prefix_quota + 1,
                    admitted.pool_units,
                )
                .is_err(),
                "{label}: host prefix overrun must fail"
            );
            let mut over_ple = tables.clone();
            over_ple[1].1 += 1;
            assert!(
                validate_admitted_host(
                    &admitted.host,
                    &over_ple,
                    admitted.host.prefix_quota,
                    admitted.pool_units,
                )
                .is_err(),
                "{label}: PLE row cache overrun must fail"
            );
            let mut over_logits = tables.clone();
            over_logits.last_mut().unwrap().1 += 1;
            assert!(
                validate_admitted_host(
                    &admitted.host,
                    &over_logits,
                    admitted.host.prefix_quota,
                    admitted.pool_units,
                )
                .is_err(),
                "{label}: pinned logits overrun must fail"
            );

            // Host budget boundary: reserve + peak succeeds; reserve + peak - 1 fails closed!
            let reserve_bytes = ample_host.reserve();
            let exact_avail = reserve_bytes + admitted.peak_required_bytes;
            let exact_ok = admit_fitq2_host_memory_with_sample(
                &args,
                &cfg,
                &checkpoint,
                &live,
                pool_tokens,
                max_context,
                HostMemory {
                    total: ample_host.total,
                    available: exact_avail,
                },
            )?;
            assert_eq!(exact_ok.peak_required_bytes, admitted.peak_required_bytes, "{label}");

            let short_err = admit_fitq2_host_memory_with_sample(
                &args,
                &cfg,
                &checkpoint,
                &live,
                pool_tokens,
                max_context,
                HostMemory {
                    total: ample_host.total,
                    available: exact_avail - 1,
                },
            )
            .unwrap_err();
            assert!(
                format!("{short_err:#}").contains("coordinator host admission refused launch"),
                "{label}: expected host capacity refusal, got: {short_err:#}"
            );
        }

        // Additional edge checks: Auto prefix quota (including rotated i4mr), HOST_CACHE_PLACEMENT=spark,
        // ENGRAM_PLACEMENT=spark, invalid PLE dtype, and non-PLE config.
        let mut auto_args = make_args(
            snap_dir.path(),
            &manifest,
            &["--local-experts", "--gqa-kv-cache", "i4mr"],
        )?;
        let mut auto_prefix = make_prefix_args(&[])?;
        auto_prefix.resolve_entries(16);
        auto_args.planner_host_prefix = Some((auto_prefix, 4));
        let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let live = prepare_fitq2_execution_gate(&auto_args, &cfg, view, MountMode::DirectMount, &[188])?;
        let mut ckpt = fitq2_exact_checkpoint(&live.view, cfg.layers)?;
        attach_ple_shards(&mut ckpt, cfg.ple_layers[0], DType::F8E4M3, &[1024], 128);
        let auto_admitted = admit_fitq2_host_memory_with_sample(
            &auto_args,
            &cfg,
            &ckpt,
            &live,
            pool_tokens,
            max_context,
            ample_host,
        )?;
        assert!(auto_admitted.host.prefix_quota > 0);
        assert!(auto_admitted.host.prefix_chunk > 0);

        // HOST_CACHE_PLACEMENT=spark must fail closed before allocation.
        let mut spark_kv_args = make_args(snap_dir.path(), &manifest, &["--local-experts"])?;
        let mut spark_prefix = make_prefix_args(&["--host-cache-placement", "spark"])?;
        spark_prefix.resolve_entries(16);
        spark_kv_args.planner_host_prefix = Some((spark_prefix, 4));
        assert!(admit_fitq2_host_memory_with_sample(
            &spark_kv_args,
            &cfg,
            &ckpt,
            &live,
            pool_tokens,
            max_context,
            ample_host,
        )
        .is_err());

        // ENGRAM_PLACEMENT=spark must fail closed in CLI validation AND host admission.
        let engram_spark_args = make_args(
            snap_dir.path(),
            &manifest,
            &["--peers", peers2.as_str(), "--engram-placement", "spark"],
        )?;
        let err = validate_qwen4_fitq2_cli_and_catalog(
            &engram_spark_args,
            &cfg,
            &live.view,
            MountMode::DirectMount,
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("Spark Remote Engram"), "{err:#}");

        // Invalid PLE shard dtype (F32) fails closed.
        let mut bad_ple_ckpt = fitq2_exact_checkpoint(&live.view, cfg.layers)?;
        attach_ple_shards(&mut bad_ple_ckpt, cfg.ple_layers[0], DType::F32, &[1024], 128);
        let bad_ple_err = admit_fitq2_host_memory_with_sample(
            &auto_args,
            &cfg,
            &bad_ple_ckpt,
            &live,
            pool_tokens,
            max_context,
            ample_host,
        )
        .unwrap_err();
        assert!(format!("{bad_ple_err:#}").contains("not BF16 or E4M3"), "{bad_ple_err:#}");

        // Non-PLE config admits ple = None, table_reactor = 0, and ple_ids = true uploads.
        let mut no_ple_cfg = cfg.clone();
        no_ple_cfg.ple_layers.clear();
        let no_ple_args = make_args(snap_dir.path(), &manifest, &["--local-experts"])?;
        let no_ple_ckpt = fitq2_exact_checkpoint(&live.view, cfg.layers)?;
        let no_ple = admit_fitq2_host_memory_with_sample(
            &no_ple_args,
            &no_ple_cfg,
            &no_ple_ckpt,
            &live,
            pool_tokens,
            max_context,
            ample_host,
        )?;
        assert!(no_ple.host.ple.is_none());
        assert!(no_ple.mapped_placement.is_none());
        assert_eq!(no_ple.host.table_reactor, 0);
        let no_ple_flags = HostUploadFlags::new(no_ple_cfg.architecture, 1, false, false, true);
        let mut no_ple_tables = Vec::new();
        for decode in [false, true] {
            let rows = if decode { live.topology.decode_rows } else { live.topology.prefill_rows };
            let logits = if decode { live.topology.decode_rows } else { 1 };
            let ws = no_ple_flags.workspace(
                &no_ple_cfg, rows, decode, pages, pool_pages, if decode { 0 } else { 1 }, logits,
            )?;
            let kind = if decode { "decode" } else { "prefill" };
            no_ple_tables.push((format!("qwen4/owner-0/{kind}/staging"), ws.staging));
            no_ple_tables.push((format!("qwen4/owner-0/{kind}/pinned-logits"), ws.logits));
        }
        validate_admitted_host(&no_ple.host, &no_ple_tables, 0, no_ple.pool_units)?;
        Ok(())
    }

    #[test]
    fn plan_fitq2_spark_admissions_supports_coordinator_only_sm120_bank_and_fails_closed_on_overbudget()
        -> Result<()>
    {
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let pkg = cuteafd_loader_qwen4::families::qwen4::fitq2::package_name(QWEN4_FITQ2_3BPW_PAIR);
        let pkg_root = bank_dir.path().join("exl3").join(&pkg);
        for entry in std::fs::read_dir(&pkg_root)? {
            let entry = entry?;
            if entry.file_name().to_string_lossy().starts_with("tp") {
                std::fs::remove_dir_all(entry.path())?;
            }
        }
        for world in [1usize, 2, 4, 8] {
            assert!(!cuteafd_loader_qwen4::families::qwen4::fitq2::pkg_root_has_spark_layouts(
                &pkg_root, world
            )?);
        }

        let cfg = Qwen4Config::read(snap_dir.path())?;
        for (world, peers) in [
            (2usize, "127.0.0.1:7100,127.0.0.1:7101"),
            (4, "127.0.0.1:7100,127.0.0.1:7101,127.0.0.1:7102,127.0.0.1:7103"),
            (8, "127.0.0.1:7100,127.0.0.1:7101,127.0.0.1:7102,127.0.0.1:7103,127.0.0.1:7104,127.0.0.1:7105,127.0.0.1:7106,127.0.0.1:7107"),
        ] {
            let args = make_args(snap_dir.path(), &manifest, &["--peers", peers])?;
            let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
            let gate = prepare_fitq2_execution_gate(&args, &cfg, view, MountMode::DirectMount, &[188])?;
            assert!(!gate.bank.spark_bank_verified_locally);
            let plan = plan_fitq2_spark_admissions(
                &gate.view,
                &gate.catalog,
                &gate.topology,
                &gate.bank,
                &gate.staging,
                &manifest,
                &vec![128usize << 30; world],
            )?;
            let bounds = plan
                .admission
                .execution_owners()
                .expect("remote-worker admission must retain SM121 workspace bounds");
            assert_eq!(bounds.len(), world);
            assert!(plan.admission.execution_owners_are_upper_bounds());
            let planned = plan.admission.planned_rank_bytes();
            assert_eq!(planned.len(), world);
            assert_eq!(plan.layers.len(), 40);
            assert_eq!(plan.admission.assignments_for_test().len(), world);
            for (rank, a) in plan.admission.assignments_for_test().iter().enumerate() {
                assert!(a.resident_bytes > 0);
                assert_eq!(a.slices.len(), 40);
                let ws_total = bounds[rank].device_bytes + bounds[rank].pinned_bytes;
                assert!(ws_total > 0);
                assert!(
                    planned[rank] > a.resident_bytes + ws_total,
                    "planned_rank_bytes must include resident, driver/io, and retained remote workspace bounds"
                );
            }
            // Undersized Spark budget must still fail closed.
            assert!(plan_fitq2_spark_admissions(
                &gate.view,
                &gate.catalog,
                &gate.topology,
                &gate.bank,
                &gate.staging,
                &manifest,
                &vec![1usize << 30; world],
            )
            .is_err());
        }

        // Regression (Review #3890 Finding 1): if a combined bank verifies locally
        // (`bank.spark_bank_verified_locally == true`) and its local Spark directories are
        // subsequently removed, `plan_fitq2_spark_admissions` MUST fail closed rather than
        // re-scanning disk and silently downgrading to census-only remote admission.
        let local_bank_dir = tempfile::tempdir()?;
        let local_manifest = install_fitq2_program_bank(
            local_bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let local_pkg_root = local_bank_dir.path().join("exl3").join(&pkg);
        let args = make_args(
            snap_dir.path(),
            &local_manifest,
            &["--peers", "127.0.0.1:7100,127.0.0.1:7101,127.0.0.1:7102,127.0.0.1:7103"],
        )?;
        let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let gate = prepare_fitq2_execution_gate(&args, &cfg, view, MountMode::DirectMount, &[188])?;
        assert!(gate.bank.spark_bank_verified_locally);
        for rank in 0..4usize {
            std::fs::remove_dir_all(local_pkg_root.join(format!("tp4-rank{rank}")))?;
        }
        assert!(
            plan_fitq2_spark_admissions(
                &gate.view,
                &gate.catalog,
                &gate.topology,
                &gate.bank,
                &gate.staging,
                &local_manifest,
                &vec![128usize << 30; 4],
            )
            .is_err(),
            "locally verified Spark bank must fail closed if its tp4-rank* layouts disappear"
        );
        Ok(())
    }
}
