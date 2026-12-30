//! Qwen4 MoE native FITQ 2.0 daemon preflight checks and Spark/RTX package contract
//! verification (#930).
//!
//! Enforces fail-closed before CUDA library load or allocation:
//! - Per-projection FITQ dense codes, `rot_in = rot_out = 128`, NO MC views
//!   (`CORE_VIEW != original` refused).
//! - Validated `Qwen4Fitq2Catalog` (one slot class holds every routed code, `<= 4` codes per layer).
//! - Three-state `a8_block_size` + `#31367` Spark A16/A8 policy + `SPARK_PREFILL_REPLY_FORMAT=bf16`.
//! - Strict batch-invariant decode contract (`decode_rows == 64`, exact-row decode graphs,
//!   decode capacities `<= 128` strictly A16).
//! - Installed Spark (`1, 2, 4, 8` Sparks) and RTX (`1, 2` RTX) EXL3 program bank keys +
//!   `PROGRAMS.json` compact-core stages + dense `fitq_abi=1` programs.
//! - Zero `"other"` arena bytes and an **arena/weight-and-workspace lower-bound estimate**
//!   (quantized core/routed arenas + `Kind::Exact` checkpoint tensors + listed workspaces;
//!   excludes KV-cache capacity and coordinator serving overhead, which remain gated on
//!   `#1061` and coordinator KV-pool admission).

use super::{check_draft_target, engine, weights::fitq2_mtp::DraftExecution, EngineArgs};
use crate::shared::{
    experts::{
        rtx::exl3::fitq2::RtxRoutedPreflight,
    },
    placement::{Fitq2RemoteSparkRankInput, Fitq2SparkRankInput, SparkAdmission},
    prefix::HostBudget,
    token_io::EmbedPlacement,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    memory_layout::Category,
    remote_arena::EngramPlacementMode,
    ExpertGeometry, SparkReplyFormat,
};
use cuteafd_loader_io::formats::{
    exl3_contract::mtp,
    fitq2::Kind,
    mapped_preload::{host_memory_before_process, MappedPlacement},
};
use cuteafd_loader_placement::{
    formats::fitq2::RoutedLayerStaging,
    placement::{
        attention,
        expert_cache::Fitq2PartialCacheAdmission,
        planner::{
            assess, Allocation, ComponentKind, Facts, Lifetime, Location, Phase, PhaseOrder,
        },
        reserve, AttentionPlacement, Onboard, SparkWorkingSet,
    },
    plan::{checkpoint::{Checkpoint, CheckpointTensor, CheckpointView, CoreView}, fitq_decode},
};
use cuteafd_loader_plan::plan::{encoder::{EncoderKind, EncoderPlacement}, fitq_bank::package_root_beside};
use cuteafd_loader_qwen4::{
    families::qwen4::{
        config::Qwen4Architecture,
        fitq2::{
            build_fitq2_qwen_host, fitq2_ple_table_info_from_checkpoint,
            masked_spark_route_staging_delta, place_tower, resolve_decode, resolve_decode_and_swap,
            solve_fitq2_memory_layout_with_swap, spark_census_workspace_bound, tower_homes,
            validate_qwen4_expert_swap, bind_mtp_programs, MtpNative, MtpNativeFormat,
            Fitq2DraftAdmission, Fitq2ExternalDraftBank, Fitq2LiveRtxSample, Fitq2LiveSamples,
            Fitq2LiveSparkSample, ProgramBankVerification, Qwen4Fitq2Catalog,
            Qwen4Fitq2MemoryTable, Qwen4Fitq2StagingPlan, Qwen4Fitq2Topology,
        },
        Qwen4Config,
    },
    placement::families::qwen4::{
        host::{units_of, HostMemory, QwenHost},
        moe_plan::{draft_head_rows, MoeDrafter, MountMode},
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
/// checkpoint catalog + topology, whose decode is not resolved yet (`resolve_decode`).
pub fn validate_qwen4_fitq2_cli_and_catalog(
    args: &EngineArgs,
    cfg: &Qwen4Config,
    view: &CheckpointView,
    mount_mode: MountMode,
) -> Result<(Qwen4Fitq2Catalog, Qwen4Fitq2Topology)> {
    validate_execution(args, cfg, view, mount_mode, false)
}

/// Validate the native MTP request before program resolution and again at live
/// startup. Only private qualification sets `native_mtp` in either phase.
pub(super) fn validate_execution(
    args: &EngineArgs,
    cfg: &Qwen4Config,
    view: &CheckpointView,
    mount_mode: MountMode,
    native_mtp: bool,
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
    check_draft_target(cfg.architecture, args)?;
    ensure!(
        !(args.draft.is_some() && native_mtp),
        "Qwen4 MoE native FITQ 2.0 cannot combine external --draft (DFlash2) with native MTP"
    );
    if native_mtp {
        ensure!((1..engine::DECODE_ROWS).contains(&args.mtp) && args.kv_format.bms_layout().is_none(),
            "Qwen4 FITQ MTP requires a positive draft depth below decode capacity and non-BMS KV");
    } else {
        ensure!(
            args.mtp == 0,
            "Qwen4 MoE native FITQ 2.0 checkpoints leave stored MTP weights inactive; set SPECULATOR=dflash2 or off"
        );
    }
    if let Some(parsed) = args.resolve_drafter()? {
        MoeDrafter::check_tap_successors(cfg, parsed.config())?;
        let sequences = u32::try_from(args.slots.max(1))
            .context("Qwen4 MoE FITQ 2.0 DFlash2 sequence count overflow")?;
        draft_head_rows(parsed.config().block, sequences)?;
    }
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
        "Qwen4 MoE FITQ 2.0 uses native dense codes for each projection. Disable --fp8-decode / --mtp-fp8-head"
    );
    let requested_attn = attention::parse(&args.attention_placement).map_err(anyhow::Error::msg)?;
    ensure!(
        requested_attn.is_none() || requested_attn == Some(AttentionPlacement::Layers),
        "Qwen4 MoE native FITQ 2.0 supports whole-layer attention only (ATTENTION_PLACEMENT=auto or layers; ATTENTION_PLACEMENT=heads does not support native FITQ 2.0)"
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
        "Qwen4 MoE FITQ 2.0 requires --peers (1 to 8 Spark ranks) or --local-experts"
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
    let swap = args.expert_swap_options()?;
    validate_qwen4_expert_swap(
        &catalog,
        &topology,
        None,
        args.draft.is_some() || native_mtp || args.mtp > 0,
        &swap,
    )?;
    Ok((catalog, topology))
}

/// Fail-closed pure-CPU preflight validation and **arena/weight-and-workspace lower-bound
/// estimate** for Qwen4 MoE native FITQ 2.0: validates `CORE_VIEW`, checkpoint catalog,
/// Spark/RTX topology (`1/2/4/8` Sparks, `1/2` RTX), `PROGRAMS.json` compact-core + dense
/// `fq6` (`fitq_abi=1`) + EXL3 program bank keys, `#31367` + `a8_block_size` prefill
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
    let external_draft = req.args.resolve_drafter()?;
    let sequences = req.args.slots.max(1);
    let external_bank = external_draft.as_deref().map(|parsed| Fitq2ExternalDraftBank {
        parsed,
        sequences,
    });
    let (topology, bank, _) = resolve_decode(
        &catalog,
        &topology,
        &req.args.manifest,
        req.args.fitq_decode,
        req.args.fitq_prefill,
        req.spark_reply,
        req.rank_sms,
        external_bank,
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
    if let Some(parsed) = external_draft.as_deref() {
        let sms0 = req.rank_sms.first().copied().unwrap_or(188);
        let drafter = MoeDrafter::new(
            &catalog.geometry,
            parsed,
            sequences,
            sequences,
            u64::try_from(sms0)?,
            req.args.draft_kv_cache,
        )?;
        let draft_head_bytes = bank
            .core_charges
            .draft_requests()?
            .into_iter()
            .try_fold(0u64, |sum, (_, b)| {
                sum.checked_add(b)
                    .context("Qwen4 MoE FITQ 2.0 draft head lower-bound overflow")
            })?;
        let rtx0_need = memory.rtx_ranks[0]
            .weight_and_workspace_lower_bound_bytes()
            .checked_add(drafter.bytes())
            .and_then(|v| v.checked_add(draft_head_bytes))
            .context("Qwen4 MoE FITQ 2.0 rank 0 DFlash2 lower-bound overflow")?;
        ensure!(
            rtx0_need <= req.rtx_budgets[0],
            "Qwen4 MoE FITQ 2.0 RTX rank 0 weight-and-workspace + external DFlash2 lower-bound \
             estimate requires {rtx0_need} bytes (DFlash2 {} + draft head {draft_head_bytes}) \
             > budget {} bytes",
            drafter.bytes(),
            req.rtx_budgets[0]
        );
    }
    Ok(ValidatedFitq2PreflightEstimate {
        catalog,
        topology,
        bank,
        memory,
    })
}

/// Validated native FITQ 2.0 checkpoint state held on [`super::Opened`], with ZERO
/// legacy `Exl3Catalog` dependency and verified Option-C / `fitq_abi == 1` bank.
#[derive(Debug, Clone)]
pub struct OpenedFitq2 {
    pub view: CheckpointView,
    pub catalog: Qwen4Fitq2Catalog,
    pub topology: Qwen4Fitq2Topology,
    pub bank: ProgramBankVerification,
    pub staging: Qwen4Fitq2StagingPlan,
    pub spark_reply: SparkReplyFormat,
}

/// Bind each live package to the exact two workspace requests and packed arena admitted
/// for this rank. An equal total cannot compensate for a change in either allocation.
pub(super) fn preflight_admitted_rtx(
    fitq2: &OpenedFitq2,
    table: &Qwen4Fitq2MemoryTable,
    manifest: &Path,
    device_ids: &[i32],
) -> Result<Vec<RtxRoutedPreflight>> {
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
) -> Result<Vec<RtxRoutedPreflight>> {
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

    let policy = topology.routed_programs(catalog.routed, bank.resolved_prefill.rtx_routed);
    let pkg_root = package_root_beside(manifest_path, &catalog.package_name())?;

    let mut out = Vec::with_capacity(topology.rtx_ranks);
    for rank in 0..topology.rtx_ranks {
        let part = topology.rtx_partition(&catalog.geometry, rank)?;
        let rank_layers = &staging.rtx_routed[rank];
        ensure!(
            rank_layers.len() == topology.onboard_layers,
            "Qwen4 FITQ 2.0 RTX rank {rank} routed layer count ({}) != onboard_layers ({})",
            rank_layers.len(),
            topology.onboard_layers
        );
        out.push(RtxRoutedPreflight::check(
            view,
            ExpertGeometry::QWEN4_MOE,
            [rank, topology.rtx_ranks],
            device_ids[rank],
            pkg_root.join(&part.layout_name),
            topology.bound_rows(),
            policy,
            bank.tile_order,
            rank_layers,
            rtx_routed_budgets[rank],
        )?);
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
/// `fitq2_routed_layout`, `fitq_abi == 1`, and exact SM121 `execution_owners`.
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
    // Both workspace paths and the worker seal take the same programs.
    let spark_programs = topology.spark_programs(spark_prefill);
    let part0 = topology.spark_partition(&catalog.geometry, 0)?;
    let ep_world = part0.ep_world;
    let tp_world = part0.tp_world;
    let world = topology.spark_ranks;
    ensure!(
        ep_world * tp_world == world,
        "Qwen4 FITQ 2.0 Spark partition ep={ep_world} x tp={tp_world} != {world}"
    );

    let geometry = ExpertGeometry::QWEN4_MOE;
    let model = super::admission::moe_exl3_spark_model(
        &topology.spark_exports()?,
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
        let expected_experts = cuteafd_core::tp_units::fitq_ep_group_size(
            catalog.geometry.experts,
            ep_world,
            expected_ep,
        )
        .map_err(|_| anyhow::anyhow!(
            "invalid Qwen4 FITQ 2.0 EP group {expected_ep}/{ep_world}"
        ))?;
        let part = topology.spark_partition(&catalog.geometry, global_rank)?;
        ensure!(
            part.ep_world == ep_world
                && part.tp_world == tp_world
                && part.ep_rank == expected_ep
                && part.tp_rank == expected_tp
                && part.expert_count == expected_experts
                && part.compiled_experts == part0.compiled_experts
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
                spark_programs,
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
            spark_programs,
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
            spark_programs,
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

/// Resolve target and optional native MTP programs together via [`resolve_decode_and`].
/// Log the decode used for verification and why any automatic choice fell back to exact.
fn resolve_launch_decode(
    args: &EngineArgs,
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    spark_reply: SparkReplyFormat,
    rank_sms: &[usize],
    external_bank: Option<Fitq2ExternalDraftBank<'_>>,
    native: Option<(&CheckpointView, MtpNativeFormat)>,
) -> Result<(Qwen4Fitq2Topology, ProgramBankVerification, Option<MtpNative>)> {
    let ((topology, bank, draft), why_exact) = resolve_decode_and_swap(
        catalog, topology, &args.manifest, args.fitq_decode, args.fitq_prefill,
        spark_reply, rank_sms, external_bank, args.expert_swap_boundary.is_enabled(),
        |topology, bank, sms| native.map(|(view, format)| {
            let (plan, workspace) = bind_mtp_programs(
                view, format, args.device, &args.manifest, topology, bank, sms,
            )?;
            let execution = DraftExecution::plan(view, &plan, &args.manifest, topology.bound_rows(), topology.decode)?;
            ensure!(execution.workspace() == workspace, "FITQ MTP TP1 workspace differs from admission");
            Ok(plan)
        }).transpose(),
    )?;
    tracing::info!(requested = %args.fitq_decode, decode = %topology.decode, why_exact = why_exact.as_deref(), "EXL3 decode");
    Ok((topology, bank, draft))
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
    Ok(prepare_execution(args, cfg, view, mount_mode, rank_sms, None)?.0)
}

pub(super) fn prepare_execution(
    args: &EngineArgs,
    cfg: &Qwen4Config,
    view: CheckpointView,
    mount_mode: MountMode,
    rank_sms: &[usize],
    native: Option<MtpNativeFormat>,
) -> Result<(OpenedFitq2, Option<MtpNative>)> {
    let (catalog, topology) = validate_execution(args, cfg, &view, mount_mode, native.is_some())?;
    let spark_reply = SparkReplyFormat::resolve(
        cuteafd_core::spark_reply::requested().prefill,
        false,
    );
    let external_draft = args.resolve_drafter()?;
    let sequences = args.slots.max(1);
    let external_bank = external_draft.as_deref().map(|parsed| Fitq2ExternalDraftBank {
        parsed,
        sequences,
    });
    let (topology, bank, draft) = resolve_launch_decode(
        args, &catalog, &topology, spark_reply, rank_sms, external_bank, native.map(|format| (&view, format)))?;
    if args.expert_swap_boundary.is_enabled() {
        let swap = args.expert_swap_options()?;
        validate_qwen4_expert_swap(
            &catalog,
            &topology,
            Some(bank.tile_order),
            args.draft.is_some() || native.is_some() || args.mtp > 0,
            &swap,
        )?;
    }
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

    Ok((OpenedFitq2 {
        view,
        catalog,
        topology,
        bank,
        staging,
        spark_reply,
    }, draft))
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

/// A sidecar-only Spark has no expert process to serve the tower.
pub(super) fn check_tower_home(args: &EngineArgs, topology: &Qwen4Fitq2Topology) -> Result<()> {
    let on = args.serving_encoder.as_ref().is_some_and(|encoder| encoder.vision_on());
    if let Some(encoder) = &args.serving_encoder {
        let workers = if topology.has_spark_layers() { topology.spark_ranks } else { 0 };
        cuteafd_loader_qwen4::placement::families::qwen4::encoder::validate_tower_home(
            encoder, topology.rtx_ranks, workers,
        )?;
    }
    ensure!(args.planner_media_weights.is_none() && (on || args.planner_media_cache_bytes == 0),
        "Qwen4 MoE media weights/cache require a planned serving_encoder");
    Ok(())
}

/// Host memory the tower's own push takes: nothing without a tower on a card or for a mounted snapshot.
fn tower_push_bytes(args: &EngineArgs, cfg: &Qwen4Config) -> Result<u64> {
    use crate::shared::experts::rtx::push::{alone_host_bytes, PushPolicy};
    let Some(EncoderKind::Rtx { gpu }) = args.serving_encoder.as_ref().map(|encoder| &encoder.kind) else { return Ok(0) };
    if PushPolicy::for_snapshot(&args.snapshot)? == PushPolicy::Mount { return Ok(0); }
    let home = cuteafd_loader_plan::plan::MediaMode::Rtx(Some(*gpu));
    let (spec, _) = super::media::validated_tower_spec(&args.snapshot, cfg.architecture, home)?
        .context("the planned vision tower is not in the package")?;
    alone_host_bytes(1 + usize::from(args.split_device.is_some()), spec.push_host_staging()?)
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
    draft: Option<Fitq2DraftAdmission<'_>>,
) -> Result<(cuteafd_core::memory_layout::MemoryLayout, Option<EncoderPlacement>)> {
    let (layout, encoder, _) = admit_fitq2_live_memory_with_swap(
        args,
        live_fitq2,
        table,
        rtx_samples,
        spark_samples,
        draft,
    )?;
    Ok((layout, encoder))
}

/// Variant of [`admit_fitq2_live_memory`] that also returns the admitted `#1576` partial/online
/// expert cache contract when `EXPERT_SWAP_BOUNDARY=static|on` fits partial experts on GPU 0.
pub fn admit_fitq2_live_memory_with_swap(
    args: &EngineArgs,
    live_fitq2: &OpenedFitq2,
    table: &Qwen4Fitq2MemoryTable,
    rtx_samples: &[Fitq2LiveRtxSample],
    spark_samples: Option<&[Fitq2LiveSparkSample]>,
    draft: Option<Fitq2DraftAdmission<'_>>,
) -> Result<(
    cuteafd_core::memory_layout::MemoryLayout,
    Option<EncoderPlacement>,
    Option<Fitq2PartialCacheAdmission>,
)> {
    let (total, available) = host_memory_before_process()?;
    admit_fitq2_live_memory_with_host_memory_and_swap(
        args,
        live_fitq2,
        table,
        rtx_samples,
        spark_samples,
        HostMemory { total, available },
        draft,
    )
}

/// Deterministic variant of [`admit_fitq2_live_memory`] taking an explicit pre-allocation
/// coordinator [`HostMemory`] sample instead of querying live `/proc/meminfo`.
pub fn admit_fitq2_live_memory_with_host_memory(
    args: &EngineArgs,
    live_fitq2: &OpenedFitq2,
    table: &Qwen4Fitq2MemoryTable,
    rtx_samples: &[Fitq2LiveRtxSample],
    spark_samples: Option<&[Fitq2LiveSparkSample]>,
    host_memory: HostMemory,
    draft: Option<Fitq2DraftAdmission<'_>>,
) -> Result<(cuteafd_core::memory_layout::MemoryLayout, Option<EncoderPlacement>)> {
    let (layout, encoder, _) = admit_fitq2_live_memory_with_host_memory_and_swap(
        args,
        live_fitq2,
        table,
        rtx_samples,
        spark_samples,
        host_memory,
        draft,
    )?;
    Ok((layout, encoder))
}

/// Deterministic variant of [`admit_fitq2_live_memory_with_swap`] taking an explicit
/// pre-allocation coordinator [`HostMemory`] sample instead of querying live `/proc/meminfo`.
pub fn admit_fitq2_live_memory_with_host_memory_and_swap(
    args: &EngineArgs,
    live_fitq2: &OpenedFitq2,
    table: &Qwen4Fitq2MemoryTable,
    rtx_samples: &[Fitq2LiveRtxSample],
    spark_samples: Option<&[Fitq2LiveSparkSample]>,
    host_memory: HostMemory,
    draft: Option<Fitq2DraftAdmission<'_>>,
) -> Result<(
    cuteafd_core::memory_layout::MemoryLayout,
    Option<EncoderPlacement>,
    Option<Fitq2PartialCacheAdmission>,
)> {
    ensure!(
        !(args.draft.is_some() && args.mtp > 0),
        "Qwen4 MoE native FITQ 2.0 cannot combine external --draft (DFlash2) with native MTP"
    );
    ensure!(
        args.draft.is_some() == matches!(draft, Some(Fitq2DraftAdmission::ExternalDflash(_))),
        "Qwen4 MoE native FITQ 2.0 live memory admission requires matching external DFlash2 draft"
    );
    ensure!(
        rtx_samples.len() == live_fitq2.topology.rtx_ranks,
        "Qwen4 FITQ 2.0 live RTX sample count ({}) != topology.rtx_ranks ({})",
        rtx_samples.len(),
        live_fitq2.topology.rtx_ranks
    );
    let swap = args.expert_swap_options()?;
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
    let concurrency = args
        .planner_host_prefix
        .as_ref()
        .map_or(args.slots.max(1) as u64, |(_, lanes)| (*lanes).max(1) as u64);
    let mut layout_opts = cuteafd_loader_plan::plan::layout::LayoutOptions {
        rtx_bytes,
        spark_rank_bytes,
        prefill_rows: live_fitq2.topology.prefill_rows as u64,
        prefill_unit_rows: Some(live_fitq2.topology.prefill_rows as u64),
        prefill_waves: live_fitq2.topology.prefill_waves as u64,
        decode_rows: u32::try_from(live_fitq2.topology.decode_rows)?,
        fitq_prefill: args.fitq_prefill,
        pool_tokens: (args.pool_tokens > 0).then_some(args.pool_tokens as u64),
        context_tokens: args.max_context as u64,
        concurrency,
        state_slots: Some(args.slots.max(1) as u64),
        decode_graphs: args.decode_graphs,
        qwen_kv: args.kv_format,
        kv_tier: args.kv_tier_mode().into_plan_mode(),
        draft_kv_cache: args.draft_kv_cache,
        qwen4_moe_drafter_snapshot: args.draft.clone(),
        prefix_draft: if args.mark_ring_bytes > 0 { cuteafd_core::prefix::PrefixDraft::On } else { cuteafd_core::prefix::PrefixDraft::Off },
        prefix_min_tokens: args
            .planner_host_prefix
            .as_ref()
            .map(|(prefix, _)| prefix.prefix_cache_min_tokens as u64),
        host_cache_bytes,
        host_memory: Some((host_memory.total, host_memory.available)),
        workspace_manifest: Some(args.manifest.clone()),
        expert_swap_boundary: args.expert_swap_boundary,
        ..Default::default()
    };
    if let Some(rule) = args.planner_mark_rule {
        layout_opts.mimo_prefix_entries = rule.entries as u64;
        layout_opts.mimo_prefix_mark_bytes = rule.budget_bytes;
    } else if let Some((prefix, _)) = &args.planner_host_prefix {
        layout_opts.mimo_prefix_entries = prefix.prefix_cache_entries as u64;
    } else {
        // Golden and direct engine runs never construct serve::prefix_cache.
        // LayoutOptions defaults would reserve an unallocated device mark arena.
        layout_opts.mimo_prefix_entries = 0;
    }
    let solve = |encoder: Option<&EncoderPlacement>| solve_fitq2_memory_layout_with_swap(
        &live_fitq2.view,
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
        draft,
        encoder,
        &swap,
    );
    let (encoder, (memory_layout, fits, hints), partial_expert_cache) =
        if let Some((mode, _)) = args.fitq2_vision {
            let (mut homes, text) = tower_homes(
                &live_fitq2.view,
                live_fitq2.catalog.geometry.hidden,
                mode,
                &layout_opts,
                table,
            )
            .with_context(|| format!("VISION={mode}"))?;
            // Direct starts have no remote encoder handshake. A launcher-selected
            // Spark tower already has a fixed placement in serving_encoder.
            homes.retain(|home| matches!(home.kind, EncoderKind::Rtx { .. }));
            let caches = std::cell::RefCell::new(Vec::<(
                EncoderKind,
                Option<Fitq2PartialCacheAdmission>,
            )>::new());
            let (home, solved) = place_tower(homes, text, mode, |home| {
                let admitted = solve(Some(home))?;
                caches
                    .borrow_mut()
                    .push((home.kind.clone(), admitted.partial_expert_cache));
                Ok((admitted.memory_layout, admitted.fits, admitted.hints))
            })?;
            let chosen_cache = caches
                .into_inner()
                .into_iter()
                .rev()
                .find(|(kind, _)| *kind == home.kind)
                .and_then(|(_, cache)| cache);
            tracing::info!(?mode, home = ?home.kind, reason = %home.reason, "Qwen4 FITQ vision placement");
            for hint in solved.2.iter().filter(|_| solved.1 && !home.vision_on()) {
                tracing::warn!("{} {}", hint.what, hint.how);
            }
            (home.vision_on().then_some(home), solved, chosen_cache)
        } else {
            let admitted = solve(args.serving_encoder.as_ref())?;
            (
                args.serving_encoder.clone(),
                (admitted.memory_layout, admitted.fits, admitted.hints),
                admitted.partial_expert_cache,
            )
        };
    if !fits {
        let mut reasons: Vec<String> = hints.into_iter().map(|h| h.what).collect();
        // Only the plan falls back to 16 bits for memory; this start has bound its programs.
        if live_fitq2.topology.decode.int8() {
            reasons.push(format!("int8 decode holds a few MiB of scratch on each card, which {}=exact leaves free", fitq_decode::KEY));
        }
        anyhow::bail!(
            "Qwen4 MoE native FITQ 2.0 admission refused launch: {}",
            reasons.join("; ")
        );
    }
    Ok((memory_layout, encoder, partial_expert_cache))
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

/// Dense trellis staging finishes before exact operands open their mapped readers.
/// The reader releases all windows before the routed bank begins staging.
pub(super) fn draft_load_staging(
    plan: &cuteafd_loader_qwen4::families::qwen4::fitq2::MtpNative,
) -> Result<cuteafd_loader_placement::placement::planner::Sequential> {
    use cuteafd_loader_placement::placement::planner::Sequential;
    let members = plan.staging_bytes()?.into_iter().filter(|(_, bytes)| *bytes > 0).map(|(name, bytes)| {
        Allocation::buffer(
            format!("qwen.host.fitq2.mtp.{name}"),
            Location::HOST,
            bytes,
            Lifetime { first: Phase::DraftLoad, last: Phase::DraftLoad },
            Category::Staging,
            "staging/fitq2-draft",
        )
    }).collect();
    Ok(Sequential { id: "qwen.host.fitq2.mtp".into(), members })
}

/// Mutually exclusive drafter input for Qwen4 MoE native FITQ 2.0 coordinator host admission.
#[derive(Clone, Copy)]
pub enum Fitq2HostDraft<'a> {
    ExternalDflash(&'a MoeDrafter),
    NativeMtp(&'a DraftExecution<'a>),
}

/// Sample live coordinator host memory before allocations and enforce the complete Qwen4 MoE
/// native FITQ 2.0 host contract across all lifecycle phases.
#[allow(clippy::too_many_arguments)]
pub fn admit_fitq2_host_memory(
    args: &EngineArgs,
    cfg: &Qwen4Config,
    checkpoint: &Checkpoint,
    live_fitq2: &OpenedFitq2,
    pool_tokens: usize,
    max_context: usize,
    draft: Option<Fitq2HostDraft<'_>>,
    push: Option<&super::fitq2_weights::dense_push::StartupPush<'_>>,
) -> Result<Fitq2AdmittedHost> {
    admit_fitq2_host_memory_with_swap(
        args,
        cfg,
        checkpoint,
        live_fitq2,
        pool_tokens,
        max_context,
        draft,
        push,
        None,
        None,
    )
}

/// Variant of [`admit_fitq2_host_memory`] that also charges `#1576` partial/online expert cache
/// pinned host owners (`spark/masked-route-staging`, `experts/lane-meta-stage`, `experts/pull-words`)
/// and partial-layer transient load staging when `partial_cache` is `Some`.
#[allow(clippy::too_many_arguments)]
pub fn admit_fitq2_host_memory_with_swap(
    args: &EngineArgs,
    cfg: &Qwen4Config,
    checkpoint: &Checkpoint,
    live_fitq2: &OpenedFitq2,
    pool_tokens: usize,
    max_context: usize,
    draft: Option<Fitq2HostDraft<'_>>,
    push: Option<&super::fitq2_weights::dense_push::StartupPush<'_>>,
    partial_cache: Option<&Fitq2PartialCacheAdmission>,
    spark_kv_units: Option<u64>,
) -> Result<Fitq2AdmittedHost> {
    let (total, available) = host_memory_before_process()?;
    assess_fitq2_host(
        args,
        cfg,
        checkpoint,
        live_fitq2,
        pool_tokens,
        max_context,
        HostMemory { total, available },
        draft,
        push,
        partial_cache,
        spark_kv_units,
    )
}

/// Deterministic coordinator host admission for Qwen4 MoE native FITQ 2.0 over a supplied
/// pre-allocation [`HostMemory`] sample. Charges every honest FITQ 2.0 host owner (mapped
/// PLE staging/worker/row-cache, table read reactor, per-owner prefill/decode retained
/// uploads, pinned and FP32 scoring logits, optional host prefix cache quota, Spark
/// transport rings/egress/intake, optional external DFlash2 prefetch/landing/upload owners,
/// and `#1061` transient load staging) through the shared phase-aware [`assess`] solver
/// before any GPU/host allocation runs.
#[allow(clippy::too_many_arguments)]
pub fn admit_fitq2_host_memory_with_sample(
    args: &EngineArgs,
    cfg: &Qwen4Config,
    checkpoint: &Checkpoint,
    live_fitq2: &OpenedFitq2,
    pool_tokens: usize,
    max_context: usize,
    memory: HostMemory,
    draft: Option<Fitq2HostDraft<'_>>,
) -> Result<Fitq2AdmittedHost> {
    assess_fitq2_host(
        args,
        cfg,
        checkpoint,
        live_fitq2,
        pool_tokens,
        max_context,
        memory,
        draft,
        None,
        None,
        None,
    )
}

/// Deterministic variant of [`admit_fitq2_host_memory_with_swap`] over a supplied pre-allocation
/// [`HostMemory`] sample.
#[allow(clippy::too_many_arguments)]
pub fn admit_fitq2_host_memory_with_sample_and_swap(
    args: &EngineArgs,
    cfg: &Qwen4Config,
    checkpoint: &Checkpoint,
    live_fitq2: &OpenedFitq2,
    pool_tokens: usize,
    max_context: usize,
    memory: HostMemory,
    draft: Option<Fitq2HostDraft<'_>>,
    partial_cache: Option<&Fitq2PartialCacheAdmission>,
) -> Result<Fitq2AdmittedHost> {
    assess_fitq2_host(
        args,
        cfg,
        checkpoint,
        live_fitq2,
        pool_tokens,
        max_context,
        memory,
        draft,
        None,
        partial_cache,
        None,
    )
}

/// Deterministic variant of [`admit_fitq2_host_memory_with_swap`] over a supplied pre-allocation
/// [`HostMemory`] sample and finalized `#1519` Spark KV-tier capacity units.
#[allow(clippy::too_many_arguments)]
pub fn admit_fitq2_host_memory_with_sample_and_spark_units(
    args: &EngineArgs,
    cfg: &Qwen4Config,
    checkpoint: &Checkpoint,
    live_fitq2: &OpenedFitq2,
    pool_tokens: usize,
    max_context: usize,
    memory: HostMemory,
    draft: Option<Fitq2HostDraft<'_>>,
    partial_cache: Option<&Fitq2PartialCacheAdmission>,
    spark_kv_units: Option<u64>,
) -> Result<Fitq2AdmittedHost> {
    assess_fitq2_host(
        args,
        cfg,
        checkpoint,
        live_fitq2,
        pool_tokens,
        max_context,
        memory,
        draft,
        None,
        partial_cache,
        spark_kv_units,
    )
}

#[allow(clippy::too_many_arguments)]
fn assess_fitq2_host(
    args: &EngineArgs,
    cfg: &Qwen4Config,
    checkpoint: &Checkpoint,
    live_fitq2: &OpenedFitq2,
    pool_tokens: usize,
    max_context: usize,
    memory: HostMemory,
    draft: Option<Fitq2HostDraft<'_>>,
    push: Option<&super::fitq2_weights::dense_push::StartupPush<'_>>,
    partial_cache: Option<&Fitq2PartialCacheAdmission>,
    spark_kv_units: Option<u64>,
) -> Result<Fitq2AdmittedHost> {
    let native_mtp = match draft {
        Some(Fitq2HostDraft::NativeMtp(mtp)) => Some(mtp),
        _ => None,
    };
    let external_dflash = match draft {
        Some(Fitq2HostDraft::ExternalDflash(dflash)) => Some(dflash),
        _ => None,
    };
    ensure!(
        cfg.architecture == Qwen4Architecture::Moe,
        "admit_fitq2_host_memory requires Qwen4Architecture::Moe"
    );
    ensure!(
        !(args.draft.is_some() && (args.mtp > 0 || native_mtp.is_some())),
        "Qwen4 MoE native FITQ 2.0 cannot combine external --draft (DFlash2) with native MTP"
    );
    ensure!(
        (args.mtp > 0) == native_mtp.is_some(),
        "Qwen4 MoE native FITQ 2.0 requires a draft for MTP host admission"
    );
    ensure!(
        args.draft.is_some() == external_dflash.is_some(),
        "Qwen4 MoE native FITQ 2.0 host admission requires matching external DFlash2 draft"
    );
    check_tower_home(args, &live_fitq2.topology)?;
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
    let ple_info = fitq2_ple_table_info_from_checkpoint(checkpoint, cfg)?;
    let mapped_placement = ple_info.map(|(_, table_bytes)| {
        let mut placement = MappedPlacement::resolve(1, 0, 0, 0, 0).admit_tables(table_bytes);
        placement.reason = "Qwen4 MoE PLE is mapped".into();
        placement
    });

    let (host_cache_bytes, prefix_entries, concurrency) = match &args.planner_host_prefix {
        Some((prefix, concurrency))
            if prefix.prefix_cache_entries != 0 && prefix.host_cache_bytes.enabled() =>
        {
            let explicit = match prefix.host_cache_bytes {
                HostBudget::Bytes(bytes) => Some(bytes),
                HostBudget::Auto => None,
            };
            (
                explicit,
                u64::try_from(prefix.prefix_cache_entries)?,
                u64::try_from(*concurrency)?,
            )
        }
        _ => (Some(0), 0, args.slots.max(1) as u64),
    };

    let mut host = build_fitq2_qwen_host(
        cfg,
        topology,
        memory,
        ple_info.map(|(row_bytes, _)| row_bytes),
        args.kv_format,
        host_cache_bytes,
        prefix_entries,
        u64::try_from(max_context)?,
        concurrency,
        native_mtp.is_some(),
        args.mark_ring_bytes,
    )?;
    if args.kv_tier_mode().is_enabled() && host.prefix_quota > 0 {
        if let Some((prefix, _)) = &args.planner_host_prefix {
            let allow_rotated_i4mr =
                cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::is_public_rht128_i4mr(
                    topology.rtx_ranks,
                    topology.spark_ranks,
                    args.kv_format,
                );
            let mut host_geom =
                cuteafd_loader_qwen4::placement::families::qwen4::host::prefix_geometry_for_moe_rht128(
                    cfg,
                    cfg.layers,
                    native_mtp.is_some(),
                    args.kv_format,
                    allow_rotated_i4mr,
                )
                .map_err(|e| anyhow::anyhow!("FITQ 2.0 KV_TIER host geometry: {e}"))?;
            host_geom.mark_bytes = host_geom
                .mark_bytes
                .checked_add(args.mark_ring_bytes)
                .context("FITQ 2.0 KV_TIER host mark overflow")?;
            let explicit_host_budget = matches!(prefix.host_cache_bytes, HostBudget::Bytes(_));
            let entries = prefix
                .mark_rule_with_host(usize::try_from(concurrency)?, true)
                .entries as u64;
            let plan_mode = args.kv_tier_mode().into_plan_mode();
            let resolved_spark_units = if plan_mode.uses_spark() {
                spark_kv_units.with_context(|| {
                    format!(
                        "Qwen4 MoE native FITQ 2.0 KV_TIER={} host admission requires finalized Spark KV-tier capacity units",
                        args.kv_tier_mode().label()
                    )
                })?
            } else {
                0
            };
            host.kv_tier_host = Some(cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                plan_mode,
                host.prefix_quota,
                explicit_host_budget,
                resolved_spark_units,
                host_geom,
                entries,
                Some(prefix.prefix_cache_min_tokens as u64),
            )?);
        }
    }
    host.loaded_media_cache = args.planner_media_cache_bytes;

    let pool_units = units_of(u64::try_from(pool_tokens)?).max(1);
    let mut host_budget = host.budget("qwen4_moe")?;
    // The prefix cache's headroom also holds the media cache, which is an owner of its own here (`loaded_media_cache`).
    let host_floor = args.planner_host_prefix.as_ref().map_or(
        reserve::DEFAULT_HOST_FLOOR,
        |(prefix, _)| prefix.host_cache_headroom_bytes.saturating_sub(args.planner_media_cache_bytes)
            .max(reserve::DEFAULT_HOST_FLOOR),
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
    // Mounted uploads are serial. Both push ranks receive concurrently. The tower's push ends before either.
    let partial_transient_peak = partial_cache
        .map(|cache| {
            cache
                .rtx_layers
                .iter()
                .map(|(_, layer)| layer.transient_expert_staging_bytes)
                .max()
                .unwrap_or(0)
        })
        .unwrap_or(0);
    let load_staging_peak_bytes = match push {
        Some(group) => group.staging_bytes()?,
        None => live_fitq2.staging.rtx_accounting.iter()
            .map(|a| a.peak_transient_staging_bytes).max().unwrap_or(0),
    }
    .max(partial_transient_peak)
    .max(tower_push_bytes(args, cfg)?);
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

    if let Some(cache) = partial_cache {
        let masked_delta = masked_spark_route_staging_delta(
            topology.bound_rows(),
            cfg.topk,
            cfg.hidden,
            topology.prefill_waves.max(1),
        )?;
        if masked_delta > 0 {
            facts.allocations.push(Allocation::buffer(
                "qwen.host.fitq2.spark_masked_staging",
                Location::PINNED,
                masked_delta,
                Lifetime {
                    first: Phase::Load,
                    last: Phase::Growth,
                },
                Category::Transport,
                "spark/masked-route-staging",
            ));
        }
        if let Some(online) = &cache.online {
            if online.sizing.lane_meta_stage_bytes > 0 {
                facts.allocations.push(Allocation::buffer(
                    "qwen.host.fitq2.expert_cache.lane_meta_stage",
                    Location::PINNED,
                    online.sizing.lane_meta_stage_bytes,
                    Lifetime {
                        first: Phase::Load,
                        last: Phase::Growth,
                    },
                    Category::Staging,
                    cuteafd_core::expert_cache::OWNER_LANE_META_STAGE,
                ));
            }
            if online.sizing.pull_words_bytes > 0 {
                facts.allocations.push(Allocation::buffer(
                    "qwen.host.fitq2.expert_cache.pull_words",
                    Location::PINNED,
                    online.sizing.pull_words_bytes,
                    Lifetime {
                        first: Phase::Load,
                        last: Phase::Growth,
                    },
                    Category::Transport,
                    cuteafd_core::expert_cache::OWNER_PULL_WORDS,
                ));
            }
        }
    }

    if let Some(draft) = native_mtp {
        facts.sequential.push(draft_load_staging(draft.native())?);
    }
    if let Some(drafter) = external_dflash {
        let draft_life = Lifetime {
            first: Phase::DraftLoad,
            last: Phase::Growth,
        };
        // Transient `dflash::prefetch` file buffer during `Phase::DraftLoad` (released on return).
        let prefetch_bytes = u64::try_from(drafter.arena.bytes())?;
        if prefetch_bytes > 0 {
            facts.allocations.push(Allocation::buffer(
                "qwen.host.fitq2.dflash2.prefetch",
                Location::HOST,
                prefetch_bytes,
                Lifetime {
                    first: Phase::DraftLoad,
                    last: Phase::DraftLoad,
                },
                Category::Staging,
                "staging/fitq2-dflash2-load",
            ));
        }
        if drafter.host_bytes() > 0 {
            facts.allocations.push(Allocation::buffer(
                "qwen.host.fitq2.dflash2.host",
                Location::HOST,
                drafter.host_bytes(),
                draft_life,
                Category::Drafter,
                "dflash2/host",
            ));
        }
        let pinned_bytes = drafter.pinned_requests().iter().try_fold(0u64, |sum, &b| {
            sum.checked_add(b)
                .context("Qwen4 MoE FITQ 2.0 DFlash2 pinned host bytes overflow")
        })?;
        if pinned_bytes > 0 {
            facts.allocations.push(Allocation::buffer(
                "qwen.host.fitq2.dflash2.pinned",
                Location::PINNED,
                pinned_bytes,
                draft_life,
                Category::Drafter,
                "dflash2/pinned",
            ));
        }
    }
    let assessment = assess(&facts, &[host_budget])?;
    if !assessment.over_budget.is_empty() {
        let details: Vec<String> = assessment
            .over_budget
            .iter()
            .map(ToString::to_string)
            .collect();
        let first = assessment
            .over_budget
            .into_iter()
            .next()
            .expect("non-empty over_budget");
        return Err(anyhow::Error::new(first).context(format!(
            "Qwen4 MoE native FITQ 2.0 coordinator host admission refused launch: {}",
            details.join("; ")
        )));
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
        prefix_quota_bytes = host.prefix_quota,
        load_staging_peak_bytes,
        ple_mapped = mapped_placement.is_some(),
        spark_transport_bytes = host.spark.iter().sum::<u64>(),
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
pub(super) mod tests {
    use super::*;
    use clap::Parser;
    use cuteafd_core::DType;
    use cuteafd_loader_io::formats::{
        exl3_storage::{FITQ_FQ2, FITQ_FQ3, FITQ_Q2K3P5, FITQ_Q3K2P5, FITQ_Q3K4P5},
        fitq2::{fixture::generate as generate_io_fitq2_fixture, A8Block, MANIFEST},
        mapped_table::table_reactor_workspace_bytes,
    };
    use crate::shared::experts::exl3::{execution::Exl3Execution, fitq2 as shared_exl3_fitq2};
    use cuteafd_loader_placement::plan::{fitq_decode::RoutedPrograms, fitq_prefill::Policy};
    use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
    use cuteafd_loader_placement::V41Exl3Layer;
    use cuteafd_loader_qwen4::{
        families::qwen4::fitq2::{
            test_fixture::{
                add_int8_decode_cores, add_int8_decode_programs, install_fitq2_program_bank, install_fitq2_slot_program_bank,
                write_qwen4_fitq2_snapshot, Qwen4Fitq2FixtureSpec,
            },
            verify_program_bank, Fitq2DraftMemory, QWEN4_FITQ2_3BPW_PAIR, QWEN4_FITQ2_3P25_PAIR,
            QWEN4_FITQ2_3P75_PAIR, QWEN4_FITQ2_4BPW_PAIR,
        },
        placement::families::qwen4::host::{
            mtp_pinned_logits_bytes, PleHost, QWEN4_ENGRAM_DECODE_LANES,
        },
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

    #[test]
    fn fitq2_mtp_preflight_binds_tp1_draft_before_cuda_for_tp2_target() -> Result<()> {
        use cuteafd_loader_qwen4::families::qwen4::fitq2::{
            package_name,
            test_fixture::{add_int8_decode_experts, write_qwen4_fitq2_snapshot_with_mtp, MtpFixtureCore},
        };
        let snapshot = tempfile::tempdir()?;
        let kit = tempfile::tempdir()?;
        // The target's codes are of class M, the draft's of class X.
        let (target, draft) = (SlotClass::M, SlotClass::X);
        write_qwen4_fitq2_snapshot_with_mtp(
            snapshot.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
            Some((MtpFixtureCore::FitqWithBf16Feedback, &QWEN4_FITQ2_4BPW_PAIR)),
        )?;
        install_fitq2_program_bank(kit.path(), draft, true, false, 1, true)?;
        let manifest = install_fitq2_program_bank(kit.path(), target, true, false, 1, true)?;
        let cfg = Qwen4Config::read(snapshot.path())?;
        let view = CheckpointView::select(snapshot.path(), CoreView::Original)?;
        let args = |decode| make_args(snapshot.path(), &manifest, &[
            "--local-experts", "--split-device", "1", "--mtp", "2", "--exl3-decode", decode,
        ]);
        let native = Some(MtpNativeFormat::Fitq);
        let prepare = |decode| prepare_execution(
            &args(decode)?, &cfg, view.clone(), MountMode::DirectMount, &[], native,
        );

        // Empty SM inventory is the real pre-CUDA entry. Both banks must agree
        // on the retry to exact, then on INT8 when both exports are installed.
        let (exact, plan) = prepare("auto")?;
        assert_eq!(exact.topology.rtx_ranks, 2);
        assert_eq!(exact.topology.decode, fitq_decode::Decode::EXACT);
        assert_eq!(plan.context("missing TP1 draft")?.programs.class, draft);
        add_int8_decode_programs(&manifest, target)?;
        add_int8_decode_experts(&manifest, draft)?;
        let (int8, _) = prepare("auto")?;
        assert_eq!(int8.topology.decode.to_string(), "int8");

        // Break only the draft. open_for must reject the partial build before
        // reaching make_args' nonexistent native library or touching CUDA.
        let missing = format!("exl3/{}/rtx-tp1/m1-a8-decode/v41_exl3.json", package_name(draft.menu()));
        fs::remove_file(kit.path().join(&missing))?;
        for decode in ["auto", "int8"] {
            let err = super::super::open_for(&args(decode)?, native).err().context("accepted partial MTP kit")?;
            let message = format!("{err:#}");
            assert!(message.contains("missing FITQ MTP routed int8 decode program")
                && message.contains(&missing), "{decode}: {message}");
        }
        let (explicit, _) = prepare("exact")?;
        assert_eq!(explicit.bank, exact.bank);
        Ok(())
    }

    #[test]
    #[ignore = "requires a bundled FITQ checkpoint and installed SM120 program kit"]
    fn fitq2_mtp_preflight_real_snapshot() -> Result<()> {
        let root = PathBuf::from(std::env::var("CUTEAFD_QWEN4_FITQ_MTP_SNAPSHOT")?);
        let manifest = PathBuf::from(std::env::var("CUTEAFD_QWEN4_FITQ_MTP_MANIFEST")?);
        let cfg = Qwen4Config::read(&root)?;
        let view = CheckpointView::select(&root, CoreView::Original)?;
        let args = make_args(&root, &manifest, &[
            "--local-experts", "--slots", "16", "--mtp", "2", "--decode-rows", "64",
            "--prefill-rows", "2048", "--prefill-waves", "1", "--exl3-prefill", "exact",
            "--exl3-decode", "exact", "--gqa-kv-cache", "fp8",
        ])?;
        let mode = MountMode::DirectMount;
        let refusal = prepare_fitq2_execution_gate(&args, &cfg, view.clone(), mode, &[]).unwrap_err();
        assert!(refusal.to_string().contains("leave stored MTP weights inactive"));
        let (opened, draft) = prepare_execution(&args, &cfg, view, mode, &[], Some(MtpNativeFormat::Fitq))?;
        let draft = draft.context("missing admitted draft")?;
        let mut target = args.clone();
        target.mtp = 0;
        let base = prepare_fitq2_execution_gate(&target, &cfg, opened.view, mode, &[])?;
        assert_eq!(opened.bank.core_charges.ranks[0].body.len(),
            base.bank.core_charges.ranks[0].body.len() + draft.dense().len());
        Ok(())
    }

    // The target generator emits an intentionally incomplete inactive draft. Exercise
    // admission with the separately generated native draft used by the mount test.
    pub(crate) fn check_draft_admission(
        draft_view: &CheckpointView,
        plan: &cuteafd_loader_qwen4::families::qwen4::fitq2::MtpNative,
    ) -> Result<()> {
        use cuteafd_loader_qwen4::families::qwen4::fitq2::{fitq2_rtx_modeled_startup_bytes, test_fixture::install_dense_bank};
        let dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(dir.path(), &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR))?;
        let bank = tempfile::tempdir()?;
        if plan.programs.class != SlotClass::M {
            // The draft's own package, beside the target's.
            install_fitq2_slot_program_bank(bank.path(), plan.programs.class, plan.routed.tile_order)?;
        }
        let manifest = install_dense_bank(bank.path(), SlotClass::M, &["fq6", "plain8", "fq4", "fq0p75"],
            true, false, 1, true, plan.routed.tile_order)?;
        let mut args = make_args(dir.path(), &manifest, &["--local-experts", "--split-device", "1"])?;
        args.prefill_rows = 2048;
        args.pool_tokens = 32_768;
        args.max_context = args.pool_tokens;
        let cfg = plan.geometry();
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let mut live = prepare_fitq2_execution_gate(&args, cfg, view, MountMode::DirectMount, &[188, 188])?;
        let target_charges = live.bank.core_charges.clone();
        let admit = |bank: &mut ProgramBankVerification| {
            plan.admit_programs(bank, &live.topology, &[188, 188], &manifest)
        };
        let mut kit: serde_json::Value = serde_json::from_slice(&fs::read(&manifest)?)?;
        let rows = kit["programs"].as_array_mut().unwrap();
        let norm = rows.remove(rows.iter().position(|p| p["name"] == "qwen4moe_mtp_norm").unwrap());
        fs::write(&manifest, serde_json::to_vec(&kit)?)?;
        if plan.split_feedback() {
            assert!(admit(&mut live.bank).unwrap_err().to_string().contains("qwen4moe_mtp_norm"));
            let fp8 = cuteafd_loader_placement::plan::testing::qwen4_moe_fp8_programs(plan.fp8(), true);
            kit["families"]["native_attention"] = fp8["families"]["native_attention"].clone();
            let rows = kit["programs"].as_array_mut().unwrap();
            rows.extend(fp8["programs"].as_array().unwrap().iter().cloned());
            rows.push(norm);
            let mut incomplete = kit.clone();
            incomplete["programs"].as_array_mut().unwrap().retain(|p| {
                let name = p["name"].as_str().unwrap();
                !name.contains("mtp_fc") && !name.contains("n2048_k2048")
            });
            fs::write(&manifest, serde_json::to_vec(&incomplete)?)?;
            assert!(admit(&mut live.bank).is_err());
            assert_eq!(live.bank.core_charges, target_charges);
            fs::write(&manifest, serde_json::to_vec(&kit)?)?;
        }
        let programs = admit(&mut live.bank)?;
        assert_eq!(live.bank.core_charges.ranks[1], target_charges.ranks[1]);
        assert_eq!(live.bank.core_charges.ranks[0].body.len(),
            target_charges.ranks[0].body.len() + plan.dense().len());
        if plan.fp8().is_empty() && plan.dense().is_empty() {
            assert!(programs.is_empty());
            assert_eq!(live.bank.core_charges, target_charges);
        } else if !plan.dense().is_empty() {
            assert_eq!(programs.iter().any(|p| p.contains("mtp_fc")), plan.split_feedback());
            if plan.split_feedback() {
                assert_eq!(programs.iter().any(|p| p.ends_with("_a8")), live.bank.resolved_prefill.core.dense());
            }
        } else {
            assert!(programs.iter().any(|p| p.ends_with("_m64")));
            assert!(programs.iter().any(|p| p.ends_with("_m4096")));
            assert!(!programs.iter().any(|p| p.ends_with("_m128")));
            assert_eq!(live.bank.core_charges, target_charges);
        }
        let table = Qwen4Fitq2MemoryTable::build(
            &live.catalog, &live.topology, None, args.fitq_prefill, Some(&manifest), live.spark_reply,
        )?;
        let draft = DraftExecution::plan(draft_view, plan, &manifest, live.topology.bound_rows(), live.topology.decode)?;
        let workspace = plan.installed_workspace(&manifest, &live.topology)?;
        assert_eq!(workspace, draft.workspace(), "offline TP1 sizing must match runtime binding");
        let memory = Fitq2DraftMemory {
            plan, workspace,
            prefill_scratch: cuteafd_loader_qwen4::families::qwen4::qwen4_moe_step_scratch_from_manifest(
                &kit, false, live.topology.decode_rows, live.topology.prefill_rows,
                args.kv_format, None, true, false,
            )?,
        };
        let total = 96u64 << 30;
        let (ctx, code) = fitq2_rtx_modeled_startup_bytes(total, 2, 0);
        let free = total - ctx - code;
        let solve = |available, selected: Option<Fitq2DraftMemory<'_>>| {
            let sample = |bytes| Fitq2LiveRtxSample::with_startup_measurements(bytes, total, 0, code);
            admit_fitq2_live_memory(
                &args,
                &live,
                &table,
                &[sample(available), sample(free)],
                None,
                selected.map(Fitq2DraftAdmission::NativeMtp),
            )
        };
        let (target, _) = solve(free, None)?;
        let (combined, _) = solve(free, Some(memory))?;
        for layout in [&target, &combined] {
            assert!(layout.devices.iter().flat_map(|device| &device.items)
                .all(|item| item.group != "prefix mark arena"));
        }
        assert_eq!(combined.devices[1], target.devices[1]);
        let entry = &combined.devices[0];
        for (name, bytes) in [
            ("MTP core arena", plan.arena().bytes()),
            ("MTP routed arena", plan.expert_arena().bytes()),
            ("MTP routed workspace 0", memory.workspace.requests[0]),
            ("MTP routed workspace 1", memory.workspace.requests[1]),
            ("MTP deferred draft IDs", 64 * live.topology.decode_rows * 4),
            ("MTP KV record pool", args.pool_tokens / engine::UNIT_ROWS
                * (engine::UNIT_PAGES * args.kv_format.page_bytes(cfg.kv_heads, cfg.head_dim, engine::PAGE_ROWS) + 64 * 256)),
        ] {
            assert_eq!(entry.items.iter().filter(|i| i.group == name).map(|i| i.bytes).collect::<Vec<_>>(), [bytes as u64]);
        }
        // The target may use another package and a different GPU order. Only the
        // entry rank owns the draft, and the solver already priced both backing tails.
        use crate::shared::draft::report::{Kind as DraftKind, Placement as DraftPlacement, Rank as DraftRank};
        let report = |layout| crate::families::qwen4::admission::fitq2_drafter_report(
            &[1, 0], layout, Fitq2DraftAdmission::NativeMtp(memory), &live.bank.core_charges,
        );
        let whole = report(&combined)?;
        assert_eq!(whole.kind, DraftKind::Mtp);
        assert_eq!(whole.placement, Some(DraftPlacement::Whole));
        assert_eq!(whole.lead, Some(DraftRank::CudaRank(1)));
        assert_eq!(whole.ranks, [DraftRank::CudaRank(1)]);
        let expected = entry.items.iter().filter(|i| matches!(i.group.as_str(),
            "MTP core arena" | "MTP routed arena" | "MTP routed workspace 0" | "MTP routed workspace 1"
            | "MTP prefill workspace" | "MTP terminal streams" | "MTP stash" | "MTP index tails"
            | "MTP deferred draft IDs" | "MTP independent backing tails" | "MTP KV record pool"
            | "MTP prefill maps and KV backing tail"
        )).map(|i| i.bytes).sum::<u64>();
        assert_eq!(whole.arena_bytes, [expected]);
        assert!(report(&target).is_err());
        let mut misplaced = combined.clone();
        let core = entry.items.iter().find(|i| i.group == "MTP core arena").unwrap();
        misplaced.devices[1].items.push(core.clone());
        assert!(report(&misplaced).is_err());
        let required = entry.used_bytes() - ctx - code;
        solve(required, Some(memory))?;
        solve(required - 1, None)?;
        assert!(solve(required - 1, Some(memory)).is_err());
        let mut checkpoint = fitq2_exact_checkpoint(&live.view, cfg.layers)?;
        attach_ple_shards(&mut checkpoint, cfg.ple_layers[0], DType::F8E4M3, &[1024], 128);
        args.mtp = 3;
        let host = admit_fitq2_host_memory_with_sample(
            &args, cfg, &checkpoint, &live, args.pool_tokens, args.max_context,
            HostMemory { total: 256 << 30, available: 200 << 30 },
            Some(Fitq2HostDraft::NativeMtp(&draft)),
        )?;
        assert!(host.host.mtp_upload.is_some());
        assert_eq!(host.host.mtp_pinned_logits, mtp_pinned_logits_bytes(true, true, cfg.vocab_size as u64)?);
        let staging = draft_load_staging(plan)?;
        assert_eq!(staging.members.len(), 2 + usize::from(!plan.dense().is_empty()));
        assert!(staging.members.iter().all(|a| a.lifetime == Lifetime { first: Phase::DraftLoad, last: Phase::DraftLoad }));
        let reader = plan.mount_load()?;
        let read_bytes = reader.pinned_source + reader.full_row_cache + reader.pinned_tables;
        let dense_bytes = cuteafd_loader_placement::formats::fitq2::dense_batch_peak_transient_bytes(plan.dense())?;
        let routed_bytes = plan.routed.transient_expert_staging_bytes;
        for (name, expected) in [("dense", dense_bytes), ("reader", read_bytes), ("routed", routed_bytes)] {
            assert_eq!(staging.members.iter().find(|m| m.id == format!("qwen.host.fitq2.mtp.{name}"))
                .map(|m| m.bytes), (expected > 0).then_some(expected));
        }
        assert_eq!(staging.peak(), dense_bytes.max(read_bytes).max(routed_bytes));

        // This two-card target still has every TP2 program. Losing a single
        // draft capacity must refuse the independent TP1 workspace.
        let package = cuteafd_loader_qwen4::families::qwen4::fitq2::package_name(plan.programs.class.menu());
        let path = package_root_beside(&manifest, &package)?.join("rtx-tp1")
            .join(workspace.policy.export(1)).join("v41_exl3.json");
        fs::remove_file(&path)?;
        let err = plan.installed_workspace(&manifest, &live.topology).unwrap_err();
        assert!(format!("{err:#}").contains(&path.display().to_string()), "{err:#}");
        Ok(())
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
    fn qwen4_fitq2_startup_1_2_4_8_sparks_and_1_2_rtx_across_all_target_mixes() -> Result<()> {
        // Test all required Ask #333 mixes, flat half-steps, and fq2+fq3 (with Spark A8
        // shipped -> INT8 under auto, plus a no-Spark-A8 fallback check -> Exact under auto).
        let cases: &[(&str, Qwen4Fitq2FixtureSpec, SlotClass, bool, Policy)] = &[
            (
                "3bpw fq2p5+fq3p5",
                Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
                SlotClass::M,
                true,
                Policy::Int8, // #1194: gated experts auto -> Spark INT8 when shipped
            ),
            (
                "3bpw fq2p5+fq3p5 (no Spark A8 fallback)",
                Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
                SlotClass::M,
                false,
                Policy::Exact,
            ),
            (
                "4bpw fq3p5+fq4p5",
                Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_4BPW_PAIR),
                SlotClass::X,
                true,
                Policy::Int8,
            ),
            (
                "flat 3.5 fq3p5",
                Qwen4Fitq2FixtureSpec::for_flat(FITQ_Q2K3P5),
                SlotClass::M,
                true,
                Policy::Int8,
            ),
            (
                "3.25bpw fq3+fq3p5",
                Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3P25_PAIR),
                SlotClass::M,
                true,
                Policy::Int8,
            ),
            (
                "3.75bpw fq3p5+fq4",
                Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3P75_PAIR),
                SlotClass::X,
                true,
                Policy::Int8,
            ),
            (
                "fq2+fq3",
                Qwen4Fitq2FixtureSpec::for_pair([FITQ_FQ2, FITQ_FQ3]),
                SlotClass::M,
                true,
                Policy::Int8,
            ),
        ];

        for (label, spec, expected_class, spark_ship_a8, expected_spark_auto) in cases {
            let snap_dir = tempfile::tempdir()?;
            write_qwen4_fitq2_snapshot(snap_dir.path(), spec)?;
            let bank_dir = tempfile::tempdir()?;
            let manifest = install_fitq2_program_bank(
                bank_dir.path(),
                *expected_class,
                true,
                *spark_ship_a8,
                1,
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
                assert_eq!(validated.catalog.routed.class, *expected_class, "{label} {rtx}rtx");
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
                assert_eq!(validated.catalog.routed.class, *expected_class, "{label} {sparks}sparks");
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

    /// A server resolves `EXL3_DECODE` as its plan does ([`resolve_decode`]). A package it can't read is an error where
    /// int8 is asked for or automatic, and no concern of a launch that asks for 16 bits.
    #[test]
    fn the_server_resolves_auto_decode_by_the_check_of_its_plan() -> Result<()> {
        let snap = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(snap.path(), &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR))?;
        let kits = [tempfile::tempdir()?, tempfile::tempdir()?];
        let manifests = [&kits[0], &kits[1]].map(|kit|
            install_fitq2_program_bank(kit.path(), SlotClass::M, true, false, 1, true).unwrap());
        add_int8_decode_programs(&manifests[1], SlotClass::M)?;
        let peers = spark_peers(2);
        let (one, two, sparks) = (vec!["--local-experts"], vec!["--local-experts", "--split-device", "1"],
            vec!["--peers", peers.as_str()]);
        for (programs, layout, asked, runs) in [
            (1, &one, None, Some("int8")),
            (1, &two, None, Some("int8")),
            (1, &one, Some("auto"), Some("int8")),
            (1, &one, Some("int8"), Some("int8")),
            (1, &two, Some("exact"), Some("exact")),
            (1, &one, Some("rtx:int8"), Some("core:exact,rtx:int8")),
            (1, &sparks, None, Some("int8")),
            (1, &sparks, Some("int8"), Some("int8")),
            (1, &sparks, Some("exact"), Some("exact")),
            (0, &sparks, None, Some("exact")),
            (0, &sparks, Some("int8"), None),
            (0, &one, None, Some("exact")),
            (0, &two, Some("exact"), Some("exact")),
            (0, &one, Some("int8"), None),
        ] {
            let at = format!("programs {programs}, {layout:?}, {asked:?}");
            let mut extra = layout.clone();
            if let Some(asked) = asked { extra.extend(["--exl3-decode", asked]); }
            let args = make_args(snap.path(), &manifests[programs], &extra)?;
            let cfg = Qwen4Config::read(snap.path())?;
            let view = CheckpointView::select(snap.path(), CoreView::Original)?;
            let (catalog, topology) = validate_execution(&args, &cfg, &view, MountMode::DirectMount, false)?;
            let sms = vec![188; topology.rtx_ranks];
            let resolved = resolve_launch_decode(&args, &catalog, &topology, SparkReplyFormat::Bf16, &sms, None, None);
            let Some(runs) = runs else {
                let error = format!("{:#}", resolved.err().with_context(|| at.clone())?);
                assert!(error.contains("EXL3_DECODE asks for int8 decode"), "{at}: {error}");
                continue;
            };
            let (topology, bank, _) = resolved.with_context(|| at.clone())?;
            assert_eq!(topology.decode.to_string(), runs, "{at}");
            assert_eq!(bank, cuteafd_loader_qwen4::families::qwen4::fitq2::verify_program_bank(&catalog, &topology,
                &args.manifest, args.fitq_prefill, SparkReplyFormat::Bf16, &sms)?, "{at}: the bank of that decode");
        }
        let layouts = manifests[1].parent().context("kit")?.join("exl3")
            .join(cuteafd_loader_qwen4::families::qwen4::fitq2::package_name(SlotClass::M.menu())).join("rtx-tp1/m16-a8-decode/v41_exl3.json");
        let whole = std::fs::read(&layouts)?;
        let cfg = Qwen4Config::read(snap.path())?;
        let view = CheckpointView::select(snap.path(), CoreView::Original)?;
        let start = |asked| -> Result<String> {
            let args = make_args(snap.path(), &manifests[1], &["--local-experts", "--exl3-decode", asked])?;
            let (catalog, topology) = validate_execution(&args, &cfg, &view, MountMode::DirectMount, false)?;
            Ok(resolve_launch_decode(&args, &catalog, &topology, SparkReplyFormat::Bf16, &[188], None, None)?.0.decode.to_string())
        };
        std::fs::write(&layouts, &whole[..whole.len() / 2])?;
        for asked in ["auto", "int8", "core:exact,rtx:auto"] {
            let error = format!("{:#}", start(asked).unwrap_err());
            assert!(error.contains("m16-a8-decode/v41_exl3.json") && !error.contains("asks for int8"), "{asked}: {error}");
        }
        assert_eq!(start("exact")?, "exact");
        // Something that is there and can't be read is no missing program.
        std::fs::remove_file(&layouts)?;
        std::fs::create_dir(&layouts)?;
        assert!(format!("{:#}", start("auto").unwrap_err()).contains("m16-a8-decode/v41_exl3.json"));
        std::fs::remove_dir(&layouts)?;
        let error = format!("{:#}", start("auto").unwrap_err());
        assert!(error.contains("only some of the INT8 decode programs") && error.contains("m16-a8-decode"), "{error}");
        assert_eq!(start("exact")?, "exact");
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
            SlotClass::M,
            true,
            false,
            1,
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

        // 3. Odd Spark worlds (3, 5, 6, 7) are accepted under gcd(N, 4) (#1505); 9 Sparks is refused.
        for ok_sparks in [3usize, 5, 6, 7] {
            let peers = spark_peers(ok_sparks);
            let args = make_args(snap_dir.path(), &manifest, &["--peers", &peers])?;
            validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
                args: &args,
                rtx_budgets: &[96 << 30],
                spark_budgets: &vec![128 << 30; ok_sparks],
                spark_reply: SparkReplyFormat::Bf16,
                mount_mode: MountMode::DirectMount,
                rank_sms: &[188],
            })
            .unwrap_or_else(|e| panic!("sparks={ok_sparks} must be accepted: {e:#}"));
        }
        let peers9 = spark_peers(9);
        let args9 = make_args(snap_dir.path(), &manifest, &["--peers", &peers9])?;
        assert!(
            validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
                args: &args9,
                rtx_budgets: &[96 << 30],
                spark_budgets: &[128 << 30; 9],
                spark_reply: SparkReplyFormat::Bf16,
                mount_mode: MountMode::DirectMount,
                rank_sms: &[188],
            })
            .is_err(),
            "sparks=9 must be refused"
        );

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
            SlotClass::M,
            true,
            false,
            1,
            true,
        )?;
        let pkg = cuteafd_loader_qwen4::families::qwen4::fitq2::package_name(SlotClass::M.menu());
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
            SlotClass::M,
            true,
            false,
            1,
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
            SlotClass::M,
            true,
            true,
            1,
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

        // 10. Codes of another class need that class's package (the bank holds class M's).
        for (codes, expected) in [(vec![FITQ_Q3K2P5, FITQ_Q2K3P5, FITQ_Q3K4P5], "exl3-qwen4moe-kfq0p5")] {
            let three_dir = tempfile::tempdir()?;
            let mut three_spec = Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR);
            three_spec.routed_codes = codes;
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
            .map(|_| ())
            .unwrap_err();
            let err = format!("{err:#}");
            assert!(err.contains(expected), "{err}");
        }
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
            kit.path(), SlotClass::M, true, false, 1, true,
        )?;
        add_int8_decode_programs(&manifest, SlotClass::M)?;
        let reply = SparkReplyFormat::Bf16;
        for (ranks, layers, rows, decode) in [
            (1, 40, 2048, "exact"), (1, 8, 2048, "exact"), (2, 40, 4096, "exact"), (2, 8, 4096, "exact"),
            (1, 0, 2752, "exact"), (2, 0, 2752, "exact"),
            (1, 40, 2048, "int8"), (1, 40, 4096, "int8"), (2, 40, 4096, "int8"), (1, 40, 2048, "rtx:int8"),
            (1, 8, 2048, "int8"), (2, 0, 2752, "int8"),
        ] {
            let sparks = if layers == 40 { 0 } else { 2 };
            let topology = Qwen4Fitq2Topology::new(
                ranks, sparks, layers, 40, rows, 1, 64, MountMode::DirectMount,
            )?
            .with_decode(&catalog, decode.parse::<fitq_decode::Request>().map_err(anyhow::Error::msg)?
                .with_auto(Policy::Exact))?;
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
                let policy = opened.topology.routed_programs(opened.catalog.routed, opened.bank.resolved_prefill.rtx_routed);
                plan.verify_mount(rank, rows, policy, &local)?;
                assert!(plan.verify_mount(rank ^ 1, rows, policy, &local).is_err());
                assert!(plan.verify_mount(rank, rows - 1, policy, &local).is_err());
                let other = |p: Policy| if p == Policy::Exact { Policy::Int8 } else { Policy::Exact };
                for wrong in [RoutedPrograms { prefill: other(policy.prefill), ..policy },
                    RoutedPrograms { decode: other(policy.decode), ..policy }] {
                    assert!(plan.verify_mount(rank, rows, wrong, &local).is_err());
                }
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
    /// Option-C (`fitq2_routed_layout`) + `fitq_abi == 1` program bank, `#1061` staging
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
            SlotClass::M,
            true,
            false,
            1,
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
                SlotClass::M,
                "fq6",
                true,
                false,
                1,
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
            assert!(pre_1rtx[0].package()?.ends_with("rtx-tp1"));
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
            assert!(pre_2rtx[0].package()?.ends_with("rtx-tp2"));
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
            // Under interleaved EP2 on an alternating-code fixture, ranks within each EP group
            // have identical bytes and EP0 + EP1 resident bytes conserve the full 4-Spark rank.
            assert!(
                sp8_bytes[..4].iter().all(|&b| b == sp8_bytes[0])
                    && sp8_bytes[4..].iter().all(|&b| b == sp8_bytes[4]),
                "EP2xTP4 Spark ranks within each EP group must have symmetric admitted bytes: {sp8_bytes:?}"
            );
            let sp4_res = sp4.admission.assignments_for_test()[0].resident_bytes;
            let sp8_res_ep0 = sp8.admission.assignments_for_test()[0].resident_bytes;
            let sp8_res_ep1 = sp8.admission.assignments_for_test()[4].resident_bytes;
            let sp8_res_sum = sp8_res_ep0 + sp8_res_ep1;
            assert!(
                sp8_res_sum <= sp4_res + 4096 * 40 && sp8_res_sum + 4096 * 40 >= sp4_res,
                "8-Spark EP0+EP1 resident ({sp8_res_ep0} + {sp8_res_ep1} = {sp8_res_sum}) must match 4-Spark TP4 resident ({sp4_res})"
            );
            assert!(
                sp8_bytes[0] < sp4_bytes[0] * 70 / 100 && sp8_bytes[4] < sp4_bytes[0] * 70 / 100,
                "8-Spark EP2xTP4 rank bytes ({}, {}) must each be strictly smaller than 4-Spark TP4 ({}) (tile_order={tile_order:?})",
                sp8_bytes[0],
                sp8_bytes[4],
                sp4_bytes[0]
            );
            // Verify contiguous EP0 (`0..128`) vs EP1 (`128..256`) global expert sets match
            // `plan_routed_layer_staging_ep` and `spark == true` across all 8 ranks.
            for rank in 0..8usize {
                let p0 = &gate_8sp.staging.spark_routed[rank][0].1;
                assert!(p0.spark);
                let globals = shared_exl3_fitq2::fitq2_plan_global_experts(p0)?;
                let ep_rank = rank / 4;
                let expected: std::collections::BTreeSet<usize> =
                    (ep_rank * 128..(ep_rank + 1) * 128).collect();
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

    /// `#930` Part 3 fail-closed regressions: pre-C5/C6 (`fitq_abi == 2` / omitted),
    /// missing Option-C `fitq2_routed_layout`, and mixed tile order fail closed strictly
    /// BEFORE `NativeLibrary::load` or any GPU allocation.
    #[test]
    fn qwen4_fitq2_execution_gate_fails_closed_on_missing_option_c_and_tile_mismatch() -> Result<()> {
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let pkg = cuteafd_loader_qwen4::families::qwen4::fitq2::package_name(SlotClass::M.menu());

        // 1. Missing Option-C `fitq2_routed_layout` on RTX `rtx-tp1/m80` fails closed in `qwen4::open`.
        let no_opt_c_rtx = tempfile::tempdir()?;
        let manifest_rtx = install_fitq2_program_bank(
            no_opt_c_rtx.path(),
            SlotClass::M,
            true,
            false,
            1,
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
        assert!(err.contains("differs from its routed layout None"), "unexpected error: {err}");

        // 2. Missing Option-C `fitq2_routed_layout` on Spark `tp8-rank7/m128` fails closed in `qwen4::open`.
        let no_opt_c_sp = tempfile::tempdir()?;
        let manifest_sp = install_fitq2_program_bank(
            no_opt_c_sp.path(),
            SlotClass::M,
            true,
            false,
            1,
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
        assert!(err.contains("differs from its routed layout None"), "unexpected error: {err}");

        // 3. Omitted `fitq_abi` (pre-C5/C6 routed manifest) fails closed.
        let omitted_srow = tempfile::tempdir()?;
        let manifest_srow = install_fitq2_program_bank(
            omitted_srow.path(),
            SlotClass::M,
            true,
            false,
            1,
            true,
        )?;
        let rtx_m128 = omitted_srow
            .path()
            .join("exl3")
            .join(&pkg)
            .join("rtx-tp1/m128/v41_exl3.json");
        let mut srow_doc: serde_json::Value = serde_json::from_slice(&fs::read(&rtx_m128)?)?;
        srow_doc.as_object_mut().unwrap().remove("fitq_abi");
        fs::write(&rtx_m128, serde_json::to_vec(&srow_doc)?)?;
        let args_srow = make_args(snap_dir.path(), &manifest_srow, &["--local-experts"])?;
        let err = match crate::families::qwen4::open(&args_srow) {
            Ok(_) => anyhow::bail!("omitted fitq_abi must fail closed"),
            Err(e) => format!("{e:#}"),
        };
        assert!(err.contains("FitqF32") || err.contains("fitq_abi"), "unexpected error: {err}");

        // 4. Mixed tile orders across manifests (`option_c_n64_major` vs `option_c_input_major`) fail closed.
        let mixed_bank = tempfile::tempdir()?;
        let manifest_mixed = install_fitq2_program_bank(
            mixed_bank.path(),
            SlotClass::M,
            true,
            false,
            1,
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

        // 5. Strict #1042 / #3792 compute & row_addresses checks:
        //    (a) `row_addresses: true` on an RTX manifest fails closed.
        let ra_bank = tempfile::tempdir()?;
        let manifest_ra = install_fitq2_program_bank(
            ra_bank.path(),
            SlotClass::M,
            true,
            false,
            1,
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
                SlotClass::M,
                true,
                false,
                1,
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

        // 6. BLOCKER 1 (`spark` provenance) + IMPORTANT 3 (non-positional layer identity):
        //    tampered `spark` flag or swapped layer plans fail closed in BOTH RTX preflight and Spark admission.
        let clean_bank = tempfile::tempdir()?;
        let manifest_clean = install_fitq2_program_bank(
            clean_bank.path(),
            SlotClass::M,
            true,
            false,
            1,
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
            SlotClass::M,
            true,
            false,
            1,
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
        assert_eq!(r0.exact_weight_bytes, r0.exact_arena.bytes() as u64);
        assert_eq!(r0.exact_weight_bytes, 1_799_231_232);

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

        // 2. Only a uniformly A16-only Spark bank can fall back under auto (#1181).
        let legacy_snap = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            legacy_snap.path(),
            &Qwen4Fitq2FixtureSpec::for_pair([FITQ_FQ2, FITQ_FQ3]),
        )?;
        let asym_bank = tempfile::tempdir()?;
        let asym_manifest = install_fitq2_program_bank(
            asym_bank.path(),
            SlotClass::M,
            true,
            true,
            1,
            true,
        )?;
        let pkg = cuteafd_loader_qwen4::families::qwen4::fitq2::package_name(SlotClass::M.menu());
        let strip_a8 = |rank: usize| -> Result<()> {
            let dir = asym_bank.path().join("exl3").join(&pkg).join(format!("tp2-rank{rank}"));
            for entry in fs::read_dir(dir)? {
                let entry = entry?;
                if entry.file_name().to_str().is_some_and(|n| n.ends_with("-a8")) {
                    fs::remove_dir_all(entry.path())?;
                }
            }
            Ok(())
        };
        let preflight = |mode: &str| {
            let args = make_args(legacy_snap.path(), &asym_manifest,
                &["--peers", &peers2, "--exl3-prefill", mode])?;
            validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
                args: &args,
                rtx_budgets: &[96 << 30],
                spark_budgets: &[128 << 30; 2],
                spark_reply: SparkReplyFormat::Bf16,
                mount_mode: MountMode::DirectMount,
                rank_sms: &[188],
            })
        };
        strip_a8(1)?;
        for mode in ["auto", "int8"] {
            let error = format!("{:#}", preflight(mode).unwrap_err());
            assert!(error.contains("tp2-rank1/m256-a8/v41_exl3.json")
                && error.contains("EXL3_PREFILL=exact"), "{mode}: {error}");
        }
        let exact = preflight("exact")?;
        strip_a8(0)?;
        let auto = preflight("auto")?;
        for estimate in [exact, auto] {
            assert_eq!(estimate.bank.resolved_prefill.spark_routed, Some(Policy::Exact));
            assert_eq!(estimate.memory.resolved_prefill.spark_routed, Some(Policy::Exact));
        }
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

        // 1. Unsupported dense `fitq_abi = 2` bank must fail in `verify_program_bank`
        //    BEFORE reaching the live C5/C6 executor gate.
        let old_dense_bank = tempfile::tempdir()?;
        let old_dense_manifest = install_fitq2_program_bank(
            old_dense_bank.path(),
            SlotClass::M,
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
            err.contains("fitq_abi mismatch") && !err.contains("program-bank checks passed"),
            "expected pre-C5/C6 dense bank refusal, got: {err}"
        );

        // 2. Routed `v41_exl3.json` with unsupported `fitq_abi = 2` must fail closed.
        let old_routed_bank = tempfile::tempdir()?;
        let old_routed_manifest = install_fitq2_program_bank(
            old_routed_bank.path(),
            SlotClass::M,
            true,
            false,
            1,
            true,
        )?;
        let pkg = cuteafd_loader_qwen4::families::qwen4::fitq2::package_name(SlotClass::M.menu());
        let routed_path = old_routed_bank
            .path()
            .join("exl3")
            .join(&pkg)
            .join("tp2-rank0/m128/v41_exl3.json");
        let mut doc: serde_json::Value = serde_json::from_slice(&fs::read(&routed_path)?)?;
        doc["fitq_abi"] = serde_json::json!(2);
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

    #[test]
    fn fitq2_start_spark_tower_reconciles_before_expert_admission() -> Result<()> {
        use super::super::media;
        use crate::shared::placement::preweight::SparkPreweight;
        use cuteafd_loader_plan::plan::encoder::EncoderPlacement;
        use cuteafd_loader_qwen4::placement::families::qwen4::encoder;
        use cuteafd_transport::worker_selection::{PreweightMemorySample, PreweightSamplePhase};

        let (dir, bank) = (tempfile::tempdir()?, tempfile::tempdir()?);
        write_qwen4_fitq2_snapshot(dir.path(), &Qwen4Fitq2FixtureSpec {
            vision_tensors: 333, ..Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR) })?;
        let manifest = install_fitq2_program_bank(bank.path(), SlotClass::M, true, false, 1, true)?;
        let cfg = Qwen4Config::read(dir.path())?;
        let mut args = make_args(dir.path(), &manifest, &["--peers", &spark_peers(2),
            "--max-context-tokens", "32768", "--pool-tokens", "0"])?;
        let live = prepare_fitq2_execution_gate(&args, &cfg, CheckpointView::select(dir.path(), CoreView::Original)?,
            MountMode::DirectMount, &[188])?;
        let table = Qwen4Fitq2MemoryTable::build(&live.catalog, &live.topology, None, args.fitq_prefill, Some(&args.manifest),
            live.spark_reply)?;
        // Exercise the worker's tower reader as well as the coordinator's.
        let max_tokens = cuteafd_loader_io::media::QWEN_MAX_IMAGE_TOKENS;
        let spec = crate::shared::vision::TowerSpec::from_view(&live.view, max_tokens)?;
        let (coord, width) = media::validated_tower_spec(dir.path(), cfg.architecture,
            cuteafd_loader_plan::plan::MediaMode::Spark(Some(1)))?.unwrap();
        assert_eq!(spec.encoder_id("revision", 121), coord.encoder_id("revision", 121));
        let placement = EncoderPlacement {
            kind: EncoderKind::Spark { rank: 1 }, replicas: vec![], weights: spec.native.weight_bytes,
            scratch: encoder::qwen_vision_scratch_bytes(max_tokens as u64, width), reason: "test".into(), shortfall: 0,
        };
        let planned = encoder::spark_planned_vision(&placement, 1)?;
        let native = planned.native_ledger_bytes();
        let resident = planned.total_resident_bytes();
        let total = 130_594_156_544;
        let pre = 120 << 30;
        let sample = |rank, reserved| PreweightMemorySample {
            rank, world: 2, session_id: 0x3001 + rank as u64, device_id: 0, device_name: "NVIDIA GB10".into(),
            arch: "sm_121".into(), sm_major: 12, sm_minor: 1, physical_bytes: total, free_bytes: pre - reserved,
            phase: if reserved == 0 { PreweightSamplePhase::PreMediaPreweight } else { PreweightSamplePhase::PostMediaPreweight },
            pre_media_free_bytes: (reserved > 0).then_some(pre), media_reserved_bytes: reserved, source: format!("spark{rank}"),
        };
        let probe = |reserved| SparkPreweight::from_samples(vec![sample(0, 0), sample(1, reserved)]);
        let workers = probe(native)?;
        for bad in [0, native - 1] {
            assert!(media::spark_budgets(&probe(bad)?, 2, Some(&placement), None).is_err());
        }
        assert!(media::spark_budgets(&workers, 2, None, None).is_err());
        let (budgets, witnesses) = media::spark_budgets(&workers, 2, Some(&placement), None)?;
        let available = pre - reserve::spark();
        assert_eq!(media::expert_budget(&budgets[0], &witnesses[0])?, available);
        assert_eq!(media::expert_budget(&budgets[1], &witnesses[1])?, available - resident);
        assert_eq!(witnesses[1].planned_vision_bytes, Some(resident));
        assert_eq!(witnesses[1].planned_vision_driver_page_tables_bytes, Some(planned.driver_page_tables_bytes));
        assert_eq!(witnesses[1].admitted_free_bytes, pre);
        let samples = witnesses.iter().map(|w| Fitq2LiveSparkSample {
            free_bytes: w.admitted_free_bytes, total_bytes: w.physical_bytes,
        }).collect::<Vec<_>>();
        let rtx = Fitq2LiveRtxSample::with_startup_measurements(95 << 30, 96 << 30, 0, 512 << 20);
        let host = HostMemory { total: 256 << 30, available: 200 << 30 };
        let admit = |args: &EngineArgs| admit_fitq2_live_memory_with_host_memory(
            args, &live, &table, &[rtx], Some(&samples), host, None);
        let (text, _) = admit(&args)?;
        let mut direct = args.clone();
        direct.fitq2_vision = Some((cuteafd_loader_plan::plan::MediaMode::Auto, None));
        let (_, local) = admit(&direct)?;
        assert_eq!(local.context("direct vision tower")?.kind, EncoderKind::Rtx { gpu: 0 });
        args.serving_encoder = Some(placement);
        check_tower_home(&args, &live.topology)?;
        assert_eq!(tower_push_bytes(&args, &cfg)?, 0);
        let (memory, selected) = admit(&args)?;
        assert_eq!(selected.context("planned remote tower")?.kind, EncoderKind::Spark { rank: 1 });
        assert_eq!(memory.pool_tokens, text.pool_tokens);
        for (index, device) in memory.devices.iter().enumerate() {
            assert_eq!(device.used_bytes(), text.devices[index].used_bytes() + if index == 2 { resident } else { 0 });
        }
        for rank in [1, 2] {
            args.serving_encoder.as_mut().unwrap().replicas = vec![rank];
            assert!(check_tower_home(&args, &live.topology).is_err());
            assert!(admit(&args).is_err());
        }
        Ok(())
    }

    /// The start prices the tower from the package's headers and charges it on its card and its embeddings on the host.
    #[test]
    fn fitq2_start_admits_the_tower_and_its_embedding_cache() -> Result<()> {
        use cuteafd_loader_plan::plan::{encoder::EncoderPlacement, MediaMode};
        use cuteafd_loader_qwen4::placement::families::qwen4::encoder::{
            qwen_vision_scratch_bytes, qwen_vision_weight_bytes, QWEN4_MOE_VISION_OUTPUT_WIDTH};
        let (dir, bank) = (tempfile::tempdir()?, tempfile::tempdir()?);
        write_qwen4_fitq2_snapshot(dir.path(), &Qwen4Fitq2FixtureSpec {
            vision_tensors: 333, ..Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR) })?;
        let manifest = install_fitq2_program_bank(bank.path(), SlotClass::M, true, false, 1, true)?;
        let cfg = Qwen4Config::read(dir.path())?;
        let (spec, _) = super::super::media::validated_tower_spec(dir.path(), cfg.architecture, MediaMode::Rtx(Some(0)))?
            .context("the package has a tower")?;
        let weights = qwen_vision_weight_bytes(QWEN4_MOE_VISION_OUTPUT_WIDTH);
        assert_eq!(spec.native.weight_bytes, weights);

        let mut args = make_args(dir.path(), &manifest, &["--local-experts", "--split-device", "1", "--max-context-tokens", "32768",
            "--pool-tokens", "0"])?;
        let live = prepare_fitq2_execution_gate(&args, &cfg, CheckpointView::select(dir.path(), CoreView::Original)?,
            MountMode::DirectMount, &[188, 188])?;
        let table = Qwen4Fitq2MemoryTable::build(&live.catalog, &live.topology, None, args.fitq_prefill, Some(&args.manifest),
            live.spark_reply)?;
        let total = 96u64 << 30;
        let host = HostMemory { total: 256 << 30, available: 200 << 30 };
        let checkpoint = fitq2_exact_checkpoint(&live.view, cfg.layers)?;
        let admit = |args: &EngineArgs| -> Result<_> {
            let sample = Fitq2LiveRtxSample::with_startup_measurements(total - (1 << 30), total, 0, 512 << 20);
            let (memory, _) = admit_fitq2_live_memory_with_host_memory(args, &live, &table, &[sample; 2], None, host, None)?;
            let host = admit_fitq2_host_memory_with_sample(args, &cfg, &checkpoint, &live, 131_072, 65_536, host, None)?;
            Ok((memory, host))
        };
        let (text, text_host) = admit(&args)?;
        let tower = |kind| Some(EncoderPlacement { kind, weights, scratch: qwen_vision_scratch_bytes(
            u64::from(spec.native.max_tokens), QWEN4_MOE_VISION_OUTPUT_WIDTH), replicas: vec![], reason: "test".into(), shortfall: 0 });
        args.planner_media_cache_bytes = 8 << 30;
        assert!(admit(&args).err().context("a cache without a tower")?.to_string().contains("require a planned serving_encoder"));
        let mut pools = Vec::new();
        for home in 0..2 {
            args.serving_encoder = tower(EncoderKind::Rtx { gpu: home });
            let (memory, host) = admit(&args)?;
            pools.push(memory.pool_tokens);
            for (rank, card) in memory.devices.iter().enumerate() {
                let charged = card.items.iter().filter(|item| item.format == "vision").map(|item| item.bytes).sum::<u64>();
                let expected = args.serving_encoder.as_ref().unwrap().admitted_bytes() + (66 << 20);
                assert_eq!(charged, if rank == home { expected } else { 0 }, "tower on {home}, card {rank}");
                assert!(card.free_bytes() >= 0);
            }
            assert_eq!(host.host.loaded_media_cache, 8 << 30);
            assert!(host.peak_required_bytes > text_host.peak_required_bytes);
        }
        // The server's own prefix settings, whose headroom holds the embedding cache too. It counts once.
        let sample = |available| HostMemory { total: host.total, available };
        let (prefix, cache) = make_prefix_args(&["--host-cache-bytes", "2GiB"])?.media_headroom(Some(8 << 30),
            crate::shared::prefix::budget::HostMemory { total: host.total, available: host.available })?;
        assert_eq!(cache as u64, args.planner_media_cache_bytes);
        let mut serving = args.clone();
        serving.planner_host_prefix = Some((prefix, 4));
        let admit_host = |available| admit_fitq2_host_memory_with_sample(&serving, &cfg, &checkpoint, &live, 131_072, 65_536,
            sample(available), None);
        let exact = host.reserve() + admit_host(host.available)?.peak_required_bytes;
        admit_host(exact)?;
        assert!(admit_host(exact - 1).is_err());

        // A SparkNest package pushes its tower before the weights load: a ring on each card and what the tower converts.
        let converted = spec.push_host_staging()?.bytes()?;
        let push = (2 * crate::shared::experts::rtx::push::ring_bytes()? + converted) as u64;
        assert!(converted > 0 && text_host.load_staging_peak_bytes < push);
        let mounted = admit(&args)?.1;
        assert_eq!(mounted.load_staging_peak_bytes, text_host.load_staging_peak_bytes);
        crate::shared::placement::fitq2_fixture::mark_namespace(dir.path())?;
        assert_eq!(admit(&args)?.1.load_staging_peak_bytes, push);
        args.serving_encoder = None;
        args.planner_media_cache_bytes = 0;
        assert_eq!(admit(&args)?.1.load_staging_peak_bytes, text_host.load_staging_peak_bytes);
        // Card 0 limits the pool of this pair, and card 1 has room for the tower.
        assert!(pools[0] < text.pool_tokens && pools[1] == text.pool_tokens, "{pools:?} against {}", text.pool_tokens);
        // A direct start uses the planner's ranking on the live samples. A busy
        // second card moves the tower to rank 0, even with a fixed pool.
        let direct = |mode, pool, free: [u64; 2]| {
            let mut direct = args.clone();
            direct.fitq2_vision = Some((mode, None));
            direct.pool_tokens = pool;
            let samples = free.map(|bytes| Fitq2LiveRtxSample::with_startup_measurements(bytes, total, 0, 512 << 20));
            admit_fitq2_live_memory_with_host_memory(&direct, &live, &table, &samples, None, host, None)
        };
        let free = total - (1 << 30);
        let (best, encoder) = direct(MediaMode::Auto, 0, [free; 2])?;
        assert_eq!(best.pool_tokens, pools[1]);
        assert_eq!(encoder.unwrap().kind, EncoderKind::Rtx { gpu: 1 });
        let pinned = 1 << 20;
        let (_, encoder) = direct(MediaMode::Auto, pinned, [free, free - (8 << 30)])?;
        assert_eq!(encoder.unwrap().kind, EncoderKind::Rtx { gpu: 0 });
        // Each card has space for the text model alone at this pool size.
        let mut text_args = args.clone();
        text_args.pool_tokens = pinned;
        let (fixed, _) = admit(&text_args)?;
        let tight = std::array::from_fn(|i| fixed.devices[i].used_bytes() - (512 << 20));
        let (fallback, encoder) = direct(MediaMode::Auto, pinned, tight)?;
        assert!(encoder.is_none());
        assert!(fallback.devices.iter().flat_map(|card| &card.items).all(|item| item.format != "vision"));
        assert!(direct(MediaMode::Rtx(None), pinned, tight).is_err());
        std::fs::remove_file(dir.path().join("preprocessor_config.json"))?;
        assert!(direct(MediaMode::Auto, 0, [free; 2])?.1.is_none());
        let err = direct(MediaMode::Rtx(None), 0, [free; 2]).unwrap_err();
        assert!(format!("{err:#}").contains("preprocessor_config.json"));
        for kind in [EncoderKind::Rtx { gpu: 2 }, EncoderKind::Spark { rank: 0 }] {
            args.serving_encoder = tower(kind);
            assert!(check_tower_home(&args, &live.topology).is_err());
        }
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
            SlotClass::M,
            true,
            false,
            1,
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
            mimo_prefix_entries: 0, // Direct engine run without a prefix cache.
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
        let (idle_layout, _) = admit_fitq2_live_memory(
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
        let (idle2_layout, _) = admit_fitq2_live_memory(&args2, &live2, &table2, &idle2_samples, None, None)?;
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
        let (sampled_idle_layout, _) =
            admit_fitq2_live_memory(&args2, &live2, &table2, &sampled_idle, None, None)?;
        assert!(sampled_idle_layout.pool_tokens >= 32_768);

        // Simulate 88 GiB occupied on GPU 1 -> live sample reflects 8 GiB free and refuses!
        let mut gpu1_occupied = devices[1].run(|| {
            library.alloc_device_buffer((88u64 << 30) as usize, crate::shared::memory::TEST)
        })?;
        let sampled_busy = sample_fitq2_rtx_live_memory(&devices, &inventory)?;
        assert_eq!(sampled_busy[0].free_bytes, total);
        assert_eq!(sampled_busy[1].free_bytes, 8 << 30);
        let sampled_busy_err = admit_fitq2_live_memory(&args2, &live2, &table2, &sampled_busy, None, None)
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
        let prefix = format!(
            "{}layers.{layer}.ple.ple_embedding.ngram_embedding.shard_",
            crate::families::qwen4::weights::PREFIX
        );
        checkpoint.tensors.retain(|t| !t.meta.name.starts_with(&prefix));
        let elem_bytes = match dtype {
            DType::Bf16 => 2u64,
            DType::F8E4M3 => 1u64,
            DType::F32 => 4u64,
            _ => 2u64,
        };
        for (shard, &rows) in shard_rows.iter().enumerate() {
            let name = format!("{prefix}{shard}.weight");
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
            SlotClass::M,
            true,
            false,
            1,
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
            checkpoint
                .tensors
                .retain(|t| !t.meta.name.contains("ngram_embedding.shard_"));

            // Missing PLE shard_0 on a PLE-configured checkpoint must fail closed!
            let missing_err = admit_fitq2_host_memory_with_sample(
                &args,
                &cfg,
                &checkpoint,
                &live,
                pool_tokens,
                max_context,
                ample_host,
                None,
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
                None,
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

            if *expected_rtx == 2 && *expected_sparks > 0 {
                use super::super::fitq2_weights::dense_push::{StartupPush, validate_qualification};
                assert!(validate_qualification(&live.topology, false).is_err());
                crate::shared::placement::fitq2_fixture::mark_namespace(snap_dir.path())?;
                let pushed = prepare_fitq2_execution_gate(
                    &args, &cfg, live.view.clone(), MountMode::PushGroup, &[188, 188],
                )?;
                assert_eq!(pushed.topology.onboard_layers, 0);
                validate_qualification(&pushed.topology, false)?;
                assert!(validate_qualification(&pushed.topology, true).is_err());
                let push = StartupPush::plan(&pushed)?;
                let assess = |available| assess_fitq2_host(
                    &args, &cfg, &checkpoint, &pushed, pool_tokens, max_context,
                    HostMemory { total: ample_host.total, available }, None, Some(&push), None, None,
                );
                let host = assess(ample_host.available)?;
                assert_eq!(host.load_staging_peak_bytes, push.staging_bytes()?);
                let exact = ample_host.reserve() + host.peak_required_bytes;
                assess(exact)?;
                let err = assess(exact - 1).unwrap_err();
                assert!(format!("{err:#}").contains("coordinator host admission refused launch"));
            }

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
                None,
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
                None,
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
            None,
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
            None,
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
            None,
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
            None,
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
            SlotClass::M,
            true,
            false,
            1,
            true,
        )?;
        let pkg = cuteafd_loader_qwen4::families::qwen4::fitq2::package_name(SlotClass::M.menu());
        let pkg_root = bank_dir.path().join("exl3").join(&pkg);
        for entry in std::fs::read_dir(&pkg_root)? {
            let entry = entry?;
            if entry.file_name().to_string_lossy().starts_with("tp") {
                std::fs::remove_dir_all(entry.path())?;
            }
        }
        for world in [1usize, 2, 4, 8] {
            assert!(!cuteafd_loader_plan::plan::fitq_bank::pkg_root_has_spark_layouts(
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
            SlotClass::M,
            true,
            false,
            1,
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

    /// Bug #2 (#930 / #1040): FITQ 2.0 startup reconciliation publishing populates
    /// `memory_reconciliation_provenance`, `device.rtx0`, `device.spark*`, `memory_dashboard_plan`,
    /// and `kv_geometry` from the solved allocating `MemoryLayout` (with canonical `release padding`
    /// and `graph reserve` components and zero `other_bytes`) so `reconcile::capture("ready")` and
    /// `"first_request"` produce a non-null passing `QualificationReport` on both `1rtx` and
    /// `1rtx+Nsparks`.
    #[test]
    fn fitq2_allocating_reconciliation_publishes_provenance_owners_and_passes_qualification()
    -> Result<()> {
        use crate::shared::{
            memory_report::reconcile::{self, QualificationReport},
            placement::preweight::PreweightRankWitness,
        };
        use cuteafd_core::memory_policy::{
            DeviceBreakdown, MemoryPolicy, DEFAULT_MEMORY_PADDING,
        };
        use cuteafd_loader_placement::placement::{planner::PrefillShape, RuntimeSample};
        use cuteafd_loader_qwen4::families::qwen4::fitq2::fitq2_rtx_modeled_startup_bytes;
        use std::collections::BTreeMap;

        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            SlotClass::M,
            true,
            false,
            1,
            true,
        )?;
        let native_lib = bank_dir.path().join("libcuteafd_native.so");
        std::fs::write(&native_lib, b"synthetic-fitq2-native-lib")?;
        let cfg = Qwen4Config::read(snap_dir.path())?;
        let policy = MemoryPolicy::default();
        let total = 96u64 << 30;

        // --- 1. 1x RTX (0 Sparks) end-to-end through `publish_allocating_reconciliation_for_family_with_witness` ---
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
        args1.native_lib = native_lib.clone();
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
        let (layout1, _) = admit_fitq2_live_memory(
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
            None,
        )?;
        let gpu0 = RuntimeSample {
            device: 0,
            total_bytes: total,
            free_bytes: total - startup1,
            context_bytes: ctx1,
            module_bytes: code1,
            sms: 188,
            arch: "sm_120".into(),
            driver: "580.65".into(),
        };
        let onboard1 = vec![(0..live1.topology.onboard_layers).collect::<Vec<_>>()];
        let prefill1 = PrefillShape {
            rows: u64::try_from(live1.topology.prefill_rows)?,
            waves: u64::try_from(live1.topology.prefill_waves)?,
        };

        let published1 = {
            let _lock = reconcile::test_remote_arena_lock();
            crate::families::qwen4::admission::publish_allocating_reconciliation_for_family_with_witness(
                cfg.family_id(),
                &args1,
                &[gpu0.clone()],
                &layout1,
                &policy,
                32_768,
                prefill1,
                &onboard1,
                0,
                None,
                &[],
                None,
            )?;
            cuteafd_ffi::memory_ledger::fault::inputs()
        };
        assert!(published1.get("memory_reconciliation_provenance").is_some());
        assert_eq!(published1["memory_reconciliation_provenance"]["family"], "qwen4_moe");
        assert_eq!(published1["memory_reconciliation_provenance"]["spark_world"], 0);
        assert_eq!(
            published1["memory_reconciliation_provenance"]["spark_preweight"],
            serde_json::json!([])
        );
        assert!(published1["kv_geometry"]["capacity_tokens"].as_u64() == Some(layout1.pool_tokens));
        let rtx0_owners: DeviceBreakdown =
            serde_json::from_value(published1["device.rtx0"].clone())?;
        assert_eq!(rtx0_owners.other_bytes, 0);
        let padding: u64 = rtx0_owners
            .reserve
            .iter()
            .filter(|r| r.name == "release padding")
            .map(|r| r.bytes)
            .sum();
        assert_eq!(padding, DEFAULT_MEMORY_PADDING);
        let graph_reserve: u64 = rtx0_owners
            .reserve
            .iter()
            .filter(|r| r.name == "graph reserve")
            .map(|r| r.bytes)
            .sum();
        assert!(graph_reserve > 0, "decode_graphs=true must charge canonical graph reserve");

        let charged1 = rtx0_owners
            .weights_bytes
            .saturating_add(rtx0_owners.workspace_bytes)
            .saturating_add(rtx0_owners.kv_bytes)
            .saturating_add(rtx0_owners.reserve_bytes())
            .saturating_sub(padding);
        let graph_level = graph_reserve / 2;
        let measured_used1 = charged1 - graph_reserve + graph_level;
        let free1 = usize::try_from(total - measured_used1)?;
        let total_usize = usize::try_from(total)?;
        let mut snap1 = serde_json::json!({
            "schema_version": 1, "ready": null, "first_request": null, "qualification": null
        });
        let ready1 = reconcile::capture_and_qualify_with(
            &mut snap1,
            "ready",
            &published1,
            &BTreeMap::new(),
            &|dev| {
                assert_eq!(dev, 0);
                Ok(Some((free1, total_usize, 0)))
            },
            &|_, _| Some((graph_level, graph_level)),
        )
        .context("1x RTX FITQ 2.0 ready capture must produce qualification report")?;
        assert!(ready1.passed, "1x RTX ready qualification failed: {:?}", ready1.violations);
        assert_eq!(ready1.rtx_ready_deltas, vec![("rtx0".into(), 0)]);
        assert!(!snap1["ready"].is_null());
        assert!(!snap1["qualification"].is_null());
        assert_eq!(snap1["ready"]["devices"][0]["padding_bytes"], DEFAULT_MEMORY_PADDING);
        assert_eq!(snap1["ready"]["devices"][0]["graph_reserve_bytes"], graph_reserve);
        assert_eq!(snap1["ready"]["devices"][0]["delta_vs_measured"], 0);

        let first1 = reconcile::capture_and_qualify_with(
            &mut snap1,
            "first_request",
            &published1,
            &BTreeMap::new(),
            &|_| Ok(Some((free1, total_usize, 0))),
            &|_, _| Some((graph_level, graph_level)),
        )
        .context("1x RTX FITQ 2.0 first_request capture must produce qualification report")?;
        assert!(first1.passed && first1.require_first_request, "violations: {:?}", first1.violations);
        assert_eq!(first1.rtx_first_request_deltas, vec![("rtx0".into(), 0)]);
        let decoded1: QualificationReport = serde_json::from_value(snap1["qualification"].clone())?;
        assert_eq!(decoded1, first1);

        // --- 2. 1x RTX + 2 Sparks with retained Spark witnesses & bound sessions ---
        let mut args_sp = make_args(
            snap_dir.path(),
            &manifest,
            &[
                "--peers",
                "127.0.0.1:7200,127.0.0.1:7201",
                "--max-context-tokens",
                "32768",
                "--pool-tokens",
                "0",
            ],
        )?;
        args_sp.native_lib = native_lib;
        let view_sp = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let live_sp =
            prepare_fitq2_execution_gate(&args_sp, &cfg, view_sp, MountMode::DirectMount, &[188])?;
        let table_sp = Qwen4Fitq2MemoryTable::build(
            &live_sp.catalog,
            &live_sp.topology,
            None,
            args_sp.fitq_prefill,
            Some(&args_sp.manifest),
            live_sp.spark_reply,
        )?;
        let gb10 = 128u64 << 30;
        let spark_free = 120u64 << 30;
        let spark_samples = vec![
            Fitq2LiveSparkSample { free_bytes: spark_free, total_bytes: gb10 },
            Fitq2LiveSparkSample { free_bytes: spark_free, total_bytes: gb10 },
        ];
        let (layout_sp, _) = admit_fitq2_live_memory(
            &args_sp,
            &live_sp,
            &table_sp,
            &[Fitq2LiveRtxSample::with_startup_measurements(
                total - startup1,
                total,
                0,
                code1,
            )],
            Some(&spark_samples),
            None,
        )?;
        let bound_sessions = [0x6101u64, 0x6102u64];
        let witnesses: Vec<PreweightRankWitness> = (0..2usize)
            .map(|rank| PreweightRankWitness {
                rank,
                session_id: bound_sessions[rank],
                arch: "sm_121".into(),
                physical_bytes: gb10,
                logical_bytes: gb10,
                reserve_bytes: 0,
                phase: "pre_media_preweight".into(),
                admitted_free_bytes: spark_free,
                sampled_free_bytes: spark_free,
                pre_media_free_bytes: None,
                media_reserved_bytes: 0,
                planned_vision_bytes: None,
                planned_native_ledger_bytes: None,
                planned_blas_bytes: None,
                planned_vision_driver_page_tables_bytes: None,
                planned_sidecar_bytes: None,
                planned_sidecar_native_ledger_bytes: None,
                planned_sidecar_blas_bytes: None,
                source: format!("spark{rank}"),
            })
            .collect();
        let onboard_sp = vec![(0..live_sp.topology.onboard_layers).collect::<Vec<_>>()];
        let prefill_sp = PrefillShape {
            rows: u64::try_from(live_sp.topology.prefill_rows)?,
            waves: u64::try_from(live_sp.topology.prefill_waves)?,
        };

        // Dropping Spark witnesses while `spark_world == 2` must fail closed at build time.
        assert!(
            crate::families::qwen4::admission::build_allocating_reconciliation_inputs(
                cfg.family_id(),
                &args_sp,
                &[gpu0.clone()],
                &layout_sp,
                &policy,
                32_768,
                prefill_sp,
                &onboard_sp,
                2,
                Some(&bound_sessions),
                &[],
                None,
            )
            .is_err()
        );

        let inputs_sp = crate::families::qwen4::admission::build_allocating_reconciliation_inputs(
            cfg.family_id(),
            &args_sp,
            &[gpu0],
            &layout_sp,
            &policy,
            32_768,
            prefill_sp,
            &onboard_sp,
            2,
            Some(&bound_sessions),
            &witnesses,
            None,
        )?;
        assert_eq!(inputs_sp["memory_reconciliation_provenance"]["spark_world"], 2);
        assert_eq!(
            inputs_sp["memory_reconciliation_provenance"]["bound_spark_sessions"],
            serde_json::json!(bound_sessions)
        );
        for dev in ["device.rtx0", "device.spark0", "device.spark1"] {
            let breakdown: DeviceBreakdown = serde_json::from_value(inputs_sp[dev].clone())?;
            assert_eq!(breakdown.other_bytes, 0, "{dev} must have zero other_bytes");
        }
        let rtx_sp: DeviceBreakdown = serde_json::from_value(inputs_sp["device.rtx0"].clone())?;
        let pad_sp: u64 = rtx_sp
            .reserve
            .iter()
            .filter(|r| r.name == "release padding")
            .map(|r| r.bytes)
            .sum();
        let graph_sp: u64 = rtx_sp
            .reserve
            .iter()
            .filter(|r| r.name == "graph reserve")
            .map(|r| r.bytes)
            .sum();
        let charged_sp = rtx_sp
            .weights_bytes
            .saturating_add(rtx_sp.workspace_bytes)
            .saturating_add(rtx_sp.kv_bytes)
            .saturating_add(rtx_sp.reserve_bytes())
            .saturating_sub(pad_sp);
        let graph_sp_level = graph_sp / 2;
        let free_sp = usize::try_from(total - (charged_sp - graph_sp + graph_sp_level))?;

        let build_workers = |sids: [u64; 2]| {
            let mut map = BTreeMap::new();
            for rank in 0..2u32 {
                let owners = DeviceBreakdown {
                    device: format!("spark{rank}"),
                    cap_bytes: gb10,
                    weights_bytes: 8 << 30,
                    workspace_bytes: 512 << 20,
                    kv_bytes: 0,
                    other_bytes: 0,
                    reserve_overridden: false,
                    reserve: vec![],
                };
                let ready_free = spark_free - (owners.weights_bytes + owners.workspace_bytes);
                map.insert(
                    rank,
                    serde_json::json!({
                        "owners": owners,
                        "owner_ledger": {"mapped_ring_bytes": 0},
                        "admission_sample": {"total_bytes": gb10, "free_bytes": ready_free},
                        "physical_sample": {
                            "cuda_used_bytes": gb10 - ready_free,
                            "baseline_allocatable_free_bytes": spark_free,
                            "after_expert_modules_allocatable_free_bytes": spark_free,
                            "endpoint_rings_allocated": true,
                            "worker_session_id": sids[rank as usize],
                        },
                    }),
                );
            }
            map
        };

        let mut snap_sp = serde_json::json!({
            "schema_version": 1, "ready": null, "first_request": null, "qualification": null
        });
        let ready_sp = reconcile::capture_and_qualify_with(
            &mut snap_sp,
            "ready",
            &inputs_sp,
            &build_workers(bound_sessions),
            &|_| Ok(Some((free_sp, total_usize, 0))),
            &|_, _| Some((graph_sp_level, graph_sp_level)),
        )
        .context("1x RTX + 2 Sparks FITQ 2.0 ready capture must produce qualification report")?;
        assert!(ready_sp.passed, "1x RTX + 2 Sparks qualification failed: {:?}", ready_sp.violations);
        assert_eq!(ready_sp.spark_ranks.len(), 2);
        // Growth domains from `allocating_layout_inputs` must be attached on ready Spark rows.
        for rank in 0..2 {
            let spark_row = snap_sp["ready"]["devices"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["device"] == format!("spark{rank}"))
                .unwrap();
            assert!(
                spark_row["provenance"]["planner"]["growth_domain"].is_object(),
                "spark{rank} missing growth_domain"
            );
            assert!(spark_row["provenance"]["planner"]["growth_domain_unavailable_reason"].is_null());
        }

        let first_sp = reconcile::capture_and_qualify_with(
            &mut snap_sp,
            "first_request",
            &inputs_sp,
            &build_workers(bound_sessions),
            &|_| Ok(Some((free_sp, total_usize, 0))),
            &|_, _| Some((graph_sp_level, graph_sp_level)),
        )
        .context("1x RTX + 2 Sparks FITQ 2.0 first_request capture must qualify")?;
        assert!(first_sp.passed && first_sp.require_first_request);

        // Restarted Spark worker (session mismatch) must fail closed in qualification.
        let restarted = reconcile::capture_and_qualify_with(
            &mut snap_sp,
            "ready",
            &inputs_sp,
            &build_workers([bound_sessions[0], 0x9999]),
            &|_| Ok(Some((free_sp, total_usize, 0))),
            &|_, _| Some((graph_sp_level, graph_sp_level)),
        )
        .context("restarted worker capture must produce report")?;
        assert!(!restarted.passed);
        assert!(
            restarted.violations.iter().any(|v| v.contains("worker_session_id")),
            "expected worker_session_id mismatch violation, got {:?}",
            restarted.violations
        );
        Ok(())
    }

    /// #1093: Qwen4 MoE native FITQ 2.0 startup gate, preflight estimate, live GPU + host
    /// admission, `DrafterLayout` report, reconciliation inputs, and fail-closed contracts
    /// for external DFlash2 drafting (`args.draft.is_some()` + `args.mtp == 0`).
    #[test]
    fn fitq2_startup_external_dflash2_gate_admission_host_and_report() -> Result<()> {
        use crate::shared::draft::report::{Kind as DraftKind, Placement as DraftPlacement, Rank as DraftRank};
        use cuteafd_core::memory_policy::{DeviceBreakdown, MemoryPolicy};
        use cuteafd_loader_placement::placement::{
            planner::{independent_backing_slack, PrefillShape},
            RuntimeSample,
        };
        use cuteafd_loader_qwen4::families::qwen4::draft_prefix::ParsedDrafter;

        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            SlotClass::M,
            true,
            false,
            1,
            true,
        )?;
        let native_lib = bank_dir.path().join("libcuteafd_native.so");
        fs::write(&native_lib, b"fitq2-dflash2-1093-native")?;

        let draft_dir = tempfile::tempdir()?;
        fs::write(
            draft_dir.path().join("config.json"),
            include_str!("../../../../cuteafd-loader/tests/fixtures/qwen4_dflash2_config.json"),
        )?;
        let parsed = ParsedDrafter::read(draft_dir.path())?;
        let draft_str = draft_dir.path().to_str().unwrap();

        let cfg = Qwen4Config::read(snap_dir.path())?;

        // 1. Execution gate admits external DFlash2 across 1rtx, 2rtx, 1rtx+2sparks, 1rtx+4sparks.
        let topo_cases: &[(&str, Vec<&str>, Vec<usize>)] = &[
            ("1rtx", vec!["--local-experts", "--slots", "8", "--draft", draft_str], vec![188]),
            (
                "2rtx",
                vec!["--local-experts", "--split-device", "1", "--slots", "8", "--draft", draft_str],
                vec![188, 188],
            ),
            (
                "1rtx+2sparks",
                vec!["--peers", "127.0.0.1:7001,127.0.0.1:7002", "--slots", "8", "--draft", draft_str],
                vec![188],
            ),
            (
                "1rtx+4sparks",
                vec![
                    "--peers",
                    "127.0.0.1:7001,127.0.0.1:7002,127.0.0.1:7003,127.0.0.1:7004",
                    "--slots",
                    "8",
                    "--draft",
                    draft_str,
                ],
                vec![188],
            ),
        ];

        for (label, cli, sms) in topo_cases {
            let mut args = make_args(snap_dir.path(), &manifest, cli)?;
            args.native_lib = native_lib.clone();
            let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
            let gate = prepare_fitq2_execution_gate(&args, &cfg, view, MountMode::DirectMount, sms)?;
            assert_eq!(
                gate.bank.draft_programs,
                MoeDrafter::program_names(&parsed),
                "{label}: gate must verify all 7 DFlash2 draft_bf16_* programs"
            );
            assert!(
                gate.bank.core_charges.draft_head.is_some(),
                "{label}: gate must admit trellis draft_head scratch"
            );
            assert!(
                gate.bank
                    .core_charges
                    .programs
                    .iter()
                    .all(|p| gate.bank.dense_core_programs.contains(p)),
                "{label}: dense_core_programs must cover core_charges.programs"
            );
        }

        // 2. Fail-closed CLI & gate checks:
        //    (a) `--draft` + `--mtp 1` refused cleanly.
        {
            let args_both = make_args(
                snap_dir.path(),
                &manifest,
                &["--local-experts", "--slots", "8", "--draft", draft_str, "--mtp", "1"],
            )?;
            let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
            let err = validate_qwen4_fitq2_cli_and_catalog(&args_both, &cfg, &view, MountMode::DirectMount)
                .unwrap_err();
            let msg = format!("{err:#}");
            assert!(
                msg.contains("--mtp") || msg.contains("MTP"),
                "combining --draft and --mtp must refuse cleanly, got: {msg}"
            );
        }

        //    (b) Missing `draft_bf16_*` program refuses `prepare_fitq2_execution_gate` before CUDA.
        {
            let mut doc: serde_json::Value = serde_json::from_slice(&fs::read(&manifest)?)?;
            let missing_prog = "draft_bf16_k10240_n2048";
            let before_len = doc["programs"].as_array().unwrap().len();
            doc["programs"]
                .as_array_mut()
                .unwrap()
                .retain(|p| p["name"] != missing_prog);
            assert_eq!(
                doc["programs"].as_array().unwrap().len(),
                before_len - 1,
                "fixture manifest must contain {missing_prog}"
            );
            let bad_manifest = bank_dir.path().join("PROGRAMS_no_dflash.json");
            fs::write(&bad_manifest, serde_json::to_vec(&doc)?)?;
            let args_bad = make_args(
                snap_dir.path(),
                &bad_manifest,
                &["--local-experts", "--slots", "8", "--draft", draft_str],
            )?;
            let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
            let err = prepare_fitq2_execution_gate(&args_bad, &cfg, view, MountMode::DirectMount, &[188])
                .unwrap_err();
            assert!(
                format!("{err:#}").contains(missing_prog),
                "missing draft program must name {missing_prog}, got: {err:#}"
            );
        }

        //    (d) `validate_qwen4_fitq2_preflight_estimate` enforces DFlash2 + draft_head budget.
        {
            let args_off = make_args(snap_dir.path(), &manifest, &["--local-experts", "--slots", "8"])?;
            let est_off = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
                args: &args_off,
                rtx_budgets: &[101_973_491_712],
                spark_budgets: &[],
                spark_reply: SparkReplyFormat::Bf16,
                mount_mode: MountMode::DirectMount,
                rank_sms: &[188],
            })?;
            let target_only_lb = est_off.memory.rtx_ranks[0].weight_and_workspace_lower_bound_bytes();

            let args_on = make_args(
                snap_dir.path(),
                &manifest,
                &["--local-experts", "--slots", "8", "--draft", draft_str],
            )?;
            let est_on = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
                args: &args_on,
                rtx_budgets: &[101_973_491_712],
                spark_budgets: &[],
                spark_reply: SparkReplyFormat::Bf16,
                mount_mode: MountMode::DirectMount,
                rank_sms: &[188],
            })?;
            let drafter = MoeDrafter::new(
                &est_on.catalog.geometry,
                &parsed,
                8,
                8,
                188,
                args_on.draft_kv_cache,
            )?;
            let draft_head_bytes: u64 = est_on
                .bank
                .core_charges
                .draft_requests()?
                .into_iter()
                .map(|(_, b)| b)
                .sum();
            let exact_on_lb = target_only_lb + drafter.bytes() + draft_head_bytes;
            // Passing `exact_on_lb - 1` must fail closed while `exact_on_lb` passes.
            let err = validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
                args: &args_on,
                rtx_budgets: &[exact_on_lb - 1],
                spark_budgets: &[],
                spark_reply: SparkReplyFormat::Bf16,
                mount_mode: MountMode::DirectMount,
                rank_sms: &[188],
            })
            .unwrap_err();
            assert!(
                format!("{err:#}").contains("external DFlash2"),
                "tight lower-bound budget must fail closed, got: {err:#}"
            );
            validate_qwen4_fitq2_preflight_estimate(&Fitq2PreflightEstimateRequest {
                args: &args_on,
                rtx_budgets: &[exact_on_lb],
                spark_budgets: &[],
                spark_reply: SparkReplyFormat::Bf16,
                mount_mode: MountMode::DirectMount,
                rank_sms: &[188],
            })?;
        }

        // 3. Live GPU admission + coordinator host admission + `fitq2_drafter_report` +
        //    reconciliation inputs across 1x RTX and 2x RTX.
        let total = 101_973_491_712u64;
        let preweight_free = 101_315_772_416u64;
        let module_bytes = 35_651_584u64;
        let live_host = HostMemory {
            total: 197 * (1u64 << 30),
            available: 160 * (1u64 << 30),
        };

        for (label, device_ids, cli) in [
            (
                "1rtx",
                vec![0i32],
                vec![
                    "--local-experts",
                    "--slots",
                    "8",
                    "--max-context-tokens",
                    "131072",
                    "--pool-tokens",
                    "131072",
                    "--draft",
                    draft_str,
                ],
            ),
            (
                "2rtx",
                vec![0i32, 1i32],
                vec![
                    "--local-experts",
                    "--split-device",
                    "1",
                    "--slots",
                    "8",
                    "--max-context-tokens",
                    "131072",
                    "--pool-tokens",
                    "131072",
                    "--draft",
                    draft_str,
                ],
            ),
        ] {
            let mut args = make_args(snap_dir.path(), &manifest, &cli)?;
            args.native_lib = native_lib.clone();
            args.prefill_rows = 4096;
            let sms = vec![188usize; device_ids.len()];
            let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
            let live = prepare_fitq2_execution_gate(&args, &cfg, view, MountMode::DirectMount, &sms)?;
            let table = Qwen4Fitq2MemoryTable::build(
                &live.catalog,
                &live.topology,
                None,
                args.fitq_prefill,
                Some(&args.manifest),
                live.spark_reply,
            )?;
            let drafter = MoeDrafter::new(
                &cfg,
                &parsed,
                8,
                8,
                188,
                args.draft_kv_cache,
            )?;
            let rtx_samples = vec![
                Fitq2LiveRtxSample::with_startup_measurements(
                    preweight_free,
                    total,
                    0,
                    module_bytes,
                );
                device_ids.len()
            ];

            // Mismatched `draft: None` with `args.draft.is_some()` must fail closed.
            let mismatch_gpu = admit_fitq2_live_memory_with_host_memory(
                &args,
                &live,
                &table,
                &rtx_samples,
                None,
                live_host,
                None,
            )
            .unwrap_err();
            assert!(
                format!("{mismatch_gpu:#}").contains("external DFlash2"),
                "{label}: mismatched GPU draft admission must fail closed, got: {mismatch_gpu:#}"
            );

            let (layout, _) = admit_fitq2_live_memory_with_host_memory(
                &args,
                &live,
                &table,
                &rtx_samples,
                None,
                live_host,
                Some(Fitq2DraftAdmission::ExternalDflash(&drafter)),
            )?;
            let pool = usize::try_from(layout.devices[0].kv_tokens)?;

            // Verify `fitq2_drafter_report` matches exact rank-0 DrafterLayout + backing slack.
            let report = crate::families::qwen4::admission::fitq2_drafter_report(
                &device_ids,
                &layout,
                Fitq2DraftAdmission::ExternalDflash(&drafter),
                &live.bank.core_charges,
            )?;
            assert_eq!(report.kind, DraftKind::Dflash2, "{label}");
            assert_eq!(report.placement, Some(DraftPlacement::Whole), "{label}");
            assert_eq!(report.ranks, vec![DraftRank::CudaRank(0)], "{label}");
            assert_eq!(report.lead, Some(DraftRank::CudaRank(0)), "{label}");
            let mut expected_reqs: Vec<u64> = live
                .bank
                .core_charges
                .draft_requests()?
                .into_iter()
                .map(|(_, b)| b)
                .collect();
            for (_, _, reqs) in drafter.owners() {
                expected_reqs.extend(reqs);
            }
            let expected_report_bytes =
                expected_reqs.iter().sum::<u64>() + independent_backing_slack(expected_reqs)?;
            assert_eq!(
                report.arena_bytes,
                vec![expected_report_bytes],
                "{label}: DrafterLayout arena_bytes must equal exact Drafter + draft_head + backing slack"
            );

            // Verify reconciliation inputs keep `other_bytes == 0` on every rank.
            let gpus: Vec<RuntimeSample> = device_ids
                .iter()
                .map(|&dev| RuntimeSample {
                    device: dev,
                    total_bytes: total,
                    free_bytes: preweight_free,
                    context_bytes: total - preweight_free,
                    module_bytes,
                    sms: 188,
                    arch: "sm_120".into(),
                    driver: "13.2".into(),
                })
                .collect();
            let policy = MemoryPolicy::default();
            let onboard = vec![(0..live.topology.onboard_layers).collect::<Vec<_>>(); device_ids.len()];
            let prefill = PrefillShape { rows: 4096, waves: 1 };
            let inputs = crate::families::qwen4::admission::build_allocating_reconciliation_inputs(
                cfg.family_id(),
                &args,
                &gpus,
                &layout,
                &policy,
                131_072,
                prefill,
                &onboard,
                0,
                None,
                &[],
                None,
            )?;
            for rank in 0..device_ids.len() {
                let owners: DeviceBreakdown =
                    serde_json::from_value(inputs[format!("device.rtx{rank}")].clone())?;
                assert_eq!(owners.other_bytes, 0, "{label} rtx{rank} other_bytes != 0");
            }

            // Host admission with external DFlash2: succeeds with ample RAM, fails closed on
            // mismatched `draft: None`, and fails closed when available RAM is 1 byte short of
            // `peak_required_bytes + reserve`.
            let checkpoint = fitq2_exact_checkpoint(&live.view, cfg.layers)?;
            let mismatch_host = admit_fitq2_host_memory_with_sample(
                &args,
                &cfg,
                &checkpoint,
                &live,
                pool,
                131_072,
                live_host,
                None,
            )
            .unwrap_err();
            assert!(
                format!("{mismatch_host:#}").contains("external DFlash2"),
                "{label}: mismatched host draft admission must fail closed, got: {mismatch_host:#}"
            );

            let admitted_host = admit_fitq2_host_memory_with_sample(
                &args,
                &cfg,
                &checkpoint,
                &live,
                pool,
                131_072,
                live_host,
                Some(Fitq2HostDraft::ExternalDflash(&drafter)),
            )?;
            let reserve_bytes = live_host.available - admitted_host.budget_available_bytes;
            let exact_avail = admitted_host.peak_required_bytes + reserve_bytes;
            admit_fitq2_host_memory_with_sample(
                &args,
                &cfg,
                &checkpoint,
                &live,
                pool,
                131_072,
                HostMemory {
                    total: live_host.total,
                    available: exact_avail,
                },
                Some(Fitq2HostDraft::ExternalDflash(&drafter)),
            )?;
            let short_host = admit_fitq2_host_memory_with_sample(
                &args,
                &cfg,
                &checkpoint,
                &live,
                pool,
                131_072,
                HostMemory {
                    total: live_host.total,
                    available: exact_avail - 1,
                },
                Some(Fitq2HostDraft::ExternalDflash(&drafter)),
            )
            .unwrap_err();
            let msg = format!("{short_host:#}");
            assert!(
                msg.contains("host admission")
                    && msg.contains("qwen.host.fitq2.dflash2.prefetch")
                    && msg.contains("qwen.host.fitq2.dflash2.pinned"),
                "{label}: 1-byte-short host RAM must fail closed naming DFlash2 host owners, got: {msg}"
            );
        }
        Ok(())
    }

    /// #1093 contract check: verify `dflash.rs` uses `TargetProjection::Native` (no unused
    /// cuBLAS handle) for `Qwen4Head::Trellis`, `engine.rs` records `tap_entry` across decode/
    /// verify/prefill/placed paths, and `with_fitq2_moe_engine_media` installs `Qwen4Dflash`
    /// after `bind_compact_core` and `prepare_prefill_units`.
    #[test]
    fn fitq2_dflash2_native_projection_taps_and_install_order_contract() {
        let dflash_src = include_str!("dflash.rs");
        let load_fn = dflash_src
            .split("pub(super) fn load(")
            .nth(1)
            .expect("Qwen4Dflash::load");
        let match_head = load_fn
            .split("let target_projection = match &engine.weights.head {")
            .nth(1)
            .and_then(|s| s.split("};").next())
            .expect("target_projection match");
        assert!(
            match_head.contains("Qwen4Head::Trellis(_)")
                && match_head.contains("TargetProjection::Native"),
            "FITQ 2.0 trellis head must select TargetProjection::Native to avoid an uncharged cuBLAS handle"
        );

        let engine_src = include_str!("engine.rs");
        assert_eq!(
            engine_src.matches("self.tap_entry(").count(),
            3,
            "Qwen4Engine must invoke self.tap_entry across all three layer entry sites (enter posted, enter non-posted, enter_normed)"
        );

        let mod_src = include_str!("mod.rs");
        let fitq2_fn = mod_src
            .split("fn with_fitq2_moe_engine_media<T>(")
            .nth(1)
            .and_then(|s| s.split("fn resolve_flash_next_engram_plan(").next())
            .expect("with_fitq2_moe_engine_media");
        let bind_pos = fitq2_fn.find("engine.bind_compact_core(").expect("bind_compact_core");
        let prefill_pos = fitq2_fn.find("engine.prepare_prefill_units()?").expect("prepare_prefill_units");
        let install_pos = fitq2_fn.find("engine.install_dflash(dflash)?").expect("install_dflash");
        let release_pos = fitq2_fn.find("release_load_staging").expect("release_load_staging");
        assert!(
            bind_pos < prefill_pos && prefill_pos < install_pos && install_pos < release_pos,
            "FITQ 2.0 startup must install DFlash2 after bind_compact_core + prepare_prefill_units and before release_load_staging"
        );
        assert!(
            fitq2_fn.contains("admission::fitq2_drafter_report("),
            "FITQ 2.0 startup must publish DrafterLayout via admission::fitq2_drafter_report"
        );
    }

    /// Issue `#1094`: live startup with `--pool-tokens 0` (`Auto`) on 1× RTX PRO 6000 grows the
    /// KV pool past `DEFAULT_GPU_KV_TOKENS` (`2 << 20`) into remaining free RTX memory (~6.5M-7.1M
    /// tokens across 3bpw / K3.5 / 4bpw), passes `admit_fitq2_host_memory_with_sample` at the
    /// grown pool width, and reconciles cleanly with `other_bytes == 0`.
    #[test]
    fn fitq2_live_auto_kv_pool_grows_past_2m_and_reconciles_cleanly() -> Result<()> {
        use crate::shared::memory_report::reconcile;
        use cuteafd_core::{
            memory_layout::{Category, DRIVER_PAGE_TABLES_GROUP},
            memory_policy::{DeviceBreakdown, MemoryPolicy},
            serving_capacity::DEFAULT_GPU_KV_TOKENS,
        };
        use cuteafd_loader_placement::placement::{
            planner::{PrefillShape, ALLOCATION_GRANULARITY_GROUP},
            RuntimeSample,
        };
        use std::collections::BTreeMap;

        let total = 101_973_491_712u64;
        let preweight_free = 101_298_995_200u64;
        let preweight_occupied = total - preweight_free;
        let module_bytes = 88_080_384u64;
        let live_host = HostMemory {
            total: 197_356_064_768,
            available: 148_105_875_456,
        };

        for (label, fixture_spec, bank_class) in [
            (
                "3bpw",
                Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
                SlotClass::M,
            ),
            (
                "K3.5",
                Qwen4Fitq2FixtureSpec::for_flat(FITQ_Q2K3P5),
                SlotClass::M,
            ),
            (
                "4bpw",
                Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_4BPW_PAIR),
                SlotClass::X,
            ),
        ] {
            let snap_dir = tempfile::tempdir()?;
            write_qwen4_fitq2_snapshot(snap_dir.path(), &fixture_spec)?;
            let bank_dir = tempfile::tempdir()?;
            let manifest = install_fitq2_program_bank(
                bank_dir.path(),
                bank_class,
                true,
                false,
                1,
                true,
            )?;
            let native_lib = bank_dir.path().join("libcuteafd_native.so");
            fs::write(&native_lib, b"fitq2-auto-grow-1094-native")?;

            let cfg = Qwen4Config::read(snap_dir.path())?;
            let mut args = make_args(
                snap_dir.path(),
                &manifest,
                &[
                    "--local-experts",
                    "--slots",
                    "16",
                    "--max-context-tokens",
                    "262144",
                    "--pool-tokens",
                    "0",
                ],
            )?;
            args.native_lib = native_lib;
            args.prefill_rows = 4096;
            let mut prefix = make_prefix_args(&[])?;
            prefix.resolve_entries(16);
            args.planner_mark_rule = Some(prefix.mark_rule(16));
            args.planner_host_prefix = Some((prefix, 16));

            let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
            let exact_ckpt = fitq2_exact_checkpoint(&view, cfg.layers)?;
            let live =
                prepare_fitq2_execution_gate(&args, &cfg, view, MountMode::DirectMount, &[188])?;
            let table = Qwen4Fitq2MemoryTable::build(
                &live.catalog,
                &live.topology,
                None,
                args.fitq_prefill,
                Some(&args.manifest),
                live.spark_reply,
            )?;
            let (layout, _) = MemoryPolicy::default().scoped(|| {
                admit_fitq2_live_memory_with_host_memory(
                    &args,
                    &live,
                    &table,
                    &[Fitq2LiveRtxSample::with_startup_measurements(
                        preweight_free,
                        total,
                        0,
                        module_bytes,
                    )],
                    None,
                    live_host,
                    None,
                )
            })?;
            assert!(
                layout.pool_tokens > DEFAULT_GPU_KV_TOKENS && layout.pool_tokens > 5_500_000,
                "{label}: live Auto KV pool ({}) must grow into free RTX memory (> 5.5M)",
                layout.pool_tokens
            );
            let d0 = &layout.devices[0];
            assert!(d0.used_bytes() <= d0.capacity_bytes, "{label}");
            assert!(
                d0.items
                    .iter()
                    .any(|i| i.group == DRIVER_PAGE_TABLES_GROUP && i.bytes > 0),
                "{label}"
            );
            assert!(
                d0.items
                    .iter()
                    .any(|i| i.group == ALLOCATION_GRANULARITY_GROUP && i.bytes > 0),
                "{label}"
            );
            assert!(
                d0.items
                    .iter()
                    .any(|i| i.category == Category::Kv && i.group == "GQA KV record pool" && i.bytes > 0),
                "{label}"
            );

            // Host admission must also succeed cleanly at the grown ~6.5M-7.1M pool width.
            let admitted_host = admit_fitq2_host_memory_with_sample(
                &args,
                &cfg,
                &exact_ckpt,
                &live,
                usize::try_from(layout.pool_tokens)?,
                262_144,
                live_host,
                None,
            )?;
            assert!(admitted_host.peak_required_bytes <= admitted_host.budget_available_bytes);

            let gpu0 = RuntimeSample {
                device: 0,
                total_bytes: total,
                free_bytes: preweight_free,
                context_bytes: preweight_occupied,
                module_bytes,
                sms: 188,
                arch: "sm_120".into(),
                driver: "13.2".into(),
            };
            let policy = MemoryPolicy::default();
            let onboard = vec![(0..live.topology.onboard_layers).collect::<Vec<_>>()];
            let prefill = PrefillShape { rows: 4096, waves: 1 };
            let inputs = crate::families::qwen4::admission::build_allocating_reconciliation_inputs(
                cfg.family_id(),
                &args,
                &[gpu0],
                &layout,
                &policy,
                262_144,
                prefill,
                &onboard,
                0,
                None,
                &[],
                None,
            )?;
            let rtx0_owners: DeviceBreakdown =
                serde_json::from_value(inputs["device.rtx0"].clone())?;
            assert_eq!(rtx0_owners.other_bytes, 0, "{label}");
            assert_eq!(
                inputs["kv_geometry"]["capacity_tokens"].as_u64(),
                Some(layout.pool_tokens),
                "{label}"
            );

            // Simulated ready measurement equal to ready-resident charged bytes must qualify cleanly.
            let ready_resident_used: u64 = d0
                .items
                .iter()
                .filter(|i| i.lifetime == cuteafd_core::memory_layout::ItemLifetime::ReadyResident)
                .map(|i| i.bytes)
                .sum();
            let mut snap = serde_json::json!({
                "schema_version": 1, "ready": null, "first_request": null, "qualification": null
            });
            let report = reconcile::capture_and_qualify_with(
                &mut snap,
                "ready",
                &inputs,
                &BTreeMap::new(),
                &|_| {
                    Ok(Some((
                        usize::try_from(total - ready_resident_used)?,
                        usize::try_from(total)?,
                        0,
                    )))
                },
                &|_, _| Some((0, 0)),
            )
            .context("ready capture must produce qualification report")?;
            assert!(report.passed, "{label}: ready qualification failed: {:?}", report.violations);
            assert_eq!(snap["ready"]["devices"][0]["beyond_half_padding"], false, "{label}");
            assert_eq!(snap["ready"]["devices"][0]["owners"]["other_bytes"], 0, "{label}");
        }
        Ok(())
    }

    /// #1053 (a4), (g): a Qwen4 slot package (3 codes, and layers on 3, 2 and 1 codes) builds its
    /// startup binding: the verified bank, the staging plan bound to it, every RTX layer's slot
    /// residency and the rank arena, and each Spark rank's rank plan. Every program the launch binds,
    /// decode and prefill, passes the executor's checks on the RTX preflight and the Spark admission.
    #[test]
    fn slot_package_builds_startup_binding_and_passes_every_execution_gate() -> Result<()> {
        use cuteafd_loader_io::formats::{
            exl3_storage::{FITQ_FQ1P25, FITQ_FQ1P75},
            fitq2::slots::{SlotClass, SlotPrograms},
        };
        use cuteafd_loader_placement::formats::fitq2::{ExpertTileOrder, Fitq2RoutedAbi};
        use cuteafd_loader_qwen4::families::qwen4::fitq2::{
            test_fixture::install_fitq2_slot_program_bank, Qwen4Fitq2StagingPlan,
        };
        let snap = tempfile::tempdir()?;
        let mut spec = Qwen4Fitq2FixtureSpec::for_flat(FITQ_FQ1P25);
        spec.routed_codes = vec![FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2];
        spec.down_code_shift = 1;
        spec.layer_routed_codes = [(1, vec![FITQ_FQ1P25, FITQ_FQ2]), (2, vec![FITQ_FQ1P75])].into();
        write_qwen4_fitq2_snapshot(snap.path(), &spec)?;
        let cfg = Qwen4Config::read(snap.path())?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_slot_program_bank(bank_dir.path(), SlotClass::M, ExpertTileOrder::InputMajor)?;

        // The slot fixture has routed INT8 programs but no dense INT8 bank.
        let auto = make_args(snap.path(), &manifest, &["--local-experts"])?;
        let view = CheckpointView::select(snap.path(), CoreView::Original)?;
        let err = prepare_fitq2_execution_gate(&auto, &cfg, view, MountMode::DirectMount, &[188]).err()
            .context("auto accepted an incomplete INT8 bank")?;
        assert!(format!("{err:#}").contains("only some of the INT8 decode programs"), "{err:#}");

        // 1 RTX, all layers local.
        let args = make_args(snap.path(), &manifest, &["--local-experts", "--exl3-decode", "exact"])?;
        let view = CheckpointView::select(snap.path(), CoreView::Original)?;
        let (catalog, topology) = validate_qwen4_fitq2_cli_and_catalog(&args, &cfg, &view, MountMode::DirectMount)?;
        assert_eq!(catalog.routed, SlotPrograms { class: SlotClass::M, c6_decode: true });
        let bank = verify_program_bank(&catalog, &topology, &manifest, args.fitq_prefill, SparkReplyFormat::Bf16,
            &[188])?;
        let staging = Qwen4Fitq2StagingPlan::build(&view, &catalog, &topology, None, bank.resolved_prefill,
            bank.tile_order)?;
        staging.verify_binding(&view, &catalog, &topology, &bank)?;
        let residencies = staging.rtx_routed[0].iter()
            .map(|(layer, plan)| shared_exl3_fitq2::residency_for_fitq2_layer(V41Exl3Layer::Backbone(*layer), plan))
            .collect::<Result<Vec<_>>>()?;
        let tiers = |layer: usize| residencies[layer].tiers.clone();
        assert!(residencies.iter().all(|r| r.fitq2_abi == Fitq2RoutedAbi::Slots));
        assert_eq!((tiers(0), tiers(1), tiers(2)),
            (vec![FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2], vec![FITQ_FQ1P25, FITQ_FQ2], vec![FITQ_FQ1P75]));
        let plans = staging.rtx_routed[0].iter().map(|(_, plan)| plan).collect::<Vec<_>>();
        shared_exl3_fitq2::rank_arena_layout(0, "fitq2", &plans)?;
        let rtx = bank_dir.path().join("exl3").join(catalog.package_name()).join("rtx-tp1");
        let refs = residencies.iter().collect::<Vec<_>>();
        for program in ["m1", "m1-c6", "m80-c6", "m128", "m256", "m4096", "m256-a8", "m16-a8-decode"] {
            Exl3Execution::validate_planned_residencies(&rtx.join(program), &refs, ExpertGeometry::QWEN4_MOE)
                .with_context(|| program.to_string())?;
        }
        let programs = topology.routed_programs(catalog.routed, bank.resolved_prefill.rtx_routed);
        assert_eq!([1, 80, 128, 256].map(|cap| programs.export(cap)), ["m1-c6", "m80-c6", "m128", "m256-a8"]);
        prepare_fitq2_execution_gate(&args, &cfg, view, MountMode::DirectMount, &[188])?;

        // 1 RTX + 2 Sparks, all layers remote: the rank plans bind slot layers, and the Spark
        // admission checks every program. A separated coordinator prices the workers offline.
        let args = make_args(snap.path(), &manifest, &["--peers", &spark_peers(2), "--exl3-decode", "rtx:int8"])?;
        let view = CheckpointView::select(snap.path(), CoreView::Original)?;
        let (catalog, topology) = validate_qwen4_fitq2_cli_and_catalog(&args, &cfg, &view, MountMode::DirectMount)?;
        let topology = topology.with_decode(&catalog, args.fitq_decode.opt_in())?;
        let bank = verify_program_bank(&catalog, &topology, &manifest, args.fitq_prefill, SparkReplyFormat::Bf16,
            &[188])?;
        assert!(bank.spark_bank_verified_locally);
        let staging = Qwen4Fitq2StagingPlan::build(&view, &catalog, &topology, None, bank.resolved_prefill,
            bank.tile_order)?;
        for (rank, layers) in staging.spark_routed.iter().enumerate() {
            let refs = layers.iter().map(|(layer, plan)| (*layer, plan)).collect::<Vec<_>>();
            crate::shared::memory::push_exl3::Fitq2RankPlan::new(&refs, 2, rank, 256, usize::MAX)?;
        }
        prepare_fitq2_execution_gate(&args, &cfg, view, MountMode::DirectMount, &[188])?;

        // Without --exl3-decode the experts on the Sparks run INT8, with the workers' programs beside the
        // coordinator's and without them.
        add_int8_decode_cores(&manifest)?;
        let auto = make_args(snap.path(), &manifest, &["--peers", &spark_peers(2)])?;
        let gate = |args: &EngineArgs| -> Result<OpenedFitq2> {
            let view = CheckpointView::select(snap.path(), CoreView::Original)?;
            prepare_fitq2_execution_gate(args, &cfg, view, MountMode::DirectMount, &[188])
        };
        let opened = gate(&auto)?;
        assert_eq!((opened.topology.decode, opened.bank.spark_bank_verified_locally), (fitq_decode::Decode::INT8, true));
        for rank in 0..2 {
            std::fs::remove_dir_all(rtx.with_file_name(format!("tp2-rank{rank}")))?;
        }
        let opened = gate(&auto)?;
        assert_eq!((opened.topology.decode, opened.bank.spark_bank_verified_locally), (fitq_decode::Decode::INT8, false));
        assert_eq!(gate(&args)?.topology.decode.routed, Policy::Int8);
        Ok(())
    }

    /// `#1623` R2 Finding 2: verifies Qwen4 MoE native FITQ 2.0 host admission
    /// (`admit_fitq2_host_memory_with_sample_and_spark_units`) refuses missing Spark capacity
    /// units under `KV_TIER=spark`, finalizes `host.kv_tier_host` and `facts.allocations`
    /// (`host.prefix.*` bytes and sorted chunk sizes) from actual small Spark capacity (not
    /// hardcoded 128 GiB presolve!), and honors CLI `--prefix-cache-min-tokens 8192`.
    #[test]
    fn fitq2_host_admission_finalizes_small_spark_capacity_and_cli_min_tokens_8192() -> Result<()> {
        use cuteafd_core::prefix::KvTierPlanMode;
        use cuteafd_loader_placement::placement::planner::Location;

        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            SlotClass::M,
            true,
            false,
            1,
            true,
        )?;
        let cfg = Qwen4Config::read(snap_dir.path())?;
        let ample_host = HostMemory {
            total: 256 << 30,
            available: 200 << 30,
        };
        let peers2 = spark_peers(2);
        let base_args = make_args(snap_dir.path(), &manifest, &["--peers", peers2.as_str()])?;
        let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let live = prepare_fitq2_execution_gate(
            &base_args,
            &cfg,
            view,
            MountMode::DirectMount,
            &[188],
        )?;
        let mut checkpoint = fitq2_exact_checkpoint(&live.view, cfg.layers)?;
        attach_ple_shards(&mut checkpoint, cfg.ple_layers[0], DType::F8E4M3, &[1024], 128);

        let prefix_chunks = |admitted: &Fitq2AdmittedHost| -> Result<Vec<u64>> {
            let mut chunks: Vec<u64> = admitted
                .host
                .components(admitted.pool_units)?
                .into_iter()
                .filter_map(|c| match c.kind {
                    cuteafd_loader_placement::placement::planner::ComponentKind::Allocation {
                        template,
                        ..
                    } if template.location == Location::PINNED
                        && template.id.starts_with("qwen.host.prefix.") =>
                    {
                        c.bytes.at(admitted.pool_units).ok()
                    }
                    _ => None,
                })
                .collect();
            chunks.sort_unstable();
            Ok(chunks)
        };

        // 1. KV_TIER=spark without finalized spark_kv_units must fail closed.
        let mut args_missing = base_args.clone();
        let mut prefix_spark = make_prefix_args(&[
            "--kv-tier", "spark",
            "--host-cache-bytes", "auto",
            "--prefix-cache-entries", "64",
            "--prefix-cache-min-tokens", "64",
        ])?;
        prefix_spark.resolve_entries(4);
        args_missing.planner_host_prefix = Some((prefix_spark.clone(), 4));
        assert!(
            admit_fitq2_host_memory_with_sample_and_spark_units(
                &args_missing, &cfg, &checkpoint, &live, 131_072, 65_536, ample_host, None, None, None,
            )
            .is_err(),
            "FITQ 2.0 KV_TIER=spark without finalized spark_kv_units must fail closed"
        );

        // 2. Small finalized Spark capacity (16 units) shrinks admitted mark vault strictly below
        //    large Spark capacity (8192 units) and matches `plan_kv_tier_host_vault_for_plan`!
        let small = admit_fitq2_host_memory_with_sample_and_spark_units(
            &args_missing, &cfg, &checkpoint, &live, 131_072, 65_536, ample_host, None, None, Some(16),
        )?;
        let large = admit_fitq2_host_memory_with_sample_and_spark_units(
            &args_missing, &cfg, &checkpoint, &live, 131_072, 65_536, ample_host, None, None, Some(8192),
        )?;
        let small_plan = small.host.kv_tier_host.context("small spark kv_tier_host")?;
        let large_plan = large.host.kv_tier_host.context("large spark kv_tier_host")?;
        let allow_rht = cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::is_public_rht128_i4mr(
            live.topology.rtx_ranks,
            live.topology.spark_ranks,
            args_missing.kv_format,
        );
        let mut geom = cuteafd_loader_qwen4::placement::families::qwen4::host::prefix_geometry_for_moe_rht128(
            &cfg, cfg.layers, false, args_missing.kv_format, allow_rht,
        )?;
        geom.mark_bytes += args_missing.mark_ring_bytes;
        let expected_small = cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
            KvTierPlanMode::Spark,
            small.host.prefix_quota,
            false,
            16,
            geom,
            64,
            Some(64),
        )?;
        assert_eq!(small_plan, expected_small);
        assert!(
            small_plan.total_pinned_bytes < large_plan.total_pinned_bytes,
            "FITQ 2.0 small Spark capacity (16 units) must shrink mark vault ({} vs {})",
            small_plan.total_pinned_bytes,
            large_plan.total_pinned_bytes
        );
        let mut expected_small_chunks = small_plan.pinned_chunk_sizes();
        expected_small_chunks.sort_unstable();
        assert_eq!(prefix_chunks(&small)?, expected_small_chunks);
        assert_eq!(
            large.peak_required_bytes - small.peak_required_bytes,
            large_plan.total_pinned_bytes - small_plan.total_pinned_bytes,
            "FITQ 2.0 admitted peak_required_bytes must track exact finalized kv_tier_host bytes"
        );

        // 3. Non-default CLI `--prefix-cache-min-tokens 8192` under both host-ddr5 and spark
        //    (plus 65536 on HostDdr5 where Qwen4 MoE's GDN mark ratio hits the 25% cap):
        for (tier_str, mode, units, high_min_str, high_min) in [
            ("host-ddr5", KvTierPlanMode::HostDdr5, None, "65536", 65536u64),
            ("spark", KvTierPlanMode::Spark, Some(256u64), "8192", 8192u64),
        ] {
            let run_fitq2 = |min_str: &str| -> Result<Fitq2AdmittedHost> {
                let mut a = base_args.clone();
                let mut p = make_prefix_args(&[
                    "--kv-tier", tier_str,
                    "--host-cache-bytes", "8GiB",
                    "--prefix-cache-entries", "64",
                    "--prefix-cache-min-tokens", min_str,
                ])?;
                p.resolve_entries(4);
                a.planner_host_prefix = Some((p, 4));
                admit_fitq2_host_memory_with_sample_and_spark_units(
                    &a, &cfg, &checkpoint, &live, 131_072, 65_536, ample_host, None, None, units,
                )
            };

            let adm_64 = run_fitq2("64")?;
            let adm_8192 = run_fitq2("8192")?;
            let adm_high = run_fitq2(high_min_str)?;
            let plan_64 = adm_64.host.kv_tier_host.context("64 plan")?;
            let plan_8192 = adm_8192.host.kv_tier_host.context("8192 plan")?;
            let plan_high = adm_high.host.kv_tier_host.context("high plan")?;
            assert_eq!(
                plan_8192,
                cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                    mode, adm_8192.host.prefix_quota, true, units.unwrap_or(0), geom, 64, Some(8192),
                )?
            );
            assert_eq!(
                plan_high,
                cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_for_plan(
                    mode, adm_high.host.prefix_quota, true, units.unwrap_or(0), geom, 64, Some(high_min),
                )?
            );
            assert!(
                plan_high.effective_tokens_per_mark > plan_64.effective_tokens_per_mark,
                "FITQ 2.0 {tier_str}: min_tokens={high_min} must raise effective_tokens_per_mark ({} vs {})",
                plan_high.effective_tokens_per_mark,
                plan_64.effective_tokens_per_mark
            );
            assert!(
                plan_high.mark_slots() < plan_64.mark_slots(),
                "FITQ 2.0 {tier_str}: min_tokens={high_min} must shrink mark slots ({} vs {})",
                plan_high.mark_slots(),
                plan_64.mark_slots()
            );
            let mut expected_8192 = plan_8192.pinned_chunk_sizes();
            expected_8192.sort_unstable();
            assert_eq!(prefix_chunks(&adm_8192)?, expected_8192);
            let mut expected_high = plan_high.pinned_chunk_sizes();
            expected_high.sort_unstable();
            assert_eq!(prefix_chunks(&adm_high)?, expected_high);
        }
        Ok(())
    }
}
