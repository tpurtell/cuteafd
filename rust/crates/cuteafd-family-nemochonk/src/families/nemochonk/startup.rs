//! NemoChonk measured serve startup: pre-weight inventory -> exact contract placement
//! (`other_bytes == 0` on RTX + all Sparks) -> concurrent Spark admission + weight/expert/state/page
//! mounting -> `check_usage` -> shared scheduler.
use super::{
    execution::{Mount, NemoChonkExecution},
    experts::{self, MtpExperts, MtpExpertsBackend, RoutedExperts, SparkExperts},
    mtp::MtpPages,
    options::Resolved,
    programs, ready, scheduler,
    serve::ServeArgs,
    state::{DsaPageLayout, GdpStateLayout},
    weights::RankWeights,
};
use crate::shared::{
    experts::{
        exl3::execution::{Exl3Modules, Exl3Prefill},
        fp8::Fp8Modules,
        rtx::{
            exl3::{fitq2::preload_fitq2_packages_modules, Exl3Tp2},
            RtxSelectionPolicy,
        },
    },
    inventory::{InventoryPhase, RuntimeInventory},
    memory::{
        device::{Allocation, Device, Stream},
        Tag,
    },
    placement::{load_while_admitting, Fitq2RemoteSparkRankInput, Fitq2SparkRankInput, SparkAdmission},
    prefix::{PrefixArgs, Reader},
    spark_intake::SparkLink,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_api::openai::{media::MediaPreparer, NativeRequest};
use cuteafd_core::{
    expert_cache::ExpertPrefillOnCard, memory_policy::MemoryPolicy, spark_reply, ExpertGeometry,
    SparkIngress,
};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_nemochonk::{
    families::nemochonk::{
        cache,
        config::NemoChonkConfig,
        fitq2,
        weights::{head_rank, RoutedBackend},
        workspace,
    },
    placement::families::nemochonk as recipe,
    plan::families::nemochonk as plan,
    serving_capacity::nemochonk_graphs,
};
use cuteafd_loader_placement::{
    formats::fp8_experts::{ExpertFormat, Fp8ExpertTensors},
    placement::{self, planner as p, OnboardSetting, SparkWorkingSet},
    OfficialV41Catalog,
};
use cuteafd_transport::{
    expert::SparkWorld, worker_selection::ModelAdmission, ExpertV2Dtype, TcpTransportConfig,
};
use cuteafd_loader_plan::plan::{
    encoder::{EncoderKind, EncoderPlacement},
    PlanInput,
};
use std::{
    collections::BTreeSet,
    rc::Rc,
    sync::{atomic::AtomicBool, Arc, Mutex},
};

/// Single static placement version for a launch: NemoChonk never relocates experts while serving.
const PLACEMENT_VERSION: u64 = 1;

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum LayoutError {
    #[error(transparent)]
    Capability(#[from] plan::ServingRefusal),
    #[error("--peers names one Spark endpoint twice")]
    RepeatedPeer,
    #[error("NemoChonk without Spark --peers requires onboarding all routed layers onto RTX")]
    PartialOnboard,
    #[error("NemoChonk --rtx-expert-layers {requested} exceeds {available} available routed layers")]
    ExcessOnboard { requested: usize, available: usize },
    #[error("NemoChonk checkpoint lacks ungated MXFP4 or EXL3/FITQ routed expert catalog")]
    MissingExperts,
}

#[derive(Clone, Copy)]
pub(super) struct Layout<'a> {
    pub peers: &'a [std::net::SocketAddr],
    pub onboard: OnboardSetting,
    pub routed_layers: usize,
    pub has_supported_experts: bool,
    pub replies: spark_reply::SparkReplyFormats,
    /// True when routed experts use FITQ/FITQ 2.0 (which disallows compressed Spark replies).
    pub routed_is_fitq: bool,
}

pub(super) fn check(resolved: &Resolved, layout: &Layout<'_>) -> Result<(), LayoutError> {
    plan::check_serving_capabilities(&plan::ServingRequest {
        gpus: resolved.ranks(),
        sparks: layout.peers.len(),
        has_vision: resolved.has_vision(),
        kv: resolved.kv,
        decode_rows: resolved.decode_rows as u64,
        decode_graphs: resolved.decode_graphs,
        spark_replies: layout.replies,
        prefill_waves: resolved.prefill.waves,
    })?;
    if !layout.has_supported_experts {
        return Err(LayoutError::MissingExperts);
    }
    if layout.peers.iter().collect::<BTreeSet<_>>().len() != layout.peers.len() {
        return Err(LayoutError::RepeatedPeer);
    }
    if layout.routed_is_fitq {
        let sparks = layout.peers.len();
        if sparks > 0 && layout.replies.can_compress() {
            return Err(LayoutError::Capability(plan::ServingRefusal::Exl3SparkReplies));
        }
    }
    if let OnboardSetting::Layers(n) = layout.onboard {
        if n > layout.routed_layers {
            return Err(LayoutError::ExcessOnboard {
                requested: n,
                available: layout.routed_layers,
            });
        }
        if layout.peers.is_empty() && n < layout.routed_layers {
            return Err(LayoutError::PartialOnboard);
        }
    }
    Ok(())
}

pub(super) struct Request<'a> {
    pub args: &'a ServeArgs,
    pub input: &'a PlanInput,
    pub cfg: &'a NemoChonkConfig,
    pub resolved: Resolved,
    pub prefix: PrefixArgs,
}

pub(super) struct Runtime<'r, 'a> {
    pub adapter: &'r scheduler::Adapter<'r, 'a, NemoChonkExecution<'a>>,
    pub resolved: &'r Resolved,
    pub prefix: &'r PrefixArgs,
    pub onboard_layers: usize,
    /// Whether routed experts run on the cards (onboarded layers, or the drafter's EXL3 experts) and on Sparks.
    pub rtx_experts: bool,
    pub rtx_trunk_experts: bool,
    pub spark_experts: bool,
    pub vision_placement: Option<EncoderPlacement>,
    pub media_encoder: crate::shared::qwen::Encoder,
    pub media_preparer: Option<Arc<MediaPreparer>>,
    pub media_cache_bytes: usize,
    pub check_usage: &'r dyn Fn() -> Result<()>,
}

/// Enforce exact physical Spark rank agreement between launcher `--vision-peer-ranks`
/// and the live placement solve before connecting to remote vision encoders.
pub(super) fn verify_vision_placement(
    resolved: &Resolved,
    vision_peers: &[std::net::SocketAddr],
    placement: Option<&EncoderPlacement>,
) -> Result<()> {
    if let Some(expected_ranks) = resolved.vision_peer_ranks.as_deref() {
        let actual_ranks = placement
            .map(EncoderPlacement::spark_ranks)
            .unwrap_or_default();
        ensure!(
            actual_ranks == expected_ranks,
            "NemoChonk solved vision Spark ranks {actual_ranks:?} differ from --vision-peer-ranks {expected_ranks:?}"
        );
    }
    if let Some(vp) = placement.filter(|p| matches!(p.kind, EncoderKind::Spark { .. })) {
        let ranks = vp.spark_ranks();
        ensure!(
            vision_peers.len() == ranks.len(),
            "NemoChonk Spark vision requires {} --vision-peers for ranks {ranks:?}, got {}",
            ranks.len(),
            vision_peers.len()
        );
        if ranks.len() > 1 {
            let bound = resolved
                .vision_peer_ranks
                .as_deref()
                .context("NemoChonk multi-replica Spark vision requires --vision-peer-ranks")?;
            ensure!(
                bound == ranks.as_slice(),
                "NemoChonk solved vision Spark ranks {ranks:?} differ from --vision-peer-ranks {bound:?}"
            );
        }
    }
    Ok(())
}

fn check_device(info: &cuteafd_ffi::CuteafdCudaDeviceInfo) -> Result<()> {
    ensure!(
        info.cuda_available != 0
            && info.integrated == 0
            && (info.compute_capability_major, info.compute_capability_minor) == (12, 0),
        "NemoChonk requires discrete SM120 RTX GPUs"
    );
    Ok(())
}

fn geometry(cfg: &NemoChonkConfig, catalog: &OfficialV41Catalog) -> Result<ExpertGeometry> {
    let expected = recipe::geometry(cfg);
    let routed = catalog.routed_experts().geometry()?;
    ensure!(
        routed == expected,
        "NemoChonk expert catalog geometry {routed:?} differs from config {expected:?}"
    );
    Ok(expected)
}

fn prefix_budget(
    cfg: &NemoChonkConfig,
    resolved: &Resolved,
    prefix: &PrefixArgs,
    total: u64,
) -> Result<cache::PrefixBudget> {
    let rule = prefix.mark_rule(resolved.concurrency);
    let geometry = cache::prefix_geometry(
        cfg, resolved.ranks(), resolved.kv, resolved.mtp > 0, resolved.decode_rows as u64,
    )?;
    cache::prefix_budget(
        geometry,
        total,
        cache::PrefixRequest {
            context: resolved.context as u64,
            slots: resolved.concurrency as u64,
            entries: rule.entries as u64,
            mark_budget: rule.budget_bytes,
            host_bytes: match prefix.host_cache_bytes {
                crate::shared::prefix::HostBudget::Auto => None,
                crate::shared::prefix::HostBudget::Bytes(bytes) => Some(bytes),
            },
            placement: prefix.host_cache_placement.into_mode(),
            kv_tier: prefix.kv_tier.into_plan_mode(),
        },
    )
}

fn onboard_pin(setting: OnboardSetting, routed_layers: usize, has_sparks: bool) -> p::Pin<u64> {
    match setting {
        OnboardSetting::Auto => {
            if has_sparks {
                p::Pin::Auto
            } else {
                p::Pin::Exact(routed_layers as u64)
            }
        }
        OnboardSetting::All => p::Pin::Exact(routed_layers as u64),
        OnboardSetting::Layers(count) => p::Pin::Exact(count as u64),
    }
}

/// Which expert CUDA module bundles to preload inside `InventoryPhase::PreWeight`.
///
/// MTP draft experts always run locally on `head_rank`, so EXL3 MTP modules preload even
/// when trunk RTX onboarding is disabled (`onboard == 0` / `!onboard_may_run`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ExpertModulePreloadPlan {
    trunk_fp8: bool,
    trunk_exl3_rows: Option<usize>,
    mtp_fp8: bool,
    mtp_exl3_rows: Option<usize>,
}

impl ExpertModulePreloadPlan {
    fn resolve(
        onboard_may_run: bool,
        routed_backend: &RoutedBackend,
        drafting: bool,
        mtp_is_exl3: bool,
        max_expert_rows: usize,
        decode_rows: usize,
    ) -> Self {
        Self {
            trunk_fp8: onboard_may_run && matches!(routed_backend, RoutedBackend::Mxfp4),
            trunk_exl3_rows: (onboard_may_run && routed_backend.is_exl3())
                .then_some(max_expert_rows),
            mtp_fp8: drafting && !mtp_is_exl3,
            mtp_exl3_rows: (drafting && mtp_is_exl3).then_some(decode_rows),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn settings(
    args: &ServeArgs,
    cfg: &NemoChonkConfig,
    resolved: &Resolved,
    budget: cache::PrefixBudget,
    host_total: u64,
    rtx_expert_workspace: Option<workspace::RtxExpertWorkspace>,
    mtp_expert_workspace: Option<workspace::RtxExpertWorkspace>,
    trellis_plans: Option<&[workspace::TrellisScratchBytes]>,
    spark_exl3_workspaces: Option<Vec<cuteafd_core::expert_geometry::SparkWorkspaceBytes>>,
    kv_tier_host: Option<cuteafd_core::prefix::KvTierHostVaultPlan>,
) -> recipe::Settings {
    let context = resolved.context as u64;
    let pinned = args.engine.max_context.is_some_and(|t| t > 0);
    let media_cache_bytes = resolved
        .media_cache_bytes
        .unwrap_or((8u64 << 30).min(host_total / 20));
    recipe::Settings {
        context: p::Context::resolve(context, pinned.then_some(context)),
        pool: args.pool_tokens,
        target: None,
        slots: resolved.concurrency as u64,
        marks: budget.marks,
        decode_rows: resolved.decode_rows as u64,
        device_sampling: args.token_select == crate::shared::token_io::SelectPlacement::Device,
        prefill: p::PrefillShape {
            rows: resolved.prefill.unit_rows,
            waves: resolved.prefill.waves,
        },
        kv: resolved.kv,
        onboard: onboard_pin(
            args.rtx_expert_layers,
            cfg.moe_blocks().len(),
            !args.peers.is_empty(),
        ),
        mtp: resolved.mtp > 0,
        vision: resolved.vision,
        vision_replicas: resolved.vision_replicas,
        vision_peer_ranks: resolved.vision_peer_ranks.clone(),
        media_cache_bytes,
        graphs: resolved.decode_graphs,
        host_prefix: budget.host_prefix,
        replies: spark_reply::requested(),
        weight_limit: None,
        peer_diagnostics: cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics(),
        rtx_expert_workspace,
        mtp_expert_workspace,
        fitq_prefill: resolved.fitq_prefill,
        fitq_decode: resolved.fitq_decode,
        trellis_scratch: trellis_plans.map(|plans| plans.iter().map(|t| t.body).collect()),
        head_trellis_scratch: trellis_plans.and_then(|plans| plans.iter().map(|t| t.head).max()),
        mtp_trellis_scratch: trellis_plans.and_then(|plans| plans.iter().map(|t| t.mtp).max()),
        spark_exl3_workspaces,
        partial_expert_cache: None,
        dmabuf_kv: args.engine.prefix.kv_tier.into_mode().uses_spark(),
        kv_tier_host,
    }
}

fn budgets(
    gpus: &[cuteafd_core::RuntimeSample],
    sparks: &[u64],
    host: (u64, u64),
    headroom: u64,
) -> Vec<p::Budget> {
    let (total, available) = host;
    let mut out: Vec<p::Budget> = gpus
        .iter()
        .enumerate()
        .map(|(rank, gpu)| p::Budget {
            id: format!("rtx{rank}"),
            locations: vec![p::Location::coordinator(rank as u8)],
            physical_bytes: gpu.total_bytes,
            logical_bytes: MemoryPolicy::current().gpu_cap_bytes(gpu.total_bytes),
            headroom: placement::reserve::gpu("nemochonk"),
            baseline: p::Baseline::Sampled {
                free: gpu.free_bytes,
                phase: p::Phase::Load,
                source: "NemoChonk pre-weight CUDA sample with its programs loaded".into(),
            },
        })
        .collect();
    out.extend(
        sparks
            .iter()
            .enumerate()
            .map(|(rank, &bytes)| recipe::spark_budget(rank as u8, bytes)),
    );
    out.push(p::Budget {
        id: "host".into(),
        locations: vec![p::Location::HOST, p::Location::PINNED],
        physical_bytes: total,
        logical_bytes: total,
        headroom: placement::reserve::host(total, headroom),
        baseline: p::Baseline::Sampled {
            free: available,
            phase: p::Phase::Load,
            source: "host/cgroup MemAvailable".into(),
        },
    });
    out
}

/// Every rank loads the model programs. Only GPU 0 owns the Spark link
/// and its combined-reply reducer. Use this same set for the manifest
/// check and the PreWeight sample so bootstrap cannot add a late module.
fn rank_program_names(
    common: &BTreeSet<String>,
    rank: usize,
    sparks: usize,
    replies: spark_reply::SparkReplyFormats,
) -> BTreeSet<&str> {
    let reducer = (rank == 0 && sparks > 0 && replies.can_compress()).then_some("expert_reply_reduce");
    common.iter().map(String::as_str).chain(reducer).collect()
}

fn spark_model_admission(
    cfg: &NemoChonkConfig,
    geometry: ExpertGeometry,
    routed: &RoutedBackend,
    settings: &recipe::Settings,
    layout: &placement::PreparedSparkLink,
) -> Result<ModelAdmission> {
    let executions = recipe::spark_executions_for(
        cfg,
        routed,
        settings.decode_rows,
        settings.prefill.rows,
        settings.prefill.waves,
        settings.fitq_decode.routed,
    )?;
    ModelAdmission::for_clients(
        geometry,
        layout.geometry().endpoints.endpoint,
        layout.geometry().endpoints.rings,
        1,
        executions,
    )
}

/// Host-only counterpart of the complete FITQ admission below. Price from
/// the admitted overlap and seal the resulting rank layouts together. There
/// is no SparkAdmission to start until capped loading is qualified.
pub fn plan_capped_fitq2_spark_selection(
    cfg: &NemoChonkConfig,
    admitted: &recipe::AdmittedFitq2Boundary,
    caps: &[u64],
    inv: &recipe::Inventory,
    sessions: Vec<u64>,
) -> Result<(recipe::spark_pool::PoolEstimate, cuteafd_transport::worker_selection::WorkerSelection)> {
    use cuteafd_loader_placement::plan::fitq_prefill::Request;
    use cuteafd_transport::worker_selection::pool::RankLayout;

    ensure!(inv.routed_backend.codebook() == Some(cuteafd_loader_io::Exl3Codebook::FitqF32),
        "capped Spark selection requires native FITQ 2.0 experts");
    ensure!(inv.sparks == caps.len() && sessions.len() == inv.sparks,
        "expected one arena cap and session per Spark rank");
    let settings = &admitted.settings;
    // Only the catalog can resolve auto against the installed program bank.
    ensure!(settings.fitq_prefill.routed() != Request::Auto,
        "capped Spark selection requires resolved routed prefill (got auto)");
    let programs = cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms {
        prefill: recipe::check_fitq2_prefill(settings.fitq_prefill, &inv.routed_backend, inv.a8_block)?,
        decode: settings.fitq_decode.routed,
        c6_decode: false,
    };
    let geometry = recipe::geometry(cfg);
    crate::shared::placement::check_nemochonk_fitq2_spark_prefill(geometry, programs)?;
    let estimate = admitted.estimate_spark_pool(caps)?;
    let (view, order) = admitted.spark_pool.as_ref().context("missing admitted Spark pool")?.source();
    let proposal = &estimate.proposal;
    ensure!(!proposal.card_only.is_empty() && estimate.physical.len() == proposal.ranks.len(),
        "capped selection requires a physical layout for every Spark rank");
    let layers: Vec<_> = cfg.moe_blocks().iter().map(|&b| cfg.blocks[b].mixer_sublayer).collect();
    ensure!(estimate.pinned_layers < layers.len(), "invalid pinned Spark pool prefix");
    let (pinned, remote) = layers.split_at(estimate.pinned_layers);
    let working = SparkWorkingSet {
        rtx_layers: pinned.to_vec(),
        spark_layers: remote.to_vec(),
        spark_ranks: caps.len(),
        prefill_lanes: 1,
    };
    let ranks = estimate.physical.iter().zip(&proposal.ranks)
        .map(|(layout, price)| Ok(RankLayout {
            resident: &layout.resident,
            repack: &layout.repack,
            writeback: price.writeback.as_ref().context("missing Spark writeback credit")?,
        }))
        .collect::<Result<Vec<_>>>()?;
    let link = recipe::spark_link_for(cfg, inv.sparks, settings, inv.spark_ingress())
        .map_err(|r| anyhow::anyhow!("NemoChonk Spark link refused: {r}"))?
        .into_iter().next().context("missing Spark pool link")?;
    let model = spark_model_admission(cfg, geometry, &inv.routed_backend, settings, &link)?;
    let selection = SparkAdmission::plan_fitq2_pool_selection(
        view, geometry, &working, &model, programs, order, sessions,
        &proposal.card_only, &ranks,
    )?;
    Ok((estimate, selection))
}

/// Build native FITQ 2.0 per-rank `#1061` [`RoutedLayerStaging`] inputs from
/// [`fitq2::plan_trunk_routed_staging`] and admit Spark ranks through shared
/// [`SparkAdmission::plan_fitq2`] (zero legacy `Exl3Catalog`, zero `other_bytes`,
/// fail-closed Option-C + `fitq_abi == 1` + SM121 BF16 contract).
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_fitq2_spark_admission(
    cfg: &NemoChonkConfig,
    catalog: &fitq2::Fitq2Catalog,
    view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    geometry: ExpertGeometry,
    working: &SparkWorkingSet,
    rtx_gpus: usize,
    world: usize,
    model: ModelAdmission,
    programs: impl Into<cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms>,
    manifest_path: &std::path::Path,
    native_lib: Option<&std::path::Path>,
    bank: Option<&fitq2::Fitq2ProgramBankReport>,
    spark_device_budgets: &[usize],
) -> Result<SparkAdmission> {
    let programs = programs.into();
    programs.check_spark_executions(&model.executions)?;
    ensure!(
        spark_device_budgets.len() == world,
        "NemoChonk FITQ 2.0 Spark admission device budget count ({}) differs from world ({world})",
        spark_device_budgets.len()
    );
    if working.spark_layers.is_empty() {
        return SparkAdmission::plan_fitq2(view, geometry, working, world, model, programs, &[]);
    }
    let route = |admission: SparkAdmission, order| {
        use crate::shared::experts::rtx::push::PushPolicy;
        match PushPolicy::for_snapshot(view.snapshot())? {
            PushPolicy::Required => admission.push_fitq2(order),
            PushPolicy::Mount => Ok(admission),
        }
    };
    let packages = |dir: &std::path::Path| {
        catalog.trunk_expert_packages(cfg, dir, &working.spark_layers)
    };
    let trunk_tiers = catalog.routed_manifest.decoder_tiers();
    let pkg_dir = fitq2::fitq2_package_dir(manifest_path, native_lib, cfg, trunk_tiers)?;
    let local_spark_bank = match bank {
        Some(report) => report.spark_bank_verified_locally,
        None => fitq2::pkg_root_has_spark_layouts(&pkg_dir, world)?,
    };
    if local_spark_bank {
        let mut per_rank_plans = Vec::with_capacity(world);
        let mut per_rank_pkgs = Vec::with_capacity(world);
        for rank in 0..world {
            let pkg = fitq2::fitq2_layout_directory(
                manifest_path,
                native_lib,
                cfg,
                trunk_tiers,
                &format!("tp{world}-rank{rank}"),
            )?;
            let tile_order = fitq2::fitq2_package_tile_order_for_entries(
                &packages(&pkg), model.executions.capacity() as usize, programs,
            )?;
            let mut all_plans = fitq2::plan_trunk_routed_staging(
                cfg, catalog, view, world, rank, true, tile_order,
            )?;
            let mut rank_plans = Vec::with_capacity(working.spark_layers.len());
            for &sublayer in &working.spark_layers {
                let plan = all_plans.remove(&sublayer).with_context(|| {
                    format!(
                        "NemoChonk FITQ 2.0 Spark rank {rank}/{world} missing assigned sublayer {sublayer}"
                    )
                })?;
                rank_plans.push(plan);
            }
            per_rank_plans.push(rank_plans);
            per_rank_pkgs.push(pkg);
        }
        let rank_inputs: Vec<Fitq2SparkRankInput<'_>> = (0..world)
            .map(|rank| Fitq2SparkRankInput {
                plans: &per_rank_plans[rank],
                package: per_rank_pkgs[rank].as_path(),
                device_budget: spark_device_budgets[rank],
            })
            .collect();
        let order = per_rank_plans[0][0].tile_order;
        ensure!(per_rank_plans.iter().flatten().all(|plan| plan.tile_order == order),
            "NemoChonk FITQ 2.0 Spark ranks disagree on tile order");
        return route(
            SparkAdmission::plan_fitq2(view, geometry, working, world, model, programs, &rank_inputs)?,
            order,
        );
    }
    // Remote workers are priced from the coordinator's workspace formula.
    let split = cuteafd_core::tp_units::fitq_spark_split(world, cfg.moe.expert_hidden_dim)
        .map_err(|_| anyhow::anyhow!(
            "NemoChonk FITQ 2.0 supports 1..=8 Spark ranks, got {world}"
        ))?;
    let compiled_experts =
        cuteafd_core::tp_units::fitq_ep_compiled_experts(cfg.moe.num_experts, split.ep)
            .map_err(|_| anyhow::anyhow!("invalid NemoChonk FITQ 2.0 EP world {}", split.ep))?;
    ensure!(
        matches!(rtx_gpus, 1 | 2),
        "NemoChonk FITQ 2.0 Spark admission requires 1 or 2 coordinator RTX GPUs, got {rtx_gpus}"
    );
    let rtx_layout = format!("rtx-tp{rtx_gpus}");
    let rtx_pkg = pkg_dir.join(&rtx_layout);
    ensure!(
        rtx_pkg.is_dir(),
        "NemoChonk FITQ 2.0 coordinator package {} lacks verified {rtx_layout} layout",
        pkg_dir.display()
    );
    let tile_order = fitq2::fitq2_package_tile_order_for(
        &rtx_pkg,
        geometry,
        model.executions.capacity() as usize,
        programs,
    )?;
    let width = u32::try_from(split.width)
        .context("NemoChonk FITQ 2.0 Spark width overflows u32")?;
    let ws = workspace::spark_exl3_workspace_for_packages(
        cfg,
        width,
        compiled_experts,
        &model.executions,
        &catalog.routed_backend(),
        programs,
        packages(&rtx_pkg).len(),
        None,
    )?;
    let mut per_rank_plans = Vec::with_capacity(world);
    for rank in 0..world {
        let mut all_plans =
            fitq2::plan_trunk_routed_staging(cfg, catalog, view, world, rank, true, tile_order)?;
        let mut rank_plans = Vec::with_capacity(working.spark_layers.len());
        for &sublayer in &working.spark_layers {
            let plan = all_plans.remove(&sublayer).with_context(|| {
                format!(
                    "NemoChonk FITQ 2.0 Spark rank {rank}/{world} missing assigned sublayer {sublayer}"
                )
            })?;
            rank_plans.push(plan);
        }
        per_rank_plans.push(rank_plans);
    }
    let remote_inputs: Vec<Fitq2RemoteSparkRankInput<'_>> = (0..world)
        .map(|rank| Fitq2RemoteSparkRankInput {
            plans: &per_rank_plans[rank],
            workspace_bound: ws,
            device_budget: spark_device_budgets[rank],
        })
        .collect();
    let admission = SparkAdmission::plan_fitq2_remote_workers(
        view,
        geometry,
        working,
        world,
        model,
        programs,
        &remote_inputs,
    )?;
    route(admission, tile_order)
}

/// Routed execution placement checked by [`gate_fitq2_native_before_mount`] before connecting
/// to Sparks or mounting trunk/vision/MTP weights onto GPUs.
#[derive(Debug, Clone, Copy)]
struct Fitq2RoutedPlacementCheck {
    has_legacy_expert_catalog: bool,
    drafting: bool,
    mtp_is_exl3: bool,
}

/// Pre-mount native FITQ 2.0 startup gate:
/// 1. Always runs `verify_fitq2_program_bank` first so missing, pre-C5/C6, non-Option-C,
///    or corrupt-ELF banks report their exact bank/artifact failure cleanly before any Spark
///    admission or weight mount.
/// 2. Admits live native FITQ 2.0 execution for RTX trunk (`1/2` GPUs via
///    `RoutedExperts::load_trunk_fitq2`), MTP FITQ 2.0 (`MtpExpertsBackend::load_fitq2`),
///    and Spark FITQ 2.0 (`SparkAdmission::plan_fitq2`).
/// 3. Keeps hybrid MXFP4 MTP (`!has_legacy_expert_catalog && drafting && !mtp_is_exl3`)
///    explicitly fail-closed pre-mount — the SINGLE refusal for this case, firing strictly
///    after bank verification and before any admission or mount — because FITQ 2.0
///    `Kind::Exact` MXFP4 MTP tensors live under opaque physical part keys in
///    `fitq_manifest.json` that `Fp8ExpertTensors` does not index yet.
fn gate_fitq2_native_before_mount(
    cfg: &NemoChonkConfig,
    fitq2_cat: &fitq2::Fitq2Catalog,
    req: &fitq2::Fitq2ProgramBankRequest<'_>,
    placement: Fitq2RoutedPlacementCheck,
    partial_rtx_rows: Option<usize>,
) -> Result<fitq2::Fitq2ProgramBankReport> {
    let report = fitq2::verify_fitq2_program_bank_with_partial(cfg, fitq2_cat, req, partial_rtx_rows)?;
    if !placement.has_legacy_expert_catalog && placement.drafting && !placement.mtp_is_exl3 {
        bail!(
            "NemoChonk native FITQ 2.0 C5/C6 program bank verified, but startup refused \
             before mounting weights because MTP hybrid MXFP4 routed execution is not supported \
             on native FITQ 2.0 checkpoints (FITQ 2.0 Kind::Exact MXFP4 MTP tensors live under \
             opaque physical part keys in fitq_manifest.json that Fp8ExpertTensors does not \
             index yet; use native FITQ 2.0 MTP routed experts or disable --mtp)"
        );
    }
    Ok(report)
}

/// Resolve the installed RTX TP1 EXL3/FITQ package directory for legacy MC MTP layer 0,
/// honoring the catalog's `draft_decoder_tiers()` (rather than trunk `decoder_tiers()`) when
/// the drafter uses distinct expert tiers.
fn resolve_legacy_mtp_exl3_package_dir(
    native_lib: &std::path::Path,
    cfg: &NemoChonkConfig,
    codebook: cuteafd_loader_io::Exl3Codebook,
    trunk_tiers: &[usize],
    exl3: Option<&cuteafd_loader_placement::families::deepseek_v41::v41_exl3::V41Exl3Manifest>,
) -> Result<std::path::PathBuf> {
    let draft_tiers = exl3.map_or(trunk_tiers, |e| e.draft_decoder_tiers());
    experts::exl3_package_directory(native_lib, cfg, codebook, draft_tiers, 1)
}

/// Outputs produced by the ordered post-gate startup mount sequence.
struct StartupMountResult<W, M, E, P> {
    rank_weights: W,
    media: M,
    trunk_experts: E,
    mtp: P,
}

/// Ordered startup mount orchestration used by [`with_runtime`]:
/// 1. Run [`gate_fitq2_native_before_mount`] (when serving a native FITQ 2.0 checkpoint).
/// 2. Admit Sparks (`SparkAdmission::plan_view` + `start`).
/// 3. Mount trunk core arenas (`RankWeights::load`).
/// 4. Mount bundled Pixtral vision tower (`crate::shared::vision::still::Ready::load`).
/// 5. Mount onboarded RTX trunk routed experts (`RoutedExperts::load_trunk*`).
/// 6. Mount MTP core + routed experts (`RankWeights::load_mtp` + `MtpExpertsBackend`).
///
/// Keeping the gate -> mount control flow in this helper allows unit tests to verify via
/// hooks that any refused native FITQ 2.0 startup invokes zero admission or mount steps.
#[allow(clippy::too_many_arguments)]
fn run_gated_startup_mounts<W, M, E, P, A, FAdmit, FTrunk, FVision, FExperts, FMtp>(
    gate: Option<(
        &NemoChonkConfig,
        &cuteafd_loader_nemochonk::families::nemochonk::fitq2::Fitq2Catalog,
        &cuteafd_loader_nemochonk::families::nemochonk::fitq2::Fitq2ProgramBankRequest<'_>,
        Fitq2RoutedPlacementCheck,
        Option<usize>,
    )>,
    admit_sparks: FAdmit,
    mount_trunk: FTrunk,
    mount_vision: FVision,
    mount_trunk_experts: FExperts,
    mount_mtp: FMtp,
) -> Result<StartupMountResult<W, M, E, P>>
where
    FAdmit: FnOnce(Option<&cuteafd_loader_nemochonk::families::nemochonk::fitq2::Fitq2ProgramBankReport>) -> Result<A>,
    FTrunk: FnOnce(A) -> Result<W>,
    FVision: FnOnce() -> Result<M>,
    FExperts: FnOnce() -> Result<E>,
    FMtp: FnOnce() -> Result<P>,
{
    let bank_report = if let Some((cfg, fitq2, req, placement, partial_rtx_rows)) = gate {
        Some(gate_fitq2_native_before_mount(cfg, fitq2, req, placement, partial_rtx_rows)?)
    } else {
        None
    };
    let admitted = admit_sparks(bank_report.as_ref())?;
    let rank_weights = mount_trunk(admitted)?;
    let media = mount_vision()?;
    let trunk_experts = mount_trunk_experts()?;
    let mtp = mount_mtp()?;
    Ok(StartupMountResult {
        rank_weights,
        media,
        trunk_experts,
        mtp,
    })
}

/// Resolve per-rank SM121 Spark EXL3 workspace bounds for a FITQ 2.0 checkpoint during coordinator
/// startup (`#993` / `#1053`):
///
/// - When SM121 `tp<world>-rank*` layouts are installed beside `PROGRAMS.json`, returns their exact
///   per-rank bounds (`Ok(Some(per_rank))`).
/// - On a separated SM120 coordinator container (no local `tp<world>-rank*` directories),
///   returns `Ok(None)` so `recipe::solve` uses the offline Spark workspace estimate, matching
///   `placement::solve_fitq2` and `plan_fitq2_spark_admission` (while remote Spark workers remain
///   verified by `SparkAdmission::plan_fitq2_remote_workers`).
fn resolve_fitq2_spark_exl3_workspaces(
    cfg: &NemoChonkConfig,
    fitq2: &cuteafd_loader_nemochonk::families::nemochonk::fitq2::Fitq2Catalog,
    codebook: cuteafd_loader_io::Exl3Codebook,
    tiers: &[usize],
    spark_world: usize,
    executions: &cuteafd_core::SparkExecutions,
    fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request,
    fitq_decode: cuteafd_loader_placement::plan::fitq_decode::Decode,
    manifest_path: &std::path::Path,
) -> Result<Option<Vec<cuteafd_core::expert_geometry::SparkWorkspaceBytes>>> {
    workspace::spark_exl3_workspaces_from_fitq2_if_installed(
        cfg,
        codebook,
        tiers,
        spark_world,
        executions,
        fitq_prefill,
        fitq_decode,
        Some(fitq2.a8_block),
        Some(manifest_path),
    )
}

pub(super) struct Fitq2RoutedStartupPlan {
    pub(super) trunk: Option<(
        cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
        cuteafd_loader_placement::formats::fitq2::RtxWorkspace,
        workspace::RtxExpertWorkspace,
    )>,
    mtp: Option<(
        cuteafd_loader_placement::formats::fitq2::ExpertTileOrder,
        cuteafd_loader_placement::formats::fitq2::RtxWorkspace,
        workspace::RtxExpertWorkspace,
    )>,
}

fn routed_programs(resolved: &Resolved) -> cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms {
    cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms {
        prefill: resolved.routed_prefill,
        decode: resolved.fitq_decode.routed,
        c6_decode: false,
    }
}

/// Whether the card holds only paged layers: the routed layers that are not paged all stay whole on the Sparks.
pub(super) fn pages_without_whole_layers(resolved: &Resolved, sparks: usize, onboard: OnboardSetting) -> bool {
    resolved.expert_swap_boundary.is_enabled() && sparks > 0 && matches!(onboard, OnboardSetting::Layers(0))
}

/// Retain a compact-only package for whole-layer fallback even with A16 paging.
pub(super) fn packages_on_card(entries: &[cuteafd_core::ExpertPackage], include_compact: bool) -> Vec<cuteafd_core::ExpertPackage> {
    let compact = include_compact || entries.iter().all(|entry| entry.ragged);
    entries.iter().filter(|entry| compact || !entry.ragged).cloned().collect()
}

/// The program packages the start checks and loads for the trunk's experts, before the admission places a layer.
pub(super) fn trunk_packages_at_start(
    cfg: &NemoChonkConfig,
    catalog: &cuteafd_loader_nemochonk::families::nemochonk::fitq2::Fitq2Catalog,
    package: &std::path::Path,
    resolved: &Resolved,
    sparks: usize,
    onboard: OnboardSetting,
) -> Vec<cuteafd_core::ExpertPackage> {
    let sublayers: Vec<usize> = cfg.moe_blocks().iter().map(|&block| cfg.blocks[block].mixer_sublayer).collect();
    let include_compact = !pages_without_whole_layers(resolved, sparks, onboard)
        || fitq2::pages_compact(resolved.fitq_decode.routed, resolved.routed_prefill);
    packages_on_card(&catalog.trunk_expert_packages(cfg, package, &sublayers), include_compact)
}

/// Loads the trunk's EXL3/FITQ expert programs on one card before any weight: those of every package in `entries` (with
/// their tile order), or of `package` alone where there is only its uniform entry or, for legacy EXL3, none.
pub(super) fn preload_trunk_exl3<'a>(
    device: Device<'a>,
    package: &std::path::Path,
    entries: Option<(&[cuteafd_core::ExpertPackage], cuteafd_loader_placement::formats::fitq2::ExpertTileOrder)>,
    ranks: usize,
    rows: usize,
    geom: ExpertGeometry,
    resolved: &Resolved,
) -> Result<Option<Vec<Exl3Modules<'a>>>> {
    let (selection, prefill) = (rtx_selection(resolved), Exl3Prefill::from(resolved.routed_prefill));
    Ok(match (entries.filter(|(e, _)| e.len() > 1 || e.iter().any(|p| p.ragged)), ranks) {
        (Some((entries, order)), _) => {
            Some(preload_fitq2_packages_modules(device, entries, ranks, rows, routed_programs(resolved), order)?)
        }
        (None, 1) => Some(Exl3Tp2::preload_whole_modules_with_prefill(device, package, rows, geom, selection, prefill)?),
        (None, 2) => Some(Exl3Tp2::preload_tp2_modules_with_prefill(device, package, rows, geom, selection, prefill)?),
        _ => None,
    })
}

/// How the cards' expert lanes pick their exports under the resolved routed programs.
fn rtx_selection(resolved: &Resolved) -> RtxSelectionPolicy {
    crate::shared::experts::rtx::exl3::fitq2::selection(routed_programs(resolved))
}

#[cfg(test)]
fn plan_fitq2_routed_startup(
    resolved: &Resolved,
    geom: ExpertGeometry,
    ranks: usize,
    trunk_pkg: Option<&std::path::Path>,
    max_expert_rows: usize,
    mtp_pkg: Option<&std::path::Path>,
) -> Result<Fitq2RoutedStartupPlan> {
    let trunk_entries = trunk_pkg.map(|pkg| {
        vec![cuteafd_core::ExpertPackage {
            geometry: geom,
            package: pkg.to_path_buf(),
            layers: vec![0],
            ragged: false,
            decode_only: false,
        }]
    });
    plan_fitq2_routed_startup_packages(
        resolved,
        geom,
        ranks,
        trunk_entries.as_deref(),
        max_expert_rows,
        mtp_pkg,
        false,
    )
}

pub(super) fn plan_fitq2_routed_startup_packages(
    resolved: &Resolved,
    geom: ExpertGeometry,
    ranks: usize,
    trunk_entries: Option<&[cuteafd_core::ExpertPackage]>,
    max_expert_rows: usize,
    mtp_pkg: Option<&std::path::Path>,
    mtp_ragged: bool,
) -> Result<Fitq2RoutedStartupPlan> {
    let charge_fitq2 = |[scratch, output]: [usize; 2]| -> Result<workspace::RtxExpertWorkspace> {
        Ok(workspace::RtxExpertWorkspace {
            scratch: u64::try_from(scratch)?,
            output: u64::try_from(output)?,
        })
    };
    let programs = routed_programs(resolved);
    let trunk = if let Some(entries) = trunk_entries {
        let tile_order =
            fitq2::fitq2_package_tile_order_for_entries(entries, max_expert_rows, programs)?;
        let workspace = RoutedExperts::plan_trunk_fitq2_packages_workspace(
            entries,
            ranks,
            max_expert_rows,
            programs,
            tile_order,
        )?;
        let charged = charge_fitq2(workspace.requests)?;
        Some((tile_order, workspace, charged))
    } else {
        None
    };
    let mtp = if let Some(pkg) = mtp_pkg {
        let mtp_entry = cuteafd_core::ExpertPackage {
            geometry: geom,
            package: pkg.to_path_buf(),
            layers: vec![geom.layers as usize],
            ragged: mtp_ragged,
            decode_only: false,
        };
        let tile_order =
            fitq2::fitq2_package_tile_order_for_entries(&[mtp_entry], resolved.decode_rows, programs)?;
        let workspace = MtpExpertsBackend::plan_fitq2_workspace_for(
            pkg,
            geom,
            resolved.decode_rows,
            programs,
            tile_order,
            mtp_ragged,
        )?;
        let charged = charge_fitq2(workspace.requests)?;
        Some((tile_order, workspace, charged))
    } else {
        None
    };
    Ok(Fitq2RoutedStartupPlan { trunk, mtp })
}

fn fitq2_program_bank_request<'a>(
    manifest_path: &'a std::path::Path,
    ranks: usize,
    sparks: usize,
    onboard_layers: usize,
    drafting: bool,
    resolved: &Resolved,
) -> cuteafd_loader_nemochonk::families::nemochonk::fitq2::Fitq2ProgramBankRequest<'a> {
    cuteafd_loader_nemochonk::families::nemochonk::fitq2::Fitq2ProgramBankRequest {
        manifest_path,
        rtx_gpus: ranks,
        sparks,
        onboard_layers,
        mtp: drafting,
        decode_rows: resolved.decode_rows,
        prefill_rows: resolved.prefill.unit_rows,
        prefill_waves: resolved.prefill.waves,
        fitq_prefill: resolved.fitq_prefill,
        fitq_decode: resolved.fitq_decode,
    }
}

fn reconcile_admitted_expert_swap_boundary(
    resolved: &mut Resolved,
    admitted: &recipe::AdmittedFitq2Boundary,
) {
    let requested = resolved.expert_swap_boundary;
    let effective = admitted.partial_expert_cache.as_ref().map_or(
        cuteafd_core::expert_cache::ExpertSwapBoundary::Off,
        |cache| cache.plan.boundary,
    );
    if let Some(fallback) = &admitted.partial_cache_fallback {
        tracing::warn!(
            boundary = %requested,
            effective_boundary = %effective,
            fallback = ?fallback,
            "NemoChonk EXPERT_SWAP_BOUNDARY fell back to whole-layer off placement"
        );
    } else if requested.is_enabled() && !effective.is_enabled() {
        tracing::warn!(
            boundary = %requested,
            effective_boundary = %effective,
            "NemoChonk EXPERT_SWAP_BOUNDARY admitted without a partial cache; publishing effective off mode"
        );
    }
    resolved.expert_swap_boundary = effective;
    // Both ways: placement may be solved again after a pass that fell back.
    resolved.expert_prefill_on_card = match admitted.partial_expert_cache.as_ref().and_then(|cache| cache.split.prefill.as_ref()) {
        Some(_) => ExpertPrefillOnCard::All,
        None => ExpertPrefillOnCard::None,
    };
}

/// One pass of the placement loop with expert paging. `requested` is what the operator asked for, in every pass: an
/// earlier pass may have fallen back and left other values in `resolved`, which afterwards holds what this pass admitted.
fn admit_requested_expert_swap(
    resolved: &mut Resolved,
    requested: &recipe::ExpertSwapOptions,
    admit: impl FnOnce(&recipe::ExpertSwapOptions) -> Result<recipe::AdmittedFitq2Boundary>,
) -> Result<recipe::AdmittedFitq2Boundary> {
    resolved.expert_swap_boundary = requested.boundary;
    let admitted = admit(requested)?;
    reconcile_admitted_expert_swap_boundary(resolved, &admitted);
    Ok(admitted)
}

/// Solves placement from `sample`, taken with the card's expert programs loaded. Where `only_cache_uses_programs` and the
/// start gets no expert cache, nothing uses them: they are released before anything is allocated, and placement is solved
/// again as `off` from a new sample, so that their bytes go to the KV pool.
fn place_and_release_unused_programs<S, T>(
    sample: S,
    requested: &recipe::ExpertSwapOptions,
    only_cache_uses_programs: bool,
    mut place: impl FnMut(&S, &recipe::ExpertSwapOptions) -> Result<T>,
    has_cache: impl Fn(&T) -> bool,
    release_and_sample: impl FnOnce(&S) -> Result<S>,
) -> Result<(S, T)> {
    let placed = place(&sample, requested)?;
    if !only_cache_uses_programs || has_cache(&placed) {
        return Ok((sample, placed));
    }
    let sample = release_and_sample(&sample)?;
    let placed = place(&sample, &recipe::ExpertSwapOptions::default())?;
    Ok((sample, placed))
}

pub(super) fn with_runtime<T>(
    request: Request<'_>,
    run: impl for<'r, 'a> FnOnce(Runtime<'r, 'a>) -> Result<T>,
) -> Result<T> {
    let Request {
        args,
        input,
        cfg,
        mut resolved,
        prefix,
    } = request;
    let checkpoint = input.checkpoint();
    let fitq2_catalog = checkpoint
        .view
        .as_ref()
        .filter(|v| v.fitq2().is_some())
        .map(|view| {
            cuteafd_loader_nemochonk::families::nemochonk::fitq2::Fitq2Catalog::open(
                cfg,
                view,
                resolved.ranks(),
            )
        })
        .transpose()?;
    let catalog = if fitq2_catalog.is_some() {
        None
    } else {
        Some(input.expert_catalog()?)
    };
    let routed_backend = if let Some(fitq2) = fitq2_catalog.as_ref() {
        fitq2.routed_backend()
    } else if let Some(fp8) = catalog.and_then(|c| c.fp8()) {
        ensure!(
            fp8.format() == ExpertFormat::Mxfp4 && !fp8.is_gated(),
            "NemoChonk routed experts must be ungated OCP MXFP4 (found {:?}, gated={})",
            fp8.format(),
            fp8.is_gated()
        );
        RoutedBackend::Mxfp4
    } else if let Some(exl3) = catalog.and_then(|c| c.exl3()) {
        RoutedBackend::Exl3 {
            codebook: exl3.codebook(),
            tiers: exl3.decoder_tiers().to_vec(),
        }
    } else {
        bail!("NemoChonk checkpoint lacks ungated MXFP4 or EXL3/FITQ routed expert catalog");
    };
    let geom = match catalog {
        Some(c) => geometry(cfg, c)?,
        None => recipe::geometry(cfg),
    };
    let names = programs::required_program_names(cfg, &resolved)?;
    let drafting = resolved.mtp > 0;
    let peers = args.peers.as_slice();
    // In hybrid MC `original`/`fp8-compact` views (or FITQ 2.0 with MXFP4 MTP), trunk experts
    // are EXL3/FITQ while MTP layer 0 remains native ungated MXFP4.
    let mtp_is_exl3 = fitq2_catalog.as_ref().map_or_else(
        || catalog.is_some_and(|c| c.exl3().is_some() && c.routed_experts().draft_stages > 0),
        |f| f.mtp_routed_is_fitq2,
    );

    cuteafd_core::set_expert_geometry(geom).map_err(|prev| {
        anyhow::anyhow!(
            "NemoChonk serving needs an isolated process: expert geometry already set to {prev:?}"
        )
    })?;
    crate::shared::experts::rtx::native::register_stage_inventory(
        &["nemochonk_nano", "nemochonk_flash"],
        usize::from(drafting && mtp_is_exl3),
    )?;

    // SAFETY: `library` outlives every owner below; process expert geometry was fixed above.
    let library = Arc::new(unsafe { NativeLibrary::load_for_experts(&args.native_lib, geom)? });
    let physical = resolved.devices.clone();
    let ranks = physical.len();
    ensure!(
        matches!(ranks, 1 | 2),
        "NemoChonk expects 1 or 2 coordinator GPUs (got {ranks})"
    );
    for &id in &physical {
        check_device(&library.cuda_device_info(id)?)?;
    }

    let devices: Vec<Device<'_>> = physical
        .iter()
        .map(|&id| Device {
            library: &library,
            id,
        })
        .collect();
    let head = head_rank(ranks);
    let progs: Vec<cuteafd_ffi::programs::Programs<'_>> = devices
        .iter()
        .map(|device| device.run(|| library.programs()?.with_manifest(&args.manifest)))
        .collect::<Result<_>>()?;
    let mut rank_sets: Vec<BTreeSet<String>> = (0..ranks).map(|_| names.clone()).collect();
    // The solve below chooses how many attention layers sit on card 0 (#1634): each card loads the programs of
    // every split, and each split is charged its own scratch.
    let trellis_plans: Vec<Option<Vec<workspace::TrellisScratchBytes>>> =
        cache::dsa_splits(cfg, drafting && ranks == 2 && peers.is_empty())
            .iter()
            .map(|split| {
                let mut plans = Vec::with_capacity(ranks);
                for rank in 0..ranks {
                    let (compact_names, plan) = programs::compact_core_plan_for_rank(
                        &progs[rank],
                        split,
                        checkpoint,
                        &resolved,
                        rank,
                        drafting,
                    )?;
                    rank_sets[rank].extend(compact_names);
                    plans.push(plan);
                }
                Ok(plans
                    .iter()
                    .any(Option::is_some)
                    .then(|| plans.into_iter().map(Option::unwrap_or_default).collect()))
            })
            .collect::<Result<_>>()?;
    let rank_names: Vec<_> = (0..ranks)
        .map(|rank| {
            rank_program_names(
                &rank_sets[rank],
                rank,
                peers.len(),
                spark_reply::requested(),
            )
        })
        .collect();
    for rank in 0..ranks {
        let missing: Vec<&str> = rank_names[rank]
            .iter()
            .copied()
            .filter(|name| !progs[rank].contains(name))
            .collect();
        ensure!(
            missing.is_empty(),
            "installed package lacks {} NemoChonk programs on rank {rank}: {}",
            missing.len(),
            missing.join(", ")
        );
        devices[rank].run(|| programs::check_dsa_kv(&progs[rank], cfg, &resolved, rank))
            .with_context(|| format!("NemoChonk target KV on rank {rank}"))?;
    }

    if drafting {
        devices[head].run(|| programs::check_mtp_kv(&progs[head], cfg, &resolved))?;
    }

    let host = cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()?;
    let spark_bytes = if peers.is_empty() {
        Vec::new()
    } else {
        let bytes = cuteafd_loader_placement::serving_capacity::spark_memory::runtime_bytes(
            &peers.iter().map(ToString::to_string).collect::<Vec<_>>(),
        )?;
        ensure!(
            bytes.len() == peers.len(),
            "NemoChonk Spark budgets cover {} of {} ranks",
            bytes.len(),
            peers.len()
        );
        bytes
    };
    let budget = prefix_budget(cfg, &resolved, &prefix, host.0)?;
    let moe_blocks = cfg.moe_blocks();
    let trunk_sublayers: Vec<usize> = moe_blocks
        .iter()
        .map(|&b| cfg.blocks[b].mixer_sublayer)
        .collect();
    let max_expert_rows = usize::try_from(resolved.prefill.unit_rows)?.max(resolved.decode_rows);
    let onboard_may_run = peers.is_empty()
        || !matches!(args.rtx_expert_layers, OnboardSetting::Layers(0))
        || resolved.expert_swap_boundary.is_enabled();
    let partial_only_zero_pin = pages_without_whole_layers(&resolved, peers.len(), args.rtx_expert_layers);
    let trunk_preload_rows = if partial_only_zero_pin && resolved.expert_prefill_on_card == ExpertPrefillOnCard::None {
        resolved.decode_rows
    } else {
        max_expert_rows
    };
    // Legacy MC hybrid (EXL3 trunk, MXFP4 MTP) reads MTP MXFP4 tensors up front; native
    // FITQ 2.0 hybrid MXFP4 MTP skips `Fp8ExpertTensors` so startup reaches
    // `gate_fitq2_native_before_mount`, verifies the C5/C6 bank first, and fires the single
    // pre-mount refusal before any Spark admission or weight mount.
    let hybrid_mtp_fp8 =
        if drafting && routed_backend.is_exl3() && !mtp_is_exl3 && fitq2_catalog.is_none() {
            let first_sub = trunk_sublayers
                .first()
                .copied()
                .context("NemoChonk config has no routed MoE blocks")?;
            let mtp_shape = cuteafd_loader_io::RoutedExpertShape {
                layers: cfg.n_layers,
                first_layer: first_sub,
                experts: cfg.moe.num_experts,
                topk: cfg.moe.num_experts_per_tok,
                hidden: cfg.moe.expert_latent_dim,
                intermediate: cfg.moe.expert_hidden_dim,
                draft_stages: 1,
                draft_experts: cfg.moe.num_experts,
                activation: cuteafd_core::ExpertActivation::ClampedRelu2,
            };
            let tensors =
                Fp8ExpertTensors::read_layer_with_checkpoint(checkpoint, mtp_shape, cfg.n_layers)?;
            ensure!(
                tensors.format() == ExpertFormat::Mxfp4 && !tensors.is_gated(),
                "NemoChonk hybrid MC MTP experts must be ungated OCP MXFP4"
            );
            Some(tensors)
        } else {
            None
        };

    let trunk_exl3_pkg = match &routed_backend {
        RoutedBackend::Exl3 { codebook, tiers, .. } if onboard_may_run => {
            if let Some(fitq2_cat) = fitq2_catalog.as_ref() {
                Some(fitq2::fitq2_layout_directory(
                    &args.manifest,
                    Some(&args.native_lib),
                    cfg,
                    fitq2_cat.routed_manifest.decoder_tiers(),
                    &format!("rtx-tp{ranks}"),
                )?)
            } else {
                ensure!(
                    ranks == 1,
                    "NemoChonk legacy EXL3/FITQ RTX onboarding currently supports 1 GPU (got {ranks})"
                );
                Some(experts::exl3_package_directory(
                    &args.native_lib,
                    cfg,
                    *codebook,
                    tiers,
                    1,
                )?)
            }
        }
        _ => None,
    };
    let mtp_exl3_pkg = if drafting && mtp_is_exl3 {
        if let Some(fitq2_cat) = fitq2_catalog.as_ref() {
            Some(fitq2::fitq2_layout_directory(
                &args.manifest,
                Some(&args.native_lib),
                cfg,
                fitq2_cat.routed_manifest.draft_decoder_tiers(),
                "rtx-tp1",
            )?)
        } else if let RoutedBackend::Exl3 { codebook, tiers, .. } = &routed_backend {
            Some(resolve_legacy_mtp_exl3_package_dir(
                &args.native_lib,
                cfg,
                *codebook,
                tiers,
                catalog.and_then(|c| c.exl3()),
            )?)
        } else {
            None
        }
    } else {
        None
    };

    let trunk_fitq2_entries = fitq2_catalog
        .as_ref()
        .filter(|_| onboard_may_run)
        .map(|fitq2_cat| {
            let pkg = trunk_exl3_pkg.as_deref().expect("resolved trunk exl3 package");
            trunk_packages_at_start(cfg, fitq2_cat, pkg, &resolved, peers.len(), args.rtx_expert_layers)
        });
    let mut fitq2_startup = if let Some(fitq2_cat) = fitq2_catalog.as_ref() {
        Some(plan_fitq2_routed_startup_packages(
            &resolved,
            geom,
            ranks,
            trunk_fitq2_entries.as_deref(),
            trunk_preload_rows,
            (drafting && mtp_is_exl3)
                .then(|| mtp_exl3_pkg.as_deref().expect("resolved mtp exl3 package")),
            fitq2_cat.mtp_is_ragged,
        )?)
    } else {
        None
    };
    // The preloaded modules are the ones the routed executions bind: INT8 decode programs where the launch resolved
    // them, and the trunk's INT8 prefill programs in place of its 16-bit ones. The drafter binds no prefill program.
    let rtx_selection = rtx_selection(&resolved);
    let trunk_prefill = Exl3Prefill::from(resolved.routed_prefill);
    let mut trunk_fitq2_plan = None;
    let rtx_expert_ws = if onboard_may_run {
        Some(match &routed_backend {
            RoutedBackend::Mxfp4 => {
                let fp8_tensors = catalog.and_then(|c| c.fp8()).expect("checked mxfp4");
                RoutedExperts::plan_trunk_workspace(
                    &physical,
                    fp8_tensors,
                    &args.native_lib,
                    &trunk_sublayers,
                    max_expert_rows,
                )?
            }
            RoutedBackend::Exl3 { .. } => {
                if let Some((tile_order, workspace, charged)) =
                    fitq2_startup.as_mut().and_then(|p| p.trunk.take())
                {
                    trunk_fitq2_plan = Some((tile_order, workspace));
                    charged
                } else {
                    let pkg = trunk_exl3_pkg.as_deref().expect("resolved trunk exl3 package");
                    ensure!(
                        ranks == 1,
                        "NemoChonk legacy EXL3/FITQ RTX onboarding currently supports 1 GPU (got {ranks})"
                    );
                    workspace::RtxExpertWorkspace {
                        scratch: RoutedExperts::plan_trunk_exl3_workspace_bytes(
                            pkg,
                            geom,
                            max_expert_rows,
                            Exl3Prefill::A16,
                        )?,
                        output: 0,
                    }
                }
            }
        })
    } else {
        None
    };
    let mut mtp_fitq2_plan = None;
    let mtp_expert_ws = if drafting {
        if mtp_is_exl3 {
            if let Some((tile_order, workspace, charged)) =
                fitq2_startup.as_mut().and_then(|p| p.mtp.take())
            {
                mtp_fitq2_plan = Some((tile_order, workspace));
                Some(charged)
            } else {
                let pkg = mtp_exl3_pkg.as_deref().expect("resolved mtp exl3 package");
                Some(workspace::RtxExpertWorkspace {
                    scratch: MtpExpertsBackend::plan_exl3_workspace_bytes(
                        pkg,
                        geom,
                        resolved.decode_rows,
                    )?,
                    output: 0,
                })
            }
        } else if fitq2_catalog.is_some() {
            // Defer native FITQ 2.0 hybrid MXFP4 MTP refusal to `gate_fitq2_native_before_mount`
            // so `verify_fitq2_program_bank` runs first and emits the single pre-mount refusal.
            None
        } else {
            let mtp_fp8 = hybrid_mtp_fp8
                .as_ref()
                .or_else(|| catalog.and_then(|c| c.fp8()))
                .context("NemoChonk MTP MXFP4 expert catalog missing")?;
            Some(MtpExperts::plan_workspace(
                mtp_fp8,
                &args.native_lib,
                cfg.n_layers,
                resolved.decode_rows,
            )?)
        }
    } else {
        None
    };
    let spark_exl3_ws = if !peers.is_empty() && routed_backend.is_exl3() {
        let executions = recipe::spark_executions_for(
            cfg,
            &routed_backend,
            resolved.decode_rows as u64,
            resolved.prefill.unit_rows,
            resolved.prefill.waves,
            resolved.fitq_decode.routed,
        )?;
        if let Some(fitq2) = fitq2_catalog.as_ref() {
            let RoutedBackend::Exl3 { codebook, tiers } = &routed_backend else {
                unreachable!("checked is_exl3")
            };
            resolve_fitq2_spark_exl3_workspaces(
                cfg,
                fitq2,
                *codebook,
                tiers,
                peers.len(),
                &executions,
                resolved.fitq_prefill,
                resolved.fitq_decode,
                args.manifest.as_path(),
            )?
        } else {
            let catalog = catalog.expect("checked non-fitq2 catalog");
            let mut per_rank = Vec::with_capacity(peers.len());
            for rank in 0..peers.len() {
                let (ws, policy) = workspace::spark_exl3_workspace_from_catalog(
                    catalog,
                    cfg,
                    peers.len(),
                    rank,
                    &executions,
                    resolved.fitq_prefill,
                    Some(args.manifest.as_path()),
                )?;
                ensure!(
                    policy == resolved.routed_prefill,
                    "NemoChonk Spark EXL3 rank {rank} priced routed prefill {policy} differs from admitted {}",
                    resolved.routed_prefill
                );
                per_rank.push(ws);
            }
            Some(per_rank)
        }
    } else {
        None
    };
    let host_geom = cache::prefix_geometry(
        cfg,
        ranks,
        resolved.kv,
        drafting,
        resolved.decode_rows as u64,
    )?;
    let raw_host_quota = budget.host_prefix.map_or(0, |(quota, _)| quota);
    let explicit_host_budget = matches!(
        prefix.host_cache_bytes,
        crate::shared::prefix::HostBudget::Bytes(_)
    );
    let kv_tier_plan_mode = prefix.kv_tier.into_plan_mode();
    let kv_tier_entries = prefix.mark_rule(resolved.concurrency).entries as u64;
    let kv_tier_min_tokens = Some(prefix.prefix_cache_min_tokens as u64);
    let kv_tier_host = if kv_tier_plan_mode.is_enabled() {
        Some(
            cuteafd_loader_plan::plan::layout::plan_kv_tier_host_vault_presolve(
                kv_tier_plan_mode,
                raw_host_quota,
                explicit_host_budget,
                &spark_bytes,
                None,
                host_geom,
                kv_tier_entries,
                kv_tier_min_tokens,
            )
            .context("NemoChonk KV_TIER host vault sizing")?,
        )
    } else {
        None
    };
    let settings = settings(
        args,
        cfg,
        &resolved,
        budget,
        host.0,
        rtx_expert_ws,
        mtp_expert_ws,
        trellis_plans[0].as_deref(),
        spark_exl3_ws,
        kv_tier_host,
    );

    let preload_plan = ExpertModulePreloadPlan::resolve(
        onboard_may_run,
        &routed_backend,
        drafting,
        mtp_is_exl3,
        trunk_preload_rows,
        resolved.decode_rows,
    );
    let mut preloaded_trunk_fp8: Vec<Option<Fp8Modules>> = (0..ranks).map(|_| None).collect();
    let mut preloaded_trunk_exl3: Vec<Option<Vec<Exl3Modules<'_>>>> =
        (0..ranks).map(|_| None).collect();
    let mut preloaded_mtp_fp8 = None;
    let mut preloaded_mtp_exl3 = None;
    let first_trunk_sublayer = *trunk_sublayers
        .first()
        .context("NemoChonk checkpoint has no trunk MoE sublayers")?;
    let inventory =
        RuntimeInventory::measure(&library, &physical, InventoryPhase::PreWeight, |id| {
            let rank = physical
                .iter()
                .position(|&d| d == id)
                .context("NemoChonk PreWeight sample device missing")?;
            progs[rank].load_matching(|name| rank_names[rank].contains(name))?;
            if ranks == 2 {
                let other = physical[1 - rank];
                library.cuda_enable_peer(other)?;
                library.peer_exchange_initialize()?;
                library.peer_abort_initialize()?;
                if cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics() {
                    library.peer_diagnostic_initialize()?;
                }
            }
            if rank == 0 && !peers.is_empty() {
                library
                    .v41_compact_reducer()?
                    .require_plane_reduction(u32::try_from(peers.len())?)?;
            }
            if preload_plan.trunk_fp8 {
                let fp8_tensors = catalog.and_then(|c| c.fp8()).expect("checked mxfp4");
                preloaded_trunk_fp8[rank] = Some(experts::preload_modules(
                    &args.native_lib,
                    fp8_tensors,
                    first_trunk_sublayer,
                    ranks,
                    rank,
                )?);
            }
            if let Some(rows) = preload_plan.trunk_exl3_rows {
                let pkg = trunk_exl3_pkg.as_deref().expect("resolved trunk exl3 package");
                preloaded_trunk_exl3[rank] = preload_trunk_exl3(
                    devices[rank],
                    pkg,
                    trunk_fitq2_entries.as_deref().zip(trunk_fitq2_plan.as_ref().map(|(order, _)| *order)),
                    ranks,
                    rows,
                    geom,
                    &resolved,
                )?;
            }
            if rank == head && preload_plan.mtp_fp8 && fitq2_catalog.is_none() {
                let mtp_fp8 = hybrid_mtp_fp8
                    .as_ref()
                    .or_else(|| catalog.and_then(|c| c.fp8()))
                    .context("NemoChonk MTP MXFP4 expert catalog missing")?;
                preloaded_mtp_fp8 = Some(experts::preload_modules(
                    &args.native_lib,
                    mtp_fp8,
                    cfg.n_layers,
                    1,
                    0,
                )?);
            }
            if let Some(rows) = (rank == head).then_some(preload_plan.mtp_exl3_rows).flatten() {
                let pkg = mtp_exl3_pkg.as_deref().expect("resolved mtp exl3 package");
                if let Some(tile_order) = fitq2_catalog
                    .as_ref()
                    .filter(|c| c.mtp_is_ragged)
                    .and_then(|_| mtp_fitq2_plan.as_ref().map(|(o, _)| *o))
                {
                    let mtp_entry = cuteafd_core::ExpertPackage {
                        geometry: geom,
                        package: pkg.to_path_buf(),
                        layers: vec![cfg.n_layers],
                        ragged: true,
                        decode_only: false,
                    };
                    preloaded_mtp_exl3 = Some(preload_fitq2_packages_modules(
                        devices[head],
                        &[mtp_entry],
                        1,
                        rows,
                        routed_programs(&resolved),
                        tile_order,
                    )?);
                } else {
                    preloaded_mtp_exl3 = Some(Exl3Tp2::preload_whole_modules(
                        devices[head],
                        pkg,
                        rows,
                        geom,
                        rtx_selection,
                    )?);
                }
            }
            Ok(())
        })?;

    let inv = plan::header_inventory_for(
        cfg,
        input,
        resolved.core_mode,
        settings.mtp,
        ranks,
        peers.len(),
    )?;
    let refused = |r: p::Refusal| anyhow::anyhow!("NemoChonk placement refused: {r}");
    let kv_dsa = resolved.kv.dsa;
    let base_settings = settings;
    let requested_swap = recipe::ExpertSwapOptions {
        boundary: resolved.expert_swap_boundary,
        prefill_on_card: resolved.expert_prefill_on_card,
        budget_bytes: args.engine.expert_static_budget_bytes,
        ranking: args.engine.load_expert_static_ranking()?,
        saved_use: args.engine.saved_use.clone(),
    };
    let mut run_solve = |inventory: &RuntimeInventory,
                         requested_swap: &recipe::ExpertSwapOptions,
                         next_kv_tier_host: Option<cuteafd_core::prefix::KvTierHostVaultPlan>|
     -> Result<_> {
        let solve_budgets = budgets(
            &inventory.gpus,
            &spark_bytes,
            host,
            prefix.host_cache_headroom_bytes,
        );
        let mut candidate = base_settings.clone();
        candidate.kv_tier_host = next_kv_tier_host;
        resolved.expert_swap_boundary = requested_swap.boundary;
        if let Some(fitq2_cat) = fitq2_catalog
            .as_ref()
            .filter(|_| resolved.expert_swap_boundary.is_enabled())
        {
            let view = checkpoint
                .view
                .as_ref()
                .context("NemoChonk FITQ 2.0 expert paging requires CheckpointView")?;
            let (tile_order, _) = trunk_fitq2_plan.as_ref().context(
                "NemoChonk FITQ 2.0 expert paging requires RTX trunk tile order",
            )?;
            let tile_order = *tile_order;
            if resolved.expert_swap_boundary.is_online() {
                ensure!(
                    tile_order == cuteafd_loader_placement::formats::fitq2::ExpertTileOrder::InputMajor,
                    "NemoChonk EXPERT_SWAP_BOUNDARY=on requires InputMajor tile order, got {tile_order:?}"
                );
            }
            let routed_progs = routed_programs(&resolved);
            let admitted = admit_requested_expert_swap(&mut resolved, requested_swap, |swap| recipe::admit_with_boundary(
                cfg,
                fitq2_cat,
                view,
                &inv,
                candidate.clone(),
                solve_budgets.clone(),
                tile_order,
                swap,
                |ws_rows, compact| {
                    let entries = packages_on_card(trunk_fitq2_entries.as_deref().unwrap_or_default(), compact);
                    let ws = RoutedExperts::plan_trunk_fitq2_packages_workspace(
                        &entries,
                        ranks,
                        ws_rows,
                        routed_progs,
                        tile_order,
                    )?;
                    Ok(workspace::RtxExpertWorkspace {
                        scratch: u64::try_from(ws.requests[0])?,
                        output: u64::try_from(ws.requests[1])?,
                    })
                },
            )
            .map_err(|err| {
                if candidate.mtp
                    && cuteafd_loader_placement::placement::expert_cache::is_capacity_shortfall(&err)
                    && recipe::fits_without_mtp(cfg, &inv, &candidate, solve_budgets.clone())
                {
                    err.context(
                        "It fits without the MTP drafter: pass --mtp 0 or SPECULATOR=off to serve without it",
                    )
                } else {
                    err
                }
            }))?;
            Ok((cfg.clone(), inv.clone(), (
                admitted.settings,
                admitted.solved,
                admitted.no_onboard,
                admitted.encoder,
                admitted.placement,
                admitted.partial_expert_cache,
            )))
        } else {
            let solve_refused = |r: p::Refusal| {
                if candidate.mtp
                    && cuteafd_loader_placement::placement::fitq2_admission::lacks_memory(&r)
                    && recipe::fits_without_mtp(cfg, &inv, &candidate, solve_budgets.clone())
                {
                    anyhow::anyhow!(
                        "NemoChonk placement refused: {r}. It fits without the MTP drafter: pass \
                         --mtp 0 or SPECULATOR=off to serve without it."
                    )
                } else {
                    refused(r)
                }
            };
            recipe::place_dsa(
                cfg,
                &inv,
                |cfg, inv| {
                    let trellis = trellis_plans[cfg.dsa_moved].as_deref();
                    let settings = recipe::Settings {
                        trellis_scratch: trellis.map(|plans| plans.iter().map(|t| t.body).collect()),
                        ..candidate.clone()
                    };
                    let (solved, no_onboard, vision) = recipe::solve(cfg, inv, &settings, solve_budgets.clone())?;
                    let placed = recipe::execution(cfg, inv, &settings, &solved, no_onboard)?;
                    Ok((settings, solved, no_onboard, vision, placed, None))
                },
                |(_, solved, _, vision, ..)| recipe::dsa_rank(solved, vision.as_ref()),
            )
            .map_err(&solve_refused)
        }
    };
    let place = |inventory: &RuntimeInventory, requested_swap: &recipe::ExpertSwapOptions| {
        let initial = run_solve(inventory, requested_swap, kv_tier_host)?;
        let spark_cfg = initial.0.clone();
        recipe::finalize_kv_tier_host_with_readmit(
            &spark_cfg,
            ranks,
            peers.len(),
            kv_dsa,
            kv_tier_plan_mode,
            raw_host_quota,
            explicit_host_budget,
            None,
            host_geom,
            kv_tier_entries,
            kv_tier_min_tokens,
            "NemoChonk",
            kv_tier_host,
            initial,
            |(_, _, (_, solved, _, _, _, _))| solved,
            |next| run_solve(inventory, requested_swap, next),
        )
    };
    let (inventory, placed) = place_and_release_unused_programs(
        inventory,
        &requested_swap,
        partial_only_zero_pin,
        place,
        |(_, (_, _, (.., partial_cache)), _)| partial_cache.is_some(),
        |loaded| {
            preloaded_trunk_exl3.fill_with(|| None);
            let mut released = RuntimeInventory::measure(&library, &physical, InventoryPhase::PreWeight, |_| Ok(()))?;
            for (gpu, before) in released.gpus.iter_mut().zip(&loaded.gpus) {
                gpu.module_bytes = before.module_bytes.saturating_sub(gpu.free_bytes.saturating_sub(before.free_bytes));
            }
            Ok(released)
        },
    )?;
    let (kv_tier_host, (placed_cfg, inv, (settings, solved, no_onboard, vision_placement, placed, partial_cache)), mut spark_kv_plan) = placed;
    let _ = no_onboard;
    // From here on every owner reads the chosen split.
    let cfg = &placed_cfg;
    if !inv.moved_targets.is_empty() {
        tracing::info!("NemoChonk {}", recipe::dsa_split_note(cfg));
    }

    resolved.context = usize::try_from(solved.served_context())?;
    let shape = scheduler::Shape::new(&resolved, budget.host_prefix.map_or(0, |(quota, _)| quota))?;
    let pages = usize::try_from(solved.pool_tokens / cache::PAGE_ROWS)?;
    let gdp_layout = GdpStateLayout::new(
        cfg,
        ranks,
        resolved.concurrency,
        usize::try_from(budget.marks)?,
        resolved.decode_rows,
        drafting,
    )?;
    let dsa_layouts: Vec<DsaPageLayout> = (0..ranks)
        .map(|rank| DsaPageLayout::new(cfg, rank, ranks, resolved.kv.dsa, pages))
        .collect::<Result<_>>()?;
    for dsa_layout in &dsa_layouts {
        shape.check_rank(&gdp_layout, dsa_layout)?;
    }

    if drafting {
        use crate::shared::draft::report::{self, Kind, Placement};
        let lead = solved.decisions.draft_home.context("NemoChonk MTP has no admitted home")?;
        report::publish(report::admitted(Kind::Mtp, Placement::Whole, lead, &physical, &solved)?);
    }
    cuteafd_bench::context::ResolvedSettings::placement(&placed)
        .value("core-view", resolved.core_view.name())
        .value("max-context-tokens", resolved.context)
        .value("prefix-cache-entries", prefix.prefix_cache_entries)
        .value("expert-swap-boundary", resolved.expert_swap_boundary.to_string())
        .value("expert-prefill-on-card", resolved.expert_prefill_on_card.to_string())
        .publish();

    let onboard = placed.onboard_layers;
    let rtx_sublayers = trunk_sublayers[..onboard].to_vec();
    let spark_sublayers = trunk_sublayers[onboard..].to_vec();
    ensure!(
        spark_sublayers.is_empty() == peers.is_empty(),
        "NemoChonk placement resolved {} Spark routed layers with {} Spark peers",
        spark_sublayers.len(),
        peers.len()
    );

    let working = SparkWorkingSet {
        rtx_layers: rtx_sublayers.clone(),
        spark_layers: spark_sublayers.clone(),
        spark_ranks: peers.len(),
        prefill_lanes: 1,
    };
    let reserves = nemochonk_graphs::reserve_policies(
        ranks,
        !peers.is_empty(),
        resolved.decode_graphs,
        resolved.decode_rows,
    )
    .map_err(|error| anyhow::anyhow!("NemoChonk graph reserve: {error}"))?;
    ready::publish_inputs(
        args,
        library.loaded_path(),
        &inventory,
        &solved,
        &resolved,
        &working,
        kv_tier_host.map_or(shape.host_prefix_bytes, |p| p.total_pinned_bytes),
        &reserves,
        vision_placement.as_ref(),
    )?;

    let transport_config = TcpTransportConfig::default();
    let spark_link_layout = if spark_sublayers.is_empty() {
        None
    } else {
        Some(
            recipe::spark_link_for(cfg, peers.len(), &settings, inv.spark_ingress())
                .map_err(refused)?
                .into_iter()
                .next()
                .context("NemoChonk placement has no Spark link")?,
        )
    };
    // Verify native FITQ 2.0 C5/C6 AOT program bank (`fitq_abi == 1` dense policies,
    // ungated clamped_relu2 routed manifests, and runtime-required ELF64 libraries/LUTs) AND
    // reject unsupported native FITQ 2.0 routed placements BEFORE connecting to Sparks or
    // mounting trunk/vision/MTP weights onto GPUs.
    let head_device = devices[head];
    let fitq2_gate_req = fitq2_catalog.as_ref().map(|fitq2| {
        (
            cfg,
            fitq2,
            fitq2_program_bank_request(
                &args.manifest,
                ranks,
                peers.len(),
                onboard,
                drafting,
                &resolved,
            ),
            Fitq2RoutedPlacementCheck {
                has_legacy_expert_catalog: catalog.is_some(),
                drafting,
                mtp_is_exl3,
            },
            partial_cache.as_ref().map(|c| c.workspace_rows),
        )
    });
    let StartupMountResult {
        rank_weights,
        media,
        trunk_experts,
        mtp: (mtp_weights, mtp_experts),
    } = run_gated_startup_mounts(
        fitq2_gate_req
            .as_ref()
            .map(|(gate_cfg, fitq2, req, placement, partial_rows)| {
                (*gate_cfg, *fitq2, req, *placement, *partial_rows)
            }),
        |bank_report| -> Result<_> {
            if let Some(layout) = &spark_link_layout {
                let view = checkpoint
                    .view
                    .as_ref()
                    .context("NemoChonk Spark admission requires selected checkpoint view")?;
                let model = spark_model_admission(cfg, geom, &routed_backend, &settings, layout)?;
                let solved_owners = recipe::spark_execution_owners(&solved, peers.len(), onboard)?;
                let admission = if let Some(fitq2_cat) = fitq2_catalog.as_ref() {
                    // `SparkAdmission::plan_fitq2` delegates to shared `compute_spark_admission_budget`,
                    // which already charges `MemoryPolicy::current().spark_reserve` + SM121 driver
                    // overhead via `spark_worker_future_bytes`, matching Spark worker `service.rs`.
                    let spark_device_budgets: Vec<usize> = spark_bytes
                        .iter()
                        .map(|&bytes| {
                            usize::try_from(bytes)
                                .context("NemoChonk FITQ 2.0 Spark device budget overflow")
                        })
                        .collect::<Result<_>>()?;
                    let admission = plan_fitq2_spark_admission(
                        cfg,
                        fitq2_cat,
                        view,
                        geom,
                        &working,
                        ranks,
                        peers.len(),
                        model,
                        routed_programs(&resolved),
                        &args.manifest,
                        Some(&args.native_lib),
                        bank_report,
                        &spark_device_budgets,
                    )?;
                    ensure!(
                        admission.execution_owners() == Some(solved_owners.as_slice()),
                        "NemoChonk FITQ 2.0 Spark admission execution owners {:?} differ from solved owners {:?}",
                        admission.execution_owners(),
                        solved_owners
                    );
                    admission
                } else {
                    let catalog = catalog
                        .context("NemoChonk Spark admission requires routed expert catalog")?;
                    SparkAdmission::plan_view(
                        view,
                        geom,
                        Some(catalog),
                        &working,
                        peers.len(),
                        model,
                    )?
                    .with_fitq_prefill(Some(catalog), resolved.routed_prefill)
                    .with_execution_owners(solved_owners)?
                };
                let expected = recipe::expected_spark_assignments(cfg, &inv, &settings, onboard)
                    .map_err(refused)?;
                admission.verify_assignment_bytes(&expected)?;
                Ok(Some(admission.start(peers)?))
            } else {
                Ok(None)
            }
        },
        |pending| -> Result<Vec<RankWeights<'_>>> {
            // Mount trunk core arenas on all coordinator GPUs concurrently while Sparks admit & load their shards
            // (native FITQ 2.0 streams directly into `DeviceWeightArena` through `#1061` `shared::fitq2_staging`).
            load_while_admitting(pending, || {
                (0..ranks)
                    .map(|rank| {
                        RankWeights::load(
                            devices[rank],
                            checkpoint,
                            cfg,
                            resolved.core_mode,
                            rank,
                            ranks,
                        )
                    })
                    .collect::<Result<Vec<_>>>()
            })
        },
        || -> Result<_> {
            // Mount bundled Pixtral 30L still tower (Spark-first when Sparks are admitted, RTX fallback
            // when local, Off when disabled/unadmitted) before measuring remaining local expert budget.
            verify_vision_placement(
                &resolved,
                &args.engine.media.vision_peers,
                vision_placement.as_ref(),
            )?;
            let media_cache = if vision_placement
                .as_ref()
                .is_some_and(EncoderPlacement::vision_on)
            {
                settings.media_cache_bytes
            } else {
                0
            };
            let mut media = crate::shared::vision::still::Ready::load(
                &args.engine.media,
                &args.snapshot,
                &args.native_lib,
                &library,
                &physical,
                vision_placement.clone(),
                cuteafd_loader_io::media::ImageFamily::Mistral,
                media_cache,
            )?;
            let media_push = std::mem::take(&mut media.push);
            if !media_push.records().operands.is_empty() || !media_push.records().steps.is_empty() {
                crate::shared::experts::rtx::push::load_alone_with_media(
                    &args.snapshot,
                    &devices,
                    media_push,
                    || Ok(()),
                )?;
            } else {
                media_push.commit()?;
            }
            library.cuda_set_device(devices[0].id)?;
            if let Some(vp) = vision_placement
                .as_ref()
                .filter(|p| p.kind != EncoderKind::Off)
            {
                tracing::info!(
                    placement = ?vp.kind,
                    weights = vp.weights,
                    scratch = vp.scratch,
                    replicas = ?vp.replicas,
                    media_cache_bytes = media.cache_bytes,
                    "NemoChonk Pixtral 30L vision tower ready"
                );
            }
            Ok(media)
        },
        || -> Result<_> {
            // Mount optional onboarded RTX trunk prefix (or unified whole-pinned + partial-cached
            // 1..=2 GPU arenas when `EXPERT_SWAP_BOUNDARY=static|on`).
            if let Some(cache) = partial_cache.as_ref() {
                let pkg = trunk_exl3_pkg
                    .as_deref()
                    .context("NemoChonk FITQ 2.0 partial cache requires RTX package directory")?;
                let fitq2_cat = fitq2_catalog
                    .as_ref()
                    .context("NemoChonk FITQ 2.0 partial cache requires Fitq2Catalog")?;
                let view = checkpoint
                    .view
                    .as_ref()
                    .context("NemoChonk FITQ 2.0 partial cache requires CheckpointView")?;
                let (tile_order, _) = trunk_fitq2_plan.context(
                    "NemoChonk FITQ 2.0 partial cache requires Option-C tile order",
                )?;
                let card_sublayers: Vec<usize> = cache.rtx_layers.iter().map(|&(sublayer, _)| sublayer).collect();
                let entries = fitq2_cat.trunk_expert_packages(cfg, pkg, &card_sublayers);
                let workspace = RoutedExperts::plan_trunk_fitq2_packages_workspace(
                    &entries,
                    ranks,
                    cache.workspace_rows,
                    routed_programs(&resolved),
                    tile_order,
                )?;
                let trunk_budgets: Vec<usize> = devices
                    .iter()
                    .map(|d| Ok(d.run(|| library.cuda_allocatable_memory_info())?.0))
                    .collect::<Result<_>>()?;
                let selected_preloaded = preloaded_trunk_exl3
                    .into_iter()
                    .map(|opt| {
                        opt.map(|mods| {
                            Exl3Tp2::select_preloaded_modules_for_packages(
                                mods,
                                &entries,
                                &card_sublayers,
                                cache.workspace_rows,
                                geom,
                                rtx_selection,
                                trunk_prefill,
                            )
                        })
                        .transpose()
                    })
                    .collect::<Result<Vec<_>>>()?;
                drop(preloaded_trunk_fp8);
                let loaded = RoutedExperts::load_trunk_fitq2_partial_multi(
                    &devices,
                    cfg,
                    fitq2_cat,
                    view,
                    pkg,
                    cache,
                    workspace,
                    &trunk_budgets,
                    selected_preloaded,
                )?;
                let charged_total = cache
                    .card_workspace[0]
                    .checked_add(cache.card_workspace[1])
                    .context("NemoChonk partial RTX workspace charge overflow")?;
                ensure!(
                    loaded.workspace_bytes() as u64 == charged_total,
                    "NemoChonk partial RTX routed-expert workspace {} B differs from charged {charged_total} B",
                    loaded.workspace_bytes(),
                );
                Ok(Some(loaded))
            } else if rtx_sublayers.is_empty() {
                drop(preloaded_trunk_fp8);
                drop(preloaded_trunk_exl3);
                Ok(None)
            } else {
                let trunk_budgets: Vec<usize> = devices
                    .iter()
                    .map(|d| Ok(d.run(|| library.cuda_allocatable_memory_info())?.0))
                    .collect::<Result<_>>()?;
                let loaded = match &routed_backend {
                    RoutedBackend::Mxfp4 => {
                        let fp8_tensors = catalog.and_then(|c| c.fp8()).expect("checked mxfp4");
                        RoutedExperts::load_trunk(
                            &devices,
                            fp8_tensors,
                            &args.native_lib,
                            rtx_sublayers,
                            max_expert_rows,
                            &trunk_budgets,
                            preloaded_trunk_fp8,
                        )?
                    }
                    RoutedBackend::Exl3 { .. } => {
                        let pkg = trunk_exl3_pkg.as_deref().expect("resolved trunk exl3 package");
                        if let Some(fitq2_cat) = fitq2_catalog.as_ref() {
                            let view = checkpoint
                                .view
                                .as_ref()
                                .context("NemoChonk FITQ 2.0 trunk experts require CheckpointView")?;
                            let (tile_order, workspace) = trunk_fitq2_plan
                                .context("NemoChonk FITQ 2.0 trunk Option-C tile order and workspace plan missing")?;
                            let rtx_entries = fitq2_cat.trunk_expert_packages(cfg, pkg, &rtx_sublayers);
                            let selected_preloaded = if rtx_entries.len() > 1
                                || rtx_entries.iter().any(|e| e.ragged)
                            {
                                preloaded_trunk_exl3
                                    .into_iter()
                                    .map(|opt| {
                                        opt.map(|mods| {
                                            Exl3Tp2::select_preloaded_modules_for_packages(
                                                mods,
                                                &rtx_entries,
                                                &rtx_sublayers,
                                                max_expert_rows,
                                                geom,
                                                rtx_selection,
                                                trunk_prefill,
                                            )
                                        })
                                        .transpose()
                                    })
                                    .collect::<Result<Vec<_>>>()?
                            } else {
                                preloaded_trunk_exl3
                            };
                            RoutedExperts::load_trunk_fitq2(
                                &devices,
                                cfg,
                                fitq2_cat,
                                view,
                                geom,
                                pkg,
                                rtx_sublayers,
                                workspace,
                                &trunk_budgets,
                                tile_order,
                                selected_preloaded,
                            )?
                        } else {
                            ensure!(
                                ranks == 1,
                                "NemoChonk legacy EXL3/FITQ RTX onboarding currently supports 1 GPU (got {ranks})"
                            );
                            let catalog = catalog.context(
                                "NemoChonk legacy EXL3/FITQ RTX routed-expert execution requires catalog",
                            )?;
                            RoutedExperts::load_trunk_exl3(
                                devices[0],
                                catalog,
                                pkg,
                                rtx_sublayers,
                                cfg.moe.expert_latent_dim,
                                max_expert_rows,
                                trunk_budgets[0],
                                Exl3Prefill::A16,
                                preloaded_trunk_exl3[0].take(),
                            )?
                        }
                    }
                };
                if let Some(charged) = rtx_expert_ws {
                    let charged_total = charged.total()?;
                    ensure!(
                        loaded.workspace_bytes() as u64 == charged_total,
                        "NemoChonk onboarded RTX routed-expert workspace {} B differs from charged {charged_total} B (scratch={}, output={})",
                        loaded.workspace_bytes(),
                        charged.scratch,
                        charged.output
                    );
                }
                Ok(Some(loaded))
            }
        },
        || -> Result<_> {
            if drafting {
                let mtp_w =
                    RankWeights::load_mtp(head_device, checkpoint, cfg, resolved.core_mode, ranks)?;
                let mtp_budget = head_device.run(|| library.cuda_allocatable_memory_info())?.0;
                let mtp_exp = if mtp_is_exl3 {
                    let pkg = mtp_exl3_pkg.as_deref().expect("resolved mtp exl3 package");
                    if let Some(fitq2_cat) = fitq2_catalog.as_ref() {
                        let view = checkpoint
                            .view
                            .as_ref()
                            .context("NemoChonk FITQ 2.0 MTP experts require CheckpointView")?;
                        let (tile_order, workspace) = mtp_fitq2_plan
                            .context("NemoChonk FITQ 2.0 MTP Option-C tile order and workspace plan missing")?;
                        MtpExpertsBackend::load_fitq2(
                            head_device,
                            cfg,
                            fitq2_cat,
                            view,
                            geom,
                            pkg,
                            workspace,
                            mtp_budget,
                            tile_order,
                            preloaded_mtp_exl3.take(),
                        )?
                    } else {
                        let catalog = catalog.context(
                            "NemoChonk legacy EXL3/FITQ MTP routed-expert execution requires catalog",
                        )?;
                        MtpExpertsBackend::load_exl3(
                            head_device,
                            catalog,
                            pkg,
                            cfg.n_layers,
                            cfg.moe.expert_latent_dim,
                            resolved.decode_rows,
                            mtp_budget,
                            preloaded_mtp_exl3.take(),
                        )?
                    }
                } else {
                    let mtp_fp8 = hybrid_mtp_fp8
                        .as_ref()
                        .or_else(|| catalog.and_then(|c| c.fp8()))
                        .context("NemoChonk MTP MXFP4 expert catalog missing")?;
                    let dir = experts::package_directory(&args.native_lib, 1);
                    MtpExpertsBackend::Mxfp4(MtpExperts::load(
                        head_device,
                        mtp_fp8,
                        &dir,
                        cfg.n_layers,
                        resolved.decode_rows,
                        mtp_budget,
                        preloaded_mtp_fp8.take(),
                    )?)
                };
                if let Some(charged) = mtp_expert_ws {
                    let charged_total = charged.total()?;
                    ensure!(
                        mtp_exp.workspace_bytes() as u64 == charged_total,
                        "NemoChonk MTP expert workspace {} B differs from charged {charged_total} B (scratch={}, output={})",
                        mtp_exp.workspace_bytes(),
                        charged.scratch,
                        charged.output
                    );
                }
                Ok((Some(mtp_w), Some(mtp_exp)))
            } else {
                drop(preloaded_mtp_fp8);
                drop(preloaded_mtp_exl3);
                Ok((None, None))
            }
        },
    )?;

    let streams: Vec<Rc<Stream<'_>>> = devices
        .iter()
        .map(|&device| Ok(Rc::new(Stream::new(device)?)))
        .collect::<Result<_>>()?;
    let gdp_banks: Vec<Rc<super::state::GdpBank<'_>>> = (0..ranks)
        .map(|rank| {
            Ok(Rc::new(gdp_layout.allocate(
                rank,
                devices[rank],
                vec![Rc::clone(&streams[rank])],
            )?))
        })
        .collect::<Result<_>>()?;
    let dmabuf_kv = prefix.kv_tier.into_mode().uses_spark();
    let dsa_banks: Vec<Rc<super::state::DsaBank<'_>>> = (0..ranks)
        .map(|rank| {
            Ok(Rc::new(dsa_layouts[rank].allocate_with_dmabuf(
                rank,
                devices[rank],
                &gdp_layout,
                dmabuf_kv,
            )?))
        })
        .collect::<Result<_>>()?;
    let readers: Vec<Vec<Reader>> = (0..ranks)
        .map(|rank| {
            vec![Reader {
                device: devices[rank].id,
                stream: streams[rank].raw,
            }]
        })
        .collect();

    let device0 = devices[0];
    let partial_expert_cache = if let Some(cache) = partial_cache.as_ref() {
        let trunk_ref = trunk_experts.as_ref().context(
            "NemoChonk partial expert cache requires mounted RTX trunk expert lane(s)",
        )?;
        let dest_owners_by_card: Vec<Vec<Box<dyn crate::shared::experts::cache::RepackDestOwner>>> =
            trunk_ref
                .exl3_immutable_weights_per_card()?
                .into_iter()
                .map(|w| vec![Box::new(w) as Box<dyn crate::shared::experts::cache::RepackDestOwner>])
                .collect();
        Some(experts::PartialExpertCache::new_multi(
            &library,
            &devices,
            cfg,
            resolved.decode_rows,
            cache,
            peers,
            |card, sublayer| trunk_ref.exl3_fitq2_swap_target_on_card(card, sublayer),
            dest_owners_by_card,
        )?)
    } else {
        None
    };

    let spark_experts = if let Some(layout) = spark_link_layout {
        let ingress = inv.spark_ingress();
        let link_rows = usize::try_from(layout.geometry().endpoints.endpoint.capacity)?;
        let mut link = device0.run(|| {
            SparkLink::prepared(
                &library,
                SparkWorld::canonical(peers.len())?,
                peers,
                transport_config,
                layout,
            )
        })?;
        link.enable_terminal_ownership(Arc::clone(&library))?;
        if let Some(partial) = partial_expert_cache.as_ref() {
            link.enable_masked_routes()?;
            if let Some(observer) = partial.observer() {
                link.set_route_observer(observer)?;
            }
        }
        let unit_rows = usize::try_from(resolved.prefill.unit_rows)?;
        let waves = usize::try_from(resolved.prefill.waves)?;
        let boot_rows = unit_rows.max(resolved.decode_rows);
        let latent_geom = experts::latent_geometry_for(cfg, ingress)?;
        let boot_dtype = match ingress {
            SparkIngress::Bf16 => ExpertV2Dtype::Bf16,
            _ => ExpertV2Dtype::Fp8E4m3Ue8m0K32,
        };
        let boot_shape = latent_geom.bootstrap_shape(boot_rows, boot_rows, boot_dtype, true)?;
        device0.run(|| link.bootstrap(&boot_shape))?;
        ensure!(
            link.installed_grouping()?.len() == peers.len(),
            "NemoChonk Spark bootstrap requires installed grouping from all {} admitted ranks",
            peers.len()
        );
        let slot_bytes = usize::try_from(workspace::spark_wire_request_slot_bytes_for(
            cfg,
            resolved.prefill.unit_rows,
            ingress,
        )?)?;
        let logical_bytes = usize::try_from(workspace::spark_wire_request_logical_bytes_for(
            cfg,
            resolved.prefill.unit_rows,
            resolved.prefill.waves,
            ingress,
        )?)?;
        let charged_wire = recipe::spark_wire_request_owner(&solved)?;
        let wire_alloc = Allocation::aligned_64k(
            device0,
            logical_bytes,
            Tag::transport("nemochonk.r0.spark.wire"),
        )?;
        ensure!(
            wire_alloc.raw_buffer().bytes as u64 == charged_wire,
            "NemoChonk Spark wire request region {} B differs from charged {charged_wire} B",
            wire_alloc.raw_buffer().bytes
        );
        // SAFETY: `SparkExperts` declares `link` before `_wire_alloc` and `NemoChonkExecution::drop`
        // runs `terminal_quiesce -> stream.drain -> terminal_drain_copies -> terminal_release`
        // under `fatal_drain` before `_wire_alloc` can drop; each prefill slot is guarded by
        // `slot_in_flight` + `Waves::land`'s device wait on `stream0`.
        let request_planes = unsafe {
            experts::build_request_planes(
                wire_alloc.buffer,
                wire_alloc.backing_buffer(),
                slot_bytes,
                waves,
            )?
        };
        Some(SparkExperts::new_with_ingress(
            link,
            &library,
            cfg,
            ingress,
            PLACEMENT_VERSION,
            resolved.decode_rows,
            unit_rows,
            link_rows,
            request_planes,
            Some(wire_alloc),
        )?)
    } else {
        None
    };

    let selector_owners = solved
        .facts
        .allocations
        .iter()
        .filter(|a| a.id.starts_with("selector."))
        .cloned()
        .collect();
    let mounts: Vec<Mount<'_>> = rank_weights
        .into_iter()
        .zip(reserves)
        .enumerate()
        .map(|(rank, (weights, graph_reserve))| Mount {
            programs: &progs[rank],
            weights,
            gdp: Rc::clone(&gdp_banks[rank]),
            dsa: Rc::clone(&dsa_banks[rank]),
            stream: Rc::clone(&streams[rank]),
            graph_reserve,
        })
        .collect();
    let mut execution = NemoChonkExecution::new(
        cfg,
        &resolved,
        mounts,
        RoutedExperts {
            partial: partial_expert_cache,
            trunk: trunk_experts,
            spark: spark_experts,
            mtp: mtp_experts,
        },
        selector_owners,
    )?;

    let mtp_pages = mtp_weights
        .map(|w| -> Result<_> {
            let draft_pages = Rc::new(MtpPages::new(
                cfg,
                resolved.kv.draft,
                pages,
                resolved.concurrency,
                resolved.context,
                resolved.decode_rows,
                Rc::clone(&streams[head]),
            )?);
            execution.mount_mtp(&progs[head], w, Rc::clone(&draft_pages))?;
            Ok(draft_pages)
        })
        .transpose()?;

    crate::shared::memory_report::release_load_staging(&library)?;
    execution.prewarm_graphs()?;

    let vision_expander = if media.preparer.is_some() {
        let vision = cfg
            .vision
            .as_ref()
            .context("NemoChonk active vision requires vision_encoder in params.json")?;
        Some(cuteafd_loader_io::media::MistralSpanExpander {
            image: vision.image_token_id,
            row_break: vision.image_break_token_id,
            end: vision.image_end_token_id,
            merge: u32::try_from(vision.spatial_merge_size)?,
            vocabulary: u32::try_from(cfg.vocab_size)?,
        })
    } else {
        None
    };

    let owners = scheduler::Owners {
        gdp: gdp_banks,
        dsa: dsa_banks,
        readers,
        mtp: mtp_pages,
    };
    let mut adapter = scheduler::Adapter::new(cfg, owners, execution, shape, vision_expander)?;
    if let Some(plan) = kv_tier_host {
        adapter = adapter.with_planned_kv_tier_host(plan);
    }
    if let Some(spark_kv_plan) = spark_kv_plan.take() {
        adapter = adapter.with_spark_kv_tier(
            crate::shared::prefix::SparkKvTierSpec {
                library: Arc::clone(&library),
                peers: peers.to_vec(),
                per_rank_arena_bytes: usize::try_from(spark_kv_plan.per_rank_arena_bytes)?,
                gpu_ids: physical.clone(),
                shared_ctx: None,
                timeout: std::time::Duration::from_secs(30),
            },
            format!("{ranks}xRTX+{}xSpark", peers.len()),
        );
    }
    library.cuda_set_device(head_device.id)?;
    let _keep_streams = streams;
    run(Runtime {
        adapter: &adapter,
        resolved: &resolved,
        prefix: &prefix,
        onboard_layers: placed.onboard_layers,
        rtx_experts: placed.onboard_layers > 0 || (drafting && mtp_is_exl3),
        rtx_trunk_experts: placed.onboard_layers > 0,
        spark_experts: !peers.is_empty() && placed.onboard_layers < trunk_sublayers.len(),
        vision_placement,
        media_encoder: media.encoder,
        media_preparer: media.preparer,
        media_cache_bytes: media.cache_bytes,
        check_usage: &|| ready::check_usage(&library, &physical, &solved),
    })
}

pub(super) struct ReadyMedia {
    pub placement: Option<EncoderPlacement>,
    pub preparer: Option<Arc<MediaPreparer>>,
    pub health: Option<Arc<AtomicBool>>,
}

pub(super) fn serve(
    request: Request<'_>,
    eos: Vec<u32>,
    receive: &mut tokio::sync::mpsc::Receiver<NativeRequest>,
    stats: &Mutex<serde_json::Value>,
    initialized: impl FnOnce(&Resolved, usize, ReadyMedia) -> Result<()>,
) -> Result<()> {
    let args = request.args;
    let cfg = request.cfg;
    let checkpoint = request.input.checkpoint();
    with_runtime(request, |runtime| {
        // Report the admitted layout once at serving readiness, outside golden runs.
        let cell = plan::measured::ServingCell {
            cfg,
            checkpoint,
            rtx: runtime.resolved.ranks(),
            sparks: args.peers.len(),
            concurrency: runtime.resolved.concurrency as u64,
            decode_rows: runtime.resolved.decode_rows as u64,
            mtp_depth: runtime.resolved.mtp,
            decode_graphs: runtime.resolved.decode_graphs,
            prefill_rows: runtime.resolved.prefill.unit_rows,
            prefill_waves: runtime.resolved.prefill.waves,
            replies: spark_reply::requested(),
            fitq_prefill: runtime.resolved.fitq_prefill,
            vision: runtime.vision_placement.as_ref().is_some_and(EncoderPlacement::vision_on),
            kv: runtime.resolved.kv,
            host_prefix: runtime.adapter.shape().host_prefix_bytes > 0,
            fitq_decode: runtime.resolved.fitq_decode,
            rtx_experts: runtime.rtx_experts,
            rtx_trunk_experts: runtime.rtx_trunk_experts,
            spark_experts: runtime.spark_experts,
        };
        let ready_media = ReadyMedia {
            placement: runtime.vision_placement,
            preparer: runtime.media_preparer,
            health: runtime.media_encoder.health_handle(),
        };
        let mut ready_media = Some(ready_media);
        runtime.adapter.enable_decode_share()?;
        scheduler::schedule(
            runtime.adapter,
            &args.snapshot,
            receive,
            stats,
            runtime.resolved.concurrency,
            args.engine.draft_length,
            eos,
            runtime.prefix,
            args.decode_share,
            args.loop_abort.config(),
            args.token_select,
            runtime.media_encoder,
            runtime.media_cache_bytes,
            crate::shared::gpu_turn::primary_process_gpu_turn(runtime.resolved.ranks() > 1),
            || {
                (runtime.check_usage)()?;
                for warning in cell.unmeasured() {
                    warning.emit();
                }
                let compact_layers = checkpoint
                    .view
                    .as_ref()
                    .and_then(|view| view.fitq2()?.ragged.as_ref())
                    .is_some_and(|ragged| ragged.has_ragged_layers());
                if let Some(warning) = fitq2::expert_swap_unqualified_warning(
                    cell.cfg,
                    runtime.resolved.expert_swap_boundary,
                    runtime.resolved.ranks(),
                    args.peers.len(),
                    runtime.resolved.mtp > 0,
                    compact_layers,
                ) {
                    warning.emit();
                }
                if cell.spark_experts
                    && cuteafd_loader_nemochonk::families::nemochonk::fitq2::is_fitq2_checkpoint(
                        cell.checkpoint,
                    )
                {
                    if let Some(warning) =
                        cuteafd_core::tp_units::fitq_unqualified_spark_world_warning(
                            "nemochonk",
                            cell.cfg.moe.expert_hidden_dim,
                            cell.sparks,
                        )
                    {
                        warning.emit();
                    }
                }
                initialized(
                    runtime.resolved,
                    runtime.onboard_layers,
                    ready_media.take().context("NemoChonk duplicate readiness")?,
                )
            },
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::plan::{fitq_decode::Decode, fitq_prefill::Policy};
    use crate::families::nemochonk::options::{self, tests::nano_config};
    use clap::Parser;

    #[derive(clap::Parser)]
    struct Cli {
        #[command(flatten)]
        args: options::Args,
    }

    #[test]
    fn compressed_reply_reducer_is_required_and_preloaded_only_on_the_link_owner() {
        use cuteafd_core::spark_reply::{SparkReplyFormat::*, SparkReplyFormats};
        let common = BTreeSet::from(["model".to_owned()]);
        for (prefill, decode, compressed) in [
            (None, None, false),
            (Some(Bf16), Some(Bf16), false),
            (Some(Fp8), None, true),
            (None, Some(Nvfp4), true),
        ] {
            let replies = SparkReplyFormats { prefill, decode };
            for (rank, sparks) in [(0, 0), (0, 2), (1, 2)] {
                let names = rank_program_names(&common, rank, sparks, replies);
                assert!(names.contains("model"));
                assert_eq!(
                    names.contains("expert_reply_reduce"),
                    compressed && rank == 0 && sparks > 0
                );
            }
        }
    }

    fn resolved_default() -> Resolved {
        let cfg = nano_config();
        let args = Cli::try_parse_from(["nemochonk", "--host-cache-bytes", "0"])
            .unwrap()
            .args;
        options::resolve(&args, &cfg, true, 0).unwrap()
    }

    #[test]
    fn device_marks_budget_covers_all_rank_shards() -> Result<()> {
        use cuteafd_core::GqaRowServingLayout;
        let cfg = nano_config();
        let mut resolved = resolved_default();
        let mut prefix = Cli::try_parse_from(["nemochonk", "--host-cache-bytes", "0"])?.args.prefix;
        prefix.prefix_cache_entries = 16;
        prefix.prefix_cache_mark_mib = 64;
        resolved.decode_rows = 64;
        for ranks in [1, 2] {
            resolved.devices = (0..ranks as i32).collect();
            for format in [GqaRowServingLayout::I8, GqaRowServingLayout::I4m] {
                resolved.kv.dsa = format;
                let mut bytes = 0;
                for rank in 0..ranks {
                    bytes += cache::rank_geometry(&cfg, rank, ranks, resolved.kv, false, 64)?.retained_mark_bytes;
                }
                let expected = (64 << 20) / bytes;
                assert!(expected > 0 && expected < 34);
                assert_eq!(prefix_budget(&cfg, &resolved, &prefix, 128 << 30)?.marks, expected);
            }
        }
        Ok(())
    }

    #[test]
    fn startup_resolves_host_staging_and_device_only_marks() -> Result<()> {
        use crate::shared::prefix::{HostBudget, HostCachePlacementArg};
        let cfg = nano_config();
        let resolved = resolved_default();
        let mut prefix = Cli::try_parse_from(["nemochonk"])?.args.prefix;
        prefix.prefix_cache_entries = 16;
        prefix.host_cache_bytes = HostBudget::Auto;
        let total = 16u64 << 30;
        let auto = prefix_budget(&cfg, &resolved, &prefix, total)?;
        assert_eq!(auto.marks, cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS);
        let (quota, chunk) = auto.host_prefix.unwrap();
        assert!(quota <= total / 4 && quota % chunk == 0);

        prefix.host_cache_bytes = HostBudget::Bytes(chunk);
        assert!(prefix_budget(&cfg, &resolved, &prefix, total).is_err());
        prefix.host_cache_bytes = HostBudget::Bytes(4 * chunk);
        let fixed = prefix_budget(&cfg, &resolved, &prefix, total)?;
        assert_eq!(fixed.host_prefix, Some((4 * chunk, chunk)));
        prefix.host_cache_placement = HostCachePlacementArg::Spark;
        assert!(prefix_budget(&cfg, &resolved, &prefix, total).is_err());

        prefix.host_cache_placement = HostCachePlacementArg::Local;
        prefix.host_cache_bytes = HostBudget::Bytes(0);
        prefix.prefix_cache_mark_mib = 2048;
        let device = prefix_budget(&cfg, &resolved, &prefix, total)?;
        assert_eq!(device.host_prefix, None);
        assert_eq!(
            device.marks as usize,
            prefix.mark_rule(resolved.concurrency).slots(cache::prefix_geometry(&cfg, resolved.ranks(), resolved.kv, false, 64)?.mark_bytes as usize)
        );
        prefix.prefix_cache_mark_mib = 0;
        assert!(prefix_budget(&cfg, &resolved, &prefix, total).is_err());
        prefix.host_cache_bytes = HostBudget::Auto;
        prefix.prefix_cache_entries = 0;
        let off = prefix_budget(&cfg, &resolved, &prefix, total)?;
        assert_eq!((off.host_prefix, off.marks), (None, 0));
        prefix.host_cache_bytes = HostBudget::Bytes(768 << 20);
        assert_eq!(prefix_budget(&cfg, &resolved, &prefix, total)?, off);
        Ok(())
    }

    #[test]
    fn check_rejects_oversized_and_partial_rtx_expert_layers_fail_closed() {
        let resolved = resolved_default();
        let routed = nano_config().moe_blocks().len();
        let base = Layout {
            peers: &[],
            onboard: OnboardSetting::Auto,
            routed_layers: routed,
            has_supported_experts: true,
            replies: Default::default(),
            routed_is_fitq: false,
        };
        assert_eq!(check(&resolved, &base), Ok(()));
        assert_eq!(
            check(&resolved, &Layout { onboard: OnboardSetting::All, ..base }),
            Ok(())
        );
        assert_eq!(
            check(&resolved, &Layout { onboard: OnboardSetting::Layers(routed), ..base }),
            Ok(())
        );
        assert_eq!(
            check(&resolved, &Layout { onboard: OnboardSetting::Layers(routed - 1), ..base }),
            Err(LayoutError::PartialOnboard)
        );
        assert_eq!(
            check(&resolved, &Layout { onboard: OnboardSetting::Layers(0), ..base }),
            Err(LayoutError::PartialOnboard)
        );
        let err = check(
            &resolved,
            &Layout {
                onboard: OnboardSetting::Layers(routed + 5),
                ..base
            },
        )
        .unwrap_err();
        assert_eq!(
            err,
            LayoutError::ExcessOnboard {
                requested: routed + 5,
                available: routed,
            }
        );
        let msg = err.to_string();
        assert!(
            msg.contains(&(routed + 5).to_string()) && msg.contains(&routed.to_string()),
            "expected error to name both requested and available counts: {msg}"
        );
    }

    #[test]
    fn check_admits_hybrid_and_all_spark_layouts_and_refuses_bad_peers_or_replies() {
        let resolved = resolved_default();
        let routed = options::tests::flash_config().moe_blocks().len();
        let p0: std::net::SocketAddr = "10.0.0.1:9000".parse().unwrap();
        let p1: std::net::SocketAddr = "10.0.0.2:9000".parse().unwrap();
        let peers = [p0, p1];
        let base = Layout {
            peers: &peers,
            onboard: OnboardSetting::Auto,
            routed_layers: routed,
            has_supported_experts: true,
            replies: Default::default(),
            routed_is_fitq: false,
        };
        assert_eq!(check(&resolved, &base), Ok(()));
        assert_eq!(
            check(&resolved, &Layout { onboard: OnboardSetting::Layers(0), ..base }),
            Ok(())
        );
        assert_eq!(
            check(&resolved, &Layout { onboard: OnboardSetting::Layers(6), ..base }),
            Ok(())
        );
        assert_eq!(
            check(&resolved, &Layout { onboard: OnboardSetting::Layers(routed + 1), ..base }),
            Err(LayoutError::ExcessOnboard {
                requested: routed + 1,
                available: routed,
            })
        );
        let dup = [p0, p0];
        assert_eq!(
            check(&resolved, &Layout { peers: &dup, ..base }),
            Err(LayoutError::RepeatedPeer)
        );
        let nine = vec![p0; 9];
        assert_eq!(
            check(&resolved, &Layout { peers: &nine, ..base }),
            Err(LayoutError::Capability(plan::ServingRefusal::TooManySparks { sparks: 9 }))
        );
        assert_eq!(
            check(
                &resolved,
                &Layout {
                    replies: spark_reply::SparkReplyFormats {
                        prefill: Some(spark_reply::SparkReplyFormat::I8),
                        decode: None,
                    },
                    ..base
                }
            ),
            Err(LayoutError::Capability(plan::ServingRefusal::CompressedSparkReplies))
        );
        assert_eq!(
            check(
                &resolved,
                &Layout {
                    replies: spark_reply::SparkReplyFormats {
                        prefill: None,
                        decode: Some(spark_reply::SparkReplyFormat::I8),
                    },
                    ..base
                }
            ),
            Err(LayoutError::Capability(plan::ServingRefusal::CompressedSparkReplies))
        );
        let mut with_graphs = resolved.clone();
        with_graphs.decode_graphs = true;
        assert_eq!(check(&with_graphs, &base), Ok(()));
        let mut without_graphs = resolved.clone();
        without_graphs.decode_graphs = false;
        assert_eq!(check(&without_graphs, &base), Ok(()));
        let mut with_int_kv = resolved.clone();
        with_int_kv.kv.dsa = cuteafd_core::GqaRowServingLayout::I8;
        with_int_kv.kv.draft = cuteafd_core::GqaPlaneKvLayout::I8;
        assert_eq!(check(&with_int_kv, &base), Ok(()));
        with_int_kv.kv.dsa = cuteafd_core::GqaRowServingLayout::I8I4;
        assert_eq!(check(&with_int_kv, &base), Ok(()));
        with_int_kv.kv.dsa = cuteafd_core::GqaRowServingLayout::I4;
        assert_eq!(check(&with_int_kv, &base), Ok(()));
        with_int_kv.kv.dsa = cuteafd_core::GqaRowServingLayout::I4m;
        assert_eq!(
            check(&with_int_kv, &base),
            Err(LayoutError::Capability(plan::ServingRefusal::UnsupportedDsaKv(
                cuteafd_core::GqaRowServingLayout::I4m
            )))
        );
        for bad_rows in [16usize, 32, 96, 256] {
            let mut with_bad_rows = resolved.clone();
            with_bad_rows.decode_rows = bad_rows;
            assert_eq!(
                check(&with_bad_rows, &base),
                Err(LayoutError::Capability(
                    plan::ServingRefusal::UnsupportedDecodeRows {
                        decode_rows: bad_rows as u64,
                    }
                ))
            );
        }
        let mut with_wide_rows = resolved.clone();
        with_wide_rows.decode_rows = 128;
        assert_eq!(check(&with_wide_rows, &base), Ok(()));

        let tp2_args = Cli::try_parse_from([
            "nemochonk",
            "--host-cache-bytes",
            "0",
            "--device",
            "0",
            "--split-device",
            "1",
        ])
        .unwrap()
        .args;
        let nano_tp2 = options::resolve(&tp2_args, &nano_config(), true, 0).unwrap();
        assert_eq!(
            check(
                &nano_tp2,
                &Layout {
                    peers: &[],
                    onboard: OnboardSetting::Auto,
                    routed_layers: nano_config().moe_blocks().len(),
                    has_supported_experts: true,
                    replies: Default::default(),
                    routed_is_fitq: false,
                }
            ),
            Ok(())
        );
        let flash_tp2 = options::resolve(&tp2_args, &options::tests::flash_config(), true, 2).unwrap();
        assert_eq!(check(&flash_tp2, &base), Ok(()));
    }

    #[test]
    fn spark_admission_reconciles_device_and_pinned_workspace_receipts_fail_closed() -> Result<()> {
        use cuteafd_core::expert_geometry::{
            ModelAdmissionResponse, RuntimeSample, SparkRuntimeDetail, SparkRuntimeInventory,
        };
        use cuteafd_loader_nemochonk::plan::families::nemochonk::tests::{
            flash_params_json, write_consolidated_snapshot,
        };

        let dir = tempfile::tempdir()?;
        write_consolidated_snapshot(dir.path(), &flash_params_json());
        let input = PlanInput::open_with_families(dir.path(), cuteafd_loader_nemochonk::FAMILIES)?;
        let cfg = NemoChonkConfig::from_params(&input.checkpoint().config)?;
        let catalog = input.expert_catalog()?;
        let geom = geometry(&cfg, catalog)?;
        let inv = plan::header_inventory_for(
            &cfg,
            &input,
            cuteafd_loader_nemochonk::families::nemochonk::config::CoreNumericsMode::Bf16,
            true,
            1,
            2,
        )?;
        let onboard = 8usize;
        let settings = recipe::Settings {
            context: p::Context::resolve(262_144, Some(262_144)),
            pool: Some(262_144),
            target: None,
            slots: 16,
            marks: 2,
            decode_rows: 64,
            device_sampling: true,
            prefill: p::PrefillShape { rows: 2752, waves: 3 },
            kv: cuteafd_loader_placement::family_options::NemoChonkKvFormats::DEFAULT,
            onboard: p::Pin::Exact(onboard as u64),
            mtp: true,
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            vision_replicas: 1,
            vision_peer_ranks: None,
            media_cache_bytes: 0,
            graphs: false,
            host_prefix: None,
            replies: Default::default(),
            weight_limit: None,
            peer_diagnostics: false,
            rtx_expert_workspace: None,
            mtp_expert_workspace: None,
            fitq_prefill: Default::default(),
            fitq_decode: Default::default(),
            trellis_scratch: None,
            head_trellis_scratch: None,
            mtp_trellis_scratch: None,
            spark_exl3_workspaces: None,
            partial_expert_cache: None,
            dmabuf_kv: false,
            kv_tier_host: None,
        };
        let budgets = vec![
            recipe::planned_budget(0, 96u64 << 30),
            recipe::spark_budget(0, 115u64 << 30),
            recipe::spark_budget(1, 115u64 << 30),
            p::Budget {
                id: "host".into(),
                locations: vec![p::Location::HOST, p::Location::PINNED],
                physical_bytes: 256u64 << 30,
                logical_bytes: 256u64 << 30,
                headroom: 26u64 << 30,
                baseline: p::Baseline::Sampled {
                    free: 200u64 << 30,
                    phase: p::Phase::Load,
                    source: "test".into(),
                },
            },
        ];
        let (solved, _, _) = recipe::solve(&cfg, &inv, &settings, budgets)
            .map_err(|r| anyhow::anyhow!("{r}"))?;
        let owners = recipe::spark_execution_owners(&solved, 2, onboard)?;
        assert_eq!(owners.len(), 2);
        assert_eq!(owners[0].device_bytes, 885_774_336);
        assert_eq!(owners[0].pinned_bytes, 797_696);

        let trunk_sublayers: Vec<usize> = cfg
            .moe_blocks()
            .iter()
            .map(|&b| cfg.blocks[b].mixer_sublayer)
            .collect();
        let working = SparkWorkingSet {
            rtx_layers: trunk_sublayers[..onboard].to_vec(),
            spark_layers: trunk_sublayers[onboard..].to_vec(),
            spark_ranks: 2,
            prefill_lanes: 1,
        };
        let link_layout = recipe::spark_link(&cfg, 2, &settings)
            .map_err(|r| anyhow::anyhow!("{r}"))?
            .into_iter()
            .next()
            .context("missing Spark link layout")?;
        let executions = recipe::spark_executions(64, 2752, 3)?;
        let model = ModelAdmission::for_clients(
            geom,
            link_layout.geometry().endpoints.endpoint,
            link_layout.geometry().endpoints.rings,
            1,
            executions,
        )?;
        // Wrong owner rank count fails closed.
        let wrong_count = SparkAdmission::plan_original_for_test(
            dir.path(),
            geom,
            Some(catalog),
            &working,
            2,
            model.clone(),
        )?
        .with_execution_owners(vec![owners[0]]);
        assert!(wrong_count.is_err());

        let admission = SparkAdmission::plan_original_for_test(
            dir.path(),
            geom,
            Some(catalog),
            &working,
            2,
            model,
        )?
        .with_execution_owners(owners.clone())?;
        let expected = recipe::expected_spark_assignments(&cfg, &inv, &settings, onboard)
            .map_err(|r| anyhow::anyhow!("{r}"))?;
        admission.verify_assignment_bytes(&expected)?;

        let make_reports = |dev_delta: u64, pin_delta: u64, res_delta: u64, arch: &str, sms: u32| {
            admission
                .assignments_for_test()
                .iter()
                .enumerate()
                .map(|(rank, a)| ModelAdmissionResponse {
                    rank: a.rank,
                    resident_bytes: a.resident_bytes + res_delta,
                    slices: a.slices.clone(),
                    mapped_ring_bytes: a.io.mapped_rings,
                    host_exchange_bytes: a.io.host_exchange,
                    row_indices_bytes: a.io.row_indices,
                    runtime: SparkRuntimeInventory {
                        sample: RuntimeSample {
                            device: 0,
                            arch: arch.into(),
                            sms,
                            driver: "13.0".into(),
                            total_bytes: 130_594_156_544,
                            free_bytes: 116_069_015_552,
                            context_bytes: 8_090_367_248,
                            module_bytes: 0,
                        },
                        workspace_bytes: owners[rank].device_bytes + dev_delta,
                        pinned_workspace_bytes: owners[rank].pinned_bytes + pin_delta,
                        detail: SparkRuntimeDetail::default(),
                    },
                    remote_engram: Default::default(),
                })
                .collect::<Vec<_>>()
        };

        // Exact SM121 device + pinned workspace receipt reconciles cleanly.
        admission.reconcile_for_test(&make_reports(0, 0, 0, "sm_121", 48))?;
        // 1-byte device workspace drift fails closed.
        assert!(admission.reconcile_for_test(&make_reports(1, 0, 0, "sm_121", 48)).is_err());
        // 1-byte pinned workspace drift fails closed.
        assert!(admission.reconcile_for_test(&make_reports(0, 1, 0, "sm_121", 48)).is_err());
        // 1-byte resident drift fails closed.
        assert!(admission.reconcile_for_test(&make_reports(0, 0, 1, "sm_121", 48)).is_err());
        // Wrong SM arch or SM count fails closed.
        assert!(admission.reconcile_for_test(&make_reports(0, 0, 0, "sm_120", 48)).is_err());
        assert!(admission.reconcile_for_test(&make_reports(0, 0, 0, "sm_121", 47)).is_err());
        Ok(())
    }

    #[test]
    fn verify_vision_placement_rejects_secondary_spark_rank_drift() {
        use super::super::options::{resolve, tests::flash_config, Args};
        use clap::Parser;
        #[derive(clap::Parser)]
        struct Cli {
            #[command(flatten)]
            args: Args,
        }
        let flash = flash_config();
        let cli = Cli::try_parse_from([
            "nemochonk",
            "--host-cache-bytes", "0",
            "--vision", "spark:0",
            "--vision-replicas", "2",
            "--vision-peers", "10.0.0.1:19442,10.0.0.2:19442",
            "--vision-peer-ranks", "0,1",
        ])
        .unwrap();
        let resolved = resolve(&cli.args, &flash, true, 3).unwrap();
        let peers = cli.args.media.vision_peers;

        let matching = EncoderPlacement {
            kind: EncoderKind::Spark { rank: 0 },
            weights: 1024,
            scratch: 1024,
            replicas: vec![1],
            reason: "test".into(),
            shortfall: 0,
        };
        assert!(verify_vision_placement(&resolved, &peers, Some(&matching)).is_ok());

        // Same replica count (2) and primary (0), but drifted secondary rank [0, 2] MUST fail!
        let drifted = EncoderPlacement {
            replicas: vec![2],
            ..matching.clone()
        };
        let err = verify_vision_placement(&resolved, &peers, Some(&drifted)).unwrap_err();
        assert!(err.to_string().contains("[0, 2]") && err.to_string().contains("[0, 1]"), "{err}");

        // Fallback to RTX when launcher bound Spark peers MUST also fail!
        let rtx = EncoderPlacement {
            kind: EncoderKind::Rtx { gpu: 0 },
            replicas: vec![],
            ..matching
        };
        assert!(verify_vision_placement(&resolved, &peers, Some(&rtx)).is_err());
    }

    /// Review #3393 Blocker #3: BF16-ingress EXL3 Spark execution owners derive directly from the
    /// shared `spark_slots` package computation (skipping segments; singleton package layout plus
    /// ONE BF16 input buffer and routes), match actual `Exl3Worker` singleton allocation bytes
    /// byte-for-byte, and reconcile fail-closed through `SparkAdmission`.
    #[test]
    fn spark_admission_exl3_bf16_reconciles_package_owners_and_worker_receipts_fail_closed() -> Result<()> {
        use crate::shared::experts::exl3::execution::{
            Exl3Epilogue, Exl3InputFormat, Exl3ReductionPlan, Exl3Workspace,
        };
        use cuteafd_core::expert_geometry::{
            ModelAdmissionResponse, RuntimeSample, SparkRuntimeDetail, SparkRuntimeInventory,
        };
        use cuteafd_loader_nemochonk::plan::families::nemochonk::tests::{
            flash_params_json, write_mc_mul1_snapshot_with_sha, write_mc_mul1_snapshot_with_widths,
            write_synthetic_nemochonk_sm121_exl3_package,
        };
        use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
        use cuteafd_loader_placement::plan::fitq_prefill;
        use sha2::{Digest, Sha256};

        let ckpt = tempfile::tempdir()?;
        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let _ = write_mc_mul1_snapshot_with_sha(ckpt.path(), &flash_params_json(), None, &sha);
        let view = CheckpointView::select(ckpt.path(), CoreView::Original)?;
        let input = PlanInput::open_view_with_families(&view, cuteafd_loader_nemochonk::FAMILIES)?;
        let cfg = NemoChonkConfig::from_params(&input.checkpoint().config)?;
        let catalog = input.expert_catalog()?;
        let geom = geometry(&cfg, catalog)?;
        let tiers = catalog.exl3().context("expected EXL3 catalog")?.decoder_tiers();

        let kit = tempfile::tempdir()?;
        let (programs_json, pkg_root) =
            write_synthetic_nemochonk_sm121_exl3_package(kit.path(), &cfg, tiers, 2, false);

        let inv = plan::header_inventory_for(
            &cfg,
            &input,
            cuteafd_loader_nemochonk::families::nemochonk::config::CoreNumericsMode::Bf16,
            true,
            1,
            2,
        )?;
        assert_eq!(inv.spark_ingress(), cuteafd_core::SparkIngress::Bf16);
        let onboard = 8usize;
        let executions = recipe::spark_executions_for(&cfg, &inv.routed_backend, 64, 2752, 3, Policy::Exact)?;

        // Derive exact per-rank Spark execution owners from the installed SM121 package (as startup.rs does).
        let mut spark_exl3_ws = Vec::with_capacity(2);
        for rank in 0..2 {
            let (ws, policy) = workspace::spark_exl3_workspace_from_catalog(
                catalog,
                &cfg,
                2,
                rank,
                &executions,
                fitq_prefill::Request::Auto,
                Some(programs_json.as_path()),
            )?;
            assert_eq!(policy, fitq_prefill::Policy::Exact);
            spark_exl3_ws.push(ws);
        }

        // Independently compute the ACTUAL Spark worker singleton allocation bytes (`Exl3Worker::plan_for_input`)
        // from the rank's on-disk `m*/v41_exl3.json` directories and assert byte-for-byte equality.
        let policy = cuteafd_core::Exl3RowPolicy::for_geometry(geom);
        let mut worker_receipts = Vec::with_capacity(2);
        for rank in 0..2 {
            let rank_dir = pkg_root.join(format!("tp2-rank{rank}"));
            let worker_ws = executions
                .workspace_bytes(|extent| {
                    let caps = policy.capacities(extent.capacity as usize)?;
                    let dirs: Vec<_> = caps.iter().map(|&c| rank_dir.join(format!("m{c}"))).collect();
                    Exl3ReductionPlan::new(&dirs)?;
                    let scratch = u64::try_from(Exl3Workspace::plan(
                        &dirs,
                        Exl3InputFormat::Bf16,
                        Exl3Epilogue::Sum,
                    )?)?;
                    let io = u64::from(extent.capacity)
                        * (u64::from(geom.hidden) * 2 + u64::from(geom.topk) * 8);
                    let pinned_staging = u64::from(extent.staging_rows) * u64::from(geom.topk) * 8;
                    Ok::<_, anyhow::Error>(cuteafd_core::OwnerBytes {
                        scratch,
                        io,
                        pinned_staging,
                    })
                })?
                .context("Spark worker receipt overflow")?;
            assert_eq!(spark_exl3_ws[rank], worker_ws);
            worker_receipts.push((worker_ws.device_bytes, worker_ws.pinned_bytes));
        }

        let settings = recipe::Settings {
            context: p::Context::resolve(262_144, Some(262_144)),
            pool: Some(262_144),
            target: None,
            slots: 16,
            marks: 2,
            decode_rows: 64,
            device_sampling: true,
            prefill: p::PrefillShape { rows: 2752, waves: 3 },
            kv: cuteafd_loader_placement::family_options::NemoChonkKvFormats::DEFAULT,
            onboard: p::Pin::Exact(onboard as u64),
            mtp: true,
            vision: cuteafd_loader_plan::plan::MediaMode::Off,
            vision_replicas: 1,
            vision_peer_ranks: None,
            media_cache_bytes: 0,
            graphs: false,
            host_prefix: None,
            replies: Default::default(),
            weight_limit: None,
            peer_diagnostics: false,
            rtx_expert_workspace: None,
            mtp_expert_workspace: None,
            fitq_prefill: fitq_prefill::Request::Auto,
            fitq_decode: Default::default(),
            trellis_scratch: None,
            head_trellis_scratch: None,
            mtp_trellis_scratch: None,
            spark_exl3_workspaces: Some(spark_exl3_ws.clone()),
            partial_expert_cache: None,
            dmabuf_kv: false,
            kv_tier_host: None,
        };
        let budgets = vec![
            recipe::planned_budget(0, 96u64 << 30),
            recipe::spark_budget(0, 115u64 << 30),
            recipe::spark_budget(1, 115u64 << 30),
            p::Budget {
                id: "host".into(),
                locations: vec![p::Location::HOST, p::Location::PINNED],
                physical_bytes: 256u64 << 30,
                logical_bytes: 256u64 << 30,
                headroom: 26u64 << 30,
                baseline: p::Baseline::Sampled {
                    free: 200u64 << 30,
                    phase: p::Phase::Load,
                    source: "test".into(),
                },
            },
        ];
        let (solved, _, _) = recipe::solve(&cfg, &inv, &settings, budgets)
            .map_err(|r| anyhow::anyhow!("{r}"))?;
        let owners = recipe::spark_execution_owners(&solved, 2, onboard)?;
        assert_eq!(owners, spark_exl3_ws);

        let trunk_sublayers: Vec<usize> = cfg
            .moe_blocks()
            .iter()
            .map(|&b| cfg.blocks[b].mixer_sublayer)
            .collect();
        let working = SparkWorkingSet {
            rtx_layers: trunk_sublayers[..onboard].to_vec(),
            spark_layers: trunk_sublayers[onboard..].to_vec(),
            spark_ranks: 2,
            prefill_lanes: 1,
        };
        let link_layout = recipe::spark_link_for(&cfg, 2, &settings, inv.spark_ingress())
            .map_err(|r| anyhow::anyhow!("{r}"))?
            .into_iter()
            .next()
            .context("missing Spark link layout")?;
        let model = ModelAdmission::for_clients(
            geom,
            link_layout.geometry().endpoints.endpoint,
            link_layout.geometry().endpoints.rings,
            1,
            executions,
        )?;
        // Production `SparkAdmission::plan_view` accepts the EXL3/FITQ companions and fails closed
        // specifically on the pre-export `missing Spark package recipe` guard until SparkInfer #923 lands.
        let pre_export_err = SparkAdmission::plan_view(
            &view,
            geom,
            Some(catalog),
            &working,
            2,
            model.clone(),
        )
        .err()
        .context("pre-export NemoChonk EXL3 plan_view must fail closed")?;
        let pre_export_msg = format!("{pre_export_err:#}");
        assert!(
            pre_export_msg.contains("missing Spark package recipe"),
            "expected pre-export MissingPackage refusal after EXL3 companion acceptance, got: {pre_export_msg}"
        );

        // A native menu has a valid slot ABI, but NemoChonk has no exported EXL3 family yet.
        let mixed = tempfile::tempdir()?;
        write_mc_mul1_snapshot_with_widths(
            mixed.path(), &flash_params_json(), None, &sha,
            cuteafd_loader_nemochonk::families::nemochonk::core::MtpLinear::Bf16, &[2, 3, 4],
        );
        let mixed_view = CheckpointView::select(mixed.path(), CoreView::Original)?;
        let mixed_input = PlanInput::open_view_with_families(&mixed_view, cuteafd_loader_nemochonk::FAMILIES)?;
        let err = SparkAdmission::plan_view(
            &mixed_view, geom, Some(mixed_input.expert_catalog()?), &working, 2, model.clone(),
        ).err().context("unexported three-width NemoChonk EXL3 plan_view must fail closed")?;
        let message = format!("{err:#}");
        assert!(message.contains("missing Spark package recipe") && message.contains("k22p53456-mul1"), "{message}");

        let admission = SparkAdmission::plan_pre_export_exl3_for_test(
            &view,
            geom,
            catalog,
            &working,
            2,
            model,
        )?
        .with_fitq_prefill(Some(catalog), fitq_prefill::Policy::Exact)
        .with_execution_owners(owners)?;
        let expected = recipe::expected_spark_assignments(&cfg, &inv, &settings, onboard)
            .map_err(|r| anyhow::anyhow!("{r}"))?;
        admission.verify_assignment_bytes(&expected)?;

        let make_reports = |dev_delta: u64, pin_delta: u64, res_delta: u64, arch: &str, sms: u32| {
            admission
                .assignments_for_test()
                .iter()
                .enumerate()
                .map(|(rank, a)| ModelAdmissionResponse {
                    rank: a.rank,
                    resident_bytes: a.resident_bytes + res_delta,
                    slices: a.slices.clone(),
                    mapped_ring_bytes: a.io.mapped_rings,
                    host_exchange_bytes: a.io.host_exchange,
                    row_indices_bytes: a.io.row_indices,
                    runtime: SparkRuntimeInventory {
                        sample: RuntimeSample {
                            device: 0,
                            arch: arch.into(),
                            sms,
                            driver: "13.0".into(),
                            total_bytes: 130_594_156_544,
                            free_bytes: 116_069_015_552,
                            context_bytes: 8_090_367_248,
                            module_bytes: 0,
                        },
                        workspace_bytes: worker_receipts[rank].0 + dev_delta,
                        pinned_workspace_bytes: worker_receipts[rank].1 + pin_delta,
                        detail: SparkRuntimeDetail::default(),
                    },
                    remote_engram: Default::default(),
                })
                .collect::<Vec<_>>()
        };

        // Exact Spark worker singleton receipts reconcile cleanly; any drift fails closed.
        admission.reconcile_for_test(&make_reports(0, 0, 0, "sm_121", 48))?;
        assert!(admission.reconcile_for_test(&make_reports(1, 0, 0, "sm_121", 48)).is_err());
        assert!(admission.reconcile_for_test(&make_reports(0, 1, 0, "sm_121", 48)).is_err());
        assert!(admission.reconcile_for_test(&make_reports(0, 0, 1, "sm_121", 48)).is_err());
        assert!(admission.reconcile_for_test(&make_reports(0, 0, 0, "sm_120", 48)).is_err());
        assert!(admission.reconcile_for_test(&make_reports(0, 0, 0, "sm_121", 47)).is_err());
        Ok(())
    }

    /// Review #3393 Important #4: EXL3 MTP draft modules preload during `PreWeight` inventory even
    /// when trunk onboarding is zero (`RTX_EXPERT_LAYERS=0` with Sparks), and `experts::MtpExpertsBackend::load_exl3`
    /// consumes the preloaded modules via `execution_with_modules` with zero late module loads.
    #[test]
    fn exl3_mtp_draft_modules_preload_even_with_zero_onboard() {
        let exl3 = RoutedBackend::Exl3 {
            codebook: cuteafd_loader_io::Exl3Codebook::Mul1,
            tiers: vec![2, 3],
        };
        // Zero trunk onboarding (`onboard_may_run = false`, e.g. RTX_EXPERT_LAYERS=0 with Sparks):
        // trunk EXL3 is skipped, while EXL3 MTP draft modules STILL preload at `decode_rows`.
        let zero_onboard = ExpertModulePreloadPlan::resolve(false, &exl3, true, true, 2752, 64);
        assert_eq!(
            zero_onboard,
            ExpertModulePreloadPlan {
                trunk_fp8: false,
                trunk_exl3_rows: None,
                mtp_fp8: false,
                mtp_exl3_rows: Some(64),
            }
        );

        // Wide decode rows (128) with zero onboard still preloads MTP EXL3 at 128.
        let zero_onboard_wide = ExpertModulePreloadPlan::resolve(false, &exl3, true, true, 2752, 128);
        assert_eq!(zero_onboard_wide.trunk_exl3_rows, None);
        assert_eq!(zero_onboard_wide.mtp_exl3_rows, Some(128));

        // Non-zero onboarding preloads both trunk (at max_expert_rows) and MTP (at decode_rows).
        let with_onboard = ExpertModulePreloadPlan::resolve(true, &exl3, true, true, 2752, 64);
        assert_eq!(
            with_onboard,
            ExpertModulePreloadPlan {
                trunk_fp8: false,
                trunk_exl3_rows: Some(2752),
                mtp_fp8: false,
                mtp_exl3_rows: Some(64),
            }
        );

        // Hybrid MC (EXL3 trunk, MXFP4 MTP) with zero onboard preloads only MXFP4 MTP.
        let hybrid = ExpertModulePreloadPlan::resolve(false, &exl3, true, false, 2752, 64);
        assert_eq!(
            hybrid,
            ExpertModulePreloadPlan {
                trunk_fp8: false,
                trunk_exl3_rows: None,
                mtp_fp8: true,
                mtp_exl3_rows: None,
            }
        );

        // Drafting disabled with zero onboard preloads nothing.
        let no_draft = ExpertModulePreloadPlan::resolve(false, &exl3, false, true, 2752, 64);
        assert_eq!(
            no_draft,
            ExpertModulePreloadPlan {
                trunk_fp8: false,
                trunk_exl3_rows: None,
                mtp_fp8: false,
                mtp_exl3_rows: None,
            }
        );

        // Guard against regressions back to late `weights.execution()` in `experts.rs`.
        let experts_src = include_str!("experts.rs");
        let load_exl3_body = experts_src
            .split("pub fn load_exl3(")
            .nth(1)
            .expect("MtpExpertsBackend::load_exl3")
            .split("pub fn workspace_bytes(")
            .next()
            .expect("load_exl3 body");
        assert!(
            load_exl3_body.contains("weights.execution_with_modules(preloaded)?")
                && !load_exl3_body.contains("weights.execution()?"),
            "MtpExpertsBackend::load_exl3 must bind preloaded modules, never load late"
        );
    }

    #[test]
    fn fitq2_native_startup_check_admits_even_spark_worlds_and_refuses_uneven_or_bad_replies() {
        use cuteafd_core::spark_reply::{SparkReplyFormat, SparkReplyFormats};
        use cuteafd_loader_io::formats::{exl3_storage::Exl3Codebook, fitq2::slots::SlotClass};
        use cuteafd_loader_nemochonk::{
            families::nemochonk::{config::CoreNumericsMode, weights::RoutedBackend},
            plan::families::nemochonk::tests::{
                flash_params_json, nano_params_json, write_fitq2_nemochonk_snapshot_with_sha,
                Fitq2FixtureOpts,
            },
        };
        use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
        use sha2::{Digest, Sha256};

        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let backend = RoutedBackend::Exl3 {
            codebook: Exl3Codebook::FitqF32,
            tiers: SlotClass::M.menu().to_vec(),
        };

        for (label, params) in [("Nano", nano_params_json()), ("Flash", flash_params_json())] {
            let dir = tempfile::tempdir().unwrap();
            let cfg = write_fitq2_nemochonk_snapshot_with_sha(
                dir.path(),
                &params,
                &Fitq2FixtureOpts::default(),
                &sha,
            );
            let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();

            for sparks in 0..=8usize {
                let peers: Vec<std::net::SocketAddr> = (0..sparks)
                    .map(|i| format!("127.0.0.1:{}", 19000 + i).parse().unwrap())
                    .collect();
                let args = Cli::try_parse_from(["nemochonk", "--host-cache-bytes", "0"])
                    .unwrap()
                    .args;
                let resolved = options::resolve_for_checkpoint_view(
                    &args, &cfg, &view, true, sparks, &backend,
                )
                .unwrap();
                assert_eq!(resolved.core_mode, CoreNumericsMode::Fitq2Native { uniform_width: Some(6) });
                check(
                    &resolved,
                    &Layout {
                        peers: &peers,
                        onboard: OnboardSetting::Auto,
                        routed_layers: cfg.moe_blocks().len(),
                        has_supported_experts: true,
                        replies: SparkReplyFormats::default(),
                        routed_is_fitq: true,
                    },
                )
                .unwrap_or_else(|e| panic!("{label} {sparks} Sparks should pass startup::check: {e}"));
            }

            // Compressed Spark replies fail closed on FITQ 2.0 (`Exl3SparkReplies`).
            let two_peers: Vec<std::net::SocketAddr> = (0..2)
                .map(|i| format!("127.0.0.1:{}", 19200 + i).parse().unwrap())
                .collect();
            let args = Cli::try_parse_from(["nemochonk", "--host-cache-bytes", "0"])
                .unwrap()
                .args;
            let resolved =
                options::resolve_for_checkpoint_view(&args, &cfg, &view, true, 2, &backend).unwrap();
            let reply_err = check(
                &resolved,
                &Layout {
                    peers: &two_peers,
                    onboard: OnboardSetting::Auto,
                    routed_layers: cfg.moe_blocks().len(),
                    has_supported_experts: true,
                    replies: SparkReplyFormats {
                        prefill: Some(SparkReplyFormat::Fp8),
                        decode: None,
                    },
                    routed_is_fitq: true,
                },
            )
            .unwrap_err();
            assert_eq!(
                reply_err,
                LayoutError::Capability(plan::ServingRefusal::Exl3SparkReplies)
            );
        }
    }

    #[test]
    fn fitq2_native_startup_bank_verification_accepts_c5_c6_and_refuses_pre_c5_c6() -> Result<()> {
        use cuteafd_loader_nemochonk::{
            families::nemochonk::fitq2::{
                verify_fitq2_program_bank, Fitq2Catalog, Fitq2ProgramBankRequest,
            },
            plan::families::nemochonk::tests::{
                flash_params_json, nano_params_json, write_fitq2_nemochonk_snapshot_with_sha,
                write_synthetic_nemochonk_fitq2_program_bank, Fitq2BankFixtureOpts,
                Fitq2FixtureOpts,
            },
        };
        use cuteafd_loader_placement::plan::{
            checkpoint::{CheckpointView, CoreView},
            fitq_prefill,
        };
        use sha2::{Digest, Sha256};

        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));

        for (label, params, rtx_gpus, sparks, onboard_layers) in [
            ("Nano 1xRTX+0Sparks", nano_params_json(), 1usize, 0usize, 18usize),
            ("Flash 1xRTX+2Sparks", flash_params_json(), 1usize, 2usize, 2usize),
        ] {
            let ckpt_dir = tempfile::tempdir()?;
            let cfg = write_fitq2_nemochonk_snapshot_with_sha(
                ckpt_dir.path(),
                &params,
                &Fitq2FixtureOpts::default(),
                &sha,
            );
            let view = CheckpointView::select(ckpt_dir.path(), CoreView::Original)?;
            let catalog = Fitq2Catalog::open(&cfg, &view, rtx_gpus)?;

            let ok_bank_dir = tempfile::tempdir()?;
            let ok_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                ok_bank_dir.path(),
                &cfg,
                &catalog,
                &Fitq2BankFixtureOpts {
                    rtx_worlds: vec![rtx_gpus],
                    spark_worlds: if sparks > 0 { vec![sparks] } else { vec![] },
                    include_mtp: true,
                    dense_family_abi: Some(1),
                    dense_program_abi: Some(1),
                    routed_abi: Some(1),
                    ..Default::default()
                },
            );
            let req = Fitq2ProgramBankRequest {
                manifest_path: &ok_manifest,
                rtx_gpus,
                sparks,
                onboard_layers,
                mtp: true,
                decode_rows: 64,
                prefill_rows: if sparks > 0 { 2752 } else { 4096 },
                prefill_waves: if sparks > 0 { 3 } else { 1 },
                fitq_prefill: fitq_prefill::Request::Auto,
                fitq_decode: Default::default(),
            };
            let report = verify_fitq2_program_bank(&cfg, &catalog, &req)?;
            assert!(report.dense_policies_verified > 0, "{label}");
            assert!(report.dense_programs_verified > 0, "{label}");
            assert!(report.rtx_routed_manifests_verified > 0, "{label}");
            assert!(report.mtp_routed_manifests_verified > 0, "{label}");
            assert_eq!(report.spark_routed_manifests_verified > 0, sparks > 0, "{label}");

            // Pre-C5/C6 MC-FITQ bank (`fitq_abi = 2` on dense or routed) MUST fail closed!
            for (tag, bad_opts) in [
                (
                    "pre-C5/C6 dense family fitq_abi=2",
                    Fitq2BankFixtureOpts {
                        rtx_worlds: vec![rtx_gpus],
                        spark_worlds: if sparks > 0 { vec![sparks] } else { vec![] },
                        dense_family_abi: Some(2),
                        ..Default::default()
                    },
                ),
                (
                    "pre-C5/C6 routed fitq_abi=2",
                    Fitq2BankFixtureOpts {
                        rtx_worlds: vec![rtx_gpus],
                        spark_worlds: if sparks > 0 { vec![sparks] } else { vec![] },
                        routed_abi: Some(2),
                        ..Default::default()
                    },
                ),
            ] {
                let bad_dir = tempfile::tempdir()?;
                let bad_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                    bad_dir.path(),
                    &cfg,
                    &catalog,
                    &bad_opts,
                );
                let bad_req = Fitq2ProgramBankRequest {
                    manifest_path: &bad_manifest,
                    ..req.clone()
                };
                assert!(
                    verify_fitq2_program_bank(&cfg, &catalog, &bad_req).is_err(),
                    "{label} ({tag}): pre-C5/C6 bank must fail closed"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn fitq2_native_pre_mount_gate_admits_wired_placements_and_refuses_bad_banks_or_hybrid_mtp()
    -> Result<()> {
        use cuteafd_loader_nemochonk::{
            families::nemochonk::fitq2::{
                verify_fitq2_program_bank, Fitq2Catalog, Fitq2ProgramBankRequest,
            },
            plan::families::nemochonk::tests::{
                flash_params_json, nano_params_json, synthetic_elf64_shared_object,
                write_fitq2_nemochonk_snapshot_with_sha,
                write_synthetic_nemochonk_fitq2_program_bank, Fitq2BankFixtureOpts,
                Fitq2FixtureOpts, HOST_ELF_MACHINE,
            },
        };
        use cuteafd_loader_placement::{
            formats::fitq2::ExpertTileOrder,
            plan::{
                checkpoint::{CheckpointView, CoreView},
                fitq_prefill,
            },
        };
        use sha2::{Digest, Sha256};
        use std::cell::RefCell;

        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));

        // Structural ordering invariant:
        // 1. Inside `with_runtime`, `run_gated_startup_mounts(` MUST precede Spark admission
        //    (`plan_fitq2_spark_admission` + `SparkAdmission::plan_view`), trunk weight mount
        //    (`RankWeights::load`), vision mount (`crate::shared::vision::still::Ready::load`),
        //    RTX routed expert mount (`RoutedExperts::load_trunk_fitq2` + `load_trunk_exl3`),
        //    and MTP weight + expert mount (`RankWeights::load_mtp` + `MtpExpertsBackend::load_fitq2`
        //    + `load_exl3`).
        // 2. Inside `run_gated_startup_mounts`, `gate_fitq2_native_before_mount(` MUST precede
        //    every admission and mount hook.
        // 3. `plan_fitq2_spark_admission` MUST delegate through `SparkAdmission::plan_fitq2(`.
        let src = include_str!("startup.rs");
        let with_runtime_body = src
            .split("pub(super) fn with_runtime")
            .nth(1)
            .expect("with_runtime body")
            .split("pub(super) struct ReadyMedia")
            .next()
            .expect("with_runtime end");
        let set_geom_pos = with_runtime_body
            .find("set_expert_geometry(")
            .expect("with_runtime must call set_expert_geometry");
        let reg_stage_pos = with_runtime_body
            .find("register_stage_inventory(")
            .expect("with_runtime must register rtx/native stage inventory for Dspark(0) MTP");
        let run_mounts_pos = with_runtime_body
            .find("run_gated_startup_mounts(")
            .expect("with_runtime must call run_gated_startup_mounts");
        assert!(
            set_geom_pos < reg_stage_pos && reg_stage_pos < run_mounts_pos,
            "register_stage_inventory ({reg_stage_pos}) must follow set_expert_geometry ({set_geom_pos}) \
             and precede run_gated_startup_mounts ({run_mounts_pos})"
        );
        for (label, needle) in [
            ("FITQ 2.0 Spark admission", "plan_fitq2_spark_admission("),
            ("legacy Spark admission", "SparkAdmission::plan_view("),
            ("trunk weight mount", "RankWeights::load("),
            ("vision mount", "crate::shared::vision::still::Ready::load("),
            ("FITQ 2.0 RTX trunk experts", "RoutedExperts::load_trunk_fitq2("),
            ("legacy EXL3 RTX trunk experts", "RoutedExperts::load_trunk_exl3("),
            ("MTP weight mount", "RankWeights::load_mtp("),
            ("FITQ 2.0 MTP experts", "MtpExpertsBackend::load_fitq2("),
            ("legacy EXL3 MTP experts", "MtpExpertsBackend::load_exl3("),
        ] {
            let pos = with_runtime_body
                .find(needle)
                .unwrap_or_else(|| panic!("with_runtime must call {needle}"));
            assert!(
                run_mounts_pos < pos,
                "run_gated_startup_mounts ({run_mounts_pos}) must precede {label} ({pos})"
            );
        }

        let helper_body = src
            .split("fn run_gated_startup_mounts")
            .nth(1)
            .expect("run_gated_startup_mounts body")
            .split("pub(super) fn with_runtime")
            .next()
            .expect("run_gated_startup_mounts end");
        let gate_pos = helper_body
            .find("gate_fitq2_native_before_mount(")
            .expect("run_gated_startup_mounts must call gate_fitq2_native_before_mount");
        for (label, needle) in [
            ("admit_sparks", "admit_sparks("),
            ("mount_trunk", "mount_trunk("),
            ("mount_vision", "mount_vision()"),
            ("mount_trunk_experts", "mount_trunk_experts()"),
            ("mount_mtp", "mount_mtp()"),
        ] {
            let pos = helper_body
                .find(needle)
                .unwrap_or_else(|| panic!("run_gated_startup_mounts must call {needle}"));
            assert!(
                gate_pos < pos,
                "gate_fitq2_native_before_mount ({gate_pos}) must precede {label} ({pos})"
            );
        }

        let spark_helper_body = src
            .split("pub(super) fn plan_fitq2_spark_admission")
            .nth(1)
            .expect("plan_fitq2_spark_admission body")
            .split("struct Fitq2RoutedPlacementCheck")
            .next()
            .expect("plan_fitq2_spark_admission end");
        assert!(
            spark_helper_body.contains("SparkAdmission::plan_fitq2("),
            "plan_fitq2_spark_admission must call SparkAdmission::plan_fitq2"
        );

        let experts_src = include_str!("experts.rs");
        let load_trunk_fitq2_body = experts_src
            .split("pub fn load_trunk_fitq2(")
            .nth(1)
            .expect("RoutedExperts::load_trunk_fitq2")
            .split("pub fn load_trunk_exl3(")
            .next()
            .expect("load_trunk_fitq2 body");
        assert!(
            load_trunk_fitq2_body.contains("Exl3Tp2Weights::load_fitq2(")
                && load_trunk_fitq2_body.contains("weights.execution_with_modules(")
                && !load_trunk_fitq2_body.contains("weights.execution()?"),
            "RoutedExperts::load_trunk_fitq2 must use Exl3Tp2Weights::load_fitq2 and preloaded modules"
        );

        // Control-flow harness exercising `run_gated_startup_mounts` with recording hooks so every
        // refused startup proves zero admission/trunk/vision/experts/MTP hooks were reached, and
        // every admitted startup proves exact hook ordering.
        let expected_order = vec![
            "admit_sparks",
            "mount_trunk",
            "mount_vision",
            "mount_trunk_experts",
            "mount_mtp",
        ];
        let run_with_hooks = |gate: Option<(
            &NemoChonkConfig,
            &Fitq2Catalog,
            &Fitq2ProgramBankRequest<'_>,
            Fitq2RoutedPlacementCheck,
        )>|
         -> (Result<()>, Vec<&'static str>) {
            let events = RefCell::new(Vec::<&'static str>::new());
            let outcome = run_gated_startup_mounts(
                gate.map(|(cfg, fitq2, req, placement)| (cfg, fitq2, req, placement, None)),
                |_bank_report| {
                    events.borrow_mut().push("admit_sparks");
                    Ok(())
                },
                |()| {
                    events.borrow_mut().push("mount_trunk");
                    Ok(())
                },
                || {
                    events.borrow_mut().push("mount_vision");
                    Ok(())
                },
                || {
                    events.borrow_mut().push("mount_trunk_experts");
                    Ok(())
                },
                || {
                    events.borrow_mut().push("mount_mtp");
                    Ok(())
                },
            )
            .map(|_| ());
            (outcome, events.into_inner())
        };

        // 1. Pre-C5/C6, missing Option-C layout, or corrupt/wrong-arch ELF banks MUST fail closed
        //    at bank verification BEFORE any admission or mount hook runs.
        let nano_ckpt = tempfile::tempdir()?;
        let nano_cfg = write_fitq2_nemochonk_snapshot_with_sha(
            nano_ckpt.path(),
            &nano_params_json(),
            &Fitq2FixtureOpts::default(),
            &sha,
        );
        let nano_view = CheckpointView::select(nano_ckpt.path(), CoreView::Original)?;
        let nano_cat = Fitq2Catalog::open(&nano_cfg, &nano_view, 1)?;
        let nano_moe = nano_cfg.moe_blocks().len();

        let base_req = Fitq2ProgramBankRequest {
            manifest_path: std::path::Path::new(""),
            rtx_gpus: 1,
            sparks: 0,
            onboard_layers: nano_moe,
            mtp: true,
            decode_rows: 64,
            prefill_rows: 4096,
            prefill_waves: 1,
            fitq_prefill: fitq_prefill::Request::Auto,
            fitq_decode: Default::default(),
        };
        const WRONG_HOST_ELF_MACHINE: u16 = if HOST_ELF_MACHINE == 62 { 183 } else { 62 };
        let wrong_arch_elf = synthetic_elf64_shared_object(WRONG_HOST_ELF_MACHINE);
        enum BankFault<'a> {
            None,
            Remove(&'a str),
            WriteBytes(&'a str, &'a [u8]),
        }
        for (tag, bad_opts, fault, want_substr) in [
            (
                "pre-C5/C6 dense family fitq_abi=2",
                Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![],
                    dense_family_abi: Some(2),
                    ..Default::default()
                },
                BankFault::None,
                "fitq_abi",
            ),
            (
                "pre-C5/C6 routed fitq_abi=2",
                Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![],
                    routed_abi: Some(2),
                    ..Default::default()
                },
                BankFault::None,
                "FitqF32",
            ),
            (
                "missing Option-C fitq2_routed_layout",
                Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![],
                    routed_layout: None,
                    ..Default::default()
                },
                BankFault::None,
                "fitq2_routed_layout",
            ),
            (
                "non-Option-C fitq2_routed_layout",
                Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![],
                    routed_layout: Some("option_a"),
                    ..Default::default()
                },
                BankFault::None,
                "fitq2_routed_layout",
            ),
            (
                "missing runtime libcuteafd_exl3.so",
                Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![],
                    ..Default::default()
                },
                BankFault::Remove("rtx-tp1/m80/libcuteafd_exl3.so"),
                "libcuteafd_exl3.so",
            ),
            (
                "nonempty invalid libcuteafd_exl3.so",
                Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![],
                    ..Default::default()
                },
                BankFault::WriteBytes("rtx-tp1/m80/libcuteafd_exl3.so", b"not-an-elf"),
                "libcuteafd_exl3.so",
            ),
            (
                "nonempty invalid routes/libv41_exl3_routes.so",
                Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![],
                    ..Default::default()
                },
                BankFault::WriteBytes(
                    "rtx-tp1/m80/routes/libv41_exl3_routes.so",
                    b"\x7fELF\x02\x01\x01truncated",
                ),
                "libv41_exl3_routes.so",
            ),
            (
                "wrong host architecture libcuteafd_exl3.so",
                Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![],
                    ..Default::default()
                },
                BankFault::WriteBytes("rtx-tp1/m80/libcuteafd_exl3.so", &wrong_arch_elf),
                "e_machine",
            ),
        ] {
            let pre_bank_dir = tempfile::tempdir()?;
            let pre_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                pre_bank_dir.path(),
                &nano_cfg,
                &nano_cat,
                &bad_opts,
            );
            let pkg = cuteafd_loader_io::Exl3Codebook::FitqF32.package_name(
                "nemochonk_nano",
                nano_cat.routed_manifest.decoder_tiers(),
            );
            match fault {
                BankFault::None => {}
                BankFault::Remove(rel) => {
                    std::fs::remove_file(
                        pre_bank_dir
                            .path()
                            .join("share/exl3")
                            .join(&pkg)
                            .join(rel),
                    )?;
                }
                BankFault::WriteBytes(rel, bytes) => {
                    std::fs::write(
                        pre_bank_dir
                            .path()
                            .join("share/exl3")
                            .join(&pkg)
                            .join(rel),
                        bytes,
                    )?;
                }
            }
            let pre_req = Fitq2ProgramBankRequest {
                manifest_path: &pre_manifest,
                ..base_req.clone()
            };
            let (pre_res, events) = run_with_hooks(Some((
                &nano_cfg,
                &nano_cat,
                &pre_req,
                Fitq2RoutedPlacementCheck {
                    has_legacy_expert_catalog: false,
                    drafting: true,
                    mtp_is_exl3: true,
                },
            )));
            let pre_err = pre_res.unwrap_err();
            let pre_msg = format!("{pre_err:#}");
            assert!(
                !pre_msg.contains("C5/C6 program bank verified") && pre_msg.contains(want_substr),
                "{tag}: bank check must fail with {want_substr:?}, got: {pre_msg}"
            );
            assert!(
                events.is_empty(),
                "{tag}: refused bank check must not invoke any admission/mount hook, got {events:?}"
            );
        }

        // 2. Valid C5/C6 banks MUST ADMIT live native FITQ 2.0 execution (with
        //    `has_legacy_expert_catalog == false`, zero legacy Exl3Catalog!) and run all 5
        //    admission/mount hooks in exact order across Nano 1x/2xRTX, Nano+MTP FITQ2,
        //    Flash 1xRTX+2Sparks, and Flash 2xRTX+4Sparks (both InputMajor and N64Major).
        let flash_ckpt = tempfile::tempdir()?;
        let flash_cfg = write_fitq2_nemochonk_snapshot_with_sha(
            flash_ckpt.path(),
            &flash_params_json(),
            &Fitq2FixtureOpts::default(),
            &sha,
        );
        let flash_view = CheckpointView::select(flash_ckpt.path(), CoreView::Original)?;

        for (layout_tag, expected_order_tile) in [
            ("option_c_input_major", ExpertTileOrder::InputMajor),
            ("option_c_n64_major", ExpertTileOrder::N64Major),
        ] {
            for (label, cfg, view, rtx_gpus, sparks, onboard, drafting) in [
                ("Nano 1xRTX no-MTP", &nano_cfg, &nano_view, 1usize, 0usize, nano_moe, false),
                ("Nano 1xRTX+MTP FITQ2", &nano_cfg, &nano_view, 1, 0, nano_moe, true),
                ("Nano 2xRTX no-MTP", &nano_cfg, &nano_view, 2, 0, nano_moe, false),
                ("Nano 2xRTX+MTP FITQ2", &nano_cfg, &nano_view, 2, 0, nano_moe, true),
                ("Flash 1xRTX+2Sparks onboard=0", &flash_cfg, &flash_view, 1, 2, 0, false),
                ("Flash 1xRTX+2Sparks+MTP", &flash_cfg, &flash_view, 1, 2, 2, true),
                ("Flash 2xRTX+4Sparks onboard=0", &flash_cfg, &flash_view, 2, 4, 0, false),
                ("Flash 2xRTX+4Sparks+MTP", &flash_cfg, &flash_view, 2, 4, 4, true),
            ] {
                let cat = Fitq2Catalog::open(cfg, view, rtx_gpus)?;
                let bank_dir = tempfile::tempdir()?;
                let manifest = write_synthetic_nemochonk_fitq2_program_bank(
                    bank_dir.path(),
                    cfg,
                    &cat,
                    &Fitq2BankFixtureOpts {
                        rtx_worlds: vec![rtx_gpus],
                        spark_worlds: if sparks > 0 { vec![sparks] } else { vec![] },
                        include_mtp: drafting,
                        routed_layout: Some(layout_tag),
                        ..Default::default()
                    },
                );
                let req = Fitq2ProgramBankRequest {
                    manifest_path: &manifest,
                    rtx_gpus,
                    sparks,
                    onboard_layers: onboard,
                    mtp: drafting,
                    decode_rows: 64,
                    prefill_rows: if sparks > 0 { 2752 } else { 4096 },
                    prefill_waves: if sparks > 0 { 3 } else { 1 },
                    fitq_prefill: fitq_prefill::Request::Auto,
                    fitq_decode: Default::default(),
                };
                let placement = Fitq2RoutedPlacementCheck {
                    has_legacy_expert_catalog: false,
                    drafting,
                    mtp_is_exl3: cat.mtp_routed_is_fitq2,
                };
                let report = gate_fitq2_native_before_mount(cfg, &cat, &req, placement, None)?;
                assert_eq!(report.rtx_routed_manifests_verified > 0, onboard > 0, "{label} {layout_tag}");
                assert_eq!(report.mtp_routed_manifests_verified > 0, drafting, "{label} {layout_tag}");
                assert_eq!(
                    report.spark_routed_manifests_verified > 0,
                    sparks > 0 && onboard < cfg.moe_blocks().len(),
                    "{label} {layout_tag}"
                );
                if onboard > 0 {
                    assert_eq!(report.rtx_tile_order, Some(expected_order_tile), "{label}");
                }
                if drafting {
                    assert_eq!(report.mtp_tile_order, Some(expected_order_tile), "{label}");
                }
                if sparks > 0 && onboard < cfg.moe_blocks().len() {
                    assert_eq!(report.spark_tile_order, Some(expected_order_tile), "{label}");
                }

                let (res, events) = run_with_hooks(Some((cfg, &cat, &req, placement)));
                res.with_context(|| format!("{label} ({layout_tag}) must admit cleanly"))?;
                assert_eq!(events, expected_order, "{label} ({layout_tag}) hook order mismatch");
            }
        }

        // 3. Hybrid MXFP4 MTP catalog + bank (`mtp_routed_fitq2: false`, `drafting: true`):
        //    passes bank verification cleanly (even at 2xRTX without `rtx-tp1`) and STILL fails
        //    closed pre-mount with an exact technical explanation (zero mount hooks invoked),
        //    while disabling `--mtp` (`drafting: false`) admits cleanly!
        let hybrid_ckpt = tempfile::tempdir()?;
        let hybrid_cfg = write_fitq2_nemochonk_snapshot_with_sha(
            hybrid_ckpt.path(),
            &nano_params_json(),
            &Fitq2FixtureOpts {
                include_mtp: true,
                mtp_routed_fitq2: false,
                ..Default::default()
            },
            &sha,
        );
        let hybrid_view = CheckpointView::select(hybrid_ckpt.path(), CoreView::Original)?;
        let hybrid_moe = hybrid_cfg.moe_blocks().len();
        for rtx_gpus in [1usize, 2usize] {
            let hybrid_cat = Fitq2Catalog::open(&hybrid_cfg, &hybrid_view, rtx_gpus)?;
            assert!(
                hybrid_cat.has_mtp && !hybrid_cat.mtp_routed_is_fitq2,
                "hybrid fixture ({rtx_gpus}xRTX) must have MXFP4 MTP (mtp_routed_is_fitq2=false)"
            );
            let hybrid_bank_dir = tempfile::tempdir()?;
            let hybrid_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                hybrid_bank_dir.path(),
                &hybrid_cfg,
                &hybrid_cat,
                &Fitq2BankFixtureOpts {
                    rtx_worlds: vec![rtx_gpus],
                    spark_worlds: vec![],
                    include_mtp: true,
                    ..Default::default()
                },
            );
            if rtx_gpus == 2 {
                let hybrid_pkg = cuteafd_loader_io::Exl3Codebook::FitqF32.package_name(
                    "nemochonk_nano",
                    hybrid_cat.routed_manifest.decoder_tiers(),
                );
                assert!(
                    !hybrid_bank_dir
                        .path()
                        .join("share/exl3")
                        .join(&hybrid_pkg)
                        .join("rtx-tp1")
                        .exists(),
                    "hybrid 2xRTX bank must not contain rtx-tp1 FITQ 2.0 MTP routed exports"
                );
            }
            let hybrid_req = Fitq2ProgramBankRequest {
                manifest_path: &hybrid_manifest,
                rtx_gpus,
                sparks: 0,
                onboard_layers: hybrid_moe,
                mtp: true,
                decode_rows: 64,
                prefill_rows: 4096,
                prefill_waves: 1,
                fitq_prefill: fitq_prefill::Request::Auto,
                fitq_decode: Default::default(),
            };
            let verified = verify_fitq2_program_bank(&hybrid_cfg, &hybrid_cat, &hybrid_req)?;
            assert!(verified.dense_policies_verified > 0);
            assert!(verified.rtx_routed_manifests_verified > 0);
            assert_eq!(verified.mtp_routed_manifests_verified, 0);

            let (hybrid_res, hybrid_events) = run_with_hooks(Some((
                &hybrid_cfg,
                &hybrid_cat,
                &hybrid_req,
                Fitq2RoutedPlacementCheck {
                    has_legacy_expert_catalog: false,
                    drafting: true,
                    mtp_is_exl3: hybrid_cat.mtp_routed_is_fitq2,
                },
            )));
            let hybrid_msg = hybrid_res.unwrap_err().to_string();
            assert!(
                hybrid_msg.contains("C5/C6 program bank verified")
                    && hybrid_msg.contains("before mounting weights")
                    && hybrid_msg.contains("MTP hybrid MXFP4 routed execution")
                    && hybrid_msg.contains("Fp8ExpertTensors"),
                "hybrid MTP ({rtx_gpus}xRTX) pre-mount refusal mismatch: {hybrid_msg}"
            );
            assert!(
                hybrid_events.is_empty(),
                "hybrid MTP ({rtx_gpus}xRTX) refusal must not invoke any admission/mount hook, got {hybrid_events:?}"
            );

            // Disabling `--mtp` on the exact same hybrid checkpoint admits cleanly!
            let no_mtp_req = Fitq2ProgramBankRequest {
                mtp: false,
                ..hybrid_req
            };
            let (no_mtp_res, no_mtp_events) = run_with_hooks(Some((
                &hybrid_cfg,
                &hybrid_cat,
                &no_mtp_req,
                Fitq2RoutedPlacementCheck {
                    has_legacy_expert_catalog: false,
                    drafting: false,
                    mtp_is_exl3: hybrid_cat.mtp_routed_is_fitq2,
                },
            )));
            no_mtp_res?;
            assert_eq!(no_mtp_events, expected_order);
        }

        // Hybrid Flash 2xRTX bank missing MTP dense core policies (`[7168, 5632]`/`[5632, 7168]`)
        // fails at bank verification BEFORE reaching the hybrid MTP refusal when `mtp: true`.
        {
            let flash_hybrid_ckpt = tempfile::tempdir()?;
            let flash_hybrid_cfg = write_fitq2_nemochonk_snapshot_with_sha(
                flash_hybrid_ckpt.path(),
                &flash_params_json(),
                &Fitq2FixtureOpts {
                    include_mtp: true,
                    mtp_routed_fitq2: false,
                    ..Default::default()
                },
                &sha,
            );
            let flash_hybrid_view =
                CheckpointView::select(flash_hybrid_ckpt.path(), CoreView::Original)?;
            let flash_hybrid_cat = Fitq2Catalog::open(&flash_hybrid_cfg, &flash_hybrid_view, 2)?;
            let flash_hybrid_moe = flash_hybrid_cfg.moe_blocks().len();
            let incomplete_dir = tempfile::tempdir()?;
            let incomplete_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                incomplete_dir.path(),
                &flash_hybrid_cfg,
                &flash_hybrid_cat,
                &Fitq2BankFixtureOpts {
                    rtx_worlds: vec![2],
                    spark_worlds: vec![],
                    include_mtp: false,
                    ..Default::default()
                },
            );
            let incomplete_req = Fitq2ProgramBankRequest {
                manifest_path: &incomplete_manifest,
                rtx_gpus: 2,
                sparks: 0,
                onboard_layers: flash_hybrid_moe,
                mtp: true,
                decode_rows: 64,
                prefill_rows: 4096,
                prefill_waves: 1,
                fitq_prefill: fitq_prefill::Request::Auto,
                fitq_decode: Default::default(),
            };
            let (incomplete_res, incomplete_events) = run_with_hooks(Some((
                &flash_hybrid_cfg,
                &flash_hybrid_cat,
                &incomplete_req,
                Fitq2RoutedPlacementCheck {
                    has_legacy_expert_catalog: false,
                    drafting: true,
                    mtp_is_exl3: flash_hybrid_cat.mtp_routed_is_fitq2,
                },
            )));
            let incomplete_msg = format!("{:#}", incomplete_res.unwrap_err());
            assert!(
                !incomplete_msg.contains("C5/C6 program bank verified")
                    && incomplete_msg.contains("dense row_policy")
                    && (incomplete_msg.contains("[N=7168, K=5632]")
                        || incomplete_msg.contains("[N=5632, K=7168]")),
                "hybrid Flash 2xRTX missing MTP dense core policies must fail bank verification for an MTP-only shape first: {incomplete_msg}"
            );
            assert!(incomplete_events.is_empty());
        }

        // NIT (1): Verify there is ONLY ONE hybrid MXFP4 MTP refusal in `startup.rs` and
        // it lives inside `gate_fitq2_native_before_mount` AFTER `verify_fitq2_program_bank`
        // (never firing earlier inside `with_runtime` before `run_gated_startup_mounts`).
        let gate_body = src
            .split("fn gate_fitq2_native_before_mount(")
            .nth(1)
            .expect("gate_fitq2_native_before_mount body")
            .split("fn resolve_legacy_mtp_exl3_package_dir(")
            .next()
            .expect("gate_fitq2_native_before_mount end");
        let with_runtime_body = src
            .split("pub(super) fn with_runtime<T>(")
            .nth(1)
            .expect("with_runtime body")
            .split("#[cfg(test)]")
            .next()
            .expect("with_runtime end");
        assert!(
            gate_body.find("verify_fitq2_program_bank").unwrap()
                < gate_body.find("MTP hybrid MXFP4 routed execution").unwrap(),
            "hybrid MXFP4 MTP refusal must fire strictly after verify_fitq2_program_bank"
        );
        assert!(
            !with_runtime_body.contains("hybrid MXFP4 MTP routed execution"),
            "with_runtime must not short-circuit hybrid MXFP4 MTP before run_gated_startup_mounts"
        );

        // Non-FITQ2 (`gate: None`) runs all admission/mount hooks in exact order.
        let (non_fitq2_res, non_fitq2_events) = run_with_hooks(None);
        non_fitq2_res?;
        assert_eq!(non_fitq2_events, expected_order);
        Ok(())
    }

    /// #1053 (a4): a Nano slot package (class M, layers on 3, 2 and 1 codes, real sublayer
    /// numbering) prices its Spark workspaces, stages every Spark rank's own codes, and passes the
    /// shared Spark admission, which validates every slot program with the executor. Remote workers
    /// of a separated coordinator are priced offline, at the same bytes (#1053 (g)).
    #[test]
    fn fitq2_slot_package_passes_spark_admission_with_and_without_installed_layouts() -> Result<()> {
        use cuteafd_loader_nemochonk::{
            families::nemochonk::fitq2::Fitq2Catalog,
            plan::families::nemochonk::tests::{
                nano_params_json, write_fitq2_nemochonk_snapshot_with_sha,
                write_synthetic_nemochonk_fitq2_program_bank, Fitq2BankFixtureOpts, Fitq2FixtureOpts,
            },
        };
        use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
        use cuteafd_loader_placement::{
            formats::fitq2::ExpertTileOrder,
            plan::{checkpoint::{CheckpointView, CoreView}, fitq_prefill},
        };
        use cuteafd_loader_plan::plan::MediaMode;
        use sha2::{Digest, Sha256};

        let (rtx_gpus, sparks) = (1usize, 2usize);
        let base = cuteafd_loader_nemochonk::families::nemochonk::config::NemoChonkConfig::from_params(
            &nano_params_json())?;
        let moe_layers: Vec<usize> =
            base.moe_blocks().into_iter().map(|block| base.blocks[block].mixer_sublayer).collect();
        let ckpt_dir = tempfile::tempdir()?;
        let cfg = write_fitq2_nemochonk_snapshot_with_sha(
            ckpt_dir.path(),
            &nano_params_json(),
            &Fitq2FixtureOpts {
                routed_codes: vec!["fq1p25", "fq1p75", "fq2"],
                layer_routed_codes: vec![
                    (moe_layers[1], vec!["fq1p25", "fq2"]),
                    (moe_layers[2], vec!["fq2p5"]),
                    (base.n_layers, vec!["fq2p5", "fq3p5"]),
                ],
                down_code_shift: 1,
                ..Default::default()
            },
            &|bytes: &[u8]| format!("{:x}", Sha256::digest(bytes)),
        );
        let view = CheckpointView::select(ckpt_dir.path(), CoreView::Original)?;
        let cat = Fitq2Catalog::open(&cfg, &view, rtx_gpus)?;
        assert_eq!(cat.routed,
            cuteafd_loader_io::formats::fitq2::slots::SlotPrograms { class: SlotClass::M, c6_decode: false });
        let bank_dir = tempfile::tempdir()?;
        let manifest = write_synthetic_nemochonk_fitq2_program_bank(
            bank_dir.path(),
            &cfg,
            &cat,
            &Fitq2BankFixtureOpts { rtx_worlds: vec![rtx_gpus], spark_worlds: vec![sparks], ..Default::default() },
        );
        let input = PlanInput::open_view_with_families(&view, cuteafd_loader_nemochonk::FAMILIES)?;
        let inv = plan::header_inventory_for(&cfg, &input, cat.core_mode, true, rtx_gpus, sparks)?;
        let executions = recipe::spark_executions_for(&cfg, &inv.routed_backend, 64, 2752, 3, Policy::Exact)?;
        let RoutedBackend::Exl3 { codebook, tiers } = &inv.routed_backend else {
            unreachable!("FITQ 2.0 routed backend")
        };
        assert_eq!(tiers.as_slice(), SlotClass::M.menu());
        let spark_exl3_ws = workspace::spark_exl3_workspaces_from_fitq2_if_installed(
            &cfg, *codebook, tiers, sparks, &executions, fitq_prefill::Request::Auto,
            Decode::EXACT, inv.a8_block,
            Some(&manifest),
        )?
        .expect("the slot bank installs its SM121 Spark layouts");
        assert_eq!(spark_exl3_ws.len(), sparks);
        for rank in 0..sparks {
            let plans = cuteafd_loader_nemochonk::families::nemochonk::fitq2::plan_trunk_routed_staging(
                &cfg, &cat, &view, sparks, rank, true, ExpertTileOrder::InputMajor)?;
            assert_eq!(plans[&moe_layers[2]].tiers.len(), 1);
        }

        let solve_settings = recipe::Settings {
            context: p::Context::resolve(262_144, Some(262_144)),
            pool: Some(262_144),
            target: None,
            slots: 16,
            marks: 2,
            decode_rows: 64,
            device_sampling: true,
            prefill: p::PrefillShape { rows: 2752, waves: 3 },
            kv: cuteafd_loader_placement::family_options::NemoChonkKvFormats::DEFAULT,
            onboard: p::Pin::Exact(0),
            mtp: true,
            vision: MediaMode::Off,
            vision_replicas: 1,
            vision_peer_ranks: None,
            media_cache_bytes: 0,
            graphs: false,
            host_prefix: None,
            replies: Default::default(),
            weight_limit: None,
            peer_diagnostics: false,
            rtx_expert_workspace: None,
            mtp_expert_workspace: None,
            fitq_prefill: fitq_prefill::Request::Auto,
            fitq_decode: Default::default(),
            trellis_scratch: None,
            head_trellis_scratch: None,
            mtp_trellis_scratch: None,
            spark_exl3_workspaces: Some(spark_exl3_ws),
            partial_expert_cache: None,
            dmabuf_kv: false,
            kv_tier_host: None,
        };
        let working = SparkWorkingSet {
            rtx_layers: Vec::new(),
            spark_layers: moe_layers.clone(),
            spark_ranks: sparks,
            prefill_lanes: 1,
        };
        let geom = recipe::geometry(&cfg);
        let link = recipe::spark_link_for(&cfg, sparks, &solve_settings, inv.spark_ingress())
            .map_err(|r| anyhow::anyhow!("spark_link_for: {r}"))?
            .into_iter()
            .next()
            .expect("Spark link");
        let model = ModelAdmission::for_clients(
            geom,
            link.geometry().endpoints.endpoint,
            link.geometry().endpoints.rings,
            1,
            executions,
        )?;
        plan_fitq2_spark_admission(
            &cfg, &cat, &view, geom, &working, rtx_gpus, sparks, model.clone(), fitq_prefill::Policy::Exact,
            &manifest, None, None, &[120usize << 30; 2],
        )?;

        // Without installed Spark layouts, remote workers are priced offline.
        let pkg = manifest.parent().unwrap().join("exl3")
            .join(cuteafd_loader_io::Exl3Codebook::FitqF32.package_name("nemochonk_nano", SlotClass::M.menu()));
        for rank in 0..sparks {
            std::fs::remove_dir_all(pkg.join(format!("tp{sparks}-rank{rank}")))?;
        }
        plan_fitq2_spark_admission(
            &cfg, &cat, &view, geom, &working, rtx_gpus, sparks, model, fitq_prefill::Policy::Exact,
            &manifest, None, None, &[120usize << 30; 2],
        )?;
        Ok(())
    }

    #[test]
    fn fitq2_spark_admission_plan_matches_solved_assignments_owners_and_fails_closed() -> Result<()> {
        use cuteafd_loader_nemochonk::{
            families::nemochonk::fitq2::Fitq2Catalog,
            plan::families::nemochonk::tests::{
                flash_params_json, nano_params_json, write_fitq2_nemochonk_snapshot_with_sha,
                write_synthetic_nemochonk_fitq2_program_bank, Fitq2BankFixtureOpts,
                write_real_package_ragged_nemochonk_snapshot, Fitq2FixtureOpts,
            },
        };
        use cuteafd_loader_placement::plan::{
            checkpoint::{CheckpointView, CoreView},
            fitq_prefill,
        };
        use cuteafd_loader_plan::plan::MediaMode;
        use sha2::{Digest, Sha256};

        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let host_budget = || p::Budget {
            id: "host".into(),
            locations: vec![p::Location::HOST, p::Location::PINNED],
            physical_bytes: 256 << 30,
            logical_bytes: 256 << 30,
            headroom: 8 << 30,
            baseline: p::Baseline::Forecast {
                occupied: 0,
                source: "test host".into(),
                assumed: false,
            },
        };

        // 1. End-to-end pure-CPU admission parity across Nano 1xRTX+2Sparks, Flash 1xRTX+2Sparks,
        //    and Flash 2xRTX+4Sparks in BOTH Option-C layouts (`option_c_input_major` and
        //    `option_c_n64_major`): `plan_fitq2_spark_admission -> SparkAdmission::plan_fitq2`
        //    matches solved `expected_spark_assignments` and `spark_execution_owners` byte-for-byte
        //    with `other_bytes == 0` and zero legacy `Exl3Catalog`!
        for (label, params, rtx_gpus, sparks, pin_onboard, layout_tag, mixed) in [
            ("Nano 1xRTX+2Sparks InputMajor", nano_params_json(), 1usize, 2usize, 6u64, "option_c_input_major", false),
            ("Nano 1xRTX+2Sparks N64Major", nano_params_json(), 1, 2, 0, "option_c_n64_major", false),
            ("Flash 1xRTX+2Sparks InputMajor", flash_params_json(), 1, 2, 2, "option_c_input_major", false),
            ("Flash 2xRTX+4Sparks N64Major", flash_params_json(), 2, 4, 4, "option_c_n64_major", false),
            ("Flash 2xRTX+2Sparks mixed", flash_params_json(), 2, 2, 2, "option_c_input_major", true),
        ] {
            let ckpt_dir = tempfile::tempdir()?;
            let cfg = if mixed {
                write_real_package_ragged_nemochonk_snapshot(
                    ckpt_dir.path(), &params,
                    &|sub, e, full| if sub.is_some_and(|s| s < 32) {
                        13 + ((e * 7) % (full - 12))
                    } else {
                        full - (e % 2)
                    },
                    true, false, false, &|_| {},
                )
            } else {
                write_fitq2_nemochonk_snapshot_with_sha(
                    ckpt_dir.path(), &params, &Fitq2FixtureOpts::default(), &sha,
                )
            };
            // Exercise both dense and mixed SparkNest admissions alongside ordinary mounts.
            let pushed = mixed || sparks == 4;
            if pushed {
                crate::shared::placement::fitq2_fixture::mark_namespace(ckpt_dir.path())?;
            }
            let view = CheckpointView::select(ckpt_dir.path(), CoreView::Original)?;
            let cat = Fitq2Catalog::open(&cfg, &view, rtx_gpus)?;
            let bank_dir = tempfile::tempdir()?;
            let manifest = write_synthetic_nemochonk_fitq2_program_bank(
                bank_dir.path(),
                &cfg,
                &cat,
                &Fitq2BankFixtureOpts {
                    rtx_worlds: vec![rtx_gpus],
                    spark_worlds: vec![sparks],
                    include_mtp: true,
                    routed_layout: Some(layout_tag),
                    ..Default::default()
                },
            );

            let input = PlanInput::open_view_with_families(&view, cuteafd_loader_nemochonk::FAMILIES)?;
            let inv = plan::header_inventory_for(
                &cfg,
                &input,
                cat.core_mode,
                true,
                rtx_gpus,
                sparks,
            )?;
            let executions = recipe::spark_executions_for(
                &cfg,
                &inv.routed_backend,
                64,
                2752,
                3,
                Policy::Exact,
            )?;
            let RoutedBackend::Exl3 { codebook, tiers } = &inv.routed_backend else {
                unreachable!("FITQ 2.0 routed backend")
            };
            let spark_exl3_ws = workspace::spark_exl3_workspaces_from_fitq2_if_installed(
                &cfg,
                *codebook,
                tiers,
                sparks,
                &executions,
                fitq_prefill::Request::Auto,
                Decode::EXACT,
                inv.a8_block,
                Some(&manifest),
            )?
            .expect("synthetic bank must price installed SM121 Spark FITQ 2.0 workspaces");

            let solve_settings = recipe::Settings {
                context: p::Context::resolve(262_144, Some(262_144)),
                pool: Some(262_144),
                target: None,
                slots: 16,
                marks: 2,
                decode_rows: 64,
                device_sampling: true,
                prefill: p::PrefillShape { rows: 2752, waves: 3 },
                kv: cuteafd_loader_placement::family_options::NemoChonkKvFormats::DEFAULT,
                onboard: p::Pin::Exact(pin_onboard),
                mtp: true,
                vision: MediaMode::Off,
                vision_replicas: 1,
                vision_peer_ranks: None,
                media_cache_bytes: 0,
                graphs: false,
                host_prefix: None,
                replies: Default::default(),
                weight_limit: None,
                peer_diagnostics: false,
                rtx_expert_workspace: None,
                mtp_expert_workspace: None,
                fitq_prefill: fitq_prefill::Request::Auto,
                fitq_decode: Default::default(),
                trellis_scratch: None,
                head_trellis_scratch: None,
                mtp_trellis_scratch: None,
                spark_exl3_workspaces: Some(spark_exl3_ws),
                partial_expert_cache: None,
                dmabuf_kv: false,
                kv_tier_host: None,
            };
            let spark_cap = 120u64 << 30;
            let mut b = Vec::new();
            for gpu in 0..rtx_gpus {
                b.push(recipe::planned_budget(gpu as u8, 96u64 << 30));
            }
            for rank in 0..sparks {
                b.push(recipe::spark_budget(rank as u8, spark_cap));
            }
            b.push(host_budget());
            let (solved, _, _) = recipe::solve(&cfg, &inv, &solve_settings, b)
                .map_err(|r| anyhow::anyhow!("{label} solve refused: {r}"))?;
            for rank in 0..sparks {
                let items = solved
                    .items(p::Location {
                        device: p::Device::Spark(rank as u8),
                        domain: p::Domain::Managed,
                    })
                    .unwrap();
                assert!(
                    items.iter().all(|i| i.group != "other"),
                    "{label}: Spark rank {rank} must have other_bytes == 0"
                );
            }

            let onboard = pin_onboard as usize;
            let trunk_sublayers: Vec<usize> = cfg
                .moe_blocks()
                .iter()
                .map(|&idx| cfg.blocks[idx].mixer_sublayer)
                .collect();
            let working = SparkWorkingSet {
                rtx_layers: trunk_sublayers[..onboard].to_vec(),
                spark_layers: trunk_sublayers[onboard..].to_vec(),
                spark_ranks: sparks,
                prefill_lanes: 1,
            };
            if mixed {
                let entries = cat.trunk_expert_packages(&cfg, bank_dir.path(), &working.spark_layers);
                assert_eq!(entries.len(), 2, "both Spark program families must be active");
            }
            let geom = recipe::geometry(&cfg);
            let link = recipe::spark_link_for(&cfg, sparks, &solve_settings, inv.spark_ingress())
                .map_err(|r| anyhow::anyhow!("{label} spark_link_for: {r}"))?
                .into_iter()
                .next()
                .expect("Spark link");
            let model = ModelAdmission::for_clients(
                geom,
                link.geometry().endpoints.endpoint,
                link.geometry().endpoints.rings,
                1,
                executions,
            )?;
            let spark_device_budgets: Vec<usize> = vec![usize::try_from(spark_cap).unwrap(); sparks];

            let admission = plan_fitq2_spark_admission(
                &cfg,
                &cat,
                &view,
                geom,
                &working,
                rtx_gpus,
                sparks,
                model.clone(),
                fitq_prefill::Policy::Exact,
                &manifest,
                None,
                None,
                &spark_device_budgets,
            )?;
            assert_eq!(admission.pushes(), pushed, "{label}: coordinator push group");
            assert_eq!(admission.selection_for_test().push_weights(), pushed, "{label}: worker push request");
            let solved_owners = recipe::spark_execution_owners(&solved, sparks, onboard)?;
            assert_eq!(
                admission.execution_owners(),
                Some(solved_owners.as_slice()),
                "{label}: plan_fitq2 execution_owners must match solved Spark owners byte-for-byte"
            );
            let expected = recipe::expected_spark_assignments(&cfg, &inv, &solve_settings, onboard)
                .map_err(|r| anyhow::anyhow!("{label} expected_spark_assignments: {r}"))?;
            admission.verify_assignment_bytes(&expected)?;
            assert_eq!(admission.assignments_for_test().len(), sparks);
            assert_eq!(
                admission.selection_for_test().fitq_prefill(),
                Some(fitq_prefill::Policy::Exact)
            );
            for assignment in admission.assignments_for_test() {
                assert_eq!(assignment.slices.len(), working.spark_layers.len());
                for slice in &assignment.slices {
                    assert!(
                        slice.projection_counts.iter().all(|c| c[0] == 0),
                        "{label}: ungated NemoChonk Spark slice must have gate_count == 0"
                    );
                }
            }

            // Non-circular hand-computed literal Spark rank weight bytes + exact independent
            // 1-byte budget cliff for Nano 1xRTX+2Sparks (Review #3812 IMPORTANT: built directly
            // from codes, bits per expert, FP32 row scales + 16 B Q-tier headers, F16 signs,
            // descriptors, and 256-byte region alignment — NEVER derived from
            // `admission.planned_rank_bytes()`!).
            if label.starts_with("Nano 1xRTX+2Sparks") {
                // Nano TP2 Spark rank (`hidden=768`, `local_inter=2048`, E=512: 256 fq2p5 @ 80 B/tile
                // + 256 fq3p5 @ 112 B/tile, ungated w1+w2; a slot layer has one row set per expert,
                // so stride=512):
                //   tiles:       603_979_776 B  (256*48*128*(80+112)*2)
                //   srow+hdr:      5_767_232 B  (2*(256*2048*4 + 256*768*4) + 4*16)
                //   signs:         5_767_168 B  (512*(768*2 + 768*2 + 2048*2*2))
                //   descriptors:      10_244 B  (3*512*4 + 512*4 + 4 + 512*4)
                //   align pad:           972 B  (252 + 240 + 240 + 240)
                //   1-layer unrounded = 615_525_392 B; inter-layer pad = 240 B.
                //   22 Spark layers (onboard=6): 22 * 615_525_392 + 21 * 240 = 13_541_563_664 B
                //   28 Spark layers (onboard=0): 28 * 615_525_392 + 27 * 240 = 17_234_717_456 B
                const NANO_SPARK_TP2_LAYER_UNROUNDED: u64 = 615_525_392;
                const NANO_SPARK_22L_UNROUNDED: u64 = 13_541_563_664;
                const NANO_SPARK_28L_UNROUNDED: u64 = 17_234_717_456;
                let hand_rank_resident = match onboard {
                    6 => NANO_SPARK_22L_UNROUNDED,
                    0 => NANO_SPARK_28L_UNROUNDED,
                    other => panic!("unexpected Nano Spark onboard={other}"),
                };
                for layer_inv in &inv.routed {
                    for rank in 0..sparks {
                        assert_eq!(
                            layer_inv.spark[rank].bytes(),
                            NANO_SPARK_TP2_LAYER_UNROUNDED,
                            "{label}: inv.routed Spark layer must equal hand-computed unrounded literal"
                        );
                    }
                }
                for (rank, assignment) in admission.assignments_for_test().iter().enumerate() {
                    assert_eq!(
                        assignment.resident_bytes, hand_rank_resident,
                        "{label}: Spark rank {rank} resident_bytes must equal hand-computed unrounded literal"
                    );
                }

                // Independent tight budget from `hand_rank_resident` + `spark_worker_future_bytes`
                // + endpoint I/O + manifest-priced execution workspace: passes at `exact_peak`,
                // fails closed at `exact_peak - 1`!
                let headroom = cuteafd_core::memory_layout::spark_worker_future_bytes(
                    Some((geom, sparks, model.executions.compiled_capacity())),
                    hand_rank_resident,
                )
                .expect("Spark headroom");
                let rank0_io = working.rank_endpoints_io(0, geom, &model.endpoints, model.rings)?;
                let io_total = rank0_io.host_exchange
                    + rank0_io.row_indices
                    + rank0_io.mapped_rings
                    + rank0_io.endpoint_staging;
                let ws_total = solved_owners[0].device_bytes + solved_owners[0].pinned_bytes;
                let exact_peak =
                    usize::try_from(hand_rank_resident + headroom + io_total + ws_total)?;

                plan_fitq2_spark_admission(
                    &cfg,
                    &cat,
                    &view,
                    geom,
                    &working,
                    rtx_gpus,
                    sparks,
                    model.clone(),
                    fitq_prefill::Policy::Exact,
                    &manifest,
                    None,
                    None,
                    &vec![exact_peak; sparks],
                )
                .with_context(|| {
                    format!("{label}: exact hand-computed budget {exact_peak} B must admit cleanly")
                })?;

                let mut tight_budgets = vec![exact_peak; sparks];
                tight_budgets[0] = exact_peak - 1;
                assert!(
                    plan_fitq2_spark_admission(
                        &cfg,
                        &cat,
                        &view,
                        geom,
                        &working,
                        rtx_gpus,
                        sparks,
                        model,
                        fitq_prefill::Policy::Exact,
                        &manifest,
                        None,
                        None,
                        &tight_budgets,
                    )
                    .is_err(),
                    "{label}: 1 byte below hand-computed peak ({}) must fail closed in SparkAdmission::plan_fitq2",
                    exact_peak - 1
                );
            } else {
                // Non-Nano Spark cases still verify fail-closed rejection below exact serve peak.
                let rank0_res = admission.assignments_for_test()[0].resident_bytes;
                let headroom = cuteafd_core::memory_layout::spark_worker_future_bytes(
                    Some((geom, sparks, model.executions.compiled_capacity())),
                    rank0_res,
                )
                .expect("Spark headroom");
                let rank0_io = working.rank_endpoints_io(0, geom, &model.endpoints, model.rings)?;
                let io_total = rank0_io.host_exchange
                    + rank0_io.row_indices
                    + rank0_io.mapped_rings
                    + rank0_io.endpoint_staging;
                let ws_total = solved_owners[0].device_bytes + solved_owners[0].pinned_bytes;
                let exact_peak = usize::try_from(rank0_res + headroom + io_total + ws_total)?;
                let mut tight_budgets = vec![exact_peak; sparks];
                tight_budgets[0] = exact_peak - 1;
                assert!(
                    plan_fitq2_spark_admission(
                        &cfg,
                        &cat,
                        &view,
                        geom,
                        &working,
                        rtx_gpus,
                        sparks,
                        model,
                        fitq_prefill::Policy::Exact,
                        &manifest,
                        None,
                        None,
                        &tight_budgets,
                    )
                    .is_err(),
                    "{label}: over-budget Spark rank must fail closed in SparkAdmission::plan_fitq2"
                );
            }
        }

        // 2. Fail-closed checks on pre-C6 (missing Option-C layout or fitq_abi=2) and SM120 package
        //    presented as a Spark rank package.
        let nano_ckpt = tempfile::tempdir()?;
        let nano_cfg = write_fitq2_nemochonk_snapshot_with_sha(
            nano_ckpt.path(),
            &nano_params_json(),
            &Fitq2FixtureOpts::default(),
            &sha,
        );
        let nano_view = CheckpointView::select(nano_ckpt.path(), CoreView::Original)?;
        let nano_cat = Fitq2Catalog::open(&nano_cfg, &nano_view, 1)?;
        let geom = recipe::geometry(&nano_cfg);
        let executions = recipe::spark_executions_for(
            &nano_cfg,
            &nano_cat.routed_backend(),
            64,
            2752,
            3,
            Policy::Exact,
        )?;
        let working = SparkWorkingSet {
            rtx_layers: vec![],
            spark_layers: nano_cfg
                .moe_blocks()
                .iter()
                .map(|&idx| nano_cfg.blocks[idx].mixer_sublayer)
                .collect(),
            spark_ranks: 2,
            prefill_lanes: 1,
        };
        let dummy_settings = recipe::Settings {
            context: p::Context::resolve(262_144, Some(262_144)),
            pool: Some(262_144),
            target: None,
            slots: 16,
            marks: 2,
            decode_rows: 64,
            device_sampling: true,
            prefill: p::PrefillShape { rows: 2752, waves: 3 },
            kv: cuteafd_loader_placement::family_options::NemoChonkKvFormats::DEFAULT,
            onboard: p::Pin::Exact(0),
            mtp: false,
            vision: MediaMode::Off,
            vision_replicas: 1,
            vision_peer_ranks: None,
            media_cache_bytes: 0,
            graphs: false,
            host_prefix: None,
            replies: Default::default(),
            weight_limit: None,
            peer_diagnostics: false,
            rtx_expert_workspace: None,
            mtp_expert_workspace: None,
            fitq_prefill: fitq_prefill::Request::Auto,
            fitq_decode: Default::default(),
            trellis_scratch: None,
            head_trellis_scratch: None,
            mtp_trellis_scratch: None,
            spark_exl3_workspaces: None,
            partial_expert_cache: None,
            dmabuf_kv: false,
            kv_tier_host: None,
        };
        let link = recipe::spark_link_for(&nano_cfg, 2, &dummy_settings, SparkIngress::Bf16)
            .map_err(|r| anyhow::anyhow!("spark_link_for: {r}"))?
            .into_iter()
            .next()
            .expect("Spark link");
        let model = ModelAdmission::for_clients(
            geom,
            link.geometry().endpoints.endpoint,
            link.geometry().endpoints.rings,
            1,
            executions,
        )?;
        let big_budgets = vec![120usize << 30, 120usize << 30];

        for (tag, bad_opts) in [
            (
                "missing Option-C fitq2_routed_layout",
                Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![2],
                    routed_layout: None,
                    ..Default::default()
                },
            ),
            (
                "pre-C6 fitq_abi=2",
                Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![2],
                    routed_abi: Some(2),
                    ..Default::default()
                },
            ),
        ] {
            let bad_dir = tempfile::tempdir()?;
            let bad_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                bad_dir.path(),
                &nano_cfg,
                &nano_cat,
                &bad_opts,
            );
            assert!(
                plan_fitq2_spark_admission(
                    &nano_cfg,
                    &nano_cat,
                    &nano_view,
                    geom,
                    &working,
                    1,
                    2,
                    model.clone(),
                    fitq_prefill::Policy::Exact,
                    &bad_manifest,
                    None,
                    None,
                    &big_budgets,
                )
                .is_err(),
                "{tag}: must fail closed in plan_fitq2_spark_admission"
            );
        }

        // Tampering Spark manifest compute from [12, 1] -> [12, 0] MUST fail closed!
        let sm120_dir = tempfile::tempdir()?;
        let sm120_manifest = write_synthetic_nemochonk_fitq2_program_bank(
            sm120_dir.path(),
            &nano_cfg,
            &nano_cat,
            &Fitq2BankFixtureOpts {
                rtx_worlds: vec![1],
                spark_worlds: vec![2],
                ..Default::default()
            },
        );
        let pkg = cuteafd_loader_io::Exl3Codebook::FitqF32.package_name(
            "nemochonk_nano",
            nano_cat.routed_manifest.decoder_tiers(),
        );
        let m1_path = sm120_dir
            .path()
            .join("share/exl3")
            .join(&pkg)
            .join("tp2-rank0/m1/v41_exl3.json");
        let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&m1_path)?)?;
        doc["compute"] = serde_json::json!([12, 0]);
        std::fs::write(&m1_path, serde_json::to_vec_pretty(&doc)?)?;
        assert!(
            plan_fitq2_spark_admission(
                &nano_cfg,
                &nano_cat,
                &nano_view,
                geom,
                &working,
                1,
                2,
                model.clone(),
                fitq_prefill::Policy::Exact,
                &sm120_manifest,
                None,
                None,
                &big_budgets,
            )
            .is_err(),
            "SM120 compute inside Spark rank package must fail closed"
        );

        // #3792 IMPORTANT 5: `row_addresses: true` claiming `option_c_input_major` MUST fail
        // closed in `SparkAdmission::plan_fitq2`.
        {
            let seg_flag_dir = tempfile::tempdir()?;
            let seg_flag_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                seg_flag_dir.path(),
                &nano_cfg,
                &nano_cat,
                &Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![2],
                    ..Default::default()
                },
            );
            let m80_path = seg_flag_dir
                .path()
                .join("share/exl3")
                .join(&pkg)
                .join("tp2-rank0/m80/v41_exl3.json");
            let mut m80_doc: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&m80_path)?)?;
            m80_doc["row_addresses"] = serde_json::json!(true);
            std::fs::write(&m80_path, serde_json::to_vec_pretty(&m80_doc)?)?;
            assert!(
                plan_fitq2_spark_admission(
                    &nano_cfg,
                    &nano_cat,
                    &nano_view,
                    geom,
                    &working,
                    1,
                    2,
                    model.clone(),
                    fitq_prefill::Policy::Exact,
                    &seg_flag_manifest,
                    None,
                    None,
                    &big_budgets,
                )
                .is_err(),
                "row_addresses=true claiming option_c_input_major must fail closed in SparkAdmission::plan_fitq2"
            );
        }

        // #3792 BLOCKER 1 & IMPORTANT 3: `spark: false` plans AND swapped layer plans
        // MUST fail closed directly in `SparkAdmission::plan_fitq2`.
        {
            use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;
            let good_dir = tempfile::tempdir()?;
            let _good_manifest = write_synthetic_nemochonk_fitq2_program_bank(
                good_dir.path(),
                &nano_cfg,
                &nano_cat,
                &Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![2],
                    ..Default::default()
                },
            );
            let p0_pkg = good_dir.path().join("share/exl3").join(&pkg).join("tp2-rank0");
            let p1_pkg = good_dir.path().join("share/exl3").join(&pkg).join("tp2-rank1");

            // BLOCKER 1: `spark: false` plans passed to Spark admission fail closed.
            let rtx_r0 = fitq2::plan_trunk_routed_staging(
                &nano_cfg,
                &nano_cat,
                &nano_view,
                2,
                0,
                false,
                ExpertTileOrder::InputMajor,
            )?;
            let rtx_r1 = fitq2::plan_trunk_routed_staging(
                &nano_cfg,
                &nano_cat,
                &nano_view,
                2,
                1,
                false,
                ExpertTileOrder::InputMajor,
            )?;
            let r0_vec: Vec<_> = working.spark_layers.iter().map(|s| rtx_r0[s].clone()).collect();
            let r1_vec: Vec<_> = working.spark_layers.iter().map(|s| rtx_r1[s].clone()).collect();
            assert!(
                SparkAdmission::plan_fitq2(
                    &nano_view,
                    geom,
                    &working,
                    2,
                    model.clone(),
                    fitq_prefill::Policy::Exact,
                    &[
                        Fitq2SparkRankInput {
                            plans: &r0_vec,
                            package: &p0_pkg,
                            device_budget: big_budgets[0],
                        },
                        Fitq2SparkRankInput {
                            plans: &r1_vec,
                            package: &p1_pkg,
                            device_budget: big_budgets[1],
                        },
                    ],
                )
                .is_err(),
                "spark=false plans must fail closed in SparkAdmission::plan_fitq2"
            );

            // IMPORTANT 3: swapped layer prefixes fail non-positional layer-identity verification.
            let spk_r0 = fitq2::plan_trunk_routed_staging(
                &nano_cfg,
                &nano_cat,
                &nano_view,
                2,
                0,
                true,
                ExpertTileOrder::InputMajor,
            )?;
            let spk_r1 = fitq2::plan_trunk_routed_staging(
                &nano_cfg,
                &nano_cat,
                &nano_view,
                2,
                1,
                true,
                ExpertTileOrder::InputMajor,
            )?;
            let mut s0_swapped: Vec<_> =
                working.spark_layers.iter().map(|s| spk_r0[s].clone()).collect();
            let s1_vec: Vec<_> = working.spark_layers.iter().map(|s| spk_r1[s].clone()).collect();
            assert!(s0_swapped.len() >= 2);
            s0_swapped.swap(0, 1);
            assert!(
                SparkAdmission::plan_fitq2(
                    &nano_view,
                    geom,
                    &working,
                    2,
                    model,
                    fitq_prefill::Policy::Exact,
                    &[
                        Fitq2SparkRankInput {
                            plans: &s0_swapped,
                            package: &p0_pkg,
                            device_budget: big_budgets[0],
                        },
                        Fitq2SparkRankInput {
                            plans: &s1_vec,
                            package: &p1_pkg,
                            device_budget: big_budgets[1],
                        },
                    ],
                )
                .is_err(),
                "swapped layer plans must fail closed in SparkAdmission::plan_fitq2"
            );
        }

        // 3. Review #3812 BLOCKER: prove `SparkAdmission::plan_fitq2` (including shared
        //    `verify_fitq2_layer_identity` against `view.fitq2()`) admits the REAL
        //    `quantization/mcq/fitq2.py` + `NemoChonkAdapter` writer output (`fitq2_writer_tiny`,
        //    `n_layers=9`, consolidated MoE sublayers 3 & 5) with zero hand-edited layer numbers!
        {
            use cuteafd_loader_nemochonk::plan::families::nemochonk::tests::materialize_real_writer_fitq2_tiny;
            let real_dir = tempfile::tempdir()?;
            let real_cfg = materialize_real_writer_fitq2_tiny(real_dir.path(), false);
            let real_view = CheckpointView::select(real_dir.path(), CoreView::Original)?;
            let real_cat = Fitq2Catalog::open(&real_cfg, &real_view, 1)?;
            let real_geom = recipe::geometry(&real_cfg);
            let real_exec = recipe::spark_executions_for(
                &real_cfg,
                &real_cat.routed_backend(),
                64,
                256,
                1,
                Policy::Exact,
            )?;
            let real_working = SparkWorkingSet {
                rtx_layers: vec![],
                spark_layers: vec![3, 5],
                spark_ranks: 2,
                prefill_lanes: 1,
            };
            let real_settings = recipe::Settings {
                context: p::Context::resolve(4096, Some(4096)),
                pool: Some(4096),
                target: None,
                slots: 4,
                marks: 1,
                decode_rows: 64,
                device_sampling: true,
                prefill: p::PrefillShape { rows: 256, waves: 1 },
                kv: cuteafd_loader_placement::family_options::NemoChonkKvFormats::DEFAULT,
                onboard: p::Pin::Exact(0),
                mtp: false,
                vision: MediaMode::Off,
                vision_replicas: 1,
                vision_peer_ranks: None,
                media_cache_bytes: 0,
                graphs: false,
                host_prefix: None,
                replies: Default::default(),
                weight_limit: None,
                peer_diagnostics: false,
                rtx_expert_workspace: None,
                mtp_expert_workspace: None,
                fitq_prefill: fitq_prefill::Request::Auto,
                fitq_decode: Default::default(),
                trellis_scratch: None,
                head_trellis_scratch: None,
                mtp_trellis_scratch: None,
                spark_exl3_workspaces: None,
                partial_expert_cache: None,
                dmabuf_kv: false,
                kv_tier_host: None,
            };
            let real_link =
                recipe::spark_link_for(&real_cfg, 2, &real_settings, cuteafd_core::SparkIngress::Bf16)
                    .map_err(|r| anyhow::anyhow!("real tiny spark_link_for: {r}"))?
                    .into_iter()
                    .next()
                    .expect("tiny Spark link");
            let real_model = ModelAdmission::for_clients(
                real_geom,
                real_link.geometry().endpoints.endpoint,
                real_link.geometry().endpoints.rings,
                1,
                real_exec,
            )?;
            let tiny_pkg_root = tempfile::tempdir()?;
            let mut rank_pkgs = Vec::new();
            let mut rank_plans = Vec::new();
            for rank in 0..2usize {
                let pkg = tiny_pkg_root.path().join(format!("tp2-rank{rank}"));
                crate::shared::experts::rtx::exl3::fitq2::fixture::write_slot_programs(
                    &pkg,
                    real_geom,
                    2,
                    real_cat.routed.class,
                    cuteafd_loader_placement::formats::fitq2::ExpertTileOrder::InputMajor,
                    fitq_prefill::Policy::Exact.into(),
                    true,
                    256,
                )?;
                let plans_map = fitq2::plan_trunk_routed_staging(
                    &real_cfg,
                    &real_cat,
                    &real_view,
                    2,
                    rank,
                    true,
                    cuteafd_loader_placement::formats::fitq2::ExpertTileOrder::InputMajor,
                )?;
                rank_plans.push(vec![plans_map[&3].clone(), plans_map[&5].clone()]);
                rank_pkgs.push(pkg);
            }
            let inputs: Vec<Fitq2SparkRankInput<'_>> = (0..2)
                .map(|rank| Fitq2SparkRankInput {
                    plans: &rank_plans[rank],
                    package: rank_pkgs[rank].as_path(),
                    device_budget: 64 << 30,
                })
                .collect();
            let admitted = SparkAdmission::plan_fitq2(
                &real_view,
                real_geom,
                &real_working,
                2,
                real_model,
                fitq_prefill::Policy::Exact,
                &inputs,
            )?;
            assert_eq!(admitted.assignments_for_test().len(), 2);
            for a in admitted.assignments_for_test() {
                assert_eq!(a.slices.len(), 2);
                assert_eq!(a.slices[0].layer, 3);
                assert_eq!(a.slices[1].layer, 5);
            }
        }
        Ok(())
    }

    /// Review #3812 NIT (5): legacy MC MTP packages resolve `draft_decoder_tiers()` (not trunk
    /// `decoder_tiers()`) when the drafter uses distinct expert tiers, and fall back to trunk
    /// tiers when `draft_decoder_tiers` is `None`.
    #[test]
    fn legacy_mc_mtp_resolves_draft_decoder_tiers_independently_of_trunk_tiers() -> Result<()> {
        use cuteafd_loader_io::{Exl3Codebook, RoutedExpertShape};
        use cuteafd_loader_nemochonk::plan::families::nemochonk::tests::nano_params_json;
        use cuteafd_loader_placement::families::deepseek_v41::v41_exl3::{
            V41Exl3Manifest, V41Exl3Naming,
        };
        use std::collections::BTreeMap;

        let cfg = NemoChonkConfig::from_params(&nano_params_json())?;
        let tmp = tempfile::tempdir()?;
        let native_lib = tmp.path().join("lib/libcuteafd_native.so");
        std::fs::create_dir_all(native_lib.parent().unwrap())?;
        let exl3_root = tmp.path().join("lib/exl3");

        let make_manifest = |trunk: Vec<usize>, draft: Option<Vec<usize>>| -> V41Exl3Manifest {
            V41Exl3Manifest {
                experts: RoutedExpertShape {
                    layers: cfg.n_layers,
                    first_layer: cfg.blocks[cfg.moe_blocks()[0]].mixer_sublayer,
                    experts: cfg.moe.num_experts,
                    topk: cfg.moe.num_experts_per_tok,
                    hidden: cfg.moe.expert_latent_dim,
                    intermediate: cfg.moe.expert_hidden_dim,
                    draft_stages: 1,
                    draft_experts: cfg.moe.num_experts,
                    activation: cuteafd_core::ExpertActivation::ClampedRelu2,
                },
                naming: V41Exl3Naming::NemoChonk,
                codebook: Exl3Codebook::Mul1,
                projections: BTreeMap::new(),
                decoder_tiers: trunk,
                draft_decoder_tiers: draft,
                fitq2_abi: Default::default(),
                draft_fitq2_abi: Default::default(),
                storage: cuteafd_loader_io::formats::exl3_storage::Exl3StorageSource::Headers,
                resident_bytes: Default::default(),
            }
        };

        // Case 1: distinct draft tier `[4]` beside trunk `[3, 4]`.
        let trunk_pkg = exl3_root.join(format!(
            "{}/rtx-tp1",
            Exl3Codebook::Mul1.package_name("nemochonk_nano", &[3, 4])
        ));
        let draft_pkg = exl3_root.join(format!(
            "{}/rtx-tp1",
            Exl3Codebook::Mul1.package_name("nemochonk_nano", &[4])
        ));
        assert_ne!(trunk_pkg, draft_pkg);
        std::fs::create_dir_all(&trunk_pkg)?;
        let distinct_manifest = make_manifest(vec![3, 4], Some(vec![4]));
        // With only trunk package installed, resolving draft tier `[4]` MUST fail closed!
        assert!(
            resolve_legacy_mtp_exl3_package_dir(
                &native_lib,
                &cfg,
                Exl3Codebook::Mul1,
                &[3, 4],
                Some(&distinct_manifest),
            )
            .is_err(),
            "legacy MC MTP with draft_decoder_tiers=[4] must not fall back to trunk [3, 4]"
        );
        std::fs::create_dir_all(&draft_pkg)?;
        let resolved_distinct = resolve_legacy_mtp_exl3_package_dir(
            &native_lib,
            &cfg,
            Exl3Codebook::Mul1,
            &[3, 4],
            Some(&distinct_manifest),
        )?;
        assert_eq!(resolved_distinct, draft_pkg);

        // Case 2: `draft_decoder_tiers == None` resolves trunk tiers `[3, 4]`.
        let matching_manifest = make_manifest(vec![3, 4], None);
        let resolved_matching = resolve_legacy_mtp_exl3_package_dir(
            &native_lib,
            &cfg,
            Exl3Codebook::Mul1,
            &[3, 4],
            Some(&matching_manifest),
        )?;
        assert_eq!(resolved_matching, trunk_pkg);
        Ok(())
    }

    #[test]
    fn nemochonk_fitq2_remote_spark_uses_active_rtx_topology_and_world_scoped_scan() -> Result<()> {
        use cuteafd_loader_nemochonk::{
            families::nemochonk::fitq2::{
                self, Fitq2Catalog, Fitq2ProgramBankRequest,
            },
            placement::families::nemochonk as recipe,
            plan::families::nemochonk::{
                self as plan,
                tests::{
                    nano_params_json, write_fitq2_nemochonk_snapshot_with_sha,
                    write_synthetic_nemochonk_fitq2_program_bank, Fitq2BankFixtureOpts,
                    Fitq2FixtureOpts,
                },
            },
        };
        use cuteafd_loader_placement::{
            placement::{planner as p, SparkWorkingSet},
            plan::{
                checkpoint::{CheckpointView, CoreView},
                fitq_prefill,
            },
        };
        use cuteafd_loader_plan::plan::{MediaMode, PlanInput};
        use sha2::{Digest, Sha256};

        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let ckpt = tempfile::tempdir()?;
        let cfg = write_fitq2_nemochonk_snapshot_with_sha(
            ckpt.path(),
            &nano_params_json(),
            &Fitq2FixtureOpts::default(),
            &sha,
        );
        let view = CheckpointView::select(ckpt.path(), CoreView::Original)?;
        let geom = recipe::geometry(&cfg);
        let trunk_sublayers: Vec<usize> = cfg
            .moe_blocks()
            .iter()
            .map(|&idx| cfg.blocks[idx].mixer_sublayer)
            .collect();
        let pkg_name = |cat: &Fitq2Catalog| {
            cuteafd_loader_io::Exl3Codebook::FitqF32
                .package_name("nemochonk_nano", cat.routed_manifest.decoder_tiers())
        };

        // Case 1 (Review #3890 Finding 8): 2-GPU coordinator with valid `rtx-tp2` and broken
        // leftover `rtx-tp1` (missing required capacity) -> BOTH gate and remote Spark admission
        // MUST use `rtx-tp2` and succeed cleanly!
        let cat_tp2 = Fitq2Catalog::open(&cfg, &view, 2)?;
        let bank_tp2_dir = tempfile::tempdir()?;
        let manifest_tp2 = write_synthetic_nemochonk_fitq2_program_bank(
            bank_tp2_dir.path(),
            &cfg,
            &cat_tp2,
            &Fitq2BankFixtureOpts {
                rtx_worlds: vec![2],
                spark_worlds: vec![],
                include_mtp: false,
                ..Default::default()
            },
        );
        let pkg_tp2 = bank_tp2_dir
            .path()
            .join("share/exl3")
            .join(pkg_name(&cat_tp2));
        // Seed a broken leftover `rtx-tp1` directory missing required capacities.
        std::fs::create_dir_all(pkg_tp2.join("rtx-tp1/m1"))?;
        let gate_req_tp2 = Fitq2ProgramBankRequest {
            manifest_path: &manifest_tp2,
            rtx_gpus: 2,
            sparks: 4,
            onboard_layers: 0,
            mtp: false,
            decode_rows: 64,
            prefill_rows: 2752,
            prefill_waves: 3,
            fitq_prefill: fitq_prefill::Request::Exact,
            fitq_decode: Default::default(),
        };
        let report_tp2 = gate_fitq2_native_before_mount(
            &cfg,
            &cat_tp2,
            &gate_req_tp2,
            Fitq2RoutedPlacementCheck {
                has_legacy_expert_catalog: false,
                drafting: false,
                mtp_is_exl3: false,
            },
            None,
        )?;
        assert!(!report_tp2.spark_bank_verified_locally);
        let input = PlanInput::open_view_with_families(&view, cuteafd_loader_nemochonk::FAMILIES)?;
        let inv4 = plan::header_inventory_for(&cfg, &input, cat_tp2.core_mode, true, 2, 4)?;
        let executions4 = recipe::spark_executions_for(&cfg, &inv4.routed_backend, 64, 2752, 3, Policy::Exact)?;
        let solve_settings4 = recipe::Settings {
            context: p::Context::resolve(262_144, Some(262_144)),
            pool: Some(262_144),
            target: None,
            slots: 16,
            marks: 2,
            decode_rows: 64,
            device_sampling: true,
            prefill: p::PrefillShape { rows: 2752, waves: 3 },
            kv: cuteafd_loader_placement::family_options::NemoChonkKvFormats::DEFAULT,
            onboard: p::Pin::Exact(0),
            mtp: false,
            vision: MediaMode::Off,
            vision_replicas: 1,
            vision_peer_ranks: None,
            media_cache_bytes: 0,
            graphs: false,
            host_prefix: None,
            replies: Default::default(),
            weight_limit: None,
            peer_diagnostics: false,
            rtx_expert_workspace: None,
            mtp_expert_workspace: None,
            fitq_prefill: fitq_prefill::Request::Exact,
            fitq_decode: Default::default(),
            trellis_scratch: None,
            head_trellis_scratch: None,
            mtp_trellis_scratch: None,
            spark_exl3_workspaces: None,
            partial_expert_cache: None,
            dmabuf_kv: false,
            kv_tier_host: None,
        };
        let link4 = recipe::spark_link_for(&cfg, 4, &solve_settings4, inv4.spark_ingress())
            .map_err(|r| anyhow::anyhow!("spark_link_for: {r}"))?
            .into_iter()
            .next()
            .expect("Spark link");
        let model4 = ModelAdmission::for_clients(
            geom,
            link4.geometry().endpoints.endpoint,
            link4.geometry().endpoints.rings,
            1,
            executions4,
        )?;
        let working4 = SparkWorkingSet {
            rtx_layers: vec![],
            spark_layers: trunk_sublayers.clone(),
            spark_ranks: 4,
            prefill_lanes: 1,
        };
        let admission_tp2 = plan_fitq2_spark_admission(
            &cfg,
            &cat_tp2,
            &view,
            geom,
            &working4,
            2,
            4,
            model4.clone(),
            fitq_prefill::Policy::Exact,
            &manifest_tp2,
            None,
            Some(&report_tp2),
            &vec![128usize << 30; 4],
        )?;
        assert!(admission_tp2.execution_owners().is_some());
        assert!(admission_tp2.execution_owners_are_upper_bounds());
        // Removing `rtx-tp2` while broken `rtx-tp1` remains MUST fail closed for `rtx_gpus = 2`.
        std::fs::remove_dir_all(pkg_tp2.join("rtx-tp2"))?;
        assert!(plan_fitq2_spark_admission(
            &cfg,
            &cat_tp2,
            &view,
            geom,
            &working4,
            2,
            4,
            model4.clone(),
            fitq_prefill::Policy::Exact,
            &manifest_tp2,
            None,
            Some(&report_tp2),
            &vec![128usize << 30; 4],
        )
        .is_err());

        // Case 2 (Review #3890 Findings 4 & 7): coordinator with valid `rtx-tp1` and leftover
        // broken `tp2-rank0` (missing `tp2-rank1`):
        // - 4-Spark remote gate & admission SUCCEED cleanly (`tp4-rank*` absent).
        // - 2-Spark local gate & admission FAIL CLOSED (`tp2-rank0` present, `tp2-rank1` missing).
        // - Non-listable/missing dir propagates error from `pkg_root_has_spark_layouts`.
        let cat_tp1 = Fitq2Catalog::open(&cfg, &view, 1)?;
        let bank_tp1_dir = tempfile::tempdir()?;
        let manifest_tp1 = write_synthetic_nemochonk_fitq2_program_bank(
            bank_tp1_dir.path(),
            &cfg,
            &cat_tp1,
            &Fitq2BankFixtureOpts {
                rtx_worlds: vec![1],
                spark_worlds: vec![],
                include_mtp: false,
                ..Default::default()
            },
        );
        let pkg_tp1 = bank_tp1_dir
            .path()
            .join("share/exl3")
            .join(pkg_name(&cat_tp1));
        std::fs::create_dir_all(pkg_tp1.join("tp2-rank0"))?;
        assert!(fitq2::pkg_root_has_spark_layouts(&pkg_tp1, 2)?);
        assert!(!fitq2::pkg_root_has_spark_layouts(&pkg_tp1, 4)?);

        let gate_req_4 = Fitq2ProgramBankRequest {
            manifest_path: &manifest_tp1,
            rtx_gpus: 1,
            sparks: 4,
            onboard_layers: 0,
            mtp: false,
            decode_rows: 64,
            prefill_rows: 2752,
            prefill_waves: 3,
            fitq_prefill: fitq_prefill::Request::Exact,
            fitq_decode: Default::default(),
        };
        let report_4 = gate_fitq2_native_before_mount(
            &cfg,
            &cat_tp1,
            &gate_req_4,
            Fitq2RoutedPlacementCheck {
                has_legacy_expert_catalog: false,
                drafting: false,
                mtp_is_exl3: false,
            },
            None,
        )?;
        assert!(!report_4.spark_bank_verified_locally);
        let adm_4 = plan_fitq2_spark_admission(
            &cfg,
            &cat_tp1,
            &view,
            geom,
            &working4,
            1,
            4,
            model4,
            fitq_prefill::Policy::Exact,
            &manifest_tp1,
            None,
            Some(&report_4),
            &vec![128usize << 30; 4],
        )?;
        assert!(adm_4.execution_owners_are_upper_bounds());

        let gate_req_2 = Fitq2ProgramBankRequest {
            sparks: 2,
            ..gate_req_4
        };
        assert!(
            gate_fitq2_native_before_mount(
                &cfg,
                &cat_tp1,
                &gate_req_2,
                Fitq2RoutedPlacementCheck {
                    has_legacy_expert_catalog: false,
                    drafting: false,
                    mtp_is_exl3: false,
                },
                None,
            )
            .is_err(),
            "incomplete local tp2-rank0 must fail closed when requesting 2 Sparks"
        );
        assert!(fitq2::pkg_root_has_spark_layouts(&pkg_tp1.join("missing"), 4).is_err());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            struct ModeGuard {
                path: std::path::PathBuf,
                mode: u32,
            }
            impl Drop for ModeGuard {
                fn drop(&mut self) {
                    let _ = std::fs::set_permissions(&self.path, std::fs::Permissions::from_mode(self.mode));
                }
            }
            let orig_mode = std::fs::metadata(&pkg_tp1)?.permissions().mode();
            let _guard = ModeGuard {
                path: pkg_tp1.clone(),
                mode: orig_mode,
            };
            std::fs::set_permissions(&pkg_tp1, std::fs::Permissions::from_mode(0o111))?;
            if std::fs::read_dir(&pkg_tp1).is_err() {
                assert!(fitq2::pkg_root_has_spark_layouts(&pkg_tp1, 4).is_err());
                assert!(gate_fitq2_native_before_mount(
                    &cfg,
                    &cat_tp1,
                    &gate_req_4,
                    Fitq2RoutedPlacementCheck {
                        has_legacy_expert_catalog: false,
                        drafting: false,
                        mtp_is_exl3: false,
                    },
                    None,
                )
                .is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn resolve_fitq2_spark_exl3_workspaces_leaves_separated_packages_to_the_offline_estimate() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
        use cuteafd_loader_nemochonk::{
            families::nemochonk::fitq2::Fitq2Catalog,
            plan::families::nemochonk::tests::{
                flash_params_json, nano_params_json, write_fitq2_nemochonk_snapshot_with_sha,
                write_synthetic_nemochonk_fitq2_program_bank, Fitq2BankFixtureOpts,
                Fitq2FixtureOpts,
            },
        };
        use cuteafd_loader_placement::plan::{
            checkpoint::{CheckpointView, CoreView},
            fitq_prefill,
        };
        use sha2::{Digest, Sha256};

        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let sparks = 2usize;

        // 1. Class M package (`fq2p5+fq3p5` Flash): unified bank returns Some(per_rank); separated
        //    SM120 coordinator (no local `tp2-rank*` dirs) returns Ok(None) so startup matches
        //    `placement::solve_fitq2` and `plan_fitq2_spark_admission`.
        let pair_dir = tempfile::tempdir()?;
        let pair_cfg = write_fitq2_nemochonk_snapshot_with_sha(
            pair_dir.path(),
            &flash_params_json(),
            &Fitq2FixtureOpts {
                routed_codes: vec!["fq2p5", "fq3p5"],
                include_mtp: true,
                ..Default::default()
            },
            &sha,
        );
        let pair_view = CheckpointView::select(pair_dir.path(), CoreView::Original)?;
        let pair_cat = Fitq2Catalog::open(&pair_cfg, &pair_view, 1)?;
        let pair_backend = pair_cat.routed_backend();
        let RoutedBackend::Exl3 { codebook, tiers } = &pair_backend else {
            unreachable!("FITQ 2.0 routed backend")
        };
        let pair_exec = recipe::spark_executions_for(&pair_cfg, &pair_backend, 64, 2752, 3, Policy::Exact)?;

        let unified_bank = tempfile::tempdir()?;
        let unified_manifest = write_synthetic_nemochonk_fitq2_program_bank(
            unified_bank.path(),
            &pair_cfg,
            &pair_cat,
            &Fitq2BankFixtureOpts {
                rtx_worlds: vec![1],
                spark_worlds: vec![sparks],
                include_mtp: true,
                ..Default::default()
            },
        );
        let unified_ws = resolve_fitq2_spark_exl3_workspaces(
            &pair_cfg,
            &pair_cat,
            *codebook,
            tiers,
            sparks,
            &pair_exec,
            fitq_prefill::Request::Auto,
            Decode::EXACT,
            &unified_manifest,
        )?;
        assert_eq!(unified_ws.as_ref().map(Vec::len), Some(sparks));

        let sep_bank = tempfile::tempdir()?;
        let sep_manifest = write_synthetic_nemochonk_fitq2_program_bank(
            sep_bank.path(),
            &pair_cfg,
            &pair_cat,
            &Fitq2BankFixtureOpts {
                rtx_worlds: vec![1],
                spark_worlds: vec![],
                include_mtp: true,
                ..Default::default()
            },
        );
        let sep_ws = resolve_fitq2_spark_exl3_workspaces(
            &pair_cfg,
            &pair_cat,
            *codebook,
            tiers,
            sparks,
            &pair_exec,
            fitq_prefill::Request::Auto,
            Decode::EXACT,
            &sep_manifest,
        )?;
        assert!(
            sep_ws.is_none(),
            "separated SM120 coordinator package must return Ok(None) to use offline Spark workspace bound"
        );

        // 2. Slot-class package (`SlotClass::M`): unified bank returns Some(per_rank); separated
        //    SM120 coordinator returns Ok(None).
        let slot_dir = tempfile::tempdir()?;
        let base_nano = NemoChonkConfig::from_params(&nano_params_json())?;
        let moe_layers: Vec<usize> = base_nano
            .moe_blocks()
            .into_iter()
            .map(|b| base_nano.blocks[b].mixer_sublayer)
            .collect();
        let slot_cfg = write_fitq2_nemochonk_snapshot_with_sha(
            slot_dir.path(),
            &nano_params_json(),
            &Fitq2FixtureOpts {
                routed_codes: vec!["fq1p25", "fq1p75", "fq2"],
                layer_routed_codes: vec![
                    (moe_layers[1], vec!["fq1p25", "fq2"]),
                    (moe_layers[2], vec!["fq2p5"]),
                    (base_nano.n_layers, vec!["fq2p5", "fq3p5"]),
                ],
                down_code_shift: 1,
                ..Default::default()
            },
            &sha,
        );
        let slot_view = CheckpointView::select(slot_dir.path(), CoreView::Original)?;
        let slot_cat = Fitq2Catalog::open(&slot_cfg, &slot_view, 1)?;
        assert_eq!(
            slot_cat.routed,
            cuteafd_loader_io::formats::fitq2::slots::SlotPrograms { class: SlotClass::M, c6_decode: false }
        );
        let slot_backend = slot_cat.routed_backend();
        let RoutedBackend::Exl3 {
            codebook: slot_cb,
            tiers: slot_tiers,
        } = &slot_backend
        else {
            unreachable!("FITQ 2.0 slot routed backend")
        };
        let slot_exec = recipe::spark_executions_for(&slot_cfg, &slot_backend, 64, 2752, 3, Policy::Exact)?;

        let slot_sep_bank = tempfile::tempdir()?;
        let slot_sep_manifest = write_synthetic_nemochonk_fitq2_program_bank(
            slot_sep_bank.path(),
            &slot_cfg,
            &slot_cat,
            &Fitq2BankFixtureOpts {
                rtx_worlds: vec![1],
                spark_worlds: vec![],
                ..Default::default()
            },
        );
        let separated = resolve_fitq2_spark_exl3_workspaces(
            &slot_cfg,
            &slot_cat,
            *slot_cb,
            slot_tiers,
            sparks,
            &slot_exec,
            fitq_prefill::Request::Auto,
            Decode::EXACT,
            &slot_sep_manifest,
        )?;
        assert!(separated.is_none());
        Ok(())
    }

    #[test]
    #[ignore = "CPU preflight with CUTEAFD_FITQ2_SNAPSHOT and a real TP2 CUTEAFD_FITQ2_SPARK_PACKAGE"]
    fn fitq2_spark_int8_flash_checkpoint_admission() -> Result<()> {
        use cuteafd_core::{SparkEndpoint, SparkIngress};
        use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
        use std::path::PathBuf;

        let snapshot = PathBuf::from(std::env::var("CUTEAFD_FITQ2_SNAPSHOT")?);
        let package = PathBuf::from(std::env::var("CUTEAFD_FITQ2_SPARK_PACKAGE")?).canonicalize()?;
        let view = CheckpointView::select(&snapshot, CoreView::Original)?;
        let cfg = NemoChonkConfig::from_params(&cuteafd_loader_io::read_json_file(&snapshot.join("params.json"))?)?;
        let catalog = fitq2::Fitq2Catalog::open(&cfg, &view, 1)?;
        let backend = catalog.routed_backend();
        let RoutedBackend::Exl3 { codebook, tiers } = &backend else { anyhow::bail!("FITQ 2.0 expected") };
        let geometry = recipe::geometry(&cfg);
        let root = tempfile::tempdir()?;
        let exl3 = root.path().join("exl3");
        std::fs::create_dir(&exl3)?;
        std::os::unix::fs::symlink(package, exl3.join(codebook.package_name("nemochonk_flash", tiers)))?;
        let manifest = root.path().join("PROGRAMS.json");
        let args = Cli::try_parse_from(["nemochonk", "--host-cache-bytes", "0", "--vision", "off",
            "--decode-rows", "64", "--exl3-decode", "int8"])?.args;
        let resolved = options::resolve_for_checkpoint_view(&args, &cfg, &view, catalog.has_mtp, 2, &backend)?;
        let programs = routed_programs(&resolved);
        assert_eq!(programs.decode, Policy::Int8);
        assert_eq!(programs.prefill, Policy::Exact);
        let layers = cfg.moe_blocks().into_iter().map(|i| cfg.blocks[i].mixer_sublayer).collect();
        let working = SparkWorkingSet { rtx_layers: vec![], spark_layers: layers, spark_ranks: 2, prefill_lanes: 1 };
        for (rows, waves) in [(128, 1), (2752, 3)] {
            let executions = recipe::spark_executions_for(&cfg, &backend, 64, rows, waves, programs.decode)?;
            let installed = resolve_fitq2_spark_exl3_workspaces(
                &cfg, &catalog, *codebook, tiers, 2, &executions, resolved.fitq_prefill, resolved.fitq_decode, &manifest,
            )?.context("missing SM121 TP2 layouts")?;
            let offline = workspace::spark_exl3_workspace(&cfg, geometry.intermediate / 2, &executions, &backend, programs)?;
            assert_eq!(installed, [offline; 2]);
            let endpoint = SparkEndpoint { capacity: executions.capacity(), ingress: SparkIngress::Bf16,
                ring_depth: None, partial_reply_bytes: None };
            let model = ModelAdmission::for_clients(geometry, endpoint,
                cuteafd_loader_plan::plan::layout::spark_rings_for_ranks(2)?, 1, executions)?;
            let admission = plan_fitq2_spark_admission(&cfg, &catalog, &view, geometry, &working, 1, 2, model,
                programs, &manifest, None, None, &[128usize << 30; 2])?;
            assert_eq!(admission.selection_for_test().fitq_programs(), Some(programs));
            assert_eq!(admission.execution_owners(), Some(installed.as_slice()));
            println!("Flash TP2 int8 decode 64 + prefill {rows} x {waves}: {offline:?}");
        }
        Ok(())
    }

    /// Regression test for `#31631`: a separated SM120 coordinator has no Spark layouts to read, so
    /// `plan_fitq2_spark_admission` budgets the offline SM121 workspace of the slot programs as an upper
    /// bound. A worker that reports exactly the bound is admitted; one byte more is refused.
    #[test]
    fn separated_fitq2_spark_admission_bounds_the_offline_slot_workspace_for_4_sparks() -> Result<()> {
        use cuteafd_core::{
            ModelAdmissionResponse, RemoteEngramAdmissionOutcome, RuntimeSample,
            SparkRuntimeInventory,
        };
        use cuteafd_loader_nemochonk::{
            families::nemochonk::{fitq2::Fitq2Catalog, workspace},
            plan::families::nemochonk::{
                header_inventory,
                tests::{
                    flash_params_json, write_fitq2_nemochonk_snapshot_with_sha,
                    write_synthetic_nemochonk_fitq2_program_bank, Fitq2BankFixtureOpts,
                    Fitq2FixtureOpts,
                },
            },
        };
        use cuteafd_loader_placement::{
            plan::{
                checkpoint::{CheckpointView, CoreView},
                fitq_prefill,
            },
            placement::{planner as p, SparkWorkingSet},
        };
        use cuteafd_loader_plan::plan::{MediaMode, PlanInput};
        use sha2::{Digest, Sha256};

        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let ckpt_dir = tempfile::tempdir()?;
        let cfg = write_fitq2_nemochonk_snapshot_with_sha(
            ckpt_dir.path(),
            &flash_params_json(),
            &Fitq2FixtureOpts {
                routed_codes: vec!["fq2p5", "fq3p5"],
                include_mtp: false,
                ..Default::default()
            },
            &sha,
        );
        let view = CheckpointView::select(ckpt_dir.path(), CoreView::Original)?;
        let cat = Fitq2Catalog::open(&cfg, &view, 1)?;
        let input = PlanInput::open_view_with_families(&view, cuteafd_loader_nemochonk::FAMILIES)?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = write_synthetic_nemochonk_fitq2_program_bank(
            bank_dir.path(),
            &cfg,
            &cat,
            &Fitq2BankFixtureOpts {
                rtx_worlds: vec![1],
                spark_worlds: vec![],
                include_mtp: false,
                ..Default::default()
            },
        );
        let geom = recipe::geometry(&cfg);
        let trunk_sublayers: Vec<usize> = cfg
            .moe_blocks()
            .into_iter()
            .map(|b| cfg.blocks[b].mixer_sublayer)
            .collect();
        let backend = cat.routed_backend();

        // Flash on 4 Sparks: 512 experts, topk 10, latent H=1536, W=7168/4=1792, BF16 output. The owners keep
        // m1, m16 and m80 for decode (route block 8 up to m128) and m1 to m2752, 8 programs, for prefill
        // (route block 64). Each keeps its largest buffers over its programs:
        //                             decode, r = 80*10 routes    prefill, r = 2752*10 routes
        //   rotation     r*H*2                  2_457_600                      84_541_440
        //   fc1, act   2*r*W*2                  5_734_400                     197_263_360
        //   output  rows*H*2                      245_760                       8_454_144
        //   route slots    *4                      19_456                         292_864
        //     (128*10 + 512*7 = 4_864 at m80;  4096*10 + 512*63 = 73_216 at m2752)
        //   route blocks   *4                       2_432                           4_576
        //   count, offsets, counts         16 + 513*4 + 512*4 = 4_116               4_116
        //   fc1 and fc2 scratch   2*(48*4*8*256*2*4) = 6_291_456   2*(48*4*64*256*4) = 25_165_824
        // plus, per program, (48*4 + 2)*4 = 776 B workspace, the 4096 B table and the slot programs' 64 B guard
        // (4_936 B: 3 programs 14_808, 8 programs 39_488), plus the input of the step's live rows,
        // rows*(H*2 + 10*8): 64 rows 201_728, 2752 rows 8_674_304.
        //   decode 14_971_756 + prefill 324_440_116 = 339_411_872 B
        // Pinned routes, rows*10*8: decode 64 rows 5_120, prefill 2752 rows x 3 waves 660_480.
        let world = 4usize;
        let (expected_device, expected_pinned) = (339_411_872u64, 665_600u64);
        let executions = recipe::spark_executions_for(&cfg, &backend, 64, 2752, 3, Policy::Exact)?;
        let width = u32::try_from(cfg.moe.expert_hidden_dim / world)?;
        let expected_ws = workspace::spark_exl3_workspace(&cfg, width, &executions, &backend, Policy::Exact.into())?;
        assert_eq!(
            (expected_ws.device_bytes, expected_ws.pinned_bytes),
            (expected_device, expected_pinned),
            "4 Sparks SM121 workspace bound"
        );

        let inv = header_inventory(&cfg, &input, false, 1, world)?;
        let solve_settings = recipe::Settings {
            context: p::Context::resolve(262_144, Some(262_144)),
            pool: Some(262_144),
            target: None,
            slots: 16,
            marks: 2,
            decode_rows: 64,
            device_sampling: true,
            prefill: p::PrefillShape { rows: 2752, waves: 3 },
            kv: cuteafd_loader_placement::family_options::NemoChonkKvFormats::DEFAULT,
            onboard: p::Pin::Exact(0),
            mtp: false,
            vision: MediaMode::Off,
            vision_replicas: 1,
            vision_peer_ranks: None,
            media_cache_bytes: 0,
            graphs: false,
            host_prefix: None,
            replies: Default::default(),
            weight_limit: None,
            peer_diagnostics: false,
            rtx_expert_workspace: None,
            mtp_expert_workspace: None,
            fitq_prefill: fitq_prefill::Request::Exact,
            fitq_decode: Default::default(),
            trellis_scratch: None,
            head_trellis_scratch: None,
            mtp_trellis_scratch: None,
            spark_exl3_workspaces: None,
            partial_expert_cache: None,
            dmabuf_kv: false,
            kv_tier_host: None,
        };
        let link = recipe::spark_link_for(&cfg, world, &solve_settings, inv.spark_ingress())
            .map_err(|r| anyhow::anyhow!("spark_link_for: {r}"))?
            .into_iter()
            .next()
            .expect("Spark link");
        let model = ModelAdmission::for_clients(
            geom,
            link.geometry().endpoints.endpoint,
            link.geometry().endpoints.rings,
            1,
            executions,
        )?;
        let working = SparkWorkingSet {
            rtx_layers: vec![],
            spark_layers: trunk_sublayers.clone(),
            spark_ranks: world,
            prefill_lanes: 1,
        };
        let gate_req = fitq2::Fitq2ProgramBankRequest {
            manifest_path: &manifest,
            rtx_gpus: 1,
            sparks: world,
            onboard_layers: 0,
            mtp: false,
            decode_rows: 64,
            prefill_rows: 2752,
            prefill_waves: 3,
            fitq_prefill: fitq_prefill::Request::Exact,
            fitq_decode: Default::default(),
        };
        let gate_report = gate_fitq2_native_before_mount(
            &cfg,
            &cat,
            &gate_req,
            Fitq2RoutedPlacementCheck {
                has_legacy_expert_catalog: false,
                drafting: false,
                mtp_is_exl3: false,
            },
            None,
        )?;
        assert!(!gate_report.spark_bank_verified_locally);

        let admission = plan_fitq2_spark_admission(
            &cfg,
            &cat,
            &view,
            geom,
            &working,
            1,
            world,
            model,
            fitq_prefill::Policy::Exact,
            &manifest,
            None,
            Some(&gate_report),
            &vec![128usize << 30; world],
        )?;
        assert!(admission.execution_owners_are_upper_bounds());
        assert_eq!(
            admission.execution_owners(),
            Some(vec![expected_ws; world].as_slice())
        );

        let (_, assignments) = admission.admitted();
        let reports: Vec<ModelAdmissionResponse> = assignments
            .iter()
            .map(|a| ModelAdmissionResponse {
                rank: a.rank,
                resident_bytes: a.resident_bytes,
                slices: a.slices.clone(),
                runtime: SparkRuntimeInventory {
                    detail: Default::default(),
                    sample: RuntimeSample {
                        device: 0,
                        total_bytes: 128 << 30,
                        free_bytes: 128 << 30,
                        context_bytes: 0,
                        module_bytes: 0,
                        sms: 48,
                        arch: "sm_121".into(),
                        driver: "13.0".into(),
                    },
                    workspace_bytes: expected_device,
                    pinned_workspace_bytes: expected_pinned,
                },
                mapped_ring_bytes: a.io.mapped_rings,
                host_exchange_bytes: a.io.host_exchange,
                row_indices_bytes: a.io.row_indices,
                remote_engram: RemoteEngramAdmissionOutcome::NotRequested,
            })
            .collect();
        admission.reconcile_for_test(&reports)?;

        // One byte over the bound fails closed.
        let mut over_dev = reports.clone();
        over_dev[0].runtime.workspace_bytes = expected_device + 1;
        assert!(
            admission.reconcile_for_test(&over_dev).is_err(),
            "world={world}: +1 B device workspace must fail reconciliation"
        );
        let mut over_pin = reports;
        over_pin[0].runtime.pinned_workspace_bytes = expected_pinned + 1;
        assert!(
            admission.reconcile_for_test(&over_pin).is_err(),
            "world={world}: +1 B pinned workspace must fail reconciliation"
        );
        Ok(())
    }

    /// `EXL3_DECODE=rtx:int8` reaches the cards: the preloaded modules, the routed workspaces of the trunk (1 and 2
    /// cards) and of the drafter, and the bank check before the mount all take the `m{1,16,64}-a8-decode` programs,
    /// for a class M and a class X package. A missing INT8 decode program, or a 16-bit one under its name, stops
    /// startup; 16-bit decode does not read them.
    #[test]
    fn fitq2_startup_rtx_int8_selects_the_int8_decode_programs_on_the_cards() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
        use cuteafd_loader_nemochonk::plan::families::nemochonk::tests::{
            add_synthetic_nemochonk_fitq2_a8_decode_exports, nano_params_json,
            write_fitq2_nemochonk_snapshot_with_sha, write_synthetic_nemochonk_fitq2_program_bank,
            Fitq2BankFixtureOpts, Fitq2FixtureOpts,
        };
        use cuteafd_loader_placement::plan::{checkpoint::{CheckpointView, CoreView}, fitq_decode};
        use sha2::{Digest, Sha256};

        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let rtx_int8 = "rtx:int8".parse::<fitq_decode::Request>().unwrap().opt_in();
        for (codes, class) in [(vec!["fq2p5", "fq3p5"], SlotClass::M), (vec!["fq5", "fq5p5"], SlotClass::X)] {
            let snap_dir = tempfile::tempdir()?;
            let cfg = write_fitq2_nemochonk_snapshot_with_sha(snap_dir.path(), &nano_params_json(),
                &Fitq2FixtureOpts { routed_codes: codes, ..Default::default() }, &sha);
            let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
            let geom = recipe::geometry(&cfg);
            let moe_layers = cfg.moe_blocks().len();
            for ranks in [1usize, 2] {
                let label = format!("class {class:?}, {ranks} RTX");
                let cat = fitq2::Fitq2Catalog::open(&cfg, &view, ranks)?;
                assert_eq!(cat.routed.class, class, "{label}");
                assert!(cat.has_mtp && cat.mtp_routed_is_fitq2, "{label}");
                let bank_dir = tempfile::tempdir()?;
                let manifest = write_synthetic_nemochonk_fitq2_program_bank(bank_dir.path(), &cfg, &cat,
                    &Fitq2BankFixtureOpts { rtx_worlds: vec![ranks], ..Default::default() });
                add_synthetic_nemochonk_fitq2_a8_decode_exports(bank_dir.path(), &cfg, &cat);
                let resolve = |decode: &str| -> Result<Resolved> {
                    let args = Cli::try_parse_from(["nemochonk", "--host-cache-bytes", "0", "--vision", "off",
                        "--exl3-decode", decode])?.args;
                    Ok(options::resolve_for_checkpoint_view(&args, &cfg, &view, cat.has_mtp, 0, &cat.routed_backend())?)
                };
                let (exact, int8) = (resolve("exact")?, resolve("rtx:int8")?);
                assert!(int8.mtp > 0, "{label}: the drafter is active");
                assert_eq!((exact.fitq_decode, int8.fitq_decode), (Decode::EXACT, rtx_int8), "{label}");

                // 1. The modules preloaded before the weights are the ones the routed executions bind.
                assert_eq!(rtx_selection(&exact), RtxSelectionPolicy::CanonicalDecode, "{label}");
                assert_eq!(rtx_selection(&int8), RtxSelectionPolicy::Int8Decode, "{label}");
                assert_eq!(routed_programs(&int8).decode, Policy::Int8);

                // 2. The routed workspaces: 64 decode rows bind m64-a8-decode where 16 bits binds m80.
                let trunk_pkg = fitq2::fitq2_layout_directory(&manifest, None, &cfg,
                    cat.routed_manifest.decoder_tiers(), &format!("rtx-tp{ranks}"))?;
                let mtp_pkg = fitq2::fitq2_layout_directory(&manifest, None, &cfg,
                    cat.routed_manifest.draft_decoder_tiers(), "rtx-tp1")?;
                let plan = |resolved: &Resolved| {
                    plan_fitq2_routed_startup(resolved, geom, ranks, Some(&trunk_pkg), 4096, Some(&mtp_pkg))
                };
                let (exact_plan, int8_plan) = (plan(&exact)?, plan(&int8)?);
                let (_, trunk_ws, _) = int8_plan.trunk.expect("the trunk's startup plan");
                let (_, mtp_ws, mtp_int8) = int8_plan.mtp.expect("the drafter's startup plan");
                let (_, _, mtp_exact) = exact_plan.mtp.expect("the drafter's startup plan at 16 bits");
                assert_eq!((trunk_ws.policy.decode, mtp_ws.policy.decode), (Policy::Int8, Policy::Int8), "{label}");
                assert!(mtp_int8.scratch < mtp_exact.scratch, "{label}: {} >= {}", mtp_int8.scratch, mtp_exact.scratch);

                // 3. The bank check before the mount, with every expert layer and the drafter on the cards.
                let gate = |resolved: &Resolved| {
                    let request = fitq2_program_bank_request(&manifest, ranks, 0, moe_layers, true, resolved);
                    assert_eq!(request.fitq_decode, resolved.fitq_decode);
                    gate_fitq2_native_before_mount(&cfg, &cat, &request, Fitq2RoutedPlacementCheck {
                        has_legacy_expert_catalog: false,
                        drafting: true,
                        mtp_is_exl3: true,
                    }, None)
                };
                let report = gate(&int8)?;
                assert!(report.rtx_routed_manifests_verified > 0 && report.mtp_routed_manifests_verified > 0, "{label}");

                // 4. A missing m16-a8-decode stops the workspace planning and the bank check; 16 bits passes.
                let m16 = trunk_pkg.join("m16-a8-decode");
                let aside = bank_dir.path().join("m16-a8-decode.aside");
                std::fs::rename(&m16, &aside)?;
                assert!(plan(&int8).is_err() && gate(&int8).is_err(), "{label}: missing m16-a8-decode");
                plan(&exact)?;
                gate(&exact)?;
                std::fs::rename(&aside, &m16)?;
                // 5. So does a 16-bit program under its name.
                std::fs::copy(trunk_pkg.join("m16/v41_exl3.json"), m16.join("v41_exl3.json"))?;
                assert!(plan(&int8).is_err(), "{label}: a 16-bit m16-a8-decode");
                let refused = format!("{:#}", gate(&int8).expect_err("a 16-bit m16-a8-decode"));
                assert!(refused.contains("is not an int8 decode program"), "{label}: {refused}");
            }
        }
        // No other selection is written into the startup: the preloads, partial-cache select, and
        // multi-package select take the resolved one.
        let startup = include_str!("startup.rs").split("\nmod tests {").next().unwrap();
        assert_eq!(startup.matches("RtxSelectionPolicy::").count(), 0);
        assert_eq!(startup.matches("                        rtx_selection,\n").count(), 3);
        assert_eq!(startup.matches("let (selection, prefill) = (rtx_selection(resolved), Exl3Prefill::from(resolved.routed_prefill));").count(), 1);
        assert_eq!(startup.matches("_with_prefill(device, package, rows, geom, selection, prefill)?").count(), 2);
        Ok(())
    }

    /// `EXL3_PREFILL=rtx:int8` reaches the cards: the trunk's preload, its routed workspace and the bank check before
    /// the mount take the `m<capacity>-a8` programs in place of the 16-bit prefill programs, which such a launch does
    /// not read at all, for a class M and a class X package. The drafter binds decode programs only and is the same
    /// under both. A missing INT8 prefill program, or a 16-bit one under its name, stops startup.
    #[test]
    fn fitq2_startup_int8_prefill_selects_the_int8_prefill_programs_and_no_16_bit_ones() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
        use cuteafd_loader_nemochonk::plan::families::nemochonk::tests::{
            add_synthetic_nemochonk_fitq2_a8_prefill_exports, nano_params_json,
            write_fitq2_nemochonk_snapshot_with_sha, write_synthetic_nemochonk_fitq2_program_bank,
            Fitq2BankFixtureOpts, Fitq2FixtureOpts,
        };
        use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
        use sha2::{Digest, Sha256};

        const PREFILL: [u32; 5] = [256, 1024, 2048, 2752, 4096];
        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        for (codes, class) in [(vec!["fq2p5", "fq3p5"], SlotClass::M), (vec!["fq5", "fq5p5"], SlotClass::X)] {
            let snap_dir = tempfile::tempdir()?;
            let cfg = write_fitq2_nemochonk_snapshot_with_sha(snap_dir.path(), &nano_params_json(),
                &Fitq2FixtureOpts { routed_codes: codes, ..Default::default() }, &sha);
            let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
            let geom = recipe::geometry(&cfg);
            let moe_layers = cfg.moe_blocks().len();
            for ranks in [1usize, 2] {
                let label = format!("class {class:?}, {ranks} RTX");
                let cat = fitq2::Fitq2Catalog::open(&cfg, &view, ranks)?;
                assert_eq!(cat.routed.class, class, "{label}");
                let bank_dir = tempfile::tempdir()?;
                let manifest = write_synthetic_nemochonk_fitq2_program_bank(bank_dir.path(), &cfg, &cat,
                    &Fitq2BankFixtureOpts { rtx_worlds: vec![ranks], ..Default::default() });
                add_synthetic_nemochonk_fitq2_a8_prefill_exports(bank_dir.path(), &cfg, &cat);
                let resolve = |prefill: &str| -> Result<Resolved> {
                    let args = Cli::try_parse_from(["nemochonk", "--host-cache-bytes", "0", "--vision", "off",
                        "--exl3-decode", "exact", "--exl3-prefill", prefill])?.args;
                    Ok(options::resolve_for_checkpoint_view(&args, &cfg, &view, cat.has_mtp, 0, &cat.routed_backend())?)
                };
                let (exact, int8) = (resolve("exact")?, resolve("rtx:int8")?);
                assert_eq!((exact.routed_prefill, int8.routed_prefill), (Policy::Exact, Policy::Int8), "{label}");

                // 1. The trunk's preload names one directory for each capacity: the INT8 one above 128 rows.
                assert_eq!((Exl3Prefill::from(exact.routed_prefill), Exl3Prefill::from(int8.routed_prefill)),
                    (Exl3Prefill::A16, Exl3Prefill::A8), "{label}");
                let programs = routed_programs(&int8);
                assert_eq!((programs.prefill, programs.decode), (Policy::Int8, Policy::Exact), "{label}");
                for capacity in PREFILL {
                    assert_eq!((programs.export(capacity), routed_programs(&exact).export(capacity)),
                        (format!("m{capacity}-a8"), format!("m{capacity}")), "{label}");
                }
                assert_eq!(programs.export(64), "m64", "{label}");

                // 2. The routed workspaces: smaller for the trunk, and the drafter's does not change.
                let trunk_pkg = fitq2::fitq2_layout_directory(&manifest, None, &cfg,
                    cat.routed_manifest.decoder_tiers(), &format!("rtx-tp{ranks}"))?;
                let mtp_pkg = fitq2::fitq2_layout_directory(&manifest, None, &cfg,
                    cat.routed_manifest.draft_decoder_tiers(), "rtx-tp1")?;
                let plan = |resolved: &Resolved| {
                    plan_fitq2_routed_startup(resolved, geom, ranks, Some(&trunk_pkg), 4096, Some(&mtp_pkg))
                };
                let (exact_plan, int8_plan) = (plan(&exact)?, plan(&int8)?);
                let (_, trunk_ws, trunk_int8) = int8_plan.trunk.expect("the trunk's startup plan");
                let (_, _, trunk_exact) = exact_plan.trunk.expect("the trunk's startup plan at 16 bits");
                assert_eq!(trunk_ws.policy.prefill, Policy::Int8, "{label}");
                assert!(trunk_int8.scratch < trunk_exact.scratch, "{label}: {} >= {}", trunk_int8.scratch, trunk_exact.scratch);
                let (_, _, mtp_int8) = int8_plan.mtp.expect("the drafter's startup plan");
                let (_, _, mtp_exact) = exact_plan.mtp.expect("the drafter's startup plan at 16 bits");
                assert_eq!(mtp_int8, mtp_exact, "{label}");

                // 3. The bank check before the mount, with every expert layer and the drafter on the cards.
                let gate = |resolved: &Resolved| {
                    let request = fitq2_program_bank_request(&manifest, ranks, 0, moe_layers, true, resolved);
                    assert_eq!(request.fitq_prefill, resolved.fitq_prefill);
                    gate_fitq2_native_before_mount(&cfg, &cat, &request, Fitq2RoutedPlacementCheck {
                        has_legacy_expert_catalog: false,
                        drafting: true,
                        mtp_is_exl3: true,
                    }, None)
                };
                gate(&int8)?;
                gate(&exact)?;

                // 4. A missing m2752-a8 stops the workspace planning and the bank check; 16 bits passes.
                let m2752 = trunk_pkg.join("m2752-a8");
                let aside = bank_dir.path().join("m2752-a8.aside");
                std::fs::rename(&m2752, &aside)?;
                assert!(plan(&int8).is_err() && gate(&int8).is_err(), "{label}: missing m2752-a8");
                plan(&exact)?;
                gate(&exact)?;
                // 5. So does a 16-bit program under its name.
                std::fs::create_dir_all(m2752.join("routes"))?;
                for file in ["libcuteafd_exl3.so", "trellis_lut.bin", "routes/v41_exl3_routes.json", "routes/libv41_exl3_routes.so"] {
                    std::fs::copy(aside.join(file), m2752.join(file))?;
                }
                std::fs::copy(trunk_pkg.join("m2752/v41_exl3.json"), m2752.join("v41_exl3.json"))?;
                let refused = format!("{:#}", gate(&int8).expect_err("a 16-bit m2752-a8"));
                assert!(refused.contains("is not an int8 prefill program"), "{label}: {refused}");
                std::fs::remove_dir_all(&m2752)?;
                std::fs::rename(&aside, &m2752)?;

                // 6. An INT8 launch reads no 16-bit prefill program: without them it plans and passes the bank check.
                for capacity in PREFILL {
                    std::fs::remove_dir_all(trunk_pkg.join(format!("m{capacity}")))?;
                }
                plan(&int8)?;
                gate(&int8)?;
                assert!(plan(&exact).is_err() && gate(&exact).is_err(), "{label}: 16 bits without its prefill programs");
            }
        }
        // The trunk's two preloads, partial-cache select and multi-package select take the resolved prefill; the drafter's
        // binds decode programs only.
        let startup = include_str!("startup.rs").split("\nmod tests {").next().unwrap();
        assert_eq!(startup.matches("_with_prefill(").count(), 2);
        assert_eq!(startup.matches("_with_prefill(device, package, rows, geom, selection, prefill)?").count(), 2);
        assert_eq!(startup.matches("                        trunk_prefill,\n").count(), 2);
        Ok(())
    }

    /// Regression test for Review #5415 `[IMPORTANT] 1`:
    /// when `recipe::admit_with_boundary` falls back to whole-layer placement without installing a
    /// partial cache, `reconcile_admitted_expert_swap_boundary` must update
    /// `resolved.expert_swap_boundary` to `Off` (so readiness, `ResolvedSettings`, and console
    /// metadata report `off` instead of `static`/`on`) while retaining the requested mode in the
    /// fallback warning. When a partial cache is installed, the effective boundary stays active.
    #[test]
    fn reconcile_admitted_expert_swap_boundary_publishes_effective_off_on_fallback_and_retains_requested_in_warning()
        -> Result<()>
    {
        use super::super::{options, serve};
        use clap::Parser;
        use cuteafd_core::expert_cache::ExpertSwapBoundary;
        use cuteafd_loader_nemochonk::{
            families::nemochonk::fitq2::Fitq2Catalog,
            plan::families::nemochonk::tests::{
                flash_params_json, nano_params_json, write_fitq2_nemochonk_snapshot_with_sha, Fitq2FixtureOpts,
            },
        };
        use cuteafd_loader_placement::{
            formats::fitq2::ExpertTileOrder,
            placement::{inventory::PRO_TOTAL_BYTES, planner as p},
            plan::{
                checkpoint::{CheckpointView, CoreView},
                fitq_decode, fitq_prefill,
            },
        };
        use cuteafd_loader_plan::plan::MediaMode;
        use sha2::{Digest, Sha256};
        use std::sync::{Arc, Mutex};
        use tracing::{
            field::{Field, Visit},
            level_filters::LevelFilter,
            span::{Attributes, Id, Record},
            Event, Level, Metadata, Subscriber,
        };

        #[derive(clap::Parser)]
        struct ServeCli {
            #[command(flatten)]
            args: ServeArgs,
        }

        struct WarnCapture(Arc<Mutex<Vec<String>>>);
        struct Fields(Vec<String>);
        impl Visit for Fields {
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                self.0.push(format!("{}={value:?}", field.name()));
            }
            fn record_str(&mut self, field: &Field, value: &str) {
                self.0.push(format!("{}={value}", field.name()));
            }
        }
        impl Subscriber for WarnCapture {
            fn enabled(&self, metadata: &Metadata<'_>) -> bool {
                *metadata.level() <= Level::WARN
            }
            fn max_level_hint(&self) -> Option<LevelFilter> {
                Some(LevelFilter::WARN)
            }
            fn new_span(&self, _: &Attributes<'_>) -> Id {
                Id::from_u64(1)
            }
            fn record(&self, _: &Id, _: &Record<'_>) {}
            fn record_follows_from(&self, _: &Id, _: &Id) {}
            fn event(&self, event: &Event<'_>) {
                let mut f = Fields(Vec::new());
                event.record(&mut f);
                self.0.lock().unwrap().push(f.0.join(" "));
            }
            fn enter(&self, _: &Id) {}
            fn exit(&self, _: &Id) {}
        }

        let snap_dir = tempfile::tempdir()?;
        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let snapshot = |dir: &std::path::Path, params: &serde_json::Value| write_fitq2_nemochonk_snapshot_with_sha(
            dir, params,
            &Fitq2FixtureOpts {
                core_code: "fq6",
                routed_codes: vec!["fq1p25", "fq1p75", "fq2"],
                include_mtp: false,
                ..Default::default()
            },
            &sha,
        );
        let cfg = snapshot(snap_dir.path(), &nano_params_json());
        let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let cat = Fitq2Catalog::open(&cfg, &view, 1)?;
        let input = PlanInput::open_view_with_families(&view, cuteafd_loader_nemochonk::FAMILIES)?;
        let inv = plan::header_inventory_for(&cfg, &input, cat.core_mode, false, 1, 2)?;

        let make_settings = || recipe::Settings {
            context: p::Context::resolve(262_144, Some(262_144)),
            pool: Some(262_144),
            target: None,
            slots: 16,
            marks: 2,
            decode_rows: 64,
            device_sampling: true,
            prefill: p::PrefillShape { rows: 2752, waves: 3 },
            kv: cuteafd_loader_placement::family_options::NemoChonkKvFormats::DEFAULT,
            onboard: p::Pin::Exact(0),
            mtp: false,
            vision: MediaMode::Off,
            vision_replicas: 1,
            vision_peer_ranks: None,
            media_cache_bytes: 0,
            graphs: false,
            host_prefix: None,
            replies: Default::default(),
            weight_limit: None,
            peer_diagnostics: false,
            rtx_expert_workspace: None,
            mtp_expert_workspace: None,
            fitq_prefill: fitq_prefill::Request::Auto,
            fitq_decode: fitq_decode::Decode::EXACT,
            trellis_scratch: None,
            head_trellis_scratch: None,
            mtp_trellis_scratch: None,
            spark_exl3_workspaces: None,
            partial_expert_cache: None,
            dmabuf_kv: false,
            kv_tier_host: None,
        };
        let make_budgets = || {
            vec![
                recipe::planned_budget(0, PRO_TOTAL_BYTES),
                recipe::spark_budget(0, 115u64 << 30),
                recipe::spark_budget(1, 115u64 << 30),
                p::Budget {
                    id: "host".into(),
                    locations: vec![p::Location::HOST, p::Location::PINNED],
                    physical_bytes: 256u64 << 30,
                    logical_bytes: 256u64 << 30,
                    headroom: 26u64 << 30,
                    baseline: p::Baseline::Sampled {
                        free: 200u64 << 30,
                        phase: p::Phase::Load,
                        source: "test".into(),
                    },
                },
            ]
        };

        for (mode_flag, boundary) in [
            ("static", ExpertSwapBoundary::Static),
            ("on", ExpertSwapBoundary::On),
        ] {
            let serve_args = ServeCli::try_parse_from([
                "serve-nemochonk",
                "--snapshot",
                snap_dir.path().to_str().unwrap(),
                "--native-lib",
                "/tmp/fake.so",
                "--host-cache-bytes",
                "0",
                "--vision",
                "off",
                "--mtp",
                "0",
                "--peers",
                "127.0.0.1:9001,127.0.0.1:9002",
                "--expert-swap-boundary",
                mode_flag,
            ])?
            .args;
            let base_resolved = options::resolve_for_checkpoint_view(
                &serve_args.engine,
                &cfg,
                &view,
                false,
                2,
                &cat.routed_backend(),
            )?;
            assert_eq!(base_resolved.expert_swap_boundary, boundary);

            // 1. Fallback to whole-layer placement (tiny 1 KiB budget) -> effective boundary becomes Off,
            //    warning retains requested mode, and console/ResolvedSettings report "off".
            let fallback_admitted = recipe::admit_with_boundary(
                &cfg,
                &cat,
                &view,
                &inv,
                make_settings(),
                make_budgets(),
                ExpertTileOrder::InputMajor,
                &recipe::ExpertSwapOptions {
                    boundary,
                    prefill_on_card: Default::default(),
                    budget_bytes: Some(1024),
                    ranking: None,
                    saved_use: None,
                },
                |rows, _| {
                    workspace::rtx_exl3_workspace_parts_for_backend(
                        &cfg,
                        cfg.moe.expert_hidden_dim as u64,
                        rows as u64,
                        &inv.routed_backend,
                        cuteafd_loader_placement::plan::fitq_decode::Policy::Exact.into(),
                    )
                },
            )?;
            assert!(fallback_admitted.partial_expert_cache.is_none());
            assert!(fallback_admitted.partial_cache_fallback.is_some());

            let mut fallback_resolved = base_resolved.clone();
            let warnings = Arc::new(Mutex::new(Vec::new()));
            cuteafd_core::test_tracing::with_default(WarnCapture(Arc::clone(&warnings)), || {
                reconcile_admitted_expert_swap_boundary(&mut fallback_resolved, &fallback_admitted);
            });
            assert_eq!(
                fallback_resolved.expert_swap_boundary,
                ExpertSwapBoundary::Off,
                "{mode_flag}: fallback must publish effective ExpertSwapBoundary::Off"
            );
            let captured = warnings.lock().unwrap();
            assert!(
                captured.iter().any(|line| {
                    line.contains(&format!("boundary={mode_flag}"))
                        && line.contains("effective_boundary=off")
                }),
                "{mode_flag}: fallback warning must retain requested mode, got: {captured:?}"
            );
            let layout = serve::console_layout(
                &serve_args,
                "nemochonk-nano".into(),
                vec![2],
                &cfg,
                &fallback_resolved,
                fallback_admitted.placement.onboard_layers,
                None,
            );
            assert_eq!(
                layout.extra["expert_swap_boundary"], "off",
                "{mode_flag}: console metadata must report off after fallback"
            );
            let (_, published) = cuteafd_bench::context::capture_resolved(|| {
                cuteafd_bench::context::ResolvedSettings::placement(&fallback_admitted.placement)
                    .value(
                        "expert-swap-boundary",
                        fallback_resolved.expert_swap_boundary.to_string(),
                    )
                    .publish();
            });
            let mut ctx = cuteafd_bench::context::ServerContext::default();
            published.apply(&mut ctx);
            assert!(
                ctx.report_settings()
                    .iter()
                    .any(|s| s.name == "expert-swap-boundary" && s.value.as_deref() == Some("off")),
                "{mode_flag}: ResolvedSettings must publish expert-swap-boundary=off after fallback"
            );

            // 2. Installed partial cache -> effective boundary remains the admitted mode with no fallback warning.
            let admit_installed = |cfg: &NemoChonkConfig, cat: &Fitq2Catalog, view: &CheckpointView,
                                   inv: &recipe::Inventory, settings, prefill: fitq_prefill::Policy| recipe::admit_with_boundary(
                cfg,
                cat,
                view,
                inv,
                settings,
                make_budgets(),
                ExpertTileOrder::InputMajor,
                &recipe::ExpertSwapOptions {
                    boundary,
                    prefill_on_card: ExpertPrefillOnCard::All,
                    budget_bytes: None,
                    ranking: None,
                    saved_use: None,
                },
                |rows, _| {
                    workspace::rtx_exl3_workspace_parts_for_backend(
                        cfg,
                        cfg.moe.expert_hidden_dim as u64,
                        rows as u64,
                        &inv.routed_backend,
                        prefill.into(),
                    )
                },
            );
            let installed_admitted = admit_installed(
                &cfg, &cat, &view, &inv, make_settings(), fitq_prefill::Policy::Exact,
            )?;
            assert!(installed_admitted.partial_expert_cache.is_some());
            assert!(installed_admitted.partial_cache_fallback.is_none());

            if boundary == ExpertSwapBoundary::On {
                use fitq_prefill::{Mode, Policy, Request};
                assert_eq!(recipe::geometry(&cfg), ExpertGeometry::NEMOCHONK_NANO);
                for (request, policy, reason) in [
                    (Request::Auto, Policy::Exact, "requires resolved routed prefill"),
                    (Request::Parts { core: Mode::Int8, routed: Mode::Auto }, Policy::Exact,
                        "requires resolved routed prefill"),
                    (Request::Int8, Policy::Int8, "refusing A8 prefill"),
                ] {
                    let admitted = admit_installed(&cfg, &cat, &view, &inv, recipe::Settings {
                        fitq_prefill: request, ..make_settings()
                    }, policy)?;
                    let error = plan_capped_fitq2_spark_selection(
                        &cfg, &admitted, &[u64::MAX; 2], &inv, vec![41, 42],
                    ).err().expect("invalid routed prefill must fail before pool planning");
                    assert!(error.to_string().contains(reason), "{request}: {error:#}");
                }

                // Only Flash can seal both routed policies for the Spark worker.
                let flash_dir = tempfile::tempdir()?;
                let flash_cfg = snapshot(flash_dir.path(), &flash_params_json());
                assert_eq!(recipe::geometry(&flash_cfg), ExpertGeometry::NEMOCHONK_FLASH);
                let flash_view = CheckpointView::select(flash_dir.path(), CoreView::Original)?;
                let flash_cat = Fitq2Catalog::open(&flash_cfg, &flash_view, 1)?;
                let flash_input = PlanInput::open_view_with_families(&flash_view, cuteafd_loader_nemochonk::FAMILIES)?;
                let flash_inv = plan::header_inventory_for(&flash_cfg, &flash_input, flash_cat.core_mode, false, 1, 2)?;
                let nano = (&cfg, &cat, &view, &inv);
                let flash = (&flash_cfg, &flash_cat, &flash_view, &flash_inv);
                // Shrink just one Spark. The same card-only IDs must leave
                // both TP shards and the selection must remain non-executable.
                let policies = [
                    (nano, Request::Parts { core: Mode::Int8, routed: Mode::Exact }, Policy::Exact),
                    (flash, Request::Int8, Policy::Int8),
                    (flash, Request::Exact, Policy::Exact),
                ];
                for (prefix, ((cfg, cat, view, inv), request, expected)) in [0, 1].into_iter()
                    .flat_map(|prefix| policies.map(|pair| (prefix, pair)))
                {
                    let layers: Vec<_> = cfg.moe_blocks().iter()
                        .map(|&b| cfg.blocks[b].mixer_sublayer).collect();
                    let admitted = admit_installed(cfg, cat, view, inv, recipe::Settings {
                        onboard: p::Pin::Exact(prefix as u64),
                        fitq_prefill: request,
                        ..make_settings()
                    }, expected)?;
                    let complete = admitted.estimate_spark_pool(&[u64::MAX; 2])?;
                    let caps = [complete.proposal.ranks[0].backing_bytes - 1, u64::MAX];
                    let sessions = vec![41, 42];
                    let (estimate, selection) = plan_capped_fitq2_spark_selection(
                        cfg, &admitted, &caps, inv, sessions.clone(),
                    )?;
                    assert_eq!(estimate.pinned_layers, prefix);
                    assert_eq!(selection.layers(), &layers[prefix..]);
                    assert!(estimate.proposal.card_only.iter().all(|(id, _)| layers[prefix..].contains(id)));
                    let programs = selection.fitq_programs().expect("sealed FITQ programs");
                    assert_eq!(programs, expected.into());
                    assert_eq!(programs.export_for(64, false), "m64");
                    assert_eq!(programs.export_for(256, false),
                        if expected == Policy::Int8 { "m256-a8" } else { "m256" });
                    assert_eq!(selection.pool_card_only()?, estimate.proposal.card_only);
                    assert_eq!(selection.expected_worker_sessions(), Some(sessions.as_slice()));
                    assert_eq!(selection.fitq_pool().unwrap().pinned_layers(), estimate.pinned_layers);
                    // An exchanged layout fails rank geometry first. Swap only the wire
                    // digests to exercise digest verification with valid rank geometry.
                    let mut wire = serde_json::to_value(&selection)?;
                    wire["fitq_pool"]["layout_digests"].as_array_mut().unwrap().swap(0, 1);
                    let swapped: cuteafd_transport::worker_selection::WorkerSelection =
                        serde_json::from_value(wire)?;
                    for (rank, layout) in estimate.physical.iter().enumerate() {
                        let physical = cuteafd_transport::worker_selection::pool::RankLayout {
                            resident: &layout.resident,
                            repack: &layout.repack,
                            writeback: estimate.proposal.ranks[rank].writeback.as_ref().unwrap(),
                        };
                        selection.verify_pool_rank(rank, sessions[rank], physical)?;
                        assert!(selection.verify_pool_rank(rank, sessions[1 - rank], physical).is_err());
                        let other = 1 - rank;
                        assert!(selection.verify_pool_rank(other, sessions[other], physical)
                            .unwrap_err().to_string().contains("rank geometry mismatch"));
                        assert!(swapped.verify_pool_rank(rank, sessions[rank], physical)
                            .unwrap_err().to_string().contains("layout digest mismatch"));
                    }
                    assert!(selection.validate_for(selection.identity()).unwrap_err().to_string()
                        .contains("capped Spark pool admission is disabled"));
                    assert!(complete.physical.is_empty());
                    assert_eq!(complete.facts, admitted.solved.facts);
                }
            }

            let mut installed_resolved = base_resolved;
            let no_warnings = Arc::new(Mutex::new(Vec::new()));
            cuteafd_core::test_tracing::with_default(WarnCapture(Arc::clone(&no_warnings)), || {
                reconcile_admitted_expert_swap_boundary(
                    &mut installed_resolved,
                    &installed_admitted,
                );
            });
            assert_eq!(installed_resolved.expert_swap_boundary, boundary);
            assert!(no_warnings.lock().unwrap().is_empty());

            // 3. The placement loop: a pass that falls back, then one that does not. Every pass admits what was requested,
            //    and `resolved` holds what the last one admitted.
            assert_eq!(fallback_resolved.expert_prefill_on_card, ExpertPrefillOnCard::None);
            assert_eq!(installed_resolved.expert_prefill_on_card, ExpertPrefillOnCard::All);
            let requested = recipe::ExpertSwapOptions { boundary, prefill_on_card: ExpertPrefillOnCard::All, ..Default::default() };
            let mut resolved = installed_resolved;
            for (budget_bytes, admits) in [
                (Some(1024), (ExpertSwapBoundary::Off, ExpertPrefillOnCard::None)),
                (None, (boundary, ExpertPrefillOnCard::All)),
            ] {
                let admitted = admit_requested_expert_swap(&mut resolved, &requested, |swap| {
                    assert_eq!((swap.boundary, swap.prefill_on_card), (boundary, ExpertPrefillOnCard::All));
                    recipe::admit_with_boundary(
                        &cfg,
                        &cat,
                        &view,
                        &inv,
                        make_settings(),
                        make_budgets(),
                        ExpertTileOrder::InputMajor,
                        &recipe::ExpertSwapOptions { budget_bytes, ..swap.clone() },
                        |rows, _| {
                            workspace::rtx_exl3_workspace_parts_for_backend(
                                &cfg,
                                cfg.moe.expert_hidden_dim as u64,
                                rows as u64,
                                &inv.routed_backend,
                                cuteafd_loader_placement::plan::fitq_decode::Policy::Exact.into(),
                            )
                        },
                    )
                })?;
                assert_eq!(admitted.partial_expert_cache.is_some(), budget_bytes.is_none());
                assert_eq!((resolved.expert_swap_boundary, resolved.expert_prefill_on_card), admits, "{mode_flag}");
            }

            // 4. Programs loaded for the cache alone: a start that falls back releases them, and its KV pool is the one of
            //    `off` with those bytes free. A start with a cache keeps them, and so does one whose pinned layers may use them.
            let (free, programs) = (40u64 << 30, 2u64 << 30);
            let place = |resolved: &mut Resolved, free: u64, swap: &recipe::ExpertSwapOptions| {
                let (mut settings, mut budgets) = (make_settings(), make_budgets());
                // The KV pool takes what the card has, except in the case that is to get a cache.
                if !swap.boundary.is_enabled() || swap.budget_bytes.is_some() {
                    settings.pool = None;
                }
                budgets[0].baseline = p::Baseline::Sampled { free, phase: p::Phase::Load, source: "test".into() };
                admit_requested_expert_swap(resolved, swap, |swap| recipe::admit_with_boundary(
                    &cfg, &cat, &view, &inv, settings, budgets, ExpertTileOrder::InputMajor, swap,
                    |rows, _| workspace::rtx_exl3_workspace_parts_for_backend(
                        &cfg, cfg.moe.expert_hidden_dim as u64, rows as u64, &inv.routed_backend,
                        cuteafd_loader_placement::plan::fitq_decode::Policy::Exact.into(),
                    ),
                ))
            };
            let pool = |free| place(&mut resolved.clone(), free, &Default::default()).map(|off| off.solved.pool_tokens);
            let (loaded, released) = (pool(free - programs)?, pool(free)?);
            assert!(loaded < released, "{mode_flag}: {loaded} and {released} tokens");
            for (budget_bytes, only_cache_uses_programs, releases) in
                [(Some(1024), true, true), (None, true, false), (Some(1024), false, false)]
            {
                let label = format!("{mode_flag} {budget_bytes:?} {only_cache_uses_programs}");
                let (left, admitted) = place_and_release_unused_programs(
                    free - programs,
                    &recipe::ExpertSwapOptions { budget_bytes, ..requested.clone() },
                    only_cache_uses_programs,
                    |&free, swap| place(&mut resolved, free, swap),
                    |admitted| admitted.partial_expert_cache.is_some(),
                    |_| Ok(free),
                )?;
                assert_eq!(admitted.partial_expert_cache.is_some(), budget_bytes.is_none(), "{label}");
                assert_eq!(left == free, releases, "{label}");
                let (tokens, admits) = match budget_bytes {
                    None => (262_144, (boundary, ExpertPrefillOnCard::All)),
                    Some(_) => (if releases { released } else { loaded }, (ExpertSwapBoundary::Off, ExpertPrefillOnCard::None)),
                };
                assert_eq!(admitted.solved.pool_tokens, tokens, "{label}");
                assert_eq!((resolved.expert_swap_boundary, resolved.expert_prefill_on_card), admits, "{label}");
            }
            let mut unsplit = installed_admitted;
            unsplit.partial_expert_cache.as_mut().unwrap().split.prefill = None;
            reconcile_admitted_expert_swap_boundary(&mut resolved, &unsplit);
            assert_eq!(resolved.expert_prefill_on_card, ExpertPrefillOnCard::None);
        }
        Ok(())
    }
}
