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
        exl3::execution::Exl3Prefill,
        fp8::Fp8Modules,
        rtx::{exl3::Exl3Tp2, RtxSelectionPolicy},
    },
    inventory::{InventoryPhase, RuntimeInventory},
    memory::{
        device::{Allocation, Device, Stream},
        Tag,
    },
    placement::{load_while_admitting, SparkAdmission},
    prefix::{PrefixArgs, Reader},
    spark_intake::SparkLink,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_api::openai::{media::MediaPreparer, NativeRequest};
use cuteafd_core::{
    memory_policy::MemoryPolicy, spark_reply, ExpertGeometry,
    SparkIngress,
};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_nemochonk::{
    families::nemochonk::{
        cache,
        config::NemoChonkConfig,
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
    #[error("NemoChonk FITQ routed experts require an even H128 Spark world; {sparks} Sparks do not divide {h128_blocks} H128 blocks evenly")]
    UnevenFitqSparkWorld { sparks: usize, h128_blocks: usize },
}

#[derive(Clone, Copy)]
pub(super) struct Layout<'a> {
    pub peers: &'a [std::net::SocketAddr],
    pub onboard: OnboardSetting,
    pub routed_layers: usize,
    pub has_supported_experts: bool,
    pub replies: spark_reply::SparkReplyFormats,
    /// When routed experts use FITQ/FITQ 2.0, the intermediate H128 block count
    /// (`expert_hidden_dim / 128`) that `peers.len()` must divide evenly.
    pub fitq_h128_blocks: Option<usize>,
}

pub(super) fn check(resolved: &Resolved, layout: &Layout<'_>) -> Result<(), LayoutError> {
    plan::check_serving_capabilities(&plan::ServingRequest {
        gpus: resolved.ranks(),
        sparks: layout.peers.len(),
        has_vision: resolved.has_vision(),
        kv: resolved.kv,
        decode_rows: resolved.decode_rows as u64,
        decode_graphs: resolved.decode_graphs,
        host_prefix_enabled: resolved.host_prefix_enabled,
        spark_replies: layout.replies,
        prefill_waves: resolved.prefill.waves,
    })?;
    if !layout.has_supported_experts {
        return Err(LayoutError::MissingExperts);
    }
    if layout.peers.iter().collect::<BTreeSet<_>>().len() != layout.peers.len() {
        return Err(LayoutError::RepeatedPeer);
    }
    if let Some(h128_blocks) = layout.fitq_h128_blocks {
        let sparks = layout.peers.len();
        if sparks > 0 && (h128_blocks == 0 || h128_blocks % sparks != 0) {
            return Err(LayoutError::UnevenFitqSparkWorld { sparks, h128_blocks });
        }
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
    trellis_plans: Option<Vec<workspace::TrellisScratchBytes>>,
    spark_exl3_workspaces: Option<Vec<cuteafd_core::expert_geometry::SparkWorkspaceBytes>>,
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
        trellis_scratch: trellis_plans
            .as_ref()
            .map(|plans| plans.iter().map(|t| t.body).collect()),
        head_trellis_scratch: trellis_plans
            .as_ref()
            .and_then(|plans| plans.iter().map(|t| t.head).max()),
        mtp_trellis_scratch: trellis_plans
            .as_ref()
            .and_then(|plans| plans.iter().map(|t| t.mtp).max()),
        spark_exl3_workspaces,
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

/// Routed execution placement checked by [`gate_fitq2_native_before_mount`] before connecting
/// to Sparks or mounting trunk/vision/MTP weights onto GPUs.
#[derive(Debug, Clone, Copy)]
struct Fitq2RoutedPlacementCheck {
    has_legacy_expert_catalog: bool,
    rtx_routed_layers: usize,
    spark_routed_layers: usize,
    drafting: bool,
    mtp_is_exl3: bool,
}

/// Pre-mount native FITQ 2.0 startup gate:
/// 1. Always runs `verify_fitq2_program_bank` first so missing or pre-C5/C6 banks report
///    their exact bank/artifact failure cleanly.
/// 2. Rejects any native FITQ 2.0 routed placement whose execution adapter is not yet wired
///    (`!has_legacy_expert_catalog`: Spark admission via `SparkAdmission::plan_fitq2`,
///    RTX/MTP FITQ execution via `Exl3Weights::from_fitq2_staged`, or hybrid MXFP4 MTP)
///    BEFORE connecting to Sparks or calling `RankWeights::load` / vision / `RankWeights::load_mtp`.
fn gate_fitq2_native_before_mount(
    cfg: &NemoChonkConfig,
    fitq2: &cuteafd_loader_nemochonk::families::nemochonk::fitq2::Fitq2Catalog,
    req: &cuteafd_loader_nemochonk::families::nemochonk::fitq2::Fitq2ProgramBankRequest<'_>,
    placement: Fitq2RoutedPlacementCheck,
) -> Result<cuteafd_loader_nemochonk::families::nemochonk::fitq2::Fitq2ProgramBankReport> {
    let report = cuteafd_loader_nemochonk::families::nemochonk::fitq2::verify_fitq2_program_bank(
        cfg, fitq2, req,
    )?;
    if !placement.has_legacy_expert_catalog {
        let mut unsupported = Vec::new();
        if placement.spark_routed_layers > 0 {
            unsupported.push(format!(
                "Spark routed execution ({} layers; requires SparkAdmission::plan_fitq2)",
                placement.spark_routed_layers
            ));
        }
        if placement.rtx_routed_layers > 0 {
            unsupported.push(format!(
                "RTX routed execution ({} layers; requires Exl3Weights::from_fitq2_staged)",
                placement.rtx_routed_layers
            ));
        }
        if placement.drafting && placement.mtp_is_exl3 {
            unsupported.push(
                "MTP FITQ 2.0 routed execution (requires Exl3Weights::from_fitq2_staged)".into(),
            );
        } else if placement.drafting {
            unsupported.push(
                "MTP hybrid MXFP4 routed execution (requires FITQ 2.0 hybrid MTP routed loader)"
                    .into(),
            );
        }
        if !unsupported.is_empty() {
            bail!(
                "NemoChonk native FITQ 2.0 C5/C6 program bank verified, but startup refused \
                 before mounting weights because native FITQ 2.0 routed execution adapters are \
                 not wired yet for: {} (core and routed #1061 streaming staging is wired; \
                 execution binding pending follow-up)",
                unsupported.join("; ")
            );
        }
    }
    Ok(report)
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
    )>,
    admit_sparks: FAdmit,
    mount_trunk: FTrunk,
    mount_vision: FVision,
    mount_trunk_experts: FExperts,
    mount_mtp: FMtp,
) -> Result<StartupMountResult<W, M, E, P>>
where
    FAdmit: FnOnce() -> Result<A>,
    FTrunk: FnOnce(A) -> Result<W>,
    FVision: FnOnce() -> Result<M>,
    FExperts: FnOnce() -> Result<E>,
    FMtp: FnOnce() -> Result<P>,
{
    if let Some((cfg, fitq2, req, placement)) = gate {
        gate_fitq2_native_before_mount(cfg, fitq2, req, placement)?;
    }
    let admitted = admit_sparks()?;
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

    cuteafd_core::set_expert_geometry(geom).map_err(|prev| {
        anyhow::anyhow!(
            "NemoChonk serving needs an isolated process: expert geometry already set to {prev:?}"
        )
    })?;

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
    let mut trellis_plans_vec = Vec::with_capacity(ranks);
    let mut any_trellis_plan = false;
    for rank in 0..ranks {
        let (compact_names, plan) = programs::compact_core_plan_for_rank(
            &progs[rank],
            cfg,
            checkpoint,
            &resolved,
            rank,
            drafting,
        )?;
        rank_sets[rank].extend(compact_names);
        if let Some(p) = plan {
            any_trellis_plan = true;
            trellis_plans_vec.push(p);
        } else {
            trellis_plans_vec.push(workspace::TrellisScratchBytes {
                body: 0,
                head: 0,
                mtp: 0,
            });
        }
    }
    let trellis_plan = any_trellis_plan.then_some(trellis_plans_vec);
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
    let onboard_may_run =
        peers.is_empty() || !matches!(args.rtx_expert_layers, OnboardSetting::Layers(0));
    // In hybrid MC `original`/`fp8-compact` views (or FITQ 2.0 with MXFP4 MTP), trunk experts
    // are EXL3/FITQ while MTP layer 0 remains native ungated MXFP4.
    let mtp_is_exl3 = fitq2_catalog.as_ref().map_or_else(
        || catalog.is_some_and(|c| c.exl3().is_some() && c.routed_experts().draft_stages > 0),
        |f| f.mtp_routed_is_fitq2,
    );
    let hybrid_mtp_fp8 = if drafting && routed_backend.is_exl3() && !mtp_is_exl3 {
        ensure!(
            fitq2_catalog.is_none(),
            "NemoChonk native FITQ 2.0 hybrid MXFP4 MTP expert loading requires FITQ 2.0 routed loader support (#993)"
        );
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
        let tensors = Fp8ExpertTensors::read_layer_with_checkpoint(checkpoint, mtp_shape, cfg.n_layers)?;
        ensure!(
            tensors.format() == ExpertFormat::Mxfp4 && !tensors.is_gated(),
            "NemoChonk hybrid MC MTP experts must be ungated OCP MXFP4"
        );
        Some(tensors)
    } else {
        None
    };

    let exl3_pkg = match &routed_backend {
        RoutedBackend::Exl3 { codebook, tiers, .. }
            if onboard_may_run || (drafting && mtp_is_exl3) =>
        {
            Some(experts::exl3_package_directory(
                &args.native_lib,
                cfg,
                *codebook,
                tiers,
                1,
            )?)
        }
        _ => None,
    };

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
                ensure!(
                    ranks == 1,
                    "NemoChonk EXL3/FITQ RTX onboarding currently supports 1 GPU (got {ranks})"
                );
                let pkg = exl3_pkg.as_deref().expect("resolved exl3 package");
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
        })
    } else {
        None
    };
    let mtp_expert_ws = if drafting {
        Some(if mtp_is_exl3 {
            let pkg = exl3_pkg.as_deref().expect("resolved exl3 package");
            workspace::RtxExpertWorkspace {
                scratch: MtpExpertsBackend::plan_exl3_workspace_bytes(
                    pkg,
                    geom,
                    resolved.decode_rows,
                )?,
                output: 0,
            }
        } else {
            let mtp_fp8 = hybrid_mtp_fp8
                .as_ref()
                .or_else(|| catalog.and_then(|c| c.fp8()))
                .context("NemoChonk MTP MXFP4 expert catalog missing")?;
            MtpExperts::plan_workspace(
                mtp_fp8,
                &args.native_lib,
                cfg.n_layers,
                resolved.decode_rows,
            )?
        })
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
        )?;
        if let Some(fitq2) = fitq2_catalog.as_ref() {
            let RoutedBackend::Exl3 { codebook, tiers } = &routed_backend else {
                unreachable!("checked is_exl3")
            };
            let per_rank = workspace::spark_exl3_workspaces_from_fitq2_if_installed(
                cfg,
                *codebook,
                tiers,
                peers.len(),
                &executions,
                resolved.fitq_prefill,
                Some(fitq2.a8_block),
                Some(args.manifest.as_path()),
            )?
            .context(
                "NemoChonk native FITQ 2.0 SM121 Spark routed-expert package is not installed \
                 (refusing fallback; export and install the ungated clamped_relu2 FITQ 2.0 package)",
            )?;
            Some(per_rank)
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
    let settings = settings(
        args,
        cfg,
        &resolved,
        budget,
        host.0,
        rtx_expert_ws,
        mtp_expert_ws,
        trellis_plan,
        spark_exl3_ws,
    );

    let preload_plan = ExpertModulePreloadPlan::resolve(
        onboard_may_run,
        &routed_backend,
        drafting,
        mtp_is_exl3,
        max_expert_rows,
        resolved.decode_rows,
    );
    let mut preloaded_trunk_fp8: Vec<Option<Fp8Modules>> = (0..ranks).map(|_| None).collect();
    let mut preloaded_trunk_exl3 = None;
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
            if rank == 0 {
                if let Some(rows) = preload_plan.trunk_exl3_rows {
                    let pkg = exl3_pkg.as_deref().expect("resolved exl3 package");
                    preloaded_trunk_exl3 = Some(Exl3Tp2::preload_whole_modules(
                        devices[0],
                        pkg,
                        rows,
                        geom,
                        RtxSelectionPolicy::CanonicalDecode,
                    )?);
                }
            }
            if rank == head && preload_plan.mtp_fp8 {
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
            if rank == head {
                if let Some(rows) = preload_plan.mtp_exl3_rows {
                    let pkg = exl3_pkg.as_deref().expect("resolved exl3 package");
                    preloaded_mtp_exl3 = Some(Exl3Tp2::preload_whole_modules(
                        devices[head],
                        pkg,
                        rows,
                        geom,
                        RtxSelectionPolicy::CanonicalDecode,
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
    let (solved, no_onboard, vision_placement) = recipe::solve(
        cfg,
        &inv,
        &settings,
        budgets(
            &inventory.gpus,
            &spark_bytes,
            host,
            prefix.host_cache_headroom_bytes,
        ),
    )
    .map_err(refused)?;
    let placed = recipe::execution(cfg, &inv, &settings, &solved, no_onboard).map_err(refused)?;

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
        shape.host_prefix_bytes,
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
    // Verify native FITQ 2.0 C5/C6 AOT program bank (`fitq_srow_bytes == 4` dense policies,
    // ungated clamped_relu2 routed manifests, and runtime-required ELF64 libraries/LUTs) AND
    // reject unsupported native FITQ 2.0 routed placements BEFORE connecting to Sparks or
    // mounting trunk/vision/MTP weights onto GPUs.
    let head_device = devices[head];
    let fitq2_gate_req = fitq2_catalog.as_ref().map(|fitq2| {
        (
            cfg,
            fitq2,
            cuteafd_loader_nemochonk::families::nemochonk::fitq2::Fitq2ProgramBankRequest {
                manifest_path: &args.manifest,
                rtx_gpus: ranks,
                sparks: peers.len(),
                onboard_layers: onboard,
                mtp: drafting,
                decode_rows: resolved.decode_rows,
                prefill_rows: resolved.prefill.unit_rows,
                prefill_waves: resolved.prefill.waves,
                fitq_prefill: resolved.fitq_prefill,
            },
            Fitq2RoutedPlacementCheck {
                has_legacy_expert_catalog: catalog.is_some(),
                rtx_routed_layers: rtx_sublayers.len(),
                spark_routed_layers: spark_sublayers.len(),
                drafting,
                mtp_is_exl3,
            },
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
            .map(|(gate_cfg, fitq2, req, placement)| (*gate_cfg, *fitq2, req, *placement)),
        || -> Result<_> {
            if let Some(layout) = &spark_link_layout {
                let view = checkpoint
                    .view
                    .as_ref()
                    .context("NemoChonk Spark admission requires selected checkpoint view")?;
                let executions = recipe::spark_executions_for(
                    cfg,
                    &routed_backend,
                    resolved.decode_rows as u64,
                    resolved.prefill.unit_rows,
                    resolved.prefill.waves,
                )?;
                let model = ModelAdmission::for_clients(
                    geom,
                    layout.geometry().endpoints.endpoint,
                    layout.geometry().endpoints.rings,
                    1,
                    executions,
                )?;
                let catalog = catalog.context(
                    "NemoChonk native FITQ 2.0 Spark admission requires shared SparkAdmission::plan_fitq2 \
                     follow-up (core and routed #1061 streaming staging is wired; Spark execution admission \
                     pending C5/C6 bank & shared SparkAdmission FITQ 2.0 seam)",
                )?;
                let admission = SparkAdmission::plan_view(
                    view,
                    geom,
                    Some(catalog),
                    &working,
                    peers.len(),
                    model,
                    None,
                )?
                .with_fitq_prefill(Some(catalog), resolved.routed_prefill)
                .with_execution_owners(recipe::spark_execution_owners(
                    &solved,
                    peers.len(),
                    onboard,
                )?)?;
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
            // Mount optional onboarded RTX trunk prefix (`Whole`/`Fp8MoeTp2` for MXFP4 or `Exl3Tp2` for EXL3/FITQ).
            if rtx_sublayers.is_empty() {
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
                        ensure!(
                            ranks == 1,
                            "NemoChonk EXL3/FITQ RTX onboarding currently supports 1 GPU (got {ranks})"
                        );
                        let catalog = catalog.context(
                            "NemoChonk native FITQ 2.0 RTX routed-expert execution requires shared \
                             Exl3Weights::from_fitq2_staged adapter (routed #1061 staging into \
                             DeviceWeightArena is wired; execution binding pending C5/C6 bank & shared adapter)",
                        )?;
                        let pkg = exl3_pkg.as_deref().expect("resolved exl3 package");
                        RoutedExperts::load_trunk_exl3(
                            devices[0],
                            catalog,
                            pkg,
                            rtx_sublayers,
                            cfg.moe.expert_latent_dim,
                            max_expert_rows,
                            trunk_budgets[0],
                            Exl3Prefill::A16,
                            preloaded_trunk_exl3.take(),
                        )?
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
                    let catalog = catalog.context(
                        "NemoChonk native FITQ 2.0 MTP routed-expert execution requires shared \
                         Exl3Weights::from_fitq2_staged adapter (routed #1061 staging into \
                         DeviceWeightArena is wired; execution binding pending C5/C6 bank & shared adapter)",
                    )?;
                    let pkg = exl3_pkg.as_deref().expect("resolved exl3 package");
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
    let dsa_banks: Vec<Rc<super::state::DsaBank<'_>>> = (0..ranks)
        .map(|rank| Ok(Rc::new(dsa_layouts[rank].allocate(rank, devices[rank], &gdp_layout)?)))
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
    let spark_experts = if let Some(layout) = spark_link_layout {
        let ingress = inv.spark_ingress();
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
            resolved.decode_rows,
            unit_rows,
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
    let adapter = scheduler::Adapter::new(cfg, owners, execution, shape, vision_expander)?;
    library.cuda_set_device(head_device.id)?;
    let _keep_streams = streams;
    run(Runtime {
        adapter: &adapter,
        resolved: &resolved,
        prefix: &prefix,
        onboard_layers: placed.onboard_layers,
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
    with_runtime(request, |runtime| {
        let ready_media = ReadyMedia {
            placement: runtime.vision_placement,
            preparer: runtime.media_preparer,
            health: runtime.media_encoder.health_handle(),
        };
        let mut ready_media = Some(ready_media);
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
            || {
                (runtime.check_usage)()?;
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
            fitq_h128_blocks: None,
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
            fitq_h128_blocks: None,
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
        let mut with_host_prefix = resolved.clone();
        with_host_prefix.host_prefix_enabled = true;
        assert_eq!(
            check(&with_host_prefix, &base),
            Err(LayoutError::Capability(plan::ServingRefusal::HostPrefixDeferred))
        );
        let mut with_graphs = resolved.clone();
        with_graphs.decode_graphs = true;
        assert_eq!(check(&with_graphs, &base), Ok(()));
        let mut without_graphs = resolved.clone();
        without_graphs.decode_graphs = false;
        assert_eq!(check(&without_graphs, &base), Ok(()));
        let mut with_int_kv = resolved.clone();
        with_int_kv.kv.dsa = cuteafd_core::GqaRowServingLayout::I8;
        assert_eq!(
            check(&with_int_kv, &base),
            Err(LayoutError::Capability(plan::ServingRefusal::UnsupportedDsaKv(
                cuteafd_core::GqaRowServingLayout::I8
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
                    fitq_h128_blocks: None,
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
            trellis_scratch: None,
            head_trellis_scratch: None,
            mtp_trellis_scratch: None,
            spark_exl3_workspaces: None,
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
            flash_params_json, write_mc_fitqp_snapshot_with_sha,
            write_synthetic_nemochonk_sm121_exl3_package,
        };
        use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
        use cuteafd_loader_placement::plan::fitq_prefill;
        use sha2::{Digest, Sha256};

        let ckpt = tempfile::tempdir()?;
        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let _ = write_mc_fitqp_snapshot_with_sha(ckpt.path(), &flash_params_json(), None, &sha);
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
        let executions = recipe::spark_executions_for(&cfg, &inv.routed_backend, 64, 2752, 3)?;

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
            trellis_scratch: None,
            head_trellis_scratch: None,
            mtp_trellis_scratch: None,
            spark_exl3_workspaces: Some(spark_exl3_ws.clone()),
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
            None,
        )
        .err()
        .context("pre-export NemoChonk EXL3 plan_view must fail closed")?;
        let pre_export_msg = format!("{pre_export_err:#}");
        assert!(
            pre_export_msg.contains("missing Spark package recipe"),
            "expected pre-export MissingPackage refusal after EXL3 companion acceptance, got: {pre_export_msg}"
        );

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
            codebook: cuteafd_loader_io::Exl3Codebook::Fitq,
            tiers: vec![1032, 1023],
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
        use cuteafd_loader_io::formats::exl3_storage::{Exl3Codebook, FITQ_Q2K3P5, FITQ_Q3K2P5};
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
            tiers: vec![FITQ_Q3K2P5, FITQ_Q2K3P5],
        };

        for (label, params, even_worlds, uneven_worlds) in [
            ("Nano", nano_params_json(), &[0usize, 1, 2, 4, 8][..], &[3usize, 5, 6, 7][..]),
            ("Flash", flash_params_json(), &[0usize, 1, 2, 4, 7, 8][..], &[3usize, 5, 6][..]),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let cfg = write_fitq2_nemochonk_snapshot_with_sha(
                dir.path(),
                &params,
                &Fitq2FixtureOpts::default(),
                &sha,
            );
            let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
            let h128 = cfg.moe.expert_hidden_dim / 128;

            for &sparks in even_worlds {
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
                assert_eq!(resolved.core_mode, CoreNumericsMode::Fitq2Native { bits: 6 });
                check(
                    &resolved,
                    &Layout {
                        peers: &peers,
                        onboard: OnboardSetting::Auto,
                        routed_layers: cfg.moe_blocks().len(),
                        has_supported_experts: true,
                        replies: SparkReplyFormats::default(),
                        fitq_h128_blocks: Some(h128),
                    },
                )
                .unwrap_or_else(|e| panic!("{label} {sparks} Sparks should pass startup::check: {e}"));
            }

            for &bad_sparks in uneven_worlds {
                let peers: Vec<std::net::SocketAddr> = (0..bad_sparks)
                    .map(|i| format!("127.0.0.1:{}", 19100 + i).parse().unwrap())
                    .collect();
                let args = Cli::try_parse_from(["nemochonk", "--host-cache-bytes", "0"])
                    .unwrap()
                    .args;
                let resolved = options::resolve_for_checkpoint_view(
                    &args, &cfg, &view, true, bad_sparks, &backend,
                )
                .unwrap();
                let err = check(
                    &resolved,
                    &Layout {
                        peers: &peers,
                        onboard: OnboardSetting::Auto,
                        routed_layers: cfg.moe_blocks().len(),
                        has_supported_experts: true,
                        replies: SparkReplyFormats::default(),
                        fitq_h128_blocks: Some(h128),
                    },
                )
                .unwrap_err();
                assert_eq!(
                    err,
                    LayoutError::UnevenFitqSparkWorld {
                        h128_blocks: h128,
                        sparks: bad_sparks,
                    },
                    "{label} {bad_sparks} Sparks must return UnevenFitqSparkWorld"
                );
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
                    fitq_h128_blocks: Some(h128),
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
                    dense_family_srow_bytes: Some(4),
                    dense_program_srow_bytes: Some(4),
                    routed_srow_bytes: Some(4),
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
            };
            let report = verify_fitq2_program_bank(&cfg, &catalog, &req)?;
            assert!(report.dense_policies_verified > 0, "{label}");
            assert!(report.dense_programs_verified > 0, "{label}");
            assert!(report.rtx_routed_manifests_verified > 0, "{label}");
            assert!(report.mtp_routed_manifests_verified > 0, "{label}");
            assert_eq!(report.spark_routed_manifests_verified > 0, sparks > 0, "{label}");

            // Pre-C5/C6 MC-FITQ bank (`fitq_srow_bytes = 2` on dense or routed) MUST fail closed!
            for (tag, bad_opts) in [
                (
                    "pre-C5/C6 dense family srow=2",
                    Fitq2BankFixtureOpts {
                        rtx_worlds: vec![rtx_gpus],
                        spark_worlds: if sparks > 0 { vec![sparks] } else { vec![] },
                        dense_family_srow_bytes: Some(2),
                        ..Default::default()
                    },
                ),
                (
                    "pre-C5/C6 routed srow=2",
                    Fitq2BankFixtureOpts {
                        rtx_worlds: vec![rtx_gpus],
                        spark_worlds: if sparks > 0 { vec![sparks] } else { vec![] },
                        routed_srow_bytes: Some(2),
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
    fn fitq2_native_pre_mount_gate_refuses_unsupported_routed_placements_before_weight_mount()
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
        use cuteafd_loader_placement::plan::{
            checkpoint::{CheckpointView, CoreView},
            fitq_prefill,
        };
        use sha2::{Digest, Sha256};
        use std::cell::RefCell;

        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));

        // Structural ordering invariant:
        // 1. Inside `with_runtime`, `run_gated_startup_mounts(` MUST precede Spark admission,
        //    trunk weight mount, vision mount (`crate::shared::vision::still::Ready::load`),
        //    RTX routed expert mount, and MTP weight mount.
        // 2. Inside `run_gated_startup_mounts`, `gate_fitq2_native_before_mount(` MUST precede
        //    every admission and mount hook.
        let src = include_str!("startup.rs");
        let with_runtime_body = src
            .split("pub(super) fn with_runtime")
            .nth(1)
            .expect("with_runtime body")
            .split("pub(super) struct ReadyMedia")
            .next()
            .expect("with_runtime end");
        let run_mounts_pos = with_runtime_body
            .find("run_gated_startup_mounts(")
            .expect("with_runtime must call run_gated_startup_mounts");
        let spark_pos = with_runtime_body
            .find("SparkAdmission::plan_view(")
            .expect("with_runtime must call SparkAdmission::plan_view");
        let trunk_mount_pos = with_runtime_body
            .find("RankWeights::load(")
            .expect("with_runtime must call RankWeights::load");
        let vision_mount_pos = with_runtime_body
            .find("crate::shared::vision::still::Ready::load(")
            .expect("with_runtime must call crate::shared::vision::still::Ready::load");
        let rtx_experts_pos = with_runtime_body
            .find("RoutedExperts::load_trunk_exl3(")
            .expect("with_runtime must call RoutedExperts::load_trunk_exl3");
        let mtp_mount_pos = with_runtime_body
            .find("RankWeights::load_mtp(")
            .expect("with_runtime must call RankWeights::load_mtp");
        assert!(
            run_mounts_pos < spark_pos
                && run_mounts_pos < trunk_mount_pos
                && run_mounts_pos < vision_mount_pos
                && run_mounts_pos < rtx_experts_pos
                && run_mounts_pos < mtp_mount_pos,
            "run_gated_startup_mounts ({run_mounts_pos}) must precede Spark admission ({spark_pos}), \
             trunk weight mount ({trunk_mount_pos}), vision mount ({vision_mount_pos}), \
             RTX trunk expert mount ({rtx_experts_pos}), and MTP weight mount ({mtp_mount_pos})"
        );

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
        let admit_pos = helper_body
            .find("admit_sparks()")
            .expect("run_gated_startup_mounts must call admit_sparks");
        let trunk_hook_pos = helper_body
            .find("mount_trunk(")
            .expect("run_gated_startup_mounts must call mount_trunk");
        let vision_hook_pos = helper_body
            .find("mount_vision()")
            .expect("run_gated_startup_mounts must call mount_vision");
        let experts_hook_pos = helper_body
            .find("mount_trunk_experts()")
            .expect("run_gated_startup_mounts must call mount_trunk_experts");
        let mtp_hook_pos = helper_body
            .find("mount_mtp()")
            .expect("run_gated_startup_mounts must call mount_mtp");
        assert!(
            gate_pos < admit_pos
                && gate_pos < trunk_hook_pos
                && gate_pos < vision_hook_pos
                && gate_pos < experts_hook_pos
                && gate_pos < mtp_hook_pos,
            "gate_fitq2_native_before_mount ({gate_pos}) must precede admit_sparks ({admit_pos}), \
             mount_trunk ({trunk_hook_pos}), mount_vision ({vision_hook_pos}), \
             mount_trunk_experts ({experts_hook_pos}), and mount_mtp ({mtp_hook_pos})"
        );

        // Control-flow harness exercising `run_gated_startup_mounts` with recording hooks so every
        // refused startup proves zero admission/trunk/vision/experts/MTP hooks were reached.
        let run_with_hooks = |gate: Option<(
            &NemoChonkConfig,
            &Fitq2Catalog,
            &Fitq2ProgramBankRequest<'_>,
            Fitq2RoutedPlacementCheck,
        )>|
         -> (Result<()>, Vec<&'static str>) {
            let events = RefCell::new(Vec::<&'static str>::new());
            let outcome = run_gated_startup_mounts(
                gate,
                || {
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

        // 1. Nano 1xRTX + 0 Sparks: distinguish pre-C5/C6 / corrupt-ELF bank refusal vs
        //    post-verification pre-mount RTX / MTP adapter refusal, proving zero mount hooks run.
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

        // Pre-C5/C6, missing, or corrupt nonempty non-ELF banks must fail at bank verification
        // FIRST (not the adapter error) and invoke zero admission/mount hooks.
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
                "pre-C5/C6 dense family srow=2",
                Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![],
                    dense_family_srow_bytes: Some(2),
                    ..Default::default()
                },
                BankFault::None,
                "fitq_srow_bytes",
            ),
            (
                "pre-C5/C6 routed srow=2",
                Fitq2BankFixtureOpts {
                    rtx_worlds: vec![1],
                    spark_worlds: vec![],
                    routed_srow_bytes: Some(2),
                    ..Default::default()
                },
                BankFault::None,
                "FitqF32",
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
                    rtx_routed_layers: nano_moe,
                    spark_routed_layers: 0,
                    drafting: true,
                    mtp_is_exl3: true,
                },
            )));
            let pre_err = pre_res.unwrap_err();
            let pre_msg = format!("{pre_err:#}");
            assert!(
                !pre_msg.contains("C5/C6 program bank verified") && pre_msg.contains(want_substr),
                "{tag}: bank check must fail before adapter gate with {want_substr:?}, got: {pre_msg}"
            );
            assert!(
                events.is_empty(),
                "{tag}: refused bank check must not invoke any admission/mount hook, got {events:?}"
            );
        }

        // Valid C5/C6 bank: RTX-only and RTX+MTP placements fail closed before weight mount!
        let ok_nano_dir = tempfile::tempdir()?;
        let ok_nano_manifest = write_synthetic_nemochonk_fitq2_program_bank(
            ok_nano_dir.path(),
            &nano_cfg,
            &nano_cat,
            &Fitq2BankFixtureOpts {
                rtx_worlds: vec![1],
                spark_worlds: vec![],
                include_mtp: true,
                ..Default::default()
            },
        );
        let rtx_only_req = Fitq2ProgramBankRequest {
            manifest_path: &ok_nano_manifest,
            mtp: false,
            ..base_req.clone()
        };
        let (rtx_only_res, rtx_only_events) = run_with_hooks(Some((
            &nano_cfg,
            &nano_cat,
            &rtx_only_req,
            Fitq2RoutedPlacementCheck {
                has_legacy_expert_catalog: false,
                rtx_routed_layers: nano_moe,
                spark_routed_layers: 0,
                drafting: false,
                mtp_is_exl3: true,
            },
        )));
        let rtx_only_msg = rtx_only_res.unwrap_err().to_string();
        assert!(
            rtx_only_msg.contains("C5/C6 program bank verified")
                && rtx_only_msg.contains("before mounting weights")
                && rtx_only_msg.contains("RTX routed execution")
                && rtx_only_msg.contains("Exl3Weights::from_fitq2_staged")
                && !rtx_only_msg.contains("Spark routed execution")
                && !rtx_only_msg.contains("MTP"),
            "RTX-only pre-mount refusal mismatch: {rtx_only_msg}"
        );
        assert!(
            rtx_only_events.is_empty(),
            "RTX-only refusal must not invoke any admission/mount hook, got {rtx_only_events:?}"
        );

        let rtx_mtp_req = Fitq2ProgramBankRequest {
            manifest_path: &ok_nano_manifest,
            mtp: true,
            ..base_req.clone()
        };
        let (rtx_mtp_res, rtx_mtp_events) = run_with_hooks(Some((
            &nano_cfg,
            &nano_cat,
            &rtx_mtp_req,
            Fitq2RoutedPlacementCheck {
                has_legacy_expert_catalog: false,
                rtx_routed_layers: nano_moe,
                spark_routed_layers: 0,
                drafting: true,
                mtp_is_exl3: true,
            },
        )));
        let rtx_mtp_msg = rtx_mtp_res.unwrap_err().to_string();
        assert!(
            rtx_mtp_msg.contains("RTX routed execution")
                && rtx_mtp_msg.contains("MTP FITQ 2.0 routed execution"),
            "RTX+MTP pre-mount refusal mismatch: {rtx_mtp_msg}"
        );
        assert!(
            rtx_mtp_events.is_empty(),
            "RTX+MTP refusal must not invoke any admission/mount hook, got {rtx_mtp_events:?}"
        );

        // 2. Hybrid MXFP4 MTP catalog + bank (`mtp_routed_fitq2: false`, `drafting: true`,
        //    `mtp: true` matching `with_runtime`): valid hybrid bank passes bank verification
        //    cleanly (even at 2xRTX without `rtx-tp1`!) and reaches the pre-mount adapter refusal
        //    with zero admission/mount hooks invoked.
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
                    rtx_routed_layers: hybrid_moe,
                    spark_routed_layers: 0,
                    drafting: true,
                    mtp_is_exl3: hybrid_cat.mtp_routed_is_fitq2,
                },
            )));
            let hybrid_msg = hybrid_res.unwrap_err().to_string();
            assert!(
                hybrid_msg.contains("C5/C6 program bank verified")
                    && hybrid_msg.contains("before mounting weights")
                    && hybrid_msg.contains("RTX routed execution")
                    && hybrid_msg.contains("MTP hybrid MXFP4 routed execution")
                    && !hybrid_msg.contains("MTP FITQ 2.0 routed execution"),
                "hybrid MTP ({rtx_gpus}xRTX) pre-mount refusal mismatch: {hybrid_msg}"
            );
            assert!(
                hybrid_events.is_empty(),
                "hybrid MTP ({rtx_gpus}xRTX) refusal must not invoke any admission/mount hook, got {hybrid_events:?}"
            );
        }

        // Hybrid Flash 2xRTX bank missing MTP dense core policies (`[7168, 5632]`/`[5632, 7168]`,
        // unique to whole MTP `shared_experts` vs split TP2 trunk `shared_experts`) fails at bank
        // verification BEFORE reaching the adapter refusal when `mtp: true`.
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
            };
            let (incomplete_res, incomplete_events) = run_with_hooks(Some((
                &flash_hybrid_cfg,
                &flash_hybrid_cat,
                &incomplete_req,
                Fitq2RoutedPlacementCheck {
                    has_legacy_expert_catalog: false,
                    rtx_routed_layers: flash_hybrid_moe,
                    spark_routed_layers: 0,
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

        // 3. Flash 1xRTX + 2 Sparks: both Spark-only (`onboard=0`) and Spark+RTX+MTP fail closed
        //    before Spark admission or weight mounting (zero hooks invoked).
        let flash_ckpt = tempfile::tempdir()?;
        let flash_cfg = write_fitq2_nemochonk_snapshot_with_sha(
            flash_ckpt.path(),
            &flash_params_json(),
            &Fitq2FixtureOpts::default(),
            &sha,
        );
        let flash_view = CheckpointView::select(flash_ckpt.path(), CoreView::Original)?;
        let flash_cat = Fitq2Catalog::open(&flash_cfg, &flash_view, 1)?;
        let flash_moe = flash_cfg.moe_blocks().len();
        let ok_flash_dir = tempfile::tempdir()?;
        let ok_flash_manifest = write_synthetic_nemochonk_fitq2_program_bank(
            ok_flash_dir.path(),
            &flash_cfg,
            &flash_cat,
            &Fitq2BankFixtureOpts {
                rtx_worlds: vec![1],
                spark_worlds: vec![2],
                include_mtp: true,
                ..Default::default()
            },
        );
        let spark_rtx_mtp_req = Fitq2ProgramBankRequest {
            manifest_path: &ok_flash_manifest,
            rtx_gpus: 1,
            sparks: 2,
            onboard_layers: 2,
            mtp: true,
            decode_rows: 64,
            prefill_rows: 2752,
            prefill_waves: 3,
            fitq_prefill: fitq_prefill::Request::Auto,
        };
        let (all_res, all_events) = run_with_hooks(Some((
            &flash_cfg,
            &flash_cat,
            &spark_rtx_mtp_req,
            Fitq2RoutedPlacementCheck {
                has_legacy_expert_catalog: false,
                rtx_routed_layers: 2,
                spark_routed_layers: flash_moe - 2,
                drafting: true,
                mtp_is_exl3: true,
            },
        )));
        let all_msg = all_res.unwrap_err().to_string();
        assert!(
            all_msg.contains("Spark routed execution")
                && all_msg.contains("SparkAdmission::plan_fitq2")
                && all_msg.contains("RTX routed execution")
                && all_msg.contains("MTP FITQ 2.0 routed execution"),
            "Spark+RTX+MTP pre-mount refusal mismatch: {all_msg}"
        );
        assert!(
            all_events.is_empty(),
            "Spark+RTX+MTP refusal must not invoke any admission/mount hook, got {all_events:?}"
        );

        let spark_only_req = Fitq2ProgramBankRequest {
            onboard_layers: 0,
            mtp: false,
            ..spark_rtx_mtp_req.clone()
        };
        let (spark_only_res, spark_only_events) = run_with_hooks(Some((
            &flash_cfg,
            &flash_cat,
            &spark_only_req,
            Fitq2RoutedPlacementCheck {
                has_legacy_expert_catalog: false,
                rtx_routed_layers: 0,
                spark_routed_layers: flash_moe,
                drafting: false,
                mtp_is_exl3: true,
            },
        )));
        let spark_only_msg = spark_only_res.unwrap_err().to_string();
        assert!(
            spark_only_msg.contains("Spark routed execution")
                && spark_only_msg.contains("SparkAdmission::plan_fitq2")
                && !spark_only_msg.contains("RTX routed execution")
                && !spark_only_msg.contains("MTP"),
            "Spark-only pre-mount refusal mismatch: {spark_only_msg}"
        );
        assert!(
            spark_only_events.is_empty(),
            "Spark-only refusal must not invoke any admission/mount hook, got {spark_only_events:?}"
        );

        // Once routed execution adapters are present (`has_legacy_expert_catalog == true`),
        // a valid C5/C6 bank passes cleanly, returns its verification report, and runs all
        // admission/mount hooks in exact order (and non-FITQ2 `gate: None` does the same).
        let report = gate_fitq2_native_before_mount(
            &flash_cfg,
            &flash_cat,
            &spark_rtx_mtp_req,
            Fitq2RoutedPlacementCheck {
                has_legacy_expert_catalog: true,
                rtx_routed_layers: 2,
                spark_routed_layers: flash_moe - 2,
                drafting: true,
                mtp_is_exl3: true,
            },
        )?;
        assert!(report.spark_routed_manifests_verified > 0);
        assert!(report.rtx_routed_manifests_verified > 0);
        assert!(report.mtp_routed_manifests_verified > 0);

        let expected_order = vec![
            "admit_sparks",
            "mount_trunk",
            "mount_vision",
            "mount_trunk_experts",
            "mount_mtp",
        ];
        let (admitted_res, admitted_events) = run_with_hooks(Some((
            &flash_cfg,
            &flash_cat,
            &spark_rtx_mtp_req,
            Fitq2RoutedPlacementCheck {
                has_legacy_expert_catalog: true,
                rtx_routed_layers: 2,
                spark_routed_layers: flash_moe - 2,
                drafting: true,
                mtp_is_exl3: true,
            },
        )));
        admitted_res?;
        assert_eq!(admitted_events, expected_order);

        let (non_fitq2_res, non_fitq2_events) = run_with_hooks(None);
        non_fitq2_res?;
        assert_eq!(non_fitq2_events, expected_order);
        Ok(())
    }
}
