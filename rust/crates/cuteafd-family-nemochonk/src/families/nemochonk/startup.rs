//! NemoChonk measured serve startup: pre-weight inventory -> exact contract placement
//! (`other_bytes == 0` on RTX + all Sparks) -> concurrent Spark admission + weight/expert/state/page
//! mounting -> `check_usage` -> shared scheduler.
use super::{
    execution::{Mount, NemoChonkExecution},
    experts::{self, MtpExperts, RoutedExperts, SparkExperts},
    mtp::MtpPages,
    options::Resolved,
    programs, ready, scheduler,
    serve::ServeArgs,
    state::{DsaPageLayout, GdpStateLayout},
    weights::RankWeights,
};
use crate::shared::{
    experts::rtx::RtxExpertLayer,
    inventory::{InventoryPhase, RuntimeInventory},
    memory::{
        device::{Allocation, Device, Stream},
        Tag,
    },
    placement::{load_while_admitting, SparkAdmission},
    prefix::{PrefixArgs, Reader},
    spark_intake::SparkLink,
};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::{media::MediaPreparer, NativeRequest};
use cuteafd_core::{
    memory_policy::MemoryPolicy, prefix::mark_slots_with_host, spark_reply, ExpertGeometry,
};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_nemochonk::{
    families::nemochonk::{
        cache::{self, GdpLayout},
        config::NemoChonkConfig,
        workspace,
    },
    placement::families::nemochonk as recipe,
    plan::families::nemochonk as plan,
};
use cuteafd_loader_placement::{
    placement::{self, graph_reserve, planner as p, OnboardSetting, SparkWorkingSet},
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
    #[error("NemoChonk checkpoint lacks ungated MXFP4 routed expert catalog")]
    MissingExperts,
}

#[derive(Clone, Copy)]
pub(super) struct Layout<'a> {
    pub peers: &'a [std::net::SocketAddr],
    pub onboard: OnboardSetting,
    pub routed_layers: usize,
    pub has_mxfp4_experts: bool,
    pub replies: spark_reply::SparkReplyFormats,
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
    if !layout.has_mxfp4_experts {
        return Err(LayoutError::MissingExperts);
    }
    if layout.peers.iter().collect::<BTreeSet<_>>().len() != layout.peers.len() {
        return Err(LayoutError::RepeatedPeer);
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
        "NemoChonk requires a discrete SM120 RTX GPU"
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

fn device_marks(cfg: &NemoChonkConfig, resolved: &Resolved, prefix: &PrefixArgs) -> Result<u64> {
    let slots = resolved.concurrency as u64;
    let slot_bytes = GdpLayout::new(cfg, resolved.ranks())?.slot_bytes()?;
    let rule = prefix.mark_rule(resolved.concurrency);
    // Device-resident exact GDP marks only (`host = false`); host prefix offload follows in #990.
    Ok(mark_slots_with_host(
        slots,
        rule.entries as u64,
        slot_bytes,
        rule.budget_bytes,
        false,
    ))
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

fn settings(
    args: &ServeArgs,
    cfg: &NemoChonkConfig,
    resolved: &Resolved,
    marks: u64,
    host_total: u64,
    rtx_expert_workspace: Option<u64>,
    mtp_expert_workspace: Option<u64>,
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
        marks,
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
        graphs: false,
        host_prefix: None,
        replies: spark_reply::requested(),
        weight_limit: None,
        peer_diagnostics: cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics(),
        rtx_expert_workspace,
        mtp_expert_workspace,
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
    let catalog = input.expert_catalog()?;
    let fp8_tensors = catalog
        .fp8()
        .context("NemoChonk checkpoint lacks MXFP4 routed expert catalog")?;
    let geom = geometry(cfg, catalog)?;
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
    ensure!(physical.len() == 1, "NemoChonk M4b expects 1 coordinator GPU");
    check_device(&library.cuda_device_info(physical[0])?)?;

    let device0 = Device {
        library: &library,
        id: physical[0],
    };
    let progs = device0.run(|| library.programs()?.with_manifest(&args.manifest))?;
    let missing: Vec<&str> = names
        .iter()
        .map(String::as_str)
        .filter(|name| !progs.contains(name))
        .collect();
    ensure!(
        missing.is_empty(),
        "installed package lacks {} NemoChonk programs: {}",
        missing.len(),
        missing.join(", ")
    );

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
    let marks = device_marks(cfg, &resolved, &prefix)?;
    let moe_blocks = cfg.moe_blocks();
    let trunk_sublayers: Vec<usize> = moe_blocks
        .iter()
        .map(|&b| cfg.blocks[b].mixer_sublayer)
        .collect();
    let max_expert_rows = usize::try_from(resolved.prefill.unit_rows)?.max(resolved.decode_rows);
    let onboard_may_run =
        peers.is_empty() || !matches!(args.rtx_expert_layers, OnboardSetting::Layers(0));
    let rtx_expert_ws = onboard_may_run
        .then(|| {
            RoutedExperts::plan_trunk_workspace_bytes(
                device0.id,
                fp8_tensors,
                &args.native_lib,
                &trunk_sublayers,
                max_expert_rows,
            )
        })
        .transpose()?;
    let mtp_expert_ws = drafting
        .then(|| {
            MtpExperts::plan_workspace_bytes(
                fp8_tensors,
                &args.native_lib,
                cfg.n_layers,
                resolved.decode_rows,
            )
        })
        .transpose()?;
    let settings = settings(
        args,
        cfg,
        &resolved,
        marks,
        host.0,
        rtx_expert_ws,
        mtp_expert_ws,
    );

    let mut preloaded_trunk_fp8 = None;
    let mut preloaded_mtp_fp8 = None;
    let inventory =
        RuntimeInventory::measure(&library, &physical, InventoryPhase::PreWeight, |_| {
            progs.load_matching(|name| names.contains(name))?;
            if !peers.is_empty() {
                library
                    .v41_compact_reducer()?
                    .require_plane_reduction(u32::try_from(peers.len())?)?;
            }
            if onboard_may_run {
                preloaded_trunk_fp8 = Some(experts::preload_modules(&args.native_lib, 1)?);
            }
            if drafting {
                preloaded_mtp_fp8 = Some(experts::preload_modules(&args.native_lib, 1)?);
            }
            Ok(())
        })?;

    let inv =
        plan::header_inventory_for(cfg, input, resolved.core_mode, settings.mtp, 1, peers.len())?;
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
    let shape = scheduler::Shape::new(&resolved, 0)?;
    let pages = usize::try_from(solved.pool_tokens / cache::PAGE_ROWS)?;
    let gdp_layout = GdpStateLayout::new(
        cfg,
        1,
        resolved.concurrency,
        usize::try_from(marks)?,
        resolved.decode_rows,
        drafting,
    )?;
    let dsa_layout = DsaPageLayout::new(cfg, 0, 1, resolved.kv.dsa, pages)?;
    shape.check_rank(&gdp_layout, &dsa_layout)?;

    cuteafd_bench::context::ResolvedSettings::placement(&placed)
        .value("core-view", resolved.core_mode.label())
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
    let reserves = vec![graph_reserve::disabled(0)];
    ready::publish_inputs(
        args,
        library.loaded_path(),
        &inventory,
        &solved,
        &resolved,
        &working,
        0,
        &reserves,
        vision_placement.as_ref(),
    )?;

    let transport_config = TcpTransportConfig::default();
    let spark_link_layout = if spark_sublayers.is_empty() {
        None
    } else {
        Some(
            recipe::spark_link(cfg, peers.len(), &settings)
                .map_err(refused)?
                .into_iter()
                .next()
                .context("NemoChonk placement has no Spark link")?,
        )
    };
    let pending = if let Some(layout) = &spark_link_layout {
        let view = checkpoint
            .view
            .as_ref()
            .context("NemoChonk Spark admission requires selected checkpoint view")?;
        let executions = cuteafd_loader_plan::plan::spark_executions::admit_family(
            "nemochonk",
            &cuteafd_loader_plan::plan::spark_executions::SparkBackend::for_catalog(catalog)?
                .exports(),
            Some(u32::try_from(resolved.decode_rows)?),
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
        let admission = SparkAdmission::plan_view(
            view,
            geom,
            Some(catalog),
            &working,
            peers.len(),
            model,
            None,
        )?
        .with_execution_owners(recipe::spark_execution_owners(&solved, peers.len(), onboard)?)?;
        let expected =
            recipe::expected_spark_assignments(cfg, &inv, &settings, onboard).map_err(refused)?;
        admission.verify_assignment_bytes(&expected)?;
        Some(admission.start(peers)?)
    } else {
        None
    };

    // Mount trunk core arena concurrently while Sparks admit & load their MXFP4 shards.
    let rank_weights = load_while_admitting(pending, || {
        RankWeights::load(device0, checkpoint, cfg, resolved.core_mode, 0, 1)
    })?;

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
            &[device0],
            media_push,
            || Ok(()),
        )?;
    } else {
        media_push.commit()?;
    }
    library.cuda_set_device(device0.id)?;
    if let Some(vp) = vision_placement.as_ref().filter(|p| p.kind != EncoderKind::Off) {
        tracing::info!(
            placement = ?vp.kind,
            weights = vp.weights,
            scratch = vp.scratch,
            replicas = ?vp.replicas,
            media_cache_bytes = media.cache_bytes,
            "NemoChonk Pixtral 30L vision tower ready"
        );
    }

    // Mount optional onboarded RTX MXFP4 trunk prefix (`0 <= onboard <= routed_layers`).
    let trunk_whole = if rtx_sublayers.is_empty() {
        drop(preloaded_trunk_fp8);
        None
    } else {
        let trunk_budget = device0.run(|| library.cuda_allocatable_memory_info())?.0;
        let whole = RoutedExperts::load_trunk(
            device0,
            fp8_tensors,
            &args.native_lib,
            rtx_sublayers,
            max_expert_rows,
            trunk_budget,
            preloaded_trunk_fp8.take(),
        )?;
        if let Some(charged) = rtx_expert_ws {
            ensure!(
                whole.workspace_bytes() as u64 == charged,
                "NemoChonk onboarded RTX MXFP4 workspace {} B differs from charged {charged} B",
                whole.workspace_bytes()
            );
        }
        Some(whole)
    };

    let (mtp_weights, mtp_experts) = if drafting {
        let mtp_w = RankWeights::load_mtp(device0, checkpoint, cfg, resolved.core_mode)?;
        let mtp_budget = device0.run(|| library.cuda_allocatable_memory_info())?.0;
        let dir = experts::package_directory(&args.native_lib, 1);
        let mtp_exp = MtpExperts::load(
            device0,
            fp8_tensors,
            &dir,
            cfg.n_layers,
            resolved.decode_rows,
            mtp_budget,
            preloaded_mtp_fp8.take(),
        )?;
        (Some(mtp_w), Some(mtp_exp))
    } else {
        drop(preloaded_mtp_fp8);
        (None, None)
    };

    let stream0 = Rc::new(Stream::new(device0)?);
    let gdp_bank = Rc::new(gdp_layout.allocate(0, device0, vec![Rc::clone(&stream0)])?);
    let dsa_bank = Rc::new(dsa_layout.allocate(0, device0)?);
    let readers = vec![vec![Reader {
        device: device0.id,
        stream: stream0.raw,
    }]];

    let spark_experts = if let Some(layout) = spark_link_layout {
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
        let latent_geom = experts::latent_geometry(cfg)?;
        let boot_shape = latent_geom.bootstrap_shape(
            boot_rows,
            boot_rows,
            ExpertV2Dtype::Fp8E4m3Ue8m0K32,
            true,
        )?;
        device0.run(|| link.bootstrap(&boot_shape))?;
        ensure!(
            link.installed_grouping()?.len() == peers.len(),
            "NemoChonk Spark bootstrap requires installed grouping from all {} admitted ranks",
            peers.len()
        );
        let slot_bytes =
            usize::try_from(workspace::spark_wire_request_slot_bytes(cfg, resolved.prefill.unit_rows)?)?;
        let logical_bytes = usize::try_from(workspace::spark_wire_request_logical_bytes(
            cfg,
            resolved.prefill.unit_rows,
            resolved.prefill.waves,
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
        Some(SparkExperts::new(
            link,
            cfg,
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
    let mount = Mount {
        programs: &progs,
        weights: rank_weights,
        gdp: Rc::clone(&gdp_bank),
        dsa: Rc::clone(&dsa_bank),
        stream: Rc::clone(&stream0),
    };
    let mut execution = device0.run(|| {
        NemoChonkExecution::new(
            cfg,
            &resolved,
            mount,
            RoutedExperts {
                trunk: trunk_whole,
                spark: spark_experts,
                mtp: mtp_experts,
            },
            selector_owners,
        )
    })?;

    let mtp_pages = mtp_weights
        .map(|w| -> Result<_> {
            let draft_pages = Rc::new(MtpPages::new(
                cfg,
                resolved.kv.draft,
                pages,
                resolved.concurrency,
                resolved.context,
                resolved.decode_rows,
                Rc::clone(&stream0),
            )?);
            execution.mount_mtp(&progs, w, Rc::clone(&draft_pages))?;
            Ok(draft_pages)
        })
        .transpose()?;

    crate::shared::memory_report::release_load_staging(&library)?;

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
        gdp: vec![gdp_bank],
        dsa: vec![dsa_bank],
        readers,
        mtp: mtp_pages,
    };
    let adapter = scheduler::Adapter::new(cfg, owners, execution, shape, vision_expander)?;
    library.cuda_set_device(device0.id)?;
    let _keep_stream = stream0;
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

    fn resolved_default() -> Resolved {
        let cfg = nano_config();
        let args = Cli::try_parse_from(["nemochonk", "--host-cache-bytes", "0"])
            .unwrap()
            .args;
        options::resolve(&args, &cfg, true, 0).unwrap()
    }

    #[test]
    fn check_rejects_oversized_and_partial_rtx_expert_layers_fail_closed() {
        let resolved = resolved_default();
        let routed = nano_config().moe_blocks().len();
        let base = Layout {
            peers: &[],
            onboard: OnboardSetting::Auto,
            routed_layers: routed,
            has_mxfp4_experts: true,
            replies: Default::default(),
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
            has_mxfp4_experts: true,
            replies: Default::default(),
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
        assert_eq!(
            check(&with_graphs, &base),
            Err(LayoutError::Capability(plan::ServingRefusal::DecodeGraphsDeferred))
        );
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
}
