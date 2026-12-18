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
    experts::fp8::Fp8Modules,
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
use cuteafd_api::openai::NativeRequest;
use cuteafd_core::{
    memory_policy::MemoryPolicy, prefix::mark_slots_with_host, spark_reply, ExpertGeometry,
};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_nemochonk::{
    families::nemochonk::{
        cache::{self, GdpLayout},
        config::NemoChonkConfig,
        weights::head_rank,
        workspace,
    },
    placement::families::nemochonk as recipe,
    plan::families::nemochonk as plan,
    serving_capacity::nemochonk_graphs,
};
use cuteafd_loader_placement::{
    placement::{self, planner as p, OnboardSetting, SparkWorkingSet},
    OfficialV41Catalog,
};
use cuteafd_loader_plan::plan::{MediaMode, PlanInput};
use cuteafd_transport::{
    expert::SparkWorld, worker_selection::ModelAdmission, ExpertV2Dtype, TcpTransportConfig,
};
use std::{
    collections::BTreeSet,
    rc::Rc,
    sync::{Arc, Mutex},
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
        has_vision: false,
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
    pub check_usage: &'r dyn Fn() -> Result<()>,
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
    rtx_expert_workspace: Option<workspace::RtxExpertWorkspace>,
    mtp_expert_workspace: Option<workspace::RtxExpertWorkspace>,
) -> recipe::Settings {
    let context = resolved.context as u64;
    let pinned = args.engine.max_context.is_some_and(|t| t > 0);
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
        vision: MediaMode::Off,
        graphs: resolved.decode_graphs,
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
    let missing: Vec<&str> = names
        .iter()
        .map(String::as_str)
        .filter(|name| !progs[0].contains(name))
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
            RoutedExperts::plan_trunk_workspace(
                &physical,
                fp8_tensors,
                &args.native_lib,
                &trunk_sublayers,
                max_expert_rows,
            )
        })
        .transpose()?;
    let mtp_expert_ws = drafting
        .then(|| {
            MtpExperts::plan_workspace(
                fp8_tensors,
                &args.native_lib,
                cfg.n_layers,
                resolved.decode_rows,
            )
        })
        .transpose()?;
    let settings = settings(args, cfg, &resolved, marks, rtx_expert_ws, mtp_expert_ws);

    let mut preloaded_trunk_fp8: Vec<Option<Fp8Modules>> = (0..ranks).map(|_| None).collect();
    let mut preloaded_mtp_fp8 = None;
    let first_trunk_sublayer = *trunk_sublayers
        .first()
        .context("NemoChonk checkpoint has no trunk MoE sublayers")?;
    let inventory =
        RuntimeInventory::measure(&library, &physical, InventoryPhase::PreWeight, |id| {
            let rank = physical
                .iter()
                .position(|&d| d == id)
                .context("NemoChonk PreWeight sample device missing")?;
            progs[rank].load_matching(|name| names.contains(name))?;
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
            if onboard_may_run {
                preloaded_trunk_fp8[rank] = Some(experts::preload_modules(
                    &args.native_lib,
                    fp8_tensors,
                    first_trunk_sublayer,
                    ranks,
                    rank,
                )?);
            }
            if drafting && rank == head {
                preloaded_mtp_fp8 = Some(experts::preload_modules(
                    &args.native_lib,
                    fp8_tensors,
                    cfg.n_layers,
                    1,
                    0,
                )?);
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
    let (solved, no_onboard) = recipe::solve(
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
        ranks,
        resolved.concurrency,
        usize::try_from(marks)?,
        resolved.decode_rows,
        drafting,
    )?;
    let dsa_layouts: Vec<DsaPageLayout> = (0..ranks)
        .map(|rank| DsaPageLayout::new(cfg, rank, ranks, resolved.kv.dsa, pages))
        .collect::<Result<_>>()?;
    for dsa_layout in &dsa_layouts {
        shape.check_rank(&gdp_layout, dsa_layout)?;
    }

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
        0,
        &reserves,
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

    // Mount trunk core arenas on all coordinator GPUs concurrently while Sparks admit & load MXFP4 shards.
    let rank_weights: Vec<RankWeights<'_>> = load_while_admitting(pending, || {
        (0..ranks)
            .map(|rank| {
                RankWeights::load(devices[rank], checkpoint, cfg, resolved.core_mode, rank, ranks)
            })
            .collect::<Result<Vec<_>>>()
    })?;

    // Mount optional onboarded RTX MXFP4 trunk prefix (`Whole` on 1×RTX, balanced `Fp8MoeTp2` on 2×RTX).
    let trunk_experts = if rtx_sublayers.is_empty() {
        drop(preloaded_trunk_fp8);
        None
    } else {
        let trunk_budgets: Vec<usize> = devices
            .iter()
            .map(|d| Ok(d.run(|| library.cuda_allocatable_memory_info())?.0))
            .collect::<Result<_>>()?;
        let loaded = RoutedExperts::load_trunk(
            &devices,
            fp8_tensors,
            &args.native_lib,
            rtx_sublayers,
            max_expert_rows,
            &trunk_budgets,
            preloaded_trunk_fp8,
        )?;
        if let Some(charged) = rtx_expert_ws {
            let charged_total = charged.total()?;
            ensure!(
                loaded.workspace_bytes() as u64 == charged_total,
                "NemoChonk onboarded RTX MXFP4 workspace {} B differs from charged {charged_total} B (scratch={}, output={})",
                loaded.workspace_bytes(),
                charged.scratch,
                charged.output
            );
        }
        Some(loaded)
    };

    let head_device = devices[head];
    let (mtp_weights, mtp_experts) = if drafting {
        let mtp_w = RankWeights::load_mtp(head_device, checkpoint, cfg, resolved.core_mode, ranks)?;
        let mtp_budget = head_device.run(|| library.cuda_allocatable_memory_info())?.0;
        let dir = experts::package_directory(&args.native_lib, 1);
        let mtp_exp = MtpExperts::load(
            head_device,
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
        .map(|rank| Ok(Rc::new(dsa_layouts[rank].allocate(rank, devices[rank])?)))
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

    let owners = scheduler::Owners {
        gdp: gdp_banks,
        dsa: dsa_banks,
        readers,
        mtp: mtp_pages,
    };
    let adapter = scheduler::Adapter::new(cfg, owners, execution, shape)?;
    library.cuda_set_device(head_device.id)?;
    let _keep_streams = streams;
    run(Runtime {
        adapter: &adapter,
        resolved: &resolved,
        prefix: &prefix,
        onboard_layers: placed.onboard_layers,
        check_usage: &|| ready::check_usage(&library, &physical, &solved),
    })
}

pub(super) fn serve(
    request: Request<'_>,
    eos: Vec<u32>,
    receive: &mut tokio::sync::mpsc::Receiver<NativeRequest>,
    stats: &Mutex<serde_json::Value>,
    initialized: impl FnOnce(&Resolved, usize) -> Result<()>,
) -> Result<()> {
    let args = request.args;
    with_runtime(request, |runtime| {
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
            || {
                (runtime.check_usage)()?;
                initialized(runtime.resolved, runtime.onboard_layers)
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
                    has_mxfp4_experts: true,
                    replies: Default::default(),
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
            vision: MediaMode::Off,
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
        let (solved, _) = recipe::solve(&cfg, &inv, &settings, budgets)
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
}
