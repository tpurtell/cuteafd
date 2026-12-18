//! NemoChonk M4a measured serve startup: pre-weight inventory -> exact contract placement
//! (`other_bytes == 0`) -> weight/expert/state/page mounting -> `check_usage` -> shared scheduler.
use super::{
    execution::{Mount, NemoChonkExecution},
    experts::{self, MtpExperts, RoutedExperts},
    mtp::MtpPages,
    options::Resolved,
    programs, ready, scheduler,
    serve::ServeArgs,
    state::{DsaPageLayout, GdpStateLayout},
    weights::RankWeights,
};
use crate::shared::{
    inventory::{InventoryPhase, RuntimeInventory},
    memory::device::{Device, Stream},
    prefix::{PrefixArgs, Reader},
};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::NativeRequest;
use cuteafd_core::{
    memory_policy::MemoryPolicy, prefix::mark_slots_with_host, ExpertGeometry,
};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_nemochonk::{
    families::nemochonk::{
        cache::{self, GdpLayout},
        config::NemoChonkConfig,
    },
    placement::families::nemochonk as recipe,
    plan::families::nemochonk as plan,
};
use cuteafd_loader_placement::{
    placement::{self, graph_reserve, planner as p, OnboardSetting, SparkWorkingSet},
    OfficialV41Catalog,
};
use cuteafd_loader_plan::plan::{MediaMode, PlanInput};
use std::{rc::Rc, sync::Mutex};

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum LayoutError {
    #[error("NemoChonk M4a serves on 1 RTX coordinator GPU (TP2 lands in M5-D)")]
    SplitDevice,
    #[error("NemoChonk M4a serves 0-Spark 1× RTX Nano (Spark AFD Flash lands in M4b)")]
    SparksUnsupported,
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
}

pub(super) fn check(resolved: &Resolved, layout: &Layout<'_>) -> Result<(), LayoutError> {
    if resolved.ranks() != 1 {
        return Err(LayoutError::SplitDevice);
    }
    if !layout.peers.is_empty() {
        return Err(LayoutError::SparksUnsupported);
    }
    if !layout.has_mxfp4_experts {
        return Err(LayoutError::MissingExperts);
    }
    if let OnboardSetting::Layers(n) = layout.onboard {
        if n > layout.routed_layers {
            return Err(LayoutError::ExcessOnboard {
                requested: n,
                available: layout.routed_layers,
            });
        }
        if n < layout.routed_layers {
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
        "NemoChonk M4a requires a discrete SM120 RTX GPU"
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
    // M4a shortcut S5: device-resident exact GDP marks only (`host = false`); hostcache follows in M5-E.
    Ok(mark_slots_with_host(
        slots,
        rule.entries as u64,
        slot_bytes,
        rule.budget_bytes,
        false,
    ))
}

fn settings(
    args: &ServeArgs,
    cfg: &NemoChonkConfig,
    resolved: &Resolved,
    marks: u64,
    rtx_expert_workspace: Option<u64>,
    mtp_expert_workspace: Option<u64>,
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
        onboard: p::Pin::Exact(cfg.moe_blocks().len() as u64),
        mtp: resolved.mtp > 0,
        vision: MediaMode::Off,
        graphs: false,
        host_prefix: None,
        replies: Default::default(),
        weight_limit: None,
        peer_diagnostics: false,
        rtx_expert_workspace,
        mtp_expert_workspace,
    }
}

fn budgets(
    gpus: &[cuteafd_core::RuntimeSample],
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

    cuteafd_core::set_expert_geometry(geom).map_err(|prev| {
        anyhow::anyhow!(
            "NemoChonk serving needs an isolated process: expert geometry already set to {prev:?}"
        )
    })?;

    // SAFETY: `library` outlives every owner below; process expert geometry was fixed above.
    let library = unsafe { NativeLibrary::load_for_experts(&args.native_lib, geom)? };
    let physical = resolved.devices.clone();
    ensure!(physical.len() == 1, "NemoChonk M4a expects 1 coordinator GPU");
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
    let marks = device_marks(cfg, &resolved, &prefix)?;
    let moe_blocks = cfg.moe_blocks();
    let trunk_sublayers: Vec<usize> = moe_blocks
        .iter()
        .map(|&b| cfg.blocks[b].mixer_sublayer)
        .collect();
    let max_expert_rows = usize::try_from(resolved.prefill.unit_rows)?.max(resolved.decode_rows);
    let rtx_expert_ws = Some(RoutedExperts::plan_trunk_workspace_bytes(
        device0.id,
        fp8_tensors,
        &args.native_lib,
        &trunk_sublayers,
        max_expert_rows,
    )?);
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
    let settings = settings(args, cfg, &resolved, marks, rtx_expert_ws, mtp_expert_ws);

    let mut preloaded_trunk_fp8 = None;
    let mut preloaded_mtp_fp8 = None;
    let inventory =
        RuntimeInventory::measure(&library, &physical, InventoryPhase::PreWeight, |_| {
            progs.load_matching(|name| names.contains(name))?;
            preloaded_trunk_fp8 = Some(experts::preload_modules(&args.native_lib, 1)?);
            if drafting {
                preloaded_mtp_fp8 = Some(experts::preload_modules(&args.native_lib, 1)?);
            }
            Ok(())
        })?;

    let inv = plan::header_inventory_for(cfg, input, resolved.core_mode, settings.mtp, 1, 0)?;
    let refused = |r: p::Refusal| anyhow::anyhow!("NemoChonk placement refused: {r}");
    let (solved, no_onboard) = recipe::solve(
        cfg,
        &inv,
        &settings,
        budgets(&inventory.gpus, host, prefix.host_cache_headroom_bytes),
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

    ensure!(
        placed.onboard_layers == moe_blocks.len(),
        "NemoChonk M4a requires all {} routed layers onboarded (placed {})",
        moe_blocks.len(),
        placed.onboard_layers
    );

    let working = SparkWorkingSet {
        rtx_layers: moe_blocks.clone(),
        spark_layers: Vec::new(),
        spark_ranks: 0,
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
    )?;

    // Mount trunk core arena + onboarded MXFP4 routed experts + optional MTP core & experts.
    let rank_weights = RankWeights::load(device0, checkpoint, cfg, resolved.core_mode, 0, 1)?;
    let trunk_budget = device0.run(|| library.cuda_allocatable_memory_info())?.0;
    let trunk_whole = RoutedExperts::load_trunk(
        device0,
        fp8_tensors,
        &args.native_lib,
        trunk_sublayers,
        max_expert_rows,
        trunk_budget,
        preloaded_trunk_fp8.take(),
    )?;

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
                trunk: Some(trunk_whole),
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

    let owners = scheduler::Owners {
        gdp: vec![gdp_bank],
        dsa: vec![dsa_bank],
        readers,
        mtp: mtp_pages,
    };
    let adapter = scheduler::Adapter::new(cfg, owners, execution, shape)?;
    library.cuda_set_device(device0.id)?;
    let _keep_stream = stream0;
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
        let args = Cli::try_parse_from(["nemochonk"]).unwrap().args;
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
}
