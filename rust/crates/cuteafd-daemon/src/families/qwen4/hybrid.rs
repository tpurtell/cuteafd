//! Bind only the routed prefix admitted before model, pool or expert allocation.
use super::{admission::ExpertAdmission, engine, EngineArgs, Opened};
use crate::shared::{experts::{layer::ExpertLayer, rtx::{self, exl3::Exl3Tp2,
    fp8moe::Fp8MoeTp2, push::{CoordinatorExperts, CoordinatorPush, PushPolicy, WholeOwner},
    RtxExpertLayer, RtxSelectionPolicy}}, memory::device::Device};
use crate::shared::{experts::{qwen4_moe::{Registry, ResidentExperts}, rtx::qwen4_moe::Qwen4MoeRank},
    memory::HostAllocation};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::Tag;
use cuteafd_ffi::programs::Programs;
use cuteafd_loader::placement::families::qwen4::moe_experts::{mount::ExpertSources, ExpertArena,
    ExpertHome as MoeHome};
use cuteafd_loader::{placement::families::qwen4::ExpertCandidate, OfficialV41Catalog};
use std::{cell::RefCell, path::Path};

/// One rank's first_unit lookup (i16 per expert), generated beside each delivered arena.
const LOOKUP_BYTES: usize = 256 * std::mem::size_of::<i16>();

pub(super) fn backend_budget(candidate: &ExpertCandidate, rank: usize) -> Result<usize> {
    usize::try_from(*candidate.backend_bytes.get(rank).context("Qwen expert backend owner missing")?)
        .context("Qwen backend budget overflow")
}

pub(super) fn push_plan(catalog: &OfficialV41Catalog, layers: &[usize], gpus: usize,
    _rows: usize, _args: &EngineArgs, candidate: Option<&ExpertCandidate>) -> Result<Option<CoordinatorExperts>> {
    if layers.is_empty() { return Ok(None); }
    let budgets = (0..gpus).map(|rank| candidate.map_or(Ok(usize::MAX),
        |candidate| backend_budget(candidate, rank))).collect::<Result<Vec<_>>>()?;
    Ok(Some(if gpus == 2 { CoordinatorExperts::Tp2 { layers: layers.to_vec(), budgets } }
        else { CoordinatorExperts::Whole { owners: vec![WholeOwner { rank: 0,
            selections: layers.iter().map(|&layer| ExpertLayer::BackboneFull { layer }).collect(),
            budget: budgets[0] }] } }))
}

fn whole_package(args: &EngineArgs, catalog: &OfficialV41Catalog) -> Result<std::path::PathBuf> {
    let root = args.native_lib.parent().unwrap_or(Path::new("."));
    if let Some(exl3) = catalog.exl3() {
        Ok(root.join("exl3").join(exl3.package_name("qwen4")).join("rtx-tp1"))
    } else {
        Ok(args.fp8_package.clone().unwrap_or_else(|| crate::shared::experts::fp8::package_directory(
            &args.native_lib, 1, catalog.fp8().expect("validated catalog").format())))
    }
}

/// Shared-engine coordinator ownership plan for Qwen4 MoE target and MTP sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MoeOwnerMode {
    None,
    Whole,
    Tp2,
}

struct MoeCoordinatorPlan {
    target: usize,
    plans: Vec<Vec<ExpertArena>>,
    target_mode: MoeOwnerMode,
    draft_mode: MoeOwnerMode,
}

impl MoeCoordinatorPlan {
    fn has_local_sets(&self) -> bool {
        self.target_mode != MoeOwnerMode::None || self.draft_mode != MoeOwnerMode::None
    }
}

fn plan_moe_coordinator_sets(
    cfg: &cuteafd_loader::families::qwen4::Qwen4Config,
    layers: &[usize],
    remote: &[usize],
    gpus: usize,
    mtp: bool,
) -> Result<MoeCoordinatorPlan> {
    ensure!((1..=2).contains(&gpus), "Qwen4 MoE coordinator supports 1 or 2 GPUs");
    ensure!(layers.iter().copied().eq(0..layers.len()), "Qwen4 MoE onboards a contiguous target prefix");
    ensure!(remote.iter().copied().eq(layers.len()..layers.len() + remote.len())
        && layers.len() + remote.len() == cfg.layers,
        "Qwen4 MoE Spark ranks hold every target layer past the onboarded prefix");
    let target = layers.len();
    let plans = (0..gpus)
        .map(|rank| ExpertArena::assigned(cfg, MoeHome::Rtx { world: gpus, rank }, 0..target, mtp))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mode = |present: bool| match (present, gpus) {
        (false, _) => MoeOwnerMode::None,
        (true, 1) => MoeOwnerMode::Whole,
        (true, 2) => MoeOwnerMode::Tp2,
        _ => unreachable!(),
    };
    Ok(MoeCoordinatorPlan { target, plans, target_mode: mode(target > 0), draft_mode: mode(mtp) })
}

impl Opened {
    /// Same linked expert binding as the actual full local loader, before any
    /// backing. The diagnostic measures only the observed driver delta here,
    /// not an assertion that all serving-time lazy code is resident.
    pub(super) fn bind_diagnostic_routed<'a>(&'a self, device: Device<'a>,
        programs: &Programs<'a>, shape: &cuteafd_loader::placement::families::qwen4::moe_plan::Shape)
        -> Result<usize> {
        super::moe_measurement::check_observation_shape(shape, self.cfg.layers)?;
        let layers: Vec<_> = (0..self.cfg.layers).collect();
        let plan = plan_moe_coordinator_sets(&self.cfg, &layers, &[], 1, false)?;
        ensure!(plan.target_mode == MoeOwnerMode::Whole && plan.draft_mode == MoeOwnerMode::None
            && plan.plans.len() == 1 && plan.plans[0].len() == 1,
            "expected exactly the full local target expert rank");
        ResidentExperts::scratch_bytes(device, &plan.plans[0][0], Registry::Linked,
            programs, shape.prefill_rows.max(shape.decode_rows))
    }

    pub(super) fn load_hybrid<'a>(&'a self, args: &EngineArgs, devices: &[Device<'a>],
        streams: &[*mut std::ffi::c_void], programs: &[&'a Programs<'a>], admitted: &ExpertAdmission)
        -> Result<engine::HybridExperts<'a>> {
        if let Some(sources) = &self.moe {
            return self.load_moe(sources, args, devices, streams, programs, admitted);
        }
        let catalog = self.experts.as_ref().context("Qwen routed expert catalog missing")?;
        let candidate = admitted.candidate.as_ref().context("Qwen expert prefix was not admitted")?;
        let layers = candidate.layers.clone();
        admitted.validate_layers(&layers)?;
        let decode_rows = args.resolved_decode_rows(args.slots as u64)?;
        let rows = args.prefill_wave_rows().max(decode_rows);
        let gpus = devices.len();
        ensure!((1..=2).contains(&gpus) && streams.len() == gpus, "Qwen hybrid device/stream owners differ");
        let source = args.experts_snapshot.as_deref().unwrap_or(&args.snapshot);
        let policy = PushPolicy::for_snapshot(source)?;
        let pushed = if let Some(experts) = push_plan(catalog, &layers, gpus, rows, args, Some(candidate))? {
            match policy.plan(|| CoordinatorPush::prepare_alone(source, Some(catalog), gpus, Some(experts)))? {
                Some(push) => {
                    let (pushed, ()) = push.receive_with::<rtx::push::NoDense, _>(devices.to_vec(), Some(catalog), 0, None, || ());
                    policy.committed(pushed).context("Qwen admitted routed expert push")?
                }
                None => None,
            }
        } else { None };
        let serial = if gpus == 1 && catalog.exl3().is_some() && admitted.draft_budget > 0 {
            let package = whole_package(args, catalog)?;
            let directories = cuteafd_core::Exl3RowPolicy::for_geometry(cuteafd_core::ExpertGeometry::QWEN4)
                .capacities(rows)?.into_iter().map(|capacity| package.join(format!("m{capacity}"))).collect::<Vec<_>>();
            Some(devices[0].run(|| crate::shared::experts::exl3::execution::Exl3Workspace::serial(
                &self.library, &directories, crate::shared::experts::exl3::execution::Exl3Epilogue::Sum,
                streams[0], rows * self.cfg.hidden * 4))?)
        } else { None };
        let local = if layers.is_empty() { None } else if gpus == 1 {
            let package = whole_package(args, catalog)?;
            let budget = backend_budget(candidate, 0)?;
            let backend: Box<dyn RtxExpertLayer + 'a> = if catalog.exl3().is_some() {
                let weights = match pushed {
                    Some(mut ranks) => Exl3Tp2::pushed_whole_weights(devices[0], catalog, &package,
                        layers.clone(), rows, budget, RtxSelectionPolicy::CanonicalDecode,
                        ranks.pop().context("Qwen whole pushed rank missing")?.exl3()?)?,
                    None => Exl3Tp2::load_whole_weights(devices[0], catalog, &package, layers.clone(),
                        rows, budget, RtxSelectionPolicy::CanonicalDecode)?,
                };
                Box::new(match &serial {
                    // SAFETY: both family bindings enqueue only on owner zero's stream;
                    // neither target nor MTP graphs can overlap that stream.
                    Some(arena) => unsafe { weights.execution_serial(arena.clone(), streams[0])? },
                    None => weights.execution()?,
                })
            } else {
                let tensors = catalog.fp8().context("Qwen native whole headers")?;
                Box::new(match pushed {
                    Some(mut ranks) => rtx::whole::Whole::from_pushed(devices[0], tensors, &package,
                        layers.clone(), rows, budget, ranks.pop().context("Qwen whole native pushed rank missing")?.fp8()?)?,
                    None => rtx::whole::Whole::load(devices[0], tensors, &package, layers.clone(), rows, budget)?,
                })
            };
            use cuteafd_loader::plan::family::Family;
            Some(engine::LocalRouted::Whole(rtx::pair::Whole::with_combine(&self.library, devices[0].id, backend,
                self.cfg.hidden, rows, cuteafd_loader::plan::families::qwen::QWEN4.whole_expert_combine())?))
        } else {
            let pair_devices = [devices[0], devices[1]];
            let budgets = [backend_budget(candidate, 0)?, backend_budget(candidate, 1)?];
            let pair: [Box<dyn RtxExpertLayer + 'a>; 2] = if catalog.exl3().is_some() {
                let packages = cuteafd_loader::placement::families::qwen4::dual_packages(catalog, &args.native_lib)?;
                let owners = match pushed {
                    Some(ranks) => {
                        let mut ranks = ranks.into_iter();
                        let payloads = [ranks.next().context("Qwen TP2 rank zero missing")?.exl3()?,
                            ranks.next().context("Qwen TP2 rank one missing")?.exl3()?];
                        ensure!(ranks.next().is_none(), "Qwen extra TP2 rank");
                        Exl3Tp2::pushed_pair_weights(pair_devices, catalog, cuteafd_core::ExpertGeometry::QWEN4,
                            packages.each_ref().map(|path| path.as_path()), layers.clone(), rows, budgets,
                            RtxSelectionPolicy::CanonicalDecode, payloads)?
                    }
                    None => Exl3Tp2::load_pair_weights(pair_devices, catalog, cuteafd_core::ExpertGeometry::QWEN4,
                        packages.each_ref().map(|path| path.as_path()), layers.clone(), rows, budgets,
                        RtxSelectionPolicy::CanonicalDecode)?,
                };
                [Box::new(owners[0].execution()?), Box::new(owners[1].execution()?)]
            } else {
                let tensors = catalog.fp8().context("Qwen native TP2 headers")?;
                let directory = args.fp8_package.clone().unwrap_or_else(|| crate::shared::experts::fp8::package_directory(
                    &args.native_lib, 2, tensors.format()));
                match pushed {
                    Some(ranks) => {
                        let mut ranks = ranks.into_iter();
                        let payloads = [ranks.next().context("Qwen native rank zero missing")?.fp8()?,
                            ranks.next().context("Qwen native rank one missing")?.fp8()?];
                        ensure!(ranks.next().is_none(), "Qwen extra native rank");
                        Fp8MoeTp2::pushed_pair(pair_devices, tensors, &directory, layers.clone(), rows, budgets, payloads)?
                    }
                    None => Fp8MoeTp2::load_pair(pair_devices, tensors, &directory, layers.clone(), rows, budgets)?,
                }.map(|rank| Box::new(rank) as Box<dyn RtxExpertLayer>)
            };
            let ranks = [0, 1].map(|rank| crate::shared::peer_split::RankDevice {
                device: devices[rank].id, stream: streams[rank] });
            Some(engine::LocalRouted::Tp2(RefCell::new(rtx::owner_tp2::OwnerTp2::new(&self.library,
                ranks, pair, self.cfg.hidden, self.cfg.topk, rows, decode_rows,
                catalog.exl3().is_some(), "qwen4")?)))
        };
        let mtp = if let Some(serial) = serial {
            let package = whole_package(args, catalog)?;
            let draft_weight = catalog.exl3().context("Qwen EXL3 draft headers")?
                .residency(cuteafd_loader::V41Exl3Layer::Dspark(0), 1, 0)?.device_arena_layout()?.1;
            let workspace = Exl3Tp2::whole_workspace_bytes(&package, rows,
                cuteafd_core::ExpertGeometry::QWEN4, RtxSelectionPolicy::CanonicalDecode)?;
            let weights = rtx::exl3::Exl3Tp2Weights::draft(devices[0], catalog, &package, 0,
                rows, draft_weight + workspace, None)?;
            // SAFETY: the target binding above and this draft use the same owner stream.
            let backend = unsafe { weights.execution_serial(serial, streams[0])? };
            use cuteafd_loader::plan::family::Family;
            Some(engine::MtpExperts::Whole(rtx::pair::Whole::with_combine(&self.library,
                devices[0].id, Box::new(backend), self.cfg.hidden, rows,
                cuteafd_loader::plan::families::qwen::QWEN4.whole_expert_combine())?))
        } else if admitted.draft_budget > 0 {
            Some(devices[0].run(|| self.local_mtp_experts(args, self.cfg.layers, streams[0], admitted.draft_budget))?)
        } else { None };
        let remote = admitted.placement.layers.iter().enumerate().filter_map(|(layer, assignment)|
            (assignment.experts == cuteafd_loader::placement::ExpertHome::Spark).then_some(layer)).collect::<Vec<_>>();
        let mut transport = Vec::new();
        if !remote.is_empty() {
            let peers = parse_peers(args)?;
            let working = cuteafd_loader::placement::SparkWorkingSet { rtx_layers: layers.clone(), spark_layers: remote,
                spark_ranks: peers.len(), prefill_lanes: 1 };
            let view = cuteafd_loader::plan::checkpoint::CheckpointView::select(source,
                cuteafd_loader::plan::checkpoint::CoreView::Original)?;
            crate::shared::placement::SparkAdmission::plan_view(&view, cuteafd_core::ExpertGeometry::QWEN4,
                Some(catalog), &working, peers.len(), super::admission::spark_model(
                    cuteafd_loader::plan::spark_executions::SparkBackend::for_catalog(catalog)?,
                    args.prefill_wave_rows(), args.resolved_prefill()?.waves,
                    decode_rows, self.spark_bf16())?, None)?.select(&peers)?;
            let link = devices[0].run(|| self.spark_link(args, &peers))?;
            transport.push(RefCell::new(link));
        }
        Ok(engine::HybridExperts { local, local_layers: layers, transport, mtp, terminal: None })
    }

    /// Qwen4 MoE resident ranks: each coordinator GPU's target prefix and, with MTP, its
    /// MTP shard, delivered by the shared coordinator push (mounted outside a SparkNest
    /// namespace), bound to the linked role table by static rank geometry, and served by
    /// the shared whole or TP2 RTX owner (for both target layers and the MTP draft layer).
    fn load_moe<'a>(&'a self, sources: &std::sync::Arc<ExpertSources>, args: &EngineArgs, devices: &[Device<'a>],
        streams: &[*mut std::ffi::c_void], programs: &[&'a Programs<'a>], admitted: &ExpertAdmission)
        -> Result<engine::HybridExperts<'a>> {
        let layers = match (&admitted.moe_layers, &admitted.candidate) {
            (Some(layers), _) => layers.clone(),
            (None, Some(candidate)) => candidate.layers.clone(),
            (None, None) => anyhow::bail!("Qwen4 MoE expert prefix was not admitted"),
        };
        admitted.validate_layers(&layers)?;
        let gpus = devices.len();
        ensure!((1..=2).contains(&gpus) && streams.len() == gpus && programs.len() == gpus,
            "Qwen4 MoE device, stream and program owners differ");
        let remote = admitted.placement.layers.iter().enumerate().filter_map(|(layer, assignment)|
            (assignment.experts == cuteafd_loader::placement::ExpertHome::Spark).then_some(layer)).collect::<Vec<_>>();
        let mtp = admitted.draft_budget > 0;
        let plan = plan_moe_coordinator_sets(&self.cfg, &layers, &remote, gpus, mtp)?;
        let decode_rows = args.resolved_decode_rows_for(self.cfg.family_id(), args.slots as u64)?;
        let prefill = args.resolved_prefill_for(self.cfg.architecture)?;
        // One statically selected capacity per rank: no live row count enters program selection.
        let rows = usize::try_from(prefill.unit_rows)?.max(decode_rows);
        let source = args.experts_snapshot.as_deref().unwrap_or(&args.snapshot);
        let mut pushed = if plan.has_local_sets() {
            let policy = PushPolicy::for_snapshot(source)?;
            let experts = CoordinatorExperts::Qwen4Moe { sources: sources.clone(), world: gpus, target: plan.target, mtp };
            match policy.plan(|| CoordinatorPush::prepare_alone(source, None, gpus, Some(experts)))? {
                Some(push) => {
                    let (pushed, ()) = push.receive_sets_with::<rtx::push::NoDense, _>(devices.to_vec(), None, 0, None, || ());
                    policy.committed(pushed).context("Qwen4 MoE routed expert push")?
                }
                None => None,
            }
        } else { None };
        let mut ranks = Vec::with_capacity(gpus);
        for (rank, sets) in plan.plans.iter().enumerate() {
            let (device, linked) = (devices[rank], programs[rank]);
            let resident = match pushed.as_mut() {
                Some(pushed) => {
                    let delivered = std::mem::take(pushed.get_mut(rank).context("Qwen4 MoE pushed rank missing")?);
                    ensure!(delivered.len() == sets.len(), "Qwen4 MoE pushed sets differ from the plans");
                    // Each rank generates its first_unit lookups from its own verified unit map.
                    let mut window = device.run(|| HostAllocation::new(device.library, LOOKUP_BYTES,
                        Tag::staging("qwen4moe/push/first_unit")))?;
                    sets.iter().zip(delivered).map(|(set_plan, set)| ResidentExperts::adopt(set.qwen4moe()?,
                        &mut window, set_plan, Registry::Linked, linked, rows)).collect::<Result<Vec<_>>>()?
                }
                None => sets.iter().map(|set_plan| ResidentExperts::mount(device, sources, set_plan, Registry::Linked,
                    linked, rows)).collect::<Result<Vec<_>>>()?,
            };
            ranks.push(resident);
        }
        let mut targets = Vec::with_capacity(gpus);
        let mut drafts = Vec::with_capacity(gpus);
        for mut sets in ranks {
            if mtp { drafts.push(Qwen4MoeRank::new(sets.pop().context("Qwen4 MoE MTP set missing")?)?); }
            if plan.target > 0 { targets.push(Qwen4MoeRank::new(sets.pop().context("Qwen4 MoE target set missing")?)?); }
            ensure!(sets.is_empty(), "unexpected Qwen4 MoE expert set");
        }
        use cuteafd_loader::plan::family::Family;
        let combine = cuteafd_loader::plan::families::qwen4_moe::QWEN4_MOE.whole_expert_combine();
        let rank_devices = || [0, 1].map(|rank| crate::shared::peer_split::RankDevice {
            device: devices[rank].id, stream: streams[rank] });
        let local = match (plan.target_mode, <[_; 2]>::try_from(targets)) {
            (MoeOwnerMode::Tp2, Ok(pair)) => {
                let pair = pair.map(|rank| Box::new(rank) as Box<dyn RtxExpertLayer + 'a>);
                Some(engine::LocalRouted::Tp2(RefCell::new(rtx::owner_tp2::OwnerTp2::new(&self.library,
                    rank_devices(), pair, self.cfg.hidden, self.cfg.topk, rows, decode_rows, false, "qwen4moe")?)))
            }
            (MoeOwnerMode::Whole, Err(mut whole)) => Some(engine::LocalRouted::Whole(rtx::pair::Whole::with_combine(
                &self.library, devices[0].id, Box::new(whole.pop().context("Qwen4 MoE whole target missing")?),
                self.cfg.hidden, rows, combine)?)),
            (MoeOwnerMode::None, Err(empty)) if empty.is_empty() => None,
            _ => anyhow::bail!("Qwen4 MoE target rank count differs from coordinator plan"),
        };
        let mtp = match (plan.draft_mode, <[_; 2]>::try_from(drafts)) {
            (MoeOwnerMode::Tp2, Ok(pair)) => {
                let pair = pair.map(|rank| Box::new(rank) as Box<dyn RtxExpertLayer + 'a>);
                Some(engine::MtpExperts::Tp2(RefCell::new(rtx::owner_tp2::OwnerTp2::new(&self.library,
                    rank_devices(), pair, self.cfg.hidden, self.cfg.topk, rows, decode_rows, false, "qwen4moe-mtp")?)))
            }
            (MoeOwnerMode::Whole, Err(mut whole)) => Some(engine::MtpExperts::Whole(rtx::pair::Whole::with_combine(
                &self.library, devices[0].id, Box::new(whole.pop().context("Qwen4 MoE whole MTP missing")?),
                self.cfg.hidden, rows, combine)?)),
            (MoeOwnerMode::None, Err(empty)) if empty.is_empty() => None,
            _ => anyhow::bail!("Qwen4 MoE MTP rank count differs from coordinator plan"),
        };
        let mut transport = Vec::new();
        if !remote.is_empty() {
            let peers = parse_peers(args)?;
            let sessions = admitted
                .spark_sessions
                .as_ref()
                .context("Qwen4 MoE remote Spark admission requires probed worker session IDs")?;
            ensure!(
                sessions.len() == peers.len(),
                "Qwen4 MoE probed Spark session count ({}) differs from peer count ({})",
                sessions.len(),
                peers.len()
            );
            let working = cuteafd_loader::placement::SparkWorkingSet { rtx_layers: layers.clone(), spark_layers: remote,
                spark_ranks: peers.len(), prefill_lanes: 1 };
            let view = cuteafd_loader::plan::checkpoint::CheckpointView::select(source,
                cuteafd_loader::plan::checkpoint::CoreView::Original)?;
            // Each rank loads its own unit-major arena (pushed on SparkNest, else mounted);
            // admission binds the probed worker session_ids and reconciles every rank's
            // reported arena bytes and sealed unit-map slices before any link connects.
            crate::shared::placement::SparkAdmission::plan_qwen4moe(&view, &self.cfg, &working, peers.len(),
                super::admission::moe_spark_model(rows, prefill.waves,
                    decode_rows)?)?
                .with_expected_worker_sessions(sessions.clone())?
                .select(&peers)?;
            transport.push(RefCell::new(devices[0].run(|| self.spark_link(args, &peers))?));
        }
        Ok(engine::HybridExperts { local, local_layers: layers, transport, mtp, terminal: None })
    }

    fn spark_link<'a>(&'a self, args: &EngineArgs, peers: &[std::net::SocketAddr])
        -> Result<crate::shared::spark_intake::SparkLink<'a>> {
        let shape = args.prefill_shape_for(self.cfg.architecture)?;
        let wave_rows = args.prefill_wave_rows_for(self.cfg.architecture);
        let mut link = crate::shared::spark_intake::SparkLink::new_waves(&self.library,
            cuteafd_transport::expert::SparkWorld::canonical(peers.len())?, peers,
            u32::try_from(wave_rows)?, cuteafd_transport::TcpTransportConfig {
                timing: cuteafd_transport::protocol_v2_timing_from_env(), timeout: std::time::Duration::from_secs(120),
                max_frame_bytes: 64 << 20 }, self.cfg.hidden * 2, shape.map_or(1, |shape| shape.waves as usize),
            u32::try_from(rows_for_link(args, shape))?)?;
        link.enable_terminal_ownership(self.library.clone())?;
        link.bootstrap(&engine::spark_session_shape(&self.cfg, wave_rows,
            self.spark_bf16())?)?;
        Ok(link)
    }
}

fn parse_peers(args: &EngineArgs) -> Result<Vec<std::net::SocketAddr>> {
    Ok(args.peers.as_deref().context("Qwen remote layer without Spark peers")?.split(',')
        .map(str::parse).collect::<std::result::Result<Vec<std::net::SocketAddr>, _>>()?)
}

fn rows_for_link(args: &EngineArgs, shape: Option<cuteafd_loader::serving_capacity::PrefillShape>) -> usize {
    shape.map_or(args.prefill_rows, |shape| shape.unit_rows as usize).max(engine::DECODE_ROWS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader::families::qwen4::Qwen4Config;

    fn moe_config() -> Result<Qwen4Config> {
        let hf = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))?;
        Qwen4Config::from_moe_hf(&hf)
    }

    #[test]
    fn tp2_mtp_coordinator_plan_partitions_layer_40_across_both_ranks() -> Result<()> {
        let cfg = moe_config()?;
        let target: Vec<usize> = (0..14).collect();
        let remote: Vec<usize> = (14..40).collect();

        // 2 RTX with onboarded target prefix + TP2 MTP.
        let both = plan_moe_coordinator_sets(&cfg, &target, &remote, 2, true)?;
        assert_eq!((both.target_mode, both.draft_mode), (MoeOwnerMode::Tp2, MoeOwnerMode::Tp2));
        assert!(both.has_local_sets());
        assert_eq!(both.plans.len(), 2);
        let mut mtp_units = 0;
        let mut mtp_fingerprints = Vec::new();
        for (rank, sets) in both.plans.iter().enumerate() {
            assert_eq!(sets.len(), 2, "rank {rank}: target + MTP sets");
            assert_eq!(sets[0].layers.len(), 14);
            assert_eq!(sets[1].layers.len(), 1);
            let mtp_map = sets[1].layers[0].map();
            assert_eq!((mtp_map.world, mtp_map.rank, mtp_map.layer), (2, rank, 40));
            assert_eq!(mtp_map.resident_units(), 512);
            assert_eq!(sets[1].layers[0].program(), "qwen4moe_w8a8_h2048_i512_u2");
            mtp_units += mtp_map.resident_units();
            mtp_fingerprints.push(mtp_map.fingerprint());
        }
        assert_eq!(mtp_units, 1024);
        assert_ne!(mtp_fingerprints[0], mtp_fingerprints[1]);

        // 2 RTX with 0 onboarded target layers (all 40 on Sparks) + TP2 MTP on the 2 RTX ranks.
        let all_remote: Vec<usize> = (0..40).collect();
        let draft_only = plan_moe_coordinator_sets(&cfg, &[], &all_remote, 2, true)?;
        assert_eq!((draft_only.target_mode, draft_only.draft_mode), (MoeOwnerMode::None, MoeOwnerMode::Tp2));
        assert!(draft_only.has_local_sets());
        for (rank, sets) in draft_only.plans.iter().enumerate() {
            assert_eq!(sets.len(), 1);
            let mtp_map = sets[0].layers[0].map();
            assert_eq!((mtp_map.world, mtp_map.rank, mtp_map.layer), (2, rank, 40));
            assert_eq!(mtp_map.resident_units(), 512);
        }

        // 2 RTX with 0 onboarded target layers and MTP disabled skips coordinator push.
        let none = plan_moe_coordinator_sets(&cfg, &[], &all_remote, 2, false)?;
        assert_eq!((none.target_mode, none.draft_mode), (MoeOwnerMode::None, MoeOwnerMode::None));
        assert!(!none.has_local_sets());
        assert!(none.plans.iter().all(Vec::is_empty));

        // 1 RTX keeps Whole ownership for both target and MTP (u4, 1024 units).
        let whole = plan_moe_coordinator_sets(&cfg, &all_remote, &[], 1, true)?;
        assert_eq!((whole.target_mode, whole.draft_mode), (MoeOwnerMode::Whole, MoeOwnerMode::Whole));
        assert_eq!(whole.plans[0][1].layers[0].map().resident_units(), 1024);
        assert_eq!(whole.plans[0][1].layers[0].program(), "qwen4moe_w8a8_h2048_i512_u4");

        // Fail-closed on invalid GPU counts, gaps, or non-contiguous prefixes.
        assert!(plan_moe_coordinator_sets(&cfg, &target, &remote, 0, true).is_err());
        assert!(plan_moe_coordinator_sets(&cfg, &target, &remote, 3, true).is_err());
        assert!(plan_moe_coordinator_sets(&cfg, &[1, 2], &(3..40).collect::<Vec<_>>(), 2, true).is_err());
        assert!(plan_moe_coordinator_sets(&cfg, &target, &(15..40).collect::<Vec<_>>(), 2, true).is_err());
        Ok(())
    }

    #[test]
    fn qwen4_moe_bf16_owner_tp2_rows_match_shared_transport_layout() -> Result<()> {
        for rows in [1u64, 64, 128, 4096] {
            let layout = cuteafd_loader::serving_capacity::OwnerTp2Rows::with_partial(
                2048, 8, rows, false, 2,
            )?;
            assert_eq!(layout.input, rows * 2048 * 2);
            assert_eq!(layout.partial_bytes, rows * 2048 * 2);
            assert_eq!(layout.reduction_bytes, rows * 2048 * 2);
            assert!(layout.exchange_slot_bytes >= layout.bytes.max(layout.partial_bytes));
        }
        Ok(())
    }
}
