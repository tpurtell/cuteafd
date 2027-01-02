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
use cuteafd_loader_qwen4::{placement::families::qwen4::moe_experts::mount::ExpertSources, placement::families::qwen4::moe_experts::ExpertArena};
use cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::AdmittedMoeExperts;
use cuteafd_loader_placement::{placement::AttentionPlacement, OfficialV41Catalog};
use cuteafd_loader_qwen4::placement::families::qwen4::{expert_half, ExpertCandidate};
use std::{cell::RefCell, path::Path};

/// A committed group already admitted its Spark workers. Only mounted
/// startup may start workers or open routed weights here.
pub(super) enum Fitq2Source<'d> {
    Mount(Option<super::fitq2_startup::Fitq2SparkAdmissionPlan>),
    Committed(Option<[rtx::exl3::Exl3Tp2Weights<'d>; 2]>),
}

/// One rank's first_unit lookup (i16 per expert), generated beside each delivered arena.
const LOOKUP_BYTES: usize = 256 * std::mem::size_of::<i16>();

pub(super) fn backend_budget(candidate: &ExpertCandidate, rank: usize) -> Result<usize> {
    usize::try_from(*candidate.backend_bytes.get(rank).context("Qwen expert backend owner missing")?)
        .context("Qwen backend budget overflow")
}

pub(super) fn push_plan(_catalog: &OfficialV41Catalog, layers: &[usize], gpus: usize, attention: AttentionPlacement,
    moe: bool, _rows: usize, _args: &EngineArgs, candidate: Option<&ExpertCandidate>) -> Result<Option<CoordinatorExperts>> {
    if layers.is_empty() { return Ok(None); }
    let budgets = (0..gpus).map(|rank| candidate.map_or(Ok(usize::MAX),
        |candidate| backend_budget(candidate, rank))).collect::<Result<Vec<_>>>()?;
    Ok(Some(if gpus == 2 && attention == AttentionPlacement::Heads && !moe {
        CoordinatorExperts::Whole { owners: budgets.into_iter().enumerate().map(|(gpu, budget)| WholeOwner { rank: gpu,
            selections: layers.iter().map(|&layer| ExpertLayer::BackboneTp2 { layer, rank: expert_half(attention, gpu) }).collect(),
            budget }).collect() }
    } else if gpus == 2 { CoordinatorExperts::Tp2 { layers: layers.to_vec(), budgets } }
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

/// Exported decode/verify capacities of the Qwen4 MoE routed program, below its prefill
/// capacities (`QWEN4MOE_ROUTED_CAPACITIES` in `python/tools/aot/export_b12x_dsv4_aot.py`).
const MOE_DECODE_CAPACITIES: [usize; 2] = [64, 128];

/// Static per-rank Qwen4 MoE routed-expert binding capacities, ascending. The last (the
/// slot's) serves prefill units at `max(prefill_unit_rows, decode_rows)`; when an exported
/// decode capacity below it covers every decode/verify width (`1..=decode_rows`), the
/// narrowest such program is bound first and serves the decode phase. Each phase runs one
/// static program, so live batch row count never selects an expert program or capacity.
pub(super) fn moe_expert_bind_capacities(prefill_unit_rows: usize, decode_rows: usize) -> Vec<usize> {
    let prefill = prefill_unit_rows.max(decode_rows);
    let decode = MOE_DECODE_CAPACITIES.into_iter().find(|&capacity| capacity >= decode_rows && capacity < prefill);
    decode.into_iter().chain([prefill]).collect()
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

    /// Number of coordinator ranks participating in a push group: every GPU
    /// when target layers are resident on RTX, else only rank 0 for Whole MTP.
    fn push_world(&self) -> usize {
        if self.target > 0 {
            self.plans.len()
        } else if self.draft_mode != MoeOwnerMode::None {
            1
        } else {
            0
        }
    }
}

fn plan_moe_coordinator_sets(
    cfg: &cuteafd_loader_qwen4::families::qwen4::Qwen4Config,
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
        .map(|rank| ExpertArena::coordinator_assigned(cfg, gpus, rank, 0..target, mtp))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let target_mode = match (target > 0, gpus) {
        (false, _) => MoeOwnerMode::None,
        (true, 1) => MoeOwnerMode::Whole,
        (true, 2) => MoeOwnerMode::Tp2,
        _ => unreachable!(),
    };
    // Native layer-40 MTP always stays Whole on coordinator rank 0 across both
    // 1-RTX and 2-RTX (never TP2, never on rank 1).
    let draft_mode = if mtp { MoeOwnerMode::Whole } else { MoeOwnerMode::None };
    Ok(MoeCoordinatorPlan { target, plans, target_mode, draft_mode })
}

/// Fail-closed pre-mount/push admission verifier for Qwen4 MoE coordinator routed sets.
/// Validates the shared `QWEN4_MOE` executor gate, `draft::require_home`, typed
/// `Placement::draft_experts`, arena bytes, phase/lifetime, unit-map fingerprints,
/// slot workspace budgets, and rank-0-only Whole MTP residency before any allocation.
fn validate_moe_coordinator_admission(
    cfg: &cuteafd_loader_qwen4::families::qwen4::Qwen4Config,
    plan: &MoeCoordinatorPlan,
    placement: &cuteafd_loader_placement::placement::Placement,
    admitted: &AdmittedMoeExperts,
    rows: usize,
) -> Result<()> {
    use cuteafd_loader_placement::{placement::executor_modes::QWEN4_MOE, placement::planner::Lifetime, placement::planner::Phase, placement::ExpertHome as ExecExpertHome, placement::FfnMode, placement::LayerMode, placement::MovableId};
    QWEN4_MOE.check(placement)?;
    let gpus = plan.plans.len();
    ensure!(
        admitted.rtx == gpus && (1..=2).contains(&gpus),
        "Qwen4 MoE admitted coordinator count ({}) differs from active devices ({gpus})",
        admitted.rtx
    );
    ensure!(
        plan.draft_mode != MoeOwnerMode::Tp2,
        "Qwen4 MoE native MTP must run Whole on rank 0; TP2 MTP is disallowed"
    );
    let expected_target_ranks = if plan.target > 0 { gpus } else { 0 };
    ensure!(
        admitted.target.len() == expected_target_ranks,
        "Qwen4 MoE admitted target set count ({}) differs from coordinator plan ({expected_target_ranks})",
        admitted.target.len()
    );
    for (rank, sets) in plan.plans.iter().enumerate() {
        let target_arenas: Vec<_> = sets.iter().filter(|a| !a.is_mtp()).collect();
        let mtp_arenas: Vec<_> = sets.iter().filter(|a| a.is_mtp()).collect();
        if plan.target > 0 {
            ensure!(target_arenas.len() == 1, "Qwen4 MoE rank {rank} expected 1 target arena");
            let arena = target_arenas[0];
            let budget = admitted.target.get(rank).context("Qwen4 MoE admitted target rank missing")?;
            ensure!(
                budget.rank == rank
                    && budget.arena_id == arena.layout.id()
                    && budget.arena_bytes == arena.layout.bytes() as u64
                    && budget.lifetime == Lifetime::RESIDENT
                    && budget.layers == arena.layer_ids()
                    && budget.unit_map_fingerprints == arena.unit_map_fingerprints()
                    && budget.slot_rows >= rows
                    && budget.slot_scratch_bytes > 0
                    && budget.slot_out_bytes >= (rows * cfg.hidden * 2) as u64
                    && budget.slot_wire_route_bytes > 0
                    && budget.load_staging_bytes > 0,
                "Qwen4 MoE target admission mismatch on rank {rank} ({})",
                arena.layout.id()
            );
        } else {
            ensure!(target_arenas.is_empty(), "Qwen4 MoE rank {rank} carries unexpected target arena");
        }
        if rank > 0 {
            ensure!(
                mtp_arenas.is_empty(),
                "Qwen4 MoE rank {rank} must never carry an MTP expert arena"
            );
        }
    }

    let draft_life = Lifetime { first: Phase::DraftLoad, last: Phase::Growth };
    let has_drafter_movable = placement.movables.iter().any(|&(id, _)| id == MovableId::Drafter);
    match plan.draft_mode {
        MoeOwnerMode::None => {
            ensure!(
                admitted.mtp.is_none() && placement.draft_experts.is_none() && !has_drafter_movable,
                "Qwen4 MoE MTP is disabled but admitted placement carries a draft expert owner"
            );
            ensure!(
                plan.plans.iter().flatten().all(|a| !a.is_mtp()),
                "Qwen4 MoE MTP is disabled but coordinator plan includes an MTP arena"
            );
        }
        MoeOwnerMode::Whole => {
            ensure!(
                cuteafd_loader_plan::placement::draft::require_home(placement, "qwen4_moe", &[0])? == Some(0),
                "Qwen4 MoE MTP enabled without Drafter movable on rank 0"
            );
            let draft_placement = placement
                .draft_experts
                .as_ref()
                .context("Qwen4 MoE MTP enabled without Placement::draft_experts")?;
            let budget = admitted
                .mtp
                .as_ref()
                .context("Qwen4 MoE MTP enabled without admitted MTP expert budget")?;
            let mtp_arenas: Vec<_> = plan.plans[0].iter().filter(|a| a.is_mtp()).collect();
            ensure!(mtp_arenas.len() == 1, "Qwen4 MoE rank 0 expected exactly 1 Whole MTP arena");
            let arena = mtp_arenas[0];
            ensure!(
                arena.layout.id() == "qwen4moe:fp8.mtp.rtx.tp1.rank0"
                    && arena.layer_ids() == [cfg.layers],
                "Qwen4 MoE MTP arena {} must be Whole tp1 rank 0 layer {}",
                arena.layout.id(),
                cfg.layers
            );
            ensure!(
                draft_placement.mode == LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner }
                    && draft_placement.experts == ExecExpertHome::RtxWhole { gpu: 0 }
                    && draft_placement.layers == arena.layer_ids()
                    && draft_placement.arena_bytes == arena.layout.bytes() as u64
                    && draft_placement.unit_map_fingerprints == arena.unit_map_fingerprints(),
                "Qwen4 MoE Placement::draft_experts differs from rank-0 Whole MTP arena"
            );
            ensure!(
                budget.rank == 0
                    && budget.arena_id == arena.layout.id()
                    && budget.arena_bytes == arena.layout.bytes() as u64
                    && budget.lifetime == draft_life
                    && budget.layers == arena.layer_ids()
                    && budget.unit_map_fingerprints == arena.unit_map_fingerprints()
                    && budget.slot_rows >= rows
                    && budget.slot_scratch_bytes > 0
                    && budget.slot_out_bytes >= (rows * cfg.hidden * 2) as u64
                    && budget.slot_wire_route_bytes > 0
                    && budget.load_staging_bytes > 0,
                "Qwen4 MoE admitted MTP budget differs from rank-0 Whole MTP arena"
            );
        }
        MoeOwnerMode::Tp2 => unreachable!(),
    }
    Ok(())
}

/// Routed EXL3 capacity modules preloaded inside `PreWeight` so their CUDA
/// driver code residency is captured in the pre-weight sample with zero late
/// module loads during weight mounting.
#[derive(Default)]
pub(super) struct PreloadedExl3<'a> {
    pub(super) ranks: Vec<Option<Vec<crate::shared::experts::exl3::execution::Exl3Modules<'a>>>>,
    pub(super) mtp: Option<Vec<crate::shared::experts::exl3::execution::Exl3Modules<'a>>>,
}

impl Opened {
    pub(super) fn load_hybrid<'a>(&'a self, args: &EngineArgs, devices: &[Device<'a>],
        streams: &[*mut std::ffi::c_void], programs: &[&'a Programs<'a>], admitted: &ExpertAdmission)
        -> Result<engine::HybridExperts<'a>> {
        let mut engram_outcome = crate::shared::remote_arena_session::SparkEngramAttachOutcome::Inactive;
        self.load_hybrid_with_engram(args, devices, streams, programs, admitted, None, &mut engram_outcome)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_hybrid_with_engram<'a>(&'a self, args: &EngineArgs, devices: &[Device<'a>],
        streams: &[*mut std::ffi::c_void], programs: &[&'a Programs<'a>], admitted: &ExpertAdmission,
        engram_plan: Option<&mut super::engram::RuntimeEngramPlan>,
        engram_outcome: &mut crate::shared::remote_arena_session::SparkEngramAttachOutcome)
        -> Result<engine::HybridExperts<'a>> {
        self.load_hybrid_with_engram_and_modules(
            args, devices, streams, programs, admitted, engram_plan, engram_outcome, PreloadedExl3::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_hybrid_with_engram_and_modules<'a>(&'a self, args: &EngineArgs, devices: &[Device<'a>],
        streams: &[*mut std::ffi::c_void], programs: &[&'a Programs<'a>], admitted: &ExpertAdmission,
        mut engram_plan: Option<&mut super::engram::RuntimeEngramPlan>,
        engram_outcome: &mut crate::shared::remote_arena_session::SparkEngramAttachOutcome,
        mut preloaded: PreloadedExl3<'a>)
        -> Result<engine::HybridExperts<'a>> {
        *engram_outcome = crate::shared::remote_arena_session::SparkEngramAttachOutcome::Inactive;
        if let Some(sources) = &self.moe {
            return self.load_moe(sources, args, devices, streams, programs, admitted, engram_plan, engram_outcome);
        }
        let catalog = self.experts.as_ref().context("Qwen routed expert catalog missing")?;
        let candidate = admitted.candidate.as_ref().context("Qwen expert prefix was not admitted")?;
        let layers = candidate.layers.clone();
        let attention = admitted.placement.attention_placement;
        admitted.validate_layers(&layers)?;
        // Qwen4 MoE MC quants (#610) run the same shared EXL3 executor as Flash Next, over
        // the exl3-qwen4moe packages: BF16 token rows in (no FP8 wire), one static bind
        // capacity per rank, and a FITQ checkpoint's int8 prefill exports by default whenever its
        // package ships them (t4/q4k6, `rtx_onboard::exl3_routed_prefill`).
        let moe = self.cfg.architecture == super::Qwen4Architecture::Moe;
        ensure!(!moe || catalog.exl3().is_some(), "Qwen4 MoE expert catalogs are MC EXL3 only");
        let geometry = if moe { cuteafd_core::ExpertGeometry::QWEN4_MOE } else { cuteafd_core::ExpertGeometry::QWEN4 };
        let (decode_rows, rows) = if moe {
            let decode_rows = args.resolved_decode_rows_for(self.cfg.family_id(), args.slots as u64)?;
            let prefill = args.resolved_prefill_for(self.cfg.architecture)?;
            (decode_rows, usize::try_from(prefill.unit_rows)?.max(decode_rows))
        } else {
            let decode_rows = args.resolved_decode_rows(args.slots as u64)?;
            (decode_rows, args.prefill_wave_rows().max(decode_rows))
        };
        let prefill = match catalog.exl3() {
            Some(_) if moe => cuteafd_loader_placement::placement::rtx_onboard::exl3_routed_prefill(catalog,
                Some(&args.manifest), devices.len(), args.fitq_prefill)?.into(),
            _ => crate::shared::experts::exl3::execution::Exl3Prefill::A16,
        };
        let log_prefill = |package: &Path| {
            tracing::info!(requested = %args.fitq_prefill, resolved = ?prefill,
                package = %package.display(), "Qwen4 MoE RTX routed prefill");
        };
        let whole_package = |args: &EngineArgs, catalog: &OfficialV41Catalog| if moe {
            cuteafd_loader_placement::placement::rtx_onboard::exl3_rank_package(catalog, Some(&args.manifest), 1)
        } else { whole_package(args, catalog) };
        // MC native MTP (#615): the admitted whole owner on rank 0 exactly when --mtp asks for it.
        ensure!(!moe || (admitted.draft_budget > 0) == (args.mtp > 0),
            "Qwen4 MoE MC MTP admission ({} B) disagrees with --mtp {}", admitted.draft_budget, args.mtp);
        let gpus = devices.len();
        ensure!((1..=2).contains(&gpus) && streams.len() == gpus, "Qwen hybrid device/stream owners differ");
        let source = args.experts_snapshot.as_deref().unwrap_or(&args.snapshot);
        let policy = PushPolicy::for_snapshot(source)?;
        // The expert source can differ from the planned snapshot. Check before the
        // empty-prefix shortcut as the whole draft is always resident on rank zero.
        if moe && admitted.draft_budget > 0 {
            use cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::MountMode;
            match policy {
                PushPolicy::Required => MountMode::PushGroup,
                PushPolicy::Mount => MountMode::DirectMount,
            }.check_exl3_mtp()?;
        }
        let pushed = if let Some(experts) = push_plan(catalog, &layers, gpus, attention, moe, rows, args, Some(candidate))? {
            match policy.plan(|| CoordinatorPush::prepare_alone(source, Some(catalog), gpus, Some(experts)))? {
                Some(push) => {
                    let (pushed, ()) = push.receive_with::<rtx::push::NoOperands, _>(devices.to_vec(), Some(catalog), 0, None, || ());
                    policy.committed(pushed).context("Qwen admitted routed expert push")?
                }
                None => None,
            }
        } else { None };
        let serial = if !moe && gpus == 1 && catalog.exl3().is_some() && admitted.draft_budget > 0 {
            let package = whole_package(args, catalog)?;
            let directories = cuteafd_core::Exl3RowPolicy::for_geometry(cuteafd_core::ExpertGeometry::QWEN4)
                .capacities(rows)?.into_iter().map(|capacity| package.join(format!("m{capacity}"))).collect::<Vec<_>>();
            Some(devices[0].run(|| crate::shared::experts::exl3::execution::Exl3Workspace::serial(
                &self.library, &directories, Exl3Tp2::input_format_for(cuteafd_core::ExpertGeometry::QWEN4),
                crate::shared::experts::exl3::execution::Exl3Epilogue::Sum,
                streams[0], rows * self.cfg.hidden * 4))?)
        } else { None };
        let remote = admitted.placement.layers.iter().enumerate().filter_map(|(layer, assignment)|
            (assignment.experts == cuteafd_loader_placement::placement::ExpertHome::Spark).then_some(layer)).collect::<Vec<_>>();
        let local = if layers.is_empty() {
            drop(preloaded.ranks);
            if gpus == 2 && attention == AttentionPlacement::Heads {
                let ranks = [0, 1].map(|rank| crate::shared::peer_split::RankDevice {
                    device: devices[rank].id, stream: streams[rank] });
                Some(engine::LocalRouted::Heads(engine::HeadSplit::sparks_only(
                    &self.library, ranks, self.cfg.hidden, rows, decode_rows, 1,
                )?))
            } else {
                None
            }
        } else if gpus == 1 {
            let package = whole_package(args, catalog)?;
            if moe { log_prefill(&package); }
            let budget = backend_budget(candidate, 0)?;
            let backend: Box<dyn RtxExpertLayer + 'a> = if catalog.exl3().is_some() {
                let weights = match pushed {
                    Some(mut ranks) => Exl3Tp2::pushed_whole_weights_with_prefill(devices[0], catalog, &package,
                        layers.clone(), rows, budget, RtxSelectionPolicy::CanonicalDecode, prefill,
                        ranks.pop().context("Qwen whole pushed rank missing")?.exl3()?)?,
                    None => Exl3Tp2::load_whole_weights_with_prefill(devices[0], catalog, &package, layers.clone(),
                        rows, budget, RtxSelectionPolicy::CanonicalDecode, prefill)?,
                };
                let preloaded_rank = preloaded.ranks.get_mut(0).and_then(Option::take).map(|modules| {
                    Exl3Tp2::select_preloaded_modules(
                        modules, &package, rows, geometry, RtxSelectionPolicy::CanonicalDecode, prefill,
                    )
                }).transpose()?;
                Box::new(match &serial {
                    // SAFETY: both family bindings enqueue only on owner zero's stream;
                    // neither target nor MTP graphs can overlap that stream.
                    Some(arena) => unsafe { weights.execution_serial(arena.clone(), streams[0])? },
                    None => weights.execution_with_modules(preloaded_rank)?,
                })
            } else {
                let tensors = catalog.fp8().context("Qwen native whole headers")?;
                Box::new(match pushed {
                    Some(mut ranks) => rtx::whole::Whole::from_pushed(devices[0], tensors, &package,
                        layers.clone(), rows, budget, ranks.pop().context("Qwen whole native pushed rank missing")?.fp8()?)?,
                    None => rtx::whole::Whole::load(devices[0], tensors, &package, layers.clone(), rows, budget)?,
                })
            };
            use cuteafd_loader_plan::plan::family::Family;
            let combine = if moe { cuteafd_loader_qwen4::plan::families::qwen4_moe::QWEN4_MOE.whole_expert_combine() }
                else { cuteafd_loader_qwen4::plan::families::qwen::QWEN4.whole_expert_combine() };
            Some(engine::LocalRouted::Whole(rtx::pair::Whole::with_combine(&self.library, devices[0].id, backend,
                self.cfg.hidden, rows, combine)?))
        } else {
            // Each half loads on the GPU that holds it, so everything up to `pair` is in half order.
            // Qwen4 MoE splits I512 evenly (256/256), keeping natural rank order [0, 1].
            let holders = if moe { [0, 1] } else { [0, 1].map(|half| expert_half(attention, half)) };
            let pair_devices = holders.map(|gpu| devices[gpu]);
            let budgets = [backend_budget(candidate, holders[0])?, backend_budget(candidate, holders[1])?];
            let pushed = pushed.map(|mut ranks| { if holders[0] == 1 && ranks.len() == 2 { ranks.swap(0, 1); } ranks });
            let pair: [Box<dyn RtxExpertLayer + 'a>; 2] = if catalog.exl3().is_some() {
                // Qwen4 MoE halves I512 evenly: both ranks bind the one rtx-tp2 package.
                let packages = if moe {
                    let package = cuteafd_loader_placement::placement::rtx_onboard::exl3_rank_package(catalog,
                        Some(&args.manifest), 2)?;
                    log_prefill(&package);
                    [package.clone(), package]
                } else { cuteafd_loader_qwen4::placement::families::qwen4::dual_packages(catalog, &args.native_lib)? };
                let owners = match pushed {
                    Some(ranks) => {
                        let mut ranks = ranks.into_iter();
                        let payloads = [ranks.next().context("Qwen TP2 rank zero missing")?.exl3()?,
                            ranks.next().context("Qwen TP2 rank one missing")?.exl3()?];
                        ensure!(ranks.next().is_none(), "Qwen extra TP2 rank");
                        Exl3Tp2::pushed_pair_weights(pair_devices, catalog, geometry,
                            packages.each_ref().map(|path| path.as_path()), layers.clone(), rows, budgets,
                            RtxSelectionPolicy::CanonicalDecode, prefill, payloads)?
                    }
                    None => Exl3Tp2::load_pair_weights(pair_devices, catalog, geometry,
                        packages.each_ref().map(|path| path.as_path()), layers.clone(), rows, budgets,
                        RtxSelectionPolicy::CanonicalDecode, prefill)?,
                };
                let m0 = preloaded.ranks.get_mut(holders[0]).and_then(Option::take).map(|modules| {
                    Exl3Tp2::select_preloaded_modules(
                        modules, &packages[0], rows, geometry, RtxSelectionPolicy::CanonicalDecode, prefill,
                    )
                }).transpose()?;
                let m1 = preloaded.ranks.get_mut(holders[1]).and_then(Option::take).map(|modules| {
                    Exl3Tp2::select_preloaded_modules(
                        modules, &packages[1], rows, geometry, RtxSelectionPolicy::CanonicalDecode, prefill,
                    )
                }).transpose()?;
                [Box::new(owners[0].execution_with_modules(m0)?), Box::new(owners[1].execution_with_modules(m1)?)]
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
            let [first, second] = pair;
            let pair = if holders[0] == 0 { [first, second] } else { [second, first] };
            let ranks = [0, 1].map(|rank| crate::shared::peer_split::RankDevice {
                device: devices[rank].id, stream: streams[rank] });
            if attention == AttentionPlacement::Heads {
                let lanes = if moe { 1 } else { args.prefill_shape()?.map_or(1, |shape| shape.waves as usize) };
                let copy_streams = engine::head_split_needs_copy_streams(moe, remote.is_empty());
                Some(engine::LocalRouted::Heads(engine::HeadSplit::new_with_copy_streams(
                    &self.library, ranks, pair, self.cfg.hidden, self.cfg.topk, rows, decode_rows, lanes, copy_streams,
                )?))
            } else { Some(engine::LocalRouted::Tp2(RefCell::new(rtx::owner_tp2::OwnerTp2::new(&self.library,
                ranks, pair, self.cfg.hidden, self.cfg.topk, rows, decode_rows,
                catalog.exl3().is_some() && !geometry.exl3_bf16_input(), if moe { "qwen4moe" } else { "qwen4" })?))) }
        };
        let mtp = if moe && admitted.draft_budget > 0 {
            // The MTP layer's EXL3 experts (draft stage 0) run whole on rank 0 at every topology,
            // as the FP8 MTP set does: their own arena and A16 workspace over the full-width
            // rtx-tp1 exports, on the owner-zero stream the engine runs MTP on.
            let package = whole_package(args, catalog)?;
            let weights = rtx::exl3::Exl3Tp2Weights::draft(devices[0], catalog, &package, 0, rows,
                admitted.draft_budget, None)?;
            ensure!(weights.layers() == [self.cfg.layers], "Qwen4 MoE MTP experts must bind layer {}", self.cfg.layers);
            let preloaded_mtp = preloaded.mtp.take().map(|modules| {
                Exl3Tp2::select_preloaded_modules(
                    modules, &package, rows, geometry, RtxSelectionPolicy::CanonicalDecode,
                    crate::shared::experts::exl3::execution::Exl3Prefill::A16,
                )
            }).transpose()?;
            use cuteafd_loader_plan::plan::family::Family;
            Some(engine::MtpExperts::Whole(rtx::pair::Whole::with_combine(&self.library, devices[0].id,
                Box::new(weights.execution_with_modules(preloaded_mtp)?), self.cfg.hidden, rows,
                cuteafd_loader_qwen4::plan::families::qwen4_moe::QWEN4_MOE.whole_expert_combine())?))
        } else if let Some(serial) = serial {
            let package = whole_package(args, catalog)?;
            let draft_weight = catalog.exl3().context("Qwen EXL3 draft headers")?
                .residency(cuteafd_loader_placement::V41Exl3Layer::Dspark(0), 1, 0)?.device_arena_layout()?.1;
            let workspace = Exl3Tp2::whole_workspace_bytes(&package, rows,
                cuteafd_core::ExpertGeometry::QWEN4, RtxSelectionPolicy::CanonicalDecode)?;
            let weights = rtx::exl3::Exl3Tp2Weights::draft(devices[0], catalog, &package, 0,
                rows, draft_weight + workspace, None)?;
            // SAFETY: the target binding above and this draft use the same owner stream.
            let backend = unsafe { weights.execution_serial(serial, streams[0])? };
            use cuteafd_loader_plan::plan::family::Family;
            Some(engine::MtpExperts::Whole(rtx::pair::Whole::with_combine(&self.library,
                devices[0].id, Box::new(backend), self.cfg.hidden, rows,
                cuteafd_loader_qwen4::plan::families::qwen::QWEN4.whole_expert_combine())?))
        } else if admitted.draft_budget > 0 {
            Some(devices[0].run(|| self.local_mtp_experts(args, self.cfg.layers, streams[0], admitted.draft_budget))?)
        } else { None };
        let engram_active = engram_plan.as_ref().is_some_and(|p| p.is_spark());
        let mut transport = Vec::new();
        if !remote.is_empty() || engram_active {
            let peers = if !remote.is_empty() {
                parse_peers(args)?
            } else {
                engram_plan.as_ref().context("active Qwen Engram plan missing")?.engram_peers.clone()
            };
            let working = cuteafd_loader_placement::placement::SparkWorkingSet { rtx_layers: layers.clone(), spark_layers: remote.clone(),
                spark_ranks: peers.len(), prefill_lanes: 1 };
            let backend = cuteafd_loader_plan::plan::spark_executions::SparkBackend::for_catalog(catalog)?;
            let view_source = if remote.is_empty() { args.snapshot.as_path() } else { source };
            let mut admission = if moe {
                // Qwen4 MoE MC EXL3 Spark ranks (#614, #691): the routed suffix of the selected view's
                // catalog on the exl3-qwen4moe Spark package (even worlds), BF16 rows in, owners at
                // the coordinator's one bound capacity, reconciled 1-to-1 against solver-priced Spark
                // arenas/transport/execution owners and bound to the probed worker sessions.
                let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(view_source, args.core_view)?;
                let prefill = args.resolved_prefill_for(self.cfg.architecture)?;
                let admission = crate::shared::placement::SparkAdmission::plan_view(&view, geometry, Some(catalog),
                    &working, peers.len(), super::admission::moe_exl3_spark_model(&backend.exports(), rows, prefill.waves,
                        decode_rows)?)?;
                let admission = if !remote.is_empty() {
                    let spark = admitted.exl3_spark.as_ref()
                        .context("Qwen4 MoE MC EXL3 Spark admission requires solver-priced Spark owners")?;
                    bind_qwen4_moe_exl3_spark_admission(admission, catalog, spark, &working.spark_layers)?
                } else {
                    admission
                };
                let sessions = if !remote.is_empty() {
                    admitted.spark_sessions.as_deref()
                } else {
                    engram_plan.as_ref().and_then(|p| p.engram_sessions.as_deref())
                };
                match sessions {
                    Some(sessions) => {
                        ensure!(sessions.len() == peers.len(), "Qwen4 MoE probed Spark session count ({}) differs \
                            from peer count ({})", sessions.len(), peers.len());
                        admission.with_expected_worker_sessions(sessions.to_vec())?
                    }
                    None => admission,
                }
            } else {
                let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(view_source,
                    cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?;
                let admission = crate::shared::placement::SparkAdmission::plan_view(&view, cuteafd_core::ExpertGeometry::QWEN4,
                    Some(catalog), &working, peers.len(), super::admission::spark_model(backend,
                        args.prefill_wave_rows(), args.resolved_prefill()?.waves,
                        decode_rows, self.spark_bf16())?)?;
                if let Some(sessions) = engram_plan.as_ref().and_then(|p| p.engram_sessions.as_deref()) {
                    ensure!(sessions.len() == peers.len(), "Qwen4 probed Spark session count ({}) differs \
                        from peer count ({})", sessions.len(), peers.len());
                    admission.with_expected_worker_sessions(sessions.to_vec())?
                } else {
                    admission
                }
            };
            if let Some(coord_plan) = engram_plan.as_mut().filter(|p| p.is_spark()).and_then(|p| p.coordinator_plan.take()) {
                admission = admission.with_remote_engram(coord_plan)?;
            }
            let pending = admission.start(&peers)?;
            if engram_active {
                *engram_outcome = super::engram::complete_spark_engram_admission(
                    std::sync::Arc::clone(&self.library),
                    &peers,
                    pending,
                );
            } else {
                let completed = pending.wait_with_engram_admission()?;
                super::engram::ensure_inactive_spark_engram_admission(&peers, completed)?;
            }
            if !remote.is_empty() {
                let link = devices[0].run(|| self.spark_link(args, &peers))?;
                transport.push(RefCell::new(link));
            }
        }
        Ok(engine::HybridExperts { partial: None, local, local_layers: layers, transport, mtp, terminal: None })
    }

    /// Qwen4 MoE resident ranks: each coordinator GPU's target prefix (Whole on 1-RTX,
    /// TP2 on 2-RTX) and, with MTP, the single Whole layer-40 MTP arena on rank 0,
    /// delivered by the shared coordinator push (mounted outside a SparkNest namespace),
    /// bound to the linked role table by static rank geometry, and verified against the
    /// typed solved budgets before any mount or push.
    #[allow(clippy::too_many_arguments)]
    fn load_moe<'a>(&'a self, sources: &std::sync::Arc<ExpertSources>, args: &EngineArgs, devices: &[Device<'a>],
        streams: &[*mut std::ffi::c_void], programs: &[&'a Programs<'a>], admitted: &ExpertAdmission,
        mut engram_plan: Option<&mut super::engram::RuntimeEngramPlan>,
        engram_outcome: &mut crate::shared::remote_arena_session::SparkEngramAttachOutcome)
        -> Result<engine::HybridExperts<'a>> {
        let layers = match (&admitted.moe_layers, &admitted.candidate) {
            (Some(layers), _) => layers.clone(),
            (None, Some(candidate)) => candidate.layers.clone(),
            (None, None) => anyhow::bail!("Qwen4 MoE expert prefix was not admitted"),
        };
        admitted.validate_layers(&layers)?;
        let admitted_moe = admitted
            .moe_experts
            .as_ref()
            .context("Qwen4 MoE routed-expert admission budget missing")?;
        let gpus = devices.len();
        ensure!((1..=2).contains(&gpus) && streams.len() == gpus && programs.len() == gpus,
            "Qwen4 MoE device, stream and program owners differ");
        let remote = admitted.placement.layers.iter().enumerate().filter_map(|(layer, assignment)|
            (assignment.experts == cuteafd_loader_placement::placement::ExpertHome::Spark).then_some(layer)).collect::<Vec<_>>();
        let mtp = admitted_moe.mtp.is_some();
        ensure!(
            mtp == (args.mtp > 0),
            "Qwen4 MoE MTP admission ({mtp}) disagrees with requested --mtp {}",
            args.mtp
        );
        let plan = plan_moe_coordinator_sets(&self.cfg, &layers, &remote, gpus, mtp)?;
        let decode_rows = args.resolved_decode_rows_for(self.cfg.family_id(), args.slots as u64)?;
        let prefill = args.resolved_prefill_for(self.cfg.architecture)?;
        // One statically selected program per phase: no live row count enters program selection.
        let capacities = moe_expert_bind_capacities(usize::try_from(prefill.unit_rows)?, decode_rows);
        let rows = *capacities.last().context("Qwen4 MoE routed-expert capacities")?;
        validate_moe_coordinator_admission(&self.cfg, &plan, &admitted.placement, admitted_moe, rows)?;
        let source = args.experts_snapshot.as_deref().unwrap_or(&args.snapshot);
        let push_world = plan.push_world();
        let mut pushed = if push_world > 0 {
            let policy = PushPolicy::for_snapshot(source)?;
            let experts = CoordinatorExperts::Qwen4Moe {
                sources: sources.clone(),
                ranks: plan.plans[..push_world].to_vec(),
            };
            match policy.plan(|| CoordinatorPush::prepare_alone(source, None, push_world, Some(experts)))? {
                Some(push) => {
                    let (pushed, ()) = push.receive_sets_with::<rtx::push::NoOperands, _>(
                        devices[..push_world].to_vec(), None, 0, None, || ());
                    policy.committed(pushed).context("Qwen4 MoE routed expert push")?
                }
                None => None,
            }
        } else { None };
        let mut ranks = Vec::with_capacity(gpus);
        for (rank, sets) in plan.plans.iter().enumerate() {
            if sets.is_empty() {
                ranks.push(Vec::new());
                continue;
            }
            let (device, linked) = (devices[rank], programs[rank]);
            let resident = match pushed.as_mut() {
                Some(pushed) => {
                    let delivered = std::mem::take(pushed.get_mut(rank).context("Qwen4 MoE pushed rank missing")?);
                    ensure!(delivered.len() == sets.len(), "Qwen4 MoE pushed sets differ from the plans");
                    // Each rank generates its first_unit lookups from its own verified unit map.
                    let mut window = device.run(|| HostAllocation::new(device.library, LOOKUP_BYTES,
                        Tag::staging("qwen4moe/push/first_unit")))?;
                    sets.iter().zip(delivered).map(|(set_plan, set)| ResidentExperts::adopt(set.qwen4moe()?,
                        &mut window, set_plan, Registry::Linked, linked, &capacities)).collect::<Result<Vec<_>>>()?
                }
                None => sets.iter().map(|set_plan| ResidentExperts::mount(device, sources, set_plan, Registry::Linked,
                    linked, &capacities)).collect::<Result<Vec<_>>>()?,
            };
            ranks.push(resident);
        }
        let mut targets = Vec::with_capacity(gpus);
        let mut draft = None;
        for (rank, mut sets) in ranks.into_iter().enumerate() {
            if mtp && rank == 0 {
                let resident = sets.pop().context("Qwen4 MoE rank-0 Whole MTP set missing")?;
                let budget = admitted_moe.mtp.as_ref().context("Qwen4 MoE MTP budget missing")?;
                let scratch = resident.bound_scratch(rows)? as u64;
                ensure!(
                    scratch <= budget.slot_scratch_bytes,
                    "Qwen4 MoE MTP bound scratch ({scratch} B) exceeds admitted slot budget ({} B)",
                    budget.slot_scratch_bytes
                );
                draft = Some(Qwen4MoeRank::new(resident)?);
            }
            if plan.target > 0 {
                let resident = sets.pop().context("Qwen4 MoE target set missing")?;
                let budget = admitted_moe.target.get(rank).context("Qwen4 MoE target budget missing")?;
                let scratch = resident.bound_scratch(rows)? as u64;
                ensure!(
                    scratch <= budget.slot_scratch_bytes,
                    "Qwen4 MoE rank {rank} target bound scratch ({scratch} B) exceeds admitted slot budget ({} B)",
                    budget.slot_scratch_bytes
                );
                targets.push(Qwen4MoeRank::new(resident)?);
            }
            ensure!(sets.is_empty(), "unexpected Qwen4 MoE expert set on rank {rank}");
        }
        use cuteafd_loader_plan::plan::family::Family;
        let combine = cuteafd_loader_qwen4::plan::families::qwen4_moe::QWEN4_MOE.whole_expert_combine();
        let rank_devices = || [0, 1].map(|rank| crate::shared::peer_split::RankDevice {
            device: devices[rank].id, stream: streams[rank] });
        let attention = admitted.placement.attention_placement;
        let local = match (attention, plan.target_mode, <[_; 2]>::try_from(targets)) {
            (AttentionPlacement::Heads, MoeOwnerMode::Tp2, Ok(pair)) => {
                let pair = pair.map(|rank| Box::new(rank) as Box<dyn RtxExpertLayer + 'a>);
                let copy_streams = engine::head_split_needs_copy_streams(true, remote.is_empty());
                Some(engine::LocalRouted::Heads(engine::HeadSplit::new_with_copy_streams(
                    &self.library, rank_devices(), pair, self.cfg.hidden, self.cfg.topk,
                    rows, decode_rows, 1, copy_streams,
                )?))
            }
            (AttentionPlacement::Heads, MoeOwnerMode::None, Err(empty)) if empty.is_empty() => {
                Some(engine::LocalRouted::Heads(engine::HeadSplit::sparks_only(
                    &self.library, rank_devices(), self.cfg.hidden, rows, decode_rows, 1,
                )?))
            }
            (_, MoeOwnerMode::Tp2, Ok(pair)) => {
                let pair = pair.map(|rank| Box::new(rank) as Box<dyn RtxExpertLayer + 'a>);
                Some(engine::LocalRouted::Tp2(RefCell::new(rtx::owner_tp2::OwnerTp2::new(&self.library,
                    rank_devices(), pair, self.cfg.hidden, self.cfg.topk, rows, decode_rows, false, "qwen4moe")?)))
            }
            (_, MoeOwnerMode::Whole, Err(mut whole)) => Some(engine::LocalRouted::Whole(rtx::pair::Whole::with_combine(
                &self.library, devices[0].id, Box::new(whole.pop().context("Qwen4 MoE whole target missing")?),
                self.cfg.hidden, rows, combine)?)),
            (_, MoeOwnerMode::None, Err(empty)) if empty.is_empty() => None,
            _ => anyhow::bail!("Qwen4 MoE target rank count differs from coordinator plan"),
        };
        let mtp = match (plan.draft_mode, draft) {
            (MoeOwnerMode::Whole, Some(whole)) => Some(engine::MtpExperts::Whole(rtx::pair::Whole::with_combine(
                &self.library, devices[0].id, Box::new(whole), self.cfg.hidden, rows, combine)?)),
            (MoeOwnerMode::None, None) => None,
            _ => anyhow::bail!("Qwen4 MoE MTP owner differs from Whole rank-0 coordinator plan"),
        };
        let engram_active = engram_plan.as_ref().is_some_and(|p| p.is_spark());
        let mut transport = Vec::new();
        if !remote.is_empty() || engram_active {
            let peers = if !remote.is_empty() {
                parse_peers(args)?
            } else {
                engram_plan.as_ref().context("active Qwen4 MoE Engram plan missing")?.engram_peers.clone()
            };
            let sessions = if !remote.is_empty() {
                Some(
                    admitted
                        .spark_sessions
                        .as_deref()
                        .context("Qwen4 MoE remote Spark admission requires probed worker session IDs")?,
                )
            } else {
                engram_plan.as_ref().and_then(|p| p.engram_sessions.as_deref())
            };
            if let Some(sessions) = sessions {
                ensure!(
                    sessions.len() == peers.len(),
                    "Qwen4 MoE probed Spark session count ({}) differs from peer count ({})",
                    sessions.len(),
                    peers.len()
                );
            }
            let working = cuteafd_loader_placement::placement::SparkWorkingSet { rtx_layers: layers.clone(), spark_layers: remote.clone(),
                spark_ranks: peers.len(), prefill_lanes: 1 };
            let view_source = if remote.is_empty() { args.snapshot.as_path() } else { source };
            let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(view_source,
                cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?;
            // Each rank loads its own unit-major arena (pushed on SparkNest, else mounted);
            // admission binds the probed worker session_ids and reconciles every rank's
            // reported arena bytes and sealed unit-map slices before any link connects.
            let mut admission = crate::shared::placement::SparkAdmission::plan_qwen4moe(&view, &self.cfg, &working, peers.len(),
                super::admission::moe_spark_model(rows, prefill.waves,
                    decode_rows)?)?;
            if let Some(sessions) = sessions {
                admission = admission.with_expected_worker_sessions(sessions.to_vec())?;
            }
            if let Some(coord_plan) = engram_plan.as_mut().filter(|p| p.is_spark()).and_then(|p| p.coordinator_plan.take()) {
                admission = admission.with_remote_engram(coord_plan)?;
            }
            let pending = admission.start(&peers)?;
            if engram_active {
                *engram_outcome = super::engram::complete_spark_engram_admission(
                    std::sync::Arc::clone(&self.library),
                    &peers,
                    pending,
                );
            } else {
                let completed = pending.wait_with_engram_admission()?;
                super::engram::ensure_inactive_spark_engram_admission(&peers, completed)?;
            }
            if !remote.is_empty() {
                transport.push(RefCell::new(devices[0].run(|| self.spark_link(args, &peers))?));
            }
        }
        Ok(engine::HybridExperts { partial: None, local, local_layers: layers, transport, mtp, terminal: None })
    }

    /// Mount Qwen4 MoE native FITQ 2.0 routed experts with ZERO legacy `Exl3Catalog`:
    /// - Re-verifies `fitq2.staging` against `(view, catalog, topology, bank)` strictly
    ///   BEFORE any GPU upload or Spark admission.
    /// - Mounts `1x` (`RtxShard::Whole`, `rtx-tp1`) or `2x` (`RtxShard::Tp2`, `rtx-tp2`)
    ///   onboarded RTX routed layers (`spark == false`) through shared
    ///   [`rtx::exl3::Exl3Tp2Weights::load_fitq2`] into one admitted rank-wide
    ///   `DeviceWeightArena` (SM120 Option-C + `fitq_abi == 1`).
    /// - Admits `1/2/4` pure-TP or `8` EP2 x TP4 Spark ranks (`spark == true`) through ONE
    ///   unified [`SparkAdmission::plan_fitq2`] via
    ///   [`super::fitq2_startup::Fitq2SparkAdmissionPlan`] and connects `SparkLink`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_fitq2_hybrid<'a>(
        &'a self,
        args: &EngineArgs,
        fitq2: &super::fitq2_startup::OpenedFitq2,
        devices: &[Device<'a>],
        streams: &[*mut std::ffi::c_void],
        rtx_preflight: &[crate::shared::experts::rtx::exl3::fitq2::RtxRoutedPreflight],
        source: Fitq2Source<'a>,
        mut preloaded_rtx: Vec<Option<Vec<crate::shared::experts::exl3::execution::Exl3Modules<'a>>>>,
        partial_cache: Option<&cuteafd_loader_placement::placement::expert_cache::Fitq2PartialCacheAdmission>,
    ) -> Result<engine::HybridExperts<'a>> {
        fitq2
            .staging
            .verify_binding(&fitq2.view, &fitq2.catalog, &fitq2.topology, &fitq2.bank)?;
        let gpus = devices.len();
        ensure!(
            gpus == fitq2.topology.rtx_ranks
                && (1..=2).contains(&gpus)
                && streams.len() == gpus
                && rtx_preflight.len() == if fitq2.topology.onboard_layers == 0 { 0 } else { gpus },
            "Qwen4 FITQ 2.0 hybrid device/stream/budget owners differ from topology"
        );
        let geometry = cuteafd_core::ExpertGeometry::QWEN4_MOE;
        let rows = fitq2.topology.bound_rows();
        let decode_rows = fitq2.topology.decode_rows;
        let local_layers: Vec<usize> = (0..fitq2.topology.onboard_layers).collect();
        let rtx_policy = fitq2.topology.routed_programs(fitq2.catalog.routed, fitq2.bank.resolved_prefill.rtx_routed);
        for (rank, plan) in rtx_preflight.iter().enumerate() {
            plan.verify_mount(rank, rows, rtx_policy, &local_layers)?;
        }

        let (spark_admission, mut committed) = match source {
            Fitq2Source::Mount(admission) => {
                ensure!(admission.is_some() == fitq2.topology.has_spark_layers(),
                    "Qwen4 FITQ Spark admission differs from placement");
                (admission, None)
            }
            Fitq2Source::Committed(weights) => {
                ensure!(gpus == 2 && fitq2.topology.has_spark_layers()
                    && weights.is_some() == !local_layers.is_empty(),
                    "Qwen4 FITQ committed owners differ from placement");
                (None, weights.map(IntoIterator::into_iter))
            }
        };
        if let Some(cache) = partial_cache {
            ensure!(
                gpus == 1 && fitq2.topology.has_spark_layers() && !cache.partial_layer_ids.is_empty(),
                "Qwen4 FITQ 2.0 partial expert cache requires 1 RTX GPU, active Sparks, and partial layers"
            );
            ensure!(
                committed.is_none(),
                "Qwen4 FITQ 2.0 partial expert cache does not use TP2 committed weights"
            );
            use cuteafd_loader_placement::placement::expert_cache::{workspace_note, CacheWorkspace};
            let prefills = CacheWorkspace::of(cache) == CacheWorkspace::Prefill;
            let partial_policy = fitq2.topology.routed_programs(fitq2.catalog.routed, fitq2.bank.card_prefill_for(prefills)?);
            let pkg_root = cuteafd_loader_plan::plan::fitq_bank::package_root_beside(
                &args.manifest,
                &fitq2.catalog.package_name(),
            )?;
            let part0 = fitq2.topology.rtx_partition(&fitq2.catalog.geometry, 0)?;
            let rtx_pkg = pkg_root.join(&part0.layout_name);
            let ws0 = usize::try_from(cache.card_workspace[0])?;
            let ws1 = usize::try_from(cache.card_workspace[1])?;
            let budget_bytes = cache
                .arena_layout
                .bytes()
                .checked_add(ws0)
                .and_then(|v| v.checked_add(ws1))
                .context("Qwen4 FITQ 2.0 partial RTX routed budget overflow")?;
            let partial_preflight = crate::shared::experts::rtx::exl3::fitq2::RtxRoutedPreflight::check(
                &fitq2.view,
                geometry,
                [0, 1],
                devices[0].id,
                rtx_pkg,
                cache.workspace_rows,
                partial_policy,
                fitq2.bank.tile_order,
                &cache.rtx_layers,
                budget_bytes,
            )?;
            let expected_ws = [
                usize::try_from(cache.card_workspace[0])?,
                usize::try_from(cache.card_workspace[1])?,
            ];
            ensure!(
                partial_preflight.arena_bytes == cache.arena_layout.bytes()
                    && partial_preflight.workspace.requests == expected_ws,
                "Qwen4 FITQ 2.0 partial RTX preflight (arena {}, ws {:?}) differs from admission (arena {}, ws {:?})",
                partial_preflight.arena_bytes,
                partial_preflight.workspace.requests,
                cache.arena_layout.bytes(),
                expected_ws
            );
            let package = partial_preflight.package()?;
            tracing::info!(
                boundary = %cache.plan.boundary,
                requested = %args.fitq_prefill,
                prefill = %if prefills { partial_policy.prefill.to_string() } else { "unused".to_owned() },
                decode = %partial_policy.decode,
                c6_decode = partial_policy.c6_decode,
                package = %package.display(),
                pinned_layers = local_layers.len(),
                partial_layers = cache.partial_layer_ids.len(),
                workspace_rows = cache.workspace_rows,
                "Qwen4 MoE native FITQ 2.0 RTX routed mount (Whole + partial cache)"
            );
            tracing::info!("Qwen4 MoE {}", workspace_note(cache));
            let rank_plans: Vec<(
                cuteafd_loader_placement::V41Exl3Layer,
                cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging,
            )> = cache
                .rtx_layers
                .iter()
                .map(|(layer, staged)| {
                    (
                        cuteafd_loader_placement::V41Exl3Layer::Backbone(*layer),
                        staged.clone(),
                    )
                })
                .collect();
            let weights = rtx::exl3::Exl3Tp2Weights::load_fitq2(
                devices[0],
                geometry,
                &fitq2.view,
                package,
                rtx::RtxShard::Whole,
                rank_plans,
                partial_preflight.workspace,
                partial_preflight.required_budget_bytes,
            )?;
            // Before the admission nobody knew that the cache completes a layer, so the programs for decode alone were loaded. The
            // allowance for native code covers those for prefill, as it does for a pinned layer.
            let preloaded_rank = preloaded_rtx.get_mut(0).and_then(Option::take).filter(|_| !prefills || !local_layers.is_empty());
            let exec = weights.execution_with_modules(preloaded_rank)?;
            let weights_owner = exec.immutable_weights();
            let mut swap_targets = std::collections::BTreeMap::new();
            for &layer_id in &cache.partial_layer_ids {
                if let Some(target) = RtxExpertLayer::fitq2_swap_target(&exec, layer_id)? {
                    swap_targets.insert(layer_id, target);
                }
            }
            let backend: Box<dyn RtxExpertLayer + 'a> = Box::new(exec);
            use cuteafd_loader_plan::plan::family::Family;
            let combine =
                cuteafd_loader_qwen4::plan::families::qwen4_moe::QWEN4_MOE.whole_expert_combine();
            let local = Some(engine::LocalRouted::Whole(rtx::pair::Whole::with_combine(
                &self.library,
                devices[0].id,
                backend,
                self.cfg.hidden,
                cache.workspace_rows,
                combine,
            )?));

            let peers = parse_peers(args)?;
            ensure!(
                peers.len() == fitq2.topology.spark_ranks,
                "Qwen4 FITQ 2.0 Spark peer count ({}) differs from topology.spark_ranks ({})",
                peers.len(),
                fitq2.topology.spark_ranks
            );
            // Admit and seal Spark workers (including their FITQ 2.0 export surfaces) strictly
            // BEFORE starting `OnlineStepDriver` so online pull probes see live exports.
            if let Some(admission) = spark_admission {
                admission.start_and_wait(&peers)?;
            }
            let partial = super::expert_cache::PartialExpertCache::new(
                &self.library,
                devices[0],
                &self.cfg,
                decode_rows,
                cache,
                &peers,
                |id| Ok(swap_targets.get(&id).cloned()),
                vec![Box::new(weights_owner)],
            )?;
            let route_observer = partial.observer();
            let mut transport = Vec::with_capacity(1);
            transport.push(RefCell::new(devices[0].run(|| {
                self.spark_link_with_cache(args, &peers, true, route_observer)
            })?));
            return Ok(engine::HybridExperts {
                partial: Some(RefCell::new(partial)),
                local,
                local_layers,
                transport,
                mtp: None,
                terminal: None,
            });
        }
        let local = if local_layers.is_empty() {
            None
        } else {
            let rank_plans = |rank: usize| -> Vec<(
                cuteafd_loader_placement::V41Exl3Layer,
                cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging,
            )> {
                fitq2.staging.rtx_routed[rank]
                    .iter()
                    .map(|(layer, staged)| {
                        (
                            cuteafd_loader_placement::V41Exl3Layer::Backbone(*layer),
                            staged.clone(),
                        )
                    })
                    .collect()
            };
            if gpus == 1 {
                let package = rtx_preflight[0].package()?;
                tracing::info!(
                    requested = %args.fitq_prefill,
                    resolved = ?rtx_policy,
                    package = %package.display(),
                    layers = local_layers.len(),
                    "Qwen4 MoE native FITQ 2.0 RTX routed mount (Whole)"
                );
                let weights = rtx::exl3::Exl3Tp2Weights::load_fitq2(
                    devices[0],
                    geometry,
                    &fitq2.view,
                    package,
                    rtx::RtxShard::Whole,
                    rank_plans(0),
                    rtx_preflight[0].workspace,
                    rtx_preflight[0].required_budget_bytes,
                )?;
                let preloaded_rank = preloaded_rtx.get_mut(0).and_then(Option::take);
                let backend: Box<dyn RtxExpertLayer + 'a> = Box::new(weights.execution_with_modules(preloaded_rank)?);
                use cuteafd_loader_plan::plan::family::Family;
                let combine =
                    cuteafd_loader_qwen4::plan::families::qwen4_moe::QWEN4_MOE.whole_expert_combine();
                Some(engine::LocalRouted::Whole(rtx::pair::Whole::with_combine(
                    &self.library,
                    devices[0].id,
                    backend,
                    self.cfg.hidden,
                    rows,
                    combine,
                )?))
            } else {
                let mut owners: Vec<Box<dyn RtxExpertLayer + 'a>> = Vec::with_capacity(2);
                for rank in 0..2 {
                    let package = rtx_preflight[rank].package()?;
                    if rank == 0 {
                        tracing::info!(
                            requested = %args.fitq_prefill,
                            resolved = ?rtx_policy,
                            package = %package.display(),
                            layers = local_layers.len(),
                            "Qwen4 MoE native FITQ 2.0 RTX routed execution (TP2)"
                        );
                    }
                    let weights = match &mut committed {
                        Some(pair) => pair.next().context("missing committed RTX owner")?,
                        None => rtx::exl3::Exl3Tp2Weights::load_fitq2(
                            devices[rank], geometry, &fitq2.view, package,
                            rtx::RtxShard::Tp2 { rank: rank as u8 },
                            rank_plans(rank), rtx_preflight[rank].workspace,
                            rtx_preflight[rank].required_budget_bytes,
                        )?,
                    };
                    let preloaded_rank = preloaded_rtx.get_mut(rank).and_then(Option::take);
                    owners.push(Box::new(weights.execution_with_modules(preloaded_rank)?));
                }
                let [r0, r1]: [Box<dyn RtxExpertLayer + 'a>; 2] = owners
                    .try_into()
                    .ok()
                    .context("Qwen4 FITQ 2.0 TP2 routed ranks missing")?;
                let rank_devices = [0, 1].map(|rank| crate::shared::peer_split::RankDevice {
                    device: devices[rank].id,
                    stream: streams[rank],
                });
                Some(engine::LocalRouted::Tp2(RefCell::new(
                    rtx::owner_tp2::OwnerTp2::new(
                        &self.library,
                        rank_devices,
                        [r0, r1],
                        self.cfg.hidden,
                        self.cfg.topk,
                        rows,
                        decode_rows,
                        false,
                        "qwen4moe",
                    )?,
                )))
            }
        };

        let mut transport = Vec::new();
        if fitq2.topology.has_spark_layers() {
            let peers = parse_peers(args)?;
            ensure!(
                peers.len() == fitq2.topology.spark_ranks,
                "Qwen4 FITQ 2.0 Spark peer count ({}) differs from topology.spark_ranks ({})",
                peers.len(),
                fitq2.topology.spark_ranks
            );
            if let Some(admission) = spark_admission {
                admission.start_and_wait(&peers)?;
            }
            transport.push(RefCell::new(devices[0].run(|| self.spark_link(args, &peers))?));
        } else {
            ensure!(
                spark_admission.is_none(),
                "Qwen4 FITQ 2.0 all-local RTX topology received unexpected SparkAdmission"
            );
        }

        Ok(engine::HybridExperts {
            partial: None,
            local,
            local_layers,
            transport,
            mtp: None,
            terminal: None,
        })
    }

    fn spark_link<'a>(&'a self, args: &EngineArgs, peers: &[std::net::SocketAddr])
        -> Result<crate::shared::spark_intake::SparkLink<'a>> {
        self.spark_link_with_cache(args, peers, false, None)
    }

    fn spark_link_with_cache<'a>(
        &'a self,
        args: &EngineArgs,
        peers: &[std::net::SocketAddr],
        masked_routes: bool,
        route_observer: Option<std::sync::Arc<crate::shared::experts::cache::WaveRouteObserver>>,
    ) -> Result<crate::shared::spark_intake::SparkLink<'a>> {
        let shape = args.prefill_shape_for(self.cfg.architecture)?;
        let wave_rows = args.prefill_wave_rows_for(self.cfg.architecture);
        let mut link = crate::shared::spark_intake::SparkLink::new_waves(&self.library,
            cuteafd_transport::expert::SparkWorld::canonical(peers.len())?, peers,
            u32::try_from(wave_rows)?, cuteafd_transport::TcpTransportConfig {
                timing: cuteafd_transport::protocol_v2_timing_from_env(), timeout: std::time::Duration::from_secs(120),
                max_frame_bytes: 64 << 20 }, self.cfg.hidden * 2, shape.map_or(1, |shape| shape.waves as usize),
            u32::try_from(rows_for_link(args, shape))?)?;
        link.enable_terminal_ownership(self.library.clone())?;
        if masked_routes {
            link.enable_masked_routes()?;
        }
        if let Some(observer) = route_observer {
            link.set_route_observer(observer)?;
        }
        link.bootstrap(&engine::spark_session_shape(&self.cfg, wave_rows,
            self.spark_bf16())?)?;
        Ok(link)
    }
}

pub(super) fn parse_peers(args: &EngineArgs) -> Result<Vec<std::net::SocketAddr>> {
    Ok(args.peers.as_deref().context("Qwen remote layer without Spark peers")?.split(',')
        .map(str::parse).collect::<std::result::Result<Vec<std::net::SocketAddr>, _>>()?)
}

fn rows_for_link(args: &EngineArgs, shape: Option<cuteafd_loader_placement::serving_capacity::PrefillShape>) -> usize {
    shape.map_or(args.prefill_rows, |shape| shape.unit_rows as usize).max(engine::DECODE_ROWS)
}

fn bind_qwen4_moe_exl3_spark_admission(
    admission: crate::shared::placement::SparkAdmission,
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    spark: &[cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::AdmittedSparkExl3],
    spark_layers: &[usize],
) -> Result<crate::shared::placement::SparkAdmission> {
    for (idx, rank) in spark.iter().enumerate() {
        ensure!(
            rank.rank == idx && rank.layers == spark_layers,
            "Qwen4 MoE MC EXL3 Spark rank {idx} layers ({:?}) differ from admitted working set ({:?})",
            rank.layers,
            spark_layers
        );
    }
    let expected_assignments: Vec<_> = spark
        .iter()
        .map(|rank| (rank.resident_bytes, rank.io))
        .collect();
    admission.verify_assignment_bytes(&expected_assignments)?;
    let prefill = spark.first().context("Qwen4 MoE MC EXL3 Spark admission has no priced rank")?.fitq_prefill;
    ensure!(spark.iter().all(|rank| rank.fitq_prefill == prefill),
        "Qwen4 MoE MC EXL3 Spark ranks resolve different routed prefills");
    admission.with_fitq_prefill(Some(catalog), prefill)
        .with_execution_owners(spark.iter().map(|rank| rank.workspace).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_qwen4::families::qwen4::Qwen4Config;

    fn moe_config() -> Result<Qwen4Config> {
        let hf = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))?;
        Qwen4Config::from_moe_hf(&hf)
    }

    #[test]
    fn whole_rank0_mtp_coordinator_plan_and_fail_closed_admission_validation() -> Result<()> {
        use cuteafd_loader_placement::{placement::planner::Lifetime, placement::planner::Phase, placement::AttentionPlacement, placement::DraftExpertPlacement, placement::ExpertHome as ExecExpertHome, placement::FfnMode, placement::LayerAssignment, placement::LayerMode, placement::MovableId, placement::Placement, placement::PoolLimits};
        use cuteafd_loader_qwen4::{placement::families::qwen4::moe_plan::AdmittedExpertSet, placement::families::qwen4::moe_plan::AdmittedMoeExperts, placement::families::qwen4::moe_plan::MountMode};
        let cfg = moe_config()?;
        let target: Vec<usize> = (0..14).collect();
        let remote: Vec<usize> = (14..40).collect();

        // 2 RTX with onboarded target prefix (TP2) + Whole rank-0 MTP (u4, 1024 units, rank 0 only).
        let both = plan_moe_coordinator_sets(&cfg, &target, &remote, 2, true)?;
        assert_eq!((both.target_mode, both.draft_mode), (MoeOwnerMode::Tp2, MoeOwnerMode::Whole));
        assert!(both.has_local_sets());
        assert_eq!(both.push_world(), 2);
        assert_eq!(both.plans.len(), 2);
        assert_eq!(both.plans[0].len(), 2, "rank 0: target u2 + Whole MTP u4");
        assert_eq!(both.plans[1].len(), 1, "rank 1: target u2 only, never MTP");
        assert_eq!(both.plans[0][0].layers.len(), 14);
        assert_eq!(both.plans[1][0].layers.len(), 14);
        let mtp_arena = &both.plans[0][1];
        assert!(mtp_arena.is_mtp());
        assert_eq!(mtp_arena.layout.id(), "qwen4moe:fp8.mtp.rtx.tp1.rank0");
        let mtp_map = mtp_arena.layers[0].map();
        assert_eq!((mtp_map.world, mtp_map.rank, mtp_map.layer), (1, 0, 40));
        assert_eq!(mtp_map.resident_units(), 1024);
        assert_eq!(mtp_arena.layers[0].program(), "qwen4moe_w8a8_h2048_i512_u4");
        assert!(!both.plans[1].iter().any(ExpertArena::is_mtp));

        // 2 RTX with 0 onboarded target layers (all 40 on Sparks) + Whole rank-0 MTP:
        // push_world is 1 so rank 1 never joins an empty push receive group.
        let all_remote: Vec<usize> = (0..40).collect();
        let draft_only = plan_moe_coordinator_sets(&cfg, &[], &all_remote, 2, true)?;
        assert_eq!((draft_only.target_mode, draft_only.draft_mode), (MoeOwnerMode::None, MoeOwnerMode::Whole));
        assert!(draft_only.has_local_sets());
        assert_eq!(draft_only.push_world(), 1);
        assert_eq!(draft_only.plans[0].len(), 1);
        assert!(draft_only.plans[1].is_empty());
        assert_eq!(draft_only.plans[0][0].layers[0].map().resident_units(), 1024);

        // 2 RTX with 0 onboarded target layers and MTP disabled skips coordinator push.
        let none = plan_moe_coordinator_sets(&cfg, &[], &all_remote, 2, false)?;
        assert_eq!((none.target_mode, none.draft_mode), (MoeOwnerMode::None, MoeOwnerMode::None));
        assert!(!none.has_local_sets());
        assert_eq!(none.push_world(), 0);
        assert!(none.plans.iter().all(Vec::is_empty));

        // 1 RTX keeps Whole ownership for both target and MTP (u4, 1024 units).
        let whole = plan_moe_coordinator_sets(&cfg, &all_remote, &[], 1, true)?;
        assert_eq!((whole.target_mode, whole.draft_mode), (MoeOwnerMode::Whole, MoeOwnerMode::Whole));
        assert_eq!(whole.push_world(), 1);
        assert_eq!(whole.plans[0][1].layers[0].map().resident_units(), 1024);
        assert_eq!(whole.plans[0][1].layers[0].program(), "qwen4moe_w8a8_h2048_i512_u4");

        // Build valid placement + AdmittedMoeExperts for `both` and verify every fail-closed check.
        let rows = 2048usize;
        let out_bytes = (rows * cfg.hidden * 2) as u64;
        let draft_life = Lifetime { first: Phase::DraftLoad, last: Phase::Growth };
        let make_set = |rank: usize, arena: &ExpertArena, lifetime: Lifetime| AdmittedExpertSet {
            rank,
            arena_id: arena.layout.id().to_owned(),
            arena_bytes: arena.layout.bytes() as u64,
            lifetime,
            layers: arena.layer_ids(),
            unit_map_fingerprints: arena.unit_map_fingerprints(),
            slot_rows: rows,
            slot_scratch_bytes: 16 << 20,
            slot_out_bytes: out_bytes,
            slot_wire_route_bytes: 1 << 20,
            load_staging_bytes: 64 << 20,
        };
        let valid_placement = Placement {
            pool_tokens: 65_536,
            pool_limits: PoolLimits(vec![]),
            attention_placement: AttentionPlacement::Layers,
            attention_by_kind: vec![],
            peer_row_bytes: 0,
            onboard_layers: 14,
            max_pool_tokens_no_onboard: None,
            layers: (0..40).map(|l| LayerAssignment {
                mode: LayerMode::Whole { gpu: u8::from(l >= 20), ffn: FfnMode::Owner },
                experts: if l < 14 { ExecExpertHome::RtxTp2 } else { ExecExpertHome::Spark },
            }).collect(),
            movables: vec![(MovableId::Drafter, 0)],
            expert_ranges: vec![],
            residual: vec![],
            hops: vec![],
            tp2: None,
            draft_experts: Some(DraftExpertPlacement {
                mode: LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner },
                experts: ExecExpertHome::RtxWhole { gpu: 0 },
                layers: vec![40],
                arena_bytes: mtp_arena.layout.bytes() as u64,
                unit_map_fingerprints: mtp_arena.unit_map_fingerprints(),
            }),
            items: vec![],
        };
        let valid_admitted = AdmittedMoeExperts {
            rtx: 2,
            mount_mode: MountMode::DirectMount,
            target: vec![
                make_set(0, &both.plans[0][0], Lifetime::RESIDENT),
                make_set(1, &both.plans[1][0], Lifetime::RESIDENT),
            ],
            mtp: Some(make_set(0, mtp_arena, draft_life)),
        };
        validate_moe_coordinator_admission(&cfg, &both, &valid_placement, &valid_admitted, rows)?;

        // Fail-closed mutations:
        // 1. Enabled MTP with missing draft_experts, missing admitted.mtp, or wrong drafter home GPU.
        let mut p = valid_placement.clone();
        p.draft_experts = None;
        assert!(validate_moe_coordinator_admission(&cfg, &both, &p, &valid_admitted, rows).is_err());

        let mut p = valid_placement.clone();
        p.movables = vec![(MovableId::Drafter, 1)];
        assert!(validate_moe_coordinator_admission(&cfg, &both, &p, &valid_admitted, rows).is_err());

        let mut p = valid_placement.clone();
        p.draft_experts.as_mut().unwrap().experts = ExecExpertHome::RtxTp2;
        assert!(validate_moe_coordinator_admission(&cfg, &both, &p, &valid_admitted, rows).is_err());

        let mut a = valid_admitted.clone();
        a.mtp = None;
        assert!(validate_moe_coordinator_admission(&cfg, &both, &valid_placement, &a, rows).is_err());

        // 2. 1-byte / undersized arena, zero scratch, undersized out, wrong lifetime, wrong fingerprint, short slot_rows.
        for mutate in [
            Box::new(|a: &mut AdmittedMoeExperts| a.mtp.as_mut().unwrap().arena_bytes = 1) as Box<dyn Fn(&mut AdmittedMoeExperts)>,
            Box::new(|a| a.mtp.as_mut().unwrap().slot_scratch_bytes = 0),
            Box::new(|a| a.mtp.as_mut().unwrap().slot_out_bytes -= 1),
            Box::new(|a| a.mtp.as_mut().unwrap().load_staging_bytes = 0),
            Box::new(|a| a.mtp.as_mut().unwrap().lifetime = Lifetime::RESIDENT),
            Box::new(|a| a.mtp.as_mut().unwrap().unit_map_fingerprints[0] = "forged".into()),
            Box::new(|a| a.mtp.as_mut().unwrap().slot_rows = rows - 1),
            Box::new(|a| a.mtp.as_mut().unwrap().rank = 1),
        ] {
            let mut a = valid_admitted.clone();
            mutate(&mut a);
            assert!(validate_moe_coordinator_admission(&cfg, &both, &valid_placement, &a, rows).is_err());
        }

        // 3. Disabled MTP with stray draft_experts, stray movables, or stray admitted.mtp must refuse.
        let mut p_off = valid_placement.clone();
        p_off.movables.clear();
        p_off.draft_experts = None;
        let mut a_off = valid_admitted.clone();
        a_off.target.clear();
        a_off.mtp = None;
        validate_moe_coordinator_admission(&cfg, &none, &p_off, &a_off, rows)?;
        assert!(validate_moe_coordinator_admission(&cfg, &none, &valid_placement, &a_off, rows).is_err());
        let mut a_stray = a_off.clone();
        a_stray.mtp = valid_admitted.mtp.clone();
        assert!(validate_moe_coordinator_admission(&cfg, &none, &p_off, &a_stray, rows).is_err());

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
            let layout = cuteafd_loader_placement::serving_capacity::OwnerTp2Rows::with_partial(
                2048, 8, rows, false, 2,
            )?;
            assert_eq!(layout.input, rows * 2048 * 2);
            assert_eq!(layout.partial_bytes, rows * 2048 * 2);
            assert_eq!(layout.reduction_bytes, rows * 2048 * 2);
            assert!(layout.exchange_slot_bytes >= layout.bytes.max(layout.partial_bytes));
        }
        Ok(())
    }

    /// The solver's Spark owners of `experts`' priced ranks, every one of `layers` on the Sparks.
    fn admitted_spark_ranks(experts: &cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::Exl3Experts,
        layers: &[usize]) -> Result<Vec<cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::AdmittedSparkExl3>> {
        let spark = experts.spark.as_ref().context("priced Spark owners")?;
        spark.ranks.iter().enumerate().map(|(rank, owner)| {
            let arena = owner.arena(rank, 0)?;
            let resident_bytes = u64::try_from(arena.bytes())?;
            Ok(cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::AdmittedSparkExl3 {
                rank, arena_id: arena.id().to_owned(), layers: layers.to_vec(), resident_bytes,
                driver_overhead_bytes: cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(resident_bytes),
                load_staging_bytes: 0, workspace: owner.workspace, fitq_prefill: owner.fitq_prefill, io: spark.io })
        }).collect()
    }

    /// MCG and MUL1 Spark ranks retain their wire format under both prefill policies (#830).
    #[test]
    fn mc_spark_ranks_omit_fitq_routed_prefill() -> Result<()> {
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_placement::{placement::SparkWorkingSet, plan::{checkpoint::{CheckpointView, CoreView}, fitq_prefill::Request}};
        use cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::{Exl3Experts, MountMode};
        let spark_layers: Vec<usize> = (0..40).collect();
        let working = SparkWorkingSet { rtx_layers: Vec::new(), spark_layers: spark_layers.clone(), spark_ranks: 2, prefill_lanes: 1 };
        for codebook in ["mcg", "mul1"] {
            let (snap, kit) = (tempfile::tempdir()?, tempfile::tempdir()?);
            testing::write_qwen4_moe_mc_snapshot(snap.path(), codebook, 4);
            let manifest = kit.path().join("PROGRAMS.json");
            std::fs::write(&manifest, b"{}")?;
            testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, [4, 5]);
            let view = CheckpointView::select(snap.path(), CoreView::Original)?;
            let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(&view, cuteafd_loader_qwen4::FAMILIES)?;
            let backend = cuteafd_loader_plan::plan::spark_executions::SparkBackend::for_catalog(&catalog)?;
            let model = super::super::admission::moe_exl3_spark_model(&backend.exports(), 2752, 3, 64)?;
            for request in [Request::Auto, Request::Exact] {
                let experts = Exl3Experts::read(&catalog, Some(&manifest), 40, 1, 2752, request)?
                    .with_sparks(&catalog, Some(&manifest), 2, 2752, 3, 64, MountMode::PushGroup, request)?;
                let admission = crate::shared::placement::SparkAdmission::plan_view(&view, cuteafd_core::ExpertGeometry::QWEN4_MOE,
                    Some(&catalog), &working, 2, model.clone())?;
                let unsealed = serde_json::to_string(admission.selection_for_test())?;
                let bound = bind_qwen4_moe_exl3_spark_admission(admission, &catalog,
                    &admitted_spark_ranks(&experts, &spark_layers)?, &spark_layers)?;
                let sealed = serde_json::to_string(bound.selection_for_test())?;
                assert!(!unsealed.contains("fitq_prefill"), "{codebook}");
                assert_eq!(sealed, unsealed, "{codebook} {request:?}");
            }
        }
        Ok(())
    }

    /// #691: Qwen4 MoE MC EXL3 Spark admission reconciles solver-priced Spark arenas, transport
    /// I/O, and SM121 execution owners 1-to-1 with `SparkAdmission` and live GB10 receipts
    /// (verified against the measured #614 `ostrich.log` TP2 numbers) and fails closed on drift.
    #[test]
    fn qwen4_moe_exl3_spark_admission_reconciles_with_solver_and_live_ostrich_receipt() -> Result<()> {
        use cuteafd_core::expert_geometry::{
            ExpertGeometry, ModelAdmissionResponse, RuntimeSample, SparkRuntimeDetail,
            SparkRuntimeInventory, SparkSlice,
        };
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_placement::{placement::SparkWorkingSet, plan::checkpoint::CheckpointView, plan::checkpoint::CoreView, plan::fitq_prefill::Request};
        use cuteafd_loader_plan::plan::spark_executions::SparkBackend;
        use cuteafd_loader_qwen4::{placement::families::qwen4::moe_plan::Exl3Experts, placement::families::qwen4::moe_plan::MountMode};
        let snap = tempfile::tempdir()?;
        testing::write_qwen4_moe_mc_snapshot(snap.path(), "mcg", 4);
        let kit = tempfile::tempdir()?;
        let manifest = kit.path().join("PROGRAMS.json");
        std::fs::write(&manifest, b"{}")?;
        testing::install_qwen4_moe_exl3_rtx_package(&manifest, "mcg", [4, 5]);
        let view = CheckpointView::select(snap.path(), CoreView::Original)?;
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(&view, cuteafd_loader_qwen4::FAMILIES)?;
        let experts = Exl3Experts::read(&catalog, Some(&manifest), 40, 1, 2752, Request::Exact)?
            .with_sparks(&catalog, Some(&manifest), 2, 2752, 3, 64, MountMode::PushGroup, Request::Exact)?;
        let spark = experts.spark.as_ref().expect("priced Spark owners");
        let spark_layers: Vec<usize> = (0..40).collect();
        let working = SparkWorkingSet {
            rtx_layers: Vec::new(),
            spark_layers: spark_layers.clone(),
            spark_ranks: 2,
            prefill_lanes: 1,
        };
        let backend = SparkBackend::for_catalog(&catalog)?;
        let model = super::super::admission::moe_exl3_spark_model(&backend.exports(), 2752, 3, 64)?;
        let make_admission = || -> Result<crate::shared::placement::SparkAdmission> {
            crate::shared::placement::SparkAdmission::plan_view(
                &view,
                ExpertGeometry::QWEN4_MOE,
                Some(&catalog),
                &working,
                2,
                model.clone(),
            )
        };
        let admitted_ranks = admitted_spark_ranks(&experts, &spark_layers)?;
        let admission = bind_qwen4_moe_exl3_spark_admission(make_admission()?, &catalog, &admitted_ranks, &spark_layers)?;

        // Shifted equal-length layer range (same resident_bytes) must fail closed before selection.
        let mut shifted = admitted_ranks.clone();
        shifted[0].layers = (1..41).collect();
        assert!(
            bind_qwen4_moe_exl3_spark_admission(make_admission()?, &catalog, &shifted, &spark_layers).is_err(),
            "shifted equal-length layer range must fail closed"
        );
        // 1-byte resident drift must fail closed before selection.
        let mut drifted = admitted_ranks.clone();
        drifted[1].resident_bytes += 1;
        assert!(bind_qwen4_moe_exl3_spark_admission(make_admission()?, &catalog, &drifted, &spark_layers).is_err());

        // Literal live GB10 #614 coordinator.log/ostrich.log TP2 receipt fields (zero circular
        // copies from `admission.admitted()`):
        const LIVE_RESIDENT_BYTES: u64 = 8_388_608_000;
        const LIVE_WORKSPACE_BYTES: u64 = 189_455_088;
        const LIVE_PINNED_BYTES: u64 = 532_480;
        const LIVE_MAPPED_RINGS: u64 = 183_468_032;
        const LIVE_HOST_EXCHANGE: u64 = 11_448_320;
        const LIVE_ROW_INDICES: u64 = 11_008;
        const LIVE_ENDPOINT_STAGING: u64 = 11_136;
        assert_eq!(admitted_ranks[0].resident_bytes, LIVE_RESIDENT_BYTES);
        assert_eq!(admitted_ranks[0].workspace.device_bytes, LIVE_WORKSPACE_BYTES);
        assert_eq!(admitted_ranks[0].workspace.pinned_bytes, LIVE_PINNED_BYTES);
        assert_eq!(spark.io.mapped_rings, LIVE_MAPPED_RINGS);
        assert_eq!(spark.io.host_exchange, LIVE_HOST_EXCHANGE);
        assert_eq!(spark.io.row_indices, LIVE_ROW_INDICES);
        assert_eq!(spark.io.endpoint_staging, LIVE_ENDPOINT_STAGING);

        let make_live_reports = |resident_bytes: u64, workspace_bytes: u64, pinned_bytes: u64| -> Vec<ModelAdmissionResponse> {
            (0..2u32)
                .map(|rank| ModelAdmissionResponse {
                    rank,
                    resident_bytes,
                    slices: (0..40u32)
                        .map(|layer| SparkSlice {
                            unit_map: None,
                            layer,
                            first: rank * 256,
                            width: 256,
                            stored_width: 256,
                            tiers: vec![4, 5],
                            projection_counts: vec![[256, 256, 256], [0, 0, 0]],
                        })
                        .collect(),
                    mapped_ring_bytes: LIVE_MAPPED_RINGS,
                    host_exchange_bytes: LIVE_HOST_EXCHANGE,
                    row_indices_bytes: LIVE_ROW_INDICES,
                    runtime: SparkRuntimeInventory {
                        sample: RuntimeSample {
                            device: 0,
                            arch: "sm_121".into(),
                            sms: 48,
                            driver: "13.0".into(),
                            total_bytes: 130_594_156_544,
                            free_bytes: 116_069_015_552,
                            context_bytes: 8_090_367_248,
                            module_bytes: 0,
                        },
                        workspace_bytes,
                        pinned_workspace_bytes: pinned_bytes,
                        detail: SparkRuntimeDetail::default(),
                    },
                    remote_engram: Default::default(),
                })
                .collect()
        };

        // Exact literal GB10 receipt reconciles cleanly.
        admission.reconcile_for_test(&make_live_reports(
            LIVE_RESIDENT_BYTES,
            LIVE_WORKSPACE_BYTES,
            LIVE_PINNED_BYTES,
        ))?;
        // 1-byte resident, workspace, or pinned drift fails closed.
        assert!(admission.reconcile_for_test(&make_live_reports(
            LIVE_RESIDENT_BYTES + 1,
            LIVE_WORKSPACE_BYTES,
            LIVE_PINNED_BYTES,
        )).is_err());
        assert!(admission.reconcile_for_test(&make_live_reports(
            LIVE_RESIDENT_BYTES,
            LIVE_WORKSPACE_BYTES + 1,
            LIVE_PINNED_BYTES,
        )).is_err());
        assert!(admission.reconcile_for_test(&make_live_reports(
            LIVE_RESIDENT_BYTES,
            LIVE_WORKSPACE_BYTES,
            LIVE_PINNED_BYTES + 1,
        )).is_err());
        Ok(())
    }
}
