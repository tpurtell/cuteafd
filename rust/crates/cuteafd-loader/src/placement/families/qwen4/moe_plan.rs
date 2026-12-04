//! Pre-upload CPU study of the original Qwen4-MoE FP8 model. The solver prices verified owners.
//! Missing runtime ownership is reported separately and cannot be mistaken for serving admission.
mod core;
mod expert;
pub use self::core::CorePrograms;
use super::{
    host::PleHost,
    moe_experts::{
        programs::{ProgramError, SlotWorkspace},
        ExpertHome,
    },
};
use crate::{
    families::qwen4::{
        moe_fp8::Qwen4MoeFp8, resident::Qwen4Representation, weight_layout, Qwen4Attention, StepTableBytes,
    },
    placement::{planner::*, prepare_pool, FfnMode, LayerMode, PoolFacts, PoolMemory},
    plan::checkpoint::Checkpoint,
    serving_capacity::qwen_graphs::{qwen_cache_geometry_placed_rows, QWEN_UNIT_PAGES, QWEN_UNIT_ROWS},
};
use anyhow::{ensure, Context as _, Result};
use cuteafd_core::{
    memory_layout::{Category, MemoryKind},
    GqaRowServingLayout,
};
pub use expert::ExpertPrograms;
use std::{collections::BTreeSet, path::Path};

const UNIT: u64 = QWEN_UNIT_ROWS as u64;
const DRAFT: Lifetime = Lifetime { first: Phase::DraftLoad, last: Phase::Growth };

#[derive(Debug, Clone, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Shape {
    pub rtx: usize,
    pub sparks: usize,
    /// Exact prefix if pinned. Auto searches all legal whole-layer prefixes.
    pub onboard: Option<usize>,
    pub mtp: bool,
    /// Independent location of native MTP experts when enabled.
    pub mtp_on_sparks: bool,
    pub vision: bool,
    pub graphs: bool,
    pub prefill_rows: usize,
    /// Two simultaneous phase slots require independent owners even for the same static capacity.
    #[serde(default)]
    pub separate_prefill_slot: bool,
    pub context_pin: Option<u64>,
    pub sequences: u32,
    pub retained_marks: u32,
    pub pool_pin: Option<u64>,
}

impl Shape {
    fn slots(&self) -> Vec<(&'static str, usize)> {
        if self.prefill_rows == 64 && !self.separate_prefill_slot {
            vec![("serial", 64)]
        } else {
            vec![("decode", 64), ("prefill", self.prefill_rows)]
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
pub enum Unqualified {
    PhysicalSlotSchedule,
    DirectMountConcurrency,
    CoreRouterTopkAndSampler(usize),
    CoreActivationAndAuxiliaryWorkspaces(usize),
    DeviceContextAndSelectedModuleResidency(Location),
    GraphWorkingSet(Location),
    TransferSlotsAndCompletions(Location),
    HostPrefixAndScheduler,
    CoreWeightUploadStaging(Location),
    SparkRankAttestation { rank: usize, world: usize },
    BundledVisionTowerAndWorkspace(Location),
    ExpertProgram { location: Location, capacity: usize, reason: String },
    PhysicalBudget(String),
}

#[derive(Debug, serde::Serialize)]
pub struct Study {
    /// Feasibility and decisions using the proved owners only. An upper bound on available KV.
    known: ResolvedPlan,
    shape: Shape,
    target_tokens: u64,
    unqualified: BTreeSet<Unqualified>,
    /// Single-exchange frame bounds, not physical ring or allocation sizes.
    compact_bf16_frames: Vec<WireFrame>,
}
#[derive(Debug, serde::Serialize)]
struct WireFrame {
    rows: usize,
    request_bytes: usize,
    combined_reply_bytes: usize,
}

#[derive(Debug, thiserror::Error)]
#[error("whole-engine admission requires qualified ownership for {0:?}")]
pub struct Incomplete(pub BTreeSet<Unqualified>);

impl Study {
    pub fn into_admission(self) -> Result<ResolvedPlan, Incomplete> {
        if self.unqualified.is_empty() {
            Ok(self.known)
        } else {
            Err(Incomplete(self.unqualified))
        }
    }
}

pub struct Model {
    headers: Checkpoint,
    model: Qwen4MoeFp8,
    max_context: u64,
}

struct Prepared(Contract);
impl Recipe for Prepared {
    fn prepare(&self, _: &Request) -> Result<Contract, Refusal> {
        Ok(self.0.clone())
    }
}

/// The shared step allocator has a 256-byte buffer minimum.
fn step_table_curve(unit: usize, maximum: u64) -> ByteCurve {
    let unit = unit as u64;
    let small = (256 / unit).min(maximum);
    if small == 0 {
        return ByteCurve::linear(unit, unit, maximum);
    }
    let mut curve = ByteCurve::fixed(256, small);
    if small < maximum {
        curve.0.push(BytePiece {
            first: small + 1,
            last: maximum,
            bytes_at_first: (small + 1) * unit,
            bytes_per_page: unit,
            granularity: 1,
            backings: 1,
        });
    }
    curve
}

fn add(
    contract: &mut Contract,
    id: String,
    loc: Location,
    category: Category,
    life: Lifetime,
    curve: ByteCurve,
    activation: &Activation,
) -> Result<()> {
    let first = curve.at(1)?;
    if first == 0 && curve.at(contract.maximum_pages)? == 0 {
        return Ok(());
    }
    let owner = Allocation::buffer(&id, loc, first, life, category, &id);
    let mut component = Component::allocation(owner, curve, false, contract.maximum_pages);
    component.activation = activation.clone();
    contract.components.push(component);
    Ok(())
}

impl Model {
    pub fn open(snapshot: &Path) -> Result<Self> {
        let headers = Checkpoint::open_complete_headers(snapshot)?;
        let model = Qwen4MoeFp8::from_checkpoint(&headers)?;
        let max_context = headers.text_config()["max_position_embeddings"].as_u64().context("max context")?;
        Ok(Self { headers, model, max_context })
    }

    /// Spark ranks serve routed weights only. The RTX attention placement has whole contiguous layers.
    pub fn study(
        &self,
        s: &Shape,
        budgets: Vec<Budget>,
        expert: &ExpertPrograms,
        core: &CorePrograms,
    ) -> Result<Study> {
        ensure!(
            (1..=2).contains(&s.rtx)
                && s.sparks <= 8
                && s.sequences > 0
                && (!s.mtp_on_sparks || s.mtp && s.sparks > 0)
                && matches!(s.prefill_rows, 64 | 128 | 4096),
            "unsupported Qwen4 MoE study shape"
        );
        let cfg = &self.model.geometry;
        let layers = cfg.layers;
        let counts: Vec<_> = match (s.sparks, s.onboard) {
            (0, None) => vec![layers],
            (0, Some(n)) if n != layers => anyhow::bail!("zero Sparks require complete RTX ownership"),
            (_, Some(n)) if n <= layers => vec![n],
            (_, Some(_)) => anyhow::bail!("onboarding exceeds target layers"),
            (_, None) => (0..=layers).collect(),
        };
        let profiles: Vec<Vec<usize>> = if s.rtx == 1 {
            vec![vec![0; layers]]
        } else {
            (1..layers).map(|cut| (0..layers).map(|l| usize::from(l >= cut)).collect()).collect()
        };
        let ctx = Context::resolve(self.max_context, s.context_pin);
        let mut facts = PoolFacts::new(ctx, s.pool_pin, UNIT);
        let cache = qwen_cache_geometry_placed_rows(cfg, &vec![0; layers], s.mtp, GqaRowServingLayout::Fp8, 64)?;
        let mut capacity = 0u64;
        let mut gaps = BTreeSet::from([Unqualified::PhysicalSlotSchedule, Unqualified::DirectMountConcurrency]);
        // Post-weight free samples already include the very arenas this recipe charges.
        for budget in &budgets {
            ensure!(
                !matches!(budget.baseline, Baseline::Sampled { phase, .. } if phase != Phase::Load),
                "{}: expected a pre-upload physical budget",
                budget.id
            );

            if budget.locations.iter().any(|loc| matches!(loc.device, Device::Coordinator(_))) {
                capacity = capacity.checked_add(budget.available()?).context("coordinator capacity overflow")?;
            }
            if matches!(budget.baseline, Baseline::Forecast { .. }) {
                gaps.insert(Unqualified::PhysicalBudget(budget.id.clone()));
            }
        }
        // Every logical unit needs this many coordinator bytes across the physical layer owners.
        facts
            .memory
            .push(PoolMemory { available_bytes: capacity, bytes_per_unit: cache.ranks[0].persistent_unit_bytes });
        let pool = prepare_pool(facts)?;
        let max = pool.ceiling() / UNIT;
        ensure!(max > 0, "no complete QSA allocation unit fits the physical budgets");
        let mut c = Contract {
            phase_order: PhaseOrder::TARGET_THEN_DRAFT,
            spark_reply_formats: None,
            resident_weight_limit: None,
            page_rows: UNIT,
            pool_page_multiple: 1,
            maximum_pages: max,
            gpus: s.rtx,
            variables: vec![
                Variable::AttentionProfiles {
                    layers: (0..layers).collect(),
                    values: profiles
                        .iter()
                        .map(|p| {
                            p.iter().map(|&rank| LayerMode::Whole { gpu: rank as u8, ffn: FfnMode::Owner }).collect()
                        })
                        .collect(),
                },
                Variable::Onboard {
                    layers: (0..layers).collect(),
                    destination: (0..s.rtx as u8).collect(),
                    counts: counts.clone(),
                },
                Variable::Prefill(vec![PrefillShape { rows: s.prefill_rows as u64, waves: 1 }]),
                Variable::Lanes(vec![1]),
            ],
            requires: vec![],
            components: vec![],
        };
        if s.sparks > 0 {
            c.variables.push(Variable::ExpertHome {
                layers: (0..layers).collect(),
                rank_sets: vec![(0..s.sparks as u8).collect()],
            });
        }
        let always = Activation::always();
        let table = (self.model.ple_table_rows as u64) * (cfg.ple_dim / cfg.ple_rows()) as u64;
        ensure!(
            table.checked_add(2) == Some(self.model.source_bytes.ple_table_and_scale),
            "unexpected PLE table scale"
        );
        let ple =
            PleHost::new_with_decode_rows(cfg, s.prefill_rows as u64, 1, (cfg.ple_dim / cfg.ple_rows()) as u64, 64)?;
        for (id, loc, bytes, cat) in [
            ("host-table", Location::HOST, table, Category::Tables),
            ("pinned-staging", Location::PINNED, ple.staging, Category::Staging),
            ("worker", Location::HOST, ple.worker, Category::Staging),
            ("row-cache", Location::HOST, ple.row_cache, Category::Workspace),
        ] {
            add(
                &mut c,
                format!("qwen4moe.ple.{id}"),
                loc,
                cat,
                Lifetime::RESIDENT,
                ByteCurve::fixed(bytes, max),
                &always,
            )?;
        }
        for (choice, owners) in profiles.iter().enumerate() {
            self.core_profile(&mut c, s, owners, core, &Activation::choice(0, choice))?;
        }
        let mut missing = Vec::new();
        for (choice, &prefix) in counts.iter().enumerate() {
            let mut unresolved = BTreeSet::new();
            for (remote, world) in [(false, s.rtx), (true, s.sparks)] {
                for rank in 0..world {
                    let (home, loc, arch, range) = if remote {
                        (
                            ExpertHome::Spark { world, rank },
                            Location { device: Device::Spark(rank as u8), domain: Domain::Managed },
                            121,
                            prefix..layers,
                        )
                    } else {
                        (ExpertHome::Rtx { world, rank }, Location::coordinator(rank as u8), 120, 0..prefix)
                    };
                    let draft_here = s.mtp && remote == s.mtp_on_sparks;
                    let life = if range.is_empty() { DRAFT } else { Lifetime::TARGET };
                    let has_target = !range.is_empty();
                    let arenas = self.model.expert_arenas(home, range, draft_here)?;
                    if arenas.is_empty() {
                        continue;
                    }
                    let act = Activation::choice(1, choice);
                    for a in &arenas {
                        a.add_to_contract(&mut c, act.clone())?;
                    }
                    // The study serializes RTX mounts across ranks on the one coordinator host.
                    // A Spark owns its own managed staging. Each bank ends in its load phase.
                    if remote || rank == 0 {
                        let host = if remote { format!("spark{rank}") } else { "host".into() };
                        for (active, scope, phase) in
                            [(has_target, "target", Phase::Load), (draft_here, "mtp", Phase::DraftLoad)]
                        {
                            if active {
                                arenas[0].add_mount_bank(
                                    &mut c,
                                    &format!("qwen4moe:fp8.mount.{scope}.{host}"),
                                    Lifetime { first: phase, last: phase },
                                    act.clone(),
                                );
                            }
                        }
                    }
                    for (label, rows) in s.slots() {
                        let slot_id = format!("{}.rank{rank}.{label}", if remote { "spark" } else { "rtx" });
                        if remote {
                            arenas[0].add_wire_route_owner(&mut c, &slot_id, rows, life, act.clone())?;
                        }
                        match SlotWorkspace::for_arenas(&expert.offline, &arenas, arch, rows) {
                            Ok(slot) => slot.add_to_contract(&mut c, &slot_id, life, act.clone()),
                            Err(e @ ProgramError::Missing { .. }) => {
                                // Output extent is fixed by the ABI even when the compiled scratch is unavailable.
                                add(
                                    &mut c,
                                    format!("qwen4moe:fp8.{slot_id}.out"),
                                    loc,
                                    Category::Workspace,
                                    life,
                                    ByteCurve::fixed((rows * cfg.hidden * 2) as u64, max),
                                    &act,
                                )?;
                                unresolved.insert(Unqualified::ExpertProgram {
                                    location: loc,
                                    capacity: rows,
                                    reason: e.to_string(),
                                });
                            }
                            Err(e) => return Err(e.into()),
                        }
                    }
                }
            }
            missing.push(unresolved);
        }
        for rank in 0..s.rtx {
            gaps.insert(Unqualified::CoreRouterTopkAndSampler(rank));
            gaps.insert(Unqualified::CoreActivationAndAuxiliaryWorkspaces(rank));
        }
        gaps.insert(Unqualified::HostPrefixAndScheduler);
        if s.vision {
            gaps.insert(Unqualified::BundledVisionTowerAndWorkspace(if s.sparks > 0 {
                Location { device: Device::Spark(0), domain: Domain::Managed }
            } else {
                Location::coordinator(0)
            }));
        }
        let req = Request {
            context: ctx,
            pool: s.pool_pin.map_or(Pin::Auto, Pin::Exact),
            onboard: s.onboard.map_or(Pin::Auto, |n| Pin::Exact(n as u64)),
            prefill: Pin::Auto,
            operation: Operation::Serving,
            resident_weight_limit: None,
            spark_reply_formats: Default::default(),
        };
        let solved = solve_prepared(req, budgets, &Prepared(c), &pool)?;
        let prefix = solved.decisions.onboard_layers.first().context("missing solver onboarding")?.len();
        let choice = counts.iter().position(|&n| n == prefix).context("solver returned undeclared prefix")?;
        gaps.append(&mut missing[choice]);

        let routed_remote = s.sparks > 0 && (prefix < layers || s.mtp_on_sparks);
        for gpu in 0..s.rtx {
            let loc = Location::coordinator(gpu as u8);
            gaps.insert(Unqualified::DeviceContextAndSelectedModuleResidency(loc));
            gaps.insert(Unqualified::CoreWeightUploadStaging(loc));
            if s.graphs {
                gaps.insert(Unqualified::GraphWorkingSet(loc));
            }
            if s.rtx > 1 || routed_remote {
                gaps.insert(Unqualified::TransferSlotsAndCompletions(loc));
            }
        }
        if routed_remote {
            for rank in 0..s.sparks {
                let loc = Location { device: Device::Spark(rank as u8), domain: Domain::Managed };
                gaps.insert(Unqualified::DeviceContextAndSelectedModuleResidency(loc));
                gaps.insert(Unqualified::SparkRankAttestation { rank, world: s.sparks });
                gaps.insert(Unqualified::TransferSlotsAndCompletions(loc));
                if s.graphs {
                    gaps.insert(Unqualified::GraphWorkingSet(loc));
                }
            }
        }
        let geometry = cuteafd_core::ExpertGeometry {
            hidden: cfg.hidden as u32,
            experts: cfg.experts as u32,
            topk: cfg.topk as u32,
            intermediate: cfg.moe_intermediate as u32,
            layers: cfg.layers as u32,
            activation: cuteafd_core::ExpertActivation::SiluUnclamped,
        };
        let mut compact_bf16_frames = Vec::new();
        if s.sparks > 0 && (prefix < layers || s.mtp_on_sparks) {
            for rows in BTreeSet::from([64, s.prefill_rows]) {
                let (request_bytes, combined_reply_bytes) =
                    geometry.compact_wire_bytes(rows as u32, true).context("BF16 wire extent")?;
                compact_bf16_frames.push(WireFrame { rows, request_bytes, combined_reply_bytes });
            }
        }
        Ok(Study {
            known: solved,
            shape: s.clone(),
            target_tokens: pool.target(),
            unqualified: gaps,
            compact_bf16_frames,
        })
    }

    fn core_profile(
        &self,
        c: &mut Contract,
        s: &Shape,
        owners: &[usize],
        core: &CorePrograms,
        act: &Activation,
    ) -> Result<()> {
        let cfg = &self.model.geometry;
        let max = c.maximum_pages;
        let emb = weight_layout::embedding_table_bytes(&self.headers)?;
        for (rank, arena) in weight_layout::coordinator_arenas(
            &self.headers,
            cfg,
            owners,
            s.rtx,
            s.mtp,
            Qwen4Representation::default(),
            emb,
        )? {
            let draft = arena.id() == "qwen4/mtp/rank0";
            let mut components = weight_arena_components(
                &arena,
                Location::coordinator(rank as u8),
                if draft { DRAFT } else { Lifetime::RESIDENT },
                max,
                if draft { MemoryKind::DrafterWeights } else { MemoryKind::Weights },
            )?;
            for component in &mut components {
                component.activation = act.clone();
            }
            c.components.extend(components);
        }
        let target = qwen_cache_geometry_placed_rows(cfg, owners, false, GqaRowServingLayout::Fp8, 64)?;
        let total = qwen_cache_geometry_placed_rows(cfg, owners, s.mtp, GqaRowServingLayout::Fp8, 64)?;
        ensure!(target.logical_unit_rows == UNIT && total.ranks.len() == s.rtx, "unqualified QSA unit geometry");
        for (rank, (a, b)) in target.ranks.iter().zip(&total.ranks).enumerate() {
            let loc = Location::coordinator(rank as u8);
            // The draft's QSA record, saved hidden rows and prefix marks are separate owners.
            for (scope, life, unit, active, mark, replay, fixed) in [
                (
                    "target",
                    Lifetime::TARGET,
                    a.persistent_unit_bytes,
                    a.active_state_per_sequence_bytes,
                    a.retained_mark_bytes,
                    a.speculative_replay_bytes,
                    a.fixed_state_bytes,
                ),
                (
                    "mtp",
                    DRAFT,
                    b.persistent_unit_bytes - a.persistent_unit_bytes,
                    b.active_state_per_sequence_bytes - a.active_state_per_sequence_bytes,
                    b.retained_mark_bytes - a.retained_mark_bytes,
                    b.speculative_replay_bytes - a.speculative_replay_bytes,
                    b.fixed_state_bytes - a.fixed_state_bytes,
                ),
            ] {
                let pooled = ByteCurve::linear(unit, unit, max);
                add(c, format!("qwen4moe.rtx{rank}.{scope}.qsa-kv-and-index"), loc, Category::Kv, life, pooled, act)?;
                for (label, bytes, cat) in [
                    ("sequence-state", active.checked_mul(s.sequences.into()).context("sequence bytes")?, Category::Kv),
                    (
                        "prefix-marks",
                        mark.checked_mul(s.retained_marks.into()).context("mark bytes")?,
                        Category::Prefix,
                    ),
                    ("state-replay", replay, Category::Kv),
                    ("commit-tables", fixed, Category::Kv),
                ] {
                    add(
                        c,
                        format!("qwen4moe.rtx{rank}.{scope}.{label}"),
                        loc,
                        cat,
                        life,
                        ByteCurve::fixed(bytes, max),
                        act,
                    )?;
                }
            }
            let has = |kind| owners.iter().zip(&cfg.attention).any(|(&r, &a)| r == rank && a == kind);
            let ple = cfg.ple_layers.iter().any(|&layer| owners[layer] == rank);
            for (slot, rows) in s.slots() {
                // The shared serial slot uses the larger rectangular decode map.
                let tables = StepTableBytes::new(rows, slot != "prefill", QWEN_UNIT_PAGES, 1, cfg.ple_rows())?;
                for (name, unit) in [("record-page-map", tables.page_table), ("pool-page-map", tables.pool_table)] {
                    add(
                        c,
                        format!("qwen4moe.rtx{rank}.{slot}.{name}"),
                        loc,
                        Category::Workspace,
                        Lifetime::TARGET,
                        step_table_curve(unit, max),
                        act,
                    )?;
                }
                let (general, index) = core.workspace(
                    rows,
                    has(Qwen4Attention::Full) || s.mtp && rank == 0,
                    has(Qwen4Attention::Gdn),
                    ple,
                    rank == 0,
                    s.mtp && rank == 0,
                )?;
                for (name, bytes) in [("program", general), ("index-topk", index)] {
                    add(
                        c,
                        format!("qwen4moe.rtx{rank}.{slot}.{name}-scratch"),
                        loc,
                        Category::Workspace,
                        Lifetime::TARGET,
                        ByteCurve::fixed(bytes, max),
                        act,
                    )?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn shape() -> Shape {
        Shape {
            rtx: 1,
            sparks: 5,
            onboard: Some(0),
            mtp: true,
            mtp_on_sparks: false,
            vision: true,
            graphs: true,
            prefill_rows: 64,
            separate_prefill_slot: false,
            context_pin: None,
            sequences: 1,
            retained_marks: 1,
            pool_pin: None,
        }
    }

    #[test]
    fn physical_slots_reflect_capacity_and_concurrency() {
        let mut s = shape();
        assert_eq!(s.slots(), [("serial", 64)]);
        s.separate_prefill_slot = true;
        assert_eq!(s.slots(), [("decode", 64), ("prefill", 64)]);
        s.separate_prefill_slot = false;
        s.prefill_rows = 4096;
        assert_eq!(s.slots(), [("decode", 64), ("prefill", 4096)]);
    }

    #[test]
    fn page_map_uses_the_step_allocator_minimum_and_full_pool() {
        let curve = step_table_curve(4, 8192);
        for (n, bytes) in [(1, 256), (63, 256), (64, 256), (65, 260), (8192, 32768)] {
            assert_eq!(curve.at(n).unwrap(), bytes);
        }
        assert_eq!(step_table_curve(1024, 8192).at(8192).unwrap(), 8_388_608);
    }

    #[test]
    #[ignore = "requires installed official headers and sealed native expert/nonexpert programs"]
    fn verified_owners_and_missing_working_sets_remain_distinct() -> Result<()> {
        let env = |key| -> Result<PathBuf> { Ok(std::env::var(key)?.into()) };
        let model = Model::open(&env("CUTEAFD_QWEN4_MOE_FP8_SNAPSHOT")?)?;
        let roles = env("CUTEAFD_QWEN4_MOE_ROLE_ROOT")?;
        let native = roles.join("native");
        let expert = ExpertPrograms::open(&native.join("inventory.json"), &native, &roles, true)?;
        let altered = tempfile::tempdir()?;
        let coordinator = altered.path().join("coordinator");
        std::fs::create_dir(&coordinator)?;
        let mut original = std::fs::read(roles.join("coordinator/link-receipt.json"))?;
        original.push(b' ');
        std::fs::write(coordinator.join("link-receipt.json"), original)?;
        let error = ExpertPrograms::open(&native.join("inventory.json"), &native, altered.path(), false)
            .err()
            .context("altered role link receipt must refuse")?;
        ensure!(error.to_string().contains("unqualified role link receipt"), "{error}");
        let core_art = env("CUTEAFD_QWEN4_MOE_CORE_RECEIPTS")?;
        let core = CorePrograms::open(
            &core_art.join("abi.json"),
            &core_art.join("census.json"),
            &env("CUTEAFD_QWEN4_MOE_CORE_SM120")?,
        )?;
        let budget = |id: String, locations, gib| Budget {
            id,
            locations,
            physical_bytes: gib << 30,
            logical_bytes: gib << 30,
            headroom: 0,
            baseline: Baseline::Forecast { occupied: 0, source: "controlled physical extent".into(), assumed: true },
        };
        let s = shape();
        let mut budgets = vec![
            budget("rtx".into(), vec![Location::coordinator(0)], 96u64),
            budget("host".into(), vec![Location::HOST, Location::PINNED], 128),
        ];
        for rank in 0..s.sparks {
            budgets.push(budget(
                format!("spark{rank}"),
                vec![Location { device: Device::Spark(rank as u8), domain: Domain::Managed }],
                121,
            ));
        }
        let mut insufficient = budgets.clone();
        let host = insufficient.iter_mut().find(|b| b.id == "host").unwrap();
        host.logical_bytes = 20_480_458_751;
        let error = model.study(&s, insufficient, &expert, &core).err().context("host table must refuse")?;
        ensure!(error.downcast_ref::<Refusal>().is_some() && error.to_string().contains("host"), "{error}");
        let result = model.study(&s, budgets.clone(), &expert, &core)?;
        assert!(result.known.decisions.onboard_layers[0].is_empty());
        assert!(result.known.pool_tokens >= result.target_tokens);
        assert!(!result.unqualified.iter().any(|gap| matches!(gap, Unqualified::ExpertProgram { .. })));
        let allocations = &result.known.facts.allocations;
        assert_eq!(
            allocations.iter().filter(|a| a.id == "qwen4moe.ple.host-table").map(|a| a.bytes).collect::<Vec<_>>(),
            [20_480_458_752]
        );
        assert_eq!(
            allocations
                .iter()
                .filter(|a| a.id == "qwen4moe:fp8.spark.rank0.serial.scratch")
                .map(|a| a.bytes)
                .collect::<Vec<_>>(),
            [2_572_880]
        );
        use super::super::moe_experts::mount::{SOURCE_STAGING_BYTES, UNIT_STAGING_BYTES};
        for (id, bytes, phase, loc) in [
            ("qwen4moe:fp8.mount.mtp.host.source", SOURCE_STAGING_BYTES, Phase::DraftLoad, Location::HOST),
            ("qwen4moe:fp8.mount.mtp.host.unit", UNIT_STAGING_BYTES, Phase::DraftLoad, Location::PINNED),
            (
                "qwen4moe:fp8.mount.target.spark0.source",
                SOURCE_STAGING_BYTES,
                Phase::Load,
                Location { device: Device::Spark(0), domain: Domain::Managed },
            ),
        ] {
            let found = allocations.iter().find(|a| a.id == id).context("missing direct mount bank")?;
            assert_eq!(
                (found.bytes, found.category, found.lifetime, found.location),
                (bytes as u64, Category::Staging, Lifetime { first: phase, last: phase }, loc)
            );
        }
        assert!(allocations.iter().any(|a| a.id == "qwen4moe:fp8.spark.rank0.serial.wire_routes_bf16"
            && a.bytes == 64 * 8 * 2
            && a.category == Category::Workspace));
        assert!(!allocations.iter().any(|a| a.category == Category::Experts && a.location == Location::coordinator(0)));
        assert!(result.into_admission().is_err());

        let mut wide = s;
        wide.prefill_rows = 4096;
        let wide = model.study(&wide, budgets, &expert, &core)?;
        let missing =
            wide.unqualified.iter().filter(|g| matches!(g, Unqualified::ExpertProgram { capacity: 4096, .. })).count();
        assert_eq!(missing, 5);
        assert!(wide
            .known
            .facts
            .allocations
            .iter()
            .any(|a| a.id == "qwen4moe:fp8.spark.rank0.prefill.out" && a.bytes == 16_777_216));
        assert_eq!(wide.compact_bf16_frames.last().unwrap().combined_reply_bytes, 96 + 4096 * (4 + 4096));
        Ok(())
    }
}
