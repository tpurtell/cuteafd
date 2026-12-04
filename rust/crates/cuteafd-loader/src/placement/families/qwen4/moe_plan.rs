//! Qwen4-MoE FP8 on the shared planner: a pre-upload recipe of the verified owners.
//! Missing runtime ownership is reported separately and cannot be mistaken for serving admission.
mod core;
mod expert;
pub use self::core::CorePrograms;
use super::{
    host::{
        mtp_pinned_logits_bytes, pinned_logits_bytes_rows, prefix_geometry, prefix_quota, scoring_logits_bytes_rows,
        HostMemory, PleHost, QwenHost, UploadInputs,
    },
    moe_experts::{
        programs::{ProgramError, SlotWorkspace},
        ExpertArena, ExpertHome,
    },
};
use crate::{
    families::qwen4::{
        moe_fp8::Qwen4MoeFp8, resident::Qwen4Representation, weight_layout, Qwen4Attention, Qwen4Config,
        StepTableBytes,
    },
    placement::{planner::*, prepare_pool, FfnMode, LayerMode, PoolFacts, PoolMemory, PoolPolicy, ResidentWeights},
    plan::checkpoint::Checkpoint,
    serving_capacity::qwen_graphs::{
        qwen_cache_geometry_placed_rows, qwen_workspace_bytes, QWEN_UNIT_PAGES, QWEN_UNIT_ROWS,
    },
};
use anyhow::{ensure, Context as _, Result};
use cuteafd_core::{
    memory_layout::{Category, MemoryKind},
    GqaRowServingLayout,
};
pub use expert::ExpertPrograms;
use std::{collections::BTreeSet, path::Path};

const UNIT: u64 = QWEN_UNIT_ROWS as u64;
/// Rows of one decode or verify step.
const DECODE_ROWS: usize = 64;
const DRAFT: Lifetime = Lifetime { first: Phase::DraftLoad, last: Phase::Growth };
/// The shared step allocator's smallest device buffer.
const STEP_BUFFER_MINIMUM: u64 = 256;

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
    /// Retained checkpoint bytes per coordinator. Unset uses the shared default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resident_weight_limit: Option<u64>,
    /// Host prefix tier quota as `--host-cache-bytes` states it: unset is automatic, zero disables it.
    #[serde(default)]
    pub host_cache_bytes: Option<u64>,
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
    /// A second owner's router, route and logit rows. One coordinator prices them in its step planes.
    CoreRouterTopkAndSampler(usize),
    /// A second owner's step planes, and any MTP terminal rows and separate MTP step.
    CoreActivationAndAuxiliaryWorkspaces(usize),
    DeviceContextAndSelectedModuleResidency(Location),
    GraphWorkingSet(Location),
    TransferSlotsAndCompletions(Location),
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
    /// The solve over the proved owners only: an upper bound on what serving could admit.
    pub fn known(&self) -> &ResolvedPlan {
        &self.known
    }

    /// Owners the shape still lacks; admission refuses while any remains.
    pub fn unqualified(&self) -> &BTreeSet<Unqualified> {
        &self.unqualified
    }

    pub fn into_admission(self) -> Result<ResolvedPlan, Incomplete> {
        if self.unqualified.is_empty() {
            Ok(self.known)
        } else {
            Err(Incomplete(self.unqualified))
        }
    }
}

/// The sealed qualification inputs of one native qwen4moe build, installed together
/// beside its PROGRAMS.json: `roles/{coordinator,spark}` with their link receipts,
/// `roles/native/inventory.json` with the offline expert receipts, and
/// `core/{abi.json,census.json,sm120/}` for the nonexpert exports.
pub struct ProgramKit(std::path::PathBuf);

impl ProgramKit {
    pub const DIRECTORY: &'static str = "qwen4moe";

    /// The kit installed beside `manifest`, if present.
    pub fn beside(manifest: &Path) -> Option<Self> {
        let root = manifest.parent()?.join(Self::DIRECTORY);
        root.is_dir().then_some(Self(root))
    }

    pub fn root(&self) -> &Path {
        &self.0
    }

    /// Open both program sets. Spark role receipts are required only when a Spark serves experts.
    pub fn open(&self, spark: bool) -> Result<(ExpertPrograms, CorePrograms)> {
        let roles = self.0.join("roles");
        let native = roles.join("native");
        let expert = ExpertPrograms::open(&native.join("inventory.json"), &native, &roles, spark)
            .with_context(|| format!("{}: expert programs", self.0.display()))?;
        let core = self.0.join("core");
        let core = CorePrograms::open(&core.join("abi.json"), &core.join("census.json"), &core.join("sm120"))
            .with_context(|| format!("{}: core programs", self.0.display()))?;
        Ok((expert, core))
    }
}

pub struct Model {
    headers: Checkpoint,
    model: Qwen4MoeFp8,
    max_context: u64,
}

/// A page map grows with the pool above the step allocator's buffer minimum.
fn step_table_curve(unit: usize, maximum: u64) -> ByteCurve {
    let unit = unit as u64;
    let small = (STEP_BUFFER_MINIMUM / unit).min(maximum);
    if small == 0 {
        return ByteCurve::linear(unit, unit, maximum);
    }
    let mut curve = ByteCurve::fixed(STEP_BUFFER_MINIMUM, small);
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

/// Every plane of one shared Qwen step workspace (`qwen_workspace_bytes`) other than the
/// program scratch, index top-k scratch and the two page maps, which are separate owners:
/// hyper-connection streams, residual and attention planes, router logits and routes,
/// position tables, PLE gather rows, vocabulary logits and the sampler's device rows.
fn step_planes(
    cfg: &Qwen4Config,
    rows: usize,
    decode: bool,
    mapped_ple_row_bytes: Option<u64>,
    general: u64,
    index: u64,
) -> u64 {
    let rows = rows as u64;
    qwen_workspace_bytes(cfg, rows, decode, if decode { rows } else { 1 }, 0, mapped_ple_row_bytes, general, index)
        - general.max(STEP_BUFFER_MINIMUM)
        - index.max(STEP_BUFFER_MINIMUM)
        - 2 * STEP_BUFFER_MINIMUM
}

impl Model {
    pub fn open(snapshot: &Path) -> Result<Self> {
        let headers = Checkpoint::open_complete_headers(snapshot)?;
        let model = Qwen4MoeFp8::from_checkpoint(&headers)?;
        let max_context = headers.text_config()["max_position_embeddings"].as_u64().context("max context")?;
        Ok(Self { headers, model, max_context })
    }

    /// Admit the known owners of one shape through the family recipe.
    pub fn study(
        &self,
        s: &Shape,
        budgets: Vec<Budget>,
        expert: &ExpertPrograms,
        core: &CorePrograms,
    ) -> Result<Study> {
        QwenMoe::new(self, s, budgets, expert, core)?.admit()
    }
}

/// The shared Qwen coordinator host owners, by the formulas the live Qwen engine admits:
/// the preloaded PLE table with its mapped-row owners, every attention owner's retained
/// step uploads, pinned and scoring logits and the host prefix tier. Spark transport and
/// a bundled tower's media cache stay with their own unqualified owners.
fn host_owners(
    cfg: &Qwen4Config,
    s: &Shape,
    table: u64,
    memory: HostMemory,
    context: u64,
    remote: bool,
) -> Result<QwenHost> {
    let vocab = cfg.vocab_size as u64;
    let mapped = cfg.ple_layers.first().is_some_and(|&layer| layer < cfg.layers);
    ensure!(mapped, "Qwen4 MoE requires its checkpoint PLE table");
    let ple = PleHost::new_with_decode_rows(
        cfg,
        s.prefill_rows as u64,
        1,
        (cfg.ple_dim / cfg.ple_rows()) as u64,
        DECODE_ROWS,
    )?;
    let uploads = UploadInputs {
        prefill_rows: s.prefill_rows,
        waves: 1,
        spark: remote,
        mtp: s.mtp && cfg.mtp_layers > 0,
        ple_ids: false,
        packed_decode_tables: s.rtx == 1,
    };
    let (bounds, mtp_upload) = uploads.bounds_with_decode_rows(cfg, DECODE_ROWS)?;
    let (prefix_quota, prefix_chunk) = if s.host_cache_bytes == Some(0) {
        (0, 0)
    } else {
        prefix_quota(
            prefix_geometry(cfg, cfg.layers, s.mtp, GqaRowServingLayout::Fp8)?,
            s.host_cache_bytes,
            context,
            s.sequences.into(),
            memory.total,
        )?
    };
    Ok(QwenHost {
        memory,
        ple: Some(ple),
        uploads: vec![bounds; s.rtx],
        mtp_upload,
        pinned_logits: pinned_logits_bytes_rows(s.rtx, vocab, DECODE_ROWS)?,
        mtp_pinned_logits: mtp_pinned_logits_bytes(false, uploads.mtp, vocab)?,
        scoring_logits: scoring_logits_bytes_rows(s.prefill_rows as u64, vocab, DECODE_ROWS)?,
        prefix_quota,
        prefix_chunk,
        loaded_media_cache: 0,
        host_embedding: 0,
        // A fully preloaded table never starts the process table reactor.
        table_reactor: 0,
        preloaded_tables: table,
        spark: [0; 3],
    })
}

/// The routed sets one physical rank holds for one onboarded prefix.
struct RankExperts {
    remote: bool,
    rank: usize,
    location: Location,
    arch: u32,
    arenas: Vec<ExpertArena>,
    has_target: bool,
    draft_here: bool,
}

impl RankExperts {
    fn slot_id(&self, label: &str) -> String {
        format!("{}.rank{}.{label}", if self.remote { "spark" } else { "rtx" }, self.rank)
    }

    fn lifetime(&self) -> Lifetime {
        if self.has_target {
            Lifetime::TARGET
        } else {
            DRAFT
        }
    }
}

/// The Qwen4 MoE recipe over the shared planner. It states the legal attention cuts,
/// onboarded prefixes and every verified owner; the pool, the cut and the prefix are
/// the solver's decisions. Spark ranks serve routed weights only and the RTX attention
/// placement has whole contiguous layers.
pub struct QwenMoe<'a> {
    model: &'a Model,
    shape: &'a Shape,
    expert: &'a ExpertPrograms,
    core: &'a CorePrograms,
    budgets: Vec<Budget>,
    context: Context,
    pool: PoolPolicy,
    /// Legal onboarded prefixes in `Variable::Onboard` choice order.
    counts: Vec<usize>,
    /// Legal layer owners in `Variable::AttentionProfiles` choice order.
    profiles: Vec<Vec<usize>>,
}

impl<'a> QwenMoe<'a> {
    pub fn new(
        model: &'a Model,
        shape: &'a Shape,
        budgets: Vec<Budget>,
        expert: &'a ExpertPrograms,
        core: &'a CorePrograms,
    ) -> Result<Self> {
        let s = shape;
        ensure!(
            (1..=2).contains(&s.rtx)
                && s.sparks <= 8
                && s.sequences > 0
                && (!s.mtp_on_sparks || s.mtp && s.sparks > 0)
                && matches!(s.prefill_rows, 64 | 128 | 4096),
            "unsupported Qwen4 MoE study shape"
        );
        let cfg = &model.model.geometry;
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
        let context = Context::resolve(model.max_context, s.context_pin);
        let mut facts = PoolFacts::new(context, s.pool_pin, UNIT);
        let cache = qwen_cache_geometry_placed_rows(cfg, &vec![0; layers], s.mtp, GqaRowServingLayout::Fp8, 64)?;
        let mut capacity = 0u64;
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
        }
        // Every logical unit needs this many coordinator bytes across the physical layer owners.
        facts
            .memory
            .push(PoolMemory { available_bytes: capacity, bytes_per_unit: cache.ranks[0].persistent_unit_bytes });
        let pool = prepare_pool(facts)?;
        ensure!(pool.ceiling() / UNIT > 0, "no complete QSA allocation unit fits the physical budgets");
        Ok(Self { model, shape, expert, core, budgets, context, pool, counts, profiles })
    }

    fn maximum_pages(&self) -> u64 {
        self.pool.ceiling() / UNIT
    }

    pub fn request(&self) -> Request {
        let s = self.shape;
        Request {
            context: self.context,
            pool: s.pool_pin.map_or(Pin::Auto, Pin::Exact),
            onboard: s.onboard.map_or(Pin::Auto, |n| Pin::Exact(n as u64)),
            prefill: Pin::Auto,
            operation: Operation::Serving,
            resident_weight_limit: Some(s.resident_weight_limit.map_or(ResidentWeights::DEFAULT_LIMIT, ResidentWeights)),
            spark_reply_formats: Default::default(),
        }
    }

    fn rank_experts(&self, prefix: usize) -> Result<Vec<RankExperts>> {
        let s = self.shape;
        let layers = self.model.model.geometry.layers;
        let mut ranks = Vec::new();
        for (remote, world) in [(false, s.rtx), (true, s.sparks)] {
            for rank in 0..world {
                let (home, location, arch, range) = if remote {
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
                let has_target = !range.is_empty();
                let arenas = self.model.model.expert_arenas(home, range, draft_here)?;
                if !arenas.is_empty() {
                    ranks.push(RankExperts { remote, rank, location, arch, arenas, has_target, draft_here });
                }
            }
        }
        Ok(ranks)
    }

    /// Slots of the solved prefix whose compiled expert scratch is not installed.
    fn missing_programs(&self, prefix: usize) -> Result<BTreeSet<Unqualified>> {
        let mut missing = BTreeSet::new();
        for rank in self.rank_experts(prefix)? {
            for (_, rows) in self.shape.slots() {
                match SlotWorkspace::for_arenas(&self.expert.offline, &rank.arenas, rank.arch, rows) {
                    Ok(_) => {}
                    Err(e @ ProgramError::Missing { .. }) => {
                        missing.insert(Unqualified::ExpertProgram {
                            location: rank.location,
                            capacity: rows,
                            reason: e.to_string(),
                        });
                    }
                    Err(e) => return Err(e.into()),
                }
            }
        }
        Ok(missing)
    }

    fn contract(&self) -> Result<Contract> {
        let s = self.shape;
        let cfg = &self.model.model.geometry;
        let layers = cfg.layers;
        let max = self.maximum_pages();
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
                    values: self
                        .profiles
                        .iter()
                        .map(|p| {
                            p.iter().map(|&rank| LayerMode::Whole { gpu: rank as u8, ffn: FfnMode::Owner }).collect()
                        })
                        .collect(),
                },
                Variable::Onboard {
                    layers: (0..layers).collect(),
                    destination: (0..s.rtx as u8).collect(),
                    counts: self.counts.clone(),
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
        let table = (self.model.model.ple_table_rows as u64) * (cfg.ple_dim / cfg.ple_rows()) as u64;
        ensure!(
            table.checked_add(2) == Some(self.model.model.source_bytes.ple_table_and_scale),
            "unexpected PLE table scale"
        );
        let host = self.budgets.iter().find(|b| b.locations.contains(&Location::HOST)).context("host budget")?;
        let memory = HostMemory { total: host.physical_bytes, available: host.available()? };
        let context = match self.context.pin {
            Pin::Exact(tokens) => tokens,
            Pin::Auto => self.context.maximum,
        };
        for (choice, owners) in self.profiles.iter().enumerate() {
            self.model.core_profile(&mut c, s, owners, self.core, &Activation::choice(0, choice))?;
        }
        for (choice, &prefix) in self.counts.iter().enumerate() {
            let act = Activation::choice(1, choice);
            let remote = s.sparks > 0 && (prefix < layers || s.mtp_on_sparks);
            for mut component in host_owners(cfg, s, table, memory, context, remote)?.components(max)? {
                component.activation = act.clone();
                c.components.push(component);
            }
            for rank in self.rank_experts(prefix)? {
                for a in &rank.arenas {
                    a.add_to_contract(&mut c, act.clone())?;
                }
                // RTX mounts are serialized across ranks on the one coordinator host.
                // A Spark owns its own managed staging. Each bank ends in its load phase.
                if rank.remote || rank.rank == 0 {
                    let host = if rank.remote { format!("spark{}", rank.rank) } else { "host".into() };
                    for (active, scope, phase) in
                        [(rank.has_target, "target", Phase::Load), (rank.draft_here, "mtp", Phase::DraftLoad)]
                    {
                        if active {
                            rank.arenas[0].add_mount_bank(
                                &mut c,
                                &format!("qwen4moe:fp8.mount.{scope}.{host}"),
                                Lifetime { first: phase, last: phase },
                                act.clone(),
                            );
                        }
                    }
                }
                let life = rank.lifetime();
                for (label, rows) in s.slots() {
                    let slot_id = rank.slot_id(label);
                    rank.arenas[0].add_wire_route_owner(&mut c, &slot_id, rows, life, act.clone())?;
                    match SlotWorkspace::for_arenas(&self.expert.offline, &rank.arenas, rank.arch, rows) {
                        Ok(slot) => slot.add_to_contract(&mut c, &slot_id, life, act.clone()),
                        // Output extent is fixed by the ABI even when the compiled scratch is unavailable.
                        Err(ProgramError::Missing { .. }) => add(
                            &mut c,
                            format!("qwen4moe:fp8.{slot_id}.out"),
                            rank.location,
                            Category::Workspace,
                            life,
                            ByteCurve::fixed((rows * cfg.hidden * 2) as u64, max),
                            &act,
                        )?,
                        Err(e) => return Err(e.into()),
                    }
                }
            }
        }
        Ok(c)
    }

    /// Solve the known owners and name every owner the shape still lacks.
    pub fn admit(&self) -> Result<Study> {
        let s = self.shape;
        let cfg = &self.model.model.geometry;
        let layers = cfg.layers;
        let mut gaps = BTreeSet::from([Unqualified::PhysicalSlotSchedule, Unqualified::DirectMountConcurrency]);
        for budget in &self.budgets {
            if matches!(budget.baseline, Baseline::Forecast { .. }) {
                gaps.insert(Unqualified::PhysicalBudget(budget.id.clone()));
            }
        }
        let solved = solve_prepared(self.request(), self.budgets.clone(), self, &self.pool)?;
        let prefix = solved.decisions.onboard_layers.first().context("missing solver onboarding")?.len();
        ensure!(self.counts.contains(&prefix), "solver returned undeclared prefix");
        gaps.append(&mut self.missing_programs(prefix)?);
        // One coordinator's step workspaces are the shared engine's planes. A second owner's
        // logit and landing rows, and the MTP terminal rows and step, have no verified schedule.
        for rank in 0..s.rtx {
            if s.rtx > 1 {
                gaps.insert(Unqualified::CoreRouterTopkAndSampler(rank));
            }
            if s.rtx > 1 || s.mtp {
                gaps.insert(Unqualified::CoreActivationAndAuxiliaryWorkspaces(rank));
            }
        }
        if s.vision {
            gaps.insert(Unqualified::BundledVisionTowerAndWorkspace(if s.sparks > 0 {
                Location { device: Device::Spark(0), domain: Domain::Managed }
            } else {
                Location::coordinator(0)
            }));
        }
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
        if routed_remote {
            for rows in BTreeSet::from([64, s.prefill_rows]) {
                let (request_bytes, combined_reply_bytes) =
                    geometry.compact_wire_bytes(rows as u32, true).context("BF16 wire extent")?;
                compact_bf16_frames.push(WireFrame { rows, request_bytes, combined_reply_bytes });
            }
        }
        Ok(Study {
            known: solved,
            shape: s.clone(),
            target_tokens: self.pool.target(),
            unqualified: gaps,
            compact_bf16_frames,
        })
    }
}

impl Recipe for QwenMoe<'_> {
    fn prepare(&self, request: &Request) -> Result<Contract, Refusal> {
        if request.context != self.context {
            return Err(Refusal::InvalidFact("Qwen4 MoE request differs from the prepared context".into()));
        }
        self.contract().map_err(|error| match error.downcast::<Refusal>() {
            Ok(refusal) => refusal,
            Err(error) => Refusal::InvalidFact(format!("Qwen4 MoE recipe: {error:#}")),
        })
    }
}

impl Model {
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
                // The step allocator backs even an unused scratch with its minimum buffer.
                let mut owners = vec![
                    ("program-scratch", general.max(STEP_BUFFER_MINIMUM)),
                    ("index-topk-scratch", index.max(STEP_BUFFER_MINIMUM)),
                ];
                if s.rtx == 1 {
                    let mapped = (!cfg.ple_layers.is_empty()).then_some((cfg.ple_dim / cfg.ple_rows()) as u64);
                    owners.push(("step-planes", step_planes(cfg, rows, slot != "prefill", mapped, general, index)));
                }
                for (name, bytes) in owners {
                    add(
                        c,
                        format!("qwen4moe.rtx{rank}.{slot}.{name}"),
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
            resident_weight_limit: None,
            host_cache_bytes: None,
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
    fn step_planes_and_named_scratch_sum_to_the_shared_step_workspace() -> Result<()> {
        let cfg = Qwen4Config::from_moe_hf(&serde_json::from_str(include_str!(
            "../../../../tests/fixtures/qwen4_moe_text_config.json"
        ))?)?;
        let mapped = Some((cfg.ple_dim / cfg.ple_rows()) as u64);
        for (rows, decode) in [(64, true), (128, true), (64, false), (128, false), (4096, false)] {
            for (general, index) in [(0, 0), (1 << 20, 0), (3 << 20, 5 << 20)] {
                let planes = step_planes(&cfg, rows, decode, mapped, general, index);
                let logits = if decode { rows as u64 } else { 1 };
                assert_eq!(
                    planes + general.max(256) + index.max(256) + 2 * 256,
                    qwen_workspace_bytes(&cfg, rows as u64, decode, logits, 0, mapped, general, index)
                );
                // Router logits, both route planes and the vocabulary rows are inside the planes.
                let routed = rows as u64 * (cfg.experts + 2 * cfg.topk) as u64 * 4;
                assert!(planes > routed + logits * cfg.vocab_size as u64 * 4);
            }
        }
        Ok(())
    }

    #[test]
    fn host_owners_are_the_shared_qwen_host_ledger() -> Result<()> {
        let cfg = Qwen4Config::from_moe_hf(&serde_json::from_str(include_str!(
            "../../../../tests/fixtures/qwen4_moe_text_config.json"
        ))?)?;
        let memory = HostMemory { total: 128 << 30, available: 120 << 30 };
        let table = 1 << 30;
        let owners = |s: &Shape| -> Result<Vec<Component>> {
            Ok(host_owners(&cfg, s, table, memory, 262_144, true)?.components(4096)?)
        };
        let allocation = |components: &[Component], id: &str| {
            components.iter().find_map(|c| match &c.kind {
                ComponentKind::Allocation { template, .. } if template.id == id => {
                    Some((template.location, template.category, c.bytes.at(1).unwrap()))
                }
                _ => None,
            })
        };
        let mut s = shape();
        let auto = owners(&s)?;
        assert_eq!(
            allocation(&auto, "qwen.host.tables.preloaded"),
            Some((Location::HOST, Category::Tables, table))
        );
        for id in ["qwen.host.ple.staging", "qwen.host.ple.worker", "qwen.host.ple.row_cache"] {
            assert!(allocation(&auto, id).is_some(), "missing {id}");
        }
        assert_eq!(
            allocation(&auto, "qwen.host.logits.pinned").map(|(_, _, bytes)| bytes),
            Some(pinned_logits_bytes_rows(1, cfg.vocab_size as u64, DECODE_ROWS)?)
        );
        assert_eq!(
            allocation(&auto, "qwen.host.logits.scoring").map(|(_, _, bytes)| bytes),
            Some(scoring_logits_bytes_rows(64, cfg.vocab_size as u64, DECODE_ROWS)?)
        );
        let uploads = |components: &[Component]| {
            components.iter().filter(|c| matches!(c.kind, ComponentKind::Allowance(_))).count()
        };
        assert_eq!(uploads(&auto), 2);
        let prefix = |components: &[Component]| {
            components
                .iter()
                .filter_map(|c| match &c.kind {
                    ComponentKind::Allocation { template, .. } if template.category == Category::Prefix => {
                        Some(c.bytes.at(1).unwrap())
                    }
                    _ => None,
                })
                .sum::<u64>()
        };
        assert!(prefix(&auto) > 0);
        assert!(!auto.iter().any(|c| matches!(&c.kind,
            ComponentKind::Allocation { template, .. } if template.category == Category::Transport)));
        s.host_cache_bytes = Some(0);
        assert_eq!(prefix(&owners(&s)?), 0);
        s.rtx = 2;
        assert_eq!(uploads(&owners(&s)?), 4);
        Ok(())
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
        if let Ok(old_roles) = env("CUTEAFD_QWEN4_MOE_OLD_ROLE_ROOT") {
            let old_native = old_roles.join("native");
            let error = ExpertPrograms::open(&old_native.join("inventory.json"), &old_native, &old_roles, true)
                .err()
                .context("legacy 13-program role link receipt must refuse")?;
            ensure!(error.to_string().contains("unqualified role link receipt"), "{error}");
        }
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
            allocations.iter().filter(|a| a.id == "qwen.host.tables.preloaded").map(|a| a.bytes).collect::<Vec<_>>(),
            [20_480_458_752]
        );
        for id in ["qwen.host.ple.staging", "qwen.host.logits.pinned", "qwen.host.logits.scoring", "qwen.host.prefix.0"] {
            assert!(allocations.iter().any(|a| a.id == id), "missing shared host owner {id}");
        }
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

        let mut wide = s.clone();
        wide.prefill_rows = 4096;
        let wide = model.study(&wide, budgets.clone(), &expert, &core)?;
        let missing =
            wide.unqualified.iter().filter(|g| matches!(g, Unqualified::ExpertProgram { capacity: 4096, .. })).count();
        assert_eq!(missing, 0);
        for rank in 0..5 {
            assert!(wide.known.facts.allocations.iter().any(|a| {
                a.id == format!("qwen4moe:fp8.spark.rank{rank}.prefill.scratch") && a.bytes == 164_409_296
            }));
            assert!(wide.known.facts.allocations.iter().any(|a| {
                a.id == format!("qwen4moe:fp8.spark.rank{rank}.prefill.out") && a.bytes == 16_777_216
            }));
        }
        assert_eq!(wide.compact_bf16_frames.last().unwrap().combined_reply_bytes, 96 + 4096 * (4 + 4096));

        let mut mid = s;
        mid.prefill_rows = 128;
        let mid = model.study(&mid, budgets, &expert, &core)?;
        assert!(!mid.unqualified.iter().any(|g| matches!(g, Unqualified::ExpertProgram { .. })));
        assert!(mid
            .known
            .facts
            .allocations
            .iter()
            .any(|a| a.id == "qwen4moe:fp8.spark.rank0.prefill.scratch" && a.bytes == 5_141_712));
        Ok(())
    }
}
