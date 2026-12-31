//! The engine, the host's side and the scheduler's backend of a small Ling-3.3-flash on the CPU fixture, on one GPU or on
//! two: every allocation, binding, table and launch is the real one, only the kernels compute nothing.
//!
//! What stands in for something that is not there yet is here and in [`Host::on_fixture`]: experts that do nothing (the cards'
//! loader), a memory plan without owners, and [`dense_card`] for the loader's `DenseCore::resolve`, whose catalog refuses
//! a model of this size.
use super::*;
use anyhow::bail;
use crate::families::ling33::{
    engine::{Part, Plan},
    host::Taps,
    layers::{Buf, Kernel, Op, Schedule, Shape, Table, Value as Field},
    memory::row_bytes,
    pools::UNIT_PAGES,
    prefix::{tests::on_the_cards, Keep, Kept},
    programs::{commit_name, name, names, scalars, Rank, Route, COMMIT_POINTERS, LIVE},
    weights::{mount_host_bytes, tests::{config, mixed_gates, mounted, official_of, package_of, package_with_gates, plan_over as dense_plan, Package, Planned, BPW2, BPW4}, Weights},
};
use crate::shared::{fitq2_staging::HostArenaSink, memory::{device::Device, weight_arena::DeviceWeightArena, TEST_ARENA}, prefix::view};
use cuteafd_core::MlaKvLayout;
use cuteafd_ffi::{draft_projection::ProjectionOutput, native_library_lifetime_fixture::Fixture, programs::{Programs, Scalar}, projected_kda::StateDtype, CuteafdDeviceBuffer as Buffer,
    LIVE_ROWS_POINTER};
use cuteafd_loader_ling33::families::ling33::{
    cache::{CacheLayout, KdaState, MlaOwners, StateLayout, PAGE_ROWS},
    dense::{DenseCard, DensePrecision},
    programs::{StepPrograms, Twins},
    step::{StepLayout, StepShape},
    testing::{dense_programs_of, fp8_programs_of, official_config},
    Ling33Config,
};
use cuteafd_loader_placement::{placement::planner, plan::fitq_prefill::Policy};
use serde_json::{json, Value};
use std::{collections::{BTreeMap, BTreeSet}, sync::Arc};

pub(in crate::families::ling33) const SLOTS: usize = 4;
const DECODE: usize = 64;
const UNIT: usize = 256;
const CONTEXT: usize = 4096;
/// Record pages.
const PAGES: usize = 128;
const SCRATCH: usize = 1 << 20;
/// What the dense FP8 programs of [`fp8_programs_of`] take.
const FP8_SCRATCH: usize = 256;
/// Prefix marks that the states are laid out for.
pub(in crate::families::ling33) const MARKS: usize = 3;
const RANK: Rank = rank(1, 0);

const fn rank(gpus: usize, gpu: usize) -> Rank { rank_of(gpus, gpu, MlaKvLayout::Fp8) }

const fn rank_of(gpus: usize, gpu: usize, kv: MlaKvLayout) -> Rank { Rank { gpus, gpu, kv, state: StateDtype::Float32 } }

/// What a fixture is built for.
#[derive(Clone, Copy)]
pub(in crate::families::ling33) struct Setup {
    pub gpus: usize,
    /// Prefill units in flight.
    pub waves: usize,
    /// Changes the planned step buffers of a GPU before the engine sees them.
    pub plan: fn(usize, StepLayout) -> StepLayout,
    /// Prefix marks that the plan has on every card: [`MARKS`], or none for a launch that keeps no snapshots.
    pub marks: usize,
    /// Layers whose experts are with Sparks that are not there ([`Host::on_fixture`]).
    pub sparks: &'static [usize],
    pub kv: MlaKvLayout,
}

/// Use the same per-card program and scratch resolution as the full catalog.
fn dense_card(manifest: &Value, planned: &Planned, shape: &StepShape, precision: DensePrecision) -> Result<DenseCard> {
    let plan = DenseCard::resolve_staging(&planned.staging, manifest, shape, precision, Twins::Listed)?;
    Ok(DenseCard { arena: planned.arena.clone(), staging: planned.staging.clone(), plain8_rot64: Vec::new(),
        plain8_rot64_scratch: 0, fp8: planned.fp8.clone(),
        fp8_scratch: if planned.fp8.is_empty() { 0 } else { FP8_SCRATCH }, scratch: plan.scratch, head_scratch: plan.head_scratch,
        stacks: plan.stacks, unstacked_pairs: plan.unstacked_pairs, joined_bytes: plan.joined_bytes,
        decoded_host_bytes: 0, exact_mount_host_bytes: 0 })
}

/// A plan that charges nobody. Nothing here compares it with what was allocated.
fn empty_plan() -> planner::ResolvedPlan {
    use planner::{Decisions, Facts, Operation, PhaseOrder, Pin, PrefillShape, Request, ResolvedPlan};
    let request = Request { context: (CONTEXT as u64).into(), pool: Pin::Auto, onboard: Pin::Auto, prefill: Pin::Auto, operation: Operation::Serving,
        resident_weight_limit: None, spark_reply_formats: Default::default() };
    let decisions = Decisions { attention: Vec::new(), onboard_layers: Vec::new(), expert_homes: BTreeMap::new(), embedding: None, draft_home: None,
        draft_traffic_bytes_per_cycle: 0, head_home: None, intake_home: None, encoder: None, prefill: PrefillShape { rows: UNIT as u64, waves: 1 },
        lanes: 1, spark_reply_formats: None };
    let facts = Facts { phase_order: PhaseOrder::TARGET_THEN_DRAFT, resident_weights: Vec::new(), allocations: Vec::new(), deferred: Vec::new(),
        sequential: Vec::new(), reservations: Vec::new(), allowances: Vec::new(), driver_page_tables: Vec::new(), allocation_granularity: Vec::new() };
    ResolvedPlan { pool_policy: None, encoder_diagnostics: Vec::new(), request, decisions, pool_tokens: (PAGES * PAGE_ROWS) as u64,
        pool_page_rows: PAGE_ROWS as u64, budgets: Vec::new(), facts, phases: Vec::new() }
}

/// The seals of BMS records, as the export names and describes them.
fn seal_programs(kv: MlaKvLayout, entry: impl Fn(&str, Vec<&str>, Vec<&str>, usize, Value) -> Value) -> Vec<Value> {
    use cuteafd_core::{MlaBmsNames, MlaBmsProgram, MlaSealOwner};
    let Some(owner) = MlaSealOwner::new(kv, true) else { return Vec::new() };
    MlaBmsProgram::ALL.into_iter().map(|program| entry(&owner.name("ling33", program, MlaBmsNames::Tag), program.pointers().to_vec(),
        program.scalars().iter().map(|&(_, kind)| kind).collect(), Route::Prefill.capacity(), owner.geometry(program))).collect()
}

/// The step's programs of the small model, as the fixture registers them: the operands and scalars of the launch list, and what
/// the export of the official model attests for each kind of program. `replay`: bytes of a KDA layer's replay rows.
pub(in crate::families::ling33) fn step_programs(cfg: &Ling33Config, rank: Rank, replay: usize) -> Result<Vec<Value>> {
    let official = Ling33Config::from_hf(&official_config())?;
    let receipts: Value = serde_json::from_str(include_str!("programs/receipts.json"))?;
    let receipts = receipts["programs"].as_array().context("receipts")?;
    let decode = Route::decode(DECODE)?;
    let attested = |wanted: &dyn Fn(Route) -> String, route: Route| [route, decode, Route::Prefill].into_iter().find_map(|route| {
        let wanted = wanted(route);
        receipts.iter().find(|receipt| receipt["base_program"] == wanted.as_str()).map(|receipt| receipt["geometry"].clone())
    }).unwrap_or_else(|| json!({}));
    let table = Table { offset: 0, width: 1, stride: 1 };
    let shape = Shape { first: 0, rows: 1, spec: false, pages: table, pools: table };
    let entry = |name: &str, pointers: Vec<&str>, kinds: Vec<&str>, capacity: usize, geometry: Value| json!({"name": name,
        "pointers": pointers.iter().map(|name| json!({"name": name})).collect::<Vec<_>>(),
        "scalars": kinds.iter().map(|kind| json!({"type": kind})).collect::<Vec<_>>(),
        "capacity_rows": capacity, "geometry": geometry, "scratch_bytes_at_capacity": {"scratch": SCRATCH}});
    let mut out = BTreeMap::new();
    for route in [decode, Route::Prefill] {
        for op in &Schedule::over(cfg, rank.gpus, MlaOwners::ByTurns, &[], rank.kv).ops {
            let Op::Program { kernel, pointers, scalars: values } = op else { continue };
            let name = name(cfg, *kernel, route, rank);
            // Nor for BMS records. Those of FP8 stand in for them, with the pages and records of the layout.
            let known = if rank.kv.is_bms() { Rank { kv: MlaKvLayout::Fp8, ..rank } } else { rank };
            // The export has no receipt for the programs of two GPUs yet: those of one stand in for them.
            let mut geometry = attested(&|route| self::name(&official, *kernel, route, known), route);
            if geometry == json!({}) { geometry = attested(&|route| self::name(&official, *kernel, route, RANK), route); }
            if *kernel == Kernel::Kda { geometry["replay_bytes"] = replay.into(); }
            if rank.kv.is_bms() && matches!(kernel, Kernel::RankPack | Kernel::Attention) {
                (geometry["kv_cache"], geometry["kv_cache_tag"]) = (rank.kv.kernel_kv_cache(true).into(), rank.kv.program_tag().into());
                geometry["record_bytes"] = rank.kv.record_bytes_for(cuteafd_core::KV_BMS_MLA_CHANNELS, cfg.qk_rope_dim).into();
                geometry["page_stride_bytes"] = rank.kv.page_bytes(cfg.qk_rope_dim, PAGE_ROWS).into();
            }
            let live = name.ends_with(LIVE);
            if live { geometry["live_rows"] = true.into(); }
            let kinds = scalars(values, &shape, route, DECODE, rank.gpus)?.iter().map(|scalar| match scalar {
                Scalar::I32(_) => "int32", Scalar::I64(_) => "int64", Scalar::F32(_) => "float32" }).collect();
            let pointers = pointers.iter().map(|&(operand, _)| operand).chain(live.then_some(LIVE_ROWS_POINTER)).collect();
            out.insert(name.clone(), entry(&name, pointers, kinds, route.capacity(), geometry));
        }
    }
    let mut geometry = attested(&|route| commit_name(route, rank), decode);
    if geometry == json!({}) { geometry = attested(&|route| commit_name(route, RANK), decode); }
    (geometry["replay_bytes"], geometry["replay_rows"]) = (replay.into(), DECODE.into());
    let commit = commit_name(decode, rank);
    out.insert(commit.clone(), entry(&commit, COMMIT_POINTERS.to_vec(), vec!["int32"; 4], DECODE, geometry));
    for seal in seal_programs(rank.kv, entry) { out.insert(seal["name"].as_str().context("a name")?.to_owned(), seal); }
    Ok(out.into_values().collect())
}

/// A drafter that takes nothing: with one, a step's rows may be rejected.
struct NoTaps;

impl Taps for NoTaps {
    fn tap(&self, _: usize, _: Buffer, _: Option<Buffer>, _: Rows) -> Result<()> { Ok(()) }
}

/// One launch that the fixture took.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::families::ling33) struct Launched {
    pub name: String,
    pub gpu: usize,
    pub pointers: Vec<usize>,
    pub scalars: Vec<u64>,
}

pub(in crate::families::ling33) struct Rig<'a, M = RequestProcessor> {
    fixture: &'a Fixture,
    library: &'a NativeLibrary,
    pub(in crate::families::ling33) library_arc: &'a Arc<NativeLibrary>,
    /// The registered programs, by the number a recorded launch has.
    registered: Vec<String>,
    pub programs: &'a Programs<'a>,
    pub backend: Backend<'a, M, Keep>,
    /// The record pages, which the prefix cache hands out in a server.
    pub pages: RefPagePool,
    /// What a mount puts into the weight arena of each GPU.
    pub mounted: Vec<HostArenaSink>,
}

/// Builds the small model on one GPU of the fixture, with `waves` prefill units in flight, and hands it to `run`. Every matrix
/// of its core is in BF16, as FITQ may keep them.
pub(in crate::families::ling33) fn on_fixture(waves: usize, run: impl for<'a> FnOnce(Rig<'a>) -> Result<()>) -> Result<()> {
    on_cards(Setup { gpus: 1, waves, plan: |_, planned| planned, marks: MARKS, sparks: &[], kv: MlaKvLayout::Fp8 }, run)
}

/// As [`on_fixture`]. On two GPUs the core is the 2 bpw package's: encoded, with the matrices that two GPUs share by their
/// inputs in halves.
pub(in crate::families::ling33) fn on_cards(setup: Setup, run: impl for<'a> FnOnce(Rig<'a>) -> Result<()>) -> Result<()> {
    on_cards_with(setup, |cfg| RequestProcessor { still: None, vocab: cfg.vocab as u32, hidden: cfg.hidden }, run)
}

/// As [`on_cards`], with `media` on the side of the requests' images and positions.
pub(in crate::families::ling33) fn on_cards_with<M: Media>(setup: Setup, media: impl FnOnce(&Ling33Config) -> M,
    run: impl for<'a> FnOnce(Rig<'a, M>) -> Result<()>) -> Result<()> {
    with_precision(setup, DensePrecision { prefill: Policy::Exact, decode: Policy::Exact }, Extra::default(), media, run)
}

/// What a fixture with a drafter has besides the engine's own.
pub(in crate::families::ling33) struct Extra {
    /// The longest request.
    pub context: usize,
    /// The drafter's programs, as the export lists them.
    pub programs: Vec<Value>,
    /// Bytes of each card.
    pub memory: usize,
    /// The core of the vendor's checkpoint, in FP8 with block scales, and its BF16 head.
    pub official: bool,
    /// Which `f_proj` and `g_proj` of the package are in FP8 with block scales.
    pub gates: fn(&str) -> bool,
    /// Who has which MLA layer. Where that differs from turns the small model has four of them, and not two.
    pub owners: MlaOwners,
}

impl Default for Extra {
    fn default() -> Self { Self { context: CONTEXT, programs: Vec::new(), memory: 8 << 30, official: false, gates: |_| false, owners: MlaOwners::ByTurns } }
}

/// As [`on_cards`], with what `extra` adds for a drafter. The caller loads and attaches it.
pub(in crate::families::ling33) fn on_cards_drafting(setup: Setup, extra: Extra, run: impl for<'a> FnOnce(Rig<'a>) -> Result<()>) -> Result<()> {
    with_precision(setup, DensePrecision { prefill: Policy::Exact, decode: Policy::Exact }, extra,
        |cfg| RequestProcessor { still: None, vocab: cfg.vocab as u32, hidden: cfg.hidden }, run)
}

fn with_precision<M: Media>(setup: Setup, precision: DensePrecision, extra: Extra, media: impl FnOnce(&Ling33Config) -> M,
    run: impl for<'a> FnOnce(Rig<'a, M>) -> Result<()>) -> Result<()> {
    // The drafter is the official one in every size and takes a BF16 head only in its own shape, [157184, 4096], which
    // the small model's is not. Beside a drafter the small model's head therefore stays encoded, and the drafter's
    // rows go through the target's launch, as with any package whose head is encoded.
    let head = if extra.programs.is_empty() { [128, 1] } else { [128; 2] };
    let small = small(setup.gpus, head, extra.owners);
    let package = if extra.official { official_of(small) }
        else if setup.gpus == 1 && !precision.decode.dense() { package_with_gates(small, BPW4, |name| !name.contains(".experts.") && (name != cuteafd_loader_ling33::families::ling33::catalog::HEAD || head == [128, 1]), head, extra.gates) }
        else { package_with_gates(small, BPW2, |_| false, head, extra.gates) };
    on_package(setup, package, precision, extra, media, run)
}

/// As [`on_cards`], with the core of the vendor's checkpoint: in FP8 with block scales.
pub(in crate::families::ling33) fn on_official_cards(setup: Setup, run: impl for<'a> FnOnce(Rig<'a>) -> Result<()>) -> Result<()> {
    on_cards_drafting(setup, Extra { official: true, ..Extra::default() }, run)
}

/// As [`on_cards`], with a package that has [`mixed_gates`] in FP8.
pub(in crate::families::ling33) fn on_gated_cards(setup: Setup, policy: Policy, run: impl for<'a> FnOnce(Rig<'a>) -> Result<()>) -> Result<()> {
    with_precision(setup, DensePrecision { prefill: policy, decode: policy }, Extra { gates: mixed_gates, ..Extra::default() },
        |cfg| RequestProcessor { still: None, vocab: cfg.vocab as u32, hidden: cfg.hidden }, run)
}

/// The small model for `gpus` GPUs, a head with these rotations and these owners of the MLA layers.
/// A matrix with fewer than 8 outputs on a GPU has no program. The loader's list of test programs takes every encoded matrix
/// with as many outputs as the vocabulary for the LM head, so no other matrix may have that many.
fn small(gpus: usize, head: [usize; 2], owners: MlaOwners) -> Ling33Config {
    let small = Ling33Config { heads: 8 * gpus, vocab: if gpus == 2 || head == [128; 2] { 384 } else { 256 }, ..config() };
    match owners {
        MlaOwners::ByTurns => small,
        MlaOwners::MostOnFirst => {
            let attention = [&small.attention[..], &small.attention[2..]].concat();
            Ling33Config { layers: attention.len(), routed_limits: vec![0.0; attention.len()], shared_limits: vec![0.0; attention.len()], attention, ..small }
        }
    }
}

fn on_package<M: Media>(setup: Setup, package: Package, precision: DensePrecision, extra: Extra, media: impl FnOnce(&Ling33Config) -> M,
    run: impl for<'a> FnOnce(Rig<'a, M>) -> Result<()>) -> Result<()> {
    let Setup { gpus, waves, plan: alter, marks, sparks, kv } = setup;
    let planned = (0..gpus).map(|gpu| dense_plan(&package, gpu, gpus, extra.owners)).collect::<Vec<_>>();
    let cfg = package.cfg.clone();
    let shapes = (0..gpus).map(|gpu| StepShape { gpus, gpu, owners: extra.owners, decode_rows: DECODE, prefill_rows: UNIT, waves, context: extra.context, sequences: SLOTS })
        .collect::<Vec<_>>();
    let states = (0..gpus).map(|gpu| StateLayout::new(&cfg, gpus, extra.owners, gpu, kv, KdaState::F32, SLOTS, marks, DECODE)).collect::<Result<Vec<_>>>()?;
    let mut manifest = dense_programs_of(&cfg, true);
    let entries = manifest["programs"].as_array_mut().context("programs")?;
    let fp8 = planned.iter().flat_map(|planned| &planned.fp8).map(|matrix| (matrix.rows.len(), matrix.columns.len(), matrix.output() == ProjectionOutput::F32));
    entries.extend(fp8_programs_of(&Vec::from_iter(fp8.collect::<BTreeSet<_>>())));
    for entry in entries.iter_mut() {
        for key in ["pointers", "scalars"] { if entry.get(key).is_none() { entry[key] = json!([]); } }
    }
    for (gpu, states) in states.iter().enumerate() {
        for entry in step_programs(&cfg, rank_of(gpus, gpu, kv), states.kda.replay_layer_bytes(states.decode_capacity)?)? {
            if !entries.iter().any(|known| known["name"] == entry["name"]) { entries.push(entry); }
        }
    }
    entries.extend(extra.programs);
    let entries = entries.clone();
    let fixture = Fixture::build_with_live_rows()?;
    let library = Arc::new(fixture.load()?);
    for gpu in 0..gpus { fixture.configure_memory(&library, gpu as i32, extra.memory)?; }
    fixture.configure_device_identity(&library, 188, 12, 0, "")?;
    fixture.configure_device_flags(&library, 0)?;
    // The mode in which the stand-in takes the helpers of a step, the token embedding and the exchange of two GPUs among them.
    fixture.peer_ordering_model(&library)?;
    fixture.immediate_copies(&library)?;
    fixture.register_programs(&library, &entries)?;
    fixture.accept_program_launches(&library)?;
    let devices = (0..gpus).map(|gpu| Device { library: &library, id: gpu as i32 }).collect::<Vec<_>>();
    let programs = devices[0].run(|| library.programs()?.with_manifest_value(manifest.clone()))?;
    let arenas = planned.iter().zip(&devices).map(|(planned, &device)| DeviceWeightArena::new(device, planned.arena.clone(), TEST_ARENA))
        .collect::<Result<Vec<_>>>()?;
    let dense = planned.iter().zip(&shapes).map(|(planned, shape)| dense_card(&manifest, planned, shape, precision)).collect::<Result<Vec<_>>>()?;
    let step_programs = StepPrograms { names: BTreeSet::new(), binaries: Vec::new(), scratch: SCRATCH };
    let mut parts = Vec::new();
    for (gpu, states) in states.into_iter().enumerate() {
        let card = planned[gpu].card(&package);
        let weights = Weights::load(devices[gpu], &card, &arenas[gpu], mount_host_bytes(&card)?)?;
        parts.push(Part { device: devices[gpu], weights, card: &dense[gpu], step: alter(gpu, shapes[gpu].layout(&cfg)?),
            cache: CacheLayout::new(&cfg, gpus, extra.owners, gpu, kv, PAGES, SLOTS)?, states });
    }
    let plan = Plan { precision, programs: &step_programs,
        kda_state: KdaState::F32, decode_rows: DECODE, prefill_rows: UNIT, logit_rows: DECODE, context: extra.context };
    let engine = Engine::new(&programs, cfg, parts, plan, &[])?;
    let media = media(&engine.cfg);
    let mut rig = Rig::new(&fixture, &library, &programs, &entries, engine, &dense[0], waves, marks, sparks, extra.context, media)?;
    rig.mounted = planned.iter().map(|planned| mounted(&planned.card(&package))).collect::<Result<_>>()?;
    // The rig goes before what it borrows.
    let done = run(rig);
    done
}

impl<'a, M: Media> Rig<'a, M> {
    #[allow(clippy::too_many_arguments)]
    fn new(fixture: &'a Fixture, library: &'a Arc<NativeLibrary>, programs: &'a Programs<'a>, entries: &[Value], engine: Engine<'a>, dense: &DenseCard,
        waves: usize, marks: usize, sparks: &[usize], context: usize, media: M) -> Result<Self> {
        let host = Host::on_fixture(programs, &engine, dense, DECODE, sparks)?;
        let engine_gpus = engine.gpus.len();
        let table = engine.index_table()?;
        let sizes = Sizes { slots: SLOTS, decode_rows: DECODE, context, prefill: prefill::Limits { rows: UNIT, waves, logit_rows: DECODE },
            marks, host_bytes: 0 };
        let backend = Backend::new(engine, host, table, media, Keep, sizes, Memory { plan: empty_plan(), devices: (0..engine_gpus as i32).collect() }, PackingMode::default());
        let registered = entries.iter().map(|entry| entry["name"].as_str().map(str::to_owned).context("a program without a name")).collect::<Result<_>>()?;
        Ok(Self { fixture, library, library_arc: library, registered, programs, backend, pages: RefPagePool::new(PAGES / UNIT_PAGES, UNIT_ROWS), mounted: Vec::new() })
    }

    /// The same launch with `bytes` of main memory for snapshots in its plan.
    pub fn with_host(mut self, bytes: u64) -> Self {
        self.backend.sizes.host_bytes = bytes;
        self
    }

    /// The same launch with the token selector in its plan, as the scheduler allocates it and checks it before it serves.
    /// The host selects: the fixture's kernels choose no token.
    pub fn with_selector(mut self) -> Result<Self> {
        use planner::serving::{SelectorOwners, ServingOwners};
        let owners = SelectorOwners { location: planner::Location::coordinator(0), capacity: DECODE, vocab: self.backend.engine.cfg.vocab, device_sampling: false };
        self.backend.memory.plan.facts.allocations = owners.allocations("selector", ServingOwners::LIFETIME)?;
        Ok(self)
    }

    pub fn cfg(&self) -> &Ling33Config { &self.backend.engine.cfg }

    pub fn fixture(&self) -> (&'a Fixture, &'a NativeLibrary) { (self.fixture, self.library) }

    fn gpus(&self) -> usize { self.backend.engine.gpus.len() }

    /// The GPU that has the `n`-th MLA layer.
    pub fn owner(&self, n: usize) -> usize { self.backend.engine.lead().cache.layout.owners.card(n, self.gpus()) }

    fn rank(&self, gpu: usize) -> Rank { rank_of(self.gpus(), gpu, self.backend.engine.lead().cache.layout.kv_cache) }

    /// Every program launched since [`Self::record`], the matrices' among them, with the GPU it ran on.
    pub fn all_launched(&self) -> Result<Vec<Launched>> {
        self.backend.engine.drain()?;
        Ok(self.fixture.program_launches(self.library)?.into_iter().map(|launch| Launched { name: self.registered[launch.index as usize].clone(),
            gpu: launch.device as usize, pointers: launch.ptrs, scalars: launch.scalars }).collect())
    }

    /// The step's own programs on GPU `gpu` in the order of the launch list, for one sequence.
    pub fn listed_on(&self, route: Route, gpu: usize) -> Vec<String> {
        let list = &self.backend.engine.list;
        list.ops.iter().enumerate().filter(|&(at, _)| list.runs_on(at, gpu)).filter_map(|(_, op)| match op {
            Op::Program { kernel, .. } => Some(name(self.cfg(), *kernel, route, self.rank(gpu))),
            _ => None,
        }).collect()
    }

    /// The names of the step's own programs on GPU `gpu`.
    pub fn own(&self, gpu: usize) -> Result<BTreeSet<String>> { names(self.cfg(), &self.backend.engine.list, DECODE, self.rank(gpu)) }

    pub fn address_on(&self, gpu: usize, wave: usize, buf: Buf) -> Result<usize> { Ok(self.backend.engine.buffer(gpu, wave, buf)?.ptr as usize) }

    /// A request in `slot` with units for `tokens` tokens.
    pub fn request(&mut self, slot: usize, tokens: usize) -> Result<Placement> {
        let pages = self.pages.alloc(pools::units(tokens)).map_err(|error| anyhow::anyhow!("{error}"))?;
        Ok(scheduler::Backend::placement(&self.backend, pages, slot as i32))
    }

    /// Forgets the launches so far.
    pub fn record(&self) -> Result<()> { self.fixture.record_program_launches(self.library) }

    /// The step's own programs that were launched since [`Self::record`], in order. The matrices' programs are left out.
    pub fn launched(&self) -> Result<Vec<Launched>> {
        self.backend.engine.drain()?;
        let own = names(self.cfg(), &self.backend.engine.list, DECODE, RANK)?;
        Ok(self.fixture.program_launches(self.library)?.into_iter().filter_map(|launch| {
            let name = self.registered[launch.index as usize].clone();
            own.contains(&name).then_some(Launched { name, gpu: launch.device as usize, pointers: launch.ptrs, scalars: launch.scalars })
        }).collect())
    }

    /// The programs of the launch list in its order, each with the names of its operands and the place of the scalar that says
    /// whether rows may be rejected.
    fn listed(&self, route: Route) -> Vec<(String, Vec<&'static str>, Option<usize>)> {
        self.backend.engine.list.ops.iter().filter_map(|op| {
            let Op::Program { kernel, pointers, scalars } = op else { return None };
            Some((name(self.cfg(), *kernel, route, RANK), pointers.iter().map(|&(operand, _)| operand).collect(),
                scalars.iter().position(|value| *value == Field::Spec)))
        }).collect()
    }

    /// The operand `operand` of every launch of `kernel` among `launched`, in order.
    fn operands(&self, launched: &[Launched], kernel: Kernel, route: Route, operand: &str) -> Vec<usize> {
        let wanted = name(self.cfg(), kernel, route, RANK);
        let at = self.listed(route).iter().find(|(name, ..)| *name == wanted).and_then(|(_, operands, _)| operands.iter().position(|name| *name == operand))
            .unwrap_or_else(|| panic!("{wanted} has no operand {operand}"));
        launched.iter().filter(|launch| launch.name == wanted).map(|launch| launch.pointers[at]).collect()
    }

    fn address(&self, wave: usize, buf: Buf) -> Result<usize> { Ok(self.backend.engine.buffer(0, wave, buf)?.ptr as usize) }

    /// The first `entries` numbers of a buffer on the card.
    fn read<T: Copy + Default>(&self, buffer: Buffer, entries: usize) -> Result<Vec<T>> {
        let mut out = vec![T::default(); entries];
        // SAFETY: only called for integers, which have no padding and take every bit pattern.
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(out.as_slice())) };
        self.backend.read(0, view(buffer, 0, bytes.len())?, bytes)?;
        Ok(out)
    }

    fn table<T: Copy + Default>(&self, wave: usize, buf: Buf, entries: usize) -> Result<Vec<T>> {
        self.read(self.backend.engine.buffer(0, wave, buf)?, entries)
    }

    /// The uploaded tables of the first `rows` rows of the step or unit in `wave`.
    fn rows(&self, wave: usize, rows: usize) -> Result<RowTables> {
        Ok(RowTables { positions_3d: self.table(wave, Buf::Positions3d, 3 * rows)?, seq_positions: self.table(wave, Buf::SeqPositions, rows)?,
            kv_slots: self.table(wave, Buf::KvSlots, rows)?, pool_slots: self.table(wave, Buf::PoolSlots, rows)?,
            kda_slots: self.table(wave, Buf::KdaSlots, rows)?, seq_first: self.table(wave, Buf::SeqFirst, rows)?,
            pool_lengths: self.table(wave, Buf::PoolLengths, rows)? })
    }

    pub fn prefill(&self, request: &mut Placement, tokens: &[u32]) -> Result<()> { self.prefill_in(&self.pages, request, tokens) }

    /// A family that keeps snapshots over this engine and its cache, as a plan with `marks` marks on the cards and
    /// `host_bytes` of main memory opens them.
    pub fn snapshots(&self, args: &PrefixArgs, marks: usize, host_bytes: u64) -> Result<(Kept<'a>, PrefixCache<HostCopyEngine<'a>, ()>, Vec<Owner>)> {
        Keep.open(&self.backend.engine, self.backend.drafter.clone(), self.backend.table.clone(), &Sizes { marks, host_bytes, ..self.backend.sizes }, args, SLOTS)
    }

    /// As [`Self::prefill`], in units of a prefix cache.
    pub fn prefill_in(&self, pool: &RefPagePool, request: &mut Placement, tokens: &[u32]) -> Result<()> {
        self.backend.prefill(&mut [(request, tokens)], 1, Vec::new(), pool)
    }

    /// One step over the next rows of every request, in units of a prefix cache.
    pub fn step_in(&self, pool: &RefPagePool, requests: &[(&mut Placement, &[u32])], spec: bool) -> Result<DeviceLogits> {
        self.backend.step(requests, pool, spec, false)
    }

    /// Tells the backend what became of the last step: of each request its rows there, how many of them it keeps, and
    /// whether it ends.
    pub fn accept_all(&self, requests: &mut [(&mut Placement, &[u32], Option<usize>, bool)], spec: bool) -> Result<()> {
        use scheduler::Backend as _;
        let mut drafts = requests.iter().map(|_| DraftState::default()).collect::<Vec<_>>();
        let (mut verified, mut first_row) = (Vec::new(), 0);
        for ((request, rows, kept, finished), seq) in requests.iter_mut().zip(&mut drafts) {
            let start = request.len;
            verified.push(Verified { placement: &mut **request, seq, start, history: (), rows, first_row, kept: kept.map(|rows| (rows, 0)),
                finished: *finished, neural: false });
            first_row += rows.len();
        }
        self.backend.accept(&mut verified, spec)
    }

    /// A step over the next rows of `request`, which a drafter proposed if `spec`.
    pub fn step(&self, request: &mut Placement, tokens: &[u32], spec: bool) -> Result<DeviceLogits> {
        self.backend.step(&[(request, tokens)], &self.pages, spec, false)
    }

    /// Tells the backend what became of the `rows` rows of the last step, which started at `start`.
    fn accept(&self, request: &mut Placement, start: usize, rows: &[u32], kept: Option<usize>, finished: bool, spec: bool) -> Result<()> {
        use scheduler::Backend as _;
        let mut draft = DraftState::default();
        self.backend.accept(&mut [Verified { placement: request, seq: &mut draft, start, history: (), rows, first_row: 0,
            kept: kept.map(|rows| (rows, 0)), finished, neural: false }], spec)
    }
}

/// What a step uploads for each of its rows.
#[derive(Debug, Clone, PartialEq, Eq)]
struct RowTables {
    positions_3d: Vec<i64>,
    seq_positions: Vec<i64>,
    kv_slots: Vec<i64>,
    pool_slots: Vec<i64>,
    kda_slots: Vec<i32>,
    seq_first: Vec<i32>,
    pool_lengths: Vec<i32>,
}

impl RowTables {
    fn part(&self, rows: Range<usize>) -> Self {
        Self { positions_3d: self.positions_3d[3 * rows.start..3 * rows.end].to_vec(), seq_positions: self.seq_positions[rows.clone()].to_vec(),
            kv_slots: self.kv_slots[rows.clone()].to_vec(), pool_slots: self.pool_slots[rows.clone()].to_vec(),
            kda_slots: self.kda_slots[rows.clone()].to_vec(), seq_first: self.seq_first[rows.clone()].to_vec(),
            pool_lengths: self.pool_lengths[rows].to_vec() }
    }
}

fn text(tokens: usize) -> Vec<u32> { (0..tokens as u32).map(|n| 3 + n % 200).collect() }

#[test]
fn kda_pairs_only_the_matching_q_and_k_in_live_int8_decode() -> Result<()> {
    for gpus in [1, 2] {
        let setup = Setup { gpus, waves: 1, plan: |_, planned| planned, marks: 0, sparks: &[], kv: MlaKvLayout::Fp8 };
        let media = |cfg: &Ling33Config| RequestProcessor { still: None, vocab: cfg.vocab as u32, hidden: cfg.hidden };
        with_precision(setup, DensePrecision { prefill: Policy::Int8, decode: Policy::Int8 }, Extra::default(), media, |mut rig| {
            let mut request = rig.request(0, 256)?;
            let width = rig.cfg().kda_width() / gpus;
            let single = format!("trellis_ling33_k512_n{width}_s1_");
            let pair = format!("_ling33_k512_w2x{width}");
            rig.record()?;
            rig.prefill(&mut request, &text(80))?;
            let launched = rig.all_launched()?;
            assert!(!launched.iter().any(|p| p.name.contains(&pair)));
            assert_eq!(launched.iter().filter(|p| p.name.contains(&single) && p.name.ends_with("_a8")).count(), 6 * gpus);

            // Layer 0 pairs Q+K and runs V alone. Layer 1 has different codes and launches all three individually.
            for rows in [1, 13, 64] {
                rig.record()?;
                let tokens = text(rows);
                rig.step(&mut request, &tokens, false)?;
                let launched = rig.all_launched()?;
                for gpu in 0..gpus {
                    let here = launched.iter().filter(|p| p.gpu == gpu).collect::<Vec<_>>();
                    let stacked = here.iter().filter(|p| p.name.contains(&pair)).collect::<Vec<_>>();
                    assert_eq!(stacked.len(), 3);
                    let kda = name(rig.cfg(), Kernel::Kda, Route::decode(DECODE)?, rank(gpus, gpu));
                    let live = here.iter().find(|p| p.name == kda).unwrap().pointers.last().unwrap();
                    for step in stacked {
                        assert!(step.name.ends_with(LIVE));
                        assert_eq!(step.scalars[0], rig.backend.engine.bucket(rows) as u64);
                        assert_eq!(step.pointers.last(), Some(live));
                    }
                    assert_eq!(here.iter().filter(|p| p.name.contains(&single) && p.name.ends_with("_a8_decode_live")).count(), 4);
                }
                rig.accept_all(&mut [(&mut request, &tokens, Some(rows), false)], false)?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// A prompt of three units: each runs every program of the list once and in its order, with its own rows, on the states and
/// open blocks of the sequence and as final rows, so that the next unit goes on from what this one has left.
#[test]
fn every_unit_of_a_prompt_runs_the_list_in_order_and_leaves_final_states() -> Result<()> {
    on_fixture(1, |mut rig| {
        let mut request = rig.request(0, 700)?;
        rig.record()?;
        rig.prefill(&mut request, &text(600))?;
        let launched = rig.launched()?;
        let list = rig.listed(Route::Prefill);
        let units = [256, 256, 88];
        let expected = units.iter().flat_map(|&rows| list.iter().map(move |(name, ..)| (name.as_str(), rows))).collect::<Vec<_>>();
        assert_eq!(launched.iter().map(|launch| (launch.name.as_str(), launch.scalars[0])).collect::<Vec<_>>(), expected);
        for (launch, (name, _, spec)) in launched.iter().zip(list.iter().cycle()) {
            if let Some(spec) = *spec { assert_eq!(launch.scalars[spec], 0, "{name} leaves its rows open"); }
        }
        // Every unit of a layer on the same state, convolution tail and open blocks: those of the sequence's layer.
        let per_unit = |addresses: Vec<usize>| -> Vec<usize> { units.iter().flat_map(|_| addresses.clone()).collect() };
        for (kernel, operand, layers) in [(Kernel::Kda, "state", [Buf::KdaState(0), Buf::KdaState(1)]), (Kernel::Kda, "conv_state", [Buf::KdaConv(0), Buf::KdaConv(1)]),
            (Kernel::IndexProducer, "tails", [Buf::Tails(0), Buf::Tails(1)]), (Kernel::IndexProducer, "index_cache", [Buf::IndexKeys(0), Buf::IndexKeys(1)]),
            (Kernel::RankPack, "kv_cache", [Buf::Records(0), Buf::Records(1)])] {
            let wanted = per_unit(layers.iter().map(|&buf| rig.address(1, buf)).collect::<Result<_>>()?);
            assert_eq!(rig.operands(&launched, kernel, Route::Prefill, operand), wanted, "{kernel:?} {operand}");
        }
        assert_eq!((request.len, &request.pages[..]), (600, &[0, 1, 2][..]));

        // The tables of the last unit, as the card has them.
        let found = rig.rows(1, 88)?;
        let positions = 512..600i64;
        let page = |position: i64| i64::from(pools::record_page(&request.pages, position as usize / PAGE_ROWS)) * PAGE_ROWS as i64 + position % PAGE_ROWS as i64;
        assert_eq!(found, RowTables {
            positions_3d: positions.clone().flat_map(|position| [position; 3]).collect(),
            seq_positions: positions.clone().collect(),
            kv_slots: positions.clone().map(page).collect(),
            // Block 128 and on lie on the index page of the third unit, which is unit 2.
            pool_slots: positions.clone().map(|position| if position % 4 == 3 { 2 * 64 + position / 4 - 128 } else { -1 }).collect(),
            kda_slots: vec![0; 88],
            seq_first: vec![0; 88],
            pool_lengths: positions.map(|position| ((position + 1) / 4) as i32).collect(),
        });
        assert_eq!(rig.table::<i32>(1, Buf::PageTable, 10)?, (0..10).collect::<Vec<_>>(), "four record pages a unit");
        assert_eq!(rig.table::<i32>(1, Buf::PoolTable, 3)?, [0, 1, 2]);
        assert_eq!(rig.table::<i32>(0, Buf::PoolLogical, 3)?, [0, 1, 2]);
        Ok(())
    })
}

/// Two units in flight take turns, and within a layer they still keep their order.
#[test]
fn units_in_flight_keep_their_order_in_every_layer() -> Result<()> {
    on_fixture(2, |mut rig| {
        let mut request = rig.request(0, 700)?;
        rig.record()?;
        rig.prefill(&mut request, &text(600))?;
        let launched = rig.launched()?;
        let list = rig.listed(Route::Prefill);
        assert_eq!(launched.len(), 3 * list.len());
        // The first operand of the norm is the unit's own residual stream; the third unit takes the place of the first.
        let streams = [1, 2, 1].map(|wave| rig.address(wave, Buf::Hidden).unwrap());
        let norm = name(rig.cfg(), Kernel::Norm, Route::Prefill, RANK);
        let norms = launched.iter().filter(|launch| launch.name == norm).map(|launch| (launch.pointers[0], launch.scalars[0])).collect::<Vec<_>>();
        let in_a_layer = [(streams[0], 256), (streams[1], 256), (streams[2], 88)];
        // Two norms a layer and the last one: each of them by all units before the next one, or unit by unit.
        let of_unit = |unit: usize| norms.iter().filter(|&&norm| norm == in_a_layer[unit]).count();
        assert_eq!((of_unit(1), of_unit(0) + of_unit(2)), (9, 18));
        for (kernel, operand, states) in [(Kernel::Kda, "state", [Buf::KdaState(0), Buf::KdaState(1)]),
            (Kernel::IndexProducer, "tails", [Buf::Tails(0), Buf::Tails(1)])] {
            let wanted = name(rig.cfg(), kernel, Route::Prefill, RANK);
            let rows = launched.iter().filter(|launch| launch.name == wanted).map(|launch| launch.scalars[0]);
            let on = rig.operands(&launched, kernel, Route::Prefill, operand);
            for state in states {
                let state = rig.address(1, state)?;
                let order = on.iter().zip(rows.clone()).filter(|(&address, _)| address == state).map(|(_, rows)| rows).collect::<Vec<_>>();
                assert_eq!(order, [256, 256, 88], "{kernel:?}: a later unit ran a layer first");
            }
        }
        assert_eq!(request.len, 600);
        Ok(())
    })
}

/// A decode step runs the list once, in the programs that count their rows on the card. Rows that a drafter proposed leave
/// the states open until the commit says which of them stay: across a block of 4 tokens, a record page and an index page.
#[test]
fn a_step_runs_the_list_once_and_rejected_rows_leave_nothing() -> Result<()> {
    on_fixture(2, |mut rig| {
        let mut request = rig.request(0, 400)?;
        rig.prefill(&mut request, &text(250))?;
        let decode = Route::decode(DECODE)?;
        let list = rig.listed(decode);

        rig.record()?;
        assert_eq!(rig.step(&mut request, &[5], false)?.rows, 1);
        let launched = rig.launched()?;
        assert_eq!(launched.iter().map(|launch| (launch.name.as_str(), launch.scalars[0])).collect::<Vec<_>>(),
            list.iter().map(|(name, ..)| (name.as_str(), 1)).collect::<Vec<_>>());
        for (launch, (name, operands, spec)) in launched.iter().zip(&list) {
            assert_eq!(launch.pointers.len(), operands.len() + usize::from(name.ends_with(LIVE)), "{name}");
            if let Some(spec) = *spec { assert_eq!(launch.scalars[spec], 0, "{name}"); }
        }
        // Without a drafter a row is final and cannot be taken back.
        assert!(rig.accept(&mut request, 250, &[5], Some(0), false, false).is_err());
        rig.accept(&mut request, 250, &[5], Some(1), false, false)?;
        assert_eq!(request.len, 251);
        use scheduler::Backend as _;
        assert!(rig.backend.verify_device(&mut [(&mut request, &[5, 6])], true, &rig.pages).is_err(), "rows that may be rejected need a drafter");
        assert_eq!((rig.backend.message_starts(), rig.backend.user_header()), (&["<role>"][..], Some(("<role>", "HUMAN</role>"))));

        // 12 proposed rows from 251 on: they complete the blocks 62 to 64, and block 64 is the first of the next index page.
        rig.backend.host().taps = Some(Box::new(NoTaps));
        let proposed = text(12);
        rig.record()?;
        rig.step(&mut request, &proposed, true)?;
        let launched = rig.launched()?;
        let bucket = rig.backend.engine.bucket(12) as u64;
        assert_eq!(launched.iter().map(|launch| (launch.name.as_str(), launch.scalars[0])).collect::<Vec<_>>(),
            list.iter().map(|(name, ..)| (name.as_str(), bucket)).collect::<Vec<_>>());
        for (launch, (name, _, spec)) in launched.iter().zip(&list) {
            if let Some(spec) = *spec { assert_eq!(launch.scalars[spec], 1, "{name} would change a state for rows that may be rejected"); }
        }
        let rows = rig.rows(0, bucket as usize)?;
        let pages = request.pages.clone();
        let slot = |position: usize| (pools::record_page(&pages, position / PAGE_ROWS) as usize * PAGE_ROWS + position % PAGE_ROWS) as i64;
        assert_eq!(rows.kv_slots[..12], (251..263).map(slot).collect::<Vec<_>>());
        assert_eq!(rows.pool_slots[..12], [62, -1, -1, -1, 63, -1, -1, -1, 64, -1, -1, -1]);
        // The rows that fill the step up belong to no sequence.
        assert_eq!((rows.seq_positions[11], rows.kda_slots[11]), (262, 0));
        assert!(bucket > 12 && rows.seq_positions[12..].iter().all(|&position| position == -1) && rows.kda_slots[12..].iter().all(|&slot| slot == -1));
        assert_eq!(rows.pool_lengths[..12], [63, 63, 63, 63, 64, 64, 64, 64, 65, 65, 65, 65]);

        // Three of them stay: the sequence ends inside block 63.
        rig.record()?;
        rig.accept(&mut request, 251, &proposed, Some(3), false, true)?;
        let launched = rig.launched()?;
        assert_eq!(launched.iter().map(|launch| (launch.name.clone(), launch.scalars.clone())).collect::<Vec<_>>(),
            [(commit_name(decode, RANK), vec![1, 2, SLOTS as u64, 2])]);
        let engine = &rig.backend.engine;
        assert_eq!(launched[0].pointers, [Buf::KdaState(0), Buf::KdaConv(0), Buf::KdaReplay(0)].map(|buf| rig.address(0, buf).unwrap()).into_iter()
            .chain([engine.gpus[0].wave_buffer(0, "tables")?.ptr as usize, rig.address(0, Buf::Tails(0))?, rig.address(0, Buf::IndexReplay(0))?]).collect::<Vec<_>>());
        assert_eq!(rig.read::<i32>(engine.gpus[0].wave_buffer(0, "tables")?, 3)?, [0, 0, 3]);
        assert_eq!(request.len, 254);

        // The next rows go on from there, over the end of the record page and of the index page, and all of them stay.
        rig.step(&mut request, &proposed[..4], true)?;
        let rows = rig.rows(0, 4)?;
        assert_eq!((rows.kv_slots, rows.pool_slots), ((254..258).map(slot).collect(), vec![-1, 63, -1, -1]));
        rig.accept(&mut request, 254, &proposed[..4], Some(4), false, true)?;
        assert_eq!(request.len, 258);
        rig.step(&mut request, &proposed[..3], true)?;
        assert_eq!(rig.rows(0, 3)?.pool_slots, [-1, 64 + 0, -1]);

        // None of them stays, then the sequence ends: no commit.
        rig.accept(&mut request, 258, &proposed[..3], Some(0), false, true)?;
        assert_eq!(request.len, 258);
        rig.step(&mut request, &proposed[..3], true)?;
        rig.record()?;
        rig.accept(&mut request, 258, &proposed[..3], None, true, true)?;
        assert!(rig.launched()?.is_empty());
        assert_eq!(request.len, 258);
        Ok(())
    })
}

/// Three prompts in one unit against each of them alone: the same tables for every row, the programs that take one sequence at
/// a time once for each with its rows and its own states, and all others once over all rows.
#[test]
fn prompts_in_one_unit_run_as_each_of_them_alone() -> Result<()> {
    on_fixture(1, |mut rig| {
        let lengths = [30, 100, 7];
        let prompts = lengths.map(text);
        let mut requests = (0..3).map(|slot| rig.request(slot, lengths[slot])).collect::<Result<Vec<_>>>()?;
        let per_sequence = [Kernel::Kda, Kernel::IndexProducer, Kernel::IndexTopk, Kernel::IndexExpand];
        let mut alone = Vec::new();
        for (request, prompt) in requests.iter_mut().zip(&prompts) {
            rig.record()?;
            rig.prefill(request, prompt)?;
            alone.push((rig.rows(1, prompt.len())?, rig.launched()?));
        }
        for request in &mut requests { request.len = 0; }

        rig.record()?;
        let mut sequences = requests.iter_mut().zip(&prompts).map(|(request, prompt)| (request, &prompt[..])).collect::<Vec<_>>();
        rig.backend.prefill(&mut sequences, 1, Vec::new(), &rig.pages)?;
        let (together, launched) = (rig.rows(1, 137)?, rig.launched()?);
        let mut first = 0;
        for (n, (rows, _)) in alone.iter().enumerate() {
            assert_eq!(&together.part(first..first + lengths[n]), rows, "prompt {n}");
            first += lengths[n];
        }
        assert_eq!(together.kda_slots[29..31], [0, 1]);
        assert!(together.seq_first.iter().all(|&first| first == 0));
        // Every sequence has the pages it had alone, one table behind the other.
        assert_eq!(rig.table::<i32>(1, Buf::PageTable, 4)?, [0, 4, 5, 8], "one, two and one record page, each in the sequence's own unit");
        assert_eq!(rig.table::<i32>(1, Buf::PoolTable, 3)?, [0, 1, 2]);

        let list = rig.listed(Route::Prefill);
        let kernels = rig.backend.engine.list.ops.iter().filter_map(|op| if let Op::Program { kernel, .. } = op { Some(*kernel) } else { None }).collect::<Vec<_>>();
        let expected = list.iter().zip(&kernels).flat_map(|((name, ..), kernel)| {
            let rows = if per_sequence.contains(kernel) { lengths.to_vec() } else { vec![137] };
            rows.into_iter().map(move |rows| (name.as_str(), rows as u64))
        }).collect::<Vec<_>>();
        assert_eq!(launched.iter().map(|launch| (launch.name.as_str(), launch.scalars[0])).collect::<Vec<_>>(), expected);
        // A sequence's launch works on the same state as alone, and on its own rows of the planes.
        let (hidden, out) = (rig.cfg().hidden * 2, row_bytes(rig.cfg(), Buf::KdaOut, 1).context("rows")?);
        for (operand, row) in [("state", 0), ("conv_state", 0), ("out", out), ("slots", 4)] {
            let found = rig.operands(&launched, Kernel::Kda, Route::Prefill, operand);
            let mut first = 0;
            for (n, (_, launches)) in alone.iter().enumerate() {
                let solo = rig.operands(launches, Kernel::Kda, Route::Prefill, operand);
                assert_eq!([found[n], found[3 + n]], [solo[0] + first * row, solo[1] + first * row], "{operand} of prompt {n}");
                first += lengths[n];
            }
        }
        let inputs = rig.operands(&launched, Kernel::IndexProducer, Route::Prefill, "x");
        assert_eq!(inputs[..3], [0, 30, 130].map(|first| rig.address(1, Buf::Input).unwrap() + first * hidden));
        // Every sequence has its own page table and its own index pages.
        let tables = rig.operands(&launched, Kernel::IndexExpand, Route::Prefill, "page_table");
        assert_eq!(tables[..3], [0, 1, 3].map(|entry| rig.address(1, Buf::PageTable).unwrap() + entry * 4));
        let tables = rig.operands(&launched, Kernel::IndexTopk, Route::Prefill, "page_table");
        assert_eq!(tables[..3], [0, 1, 2].map(|entry| rig.address(1, Buf::PoolTable).unwrap() + entry * 4));
        assert_eq!(requests.iter().map(|request| request.len).collect::<Vec<_>>(), lengths);
        Ok(())
    })
}

/// A request's units are bound in its places when it gets them, rows that nobody accepted leave nothing, and rows past
/// the units are refused before anything is queued.
#[test]
fn units_are_bound_and_rows_past_them_are_refused() -> Result<()> {
    on_fixture(1, |mut rig| {
        use scheduler::Backend as _;
        rig.backend.first_step()?;
        let owners = rig.backend.owners()?;
        let ids = owners.iter().map(|owner| owner.id.as_str()).collect::<BTreeSet<_>>();
        assert_eq!(ids.len(), owners.len());
        for id in ["ling33.r0.kda.state", "ling33.r0.kda.conv", "ling33.r0.csa.tails", "ling33.cache.0.kv", "ling33.cache.0.index",
            "ling33.cache.0.index_pages", "ling33.cache.0.index_pages.upload", "ling33.scratch.0"] {
            assert!(ids.contains(id), "no {id} among {ids:?}");
        }

        let mut request = rig.request(0, 600)?;
        rig.prefill(&mut request, &text(10))?;
        rig.backend.host().taps = Some(Box::new(NoTaps));
        rig.step(&mut request, &text(60), true)?;
        // The request is cancelled before anyone accepts, and goes on at its last accepted row all the same.
        rig.backend.accept(&mut [], true)?;
        rig.backend.cancel(&request)?;
        assert_eq!(request.len, 10);
        rig.prefill(&mut request, &text(240))?;
        assert_eq!(rig.rows(1, 240)?.seq_positions[0], 10);

        // Another sequence goes on at row 300, as after a restore: its 75 blocks are on its own two units, in their order.
        let mut other = rig.request(1, 400)?;
        other.len = 300;
        rig.step(&mut other, &[9], false)?;
        assert_eq!((other.pages.clone(), rig.rows(0, 1)?.pool_lengths), (vec![3, 4], vec![75]));
        assert_eq!(rig.table::<i32>(0, Buf::PoolTable, 2)?, [3, 4]);
        assert_eq!(rig.table::<i32>(0, Buf::PoolLogical, 5)?, [0, 1, 2, 0, 1]);
        rig.accept(&mut other, 300, &[9], Some(1), false, false)?;

        // No unit is left for rows from 512 on: the step is refused, nothing has changed, and the engine goes on.
        other.len = 506;
        assert!(rig.step(&mut other, &text(12), true).unwrap_err().to_string().contains("no unit for row 512"));
        rig.backend.require_live()?;
        rig.step(&mut other, &text(6), true)?;
        rig.backend.accept(&mut [], true)?;

        // A unit that another sequence got as its second is this one's first now, on the cards with its next step.
        let mut fresh = rig.backend.placement(vec![4], 1);
        assert_eq!(fresh.len, 0);
        rig.step(&mut fresh, &[1], false)?;
        assert_eq!(rig.table::<i32>(0, Buf::PoolLogical, 5)?, [0, 1, 2, 0, 0]);
        Ok(())
    })
}

/// The quality bench scores a text in decode steps and in prefill calls, on one GPU and on two: every scored row arrives once
/// and in order, and the rows run in the programs of the pass that is scored, after a prompt in units of the usual size.
#[test]
fn a_text_is_scored_in_decode_steps_and_in_prefill_calls() -> Result<()> {
    use crate::shared::probe;
    use cuteafd_api::openai::probe::{Probe, ProbeSpec};
    use scheduler::Backend as _;
    let decode = Route::decode(DECODE)?;
    let paths = [("prefill", Route::Prefill, [64, 35]), ("decode", decode, [64, 35])];
    for (gpus, (path, scored_in, calls)) in [1, 2].into_iter().flat_map(|gpus| paths.map(|path| (gpus, path))) {
        on_cards(Setup { gpus, waves: 2, plan: |_, planned| planned, marks: MARKS, sparks: &[], kv: MlaKvLayout::Fp8 }, |mut rig| {
            let (from, text) = (300, text(400));
            let mut request = rig.request(0, text.len())?;
            rig.record()?;
            let (backend, pool, width) = (&rig.backend, &rig.pages, rig.backend.geometry().prefill_rows);
            assert!(backend.streamed_prefill_scoring());
            let probe = Some(Probe::new(ProbeSpec { score_from: Some(from), score_path: Some(path.into()), ..ProbeSpec::default() }));
            let scored = probe::score(rig.library, &probe, &text, from, width, backend.scoring_verify_capacity(), None, true, false, &mut request,
                |request, tokens, rows, position| backend.prefill_scoring(request, tokens, rows, position, &probe, pool),
                |request, tokens| backend.score_device(&mut [(request, tokens)], pool)?.context("no logits"))?;
            let positions = probe.as_ref().context("a probe")?.record().rows.iter().map(|row| row.position).collect::<Vec<_>>();
            assert_eq!((scored, request.len, positions), (100, 399, (from..400).collect()), "{path} on {gpus} GPUs");

            // The first KDA layer of the lead: a prompt of 300 rows, of which only the last has logits, and then the scored rows.
            let launched = rig.all_launched()?;
            let kda = |route| name(rig.cfg(), Kernel::Kda, route, rank(gpus, 0));
            let state = rig.address(1, Buf::KdaState(0))?;
            let ran = launched.iter().filter(|launch| launch.gpu == 0 && launch.pointers.contains(&state))
                .filter_map(|launch| [Route::Prefill, decode].into_iter().find(|&route| launch.name == kda(route)).map(|route| (kda(route), launch.scalars[0])))
                .collect::<Vec<_>>();
            let bucket = |rows: usize| if path == "decode" { rig.backend.engine.bucket(rows) } else { rows };
            let wanted = [(Route::Prefill, 256), (Route::Prefill, 44)].into_iter().chain(calls.map(|rows| (scored_in, bucket(rows))))
                .map(|(route, rows)| (kda(route), rows as u64)).collect::<Vec<_>>();
            assert_eq!(ran, wanted, "{path} on {gpus} GPUs");
            Ok(())
        })?;
    }
    Ok(())
}

/// The backend opens the cache over the engine's units, and what the cache has on the cards is among its owners from then on.
#[test]
fn the_backend_opens_the_cache_and_owns_its_marks() -> Result<()> {
    on_fixture(1, |rig| {
        use scheduler::Backend as _;
        assert!(rig.backend.owners()?.iter().all(|owner| !owner.id.contains("mark")));
        let (family, cache) = rig.backend.prefix_cache(&on_the_cards(8), SLOTS)?;
        let layout = &rig.backend.engine.gpus[0].cache.layout;
        assert_eq!((cache.enabled(), cache.pool().capacity(), cache.pool().page_rows(), cache.arena().slots()), (true, PAGES / UNIT_PAGES, UNIT_ROWS, MARKS));
        assert_eq!(family.layout().page_bytes, UNIT_PAGES * layout.page_stride() + layout.index_page_stride());
        let marks = rig.backend.owners()?.into_iter().filter(|owner| owner.id == "ling33.r0.marks").collect::<Vec<_>>();
        assert_eq!(marks.iter().map(|owner| owner.bytes as usize).collect::<Vec<_>>(), [rig.backend.engine.gpus[0].states.layout.marks_bytes()?]);
        Ok(())
    })
}

#[path = "cards_tests.rs"]
mod cards;

#[path = "bms_tests.rs"]
pub(in crate::families::ling33) mod bms;

#[path = "remote_tests.rs"]
mod remote;

#[path = "graphs_tests.rs"]
mod graphs;
