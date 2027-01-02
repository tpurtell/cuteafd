//! What an expert-paged V4.1 step computes on two RTX, on the CPU fixture (#1756). The kernels compute nothing, so the tests
//! follow the buffers from launch to launch, across the cards, and name what enters a layer's output: each card's half of the
//! shared expert, and each half of each routed expert with its gate weight. A half on a card is named by the bytes in its slot
//! there, not by its id. An expert that the Sparks compute counts as both halves.
use super::{
    expert_paging_swap_fixture::{half_from_disk, on_the_card, sparks_for, write_watched, WATCHED},
    expert_paging_tests::{full_synthetic_v41_fitq2, write_sparse_v41_routed_fitq2, SPARKS},
    fitq2_rtx,
};
use crate::{
    families::deepseek_v41::{
        v41_attention_binding::QueryBinding,
        v41_backbone_router::{test_decode_router_output, ExpertRow},
        v41_backbone_shared::tp2::Weights as SharedWeights,
        v41_block::FfnInput,
        v41_core_matrix::Step,
        v41_experts::{coordinator::{NativeTp4Wave, V41Link}, tp2_ffn},
    },
    shared::{
        experts::{
            cache::{ExpertMapState, OnlineCacheTelemetry, PartialExpertCache},
            rtx::{exl3::fitq2::fixture::{install_cpu_slot_modules, write_slot_programs}, pair::OwnerWeights},
        },
        memory::{chain::StageChain, device::{Allocation, Device, DeviceOwner, Stream}, TEST},
        spark_waves::test_support::{bind_reply_reduce, reply_reduce_manifest_entry, CapturedWave, MockExchange},
    },
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    expert_cache::{ExpertSwapBoundary, SparkPoolMode, StartupFillBudget, V1_MAX_LOCAL_SLOTS_PER_LAYER},
    ExpertGeometry,
};
use cuteafd_ffi::{
    expert_usage::UsagePhase,
    native_library_lifetime_fixture::{Fixture, PeerOperation, RecordedExl3Launch, RecordedProgramLaunch},
    CuteafdDeviceBuffer as Buffer, NativeLibrary,
};
use cuteafd_loader_deepseek::placement::families::deepseek_v41::expert_cache::{
    v41_plan_balanced_partial_fill_for_cards, V41_EXPERTS, V41_FP8_K32_ROW_BYTES, V41_HIDDEN, V41_INTERMEDIATE, V41_TOPK,
};
use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
use cuteafd_loader_placement::{
    families::deepseek_v41::v41_catalog::fitq2::{open_routed_catalog, routed_view},
    formats::fitq2::{plan_partial_routed_layer_staging, rank_arena_layout, ExpertTileOrder},
    placement::{
        expert_cache::{
            fitq2_partial_cache_components_with_landing, Fitq2OnlineCacheAdmission, Fitq2PartialCacheAdmission, Fitq2PartialCacheCard,
            Fitq2SplitWorkSizing, OnlinePullPlanSizing, OnlinePullTopology,
        },
        fitq2_admission::rising,
        planner::{ComponentKind, Location},
    },
    plan::{fitq_decode::RoutedPrograms, fitq_prefill::Policy},
    read_official_v41_catalog,
};
use cuteafd_transport::ExpertV2SourceKind::{self, Decode, MtpVerify, Prefill};
use std::{
    collections::{BTreeMap, BTreeSet},
    rc::Rc,
    sync::Arc,
    time::{Duration, Instant},
};

const TOPK: usize = V41_TOPK;
const WIRE: usize = V41_FP8_K32_ROW_BYTES as usize;
const CARDS: [usize; 2] = [0, 1];
/// The experts that the cards start with, by layer. With `on`, two per width class of them stay free for swaps.
const LAYER0: std::ops::Range<usize> = 0..6;
const LAYER1: std::ops::Range<usize> = 0..12;
const LAYER2: std::ops::Range<usize> = 10..22;
type Routes = [u32; TOPK];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Row { request: u64, position: u64, routes: Routes }

/// One summand of a layer's output. A row is named by its position, which is unique within a step here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Term { Shared { half: usize }, Expert { position: u64, expert: u32, half: usize, weight: u32 } }

/// The gate weight of a route: every one of its own.
fn weight(position: u64, slot: usize) -> f32 { (1 + position as usize * TOPK + slot) as f32 / 1024.0 }

/// Both halves of an expert.
fn whole(position: u64, slot: usize, expert: u32) -> [Term; 2] {
    CARDS.map(|half| Term::Expert { position, expert, half, weight: weight(position, slot).to_bits() })
}

/// What the model adds up for these rows, whoever computes it.
fn model(rows: &[Row]) -> Vec<Term> {
    let routed = rows.iter().flat_map(|row| row.routes.iter().enumerate().flat_map(|(slot, &expert)| whole(row.position, slot, expert)));
    let mut terms = CARDS.map(|half| Term::Shared { half }).into_iter().chain(routed).collect::<Vec<_>>();
    terms.sort();
    terms
}

/// Panics with the summands that only one of two sums has.
#[track_caller]
fn same(sum: &[Term], wanted: &[Term], what: &str) {
    let only = |these: &[Term], those: &[Term]| {
        let mut left = those.to_vec();
        these.iter().copied().filter(|term| left.iter().position(|other| other == term).map(|at| left.swap_remove(at)).is_none()).collect::<Vec<_>>()
    };
    let (extra, missing) = (only(sum, wanted), only(wanted, sum));
    assert!(extra.is_empty() && missing.is_empty(), "{what}: {} summands too many, {} too few, as {:?} and {:?}", extra.len(), missing.len(), extra.first(), missing.first());
}

/// What went into one layer's output.
#[derive(Debug)]
struct Output {
    terms: Vec<Term>,
    /// The experts that each card computed its half of.
    on_card: [BTreeSet<u32>; 2],
    /// Whether the Sparks got a wave.
    sent: bool,
}
impl Output {
    /// The summands of one row: its experts, and the shared expert.
    fn row(&self, at: u64) -> Vec<Term> {
        self.terms.iter().copied().filter(|term| !matches!(term, Term::Expert { position, .. } if *position != at)).collect()
    }
}

/// Which lane computes a layer, and how.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Way {
    /// The decode lane, as `LaneFfn` chooses: both cards, the Sparks, or a split wave.
    Served,
    /// The decode lane, with nothing on the cards but the shared expert.
    Sparks,
    /// A prefill slot, as `LaneFfn` chooses.
    Slot,
}

pub(super) struct Rig<'r, 'a> {
    pub(super) fixture: &'r Fixture,
    pub(super) library: &'a NativeLibrary,
    pub(super) runtime: tokio::runtime::Runtime,
    /// The order of a decode or verify pass on the cards, without waits of the host; `None` waits between its stages.
    chain: Option<StageChain<'a>>,
    pub(super) lane: DeviceOwner<'a, NativeTp4Wave<'a>>,
    pub(super) slot: DeviceOwner<'a, NativeTp4Wave<'a>>,
    modules: Vec<NativeLibrary>,
    /// Per card: BF16 rows, wire rows, ids and weights, as its half of the backbone leaves them.
    inputs: [[Allocation<'a>; 4]; 2],
    routers: [Stream<'a>; 2],
    /// Per card: the route ids that are left for the cards after a split.
    pub(super) split_ids: [Buffer; 2],
    /// Per part of the start: what it took on each card, and what the plan charges each card for it.
    memory: Vec<(&'static str, [usize; 2], [usize; 2])>,
    /// Per card: each watched half by the bytes that the card gets for it from the checkpoint.
    disk: [BTreeMap<(usize, u64), u32>; 2],
}

#[derive(Clone, Copy)]
pub(super) struct Start {
    pub(super) boundary: ExpertSwapBoundary,
    /// Over Sparks that hand out their experts, so that swaps happen.
    pub(super) pull: bool,
    /// Layer 0 lies on the cards as a whole.
    pub(super) whole: bool,
    /// Decode and verify layers run as a device-ordered chain, as they are served.
    pub(super) chained: bool,
    pub(super) rows: usize,
    /// The split layers.
    pub(super) split: [usize; 2],
    /// A whole target pass can run: all 40 layers have a shared expert, and its kernels are accepted.
    pub(super) pass: bool,
}
pub(super) const STATIC: Start = Start { boundary: ExpertSwapBoundary::Static, pull: false, whole: true, chained: true, rows: 16, split: [1, 2], pass: false };
pub(super) const SWAPS: Start = Start { boundary: ExpertSwapBoundary::On, pull: true, ..STATIC };

/// Runs `test` on two cards that cache parts of two layers.
pub(super) fn on_cards(start: Start, test: impl FnOnce(&mut Rig<'_, '_>) -> Result<()> + Send) -> Result<()> {
    // The futures of the two-card layers are large in a debug build.
    std::thread::scope(|scope| match std::thread::Builder::new().stack_size(64 << 20).spawn_scoped(scope, || on_this_stack(start, test))?.join() {
        Ok(result) => result,
        Err(panic) => std::panic::resume_unwind(panic),
    })
}

fn on_this_stack(start: Start, test: impl FnOnce(&mut Rig<'_, '_>) -> Result<()>) -> Result<()> {
    let Start { boundary, pull, whole, chained, rows, split, pass } = start;
    // In the folder of the test program: a library that a fatal error closed is unloaded only when the program ends.
    let fixture = Fixture::build_with_live_rows()?;
    let library = Arc::new(fixture.load()?);
    for card in 0..2 { fixture.configure_memory(&library, card, 96 << 30)?; }
    fixture.configure_device_identity(&library, 188, 12, 0, "rtx-fixture")?;
    fixture.configure_device_flags(&library, 0)?;
    fixture.peer_ordering_model(&library)?;
    fixture.split_head_model(&library)?;
    fixture.immediate_copies(&library)?;
    if pass { fixture.accept_v41_target(&library)?; }
    let devices = [0, 1].map(|id| Device { library: &library, id });

    let full = full_synthetic_v41_fitq2();
    let directory = tempfile::tempdir()?;
    let manifest = directory.path().join("PROGRAMS.json");
    let mut programs: serde_json::Value = serde_json::from_slice(&std::fs::read(&full.manifest)?)?;
    programs["programs"].as_array_mut().context("no programs")?.push(reply_reduce_manifest_entry(256));
    std::fs::write(&manifest, serde_json::to_vec(&programs)?)?;
    fixture.register_programs(&library, programs["programs"].as_array().context("no programs")?)?;
    fixture.accept_program_launches(&library)?;
    let programs = library.programs()?.with_manifest_for_sms(&manifest, 188)?;
    let official = read_official_v41_catalog(&full.snap)?;
    let shared = CARDS.map(|card| (0..if pass { 40 } else { 3 }).map(|layer| SharedWeights::load_in_with_programs(devices[card], &official, layer,
        SharedWeights::load_peak_device_bytes_for(&official, layer, card)?, None, Some(&programs))).collect::<Result<Vec<_>>>().map(Rc::new));
    let [left, right] = shared;
    let shared = [left?, right?];

    let snap = directory.path().join("snap");
    write_sparse_v41_routed_fitq2(&snap)?;
    write_watched(&snap)?;
    let catalog = open_routed_catalog(routed_view(&snap)?)?;
    let view = catalog.selected_view().context("no view")?;
    let package = directory.path().join("exl3").join(cuteafd_loader_io::Exl3Codebook::FitqF32.package_name("v41", SlotClass::M.menu())).join("rtx-tp2");
    let routed = RoutedPrograms { prefill: Policy::Exact, decode: Policy::Exact, c6_decode: false };
    write_slot_programs(&package, ExpertGeometry::DEEPSEEK_V41, 2, SlotClass::M, ExpertTileOrder::InputMajor, routed, false, rows)?;
    let exports = routed.capacities(cuteafd_core::Exl3RowPolicy::for_geometry(ExpertGeometry::DEEPSEEK_V41), rows)?
        .iter().map(|&rows| package.join(routed.export(rows))).collect::<Vec<_>>();
    let modules = install_cpu_slot_modules(&exports, ExpertGeometry::DEEPSEEK_V41, 2, SlotClass::M, 4)?;

    let layers = [(0, LAYER0), (split[0], LAYER1), (split[1], LAYER2)];
    let partial_layer_ids = split.to_vec();
    let card = |card: usize| -> Result<Fitq2PartialCacheCard> {
        let rtx_layers = layers.iter().filter(|(layer, _)| whole || *layer > 0).map(|(layer, experts)| {
            let experts = experts.clone().collect::<Vec<_>>();
            Ok((*layer, plan_partial_routed_layer_staging(view, &format!("layers.{layer}.ffn"), 2, card, false, false, ExpertTileOrder::InputMajor, &experts)?))
        }).collect::<Result<Vec<_>>>()?;
        let arena_layout = rank_arena_layout(card as i32, "fitq2", &rising(&rtx_layers))?;
        Ok(Fitq2PartialCacheCard { rtx_layers, arena_layout })
    };
    let whole_layers = (0..usize::from(whole)).collect::<BTreeSet<_>>();
    let online = boundary.is_online().then(|| -> Result<_> {
        let topology = OnlinePullTopology { rtx_world: 2, spark_world: SPARKS, routed_tp: SPARKS };
        let sizing = OnlinePullPlanSizing::compute_with_tp_for_cards(view, V41_HIDDEN, V41_INTERMEDIATE, V41_EXPERTS, true, topology, 2)?;
        let codes = |layer: usize| (0..V41_EXPERTS).map(|expert| if (layer + expert) % 2 == 0 { (2020, 2020) } else { (10325, 10325) }).collect();
        Ok(Fitq2OnlineCacheAdmission { sizing, expert_codes: partial_layer_ids.iter().map(|&layer| (layer, codes(layer))).collect(), start: Default::default() })
    }).transpose()?;
    let areas = online.as_ref().map(|online| CARDS.iter().map(|&card| Ok(usize::try_from(online.sizing.card_pull(card)?.pull_area_logical_bytes)?))
        .collect::<Result<Vec<_>>>()).transpose()?;
    let (plan, _, _) = v41_plan_balanced_partial_fill_for_cards(view, &whole_layers, &StartupFillBudget {
        boundary, cache_bytes: 512 << 20, per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER, arena_alignment_bytes: 256,
        exec_workspace_bytes: 0, decode_lanes: 1, split_work_bytes: 0,
    }, false, None, 2)?;
    let Fitq2PartialCacheCard { rtx_layers, arena_layout } = card(0)?;
    let cache = Fitq2PartialCacheAdmission {
        plan, rtx_layers, arena_layout, card1: Some(card(1)?),
        split: Fitq2SplitWorkSizing::compute(rows, V41_HIDDEN, TOPK, V41_EXPERTS, partial_layer_ids.len())?,
        partial_layer_ids, spark_pool_mode: SparkPoolMode::Complete, workspace_rows: rows, card_workspace: [0, 0], card_scratch: Vec::new(),
        online, saved_use: None, reference_off_onboard_layers: 0, reference_off_arena_bytes: 0,
    };

    // From here on as the server starts (`distributed::worker`).
    let in_use = || -> Result<[usize; 2]> { Ok([fixture.device_bytes(&library, 0)?, fixture.device_bytes(&library, 1)?]) };
    let mut memory = Vec::new();
    let mut last = in_use()?;
    let mut took = |part: &'static str, planned: [usize; 2]| -> Result<()> {
        let now = in_use()?;
        if planned != [0; 2] { memory.push((part, CARDS.map(|card| now[card] - last[card]), planned)); }
        last = now;
        Ok(())
    };
    let weights = fitq2_rtx::Cards::<2>::check_partial_multi(&catalog, &package, [0, 1], &cache, routed)?.load(devices, None)?.map(OwnerWeights::Exl3);
    took("experts", [cache.card_arena_layout(0)?.bytes(), cache.card_arena_layout(1)?.bytes()])?;
    let storage = |step| tp2_ffn::Storage::exl3_storage_bytes(&library, &official, &package, rows as u32, rows as u32, step, routed);
    let decode = tp2_ffn::Wave::new_for_layers(weights.clone(), shared.clone(), rows as u32, [None, None])?;
    took("decode lane", [storage(Step::Decode)?; 2])?;
    let prefill = if whole {
        tp2_ffn::Storage::new(weights, shared, 1, rows as u32, rows as u32, Step::Prefill, [None, None])?
    } else {
        tp2_ffn::Storage::new_shared_only(shared, rows as u32, rows as u32, Step::Prefill)?
    };
    took("prefill slot", [if whole { storage(Step::Prefill)? } else {
        tp2_ffn::Storage::shared_only_storage_bytes(&library, &official, rows as u32, rows as u32, Step::Prefill)?
    }; 2])?;
    let link = |masked: bool, observer| -> Result<V41Link<'_>> {
        let mock = MockExchange::new_observed(&library, 1, 2, rows, V41_HIDDEN * 2, TOPK, WIRE, masked, false, Some(bind_reply_reduce(&programs)?), observer)?;
        Ok(V41Link::from_mock(mock, 1, rows as u32, SPARKS))
    };
    let mut slot = devices[1].own(|| NativeTp4Wave::with_link(&library, link(false, None)?))?;
    slot.get_mut().install_tp2(tp2_ffn::Wave::on_storage(prefill))?;
    slot.get_mut().set_whole_pinned_layers(whole_layers.clone())?;
    let mut lane = devices[1].own(|| NativeTp4Wave::unlinked(&library, rows as u32))?;
    lane.get_mut().install_tp2(decode)?;
    let owners = CARDS.iter().map(|&card| Ok(vec![Box::new(lane.get().tp2_immutable_exl3_weights(card)?) as _])).collect::<Result<Vec<_>>>()?;
    let target = |card: usize, layer: usize| lane.get().tp2_fitq2_swap_target(card, layer);
    // The links and the lanes' outputs are another owner's.
    took("", [0; 2])?;
    let partial = if pull {
        let client = sparks_for(&library, view, areas.as_ref().context("no areas")?)?;
        PartialExpertCache::new_with_pull_for_test("DeepSeek-V4.1-Flash", &library, &devices, 1, V41_EXPERTS, rows, &cache, client, target, owners)?
    } else {
        PartialExpertCache::new_multi_with_landing("DeepSeek-V4.1-Flash", &library, &devices, 1, V41_EXPERTS, rows, &cache, &[], target, owners)?
    };
    let charged = |card: usize| -> Result<usize> {
        let parts = fitq2_partial_cache_components_with_landing("v41", card as u8, 1, &cache.split, None, 1)?;
        Ok(parts.iter().map(|part| match &part.kind {
            ComponentKind::Allocation { template, .. } if template.location == Location::coordinator(card as u8) => template.bytes as usize,
            _ => 0,
        }).sum())
    };
    if !boundary.is_online() { took("tables and split", [charged(0)?, charged(1)?])?; }
    let split_ids = CARDS.map(|card| partial.card_rtx_ids(card).buffer);
    let mock = devices[1].run(|| link(true, partial.observer()))?;
    lane.get_mut().restore_link(Some(mock))?;
    lane.get_mut().install_partial_cache(partial, whole_layers)?;

    let buffer = |card: usize, row: usize| Allocation::new(devices[card], rows * row, TEST);
    let inputs = |card: usize| -> Result<_> { Ok([buffer(card, 10240)?, buffer(card, WIRE)?, buffer(card, TOPK * 4)?, buffer(card, TOPK * 4)?]) };
    let mut rig = Rig {
        fixture: &fixture, library: &library, runtime: tokio::runtime::Builder::new_current_thread().enable_all().build()?,
        chain: chained.then(|| StageChain::on_devices(&library, &[0, 1])).transpose()?, lane, slot, modules,
        inputs: [inputs(0)?, inputs(1)?], routers: [Stream::new(devices[0])?, Stream::new(devices[1])?], split_ids, memory,
        disk: [half_from_disk(view, 2, 0)?, half_from_disk(view, 2, 1)?],
    };
    let result = test(&mut rig);
    for wave in [&mut rig.lane, &mut rig.slot] { wave.get_mut().retire_link(); }
    drop(rig);
    result
}

/// The launches and copies of one layer.
struct Trace {
    /// Of the expert modules: the wire decodes, the cores and their sums.
    modules: Vec<RecordedExl3Launch>,
    /// Of the main library: the sums over both cards `r` and of two values `a`.
    sums: Vec<RecordedExl3Launch>,
    programs: Vec<RecordedProgramLaunch>,
    copies: Vec<PeerOperation>,
}
impl Trace {
    /// Where the value at `at` came from, before copies between the cards.
    fn source(&self, mut at: usize) -> Result<usize> {
        loop {
            match self.copies.iter().filter(|copy| copy.dst == at).collect::<Vec<_>>()[..] {
                [] => return Ok(at),
                [copy] => at = copy.src,
                ref copies => anyhow::bail!("{} copies to one place", copies.len()),
            }
        }
    }
}

impl Rig<'_, '_> {
    pub(super) fn telemetry(&self) -> Result<OnlineCacheTelemetry> { self.lane.get().partial_telemetry().context("no online cache") }
    fn map(&self) -> Result<ExpertMapState> { self.lane.get().partial_map_state(true)?.context("no online map") }
    fn lane_streams(&self) -> [*mut std::ffi::c_void; 2] { [self.routers[0].raw, self.routers[1].raw] }

    /// One step of the decode lane over `layers`, each on the card that owns it.
    fn step(&mut self, layers: &[(usize, usize, &[Row])], kind: ExpertV2SourceKind, way: Way) -> Result<Vec<Output>> {
        let streams = self.lane_streams();
        // SAFETY: the token goes to `end_online_step_tp2` below, and the streams live as long as the rig.
        let token = unsafe { self.lane.get_mut().begin_online_step_tp2(streams)? };
        let outputs = layers.iter().map(|&(layer, owner, rows)| self.layer(layer, owner, rows, kind, way)
            .with_context(|| format!("layer {layer} of GPU {owner}"))).collect();
        unsafe { self.lane.get_mut().end_online_step_tp2(token, streams)? };
        outputs
    }

    /// Writes what the backbone hands to the experts of a layer: every row has bytes of its own.
    fn write(&self, owner: usize, rows: &[Row]) -> Result<[Buffer; 4]> {
        let width = [10240, WIRE, TOPK * 4, TOPK * 4];
        let buffers: [Buffer; 4] = std::array::from_fn(|at| Buffer { bytes: rows.len() * width[at], ..self.inputs[owner][at].buffer });
        let marked = |width: usize| rows.iter().flat_map(|row| [row.request, row.position].map(u64::to_le_bytes).concat().into_iter().cycle().take(width)).collect::<Vec<_>>();
        let ids = rows.iter().flat_map(|row| row.routes).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        let weights = rows.iter().flat_map(|row| (0..TOPK).flat_map(|slot| weight(row.position, slot).to_le_bytes())).collect::<Vec<_>>();
        Device { library: self.library, id: owner as i32 }.run(|| {
            for (buffer, bytes) in buffers.iter().zip([marked(width[0]), marked(width[1]), ids, weights]) { self.library.copy_h2d(*buffer, &bytes)?; }
            Ok(())
        })?;
        Ok(buffers)
    }

    fn layer(&mut self, layer: usize, owner: usize, rows: &[Row], kind: ExpertV2SourceKind, way: Way) -> Result<Output> {
        let buffers = self.write(owner, rows)?;
        let [values, wire, ids, weights] = buffers;
        self.fixture.forget_peer_operations(self.library)?;
        self.launches()?;
        self.fixture.record_program_launches(self.library)?;
        let tokens = rows.iter().map(|row| row.position).collect::<Vec<_>>();
        let request = rows.iter().map(|row| ExpertRow { request_id: row.request, position: row.position, kind }).collect::<Vec<_>>();
        let binding = QueryBinding::new(layer)?;
        let mut routed = test_decode_router_output(layer, rows.len() as u32, &tokens, values, wire, ids, weights, binding);
        routed.stream = self.routers[owner].raw;
        let input = FfnInput::for_test(layer, binding, values, &tokens);
        let phase = if kind == Prefill { UsagePhase::Prefill } else { UsagePhase::Decode };
        // Only decode and verify passes are chained.
        let chain = self.chain.as_ref().filter(|_| way != Way::Slot);
        let wave = if way == Way::Slot { self.slot.get_mut() } else { self.lane.get_mut() };
        // The choice of `LaneFfn::execute_tp4`.
        let partial = if phase == UsagePhase::Decode { wave.partial_layer_entry(layer) } else { None };
        let on_cards = way != Way::Sparks && (wave.has_local_layer(layer) || partial.is_some_and(|(_, complete)| complete));
        // SAFETY: every buffer outlives the drained layer, and nothing writes them meanwhile.
        let work = async { unsafe {
            Ok::<_, anyhow::Error>(if on_cards {
                wave.execute_tp2_ffn(phase, &input, &routed).await?.values
            } else if partial.is_some() && way == Way::Served {
                let ticket = wave.dispatch_partial_decode_ffn(&routed, 1, &request)?;
                wave.finish_partial_decode_tp2_ffn(phase, ticket, &input, &routed).await?.values
            } else {
                let pending = wave.dispatch_ffn(&routed, routed.stream, 1, &request)?;
                pending.wait_mock_landed()?;
                pending.finish_tp2(&input).await?.values
            })
        } };
        // The pass polls a layer on the GPU that owns it.
        let work = Device { library: self.library, id: owner as i32 }.future(work);
        let output = match chain {
            Some(chain) => {
                chain.set_device_order(true);
                chain.drain()?;
                let output = self.runtime.block_on(chain.handle().scope(work));
                chain.drain()?;
                output?
            }
            None => self.runtime.block_on(work)?,
        };
        self.routers[owner].drain()?;
        ensure!((output.device_id, output.bytes) == (owner as i32, rows.len() * 10240), "{} B of output on GPU {}", output.bytes, output.device_id);

        let (mut modules, own) = self.launches()?;
        // The wire decode is a launch of the main library.
        let (sums, wires) = own.into_iter().partition(|launch| matches!(launch.kind, 'a' | 'r'));
        modules.extend::<Vec<_>>(wires);
        let trace = Trace { modules, sums, programs: self.fixture.program_launches(self.library)?, copies: self.fixture.peer_operations(self.library)? };
        let wave = if way == Way::Slot { self.slot.get() } else { self.lane.get() };
        let mut out = Output { terms: Vec::new(), on_card: Default::default(), sent: false };
        let mut from = trace.source(output.ptr as usize)?;
        match &wave.mock_take_captured()[..] {
            [] => {}
            [sent] => {
                out.terms = self.on_sparks(sent, layer, rows, wire)?;
                out.sent = true;
                // One reduction adds the Sparks' reply to what the cards computed.
                let intake = wave.mock_intake().context("no mock Sparks")?;
                let landing = sent.landing.as_ref().context("the wave lands nowhere")?[0];
                let reply = intake.ptr as usize + landing.offset;
                let reductions = trace.programs.iter().filter(|launch| launch.ptrs.get(9) == Some(&from)).collect::<Vec<_>>();
                let [reduce] = reductions[..] else { anyhow::bail!("{} reductions write the output", reductions.len()) };
                assert_eq!((reduce.ptrs[0], landing.bytes), (reply, rows.len() * 10240), "the reply that is added");
                let card = self.card(from)?;
                assert_eq!((reduce.device as usize, reduce.scalars[0]), (card, rows.len() as u64), "the GPU and the rows of the reduction");
                assert_eq!((self.card(reply)?, self.card(reduce.ptrs[8])?), (card, card), "what the reduction on GPU {card} reads");
                from = reduce.ptrs[8];
            }
            sent => anyhow::bail!("{} waves to the Sparks", sent.len()),
        }
        self.summands(&trace, layer, owner, rows, buffers, from, &mut out)?;
        out.terms.sort();
        Ok(out)
    }

    /// What the value at `at` adds up, on whichever card.
    #[allow(clippy::too_many_arguments)]
    fn summands(&self, trace: &Trace, layer: usize, owner: usize, rows: &[Row], inputs: [Buffer; 4], at: usize, out: &mut Output) -> Result<()> {
        let at = trace.source(at)?;
        let sums = trace.sums.iter().filter(|launch| launch.ptrs[2] == at).collect::<Vec<_>>();
        if let [sum] = sums[..] {
            assert_eq!(sum.rows, if sum.kind == 'a' { rows.len() * V41_HIDDEN } else { rows.len() }, "the extent of a sum {}", sum.kind);
            let card = self.card(at)?;
            for ptr in &sum.ptrs { assert_eq!(self.card(*ptr)?, card, "a sum {} on GPU {card} uses the other card's memory", sum.kind); }
            assert_eq!(self.launched_on(sum)?, card, "the GPU of a sum {}", sum.kind);
            self.summands(trace, layer, owner, rows, inputs, sum.ptrs[0], out)?;
            return self.summands(trace, layer, owner, rows, inputs, sum.ptrs[1], out);
        }
        ensure!(sums.is_empty(), "{} sums write one value", sums.len());
        let card = self.card(at)?;
        // The rows that this card reads are the owner's, whole and in order.
        let read = |name: &str, ptrs: &[usize], from: Buffer| -> Result<Buffer> {
            let mut found = Vec::new();
            for &ptr in ptrs { if ptr != 0 && trace.source(ptr)? == from.ptr as usize { found.push(ptr); } }
            found.dedup();
            let [ptr] = found[..] else { anyhow::bail!("GPU {card} reads the {name} from {} places", found.len()) };
            let here = Buffer { ptr: ptr as *mut _, device_id: card as i32, ..from };
            ensure!(self.card(ptr)? == card, "GPU {card} reads the {name} of the other card");
            ensure!(self.bytes(here)? == self.bytes(from)?, "GPU {card} reads other {name} than the router wrote");
            Ok(here)
        };
        let [values, wire, ids, weights] = inputs;
        if trace.programs.iter().any(|launch| launch.ptrs.contains(&at)) {
            let launches = trace.programs.iter().filter(|launch| launch.device == card as i32).flat_map(|launch| launch.ptrs.iter().copied()).collect::<BTreeSet<_>>();
            read("rows of the shared expert", &launches.into_iter().collect::<Vec<_>>(), values)?;
            out.terms.push(Term::Shared { half: card });
            return Ok(());
        }
        ensure!(trace.modules.iter().any(|launch| matches!(launch.kind, 'c' | 's') && launch.ptrs.contains(&at)), "nothing writes a summand on GPU {card}");
        let target = self.lane.get().tp2_fitq2_swap_target(card, layer)?.context("no experts on the card")?;
        let cores = trace.modules.iter().filter(|launch| launch.kind == 'c' && launch.ptrs.contains(&(target.descriptor_map.ptr as usize))).collect::<Vec<_>>();
        let [core] = cores[..] else { anyhow::bail!("{} cores read the tables of GPU {card}", cores.len()) };
        assert_eq!(self.launched_on(core)?, card, "the GPU of the experts");
        read("gate weights", &core.ptrs, weights)?;
        let decodes = trace.modules.iter().filter(|launch| launch.kind == 'w' && core.ptrs.contains(&launch.ptrs[1])).collect::<Vec<_>>();
        for decode in &decodes { assert_eq!((self.launched_on(decode)?, decode.rows), (card, rows.len()), "the GPU and the rows of a wire decode"); }
        let wires = decodes.iter().map(|launch| launch.ptrs[0]).collect::<Vec<_>>();
        read("rows of the experts", &wires, wire)?;
        // A split leaves its own ids beside the router's; the core reads one of the two.
        let split = Buffer { bytes: ids.bytes, ..self.split_ids[owner] };
        let ids = read("route ids", &core.ptrs, split).or_else(|_| read("route ids", &core.ptrs, ids))?;
        for (at, id) in self.bytes(ids)?.chunks_exact(4).map(|id| i32::from_le_bytes(id.try_into().unwrap())).enumerate().filter(|(_, id)| *id != -1) {
            ensure!(id >= 0, "GPU {card} reads the route id {id}");
            let digest = on_the_card(self.library, &target, id as usize)?.with_context(|| format!("GPU {card} computes expert {id}, which it does not hold"))?;
            let expert = match WATCHED.iter().any(|(watched, _)| *watched == layer) {
                true => *self.disk[card].get(&(layer, digest)).with_context(|| format!("expert {id} on GPU {card} holds other bytes than the checkpoint"))?,
                false => id as u32,
            };
            out.terms.push(Term::Expert { position: rows[at / TOPK].position, expert, half: card, weight: weight(rows[at / TOPK].position, at % TOPK).to_bits() });
            out.on_card[card].insert(id as u32);
        }
        Ok(())
    }

    /// What the Sparks add up for a wave: both halves of the routes of its mask, or of all of them without one.
    fn on_sparks(&self, sent: &CapturedWave, layer: usize, rows: &[Row], wire: Buffer) -> Result<Vec<Term>> {
        assert_eq!((sent.header.layer_id as usize, sent.header.row_count as usize, sent.routes.len()), (layer, rows.len(), rows.len() * TOPK));
        ensure!(sent.rows.iter().zip(rows).all(|(sent, row)| (sent.source_request_id, sent.token_position) == (row.request, row.position)), "rows of other tokens");
        ensure!(sent.hidden_payload == self.bytes(wire)?, "the Sparks get {} B of other rows", sent.hidden_payload.len());
        let masks = sent.route_masks.clone().unwrap_or(vec![u32::MAX; rows.len()]);
        ensure!(masks.len() == rows.len(), "{} masks", masks.len());
        Ok(sent.routes.iter().enumerate().filter(|(at, _)| masks[at / TOPK] >> (at % TOPK) & 1 == 1).flat_map(|(_, route)| {
            CARDS.map(|half| Term::Expert { position: rows[route.row_index as usize].position, expert: route.expert_id, half, weight: route.gate_weight.to_bits() })
        }).collect())
    }

    fn card(&self, at: usize) -> Result<usize> {
        let (card, _) = self.fixture.device_extent(self.library, at)?.with_context(|| format!("{at:#x} is no allocation"))?;
        Ok(card as usize)
    }
    fn launched_on(&self, launch: &RecordedExl3Launch) -> Result<usize> {
        // SAFETY: the streams of a layer live as long as the rig.
        Ok(unsafe { self.library.cuda_stream_device(launch.stream as *mut _)? } as usize)
    }
    fn bytes(&self, buffer: Buffer) -> Result<Vec<u8>> {
        let mut bytes = vec![0; buffer.bytes];
        self.library.copy_d2h_quiescent(&mut bytes, buffer)?;
        Ok(bytes)
    }
    /// The launches since the last call: the expert modules' and the main library's.
    fn launches(&self) -> Result<(Vec<RecordedExl3Launch>, Vec<RecordedExl3Launch>)> {
        Ok((self.modules.iter().map(Fixture::take_exl3_launches).collect::<Result<Vec<_>>>()?.concat(), Fixture::take_exl3_launches(self.library)?))
    }

    /// The watched experts that each card holds now, by what its slots hold; an error when a table names a slot with other bytes.
    fn held(&self, layer: usize) -> Result<[BTreeSet<u32>; 2]> {
        let held = |card: usize| -> Result<BTreeSet<u32>> {
            let target = self.lane.get().tp2_fitq2_swap_target(card, layer)?.context("no experts on the card")?;
            let mut held = BTreeSet::new();
            for &expert in WATCHED.iter().filter(|(watched, _)| *watched == layer).flat_map(|(_, experts)| experts) {
                if let Some(digest) = on_the_card(self.library, &target, expert)? {
                    ensure!(self.disk[card].get(&(layer, digest)) == Some(&(expert as u32)), "the slot of expert {expert} on GPU {card} holds other bytes");
                    held.insert(expert as u32);
                }
            }
            Ok(held)
        };
        Ok([held(0)?, held(1)?])
    }
}

/// The layers 1 and 2, each on both cards in turn: the decoder's first half lies on GPU 0, its second on GPU 1.
const BOTH: [(usize, usize); 4] = [(1, 0), (2, 0), (1, 1), (2, 1)];

fn rows(request: u64, first: u64, routes: &[Routes]) -> Vec<Row> {
    routes.iter().zip(first..).map(|(&routes, position)| Row { request, position, routes }).collect()
}

/// Routes that take `layer` apart in every way: all to the cards, all to the Sparks, mixed, and in changing places.
fn mixed(layer: usize) -> [Routes; 6] {
    let [a, b, c, d, free] = if layer == 1 { [0, 1, 2, 3, 8] } else { [10, 11, 12, 13, 18] };
    [[a, b, c, d, free, free + 1], [300, 301, 302, 303, 304, 305], [a, 300, b, 301, c, 302], [free + 1, 383, d, free, 310, a], [300, a, 301, b, 302, c], [311, 312, 313, 314, 315, d]]
}

/// Which experts of `layer` a card computes at the start.
fn resident(layer: usize, boundary: ExpertSwapBoundary, expert: u32) -> bool {
    let held = if layer == 1 { LAYER1 } else { LAYER2 };
    // `on` starts with the last two of each width class free.
    let free = if boundary.is_online() { 4 } else { 0 };
    (held.start..held.end - free).contains(&(expert as usize))
}

#[test]
fn both_cards_and_the_sparks_add_what_the_sparks_alone_would_add() -> Result<()> {
    for (boundary, chained) in [(ExpertSwapBoundary::Static, true), (ExpertSwapBoundary::On, true), (ExpertSwapBoundary::On, false)] {
        on_cards(Start { boundary, chained, ..STATIC }, |rig| {
            for layer in [1, 2] {
                let rows = rows(7, 40, &mixed(layer));
                for rows in [&rows[..], &rows[..1], &rows[1..2], &rows[2..5]] {
                    for owner in CARDS {
                        let alone = rig.step(&[(layer, owner, rows)], Decode, Way::Sparks)?.remove(0);
                        let split = rig.step(&[(layer, owner, rows)], Decode, Way::Served)?.remove(0);
                        let what = format!("{boundary}: layer {layer} on GPU {owner}, {} rows", rows.len());
                        same(&alone.terms, &model(rows), &format!("{what}: the Sparks alone"));
                        same(&split.terms, &alone.terms, &what);
                        let wanted = rows.iter().flat_map(|row| row.routes).filter(|&expert| resident(layer, boundary, expert)).collect::<BTreeSet<_>>();
                        assert_eq!(split.on_card, [wanted.clone(), wanted], "{what}: the experts of each card");
                        assert!(alone.on_card.iter().all(BTreeSet::is_empty) && alone.sent && split.sent, "{what}");
                    }
                }
            }
            // A layer that lies on the cards as a whole needs no Sparks.
            let rows = rows(7, 40, &[[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0]]);
            for owner in CARDS {
                let whole = rig.step(&[(0, owner, &rows)], Decode, Way::Served)?.remove(0);
                same(&whole.terms, &model(&rows), &format!("{boundary}: layer 0 on GPU {owner}"));
                assert!(!whole.sent);
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// The rows of a verify step: a request's next token and its drafts, and the same for a second request.
fn drafted(layer: usize, first: u64) -> Vec<Row> {
    let [a, b, c, d, e, f] = mixed(layer);
    [rows(1, first, &[a, b, c, d]), rows(2, 900 + first, &[e, f, a])].concat()
}

#[test]
fn a_verify_step_adds_for_each_row_what_plain_decode_adds() -> Result<()> {
    for (boundary, chained) in [(ExpertSwapBoundary::Static, true), (ExpertSwapBoundary::On, true), (ExpertSwapBoundary::On, false)] {
        on_cards(Start { boundary, chained, ..STATIC }, |rig| {
            for (layer, owner) in BOTH {
                let plain = |rig: &mut Rig<'_, '_>, row: Row| Ok::<_, anyhow::Error>(rig.step(&[(layer, owner, &[row])], Decode, Way::Served)?.remove(0));
                let verify = drafted(layer, 40);
                let output = rig.step(&[(layer, owner, &verify)], MtpVerify, Way::Served)?.remove(0);
                same(&output.terms, &model(&verify), &format!("{boundary}: a verify step of layer {layer} on GPU {owner}"));
                for &row in &verify { same(&output.row(row.position), &plain(rig, row)?.terms, &format!("{boundary}: layer {layer} on GPU {owner}, {row:?}")); }
                // Both requests keep two rows. The rejected tokens' rows are gone: others are at their positions now.
                let next = [rows(1, 42, &mixed(layer)[4..]), rows(2, 942, &mixed(layer)[1..2])].concat();
                assert!(next.iter().all(|next| verify.iter().all(|row| row.position != next.position || row.routes != next.routes)));
                let output = rig.step(&[(layer, owner, &next)], MtpVerify, Way::Served)?.remove(0);
                same(&output.terms, &model(&next), &format!("{boundary}: after the rejected drafts"));
                for &row in &next { same(&output.row(row.position), &plain(rig, row)?.terms, &format!("{boundary}: after the rejected drafts, {row:?}")); }
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
fn prefill_in_parts_adds_what_one_part_adds() -> Result<()> {
    for whole in [true, false] {
        on_cards(Start { whole, ..STATIC }, |rig| {
            for (layer, owner) in BOTH.into_iter().chain([(0, 0), (0, 1)]) {
                // Layer 0 holds the first experts only, so its rows ask for no others.
                let routes = if layer == 0 { vec![[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0], [1, 0, 3, 2, 5, 4], [2, 3, 0, 1, 4, 5], [4, 5, 0, 1, 2, 3], [3, 2, 1, 0, 5, 4]] } else { mixed(layer).to_vec() };
                let prompt = rows(3, 0, &routes);
                let mut part = |rows: &[Row]| Ok::<_, anyhow::Error>(rig.step(&[(layer, owner, rows)], Prefill, Way::Slot)?.remove(0));
                let (one, first, second) = (part(&prompt)?, part(&prompt[..4])?, part(&prompt[4..])?);
                same(&one.terms, &model(&prompt), &format!("layer {layer} on GPU {owner}, whole layers: {whole}"));
                for row in &prompt {
                    let parts = if row.position < 4 { &first } else { &second };
                    same(&parts.row(row.position), &one.row(row.position), &format!("layer {layer} on GPU {owner}, whole layers: {whole}, {row:?}"));
                }
                // A layer that the cards hold in part is the Sparks' as a whole in prefill.
                for part in [one, first, second] {
                    assert_eq!((part.sent, part.on_card[0].is_empty(), part.on_card[1].is_empty()), if whole && layer == 0 { (false, false, false) } else { (true, true, true) });
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
fn a_step_of_128_rows_adds_each_expert_once() -> Result<()> {
    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        on_cards(Start { boundary, rows: 128, ..STATIC }, |rig| {
            for (layer, owner) in BOTH {
                // Other routes in every row: from no expert on the cards to four.
                let held = if layer == 1 { 0 } else { 10 };
                let routes = (0..128).map(|row| std::array::from_fn(|slot| {
                    if slot < row % 5 { held + ((row + slot) % 4) as u32 } else { (100 + (row * 2 + slot * 7) % 280) as u32 }
                })).collect::<Vec<Routes>>();
                for rows in [&rows(5, 1000, &routes)[..], &rows(5, 1000, &routes)[..127]] {
                    let split = rig.step(&[(layer, owner, rows)], MtpVerify, Way::Served)?.remove(0);
                    same(&split.terms, &model(rows), &format!("{boundary}: layer {layer} on GPU {owner}"));
                    assert!(split.sent && split.on_card.iter().all(|card| card.len() == 4), "{:?}", split.on_card);
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
fn without_whole_layers_the_split_layers_stay_exact() -> Result<()> {
    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        on_cards(Start { boundary, whole: false, ..STATIC }, |rig| {
            let rows = rows(1, 5, &[[300, 1, 301, 302, 10, 11], [0, 1, 10, 11, 200, 201]]);
            // Layer 0 has nothing on the cards: its wave goes to the Sparks as it is.
            for (layer, owner) in BOTH.into_iter().chain([(0, 0), (0, 1)]) {
                let output = rig.step(&[(layer, owner, &rows)], Decode, Way::Served)?.remove(0);
                same(&output.terms, &model(&rows), &format!("{boundary}: layer {layer} on GPU {owner}"));
                assert_eq!(output.on_card.each_ref().map(BTreeSet::is_empty), [layer == 0; 2], "{boundary}: layer {layer}");
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Calls `work` until it says that it is done.
fn until(what: &str, mut work: impl FnMut() -> Result<bool>) -> Result<()> {
    let end = Instant::now() + Duration::from_secs(60);
    while !work()? {
        ensure!(Instant::now() < end, "waited in vain for {what}");
        std::thread::sleep(Duration::from_millis(1));
    }
    Ok(())
}

/// Rows that want experts of the cards and, more often, watched experts of the Sparks: of layer 1 on GPU 0, and of layer 2 on GPU 1.
fn wanting() -> [Vec<Row>; 2] {
    [rows(1, 60, &[[0, 1, 2, 3, 100, 101], [100, 101, 102, 103, 0, 1], [100, 101, 102, 103, 300, 301]]),
        rows(1, 60, &[[10, 11, 12, 13, 200, 201], [200, 201, 202, 203, 10, 11], [200, 201, 202, 203, 300, 301]])]
}

impl Rig<'_, '_> {
    /// A verify step over both halves of the decoder, and plain decode of each of its rows: both on the map of now. Returns the
    /// experts that the cards computed, by layer.
    fn round(&mut self) -> Result<[BTreeSet<u32>; 2]> {
        let [first, second] = wanting();
        let verify = self.step(&[(1, 0, &first), (2, 1, &second)], MtpVerify, Way::Served)?;
        for (output, rows) in verify.iter().zip([&first, &second]) {
            same(&output.terms, &model(rows), "a verify step");
            assert_eq!(output.on_card[0], output.on_card[1], "the cards computed halves of different experts");
        }
        let mut plain = [BTreeSet::new(), BTreeSet::new()];
        for at in 0..first.len() {
            let decode = self.step(&[(1, 0, &first[at..=at]), (2, 1, &second[at..=at])], Decode, Way::Served)?;
            for (layer, output) in decode.into_iter().enumerate() {
                let position = [&first, &second][layer][at].position;
                same(&output.terms, &verify[layer].row(position), &format!("row {at} of layer {}", layer + 1));
                plain[layer].extend(&output.on_card[0]);
            }
        }
        let computed = [0, 1].map(|layer| verify[layer].on_card[0].clone());
        assert_eq!(computed, plain, "plain decode ran on another map than the verify step");
        Ok(computed)
    }
    /// The watched experts that the tables of both cards name, by layer.
    fn on_both(&self) -> Result<[BTreeSet<u32>; 2]> {
        let of = |layer: usize| -> Result<BTreeSet<u32>> {
            let [left, right] = self.held(layer)?;
            assert_eq!(left, right, "the cards' tables of layer {layer} differ");
            Ok(left)
        };
        Ok([of(1)?, of(2)?])
    }
    /// Lets transfers go on until a swap waits for the map.
    fn ready(&mut self) -> Result<()> {
        until("a swap that is ready", || {
            self.lane.get_mut().pump_online_transfers()?;
            Ok(self.telemetry()?.ready_commits_pending > 0)
        })
    }
}

#[test]
fn a_map_change_between_rounds_moves_both_halves_and_a_pin_holds_them() -> Result<()> {
    on_cards(SWAPS, |rig| {
        let mut card = rig.round()?;
        assert_eq!(card, [BTreeSet::from([0, 1, 2, 3]), BTreeSet::from([10, 11, 12, 13])]);
        let (mut rounds, mut moved) = (0, [false; 2]);
        until("swaps in both layers", || {
            rig.lane.get_mut().begin_online_round();
            rounds += 1;
            let before = (rig.map()?.epoch, rig.telemetry()?.swaps_committed);
            let tables = rig.on_both()?;
            assert_eq!(rig.telemetry()?.active_map_pins, 1);
            assert_eq!(rig.round()?, card, "the experts at the start of a round");
            rig.ready()?;
            rig.lane.get_mut().tick_online_cache()?;
            assert_eq!(rig.round()?, card, "the experts within a round");
            assert_eq!(rig.on_both()?, tables, "the tables within a round");
            assert_eq!((rig.map()?.epoch, rig.telemetry()?.swaps_committed), before, "a swap within a round");
            rig.lane.get_mut().end_online_round();
            rig.lane.get_mut().tick_online_cache()?;
            assert!(rig.telemetry()?.swaps_committed > before.1, "the round's end commits what was ready");
            // The host decided; no card changes before the next step begins, and then both do.
            assert_eq!(rig.on_both()?, tables, "a table changed between two steps");
            let next = rig.round()?;
            assert_ne!(rig.on_both()?, tables, "the tables after a swap");
            let state = rig.map()?;
            assert_eq!(state.host, state.card);
            for (layer, moved) in moved.iter_mut().enumerate() { *moved |= next[layer] != card[layer]; }
            card = next;
            Ok(moved == [true; 2])
        })?;
        let telemetry = rig.telemetry()?;
        assert_eq!((telemetry.active_map_pins, telemetry.pinned_rounds_started, telemetry.pinned_rounds_released), (0, rounds, rounds));
        Ok(())
    })
}

#[test]
fn no_card_changes_before_both_have_their_halves() -> Result<()> {
    on_cards(SWAPS, |rig| {
        for late in [1, 0] {
            let card = rig.round()?;
            let (tables, before) = (rig.on_both()?, rig.telemetry()?);
            // Nothing that the late card queues from now on ends.
            rig.fixture.hold_device_events(rig.library, late, true)?;
            until("a repack", || {
                rig.lane.get_mut().tick_online_cache()?;
                Ok(rig.telemetry()?.repacks_started > before.repacks_started)
            })?;
            // Time enough for the other card's half.
            for _ in 0..50 {
                rig.lane.get_mut().tick_online_cache()?;
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(rig.telemetry()?.swaps_committed, before.swaps_committed, "a swap with half an expert, GPU {late} late");
            assert_eq!((rig.round()?, rig.on_both()?), (card.clone(), tables.clone()), "GPU {late} late");
            rig.fixture.hold_device_events(rig.library, late, false)?;
            until("the swap", || {
                rig.lane.get_mut().tick_online_cache()?;
                Ok(rig.telemetry()?.swaps_committed > before.swaps_committed)
            })?;
            rig.round()?;
            assert_ne!(rig.on_both()?, tables, "GPU {late} was late");
        }
        Ok(())
    })
}

#[test]
fn every_stream_that_reads_the_map_waits_for_its_change_on_its_own_card() -> Result<()> {
    on_cards(SWAPS, |rig| {
        rig.round()?;
        let before = rig.telemetry()?.swaps_committed;
        until("a swap", || {
            rig.lane.get_mut().tick_online_cache()?;
            Ok(rig.telemetry()?.swaps_committed > before)
        })?;
        let tables = rig.on_both()?;
        let streams = rig.lane_streams();
        let readers = CARDS.map(|card| rig.lane.get().tp2_streams(card).map(|[shared, routed]| [streams[card] as usize, shared as usize, routed as usize]));
        let readers = [readers[0].as_ref().unwrap(), readers[1].as_ref().unwrap()];
        let events = |rig: &Rig<'_, '_>| rig.fixture.stream_events(rig.library);
        let at = events(rig)?.len();
        // SAFETY: the streams live as long as the rig, and the step ends below.
        let token = unsafe { rig.lane.get_mut().begin_online_step_tp2(streams)? };
        let begun = events(rig)?;
        assert_ne!(rig.on_both()?, tables, "the change is not on the cards when the step has begun");
        // The stream that changed a card's tables recorded an event, and all that read them wait for it.
        let record = |events: &[cuteafd_ffi::native_library_lifetime_fixture::StreamEventOp], event: usize| events.iter().rev().find(|op| !op.is_wait && op.event == event).map(|op| op.stream);
        let publishers = readers.map(|readers| {
            let waited = readers.iter().flat_map(|&reader| begun[at..].iter().enumerate().filter(move |(_, op)| op.is_wait && op.stream == reader)
                .filter_map(|(until, op)| record(&begun[at..at + until], op.event)).map(move |from| (reader, from))).collect::<BTreeSet<_>>();
            let publishers = waited.iter().map(|(_, from)| *from).collect::<BTreeSet<_>>();
            assert_eq!(publishers.len(), 1, "{waited:?}");
            let publisher = *publishers.first().unwrap();
            for reader in readers { assert!(*reader == publisher || waited.contains(&(*reader, publisher)), "stream {reader:#x} reads the map without waiting for its change"); }
            publisher
        });
        for (card, publisher) in publishers.iter().enumerate() {
            // SAFETY: as above.
            let on = unsafe { rig.library.cuda_stream_device(*publisher as *mut _)? };
            assert_eq!(on as usize, card, "the tables of GPU {card} are changed on a stream of GPU {on}");
        }
        // GPU 0 publishes on its expert stream. GPU 1 does on the stream of the landing, which none of the three readers is: all of them
        // have to join it at the end.
        assert_eq!(publishers[0], readers[0][1]);
        assert!(!readers[1].contains(&publishers[1]));
        let at = begun.len();
        // SAFETY: as above.
        unsafe { rig.lane.get_mut().end_online_step_tp2(token, streams)? };
        let ended = events(rig)?;
        // The step's end, which frees the old slots, comes after all of them.
        for (readers, publisher) in readers.iter().zip(publishers) {
            let fence = ended[at..].iter().rposition(|op| !op.is_wait && op.stream == publisher).context("a card does not say when its step ended")?;
            for reader in readers.iter().filter(|reader| **reader != publisher) {
                let joined = ended[at..at + fence].iter().enumerate().any(|(until, op)| op.is_wait && op.stream == publisher && record(&ended[at..at + until], op.event) == Some(*reader));
                assert!(joined, "the step ends before stream {reader:#x} has read the map");
            }
        }
        rig.round()?;
        Ok(())
    })
}

#[test]
fn each_card_takes_what_the_plan_charges_it() -> Result<()> {
    for start in [STATIC, Start { whole: false, ..STATIC }, Start { rows: 128, ..STATIC }] {
        on_cards(start, |rig| {
            assert_eq!(rig.memory.iter().map(|part| part.0).collect::<Vec<_>>(), ["experts", "decode lane", "prefill slot", "tables and split"]);
            for (part, took, planned) in &rig.memory {
                assert!(took.iter().all(|&bytes| bytes > 0), "{part}");
                assert_eq!(took, planned, "{part} on GPU 0 and GPU 1, {} rows, whole layers: {}", start.rows, start.whole);
            }
            Ok(())
        })?;
    }
    Ok(())
}
