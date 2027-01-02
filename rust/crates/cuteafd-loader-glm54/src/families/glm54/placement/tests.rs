use super::*;
use crate::families::glm54::{admission::*, draft::DraftRequest, launch::LaunchRequest, programs::Purpose, step::pinned_tables,
    testing::{self, exported_scratch, INDEX_PREFILL_SCRATCH}, Catalog, Launch};
use cuteafd_core::MlaKvLayout;
use cuteafd_loader_placement::plan::{checkpoint::{Checkpoint, CheckpointView, CoreView}, fitq_decode, fitq_prefill};
use cuteafd_loader_plan::plan::MediaMode;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

const GIB: u64 = 1 << 30;
/// An RTX PRO 6000 and a Spark, as the planner sees them.
const CARD: u64 = 95 * GIB;
const SPARK: u64 = 115 * GIB;

pub(crate) struct Package {
    _dir: tempfile::TempDir,
    pub checkpoint: Checkpoint,
    pub catalog: Catalog,
    pub programs: PathBuf,
    pub drafter: PathBuf,
}

/// The two packages: experts at 4 bits (338 GiB) and at 3 bits (253 GiB).
pub(crate) fn package(code: &'static str) -> &'static Package {
    static FQ4: OnceLock<Package> = OnceLock::new();
    static FQ3: OnceLock<Package> = OnceLock::new();
    let cell = match code { "fq4" => &FQ4, "fq3" => &FQ3, _ => unreachable!() };
    cell.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let inputs = testing::write_planner_inputs(dir.path(), match code { "fq4" => |_| "fq4", _ => |_| "fq3" });
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let catalog = Catalog::open(&view).unwrap();
        Package { checkpoint: Checkpoint::open_view(&view).unwrap(), catalog, programs: inputs.programs, drafter: inputs.drafter, _dir: dir }
    })
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Case {
    code: &'static str,
    kv: MlaKvLayout,
    gpus: usize,
    sparks: usize,
    context: usize,
    sequences: usize,
    /// The drafter in BF16, which converts nothing on the card.
    plain_draft: bool,
    vision: MediaMode,
}

const CASE: Case = Case { code: "fq4", kv: MlaKvLayout::Fp8, gpus: 1, sparks: 4, context: 1 << 20, sequences: 16,
    plain_draft: false, vision: MediaMode::Off };

impl Case {
    fn launch(self) -> anyhow::Result<Launch> {
        let package = package(self.code);
        let mut catalog = package.catalog.clone();
        catalog.cfg = catalog.cfg.with_kv_cache(self.kv);
        let request = LaunchRequest { purpose: Purpose::Serve, programs: &package.programs, sms: &[188, 188][..self.gpus], sparks: self.sparks, decode_rows: 64,
            prefill_rows: 2752, waves: if self.sparks == 0 { 1 } else { 3 }, context: self.context, sequences: self.sequences,
            prefill: fitq_prefill::Request::Auto, decode: fitq_decode::Request::AUTO };
        let view = package.checkpoint.view.as_ref().unwrap();
        if self.kv == MlaKvLayout::Fp8 { return Launch::open(view, Arc::new(catalog), &request); }
        // Other records have programs of their own.
        let dir = package.programs.with_file_name(format!("programs-{}", self.kv));
        std::fs::create_dir_all(&dir)?;
        let programs = testing::install(&dir, &catalog.cfg, catalog.routed_programs(view)?, exported_scratch);
        Launch::open(view, Arc::new(catalog), &LaunchRequest { programs: &programs, ..request })
    }

    /// Its facts, which several tests share.
    fn inputs(self) -> Arc<Glm54Inputs> {
        static KNOWN: Mutex<Vec<(Case, Arc<OnceLock<Arc<Glm54Inputs>>>)>> = Mutex::new(Vec::new());
        let cell = {
            let mut known = KNOWN.lock().unwrap();
            match known.iter().find(|(case, _)| *case == self) {
                Some((_, cell)) => cell.clone(),
                None => { known.push((self, Default::default())); known.last().unwrap().1.clone() }
            }
        };
        cell.get_or_init(|| Arc::new(self.gather())).clone()
    }

    fn gather(self) -> Glm54Inputs { self.gather_on(Cards::Planned(vec![CARD; self.gpus]), None) }

    fn gather_on(self, cards: Cards, pool_tokens: Option<u64>) -> Glm54Inputs {
        self.gather_with(cards, pool_tokens, SparkReplyFormats::default()).unwrap()
    }

    fn gather_with(self, cards: Cards, pool_tokens: Option<u64>, replies: SparkReplyFormats) -> anyhow::Result<Glm54Inputs> {
        self.gather_drafter(cards, pool_tokens, replies, None)
    }

    fn gather_drafter(self, cards: Cards, pool_tokens: Option<u64>, replies: SparkReplyFormats, mtp: Option<usize>) -> anyhow::Result<Glm54Inputs> {
        let package = package(self.code);
        let launch = self.launch().unwrap();
        let mut request = FactsRequest {
            checkpoint: &package.checkpoint,
            launch: &launch,
            cards,
            sparks: vec![SPARK; self.sparks],
            explicit_context: false,
            pool_tokens,
            target_pool_tokens: None,
            draft: Some(DraftRequest { snapshot: &package.drafter, home: if self.gpus == 2 { DraftHome::Gpu1 } else { DraftHome::Gpu0 },
                context_slots: 20, sequences: 8, fp8: self.plain_draft.then_some(false), kv_cache: cuteafd_core::WindowedPlaneKvLayout::Fp8, sms: 188 }),
            vision: self.vision,
            vision_replicas: 1,
            media_cache_bytes: None,
            host: (256 * GIB, 240 * GIB),
            host_cache_bytes: None,
            prefix_entries: 32,
            prefix_mark_budget: GIB,
            prefix_slots: Some(24),
            prefix_min_tokens: None,
            replies,
            decode_graphs: true,
            expert_usage: true,
            resident_weight_limit: None,
            kv_tier: Default::default(),
        };
        let Some(depth) = mtp else { return gather(&request) };
        assert!(gather_mtp(&request, depth).is_err());
        request.draft = None;
        gather_mtp(&request, depth)
    }
}

/// The worker refuses such a prefill request, so the plan must not accept it. Compressed decode replies are fine, and so is
/// either where the cards hold every expert.
#[test]
fn a_compressed_prefill_reply_is_refused_before_the_start() {
    use cuteafd_core::SparkReplyFormat::{Bf16, Fp8, Nvfp4};
    let gather = |sparks, prefill, decode| Case { sparks, ..CASE }.gather_with(Cards::Planned(vec![CARD]), None,
        SparkReplyFormats { prefill, decode }).map(drop);
    for format in [Fp8, Nvfp4] {
        let error = format!("{:#}", gather(4, Some(format), None).unwrap_err());
        assert!(error.contains("SPARK_PREFILL_REPLY_FORMAT") && error.contains("EXL3_PREFILL=int8"), "{error}");
        gather(4, None, Some(format)).unwrap();
        gather(4, Some(Bf16), Some(format)).unwrap();
        gather(0, Some(format), Some(format)).unwrap();
    }
}

fn admit(inputs: &Glm54Inputs) -> Result<Admitted, Refusal> {
    inputs.admit(inputs.request(Onboard::Auto, SparkReplyFormats::default()))
}

/// The size of every allocation of a solved launch by its name. Two of one name would be one byte charged twice.
fn owners(solved: &ResolvedPlan) -> BTreeMap<&str, u64> {
    let mut out = BTreeMap::new();
    for owner in solved.facts.allocations.iter().filter(|owner| owner.view.is_none()) {
        assert!(out.insert(owner.id.as_str(), owner.bytes).is_none(), "{} twice", owner.id);
    }
    out
}

fn admitted(case: Case) -> (Arc<Glm54Inputs>, Admitted) {
    let inputs = case.inputs();
    let admitted = admit(&inputs).unwrap();
    (inputs, admitted)
}

/// What the driver takes for one allocation that grows with the pool.
fn rounded(bytes: usize) -> u64 { (bytes as u64).next_multiple_of(SM120_ALLOCATION_GRANULARITY_BYTES) }

#[test]
fn spark_charge_counts_intake_once() -> anyhow::Result<()> {
    use crate::families::glm54::routed;
    use cuteafd_loader_placement::placement::SparkWorkingSet;

    let endpoint = cuteafd_core::SparkEndpoint { ring_depth: None, capacity: 2752,
        ingress: cuteafd_core::SparkIngress::Fp8K32, partial_reply_bytes: None };
    let executions = routed::spark_executions(2752, 64, 3)?;
    // Per-rank device workspace from the K4 worker ledgers at decode 64 and prefill 2752.
    for (sparks, device) in [(2, 177_531_992), (4, 162_942_040)] {
        let launch = Case { sparks, ..CASE }.launch()?;
        let charges = launch.spark_charges()?;
        let rings = cuteafd_loader_plan::plan::layout::spark_rings_for_ranks(sparks)?;
        let working = SparkWorkingSet { rtx_layers: Vec::new(), spark_layers: (3..78).collect(),
            spark_ranks: sparks, prefill_lanes: 1 };
        for rank in 0..sparks {
            let workspace = launch.bank.spark_workspace(rank, &executions)?;
            assert_eq!((workspace.device_bytes, workspace.pinned_bytes), (device, 532_480));
            let io = working.rank_endpoints_io(rank, routed::GEOMETRY, &[endpoint], rings)?;
            assert!(io.intake > 0);
            let expected = device + 532_480 + io.host_exchange + io.row_indices + io.mapped_rings + io.endpoint_staging;
            for active in &charges[..charges.len() - 1] {
                assert_eq!(active[rank].owners, expected);
            }
            assert_eq!(charges.last().unwrap()[rank].owners, 0);
        }
    }
    Ok(())
}

#[test]
fn every_layout_is_planned_or_refused_for_the_right_reason() {
    for (code, half_bits) in [("fq4", 8), ("fq3", 6)] {
        // 75 layers of 256 experts with three matrices of 2048 x 6144: 337.5 and 253.1 GiB.
        let tiles = 75 * 256 * 3 * 2048 * 6144 * half_bits / 16;
        for (gpus, sparks) in [(1, 0), (1, 2), (1, 4), (2, 0), (2, 2), (2, 4)] {
            let case = Case { code, gpus, sparks, ..CASE };
            let inputs = case.inputs();
            let full = match (gpus, sparks) { (_, 0) => Some("rtx0"), (1, 2) if code != "fq3" => Some("spark0"), _ => None };
            if let Some(full) = full {
                let error = admit(&inputs).unwrap_err().to_string();
                assert!(error.contains(&format!("memory budget '{full}'")), "{code} {gpus}+{sparks}: {error}");
                continue;
            }
            let Admitted { placement, solved, .. } = admit(&inputs).unwrap();
            assert_eq!(inputs.graph_reserve.len(), gpus);
            for (gpu, policy) in inputs.graph_reserve.iter().enumerate() {
                assert_eq!(policy.bytes, if gpus == 1 { 406 << 20 } else { [642 << 20, 640 << 20][gpu] });
                let charges = solved.facts.allowances.iter().filter(|owner|
                    owner.location == Location::coordinator(gpu as u8) && graph_reserve::is_source(&owner.source))
                    .map(|owner| owner.bytes).collect::<Vec<_>>();
                assert_eq!(charges, [policy.bytes]);
            }
            let held = placement.onboard_layers;
            // Two Sparks have room for 215 GiB of experts beside what they need to run; the cards hold the rest.
            assert_eq!(held > 0, gpus == 2 || sparks == 2, "{code} {gpus}+{sparks}: {held}");
            let mut first = inputs.routed[..held].to_vec();
            first.sort_unstable();
            let on_cards = placement.layers.iter().enumerate().filter(|(_, layer)| !matches!(layer.experts, ExpertHome::Spark | ExpertHome::Dense))
                .map(|(layer, _)| layer).collect::<Vec<_>>();
            assert_eq!(on_cards, first);
            assert!(on_cards.iter().take(28).all(|layer| (26..54).contains(layer)), "looped layers go first: {on_cards:?}");
            assert!(placement.pool_tokens >= 262_144 && placement.pool_tokens % (64 * gpus as u64) == 0);
            // Every expert is in one place: together they take the package's size, and up to 6 GiB for row scales, and
            // for signs that every rank keeps.
            let on_sparks: u64 = inputs.spark_experts[held].iter().map(|rank| rank.experts).sum();
            let on_cards = if held == 0 { 0 } else { inputs.card_experts.arenas.iter().map(|card| card[held - 1].bytes() as u64).sum() };
            let more = (on_sparks + on_cards).checked_sub(tiles).unwrap();
            assert!(more < 6 * GIB, "{code} {gpus}+{sparks}: {more} bytes beside the codes");
            if (gpus, sparks) == (1, 4) {
                let launch = case.launch().unwrap();
                assert_eq!(launch.accounting(0).unwrap().routed_matrix_bytes.tiles * 4, tiles);
                assert_eq!(launch.expert_bits().unwrap(), half_bits as f64 / 2.0);
            }
            owners(&solved);
        }
    }
}

/// The expert programs' scratch is many allocations, and the driver rounds every one of them (#1202: 11 above 1 MiB at 3 bits, 11.8 MiB).
#[test]
fn the_card_pays_the_rounding_of_every_scratch_allocation() {
    let (inputs, Admitted { placement, solved, .. }) = admitted(Case { code: "fq3", sparks: 2, ..CASE });
    let requests = &inputs.card_experts.scratch;
    assert_eq!(requests.iter().sum::<u64>(), inputs.card_experts.workspace[0]);
    let id = format!("glm54.experts.0.scratch.{}", placement.onboard_layers);
    let tail = solved.facts.allocation_granularity.iter().find(|tail| tail.id == format!("{id}.tail")).unwrap();
    assert_eq!(tail.backings, [GranularityBacking { backing: id, requests: requests.clone() }]);
    let lost = |bytes: u64| rounded(bytes as usize) - bytes;
    let large: Vec<u64> = requests.iter().copied().filter(|&bytes| bytes > SM120_SHARED_REQUEST_BYTES).collect();
    assert!(large.len() > 1, "{requests:?}");
    assert_eq!(tail.bytes().unwrap(), large.iter().map(|&bytes| lost(bytes)).sum::<u64>());
    assert!(tail.bytes().unwrap() > lost(inputs.card_experts.workspace[0]));
}

/// What the driver takes after the sample is charged on every card, beside the code and the stream slabs (#1202), and
/// each of two cards pays more than one alone (#1212).
#[test]
fn every_card_pays_what_the_driver_takes_after_the_sample() {
    for (gpus, mib) in [(1, 12), (2, 20)] {
        let (_, Admitted { placement, .. }) = admitted(Case { code: "fq3", gpus, sparks: 2, ..CASE });
        assert_eq!(placement.items.len(), gpus);
        for (gpu, items) in placement.items.iter().enumerate() {
            let name = format!("glm54/driver-after-sample/gpu{gpu}");
            assert_eq!(items.iter().filter(|item| item.group == name).map(|item| item.bytes).sum::<u64>(), mib << 20, "{items:?}");
        }
    }
}

/// One card and two Sparks need the package with 3-bit experts. At 4 bits both Sparks lack the same, and the card is full.
#[test]
fn a_launch_that_does_not_fit_says_what_each_device_lacks() {
    let inputs = Case { sparks: 2, ..CASE }.inputs();
    let request = inputs.request(Onboard::Auto, SparkReplyFormats::default());
    let short = inputs.shortfall(request.clone()).unwrap().unwrap();
    let at = |held| inputs.shortfall(Request { onboard: Pin::Exact(held as u64), ..request.clone() }).unwrap().unwrap().missing;
    assert_eq!(short.missing, at(short.held));
    assert_eq!(short.missing.iter().map(|(budget, _)| budget.as_str()).collect::<Vec<_>>(), ["spark0", "spark1"]);
    assert!(at(short.held + 1).iter().any(|(budget, _)| budget == "rtx0"));
    // Half of a layer lies on each Spark: 256 experts x 3 matrices x 2048 x 6144 / 2 bytes, halved, and its scales and signs.
    let layer = at(short.held - 1)[0].1 - short.missing[0].1;
    assert!((2_415_919_104..2_500_000_000).contains(&layer), "{layer}");
    assert!(short.to_string().contains("spark0 lacks ") && short.to_string().contains(" GiB and spark1 lacks "), "{short}");

    // Little missing is said in MiB, not as "0.0 GiB".
    let little = Shortfall { missing: vec![("rtx0".into(), 24_903_680), ("spark0".into(), 1 << 30)], ..short };
    assert!(little.to_string().ends_with("rtx0 lacks 23.8 MiB and spark0 lacks 1.0 GiB"), "{little}");

    let fits = Case { code: "fq3", sparks: 2, ..CASE }.inputs();
    assert_eq!(fits.shortfall(fits.request(Onboard::Auto, SparkReplyFormats::default())).unwrap(), None);
    assert!(admit(&fits).unwrap().placement.pool_tokens > 262_144);
}

/// The most that a launch holds on card 0 at any time, without what other programs had in use before.
fn most_on_card(inputs: &Glm54Inputs, held: usize) -> u64 {
    let solved = inputs.admit(inputs.request(Onboard::Layers(held), SparkReplyFormats::default())).unwrap().solved;
    solved.phases.iter().filter(|phase| phase.budget == "rtx0").map(|phase| phase.owned + phase.opaque).max().unwrap()
}

/// A real launch measures its cards. What it lacks is what it would hold, less what is free, and nothing else.
#[test]
fn a_measured_card_lacks_what_it_needs_beyond_its_free_bytes() {
    const FLOOR: u64 = 262_144;
    let planned = CASE.gather_on(Cards::Planned(vec![CARD]), Some(FLOOR));
    let arena = |held: usize| rounded(planned.card_experts.arenas[0][held - 1].bytes());
    // Program code comes later than the sample, so it is not among the bytes in use.
    let needed = |held| most_on_card(&planned, 1) + arena(held) - arena(1);
    let headroom = planned.budgets[0].headroom;
    for (used, limit) in [(0, CARD), (7 * GIB, CARD), (7 * GIB, CARD - 9 * GIB)] {
        let card = MeasuredCard { physical: CARD, limit, free: CARD - used, pending_code: planned.code[0] };
        let measured = CASE.gather_on(Cards::Measured(vec![card]), Some(FLOOR));
        for held in [30, 45] {
            let request = measured.request(Onboard::Layers(held), SparkReplyFormats::default());
            assert!(matches!(measured.admit(request.clone()), Err(Refusal::Capacity { .. })));
            let short = measured.shortfall(request).unwrap().unwrap();
            assert_eq!(short.missing, [("rtx0".to_string(), needed(held) - (limit - used - headroom))], "{used} in use, {held} layers");
        }
    }
}

/// A pool that not even an empty card could hold is refused before any layout is solved. The card still lacks a number of bytes.
#[test]
fn a_pool_above_the_ceiling_lacks_its_own_bytes() {
    const FLOOR: u64 = 262_144;
    let small = CASE.gather_on(Cards::Planned(vec![CARD]), Some(FLOOR));
    let tokens = 2 * CASE.inputs().pool.ceiling();
    let large = CASE.gather_on(Cards::Planned(vec![CARD]), Some(tokens));
    let request = large.request(Onboard::Layers(0), SparkReplyFormats::default());
    assert!(matches!(large.admit(request.clone()), Err(Refusal::PoolExceedsMemoryBound { .. })));
    let short = large.shortfall(request).unwrap().unwrap();
    assert_eq!(short.pool_tokens, tokens);
    let cache = |tokens: u64| {
        let cache = large.cache((tokens / 64) as usize).unwrap();
        rounded(cache.bytes().unwrap()) + rounded(cache.index_bytes().unwrap())
    };
    let needed = most_on_card(&small, 0) + cache(tokens) - cache(FLOOR);
    // A planned card has room for the CUDA context, which no phase counts.
    assert_eq!(short.missing, [("rtx0".to_string(), needed - small.budgets[0].available().unwrap())]);

    // The encoding of a pool ends somewhere too, and more memory does not move that.
    let mut encoded = large.clone();
    encoded.pool_facts.encoding_limit = Some(tokens / 2);
    assert!(encoded.shortfall(encoded.request(Onboard::Layers(0), SparkReplyFormats::default())).is_err());
}

#[test]
fn unsupported_layouts_are_refused_by_name() {
    let error = format!("{:#}", Case { sparks: 9, ..CASE }.launch().unwrap_err());
    assert!(error.contains("not on 9"), "{error}");
    for sparks in cuteafd_core::tp_units::FITQ_SPARK_WORLDS {
        Case { sparks, ..CASE }.launch().unwrap_or_else(|e| panic!("{sparks} Sparks failed: {e:#}"));
    }
}

/// The pool, the windows and the snapshots by hand, for 16 sequences, 64 decode rows and prefill units of 2752.
#[test]
fn the_cache_by_hand_in_every_format() {
    for (kv, record) in [(MlaKvLayout::Fp8, Some(656)), (MlaKvLayout::Bf16, Some(1152)), (MlaKvLayout::I8, None), (MlaKvLayout::I4m, None)] {
        for (gpus, sparks) in [(1, 4), (2, 4)] {
            if kv.is_bms() && gpus == 2 {
                let error = format!("{:#}", Case { kv, gpus, sparks, ..CASE }.launch().unwrap_err());
                assert!(error.contains("does not run i4m KV on two RTX cards"), "{error}");
                continue;
            }
            let (inputs, Admitted { placement, solved, .. }) = admitted(Case { kv, gpus, sparks, ..CASE });
            let page = inputs.cfg.page_bytes();
            if let Some(record) = record { assert_eq!(page, 64 * record, "{kv:?}"); }
            // Two cards share the pool, so each has one page of a pair.
            let pages = placement.pool_tokens as usize / (64 * gpus);
            // Window pages of 16 sequences with room for the rows of a unit: see `cache::tests::sizes_by_hand`.
            let window = [106, 61][gpus - 1];
            // A snapshot: 3 pages of a sequence, of which a card of two has 2 at most.
            let snapshot = [3, 2][gpus - 1] * 28 * page + if kv.is_bms() { 106 * 64 * 512 * 2 } else { 0 };
            let owners = owners(&solved);
            for gpu in 0..gpus {
                let owner = |name: &str| owners[format!("glm54.cache.{gpu}.{name}").as_str()];
                assert_eq!(owner("kv"), rounded((78 * (pages + 1) + 28 * window) * page), "{kv:?} {gpus}");
                assert_eq!(owner("index"), rounded(21 * (pages + 1) * 64 * 132), "{kv:?} {gpus}");
                assert_eq!(owner("marks"), 24 * snapshot as u64, "{kv:?} {gpus}");
                let seals = owners.keys().filter(|id| id.starts_with(&format!("glm54.bms.{gpu}.seal.")) && !id.ends_with(".upload")).count();
                assert_eq!(seals, if kv.is_bms() { 2 } else { 0 });
                // The slots of 64 decode rows, and of the rows of a unit in each wave, 4 bytes each.
                let slots = ["decode", "prefill"].map(|table| owners.get(format!("glm54.bms.{gpu}.slots.{table}.upload").as_str()).copied());
                let units = (inputs.shape.prefill_rows * inputs.shape.waves * 4) as u64;
                assert_eq!(slots, if kv.is_bms() { [Some(256), Some(units)] } else { [None; 2] });
                if kv.is_bms() { assert_eq!(owners[format!("glm54.bms.{gpu}.kv_bms_staging_slots").as_str()], 256 + units); }
            }
        }
    }
}

/// The largest buffers that only two cards have, and the joined selections that both cycles read.
#[test]
fn the_exchange_and_the_joined_selections_by_hand() {
    let (inputs, Admitted { placement, solved, .. }) = admitted(Case { gpus: 2, ..CASE });
    let owners = owners(&solved);
    let rows = 2752;
    for gpu in 0..2 {
        for slot in 0..2 { assert_eq!(owners[format!("glm54.peer.{gpu}.recv.{slot}").as_str()], rows * 6144 * 4); }
        assert_eq!(owners[format!("glm54.scratch.{gpu}").as_str()], INDEX_PREFILL_SCRATCH as u64);
        // The check keeps 8 routes of 8 bytes per row, unit and call. All of these layers are called twice.
        let held = placement.onboard_layers;
        assert!((1..=28).contains(&held));
        assert!(placement.summary().contains(&format!("({}..{})", 26, 26 + held)), "{}", placement.summary());
        let checks = owners.iter().filter(|(name, _)| name.starts_with(&format!("glm54.routes.{gpu}.check."))).map(|(_, bytes)| *bytes).collect::<Vec<_>>();
        assert_eq!(checks, vec![rows * 8 * 8; 2 * held * 3]);
        // Seven lists of 2048 + 128 positions with their lengths, per unit in flight and for decode.
        for (wave, layout) in &inputs.steps[gpu].waves {
            let rows = if wave.to_string() == "decode" { 64 } else { rows };
            let lists = layout.views().iter().filter(|(name, _)| name.starts_with("loop_")).map(|(_, view)| view.bytes() as u64).sum::<u64>();
            assert_eq!(lists, rows * 7 * (2176 * 4 + 4), "{wave}");
            assert_eq!(owners[layout.id()], layout.bytes() as u64);
        }
        assert_eq!(inputs.steps[gpu].waves.len(), 4);
    }
}

/// What the engine reports of a card: every buffer it sizes from the shared layouts.
fn reported(inputs: &Glm54Inputs, cache: impl Fn(usize) -> CacheLayout, marks: usize, pages: usize) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    for gpu in 0..inputs.gpus() {
        let cache = cache(pages);
        out.insert(format!("glm54.cache.{gpu}.kv"), rounded(cache.bytes().unwrap()));
        out.insert(format!("glm54.cache.{gpu}.index"), rounded(cache.index_bytes().unwrap()));
        out.insert(format!("glm54.cache.{gpu}.marks"), (marks * MarkLayout::new(&inputs.cfg, inputs.gpus()).bytes().unwrap()) as u64);
        let steps = StepShape { gpu, ..inputs.shape }.layout(&inputs.cfg).unwrap();
        for arena in std::iter::once(&steps.step).chain(steps.waves.iter().map(|(_, arena)| arena)) {
            out.insert(arena.id().to_owned(), arena.bytes() as u64);
        }
        for (_, uploads) in &steps.uploads { out.extend(pinned_tables(uploads).into_iter().map(|(id, _, part)| (id, part.len() as u64))); }
        out.insert(inputs.dense.cards[gpu].arena.id().to_owned(), inputs.dense.cards[gpu].arena.bytes() as u64);
    }
    out
}

/// Receipts of everything the plan has when it serves, each at an address of its own, with the reported sizes.
fn receipts(solved: &ResolvedPlan, mut reported: BTreeMap<String, u64>) -> Vec<Receipt> {
    let (mut next, mut at) = (1u64 << 40, BTreeMap::new());
    let live = solved.facts.allocations.iter().filter(|owner| owner.lifetime.contains(Phase::Ready, solved.facts.phase_order));
    let (views, roots): (Vec<_>, Vec<_>) = live.cloned().partition(|owner| owner.view.is_some());
    let mut out = Vec::new();
    for mut allocation in roots {
        if let Some(bytes) = reported.remove(&allocation.id) { allocation.bytes = bytes; }
        let address = next.next_multiple_of(allocation.alignment.max(1));
        next = address + allocation.bytes;
        at.insert(allocation.id.clone(), address);
        out.push(Receipt { allocation, address });
    }
    assert!(reported.is_empty(), "the plan has no {:?}", reported.keys());
    out.extend(views.into_iter().map(|allocation| {
        let view = allocation.view.as_ref().unwrap();
        let address = at[&view.backing] + view.offset;
        Receipt { allocation, address }
    }));
    out
}

/// Plan and engine agree to the byte, and an engine that sizes the window wrongly is caught.
#[test]
fn the_plan_reconciles_with_what_the_engine_reports() {
    for (gpus, sparks) in [(1, 4), (2, 2)] {
        let case = Case { gpus, sparks, plain_draft: true, ..CASE };
        let (inputs, Admitted { placement, solved, .. }) = admitted(case);
        // The staging lanes are host memory of the load, once for all cards.
        let lanes = solved.facts.allocations.iter().filter(|owner| owner.id == "glm54.mount.fitq2-lanes")
            .map(|owner| (owner.location, owner.bytes)).collect::<Vec<_>>();
        assert_eq!(lanes, [(Location::HOST, case.launch().unwrap().card_staging_bytes().unwrap())]);
        let pages = placement.pool_tokens as usize / (64 * gpus);
        let check = |sequences: usize, rows: usize, marks: usize| {
            let cache = |pages| CacheLayout::new(&inputs.cfg, gpus, pages, sequences, rows).unwrap();
            reconcile(&solved, Phase::Ready, &receipts(&solved, reported(&inputs, cache, marks, pages)))
        };
        check(16, 2752, 24).unwrap();
        for (mistake, sequences, rows, marks, owner) in [
            ("one window for the card, not one per sequence", 1, 2752, 24, "kv"),
            ("no room for a prefill unit", 16, 64, 24, "kv"),
            ("one snapshot less", 16, 2752, 23, "marks"),
        ] {
            let error = check(sequences, rows, marks).expect_err(mistake).to_string();
            assert!(error.contains(&format!("Contract(\"glm54.cache.0.{owner}\")")), "{mistake}: {error}");
        }
        // The tower has an owner of its own; reported a second time, it is refused like any other owner.
        let mut twice = receipts(&solved, BTreeMap::new());
        twice.push(twice[0].clone());
        assert!(reconcile(&solved, Phase::Ready, &twice).unwrap_err().to_string().contains("Duplicate"));
    }
}

/// The package has the tower's 347 tensors, and neither the dense weights nor their loader count one of them.
#[test]
fn the_dense_core_holds_nothing_of_the_tower_the_drafter_or_the_experts() {
    let package = package("fq4");
    assert_eq!(package.checkpoint.tensors.iter().filter(|tensor| tensor.meta.name.contains("visual.")).count(), 347);
    let launch = Case { gpus: 2, ..CASE }.launch().unwrap();
    for card in &launch.dense.cards {
        for name in card.arena.views().keys() {
            assert!(!["visual.", ".mlp.experts.", "layers.78."].iter().any(|other| name.contains(other)), "{name}");
        }
    }
}

/// The tower's weights and its scratch lie on the one device that has it, whichever that is.
#[test]
fn the_tower_is_charged_once_where_it_runs() {
    const WEIGHTS: u64 = 1_312_600_128;
    /// For 8,000 image tokens.
    const SCRATCH: u64 = 955_753_216;
    let towers = |vision| {
        let inputs = Case { code: "fq3", sparks: 2, vision, ..CASE }.inputs();
        let Admitted { placement, solved, .. } = admit(&inputs).unwrap();
        let mut charged: Vec<_> = solved.facts.allocations.iter().filter(|owner| owner.view.is_none() && owner.id.starts_with("glm54/vision.")
            && owner.location != Location::HOST).map(|owner| (owner.location, owner.bytes)).collect();
        charged.sort_by_key(|&(_, bytes)| bytes);
        (charged, placement.pool_tokens, inputs.vision.as_ref().map(|tower| tower.inventory.max_output_rows))
    };
    let (none, alone, _) = towers(MediaMode::Off);
    assert_eq!(none, []);
    let on = |location| vec![(location, SCRATCH), (location, WEIGHTS)];
    let (card, on_card, most) = towers(MediaMode::Rtx(None));
    assert_eq!((card, most), (on(Location::coordinator(0)), Some(8000)));
    // On the card the tower takes its room from the pool: 53,940 bytes per token.
    assert!((WEIGHTS + SCRATCH + (66 << 20)).abs_diff((alone - on_card) * (78 * 656 + 21 * 132)) < 16 << 20);
    let (spark, on_spark, _) = towers(MediaMode::Spark(None));
    assert_eq!(spark, on(spark_location(0)));
    // The Sparks hold equal halves of the experts, so a layer has to go to the card for it, which takes more.
    assert!(on_spark < on_card);
    assert_eq!(towers(MediaMode::Auto).0, on(Location::coordinator(0)));
}

#[test]
fn decode_graph_census_seeds_the_observed_margin() {
    for (cards, rank, rows, plateau, growth, soft, hard) in [
        (1, 0, 64, 242, 34, 338, 406),
        (2, 0, 64, 418, 56, 530, 642),
        (2, 1, 64, 416, 56, 528, 640),
        (2, 0, 128, 836, 112, 1060, 1172),
        (2, 1, 128, 832, 112, 1056, 1168),
    ] {
        let set = graph_working_set(cards, rank, rows);
        let capture = if cards == 1 { 34 } else { 56 };
        assert_eq!((set.w1, set.step_growth, set.capture_growth), (plateau << 20, growth << 20, capture << 20));
        let policy = graph_reserve::resolve_working_set(None, None, None, rank, set).unwrap();
        assert_eq!((policy.base_bytes, policy.bytes), (soft << 20, hard << 20));
        assert_eq!(policy.growth_headroom, Some(2 * set.capture_growth));
        let total = graph_reserve::resolve_working_set(Some("64MiB"), None, None, rank, set).unwrap();
        assert_eq!((total.base_bytes, total.bytes), (32 << 20, 64 << 20));
    }
    assert_eq!(graph_working_set(1, 0, 8), graph_working_set(1, 0, 64));
}

/// After the 28 looped layers the cards take the others from the first one on, which leaves a gap.
#[test]
fn a_gap_in_the_layers_on_the_cards_is_named() {
    let inputs = Case { gpus: 2, sparks: 2, ..CASE }.inputs();
    let mut placement = admit(&inputs).unwrap().placement;
    for (layer, assignment) in placement.layers.iter_mut().enumerate() {
        if layer >= 3 { assignment.experts = if layer < 5 || (26..54).contains(&layer) { ExpertHome::RtxTp2 } else { ExpertHome::Spark }; }
    }
    placement.tp2 = Some(Tp2Range { first: 3, layers: 30, peak_bytes: [0; 2] });
    assert!(placement.summary().contains("halves ([3, 4, 26, 27, "), "{}", placement.summary());
}

#[test]
fn draft_and_bridge_owners_use_aligned_physical_names() {
    let (_, Admitted { solved: local, .. }) = admitted(Case { gpus: 1, sparks: 4, ..CASE });
    let local_owners = owners(&local);
    assert!(local_owners.contains_key("glm54/draft/0"));
    assert!(local_owners.contains_key("glm54.draft.workspace.h"));
    assert!(local_owners.contains_key("glm54.draft.mask_row"));
    assert!(!local_owners.keys().any(|id| id.starts_with("glm54.draft.bridge.")));

    let (inputs, Admitted { solved: remote, .. }) = admitted(Case { gpus: 2, sparks: 4, ..CASE });
    for plan in [&local, &remote] {
        assert!(!plan.facts.allowances.iter().any(|a| a.source.starts_with("cuBLAS")
            || a.source.starts_with(serving::BLAS_INITIALIZATION_OWNER)), "encoded head and no tower");
    }
    let remote_owners = owners(&remote);
    assert!(remote_owners.contains_key("glm54/draft/1"));
    assert!(!remote_owners.contains_key("glm54/draft/0"));
    for leaf in ["taps", "ids", "input", "hidden", "logits", "head_workspace"] {
        assert!(remote_owners.contains_key(format!("glm54.draft.bridge.{leaf}").as_str()), "missing bridge {leaf}");
    }
    for gpu in 0..2 {
        for leaf in ["recv.0", "recv.1", "recv.2", "recv.3", "control", "abort"] {
            assert_eq!(remote_owners[format!("glm54.draft.bridge.exchange.{gpu}.{leaf}").as_str()], 256);
        }
    }
    let bridge_planned: u64 = remote_owners.iter()
        .filter(|(id, _)| id.starts_with("glm54.draft.bridge."))
        .map(|(_, bytes)| *bytes)
        .sum();
    let bridge_expected: u64 = inputs.draft.as_ref().unwrap().drafter.bridge.iter().map(|d| d.bytes).sum();
    assert_eq!(bridge_planned, bridge_expected);
}

/// Item #1256: GLM-5.4 delegates host prefix cache quota validation and mark-slot derivation to
/// `HostCacheGeometry::resolve`: `0` disables cleanly with full device-budgeted marks, undersized
/// explicit quotas refuse with the exact minimum and `0` hint, the minimum is accepted with 2
/// staging slots, and small-host `Auto` disables cleanly (`0`) while retaining full device marks.
#[test]
fn host_prefix_cache_quota_and_mark_slots_follow_shared_contract() {
    const MIB: u64 = 1 << 20;
    let package = package("fq4");
    for gpus in [1, 2] {
        let case = Case { gpus, ..CASE };
        let launch = case.launch().unwrap();
        let gather_host = |host: (u64, u64), host_cache_bytes: Option<u64>| {
            gather(&FactsRequest {
                checkpoint: &package.checkpoint,
                launch: &launch,
                cards: Cards::Planned(vec![CARD; gpus]),
                sparks: vec![SPARK; case.sparks],
                explicit_context: false,
                pool_tokens: None,
                target_pool_tokens: None,
                draft: None,
                vision: MediaMode::Off,
                vision_replicas: 1,
                media_cache_bytes: None,
                host,
                host_cache_bytes,
                prefix_entries: 20,
                prefix_mark_budget: 2 * GIB,
                prefix_slots: None,
                prefix_min_tokens: None,
                replies: SparkReplyFormats::default(),
                decode_graphs: false,
                expert_usage: false,
                resident_weight_limit: None,
                kv_tier: Default::default(),
            })
        };
        let off = gather_host((256 * GIB, 240 * GIB), Some(0)).unwrap();
        assert_eq!(off.host_prefix.quota_bytes, 0, "{gpus} GPUs");
        assert!(off.mark_slots > cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS as usize, "{gpus} GPUs: {}", off.mark_slots);

        for (bad, label) in [(1u64, "1 B"), (511 * MIB, "511 MiB"), (512 * MIB - 1, "536870911 B")] {
            let err = format!("{:#}", gather_host((256 * GIB, 240 * GIB), Some(bad)).unwrap_err());
            assert!(
                err.contains(label)
                    && err.contains("HOST_CACHE_BYTES to at least 512 MiB")
                    && err.contains("or to 0 to turn it off"),
                "{gpus} GPUs bad={bad}: {err}"
            );
        }

        let at_min = gather_host((256 * GIB, 240 * GIB), Some(512 * MIB)).unwrap();
        assert_eq!(at_min.host_prefix.quota_bytes, 512 * MIB, "{gpus} GPUs");
        assert_eq!(at_min.mark_slots, cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS as usize, "{gpus} GPUs");

        let auto_normal = gather_host((256 * GIB, 240 * GIB), None).unwrap();
        assert!(auto_normal.host_prefix.quota_bytes >= 512 * MIB, "{gpus} GPUs");
        assert_eq!(auto_normal.mark_slots, cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS as usize, "{gpus} GPUs");

        // Small host (1 GiB -> 25% cap 256 MiB < 512 MiB min): Auto cleanly disables the host tier
        // and retains full device-budgeted mark slots matching HOST_CACHE_BYTES=0 (not 2 staging slots).
        let auto_small = gather_host((GIB, 900 * MIB), None).unwrap();
        assert_eq!(auto_small.host_prefix.quota_bytes, 0, "{gpus} GPUs small-host Auto");
        assert_eq!(auto_small.mark_slots, off.mark_slots, "{gpus} GPUs small-host Auto marks");
    }
}

/// Full `#37900` stock `fitq v2.0.1` (`--protect auto --head fq6 --vision fq6 --mtp fq6`) placement & admission on
/// 1 RTX and 2 RTX with vision ON (both Spark-placed and RTX-placed), verifying exact `StillTowerInventory` bytes,
/// `"vision Bf16Rows host decode"` location (`Spark` vs `HOST`), and `lm_head` `Bf16Rows` host-staging coverage.
#[test]
fn stock_fitq2_placement_admits_tp1_and_tp2_with_fq6_head_vision_and_bf16_shared_experts() {
    use cuteafd_loader_io::formats::fitq2::Bf16Rows;
    use cuteafd_loader_placement::media::still_tower::StillTowerInventory;
    use cuteafd_loader_plan::plan::encoder::EncoderKind;

    let full = GlmLoopConfig::from_hf(&testing::config()).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let protect_auto = |name: &str| {
        !name.contains(".layers.78.")
            && (name.ends_with(".self_attn.q_a_proj.weight")
                || name.ends_with(".self_attn.kv_a_proj_with_mqa.weight")
                || name.ends_with(".self_attn.kv_b_proj.weight")
                || name.contains(".mlp.shared_experts."))
    };
    testing::write_stock_fitq2(&full, dir.path(), protect_auto, |_| "fq6", |_| "fq4", false, |_| {});
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    let catalog = Catalog::open(&view).unwrap();
    let checkpoint = Checkpoint::open_view(&view).unwrap();
    let programs_dir = dir.path().join("programs");
    std::fs::create_dir(&programs_dir).unwrap();
    let programs = testing::install(&programs_dir, &catalog.cfg, catalog.routed_programs(&view).unwrap(), exported_scratch);

    let inventory = StillTowerInventory::from_checkpoint(&checkpoint, 8000).unwrap();
    assert_eq!((inventory.arena.bytes() as u64, inventory.scratch), (1_312_600_128, 955_753_216));
    let expected_vision_decode = catalog.decoded_host_bytes(&view, catalog.vision().map(|(n, _)| n)).unwrap() as u64;
    assert!(expected_vision_decode > 0);
    assert_eq!(inventory.decoded_host_bytes, expected_vision_decode);

    let expected_head_decode = Bf16Rows::host_bytes(&view.fitq2().unwrap().records[super::super::catalog::HEAD].kind, [154_880, 6144]).unwrap() as u64;

    for (gpus, vision_mode, expected_kind) in [
        (1usize, MediaMode::Auto, EncoderKind::Spark { rank: 0 }),
        (2usize, MediaMode::Auto, EncoderKind::Spark { rank: 0 }),
        (1usize, MediaMode::Rtx(None), EncoderKind::Rtx { gpu: 0 }),
        // Card 0 carries embed_tokens + lm_head on TP2, so unpinned RTX vision lands on card 1.
        (2usize, MediaMode::Rtx(None), EncoderKind::Rtx { gpu: 1 }),
    ] {
        let launch = Launch::open(&view, Arc::new(catalog.clone()), &LaunchRequest {
            purpose: Purpose::Serve, programs: &programs, sms: &[188, 188][..gpus], sparks: 4, decode_rows: 64,
            prefill_rows: 2752, waves: 3, context: 1 << 20, sequences: 16,
            prefill: fitq_prefill::Request::Auto, decode: fitq_decode::Request::AUTO,
        }).unwrap();
        assert!(launch.card_staging_bytes().unwrap() >= expected_head_decode);
        let inputs = gather(&FactsRequest {
            checkpoint: &checkpoint, launch: &launch, cards: Cards::Planned(vec![CARD; gpus]),
            sparks: vec![SPARK; 4], explicit_context: false, pool_tokens: None, target_pool_tokens: None,
            draft: None, vision: vision_mode, vision_replicas: 1, media_cache_bytes: None,
            host: (256 * GIB, 240 * GIB), host_cache_bytes: None, prefix_entries: 32, prefix_mark_budget: GIB,
            prefix_slots: Some(24), prefix_min_tokens: None, replies: SparkReplyFormats::default(), decode_graphs: true,
            expert_usage: true, resident_weight_limit: None, kv_tier: Default::default(),
        }).unwrap();
        let solved = admit(&inputs).unwrap();
        let placed = inputs.vision.as_ref().unwrap().admitted(&solved.solved).unwrap();
        assert_eq!(placed.kind, expected_kind, "TP{gpus} {vision_mode:?}");
        let (location, expected) = match expected_kind {
            EncoderKind::Spark { rank } => (spark_location(rank), spark_vision_blas_bytes(rank).unwrap()),
            EncoderKind::Rtx { gpu } => (Location::coordinator(gpu as u8), 66 << 20),
            _ => unreachable!(),
        };
        for phase in [Phase::Load, Phase::Ready, Phase::Growth] {
            let blas: Vec<_> = solved.solved.facts.allowances.iter()
                .filter(|a| a.lifetime.contains(phase, solved.solved.facts.phase_order)
                    && (a.source.starts_with("cuBLAS") || a.source.starts_with(serving::BLAS_INITIALIZATION_OWNER)))
                .collect();
            assert_eq!(blas.len(), 2, "TP{gpus} {vision_mode:?} {phase:?}: {blas:?}");
            assert!(blas.iter().all(|a| a.location == location));
            assert_eq!(blas.iter().map(|a| a.bytes).sum::<u64>(), expected);
        }
        let mut sampled = inputs.clone();
        let (budgets, samples) = cuteafd_loader_placement::placement::sampled_baseline::testing::sampled(&inputs.budgets);
        sampled.budgets = budgets;
        let measured = admit(&sampled).unwrap();
        cuteafd_loader_placement::placement::sampled_baseline::testing::assert_charged_once(
            &solved.solved, &measured.solved, &samples);
        // Verify exact owner uniqueness and exact `"vision Bf16Rows host decode"` placement.
        owners(&solved.solved);
        let decodes: Vec<_> = solved.solved.facts.allocations.iter()
            .filter(|a| a.group == "vision Bf16Rows host decode")
            .collect();
        assert_eq!(decodes.len(), 1, "TP{gpus} {vision_mode:?}");
        assert_eq!(decodes[0].bytes, expected_vision_decode);
        let want_loc = match expected_kind {
            EncoderKind::Spark { rank } => spark_location(rank),
            EncoderKind::Rtx { .. } => Location::HOST,
            _ => unreachable!(),
        };
        assert_eq!(decodes[0].location, want_loc, "TP{gpus} {vision_mode:?}");
        let fitq_lanes = solved.solved.facts.allocations.iter()
            .find(|a| a.id == "glm54.mount.fitq2-lanes")
            .unwrap();
        assert!(fitq_lanes.bytes >= expected_head_decode);
    }
}

/// #1520 Step 2: opt-in GLM-5.4 static startup fill prioritizes looped layers `L26..53` first,
/// charges `P == 0 && S > 0` card expert execution workspace (`scratch`, `output`, tail) + named
/// cache owners with zero duplicate/unattributed bytes, while `None` (default `off`) remains
/// 100% bit-identical to v10.
#[test]
fn glm54_static_expert_cache_charges_p0_workspace_and_prioritizes_looped_layers() -> anyhow::Result<()> {
    use cuteafd_core::expert_cache::{
        ExpertSwapBoundary, StartupFillBudget, V1_MAX_LOCAL_SLOTS_PER_LAYER,
        plan_deterministic_startup_fill,
    };
    use cuteafd_loader_placement::placement::expert_cache::StaticExpertCacheCharge;

    let package = package("fq4");
    let launch = CASE.launch()?;
    let view = package.checkpoint.view.as_ref().unwrap();

    // 1) Verify GLM-5.4 startup_fill_specs orders looped layers (26..=53) strictly before non-looped.
    let specs = crate::families::glm54::routed::startup_fill_specs(
        view,
        &launch.catalog,
        &launch.plan,
        &std::collections::BTreeSet::new(),
        1,
        0,
    )?;
    let exec_ws: u64 = launch.card_experts()?.workspace.iter().sum();
    let budget = StartupFillBudget {
        boundary: ExpertSwapBoundary::Static,
        cache_bytes: 8 * GIB,
        per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
        arena_alignment_bytes: 2 << 20,
        exec_workspace_bytes: exec_ws,
        decode_lanes: 1,
        split_work_bytes: 4 << 20,
    };
    let plan = plan_deterministic_startup_fill(&specs, &budget)?;
    // First 28 remote layers in fill_order must be the 28 looped layers L26..=53 bottom-up!
    assert_eq!(&plan.fill_order[..28], &(26..=53).collect::<Vec<_>>()[..]);
    assert!(plan.has_cached_experts());
    assert!(plan.ledger.charges_exec_workspace);
    assert_eq!(plan.ledger.other_bytes, 0);

    // 2) Verify `static_expert_cache: None` (default) vs `Some(...)` at `Pin::Exact(0)` (`P = 0, S > 0`)!
    let base_inputs = CASE.gather();
    assert!(base_inputs.static_expert_cache.is_none());
    let base_p0 = base_inputs.admit(base_inputs.request(Onboard::Layers(0), SparkReplyFormats::default()))?;
    let base_owners = owners(&base_p0.solved);
    assert!(!base_owners.contains_key("glm54.experts.0.scratch.0"));
    assert!(!base_owners.contains_key("glm54.experts.0.output.0"));
    assert!(!base_owners.contains_key("glm54.expert_cache.0.arena"));

    let mut static_inputs = base_inputs.clone();
    static_inputs.static_expert_cache = Some(StaticExpertCacheCharge { plan: plan.clone() });
    let static_p0 = static_inputs.admit(static_inputs.request(Onboard::Layers(0), SparkReplyFormats::default()))?;
    let static_owners = owners(&static_p0.solved);
    // P == 0 && S > 0 MUST charge GLM-5.4 card expert workspace (scratch + output) AND cache owners
    // without double-charging `glm54.expert_cache.0.exec_workspace`!
    assert_eq!(
        static_owners.get("glm54.experts.0.scratch.0").copied(),
        Some(static_inputs.card_experts.workspace[0])
    );
    assert_eq!(
        static_owners.get("glm54.experts.0.output.0").copied(),
        Some(static_inputs.card_experts.workspace[1])
    );
    assert!(!static_owners.contains_key("glm54.expert_cache.0.exec_workspace"));
    assert_eq!(
        static_owners.get("glm54.expert_cache.0.arena").copied(),
        Some(plan.ledger.cache_arena_bytes)
    );
    assert_eq!(
        static_owners.get("glm54.expert_cache.0.rotations").copied(),
        Some(plan.ledger.rotations_bytes)
    );
    assert_eq!(
        static_owners.get("glm54.expert_cache.0.lane_meta").copied(),
        Some(plan.ledger.lane_meta_bytes)
    );
    assert_eq!(
        static_owners.get("glm54.expert_cache.0.split_work").copied(),
        Some(plan.ledger.split_work_bytes)
    );
    assert_eq!(
        static_owners.get("glm54.expert_cache.0.lane_meta_stage").copied(),
        Some(plan.ledger.host_lane_meta_stage_bytes)
    );
    Ok(())
}

#[test]
fn glm54_static_expert_cache_locks_onboard_auto_and_rejects_mismatched_pinned_layers() -> anyhow::Result<()> {
    use cuteafd_core::expert_cache::{
        ExpertSwapBoundary, StartupFillBudget, V1_MAX_LOCAL_SLOTS_PER_LAYER,
        plan_deterministic_startup_fill,
    };
    use cuteafd_loader_placement::placement::expert_cache::StaticExpertCacheCharge;

    let package = package("fq4");
    let launch = CASE.launch()?;
    let view = package.checkpoint.view.as_ref().unwrap();
    let exec_ws: u64 = launch.card_experts()?.workspace.iter().sum();
    let budget = StartupFillBudget {
        boundary: ExpertSwapBoundary::Static,
        cache_bytes: 8 * GIB,
        per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
        arena_alignment_bytes: 2 << 20,
        exec_workspace_bytes: exec_ws,
        decode_lanes: 1,
        split_work_bytes: 4 << 20,
    };

    // 1) Pin the first looped layer `routed[0]` (layer 26) and solve with `Onboard::Auto`:
    //    without the `requires` lock, `Auto` could choose `held == 0` and drop the cache.
    let base_inputs = CASE.gather();
    let base_auto = admit(&base_inputs)?;
    let pinned_layer = base_inputs.routed[0];
    let pinned_set = std::collections::BTreeSet::from([pinned_layer]);
    let pinned_specs = crate::families::glm54::routed::startup_fill_specs(
        view,
        &launch.catalog,
        &launch.plan,
        &pinned_set,
        1,
        0,
    )?;
    let pinned_plan = plan_deterministic_startup_fill(&pinned_specs, &budget)?;
    assert_eq!(pinned_plan.pinned_layer_count, 1);
    assert!(pinned_plan.has_cached_experts());

    let mut locked_inputs = base_inputs.clone();
    locked_inputs.static_expert_cache = Some(StaticExpertCacheCharge { plan: pinned_plan.clone() });
    let locked_auto = admit(&locked_inputs)?;
    assert_eq!(locked_auto.placement.onboard_layers, 1);
    assert_ne!(
        base_auto.placement.onboard_layers, 1,
        "test expects uncached Onboard::Auto to prefer a different held count"
    );
    let locked_owners = owners(&locked_auto.solved);
    assert_eq!(
        locked_owners.get("glm54.expert_cache.0.arena").copied(),
        Some(pinned_plan.ledger.cache_arena_bytes)
    );
    assert_eq!(
        locked_owners.get("glm54.expert_cache.0.rotations").copied(),
        Some(pinned_plan.ledger.rotations_bytes)
    );

    // 2) Pin a non-prefix layer (layer 3 instead of looped layer 26) -> `check()` fails closed!
    let wrong_layer = base_inputs.routed.last().copied().unwrap();
    assert_ne!(wrong_layer, pinned_layer);
    let wrong_specs = crate::families::glm54::routed::startup_fill_specs(
        view,
        &launch.catalog,
        &launch.plan,
        &std::collections::BTreeSet::from([wrong_layer]),
        1,
        0,
    )?;
    let wrong_plan = plan_deterministic_startup_fill(&wrong_specs, &budget)?;
    let mut wrong_inputs = base_inputs;
    wrong_inputs.static_expert_cache = Some(StaticExpertCacheCharge { plan: wrong_plan });
    let err = admit(&wrong_inputs).unwrap_err().to_string();
    assert!(
        err.contains("do not match onboard order prefix"),
        "unexpected error: {err}"
    );
    Ok(())
}

#[test]
fn glm54_static_expert_cache_rejects_unpinned_layers_without_sparks() -> anyhow::Result<()> {
    use cuteafd_core::expert_cache::{
        ExpertSwapBoundary, StartupFillBudget, V1_MAX_LOCAL_SLOTS_PER_LAYER,
        plan_deterministic_startup_fill,
    };
    use cuteafd_loader_placement::placement::expert_cache::StaticExpertCacheCharge;

    let package = package("fq4");
    let launch = CASE.launch()?;
    let view = package.checkpoint.view.as_ref().unwrap();
    let exec_ws: u64 = launch.card_experts()?.workspace.iter().sum();
    let budget = StartupFillBudget {
        boundary: ExpertSwapBoundary::Static,
        cache_bytes: 8 * GIB,
        per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
        arena_alignment_bytes: 2 << 20,
        exec_workspace_bytes: exec_ws,
        decode_lanes: 1,
        split_work_bytes: 4 << 20,
    };
    let specs = crate::families::glm54::routed::startup_fill_specs(
        view,
        &launch.catalog,
        &launch.plan,
        &std::collections::BTreeSet::new(),
        1,
        0,
    )?;
    let plan = plan_deterministic_startup_fill(&specs, &budget)?;
    assert!(plan.has_cached_experts());
    assert_eq!(plan.pinned_layer_count, 0);

    let mut no_sparks = Case { sparks: 0, ..CASE }.gather();
    assert_eq!(no_sparks.sparks, 0);
    no_sparks.static_expert_cache = Some(StaticExpertCacheCharge { plan });
    let err = admit(&no_sparks).unwrap_err().to_string();
    assert!(
        err.contains("static expert cache leaves layers unpinned but there are no Sparks to hold them"),
        "unexpected error: {err}"
    );
    Ok(())
}

#[test]
fn spark_load_excess_only_reduces_load_margin() -> anyhow::Result<()> {
    let mut inputs = (*CASE.inputs()).clone();
    let held = admit(&inputs)?.placement.onboard_layers;
    let request = inputs.request(Onboard::Layers(held), SparkReplyFormats::default());
    let owners = inputs.spark_experts[held][0].owners;
    inputs.spark_experts[held][0].load = Ok(owners);
    let before = inputs.admit(request.clone())?.solved;
    inputs.spark_experts[held][0].load = Ok(owners + 4096);
    let after = inputs.admit(request)?.solved;
    for phase in [Phase::Load, Phase::PostTargetKv, Phase::DraftLoad, Phase::Warmup, Phase::Ready, Phase::Growth] {
        let extra = if phase == Phase::Load { 4096 } else { 0 };
        assert_eq!(before.remaining("spark0", phase).unwrap(), after.remaining("spark0", phase).unwrap() + extra);
    }
    Ok(())
}

#[test]
fn spark_partial_suffix_refusal_names_shard_even_when_shortest_suffix_loads() -> anyhow::Result<()> {
    let mut inputs = (*CASE.inputs()).clone();
    let held = admit(&inputs)?.placement.onboard_layers;
    let last = inputs.routed.len() - 1;
    assert!(held < last);
    assert!(inputs.spark_experts[last][0].load.is_ok());
    for ranks in &mut inputs.spark_experts[..last] {
        ranks[0].load = Err("unreadable shard on Spark 0".into());
    }
    assert!(inputs.admit(inputs.request(Onboard::Layers(held), SparkReplyFormats::default())).is_err());
    let launch = CASE.launch()?;
    let refusal = crate::families::glm54::admission::admit(&launch, &inputs, Onboard::Auto, SparkReplyFormats::default()).unwrap_err();
    assert!(refusal.to_string().contains("unreadable shard on Spark 0"), "{refusal}");
    Ok(())
}

/// `#1567`: Full `admit_with_boundary` test on GLM-5.4 (`static` & `on`):
/// - `off` stays 100% identical to `admit` (`partial_expert_cache == None`).
/// - Tight budget prioritizes looped layers (`26..=53`) strictly before standard layers (`3..26`, `54..78`).
/// - All-partial `on` charges exact GPU 0 (`bitsets`, `split_*`, `pull_area`), pinned host
///   (`lane_meta_stage`, `pull_words`), and Spark (`expert_export`, `expert_export_reg`) owners with
///   `other_bytes == 0` and decode-sized workspace at `P == 0`.
/// - All-complete `on` (when card budget holds 100% of remaining remote experts in `S`) strips
///   online pull/export owners cleanly (`cache.online == None`, zero phantom owners, `253152d6ee`).
/// - `PartialCacheContract` fails closed on TP2, 0 Sparks, `pinned >= routed.len()`, `on` + draft,
///   and invalid `workspace_rows`.
#[test]
fn glm54_admit_with_boundary_looped_priority_online_owners_complete_filtering_and_refusals() -> anyhow::Result<()> {
    use crate::families::glm54::admission::{admit_with_boundary, ExpertSwapOptions};
    use cuteafd_core::expert_cache::{
        ExpertSwapBoundary, OWNER_LANE_META, OWNER_LANE_META_STAGE, OWNER_PULL_AREA,
        OWNER_PULL_WORDS, OWNER_SPLIT_WORK,
    };
    use cuteafd_core::remote_arena::{
        OWNER_REMOTE_ARENA_EXPERT_EXPORT, OWNER_REMOTE_ARENA_REGISTRATION,
    };

    let launch = CASE.launch()?;
    let replies = SparkReplyFormats::default();

    // 0) At unbounded `POOL_TOKENS=auto` on 1xRTX PRO 6000 (95 GiB), GLM-5.4's 2M KV target fills 100%
    //    of RTX 0 with ~1.41M KV tokens (`onboard_layers == 0`, < 1 page of slack). Verify `admit_with_boundary`
    //    never shrinks `off`'s KV pool and falls back cleanly with `partial_expert_cache == None`.
    let full_kv_inputs = CASE.gather();
    let full_kv_off = admit(&full_kv_inputs)?;
    assert_eq!(full_kv_off.placement.onboard_layers, 0);
    let (_, full_kv_static) = admit_with_boundary(
        &launch,
        full_kv_inputs,
        Onboard::Auto,
        replies,
        &ExpertSwapOptions {
            boundary: ExpertSwapBoundary::Static,
            budget_bytes: None,
            ranking: None,
            ..Default::default()
        },
    )?;
    assert_eq!(full_kv_static.placement.pool_tokens, full_kv_off.placement.pool_tokens);
    assert!(full_kv_static.partial_expert_cache.is_none());

    // With `POOL_TOKENS=524288` (~26 GiB KV), RTX 0 has ~44 GiB of free VRAM for partial expert caching!
    let base_inputs = CASE.gather_on(Cards::Planned(vec![CARD]), Some(524_288));

    // 1) Default `Off` matches plain `admit` bit-for-bit.
    let plain = admit(&base_inputs)?;
    let (_, off) = admit_with_boundary(
        &launch,
        base_inputs.clone(),
        Onboard::Auto,
        replies,
        &ExpertSwapOptions::default(),
    )?;
    assert!(off.partial_expert_cache.is_none());
    assert_eq!(off.placement.pool_tokens, plain.placement.pool_tokens);
    assert_eq!(off.placement.onboard_layers, plain.placement.onboard_layers);
    assert_eq!(owners(&off.solved), owners(&plain.solved));

    // 1b) The use a server saved fills the partial layers, in `static` and `on` (#1744).
    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        use cuteafd_loader_placement::placement::saved_use::testing::{self, check_family};
        let dir = tempfile::tempdir()?;
        check_family(dir.path(), &launch.view, &base_inputs.routed, launch.catalog.cfg.experts, |saved_use, ranking| {
            let swap = ExpertSwapOptions { boundary, budget_bytes: Some(8 << 30), ranking, saved_use, ..Default::default() };
            let (_, adm) = admit_with_boundary(&launch, base_inputs.clone(), Onboard::Auto, replies, &swap).unwrap();
            testing::admitted(adm.partial_expert_cache.as_ref().unwrap())
        });
    }

    // 2) Tight budget (`128 MiB`): looped layers (26..=53) MUST fill strictly ahead of standard layers!
    let (_, tight_static) = admit_with_boundary(
        &launch,
        base_inputs.clone(),
        Onboard::Auto,
        replies,
        &ExpertSwapOptions {
            boundary: ExpertSwapBoundary::Static,
            budget_bytes: Some(128 << 20),
            ranking: None,
            ..Default::default()
        },
    )?;
    let tight_cache = tight_static
        .partial_expert_cache
        .as_ref()
        .expect("tight static must admit partial cache");
    assert_eq!(tight_static.placement.onboard_layers, 0, "4 Sparks hold all 75 layers -> P_min = 0");
    assert_eq!(tight_cache.workspace_rows, launch.shape.decode_rows, "P == 0 uses decode-sized RTX workspace");
    assert_eq!(
        &tight_cache.plan.fill_order[..28],
        &(26..=53).collect::<Vec<_>>()[..],
        "looped layers L26..=53 must lead fill_order"
    );
    let looped_cached: usize = (26..=53)
        .map(|l| tight_cache.plan.layer(l).unwrap().resident_count)
        .sum();
    let standard_cached: usize = (3..26)
        .chain(54..78)
        .map(|l| tight_cache.plan.layer(l).unwrap().resident_count)
        .sum();
    assert!(
        looped_cached > 0 && looped_cached >= standard_cached,
        "looped layers ({looped_cached}) must have priority over standard layers ({standard_cached})"
    );
    // Verify static mode has ZERO online pull/export owners.
    let tight_owners = owners(&tight_static.solved);
    assert!(tight_owners.contains_key("glm54.expert_cache.0.bitsets"));
    assert!(tight_owners.contains_key("glm54.expert_cache.0.split_rtx_ids"));
    assert!(tight_owners.contains_key("glm54.expert_cache.0.split_cold_masks"));
    assert!(tight_owners.contains_key("glm54.expert_cache.0.split_hot_shared"));
    assert!(!tight_owners.contains_key("glm54.expert_cache.0.pull_area"));
    assert!(!tight_owners.contains_key("glm54.expert_cache.0.lane_meta_stage"));
    assert!(!tight_owners.contains_key("glm54.expert_cache.0.pull_words"));
    assert!(!tight_owners.contains_key("glm54.spark.0.expert_export.0"));
    assert_eq!(tight_cache.plan.ledger.other_bytes, 0);

    // 3) Online mode (`EXPERT_SWAP_BOUNDARY=on`):
    //    a) Option C3 (`#1520` Step 4, Decision #455): admits active drafter (`draft.is_some()`)
    //       cleanly with exact named owners and `other_bytes == 0`.
    let (on_draft_inputs, on_draft_admitted) = admit_with_boundary(
        &launch,
        base_inputs.clone(),
        Onboard::Auto,
        replies,
        &ExpertSwapOptions {
            boundary: ExpertSwapBoundary::On,
            budget_bytes: Some(2 * GIB),
            ranking: None,
            ..Default::default()
        },
    )?;
    assert!(
        on_draft_admitted
            .partial_expert_cache
            .as_ref()
            .is_some_and(|c| c.online.is_some()),
        "EXPERT_SWAP_BOUNDARY=on + drafter must populate online partial cache"
    );
    assert!(on_draft_inputs.draft.is_some());

    //    b) Without drafter, admits partial layers with exact named owners + `other_bytes == 0`.
    let mut no_draft_inputs = base_inputs.clone();
    no_draft_inputs.draft = None;
    let plain_no_draft = admit(&no_draft_inputs)?;
    let (on_inputs, on_admitted) = admit_with_boundary(
        &launch,
        no_draft_inputs,
        Onboard::Auto,
        replies,
        &ExpertSwapOptions {
            boundary: ExpertSwapBoundary::On,
            budget_bytes: Some(2 * GIB),
            ranking: None,
            ..Default::default()
        },
    )?;
    let on_cache = on_admitted
        .partial_expert_cache
        .as_ref()
        .expect("online mode must admit partial cache");
    let on_meta = on_cache
        .online
        .as_ref()
        .expect("partial online start must populate online metadata");
    assert_eq!(on_admitted.placement.pool_tokens, plain_no_draft.placement.pool_tokens);
    assert_eq!(on_admitted.placement.onboard_layers, 0);
    assert!(on_inputs.partial_expert_cache.as_ref().unwrap().online.is_some());
    assert!(!on_meta.expert_codes.is_empty());
    // Every layer in `online.expert_codes` MUST be genuinely partial (`resident_experts.is_some()`).
    for &layer_id in on_meta.expert_codes.keys() {
        let (_, st) = on_cache
            .rtx_layers
            .iter()
            .find(|(id, _)| *id == layer_id)
            .expect("swappable layer present in rtx_layers");
        assert!(st.resident_experts.is_some(), "complete layer {layer_id} leaked into online.expert_codes");
    }
    let on_allocs = &on_admitted.solved.facts.allocations;
    assert!(on_allocs.iter().any(|a| a.id == "glm54.expert_cache.0.bitsets" && a.group == OWNER_LANE_META));
    assert!(on_allocs.iter().any(|a| a.id == "glm54.expert_cache.0.split_rtx_ids" && a.group == OWNER_SPLIT_WORK));
    assert!(on_allocs.iter().any(|a| a.id == "glm54.expert_cache.0.pull_area" && a.group == OWNER_PULL_AREA && a.bytes == on_meta.sizing.pull_area_raw_bytes));
    assert!(on_allocs.iter().any(|a| a.id == "glm54.expert_cache.0.lane_meta_stage" && a.group == OWNER_LANE_META_STAGE && a.bytes == on_meta.sizing.lane_meta_stage_bytes));
    assert!(on_allocs.iter().any(|a| a.id == "glm54.expert_cache.0.pull_words" && a.group == OWNER_PULL_WORDS && a.bytes == on_meta.sizing.pull_words_bytes));
    for rank in 0..base_inputs.sparks {
        assert!(on_allocs.iter().any(|a| a.id == format!("glm54.spark.{rank}.expert_export.0") && a.group == OWNER_REMOTE_ARENA_EXPERT_EXPORT));
        assert!(on_allocs.iter().any(|a| a.id == format!("glm54.spark.{rank}.expert_export_reg.0") && a.group == OWNER_REMOTE_ARENA_REGISTRATION));
    }

    // 4) All-complete start under `EXPERT_SWAP_BOUNDARY=on` (`253152d6ee` invariant):
    //    pin 74 of 75 layers on a huge synthetic card so the 1 remaining remote layer fills 100% completely.
    //    Complete layer MUST NOT enter online swapping and MUST strip all pull/export owners!
    let mut big_card = Case { ..CASE }.gather_on(Cards::Planned(vec![512 * GIB]), Some(262_144));
    big_card.draft = None;
    big_card.resident_weight_limit = None;
    let (_, all_complete) = admit_with_boundary(
        &launch,
        big_card,
        Onboard::Layers(74),
        replies,
        &ExpertSwapOptions {
            boundary: ExpertSwapBoundary::On,
            budget_bytes: None,
            ranking: None,
            ..Default::default()
        },
    )?;
    let complete_cache = all_complete
        .partial_expert_cache
        .as_ref()
        .expect("all-complete start must still admit unified cache");
    assert_eq!(complete_cache.partial_layer_ids.len(), 1);
    let remote_id = complete_cache.partial_layer_ids[0];
    let (_, remote_staging) = complete_cache
        .rtx_layers
        .iter()
        .find(|(id, _)| *id == remote_id)
        .unwrap();
    assert!(
        remote_staging.resident_experts.is_none(),
        "remote layer {remote_id} must fill 100% complete on 512 GiB card"
    );
    assert!(
        complete_cache.online.is_none(),
        "all-complete start under EXPERT_SWAP_BOUNDARY=on must strip online pull/export owners"
    );
    assert!(
        !all_complete.solved.facts.allocations.iter().any(|a| {
            a.group == OWNER_PULL_AREA
                || a.group == OWNER_LANE_META_STAGE
                || a.group == OWNER_PULL_WORDS
                || a.group == OWNER_REMOTE_ARENA_EXPERT_EXPORT
                || a.group == OWNER_REMOTE_ARENA_REGISTRATION
        }),
        "all-complete start must emit zero phantom online pull/export owners"
    );

    // 5) Fail-closed checks in `admit_with_boundary` & `Glm54Inputs::check`:
    //    - `RTX_EXPERT_LAYERS=75` (pins all 75 routed layers -> 0 Spark-backed remote layers)
    let err = admit_with_boundary(
        &launch,
        base_inputs.clone(),
        Onboard::Layers(75),
        replies,
        &ExpertSwapOptions { boundary: ExpertSwapBoundary::Static, ..Default::default() },
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("requires at least one Spark-backed remote layer"), "{err}");

    //    - `EXPERT_SWAP_BOUNDARY=off` rejects diagnostic overrides
    let err = admit_with_boundary(
        &launch,
        base_inputs.clone(),
        Onboard::Auto,
        replies,
        &ExpertSwapOptions { boundary: ExpertSwapBoundary::Off, budget_bytes: Some(1 << 20), ranking: None, ..Default::default() },
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("require EXPERT_SWAP_BOUNDARY=static or on"), "{err}");

    //    - `PartialCacheContract` validation in `Glm54Inputs::check`: invalid workspace_rows & mutual exclusion
    let mut bad_ws = on_inputs.clone();
    bad_ws.partial_expert_cache.as_mut().unwrap().workspace_rows = 0;
    assert!(bad_ws.admit(bad_ws.request(Onboard::Layers(0), replies)).is_err());

    let mut both = on_inputs;
    both.static_expert_cache = Some(cuteafd_loader_placement::placement::expert_cache::StaticExpertCacheCharge {
        plan: on_cache.plan.clone(),
    });
    assert!(both.admit(both.request(Onboard::Layers(0), replies)).is_err());

    Ok(())
}

/// Review #5391 `[IMPORTANT]` #3: When `EXPERT_SWAP_BOUNDARY=on` fails its online dry-run due to
/// Spark export capacity (`+8 MiB`), `admit_with_boundary` retries an owner-free dry-run and
/// accepts it ONLY when every cached remote layer fills 100% completely (`online == None`, zero
/// phantom online owners). If card budget leaves partial layers (so online owners would be needed),
/// the owner-free candidate is rejected and admission falls back cleanly to `Off` preserving
/// `PartialCacheFallback::SparkCapacityShortfall`.
#[test]
fn glm54_online_spark_tight_complete_fill_succeeds_without_online_owners() -> anyhow::Result<()> {
    use crate::families::glm54::admission::{admit_with_boundary, ExpertSwapOptions};
    use crate::families::glm54::placement::PartialCacheFallback;
    use cuteafd_core::expert_cache::{
        ExpertSwapBoundary, OWNER_LANE_META_STAGE, OWNER_PULL_AREA, OWNER_PULL_WORDS,
    };
    use cuteafd_core::remote_arena::{
        OWNER_REMOTE_ARENA_EXPERT_EXPORT, OWNER_REMOTE_ARENA_REGISTRATION,
    };

    let launch = CASE.launch()?;
    let replies = SparkReplyFormats::default();

    // 512 GiB card with 74 of 75 layers pinned leaves 1 remote layer on 4 Sparks.
    let mut big_card = Case { ..CASE }.gather_on(Cards::Planned(vec![512 * GIB]), Some(262_144));
    big_card.draft = None;
    big_card.resident_weight_limit = None;
    let off_base = big_card.admit(big_card.request(Onboard::Layers(74), replies))?;

    // Shrink every Spark budget to exact `Off` peak + headroom + 2 MiB: fits `Off`, strictly short
    // of `On`'s 8 MiB Spark export arena (`spark_expert_export_bytes()`).
    for rank in 0..big_card.sparks {
        let id = format!("spark{rank}");
        let peak = off_base
            .solved
            .phases
            .iter()
            .filter(|p| p.budget == id)
            .map(|p| p.owned.saturating_add(p.opaque))
            .max()
            .unwrap();
        let budget = big_card.budgets.iter_mut().find(|b| b.id == id).unwrap();
        let tight = peak.saturating_add(budget.headroom).saturating_add(2 << 20);
        budget.physical_bytes = tight;
        budget.logical_bytes = tight;
    }

    // A) Full card budget: the 1 remaining remote layer fills 100% completely -> owner-free
    //    candidate succeeds with `online == None` and zero phantom online owners!
    let (_, complete) = admit_with_boundary(
        &launch,
        big_card.clone(),
        Onboard::Layers(74),
        replies,
        &ExpertSwapOptions {
            boundary: ExpertSwapBoundary::On,
            budget_bytes: None,
            ranking: None,
            ..Default::default()
        },
    )?;
    let cache = complete
        .partial_expert_cache
        .as_ref()
        .expect("Spark-tight all-complete fill must succeed via owner-free candidate");
    assert!(complete.partial_cache_fallback.is_none());
    assert!(cache.online.is_none(), "all-complete start must omit online metadata");
    assert_eq!(cache.partial_layer_ids.len(), 1);
    let remote_id = cache.partial_layer_ids[0];
    let (_, remote_staging) = cache.rtx_layers.iter().find(|(id, _)| *id == remote_id).unwrap();
    assert!(remote_staging.resident_experts.is_none());
    assert!(
        !complete.solved.facts.allocations.iter().any(|a| {
            a.group == OWNER_PULL_AREA
                || a.group == OWNER_LANE_META_STAGE
                || a.group == OWNER_PULL_WORDS
                || a.group == OWNER_REMOTE_ARENA_EXPERT_EXPORT
                || a.group == OWNER_REMOTE_ARENA_REGISTRATION
        }),
        "all-complete owner-free fill must emit zero phantom online pull/export owners"
    );

    // B) Capped card budget (`128 MiB`): the 1 remaining remote layer stays partial (needs online
    //    pull/export owners, which do NOT fit on the tight Sparks!) -> MUST reject owner-free
    //    candidate and fall back cleanly to `Off` with `SparkCapacityShortfall`!
    let (_, partial_fallback) = admit_with_boundary(
        &launch,
        big_card,
        Onboard::Layers(74),
        replies,
        &ExpertSwapOptions {
            boundary: ExpertSwapBoundary::On,
            budget_bytes: Some(128 << 20),
            ranking: None,
            ..Default::default()
        },
    )?;
    assert!(
        partial_fallback.partial_expert_cache.is_none(),
        "owner-free candidate must NOT be accepted when partial layers remain"
    );
    assert!(
        matches!(
            partial_fallback.partial_cache_fallback,
            Some(PartialCacheFallback::SparkCapacityShortfall { .. })
        ),
        "expected SparkCapacityShortfall fallback, got: {:?}",
        partial_fallback.partial_cache_fallback
    );
    Ok(())
}

/// Without a layer pinned whole, the card has workspace for prefill only if the cache completes a layer (#1775). Otherwise it is
/// that for decode, and every layer leaves an expert to the Sparks, even where the last one would fit beside it.
#[test]
fn complete_layers_bring_the_workspace_for_prefill() -> anyhow::Result<()> {
    use crate::families::glm54::admission::{admit_with_boundary, ExpertSwapOptions};
    use cuteafd_core::expert_cache::ExpertSwapBoundary;
    use cuteafd_loader_placement::placement::expert_cache::{complete_layers, workspace_note, CacheWorkspace};

    let launch = CASE.launch()?;
    let (decode_rows, most_rows, experts) = (launch.shape.decode_rows, launch.shape.most_rows(), launch.catalog.cfg.experts);
    let workspace = |rows| anyhow::Ok(launch.bank.card_workspace_for_rows(rows)?.map(|bytes| bytes as u64));
    let extra = workspace(most_rows)?.iter().sum::<u64>() - workspace(decode_rows)?.iter().sum::<u64>();
    let mut big = CASE.gather_on(Cards::Planned(vec![1024 * GIB]), Some(262_144));
    (big.draft, big.resident_weight_limit) = (None, None);
    let admit = |inputs: &Glm54Inputs, boundary| admit_with_boundary(&launch, inputs.clone(), Onboard::Layers(0), SparkReplyFormats::default(),
        &ExpertSwapOptions { boundary, ..Default::default() }).map(|(_, admitted)| admitted);

    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        let all = admit(&big, boundary)?;
        let cache = all.partial_expert_cache.as_ref().unwrap();
        assert_eq!((all.placement.onboard_layers, cache.plan.pinned_layer_count), (0, 0));
        assert_eq!(complete_layers(&cache.plan).count(), big.routed.len(), "{boundary}");
        assert_eq!((cache.workspace_rows, cache.card_workspace), (most_rows, workspace(most_rows)?), "{boundary}");
        assert!(cache.online.is_none() && cache.rtx_layers.iter().all(|(_, plan)| !plan.is_partial_residency() && plan.runs_ws_a8_prefill()));
        assert!(workspace_note(cache, decode_rows).contains(&format!("for prefill: {most_rows} rows, {} bytes; 75 layers of the cache are complete",
            workspace(most_rows)?.iter().sum::<u64>())), "{}", workspace_note(cache, decode_rows));

        // A card too small for the last expert of every layer. Half of what the workspace for prefill takes more is missing beside
        // it, so the smaller one has room for some of those experts.
        let card = all.solved.phases.iter().filter(|phase| phase.budget == "rtx0").map(|phase| phase.owned + phase.opaque).max().unwrap();
        let last = cache.plan.layers.iter().map(|layer| layer.planar_pool_bytes.values().sum::<u64>() / experts as u64).collect::<Vec<_>>();
        let mut small = big.clone();
        let budget = small.budgets.iter_mut().find(|budget| budget.id == "rtx0").unwrap();
        budget.physical_bytes = card + budget.headroom - last.iter().sum::<u64>() - extra / 2;
        budget.logical_bytes = budget.physical_bytes;
        let none = admit(&small, boundary)?;
        let cache = none.partial_expert_cache.as_ref().unwrap();
        assert_eq!(complete_layers(&cache.plan).count(), 0, "{boundary}");
        assert!(cache.plan.layers.iter().all(|layer| layer.resident_count < experts), "{boundary}");
        assert_eq!((CacheWorkspace::of(cache, decode_rows), cache.card_workspace), (CacheWorkspace::Decode, workspace(decode_rows)?), "{boundary}");
        assert!(cache.rtx_layers.iter().all(|(_, plan)| plan.is_partial_residency() && !plan.runs_ws_a8_prefill()), "{boundary}");
        let free = none.solved.phases.iter().filter(|phase| phase.budget == "rtx0").map(|phase| phase.available - phase.owned - phase.opaque).min().unwrap();
        assert!(free >= *last.iter().max().unwrap(), "{boundary}: {free} bytes are free, so this card shows nothing");
        assert!(workspace_note(cache, decode_rows).contains("for decode: 64 rows"), "{}", workspace_note(cache, decode_rows));
    }
    Ok(())
}

/// `EXPERT_PREFILL_ON_CARD=all` (#1685): the plan has the split's buffers, the prefill programs of the partial layers and their
/// scratch, and keeps the pool. Where that does not fit, the start is the one without paging.
#[test]
fn a_prefill_split_is_admitted_or_gives_way() -> anyhow::Result<()> {
    use crate::families::glm54::admission::{admit_with_boundary, ExpertSwapOptions};
    use crate::families::glm54::placement::PartialCacheFallback;
    use cuteafd_core::expert_cache::{ExpertPrefillOnCard, ExpertSwapBoundary};

    let (launch, replies) = (CASE.launch()?, SparkReplyFormats::default());
    let inputs = CASE.gather_on(Cards::Planned(vec![CARD]), Some(524_288));
    let admit = |inputs: &Glm54Inputs, onboard, boundary, prefill_on_card, budget_bytes| admit_with_boundary(&launch, inputs.clone(), onboard, replies,
        &ExpertSwapOptions { boundary, budget_bytes, prefill_on_card, ..Default::default() }).map(|(_, admitted)| admitted);
    use ExpertPrefillOnCard::{All, None as Sparks};
    let bytes = |admitted: &Admitted, name: &str| owners(&admitted.solved).get(format!("glm54.expert_cache.0.{name}").as_str()).copied();
    let cfg = &launch.catalog.cfg;
    let (rows, slots) = (launch.shape.prefill_rows as u64, launch.shape.waves as u64);
    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        let none = admit(&inputs, Onboard::Auto, boundary, Sparks, Some(2 * GIB))?;
        let split = admit(&inputs, Onboard::Auto, boundary, All, Some(2 * GIB))?;
        let (before, cache) = (none.partial_expert_cache.as_ref().unwrap(), split.partial_expert_cache.as_ref().unwrap());
        assert!(before.split.prefill.is_none() && cache.split.prefill.is_some(), "{boundary}");
        assert_eq!(split.placement.pool_tokens, none.placement.pool_tokens);
        assert_eq!([before.workspace_rows, cache.workspace_rows], [launch.shape.decode_rows, launch.shape.most_rows()], "{boundary}");
        assert_eq!(cache.card_workspace, launch.bank.card_workspace_for_rows(launch.shape.most_rows())?.map(|bytes| bytes as u64));
        assert!(before.rtx_layers.iter().all(|(_, plan)| plan.is_partial_residency() && !plan.runs_ws_a8_prefill()), "{boundary}");
        assert!(cache.rtx_layers.iter().all(|(_, plan)| plan.is_partial_residency() && plan.runs_ws_a8_prefill()), "{boundary}");
        for (name, needed) in [("prefill_rtx_ids", rows * cfg.topk as u64 * 4), ("prefill_cold_masks", rows * 4),
            ("prefill_hot", slots * rows * cfg.hidden as u64 * 2)] {
            assert_eq!(bytes(&none, name), None, "{boundary}: {name}");
            let planned = bytes(&split, name).unwrap_or_else(|| panic!("{boundary}: no {name}"));
            assert!((needed..needed + slots * (64 << 10)).contains(&planned), "{boundary}: {name} of {planned}, rows take {needed}");
        }
        // Tables go by the 75 physical layers, not by the 103 calls of a step: one of residents and one of the card's share.
        // The stage of `on` carries both.
        assert_eq!(bytes(&split, "bitsets").unwrap(), 2 * inputs.routed.len() as u64 * cache.split.bitset_stride_bytes as u64);
        assert_eq!(bytes(&split, "lane_meta_stage").is_some(), boundary.is_online());
        assert!(!boundary.is_online() || bytes(&split, "lane_meta_stage") > bytes(&none, "lane_meta_stage"));
    }

    // Unlike Ling's, a layer may be on the card completely. It splits like the others: the Sparks get no expert of it.
    let mut big = CASE.gather_on(Cards::Planned(vec![512 * GIB]), Some(262_144));
    (big.draft, big.resident_weight_limit) = (None, None);
    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        let split = admit(&big, Onboard::Layers(74), boundary, All, None)?;
        let cache = split.partial_expert_cache.as_ref().unwrap();
        assert_eq!((cache.partial_layer_ids.len(), cache.online.is_some()), (1, false));
        assert!(cache.split.prefill.is_some() && cache.rtx_layers.iter().all(|(_, plan)| !plan.is_partial_residency() && plan.runs_ws_a8_prefill()));
        assert!(bytes(&split, "prefill_hot").is_some());
    }

    // Sparks without room for what `on` exports: the plan is that of `off`. The start has loaded no expert program yet, so
    // nothing is left to release either.
    let same = |fallback: &Admitted, inputs: &Glm54Inputs| -> anyhow::Result<()> {
        let off = admit(inputs, Onboard::Layers(0), ExpertSwapBoundary::Off, Sparks, None)?;
        assert!(fallback.partial_expert_cache.is_none());
        assert_eq!(format!("{:?}", fallback.solved), format!("{:?}", off.solved));
        Ok(())
    };
    let off = admit(&inputs, Onboard::Layers(0), ExpertSwapBoundary::Off, Sparks, None)?;
    let mut tight = inputs.clone();
    for rank in 0..inputs.sparks {
        let id = format!("spark{rank}");
        let peak = off.solved.phases.iter().filter(|phase| phase.budget == id).map(|phase| phase.owned + phase.opaque).max().unwrap();
        let budget = tight.budgets.iter_mut().find(|budget| budget.id == id).unwrap();
        budget.physical_bytes = peak + budget.headroom + (2 << 20);
        budget.logical_bytes = budget.physical_bytes;
    }
    let fallback = admit(&tight, Onboard::Layers(0), ExpertSwapBoundary::On, All, Some(GIB))?;
    assert!(matches!(fallback.partial_cache_fallback, Some(PartialCacheFallback::SparkCapacityShortfall { .. })), "{:?}", fallback.partial_cache_fallback);
    same(&fallback, &tight)?;

    // A card with little room. Going down from the smallest one that takes the split, what refuses it is first the retries of
    // Pass 2, then that no expert fits, then the dry pass.
    let slack = off.solved.phases.iter().filter(|phase| phase.budget == "rtx0").map(|phase| phase.available - phase.owned - phase.opaque).min().unwrap();
    let with_room = |room: u64| {
        let mut tight = inputs.clone();
        let budget = tight.budgets.iter_mut().find(|budget| budget.id == "rtx0").unwrap();
        (budget.physical_bytes, budget.logical_bytes) = (budget.physical_bytes - (slack - room), budget.logical_bytes - (slack - room));
        tight
    };
    let (mut refused, mut fits) = (0, 8 * GIB);
    while fits - refused > 256 << 10 {
        let room = (refused + fits) / 2;
        let split = admit(&with_room(room), Onboard::Layers(0), ExpertSwapBoundary::Static, All, None)?;
        *if split.partial_expert_cache.is_some() { &mut fits } else { &mut refused } = room;
    }
    let mut details = Vec::new();
    for below in [256u64 << 10, 1 << 20, 16 << 20, 128 << 20] {
        let tight = with_room(fits - below);
        let split = admit(&tight, Onboard::Layers(0), ExpertSwapBoundary::Static, All, None)?;
        let Some(PartialCacheFallback::CardVramShortfall { detail }) = &split.partial_cache_fallback else { panic!("{below}: {:?}", split.partial_cache_fallback) };
        details.push(detail.starts_with("no partial experts fit"));
        same(&split, &tight)?;
    }
    assert_eq!(details, [false, false, true, false]);
    Ok(())
}

/// #1714: with paging, every size of the card gives a plan with a cache, the plan of `off`, or the refusal of `off`. Just below the
/// smallest card that takes an expert, all tries of Pass 2 are refused.
#[test]
fn paging_never_refuses_a_card_that_fits_off() -> anyhow::Result<()> {
    use crate::families::glm54::admission::{admit_with_boundary, ExpertSwapOptions};
    use crate::families::glm54::placement::PartialCacheFallback;
    use cuteafd_core::expert_cache::{ExpertPrefillOnCard, ExpertSwapBoundary};
    const MIB: i64 = 1 << 20;

    let (launch, replies) = (CASE.launch()?, SparkReplyFormats::default());
    let inputs = CASE.gather_on(Cards::Planned(vec![CARD]), Some(524_288));
    let admit = |inputs: &Glm54Inputs, boundary, prefill_on_card| admit_with_boundary(&launch, inputs.clone(), Onboard::Layers(0), replies,
        &ExpertSwapOptions { boundary, prefill_on_card, ..Default::default() }).map(|(_, admitted)| admitted);
    let off = |inputs: &Glm54Inputs| admit(inputs, ExpertSwapBoundary::Off, ExpertPrefillOnCard::None);
    let slack = off(&inputs)?.solved.phases.iter().filter(|phase| phase.budget == "rtx0").map(|phase| phase.available - phase.owned - phase.opaque).min().unwrap();
    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] { for prefill in [ExpertPrefillOnCard::None, ExpertPrefillOnCard::All] {
        // What a card gives that has `room` bytes more than `off` needs.
        let outcome = |room: i64| {
            let mut card = inputs.clone();
            let budget = card.budgets.iter_mut().find(|budget| budget.id == "rtx0").unwrap();
            for bytes in [&mut budget.physical_bytes, &mut budget.logical_bytes] { *bytes = (*bytes - slack).checked_add_signed(room).unwrap(); }
            let at = format!("{boundary}, prefill {prefill}, {room} bytes above off");
            match (off(&card), admit(&card, boundary, prefill)) {
                (Err(off), Err(paged)) => { assert_eq!(format!("{paged:#}"), format!("{off:#}"), "{at}"); "refused" }
                (Err(off), Ok(_)) => panic!("{at}: starts, though off is refused: {off:#}"),
                (Ok(_), Err(paged)) => panic!("{at}: {paged:#}"),
                (Ok(off), Ok(paged)) => if let Some(cache) = &paged.partial_expert_cache {
                    assert!(paged.partial_cache_fallback.is_none() && cache.plan.cached_expert_count > 0, "{at}");
                    assert_eq!(paged.placement.pool_tokens, off.placement.pool_tokens, "{at}");
                    assert!(paged.solved.phases.iter().all(|phase| phase.owned + phase.opaque <= phase.available), "{at}");
                    "cache"
                } else {
                    assert_eq!(format!("{:?}", paged.solved), format!("{:?}", off.solved), "{at}");
                    let Some(PartialCacheFallback::CardVramShortfall { detail }) = &paged.partial_cache_fallback else { panic!("{at}: {:?}", paged.partial_cache_fallback) };
                    if detail.starts_with("no partial experts fit") { "no expert fits" } else { assert!(detail.contains("'rtx0'"), "{at}: {detail}"); "too big" }
                },
            }
        };
        // Steps of 2 MiB from a card that is too small for `off` to well above the first that has a cache, and small steps before that one.
        let mut seen = BTreeMap::new();
        let first = (-2..2048).map(|step| step * 2 * MIB).find(|&room| { seen.insert(room, outcome(room)); seen[&room] == "cache" }).unwrap();
        for room in (1..=32).map(|step| first + step * 2 * MIB).chain((1..64).map(|step| first - step * MIB / 8)) { seen.insert(room, outcome(room)); }
        let mut kinds: Vec<_> = seen.values().copied().collect();
        kinds.dedup();
        // Too big first by the dry pass, then by every try of Pass 2.
        assert_eq!(kinds, ["refused", "too big", "no expert fits", "too big", "cache"], "{boundary}, prefill {prefill}: {seen:?}");
    } }
    Ok(())
}

/// `#1521` PR 7: verifies GLM-5.4 `KV_TIER=off|host-ddr5|spark|spark-ddr5` admission across 1-GPU
/// (`Uniform`) and 2-GPU (`Parity` ContextSplit), non-BMS (`Fp8`) and BMS (`I4m`), with DFlash2:
/// - `off` has 0 admission delta and `dmabuf_kv == false`.
/// - `host-ddr5` has `dmabuf_kv == false` and keeps full device `mark_slots` (> 2 staging slots).
/// - `spark` / `spark-ddr5` enable `dmabuf_kv == true`, charge exact `+DMABUF_AFFINE_OVERALLOC_BYTES`
///   before 2 MiB rounding on `glm54.cache.{gpu}.{kv,index}`, carve Spark `remote-arena/kv` +
///   `remote-arena/registration` strictly from post-admission leftovers with `other_bytes == 0`,
///   and keep `used_bytes <= capacity_bytes`.
/// - Fail-closed guards reject 0 Sparks on `spark`/`spark-ddr5` and `HOST_CACHE_BYTES=0` on all
///   enabled modes.
#[test]
fn glm54_kv_tier_admission_zero_other_bytes_and_fail_closed_guards() -> anyhow::Result<()> {
    use cuteafd_core::memory_layout::{DeviceKind, DeviceLayout};
    use cuteafd_core::prefix::KvTierPlanMode;
    use cuteafd_core::remote_arena::{
        DMABUF_AFFINE_OVERALLOC_BYTES, OWNER_REMOTE_ARENA_KV, OWNER_REMOTE_ARENA_REGISTRATION,
    };
    use cuteafd_core::MlaKvLayout;
    use cuteafd_loader_plan::plan::layout::{
        attach_spark_kv_tier_items, plan_spark_kv_tier_for_solved,
    };

    let pkg = package("fq4");
    for (gpus, kv_cache) in [
        (1usize, MlaKvLayout::Fp8),
        (1usize, MlaKvLayout::I4m),
        (2usize, MlaKvLayout::Fp8),
    ] {
        let case = Case {
            gpus,
            sparks: 4,
            kv: kv_cache,
            vision: MediaMode::Off,
            ..CASE
        };
        let launch = case.launch()?;
        let make_inputs = |kv_tier: KvTierPlanMode,
                           sparks: Vec<u64>,
                           host_cache_bytes: Option<u64>| {
            gather(&FactsRequest {
                checkpoint: &pkg.checkpoint,
                launch: &launch,
                cards: Cards::Planned(vec![CARD; gpus]),
                sparks,
                explicit_context: false,
                pool_tokens: None,
                target_pool_tokens: None,
                draft: Some(DraftRequest {
                    snapshot: &pkg.drafter,
                    home: if gpus == 2 { DraftHome::Gpu1 } else { DraftHome::Gpu0 },
                    context_slots: 20,
                    sequences: 8,
                    fp8: None,
                    kv_cache: cuteafd_core::WindowedPlaneKvLayout::Fp8,
                    sms: 188,
                }),
                vision: MediaMode::Off,
                vision_replicas: 1,
                media_cache_bytes: None,
                host: (256 * GIB, 240 * GIB),
                host_cache_bytes,
                prefix_entries: 16,
                prefix_mark_budget: 4 * GIB,
                prefix_slots: None,
                prefix_min_tokens: None,
                replies: SparkReplyFormats::default(),
                decode_graphs: false,
                expert_usage: false,
                resident_weight_limit: None,
                kv_tier,
            })
        };

        // 1. Default `Off`: `dmabuf_kv == false`, 2 staging mark slots when host cache is on.
        let off_in = make_inputs(KvTierPlanMode::Off, vec![SPARK; 4], None)?;
        assert!(!off_in.dmabuf_kv);
        assert!(off_in.clone().plan_record_scratch().is_err());
        assert_eq!(off_in.mark_slots, cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS as usize);
        let off_admitted = admit(&off_in)?;

        // 2. `HostDdr5`: `dmabuf_kv == false`, full device mark slots (> 2), zero dmabuf delta.
        let ddr5_in = make_inputs(KvTierPlanMode::HostDdr5, vec![SPARK; 4], None)?;
        assert!(!ddr5_in.dmabuf_kv);
        assert!(ddr5_in.clone().plan_record_scratch().is_err());
        assert!(ddr5_in.mark_slots > cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS as usize);
        let ddr5_admitted = admit(&ddr5_in)?;
        assert!(ddr5_admitted.placement.pool_tokens > 0);
        for gpu in 0..gpus {
            let items = ddr5_admitted.solved.items(Location::coordinator(gpu as u8))?;
            assert!(
                !items.iter().any(|i| i.group.eq_ignore_ascii_case("other")),
                "glm54 HostDdr5 rtx{gpu} must have other_bytes == 0"
            );
        }

        // 3. `Spark` and `SparkDdr5`: `dmabuf_kv == true`, exact dma-buf curve, Spark vault carved
        //    strictly from post-admission leftovers with `other_bytes == 0`.
        for mode in [KvTierPlanMode::Spark, KvTierPlanMode::SparkDdr5] {
            let spark_in = make_inputs(mode, vec![SPARK; 4], None)?;
            assert!(spark_in.dmabuf_kv);
            assert!(spark_in.mark_slots > cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS as usize);
            let spark_admitted = admit(&spark_in)?;
            let pages = (spark_admitted.placement.pool_tokens / spark_in.page_rows()) as usize;
            let cache_layout = spark_in.cache(pages)?;
            let want_kv = rounded(cache_layout.bytes()? + DMABUF_AFFINE_OVERALLOC_BYTES);
            let want_idx = rounded(cache_layout.index_bytes()? + DMABUF_AFFINE_OVERALLOC_BYTES);
            let spark_owners = owners(&spark_admitted.solved);
            assert!(spark_in.record_scratch().is_none());
            assert!(!spark_owners.contains_key(RecordScratchPlan::id(0).as_str()));
            if mode == KvTierPlanMode::Spark {
                let mut priced = spark_in.clone();
                if kv_cache.is_bms() {
                    assert!(priced.plan_record_scratch().is_err());
                    assert!(priced.record_scratch().is_none());
                } else {
                    priced.plan_record_scratch()?;
                    for invalidate in [
                        |i: &mut Glm54Inputs| i.dmabuf_kv = false,
                        |i: &mut Glm54Inputs| i.sparks = 0,
                        |i: &mut Glm54Inputs| i.cfg.kv_cache = MlaKvLayout::I4m,
                        |i: &mut Glm54Inputs| i.shape.decode_rows += 1,
                    ] {
                        let mut stale = priced.clone();
                        invalidate(&mut stale);
                        assert!(stale.check_record_scratch().is_err());
                        assert!(admit(&stale).is_err());
                    }
                    let solved = admit(&priced)?.solved;
                    let charges = owners(&solved);
                    let plan = priced.record_scratch().unwrap();
                    for rank in 0..gpus {
                        assert_eq!(charges[RecordScratchPlan::id(rank).as_str()], plan.raw as u64);
                        assert!(!solved.items(Location::coordinator(rank as u8))?.iter().any(|i| i.group.eq_ignore_ascii_case("other")));
                    }
                }
            }
            for gpu in 0..gpus {
                assert_eq!(
                    spark_owners.get(format!("glm54.cache.{gpu}.kv").as_str()).copied(),
                    Some(want_kv),
                    "gpus={gpus} kv={kv_cache:?} mode={mode:?} rtx{gpu} kv dma-buf bytes"
                );
                assert_eq!(
                    spark_owners.get(format!("glm54.cache.{gpu}.index").as_str()).copied(),
                    Some(want_idx),
                    "gpus={gpus} kv={kv_cache:?} mode={mode:?} rtx{gpu} index dma-buf bytes"
                );
            }

            let components = spark_in.spark_kv_components()?;
            assert_eq!(components.len(), 2, "78 latent + 21 index groups");
            assert_eq!(components[0].0, 78);
            assert_eq!(components[1].0, 21);

            let kv_plan = plan_spark_kv_tier_for_solved(
                &spark_admitted.solved,
                4,
                PAGE_ROWS as u16,
                &components,
                None,
            )?;
            assert!(kv_plan.per_rank_arena_bytes > 0);
            assert!(kv_plan.complete_vault_tokens >= PAGE_ROWS as u64);

            // `#1623`: verify exact byte-based host-vault sizing in solver `host.prefix.*`
            // allocations and `<= 4 GiB` auto cap under `KV_TIER=spark`.
            let kv_tier_host = spark_in.kv_tier_host.expect("kv_tier_host plan");
            let solved_prefix_bytes: u64 = spark_admitted
                .solved
                .facts
                .allocations
                .iter()
                .filter(|a| a.id.starts_with("host.prefix."))
                .map(|a| a.bytes)
                .sum();
            assert_eq!(
                solved_prefix_bytes, kv_tier_host.total_pinned_bytes,
                "gpus={gpus} kv={kv_cache:?} mode={mode:?} solved host.prefix bytes must match shared plan"
            );
            if mode == KvTierPlanMode::Spark {
                assert!(
                    kv_tier_host.total_pinned_bytes
                        <= cuteafd_core::prefix::AUTO_SPARK_MARK_MAX_BYTES,
                    "GLM-5.4 Spark auto must stay <= 4 GiB, got {} B",
                    kv_tier_host.total_pinned_bytes
                );
            }

            let mut devices: Vec<DeviceLayout> = (0..4)
                .map(|rank| DeviceLayout {
                    kind: DeviceKind::Spark,
                    index: rank as u32,
                    capacity_bytes: SPARK,
                    worker_budget_bytes: SPARK,
                    kv_tokens: 0,
                    items: spark_admitted.solved.items(spark_location(rank)).unwrap(),
                })
                .collect();
            attach_spark_kv_tier_items(&mut devices, &kv_plan);
            for dev in &devices {
                assert!(
                    !dev.items.iter().any(|i| i.group.eq_ignore_ascii_case("other")),
                    "Spark {} must have other_bytes == 0",
                    dev.name()
                );
                assert!(dev.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_KV));
                assert!(dev.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_REGISTRATION));
                assert!(
                    dev.used_bytes() <= dev.capacity_bytes,
                    "Spark {} used {} > cap {}",
                    dev.name(),
                    dev.used_bytes(),
                    dev.capacity_bytes
                );
            }
        }

        // 4. Fail-closed guards: HOST_CACHE_BYTES=0 and PREFIX_SLOTS=0 refused on ALL enabled modes (needs marks!).
        for mode in [KvTierPlanMode::HostDdr5, KvTierPlanMode::Spark, KvTierPlanMode::SparkDdr5] {
            let err = make_inputs(mode, vec![SPARK; 4], Some(0)).unwrap_err();
            assert!(
                format!("{err:#}").contains("HOST_CACHE_BYTES"),
                "gpus={gpus} mode={mode:?} zero host cache must fail closed: {err:#}"
            );
            let zero_slots_err = gather(&FactsRequest {
                checkpoint: &pkg.checkpoint,
                launch: &launch,
                cards: Cards::Planned(vec![CARD; gpus]),
                sparks: vec![SPARK; 4],
                explicit_context: false,
                pool_tokens: None,
                target_pool_tokens: None,
                draft: None,
                vision: MediaMode::Off,
                vision_replicas: 1,
                media_cache_bytes: None,
                host: (256 * GIB, 240 * GIB),
                host_cache_bytes: None,
                prefix_entries: 16,
                prefix_mark_budget: 4 * GIB,
                prefix_slots: Some(0),
                prefix_min_tokens: None,
                replies: SparkReplyFormats::default(),
                decode_graphs: false,
                expert_usage: false,
                resident_weight_limit: None,
                kv_tier: mode,
            })
            .unwrap_err();
            assert!(
                format!("{zero_slots_err:#}").contains("mark slot"),
                "gpus={gpus} mode={mode:?} PREFIX_SLOTS=0 must fail closed: {zero_slots_err:#}"
            );
        }

        // 5. `Off` pool & owners stay untouched regardless of tests above.
        assert!(off_admitted.placement.pool_tokens > 0);
    }

    // 6. 0 Sparks with `Spark`/`SparkDdr5` fails closed cleanly.
    let no_spark_launch = Case { sparks: 0, vision: MediaMode::Off, ..CASE }.launch()?;
    for mode in [KvTierPlanMode::Spark, KvTierPlanMode::SparkDdr5] {
        let err = gather(&FactsRequest {
            checkpoint: &pkg.checkpoint,
            launch: &no_spark_launch,
            cards: Cards::Planned(vec![CARD]),
            sparks: Vec::new(),
            explicit_context: false,
            pool_tokens: None,
            target_pool_tokens: None,
            draft: None,
            vision: MediaMode::Off,
            vision_replicas: 1,
            media_cache_bytes: None,
            host: (256 * GIB, 240 * GIB),
            host_cache_bytes: None,
            prefix_entries: 16,
            prefix_mark_budget: 4 * GIB,
            prefix_slots: None,
            prefix_min_tokens: None,
            replies: SparkReplyFormats::default(),
            decode_graphs: false,
            expert_usage: false,
            resident_weight_limit: None,
            kv_tier: mode,
        })
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("Spark"),
            "0 Sparks on {mode:?} must fail closed: {err:#}"
        );
    }
    Ok(())
}

#[test]
fn native_mtp_admits_one_weight_arena_per_rank() -> anyhow::Result<()> {
    for (code, gpus, kv) in [("fq4", 1, MlaKvLayout::Fp8), ("fq3", 2, MlaKvLayout::Fp8), ("fq4", 1, MlaKvLayout::I4m)] {
        let case = Case { code, gpus, kv, ..CASE };
        let native = |depth| case.gather_drafter(Cards::Planned(vec![CARD; gpus]), None, SparkReplyFormats::default(), Some(depth));
        assert!(native(0).is_err() && native(64).is_err());
        let inputs = native(3)?;
        let cache = inputs.cache(1)?;
        assert_eq!(inputs.native_draft().unwrap().depth, 3);
        assert!(inputs.pool_facts.memory.iter().all(|m| m.bytes_per_unit == (cache.page_stride()
            + cache.index_page_stride() + cache.page_bytes + cache.index_page_bytes) as u64));
        let admitted = admit(&inputs)?;
        let all = owners(&admitted.solved);
        assert_eq!(all["glm54.mtp.0.pending"], ((inputs.mark_slots + inputs.shape.sequences) * inputs.cfg.hidden * 2) as u64);
        assert!(!all.contains_key("glm54.mtp.1.pending"));
        assert_eq!(all.get("glm54.mtp.0.open").copied(), kv.is_bms().then_some(((inputs.mark_slots + inputs.shape.sequences) * 64 * 512 * 2) as u64));
        assert_eq!(all.keys().filter(|id| id.starts_with("glm54/mtp/")).count(), gpus);
        for rank in inputs.mtp().unwrap() {
            assert_eq!(all[rank.arena.id()], rank.arena.bytes() as u64);
            let workspace = inputs.native_draft().unwrap().workspace;
            assert_eq!(workspace.rows, inputs.shape.decode_rows);
            let gpu = rank.experts.rank;
            assert!(!all.contains_key(format!("glm54.mtp.{gpu}.scratch").as_str()));
            let execution = format!("glm54.mtp.{gpu}.execution.");
            let scratch = all.iter().filter(|(name, _)| name.starts_with(&execution)).map(|(_, &bytes)| bytes);
            assert_eq!(scratch.sum::<u64>(), workspace.requests[0] as u64);
            assert_eq!(all[format!("glm54.mtp.{gpu}.output").as_str()], workspace.requests[1] as u64);
            let layout = inputs.cache((admitted.solved.pool_tokens / inputs.page_rows()) as usize)?;
            for (name, bytes) in [("kv", layout.bank(0).len()), ("index", layout.index_bank(0).len())] {
                assert_eq!(all[format!("glm54.mtp.{}.{name}", rank.experts.rank).as_str()], rounded(bytes));
            }
            assert_eq!(rank.arena.payload_bytes(), rank.arena.views().values().map(|v| v.bytes()).sum::<usize>());
        }
    }
    Ok(())
}

#[test]
fn native_mtp_requires_the_fusion_program_only_on_opt_in() -> anyhow::Result<()> {
    let pkg = package("fq4");
    let view = pkg.checkpoint.view.as_ref().unwrap();
    let dir = tempfile::tempdir()?;
    let programs = testing::install(dir.path(), &pkg.catalog.cfg, pkg.catalog.routed_programs(view)?, exported_scratch);
    let mut package: serde_json::Value = serde_json::from_slice(&std::fs::read(&programs)?)?;
    let name = "draft_bf16_k12288_n6144";
    package["programs"].as_array_mut().unwrap().retain(|p| p["name"] != name);
    std::fs::write(&programs, serde_json::to_vec(&package)?)?;
    let request = LaunchRequest { purpose: Purpose::Serve, programs: &programs, sms: &[188], sparks: 4, decode_rows: 64,
        prefill_rows: 2752, waves: 1, context: 8192, sequences: 4,
        prefill: fitq_prefill::Request::Auto, decode: fitq_decode::Request::AUTO };
    let launch = Launch::open(view, Arc::new(pkg.catalog.clone()), &request)?;
    assert!(!launch.program_set().names.iter().any(|p| p == name));
    assert!(launch.program_set_with_mtp().err().unwrap().to_string().contains(name));
    Ok(())
}
