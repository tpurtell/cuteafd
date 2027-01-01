//! The drafter in the plan: its taps, its owners by name on its home card, and what it takes from the experts.
use super::*;
use crate::families::ling33::{
    admission::{self, DraftFacts},
    cache::{owned_mla_layers, CacheLayout, KdaState, MlaOwners, StateLayout},
    catalog::Catalog,
    launch::{Launch, LaunchRequest},
    placement::{Admitted, Ling33Inputs},
    programs::Purpose,
    testing::{dense_code_4bpw, expert_code_2bpw, expert_code_4bpw, fixture, full_dense_ladder_code, official_config,
        write_official_planner_inputs, write_planner_inputs},
};
use cuteafd_loader_placement::placement::planner::{Location, Refusal};
use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
use cuteafd_loader_placement::plan::testing::{t, write_safetensors};
use cuteafd_loader_placement::plan::{fitq_decode, fitq_prefill, Checkpoint};
use cuteafd_loader_plan::plan::{testing::SimulatedHost, MediaMode};
use std::sync::Arc;

const SLOTS: usize = 16;
const RING: usize = 2112;

/// A snapshot with the drafter's config and a file that has its header and no data.
fn drafter_snapshot(dir: &Path) -> PathBuf {
    let snapshot = dir.join("drafter");
    std::fs::create_dir_all(&snapshot).unwrap();
    let raw = fixture("Ling-3.3-flash-dspark @");
    std::fs::write(snapshot.join("config.json"), serde_json::to_vec(&raw).unwrap()).unwrap();
    let config = Ling33DsparkConfig::from_hf(&raw).unwrap();
    write_safetensors(&snapshot.join(WEIGHTS), &config.checkpoint_tensors().iter().map(|(name, dtype, shape)|
        t(name.clone(), if *dtype == cuteafd_core::DType::F32 { "F32" } else { "BF16" }, shape)).collect::<Vec<_>>());
    snapshot
}

#[test]
fn the_withdrawn_revision_is_refused_by_name() {
    let dir = tempfile::tempdir().unwrap();
    let withdrawn = dir.path().join(WITHDRAWN_REVISION);
    std::fs::rename(drafter_snapshot(dir.path()), &withdrawn).unwrap();
    let request = DraftRequest { snapshot: &withdrawn, home: DraftHome::Gpu0, context_slots: SLOTS, sequences: SLOTS,
        kv_cache: MlaKvLayout::Fp8, context: 4096, sms: 188 };
    let error = format!("{:#}", Ling33Drafter::open(&Ling33Config::from_hf(&official_config()).unwrap(), &request).err().unwrap());
    assert!(error.contains(WITHDRAWN_REVISION) && error.contains(REVISION), "{error}");
}

struct Case {
    dir: tempfile::TempDir,
    programs: PathBuf,
    drafter: PathBuf,
    view: CheckpointView,
    catalog: Arc<Catalog>,
    checkpoint: Checkpoint,
}

impl Case {
    fn new(two_bit: bool) -> Self {
        Self::of(|dir| if two_bit { write_planner_inputs(dir, full_dense_ladder_code, expert_code_2bpw) }
            else { write_planner_inputs(dir, dense_code_4bpw, expert_code_4bpw) })
    }

    /// The checkpoint that `write` puts into a folder, with the programs it names.
    fn of(write: impl FnOnce(&Path) -> PathBuf) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let programs = write(dir.path());
        let drafter = drafter_snapshot(dir.path());
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let catalog = Arc::new(Catalog::open(&view).unwrap());
        let checkpoint = Checkpoint::open(dir.path()).unwrap();
        let case = Self { dir, programs, drafter, view, catalog, checkpoint };
        // A build lists the drafter's programs for every ring format, each once: nine of them are the same for all.
        case.edit_programs(|list| for rings in [MlaKvLayout::Fp8, MlaKvLayout::Bf16, MlaKvLayout::I8] {
            for entry in cuteafd_ffi::ling33_draft::manifest_entries(rings, 4096).unwrap() {
                if !list.iter().any(|listed| listed["name"] == entry["name"]) { list.push(entry); }
            }
        });
        case
    }

    fn edit_programs(&self, edit: impl FnOnce(&mut Vec<serde_json::Value>)) {
        let mut list: serde_json::Value = serde_json::from_slice(&std::fs::read(&self.programs).unwrap()).unwrap();
        edit(list["programs"].as_array_mut().unwrap());
        std::fs::write(&self.programs, serde_json::to_vec(&list).unwrap()).unwrap();
    }

    fn inputs(&self, gpus: usize, sparks: usize, draft: Option<MlaKvLayout>) -> anyhow::Result<(Launch, Ling33Inputs)> {
        self.inputs_with(gpus, sparks, draft, 0, SLOTS)
    }

    /// As [`Self::inputs`], for a launch that keeps `marks` snapshots on the cards and serves `requests` at once.
    fn inputs_with(&self, gpus: usize, sparks: usize, draft: Option<MlaKvLayout>, marks: u64, requests: usize) -> anyhow::Result<(Launch, Ling33Inputs)> {
        let sms = vec![188u32; gpus];
        let launch = Launch::open(&self.view, Arc::clone(&self.catalog), &LaunchRequest { purpose: Purpose::Plan,
            programs: &self.programs, sms: &sms, sparks, drafts: draft.is_some(), kv_cache: MlaKvLayout::Fp8, kda_state: KdaState::F32,
            decode_rows: 64, prefill_rows: 4096, waves: 1, context: 262_144, sequences: requests,
            prefill: fitq_prefill::Request::Auto, decode: fitq_decode::Request::AUTO })?;
        let host = SimulatedHost::raptor();
        let inputs = admission::gather(&admission::FactsRequest { checkpoint: &self.checkpoint,
            launch: &launch, cards: admission::Cards::Planned(vec![96 << 30; gpus]), sparks: vec![115 << 30; sparks],
            explicit_context: false, pool_tokens: None, target_pool_tokens: Some(2_097_152), vision: MediaMode::Off,
            vision_replicas: 1, media_cache_bytes: None, host: host.host_ram, host_cache_bytes: Some(0), prefix_entries: marks,
            prefix_mark_budget: 0, prefix_slots: (marks > 0).then_some(marks), prefix_min_tokens: None, replies: Default::default(), decode_graphs: true,
            expert_usage: false, resident_weight_limit: None,
            draft: draft.map(|kv_cache| DraftFacts { snapshot: &self.drafter, kv_cache, sms: &sms, programs: &self.programs }),
            kv_tier: Default::default() })?;
        Ok((launch, inputs))
    }

    fn admitted(&self, gpus: usize, sparks: usize, draft: Option<MlaKvLayout>) -> anyhow::Result<(Ling33Inputs, Admitted)> {
        let (launch, inputs) = self.inputs(gpus, sparks, draft)?;
        let admitted = admission::admit(&launch, &inputs, Default::default(), Default::default())?;
        Ok((inputs, admitted))
    }
}

fn on(admitted: &Admitted, location: Location, prefix: &str) -> Vec<(String, u64)> {
    admitted.solved.facts.allocations.iter().filter(|a| a.location == location && a.view.is_none() && a.id.starts_with(prefix))
        .map(|a| (a.id.clone(), a.bytes)).collect()
}

#[test]
fn the_taps_are_the_boundaries_behind_the_layers_the_drafter_names() {
    let target = Ling33Config::from_hf(&official_config()).unwrap();
    let drafter = Ling33DsparkConfig::from_hf(&fixture("Ling-3.3-flash-dspark @")).unwrap();
    assert_eq!(drafter.taps, [55, 63, 71]);
    let taps = DraftTaps::new(&target, &drafter).unwrap();
    // The stream after layers 55, 63 and 71: before layers 56 and 64, and after the last add, before the final norm.
    assert_eq!(taps.boundaries(), [56, 64, 72]);
    assert_eq!((taps.at(56), taps.at(64), taps.at(72)), (Some(55), Some(63), Some(71)));
    assert_eq!((taps.at(55), taps.at(63), taps.at(71), taps.at(73)), (None, None, None, None));
    // A drafter of another target.
    for change in [|d: &mut Ling33DsparkConfig| d.taps = vec![55, 63, 72], |d: &mut Ling33DsparkConfig| d.taps = vec![63, 55, 71],
        |d: &mut Ling33DsparkConfig| d.taps.clear()] {
        let mut other = drafter.clone();
        change(&mut other);
        assert!(DraftTaps::new(&target, &other).is_err(), "{:?}", other.taps);
    }
    for change in [|d: &mut Ling33DsparkConfig| d.hidden = 2048, |d: &mut Ling33DsparkConfig| d.vocab_size += 1,
        |d: &mut Ling33DsparkConfig| d.num_target_layers = 71, |d: &mut Ling33DsparkConfig| d.mask_token_id = 157_184] {
        let mut other = drafter.clone();
        change(&mut other);
        assert!(Ling33Drafter::check_target(&target, &other).is_err());
    }
    assert_eq!((DraftHome::of(1), DraftHome::of(2)), (DraftHome::Gpu0, DraftHome::Gpu1));
}

#[test]
fn the_plan_has_the_drafter_whole_on_its_home_card_before_the_experts() {
    let case = Case::new(false);
    for (gpus, home) in [(1usize, 0u8), (2, 1)] {
        let (without_inputs, without) = case.admitted(gpus, 4, None).unwrap();
        let (inputs, with) = case.admitted(gpus, 4, Some(MlaKvLayout::Fp8)).unwrap();
        assert!(without_inputs.draft.is_none());
        let draft = inputs.draft.as_ref().unwrap();
        let (drafter, layout) = (&draft.drafter, &draft.drafter.layout);
        assert_eq!((drafter.home.gpu(), drafter.taps.boundaries(), drafter.capacity.context_slots), (home, &[56usize, 64, 72][..], SLOTS));
        let card = Location::coordinator(home);

        // The arena of its weights: the checkpoint's bytes, on the home card and nowhere else.
        let arena = format!("ling33/draft/{home}");
        assert_eq!(on(&with, card, "ling33/draft/"), [(arena.clone(), draft.arena.bytes() as u64)]);
        assert!(draft.arena.payload_bytes() == 12_857_202_944 && draft.arena.bytes() >= draft.arena.payload_bytes());
        assert!(with.solved.facts.allocations.iter().all(|a| !a.id.starts_with("ling33/draft/") || a.location == card));
        // Every other device owner of the layout under its name with its bytes, and nothing else of the drafter's.
        let mut expected = layout.owners().iter().filter(|o| !o.on_use && !layout.is_immutable_buffer(&o.id)
            && o.domain == cuteafd_loader_plan::formats::dflash::MlaDraftDomain::Device)
            .map(|o| (format!("ling33.draft.{}", o.id), o.bytes as u64)).collect::<Vec<_>>();
        let mut device = on(&with, card, "ling33.draft.").into_iter().filter(|(id, _)| !id.starts_with("ling33.draft.bridge."))
            .collect::<Vec<_>>();
        expected.sort();
        device.sort();
        assert_eq!(device, expected);
        // The rings: three layers of a window, a block and the rest of a page for each request, in FP8 records.
        for layer in 0..3 {
            let ring = device.iter().find(|(id, _)| *id == format!("ling33.draft.layer.{layer}.cache")).unwrap().1;
            assert_eq!(ring, (SLOTS * RING * 656) as u64);
        }
        // Pinned: the ordered uploads, the landing, the upload bank, and the mount's staging while it loads.
        let pinned = on(&with, Location::PINNED, "ling33.draft.");
        for (id, bytes) in [("ling33.draft.host.sync_h2d", 32u64 << 20), ("ling33.draft.load.mount", 32 << 20),
            ("ling33.draft.host.landing", (SLOTS * 5 * 8) as u64), ("ling33.draft.host.ordered.context_positions", 2048 * 3 * 8)] {
            assert!(pinned.contains(&(id.to_owned(), bytes)), "{id}: {pinned:?}");
        }
        assert!(pinned.iter().all(|(id, _)| !id.ends_with("ordered.taps") && !id.ends_with("ordered.h")));
        // The bridge of a drafter on the second card, on both; none on one card.
        let bridge = |gpu: u8| on(&with, Location::coordinator(gpu), "ling33.draft.bridge.").into_iter().map(|(id, _)| id)
            .filter(|id| !id.contains(".exchange.")).collect::<Vec<_>>();
        if gpus == 1 {
            assert!(drafter.bridge.is_empty() && bridge(0).is_empty());
            assert!(on(&with, Location::coordinator(0), "ling33.draft.").len() == expected.len());
        } else {
            let mut staging = bridge(0);
            staging.sort();
            assert_eq!(staging, ["ling33.draft.bridge.head_workspace", "ling33.draft.bridge.hidden", "ling33.draft.bridge.ids",
                "ling33.draft.bridge.input", "ling33.draft.bridge.logits", "ling33.draft.bridge.taps"]);
            assert!(bridge(1).is_empty());
            for gpu in 0..2u8 {
                assert!(on(&with, Location::coordinator(gpu), &format!("ling33.draft.bridge.exchange.{gpu}.")).len() >= 6);
            }
            // Nothing else of the drafter is on the first card.
            assert!(on(&with, Location::coordinator(0), "ling33.draft.").iter().all(|(id, _)| id.starts_with("ling33.draft.bridge.")));
        }
        // The drafter is counted before the experts are spread: the cards hold fewer expert layers, and the pool
        // keeps its 2 M tokens (what a whole layer leaves over goes to it).
        let (before, after) = (without.placement.onboard_layers, with.placement.onboard_layers);
        eprintln!("{gpus} card(s), 4 Sparks, 4 bpw: {before} expert layers on the cards without the drafter, {after} with; \
            pool {} and {} tokens", without.solved.pool_tokens, with.solved.pool_tokens);
        assert!(after < before, "{gpus} card(s): {after} layers with the drafter, {before} without");
        assert!(with.solved.pool_tokens >= 2_097_152 && without.solved.pool_tokens >= 2_097_152);
    }
}

/// The drafter is the default, so every example layout has room for it beside a KV pool of 2 M tokens (#1396), and so
/// has the original checkpoint on the layout it has run on and on one card with five Sparks.
#[test]
fn the_example_layouts_have_room_for_the_default_drafter() {
    macro_rules! example { ($name:literal) => { include_str!(concat!("../../../../../../../examples/configs/ling33-fitq2-", $name, ".config")) } }
    let layout = |config: &str| {
        let key = |name: &str| config.lines().find_map(|line| line.strip_prefix(name)).unwrap().to_owned();
        assert_eq!(key("SPECULATOR="), "auto");
        (key("RTX_GPUS=").parse::<usize>().unwrap(), key("SPARK_COUNT=").parse::<usize>().unwrap())
    };
    for (label, case, layouts) in [
        ("2 bpw", Case::new(true), [example!("2bpw-min"), example!("2bpw-max")].map(layout).to_vec()),
        ("4 bpw", Case::new(false), [example!("4bpw-min"), example!("4bpw-max")].map(layout).to_vec()),
        ("FP8", Case::of(write_official_planner_inputs), vec![(2, 4), (1, 5)]),
    ] {
        for (gpus, sparks) in layouts {
            let (_, admitted) = case.admitted(gpus, sparks, Some(MlaKvLayout::Fp8))
                .unwrap_or_else(|error| panic!("{label}, {gpus} RTX, {sparks} Sparks: {error:#}"));
            eprintln!("{label}, {gpus} RTX, {sparks} Sparks: {} expert layers on the cards, {} tokens",
                admitted.placement.onboard_layers, admitted.solved.pool_tokens);
            assert!(admitted.solved.pool_tokens >= 2_097_152, "{label}, {gpus} RTX, {sparks} Sparks");
        }
    }
}

/// The drafter is the default for every number of requests that is served, up to 64. All of them draft in one pass, which is what
/// its programs take (#1396).
#[test]
fn every_served_number_of_requests_has_a_plan_with_the_drafter() {
    use cuteafd_loader_plan::plan::{layout::LayoutOptions, ExpertPlacement, Family, PlanInput, PlanOptions};
    static FAMILIES: [&'static dyn Family; 1] = [&crate::plan::Ling33];
    std::thread::scope(|scope| {
        let handles: Vec<_> = [(true, 2, 0), (false, 1, 2)]
            .into_iter()
            .map(|(two_bit, cards, sparks)| {
                scope.spawn(move || {
                    let case = Case::new(two_bit);
                    let input = PlanInput::open_with_families(case.dir.path(), &FAMILIES).unwrap();
                    for requests in [1, 16, 32, 33, 64] {
                        let what = format!("{cards} RTX, {sparks} Sparks, {requests} requests");
                        let (_, inputs) = case
                            .inputs_with(cards, sparks, Some(MlaKvLayout::Fp8), 0, requests)
                            .unwrap_or_else(|error| panic!("{what}: {error:#}"));
                        let capacity = inputs.draft.unwrap().drafter.capacity;
                        assert_eq!(
                            (capacity.context_slots, capacity.max_batch_sequences),
                            (requests, requests),
                            "{what}"
                        );
                        // Larger cards than there are, so that only the drafter's own limits can refuse.
                        let report = input
                            .plan(&PlanOptions {
                                placement: ExpertPlacement::from_spark_ranks(sparks),
                                vision: MediaMode::Off,
                                layout: Some(LayoutOptions {
                                    host_memory: Some(SimulatedHost::raptor().host_ram),
                                    rtx_bytes: vec![128 << 30; cards],
                                    spark_bytes: 115 << 30,
                                    workspace_manifest: Some(case.programs.clone()),
                                    context_tokens: 262_144,
                                    concurrency: requests as u64,
                                    ling33_drafter_snapshot: Some(case.drafter.clone()),
                                    ..Default::default()
                                }),
                                ..Default::default()
                            })
                            .unwrap();
                        assert!(
                            report.fits,
                            "{what}: {}",
                            report.hints.iter().map(|hint| hint.what.as_str()).collect::<String>()
                        );
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    });
}

/// A launch with default settings and no decode graphs on two cards that a server measured (#40553).
fn measured(case: &Case, sparks: usize, drafts: bool, vision: MediaMode) -> (Ling33Inputs, Admitted) {
    let sms = [188u32; 2];
    let launch = Launch::open(&case.view, Arc::clone(&case.catalog), &LaunchRequest { purpose: Purpose::Plan,
        programs: &case.programs, sms: &sms, sparks, drafts, kv_cache: MlaKvLayout::Fp8, kda_state: KdaState::F32,
        decode_rows: 64, prefill_rows: 4096, waves: 1, context: 262_144, sequences: SLOTS,
        prefill: fitq_prefill::Request::Auto, decode: fitq_decode::Request::AUTO }).unwrap();
    let card = |physical, free| admission::MeasuredCard { physical, limit: physical, free, pending_code: ONE_HANDLE };
    let inputs = admission::gather(&admission::FactsRequest { checkpoint: &case.checkpoint,
        launch: &launch, cards: admission::Cards::Measured(vec![card(101_973_491_712, 101_275_926_528), card(101_970_345_984, 101_262_295_040)]),
        sparks: vec![115 << 30; sparks], explicit_context: false, pool_tokens: None, target_pool_tokens: Some(2_097_152), vision,
        vision_replicas: 1, media_cache_bytes: None, host: SimulatedHost::raptor().host_ram, host_cache_bytes: Some(0), prefix_entries: 0,
        prefix_mark_budget: 0, prefix_slots: None, prefix_min_tokens: None, replies: Default::default(), decode_graphs: false,
        expert_usage: false, resident_weight_limit: None,
        draft: drafts.then(|| DraftFacts { snapshot: &case.drafter, kv_cache: MlaKvLayout::Fp8, sms: &sms, programs: &case.programs }), kv_tier: Default::default() }).unwrap();
    let admitted = admission::admit(&launch, &inputs, Default::default(), Default::default()).unwrap();
    (inputs, admitted)
}

/// A cuBLAS handle and what its library takes once on the card, in the code of every card.
const ONE_HANDLE: u64 = 71_303_168;

/// What the plan charges on card `gpu` under names with `part`.
fn allowed(admitted: &Admitted, gpu: u8, part: &str) -> u64 {
    admitted.solved.facts.allowances.iter().filter(|a| a.location == Location::coordinator(gpu) && a.source.contains(part)).map(|a| a.bytes).sum()
}

/// The drafter makes a cuBLAS handle on the first card and the tower one on its own, each for its thread. A plan has one for
/// every card, and a second only where both are (#1396).
#[test]
fn a_card_with_the_drafters_and_the_towers_blas_handle_is_charged_for_both() {
    use cuteafd_loader_plan::plan::encoder::EncoderKind::{Rtx, Spark};
    let case = Case::new(true);
    for (sparks, drafts, vision, home, handles) in [
        (0, true, MediaMode::Auto, Some(Rtx { gpu: 0 }), [2, 1]),
        (0, true, MediaMode::Off, None, [1, 1]),
        (0, false, MediaMode::Auto, Some(Rtx { gpu: 1 }), [1, 1]),
        (2, true, MediaMode::Auto, Some(Spark { rank: 0 }), [1, 1]),
    ] {
        let what = format!("{sparks} Sparks, drafter {drafts}, vision {vision:?}");
        let (inputs, admitted) = measured(&case, sparks, drafts, vision);
        assert_eq!(inputs.vision.as_ref().and_then(|tower| tower.admitted(&admitted.solved)).map(|tower| tower.kind), home, "{what}");
        let charged = [0, 1].map(|gpu| {
            assert_eq!(allowed(&admitted, gpu, "program code"), ONE_HANDLE, "{what}: card {gpu}");
            let more = allowed(&admitted, gpu, "cublas-handle");
            assert_eq!(more % (64 << 20), 0, "{what}: card {gpu}");
            1 + more / (64 << 20)
        });
        assert_eq!(charged, handles, "{what}");

        // The drafter takes no handle for an encoded head.
        let mut encoded = inputs.clone();
        encoded.dense.cards[0].head_scratch = encoded.dense.cards[0].scratch.clone();
        let admitted = encoded.admit(encoded.request(Default::default(), Default::default())).unwrap();
        assert_eq!(allowed(&admitted, 0, "cublas-handle"), 0, "{what}, encoded head");
    }
}

/// Placing Ling-3.3's vision tower on a Spark charges SM121 cuBLAS (`64.38 + 151.32 = 215.70 MiB`)
/// and `Sm121Arena` driver page tables for its weights and scratch on that Spark rank only (#1610).
#[test]
fn spark_vision_charges_sm121_blas_and_driver_page_tables_only_on_the_selected_rank() {
    use cuteafd_core::memory_layout::DriverPageTableModel;
    use cuteafd_loader_placement::placement::planner::{Device, Domain, Location, Phase, PhaseOrder};
    use cuteafd_loader_plan::plan::encoder::EncoderKind;

    let case = Case::new(true);
    let (inputs, admitted) = measured(&case, 2, true, MediaMode::Auto);
    let tower = inputs.vision.as_ref().expect("vision planned");
    assert_eq!(tower.admitted(&admitted.solved).map(|home| home.kind), Some(EncoderKind::Spark { rank: 0 }));

    let spark0 = Location { device: Device::Spark(0), domain: Domain::Managed };
    let spark1 = Location { device: Device::Spark(1), domain: Domain::Managed };
    let blas_ready = |loc: Location| -> u64 {
        admitted.solved.facts.allowances.iter()
            .filter(|a| a.location == loc
                && a.lifetime.contains(Phase::Ready, PhaseOrder::TARGET_THEN_DRAFT)
                && (a.source.starts_with("cuBLAS handles:") || a.source.starts_with("cuBLAS first use")))
            .map(|a| a.bytes)
            .sum()
    };
    assert_eq!(blas_ready(spark0), 67_508_224 + 158_674_944);
    assert_eq!(blas_ready(spark1), 0);

    let vision_dpt = |loc: Location| -> u64 {
        admitted.solved.facts.driver_page_tables.iter()
            .filter(|row| row.location == loc
                && row.model == DriverPageTableModel::Sm121Arena
                && row.backing.starts_with(tower.weights.id()))
            .map(|row| row.model.bytes(row.mapped_bytes))
            .sum()
    };
    let expected_dpt = DriverPageTableModel::Sm121Arena.bytes(tower.weights.bytes() as u64)
        + DriverPageTableModel::Sm121Arena.bytes(tower.scratch.bytes() as u64);
    assert_eq!(vision_dpt(spark0), expected_dpt);
    assert_eq!(vision_dpt(spark1), 0);

    // With vision off, neither Spark receives SM121 cuBLAS or vision page tables.
    let (_, off) = measured(&case, 2, true, MediaMode::Off);
    assert!(!off.solved.facts.allowances.iter().any(|a| a.location == spark0
        && (a.source.starts_with("cuBLAS handles:") || a.source.starts_with("cuBLAS first use"))));
    assert!(!off.solved.facts.driver_page_tables.iter().any(|row| row.backing.starts_with(tower.weights.id())));
}

/// The Ready check of the server, with what the first card of start #39619 used: the drafter and the tower are both there. That
/// start had decode graphs, whose unused reserve hid what the plan had not charged; here the graphs are off.
#[test]
fn the_ready_check_accepts_what_a_card_with_the_drafter_and_the_tower_was_measured_to_use() {
    use cuteafd_loader_placement::placement::planner::{reconcile_usage, Phase};
    let (observed, owned, opaque) = (91_569_258_496u64, 90_418_354_040u64, 1_467_590_796u64);
    let (graph_reserve, graph_arena) = (603_979_776u64, 222_298_112u64);
    // Of that start's charge, only one handle and 20 MiB for the driver are left out: this is what they really took.
    let took = (observed - graph_arena) - (owned + opaque - graph_reserve - ONE_HANDLE - (20 << 20));
    assert_eq!(took >> 20, 149);

    let (_, admitted) = measured(&Case::new(true), 0, true, MediaMode::Auto);
    let ready = admitted.solved.phases.iter().find(|row| row.budget == "rtx0" && row.phase == Phase::Ready).unwrap();
    let charged = ["program code", "driver-after-sample", "cublas-handle"].map(|part| allowed(&admitted, 0, part)).iter().sum::<u64>();
    let used = ready.owned + ready.opaque - charged + took;
    reconcile_usage(&admitted.solved, "rtx0", Phase::Ready, used)
        .unwrap_or_else(|error| panic!("{} MiB charged for {} MiB: {error}", charged >> 20, took >> 20));
}

/// The drafter is the default, so a plan that only lacks its memory says how to start without it (#1396). One that doesn't
/// fit without it either doesn't promise that.
#[test]
fn a_plan_that_lacks_only_the_drafters_memory_names_the_way_out() {
    use cuteafd_loader_plan::plan::{layout::LayoutOptions, ExpertPlacement, Family, PlanInput, PlanOptions};
    static FAMILIES: [&'static dyn Family; 1] = [&crate::plan::Ling33];
    const WAY_OUT: &str = "It fits without the drafter: SPECULATOR=off serves without it.";
    let host = SimulatedHost::raptor();
    let check = |case: &Case, input: &PlanInput, cards: usize, sparks: usize| {
        let refused = |gib: u64, drafts: bool| {
            let (card, spark) = if sparks == 0 { (gib, 0) } else { (96, gib) };
            let report = input.plan(&PlanOptions { placement: ExpertPlacement::from_spark_ranks(sparks), vision: MediaMode::Off,
                layout: Some(LayoutOptions { host_memory: Some(host.host_ram), rtx_bytes: vec![card << 30; cards], spark_bytes: spark << 30,
                    workspace_manifest: Some(case.programs.clone()), context_tokens: 262_144, concurrency: SLOTS as u64,
                    ling33_drafter_snapshot: drafts.then(|| case.drafter.clone()), ..Default::default() }), ..Default::default() }).unwrap();
            (!report.fits).then(|| report.hints.iter().map(|hint| format!("{} {}", hint.what, hint.how)).collect::<String>())
        };
        let what = format!("{cards} RTX, {sparks} Sparks");
        let (mut small, mut enough) = (64, 112);
        if refused(small, false).is_none() { small = 40; }
        if refused(enough, true).is_some() { enough = 128; }
        assert!(refused(small, false).is_some() && refused(enough, true).is_none(), "{what}");
        while enough - small > 1 {
            let gib = (small + enough) / 2;
            if refused(gib, false).is_some() { small = gib } else { enough = gib }
        }
        let said = refused(enough, true).expect("the drafter takes memory of a card");
        assert!(said.contains("lacks") && said.contains(WAY_OUT), "{what}, {enough} GiB: {said}");
        let said = refused(small, true).unwrap();
        assert!(said.contains("lacks") && !said.contains("SPECULATOR"), "{what}, {small} GiB: {said}");
    };
    // Build the 2-bit and 4-bit packages once (reusing 4-bit across 1x2 and 2x2) and run the 3 cases concurrently.
    let (case_2, case_4) = std::thread::scope(|scope| {
        let t2 = scope.spawn(|| {
            let c = Case::new(true);
            let i = PlanInput::open_with_families(c.dir.path(), &FAMILIES).unwrap();
            (c, i)
        });
        let c4 = Case::new(false);
        let i4 = PlanInput::open_with_families(c4.dir.path(), &FAMILIES).unwrap();
        (t2.join().unwrap(), (c4, i4))
    });
    // Two cards alone have the MLA layers elsewhere without the drafter, so there it is the cards that are too small.
    std::thread::scope(|scope| {
        let h1 = scope.spawn(|| check(&case_2.0, &case_2.1, 2, 0));
        let h2 = scope.spawn(|| check(&case_4.0, &case_4.1, 1, 2));
        check(&case_4.0, &case_4.1, 2, 2);
        h1.join().unwrap();
        h2.join().unwrap();
    });
}

#[test]
fn every_ring_format_is_planned_and_the_targets_format_is_not_the_rings() {
    let case = Case::new(false);
    let mut rings = Vec::new();
    for format in [MlaKvLayout::Bf16, MlaKvLayout::Fp8, MlaKvLayout::I8] {
        let (_, inputs) = case.inputs(1, 4, Some(format)).unwrap();
        let draft = inputs.draft.unwrap();
        assert_eq!((draft.drafter.kv_cache, draft.drafter.layout.cache_format(), inputs.kv_cache), (format, format, MlaKvLayout::Fp8));
        rings.push(draft.drafter.layout.paged_cache().window_bytes);
        assert_eq!(draft.drafter.mark_bytes().unwrap(), 16 + 3 * RING * format.record_bytes());
    }
    assert_eq!(rings, [1152u64, 656, 672].map(|record| (3 * SLOTS * RING) as u64 * record));
    // What the ring's programs do not take.
    for format in [MlaKvLayout::I4m, MlaKvLayout::I8RopeI8, MlaKvLayout::I4] {
        assert!(case.inputs(1, 4, Some(format)).is_err(), "{format:?}");
    }
}

/// Only a drafter on the second of two cards without Sparks changes who has which MLA layer. The plan's states, cache,
/// weights and modes are then all those of the seven layers on the first card and the two on the second.
#[test]
fn the_drafter_leaves_its_card_two_of_the_nine_mla_layers_without_sparks() -> anyhow::Result<()> {
    let turns = [vec![7, 23, 39, 55, 71], vec![15, 31, 47, 63]];
    let most = [vec![7, 23, 31, 39, 55, 63, 71], vec![15, 47]];
    let case = Case::new(true);
    let mut pools = Vec::new();
    for (gpus, sparks, draft) in [(2usize, 0usize, None), (2, 0, Some(MlaKvLayout::Fp8)), (2, 4, None), (2, 4, Some(MlaKvLayout::Fp8)),
        (1, 4, None), (1, 4, Some(MlaKvLayout::Fp8))] {
        let what = format!("{gpus} card(s), {sparks} Sparks, drafter {}", draft.is_some());
        let (launch, mut inputs) = case.inputs(gpus, sparks, draft)?;
        let owners = if (gpus, sparks, draft.is_some()) == (2, 0, true) { MlaOwners::MostOnFirst } else { MlaOwners::ByTurns };
        assert_eq!((launch.shape.owners, inputs.shape.owners), (owners, owners), "{what}");
        let cfg = &inputs.cfg;
        for gpu in 0..gpus {
            let layers = match (gpus, owners) {
                (1, _) => cfg.mla_layers(),
                (_, MlaOwners::ByTurns) => turns[gpu].clone(),
                (_, MlaOwners::MostOnFirst) => most[gpu].clone(),
            };
            assert_eq!(owned_mla_layers(cfg, gpu, gpus, owners), layers, "{what}");
            assert_eq!((&inputs.cache(gpu, 64)?.owned_layers, &inputs.states[gpu].owned_mla_layers), (&layers, &layers), "{what}");
            // What the engine lays out for this launch.
            assert_eq!(inputs.cache(gpu, 64)?, CacheLayout::new(cfg, gpus, launch.shape.owners, gpu, launch.kv_cache, 64, SLOTS)?);
            let live = StateLayout { marks: inputs.states[gpu].marks, ..launch.state_layout(gpu, SLOTS, 0)? };
            assert_eq!(inputs.states[gpu], live, "{what}");
            let modes = crate::families::ling33::placement::layer_modes(cfg, gpus, owners);
            for layer in cfg.mla_layers() {
                let name = format!("model.layers.{layer}.attention.w_kc_t");
                assert_eq!(launch.dense.cards[gpu].arena.view(&name).is_some(), layers.contains(&layer), "{what}: {name} on card {gpu}");
                if gpus == 2 {
                    let here = matches!(modes[layer], cuteafd_loader_placement::placement::LayerMode::Whole { gpu: g, .. } if usize::from(g) == gpu);
                    assert_eq!(here, layers.contains(&layer), "{what}: layer {layer}");
                }
            }
        }
        if (gpus, sparks) == (2, 0) {
            let admitted = admission::admit(&launch, &inputs, Default::default(), Default::default())?;
            pools.push(admitted.solved.pool_tokens);
        }
        // Owners that are not the launch's are refused, whichever way round.
        if gpus == 2 {
            inputs.shape.owners = if owners == MlaOwners::ByTurns { MlaOwners::MostOnFirst } else { MlaOwners::ByTurns };
            let error = admission::admit(&launch, &inputs, Default::default(), Default::default()).err().expect("other owners than the launch's");
            assert!(format!("{error:#}").contains("the MLA layers are not on the cards"), "{what}: {error:#}");
        }
    }
    eprintln!("2 cards, no Sparks, 2 bpw: pool {pools:?} tokens without and with the drafter");
    Ok(())
}

#[test]
fn without_sparks_the_plan_says_what_the_drafter_displaces() {
    let case = Case::new(true);
    for gpus in [1usize, 2] {
        let without = case.admitted(gpus, 0, None).map(|(_, admitted)| admitted.placement.onboard_layers);
        let with = case.admitted(gpus, 0, Some(MlaKvLayout::Fp8)).map(|(_, admitted)| (admitted.placement.onboard_layers,
            admitted.solved.pool_tokens));
        eprintln!("{gpus} card(s), no Sparks, 2 bpw: without the drafter {without:?}; with it {with:?}");
        // All 68 layers stay on the cards or the start is refused by name; no layer is left out quietly.
        match with {
            Ok((layers, _)) => assert_eq!(layers, 68),
            Err(error) => assert!(error.downcast_ref::<Refusal>().is_some() || format!("{error:#}").contains("memory"), "{error:#}"),
        }
    }
}

/// The drafter's thirteen programs are code of its home card, and of no card in a launch that does not draft: in the
/// set a start loads before it measures, and in what the plan allows the card for code.
#[test]
fn the_drafters_programs_are_code_of_its_home_card_alone() -> anyhow::Result<()> {
    let case = Case::new(false);
    for gpus in [1, 2] {
        let (launch, plain) = case.inputs(gpus, 4, None)?;
        let base = launch.program_set();
        for rings in [MlaKvLayout::Fp8, MlaKvLayout::I8] {
            let drafter = cuteafd_ffi::ling33_draft::names(rings)?;
            let (_, drafting) = case.inputs(gpus, 4, Some(rings))?;
            for gpu in 0..gpus {
                let (set, home) = (launch.program_set_on(gpu, Some(rings))?, gpu == gpus - 1);
                assert_eq!(launch.program_set_on(gpu, None)?, base, "{gpus} cards, card {gpu}: a launch that does not draft");
                let more = set.names.iter().filter(|name| !base.names.contains(name)).cloned().collect::<Vec<_>>();
                assert_eq!(more, if home { drafter.to_vec() } else { Vec::new() }, "{gpus} cards, card {gpu}, rings {rings}");
                assert_eq!(set.names.len(), base.names.len() + more.len());
                assert_eq!(drafting.code[gpu] - plain.code[gpu], set.module_bytes() - base.module_bytes(), "{gpus} cards, card {gpu}: the plan's code");
            }
        }
    }
    Ok(())
}

/// A list that lacks one of the programs that the chosen rings select ends the plan, by that program's name: the load
/// of the drafter would find it missing only when the whole target is on the cards. The programs of other rings
/// are not asked for.
#[test]
fn a_plan_names_a_selected_program_that_the_list_lacks() -> anyhow::Result<()> {
    let case = Case::new(false);
    let lost = "ling33_dspark_attn_h64_i8_m64";
    case.edit_programs(|list| list.retain(|entry| entry["name"] != lost));
    for gpus in [1, 2] {
        assert!(case.inputs(gpus, 4, None).is_ok() && case.inputs(gpus, 4, Some(MlaKvLayout::Fp8)).is_ok(), "{gpus} cards");
        let error = case.inputs(gpus, 4, Some(MlaKvLayout::I8)).err().expect("a plan with i8 rings and no i8 attention");
        assert!(format!("{error:#}").contains(&format!("no {lost}")), "{error:#}");
    }
    // An entry that is there and is not the export the engine binds is refused as well.
    case.edit_programs(|list| {
        let fuse = list.iter_mut().find(|entry| entry["name"] == "ling33_dspark_target_fuse_m64").unwrap();
        fuse["capacity_rows"] = 32.into();
    });
    let error = case.inputs(1, 4, Some(MlaKvLayout::Fp8)).err().expect("a plan with another target fuse");
    assert!(format!("{error:#}").contains("ling33_dspark_target_fuse_m64"), "{error:#}");
    Ok(())
}

/// While the drafter loads, the plan has the bank of its mounted reader, or, for a pushed snapshot, what its push
/// takes in main memory in place of that. The library's upload bank is as large as the largest upload of that way.
#[test]
fn the_plan_has_the_staging_of_a_mounted_or_a_pushed_drafter() -> anyhow::Result<()> {
    use cuteafd_loader_placement::placement::planner::{Lifetime, Phase};
    let case = Case::new(false);
    let only = Lifetime { first: Phase::DraftLoad, last: Phase::DraftLoad };
    for gpus in [1, 2] {
        let (launch, mut inputs) = case.inputs(gpus, 4, Some(MlaKvLayout::Fp8))?;
        let layout = inputs.draft.as_ref().unwrap().drafter.layout.clone();
        // The staging while it loads, and the library's upload bank that stays behind.
        let mut loads = |push: Option<u64>| -> anyhow::Result<_> {
            inputs.draft.as_mut().unwrap().push = push;
            let admitted = admission::admit(&launch, &inputs, Default::default(), Default::default())?;
            let bank = on(&admitted, Location::PINNED, "ling33.draft.host.sync_h2d");
            Ok((admitted.solved.facts.allocations.iter().filter(|a| a.id.starts_with("ling33.draft.load."))
                .map(|a| (a.id.clone(), a.location, a.bytes, a.lifetime)).collect::<Vec<_>>(), bank[0].1))
        };
        let (mounted, bank) = loads(None)?;
        assert!(matches!(&mounted[..], [(id, Location::PINNED, bytes, lifetime)] if id == "ling33.draft.load.mount" && *bytes > 0 && *lifetime == only), "{mounted:?}");
        assert_eq!(bank, 32 << 20, "the bank of a mounted load is its largest window");
        // A push uploads only the rotary table through the bank: 32 frequencies, not a window of the mount.
        assert_eq!(loads(Some(777 << 20))?, (vec![("ling33.draft.load.push".to_owned(), Location::PINNED, 777 << 20, only)], 128), "{gpus} cards");
        assert_eq!((layout.ling33_upload_bytes(false)?, layout.ling33_upload_bytes(true)?), (32 << 20, 128));
    }
    Ok(())
}

/// A snapshot keeps its request's rings. With marks the plan has the drafter's part of each of them on its home
/// card, a header and one request's rings, and the pinned header that is on its way; a mark in main memory is as
/// much longer. Without a drafter or without marks it has neither.
#[test]
fn the_plan_has_the_drafters_part_of_every_prefix_mark() -> anyhow::Result<()> {
    use crate::families::ling33::cache::host_cache_geometry;
    let (case, marks) = (Case::new(false), 6u64);
    let ours = |admitted: &Admitted| admitted.solved.facts.allocations.iter().filter(|a| a.id.contains("draft_mark"))
        .map(|a| (a.id.clone(), a.location, a.bytes)).collect::<Vec<_>>();
    for (gpus, home) in [(1usize, 0u8), (2, 1)] {
        for rings in [MlaKvLayout::Fp8, MlaKvLayout::Bf16, MlaKvLayout::I8] {
            let (launch, inputs) = case.inputs_with(gpus, 4, Some(rings), marks, SLOTS)?;
            let mark = 16 + (3 * RING * rings.record_bytes()) as u64;
            assert_eq!((inputs.mark_slots as u64, inputs.draft.as_ref().unwrap().drafter.mark_bytes()? as u64), (marks, mark));
            let admitted = admission::admit(&launch, &inputs, Default::default(), Default::default())?;
            assert_eq!(ours(&admitted), [(format!("ling33.r{home}.draft_marks"), Location::coordinator(home), marks * mark),
                ("ling33.host.draft_mark_header".to_owned(), Location::PINNED, 16)], "{gpus} cards, rings {rings}");
            let target = host_cache_geometry(&inputs.cfg, gpus, inputs.kv_cache, inputs.kda_state, 0)?;
            let both = host_cache_geometry(&inputs.cfg, gpus, inputs.kv_cache, inputs.kda_state, mark as usize)?;
            assert_eq!((both.mark_bytes - target.mark_bytes, both.page_bytes, both.draft_bytes), (mark, target.page_bytes, 0));
        }
        let (launch, inputs) = case.inputs_with(gpus, 4, None, marks, SLOTS)?;
        assert!(ours(&admission::admit(&launch, &inputs, Default::default(), Default::default())?).is_empty(), "marks without a drafter");
        assert!(ours(&case.admitted(gpus, 4, Some(MlaKvLayout::Fp8))?.1).is_empty(), "a drafter without marks");
    }
    Ok(())
}

/// `#1571`: verifies `routed::expert_swap_unqualified_warning` AND real `PlanInput::plan`
/// behavior across qualified (`1xRTX+2xSpark`; `on+dSpark` since `#1651` with the 2-bit package, since `#1659` with the
/// 4-bit one) and still-unqualified (`sparks != 2`, `gpus != 1`) cells.
#[test]
fn ling33_plan_expert_swap_warnings_match_1571_qualification_matrix() {
    use crate::families::ling33::routed::expert_swap_unqualified_warning;
    use cuteafd_core::expert_cache::ExpertSwapBoundary;
    use cuteafd_loader_plan::plan::{layout::LayoutOptions, ExpertPlacement, Family, PlanInput, PlanOptions};

    // 1) Pure helper matrix covering `gpus != 1`, `sparks != 2`, `off`, `static`, `on`, and `dspark`.
    for (mode, gpus, sparks, dspark) in [
        (ExpertSwapBoundary::Off, 1, 2, false),
        (ExpertSwapBoundary::Off, 1, 2, true),
        (ExpertSwapBoundary::Off, 1, 4, true),
        (ExpertSwapBoundary::Off, 2, 2, false),
        (ExpertSwapBoundary::Static, 1, 2, false),
        (ExpertSwapBoundary::Static, 1, 2, true),
        (ExpertSwapBoundary::On, 1, 2, false),
        (ExpertSwapBoundary::On, 1, 2, true),
    ] {
        assert!(
            expert_swap_unqualified_warning(mode, gpus, sparks, dspark).is_none(),
            "qualified/off cell ({mode}, gpus={gpus}, sparks={sparks}, dspark={dspark}) must emit no [UNQUALIFIED_WORK]"
        );
    }

    for (mode, gpus, sparks, dspark) in [
        (ExpertSwapBoundary::Static, 1, 1, false),
        (ExpertSwapBoundary::Static, 1, 3, false),
        (ExpertSwapBoundary::Static, 1, 3, true),
        (ExpertSwapBoundary::Static, 1, 4, false),
        (ExpertSwapBoundary::Static, 1, 4, true),
        (ExpertSwapBoundary::Static, 1, 8, false),
        (ExpertSwapBoundary::Static, 2, 2, false),
        (ExpertSwapBoundary::Static, 2, 2, true),
        (ExpertSwapBoundary::On, 1, 1, false),
        (ExpertSwapBoundary::On, 1, 3, false),
        (ExpertSwapBoundary::On, 1, 3, true),
        (ExpertSwapBoundary::On, 1, 4, false),
        (ExpertSwapBoundary::On, 1, 4, true),
        (ExpertSwapBoundary::On, 2, 2, false),
        (ExpertSwapBoundary::On, 2, 2, true),
    ] {
        let w = expert_swap_unqualified_warning(mode, gpus, sparks, dspark)
            .expect("unmeasured topology/combination must emit [UNQUALIFIED_WORK]");
        assert_eq!((w.area, w.family), ("expert_swap_boundary", "ling33"));
        assert_eq!(
            w.cell,
            format!("boundary={mode}/{gpus}xRTX+{sparks}xSpark{}", if dspark { "+dspark" } else { "" })
        );
        assert!(w.detail.contains("#1571") && w.detail.contains("#1651"), "{}", w.detail);
    }

    // 2) End-to-end `PlanInput::plan` with and without a real dSpark drafter snapshot on 2, 3, and 4 Sparks.
    static FAMILIES: [&'static dyn Family; 1] = [&crate::plan::Ling33];
    let (cases, inputs) = std::thread::scope(|scope| {
        let t1 = scope.spawn(|| {
            let c = Case::new(true);
            let i = PlanInput::open_with_families(c.dir.path(), &FAMILIES).unwrap();
            (c, i)
        });
        let c0 = Case::new(false);
        let i0 = PlanInput::open_with_families(c0.dir.path(), &FAMILIES).unwrap();
        let (c1, i1) = t1.join().unwrap();
        ([c0, c1], [i0, i1])
    });
    let run_with = |two_bit: bool, sparks: usize, mode: ExpertSwapBoundary, dspark: bool| {
        let case = &cases[usize::from(two_bit)];
        inputs[usize::from(two_bit)]
            .plan(&PlanOptions {
                placement: ExpertPlacement::from_spark_ranks(sparks),
                vision: MediaMode::Off,
                layout: Some(LayoutOptions {
                    host_memory: Some(SimulatedHost::raptor().host_ram),
                    rtx_bytes: vec![96 << 30],
                    spark_bytes: 120 << 30,
                    workspace_manifest: Some(case.programs.clone()),
                    context_tokens: 131_072,
                    pool_tokens: Some(262_144),
                    concurrency: 4,
                    expert_swap_boundary: mode,
                    ling33_drafter_snapshot: dspark.then(|| case.drafter.clone()),
                    ..Default::default()
                }),
                ..Default::default()
            })
            .unwrap()
    };

    // Run all 15 independent read-only plan cells across a small bounded worker pool.
    let plan_cells: Vec<(bool, usize, ExpertSwapBoundary, bool, bool)> = vec![
        // Qualified 1xRTX+2xSpark cells: 0 warnings!
        (false, 2, ExpertSwapBoundary::Off, false, false),
        (false, 2, ExpertSwapBoundary::Off, true, false),
        (false, 2, ExpertSwapBoundary::Static, false, false),
        (false, 2, ExpertSwapBoundary::Static, true, false),
        (false, 2, ExpertSwapBoundary::On, false, false),
        // 1xRTX+2xSpark `on + dSpark`: both packages have run.
        (true, 2, ExpertSwapBoundary::On, true, false),
        (false, 2, ExpertSwapBoundary::On, true, false),
        // Unmeasured Spark counts (`1x3` and `1x4`, with and without `dSpark`) emit `expert_swap_boundary`.
        (false, 3, ExpertSwapBoundary::Static, false, true),
        (false, 3, ExpertSwapBoundary::Static, true, true),
        (false, 3, ExpertSwapBoundary::On, false, true),
        (false, 3, ExpertSwapBoundary::On, true, true),
        (false, 4, ExpertSwapBoundary::Static, false, true),
        (false, 4, ExpertSwapBoundary::Static, true, true),
        (false, 4, ExpertSwapBoundary::On, false, true),
        (false, 4, ExpertSwapBoundary::On, true, true),
    ];
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let next = &next;
                let plan_cells = &plan_cells;
                let run_with = &run_with;
                scope.spawn(move || loop {
                    let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&(two_bit, sparks, mode, dspark, expect_warning)) = plan_cells.get(idx) else {
                        break;
                    };
                    let rep = run_with(two_bit, sparks, mode, dspark);
                    assert!(rep.fits, "two_bit={two_bit} 1x{sparks} {mode} dspark={dspark}: {:?}", rep.hints);
                    if !expect_warning {
                        assert!(
                            rep.unqualified_work_warnings.is_empty(),
                            "qualified two_bit={two_bit} 1x{sparks} {mode} dspark={dspark} must emit 0 [UNQUALIFIED_WORK] warnings: {:?}",
                            rep.unqualified_work_warnings
                        );
                    } else {
                        let swap_warnings: Vec<_> = rep
                            .unqualified_work_warnings
                            .iter()
                            .filter(|w| w.area == "expert_swap_boundary")
                            .collect();
                        assert_eq!(
                            swap_warnings.len(),
                            1,
                            "1x{sparks} {mode} dspark={dspark} must emit 1 expert_swap_boundary warning: {:?}",
                            rep.unqualified_work_warnings
                        );
                        let w = swap_warnings[0];
                        assert_eq!(w.family, "ling33");
                        assert_eq!(
                            w.cell,
                            format!("boundary={mode}/1xRTX+{sparks}xSpark{}", if dspark { "+dspark" } else { "" })
                        );
                        assert!(w.detail.contains("#1571") && w.detail.contains("#1651"), "{}", w.detail);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    });
}
