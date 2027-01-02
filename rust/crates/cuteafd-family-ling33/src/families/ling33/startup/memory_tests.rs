//! The start of the official model up to its first request, on the CPU stand-in for the library: the plan of a real launch,
//! every buffer the engine, the experts and the host's side allocate for it, the first step with its forced route check, and
//! the comparison that a start makes. Nothing is computed and no weight is read; the sizes are those on real cards.
//!
//! What only a card shows is not here: the memory of the driver and of its contexts, the ring of a push, and how much is in
//! use once everything has run.
use super::{programs_dev_tests::{read, Build}, tests::Line, *};
use crate::families::ling33::{experts::tests::install_card_programs, owners::Owner, weights_push};
use crate::shared::{experts::exl3::fitq2::residency_for_fitq2_layer, memory::weight_arena::{ArenaLayout, ExpectedCoverage, LoadingArena, ReadyArena}, memory_report::ready, token_io::TokenSelector};
use clap::Parser;
use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
use cuteafd_loader_ling33::families::ling33::admission::MeasuredCard;
use cuteafd_loader_placement::{formats::fitq2::{rank_arena_layout, RoutedLayerStaging}, placement::{planner::{Allocation, CoordinatorDevices, Domain, Location, Phase}, ResidentWeights}, plan::checkpoint::CoreView, serving_capacity::WeightArenaLayout, V41Exl3Layer};
use rustix::fs::{setxattr, XattrFlags};
use std::{collections::BTreeSet, path::Path, sync::{Mutex, Weak}};

/// The drafter's weights are gigabytes of address space, so only one test at a time has them.
static MEMORY: Mutex<()> = Mutex::new(());

/// By card its bytes and those in use before the first weight: the first real start's (#1398, run 38276).
const MEASURED: [(u64, u64); 2] = [(101_973_491_712, 695_468_032), (101_970_345_984, 703_856_640)];
/// Program code that the first real start had not loaded by then.
const PENDING_CODE: u64 = 71_303_168;

/// What the stand-in counts on a card for loading the expert programs of its two packages. That is the driver's memory, which
/// the plan has among its allowances.
const LOADED_PROGRAMS: u64 = 2 * 4096;

/// A card's experts as a push leaves them, in the arena of the plan. Of what is in it, only the words are there that the
/// receiver writes itself: the cards read them back.
fn arrived<'a>(device: Device<'a>, layout: &WeightArenaLayout, layers: &[(usize, RoutedLayerStaging)]) -> Result<ReadyArena<'a>> {
    let arena = ArenaLayout::new([layout.bytes()], layout.bytes())?.with_weights(layout.clone())?;
    LoadingArena::new(device, arena, ExpectedCoverage::default(), ArenaTag::experts("experts/rtx-onboard"))?.done()?.initialize(|arena| {
        for (layer, plan) in layers {
            for buffer in residency_for_fitq2_layer(V41Exl3Layer::Backbone(*layer), plan)?.buffers {
                let words = buffer.initial_words.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>();
                if words.is_empty() { continue; }
                let name = format!("{}.{}", plan.layer_prefix, buffer.name);
                let start = layout.view(&name).with_context(|| format!("no {name}"))?.offset();
                let place = arena.buffer(start..start + words.len())?;
                // SAFETY: the stand-in's device memory is this process's, `place` is that long, and nothing else uses it yet.
                unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), place.ptr.cast::<u8>(), words.len()) };
            }
        }
        Ok(())
    })
}

fn copy(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let to = to.join(entry.file_name());
        if entry.file_type()?.is_dir() { copy(&entry.path(), &to)? } else { std::fs::copy(entry.path(), to)?; }
    }
    Ok(())
}

/// An immutable package together with its pre-opened [`CheckpointView`], shared read-only across
/// launches in the same test process so nextest runs do not rebuild/reparse 70k records per launch.
struct PreparedBuild {
    build: Build,
    view: CheckpointView,
}

impl PreparedBuild {
    fn open(build: Build) -> Result<Self> {
        let view = CheckpointView::select(build.dir.path(), CoreView::Original)?;
        Ok(Self { build, view })
    }
}

/// Starts the text-only launch that `flags` describe with every expert layer on `gpus` cards, and hands it to `run` where
/// [`with_runtime`] does, with the bytes that the cards have allocated since they were measured.
fn started(prepared: Arc<PreparedBuild>, gpus: usize, flags: &[&str], run: impl FnOnce(&EngineArgs, Runtime<'_, '_>, &dyn Fn(usize) -> Result<u64>) -> Result<()>) -> Result<()> {
    let build = &prepared.build;
    // The stand-in's expert programs are written beside the list of programs, so every launch has a copy of its own.
    let own = tempfile::tempdir()?;
    copy(build.programs.parent().context("no folder of programs")?, own.path())?;
    let programs = own.path().join(build.programs.file_name().context("no list of programs")?);
    let (snapshot, programs) = (build.dir.path().display().to_string(), programs.display().to_string());
    let mut line = vec!["ling33-golden", "--snapshot", &snapshot, "--native-lib", "/n.so", "--manifest", &programs, "--rtx-expert-layers", "all", "--vision", "off"];
    if gpus == 2 && !flags.contains(&"--split-device") { line.extend(["--split-device", "1"]); }
    let mut args = Line::try_parse_from(line.iter().chain(flags))?.args;
    args.check()?;
    if let Err(set) = cuteafd_core::set_expert_geometry(routed::GEOMETRY) { ensure!(set == routed::GEOMETRY, "geometry {set:?}"); }

    // One card has no room for the package; twice as large a one does.
    let measured = MEASURED.map(|(total, used)| (if gpus == 1 { 2 * total } else { total }, used));
    let fixture = Fixture::build_with_live_rows()?;
    let library = Arc::new(fixture.load()?);
    fixture.extent_only(&library)?;
    let ids = args.devices();
    for (&id, &(total, used)) in ids.iter().zip(&measured[..gpus]) {
        fixture.configure_memory_usage(&library, id, total as usize, used as usize)?;
    }
    fixture.configure_device_identity(&library, 188, 12, 0, "")?;
    fixture.configure_device_flags(&library, 0)?;
    fixture.peer_ordering_model(&library)?;
    fixture.immediate_copies(&library)?;
    if args.draft.is_some() {
        // The list of a launch with a drafter has the drafter's programs too.
        let mut list = read(&args.manifest)?;
        list["programs"].as_array_mut().context("programs")?.extend(cuteafd_ffi::ling33_draft::manifest_entries(args.draft_kv_cache, 4096)?);
        std::fs::write(&args.manifest, serde_json::to_vec(&list)?)?;
    }
    fixture.register_programs(&library, read(&args.manifest)?["programs"].as_array().context("programs")?)?;
    fixture.accept_program_launches(&library)?;
    let devices = ids.iter().map(|&id| Device { library: &library, id }).collect::<Vec<_>>();
    let programs = devices[0].run(|| library.programs()?.with_manifest_for_sms(&args.manifest, 188))?;

    let view = &prepared.view;
    let (launch, prefill) = open(&args, view, &vec![188; gpus])?;
    // Before the plan, which counts the buffers they list.
    let _modules = install_card_programs(launch.bank.fitq().unwrap())?;
    let cards = measured[..gpus].iter().map(|&(total, used)| MeasuredCard { physical: total, limit: total, free: total - used, pending_code: PENDING_CODE }).collect();
    let machine = Machine { cards: Cards::Measured(cards), sparks: Vec::new(), host: (256 << 30, 240 << 30), sms: vec![188; gpus] };
    let planned = budget::with_resident_weight_limit(ResidentWeights(measured[0].0), || Planned::solve(&args, launch, prefill, machine, SparkReplyFormats::default()))?;
    let (solved, launch, held) = (&planned.admitted.solved, &planned.launch, planned.on_cards());
    ensure!(held == (4..72).collect::<Vec<_>>(), "on the cards: {held:?}");

    let checked = experts::check_cards(view, &launch.catalog.cfg, launch.bank.fitq().unwrap(), &held, &ids, &budget::available(solved, "rtx", gpus)?)?;
    let engine = planned.open_engine(&programs, &devices, |gpu, device| {
        let card = Card::of(launch, gpu);
        weights_push::adopt(&card, &DeviceWeightArena::new(device, card.arena.clone(), ArenaTag::weights("ling33/weights"))?)
    })?;
    // A push names a card's arena by the card's number, which the plan's layout has only for the cards 0 and 1 in order.
    let arenas = devices.iter().zip(&checked).map(|(&device, card)| arrived(device,
        &rank_arena_layout(device.id, "fitq2", &card.layers.iter().map(|(_, plan)| plan).collect::<Vec<_>>())?, &card.layers)).collect::<Result<_>>()?;
    let experts = experts::adopt(&devices, view, &launch.bank, Checked::Fitq(checked), vec![Routed::Fitq(arenas)])?;
    let backend = planned.backend(&args, &library, &programs, engine, experts, None, None)?;
    library.cuda_set_device(ids[0])?;

    let in_use = |gpu: usize| -> Result<u64> {
        let (free, total) = devices[gpu].run(|| Ok(library.cuda_memory_info()?))?;
        Ok((total - free) as u64)
    };
    let allocated = |gpu: usize| -> Result<u64> { Ok(in_use(gpu)? - measured[gpu].1) };
    // As `ready::check_usage`, whose count of allocations is that of the whole test process.
    let check_usage = || (0..gpus).try_for_each(|gpu| ready::check_sample_bounds(solved, gpu, ids[gpu], in_use(gpu)?, allocated(gpu)?));
    let media = MediaAdmission::new(EmbeddingCache::new(0), super::super::media::ClipEncoder::new(Encoder::Off, None), args.max_sequences);
    run(&args, Runtime { planned: &planned, backend, media, preparer: None, check_usage: &check_usage }, &allocated)
}

/// What the plan has on card `gpu` once the launch is ready, without the owners that `other` names.
fn planned_on(planned: &Planned, gpu: usize, other: impl Fn(&Allocation) -> bool) -> u64 {
    let facts = &planned.admitted.solved.facts;
    facts.allocations.iter().filter(|owner| owner.view.is_none() && owner.location == Location::coordinator(gpu as u8)
        && owner.lifetime.contains(Phase::Ready, facts.phase_order) && !other(owner)).map(|owner| owner.bytes).sum()
}

fn compare(runtime: &Runtime<'_, '_>, owners: Vec<Owner>) -> Result<()> {
    let memory = runtime.backend.memory();
    owners::check(owners, Vec::new(), &memory.plan, &memory.devices)
}

/// Everything of `runtime` that the comparison takes.
fn everything(runtime: &Runtime<'_, '_>) -> Result<Vec<Owner>> {
    let devices = &runtime.backend.memory().devices;
    let experts = owners::experts(devices, runtime.planned.on_cards().len(), |inventory| runtime.backend.host().card_receipts(inventory))?;
    Ok([runtime.backend.owners()?, experts].concat())
}

/// A package for all tests that use it at the same time, and only read it. The last one deletes it.
type Shared = Mutex<Weak<PreparedBuild>>;

fn shared(slot: &Shared, build: impl FnOnce() -> Result<Build>) -> Result<Arc<PreparedBuild>> {
    let mut slot = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(build) = slot.upgrade() { return Ok(build); }
    let build = Arc::new(PreparedBuild::open(build()?)?);
    *slot = Arc::downgrade(&build);
    Ok(build)
}

/// The official model as the mount gives it.
fn mounted() -> Result<Arc<PreparedBuild>> {
    static BUILD: Shared = Mutex::new(Weak::new());
    shared(&BUILD, Build::new)
}

/// The same as SparkNest pushes it: the experts and the dense weights arrive in the arenas of a push, as on the cards.
fn pushed_build() -> Result<Arc<PreparedBuild>> {
    static BUILD: Shared = Mutex::new(Weak::new());
    shared(&BUILD, || {
        let build = Build::new()?;
        setxattr(build.dir.path(), "user.sparknest.cluster", br#"{"me":"test"}"#, XattrFlags::empty())?;
        setxattr(build.dir.path().join("model.safetensors"), "user.sparknest.hosts", br#"["test"]"#, XattrFlags::empty())?;
        Ok(build)
    })
}

/// The options of the first real start.
const FIRST: [&str; 6] = ["--max-sequences", "4", "--pool-tokens", "1048576", "--prefix-cache-entries", "0"];

/// The self-test's way to its first case on two cards (with/without prefix cache, 1 and 4 requests,
/// BMS pages, and the first real start with 1 and 2 units in flight), sharing one immutable pushed
/// build across the group so nextest does not rebuild 70k records per launch.
#[test]
fn self_test_two_card_launches_hold_what_their_plan_says() -> Result<()> {
    let build = pushed_build()?;
    for flags in [
        &["--max-sequences", "4", "--pool-tokens", "1048576", "--prefix-cache-entries", "0"][..],
        &["--max-sequences", "4", "--pool-tokens", "1048576", "--prefix-cache-entries", "0", "--prefill-waves", "2", "--expert-usage=false"],
        &["--max-sequences", "1", "--max-context-tokens", "131072", "--prefix-cache-entries", "0"],
        &["--max-sequences", "1", "--max-context-tokens", "131072", "--prefix-cache-entries", "8"],
        &["--max-sequences", "4", "--max-context-tokens", "131072", "--prefix-cache-entries", "8"],
        &["--max-sequences", "4", "--max-context-tokens", "131072", "--prefix-cache-entries", "8", "--mla-kv-cache", "i4m"],
        &["--max-sequences", "4", "--max-context-tokens", "131072", "--prefix-cache-entries", "0", "--mla-kv-cache", "i4m:i8"],
    ] {
        self_test(Arc::clone(&build), 2, flags)?;
    }
    Ok(())
}

/// The self-test's way on one card (with/without prefix cache, 1 and 4 requests, and BMS pages),
/// sharing one immutable pushed build.
#[test]
fn self_test_one_card_launches_hold_what_their_plan_says() -> Result<()> {
    let build = pushed_build()?;
    for flags in [
        &["--max-sequences", "1", "--max-context-tokens", "131072", "--prefix-cache-entries", "0"][..],
        &["--max-sequences", "1", "--max-context-tokens", "131072", "--prefix-cache-entries", "8"],
        &["--max-sequences", "4", "--max-context-tokens", "131072", "--prefix-cache-entries", "0"],
        &["--max-sequences", "4", "--max-context-tokens", "131072", "--prefix-cache-entries", "8"],
        &["--max-sequences", "4", "--max-context-tokens", "131072", "--prefix-cache-entries", "8", "--mla-kv-cache", "i4m"],
    ] {
        self_test(Arc::clone(&build), 1, flags)?;
    }
    Ok(())
}

fn self_test(build: Arc<PreparedBuild>, gpus: usize, flags: &[&str]) -> Result<()> {
    let what = format!("{gpus} GPUs, {flags:?}");
    started(build, gpus, flags, |args, runtime, allocated| {
        let planned = runtime.planned;
        assert!(planned.transfer.is_some(), "{what}: mounted");
        let baselines = planned.admitted.solved.facts.allowances.iter().filter(|allowance| allowance.source.starts_with("sampled baseline"))
            .map(|allowance| allowance.bytes).collect::<Vec<_>>();
        assert_eq!(baselines, MEASURED[..gpus].iter().map(|(_, used)| *used).collect::<Vec<_>>(), "{what}");
        runtime.check_ready_alone(&args.prefix).with_context(|| what.clone())?;

        // Nothing on a card is outside of the comparison: what the cards have allocated is the plan's, to the byte. The
        // self-test has no token selector, and the marks went with the cache that was open for the check.
        for gpu in 0..gpus {
            let gone = |owner: &Allocation| owner.id.starts_with("selector.") || owner.id.ends_with(".marks");
            assert_eq!(allocated(gpu)?, planned_on(planned, gpu, gone) + LOADED_PROGRAMS, "{what}, GPU {gpu}");
        }

        // Two cards keep the routes of every unit in flight, layer and card.
        let all = everything(&runtime)?;
        let checks = all.iter().filter(|owner| owner.id.contains(".check.")).collect::<Vec<_>>();
        let shape = &planned.launch.shape;
        assert_eq!(checks.len(), if gpus == 2 { 2 * shape.waves * 68 } else { 0 }, "{what}");
        assert!(checks.iter().all(|owner| owner.card.is_none() && owner.bytes == (shape.most_rows() * 8 * 8) as u64), "{what}");

        // The launch of the first real start is enough for the rest.
        compare(&runtime, all.clone()).with_context(|| what.clone())?;
        if flags != FIRST { return Ok(()); }
        // One owner missing, or one byte of one owner, is noticed, and nothing else is named. A comparison takes about 2 ms.
        for (n, Owner { id, .. }) in all.iter().enumerate() {
            let (mut lost, mut short) = (all.clone(), all.clone());
            lost.remove(n);
            short[n].bytes -= 1;
            for (owners, mismatch) in [(lost, format!("[Missing({id:?})]")), (short, format!("[Contract({id:?})]"))] {
                let error = compare(&runtime, owners).err().with_context(|| format!("{what}: nobody notices {mismatch}"))?;
                assert!(format!("{error:#}").ends_with(&mismatch), "{what}: {mismatch} is {error:#}");
            }
        }
        // Many at once are all named.
        let short = all.iter().cloned().map(|owner| Owner { bytes: owner.bytes - 1, ..owner }).collect();
        for (how, owners) in [("missing", Vec::new()), ("short", short)] {
            let error = format!("{:#}", compare(&runtime, owners).unwrap_err());
            for owner in &all { assert!(error.contains(&format!("{:?}", owner.id)), "{what}: nobody notices that {} is {how}", owner.id); }
        }
        Ok(())
    })
}

// The server's way: its scheduler has opened the prefix cache and made the token selector before the launch is checked.
// The plan is that of weights from the mount, which counts other memory while loading. Grouped to share one immutable
// mounted build and CheckpointView across all read-only server checks without weakening a single assertion.
#[test]
fn server_launches_hold_what_their_plan_says() -> Result<()> {
    let build = mounted()?;
    for (gpus, flags) in [
        (2usize, &["--max-sequences", "4", "--max-context-tokens", "131072"][..]),
        (2, &["--max-sequences", "4", "--max-context-tokens", "131072", "--prefix-cache-entries", "0"]),
        (1, &["--max-sequences", "4", "--max-context-tokens", "131072"]),
        (2, &["--max-sequences", "4", "--max-context-tokens", "131072", "--mla-kv-cache", "i4m"]),
        (1, &["--max-sequences", "4", "--max-context-tokens", "131072", "--mla-kv-cache", "i4m:i8"]),
    ] {
        server(Arc::clone(&build), gpus, flags)?;
    }
    // A launch that names no drafter has none: no owner, no tap, no byte.
    started(Arc::clone(&build), 2, &["--max-sequences", "4", "--max-context-tokens", "131072"], |_, runtime, _| {
        let (planned, backend) = (runtime.planned, &runtime.backend);
        assert!(backend.drafter().is_err() && backend.draft_receipts()?.is_empty() && backend.host().taps.is_none());
        assert_eq!((planned.drafts(), planned.taps()), (None, &[][..]));
        let facts = &planned.admitted.solved.facts;
        assert!(!facts.allocations.iter().any(|owner| owner.id.contains("draft")), "the plan has a drafter's owners");
        Ok(())
    })?;
    // Every name in the plan at the time of the comparison is an owner that the start reports, or one that is checked
    // elsewhere. A buffer in main memory that nobody reports would be neither.
    started(build, 2, &["--max-sequences", "4", "--prefix-cache-entries", "0"], |args, runtime, _| {
        runtime.check_ready_alone(&args.prefix)?;
        let reported = everything(&runtime)?.into_iter().map(|owner| owner.id).collect::<BTreeSet<_>>();
        let facts = &runtime.planned.admitted.solved.facts;
        let others = facts.allocations.iter().filter(|owner| owner.view.is_none() && owner.lifetime.contains(Phase::Ready, facts.phase_order)
            && !reported.contains(&owner.id)).collect::<Vec<_>>();
        assert!(others.iter().all(|owner| owner.id.starts_with("selector.") || owner.id == "expert-usage.history"),
            "{:?}", others.iter().map(|owner| &owner.id).collect::<Vec<_>>());
        assert!(others.iter().filter(|owner| owner.location.domain == Domain::Device).all(|owner| owner.id.starts_with("selector.")));
        assert!(facts.deferred.is_empty() && facts.reservations.is_empty());
        Ok(())
    })
}

fn server(build: Arc<PreparedBuild>, gpus: usize, flags: &[&str]) -> Result<()> {
    let what = format!("{gpus} GPUs, {flags:?}");
    started(build, gpus, flags, |args, runtime, allocated| {
        let (planned, backend) = (runtime.planned, &runtime.backend);
        assert!(planned.transfer.is_none(), "{what}: pushed");
        let (_family, _cache) = backend.prefix_cache(&planned.prefix(&args.prefix), args.max_sequences)?;
        let geometry = backend.geometry();
        let mut selector = TokenSelector::new(backend.library(), args.token_io.token_select, geometry.vocab_size, geometry.decode_rows)?;
        backend.selector_ready(&mut selector)?;
        backend.require_live()?;
        runtime.check_ready().with_context(|| what.clone())?;
        for gpu in 0..gpus { assert_eq!(allocated(gpu)?, planned_on(planned, gpu, |_| false) + LOADED_PROGRAMS, "{what}, GPU {gpu}"); }
        Ok(())
    })
}

/// The server with the drafter: whole on the only card (card 0 and card 1 alone), and on the second of two behind the
/// bridge (normal order, BMS pages, and reverse card order). Every buffer of the drafter is the plan's, and the cards
/// hold the plan's bytes. Shares one immutable mounted build and drafter snapshot across all 5 cases.
#[test]
fn the_server_with_a_drafter_holds_what_its_plan_says() -> Result<()> {
    let _one = MEMORY.lock().unwrap_or_else(|error| error.into_inner());
    let build = mounted()?;
    let dir = tempfile::tempdir()?;
    crate::families::ling33::draft::tests::snapshot(dir.path())?;
    let path = dir.path().display().to_string();
    for (gpus, rings, cards) in [
        (1usize, "fp8", &[][..]),
        (2, "fp8", &[][..]),
        (2, "i8", &[][..]),
        (1, "fp8", &["--device", "1"][..]),
        (2, "fp8", &["--device", "1", "--split-device", "0"][..]),
    ] {
        drafting(Arc::clone(&build), &path, gpus, rings, cards)?;
    }
    Ok(())
}

fn drafting(build: Arc<PreparedBuild>, path: &str, gpus: usize, rings: &str, cards: &[&str]) -> Result<()> {
    let what = format!("{gpus} GPUs {cards:?}, rings in {rings}");
    let mut flags = vec!["--max-sequences", "4", "--max-context-tokens", "131072", "--draft", path, "--draft-kv-cache", rings];
    if rings == "i8" { flags.extend(["--mla-kv-cache", "i4m"]); }
    flags.extend(cards);
    started(build, gpus, &flags, |args, runtime, allocated| {
        let (planned, backend) = (runtime.planned, &runtime.backend);
        let drafter = backend.drafter()?;
        assert_eq!((drafter.common.is_remote(), planned.drafts(), planned.taps()), (gpus == 2, Some(5), &[56, 64, 72][..]), "{what}");
        let (_family, _cache) = backend.prefix_cache(&planned.prefix(&args.prefix), args.max_sequences)?;
        let geometry = backend.geometry();
        let mut selector = TokenSelector::new(backend.library(), args.token_io.token_select, geometry.vocab_size, geometry.decode_rows)?;
        backend.selector_ready(&mut selector)?;
        backend.require_live()?;
        runtime.check_ready().with_context(|| what.clone())?;
        for gpu in 0..gpus { assert_eq!(allocated(gpu)?, planned_on(planned, gpu, |_| false) + LOADED_PROGRAMS, "{what}, GPU {gpu}"); }
        // A snapshot keeps its request's rings: the drafter's part of the marks is on its card, and the comparison had it.
        let marks = backend.owners()?.into_iter().filter(|owner| owner.id.contains("draft_mark")).map(|owner| (owner.id, owner.card)).collect::<Vec<_>>();
        assert_eq!(marks, [(format!("ling33.r{}.draft_marks", gpus - 1), backend.memory().devices.last().copied()),
            ("ling33.host.draft_mark_header".to_owned(), None)], "{what}");

        // Each of the drafter's buffers is compared: one that is missing or a byte short is named.
        let (receipts, memory) = (backend.draft_receipts()?, backend.memory());
        let home = Location::coordinator(gpus as u8 - 1);
        assert!(receipts.iter().filter(|receipt| receipt.allocation.location == home).count() > 20, "{what}: {} receipts", receipts.len());
        for n in 0..receipts.len() {
            if receipts[n].allocation.view.is_some() { continue; }
            let id = &receipts[n].allocation.id;
            let (mut lost, mut short) = (receipts.clone(), receipts.clone());
            lost.remove(n);
            short[n].allocation.bytes -= 1;
            for (how, receipts) in [("missing", lost), ("short", short)] {
                let error = owners::check(everything(&runtime)?, receipts, &memory.plan, &memory.devices).err()
                    .with_context(|| format!("{what}: nobody notices that {id} is {how}"))?;
                assert!(format!("{error:#}").contains(id.as_str()), "{what}: {error:#}");
            }
        }
        // And the plan names nothing of the drafter that it has not allocated.
        // The arena of the weights has its card's number in its name, as the comparison maps it.
        let facts = &CoordinatorDevices::new(&memory.devices)?.remap_plan_weight_arenas(&memory.plan)?.facts;
        let named = facts.allocations.iter().filter(|owner| owner.id.starts_with("ling33.draft.") || owner.id.starts_with("ling33/draft/"))
            .filter(|owner| owner.view.is_none() && owner.lifetime.contains(Phase::Ready, facts.phase_order)).map(|owner| owner.id.clone()).collect::<BTreeSet<_>>();
        let found = receipts.iter().filter(|receipt| receipt.allocation.view.is_none()).map(|receipt| receipt.allocation.id.clone()).collect::<BTreeSet<_>>();
        assert_eq!(named, found, "{what}");
        Ok(())
    })
}

/// What the decode graphs of the official model are, by card and for one of the seven buckets, without a drafter and
/// with one: the count that the reserve of a real start is read against (`card/LIMITS.txt` of #1396). The bytes of a
/// graph are a card's to measure. Every section with a launch that is told of rows that may be rejected has a second
/// graph, and only a launch that drafts makes those: on one card they nearly double the launches that graphs hold. The
/// drafter's three taps end no section that was not ended before, and take two launches out of the graphs of a card. On
/// two cards it also gives the first one two more of the MLA layers, and their graphs with them.
#[test]
fn the_graphs_of_the_official_launch_are_counted() -> Result<()> {
    use crate::families::ling33::graphs::{census, sections};
    let _one = MEMORY.lock().unwrap_or_else(|error| error.into_inner());
    let build = mounted()?;
    let dir = tempfile::tempdir()?;
    crate::families::ling33::draft::tests::snapshot(dir.path())?;
    let path = dir.path().display().to_string();
    // Graphs and their launches for rows that are final, then those more for rows that may be rejected.
    for (gpus, drafter, expected) in [(1, false, vec![(77, 1095, 68, 996)]), (1, true, vec![(77, 1093, 68, 994)]),
        (2, false, vec![(145, 1051, 68, 539), (143, 1040, 67, 532)]), (2, true, vec![(149, 1071, 70, 551), (139, 1016, 65, 516)])] {
        let mut flags = vec!["--max-sequences", "4", "--max-context-tokens", "131072"];
        if drafter { flags.extend(["--draft", &path]); }
        started(Arc::clone(&build), gpus, &flags, |_, runtime, _| {
            let backend = &runtime.backend;
            let cut = sections(&backend.engine().list, gpus, backend.host().onboard.all());
            let counted = (0..gpus).map(|gpu| census(&cut, gpu)).map(|c| (c.graphs, c.launches, c.spec_graphs, c.spec_launches)).collect::<Vec<_>>();
            let buckets = cuteafd_loader_placement::serving_capacity::decode_graph_buckets::effective_zero_waste_row_buckets(backend.sizes().decode_rows).len();
            assert_eq!((buckets, counted), (7, expected), "{gpus} cards, drafter {drafter}");
            Ok(())
        })?;
    }
    Ok(())
}
