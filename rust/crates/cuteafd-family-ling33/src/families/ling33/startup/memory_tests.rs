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
use cuteafd_loader_placement::{formats::fitq2::RoutedLayerStaging, placement::{planner::{Allocation, Domain, Location, Phase}, ResidentWeights}, plan::checkpoint::CoreView, serving_capacity::WeightArenaLayout, V41Exl3Layer};
use rustix::fs::{setxattr, XattrFlags};
use std::collections::BTreeSet;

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

/// Starts the text-only launch that `flags` describe with every expert layer on `gpus` cards, and hands it to `run` where
/// [`with_runtime`] does, with the bytes that the cards have allocated since they were measured.
fn started(build: &Build, gpus: usize, flags: &[&str], run: impl FnOnce(&EngineArgs, Runtime<'_, '_>, &dyn Fn(usize) -> Result<u64>) -> Result<()>) -> Result<()> {
    let (snapshot, programs) = (build.dir.path().display().to_string(), build.programs.display().to_string());
    let mut line = vec!["ling33-golden", "--snapshot", &snapshot, "--native-lib", "/n.so", "--manifest", &programs, "--rtx-expert-layers", "all", "--vision", "off"];
    if gpus == 2 { line.extend(["--split-device", "1"]); }
    let mut args = Line::try_parse_from(line.iter().chain(flags))?.args;
    args.check()?;
    if let Err(set) = cuteafd_core::set_expert_geometry(routed::GEOMETRY) { ensure!(set == routed::GEOMETRY, "geometry {set:?}"); }

    // One card has no room for the package; twice as large a one does.
    let measured = MEASURED.map(|(total, used)| (if gpus == 1 { 2 * total } else { total }, used));
    let fixture = Fixture::build_with_live_rows()?;
    let library = Arc::new(fixture.load()?);
    fixture.extent_only(&library)?;
    for (gpu, &(total, used)) in measured[..gpus].iter().enumerate() {
        fixture.configure_memory_usage(&library, gpu as i32, total as usize, used as usize)?;
    }
    fixture.configure_device_identity(&library, 188, 12, 0, "")?;
    fixture.configure_device_flags(&library, 0)?;
    fixture.peer_ordering_model(&library)?;
    fixture.immediate_copies(&library)?;
    fixture.register_programs(&library, read(&args.manifest)?["programs"].as_array().context("programs")?)?;
    fixture.accept_program_launches(&library)?;
    let ids = args.devices();
    let devices = ids.iter().map(|&id| Device { library: &library, id }).collect::<Vec<_>>();
    let programs = devices[0].run(|| library.programs()?.with_manifest_for_sms(&args.manifest, 188))?;

    let view = CheckpointView::select(build.dir.path(), CoreView::Original)?;
    let (launch, prefill) = open(&args, &view, &vec![188; gpus])?;
    // Before the plan, which counts the buffers they list.
    let _modules = install_card_programs(launch.bank.fitq().unwrap())?;
    let cards = measured[..gpus].iter().map(|&(total, used)| MeasuredCard { physical: total, limit: total, free: total - used, pending_code: PENDING_CODE }).collect();
    let machine = Machine { cards: Cards::Measured(cards), sparks: Vec::new(), host: (256 << 30, 240 << 30) };
    let planned = budget::with_resident_weight_limit(ResidentWeights(measured[0].0), || Planned::solve(&args, launch, prefill, machine, SparkReplyFormats::default()))?;
    let (solved, launch, held) = (&planned.admitted.solved, &planned.launch, planned.on_cards());
    ensure!(held == (4..72).collect::<Vec<_>>(), "on the cards: {held:?}");

    let checked = experts::check_cards(&view, &launch.catalog.cfg, launch.bank.fitq().unwrap(), &held, &ids, &budget::available(solved, "rtx", gpus)?)?;
    let engine = planned.open_engine(&programs, &devices, |gpu, device| {
        let card = Card::of(launch, gpu);
        weights_push::adopt(&card, &DeviceWeightArena::new(device, card.arena.clone(), ArenaTag::weights("ling33/weights"))?)
    })?;
    let arenas = devices.iter().zip(&planned.inputs.card_experts.arenas).zip(&checked).map(|((&device, arenas), card)|
        arrived(device, arenas.last().context("no layers")?, &card.layers)).collect::<Result<_>>()?;
    let experts = experts::adopt(&devices, &view, &launch.bank, Checked::Fitq(checked), vec![Routed::Fitq(arenas)])?;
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

/// The self-test's way to its first case, on one card and on two, with the prefix cache and without it, for one request at
/// once and for four; and the first real start, with its options.
#[test]
fn the_self_test_holds_what_its_plan_says() -> Result<()> {
    let build = Build::new()?;
    // The experts and the dense weights arrive in the arenas of a push from here on, as on the cards.
    setxattr(build.dir.path(), "user.sparknest.cluster", br#"{"me":"test"}"#, XattrFlags::empty())?;
    setxattr(build.dir.path().join("model.safetensors"), "user.sparknest.hosts", br#"["test"]"#, XattrFlags::empty())?;
    let first = ["--max-sequences", "4", "--pool-tokens", "1048576", "--prefix-cache-entries", "0"];
    let mut cases = vec![(2, first.to_vec())];
    for gpus in [2, 1] {
        for sequences in ["1", "4"] {
            for entries in ["0", "8"] {
                if (gpus, sequences, entries) == (2, "4", "0") { continue; }
                cases.push((gpus, vec!["--max-sequences", sequences, "--max-context-tokens", "131072", "--prefix-cache-entries", entries]));
            }
        }
    }
    cases.push((2, [&first[..], &["--prefill-waves", "2", "--expert-usage=false"]].concat()));
    for (gpus, flags) in cases {
        let what = format!("{gpus} GPUs, {flags:?}");
        started(&build, gpus, &flags, |args, runtime, allocated| {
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

            // Each owner that is missing or a byte short is noticed. The launch of the first real start is enough for that.
            compare(&runtime, all.clone()).with_context(|| what.clone())?;
            if flags != first { return Ok(()); }
            for n in 0..all.len() {
                // One a kind is enough: every layer and card has the same.
                if all[n].id.contains(".check.") && !all[n].id.ends_with(".71.0") { continue; }
                let (mut lost, mut short) = (all.clone(), all.clone());
                lost.remove(n);
                short[n].bytes -= 1;
                for owners in [lost, short] { assert!(compare(&runtime, owners).is_err(), "{what}: nobody notices {}", all[n].id); }
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// The server's way: its scheduler has opened the prefix cache and made the token selector before the launch is checked.
/// The plan is that of weights from the mount, which counts other memory while loading.
#[test]
fn the_server_holds_what_its_plan_says() -> Result<()> {
    let build = Build::new()?;
    for (gpus, entries) in [(2, "auto"), (2, "0"), (1, "auto")] {
        let flags = ["--max-sequences", "4", "--max-context-tokens", "131072", "--prefix-cache-entries", entries];
        let flags = if entries == "auto" { &flags[..4] } else { &flags[..] };
        let what = format!("{gpus} GPUs, {flags:?}");
        started(&build, gpus, flags, |args, runtime, allocated| {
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
        })?;
    }
    Ok(())
}

/// Every name in the plan at the time of the comparison is an owner that the start reports, or one that is checked
/// elsewhere. A buffer in main memory that nobody reports would be neither.
#[test]
fn the_plan_names_nothing_that_nobody_reports() -> Result<()> {
    let build = Build::new()?;
    started(&build, 2, &["--max-sequences", "4", "--prefix-cache-entries", "0"], |args, runtime, _| {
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
