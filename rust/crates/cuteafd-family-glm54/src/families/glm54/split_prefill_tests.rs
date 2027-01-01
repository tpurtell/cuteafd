//! `EXPERT_PREFILL_ON_CARD=all` (#1685): prefill calls of the small GLM-5.4 as a start plans and mounts them, with real expert
//! programs that compute nothing. Every launch, route table and request is the real one. Its physical layers 2 to 5 run twice.
use super::{backend::{Backend, Memory}, engine::Engine, experts::{check_card_partial, mount_card_partial}, fixture_tests::Deployment,
    host::Host, prefill, schedule::Buf, tables::Span};
use crate::shared::{
    experts::{cache::PartialExpertCache, rtx::{exl3::fitq2::fixture::{install_cpu_slot_modules, write_slot_programs}, RtxExpertLayer as _}},
    memory::device::Device,
    prefill_packing::PackingMode,
    qwen::scheduler::Backend as _,
    spark_waves::test_support::{bind_reply_reduce, reply_reduce_manifest_entry, MockExchange},
    vision::glm54::Glm54Images,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{expert_cache::resident_bitset_words, Exl3RowPolicy};
use cuteafd_engine::prefix::RefPagePool;
use cuteafd_ffi::{native_library_lifetime_fixture::Fixture, CuteafdDeviceBuffer as Buffer};
use cuteafd_loader_glm54::families::glm54::{routed::{GEOMETRY, PROGRAMS}, testing, window::PAGE_ROWS, GlmLoopConfig, LayerPlan};
use cuteafd_loader_io::media::rope::RopePositions;
use cuteafd_loader_plan::plan::MediaMode;
use serde_json::Value;
use std::{cell::RefCell, collections::{BTreeMap, BTreeSet}, sync::Arc};

/// Rows of a unit, and of a call: two full units, and a short one that takes the first one's slot again.
const UNIT: usize = 256;
const CALL: usize = 2 * UNIT + 44;

/// The experts of `routes` that `card` does not compute, by row.
fn cold(routes: &[u32], topk: usize, card: &BTreeSet<usize>) -> Vec<u32> {
    routes.chunks(topk).map(|row| row.iter().enumerate().filter(|(_, id)| !card.contains(&(**id as usize))).fold(0, |mask, (k, _)| mask | 1 << k)).collect()
}

fn bits(set: &BTreeSet<usize>, experts: usize) -> Vec<u64> {
    set.iter().fold(vec![0; resident_bitset_words(experts)], |mut words, expert| { words[expert / 64] |= 1 << (expert % 64); words })
}

/// Adds what `record` lacks, at any depth.
fn fill(record: &mut Value, from: Value) {
    let (Value::Object(record), Value::Object(from)) = (record, from) else { return };
    for (key, value) in from {
        match record.get_mut(&key) {
            Some(known) => fill(known, value),
            None => { record.insert(key, value); }
        }
    }
}

#[test]
fn a_prefill_call_splits_every_visit_of_a_looped_layer() -> Result<()> {
    // The expert geometry belongs to the process, so the test runs in its own.
    const CHILD: &str = "CUTEAFD_GLM54_SPLIT_PREFILL_CHILD";
    const RAN: &str = "GLM-5.4 split its prefill";
    if std::env::var_os(CHILD).is_none() {
        let waits = tempfile::tempdir()?;
        let output = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", "families::glm54::split_prefill_tests::a_prefill_call_splits_every_visit_of_a_looped_layer", "--nocapture"])
            .env(CHILD, "1").env("CUTEAFD_PREFILL_WAITS_TEST", waits.path().join("waits.jsonl")).output()?;
        ensure!(output.status.success() && String::from_utf8_lossy(&output.stdout).contains(RAN), "child failed: {}\n{}\n{}", output.status,
            String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        // Eleven calls of three units with twelve visits: the card's wait for each is logged, and none of a decode step (#1723).
        let text = std::fs::read_to_string(waits.path().join("waits.jsonl"))?;
        let card = text.lines().filter(|line| line.contains("\"card\"")).count();
        ensure!(card == 11 * 3 * 12, "{card} waits of the card");
        return Ok(());
    }
    if let Err(set) = cuteafd_core::set_expert_geometry(GEOMETRY) { ensure!(set == GEOMETRY, "geometry {set:?}"); }
    // The step's own programs, which the split must not change.
    let mut own = Vec::new();
    // A number is the part of the card's experts that prefills (#1723).
    for (mode, share) in [("static", "none"), ("static", "all"), ("on", "all"), ("static", "0"), ("static", "0.5")] {
        own.push(prefill_calls(mode, share).with_context(|| format!("{mode}, {share}"))?);
    }
    assert!(own.iter().all(|programs| *programs == own[0]), "the split changes the step's programs");
    // As at the end of a server: the writer of the waits ends with its last lines.
    crate::shared::speculation_trace::shutdown();
    println!("{RAN}");
    Ok(())
}

/// Checks the prefill calls of one start, and returns the programs that its first call ran beside the experts'.
fn prefill_calls(mode: &str, share: &str) -> Result<Vec<u32>> {
    let (part, share) = share.parse::<f64>().map_or((None, share), |part| (Some(part), "all"));
    let split = share == "all";
    // Every layer ranks its experts in another order, so no table serves for another layer.
    let (own, cfg) = (tempfile::tempdir()?, testing::small());
    let ranking = (cfg.first_moe_layer..cfg.layers).map(|layer| (layer.to_string(),
        (0..cfg.experts).map(|n| (n + layer * 24) % cfg.experts).collect::<Vec<_>>())).collect::<BTreeMap<_, _>>();
    let ranked = own.path().join("ranking.json");
    std::fs::write(&ranked, serde_json::to_vec(&ranking)?)?;
    let mut deployment = Deployment::with(1, MediaMode::Off, |name| name.contains(".shared_experts."), &["--peers", "127.0.0.1:19441,127.0.0.1:19442",
        "--rtx-expert-layers", "0", "--prefill-waves", "2", "--expert-swap-boundary", mode, "--expert-static-budget-bytes", "1073741824",
        "--expert-static-ranking-json", ranked.to_str().context("path")?, "--expert-prefill-on-card", share])?;
    deployment.manifest["programs"].as_array_mut().context("programs")?.push(reply_reduce_manifest_entry(UNIT));
    let planned = &deployment.planned;
    let (launch, topk) = (&planned.launch, cfg.topk);
    assert_eq!((launch.shape.prefill_rows, launch.shape.waves), (UNIT, 2));
    let cache = planned.admitted.partial_expert_cache.as_ref().context("no expert cache")?;
    assert_eq!(cache.split.prefill.is_some(), split);

    let fixture = Fixture::build_with_live_rows()?;
    let library = Arc::new(fixture.load()?);
    let id = deployment.args.devices()[0];
    fixture.configure_memory(&library, id, 96 << 30)?;
    fixture.configure_device_flags(&library, 0)?;
    fixture.peer_ordering_model(&library)?;
    fixture.immediate_copies(&library)?;
    fixture.register_programs(&library, deployment.manifest["programs"].as_array().context("programs")?)?;
    fixture.accept_program_launches(&library)?;
    let device = Device { library: &library, id };
    let programs = device.run(|| library.programs()?.with_manifest_value(deployment.manifest.clone()))?;
    let engine = Engine::open(&programs, &[device], launch, planned.pages()?, &[])?;

    // The experts, mounted from the plan as at a start.
    let bank = &launch.bank;
    // The planned records have what a plan reads. What a mount reads beside that comes from the records of the fixture.
    let complete = tempfile::tempdir()?;
    write_slot_programs(complete.path(), GEOMETRY, 1, bank.routed.class, bank.tile_order, PROGRAMS, false, UNIT)?;
    let directories = PROGRAMS.capacities(Exl3RowPolicy::for_geometry(GEOMETRY), cache.workspace_rows)?.into_iter().map(|capacity| {
        let export = PROGRAMS.export(capacity);
        let record = |root: &std::path::Path| -> Result<Value> { Ok(serde_json::from_slice(&std::fs::read(root.join(&export).join("v41_exl3.json"))?)?) };
        let mut whole = record(&bank.card_dir())?;
        fill(&mut whole, record(complete.path())?);
        let directory = bank.card_dir().join(&export);
        std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(&whole)?)?;
        Ok(directory)
    }).collect::<Result<Vec<_>>>()?;
    let modules = install_cpu_slot_modules(&directories, GEOMETRY, 1, bank.routed.class, 4)?;
    let checked = check_card_partial(&launch.view, bank, cache, id, usize::MAX)?;
    let lane = mount_card_partial(device, &launch.view, bank, checked, cache.workspace_rows)?;
    let mount = |part: Option<f64>| {
        const PART: &str = "CUTEAFD_PREFILL_SHARE_TEST";
        if let Some(part) = part { std::env::set_var(PART, format!("{part}:{}", ranked.display())); }
        let partial = PartialExpertCache::new("GLM-5.4", &library, device, cfg.experts, launch.shape.decode_rows, cache, &[],
            |layer| lane.fitq2_swap_target(layer), vec![Box::new(lane.immutable_weights())]);
        std::env::remove_var(PART);
        partial
    };
    if !split || mode == "on" { assert!(mount(Some(1.0)).is_err(), "{mode}, {share}: a part that this start cannot keep"); }
    let partial = mount(part)?;
    let words = resident_bitset_words(cfg.experts);
    let resident = partial.layers().iter().map(|(&layer, &(offset, whole))| {
        ensure!(!whole, "layer {layer} is whole on the card");
        let mut table = vec![0u8; words * 8];
        library.copy_d2h_quiescent(&mut table, Buffer { bytes: words * 8, ptr: partial.bitset_ptr(offset), ..partial.bitsets().buffer })?;
        Ok((layer, (0..cfg.experts).filter(|expert| table[expert / 8] >> (expert % 8) & 1 == 1).collect::<BTreeSet<_>>()))
    }).collect::<Result<BTreeMap<_, _>>>()?;
    // The visits of a unit in their order: every physical layer with experts, the looped ones twice.
    let visits = LayerPlan::new(&cfg).layers.iter().map(|layer| layer.physical).filter(|&layer| cfg.is_moe(layer)).collect::<Vec<_>>();
    assert_eq!(visits, [1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(resident.keys().copied().collect::<BTreeSet<_>>(), visits.iter().copied().collect());
    assert!(resident.values().all(|set| !set.is_empty()) && resident.values().collect::<BTreeSet<_>>().len() == resident.len(), "{resident:?}");
    // Where the card works for the split: route ids for all calls, and one result for each unit slot.
    let planes = partial.prefill_split().map(|split| -> Result<_> { Ok((split.planes(0).next().context("no route ids")?.1.buffer,
        [split.hot(0, 0, UNIT)?, split.hot(0, 1, UNIT)?])) }).transpose()?;
    assert_eq!(planes.is_some(), split);
    if let Some((_, hot)) = planes { assert!(hot[1].ptr as usize >= hot[0].ptr as usize + UNIT * cfg.hidden * 2, "slots overlap"); }

    let mut host = Host::on_fixture(&programs, &engine, &launch.dense.cards[0], BTreeSet::new(), None, false)?;
    host.put_card(lane, &engine)?;
    host.install_test_partial_cache(partial);
    assert_eq!(host.splits_prefill(), split);
    // Behind a range that has sent nothing split there is no CUDA call: one that binds the device would fail here.
    fixture.configure_bind_after(&library, 0)?;
    // SAFETY: nothing is queued.
    let idle = unsafe { host.enqueue_split(&mut Default::default(), cfg.hidden, &engine.lead().stream) };
    fixture.configure_bind_after(&library, -1)?;
    idle?;
    let wire_row = cfg.hidden + cfg.hidden / 32;
    host.test_exchange = Some(MockExchange::new_with_masks(&library, id, 2, UNIT, cfg.hidden * 2, topk, wire_row, true, false,
        Some(bind_reply_reduce(&programs)?))?);
    let (window, sizes) = (engine.window_pool(4)?, planned.sizes()?);
    let limits = sizes.prefill;
    let media = Glm54Images::from_config(&testing::config(), GlmLoopConfig::from_hf(&testing::config())?.vocab_size as u32)?;
    let memory = Memory { plan: planned.admitted.solved.clone(), devices: vec![id] };
    let backend = Backend::new(engine, host, window, media, sizes, memory, PackingMode::default());
    let engine = backend.engine();
    let mut pool = RefPagePool::new(planned.pages()?, PAGE_ROWS);

    let buffer = |slot: usize, buf: Buf| engine.buffer(0, slot + 1, buf);
    let address = |slot: usize, buf: Buf| buffer(slot, buf).map(|buffer| buffer.ptr as usize);
    // With routes and sets here, a decode step of two rows follows each call, and the card shall compute the sets in it (#1718).
    let decoding = RefCell::new(None::<(Vec<u32>, BTreeMap<usize, BTreeSet<usize>>)>);
    // Runs a call with these routes in the two unit slots, of which the card shall compute `card`.
    let mut call = |routes: &[Vec<u32>; 2], card: &BTreeMap<usize, BTreeSet<usize>>, label: &str| -> Result<Vec<u32>> {
        for slot in 0..2 {
            library.copy_h2d(buffer(slot, Buf::RouteIds)?, &routes[slot].iter().flat_map(|id| id.to_ne_bytes()).collect::<Vec<u8>>())?;
            library.copy_h2d(Buffer { bytes: UNIT * wire_row, ..buffer(slot, Buf::Wire)? }, &vec![slot as u8 + 1; UNIT * wire_row])?;
        }
        modules.iter().chain([&*library]).try_for_each(|module| Fixture::take_exl3_launches(module).map(drop))?;
        let events = fixture.events()?.len();
        fixture.trace_program_launches(&library)?;
        fixture.record_program_launches(&library)?;
        let pages = pool.alloc(CALL.div_ceil(PAGE_ROWS) + 1).map_err(|error| anyhow::anyhow!("{error}"))?;
        let rope = RopePositions::default();
        let units = prefill::units(&[Span { slot: 0, pages: &pages, start: 0, rows: CALL, rope: &rope }], &limits, 1, visits.len(), false)?
            .into_iter().map(|unit| (unit.slot, unit.rows.len())).collect::<Vec<_>>();
        assert_eq!(units.iter().map(|&(slot, _)| slot).collect::<Vec<_>>(), [0, 1, 0], "{units:?}");
        let mut request = backend.placement(pages.clone(), 0);
        backend.prefill_device(&mut request, &[10; CALL], 1, &pool)?;
        engine.drain()?;
        // By visit of a layer in a unit: the unit's slot, the layer, and the unit's rows.
        let mut all = units.iter().flat_map(|&(slot, rows)| visits.iter().map(move |&layer| (slot, layer, rows))).collect::<Vec<_>>();
        let on_card = |layer: usize| split && card.get(&layer).is_some_and(|set| !set.is_empty());

        // The Sparks get every row and every route of every visit, and of a cached layer what they shall leave to the card.
        let captured = backend.host().test_exchange.as_ref().unwrap().take_captured();
        let (mut sent, mut landings) = (Vec::new(), Vec::new());
        for wave in &captured {
            let (slot, layer, rows) = (wave.hidden_payload[0] as usize - 1, wave.header.layer_id as usize, wave.header.row_count as usize);
            let routes = &routes[slot][..rows * topk];
            assert!(wave.routes.iter().map(|route| route.expert_id as u32).eq(routes.iter().copied()), "{label}: layer {layer} slot {slot}");
            assert_eq!(wave.route_masks, on_card(layer).then(|| cold(routes, topk, &card[&layer])), "{label}: layer {layer} slot {slot}");
            landings.push(wave.landing.as_ref().context("no landing")?[0]);
            sent.push((slot, layer, rows));
        }
        // Slot 1 has one unit, so its requests are the visits in their order.
        assert!(sent.iter().filter(|&&(slot, ..)| slot == 1).map(|&(_, layer, _)| layer).eq(visits.iter().copied()), "{label}: {sent:?}");
        let mut sorted = sent.clone();
        (sorted.sort(), all.sort());
        assert_eq!(sorted, all, "{label}");

        // The card's programs read its own routes, once per visit.
        let cores = modules.iter().map(Fixture::take_exl3_launches).collect::<Result<Vec<_>>>()?.concat();
        let reading = |ptr: usize| cores.iter().filter(|launch| launch.kind == 'c' && launch.ptrs.contains(&ptr)).count();
        let mut hot = all.iter().filter(|&&(_, layer, _)| on_card(layer)).map(|&(slot, _, rows)| {
            Ok((address(slot, Buf::Shared)?, planes.unwrap().1[slot].ptr as usize, rows * cfg.hidden))
        }).collect::<Result<Vec<_>>>()?;
        assert_eq!(planes.map_or(0, |(ids, _)| reading(ids.ptr as usize)), hot.len(), "{label}");
        assert_eq!(cores.iter().filter(|launch| launch.kind == 'c').count(), hot.len(), "{label}: more launches of experts");

        // Behind the experts comes one sum with the unit's shared expert, in the slot's own result.
        let sums = Fixture::take_exl3_launches(&library)?.into_iter().filter(|launch| launch.kind == 'p').collect::<Vec<_>>();
        let mut found = sums.iter().map(|sum| (sum.ptrs[1], sum.ptrs[2], sum.rows)).collect::<Vec<_>>();
        (hot.sort(), found.sort());
        assert_eq!(found, hot, "{label}");
        // Just before each sum the shared expert has left its output.
        let launches = fixture.program_launches(&library)?;
        ensure!(launches.len() < 2048, "the fixture's list of launches is full");
        let (mut launched, mut summed) = (0, sums.iter());
        for event in fixture.events()?[events..].chars() {
            if event == 'k' { launched += 1; }
            if event == 'p' {
                let shared = summed.next().unwrap().ptrs[1];
                assert!(launches[launched - 1].ptrs.contains(&shared), "{label}: a sum before its shared expert");
            }
        }
        assert!(summed.next().is_none() && launched == launches.len(), "{label}: {launched} of {} launches traced", launches.len());

        // What the Sparks computed is added to the card's result of the same unit, or to its shared expert.
        let intake = backend.host().test_exchange.as_ref().unwrap().intake().ptr as usize;
        let mut expected = sent.iter().zip(&landings).map(|(&(slot, layer, rows), landing)| {
            assert_eq!(landing.bytes, rows * cfg.hidden * 2, "{label}");
            let base = if on_card(layer) { planes.unwrap().1[slot].ptr as usize } else { address(slot, Buf::Shared)? };
            Ok((intake + landing.offset, base, address(slot, Buf::Delta)?))
        }).collect::<Result<Vec<_>>>()?;
        let inside = |ptr: usize| landings.iter().any(|landing| ptr == intake + landing.offset);
        let mut found = launches.iter().filter(|launch| launch.ptrs.len() > 9 && inside(launch.ptrs[0]))
            .map(|launch| (launch.ptrs[0], launch.ptrs[8], launch.ptrs[9])).collect::<Vec<_>>();
        (expected.sort(), found.sort());
        assert_eq!(found, expected, "{label}");
        if let Some((routes, on_card)) = &*decoding.borrow() {
            library.copy_h2d(Buffer { bytes: routes.len() * 4, ..engine.buffer(0, 0, Buf::RouteIds)? },
                &routes.iter().flat_map(|id| id.to_ne_bytes()).collect::<Vec<u8>>())?;
            backend.score_device(&mut [(&mut request, &[11, 12])], &pool)?;
            engine.drain()?;
            let sent = backend.host().test_exchange.as_ref().unwrap().take_captured().into_iter()
                .map(|wave| (wave.header.layer_id as usize, wave.route_masks)).collect::<Vec<_>>();
            assert_eq!(sent, visits.iter().map(|layer| (*layer, Some(cold(routes, topk, &on_card[layer])))).collect::<Vec<_>>(), "{label}: decode");
        }
        pool.release(&pages);
        Ok(launches.iter().map(|launch| launch.index).collect())
    };

    let routes = [0, 5].map(|skip| (0..UNIT * topk).map(|n| ((n * 3 + n / topk + skip) % cfg.experts) as u32).collect::<Vec<_>>());
    // In prefill the card computes the first experts of each layer's ranking that it holds.
    let prefills = resident.iter().map(|(&layer, set)| {
        let keep = (part.unwrap_or(1.0) * set.len() as f64).round() as usize;
        (layer, ranking[&layer.to_string()].iter().copied().filter(|expert| set.contains(expert)).take(keep).collect::<BTreeSet<_>>())
    }).collect::<BTreeMap<_, _>>();
    assert_eq!(part == Some(0.5), prefills.iter().all(|(layer, set)| !set.is_empty() && set.len() < resident[layer].len()), "{prefills:?}");
    let own = call(&routes, &prefills, "mixed")?;
    if !split || mode != "on" { return Ok(own); }

    // A call is one step of the expert map, however often a layer runs in it: a new share reaches the card before its first
    // unit and serves both visits.
    let state = || -> Result<_> { backend.host().expert_map_state(true)?.context("no online map") };
    let steps = state()?.steps;
    assert_eq!((steps, state()?.host), (1, state()?.card));
    let mut card = resident.clone();
    card.insert(3, resident[&3].iter().copied().take(1).collect());
    card.insert(4, BTreeSet::new());
    for layer in [3, 4] { backend.host().partial_mut().set_prefill_on_card(layer, &bits(&card[&layer], cfg.experts))?; }
    assert_ne!(state()?.host, state()?.card, "the card has the new share before a call began");
    call(&routes, &card, "a share")?;
    assert_eq!((state()?.steps, state()?.host), (2, state()?.card));
    for layer in [3, 4] { backend.host().partial_mut().set_prefill_on_card(layer, &bits(&resident[&layer], cfg.experts))?; }
    call(&routes, &resident, "all again")?;
    assert_eq!(state()?.steps, 3);

    // Decode follows its own sets, in both visits of a looped layer. Prefill goes on with every resident, and with its own
    // share, whatever decode does.
    let none = resident.keys().map(|&layer| (layer, BTreeSet::new())).collect::<BTreeMap<_, _>>();
    let fewer = resident.iter().map(|(&layer, set)| (layer, set.iter().copied().take(1 + layer % 2).collect())).collect::<BTreeMap<_, BTreeSet<_>>>();
    // Every looped layer meets experts that it keeps, that it gives away and that it doesn't have. The layers hold different
    // ones, and all of them get the same routes here.
    let looped = resident.keys().copied().filter(|layer| visits.iter().filter(|visit| *visit == layer).count() == 2).collect::<Vec<_>>();
    let mut asked = looped.iter().flat_map(|layer| resident[layer].iter().copied().take(3)).collect::<Vec<_>>();
    asked.extend((0..cfg.experts).filter(|expert| resident.values().all(|set| !set.contains(expert))).take(2 * topk - asked.len()));
    let asked = asked.into_iter().map(|expert| expert as u32).collect::<Vec<_>>();
    assert_eq!((looped.len(), asked.len()), (4, 2 * topk));
    for layer in &looped {
        let masks = [&fewer, &none, &resident].map(|on_card| cold(&asked, topk, &on_card[layer]));
        assert!(masks[0] != masks[1] && masks[0] != masks[2] && masks[1] != masks[2], "layer {layer} cannot show its decode set: {masks:x?}");
        for (kind, set) in [("kept", &fewer[layer]), ("given away", &(&resident[layer] - &fewer[layer]))] {
            assert!(asked.iter().any(|&id| set.contains(&(id as usize))), "layer {layer}: no expert that is {kind}");
        }
        assert!(asked.iter().any(|&id| !resident[layer].contains(&(id as usize))), "layer {layer}: no expert that it doesn't have");
    }
    for (label, on_card, prefill) in [("fewer", &fewer, &resident), ("none", &none, &resident), ("none, and a share", &none, &card), ("all, and a share", &resident, &card)] {
        for (&layer, set) in on_card { backend.host().online_expert_cache_mut().unwrap().set_decode_on_card(layer, &bits(set, cfg.experts))?; }
        backend.tick_experts()?;
        for layer in [3, 4] { backend.host().partial_mut().set_prefill_on_card(layer, &bits(&prefill[&layer], cfg.experts))?; }
        *decoding.borrow_mut() = Some((asked.clone(), on_card.clone()));
        call(&routes, prefill, &format!("decode with {label} on the card"))?;
    }
    Ok(own)
}
