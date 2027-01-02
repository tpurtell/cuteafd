//! `EXPERT_PREFILL_ON_CARD=all` (#1685): a prefill call through the scheduler's units, with real expert programs that compute
//! nothing. Every launch, route table and request is the real one.
use super::{
    experts::OnCards,
    layers::Buf,
    scheduler::fixture::{on_cards_drafting, Extra, Rig, Setup, MARKS},
};
use crate::shared::{
    experts::{
        cache::{CardLayers, PartialExpertCache},
        rtx::{
            exl3::fitq2::fixture::{install_cpu_slot_modules, write_slot_programs},
            exl3::{Exl3Tp2, Exl3Tp2Weights},
            RtxExpertLayer as _, RtxShard,
        },
    },
    qwen::scheduler::Backend as _,
    spark_waves::test_support::{bind_reply_reduce, reply_reduce_manifest_entry, MockExchange},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    expert_cache::{ExpertSwapBoundary, StartupFillPlan},
    ExpertActivation, ExpertGeometry, Exl3RowPolicy, MlaKvLayout,
};
use cuteafd_engine::prefix::RefPagePool;
use cuteafd_ffi::{native_library_lifetime_fixture::Fixture, CuteafdDeviceBuffer as Buffer, NativeLibrary};
use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
use cuteafd_loader_placement::{
    formats::{
        fitq2::{plan_partial_routed_layer_staging, plan_routed_layer_staging, rank_arena_layout, ExpertTileOrder, RtxWorkspace},
        fitq2_writer_fixture::write_routed_code_fixture,
    },
    placement::expert_cache::{
        extract_online_expert_codes, fitq2_startup_layer_specs, Fitq2OnlineCacheAdmission, Fitq2PartialCacheAdmission,
        Fitq2SplitWorkSizing, OnlinePullPlanSizing,
    },
    plan::{
        checkpoint::{CheckpointView, CoreView},
        fitq_decode::RoutedPrograms,
        fitq_prefill::Policy,
    },
    V41Exl3Layer,
};
use std::{cell::RefCell, collections::{BTreeMap, BTreeSet}};

/// Rows of a unit, and of a call of two full units and a short one that takes the first one's slot again.
pub(super) const UNIT: usize = 256;
const CALL: [usize; 3] = [UNIT, UNIT, 44];
const DECODE: usize = 64;
/// Layer 1 is partly on the card, layer 2 is whole there, and layer 3 is with the Sparks alone.
const PARTIAL: usize = 1;
const WHOLE: usize = 2;
const REMOTE: usize = 3;

/// One request that reached the Sparks.
#[derive(Debug, PartialEq)]
struct Sent { layer: usize, slot: usize, rows: usize, masks: Option<Vec<u32>>, routes: Vec<u32> }

/// The experts of `routes` that `card` does not compute, by row.
fn cold(routes: &[u32], topk: usize, card: &BTreeSet<usize>) -> Vec<u32> {
    routes.chunks(topk).map(|row| row.iter().enumerate().filter(|(_, id)| !card.contains(&(**id as usize))).fold(0, |mask, (k, _)| mask | 1 << k)).collect()
}

fn bits(set: impl IntoIterator<Item = usize>) -> [u64; 1] { [set.into_iter().fold(0, |word, expert| word | 1 << expert)] }

#[test]
fn a_prefill_call_splits_between_the_card_and_the_sparks() -> Result<()> {
    // The expert geometry belongs to the process, so the test runs in its own.
    const CHILD: &str = "CUTEAFD_LING33_SPLIT_PREFILL_CHILD";
    const RAN: &str = "Ling-3.3 split its prefill";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", "families::ling33::split_prefill_tests::a_prefill_call_splits_between_the_card_and_the_sparks", "--nocapture"])
            .env(CHILD, "1").output()?;
        ensure!(output.status.success() && String::from_utf8_lossy(&output.stdout).contains(RAN), "child failed: {}\n{}\n{}", output.status,
            String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return Ok(());
    }
    // The step's own programs, which the split must not change.
    let mut own = Vec::new();
    for (split, online) in [(false, false), (true, false), (true, true)] {
        own.push(prefill_calls(split, online).with_context(|| format!("split={split} online={online}"))?);
    }
    assert!(own[0] == own[1] && own[0] == own[2], "the split changes the step's programs");
    println!("{RAN}");
    Ok(())
}

/// Experts on the card, with programs that compute nothing and tell what they launched.
pub(super) struct Mounted<'a> {
    pub modules: Vec<NativeLibrary>,
    pub lane: Exl3Tp2<'a>,
    pub partial: Option<PartialExpertCache<'a>>,
}

/// Mounts the experts as a start does: layers `pinned` whole, and a cache with the first experts of the layers `cached`, as many
/// as each of them says. Without `cached` there is no cache.
pub(super) fn mount<'a>(rig: &Rig<'a>, pinned: &[usize], cached: &[(usize, usize)], split: bool, online: bool) -> Result<Mounted<'a>> {
    let (fixture, _) = rig.fixture();
    let engine = rig.backend.engine();
    let cfg = &engine.cfg;
    let (experts, topk, device) = (cfg.experts, cfg.topk, engine.lead().stream.device);
    let geometry = ExpertGeometry { hidden: cfg.hidden as u32, experts: experts as u32, topk: topk as u32,
        intermediate: cfg.moe_intermediate as u32, layers: cfg.layers as u32, activation: ExpertActivation::SiluFp32Once };
    if let Err(set) = cuteafd_core::set_expert_geometry(geometry) { ensure!(set == geometry, "geometry {set:?}"); }

    let dir = tempfile::tempdir_in(fixture.directory())?;
    let codes = vec![("fq4", "fq4"); experts];
    write_routed_code_fixture(dir.path(), cfg.hidden, cfg.moe_intermediate, &vec![&codes[..]; cfg.layers])?;
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let (order, prefix) = (ExpertTileOrder::InputMajor, |layer: usize| format!("model.layers.{layer}.mlp"));
    let mut layers = Vec::new();
    for &layer in pinned { layers.push((layer, plan_routed_layer_staging(&view, &prefix(layer), 1, 0, false, true, order)?)); }
    for &(layer, residents) in cached {
        let mut plan = plan_partial_routed_layer_staging(&view, &prefix(layer), 1, 0, false, true, order, &Vec::from_iter(0..residents))?;
        if let Some(facts) = plan.layer_wide.as_mut() { facts.split_prefill = split; }
        layers.push((layer, plan));
    }
    layers.sort_by_key(|(layer, _)| *layer);
    let programs = RoutedPrograms { prefill: Policy::Int8, decode: Policy::Int8, c6_decode: false };
    let package = tempfile::tempdir_in(fixture.directory())?;
    write_slot_programs(package.path(), geometry, 1, SlotClass::X, order, programs, false, UNIT)?;
    let directories = programs.capacities(Exl3RowPolicy::for_geometry(geometry), UNIT)?.into_iter()
        .map(|capacity| package.path().join(programs.export(capacity))).collect::<Vec<_>>();
    let modules = install_cpu_slot_modules(&directories, geometry, 1, SlotClass::X, 4)?;
    let requests = crate::shared::experts::rtx::exl3::fitq2::fitq2_rtx_workspace_requests(geometry, package.path(), 1, UNIT, programs, order)?;
    let lane = Exl3Tp2Weights::load_fitq2(device, geometry, &view, package.path(), RtxShard::Whole,
        layers.iter().map(|(layer, plan)| (V41Exl3Layer::Backbone(*layer), plan.clone())).collect(),
        RtxWorkspace { rows: UNIT, policy: programs, requests }, 1 << 30)?.execution()?;
    if cached.is_empty() { return Ok(Mounted { modules, lane, partial: None }); }

    let mut sizing = Fitq2SplitWorkSizing::compute(DECODE, cfg.hidden, topk, experts, cached.len())?;
    if split { sizing = sizing.with_prefill(UNIT, engine.waves(), cfg.hidden, topk, cached.len())?; }
    let partly = cached.iter().filter(|&&(_, residents)| residents < experts).map(|&(layer, _)| layer).collect::<Vec<_>>();
    let online_plan = (online && !partly.is_empty()).then(|| -> Result<_> {
        let pull = OnlinePullPlanSizing::compute_with_tp(&view, cfg.hidden, cfg.moe_intermediate, experts, true, 2, 2, cached.len())?;
        let specs = fitq2_startup_layer_specs(&view, &partly.iter().map(|&layer| (layer, prefix(layer), 0, false)).collect::<Vec<_>>(), 1, 0)?;
        let pull = if split { pull.with_prefill_bitsets(experts, cached.len())? } else { pull };
        Ok(Fitq2OnlineCacheAdmission { sizing: pull, expert_codes: extract_online_expert_codes(&specs, &partly), start: Default::default() })
    }).transpose()?;
    let cache = Fitq2PartialCacheAdmission {
        plan: StartupFillPlan { boundary: if online { ExpertSwapBoundary::On } else { ExpertSwapBoundary::Static }, pinned_layer_count: pinned.len(),
            cached_remote_layer_count: cached.len(), cached_expert_count: cached.iter().map(|(_, residents)| residents).sum(),
            fill_order: cached.iter().map(|(layer, _)| *layer).collect(), layers: Vec::new(), planar_pools: Default::default(), ledger: Default::default() },
        arena_layout: rank_arena_layout(0, "fitq2", &layers.iter().map(|(_, plan)| plan).collect::<Vec<_>>())?,
        card1: None, spark_pool_mode: cuteafd_core::expert_cache::SparkPoolMode::Complete, rtx_layers: layers,
        partial_layer_ids: cached.iter().map(|(layer, _)| *layer).collect(),
        workspace_rows: UNIT, card_workspace: [0; 2], card_scratch: Vec::new(), split: sizing, online: online_plan,
        saved_use: None,
        reference_off_onboard_layers: 0, reference_off_arena_bytes: 0,
    };
    let partial = PartialExpertCache::new("Ling-3.3", rig.library_arc, device, experts, DECODE, &cache, &[],
        |layer| lane.fitq2_swap_target(layer), vec![Box::new(lane.immutable_weights())])?;
    Ok(Mounted { modules, lane, partial: Some(partial) })
}

/// Checks the calls of one launch, and returns the names of the programs that its first call ran beside the experts'.
fn prefill_calls(split: bool, online: bool) -> Result<Vec<String>> {
    let setup = Setup { gpus: 1, waves: 2, plan: |_, planned| planned, marks: MARKS, sparks: &[PARTIAL, REMOTE], kv: MlaKvLayout::Fp8 };
    let mut own = Vec::new();
    on_cards_drafting(setup, Extra { programs: vec![reply_reduce_manifest_entry(UNIT)], ..Default::default() }, |mut rig| {
        let mut pages = std::mem::replace(&mut rig.pages, RefPagePool::new(1, 1));
        let (fixture, library) = rig.fixture();
        let engine = rig.backend.engine();
        let cfg = &engine.cfg;
        let (experts, topk, device) = (cfg.experts, cfg.topk, engine.lead().stream.device);

        // Layer 1 with the first half of its experts, layer 2 whole.
        let mounted = mount(&rig, &[WHOLE], &[(PARTIAL, experts / 2)], split, online)?;
        let (modules, lane, partial) = (mounted.modules, mounted.lane, mounted.partial.context("no expert cache")?);
        // The online driver keeps slots free for swaps, so it starts with fewer residents.
        let mut word = [0u8; 8];
        device.library.copy_d2h_quiescent(&mut word, Buffer { bytes: 8, ptr: partial.bitset_ptr(partial.layers()[&PARTIAL].0), ..partial.bitsets().buffer })?;
        let resident = (0..experts).filter(|expert| u64::from_le_bytes(word) >> expert & 1 == 1).collect::<BTreeSet<_>>();
        assert_eq!(resident, (0..if online { experts / 2 - 2 } else { experts / 2 }).collect());
        // Where the card works for the split: route ids, and one result for each unit slot.
        let planes = partial.prefill_split().map(|split| -> Result<_> { Ok((split.planes(0).next().context("no route ids")?.1.buffer,
            [split.hot(0, 0, UNIT)?, split.hot(0, 1, UNIT)?])) }).transpose()?;
        assert_eq!(planes.is_some(), split);
        if let Some((_, hot)) = planes { assert!(hot[1].ptr as usize >= hot[0].ptr as usize + UNIT * cfg.hidden * 2, "slots overlap"); }

        rig.backend.host().put_experts(engine, OnCards::Fitq(vec![lane]))?;
        rig.backend.host().onboard = CardLayers::new(BTreeSet::from([WHOLE]), None);
        rig.backend.host().recorded = None;
        rig.backend.host().install_test_partial_cache(partial);
        assert_eq!(rig.backend.host().splits_prefill(), split);
        // Behind a range that has sent nothing split there is no CUDA call: one that binds the device would fail here.
        fixture.configure_bind_after(library, 0)?;
        // SAFETY: nothing is queued.
        let idle = unsafe { rig.backend.host().enqueue_split(&mut Default::default(), cfg.hidden, &engine.lead().stream) };
        fixture.configure_bind_after(library, -1)?;
        idle?;
        let wire_row = cfg.hidden + cfg.hidden / 32;
        rig.backend.host().test_exchange = Some(MockExchange::new_with_masks(rig.library_arc, device.id, engine.waves(), UNIT, cfg.hidden * 2,
            topk, wire_row, true, false, Some(bind_reply_reduce(rig.programs)?))?);

        let buffer = |slot: usize, buf: Buf| engine.buffer(0, slot + 1, buf);
        let address = |slot: usize, buf: Buf| buffer(slot, buf).map(|buffer| buffer.ptr as usize);
        let bytes = |ids: &[u32]| ids.iter().flat_map(|id| id.to_ne_bytes()).collect::<Vec<u8>>();
        // With a set here, a decode step of two rows follows each call, and the card shall compute the set in it (#1718).
        let decoding = RefCell::new(None::<BTreeSet<usize>>);
        // Runs a call with these routes in the two unit slots, of which the card shall compute `card`.
        let mut call = |routes: [Vec<u32>; 2], card: &BTreeSet<usize>, label: &str| -> Result<Vec<String>> {
            for slot in 0..2 {
                device.library.copy_h2d(buffer(slot, Buf::RouteIds)?, &bytes(&routes[slot]))?;
                let wire = buffer(slot, Buf::Wire)?;
                device.library.copy_h2d(Buffer { bytes: UNIT * wire_row, ..wire }, &vec![slot as u8 + 1; UNIT * wire_row])?;
            }
            modules.iter().chain([library]).try_for_each(|module| Fixture::take_exl3_launches(module).map(drop))?;
            let events = fixture.events()?.len();
            fixture.trace_program_launches(library)?;
            fixture.record_program_launches(library)?;
            let units = pages.alloc(4).map_err(|error| anyhow::anyhow!("{error}"))?;
            let mut request = rig.backend.placement(units.clone(), 0);
            rig.backend.prefill_device(&mut request, &vec![10; CALL.iter().sum()], 1, &pages)?;
            engine.drain()?;

            // The Sparks get every row and every route, and for the partly cached layer what they shall leave to the card.
            let captured = rig.backend.host().test_exchange.as_ref().unwrap().take_captured();
            let mut landings = Vec::new();
            let mut sent = Vec::new();
            for wave in &captured {
                let slot = wave.hidden_payload[0] as usize - 1;
                assert!(wave.hidden_payload == vec![slot as u8 + 1; wave.header.row_count as usize * wire_row], "{label}: rows of another unit");
                landings.push(wave.landing.as_ref().context("no landing")?[0]);
                sent.push(Sent { layer: wave.header.layer_id as usize, slot, rows: wave.header.row_count as usize, masks: wave.route_masks.clone(),
                    routes: wave.routes.iter().map(|route| route.expert_id).collect() });
            }
            let mut order = sent.iter().map(|sent| (sent.layer, sent.slot, sent.rows)).collect::<Vec<_>>();
            order.sort();
            let mut expected = [PARTIAL, REMOTE].iter().flat_map(|&layer| CALL.iter().enumerate().map(move |(unit, &rows)| (layer, unit % 2, rows))).collect::<Vec<_>>();
            expected.sort();
            assert_eq!(order, expected, "{label}");
            for sent in &sent {
                let routes = &routes[sent.slot][..sent.rows * topk];
                assert_eq!(sent.routes, routes, "{label}");
                let masks = (sent.layer == PARTIAL && split && !card.is_empty()).then(|| cold(routes, topk, card));
                assert_eq!(sent.masks, masks, "{label}: layer {} slot {}", sent.layer, sent.slot);
            }

            // The card's programs read its own routes in the partial layer, and all routes in the whole one.
            let cores = modules.iter().map(Fixture::take_exl3_launches).collect::<Result<Vec<_>>>()?.concat();
            let reading = |ptr: usize| cores.iter().filter(|launch| launch.kind == 'c' && launch.ptrs.contains(&ptr)).count();
            let on_card = split && !card.is_empty();
            assert_eq!([reading(address(0, Buf::RouteIds)?), reading(address(1, Buf::RouteIds)?)], [2, 1], "{label}: the whole layer");
            assert_eq!(planes.map_or(0, |(ids, _)| reading(ids.ptr as usize)), if on_card { CALL.len() } else { 0 }, "{label}: the partial layer");

            // Behind the experts comes one sum with the shared expert: in the slot's own result, or in the layer's output.
            let sums = Fixture::take_exl3_launches(library)?.into_iter().filter(|launch| launch.kind == 'p').collect::<Vec<_>>();
            let programs = fixture.program_launches(library)?;
            let mut expected = (0..CALL.len()).map(|unit| Ok((unit % 2, address(unit % 2, Buf::Delta)?, CALL[unit] * cfg.hidden))).collect::<Result<Vec<_>>>()?;
            if let Some((_, hot)) = planes.filter(|_| on_card) {
                expected.extend((0..CALL.len()).map(|unit| (unit % 2, hot[unit % 2].ptr as usize, CALL[unit] * cfg.hidden)));
            }
            let mut found = sums.iter().map(|sum| {
                let slot = (0..2).find(|&slot| address(slot, Buf::Shared).unwrap() == sum.ptrs[1]).expect("the shared expert of no unit");
                (slot, sum.ptrs[2], sum.rows)
            }).collect::<Vec<_>>();
            (expected.sort(), found.sort());
            assert_eq!(found, expected, "{label}");
            // Just before each sum the shared expert has left its output.
            let trace = fixture.events()?[events..].to_owned();
            let mut launched = 0;
            let mut summed = sums.iter();
            for event in trace.chars() {
                if event == 'k' { launched += 1; }
                if event == 'p' {
                    let shared = summed.next().unwrap().ptrs[1];
                    assert!(programs[launched - 1].ptrs.contains(&shared), "{label}: a sum before its shared expert");
                }
            }
            assert!(summed.next().is_none() && launched == programs.len(), "{label}: {launched} of {} launches traced", programs.len());

            // What the Sparks computed is added to the card's result of the same unit, or to its shared expert.
            let intake = rig.backend.host().test_exchange.as_ref().unwrap().intake().ptr as usize;
            let mut expected = sent.iter().zip(&landings).map(|(sent, landing)| {
                assert_eq!(landing.bytes, sent.rows * cfg.hidden * 2, "{label}");
                let base = match planes.filter(|_| on_card && sent.layer == PARTIAL) {
                    Some((_, hot)) => hot[sent.slot].ptr as usize,
                    None => address(sent.slot, Buf::Shared)?,
                };
                Ok((intake + landing.offset, base, address(sent.slot, Buf::Delta)?))
            }).collect::<Result<Vec<_>>>()?;
            let names = rig.all_launched()?.into_iter().map(|launch| launch.name).collect::<Vec<_>>();
            let reply = reply_reduce_manifest_entry(UNIT)["name"].as_str().unwrap().to_owned();
            let mut found = programs.iter().zip(&names).filter(|(_, name)| **name == reply).map(|(launch, _)| (launch.ptrs[0], launch.ptrs[8], launch.ptrs[9])).collect::<Vec<_>>();
            (expected.sort(), found.sort());
            assert_eq!(found, expected, "{label}");

            // The last unit is short: behind its rows the card still has the routes of the full one before.
            if let Some((ids, _)) = planes.filter(|_| on_card) {
                let mut table = vec![0u8; UNIT * topk * 4];
                device.library.copy_d2h_quiescent(&mut table, Buffer { bytes: UNIT * topk * 4, ..ids })?;
                let last = CALL[2] * topk;
                let expected = routes[0][..last].iter().chain(&routes[1][last..]).map(|&id| if card.contains(&(id as usize)) { id as i32 } else { -1 });
                assert!(table.chunks_exact(4).map(|id| i32::from_ne_bytes(id.try_into().unwrap())).eq(expected), "{label}: the card's routes");
            }
            if let Some(on_card) = &*decoding.borrow() {
                let routes = (0..2 * topk).map(|n| (n * 3 % experts) as u32).collect::<Vec<_>>();
                device.library.copy_h2d(Buffer { bytes: routes.len() * 4, ..engine.buffer(0, 0, Buf::RouteIds)? }, &bytes(&routes))?;
                rig.backend.score_device(&mut [(&mut request, &[11, 12])], &pages)?;
                engine.drain()?;
                let sent = rig.backend.host().test_exchange.as_ref().unwrap().take_captured().into_iter()
                    .map(|wave| (wave.header.layer_id as usize, wave.route_masks)).collect::<BTreeMap<_, _>>();
                assert_eq!(sent, BTreeMap::from([(PARTIAL, Some(cold(&routes, topk, on_card))), (REMOTE, None)]), "{label}: decode");
            }
            pages.release(&units);
            Ok(names)
        };

        let mixed = || [0, 5].map(|skip| (0..UNIT * topk).map(|n| ((n * 3 + n / topk + skip) % experts) as u32).collect::<Vec<_>>());
        own = call(mixed(), &resident, "mixed")?;
        if !split { return Ok(()); }
        // The host does not read the routes: a call without a hit, and one with hits only, take the same path.
        let away = (0..experts).filter(|expert| !resident.contains(expert)).collect::<Vec<_>>();
        let of = |set: &[usize]| [0, 1].map(|skip| (0..UNIT * topk).map(|n| set[(n + skip) % set.len()] as u32).collect::<Vec<_>>());
        call(of(&away), &resident, "no hit")?;
        call(of(&Vec::from_iter(resident.iter().copied())), &resident, "hits only")?;
        if !online { return Ok(()); }

        // A call is one step of the map: it publishes the new share, and leaves the map free.
        let set = |experts: &[usize]| rig.backend.host().partial_mut().set_prefill_on_card(PARTIAL, &bits(experts.iter().copied()));
        let state = || -> Result<_> { Ok(rig.backend.host().expert_map_state(true)?.context("no online map")?) };
        let before = state()?;
        assert_eq!((before.steps, &before.host), (3, &before.card));
        set(&[1, experts - 1])?;
        assert_ne!(state()?.host, state()?.card, "the card has the new share before a call began");
        call(mixed(), &BTreeSet::from([1]), "one expert")?;
        assert_eq!((state()?.steps, state()?.host), (4, state()?.card));
        set(&[])?;
        call(mixed(), &BTreeSet::new(), "no expert")?;
        set(&Vec::from_iter(resident.iter().copied()))?;
        call(mixed(), &resident, "all again")?;
        assert_eq!(state()?.steps, 6);

        // Decode follows its own set. Prefill goes on with every resident, and with its own share, whatever decode does.
        for (on_card, prefill) in [(vec![], None), (vec![1, 4], None), (vec![2], Some(1)), (Vec::from_iter(resident.iter().copied()), Some(1))] {
            let prefill = prefill.map_or_else(|| resident.clone(), |one| BTreeSet::from([one]));
            rig.backend.host().online_expert_cache_mut().unwrap().set_decode_on_card(PARTIAL, &bits(on_card.iter().copied()))?;
            rig.backend.tick_experts()?;
            set(&Vec::from_iter(prefill.iter().copied()))?;
            *decoding.borrow_mut() = Some(on_card.iter().copied().collect());
            call(mixed(), &prefill, &format!("decode with {on_card:?} on the card"))?;
        }
        Ok(())
    })?;
    Ok(own)
}
