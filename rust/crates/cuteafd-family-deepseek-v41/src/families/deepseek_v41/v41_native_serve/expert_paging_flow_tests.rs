//! What an expert-paged V4.1 decode step computes, on the CPU fixture (#1580). The kernels compute nothing, so the tests
//! follow the buffers from launch to launch and name what enters a layer's output: the shared expert, and each routed
//! expert with its gate weight. An expert on the card is named by the bytes in its slot, not by its id.
use super::{
    expert_paging_swap_fixture::{loaded_from_disk, on_the_card, sparks, write_watched},
    expert_paging_tests::{build_live_rows_fixture, build_partial_decode_harness_with, PartialDecodeHarness},
};
use crate::{
    families::deepseek_v41::{
        v41_attention_binding::QueryBinding,
        v41_backbone_router::{test_decode_router_output, ExpertRow},
        v41_backbone_shared::test_shared_output,
        v41_experts::coordinator::NativeTp4Wave,
    },
    shared::{
        experts::cache::{ExpertMapState, OnlineCacheTelemetry},
        memory::{device::{Device, Stream}, DeviceAllocation, TEST},
        spark_waves::test_support::{reply_reduce_manifest_entry, CapturedWave},
    },
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::expert_cache::ExpertSwapBoundary;
use cuteafd_ffi::{expert_usage::UsagePhase, native_library_lifetime_fixture::Fixture, CuteafdDeviceBuffer as Buffer, NativeLibrary};
use cuteafd_transport::ExpertV2SourceKind;
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const ROWS: usize = 16;
const TOPK: usize = 6;
type Routes = [u32; TOPK];

/// One summand of a layer's output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Term { Shared, Expert { row: usize, expert: u32, weight: u32 } }

/// The gate weight of a route: every one of its own.
fn weight(row: usize, slot: usize) -> f32 { (1 + row * TOPK + slot) as f32 / 1024.0 }

/// What the model adds up for these routes, whoever computes it.
fn routed(routes: &[Routes]) -> Vec<Term> {
    let mut terms = vec![Term::Shared];
    for (row, experts) in routes.iter().enumerate() {
        terms.extend(experts.iter().enumerate().map(|(slot, &expert)| Term::Expert { row, expert, weight: weight(row, slot).to_bits() }));
    }
    terms.sort();
    terms
}

/// What went into one layer's output.
struct Output { terms: Vec<Term>, on_card: BTreeSet<u32> }

struct Rig<'r, 'a> {
    fixture: &'r Fixture,
    library: &'a NativeLibrary,
    runtime: tokio::runtime::Runtime,
    h: PartialDecodeHarness<'a>,
    /// BF16 rows, wire rows, ids, weights, shared expert.
    buffers: [DeviceAllocation<'a>; 5],
    router: Stream<'a>,
    /// Each watched expert by the bytes that a card gets for it from the checkpoint.
    disk: BTreeMap<(usize, u64), u32>,
}

/// Runs `test` on a card that caches parts of layers 1 and 2; with `pull`, over Sparks that hand out their experts.
fn on_rig(boundary: ExpertSwapBoundary, pull: bool, test: impl FnOnce(&mut Rig<'_, '_>) -> Result<()>) -> Result<()> {
    let (_directory, fixture) = build_live_rows_fixture()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 96 << 30)?;
    fixture.configure_device_identity(&library, 188, 12, 0, "rtx-fixture")?;
    fixture.immediate_copies(&library)?;
    let directory = tempfile::tempdir()?;
    let manifest = directory.path().join("PROGRAMS.json");
    let reduce = reply_reduce_manifest_entry(256);
    std::fs::write(&manifest, serde_json::to_vec(&serde_json::json!({ "programs": [&reduce] }))?)?;
    fixture.register_programs(&library, &[reduce])?;
    fixture.accept_program_launches(&library)?;
    let programs = library.programs()?.with_manifest_for_sms(&manifest, 188)?;
    let mut disk = BTreeMap::new();
    let h = build_partial_decode_harness_with(&library, &programs, boundary, ROWS, Arc::new(Mutex::new(Vec::new())), None, write_watched, |view, area| {
        disk = loaded_from_disk(view)?;
        pull.then(|| sparks(&library, view, area)).transpose()
    })?;
    let buffer = |row: usize| DeviceAllocation::new(&library, ROWS * row, TEST);
    let buffers = [buffer(10240)?, buffer(5280)?, buffer(TOPK * 4)?, buffer(TOPK * 4)?, buffer(10240)?];
    let weights = (0..ROWS).flat_map(|row| (0..TOPK).flat_map(move |slot| weight(row, slot).to_le_bytes())).collect::<Vec<_>>();
    library.copy_h2d(buffers[3].buffer, &weights)?;
    let router = Stream::new(Device { library: &library, id: 0 })?;
    let runtime = tokio::runtime::Builder::new_current_thread().build()?;
    let mut rig = Rig { fixture: &fixture, library: &library, runtime, h, buffers, router, disk };
    let result = test(&mut rig);
    drop(rig);
    result
}

impl Rig<'_, '_> {
    fn telemetry(&self) -> Result<OnlineCacheTelemetry> { self.h.wave.partial_telemetry().context("no online cache") }
    fn map(&self) -> Result<ExpertMapState> { self.h.wave.partial_map_state(true)?.context("no online map") }

    /// One decode step over `layers`: split between the card and the Sparks, or with the Sparks alone.
    fn step(&mut self, layers: &[(usize, &[Routes])], split: bool) -> Result<Vec<Output>> {
        // SAFETY: the token goes to `end_online_step` below, and the buffers live as long as the rig.
        let token = unsafe { self.h.wave.begin_online_step()? };
        let outputs = layers.iter().map(|(layer, routes)| self.layer(*layer, routes, split).with_context(|| format!("layer {layer}"))).collect();
        unsafe { self.h.wave.end_online_step(token)? };
        outputs
    }

    fn layer(&mut self, layer: usize, routes: &[Routes], split: bool) -> Result<Output> {
        let rows = routes.len();
        let part = |at: usize, row: usize| Buffer { bytes: rows * row, ..self.buffers[at].buffer };
        let [input, wire, ids, weights, values] = [part(0, 10240), part(1, 5280), part(2, TOPK * 4), part(3, TOPK * 4), part(4, 10240)];
        self.library.copy_h2d(ids, &routes.iter().flatten().flat_map(|id| id.to_le_bytes()).collect::<Vec<_>>())?;
        self.launches()?;
        self.fixture.record_program_launches(self.library)?;
        let tokens = (0..rows as u64).collect::<Vec<_>>();
        let request = tokens.iter().map(|&position| ExpertRow { request_id: 1, position, kind: ExpertV2SourceKind::Decode }).collect::<Vec<_>>();
        let binding = QueryBinding::new(layer)?;
        let routed = test_decode_router_output(layer, rows as u32, &tokens, input, wire, ids, weights, binding);
        let shared = test_shared_output(layer, rows as u32, values, binding);
        let wave: &mut NativeTp4Wave<'_> = &mut self.h.wave;
        // SAFETY: every buffer outlives the drained step, and nothing writes them meanwhile.
        let output = self.runtime.block_on(async { unsafe {
            Ok::<_, anyhow::Error>(if split {
                let ticket = wave.dispatch_partial_decode_ffn(&routed, 0, &request)?;
                wave.finish_partial_decode_ffn(UsagePhase::Decode, ticket, &routed, &shared).await?.values
            } else {
                let pending = wave.dispatch_ffn(&routed, self.router.raw, 0, &request)?;
                pending.wait_mock_landed()?;
                pending.finish(&shared).await?.values
            })
        } })?;
        ensure!(output.bytes == rows * 10240, "{} B of output", output.bytes);

        // The output is one reduction: the Sparks' reply, and a base.
        let programs = self.fixture.program_launches(self.library)?;
        let [reduce] = &programs[..] else { anyhow::bail!("{} reductions", programs.len()) };
        let captured = self.h.wave.mock_take_captured();
        let [sent] = &captured[..] else { anyhow::bail!("{} waves to the Sparks", captured.len()) };
        let intake = self.h.wave.mock_intake().context("no mock Sparks")?.ptr as usize;
        let landing = sent.landing.as_ref().context("the wave lands nowhere")?[0];
        assert_eq!((reduce.ptrs[0], reduce.ptrs[9]), (intake + landing.offset, output.ptr as usize), "the reduction's reply and output");
        assert_eq!(landing.bytes, rows * 10240);
        let mut out = Output { terms: on_sparks(sent, layer, rows)?, on_card: BTreeSet::new() };
        let (modules, own) = self.launches()?;
        let mut open = vec![reduce.ptrs[8]];
        while let Some(value) = open.pop() {
            if value == values.ptr as usize { out.terms.push(Term::Shared); continue; }
            // A value that isn't the shared expert's is one sum of the card's experts and another value.
            let sums = own.iter().filter(|launch| launch.kind == 'f' && launch.ptrs[2] == value).collect::<Vec<_>>();
            let [sum] = &sums[..] else { anyhow::bail!("{} sums write the base of the reduction", sums.len()) };
            assert_eq!(sum.rows, rows, "rows of the card's sum");
            open.push(sum.ptrs[1]);
            let writes = modules.iter().filter(|launch| matches!(launch.kind, 'c' | 's') && launch.ptrs.contains(&sum.ptrs[0])).collect::<Vec<_>>();
            let cores = modules.iter().filter(|launch| launch.kind == 'c').collect::<Vec<_>>();
            ensure!(!writes.is_empty() && cores.len() == 1, "{} launches write the card's experts, {} cores ran: {modules:?}", writes.len(), cores.len());
            let target = self.h.wave.local_fitq2_swap_target(layer)?.context("no experts on the card")?;
            let split_ids = self.h.wave.partial_rtx_ids_buffer().context("no split")?;
            for (name, buffer) in [("gate weights", weights), ("tables", target.descriptor_map)] {
                assert!(cores[0].ptrs.contains(&(buffer.ptr as usize)), "the card's experts do not read the {name}");
            }
            let table = [ids, split_ids].into_iter().filter(|buffer| cores[0].ptrs.contains(&(buffer.ptr as usize))).collect::<Vec<_>>();
            let [table] = table[..] else { anyhow::bail!("the card's experts read {} route tables", table.len()) };
            let mut bytes = vec![0; rows * TOPK * 4];
            self.library.copy_d2h_quiescent(&mut bytes, Buffer { bytes: rows * TOPK * 4, ..table })?;
            let mut held = BTreeMap::new();
            for (at, id) in bytes.chunks_exact(4).map(|id| i32::from_le_bytes(id.try_into().unwrap())).enumerate().filter(|(_, id)| *id >= 0) {
                if !held.contains_key(&id) {
                    let digest = on_the_card(self.library, &target, id as usize)?.with_context(|| format!("the card computes expert {id}, which it doesn't hold"))?;
                    held.insert(id, *self.disk.get(&(layer, digest)).with_context(|| format!("expert {id} on the card holds other bytes than the checkpoint"))?);
                }
                out.terms.push(Term::Expert { row: at / TOPK, expert: held[&id], weight: weight(at / TOPK, at % TOPK).to_bits() });
                out.on_card.insert(id as u32);
            }
        }
        out.terms.sort();
        Ok(out)
    }

    /// The launches since the last call: the expert modules' and the main library's.
    fn launches(&self) -> Result<(Vec<cuteafd_ffi::native_library_lifetime_fixture::RecordedExl3Launch>, Vec<cuteafd_ffi::native_library_lifetime_fixture::RecordedExl3Launch>)> {
        Ok((self.h._modules.iter().map(Fixture::take_exl3_launches).collect::<Result<Vec<_>>>()?.concat(), Fixture::take_exl3_launches(self.library)?))
    }
}

/// What the Sparks add up for a wave: the routes of its mask, or all of them without one.
fn on_sparks(sent: &CapturedWave, layer: usize, rows: usize) -> Result<Vec<Term>> {
    assert_eq!((sent.header.layer_id as usize, sent.header.row_count as usize, sent.routes.len()), (layer, rows, rows * TOPK));
    let masks = sent.route_masks.clone().unwrap_or(vec![u32::MAX; rows]);
    ensure!(masks.len() == rows, "{} masks for {rows} rows", masks.len());
    Ok(sent.routes.iter().enumerate().filter(|(at, _)| masks[at / TOPK] >> (at % TOPK) & 1 == 1)
        .map(|(_, route)| Term::Expert { row: route.row_index as usize, expert: route.expert_id, weight: route.gate_weight.to_bits() }).collect())
}

#[test]
fn a_split_layer_adds_what_the_sparks_alone_would_add() -> Result<()> {
    for (boundary, unmapped) in [(ExpertSwapBoundary::Static, false), (ExpertSwapBoundary::On, true)] {
        on_rig(boundary, false, |rig| {
            // `on` keeps slots free for swaps: experts 8, 9 and 18, 19 start with the Sparks.
            for (layer, hot, free) in [(1, [0, 1, 2, 3], [8, 9]), (2, [10, 11, 12, 13], [18, 19])] {
                let resident = hot.into_iter().chain(free.into_iter().filter(|_| !unmapped)).collect::<BTreeSet<u32>>();
                let [a, b, c, d] = hot;
                let cases: [&[Routes]; 4] = [
                    &[[a, b, c, d, free[0], free[1]], [300, 301, 302, 303, 304, 305], [a, 300, b, 301, c, 302], [free[1], 383, d, free[0], 310, a]],
                    &[[300, a, 301, b, 302, c]],
                    &[[a, b, c, d, 300, 301], [d, c, b, a, 301, 300], [300, 301, 302, 303, a, b], [310, 311, 312, 313, 314, 315], [a, 383, b, 382, free[0], 381]],
                    &[[320, 321, 322, 323, 324, 325]; 2],
                ];
                for routes in cases {
                    let alone = rig.step(&[(layer, routes)], false)?.remove(0);
                    let split = rig.step(&[(layer, routes)], true)?.remove(0);
                    assert!(alone.on_card.is_empty());
                    assert_eq!(alone.terms, routed(routes), "{boundary}: the Sparks alone");
                    assert_eq!(split.terms, alone.terms, "{boundary}: layer {layer} of {routes:?}");
                    let wanted = routes.iter().flatten().copied().filter(|expert| resident.contains(expert)).collect::<BTreeSet<_>>();
                    assert_eq!(split.on_card, wanted, "{boundary}: the card's experts of {routes:?}");
                }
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

/// Two rows per layer that want experts of the card and, more often, watched experts of the Sparks.
const FIRST: &[Routes] = &[[0, 1, 2, 3, 100, 101], [100, 101, 102, 103, 0, 1]];
const SECOND: &[Routes] = &[[10, 11, 12, 13, 200, 201], [200, 201, 202, 203, 10, 11]];

#[test]
fn swaps_over_many_steps_keep_the_sum_and_leave_the_map_free() -> Result<()> {
    on_rig(ExpertSwapBoundary::On, true, |rig| {
        let mut steps = 0;
        let mut step = |rig: &mut Rig<'_, '_>| -> Result<Vec<BTreeSet<u32>>> {
            let outputs = rig.step(&[(1, FIRST), (2, SECOND)], true).with_context(|| format!("step {steps}, {:?}", rig.telemetry()))?;
            steps += 1;
            for (output, routes) in outputs.iter().zip([FIRST, SECOND]) { assert_eq!(output.terms, routed(routes), "step {steps}"); }
            Ok(outputs.into_iter().map(|output| output.on_card).collect())
        };
        let mut card = step(rig)?;
        assert_eq!(card, [BTreeSet::from([0, 1, 2, 3]), BTreeSet::from([10, 11, 12, 13])]);
        let mut rounds = 0;
        let mut last = 0;
        until("four swaps", || {
            // A round pins the map: a swap that is ready waits for its end, whatever ticks meanwhile.
            rig.h.wave.begin_online_round();
            rounds += 1;
            let before = (rig.map()?.epoch, rig.telemetry()?.swaps_committed);
            assert_eq!(rig.telemetry()?.active_map_pins, 1);
            assert_eq!(step(rig)?, card, "the card's experts at the start of a round");
            until("a swap that is ready", || {
                rig.h.wave.pump_online_transfers()?;
                Ok(rig.telemetry()?.ready_commits_pending > 0)
            })?;
            rig.h.wave.tick_online_cache()?;
            assert_eq!(step(rig)?, card, "the card's experts within a round");
            assert_eq!((rig.map()?.epoch, rig.telemetry()?.swaps_committed), before, "a swap within a round");
            rig.h.wave.end_online_round();
            rig.h.wave.tick_online_cache()?;
            let now = rig.telemetry()?.swaps_committed;
            assert!(now > before.1, "the round's end commits what was ready");
            // The card computes the new experts from the next step on.
            let next = step(rig)?;
            assert_ne!(next, card, "the card's experts after a swap");
            let (state, swaps) = (rig.map()?, now - last);
            assert_eq!(state.host, state.card, "after {swaps} swaps");
            (card, last) = (next, now);
            Ok(now >= 4)
        })?;
        for _ in 0..24 {
            step(rig)?;
            rig.h.wave.tick_online_cache()?;
        }
        assert!(card[0].is_superset(&BTreeSet::from([100, 101])) || card[1].is_superset(&BTreeSet::from([200, 201])), "{card:?}");
        let telemetry = rig.telemetry()?;
        assert_eq!((telemetry.active_map_pins, telemetry.pinned_rounds_started, telemetry.pinned_rounds_released), (0, rounds, rounds));
        // Several times the ring that holds the steps' ends.
        assert!(steps > 24);
        assert_eq!(rig.map()?.steps, steps);
        Ok(())
    })
}

#[test]
fn a_shutdown_waits_for_the_repack_in_flight() -> Result<()> {
    // Drains of a shutdown without a repack stream, and with a repack in flight.
    let mut drains = Vec::new();
    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        on_rig(boundary, boundary.is_online(), |rig| {
            rig.step(&[(1, FIRST), (2, SECOND)], true)?;
            if boundary.is_online() {
                rig.fixture.hold_device_events(rig.library, 0, true)?;
                until("a repack", || {
                    rig.h.wave.tick_online_cache()?;
                    Ok(rig.telemetry()?.repacks_started > 0)
                })?;
                rig.h.wave.tick_online_cache()?;
                assert_eq!(rig.telemetry()?.swaps_committed, 0, "the repack is still in flight");
            }
            let before = rig.fixture.events()?.len();
            rig.h.wave.retire_link();
            drains.push(rig.fixture.events()?[before..].matches('S').count());
            assert!(!rig.h.wave.has_link());
            rig.fixture.hold_device_events(rig.library, 0, false)
        })?;
    }
    assert_eq!(drains[1], drains[0] + 1, "the repack's stream is drained before the Sparks' link goes");
    Ok(())
}
