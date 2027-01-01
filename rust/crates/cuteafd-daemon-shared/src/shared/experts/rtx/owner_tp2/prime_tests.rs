//! What startup and the steps launch of the routed experts that two cards reduce onto one, over the stub library.

use super::*;
use anyhow::Context;
use crate::shared::{experts::{qwen4_moe::ResidentExperts, rtx::{qwen4_moe::Qwen4MoeRank, ExpertInput, PartialDtype, Routes,
    RtxExpertLayer, RtxShard}}, memory::{device::Stream, TEST}, peer_split::RankDevice};
use cuteafd_ffi::{native_library_lifetime_fixture::Fixture, qwen4_moe::Declaration};
use std::{cell::RefCell, rc::Rc};

const HIDDEN: usize = 64;
const TOPK: usize = 2;
const LAYERS: [usize; 2] = [3, 5];
const ROWS: usize = 2752;
const DECODE_ROWS: usize = 64;
/// What a lane of INT8 decode and 2752-row prefill binds.
const CAPACITIES: [usize; 7] = [1, 16, 64, 256, 1024, 2048, ROWS];

fn steps() -> [(UsagePhase, usize); 7] {
    CAPACITIES.map(|rows| (if rows > DECODE_ROWS { UsagePhase::Prefill } else { UsagePhase::Decode }, rows))
}

type Ran = Rc<RefCell<Vec<(UsagePhase, usize, usize)>>>;

/// One card's half, whose layers each have a set of programs of their own. It notes the steps it runs: phase, layer, rows.
struct TwoSets<'a> {
    rank: u8,
    wire: bool,
    output: Allocation<'a>,
    ran: Ran,
    /// The launch that fails, if any.
    fails: Option<usize>,
    fixture: &'a Fixture,
    event: unsafe extern "C" fn(std::ffi::c_char),
}

impl RtxExpertLayer for TwoSets<'_> {
    fn shard(&self) -> RtxShard { RtxShard::Tp2 { rank: self.rank } }
    fn partial(&self) -> PartialDtype { if self.wire { PartialDtype::F32 } else { PartialDtype::Bf16 } }
    fn uses_fp8_input(&self) -> bool { self.wire }
    fn layers(&self) -> &[usize] { &LAYERS }
    fn prime_layers(&self) -> Vec<usize> { LAYERS.to_vec() }
    fn prime_steps(&self, rows: usize) -> Vec<(UsagePhase, usize)> {
        assert_eq!(rows, ROWS, "the rows the lanes are admitted for");
        steps().to_vec()
    }
    fn device(&self) -> i32 { self.output.device.id }
    fn workspace_bytes(&self) -> usize { self.output.buffer.bytes }
    fn output(&self) -> *mut c_void { self.output.buffer.ptr }
    unsafe fn enqueue(&mut self, _: usize, _: usize, _: ExpertInput, _: Routes, _: *mut c_void, _: &mut dyn FnMut()) -> Result<()> {
        anyhow::bail!("startup must name each step's phase")
    }
    unsafe fn enqueue_phase(&mut self, phase: UsagePhase, layer: usize, rows: usize, input: ExpertInput, routes: Routes,
        _: *mut c_void, _: &mut dyn FnMut()) -> Result<()> {
        let (input, row) = match (self.wire, input) {
            (true, ExpertInput::Fp8K32(input)) => (input as usize, HIDDEN * 33 / 32),
            (false, ExpertInput::Bf16(input)) => (input as usize, HIDDEN * 2),
            _ => anyhow::bail!("the lane's input format"),
        };
        // Its own card's live memory, disjoint and wide enough for the most rows, whatever this step's are.
        let (ids, weights) = (routes.ids as usize, routes.weights as usize);
        ensure!(input + ROWS * row <= ids && ids + ROWS * TOPK * 4 <= weights, "the warm-up's operands overlap");
        for (at, bytes) in [(input, ROWS * row), (ids, ROWS * TOPK * 4), (weights, ROWS * TOPK * 4)] {
            let extent = self.fixture.device_extent(self.output.device.library, at)?;
            ensure!(extent.is_some_and(|(device, held)| device == self.output.device.id && held >= bytes), "{bytes} bytes: {extent:?}");
        }
        self.ran.borrow_mut().push((phase, layer, rows));
        // SAFETY: the fixture's export takes any character.
        unsafe { (self.event)(b'e' as std::ffi::c_char); }
        ensure!(self.fails != Some(self.ran.borrow().len()), "a launch failed");
        Ok(())
    }
}

/// The stub for two cards, whose copies and sums compute nothing.
fn cards(fixture: &Fixture) -> Result<NativeLibrary> {
    let library = fixture.load()?;
    for id in 0..2 { fixture.configure_memory(&library, id, 1 << 30)?; }
    fixture.configure_device_flags(&library, 0)?;
    fixture.peer_ordering_model(&library)?;
    fixture.extent_only(&library)?;
    Ok(library)
}

/// Startup launches every program that each set binds, on both cards, before either can wait for the other. Each card is
/// drained behind its launches, and nothing is allocated for them.
#[test]
fn startup_launches_every_set_of_expert_programs_on_both_cards() -> Result<()> {
    for wire in [false, true] {
        let fixture = Fixture::build_for_tests()?;
        let library = cards(&fixture)?;
        let devices = [0, 1].map(|id| Device { library: &library, id });
        let streams = [Stream::new(devices[0])?, Stream::new(devices[1])?];
        let ranks = [0, 1].map(|rank| RankDevice { device: devices[rank].id, stream: streams[rank].raw });
        let ran = [0, 1].map(|_| Ran::default());
        let lane = |rank: usize| -> Result<Box<dyn RtxExpertLayer + '_>> { Ok(Box::new(TwoSets { rank: rank as u8, wire,
            output: Allocation::new(devices[rank], ROWS * HIDDEN * 4, TEST)?, ran: ran[rank].clone(), fails: None,
            fixture: &fixture, event: Fixture::event_emitter(&library)? })) };
        let (before, drained) = (fixture.events()?.len(), fixture.peer_syncs(&library)?.len());
        let owner = OwnerTp2::new(&library, ranks, [lane(0)?, lane(1)?], HIDDEN, TOPK, ROWS, DECODE_ROWS, wire, "test")?;

        let every: Vec<_> = LAYERS.into_iter().flat_map(|layer| steps().map(|(phase, rows)| (phase, layer, rows))).collect();
        for (rank, ran) in ran.iter().enumerate() { assert_eq!(*ran.borrow(), every, "card {rank}, wire {wire}"); }
        // `D` allocates on a card, `e` is an expert launch, `p` and `w` push to the other card and wait for it, `s` drains one:
        // behind the experts, then behind the sum that follows them.
        let steps: String = fixture.events()?[before..].chars().filter(|event| "Depws".contains(*event)).collect();
        let first = steps.find('e').context("no expert was launched")?;
        assert!(!steps[..first].contains(['p', 'w']), "{steps}");
        assert_eq!(steps[first..], format!("{}ss", "e".repeat(every.len())).repeat(2), "wire {wire}");
        let on = |rank: usize| streams[rank].raw as usize;
        let syncs = fixture.peer_syncs(&library)?;
        assert_eq!(syncs[drained..], [on(0), on(0), on(1), on(1)]);
        drop(owner);
    }
    Ok(())
}

/// A launch that fails on either card ends startup, and both cards are drained before the operands go.
#[test]
fn a_failed_warm_up_drains_both_cards_before_it_frees_the_operands() -> Result<()> {
    for card in 0..2 {
        let fixture = Fixture::build_for_tests()?;
        let library = cards(&fixture)?;
        let devices = [0, 1].map(|id| Device { library: &library, id });
        let streams = [Stream::new(devices[0])?, Stream::new(devices[1])?];
        let ranks = [0, 1].map(|rank| RankDevice { device: devices[rank].id, stream: streams[rank].raw });
        let lane = |rank: usize| -> Result<Box<dyn RtxExpertLayer + '_>> { Ok(Box::new(TwoSets { rank: rank as u8, wire: false,
            output: Allocation::new(devices[rank], ROWS * HIDDEN * 2, TEST)?, ran: Ran::default(),
            fails: (rank == card).then_some(3), fixture: &fixture, event: Fixture::event_emitter(&library)? })) };
        let error = OwnerTp2::new(&library, ranks, [lane(0)?, lane(1)?], HIDDEN, TOPK, ROWS, DECODE_ROWS, false, "test").err()
            .context("startup went on")?;
        assert!(error.to_string().contains("a launch failed"), "{error:#}");
        let events = fixture.events()?;
        let after = &events[events.rfind('e').context("no expert was launched")?..];
        let freed = after.find('d').context("nothing was freed")?;
        assert!(after[..freed].matches('s').count() >= 2, "card {card}: {after}");
        let syncs = fixture.peer_syncs(&library)?;
        for stream in &streams { assert!(syncs.contains(&(stream.raw as usize)), "card {card}"); }
    }
    Ok(())
}

/// One card's half that notes how each step after startup names its phase.
struct Named<'a> {
    rank: u8,
    output: Allocation<'a>,
    ran: Rc<RefCell<Vec<(Option<UsagePhase>, usize)>>>,
}

impl RtxExpertLayer for Named<'_> {
    fn shard(&self) -> RtxShard { RtxShard::Tp2 { rank: self.rank } }
    fn partial(&self) -> PartialDtype { PartialDtype::Bf16 }
    fn uses_fp8_input(&self) -> bool { false }
    fn layers(&self) -> &[usize] { &LAYERS }
    fn device(&self) -> i32 { self.output.device.id }
    fn workspace_bytes(&self) -> usize { self.output.buffer.bytes }
    fn output(&self) -> *mut c_void { self.output.buffer.ptr }
    unsafe fn enqueue(&mut self, _: usize, rows: usize, _: ExpertInput, _: Routes, _: *mut c_void, _: &mut dyn FnMut()) -> Result<()> {
        self.ran.borrow_mut().push((None, rows));
        Ok(())
    }
    unsafe fn enqueue_phase(&mut self, phase: UsagePhase, _: usize, rows: usize, _: ExpertInput, _: Routes, _: *mut c_void,
        _: &mut dyn FnMut()) -> Result<()> {
        self.ran.borrow_mut().push((Some(phase), rows));
        Ok(())
    }
}

/// The planes of one step on its owning card: input, routes, shared rows and output.
struct Step<'a>([Allocation<'a>; 5]);

impl<'a> Step<'a> {
    fn new(device: Device<'a>, rows: usize, hidden: usize, topk: usize) -> Result<Self> {
        let plane = |row: usize| Allocation::new(device, rows * row, TEST);
        Ok(Self([plane(hidden * 2)?, plane(topk * 4)?, plane(topk * 4)?, plane(hidden * 2)?, plane(hidden * 2)?]))
    }
    fn routes(&self) -> Routes { Routes { ids: self.0[1].buffer.ptr, weights: self.0[2].buffer.ptr } }
    /// A decode (or verify) or a prefill step of `rows` rows.
    fn run(&self, pair: &mut OwnerTp2<'_>, phase: UsagePhase, owner: usize, layer: usize, rows: usize) -> Result<()> {
        let (input, shared, output) = (self.0[0].buffer.ptr, self.0[3].buffer.ptr, self.0[4].buffer.ptr);
        // SAFETY: the owner's disjoint planes hold the most rows and outlive both streams, which the stub runs at once.
        unsafe { match phase {
            UsagePhase::Decode => pair.enqueue(owner, layer, rows, input, self.routes(), shared, output),
            UsagePhase::Prefill => pair.enqueue_prefill(owner, layer, rows, input, self.routes(), shared, output),
        } }
    }
}

/// Decode and prefill steps name their phase to both cards' lanes, whatever their rows and whichever card owns them. The
/// steps of a family that doesn't tell them apart name none.
#[test]
fn every_step_names_its_phase_to_both_cards() -> Result<()> {
    use UsagePhase::{Decode, Prefill};
    let fixture = Fixture::build_for_tests()?;
    let library = cards(&fixture)?;
    let devices = [0, 1].map(|id| Device { library: &library, id });
    let streams = [Stream::new(devices[0])?, Stream::new(devices[1])?];
    let ranks = [0, 1].map(|rank| RankDevice { device: devices[rank].id, stream: streams[rank].raw });
    let ran = [0, 1].map(|_| Rc::new(RefCell::new(Vec::new())));
    let lane = |rank: usize| -> Result<Box<dyn RtxExpertLayer + '_>> { Ok(Box::new(Named { rank: rank as u8,
        output: Allocation::new(devices[rank], ROWS * HIDDEN * 2, TEST)?, ran: ran[rank].clone() })) };
    let mut pair = OwnerTp2::new(&library, ranks, [lane(0)?, lane(1)?], HIDDEN, TOPK, ROWS, DECODE_ROWS, false, "test")?;
    for owner in 0..2 {
        for ran in &ran { ran.borrow_mut().clear(); }
        let step = Step::new(devices[owner], ROWS, HIDDEN, TOPK)?;
        for (phase, rows) in [(Decode, 1), (Decode, DECODE_ROWS), (Prefill, 5), (Prefill, ROWS)] {
            step.run(&mut pair, phase, owner, LAYERS[0], rows)?;
        }
        // SAFETY: as in `Step::run`.
        unsafe { pair.enqueue_routed(owner, LAYERS[0], 5, step.0[0].buffer.ptr, step.routes(), step.0[4].buffer.ptr)?; }
        for ran in &ran {
            assert_eq!(*ran.borrow(), [(Some(Decode), 1), (Some(Decode), DECODE_ROWS), (Some(Prefill), 5), (Some(Prefill), ROWS),
                (None, 5)], "owner {owner}");
        }
        for stream in &streams { stream.drain()?; }
    }
    Ok(())
}

/// The native Qwen4 MoE experts bind a decode and a prefill program, or one for both. Startup launches what they bind, on
/// one card and on two, and on two each step then runs its phase's program, whatever its rows.
#[test]
fn qwen4_moe_launches_its_decode_and_its_prefill_program_at_startup_and_by_phase() -> Result<()> {
    const LAYER: usize = 7;
    let (hidden, topk) = (2048, 8);
    let base: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../../cuteafd-ffi/tests/fixtures/qwen4moe_sm120_r64_u1_n205.json"))?;
    for cards_used in [1usize, 2] { for capacities in [&[64usize, 256][..], &[256]] {
        let fixture = Fixture::build_for_tests()?;
        let library = cards(&fixture)?;
        // Each card holds its share of the four units of all 256 experts.
        let units = 4 / cards_used;
        let entries = capacities.iter().map(|&capacity| {
            let mut geometry = base["geometry"]["rank_geometry"].clone();
            geometry["max_rows"] = capacity.into();
            geometry["units_per_expert"] = units.into();
            geometry["owned_units"] = (units * 256).into();
            let scratch = base["scratch_bytes_at_capacity"]["scratch"].as_u64().context("scratch")?;
            Ok(Declaration::from_receipt(120, &geometry, &format!("{capacity:064x}"), &format!("{:064x}", capacity + 1), scratch)?.record())
        }).collect::<Result<Vec<_>>>()?;
        fixture.register_programs(&library, &entries)?;
        fixture.accept_program_launches(&library)?;
        let programs = library.programs()?.with_manifest_value(serde_json::json!({"families": {}, "programs": entries}))?;
        let devices = [0, 1].map(|id| Device { library: &library, id });
        let streams = [Stream::new(devices[0])?, Stream::new(devices[1])?];
        let lane = |rank: usize| Qwen4MoeRank::new(ResidentExperts::test_resident_layer(devices[rank], &programs, LAYER, capacities,
            units, units * 256, (cards_used, rank))?);
        let rows = capacities[capacities.len() - 1];
        // Card, program and rows of each launch since the last look.
        let launched = || -> Result<Vec<_>> {
            let launched = fixture.program_launches(&library)?.iter()
                .map(|launch| (launch.device, capacities[launch.index as usize], launch.scalars[0] as usize)).collect();
            fixture.record_program_launches(&library)?;
            Ok(launched)
        };
        let every: Vec<_> = (0..cards_used as i32).flat_map(|card| capacities.iter().map(move |&capacity| (card, capacity, capacity))).collect();
        fixture.record_program_launches(&library)?;
        if cards_used == 1 {
            let mut lane = lane(0)?;
            let plane = |row: usize| Allocation::new(devices[0], rows * row, TEST);
            let (input, ids, weights) = (plane(hidden * 2)?, plane(topk * 4)?, plane(topk * 4)?);
            // SAFETY: initialized planes of the most rows on an idle stream, drained before they go.
            unsafe { crate::shared::experts::rtx::prime_programs(&mut lane, ExpertInput::Bf16(input.buffer.ptr),
                Routes { ids: ids.buffer.ptr, weights: weights.buffer.ptr }, rows, streams[0].raw)?; }
            streams[0].drain()?;
            assert_eq!(launched()?, every, "one card");
        } else {
            let ranks = [0, 1].map(|rank| RankDevice { device: devices[rank].id, stream: streams[rank].raw });
            let mut pair = OwnerTp2::new(&library, ranks, [Box::new(lane(0)?), Box::new(lane(1)?)], hidden, topk, rows, 64, false, "qwen4moe")?;
            assert_eq!(launched()?, every, "two cards");
            for owner in 0..2 {
                let step = Step::new(devices[owner], rows, hidden, topk)?;
                for (phase, program, most) in [(UsagePhase::Decode, capacities[0], 64), (UsagePhase::Prefill, rows, rows)] {
                    for live in [1, 5, 16, most] {
                        step.run(&mut pair, phase, owner, LAYER, live)?;
                        assert_eq!(launched()?, [owner, 1 - owner].map(|card| (card as i32, program, live)), "{phase:?}, {live} rows");
                    }
                }
                for stream in &streams { stream.drain()?; }
            }
        }
    } }
    Ok(())
}
