//! Pure-CPU unit & integration tests for `#1520` Step 3 online expert cache.

use super::*;
use crate::shared::experts::pull::{Board, ExpertKey, Failure, PullError, Share, State, Ticket};
use crate::shared::experts::pull_link::RANK_WORDS;
use crate::shared::experts::pull_ring;
use crate::shared::fitq2_staging::{stage_routed_layer, HostArenaSink};
use anyhow::{bail, Result};
use cuteafd_core::expert_balance::Placement;
use cuteafd_core::expert_cache::{
    build_resident_bitset, EXPERT_EXPORT_RING_ARENA_BYTES, PULL_STATUS_RANK_WORDS,
};
use cuteafd_loader_placement::{
    formats::{
        fitq2::{
            plan_partial_routed_layer_staging, plan_routed_layer_staging_ep, ExpertTileOrder,
        },
        fitq2_writer_fixture::materialize_fitq2_writer_3code,
    },
    plan::checkpoint::{CheckpointView, CoreView},
    V41Exl3Layer, V41Exl3ResidentBuffer, V41Exl3Residency,
};
use cuteafd_loader_io::Exl3Codebook;
use cuteafd_transport::ExpertProtocolV2RouteEntry;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

const CODE_FQ4: u32 = 4;
const CODE_FQ6: u32 = 6;
const TEST_H: usize = 128;
const TEST_I: usize = 256;
const TEST_WORLD: usize = 2;

#[test]
fn core_online_constants_match_1518_transport_constants() {
    assert_eq!(PULL_STATUS_RANK_WORDS, RANK_WORDS);
    assert_eq!(EXPERT_EXPORT_RING_ARENA_BYTES, pull_ring::ARENA as u64);
}

#[test]
fn wave_route_observer_deduplicates_distinct_experts_and_counts_hot_cold() -> Result<()> {
    let obs = WaveRouteObserver::new(vec![5, 3], 16)?;
    assert_eq!(obs.layer_ids(), &[3, 5]);
    // 2 rows x topk=4 on layer 3: expert 2 appears 3 times across rows -> counts as 1 distinct wave hit!
    let routes = vec![
        ExpertProtocolV2RouteEntry { row_index: 0, expert_id: 2, gate_weight: 0.25 },
        ExpertProtocolV2RouteEntry { row_index: 0, expert_id: 7, gate_weight: 0.25 },
        ExpertProtocolV2RouteEntry { row_index: 0, expert_id: 2, gate_weight: 0.25 },
        ExpertProtocolV2RouteEntry { row_index: 0, expert_id: 9, gate_weight: 0.25 },
        ExpertProtocolV2RouteEntry { row_index: 1, expert_id: 2, gate_weight: 0.5 },
        ExpertProtocolV2RouteEntry { row_index: 1, expert_id: 11, gate_weight: 0.2 },
        ExpertProtocolV2RouteEntry { row_index: 1, expert_id: 7, gate_weight: 0.2 },
        ExpertProtocolV2RouteEntry { row_index: 1, expert_id: 15, gate_weight: 0.1 },
    ];
    // row 0: bits 1,3 cold (2 cold, 2 hot); row 1: bits 0,1,2 cold (3 cold, 1 hot) => total 5 cold, 3 hot.
    let masks = [0b1010u32, 0b0111u32];
    obs.record_masked_wave(3, 4, &routes, &masks);
    // Untracked layer ignored safely.
    obs.record_masked_wave(99, 4, &routes, &masks);

    let mut batch = RouteDeltaBatch::default();
    obs.drain_deltas(&mut batch);
    assert_eq!(batch.observed_waves, 1);
    assert_eq!(batch.hot_routes, 3);
    assert_eq!(batch.cold_routes, 5);
    assert_eq!(batch.layers.len(), 1);
    assert_eq!(batch.layers[0].0, 3);
    assert_eq!(batch.layers[0].1, 1);
    assert_eq!(batch.layers[0].2, vec![(2, 1), (7, 1), (9, 1), (11, 1), (15, 1)]);

    // Second drain is empty.
    obs.drain_deltas(&mut batch);
    assert_eq!(batch.observed_waves, 0);
    assert!(batch.layers.is_empty());

    // Split prefill waves have counters of their own (#1645).
    assert!(obs.for_phase(true).is_none());
    let obs = Arc::new(obs);
    let coordinator = Arc::clone(&obs); // as the driver hands it out before prefill is enabled
    obs.enable_prefill()?;
    assert!(obs.enable_prefill().is_err());
    obs.for_phase(true).unwrap().record_masked_wave(3, 4, &routes, &masks);
    assert_eq!((obs.totals(), obs.prefill().unwrap().totals()), ((0, 0, 0), (3, 5, 1)));
    assert_eq!(coordinator.buffered(3, 2), 0, "a prefill wave is no use of a swapped expert in decode");
    obs.for_phase(false).unwrap().record_masked_wave(5, 4, &routes, &masks);
    assert_eq!(coordinator.buffered(5, 2), 1, "the coordinator counts on the observer the waves are recorded in");
    obs.drain_deltas(&mut batch);
    assert_eq!((batch.observed_waves, batch.layers[0].0), (1, 5));
    assert_eq!(obs.prefill().unwrap().totals(), (3, 5, 1), "the decode drain leaves prefill alone");
    Ok(())
}

/// A prefill call that fails still ends its step of the map, and its own error is the one that is reported.
#[test]
fn an_online_step_ends_also_when_its_work_fails() {
    for (work, end, error) in [(true, true, None), (false, true, Some("work")), (true, false, Some("end")), (false, false, Some("work"))] {
        let done = |ok: bool, name: &'static str| if ok { Ok(()) } else { Err(anyhow::anyhow!(name)) };
        let mut log = Vec::new();
        let result = in_online_step(&mut log, |log| { log.push(0); Ok(7) }, |log| { log.push(1); done(work, "work") },
            |log, step| { log.push(step); done(end, "end") });
        assert_eq!(result.err().map(|error| error.to_string()).as_deref(), error);
        assert_eq!(log, [0, 1, 7]);
    }
}

/// The second bitset is `resident & wanted`; a new wanted set or resident map reaches it when the driver publishes,
/// and a layer without a card share sends its prefill wave whole (#1645).
#[test]
fn prefill_share_follows_the_resident_map_and_the_wanted_set() -> Result<()> {
    let table = |bytes: &[u8]| bytes.chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
    let resident = [0b1011u64, 1 << 63, 0, 0, u64::MAX, u64::MAX];
    let mut host = resident.iter().flat_map(|w| w.to_le_bytes()).chain([0; 48]).collect::<Vec<u8>>();
    let layers = [(3usize, 0usize, true), (4, 16, true), (9, 32, false)];
    let mut share = PrefillShare::all(&mut host, 48, 2, layers)?;
    assert_eq!(table(&host[48..]), resident);
    assert_eq!([3, 4, 9, 5].map(|layer| share.device_offset(layer)), [Some(48), None, Some(80), None]);

    // The set changes at the next publication, not before.
    fn all_held(resident: &[u64]) -> Placement<'_> { Placement { resident, on_sparks: &[u64::MAX; 2] } }
    share.set_wanted(3, &[0b0110, 0])?;
    assert_eq!(share.device_offset(3), Some(48));
    assert_eq!(share.due(&[]), BTreeSet::from([3]));
    assert_eq!(share.due(&[4, 3]), BTreeSet::from([3, 4]), "a changed map brings its layer along");
    let mut staged = [0u8; 16];
    assert_eq!(share.publish(3, &all_held(&resident[..2]), &mut staged)?, 48);
    assert_eq!(table(&staged), [0b0010, 0]);
    assert!(share.due(&[]).is_empty());
    // An expert that leaves the card leaves the set, and one that arrives joins it if it is wanted.
    share.publish(3, &all_held(&[0b1001, 0]), &mut staged)?;
    assert_eq!((table(&staged), share.device_offset(3)), (vec![0, 0], None));
    share.publish(3, &all_held(&[0b1100, 0]), &mut staged)?;
    assert_eq!((table(&staged), share.device_offset(3)), (vec![0b0100, 0], Some(48)));
    share.publish(4, &all_held(&[1, 0]), &mut staged)?;
    assert_eq!((table(&staged), share.device_offset(4)), (vec![1, 0], Some(64)));

    // What no Spark holds is computed on the card, whatever is wanted.
    let card_only = Placement { resident: &[0b1101, 0], on_sparks: &[!0b1001, u64::MAX] };
    share.publish(3, &card_only, &mut staged)?;
    assert_eq!((table(&staged), share.table(3, &card_only).unwrap().1), (vec![0b1101, 0], staged.to_vec()));

    share.set_wanted(3, &[0b0110, 0])?;
    assert!(share.due(&[]).is_empty(), "the same set changes nothing");
    for (layer, words) in [(3, 1), (9, 2), (5, 2)] {
        assert!(share.set_wanted(layer, &vec![0; words]).is_err(), "layer {layer}, {words} words");
    }
    assert!(PrefillShare::all(&mut host, 40, 2, layers).is_err(), "tables overlap");
    assert!(PrefillShare::all(&mut host[..88], 48, 2, layers).is_err(), "table outside the buffer");
    // Extents that do not fit in a `usize` are refused like any other: the words, a layer's end, the end in the buffer.
    for (table_offset, words, bitset_offset) in
        [(48, usize::MAX / 8 + 1, 0), (48, 2, usize::MAX - 7), (usize::MAX - 7, 2, 0)]
    {
        let refused = PrefillShare::all(&mut host, table_offset, words, [(3, bitset_offset, true)]);
        assert!(refused.is_err(), "table {table_offset}, {words} words, offset {bitset_offset}");
    }
    Ok(())
}

#[test]
fn arm3_policy_capped_swaps_rank_within_fixed_spark_groups() -> Result<()> {
    let codes = ExpertCodePair { fc1_marker: CODE_FQ4, fc2_marker: CODE_FQ4 };
    let keys = |groups| policy::SwapPoolKey::uniform_layer(vec![codes; 7], groups);
    assert!(keys(Some(0)).is_err());
    assert!(keys(Some(8)).is_err());

    // Highest-scoring cold expert 6 and lowest-scoring resident 1 are
    // in different groups for both EP2 (split after 3) and EP3 (interleaved).
    let choose = |groups, blocked: &BTreeSet<_>| -> Result<_> {
        let spec = LayerPolicySpec {
            layer_id: 3,
            total_experts: 7,
            expert_pools: keys(groups)?.into_iter().map(Some).collect(),
            initial_resident: vec![0, 1, 4],
        };
        let mut policy = AdaptivePerLayerPolicy::new(Default::default(), &[spec], 0)?;
        policy.observe_layer(3, 0, 30, &[(0, 2), (2, 12), (4, 1), (5, 10), (6, 30)]);
        let (swaps, stalled) = policy.choose_swaps(0, 4, blocked);
        Ok((swaps.into_iter().map(|d| (d.promote_expert, d.evict_expert, d.pool.spark_ep_rank))
            .collect::<Vec<_>>(), stalled))
    };
    let free = BTreeSet::new();
    assert_eq!(choose(None, &free)?, (vec![(6, 1, None)], 0));
    assert_eq!(choose(Some(1), &free)?, (vec![(6, 1, Some(0))], 0));
    assert_eq!(choose(Some(2), &free)?, (vec![(6, 4, Some(1)), (2, 1, Some(0))], 0));
    assert_eq!(choose(Some(3), &free)?, (vec![(6, 0, Some(0))], 0));
    let blocked = BTreeSet::from([(3, keys(Some(2))?[4])]);
    assert_eq!(choose(Some(2), &blocked)?, (vec![(2, 1, Some(0))], 1));
    Ok(())
}

#[test]
fn arm3_policy_ewma_hysteresis_hold_budget_mixed_codes_and_deterministic_tie_break() -> Result<()> {
    let fq4 = ExpertCodePair { fc1_marker: CODE_FQ4, fc2_marker: CODE_FQ4 };
    let fq6 = ExpertCodePair { fc1_marker: CODE_FQ6, fc2_marker: CODE_FQ6 };
    // Layer 3: 6 experts: 0..4 are fq4 (0,1 resident; 2,3 cold), 4..6 are fq6 (4 resident; 5 cold).
    let spec_l3 = LayerPolicySpec {
        layer_id: 3,
        total_experts: 6,
        expert_pools: [fq4, fq4, fq4, fq4, fq6, fq6].map(|c| Some(c.uniform())).into(),
        initial_resident: vec![0, 1, 4],
    };
    let spec_l4 = LayerPolicySpec {
        layer_id: 4,
        total_experts: 4,
        expert_pools: vec![Some(fq4.uniform()); 4],
        initial_resident: vec![0, 1],
    };
    let cfg = OnlinePolicyConfig {
        base_hysteresis: 1.35,
        min_hold_ns: 2_000_000_000,
        max_swaps_per_step: 2,
        ..Default::default()
    };
    let mut pol = AdaptivePerLayerPolicy::new(cfg, &[spec_l3, spec_l4], 0)?;

    // Give resident 0,1 score 10.0; cold 2 score 13.0 (ratio 1.30 < 1.35 -> MUST NOT swap!).
    pol.observe_layer(3, 0, 10, &[(0, 10), (1, 10), (2, 13)]);
    let none = pol.select_swaps(0, 4, &BTreeSet::new());
    assert!(none.is_empty(), "ratio 1.30 < 1.35 hysteresis must block swap");

    // Push cold 2 AND cold 3 to 14 (ratio 1.40 > 1.35). Deterministic tie-break must promote
    // lower expert_id (2) and evict higher resident expert_id (1)!
    pol.observe_layer(3, 0, 1, &[(2, 1), (3, 14)]);
    // Also give fq6 cold expert 5 score 5 vs resident 4 score 0 -> must match ONLY fq6 victim 4!
    pol.observe_layer(3, 0, 1, &[(5, 5)]);
    // And layer 4 cold 2 score 20 vs resident 0,1 score 0 -> highest gain across layers!
    pol.observe_layer(4, 0, 1, &[(2, 20)]);

    // Budget capped at max_swaps_per_step = 2: picks L4(2->1, gain 20) and L3 fq6(5->4, gain 5)
    // ahead of L3 fq4(2->1, gain 4)!
    let picks = pol.select_swaps(0, 4, &BTreeSet::new());
    assert_eq!(picks.len(), 2);
    assert_eq!((picks[0].layer_id, picks[0].promote_expert, picks[0].evict_expert, picks[0].pool.codes), (4, 2, 1, fq4));
    assert_eq!((picks[1].layer_id, picks[1].promote_expert, picks[1].evict_expert, picks[1].pool.codes), (3, 5, 4, fq6));

    // Commit L4(2 -> evict 1) at t = 1s: expert 2 is now held until t = 3s.
    pol.commit_swap(4, 2, 1, 1_000_000_000, false, (0, 0));
    // Give resident 0 huge score so expert 2 is the lowest resident on L4, and make cold 3 huge at t=2s.
    pol.observe_layer(4, 2_000_000_000, 1, &[(0, 100), (3, 50)]);
    let during_hold = pol.select_swaps(2_000_000_000, 4, &BTreeSet::new());
    assert!(
        !during_hold.iter().any(|d| d.layer_id == 4 && d.evict_expert == 2),
        "newly promoted expert 2 must be protected during min_hold_ns"
    );
    // After hold expires (t = 3.1s), expert 2 becomes evictable cleanly!
    let after_hold = pol.select_swaps(3_100_000_000, 4, &BTreeSet::new());
    assert!(after_hold.iter().any(|d| d.layer_id == 4 && d.promote_expert == 3 && d.evict_expert == 2));

    // Verify dual-timescale decay works monotonically.
    let s_before = pol.expert_score(4, 3).unwrap();
    pol.observe_layer(4, 13_100_000_000, 0, &[]);
    let s_after = pol.expert_score(4, 3).unwrap();
    assert!(s_after > 0.0 && s_after < s_before * 0.5);
    Ok(())
}

// ---------------------------------------------------------------------------
// Synthetic mock #1518 transport + mock GPU repack harness for fault injection
// ---------------------------------------------------------------------------

pub(super) fn make_synthetic_layer_init(
    layer_id: usize,
    total_experts: usize,
    initial_resident: &[usize],
    bitset_device_offset: usize,
) -> (MasterLayerInit, Fitq2TargetGeometry) {
    let fq4 = ExpertCodePair { fc1_marker: CODE_FQ4, fc2_marker: CODE_FQ4 };
    let cap = initial_resident.len();
    let mut desc = vec![-1i32; 3 * total_experts];
    for (local, &eid) in initial_resident.iter().enumerate() {
        desc[eid] = local as i32;
        desc[total_experts + eid] = local as i32;
        desc[2 * total_experts + eid] = local as i32;
    }
    let bitset = build_resident_bitset(total_experts, initial_resident).unwrap();
    let mk_buf = |name: &str, bytes: usize| V41Exl3ResidentBuffer {
        name: name.into(),
        bytes,
        initial_words: Vec::new(),
    };
    let layout = V41Exl3Residency {
        layer: V41Exl3Layer::Backbone(layer_id),
        world: 1,
        rank: 0,
        ep_groups: 1,
        ep_rank: 0,
        total_experts,
        codebook: Exl3Codebook::FitqF32,
        ergo_unit_major: false,
        ergo_spark_grouped: false,
        fitq2_abi: Default::default(),
        partial_residency: true,
        resident_bitset: Some(bitset.clone()),
        intermediate_start: 0,
        experts: total_experts,
        intermediate: TEST_I,
        tiers: vec![CODE_FQ4 as usize],
        projection_counts: vec![[cap, cap, cap]],
        unit_map: None,
        buffers: vec![
            mk_buf("gate_suh", total_experts * TEST_H * 2),
            mk_buf("up_suh", total_experts * TEST_H * 2),
            mk_buf("down_svh", total_experts * TEST_H * 2),
            mk_buf("intermediate_rotations", total_experts * 3 * TEST_I * 2),
            mk_buf("descriptor_map", 3 * total_experts * 4),
        ],
        loads: Vec::new(),
    };
    let geom = Fitq2TargetGeometry {
        layer_id,
        world: 1,
        rank: 0,
        hidden: TEST_H,
        global_intermediate: TEST_I,
        local_intermediate: TEST_I,
        intermediate_offset: 0,
        experts: total_experts,
        gated: true,
        tile_order: ExpertTileOrder::InputMajor,
        tiers: vec![CODE_FQ4 as usize],
        projection_counts: vec![[cap, cap, cap]],
    };
    (
        MasterLayerInit {
            layer_id,
            layout,
            gated: true,
            expert_codes: vec![fq4; total_experts],
            descriptor_map: desc,
            resident_bitset: bitset,
            spark_resident: None,
            bitset_device_offset,
        },
        geom,
    )
}

#[test]
fn width_classes_partition_victims_and_stalls_even_with_identical_codes() -> Result<()> {
    use policy::{SwapPoolKey, WidthClass};
    let codes = ExpertCodePair { fc1_marker: CODE_FQ4, fc2_marker: CODE_FQ4 };
    let key = |n| SwapPoolKey { width_class: WidthClass::Compact(std::num::NonZeroUsize::new(n).unwrap()), ..codes.uniform() };
    let (small, large) = (key(4), key(8));
    let spec = LayerPolicySpec {
        layer_id: 3,
        total_experts: 8,
        // Fixed resident 2 and cold source 5 have no reserve. The uniform
        // resident and large cold candidate must never be paired either.
        expert_pools: vec![Some(large), Some(small), None, Some(small), Some(large), None,
            Some(codes.uniform()), Some(codes.uniform())],
        initial_resident: vec![0, 1, 2, 6],
    };
    let mut policy = AdaptivePerLayerPolicy::new(
        OnlinePolicyConfig { max_swaps_per_step: 3, ..Default::default() }, &[spec], 0,
    )?;
    policy.observe_layer(3, 0, 10, &[(3, 5), (4, 9), (5, 10), (7, 3)]);
    let (picks, stalls) = policy.choose_swaps(0, 3, &[(3, large)].into());
    assert_eq!(stalls, 1);
    assert_eq!(picks.iter().map(|d| (d.pool, d.promote_expert, d.evict_expert)).collect::<Vec<_>>(),
        [(small, 3, 1), (codes.uniform(), 7, 6)]);
    let all_blocked = [(3, small), (3, large), (3, codes.uniform())].into();
    assert_eq!(policy.choose_swaps(0, 3, &all_blocked), (vec![], 3));
    Ok(())
}

#[test]
fn zero_slack_keeps_startup_map_and_uniform_slots_reject_compact_requests() -> Result<()> {
    use policy::{SwapPoolKey, WidthClass};
    let (init, _) = make_synthetic_layer_init(3, 6, &[0, 1, 2], 0);
    let key = init.expert_codes[0].uniform();
    let mut master = MasterResidentTable::new(vec![init], 0)?;
    assert_eq!(master.layer(3).unwrap().resident_experts(), vec![0, 1, 2]);
    assert_eq!(master.pools_without_free_slots(), [(3, key)].into());
    assert!(master.reserve_dest_bundle(3, key)?.is_none());

    let (init, _) = make_synthetic_layer_init(3, 6, &[0, 1, 2], 0);
    let mut master = MasterResidentTable::new(vec![init], 2)?;
    let compact = SwapPoolKey { width_class: WidthClass::Compact(std::num::NonZeroUsize::new(4).unwrap()), ..key };
    assert!(master.reserve_dest_bundle(3, compact)?.is_none());
    let first = master.reserve_dest_bundle(3, key)?.unwrap();
    assert_eq!((first.fc1_local, first.fc2_local), (2, 2));
    master.release_unused_bundle(3, first)?;
    assert_eq!(master.reserve_dest_bundle(3, key)?.unwrap().fc2_local, 1);
    assert_eq!(master.reserve_dest_bundle(3, key)?, Some(first));
    Ok(())
}

struct MockPullTicket {
    ticket: Ticket,
    key: ExpertKey,
    offset: u64,
    state: State,
    cancel_calls: usize,
    close_calls: usize,
}

struct MockPullInner {
    board: Board,
    serial: u64,
    down: bool,
    share_bytes: u32,
    share_override: Option<Vec<Share>>,
    tickets: Vec<MockPullTicket>,
    /// Tracks active non-ended `(offset, ticket)` to panic immediately on ANY slot-range reuse!
    live_ranges: BTreeMap<u64, Ticket>,
    request_log: Vec<(ExpertKey, u64)>,
}

struct MockPullClient {
    inner: RefCell<MockPullInner>,
}

impl MockPullClient {
    fn new(share_bytes: u32) -> Self {
        Self {
            inner: RefCell::new(MockPullInner {
                board: Board::default(),
                serial: 0,
                down: false,
                share_bytes,
                share_override: None,
                tickets: Vec::new(),
                live_ranges: BTreeMap::new(),
                request_log: Vec::new(),
            }),
        }
    }

    fn set_state(&self, ticket: Ticket, state: State) {
        let mut inner = self.inner.borrow_mut();
        let mut remove_offset = None;
        if let Some(t) = inner.tickets.iter_mut().find(|t| t.ticket == ticket) {
            t.state = state;
            if state.ended() {
                remove_offset = Some(t.offset);
            }
        }
        if let Some(off) = remove_offset {
            inner.live_ranges.remove(&off);
        }
    }

    fn set_down(&self, down: bool) {
        self.inner.borrow_mut().down = down;
    }

    fn set_share_override(&self, shares: Option<Vec<Share>>) {
        self.inner.borrow_mut().share_override = shares;
    }

    fn last_ticket(&self) -> Ticket {
        self.inner.borrow().tickets.last().unwrap().ticket
    }

    fn close_calls(&self, ticket: Ticket) -> usize {
        self.inner
            .borrow()
            .tickets
            .iter()
            .find(|t| t.ticket == ticket)
            .map_or(0, |t| t.close_calls)
    }

    fn cancel_calls(&self, ticket: Ticket) -> usize {
        self.inner
            .borrow()
            .tickets
            .iter()
            .find(|t| t.ticket == ticket)
            .map_or(0, |t| t.cancel_calls)
    }

    fn request_count(&self) -> usize {
        self.inner.borrow().request_log.len()
    }
}

impl ExpertPullClient for MockPullClient {
    fn spark_world(&self) -> usize {
        TEST_WORLD
    }

    fn shares(&self, _key: ExpertKey) -> Result<Vec<Share>, PullError> {
        let inner = self.inner.borrow();
        if let Some(custom) = &inner.share_override {
            return Ok(custom.clone());
        }
        Ok((0..TEST_WORLD)
            .map(|r| Share {
                rank: r as u8,
                bytes: inner.share_bytes,
            })
            .collect())
    }

    fn request(&self, key: ExpertKey, offset: u64) -> Result<Ticket, PullError> {
        let mut inner = self.inner.borrow_mut();
        if inner.down {
            return Err(PullError::Down);
        }
        // Fail loudly if caller EVER tries to reuse a slot range whose prior ticket is not ended!
        if inner.live_ranges.contains_key(&offset) {
            panic!("SAFETY VIOLATION: reused staging offset {offset} while prior ticket still live/Cancelling!");
        }
        inner.serial += 1;
        let serial = inner.serial;
        let ticket = inner.board.open(serial).ok_or(PullError::Full)?;
        inner.live_ranges.insert(offset, ticket);
        inner.request_log.push((key, offset));
        inner.tickets.push(MockPullTicket {
            ticket,
            key,
            offset,
            state: State::Queued,
            cancel_calls: 0,
            close_calls: 0,
        });
        Ok(ticket)
    }

    fn state(&self, ticket: Ticket) -> State {
        self.inner
            .borrow()
            .tickets
            .iter()
            .find(|t| t.ticket == ticket)
            .map_or(State::Closed, |t| t.state)
    }

    fn cancel(&self, ticket: Ticket) {
        let mut inner = self.inner.borrow_mut();
        if let Some(t) = inner.tickets.iter_mut().find(|t| t.ticket == ticket) {
            t.cancel_calls += 1;
            if !t.state.ended() {
                t.state = State::Cancelling;
            }
        }
    }

    fn close(&self, ticket: Ticket) {
        let mut inner = self.inner.borrow_mut();
        if let Some(t) = inner.tickets.iter_mut().find(|t| t.ticket == ticket) {
            assert!(
                t.state.ended(),
                "SAFETY VIOLATION: close() called on non-ended ticket in state {:?}",
                t.state
            );
            t.close_calls += 1;
            t.state = State::Closed;
            inner.board.close(ticket);
        }
    }
}

struct MockRepack {
    next_fence: u64,
    ready: BTreeMap<u64, Result<bool>>,
    poll_counts: BTreeMap<u64, usize>,
    drain_ok: bool,
    fail_start: Option<bool>, // Some(true) = PostEnqueue, Some(false) = PreEnqueue
    started: Vec<(usize, u64, usize, usize)>,
}

impl MockRepack {
    fn new() -> Self {
        Self {
            next_fence: 1,
            ready: BTreeMap::new(),
            poll_counts: BTreeMap::new(),
            drain_ok: true,
            fail_start: None,
            started: Vec::new(),
        }
    }

    fn set_ready(&mut self, fence: u64, val: Result<bool>) {
        self.ready.insert(fence, val);
    }

    fn poll_count(&self, fence: u64) -> usize {
        self.poll_counts.get(&fence).copied().unwrap_or(0)
    }
}

impl RepackExecutor for MockRepack {
    fn start_repack(
        &mut self,
        slot: usize,
        slot_offset: u64,
        plan: &Fitq2RepackPlan,
    ) -> std::result::Result<u64, RepackStartError> {
        if let Some(post) = self.fail_start.take() {
            return if post {
                Err(RepackStartError::PostEnqueue(anyhow::anyhow!("injected post-enqueue event_record error")))
            } else {
                Err(RepackStartError::PreEnqueue(anyhow::anyhow!("injected pre-enqueue error")))
            };
        }
        let fence = self.next_fence;
        self.next_fence += 1;
        self.ready.insert(fence, Ok(false));
        self.started.push((slot, slot_offset, plan.layer_id, plan.expert_id));
        Ok(fence)
    }

    fn poll_repack(&mut self, fence_id: u64) -> Result<bool> {
        *self.poll_counts.entry(fence_id).or_default() += 1;
        // Mirror `GpuRepackExecutor::poll_repack`: consuming an `Ok(true)` fence removes it from
        // `active_fences`, so any accidental re-poll of the same `fence_id` fails with unknown fence.
        match self.ready.get(&fence_id) {
            Some(Ok(true)) => {
                self.ready.remove(&fence_id);
                Ok(true)
            }
            Some(Ok(false)) => Ok(false),
            Some(Err(e)) => bail!("{e}"),
            None => bail!("unknown repack fence_id {fence_id}"),
        }
    }

    fn drain_repack_fallback(&mut self, fence_id: u64) -> Result<()> {
        if self.drain_ok {
            self.ready.remove(&fence_id);
            Ok(())
        } else {
            bail!("injected repack drain failure")
        }
    }
}

fn make_coordinator(
    k_stage: usize,
    staging_slots: usize,
) -> Result<OnlineSwapCoordinator<MockPullClient, MockRepack>> {
    make_coordinator_of(k_stage, staging_slots, &[3, 4], 8, 4)
}

/// The first `residents` experts of every layer are on the card.
fn make_coordinator_of(
    k_stage: usize, staging_slots: usize, layers: &[usize], experts: usize, residents: usize,
) -> Result<OnlineSwapCoordinator<MockPullClient, MockRepack>> {
    let fq4 = ExpertCodePair { fc1_marker: CODE_FQ4, fc2_marker: CODE_FQ4 };
    let share_bytes = fitq2_spark_share_bytes(TEST_H, TEST_I, TEST_WORLD, true, fq4)? as u32;
    let total_pull = (share_bytes as u64) * (TEST_WORLD as u64);
    let (slot_stride, _) =
        cuteafd_core::expert_cache::online_pull_area_logical_bytes(total_pull, staging_slots)?;

    let resident: Vec<usize> = (0..residents).collect();
    let (inits, targets): (Vec<_>, BTreeMap<_, _>) = layers.iter().enumerate().map(|(index, &layer)| {
        let (init, target) = make_synthetic_layer_init(layer, experts, &resident, index * experts.div_ceil(64) * 8);
        (init, (layer, target))
    }).unzip();
    let master = MasterResidentTable::new(inits, k_stage)?;

    let cfg = OnlinePolicyConfig {
        base_hysteresis: 1.35,
        min_hold_ns: 0,
        retry_cooldown_ns: 5_000_000_000,
        max_in_flight: staging_slots,
        max_swaps_per_step: staging_slots,
        ..Default::default()
    };
    let pull = MockPullClient::new(share_bytes);
    OnlineSwapCoordinator::new(
        cfg,
        master,
        targets,
        2,
        staging_slots,
        slot_stride,
        TEST_WORLD,
        Some(pull),
        MockRepack::new(),
        0,
    )
}

#[test]
fn a_decision_waits_for_its_interval_while_pulls_and_commits_go_on() -> Result<()> {
    const MS: u64 = 1_000_000;
    let mut coord = make_coordinator(1, 2)?;
    coord.policy_mut().set_decide_every_ns(20 * MS);
    let hot = |layer, expert| RouteDeltaBatch { layers: vec![(layer, 1, vec![(expert, 9)])], ..Default::default() };
    assert!(coord.decision_due(MS));
    assert_eq!(coord.tick(MS, Some(&hot(3, 6)), |_| Ok(true))?.swaps_requested, 1);
    let ticket = coord.pull_client().unwrap().last_ticket();
    coord.pull_client().unwrap().set_state(ticket, State::Complete);
    assert!(!coord.decision_due(20 * MS));
    assert_eq!(coord.tick(5 * MS, Some(&hot(4, 6)), |_| Ok(true))?.swaps_requested, 0, "no decision yet");
    coord.repack_mut().set_ready(1, Ok(true));
    assert_eq!(coord.tick(6 * MS, None, |_| Ok(true))?.swaps_committed, 1, "a finished swap is published at once");
    assert_eq!(coord.tick(21 * MS, None, |_| Ok(true))?.swaps_requested, 1, "layer 4 at the next decision");
    Ok(())
}

/// The held decision (#1711): four slots, a layer and pool for each of them, a decision at most every 20 ms.
mod held_decision {
    use super::*;
    const MS: u64 = 1_000_000;
    type Coordinator = OnlineSwapCoordinator<MockPullClient, MockRepack>;

    /// Experts 4 to 7 of every layer in `layers` are used, the lower the more.
    fn hot(layers: std::ops::RangeInclusive<usize>) -> RouteDeltaBatch {
        RouteDeltaBatch { layers: layers.map(|layer| (layer, 1, vec![(4, 90), (5, 80), (6, 70), (7, 60)])).collect(), ..Default::default() }
    }
    fn land(coord: &Coordinator, most: usize) {
        for slot in coord.staging().states().iter().filter(|slot| matches!(slot, StagingSlotState::Pulling { ticket, .. }
            if !coord.pull_client().unwrap().state(*ticket).ended())).take(most) {
            let StagingSlotState::Pulling { ticket, .. } = slot else { unreachable!() };
            coord.pull_client().unwrap().set_state(*ticket, State::Complete);
        }
    }
    fn fences(coord: &Coordinator) -> Vec<u64> {
        coord.staging().states().iter().filter_map(|slot| match slot {
            StagingSlotState::Repacking { repack_fence_id, .. } => Some(*repack_fence_id),
            _ => None,
        }).collect()
    }
    fn finish(coord: &mut Coordinator) {
        for fence in fences(coord) { coord.repack_mut().set_ready(fence, Ok(true)); }
    }
    fn requested(coord: &mut Coordinator, now: u64, deltas: Option<&RouteDeltaBatch>) -> Result<usize> {
        Ok(coord.tick(now, deltas, |_| Ok(true))?.swaps_requested)
    }
    /// Two swaps ordered at 1 ms, landed at 25 ms: the state in which every decision used to find two of the four slots.
    fn two_landed() -> Result<Coordinator> {
        let mut coord = make_coordinator_of(2, 4, &[3, 4, 5, 6], 8, 4)?;
        coord.policy_mut().set_decide_every_ns(20 * MS);
        assert_eq!(requested(&mut coord, MS, Some(&hot(3..=4)))?, 2);
        assert!(coord.decision_due(25 * MS), "pulls under way hold nothing back");
        land(&coord, 4);
        assert!(!coord.decision_due(25 * MS), "their repacks start in the next tick");
        Ok(coord)
    }
    fn free_places(coord: &Coordinator) -> Vec<(usize, usize)> {
        coord.master().layers().map(|(_, layer)| (layer.fc1_free[0].len(), layer.fc2_free[0].len())).collect()
    }

    #[test]
    fn it_fills_every_slot_of_the_repacks_it_waited_for() -> Result<()> {
        let mut coord = two_landed()?;
        for step in 1..=2u64 {
            let boundary = 25 * step * MS;
            // In the second step another expert of every layer leads, so that all four pools have a swap again.
            let mut deltas = hot(3..=6);
            for (_, _, counts) in &mut deltas.layers { counts[2 * (step as usize - 1)].1 *= 10; }
            assert_eq!(requested(&mut coord, boundary, Some(&deltas))?, 0, "step {step}: held");
            finish(&mut coord);
            assert!(coord.decision_due(boundary + MS), "step {step}: the held tick did not use the interval up");
            assert_eq!(requested(&mut coord, boundary + MS, None)?, 4, "step {step}: all four slots");
            assert_eq!(coord.staging().free_count(), 0);
            assert!(!coord.decision_due(boundary + 2 * MS), "step {step}: the interval counts from the decision");
            // No two swaps under way fill the same place, bring the same expert or remove the same one.
            let (mut places, mut experts) = (BTreeSet::new(), BTreeSet::new());
            for slot in coord.staging().states() {
                let StagingSlotState::Pulling { layer_id, promote_expert, evict_expert, dst_bundle, .. } = slot else { panic!("{slot:?}") };
                assert!(places.insert((*layer_id, dst_bundle.fc1_local)) && experts.insert((*layer_id, *promote_expert))
                    && experts.insert((*layer_id, *evict_expert)), "step {step}: {slot:?}");
                assert!(!coord.master().layer(*layer_id).unwrap().is_resident(*promote_expert));
            }
            land(&coord, 4);
        }
        Ok(())
    }

    #[test]
    fn a_repack_that_hangs_or_fails_holds_it_for_one_tick_only() -> Result<()> {
        for (fault, slots) in [("hangs", 3), ("event fails", 3), ("not started", 4), ("fails after its start", 3)] {
            let mut coord = two_landed()?;
            match fault {
                "not started" => coord.repack_mut().fail_start = Some(false),
                "fails after its start" => coord.repack_mut().fail_start = Some(true),
                _ => {}
            }
            assert_eq!(requested(&mut coord, 25 * MS, Some(&hot(3..=6)))?, 0, "{fault}");
            let first = fences(&coord)[0];
            finish(&mut coord);
            match fault {
                "hangs" => coord.repack_mut().set_ready(first, Ok(false)),
                "event fails" => coord.repack_mut().set_ready(first, Err(anyhow::anyhow!("injected event query failure"))),
                _ => {}
            }
            assert!(coord.decision_due(26 * MS), "{fault}");
            assert_eq!(requested(&mut coord, 26 * MS, None)?, slots, "{fault}: every slot but the lost one");
            // It goes on like that: only the tick that starts a repack waits, whatever became of the first one.
            assert!(coord.decision_due(50 * MS), "{fault}");
            land(&coord, 4);
            assert_eq!(requested(&mut coord, 50 * MS, Some(&hot(3..=6)))?, 0, "{fault}");
            assert!(coord.decision_due(51 * MS), "{fault}");
            assert_eq!(coord.telemetry().quarantined_staging_slots, usize::from(fault.contains("event") || fault.contains("after")), "{fault}");
        }
        Ok(())
    }

    #[test]
    fn swaps_cancelled_while_it_is_held_let_go_of_everything() -> Result<()> {
        let mut coord = two_landed()?;
        let places = vec![(2, 2); 4];
        // As at a stop: nothing new, and every slot is cancelled although its expert has landed.
        coord.set_controls(trace::Controls { order: false, ..Default::default() });
        for slot in 0..4 { coord.cancel_slot(slot, 25 * MS)?; }
        assert!(coord.decision_due(25 * MS), "a cancelled swap starts no repack");
        assert_eq!(requested(&mut coord, 25 * MS, None)?, 0);
        assert_eq!((coord.staging().free_count(), free_places(&coord)), (4, places.clone()));
        assert!(coord.repack().started.is_empty() && coord.ready_commits().is_empty());
        // The next one runs as if nothing had been held.
        coord.set_controls(trace::Controls::default());
        assert_eq!(requested(&mut coord, 50 * MS, Some(&hot(3..=6)))?, 4);

        // Cancelled one tick later, in their repacks.
        let mut coord = two_landed()?;
        assert_eq!(requested(&mut coord, 25 * MS, None)?, 0);
        coord.set_controls(trace::Controls { order: false, ..Default::default() });
        for slot in 0..4 { coord.cancel_slot(slot, 25 * MS)?; }
        assert!(coord.decision_due(26 * MS));
        for fence in 1..=2 { coord.repack_mut().set_ready(fence, Ok(true)); }
        assert_eq!(requested(&mut coord, 26 * MS, None)?, 0);
        assert_eq!((coord.staging().free_count(), free_places(&coord), coord.telemetry().swaps_committed), (4, places, 0));
        Ok(())
    }

    #[test]
    fn the_transport_going_down_while_it_is_held_leaves_a_fixed_map() -> Result<()> {
        let mut coord = two_landed()?;
        coord.pull_client().unwrap().set_down(true);
        assert_eq!(requested(&mut coord, 25 * MS, Some(&hot(3..=6)))?, 0);
        assert!(!coord.is_transport_down(), "nothing was ordered in the held tick");
        finish(&mut coord);
        assert_eq!(requested(&mut coord, 26 * MS, None)?, 0);
        assert!(coord.is_transport_down());
        assert_eq!((coord.staging().free_count(), coord.telemetry().swaps_committed), (4, 2), "what had landed is published");
        assert_eq!(requested(&mut coord, 50 * MS, None)?, 0);
        Ok(())
    }

    #[test]
    fn with_nothing_to_swap_it_is_made_once_per_interval() -> Result<()> {
        let mut coord = make_coordinator_of(2, 4, &[3, 4, 5, 6], 8, 4)?;
        coord.policy_mut().set_decide_every_ns(20 * MS);
        assert_eq!(requested(&mut coord, MS, None)?, 0);
        assert!(!coord.decision_due(2 * MS) && !coord.decision_due(20 * MS) && coord.decision_due(21 * MS));
        // One swap and nothing after it: the decision held for its repack is made in the next tick and then rests as well.
        let one = RouteDeltaBatch { layers: vec![(3, 1, vec![(4, 90)])], ..Default::default() };
        assert_eq!(requested(&mut coord, 21 * MS, Some(&one))?, 1);
        land(&coord, 4);
        assert_eq!(requested(&mut coord, 45 * MS, None)?, 0);
        finish(&mut coord);
        assert_eq!(requested(&mut coord, 46 * MS, None)?, 0);
        assert!(!coord.decision_due(47 * MS) && coord.decision_due(66 * MS));
        Ok(())
    }

    #[test]
    fn experts_landing_one_by_one_hold_it_for_as_many_ticks_and_no_longer() -> Result<()> {
        let mut coord = make_coordinator_of(2, 4, &[3, 4, 5, 6], 8, 4)?;
        coord.policy_mut().set_decide_every_ns(20 * MS);
        assert_eq!(requested(&mut coord, MS, Some(&hot(3..=6)))?, 4);
        for tick in 0..4 {
            land(&coord, 1);
            assert_eq!(requested(&mut coord, (30 + tick) * MS, None)?, 0, "tick {tick}");
            finish(&mut coord);
        }
        assert_eq!(requested(&mut coord, 34 * MS, None)?, 4);
        Ok(())
    }

    #[test]
    fn on_two_cards_it_waits_only_for_the_repack_that_ends_the_swap() -> Result<()> {
        let mut coord = make_dual_card_coordinator(640, 2, false, 2, 2)?;
        coord.policy_mut().set_decide_every_ns(20 * MS);
        let expert = |expert| RouteDeltaBatch { layers: vec![(3, 5, vec![(expert, 60)])], ..Default::default() };
        assert_eq!(coord.tick(MS, Some(&expert(5)), |_| Ok(true))?.swaps_requested, 1);
        let Some(&[CardTransferState::Pulling { ticket: first }, CardTransferState::Pulling { ticket: second }]) = coord.slot_card_states(0) else {
            panic!("{:?}", coord.slot_card_states(0));
        };
        coord.pull_client().unwrap().set_state(first, State::Complete);
        assert!(coord.decision_due(25 * MS), "the slot stays taken until the second card is done too");
        assert_eq!(coord.tick(25 * MS, Some(&expert(6)), |_| Ok(true))?.swaps_requested, 1, "the other slot is not left empty");
        // The first card's repack hangs. The second card lands and holds the decision for the tick that starts its repack.
        coord.pull_client().unwrap().set_state(second, State::Complete);
        assert!(!coord.decision_due(50 * MS));
        coord.tick(50 * MS, None, |_| Ok(true))?;
        assert!(matches!(coord.slot_card_states(0), Some([CardTransferState::Repacking { .. }, CardTransferState::Repacking { .. }])));
        assert!(coord.decision_due(51 * MS));
        Ok(())
    }
}

/// Drives the swap of expert 6 on layer 3 to a finished repack at `now`; returns nothing published yet.
fn finish_repack(coord: &mut OnlineSwapCoordinator<MockPullClient, MockRepack>, now: u64, fence: u64) -> Result<()> {
    let hot = RouteDeltaBatch { layers: vec![(3, 1, vec![(6, 9)])], ..Default::default() };
    assert_eq!(coord.tick(now, Some(&hot), |_| Ok(true))?.swaps_requested, 1);
    let ticket = coord.pull_client().unwrap().last_ticket();
    coord.pull_client().unwrap().set_state(ticket, State::Complete);
    coord.tick(now + 1, None, |_| Ok(true))?;
    coord.repack_mut().set_ready(fence, Ok(true));
    Ok(())
}

#[test]
fn a_swap_is_worth_only_the_waves_after_its_commit_and_up_to_its_end() -> Result<()> {
    const S: u64 = 1_000_000_000;
    let observer = Arc::new(WaveRouteObserver::new(vec![3, 4], 8)?);
    let mut coord = make_coordinator(1, 2)?.with_observer(Arc::clone(&observer));
    let wave = |expert_id, times: usize| {
        let route = [cuteafd_transport::ExpertProtocolV2RouteEntry { row_index: 0, expert_id, gate_weight: 1.0 }];
        for _ in 0..times { observer.record_masked_wave(3, 1, &route, &[0]); }
    };
    coord.policy_mut().set_decide_every_ns(100 * S);
    finish_repack(&mut coord, S, 1)?;
    // Five waves of the promoted expert are waiting for the next drain when the swap is published.
    wave(6, 5);
    assert_eq!(coord.tick(2 * S, None, |_| Ok(true))?.swaps_committed, 1);
    let mut drained = RouteDeltaBatch::default();
    wave(6, 2);
    observer.drain_deltas(&mut drained);
    coord.tick(3 * S, Some(&drained), |_| Ok(true))?;
    // One more is not drained yet when the watch time ends.
    wave(6, 1);
    coord.tick(6 * S, None, |_| Ok(true))?;
    let t = coord.telemetry();
    assert_eq!((t.swaps_matured, t.swap_hits_gained, t.swap_hits_lost), (1, 3, 0));
    Ok(())
}

#[test]
fn waves_buffered_at_both_ends_of_a_swap_are_counted_exactly_once_when_they_are_drained() -> Result<()> {
    const S: u64 = 1_000_000_000;
    let observer = Arc::new(WaveRouteObserver::new(vec![3, 4], 8)?);
    let mut coord = make_coordinator(1, 2)?.with_observer(Arc::clone(&observer));
    let wave = |expert_id, times: usize| {
        let route = [cuteafd_transport::ExpertProtocolV2RouteEntry { row_index: 0, expert_id, gate_weight: 1.0 }];
        for _ in 0..times { observer.record_masked_wave(3, 1, &route, &[0]); }
    };
    let drain = || { let mut deltas = RouteDeltaBatch::default(); observer.drain_deltas(&mut deltas); deltas };
    coord.policy_mut().set_decide_every_ns(100 * S);
    finish_repack(&mut coord, S, 1)?;
    let evict = coord.staging().states().iter().find_map(|slot| match slot {
        StagingSlotState::Repacking { evict_expert, .. } => Some(*evict_expert),
        _ => None,
    }).expect("the swap is in its repack");
    // Before the commit: 5 waves of the promoted and 4 of the evicted expert, still buffered.
    wave(6, 5);
    wave(evict as u32, 4);
    assert_eq!(coord.tick(2 * S, None, |_| Ok(true))?.swaps_committed, 1);
    // Within the watch time: 7 and 2, drained together with those from before.
    wave(6, 7);
    wave(evict as u32, 2);
    coord.tick(3 * S, Some(&drain()), |_| Ok(true))?;
    // Still within it, and buffered when it ends: 3 and 1.
    wave(6, 3);
    wave(evict as u32, 1);
    coord.tick(6 * S, None, |_| Ok(true))?;
    let t = coord.telemetry();
    assert_eq!((t.swaps_matured, t.swap_hits_gained, t.swap_hits_lost), (1, 10, 3));
    // The drain that brings those in counts them for no swap again.
    coord.tick(7 * S, Some(&drain()), |_| Ok(true))?;
    coord.tick(20 * S, None, |_| Ok(true))?;
    let t = coord.telemetry();
    assert_eq!((t.swaps_matured, t.swap_hits_gained, t.swap_hits_lost), (1, 10, 3));
    Ok(())
}

#[test]
fn pull_only_publishes_nothing_that_a_pin_had_held_back() -> Result<()> {
    let mut coord = make_coordinator(1, 2)?;
    finish_repack(&mut coord, 1_000, 1)?;
    let (pin, _) = coord.begin_spec_round();
    assert_eq!(coord.tick(2_000, None, |_| Ok(true))?.swaps_deferred, 1);
    assert_eq!(coord.ready_commits().len(), 1);
    let before = coord.master().global_epoch();
    // As `pull`, without a new order of the same expert in this tick.
    coord.set_controls(trace::Controls { order: false, ..trace::Controls::parse("pull").unwrap() });
    coord.end_spec_round(pin)?;
    assert_eq!(coord.tick(3_000, None, |_| Ok(true))?.swaps_committed, 0);
    assert!(coord.ready_commits().is_empty());
    assert_eq!(coord.master().global_epoch(), before, "the residency did not change");
    // Its bundle is free again: the same swap runs through once publishing is allowed.
    coord.set_controls(trace::Controls::default());
    finish_repack(&mut coord, 4_000, 2)?;
    assert_eq!(coord.tick(5_000, None, |_| Ok(true))?.swaps_committed, 1);
    Ok(())
}

/// `#1743` / `#1649`: `land_transfers` completes already-ordered pulls/repacks, frees staging
/// slots, honors round pins, respects open step fences when reclaiming retiring bundles, and
/// NEVER orders new swaps, advances `next_decision_ns`, matures watched decode swaps, or drains
/// decode route deltas.
#[test]
fn land_transfers_completes_without_ordering_maturing_or_draining_decode_deltas() -> Result<()> {
    const MS: u64 = 1_000_000;
    const S: u64 = 1_000_000_000;
    let observer = Arc::new(WaveRouteObserver::new(vec![3, 4], 8)?);
    let mut coord = make_coordinator(1, 2)?.with_observer(Arc::clone(&observer));
    coord.policy_mut().set_decide_every_ns(20 * MS);

    // 1. Open a step fence at epoch 0 (e.g. a split prefill step whose GPU work is not complete).
    let (step_ep, _) = coord.begin_lane_step(0, SwapEpoch(0))?;
    coord.end_lane_step(0, step_ep, 77)?;

    // 2. Order a swap on layer 3 (expert 6) via a normal tick, advance pull to `State::Complete`,
    //    and queue hot decode demand for layer 4 (expert 6) past `next_decision_ns`.
    let hot3 = RouteDeltaBatch { layers: vec![(3, 1, vec![(6, 9)])], ..Default::default() };
    assert_eq!(coord.tick(MS, Some(&hot3), |_| Ok(false))?.swaps_requested, 1);
    let ticket = coord.pull_client().unwrap().last_ticket();
    coord.pull_client().unwrap().set_state(ticket, State::Complete);

    let route4 = [cuteafd_transport::ExpertProtocolV2RouteEntry {
        row_index: 0,
        expert_id: 6,
        gate_weight: 1.0,
    }];
    for _ in 0..8 {
        observer.record_masked_wave(4, 1, &route4, &[1]);
    }

    // `land_transfers` starts repack for the already-ordered pull without ordering layer 4 or
    // pushing `next_decision_ns` forward or draining `observer`.
    let s_repack = coord.land_transfers(25 * MS, |_| Ok(false))?;
    assert_eq!(s_repack.swaps_requested, 0);
    assert!(coord.decision_due(25 * MS), "land_transfers must not push next_decision_ns");
    assert_eq!(observer.buffered(4, 6), 8, "land_transfers must not drain decode observer");

    // 3. Complete repack while a round pin is held: staging slot frees, commit defers, map intact.
    coord.repack_mut().set_ready(1, Ok(true));
    let (pin, _) = coord.begin_spec_round();
    let s_pinned = coord.land_transfers(30 * MS, |_| Ok(false))?;
    let evict = coord.ready_commits().front().unwrap().evict_expert;
    assert_eq!(s_pinned.swaps_deferred, 1);
    assert_eq!(s_pinned.swaps_committed, 0);
    assert_eq!(s_pinned.ready_commits_pending, 1);
    assert_eq!(coord.staging().active_count(), 0, "staging slot must free while pinned");
    assert_eq!(coord.master().global_epoch(), SwapEpoch(0));
    assert_eq!(coord.telemetry().swaps_deferred_by_pin, 1);
    assert_eq!(s_pinned.swaps_requested, 0);

    // 4. Unpin and land again while step fence 77 is still open: commit lands, retiring bundle
    //    stays protected, no new swap ordered, and `decision_due` remains true.
    coord.end_spec_round(pin)?;
    let s_commit = coord.land_transfers(35 * MS, |_| Ok(false))?;
    assert_eq!(s_commit.swaps_committed, 1);
    assert_eq!(s_commit.ready_commits_pending, 0);
    assert_eq!(s_commit.epoch, SwapEpoch(1));
    assert_eq!(s_commit.swaps_requested, 0);
    assert_eq!(coord.master().retiring_count(), 1, "open step fence 77 must hold retiring bundle");
    assert!(coord.decision_due(35 * MS));
    assert_eq!(observer.buffered(4, 6), 8);

    // 5. Well past `swap_eval_ns` (4 s), `land_transfers` reclaims fence 77 once complete,
    //    but MUST NOT mature the watched decode swap with zero decode waves.
    let s_late = coord.land_transfers(10 * S, |fid| Ok(fid == 77))?;
    assert_eq!(s_late.steps_retired, 1);
    assert_eq!(s_late.bundles_reclaimed, 1);
    assert_eq!(coord.master().retiring_count(), 0);
    assert_eq!(coord.telemetry().swaps_matured, 0, "land_transfers must not mature decode watches");
    assert_eq!(s_late.swaps_requested, 0);
    assert!(coord.decision_due(10 * S));
    assert_eq!(observer.buffered(4, 6), 8);

    // 6. The first normal `tick` starts the deferred watch (zero matured yet) and drains/orders
    //    layer 4; real decode waves over the next `swap_eval_ns` (4 s) score the swap.
    let mut drained = RouteDeltaBatch::default();
    observer.drain_deltas(&mut drained);
    let s_tick = coord.tick(10 * S + MS, Some(&drained), |_| Ok(true))?;
    assert_eq!(
        coord.telemetry().swaps_matured,
        0,
        "watch starts on the first ordering tick, not at land_transfers commit"
    );
    assert_eq!(s_tick.swaps_requested, 1);
    let decode_waves = RouteDeltaBatch {
        layers: vec![(3, 5, vec![(6, 5), (evict, 2)])],
        ..Default::default()
    };
    coord.tick(14 * S + MS - 1, Some(&decode_waves), |_| Ok(true))?;
    assert_eq!(coord.telemetry().swaps_matured, 0);
    coord.tick(14 * S + MS, None, |_| Ok(true))?;
    let t = coord.telemetry();
    assert_eq!((t.swaps_matured, t.swap_hits_gained, t.swap_hits_lost), (1, 5, 2));
    Ok(())
}

#[test]
fn land_transfers_defers_watch_start_until_first_ordering_tick() -> Result<()> {
    const MS: u64 = 1_000_000;
    const S: u64 = 1_000_000_000;
    let observer = Arc::new(WaveRouteObserver::new(vec![3, 4], 8)?);
    let mut coord = make_coordinator(1, 2)?.with_observer(Arc::clone(&observer));
    coord.policy_mut().set_decide_every_ns(20 * MS);

    // 1. Order layer 3 (expert 6) on a decode tick, then commit via unpinned `land_transfers` at t=1s.
    let before3 = coord.master().layer(3).unwrap().resident_experts();
    let hot3 = RouteDeltaBatch { layers: vec![(3, 1, vec![(6, 9)])], ..Default::default() };
    assert_eq!(coord.tick(MS, Some(&hot3), |_| Ok(false))?.swaps_requested, 1);
    let ticket3 = coord.pull_client().unwrap().last_ticket();
    coord.pull_client().unwrap().set_state(ticket3, State::Complete);
    coord.land_transfers(500 * MS, |_| Ok(false))?;
    assert_eq!(coord.telemetry().repacks_started, 1);
    coord.repack_mut().set_ready(1, Ok(true));
    assert_eq!(coord.land_transfers(S, |_| Ok(false))?.swaps_committed, 1);
    let after3 = coord.master().layer(3).unwrap().resident_experts();
    let evict3 = before3.into_iter().find(|e| !after3.contains(e)).unwrap();

    // 2. Advance 10s with no decode: `land_transfers` must not mature it, and the first ordering
    //    `tick` at t=11s starts the watch rather than scoring 0/0. Pre-watch buffered waves on
    //    layer 3 are excluded from the watch baseline.
    coord.set_controls(trace::Controls { order: false, ..Default::default() });
    assert_eq!(coord.land_transfers(11 * S - 1, |_| Ok(true))?.swaps_committed, 0);
    assert_eq!(coord.telemetry().swaps_matured, 0);
    let pre_watch = [cuteafd_transport::ExpertProtocolV2RouteEntry {
        row_index: 0,
        expert_id: evict3 as u32,
        gate_weight: 1.0,
    }];
    observer.record_masked_wave(3, 1, &pre_watch, &[1]);
    coord.tick(11 * S, None, |_| Ok(true))?;
    assert_eq!(coord.telemetry().swaps_matured, 0, "first ordering tick must start watch, not mature it");

    // 3. Real decode waves in [11s, 15s] score at t=15s (and not at t=15s - 1).
    let mut drained = RouteDeltaBatch::default();
    observer.drain_deltas(&mut drained);
    assert_eq!(drained.layers.len(), 1);
    let mut decode3_counts = vec![(6, 7), (evict3, 2)];
    for &r in &after3 {
        if r != 6 {
            decode3_counts.push((r, 10));
        }
    }
    let decode3 = RouteDeltaBatch {
        layers: vec![(3, 10, decode3_counts)],
        ..Default::default()
    };
    coord.tick(12 * S, Some(&drained), |_| Ok(true))?;
    coord.tick(15 * S - 1, Some(&decode3), |_| Ok(true))?;
    assert_eq!(coord.telemetry().swaps_matured, 0);
    coord.tick(15 * S, None, |_| Ok(true))?;
    let t = coord.telemetry();
    assert_eq!((t.swaps_matured, t.swap_hits_gained, t.swap_hits_lost), (1, 7, 2));

    // 4. Edge case: a swap deferred by a round pin during `land_transfers` and later committed on
    //    an ordering `tick` starts its watch immediately at that ordering `tick`.
    coord.set_controls(trace::Controls::default());
    let hot4 = RouteDeltaBatch { layers: vec![(4, 1, vec![(6, 9)])], ..Default::default() };
    assert_eq!(coord.tick(15 * S + 100 * MS, Some(&hot4), |_| Ok(true))?.swaps_requested, 1);
    coord.set_controls(trace::Controls { order: false, ..Default::default() });
    let ticket4 = coord.pull_client().unwrap().last_ticket();
    coord.pull_client().unwrap().set_state(ticket4, State::Complete);
    coord.land_transfers(15 * S + 500 * MS, |_| Ok(true))?;
    assert_eq!(coord.telemetry().repacks_started, 2);
    coord.repack_mut().set_ready(2, Ok(true));
    let (pin, _) = coord.begin_spec_round();
    assert_eq!(coord.land_transfers(16 * S, |_| Ok(true))?.swaps_deferred, 1);
    let evict4 = coord.ready_commits().front().unwrap().evict_expert;
    coord.end_spec_round(pin)?;
    assert_eq!(coord.tick(17 * S, None, |_| Ok(true))?.swaps_committed, 1);
    let decode4 = RouteDeltaBatch {
        layers: vec![(4, 4, vec![(6, 4), (evict4, 1)])],
        ..Default::default()
    };
    coord.tick(21 * S - 1, Some(&decode4), |_| Ok(true))?;
    assert_eq!(coord.telemetry().swaps_matured, 1);
    coord.tick(21 * S, None, |_| Ok(true))?;
    let t = coord.telemetry();
    assert_eq!((t.swaps_matured, t.swap_hits_gained, t.swap_hits_lost), (2, 11, 3));
    Ok(())
}

#[test]
fn a_rate_spaces_orders_from_the_first_one_on() -> Result<()> {
    const S: u64 = 1_000_000_000;
    let mut coord = make_coordinator(1, 2)?;
    coord.set_controls(trace::Controls::parse("run 1").unwrap());
    let hot = RouteDeltaBatch { layers: vec![(3, 1, vec![(6, 9)]), (4, 1, vec![(6, 9)])], ..Default::default() };
    assert_eq!(coord.tick(10 * S, Some(&hot), |_| Ok(true))?.swaps_requested, 1);
    assert_eq!(coord.tick(10 * S + S / 50, None, |_| Ok(true))?.swaps_requested, 0, "only 20 ms later");
    assert_eq!(coord.tick(11 * S, None, |_| Ok(true))?.swaps_requested, 1);
    Ok(())
}

#[test]
fn seam_rule_failed_link_keeps_transport_alive_and_allows_retry_after_cooldown() -> Result<()> {
    let mut coord = make_coordinator(2, 4)?;
    // Initial k_stage=2 unmapped experts 2 & 3 on layers 3 & 4 -> [0, 1] resident, 2 free slots each!
    assert_eq!(coord.master().layer(3).unwrap().resident_experts(), vec![0, 1]);
    assert_eq!(coord.master().layer(3).unwrap().fc1_free[0].len(), 2);

    // Hot signal for cold expert 5 on layer 3 and cold expert 6 on layer 4.
    let deltas = RouteDeltaBatch {
        layers: vec![(3, 5, vec![(5, 10)]), (4, 5, vec![(6, 8)])],
        hot_routes: 0,
        cold_routes: 18,
        observed_waves: 10,
    };
    let s1 = coord.tick(1_000, Some(&deltas), |_| Ok(true))?;
    assert_eq!(s1.swaps_requested, 2);
    assert!(!coord.is_transport_down());

    // Grab the two open tickets: fail L3 expert 5 with `Failed(Link)`, complete L4 expert 6!
    let (t_l3, t_l4) = {
        let s0 = coord.staging().state(0).unwrap().clone();
        let s1 = coord.staging().state(1).unwrap().clone();
        match (s0, s1) {
            (
                StagingSlotState::Pulling { ticket: t0, layer_id: 3, .. },
                StagingSlotState::Pulling { ticket: t1, layer_id: 4, .. },
            ) => (t0, t1),
            other => panic!("unexpected states {other:?}"),
        }
    };
    coord.pull_client().unwrap().set_state(t_l3, State::Failed(Failure::Link));
    coord.pull_client().unwrap().set_state(t_l4, State::Complete);

    // Tick at t=1s:
    // - L3 Failed(Link) MUST NOT mark transport down, closes ticket ONCE, frees slot 0, puts expert 5 on cooldown!
    // - L4 Complete closes ticket ONCE BEFORE repack starts, enters Repacking!
    let _ = coord.tick(1_000_000_000, None, |_| Ok(true))?;
    assert!(!coord.is_transport_down(), "Failed(Link) MUST NOT mark transport down!");
    assert_eq!(coord.telemetry().pull_failed_link, 1);
    assert_eq!(coord.pull_client().unwrap().close_calls(t_l3), 1);
    assert_eq!(coord.pull_client().unwrap().close_calls(t_l4), 1);
    assert_eq!(coord.master().layer(3).unwrap().is_resident(5), false);
    assert!(matches!(coord.staging().state(1), Some(StagingSlotState::Repacking { .. })));

    // Complete L4 repack -> commits cleanly!
    coord.repack_mut().set_ready(1, Ok(true));
    let s3 = coord.tick(2_000_000_000, None, |_| Ok(true))?;
    assert_eq!(s3.swaps_committed, 1);
    assert!(coord.master().layer(4).unwrap().is_resident(6));
    // L3 expert 5 is still in cooldown at t=2s (cooldown until 6s), so not re-requested yet.
    assert_eq!(coord.telemetry().swaps_requested, 2);

    // After cooldown expires (t=7s), expert 5 retries cleanly and succeeds!
    let retry_deltas = RouteDeltaBatch {
        layers: vec![(3, 5, vec![(5, 10)])],
        hot_routes: 0,
        cold_routes: 10,
        observed_waves: 5,
    };
    let s4 = coord.tick(7_000_000_000, Some(&retry_deltas), |_| Ok(true))?;
    assert_eq!(s4.swaps_requested, 1);
    let t_retry = coord.pull_client().unwrap().last_ticket();
    coord.pull_client().unwrap().set_state(t_retry, State::Complete);
    let _ = coord.tick(7_100_000_000, None, |_| Ok(true))?;
    coord.repack_mut().set_ready(2, Ok(true));
    let s5 = coord.tick(7_200_000_000, None, |_| Ok(true))?;
    assert_eq!(s5.swaps_committed, 1);
    assert!(coord.master().layer(3).unwrap().is_resident(5));
    Ok(())
}

#[test]
fn seam_rule_cancelling_blocks_slot_reuse_and_permanent_cancelling_quarantines_forever() -> Result<()> {
    let mut coord = make_coordinator(2, 3)?;
    coord.set_cancelling_quarantine_ns(5_500_000_000);

    // Request L3 expert 5 into slot 0.
    let d1 = RouteDeltaBatch {
        layers: vec![(3, 1, vec![(5, 10)])],
        ..Default::default()
    };
    coord.tick(1_000_000, Some(&d1), |_| Ok(true))?;
    let t0 = coord.pull_client().unwrap().last_ticket();
    assert!(matches!(coord.staging().state(0), Some(StagingSlotState::Pulling { .. })));

    // Cancel slot 0 -> transitions to Cancelling; ticket stays State::Cancelling (non-ended!).
    coord.cancel_slot(0, 1_000_000)?;
    assert_eq!(coord.pull_client().unwrap().cancel_calls(t0), 1);
    assert!(matches!(coord.staging().state(0), Some(StagingSlotState::Cancelling { .. })));

    // Trigger another swap on L4 while slot 0 is STILL Cancelling:
    // MUST pick slot 1, NEVER slot 0 (MockPullClient also panics on any offset reuse!).
    let d2 = RouteDeltaBatch {
        layers: vec![(4, 1, vec![(6, 10)])],
        ..Default::default()
    };
    coord.tick(2_000_000_000, Some(&d2), |_| Ok(true))?;
    assert!(matches!(coord.staging().state(0), Some(StagingSlotState::Cancelling { .. })));
    assert!(matches!(coord.staging().state(1), Some(StagingSlotState::Pulling { .. })));
    let t1 = coord.pull_client().unwrap().last_ticket();

    // Also test transient Cancelling resolving cleanly on slot 1:
    coord.cancel_slot(1, 2_000_000_000)?;
    assert!(matches!(coord.staging().state(1), Some(StagingSlotState::Cancelling { .. })));
    coord.pull_client().unwrap().set_state(t1, State::Cancelled);
    coord.tick(2_500_000_000, None, |_| Ok(true))?;
    // Ticket t1 reached terminal Cancelled, was closed ONCE, and slot 1 cleanly became reusable
    // (immediately accepting a fresh ticket t1_reused != t1 while slot 0 remains untouched in Cancelling!).
    assert_eq!(coord.pull_client().unwrap().close_calls(t1), 1);
    assert_eq!(coord.telemetry().cancelling_resolved, 1);
    let t1_reused = match coord.staging().state(1) {
        Some(StagingSlotState::Pulling { ticket, .. }) => *ticket,
        other => panic!("expected fresh Pulling ticket on freed slot 1, got {other:?}"),
    };
    assert_ne!(t1_reused, t1);
    // Cancel t1_reused and finish it cleanly so slot 1 is Free before the quarantine test below.
    coord.pull_client().unwrap().set_state(t1_reused, State::Failed(Failure::Link));
    coord.tick(2_600_000_000, None, |_| Ok(true))?;
    assert!(matches!(coord.staging().state(1), Some(StagingSlotState::Free)));

    // Meanwhile slot 0 stays Cancelling past the 5.5s unproven-drain timeout -> PERMANENT QUARANTINE!
    let q = coord.tick(6_000_000_000, None, |_| Ok(true))?;
    assert_eq!(q.slots_quarantined, 1);
    assert!(matches!(coord.staging().state(0), Some(StagingSlotState::Quarantined { .. })));
    assert_eq!(coord.staging().quarantined_count(), 1);
    assert_eq!(coord.pull_client().unwrap().close_calls(t0), 0, "never close unproven Cancelling ticket");

    // Remaining slots (1, 2) continue serving promotions cleanly with slot 0 permanently quarantined!
    let d3 = RouteDeltaBatch {
        layers: vec![(3, 1, vec![(7, 20)])],
        ..Default::default()
    };
    let s = coord.tick(6_100_000_000, Some(&d3), |_| Ok(true))?;
    assert_eq!(s.swaps_requested, 1);
    assert!(matches!(coord.staging().state(0), Some(StagingSlotState::Quarantined { .. })));
    assert!(matches!(coord.staging().state(1), Some(StagingSlotState::Pulling { .. })));
    Ok(())
}

#[test]
fn seam_rule_transport_down_falls_back_cleanly_to_static_residency() -> Result<()> {
    let mut coord = make_coordinator(2, 4)?;
    let before = coord.master().layer(3).unwrap().resident_experts();
    coord.pull_client().unwrap().set_down(true);

    let d = RouteDeltaBatch {
        layers: vec![(3, 1, vec![(5, 50)])],
        ..Default::default()
    };
    let s1 = coord.tick(1_000_000, Some(&d), |_| Ok(true))?;
    assert!(s1.transport_down);
    assert_eq!(s1.swaps_requested, 0);
    assert_eq!(coord.telemetry().transport_down_events, 1);
    assert_eq!(coord.master().layer(3).unwrap().resident_experts(), before);
    // Destination bundle was cleanly released (no leak!).
    assert_eq!(coord.master().layer(3).unwrap().fc1_free[0].len(), 2);

    // Subsequent ticks issue zero transport requests and keep static residency intact.
    let reqs_before = coord.pull_client().unwrap().request_count();
    let s2 = coord.tick(2_000_000, Some(&d), |_| Ok(true))?;
    assert!(s2.transport_down);
    assert_eq!(coord.pull_client().unwrap().request_count(), reqs_before);
    Ok(())
}

#[test]
fn aborting_repack_and_failed_event_drain_quarantines_slot_and_dest_bundle() -> Result<()> {
    let mut coord = make_coordinator(2, 2)?;
    let free_before = coord.master().layer(3).unwrap().fc1_free[0].len();
    assert_eq!(free_before, 2);

    // 1. Complete pull -> enters Repacking (close() called once before enqueue).
    let d = RouteDeltaBatch { layers: vec![(3, 1, vec![(5, 10)])], ..Default::default() };
    coord.tick(1_000, Some(&d), |_| Ok(true))?;
    let t0 = coord.pull_client().unwrap().last_ticket();
    coord.pull_client().unwrap().set_state(t0, State::Complete);
    coord.tick(2_000, None, |_| Ok(true))?;
    assert_eq!(coord.pull_client().unwrap().close_calls(t0), 1);
    assert!(matches!(coord.staging().state(0), Some(StagingSlotState::Repacking { .. })));

    // 2. Abort during Repacking -> enters AbortingRepack (holds slot 0 AND dst_bundle!).
    coord.cancel_slot(0, 3_000)?;
    assert!(matches!(coord.staging().state(0), Some(StagingSlotState::AbortingRepack { .. })));
    assert_eq!(coord.master().layer(3).unwrap().fc1_free[0].len(), free_before - 1);

    // 3. Inject BOTH event_query error AND stream drain failure -> permanent quarantine of slot 0
    //    AND dst_bundle (dst_bundle must NOT return to fc1_free!).
    coord.repack_mut().set_ready(1, Err(anyhow::anyhow!("cudaEventQuery failed")));
    coord.repack_mut().drain_ok = false;
    let s = coord.tick(4_000, None, |_| Ok(true))?;
    assert_eq!(s.slots_quarantined, 1);
    assert!(matches!(coord.staging().state(0), Some(StagingSlotState::Quarantined { .. })));
    assert_eq!(
        coord.master().layer(3).unwrap().fc1_free[0].len(),
        free_before - 1,
        "dst_bundle with unproven GPU copy completion MUST stay quarantined!"
    );

    // 4. Also test PostEnqueue error on start_repack -> quarantines slot 1 + its dst_bundle!
    coord.repack_mut().fail_start = Some(true);
    let d2 = RouteDeltaBatch { layers: vec![(3, 1, vec![(6, 20)])], ..Default::default() };
    coord.tick(10_000, Some(&d2), |_| Ok(true))?;
    let t1 = coord.pull_client().unwrap().last_ticket();
    coord.pull_client().unwrap().set_state(t1, State::Complete);
    let s2 = coord.tick(20_000, None, |_| Ok(true))?;
    assert_eq!(s2.slots_quarantined, 1);
    assert!(matches!(coord.staging().state(1), Some(StagingSlotState::Quarantined { .. })));
    assert_eq!(coord.master().layer(3).unwrap().fc1_free[0].len(), 0);
    Ok(())
}

#[test]
fn epoch_retirement_idle_lanes_dont_block_and_slow_step_blocks_until_fence_completes() -> Result<()> {
    // k_stage = 1 free slot on layer 3 (residents [0, 1, 2], free slot = 3).
    let mut coord = make_coordinator(1, 4)?;
    assert_eq!(coord.master().layer(3).unwrap().resident_experts(), vec![0, 1, 2]);
    assert_eq!(coord.master().layer(3).unwrap().fc1_free[0].len(), 1);

    // Lane 0 enters at epoch 0 and submits GPU step fence 100 (NOT yet complete!).
    // Lane 1 stays idle (`None`) — MUST NOT block retirement later!
    let (ep0, changed0) = coord.begin_lane_step(0, SwapEpoch(0))?;
    assert_eq!(ep0, SwapEpoch(0));
    assert!(changed0.is_empty());
    coord.end_lane_step(0, ep0, 100)?;
    assert_eq!(coord.epochs().lane_epoch(0), None);
    assert_eq!(coord.epochs().lane_epoch(1), None);
    assert_eq!(coord.epochs().min_active_epoch(), Some(SwapEpoch(0)));

    // Swap #1 on layer 3: promote 4, evict 2 (using the 1 free slot).
    let d1 = RouteDeltaBatch { layers: vec![(3, 1, vec![(4, 10)])], ..Default::default() };
    coord.tick(1_000, Some(&d1), |_| Ok(false))?;
    let t1 = coord.pull_client().unwrap().last_ticket();
    coord.pull_client().unwrap().set_state(t1, State::Complete);
    coord.tick(2_000, None, |_| Ok(false))?;
    coord.repack_mut().set_ready(1, Ok(true));
    let s1 = coord.tick(3_000, None, |_| Ok(false))?;
    assert_eq!(s1.swaps_committed, 1);
    assert_eq!(s1.epoch, SwapEpoch(1));
    // Step fence 100 (epoch 0) is STILL running -> evicted slot MUST be retiring, 0 free slots!
    assert_eq!(coord.master().layer(3).unwrap().fc1_free[0].len(), 0);
    assert_eq!(coord.master().retiring_count(), 1);
    assert!(coord.policy().is_retiring(3, 2).unwrap());

    // While fence 100 is still open, swap #2 on layer 3 MUST stall (`k_stage_stalls`), NOT overwrite!
    let d2 = RouteDeltaBatch { layers: vec![(3, 1, vec![(5, 20)])], ..Default::default() };
    let s_stall = coord.tick(4_000, Some(&d2), |_| Ok(false))?;
    assert_eq!(s_stall.swaps_requested, 0);
    assert!(coord.telemetry().k_stage_stalls >= 1);

    // Fence 100 completes! Retired bundle reclaims immediately (idle lane 1 = None does NOT block!)
    // and swap #2 starts right away!
    let s2 = coord.tick(5_000, None, |fid| Ok(fid == 100))?;
    assert_eq!(s2.steps_retired, 1);
    assert_eq!(s2.bundles_reclaimed, 1);
    assert_eq!(s2.swaps_requested, 1);
    assert!(!coord.policy().is_retiring(3, 2).unwrap());

    // Complete swap #2 (epoch 2) with zero active steps -> reclaims immediately (`> K_stage` swaps!).
    let t2 = coord.pull_client().unwrap().last_ticket();
    coord.pull_client().unwrap().set_state(t2, State::Complete);
    coord.tick(6_000, None, |_| Ok(true))?;
    coord.repack_mut().set_ready(2, Ok(true));
    let s3 = coord.tick(7_000, None, |_| Ok(true))?;
    assert_eq!(s3.swaps_committed, 1);
    assert_eq!(s3.epoch, SwapEpoch(2));
    assert_eq!(coord.master().retiring_count(), 0);
    assert_eq!(coord.master().layer(3).unwrap().fc1_free[0].len(), 1);

    // Slow lane 1 (still synced at epoch 0) re-enters at epoch 2: complete-layer sync reports
    // layer 3 changed, delivering the final consistent table with zero ghost/revived slots!
    let (ep_lane1, changed_lane1) = coord.begin_lane_step(1, SwapEpoch(0))?;
    assert_eq!(ep_lane1, SwapEpoch(2));
    assert_eq!(changed_lane1, vec![3]);
    let l3 = coord.master().layer(3).unwrap();
    l3.validate()?;
    assert!(l3.is_resident(4) && l3.is_resident(5));
    assert!(!l3.is_resident(2) && !l3.is_resident(1));
    Ok(())
}

/// End-to-end byte-for-byte identity test of FITQ 2.0 `TP-Spark -> TP-RTX` export + `#1518`
/// share assembly + `Fitq2RepackPlan::execute_cpu` against `stage_routed_layer(..., HostArenaSink)`
/// on the real multi-code 3-tier fixture (`materialize_fitq2_writer_3code`), for both TP2 and TP4 Sparks!
#[test]
fn fitq2_spark_export_and_repack_matches_rtx_tp1_staged_arena_byte_for_byte() -> Result<()> {
    let dir = tempfile::tempdir()?;
    materialize_fitq2_writer_3code(dir.path())?;
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;

    // Test both mixed 3-code layer 0 (fq1p25 + fq1p75 + fq2, expert 3 even has mixed FC1/FC2!)
    // and uniform layer 2 across Spark TP1 and TP2 (`materialize_fitq2_writer_3code` has I=256,
    // so TP2 yields local_I=128 matching FITQ 2.0's 128-element slice rule).
    for spark_world in [1usize, 2usize] {
        for (layer_id, prefix) in [(0usize, "model.layers.0.mlp"), (2usize, "model.layers.2.mlp")] {
            // 1. Stage ground-truth full RTX TP1 layer directly from checkpoint (Slots ABI).
            let rtx_full_plan = plan_routed_layer_staging_ep(
                &view,
                prefix,
                1,
                0,
                1,
                0,
                false,
                false,
                ExpertTileOrder::InputMajor,
            )?;
            let mut rtx_full_sink = HostArenaSink::new(
                cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
                    format!("rtx-full-l{layer_id}"),
                    rtx_full_plan.arena_regions.clone(),
                )?,
            );
            stage_routed_layer(view.snapshot(), &rtx_full_plan, &mut rtx_full_sink)?;
            let rtx_full_residency =
                crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
                    V41Exl3Layer::Backbone(layer_id),
                    &rtx_full_plan,
                )?;

            // 2. Stage every Spark rank `0..spark_world` from checkpoint (Slots ABI) and build its export spec.
            let mut spark_sinks = Vec::with_capacity(spark_world);
            let mut spark_specs = Vec::with_capacity(spark_world);
            for rank in 0..spark_world {
                let sp_plan = plan_routed_layer_staging_ep(
                    &view,
                    prefix,
                    spark_world,
                    rank,
                    1,
                    0,
                    true,
                    false,
                    ExpertTileOrder::InputMajor,
                )?;
                let mut sink = HostArenaSink::new(
                    cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
                        format!("spark-r{rank}-l{layer_id}"),
                        sp_plan.arena_regions.clone(),
                    )?,
                );
                stage_routed_layer(view.snapshot(), &sp_plan, &mut sink)?;
                let sp_residency = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
                    V41Exl3Layer::Backbone(layer_id),
                    &sp_plan,
                )?;
                let spec = build_fitq2_spark_export_spec(&sp_residency, ExpertTileOrder::InputMajor)?;
                spark_sinks.push(sink);
                spark_specs.push(spec);
            }

            // 3. Create a freshly zeroed RTX destination arena with identical region sizes + Q-tier headers
            //    (simulating empty/reused target slots before repacking EVERY expert from Sparks!).
            let mut dst_buffers: BTreeMap<String, Vec<u8>> = rtx_full_plan
                .arena_regions
                .iter()
                .map(|(name, bytes)| (name.clone(), vec![0u8; *bytes]))
                .collect();
            // Copy immutable Q-tier row-scale headers + metadata tables that live once at startup.
            for spec_buf in &rtx_full_residency.buffers {
                if !spec_buf.initial_words.is_empty() {
                    let dst = dst_buffers.get_mut(&spec_buf.name).unwrap();
                    for (chunk, &w) in dst.chunks_exact_mut(4).zip(&spec_buf.initial_words) {
                        chunk.copy_from_slice(&w.to_le_bytes());
                    }
                }
            }

            let target_geom = Fitq2TargetGeometry {
                layer_id,
                world: 1,
                rank: 0,
                hidden: rtx_full_plan.hidden,
                global_intermediate: rtx_full_plan.global_intermediate,
                local_intermediate: rtx_full_plan.local_intermediate,
                intermediate_offset: rtx_full_plan.intermediate_start,
                experts: rtx_full_plan.experts,
                gated: rtx_full_plan.gated,
                tile_order: rtx_full_plan.tile_order,
                tiers: rtx_full_residency.tiers.clone(),
                projection_counts: rtx_full_residency.projection_counts.clone(),
            };
            let e = rtx_full_plan.experts;
            let desc_bits = if e <= 512 { 9u32 } else { 10u32 };
            let local_mask = (1i32 << desc_bits) - 1;

            // 4. For EVERY expert `0..E`, assemble concatenated Spark shares (exact `#1518` order)
            //    and run `Fitq2RepackPlan::execute_cpu` into the exact ground-truth `(tier, local)`!
            for eid in 0..e {
                let mut pull_slot = Vec::new();
                let mut share_lens = Vec::with_capacity(spark_world);
                for rank in 0..spark_world {
                    let exp_spec = &spark_specs[rank].experts[eid];
                    share_lens.push(exp_spec.total_bytes);
                    let start_len = pull_slot.len();
                    for ext in &exp_spec.extents {
                        let src_buf = spark_sinks[rank].view_bytes(&ext.buffer_name)?;
                        pull_slot.extend_from_slice(&src_buf[ext.offset..ext.offset + ext.bytes]);
                    }
                    assert_eq!(pull_slot.len() - start_len, exp_spec.total_bytes);
                }

                let up_word = rtx_full_plan.descriptor_map[e + eid];
                let down_word = rtx_full_plan.descriptor_map[2 * e + eid];
                let dst_bundle = SlotBundle {
                    fc1_tier: (up_word >> desc_bits) as usize,
                    fc1_local: (up_word & local_mask) as usize,
                    fc2_tier: (down_word >> desc_bits) as usize,
                    fc2_local: (down_word & local_mask) as usize,
                };
                let codes = ExpertCodePair {
                    fc1_marker: spark_specs[0].experts[eid].fc1_marker,
                    fc2_marker: spark_specs[0].experts[eid].fc2_marker,
                };
                let plan = Fitq2RepackPlan::build(
                    &target_geom,
                    spark_world,
                    eid,
                    codes,
                    dst_bundle,
                    &share_lens,
                )?;
                plan.execute_cpu(&pull_slot, &mut dst_buffers)?;
            }

            // 5. Verify EVERY SINGLE ARENA BUFFER is 100% BIT-EXACT against RTX TP1 ground truth!
            for (name, _) in &rtx_full_plan.arena_regions {
                assert_eq!(
                    dst_buffers[name].as_slice(),
                    rtx_full_sink.view_bytes(name)?,
                    "TP{spark_world} Spark -> TP1 RTX repack mismatch on layer {layer_id} buffer {name}"
                );
            }

            // 6. Also test partial-residency RTX startup + swapping cold expert into an evicted slot!
            if layer_id == 2 && rtx_full_plan.experts >= 4 {
                let partial_plan = plan_partial_routed_layer_staging(
                    &view,
                    prefix,
                    1,
                    0,
                    false,
                    false,
                    ExpertTileOrder::InputMajor,
                    &[0, 1],
                )?;
                let mut partial_sink = HostArenaSink::new(
                    cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
                        format!("partial-l{layer_id}"),
                        partial_plan.arena_regions.clone(),
                    )?,
                );
                stage_routed_layer(view.snapshot(), &partial_plan, &mut partial_sink)?;
                // Verify cold expert 3's rotation rows start ZERO in partial_sink before promotion!
                let h = partial_plan.hidden;
                assert!(partial_sink.view_bytes("up_suh")?[3 * h * 2..4 * h * 2].iter().all(|&b| b == 0));

                // Promote cold expert 3 into local slot 1 (evicting expert 1) and verify its rotation
                // rows AND slot 1's tiles/srow now match ground-truth expert 3 byte-for-byte!
                let mut partial_bufs: BTreeMap<String, Vec<u8>> = partial_plan
                    .arena_regions
                    .iter()
                    .map(|(n, _)| Ok((n.clone(), partial_sink.view_bytes(n)?.to_vec())))
                    .collect::<Result<_>>()?;
                let partial_res = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
                    V41Exl3Layer::Backbone(layer_id),
                    &partial_plan,
                )?;
                let partial_geom = Fitq2TargetGeometry {
                    layer_id,
                    world: 1,
                    rank: 0,
                    hidden: partial_plan.hidden,
                    global_intermediate: partial_plan.global_intermediate,
                    local_intermediate: partial_plan.local_intermediate,
                    intermediate_offset: partial_plan.intermediate_start,
                    experts: partial_plan.experts,
                    gated: partial_plan.gated,
                    tile_order: partial_plan.tile_order,
                    tiers: partial_res.tiers.clone(),
                    projection_counts: partial_res.projection_counts.clone(),
                };
                let mut pull_slot = Vec::new();
                let mut share_lens = Vec::new();
                for rank in 0..spark_world {
                    let exp_spec = &spark_specs[rank].experts[3];
                    share_lens.push(exp_spec.total_bytes);
                    for ext in &exp_spec.extents {
                        let src_buf = spark_sinks[rank].view_bytes(&ext.buffer_name)?;
                        pull_slot.extend_from_slice(&src_buf[ext.offset..ext.offset + ext.bytes]);
                    }
                }
                let plan = Fitq2RepackPlan::build(
                    &partial_geom,
                    spark_world,
                    3,
                    ExpertCodePair {
                        fc1_marker: spark_specs[0].experts[3].fc1_marker,
                        fc2_marker: spark_specs[0].experts[3].fc2_marker,
                    },
                    SlotBundle { fc1_tier: 0, fc1_local: 1, fc2_tier: 0, fc2_local: 1 },
                    &share_lens,
                )?;
                plan.execute_cpu(&pull_slot, &mut partial_bufs)?;

                // Rotation rows of promoted expert 3 now match ground truth byte-for-byte!
                for rot in ["gate_suh", "up_suh", "down_svh"] {
                    assert_eq!(
                        &partial_bufs[rot][3 * h * 2..4 * h * 2],
                        &rtx_full_sink.view_bytes(rot)?[3 * h * 2..4 * h * 2],
                        "promoted cold expert 3 rotation {rot} mismatch"
                    );
                }
                let inter_stride = 3 * partial_plan.global_intermediate * 2;
                assert_eq!(
                    &partial_bufs["intermediate_rotations"][3 * inter_stride..4 * inter_stride],
                    &rtx_full_sink.view_bytes("intermediate_rotations")?[3 * inter_stride..4 * inter_stride],
                    "promoted cold expert 3 intermediate_rotations mismatch"
                );
            }
        }
    }
    Ok(())
}

/// Full vertical-slice end-to-end CPU integration test driving the REAL `#1518`
/// `pull_ring::Producer` + `PullTransport` background thread + `PullTransportClient` +
/// `WaveRouteObserver` + `OnlineSwapCoordinator` + `Fitq2RepackPlan::execute_cpu` on a real
/// 2-Spark FITQ 2.0 checkpoint (`materialize_fitq2_writer_3code`, layer 2, 4 experts, 2 local
/// slots, `k_stage = 1`) and proving the promoted expert lands 100% byte-for-byte identical to
/// RTX TP1 ground truth across tiles, row scales, and all rotation tables at `SwapEpoch(1)`.
#[test]
fn end_to_end_real_1518_pull_transport_and_producer_commits_byte_exact_swap() -> Result<()> {
    use crate::shared::experts::pull::{Link, Op, Stamps};
    use crate::shared::experts::pull_ring::{
        self as ring,
        testing::Arena,
        Catalog, Copier, Producer, BATCH, HEAD_WORDS, ORDERS, PIECE, STATUS,
    };
    use crate::shared::experts::pull_transport::{AreaMemory, PullTransport};
    use std::sync::atomic::Ordering::{Acquire, Release};
    use std::sync::{Arc, Mutex};

    struct HostRankCopier {
        base: *mut u8,
        payloads: BTreeMap<(u32, u32), Vec<u8>>,
        queued: Vec<(u32, u32, usize, usize, usize)>,
        marked: usize,
    }
    // SAFETY: `base` points into the paired `Arc<Arena>` kept alive inside `InMemoryRingLink`.
    unsafe impl Send for HostRankCopier {}
    impl Copier for HostRankCopier {
        fn copy(&mut self, layer: u32, expert: u32, from: usize, to: usize, bytes: usize) -> Result<()> {
            anyhow::ensure!(to + bytes <= ring::RING, "copy past ring");
            self.queued.push((layer, expert, from, to, bytes));
            Ok(())
        }
        fn mark(&mut self) -> Result<()> {
            self.marked = self.queued.len();
            Ok(())
        }
        fn done(&mut self) -> Result<bool> {
            for (layer, expert, from, to, bytes) in self.queued.drain(..self.marked) {
                let src = &self.payloads[&(layer, expert)][from..from + bytes];
                // SAFETY: bounds checked in `copy` and arena stays alive for `self`.
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), self.base.add(to), bytes);
                }
            }
            self.marked = 0;
            Ok(true)
        }
    }

    struct InMemoryRingLink {
        sparks: Vec<(Arc<Arena>, Producer<HostRankCopier>)>,
        heads: Vec<Vec<u64>>,
        card_area: Arc<Mutex<Vec<u8>>>,
    }
    // SAFETY: each `Producer`'s raw pointer points exclusively into its paired `Arc<Arena>`
    // owned by the same `InMemoryRingLink` and is only accessed from the `PullTransport` thread.
    unsafe impl Send for InMemoryRingLink {}
    impl Link for InMemoryRingLink {
        fn ranks(&self) -> usize {
            self.sparks.len()
        }
        fn start(&mut self, rank: usize, op: Op, _card: u8) -> Result<bool> {
            let (arena, producer) = &mut self.sparks[rank];
            match op {
                Op::Write { index, words, count } => {
                    for i in 0..count {
                        arena.word(ORDERS, index + i).store(words[i], Release);
                    }
                    producer.step(BATCH)?;
                    producer.step(0)?;
                }
                Op::Head => {
                    producer.step(BATCH)?;
                    producer.step(0)?;
                    for i in 0..HEAD_WORDS {
                        self.heads[rank][i] = arena.word(STATUS, i).load(Acquire);
                    }
                }
                Op::Data { slot, bytes, card: _, offset } => {
                    let src = arena.bytes(slot * PIECE, bytes);
                    let mut dst = self.card_area.lock().unwrap();
                    let off = usize::try_from(offset)?;
                    dst[off..off + bytes].copy_from_slice(&src);
                }
            }
            Ok(true)
        }
        fn done(&mut self, _rank: usize) -> Result<bool> {
            Ok(true)
        }
        fn head(&self, rank: usize, index: usize) -> u64 {
            self.heads[rank][index]
        }
        fn fail(&mut self, _reason: &str) -> bool {
            true
        }
    }

    struct HostAreaMemory(usize);
    impl AreaMemory for HostAreaMemory {
        fn buffer(&self) -> cuteafd_ffi::CuteafdDeviceBuffer {
            cuteafd_ffi::CuteafdDeviceBuffer {
                ptr: std::ptr::null_mut(),
                bytes: self.0,
                device_id: 0,
                flags: 0,
            }
        }
    }

    struct CpuAreaRepack {
        card_area: Arc<Mutex<Vec<u8>>>,
        dst_buffers: BTreeMap<String, Vec<u8>>,
        next_fence: u64,
    }
    impl RepackExecutor for CpuAreaRepack {
        fn start_repack(
            &mut self,
            _slot: usize,
            slot_offset: u64,
            plan: &Fitq2RepackPlan,
        ) -> std::result::Result<u64, RepackStartError> {
            let off = slot_offset as usize;
            let guard = self.card_area.lock().unwrap();
            let slice = &guard[off..off + plan.total_pull_bytes];
            plan.execute_cpu(slice, &mut self.dst_buffers)
                .map_err(RepackStartError::PreEnqueue)?;
            let id = self.next_fence;
            self.next_fence += 1;
            Ok(id)
        }
        fn poll_repack(&mut self, _fence_id: u64) -> Result<bool> {
            Ok(true)
        }
        fn drain_repack_fallback(&mut self, _fence_id: u64) -> Result<()> {
            Ok(())
        }
    }

    let dir = tempfile::tempdir()?;
    materialize_fitq2_writer_3code(dir.path())?;
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let layer_id = 2usize;
    let prefix = "model.layers.2.mlp";
    let spark_world = 2usize;

    // 1. Ground-truth full RTX TP1 layer + partial RTX layer (2 local slots: experts 0, 1).
    let rtx_full_plan = plan_routed_layer_staging_ep(
        &view, prefix, 1, 0, 1, 0, false, false, ExpertTileOrder::InputMajor,
    )?;
    let mut rtx_full_sink = HostArenaSink::new(
        cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
            "e2e-rtx-full", rtx_full_plan.arena_regions.clone(),
        )?,
    );
    stage_routed_layer(view.snapshot(), &rtx_full_plan, &mut rtx_full_sink)?;

    let partial_plan = plan_partial_routed_layer_staging(
        &view, prefix, 1, 0, false, false, ExpertTileOrder::InputMajor, &[0, 1],
    )?;
    let mut partial_sink = HostArenaSink::new(
        cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
            "e2e-rtx-partial", partial_plan.arena_regions.clone(),
        )?,
    );
    stage_routed_layer(view.snapshot(), &partial_plan, &mut partial_sink)?;
    let partial_res = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
        V41Exl3Layer::Backbone(layer_id),
        &partial_plan,
    )?;
    let dst_buffers: BTreeMap<String, Vec<u8>> = partial_plan
        .arena_regions
        .iter()
        .map(|(n, _)| Ok((n.clone(), partial_sink.view_bytes(n)?.to_vec())))
        .collect::<Result<_>>()?;

    // 2. Stage both Spark ranks and build real `#1518` `Producer`s + `Catalog`s.
    let mut sparks = Vec::with_capacity(spark_world);
    let mut catalogs = Vec::with_capacity(spark_world);
    let mut expert_codes = Vec::new();
    let mut max_pull_bytes = 0usize;
    for rank in 0..spark_world {
        let sp_plan = plan_routed_layer_staging_ep(
            &view, prefix, spark_world, rank, 1, 0, true, false,
            ExpertTileOrder::InputMajor,
        )?;
        let mut sink = HostArenaSink::new(
            cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
                format!("e2e-spark-{rank}"), sp_plan.arena_regions.clone(),
            )?,
        );
        stage_routed_layer(view.snapshot(), &sp_plan, &mut sink)?;
        let sp_res = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
            V41Exl3Layer::Backbone(layer_id),
            &sp_plan,
        )?;
        let spec = build_fitq2_spark_export_spec(&sp_res, ExpertTileOrder::InputMajor)?;
        if rank == 0 {
            expert_codes = spec
                .experts
                .iter()
                .map(|e| ExpertCodePair { fc1_marker: e.fc1_marker, fc2_marker: e.fc2_marker })
                .collect();
        }
        let mut sizes = Vec::with_capacity(spec.experts.len());
        let mut payloads = BTreeMap::new();
        for (eid, exp) in spec.experts.iter().enumerate() {
            let mut bytes = Vec::with_capacity(exp.total_bytes);
            for ext in &exp.extents {
                let src = sink.view_bytes(&ext.buffer_name)?;
                bytes.extend_from_slice(&src[ext.offset..ext.offset + ext.bytes]);
            }
            sizes.push(exp.total_bytes as u32);
            payloads.insert((layer_id as u32, eid as u32), bytes);
        }
        max_pull_bytes = max_pull_bytes.max(sizes.iter().copied().max().unwrap_or(0) as usize * spark_world);
        let catalog = Catalog::new([(layer_id as u32, sizes)]);
        let arena = Arc::new(Arena::new());
        arena.word(ORDERS, ring::EPOCH).store(1, Release);
        let copier = HostRankCopier { base: arena.base(), payloads, queued: Vec::new(), marked: 0 };
        // SAFETY: `arena` lives alongside `producer` inside `sparks`.
        let mut producer = unsafe { Producer::new(arena.base(), copier, catalog.clone()) }?;
        producer.step(0)?;
        sparks.push((arena, producer));
        catalogs.push(catalog);
    }

    let slot_stride = (max_pull_bytes as u64).next_multiple_of(4096);
    let area_bytes = (slot_stride as usize) * 2;
    let card_area = Arc::new(Mutex::new(vec![0u8; area_bytes]));
    let link = InMemoryRingLink {
        sparks,
        heads: vec![vec![0; HEAD_WORDS]; spark_world],
        card_area: Arc::clone(&card_area),
    };
    let stamps: &'static Stamps = Box::leak(Box::default());
    stamps.restart(0);
    let areas: Vec<Box<dyn AreaMemory>> = vec![Box::new(HostAreaMemory(area_bytes))];
    let transport = PullTransport::start(link, areas, &catalogs, stamps, |_, _| {})?;
    let pull_client = PullTransportClient::new(transport, 0, spark_world)?;

    // 3. Build MasterResidentTable (`k_stage = 1` leaves local slot 1 free, expert 0 resident)
    //    and wire `OnlineSwapCoordinator` with `PullTransportClient` + `CpuAreaRepack`.
    let target_geom = Fitq2TargetGeometry {
        layer_id,
        world: 1,
        rank: 0,
        hidden: partial_plan.hidden,
        global_intermediate: partial_plan.global_intermediate,
        local_intermediate: partial_plan.local_intermediate,
        intermediate_offset: partial_plan.intermediate_start,
        experts: partial_plan.experts,
        gated: partial_plan.gated,
        tile_order: partial_plan.tile_order,
        tiers: partial_res.tiers.clone(),
        projection_counts: partial_res.projection_counts.clone(),
    };
    let tier = partial_res.tiers[0];
    let partial_fc1_count = partial_res.projection_counts[0][1];
    let master = MasterResidentTable::new(
        vec![MasterLayerInit {
            layer_id,
            layout: partial_res,
            gated: partial_plan.gated,
            expert_codes,
            descriptor_map: partial_plan.descriptor_map.clone(),
            resident_bitset: partial_plan.resident_bitset(),
            spark_resident: None,
            bitset_device_offset: 0,
        }],
        1,
    )?;
    assert!(master.layer(layer_id).unwrap().is_resident(0));
    assert!(!master.layer(layer_id).unwrap().is_resident(1));
    assert!(!master.layer(layer_id).unwrap().is_resident(3));

    let policy_cfg = OnlinePolicyConfig {
        base_hysteresis: 1.35,
        min_hold_ns: 0,
        max_in_flight: 2,
        max_swaps_per_step: 2,
        ..Default::default()
    };
    let mut coord = OnlineSwapCoordinator::new(
        policy_cfg,
        master,
        BTreeMap::from([(layer_id, target_geom)]),
        1,
        2,
        slot_stride,
        spark_world,
        Some(pull_client),
        CpuAreaRepack { card_area, dst_buffers, next_fence: 1 },
        0,
    )?;

    // 4. Observe hot misses on cold expert 3 via `WaveRouteObserver`, then tick until `#1518`
    //    PullTransport finishes pulling both Spark shares and coordinator commits SwapEpoch(1)!
    let observer = WaveRouteObserver::new(vec![layer_id], partial_plan.experts)?;
    let routes = vec![
        ExpertProtocolV2RouteEntry { row_index: 0, expert_id: 3, gate_weight: 1.0 },
    ];
    for _ in 0..8 {
        observer.record_masked_wave(layer_id, 1, &routes, &[0b1u32]);
    }
    let mut deltas = RouteDeltaBatch::default();
    observer.drain_deltas(&mut deltas);
    let summary = coord.tick(10_000_000, Some(&deltas), |_| Ok(true))?;
    assert_eq!(summary.swaps_requested, 1);

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    let mut t_ns = 20_000_000u64;
    while coord.telemetry().swaps_committed == 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for real #1518 PullTransport swap commit: {:?}",
            coord.telemetry()
        );
        std::thread::sleep(std::time::Duration::from_millis(2));
        t_ns += 2_000_000;
        coord.tick(t_ns, None, |_| Ok(true))?;
    }

    // 5. Verify atomic step-boundary commit + byte-exact repacked weights & rotations!
    let (epoch, changed) = coord.begin_lane_step(0, SwapEpoch(0))?;
    assert_eq!(epoch, SwapEpoch(1));
    assert_eq!(changed, vec![layer_id]);
    let layer_state = coord.master().layer(layer_id).unwrap();
    layer_state.validate()?;
    assert!(layer_state.is_resident(3), "cold expert 3 must now be resident");
    assert!(!layer_state.is_resident(0), "evicted expert 0 must now be cold");
    let promoted_bundle = layer_state.decode_bundle(3)?.unwrap();
    assert_eq!(promoted_bundle, SlotBundle { fc1_tier: 0, fc1_local: 1, fc2_tier: 0, fc2_local: 1 });

    // Compare promoted expert 3's rotations AND slot 1's tiles/row-scales against RTX TP1 ground truth!
    let repacked = &coord.repack().dst_buffers;
    let h = partial_plan.hidden;
    for rot in ["gate_suh", "up_suh", "down_svh"] {
        assert_eq!(
            &repacked[rot][3 * h * 2..4 * h * 2],
            &rtx_full_sink.view_bytes(rot)?[3 * h * 2..4 * h * 2],
            "e2e #1518 promoted expert 3 {rot} mismatch"
        );
    }
    let inter_stride = 3 * partial_plan.global_intermediate * 2;
    assert_eq!(
        &repacked["intermediate_rotations"][3 * inter_stride..4 * inter_stride],
        &rtx_full_sink.view_bytes("intermediate_rotations")?[3 * inter_stride..4 * inter_stride],
        "e2e #1518 promoted expert 3 intermediate_rotations mismatch"
    );
    // Compare expert 3's FC1 (`tier0_w13`, `tier0_w13_srow`) and FC2 (`tier0_w2`, `tier0_w2_srow`)
    // at `promoted_bundle.fc1_local == 1` against ground-truth expert 3's slot in `rtx_full_sink`!
    let e = rtx_full_plan.experts;
    let desc_bits = if e <= 512 { 9u32 } else { 10u32 };
    let local_mask = (1i32 << desc_bits) - 1;
    let gt_fc1_local = (rtx_full_plan.descriptor_map[e + 3] & local_mask) as usize;
    let gt_fc2_local = (rtx_full_plan.descriptor_map[2 * e + 3] & local_mask) as usize;
    let rtx_full_res = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
        V41Exl3Layer::Backbone(layer_id),
        &rtx_full_plan,
    )?;
    let full_fc1_count = rtx_full_res.projection_counts[0][1];
    let tile_bytes = cuteafd_loader_io::formats::fitq2::fitq2_marker_tile_bytes(tier as u32).unwrap();
    let tiles_per_proj = (partial_plan.hidden / 16) * (partial_plan.global_intermediate / 16);
    let proj_tile_bytes = tiles_per_proj * tile_bytes;

    // Gate tiles (plane 0 of tier0_w13) & Up tiles (plane 1 of tier0_w13) & Down tiles (tier0_w2):
    let gt_w13 = rtx_full_sink.view_bytes("tier0_w13")?;
    let dst_w13 = &repacked["tier0_w13"];
    // Gate plane:
    assert_eq!(
        &dst_w13[promoted_bundle.fc1_local * proj_tile_bytes..(promoted_bundle.fc1_local + 1) * proj_tile_bytes],
        &gt_w13[gt_fc1_local * proj_tile_bytes..(gt_fc1_local + 1) * proj_tile_bytes],
        "e2e #1518 promoted expert 3 gate tile payload mismatch"
    );
    // Up plane:
    let dst_up_off = (partial_fc1_count + promoted_bundle.fc1_local) * proj_tile_bytes;
    let gt_up_off = (full_fc1_count + gt_fc1_local) * proj_tile_bytes;
    assert_eq!(
        &dst_w13[dst_up_off..dst_up_off + proj_tile_bytes],
        &gt_w13[gt_up_off..gt_up_off + proj_tile_bytes],
        "e2e #1518 promoted expert 3 up tile payload mismatch"
    );
    // Down plane:
    let gt_w2 = rtx_full_sink.view_bytes("tier0_w2")?;
    let dst_w2 = &repacked["tier0_w2"];
    assert_eq!(
        &dst_w2[promoted_bundle.fc2_local * proj_tile_bytes..(promoted_bundle.fc2_local + 1) * proj_tile_bytes],
        &gt_w2[gt_fc2_local * proj_tile_bytes..(gt_fc2_local + 1) * proj_tile_bytes],
        "e2e #1518 promoted expert 3 down tile payload mismatch"
    );

    // Row scales (FP32, prefixed by `fitq_srow_header_bytes(tier)`):
    let hdr = cuteafd_loader_io::formats::exl3_storage::fitq_srow_header_bytes(tier);
    let fc1_srow = partial_plan.global_intermediate * 4;
    let fc2_srow = partial_plan.hidden * 4;
    let gt_w13_srow = rtx_full_sink.view_bytes("tier0_w13_srow")?;
    let dst_w13_srow = &repacked["tier0_w13_srow"];
    assert_eq!(
        &dst_w13_srow[hdr + promoted_bundle.fc1_local * fc1_srow..hdr + (promoted_bundle.fc1_local + 1) * fc1_srow],
        &gt_w13_srow[hdr + gt_fc1_local * fc1_srow..hdr + (gt_fc1_local + 1) * fc1_srow],
        "e2e #1518 promoted expert 3 gate srow mismatch"
    );
    let dst_up_srow = hdr + (partial_fc1_count + promoted_bundle.fc1_local) * fc1_srow;
    let gt_up_srow = hdr + (full_fc1_count + gt_fc1_local) * fc1_srow;
    assert_eq!(
        &dst_w13_srow[dst_up_srow..dst_up_srow + fc1_srow],
        &gt_w13_srow[gt_up_srow..gt_up_srow + fc1_srow],
        "e2e #1518 promoted expert 3 up srow mismatch"
    );
    let gt_w2_srow = rtx_full_sink.view_bytes("tier0_w2_srow")?;
    let dst_w2_srow = &repacked["tier0_w2_srow"];
    assert_eq!(
        &dst_w2_srow[hdr + promoted_bundle.fc2_local * fc2_srow..hdr + (promoted_bundle.fc2_local + 1) * fc2_srow],
        &gt_w2_srow[hdr + gt_fc2_local * fc2_srow..hdr + (gt_fc2_local + 1) * fc2_srow],
        "e2e #1518 promoted expert 3 down srow mismatch"
    );
    Ok(())
}

/// Review #5314 `[IMPORTANT]` #3: pre-DMA rank share & `slot_stride` bounds validation MUST reject
/// oversized shares (`sum > slot_stride`), wrong rank count, out-of-order ranks, or mismatched
/// per-rank byte lengths BEFORE issuing any `#1518` RDMA `request()` — protecting neighboring
/// staging slots currently read by GPU repack!
#[test]
fn pre_dma_rejects_oversized_or_mismatched_shares_without_issuing_request() -> Result<()> {
    let expected_share = fitq2_spark_share_bytes(
        TEST_H,
        TEST_I,
        TEST_WORLD,
        true,
        ExpertCodePair { fc1_marker: CODE_FQ4, fc2_marker: CODE_FQ4 },
    )? as u32;
    let mut coord = make_coordinator(2, 2)?;
    let slot_stride = coord.staging().slot_stride_bytes();
    let mut now = 1_000_000_000u64;

    // Warm up cold expert 5 on layer 3 so Arm 3 wants to promote it.
    let mut deltas = RouteDeltaBatch::default();
    deltas.layers.push((3, 10, vec![(5, 10)]));
    deltas.cold_routes = 10;
    deltas.observed_waves = 10;

    // Case 1: oversized per-rank shares whose sum exceeds `slot_stride` (would clobber slot 1!).
    let huge_half = (slot_stride / 2 + 4096) as u32;
    coord.pull_client().unwrap().set_share_override(Some(vec![
        Share { rank: 0, bytes: huge_half },
        Share { rank: 1, bytes: huge_half },
    ]));
    let s1 = coord.tick(now, Some(&deltas), |_| Ok(true))?;
    assert_eq!(s1.swaps_requested, 0);
    assert_eq!(
        coord.pull_client().unwrap().request_count(),
        0,
        "oversized shares must NEVER issue DMA request"
    );
    assert_eq!(coord.telemetry().pull_failed_mismatch, 1);
    assert_eq!(coord.staging().free_count(), 2, "staging slot stays Free");

    // Case 2: wrong rank count (1 share for world=2) after retry cooldown elapses.
    now += 6_000_000_000;
    coord
        .pull_client()
        .unwrap()
        .set_share_override(Some(vec![Share { rank: 0, bytes: expected_share }]));
    let s2 = coord.tick(now, Some(&deltas), |_| Ok(true))?;
    assert_eq!(s2.swaps_requested, 0);
    assert_eq!(
        coord.pull_client().unwrap().request_count(),
        0,
        "wrong rank count must NEVER issue DMA request"
    );
    assert_eq!(coord.telemetry().pull_failed_mismatch, 2);

    // Case 3: out-of-order rank indices `[1, 0]` after cooldown.
    now += 6_000_000_000;
    coord.pull_client().unwrap().set_share_override(Some(vec![
        Share { rank: 1, bytes: expected_share },
        Share { rank: 0, bytes: expected_share },
    ]));
    let s3 = coord.tick(now, Some(&deltas), |_| Ok(true))?;
    assert_eq!(s3.swaps_requested, 0);
    assert_eq!(
        coord.pull_client().unwrap().request_count(),
        0,
        "out-of-order ranks must NEVER issue DMA request"
    );
    assert_eq!(coord.telemetry().pull_failed_mismatch, 3);

    // Case 4: share byte count that fits slot_stride but disagrees with FITQ 2.0 code geometry.
    now += 6_000_000_000;
    coord.pull_client().unwrap().set_share_override(Some(vec![
        Share { rank: 0, bytes: expected_share.saturating_sub(64) },
        Share { rank: 1, bytes: expected_share.saturating_sub(64) },
    ]));
    let s4 = coord.tick(now, Some(&deltas), |_| Ok(true))?;
    assert_eq!(s4.swaps_requested, 0);
    assert_eq!(
        coord.pull_client().unwrap().request_count(),
        0,
        "mismatched FITQ2 share bytes must NEVER issue DMA request"
    );
    assert_eq!(coord.telemetry().pull_failed_mismatch, 4);

    // Case 5: restore valid shares — after cooldown, promotion proceeds cleanly!
    now += 6_000_000_000;
    coord.pull_client().unwrap().set_share_override(None);
    let s5 = coord.tick(now, Some(&deltas), |_| Ok(true))?;
    assert_eq!(s5.swaps_requested, 1);
    assert_eq!(coord.pull_client().unwrap().request_count(), 1);
    Ok(())
}

/// Review #5314 `[BLOCKER]` #2: prove that `RepackOwnerHold` releases BOTH the source `#1518`
/// pull `AreaLease` and owning destination weight-arena handles when repack stream quiescence is
/// proven (`Ok(())`), and permanently retains BOTH when repack stream drain fails (`Err(...)`) so
/// destination GPU arenas can never be freed while async repack copies may still write into them!
#[test]
fn repack_owner_hold_releases_on_proven_drain_and_quarantines_both_pull_and_dest_owners_on_unproven_drain()
-> Result<()> {
    use crate::shared::experts::pull::{Link, Op, Stamps};
    use crate::shared::experts::pull_ring::Catalog;
    use crate::shared::experts::pull_transport::{AreaMemory, PullTransport};
    use std::sync::atomic::{AtomicBool, Ordering::Acquire, Ordering::Release};
    use std::sync::Arc;

    struct DummyLink;
    impl Link for DummyLink {
        fn ranks(&self) -> usize { 1 }
        fn start(&mut self, _: usize, _: Op, _: u8) -> Result<bool> { Ok(true) }
        fn done(&mut self, _: usize) -> Result<bool> { Ok(true) }
        fn head(&self, _: usize, _: usize) -> u64 { 0 }
        fn fail(&mut self, _: &str) -> bool { true }
    }
    struct TrackedArea(Arc<AtomicBool>);
    impl AreaMemory for TrackedArea {
        fn buffer(&self) -> cuteafd_ffi::CuteafdDeviceBuffer {
            cuteafd_ffi::CuteafdDeviceBuffer {
                ptr: std::ptr::null_mut(),
                bytes: 4096,
                device_id: 0,
                flags: 0,
            }
        }
    }
    impl Drop for TrackedArea {
        fn drop(&mut self) {
            self.0.store(true, Release);
        }
    }
    struct TrackedDestArena(Arc<AtomicBool>);
    impl Drop for TrackedDestArena {
        fn drop(&mut self) {
            self.0.store(true, Release);
        }
    }

    let stamps: &'static Stamps = Box::leak(Box::default());
    let catalog = Catalog::new([(0, vec![1024])]);

    // Arm A: proven drain (`Ok(())`) -> BOTH pull area AND destination weight arena drop cleanly!
    let src_dropped_ok = Arc::new(AtomicBool::new(false));
    let dst_dropped_ok = Arc::new(AtomicBool::new(false));
    let transport_ok = PullTransport::start(
        DummyLink,
        vec![Box::new(TrackedArea(Arc::clone(&src_dropped_ok)))],
        &[catalog.clone()],
        stamps,
        |_, _| {},
    )?;
    let lease_ok = transport_ok.area(0)?;
    drop(transport_ok);
    assert!(!src_dropped_ok.load(Acquire), "lease holds pull area alive");
    let hold_ok = RepackOwnerHold::new(
        Some(lease_ok),
        vec![Box::new(TrackedDestArena(Arc::clone(&dst_dropped_ok)))],
    );
    assert!(hold_ok.finish(Ok(())));
    assert!(src_dropped_ok.load(Acquire), "proven drain must release pull area");
    assert!(dst_dropped_ok.load(Acquire), "proven drain must release destination weight owner");

    // Arm B: unproven drain (`Err(...)`) -> BOTH pull area AND destination weight arena stay retained!
    let src_dropped_err = Arc::new(AtomicBool::new(false));
    let dst_dropped_err = Arc::new(AtomicBool::new(false));
    let transport_err = PullTransport::start(
        DummyLink,
        vec![Box::new(TrackedArea(Arc::clone(&src_dropped_err)))],
        &[catalog],
        stamps,
        |_, _| {},
    )?;
    let lease_err = transport_err.area(0)?;
    drop(transport_err);
    let hold_err = RepackOwnerHold::new(
        Some(lease_err),
        vec![Box::new(TrackedDestArena(Arc::clone(&dst_dropped_err)))],
    );
    assert!(!hold_err.finish(Err(anyhow::anyhow!("simulated cuda_stream_synchronize failure"))));
    assert!(
        !src_dropped_err.load(Acquire),
        "unproven drain MUST permanently retain pull area lease"
    );
    assert!(
        !dst_dropped_err.load(Acquire),
        "unproven drain MUST permanently retain destination weight-arena owner"
    );
    Ok(())
}

/// `#1574` NemoChonk ungated `ClampedRelu2` (2-projection: `w1` + `w2`, NO `gate`) end-to-end
/// byte-exact oracle:
/// - Writes a multi-code ungated FITQ 2.0 fixture (`layers.0.experts.{0..4}.w{1,2}.weight`, mixed
///   `fq1p25` / `fq1p75` / `fq2` / `fq4` including mixed FC1/FC2 on expert 3!).
/// - Proves `build_fitq2_spark_export_spec` sets `gated == false`, emits 7 extents (NO `gate_suh`),
///   and matches `fitq2_spark_share_bytes(..., gated = false)` byte-for-byte (~0.67× of gated 3-proj!).
/// - Proves `Fitq2RepackPlan::execute_cpu` produces BIT-FOR-BIT identical RTX TP1 arena buffers to
///   `stage_routed_layer(..., HostArenaSink)` across BOTH Spark TP1 and TP2!
#[test]
fn fitq2_ungated_clamped_relu2_spark_export_and_repack_matches_rtx_tp1_byte_for_byte() -> Result<()> {
    use cuteafd_loader_io::formats::fitq2::fixture::{generate_custom_checkpoint, FixtureLinearSpec};
    use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;

    let hidden = 256usize;
    let inter = 256usize;
    let codes: [(&str, &str); 4] = [
        ("fq1p25", "fq1p25"),
        ("fq1p75", "fq1p75"),
        ("fq2", "fq2"),
        ("fq2", "fq1p75"),
    ];
    let dir = tempfile::tempdir()?;
    let mut signs = vec![
        ("L0.in.attn".to_owned(), hidden, 0i64),
        ("L0.in.mlp".to_owned(), hidden, 0i64),
    ];
    let mut linears = vec![FixtureLinearSpec {
        record_name: "layers.0.attention.wq.weight".into(),
        layer: 0,
        role: "proj".into(),
        shape: [hidden, hidden],
        code: "fq6".into(),
        sign_in: "L0.in.attn".into(),
        shard: 0,
    }];
    for (e, &(fc1, fc2)) in codes.iter().enumerate() {
        let down_sign = format!("L0.in.e{e}.w2");
        signs.push((down_sign.clone(), inter, 0));
        linears.push(FixtureLinearSpec {
            record_name: format!("layers.0.experts.{e}.w1.weight"),
            layer: 0,
            role: "proj".into(),
            shape: [inter, hidden],
            code: fc1.into(),
            sign_in: "L0.in.mlp".into(),
            shard: 0,
        });
        linears.push(FixtureLinearSpec {
            record_name: format!("layers.0.experts.{e}.w2.weight"),
            layer: 0,
            role: "proj".into(),
            shape: [hidden, inter],
            code: fc2.into(),
            sign_in: down_sign,
            shard: 0,
        });
    }
    let sign_refs: Vec<(&str, usize, i64, usize)> =
        signs.iter().map(|(n, s, l)| (n.as_str(), *s, *l, 0)).collect();
    let exacts = [("norm.weight", "BF16", vec![hidden], -1i64, "norm", 0usize)];
    generate_custom_checkpoint(dir.path(), 1, 1, Some(Some(128)), &sign_refs, &linears, &exacts);

    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let prefix = "layers.0";
    let rtx_full_plan = plan_routed_layer_staging_ep(
        &view,
        prefix,
        1,
        0,
        1,
        0,
        false,
        false,
        ExpertTileOrder::InputMajor,
    )?;
    assert!(!rtx_full_plan.gated, "ungated fixture must stage with gated=false");
    assert!(
        rtx_full_plan.arena_regions.iter().all(|(name, _)| name != "gate_suh"),
        "ungated RTX arena must NOT allocate gate_suh"
    );

    let mut rtx_full_sink = HostArenaSink::new(WeightArenaLayout::new(
        "nemochonk-ungated-rtx-full",
        rtx_full_plan.arena_regions.clone(),
    )?);
    stage_routed_layer(view.snapshot(), &rtx_full_plan, &mut rtx_full_sink)?;
    let rtx_full_res = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
        V41Exl3Layer::Backbone(0),
        &rtx_full_plan,
    )?;

    for spark_world in [1usize, 2usize] {
        let mut spark_sinks = Vec::with_capacity(spark_world);
        let mut spark_specs = Vec::with_capacity(spark_world);
        for rank in 0..spark_world {
            let sp_plan = plan_routed_layer_staging_ep(
                &view,
                prefix,
                spark_world,
                rank,
                1,
                0,
                true,
                false,
                ExpertTileOrder::InputMajor,
            )?;
            assert!(!sp_plan.gated);
            let mut sink = HostArenaSink::new(WeightArenaLayout::new(
                format!("nemochonk-ungated-spark-r{rank}"),
                sp_plan.arena_regions.clone(),
            )?);
            stage_routed_layer(view.snapshot(), &sp_plan, &mut sink)?;
            let sp_res = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
                V41Exl3Layer::Backbone(0),
                &sp_plan,
            )?;
            let spec = build_fitq2_spark_export_spec(&sp_res, ExpertTileOrder::InputMajor)?;
            assert!(!spec.gated, "Spark export spec must be ungated");
            for exp in &spec.experts {
                assert_eq!(exp.extents.len(), 7, "ungated export must carry 7 extents (no gate_suh)");
                assert!(
                    exp.extents.iter().all(|ex| ex.buffer_name != "gate_suh"),
                    "ungated export must not reference gate_suh"
                );
                let pair = ExpertCodePair {
                    fc1_marker: exp.fc1_marker,
                    fc2_marker: exp.fc2_marker,
                };
                let ungated_share = fitq2_spark_share_bytes(hidden, inter, spark_world, false, pair)?;
                let gated_share = fitq2_spark_share_bytes(hidden, inter, spark_world, true, pair)?;
                assert_eq!(exp.total_bytes, ungated_share, "export bytes must match ungated formula");
                assert!(
                    ungated_share < gated_share,
                    "ungated share {ungated_share} must be strictly less than gated {gated_share}"
                );
            }
            spark_sinks.push(sink);
            spark_specs.push(spec);
        }

        let mut dst_buffers: BTreeMap<String, Vec<u8>> = rtx_full_plan
            .arena_regions
            .iter()
            .map(|(name, bytes)| (name.clone(), vec![0u8; *bytes]))
            .collect();
        for spec_buf in &rtx_full_res.buffers {
            if !spec_buf.initial_words.is_empty() {
                let dst = dst_buffers.get_mut(&spec_buf.name).unwrap();
                for (chunk, &w) in dst.chunks_exact_mut(4).zip(&spec_buf.initial_words) {
                    chunk.copy_from_slice(&w.to_le_bytes());
                }
            }
        }
        let target_geom = Fitq2TargetGeometry {
            layer_id: 0,
            world: 1,
            rank: 0,
            hidden: rtx_full_plan.hidden,
            global_intermediate: rtx_full_plan.global_intermediate,
            local_intermediate: rtx_full_plan.local_intermediate,
            intermediate_offset: rtx_full_plan.intermediate_start,
            experts: rtx_full_plan.experts,
            gated: false,
            tile_order: rtx_full_plan.tile_order,
            tiers: rtx_full_res.tiers.clone(),
            projection_counts: rtx_full_res.projection_counts.clone(),
        };
        let e = rtx_full_plan.experts;
        let desc_bits = 9u32;
        let local_mask = (1i32 << desc_bits) - 1;
        for eid in 0..e {
            let mut pull_slot = Vec::new();
            let mut share_lens = Vec::with_capacity(spark_world);
            for rank in 0..spark_world {
                let exp_spec = &spark_specs[rank].experts[eid];
                share_lens.push(exp_spec.total_bytes);
                for ext in &exp_spec.extents {
                    let src_buf = spark_sinks[rank].view_bytes(&ext.buffer_name)?;
                    pull_slot.extend_from_slice(&src_buf[ext.offset..ext.offset + ext.bytes]);
                }
            }
            // In ungated layout, descriptor row 0 holds `w1` (FC1) and row 1 holds `w2` (FC2);
            // `rtx_full_plan.descriptor_map` stores `[gate_or_w1, up_or_w1, down]` rows (3*E).
            let fc1_word = rtx_full_plan.descriptor_map[e + eid];
            let fc2_word = rtx_full_plan.descriptor_map[2 * e + eid];
            let dst_bundle = SlotBundle {
                fc1_tier: (fc1_word >> desc_bits) as usize,
                fc1_local: (fc1_word & local_mask) as usize,
                fc2_tier: (fc2_word >> desc_bits) as usize,
                fc2_local: (fc2_word & local_mask) as usize,
            };
            let pair = ExpertCodePair {
                fc1_marker: spark_specs[0].experts[eid].fc1_marker,
                fc2_marker: spark_specs[0].experts[eid].fc2_marker,
            };
            let plan = Fitq2RepackPlan::build(&target_geom, spark_world, eid, pair, dst_bundle, &share_lens)?;
            plan.execute_cpu(&pull_slot, &mut dst_buffers)?;
        }

        // Compare EVERY single weight/scale/sign/rotation buffer byte-for-byte against `rtx_full_sink`!
        for (name, _) in &rtx_full_plan.arena_regions {
            if name == "descriptor_map" {
                continue;
            }
            let expected = rtx_full_sink.view_bytes(name)?;
            let actual = &dst_buffers[name];
            assert_eq!(
                actual, expected,
                "spark_world={spark_world}: ungated ClampedRelu2 repacked buffer {name} differs from RTX TP1 ground truth"
            );
        }
    }
    Ok(())
}

/// `#1570` EP2 × TP2 (4 Sparks, `ep_rank = rank / 2`, `tp_rank = rank % 2`, as on Ling-3.3-flash
/// 4bpw 1×RTX + 4 Sparks): proves `build_fitq2_spark_export_spec` emits exact global expert IDs
/// (`0..E/2` on ranks 0..2, `E/2..E` on ranks 2..4), sparse `Catalog` maps each expert strictly to
/// its EP group's `routed_tp = 2` ranks, `Fitq2RepackPlan::execute_cpu` reproduces the RTX TP1
/// arena 100% byte-for-byte across all experts, and `OnlineSwapCoordinator::with_routed_tp(2)`
/// commits promotions from `ep_rank = 1` (ranks `[2, 3]`) while rejecting wrong rank pairs pre-DMA!
#[test]
fn fitq2_ep2_tp2_four_spark_export_and_repack_matches_rtx_tp1_byte_for_byte() -> Result<()> {
    use crate::shared::experts::pull::{Board, Failure, PullError, Share};
    use crate::shared::experts::pull_ring::Catalog;
    use std::sync::Mutex;

    let dir = tempfile::tempdir()?;
    materialize_fitq2_writer_3code(dir.path())?;
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let layer_id = 0usize;
    let prefix = "model.layers.0.mlp";

    // 1. Ground-truth full RTX TP1 layer (`E = 4`, `I = 256`, mixed 3-code including expert 3!).
    let rtx_full_plan = plan_routed_layer_staging_ep(
        &view,
        prefix,
        1,
        0,
        1,
        0,
        false,
        false,
        ExpertTileOrder::InputMajor,
    )?;
    let mut rtx_full_sink = HostArenaSink::new(
        cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
            "rtx-full-ep2tp2",
            rtx_full_plan.arena_regions.clone(),
        )?,
    );
    stage_routed_layer(view.snapshot(), &rtx_full_plan, &mut rtx_full_sink)?;
    let rtx_full_residency = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
        V41Exl3Layer::Backbone(layer_id),
        &rtx_full_plan,
    )?;
    assert_eq!((rtx_full_residency.ep_groups, rtx_full_residency.ep_rank), (1, 0));

    // 2. Stage all 4 EP2 × TP2 Spark ranks (`ep_rank = rank / 2`, `tp_rank = rank % 2`, `local_E = 2`, `local_I = 128`).
    let spark_world = 4usize;
    let ep_groups = 2usize;
    let routed_tp = 2usize;
    let mut spark_sinks = Vec::with_capacity(spark_world);
    let mut spark_specs = Vec::with_capacity(spark_world);
    let mut catalogs = Vec::with_capacity(spark_world);
    for rank in 0..spark_world {
        let ep_rank = rank / routed_tp;
        let tp_rank = rank % routed_tp;
        let sp_plan = plan_routed_layer_staging_ep(
            &view,
            prefix,
            routed_tp,
            tp_rank,
            ep_groups,
            ep_rank,
            true,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        assert_eq!((sp_plan.ep_groups, sp_plan.ep_rank, sp_plan.experts), (2, ep_rank, 2));
        let mut sink = HostArenaSink::new(
            cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
                format!("spark-ep2tp2-r{rank}"),
                sp_plan.arena_regions.clone(),
            )?,
        );
        stage_routed_layer(view.snapshot(), &sp_plan, &mut sink)?;
        let sp_residency = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
            V41Exl3Layer::Backbone(layer_id),
            &sp_plan,
        )?;
        assert_eq!((sp_residency.ep_groups, sp_residency.ep_rank), (2, ep_rank));
        let spec = build_fitq2_spark_export_spec(&sp_residency, ExpertTileOrder::InputMajor)?;
        assert_eq!((spec.total_experts, spec.ep_groups, spec.ep_rank), (4, 2, ep_rank));
        let mut sizes = vec![0u32; spec.total_experts];
        for exp in &spec.experts {
            sizes[exp.expert_id] = exp.total_bytes as u32;
        }
        // Ranks 0,1 own global experts [0, 1]; ranks 2,3 own global experts [2, 3].
        if ep_rank == 0 {
            assert!(sizes[0] > 0 && sizes[1] > 0 && sizes[2] == 0 && sizes[3] == 0);
        } else {
            assert!(sizes[0] == 0 && sizes[1] == 0 && sizes[2] > 0 && sizes[3] > 0);
        }
        catalogs.push(Catalog::new([(layer_id as u32, sizes)]));
        spark_sinks.push(sink);
        spark_specs.push(spec);
    }

    // Build `shares[(layer, global_expert)]` identically to `PullTransport::start`.
    let mut shares_map = BTreeMap::<(u32, u32), Vec<Share>>::new();
    for (rank, catalog) in catalogs.iter().enumerate() {
        for (layer, experts) in catalog.layers() {
            for (expert, &bytes) in experts.iter().enumerate().filter(|(_, &b)| b > 0) {
                shares_map
                    .entry((layer, expert as u32))
                    .or_default()
                    .push(Share { rank: rank as u8, bytes });
            }
        }
    }
    assert_eq!(
        shares_map[&(0, 0)].iter().map(|s| s.rank).collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert_eq!(
        shares_map[&(0, 3)].iter().map(|s| s.rank).collect::<Vec<_>>(),
        vec![2, 3]
    );

    // 3. Reconstruct EVERY expert `0..4` into a zeroed RTX TP1 arena via `Fitq2RepackPlan(routed_tp = 2)`!
    let mut dst_buffers: BTreeMap<String, Vec<u8>> = rtx_full_plan
        .arena_regions
        .iter()
        .map(|(name, bytes)| (name.clone(), vec![0u8; *bytes]))
        .collect();
    for spec_buf in &rtx_full_residency.buffers {
        if !spec_buf.initial_words.is_empty() {
            let dst = dst_buffers.get_mut(&spec_buf.name).unwrap();
            for (chunk, &w) in dst.chunks_exact_mut(4).zip(&spec_buf.initial_words) {
                chunk.copy_from_slice(&w.to_le_bytes());
            }
        }
    }
    let target_geom = Fitq2TargetGeometry {
        layer_id,
        world: 1,
        rank: 0,
        hidden: rtx_full_plan.hidden,
        global_intermediate: rtx_full_plan.global_intermediate,
        local_intermediate: rtx_full_plan.local_intermediate,
        intermediate_offset: rtx_full_plan.intermediate_start,
        experts: rtx_full_plan.experts,
        gated: rtx_full_plan.gated,
        tile_order: rtx_full_plan.tile_order,
        tiers: rtx_full_residency.tiers.clone(),
        projection_counts: rtx_full_residency.projection_counts.clone(),
    };
    let e = rtx_full_plan.experts;
    let desc_bits = 9u32;
    let local_mask = (1i32 << desc_bits) - 1;
    for eid in 0..e {
        let expert_shares = &shares_map[&(0u32, eid as u32)];
        assert_eq!(expert_shares.len(), routed_tp);
        let mut pull_slot = Vec::new();
        let mut share_lens = Vec::with_capacity(routed_tp);
        let mut codes = None;
        for sh in expert_shares {
            let rank = usize::from(sh.rank);
            let exp_spec = spark_specs[rank]
                .experts
                .iter()
                .find(|ex| ex.expert_id == eid)
                .expect("expert present on its EP rank");
            codes = Some(ExpertCodePair {
                fc1_marker: exp_spec.fc1_marker,
                fc2_marker: exp_spec.fc2_marker,
            });
            share_lens.push(exp_spec.total_bytes);
            for ext in &exp_spec.extents {
                let src_buf = spark_sinks[rank].view_bytes(&ext.buffer_name)?;
                pull_slot.extend_from_slice(&src_buf[ext.offset..ext.offset + ext.bytes]);
            }
        }
        let up_word = rtx_full_plan.descriptor_map[e + eid];
        let down_word = rtx_full_plan.descriptor_map[2 * e + eid];
        let dst_bundle = SlotBundle {
            fc1_tier: (up_word >> desc_bits) as usize,
            fc1_local: (up_word & local_mask) as usize,
            fc2_tier: (down_word >> desc_bits) as usize,
            fc2_local: (down_word & local_mask) as usize,
        };
        let plan = Fitq2RepackPlan::build(
            &target_geom,
            routed_tp,
            eid,
            codes.unwrap(),
            dst_bundle,
            &share_lens,
        )?;
        plan.execute_cpu(&pull_slot, &mut dst_buffers)?;
    }
    for (name, _) in &rtx_full_plan.arena_regions {
        assert_eq!(
            dst_buffers[name].as_slice(),
            rtx_full_sink.view_bytes(name)?,
            "EP2xTP2 4-Spark -> TP1 RTX repack mismatch on buffer {name}"
        );
    }

    // 4. Verify `OnlineSwapCoordinator::with_routed_tp(2)` promotes expert 3 (ranks [2, 3])
    //    AND rejects corrupted rank mapping (ranks [0, 1] for expert 3) pre-DMA without issuing DMA!
    struct EpPull {
        shares: Mutex<BTreeMap<(u32, u32), Vec<Share>>>,
        board: Board,
        serial: Mutex<u64>,
        requests: Mutex<Vec<ExpertKey>>,
    }
    impl ExpertPullClient for EpPull {
        fn spark_world(&self) -> usize { 4 }
        fn shares(&self, key: ExpertKey) -> std::result::Result<Vec<Share>, PullError> {
            self.shares.lock().unwrap().get(&(key.layer, key.expert)).cloned().ok_or(PullError::Unknown(key))
        }
        fn request(&self, key: ExpertKey, _offset: u64) -> std::result::Result<Ticket, PullError> {
            self.requests.lock().unwrap().push(key);
            let mut s = self.serial.lock().unwrap();
            *s += 1;
            self.board.open(*s).ok_or(PullError::Full)
        }
        fn state(&self, _ticket: Ticket) -> State { State::Complete }
        fn cancel(&self, _ticket: Ticket) {}
        fn close(&self, ticket: Ticket) { self.board.close(ticket); }
    }
    struct ReadyRepack(u64);
    impl RepackExecutor for ReadyRepack {
        fn start_repack(&mut self, _: usize, _: u64, plan: &Fitq2RepackPlan) -> std::result::Result<u64, RepackStartError> {
            assert_eq!(plan.spark_world, 2, "EP2xTP2 repack must receive routed_tp=2 shares");
            self.0 += 1;
            Ok(self.0)
        }
        fn poll_repack(&mut self, _: u64) -> Result<bool> { Ok(true) }
        fn drain_repack_fallback(&mut self, _: u64) -> Result<()> { Ok(Failure::Link).map(|_| ()) }
    }

    // Use layer 2 (all 4 experts uniform `fq1p25`) so expert 0 & 1 share code pair with cold expert 3!
    let l2_prefix = "model.layers.2.mlp";
    let l2_partial = plan_partial_routed_layer_staging(
        &view, l2_prefix, 1, 0, false, false, ExpertTileOrder::InputMajor, &[0, 1],
    )?;
    let l2_res = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
        V41Exl3Layer::Backbone(2), &l2_partial,
    )?;
    let l2_sp = plan_routed_layer_staging_ep(
        &view, l2_prefix, 2, 0, 2, 1, true, false, ExpertTileOrder::InputMajor,
    )?;
    let l2_sp_res = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
        V41Exl3Layer::Backbone(2), &l2_sp,
    )?;
    let l2_spec = build_fitq2_spark_export_spec(&l2_sp_res, ExpertTileOrder::InputMajor)?;
    let code = ExpertCodePair {
        fc1_marker: l2_spec.experts[0].fc1_marker,
        fc2_marker: l2_spec.experts[0].fc2_marker,
    };
    let share_b = l2_spec.experts[0].total_bytes as u32;
    let max_pull = (share_b as u64) * 2;
    let (slot_stride, _) = cuteafd_core::expert_cache::online_pull_area_logical_bytes(max_pull, 2)?;
    let l2_geom = Fitq2TargetGeometry {
        layer_id: 2,
        world: 1,
        rank: 0,
        hidden: l2_partial.hidden,
        global_intermediate: l2_partial.global_intermediate,
        local_intermediate: l2_partial.local_intermediate,
        intermediate_offset: l2_partial.intermediate_start,
        experts: 4,
        gated: true,
        tile_order: ExpertTileOrder::InputMajor,
        tiers: l2_res.tiers.clone(),
        projection_counts: l2_res.projection_counts.clone(),
    };
    let master = MasterResidentTable::new(
        vec![MasterLayerInit {
            layer_id: 2,
            layout: l2_res,
            gated: true,
            expert_codes: vec![code; 4],
            descriptor_map: l2_partial.descriptor_map.clone(),
            resident_bitset: l2_partial.resident_bitset(),
            spark_resident: None,
            bitset_device_offset: 0,
        }],
        1,
    )?;

    // First test wrong ranks `[0, 1]` for cold expert 3 (belongs to `ep_rank = 1` -> `[2, 3]`): MUST fail pre-DMA!
    let mut bad_shares = BTreeMap::new();
    bad_shares.insert(
        (2u32, 3u32),
        vec![Share { rank: 0, bytes: share_b }, Share { rank: 1, bytes: share_b }],
    );
    let policy_cfg = OnlinePolicyConfig {
        max_in_flight: 1,
        max_swaps_per_step: 1,
        min_hold_ns: 0,
        retry_cooldown_ns: 1_000,
        base_hysteresis: 1.0,
        max_hysteresis: 1.0,
        ..Default::default()
    };
    let mut coord = OnlineSwapCoordinator::new(
        policy_cfg,
        master,
        BTreeMap::from([(2, l2_geom)]),
        1,
        2,
        slot_stride,
        4,
        Some(EpPull {
            shares: Mutex::new(bad_shares),
            board: Board::default(),
            serial: Mutex::new(0),
            requests: Mutex::new(Vec::new()),
        }),
        ReadyRepack(0),
        1_000,
    )?
    .with_routed_tp(2)?;
    let hot3 = RouteDeltaBatch {
        hot_routes: 0,
        cold_routes: 50,
        observed_waves: 5,
        layers: vec![(2, 5, vec![(3, 50)])],
    };
    let s_bad = coord.tick(10_000_000, Some(&hot3), |_| Ok(true))?;
    assert_eq!(s_bad.swaps_requested, 0, "wrong EP ranks [0,1] for expert 3 must fail pre-DMA");
    assert_eq!(coord.telemetry().pull_failed_mismatch, 1);
    assert!(coord.pull_client().unwrap().requests.lock().unwrap().is_empty());

    // Now supply exact EP1 ranks `[2, 3]` for cold expert 3 -> pull, repack, and commit succeed!
    coord.pull_client().unwrap().shares.lock().unwrap().insert(
        (2u32, 3u32),
        vec![Share { rank: 2, bytes: share_b }, Share { rank: 3, bytes: share_b }],
    );
    let s1 = coord.tick(20_000_000, Some(&hot3), |_| Ok(true))?;
    assert_eq!(s1.swaps_requested, 1);
    let _ = coord.tick(21_000_000, None, |_| Ok(true))?; // Complete -> Repacking
    let s3 = coord.tick(22_000_000, None, |_| Ok(true))?; // Repacking -> Committed
    assert_eq!(s3.swaps_committed, 1);
    assert!(coord.master().layer(2).unwrap().is_resident(3));
    Ok(())
}

/// `#1520` Step 4 Option C3 (Decision #455, Codex #52344):
/// Pinned-map verify-vs-decode invariance — even when `#1518` RDMA pulls AND async GPU repacks
/// complete mid-round (between draft and verify), `MasterResidentTable` and `global_epoch` stay
/// byte-identical so verify and sequential plain decode observe the exact same resident map `R_E`.
#[test]
fn option_c3_pinned_map_verify_vs_decode_invariance_under_concurrent_repack() -> Result<()> {
    let mut coord = make_coordinator(2, 4)?;
    let l3_desc_before = coord.master().layer(3).unwrap().descriptor_map.clone();
    let l3_bits_before = coord.master().layer(3).unwrap().resident_bitset.clone();
    let l4_desc_before = coord.master().layer(4).unwrap().descriptor_map.clone();
    let l4_bits_before = coord.master().layer(4).unwrap().resident_bitset.clone();

    // Begin speculative round: pin active map at epoch 0.
    let (pin, pinned_ep) = coord.begin_spec_round();
    assert_eq!(pinned_ep, SwapEpoch(0));
    assert!(coord.is_map_pinned());
    assert_eq!(coord.pinned_epoch(), Some(SwapEpoch(0)));
    assert_eq!(coord.telemetry().active_map_pins, 1);
    assert_eq!(coord.telemetry().pinned_rounds_started, 1);

    // Hot signal arrives and pull #1 starts during the pinned round.
    let d1 = RouteDeltaBatch {
        layers: vec![(3, 5, vec![(5, 25)])],
        hot_routes: 2,
        cold_routes: 25,
        observed_waves: 5,
    };
    let s1 = coord.pump_transfers(1_000, Some(&d1), |_| Ok(true))?;
    assert_eq!(s1.swaps_requested, 1);
    assert_eq!(s1.swaps_committed, 0);
    assert!(s1.map_pinned);

    // Pull #1 completes mid-round (during draft) -> pump submits async GPU repack immediately!
    let t1 = coord.pull_client().unwrap().last_ticket();
    coord.pull_client().unwrap().set_state(t1, State::Complete);
    let s2 = coord.pump_transfers(2_000, None, |_| Ok(true))?;
    assert_eq!(s2.swaps_committed, 0);
    assert!(matches!(
        coord.staging().state(0),
        Some(StagingSlotState::Repacking { layer_id: 3, promote_expert: 5, .. })
    ));

    // Async GPU repack finishes BEFORE verify even runs!
    // Even if a mid-round `tick()` runs (e.g., NemoChonk `mtp_draft` -> `complete()`), the map
    // MUST stay strictly frozen at `SwapEpoch(0)` and defer commit to `ready_commits`!
    coord.repack_mut().set_ready(1, Ok(true));
    let s3 = coord.tick(3_000, None, |_| Ok(true))?;
    assert_eq!(s3.swaps_committed, 0, "pinned round MUST NOT commit swap mid-round");
    assert_eq!(s3.swaps_deferred, 1);
    assert_eq!(s3.ready_commits_pending, 1);
    assert_eq!(s3.epoch, SwapEpoch(0));
    assert_eq!(coord.ready_commit_count(), 1);
    assert_eq!(coord.telemetry().swaps_deferred_by_pin, 1);
    // Staging slot 0 was freed immediately once GPU repack completed!
    assert!(matches!(coord.staging().state(0), Some(StagingSlotState::Free)));
    // Explicit `commit_ready_swaps` while pinned also refuses to mutate the map.
    assert_eq!(coord.commit_ready_swaps(3_500)?, 0);

    // Verify (lane 0) and sequential plain decode oracle (lane 1) observe byte-identical maps!
    let (ep_verify, changed_verify) = coord.begin_lane_step(0, SwapEpoch(0))?;
    let (ep_decode, changed_decode) = coord.begin_lane_step(1, SwapEpoch(0))?;
    assert_eq!(ep_verify, SwapEpoch(0));
    assert_eq!(ep_decode, SwapEpoch(0));
    assert!(changed_verify.is_empty());
    assert!(changed_decode.is_empty());
    assert_eq!(coord.master().layer(3).unwrap().descriptor_map, l3_desc_before);
    assert_eq!(coord.master().layer(3).unwrap().resident_bitset, l3_bits_before);
    assert_eq!(coord.master().layer(4).unwrap().descriptor_map, l4_desc_before);
    assert_eq!(coord.master().layer(4).unwrap().resident_bitset, l4_bits_before);
    coord.end_lane_step(0, ep_verify, 10)?;
    coord.end_lane_step(1, ep_decode, 11)?;

    // Release pin at verified boundary and tick -> deferred swap commits atomically (`0 -> 1`).
    assert_eq!(coord.end_spec_round(pin)?, SwapEpoch(0));
    assert!(!coord.is_map_pinned());
    let s4 = coord.tick(4_000, None, |_| Ok(true))?;
    assert_eq!(s4.swaps_committed, 1);
    assert_eq!(s4.ready_commits_pending, 0);
    assert_eq!(s4.epoch, SwapEpoch(1));
    assert!(coord.master().layer(3).unwrap().is_resident(5));
    assert_eq!(coord.telemetry().active_map_pins, 0);
    assert_eq!(coord.telemetry().pinned_rounds_released, 1);
    Ok(())
}

/// `#1520` Step 4 Option C3 (Operator/Codex #52471):
/// Continuous async `#1518` RDMA staging & repack overlap while the snapshot is pinned:
/// with ONLY 1 staging slot (`staging_slots = 1`), completing Repack #1 mid-round frees staging
/// slot 0 IMMEDIATELY and launches Pull #2 into slot 0 while the draft+verify round is STILL
/// pinned; at the round boundary, Swap #1 commits with reader-fenced eviction while Repack #2
/// stays cleanly in flight (never stalled or cancelled!).
#[test]
fn option_c3_continuous_async_swap_overlap_frees_staging_and_launches_next_pull_while_pinned() -> Result<()> {
    // Tight `staging_slots = 1` proves zero staging-slot saturation across pinned rounds!
    let mut coord = make_coordinator(2, 1)?;
    let (pin, ep0) = coord.begin_spec_round();
    assert_eq!(ep0, SwapEpoch(0));

    // Seed demand for BOTH layer 3 (expert 5) and layer 4 (expert 6).
    let demand = RouteDeltaBatch {
        layers: vec![(3, 4, vec![(5, 30)]), (4, 4, vec![(6, 20)])],
        hot_routes: 0,
        cold_routes: 50,
        observed_waves: 8,
    };
    let s1 = coord.pump_transfers(1_000, Some(&demand), |_| Ok(false))?;
    assert_eq!(s1.swaps_requested, 1, "single staging slot launches highest-gain L3 pull first");
    assert!(matches!(
        coord.staging().state(0),
        Some(StagingSlotState::Pulling { layer_id: 3, promote_expert: 5, .. })
    ));

    // Pull #1 finishes during draft -> pump immediately closes ticket & starts Repack #1 on slot 0.
    let t1 = coord.pull_client().unwrap().last_ticket();
    coord.pull_client().unwrap().set_state(t1, State::Complete);
    let _ = coord.pump_transfers(2_000, None, |_| Ok(false))?;
    assert_eq!(coord.pull_client().unwrap().close_calls(t1), 1);
    assert!(matches!(
        coord.staging().state(0),
        Some(StagingSlotState::Repacking { layer_id: 3, promote_expert: 5, repack_fence_id: 1, .. })
    ));

    // Repack #1 finishes while STILL pinned!
    // Pump MUST:
    //  1) defer Swap #1 into `ready_commits` (map frozen at epoch 0),
    //  2) free staging slot 0 IMMEDIATELY, AND
    //  3) launch Pull #2 (L4 expert 6) into the freed staging slot 0 in the SAME call!
    coord.repack_mut().set_ready(1, Ok(true));
    let s2 = coord.pump_transfers(3_000, None, |_| Ok(false))?;
    assert_eq!(s2.swaps_committed, 0);
    assert_eq!(s2.swaps_deferred, 1);
    assert_eq!(s2.swaps_requested, 1, "freed staging slot 0 must immediately launch L4 pull while pinned");
    assert_eq!(s2.ready_commits_pending, 1);
    assert_eq!(coord.global_epoch(), SwapEpoch(0));
    assert!(matches!(
        coord.staging().state(0),
        Some(StagingSlotState::Pulling { layer_id: 4, promote_expert: 6, .. })
    ));

    // Pull #2 ALSO lands during verify -> starts Repack #2 (fence 2, still running on GPU).
    let t2 = coord.pull_client().unwrap().last_ticket();
    coord.pull_client().unwrap().set_state(t2, State::Complete);
    let _ = coord.pump_transfers(4_000, None, |_| Ok(false))?;
    assert!(matches!(
        coord.staging().state(0),
        Some(StagingSlotState::Repacking { layer_id: 4, promote_expert: 6, repack_fence_id: 2, .. })
    ));

    // Verify executes on pinned epoch 0 and submits GPU completion fence 100 (still in flight).
    let (verify_ep, changed) = coord.begin_lane_step(0, SwapEpoch(0))?;
    assert_eq!(verify_ep, SwapEpoch(0));
    assert!(changed.is_empty());
    coord.end_lane_step(0, verify_ep, 100)?;

    // Round boundary: release pin and tick while verify fence 100 AND Repack #2 are STILL running!
    coord.end_spec_round(pin)?;
    let s3 = coord.tick(5_000, None, |_| Ok(false))?;
    assert_eq!(s3.swaps_committed, 1, "Swap #1 commits atomically at round boundary");
    assert_eq!(s3.epoch, SwapEpoch(1));
    assert_eq!(s3.ready_commits_pending, 0);
    assert!(coord.master().layer(3).unwrap().is_resident(5));
    // Verify fence 100 is still running -> evicted L3 bundle MUST stay fenced in `retiring`!
    assert_eq!(coord.master().retiring_count(), 1);
    assert!(coord.policy().is_retiring(3, 1).unwrap());
    // Incomplete Repack #2 MUST stay cleanly in flight (NOT stalled or cancelled!).
    assert!(matches!(
        coord.staging().state(0),
        Some(StagingSlotState::Repacking { layer_id: 4, promote_expert: 6, repack_fence_id: 2, .. })
    ));

    // Next tick: verify fence 100 completes AND Repack #2 finishes -> retired L3 slot reclaims and
    // Swap #2 commits cleanly!
    coord.repack_mut().set_ready(2, Ok(true));
    let s4 = coord.tick(6_000, None, |fid| Ok(fid == 100))?;
    assert_eq!(s4.steps_retired, 1);
    assert_eq!(s4.bundles_reclaimed, 1);
    assert_eq!(s4.swaps_committed, 1);
    assert_eq!(s4.epoch, SwapEpoch(2));
    assert!(coord.master().layer(4).unwrap().is_resident(6));
    assert_eq!(coord.master().retiring_count(), 0);
    assert!(matches!(coord.staging().state(0), Some(StagingSlotState::Free)));
    Ok(())
}

/// `#1520` Step 4 Option C3 (Codex #52344):
/// Rejected-tail rollback, multi-swap FIFO ordering, nested-pin fail-closed release, and exact
/// physical slot conservation across partial & full draft rejections (zero leaked pins or slots!).
#[test]
fn option_c3_rejected_tail_rollback_fifo_commit_nested_pins_and_slot_conservation() -> Result<()> {
    let mut coord = make_coordinator(2, 4)?;
    let check_slot_conservation = |c: &OnlineSwapCoordinator<MockPullClient, MockRepack>| {
        for (&lid, layer) in c.master().layers() {
            layer.validate().unwrap();
            let resident = layer.resident_experts().len();
            let free_fc1 = layer.fc1_free[0].len();
            let free_fc2 = layer.fc2_free[0].len();
            assert_eq!(
                resident + free_fc1,
                layer.fc1_caps[0],
                "layer {lid} FC1 physical slot leak (resident={resident}, free={free_fc1}, cap={})",
                layer.fc1_caps[0]
            );
            assert_eq!(
                resident + free_fc2,
                layer.fc2_caps[0],
                "layer {lid} FC2 physical slot leak (resident={resident}, free={free_fc2}, cap={})",
                layer.fc2_caps[0]
            );
        }
    };

    // Round 1 (partial draft tail rejection & rollback):
    // Queue TWO completed repacks (L3 expert 5, then L4 expert 6) while pinned!
    let (pin1, ep1) = coord.begin_spec_round();
    assert_eq!(ep1, SwapEpoch(0));
    let d = RouteDeltaBatch {
        layers: vec![(3, 4, vec![(5, 30)]), (4, 4, vec![(6, 20)])],
        hot_routes: 0,
        cold_routes: 50,
        observed_waves: 8,
    };
    let s = coord.pump_transfers(1_000, Some(&d), |_| Ok(false))?;
    assert_eq!(s.swaps_requested, 2);
    let (t_l3, t_l4) = match (
        coord.staging().state(0).unwrap().clone(),
        coord.staging().state(1).unwrap().clone(),
    ) {
        (
            StagingSlotState::Pulling { ticket: a, layer_id: 3, .. },
            StagingSlotState::Pulling { ticket: b, layer_id: 4, .. },
        ) => (a, b),
        other => panic!("unexpected pulling slots: {other:?}"),
    };
    coord.pull_client().unwrap().set_state(t_l3, State::Complete);
    coord.pull_client().unwrap().set_state(t_l4, State::Complete);
    coord.pump_transfers(2_000, None, |_| Ok(false))?;
    // Finish L4 repack (fence 2) BEFORE L3 repack (fence 1) to prove exact FIFO completion order!
    coord.repack_mut().set_ready(2, Ok(true));
    let sd1 = coord.pump_transfers(3_000, None, |_| Ok(false))?;
    assert_eq!(sd1.swaps_deferred, 1);
    coord.repack_mut().set_ready(1, Ok(true));
    let sd2 = coord.pump_transfers(4_000, None, |_| Ok(false))?;
    assert_eq!(sd2.swaps_deferred, 1);
    assert_eq!(coord.ready_commit_count(), 2);
    assert_eq!(coord.ready_commits()[0].layer_id, 4);
    assert_eq!(coord.ready_commits()[1].layer_id, 3);

    // Verify runs on pinned epoch 0 (submits GPU fence 201), then rejects draft tail tokens.
    let (vep, _) = coord.begin_lane_step(0, SwapEpoch(0))?;
    assert_eq!(vep, SwapEpoch(0));
    coord.end_lane_step(0, vep, 201)?;

    // Also test nested pin: a nested pin MUST keep commits blocked until EVERY pin releases!
    let (nested_pin, nested_ep) = coord.begin_spec_round();
    assert_eq!(nested_ep, SwapEpoch(0));
    assert_eq!(coord.telemetry().active_map_pins, 2);
    coord.end_spec_round(nested_pin)?;
    assert!(coord.is_map_pinned(), "outer pin1 still active");
    assert_eq!(coord.tick(4_500, None, |_| Ok(false))?.swaps_committed, 0);

    // Double-unpin and unknown pin fail closed!
    assert!(coord.end_spec_round(nested_pin).is_err());
    assert!(coord.end_spec_round(MapPinId(9999)).is_err());

    // After rejected-tail rollback finishes, outer pin1 releases and boundary tick commits BOTH
    // swaps atomically in exact FIFO order (`L4 -> epoch 1`, `L3 -> epoch 2`) while keeping BOTH
    // evicted bundles fenced on verify fence 201!
    coord.end_spec_round(pin1)?;
    assert!(!coord.is_map_pinned());
    let sb = coord.tick(5_000, None, |_| Ok(false))?;
    assert_eq!(sb.swaps_committed, 2);
    assert_eq!(sb.epoch, SwapEpoch(2));
    assert_eq!(coord.master().layer(4).unwrap().layer_epoch, SwapEpoch(1));
    assert_eq!(coord.master().layer(3).unwrap().layer_epoch, SwapEpoch(2));
    assert_eq!(coord.master().retiring_count(), 2);

    // Round 2 (next step from exact rolled-back frontier, full draft rejection):
    // Lane 0 synced at epoch 0 now receives complete tables for BOTH changed layers `[3, 4]` at
    // pinned epoch 2!
    let (pin2, ep2) = coord.begin_spec_round();
    assert_eq!(ep2, SwapEpoch(2));
    let (vep2, changed2) = coord.begin_lane_step(0, SwapEpoch(0))?;
    assert_eq!(vep2, SwapEpoch(2));
    assert_eq!(changed2, vec![3, 4]);
    assert!(coord.master().layer(3).unwrap().is_resident(5));
    assert!(coord.master().layer(4).unwrap().is_resident(6));
    coord.end_lane_step(0, vep2, 202)?;
    coord.end_spec_round(pin2)?;

    // Fence 201 completes while fence 202 is still running -> Round 1's 2 retired bundles reclaim!
    let sr1 = coord.tick(6_000, None, |fid| Ok(fid == 201))?;
    assert_eq!(sr1.steps_retired, 1);
    assert_eq!(sr1.bundles_reclaimed, 2);
    assert_eq!(coord.master().retiring_count(), 0);

    // Fence 202 completes -> completely quiescent, zero leaked pins/slots/bundles!
    let sr2 = coord.tick(7_000, None, |fid| Ok(fid == 202))?;
    assert_eq!(sr2.steps_retired, 1);
    assert_eq!(coord.telemetry().active_map_pins, 0);
    assert_eq!(coord.ready_commit_count(), 0);
    assert_eq!(coord.master().retiring_count(), 0);
    check_slot_conservation(&coord);
    Ok(())
}

/// `#1520` Step 4 Option C3 (Decision `#455`, Review `#5530` `[IMPORTANT 2]`):
/// Execution-level deterministic multi-round same-snapshot `R_t` verify vs serial-decode parity
/// test under `EXPERT_SWAP_BOUNDARY=on` with real mid-round async `#1518` swaps completing into
/// `ready_commits`, covering:
/// 1. Full acceptance (`K = 3`, all 3 drafts accepted -> 4 rows kept),
/// 2. Partial acceptance + draft rejection + KV/recurrent state rollback (`1` of `3` accepted),
/// 3. Full rejection + rollback (`0` of `3` accepted) + next-step continuity across FIFO swap
///    promotion (`R_0 -> R_1 -> R_2`), AND
/// 4. Negative control proving the toy MoE combine has genuine 1-ULP RTX-TP1 vs Spark-TP2
///    sensitivity that catches any mid-round map mutation or cross-snapshot comparison!
#[test]
fn option_c3_same_snapshot_verify_vs_serial_decode_parity_with_rollback_and_negative_control(
) -> Result<()> {
    const VOCAB: usize = 8;
    const LAYERS: [usize; 2] = [3, 4];
    const NUM_EXPERTS: usize = 8;

    /// Round-to-nearest-even BF16 emulation (exact IEEE-754 BF16 ULP behavior).
    fn bf16(x: f32) -> f32 {
        let bits = x.to_bits();
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000;
        f32::from_bits(rounded)
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct FrozenResidencySnapshot {
        epoch: SwapEpoch,
        layers: BTreeMap<usize, (Vec<i32>, Vec<u64>)>,
    }

    impl FrozenResidencySnapshot {
        fn capture(master: &MasterResidentTable) -> Self {
            let layers = master
                .layers()
                .map(|(&lid, st)| (lid, (st.descriptor_map.clone(), st.resident_bitset.clone())))
                .collect();
            Self {
                epoch: master.global_epoch(),
                layers,
            }
        }

        fn is_resident(&self, layer_id: usize, expert_id: usize) -> bool {
            let (desc, bits) = &self.layers[&layer_id];
            let bit_set = (bits[expert_id / 64] & (1u64 << (expert_id % 64))) != 0;
            // Planar descriptor_map layout: [gate[E], up[E], down[E]].
            let desc_resident = desc[expert_id] >= 0
                && desc[NUM_EXPERTS + expert_id] >= 0
                && desc[2 * NUM_EXPERTS + expert_id] >= 0;
            assert_eq!(
                bit_set, desc_resident,
                "layer {layer_id} expert {expert_id} descriptor/bitset mismatch"
            );
            bit_set
        }
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct ToyModelState {
        kv_cache: Vec<[u32; VOCAB]>,
        recurrent: [u32; VOCAB],
    }

    impl ToyModelState {
        fn initial(prompt_tokens: &[u32]) -> Self {
            let mut st = Self {
                kv_cache: Vec::new(),
                recurrent: [0u32; VOCAB],
            };
            for (pos, &tok) in prompt_tokens.iter().enumerate() {
                let mut kv = [0u32; VOCAB];
                for (d, slot) in kv.iter_mut().enumerate() {
                    let v = bf16(0.125 * ((tok as usize + pos * 3 + d) % 7 + 1) as f32);
                    *slot = v.to_bits();
                    st.recurrent[d] = bf16(f32::from_bits(st.recurrent[d]) + v * 0.25).to_bits();
                }
                st.kv_cache.push(kv);
            }
            st
        }
    }

    /// Deterministic top-2 expert router hitting all experts `0..8` including swap targets `5, 6, 7`.
    fn route_top2(layer_id: usize, token: u32, pos: usize) -> [usize; 2] {
        let e0 = if layer_id == 3 {
            // Ensure layer 3 regularly routes to expert 5 (swapped after R0) and expert 7 (after R1).
            match (token as usize + pos) % 3 {
                0 => 5,
                1 => 7,
                _ => 0,
            }
        } else {
            // Ensure layer 4 regularly routes to expert 6 (swapped after R1).
            match (token as usize + pos) % 3 {
                0 => 6,
                1 => 1,
                _ => 4,
            }
        };
        let e1 = (e0 + 1 + ((token as usize + pos * 5 + layer_id) % (NUM_EXPERTS - 1))) % NUM_EXPERTS;
        [e0, e1]
    }

    /// Execute one token through the 2-layer MoE + KV/recurrent state model against `snapshot`.
    ///
    /// RTX-resident experts execute a TP1 accumulation `bf16(a + b)` while Spark-remote experts
    /// execute a TP2 split reduction `bf16(bf16(a) + bf16(b))` with `a ≈ 1.003` and `b ≈ 0.003`
    /// (genuine 1-ULP BF16 divergence near `1.0`, matching real RTX TP1 vs 2xSpark TP2 physics!).
    fn step_one_token(
        state: &mut ToyModelState,
        token: u32,
        snapshot: &FrozenResidencySnapshot,
    ) -> ([u32; VOCAB], u32) {
        let pos = state.kv_cache.len();
        let mut hidden = [0.0f32; VOCAB];
        // Attend over every committed KV row + recurrent state (so any un-rolled-back suffix
        // immediately corrupts subsequent steps).
        for (d, h) in hidden.iter_mut().enumerate() {
            let mut acc = f32::from_bits(state.recurrent[d]);
            for (k_pos, kv) in state.kv_cache.iter().enumerate() {
                let w = 1.0 / ((pos - k_pos + 2) as f32);
                acc = bf16(acc + f32::from_bits(kv[d]) * w);
            }
            let emb = bf16(0.25 * (((token as usize * 5 + pos * 3 + d) % 11) as f32 - 5.0));
            *h = bf16(acc + emb);
        }

        for layer_id in LAYERS {
            let routed = route_top2(layer_id, token, pos);
            for (d, h) in hidden.iter_mut().enumerate() {
                let mut layer_acc = *h;
                for &expert in &routed {
                    let sign = if (expert + d + pos + token as usize) % 2 == 0 { 1.0 } else { -1.0 };
                    // Choose (a, b) near 1.0 whose TP1 sum `bf16(a + b)` differs by 1 BF16 ULP from
                    // TP2 split `bf16(bf16(a) + bf16(b))` (`1.003 + 0.003 = 1.006 -> 1.0078125` vs
                    // `bf16(1.003) + bf16(0.003) = 1.0 + 0.00299 -> 1.0`).
                    let a = sign * (1.0 + 0.003 + 0.0001 * ((expert + d) % 3) as f32);
                    let b = sign * (0.003 + 0.0001 * ((layer_id + pos) % 3) as f32);
                    let expert_out = if snapshot.is_resident(layer_id, expert) {
                        bf16(a + b)
                    } else {
                        bf16(bf16(a) + bf16(b))
                    };
                    layer_acc = bf16(layer_acc + expert_out * 0.5);
                }
                *h = layer_acc;
            }
        }

        let mut logits_bits = [0u32; VOCAB];
        let mut kv_entry = [0u32; VOCAB];
        let mut best_tok = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for d in 0..VOCAB {
            let logit = bf16(hidden[d] + 0.03125 * (((d * 7 + token as usize + pos) % 9) as f32));
            logits_bits[d] = logit.to_bits();
            kv_entry[d] = hidden[d].to_bits();
            state.recurrent[d] =
                bf16(f32::from_bits(state.recurrent[d]) * 0.5 + hidden[d] * 0.25).to_bits();
            if logit > best_val || (logit == best_val && d < best_tok) {
                best_val = logit;
                best_tok = d;
            }
        }
        state.kv_cache.push(kv_entry);
        (logits_bits, best_tok as u32)
    }

    /// Multi-token speculative verify + rejection/rollback executing against live `master`.
    fn verify_spec_round(
        state: &mut ToyModelState,
        anchor: u32,
        drafts: &[u32],
        live_master: &MasterResidentTable,
    ) -> (Vec<[u32; VOCAB]>, Vec<u32>, usize) {
        let base_len = state.kv_cache.len();
        let mut working = state.clone();
        let mut row_logits = Vec::with_capacity(drafts.len() + 1);
        let mut target_tokens = Vec::with_capacity(drafts.len() + 1);
        let mut post_row_states = Vec::with_capacity(drafts.len() + 1);

        let inputs: Vec<u32> = std::iter::once(anchor).chain(drafts.iter().copied()).collect();
        for tok in inputs {
            let snap = FrozenResidencySnapshot::capture(live_master);
            let (logits, target) = step_one_token(&mut working, tok, &snap);
            row_logits.push(logits);
            target_tokens.push(target);
            post_row_states.push(working.clone());
        }

        // Speculative acceptance scan: count consecutive matching draft tokens.
        let mut accepted_drafts = 0usize;
        while accepted_drafts < drafts.len() && drafts[accepted_drafts] == target_tokens[accepted_drafts] {
            accepted_drafts += 1;
        }
        let kept_rows = accepted_drafts + 1;
        // Roll back the rejected draft suffix so KV and recurrent state match the exact accepted frontier!
        *state = post_row_states[accepted_drafts].clone();
        assert_eq!(state.kv_cache.len(), base_len + kept_rows);
        (
            row_logits[..kept_rows].to_vec(),
            target_tokens[..kept_rows].to_vec(),
            accepted_drafts,
        )
    }

    /// Plain serial 1-token-at-a-time decode on the frozen snapshot `R_t`.
    fn serial_decode_on_snapshot(
        state_before: &ToyModelState,
        anchor: u32,
        steps: usize,
        frozen: &FrozenResidencySnapshot,
    ) -> (Vec<[u32; VOCAB]>, Vec<u32>, ToyModelState) {
        let mut st = state_before.clone();
        let mut logits = Vec::with_capacity(steps);
        let mut emitted = Vec::with_capacity(steps);
        let mut cur = anchor;
        for _ in 0..steps {
            let (l, next) = step_one_token(&mut st, cur, frozen);
            logits.push(l);
            emitted.push(next);
            cur = next;
        }
        (logits, emitted, st)
    }

    let mut coord = make_coordinator(2, 4)?;
    let init_ready_cap = coord.ready_commits.capacity();
    assert!(
        init_ready_cap >= 4,
        "ready_commits must be pre-sized at coordinator init (got {init_ready_cap})"
    );
    let mut spec_state = ToyModelState::initial(&[1, 4, 2]);
    let mut serial_state = spec_state.clone();
    let mut anchor = 3u32;
    let mut lane_synced_epoch = SwapEpoch(0);
    let mut next_fence = 100u64;

    // -------------------------------------------------------------------------
    // ROUND 1: Full acceptance (K = 3, all 3 drafts accepted -> 4 verified rows)
    // while async Pull #1 + Repack #1 (`L3 expert 5`) COMPLETE mid-round while pinned!
    // -------------------------------------------------------------------------
    let (pin1, ep_r1) = coord.begin_spec_round();
    assert_eq!(ep_r1, SwapEpoch(0));
    let snapshot_r0 = FrozenResidencySnapshot::capture(coord.master());

    // Build a 3-token draft proposal matching target on R_0 (full acceptance scenario).
    let (_, r1_perfect_targets, _) = serial_decode_on_snapshot(&spec_state, anchor, 3, &snapshot_r0);
    let r1_drafts = r1_perfect_targets;

    // Mid-round async `#1518` transfer completes BEFORE verify runs!
    let demand_r1 = RouteDeltaBatch {
        layers: vec![(3, 4, vec![(5, 40)])],
        hot_routes: 0,
        cold_routes: 40,
        observed_waves: 4,
    };
    assert_eq!(coord.pump_transfers(1_000, Some(&demand_r1), |_| Ok(false))?.swaps_requested, 1);
    let t1 = coord.pull_client().unwrap().last_ticket();
    coord.pull_client().unwrap().set_state(t1, State::Complete);
    coord.pump_transfers(2_000, None, |_| Ok(false))?;
    coord.repack_mut().set_ready(1, Ok(true));
    let p1 = coord.pump_transfers(3_000, None, |_| Ok(false))?;
    assert_eq!(p1.swaps_committed, 0, "pinned Round 1 must NOT commit L3 expert 5 mid-round");
    assert_eq!(p1.swaps_deferred, 1);
    assert_eq!(coord.ready_commit_count(), 1);
    assert_eq!(coord.global_epoch(), SwapEpoch(0));

    // Verify runs on pinned R_0 while `ready_commits` holds completed Swap #1!
    let (vep1, changed1) = coord.begin_lane_step(0, lane_synced_epoch)?;
    assert_eq!(vep1, SwapEpoch(0));
    assert!(changed1.is_empty());
    let r1_state_before = spec_state.clone();
    let (r1_verify_logits, r1_verify_tokens, r1_acc) =
        verify_spec_round(&mut spec_state, anchor, &r1_drafts, coord.master());
    assert_eq!(r1_acc, 3, "Round 1 must exercise full 3/3 draft acceptance");
    let f1 = next_fence;
    next_fence += 1;
    coord.end_lane_step(0, vep1, f1)?;
    lane_synced_epoch = vep1;

    // Compare against serial plain decode on frozen R_0 -> 100% bit-identical!
    let (r1_serial_logits, r1_serial_tokens, r1_serial_after) =
        serial_decode_on_snapshot(&serial_state, anchor, r1_acc + 1, &snapshot_r0);
    assert_eq!(r1_verify_tokens, r1_serial_tokens, "Round 1 emitted tokens diverged");
    assert_eq!(r1_verify_logits, r1_serial_logits, "Round 1 logits raw bits diverged on R_0");
    assert_eq!(spec_state, r1_serial_after, "Round 1 post-accept KV/recurrent state diverged");
    serial_state = r1_serial_after;
    let r1_anchor_for_neg = anchor;
    anchor = *r1_verify_tokens.last().unwrap();

    // Unpin Round 1 -> boundary tick commits L3 expert 5 atomically (`R_0 -> R_1`)!
    coord.end_spec_round(pin1)?;
    let b1 = coord.tick(4_000, None, |_| Ok(false))?;
    assert_eq!(b1.swaps_committed, 1);
    assert_eq!(b1.epoch, SwapEpoch(1));
    assert!(coord.master().layer(3).unwrap().is_resident(5));
    let snapshot_r1 = FrozenResidencySnapshot::capture(coord.master());

    // NEGATIVE CONTROL (proves non-vacuity of the 1-ULP residency-sensitivity check!):
    // If L3 expert 5 had committed mid-round (between row 0 and row 1 without Option C3 pinning),
    // verify row 1+ would run on R_1 while serial decode ran on R_0, producing DIFFERENT raw bits!
    let mut unpinned_state = r1_state_before.clone();
    let mut unpinned_logits = Vec::new();
    let mut neg_tok = r1_anchor_for_neg;
    for (idx, next_in) in std::iter::once(r1_anchor_for_neg)
        .chain(r1_drafts.iter().copied())
        .enumerate()
    {
        let snap = if idx == 0 { &snapshot_r0 } else { &snapshot_r1 };
        let (l, t) = step_one_token(&mut unpinned_state, next_in, snap);
        unpinned_logits.push(l);
        neg_tok = t;
    }
    let _ = neg_tok;
    assert_ne!(
        unpinned_logits, r1_serial_logits,
        "NEGATIVE CONTROL FAILED: mid-round R_0 -> R_1 mutation MUST change 1-ULP BF16 output bits!"
    );

    // -------------------------------------------------------------------------
    // ROUND 2: Partial acceptance + draft rejection + KV/recurrent rollback (1 of 3 accepted,
    // 2 drafts rejected & rolled back) while TWO async swaps (`L4 expert 6` then `L3 expert 7`)
    // finish out-of-order mid-round into `ready_commits`!
    // -------------------------------------------------------------------------
    let (pin2, ep_r2) = coord.begin_spec_round();
    assert_eq!(ep_r2, SwapEpoch(1));
    assert_eq!(FrozenResidencySnapshot::capture(coord.master()), snapshot_r1);

    // Construct a partial-accept draft proposal on R_1: draft[0] matches, draft[1] mismatches!
    let (_, r2_oracle_targets, _) = serial_decode_on_snapshot(&spec_state, anchor, 3, &snapshot_r1);
    let wrong_d1 = (r2_oracle_targets[1] + 1) % (VOCAB as u32);
    let wrong_d2 = (r2_oracle_targets[2] + 2) % (VOCAB as u32);
    let r2_drafts = vec![r2_oracle_targets[0], wrong_d1, wrong_d2];

    // Queue TWO mid-round async swaps (`L3 expert 7`, `L4 expert 6`) finishing out of order (L4 first!).
    let demand_r2 = RouteDeltaBatch {
        layers: vec![(3, 4, vec![(7, 50)]), (4, 4, vec![(6, 35)])],
        hot_routes: 0,
        cold_routes: 85,
        observed_waves: 6,
    };
    assert_eq!(coord.pump_transfers(5_000, Some(&demand_r2), |_| Ok(false))?.swaps_requested, 2);
    let (t_l3, t_l4) = match (
        coord.staging().state(0).unwrap().clone(),
        coord.staging().state(1).unwrap().clone(),
    ) {
        (
            StagingSlotState::Pulling { ticket: a, layer_id: 3, .. },
            StagingSlotState::Pulling { ticket: b, layer_id: 4, .. },
        ) => (a, b),
        other => panic!("unexpected pulling slots in Round 2: {other:?}"),
    };
    coord.pull_client().unwrap().set_state(t_l3, State::Complete);
    coord.pull_client().unwrap().set_state(t_l4, State::Complete);
    coord.pump_transfers(6_000, None, |_| Ok(false))?;
    // Finish L4 repack (fence 3) BEFORE L3 repack (fence 2) to verify FIFO order!
    coord.repack_mut().set_ready(3, Ok(true));
    assert_eq!(coord.pump_transfers(7_000, None, |_| Ok(false))?.swaps_deferred, 1);
    coord.repack_mut().set_ready(2, Ok(true));
    assert_eq!(coord.pump_transfers(8_000, None, |_| Ok(false))?.swaps_deferred, 1);
    assert_eq!(coord.ready_commit_count(), 2);
    assert_eq!(coord.ready_commits()[0].layer_id, 4);
    assert_eq!(coord.ready_commits()[1].layer_id, 3);
    assert_eq!(coord.global_epoch(), SwapEpoch(1), "Round 2 map must remain frozen at R_1");

    // Lane sync sees only `[3]` changed from Round 1!
    let (vep2, changed2) = coord.begin_lane_step(0, lane_synced_epoch)?;
    assert_eq!(vep2, SwapEpoch(1));
    assert_eq!(changed2, vec![3]);
    let (r2_verify_logits, r2_verify_tokens, r2_acc) =
        verify_spec_round(&mut spec_state, anchor, &r2_drafts, coord.master());
    assert_eq!(r2_acc, 1, "Round 2 must exercise partial 1/3 acceptance + 2-row rollback");
    let f2 = next_fence;
    next_fence += 1;
    coord.end_lane_step(0, vep2, f2)?;
    lane_synced_epoch = vep2;

    // Compare against serial plain decode on frozen R_1 -> 100% bit-identical including rollback!
    let (r2_serial_logits, r2_serial_tokens, r2_serial_after) =
        serial_decode_on_snapshot(&serial_state, anchor, r2_acc + 1, &snapshot_r1);
    assert_eq!(r2_verify_tokens, r2_serial_tokens, "Round 2 accepted+correction tokens diverged");
    assert_eq!(r2_verify_logits, r2_serial_logits, "Round 2 logits raw bits diverged on R_1");
    assert_eq!(spec_state, r2_serial_after, "Round 2 rolled-back KV/recurrent state diverged");

    // Cross-snapshot check: confirm Round 2 on R_1 genuinely differs in raw bits from R_0!
    let (r2_on_r0_logits, _, _) =
        serial_decode_on_snapshot(&serial_state, anchor, r2_acc + 1, &snapshot_r0);
    assert_ne!(
        r2_verify_logits, r2_on_r0_logits,
        "Round 2 on R_1 must genuinely differ from R_0 (proving residency-sensitive execution)"
    );

    serial_state = r2_serial_after;
    anchor = *r2_verify_tokens.last().unwrap();

    // Unpin Round 2 -> boundary tick commits BOTH swaps in exact FIFO order (`L4 -> ep 2`, `L3 -> ep 3`)!
    coord.end_spec_round(pin2)?;
    let b2 = coord.tick(9_000, None, |fid| Ok(fid == f1))?;
    assert_eq!(b2.swaps_committed, 2);
    assert_eq!(b2.epoch, SwapEpoch(3));
    assert_eq!(coord.master().layer(4).unwrap().layer_epoch, SwapEpoch(2));
    assert_eq!(coord.master().layer(3).unwrap().layer_epoch, SwapEpoch(3));
    assert!(coord.master().layer(4).unwrap().is_resident(6));
    assert!(coord.master().layer(3).unwrap().is_resident(7));
    let snapshot_r2 = FrozenResidencySnapshot::capture(coord.master());

    // -------------------------------------------------------------------------
    // ROUND 3: Full rejection + rollback (0 of 3 accepted, all 3 drafts rolled back)
    // starting from Round 2's rolled-back frontier on newly promoted `R_2` (`epoch 3`),
    // while another async swap completes mid-round into `ready_commits`!
    // -------------------------------------------------------------------------
    let (pin3, ep_r3) = coord.begin_spec_round();
    assert_eq!(ep_r3, SwapEpoch(3));

    let (_, r3_oracle_targets, _) = serial_decode_on_snapshot(&spec_state, anchor, 1, &snapshot_r2);
    let r3_drafts = vec![
        (r3_oracle_targets[0] + 1) % (VOCAB as u32),
        (r3_oracle_targets[0] + 2) % (VOCAB as u32),
        (r3_oracle_targets[0] + 3) % (VOCAB as u32),
    ];

    // Queue another mid-round swap (`L4 expert 4`) into `ready_commits` while Round 3 is pinned!
    let demand_r3 = RouteDeltaBatch {
        layers: vec![(4, 4, vec![(4, 90)])],
        hot_routes: 0,
        cold_routes: 90,
        observed_waves: 4,
    };
    assert_eq!(coord.pump_transfers(10_000, Some(&demand_r3), |fid| Ok(fid <= f2))?.swaps_requested, 1);
    let t4 = coord.pull_client().unwrap().last_ticket();
    coord.pull_client().unwrap().set_state(t4, State::Complete);
    coord.pump_transfers(11_000, None, |_| Ok(false))?;
    coord.repack_mut().set_ready(4, Ok(true));
    assert_eq!(coord.pump_transfers(12_000, None, |_| Ok(false))?.swaps_deferred, 1);
    assert_eq!(coord.ready_commit_count(), 1);
    assert_eq!(coord.global_epoch(), SwapEpoch(3));

    // Lane sync picks up BOTH changed layers `[3, 4]` from Round 2's boundary commits!
    let (vep3, changed3) = coord.begin_lane_step(0, lane_synced_epoch)?;
    assert_eq!(vep3, SwapEpoch(3));
    assert_eq!(changed3, vec![3, 4]);
    let (r3_verify_logits, r3_verify_tokens, r3_acc) =
        verify_spec_round(&mut spec_state, anchor, &r3_drafts, coord.master());
    assert_eq!(r3_acc, 0, "Round 3 must exercise full 0/3 rejection + 3-row rollback");
    let f3 = next_fence;
    coord.end_lane_step(0, vep3, f3)?;

    let (r3_serial_logits, r3_serial_tokens, r3_serial_after) =
        serial_decode_on_snapshot(&serial_state, anchor, 1, &snapshot_r2);
    assert_eq!(r3_verify_tokens, r3_serial_tokens, "Round 3 correction token diverged");
    assert_eq!(r3_verify_logits, r3_serial_logits, "Round 3 logits raw bits diverged on R_2");
    assert_eq!(spec_state, r3_serial_after, "Round 3 full-rollback KV/recurrent state diverged");

    // Unpin Round 3, commit queued swap, and drain final verify fence -> zero leaks!
    coord.end_spec_round(pin3)?;
    let b3 = coord.tick(13_000, None, |fid| Ok(fid <= f3))?;
    assert_eq!(b3.swaps_committed, 1);
    assert_eq!(b3.epoch, SwapEpoch(4));
    assert!(coord.master().layer(4).unwrap().is_resident(4));
    assert_eq!(coord.telemetry().active_map_pins, 0);
    assert_eq!(coord.ready_commit_count(), 0);
    assert_eq!(
        coord.ready_commits.capacity(),
        init_ready_cap,
        "ready_commits must never reallocate on the serving path across pinned/unpinned rounds"
    );
    assert_eq!(coord.master().retiring_count(), 0);
    for (_, layer) in coord.master().layers() {
        layer.validate()?;
        assert_eq!(layer.resident_experts().len() + layer.fc1_free[0].len(), layer.fc1_caps[0]);
        assert_eq!(layer.resident_experts().len() + layer.fc2_free[0].len(), layer.fc2_caps[0]);
    }
    Ok(())
}

/// Review `#5530` + `#5541` `[IMPORTANT 2]`:
/// Fallible `commit_swap` errors must preserve destination bundle ownership without re-polling a
/// consumed repack fence:
/// 1. `commit_ready_swaps` retains the front `ReadySwapCommit` on error.
/// 2. After `Repacking -> poll_repack == Ok(true)` followed by a transient `commit_swap` error,
///    the staging slot is immediately freed (NEVER left in `Repacking` and NEVER quarantined), the
///    completed swap + `dst_bundle` are retained in `ready_commits`, and the next `tick` publishes
///    the retained swap without calling `poll_repack` again on the consumed fence (`slots_quarantined == 0`).
#[test]
fn commit_swap_error_preserves_ready_commit_and_repacking_ownership() -> Result<()> {
    let mut coord = make_coordinator(2, 4)?;
    let fq4 = ExpertCodePair { fc1_marker: CODE_FQ4, fc2_marker: CODE_FQ4 };
    let bogus_bundle = SlotBundle {
        fc1_tier: 0,
        fc1_local: 2,
        fc2_tier: 0,
        fc2_local: 2,
    };

    // 1) `commit_ready_swaps`: promote_expert=0 is ALREADY resident -> `commit_swap` fails and
    //    `ready_commits` MUST retain the entry (never popped & dropped!).
    coord.ready_commits.push_back(ReadySwapCommit {
        promotion_id: PromotionId(77),
        layer_id: 3,
        promote_expert: 0,
        evict_expert: 1,
        dst_bundle: bogus_bundle,
        completed_ns: 1_000,
    });
    assert!(coord.commit_ready_swaps(2_000).is_err());
    assert_eq!(
        coord.ready_commit_count(),
        1,
        "failed commit_swap must NOT pop ReadySwapCommit before commit succeeds"
    );
    assert_eq!(coord.ready_commits()[0].promotion_id, PromotionId(77));
    coord.ready_commits.clear();

    // 2) Drive a real promotion on layer 3 (promote cold expert 5, evict resident expert 1) into
    //    `StagingSlotState::Repacking` with fence 1.
    let deltas = RouteDeltaBatch {
        layers: vec![(3, 5, vec![(5, 10)])],
        hot_routes: 0,
        cold_routes: 10,
        observed_waves: 5,
    };
    let s_req = coord.tick(1_000, Some(&deltas), |_| Ok(true))?;
    assert_eq!(s_req.swaps_requested, 1);
    let ticket = coord.pull_client().unwrap().last_ticket();
    coord.pull_client().unwrap().set_state(ticket, State::Complete);
    let _ = coord.tick(2_000, None, |_| Ok(true))?;
    let (promo_id, reserved_bundle, fence_id) = match coord.staging().state(0) {
        Some(StagingSlotState::Repacking {
            promotion_id,
            layer_id: 3,
            promote_expert: 5,
            evict_expert: 1,
            dst_bundle,
            repack_fence_id,
            ..
        }) => (*promotion_id, *dst_bundle, *repack_fence_id),
        other => panic!("expected slot 0 in Repacking for L3 5->1, got {other:?}"),
    };

    // A competing reservation cannot evict our source or consume the other spare.
    let conflict = coord.master.reserve_promotion(PromotionId(99), 3, fq4.uniform(), 6, 1);
    assert!(conflict.is_err());
    assert_eq!(coord.master().layer(3).unwrap().fc1_free[0].len(), 1);
    assert_eq!(coord.master().layer(3).unwrap().fc2_free[0].len(), 1);
    // Inject a stale completion instead. It must not consume the live reservation.
    coord.slot_transfers[0].as_mut().unwrap().promotion_id = PromotionId(99);

    // Complete fence 1: `poll_repack(fence_id)` returns `Ok(true)` and consumes `fence_id` (just
    // like `GpuRepackExecutor::active_fences.remove`), then `commit_swap` fails transiently.
    coord.repack_mut().set_ready(fence_id, Ok(true));
    assert!(
        coord.tick(3_000, None, |_| Ok(true)).is_err(),
        "transient commit_swap failure must propagate error"
    );

    // Verify all 3 post-failure invariants:
    // (a) staging slot is cleanly Freed (NOT left in Repacking and NOT Quarantined),
    assert!(
        matches!(coord.staging().state(0), Some(StagingSlotState::Free)),
        "completed repack must free staging slot even when commit_swap fails: {:?}",
        coord.staging().state(0)
    );
    assert_eq!(coord.staging().quarantined_count(), 0);
    assert_eq!(coord.telemetry().slots_quarantined, 0);
    // (b) pending swap + reserved `dst_bundle` are safely retained in `ready_commits`,
    assert_eq!(coord.ready_commit_count(), 1);
    assert_eq!(
        coord.ready_commits()[0],
        ReadySwapCommit {
            promotion_id: PromotionId(99),
            layer_id: 3,
            promote_expert: 5,
            evict_expert: 1,
            dst_bundle: reserved_bundle,
            completed_ns: 3_000,
        }
    );
    // (c) `poll_repack` was called exactly once on the consumed fence, and not miscounted as pin-deferred.
    assert_eq!(coord.repack().poll_count(fence_id), 1);
    assert_eq!(coord.telemetry().swaps_deferred_by_pin, 0);
    assert_eq!(coord.telemetry().swaps_committed, 0);

    // Retry with the real owner of the completed transfer.
    coord.ready_commits.front_mut().unwrap().promotion_id = promo_id;

    // Next `tick` MUST NOT re-poll the consumed fence (which would fail with unknown repack fence_id
    // and quarantine the slot!), and MUST publish the retained swap cleanly with zero quarantines!
    let retry = coord.tick(4_000, None, |_| Ok(true))?;
    assert_eq!(retry.swaps_committed, 1);
    assert_eq!(retry.slots_quarantined, 0);
    assert_eq!(coord.telemetry().slots_quarantined, 0);
    assert_eq!(coord.staging().quarantined_count(), 0);
    assert_eq!(coord.telemetry().swaps_committed, 1);
    assert_eq!(coord.telemetry().swaps_deferred_by_pin, 0);
    assert_eq!(
        coord.repack().poll_count(fence_id),
        1,
        "next tick must NEVER re-poll an already-consumed repack fence"
    );
    assert_eq!(coord.ready_commit_count(), 0);
    assert!(matches!(coord.staging().state(0), Some(StagingSlotState::Free)));
    let layer3 = coord.master().layer(3).unwrap();
    layer3.validate()?;
    assert!(layer3.is_resident(5), "retained swap must promote expert 5 on retry");
    assert!(!layer3.is_resident(1), "retained swap must evict expert 1 on retry");
    assert_eq!(layer3.decode_bundle(5)?, Some(reserved_bundle));
    assert_eq!(layer3.resident_experts().len() + layer3.fc1_free[0].len(), layer3.fc1_caps[0]);
    assert_eq!(layer3.resident_experts().len() + layer3.fc2_free[0].len(), layer3.fc2_caps[0]);
    assert!(
        coord.ready_commits.capacity() >= 4,
        "ready_commits must be pre-sized at init without growing on the serving path"
    );
    Ok(())
}

/// `#1505` R4 (`#52554` BLOCKER B1): interleaved EP (`ep == 3` with uneven `E = 7`, and `ep == 4`
/// Ling-3.3 8S `EP4 x TP2` with `E = 8`). Proves:
/// - `build_fitq2_spark_export_spec` emits exact `spec.total_experts == E` on every Spark rank
///   (including short EP groups where `e * ep_groups != E`) and exact interleaved global expert IDs
///   via `fitq_ep_global_expert` (e.g. group 1 local 0 -> global expert 1, NEVER contiguous `e`),
/// - `Fitq2RepackPlan::execute_cpu` reconstructs EVERY expert `0..E` byte-for-byte identically to
///   the RTX TP1 ground truth,
/// - `OnlineSwapCoordinator::with_routed_tp` accepts uneven `E % ep != 0` and validates pre-DMA
///   Spark shares via `fitq_expert_group` (rejecting contiguous-block rank pairs without issuing
///   DMA, and committing exact interleaved rank pairs!).
#[test]
fn fitq2_ep3_and_ep4_interleaved_export_repack_and_coordinator_reject_contiguous_misload()
-> Result<()> {
    use crate::shared::experts::pull::{Board, Failure, PullError, Share};
    use crate::shared::experts::pull_ring::Catalog;
    use cuteafd_loader_placement::formats::fitq2_writer_fixture::write_routed_code_fixture;
    use std::sync::Mutex;

    struct EpPull {
        world: usize,
        shares: Mutex<BTreeMap<(u32, u32), Vec<Share>>>,
        board: Board,
        serial: Mutex<u64>,
        requests: Mutex<Vec<ExpertKey>>,
    }
    impl ExpertPullClient for EpPull {
        fn spark_world(&self) -> usize {
            self.world
        }
        fn shares(&self, key: ExpertKey) -> std::result::Result<Vec<Share>, PullError> {
            self.shares
                .lock()
                .unwrap()
                .get(&(key.layer, key.expert))
                .cloned()
                .ok_or(PullError::Unknown(key))
        }
        fn request(&self, key: ExpertKey, _offset: u64) -> std::result::Result<Ticket, PullError> {
            self.requests.lock().unwrap().push(key);
            let mut s = self.serial.lock().unwrap();
            *s += 1;
            self.board.open(*s).ok_or(PullError::Full)
        }
        fn state(&self, _ticket: Ticket) -> State {
            State::Complete
        }
        fn cancel(&self, _ticket: Ticket) {}
        fn close(&self, ticket: Ticket) {
            self.board.close(ticket);
        }
    }
    struct ReadyRepack {
        expected_tp: usize,
        seq: u64,
    }
    impl RepackExecutor for ReadyRepack {
        fn start_repack(
            &mut self,
            _: usize,
            _: u64,
            plan: &Fitq2RepackPlan,
        ) -> std::result::Result<u64, RepackStartError> {
            assert_eq!(plan.spark_world, self.expected_tp);
            self.seq += 1;
            Ok(self.seq)
        }
        fn poll_repack(&mut self, _: u64) -> Result<bool> {
            Ok(true)
        }
        fn drain_repack_fallback(&mut self, _: u64) -> Result<()> {
            Ok(Failure::Link).map(|_| ())
        }
    }

    // (label, total_experts, ep_groups, routed_tp, resident_init, cold_target, wrong_contiguous_ranks)
    let cases: &[(&str, usize, usize, usize, &[usize], usize, &[u8])] = &[
        // Ling-3.3 8S EP4xTP2 (even E=8): expert 1 belongs to interleaved ep_rank=1 (ranks [2,3]),
        // whereas buggy contiguous `expert / ep_block` mapped expert 1 to ep_rank=0 (ranks [0,1]).
        ("EP4xTP2_E8", 8, 4, 2, &[0, 4], 1, &[0, 1]),
        // 6S EP3xTP2 with UNEVEN E=7 (group sizes 3, 2, 2): expert 2 belongs to interleaved
        // ep_rank=2 (ranks [4,5]), NOT contiguous ep_rank=0 (ranks [0,1]).
        ("EP3xTP2_E7_uneven", 7, 3, 2, &[0, 3], 2, &[0, 1]),
        // 3S EP3xTP1 with UNEVEN E=5 (group sizes 2, 2, 1): expert 1 belongs to interleaved
        // ep_rank=1 (rank [1]), NOT contiguous ep_rank=0 (rank [0]).
        ("EP3xTP1_E5_uneven", 5, 3, 1, &[0, 3], 1, &[0]),
    ];

    for &(label, total_e, ep_groups, routed_tp, resident_init, cold_target, wrong_ranks) in cases {
        let spark_world = ep_groups * routed_tp;
        let dir = tempfile::tempdir()?;
        // Layer 0: mixed codes (verifying byte-exact repack across code tiers);
        // Layer 1: uniform `fq4` (so any cold expert shares the code pool with resident experts).
        let mixed_codes: Vec<(&str, &str)> = (0..total_e)
            .map(|e| match e % 3 {
                0 => ("fq4", "fq4"),
                1 => ("fq2", "fq4"),
                _ => ("fq4", "fq2"),
            })
            .collect();
        let uniform_codes: Vec<(&str, &str)> = vec![("fq4", "fq4"); total_e];
        write_routed_code_fixture(dir.path(), 256, 256, &[&mixed_codes, &uniform_codes])?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let prefix0 = "model.layers.0.mlp";

        // 1. Ground-truth RTX TP1 layer 0.
        let rtx_full_plan = plan_routed_layer_staging_ep(
            &view,
            prefix0,
            1,
            0,
            1,
            0,
            false,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        assert_eq!((rtx_full_plan.total_experts, rtx_full_plan.experts), (total_e, total_e));
        let mut rtx_full_sink = HostArenaSink::new(
            cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
                format!("rtx-full-{label}"),
                rtx_full_plan.arena_regions.clone(),
            )?,
        );
        stage_routed_layer(view.snapshot(), &rtx_full_plan, &mut rtx_full_sink)?;
        let rtx_full_residency = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
            V41Exl3Layer::Backbone(0),
            &rtx_full_plan,
        )?;

        // 2. Stage all `spark_world` Spark ranks and check exact interleaved global expert IDs.
        let mut spark_sinks = Vec::with_capacity(spark_world);
        let mut spark_specs = Vec::with_capacity(spark_world);
        let mut catalogs = Vec::with_capacity(spark_world);
        for rank in 0..spark_world {
            let ep_rank = rank / routed_tp;
            let tp_rank = rank % routed_tp;
            let want_local =
                cuteafd_core::tp_units::fitq_ep_group_size(total_e, ep_groups, ep_rank).unwrap();
            let sp_plan = plan_routed_layer_staging_ep(
                &view,
                prefix0,
                routed_tp,
                tp_rank,
                ep_groups,
                ep_rank,
                true,
                false,
                ExpertTileOrder::InputMajor,
            )?;
            assert_eq!(
                (sp_plan.ep_groups, sp_plan.ep_rank, sp_plan.total_experts, sp_plan.experts),
                (ep_groups, ep_rank, total_e, want_local),
                "{label} rank {rank}"
            );
            let mut sink = HostArenaSink::new(
                cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
                    format!("spark-{label}-r{rank}"),
                    sp_plan.arena_regions.clone(),
                )?,
            );
            stage_routed_layer(view.snapshot(), &sp_plan, &mut sink)?;
            let sp_residency = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
                V41Exl3Layer::Backbone(0),
                &sp_plan,
            )?;
            assert_eq!(sp_residency.total_experts, total_e, "{label} rank {rank}");
            let spec = build_fitq2_spark_export_spec(&sp_residency, ExpertTileOrder::InputMajor)?;
            assert_eq!(
                (spec.total_experts, spec.ep_groups, spec.ep_rank),
                (total_e, ep_groups, ep_rank),
                "{label} rank {rank}"
            );
            let exported_ids: Vec<usize> = spec.experts.iter().map(|ex| ex.expert_id).collect();
            let expected_ids: Vec<usize> = (0..want_local)
                .map(|local| {
                    cuteafd_core::tp_units::fitq_ep_global_expert(
                        total_e, ep_groups, ep_rank, local,
                    )
                    .unwrap()
                })
                .collect();
            assert_eq!(
                exported_ids, expected_ids,
                "{label} rank {rank} (ep_rank={ep_rank}) must export exact interleaved global IDs"
            );
            let mut sizes = vec![0u32; spec.total_experts];
            for exp in &spec.experts {
                sizes[exp.expert_id] = exp.total_bytes as u32;
            }
            catalogs.push(Catalog::new([(0u32, sizes)]));
            spark_sinks.push(sink);
            spark_specs.push(spec);
        }

        // Build `shares[(layer, global_expert)]` identically to `PullTransport::start`.
        let mut shares_map = BTreeMap::<(u32, u32), Vec<Share>>::new();
        for (rank, catalog) in catalogs.iter().enumerate() {
            for (layer, experts) in catalog.layers() {
                for (expert, &bytes) in experts.iter().enumerate().filter(|(_, &b)| b > 0) {
                    shares_map
                        .entry((layer, expert as u32))
                        .or_default()
                        .push(Share { rank: rank as u8, bytes });
                }
            }
        }
        for eid in 0..total_e {
            let slot = cuteafd_core::tp_units::fitq_expert_group(eid, total_e, ep_groups).unwrap();
            let want_ranks: Vec<u8> = (0..routed_tp)
                .map(|tp| (slot.ep_rank * routed_tp + tp) as u8)
                .collect();
            let got_ranks: Vec<u8> = shares_map[&(0u32, eid as u32)]
                .iter()
                .map(|s| s.rank)
                .collect();
            assert_eq!(got_ranks, want_ranks, "{label} expert {eid} owning Spark ranks");
        }

        // 3. Reconstruct EVERY expert `0..total_e` via `Fitq2RepackPlan::execute_cpu` and verify
        //    100% byte-for-byte parity with the RTX TP1 ground truth!
        let mut dst_buffers: BTreeMap<String, Vec<u8>> = rtx_full_plan
            .arena_regions
            .iter()
            .map(|(name, bytes)| (name.clone(), vec![0u8; *bytes]))
            .collect();
        for spec_buf in &rtx_full_residency.buffers {
            if !spec_buf.initial_words.is_empty() {
                let dst = dst_buffers.get_mut(&spec_buf.name).unwrap();
                for (chunk, &w) in dst.chunks_exact_mut(4).zip(&spec_buf.initial_words) {
                    chunk.copy_from_slice(&w.to_le_bytes());
                }
            }
        }
        let target_geom = Fitq2TargetGeometry {
            layer_id: 0,
            world: 1,
            rank: 0,
            hidden: rtx_full_plan.hidden,
            global_intermediate: rtx_full_plan.global_intermediate,
            local_intermediate: rtx_full_plan.local_intermediate,
            intermediate_offset: rtx_full_plan.intermediate_start,
            experts: total_e,
            gated: rtx_full_plan.gated,
            tile_order: rtx_full_plan.tile_order,
            tiers: rtx_full_residency.tiers.clone(),
            projection_counts: rtx_full_residency.projection_counts.clone(),
        };
        let local_mask = (1i32 << 9) - 1;
        for eid in 0..total_e {
            let expert_shares = &shares_map[&(0u32, eid as u32)];
            let mut pull_slot = Vec::new();
            let mut share_lens = Vec::with_capacity(routed_tp);
            let mut codes = None;
            for sh in expert_shares {
                let rank = usize::from(sh.rank);
                let exp_spec = spark_specs[rank]
                    .experts
                    .iter()
                    .find(|ex| ex.expert_id == eid)
                    .expect("expert present on its interleaved EP rank");
                codes = Some(ExpertCodePair {
                    fc1_marker: exp_spec.fc1_marker,
                    fc2_marker: exp_spec.fc2_marker,
                });
                share_lens.push(exp_spec.total_bytes);
                for ext in &exp_spec.extents {
                    let src_buf = spark_sinks[rank].view_bytes(&ext.buffer_name)?;
                    pull_slot.extend_from_slice(&src_buf[ext.offset..ext.offset + ext.bytes]);
                }
            }
            let up_word = rtx_full_plan.descriptor_map[total_e + eid];
            let down_word = rtx_full_plan.descriptor_map[2 * total_e + eid];
            let dst_bundle = SlotBundle {
                fc1_tier: (up_word >> 9) as usize,
                fc1_local: (up_word & local_mask) as usize,
                fc2_tier: (down_word >> 9) as usize,
                fc2_local: (down_word & local_mask) as usize,
            };
            let plan = Fitq2RepackPlan::build(
                &target_geom,
                routed_tp,
                eid,
                codes.unwrap(),
                dst_bundle,
                &share_lens,
            )?;
            plan.execute_cpu(&pull_slot, &mut dst_buffers)?;
        }
        for (name, _) in &rtx_full_plan.arena_regions {
            assert_eq!(
                dst_buffers[name].as_slice(),
                rtx_full_sink.view_bytes(name)?,
                "{label}: interleaved EP repack mismatch on buffer {name}"
            );
        }

        // 4. Coordinator pre-DMA rank check on layer 1: MUST reject contiguous ranks and commit
        //    exact interleaved ranks for `cold_target`.
        let prefix1 = "model.layers.1.mlp";
        let l1_partial = plan_partial_routed_layer_staging(
            &view,
            prefix1,
            1,
            0,
            false,
            false,
            ExpertTileOrder::InputMajor,
            resident_init,
        )?;
        let l1_res = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
            V41Exl3Layer::Backbone(1),
            &l1_partial,
        )?;
        let cold_slot =
            cuteafd_core::tp_units::fitq_expert_group(cold_target, total_e, ep_groups).unwrap();
        let l1_sp = plan_routed_layer_staging_ep(
            &view,
            prefix1,
            routed_tp,
            0,
            ep_groups,
            cold_slot.ep_rank,
            true,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        let l1_sp_res = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
            V41Exl3Layer::Backbone(1),
            &l1_sp,
        )?;
        let l1_spec = build_fitq2_spark_export_spec(&l1_sp_res, ExpertTileOrder::InputMajor)?;
        let cold_spec = l1_spec
            .experts
            .iter()
            .find(|ex| ex.expert_id == cold_target)
            .expect("cold target exported by its interleaved EP group");
        let code = ExpertCodePair {
            fc1_marker: cold_spec.fc1_marker,
            fc2_marker: cold_spec.fc2_marker,
        };
        let share_b = cold_spec.total_bytes as u32;
        let max_pull = (share_b as u64) * (routed_tp as u64);
        let (slot_stride, _) =
            cuteafd_core::expert_cache::online_pull_area_logical_bytes(max_pull, 2)?;
        let l1_geom = Fitq2TargetGeometry {
            layer_id: 1,
            world: 1,
            rank: 0,
            hidden: l1_partial.hidden,
            global_intermediate: l1_partial.global_intermediate,
            local_intermediate: l1_partial.local_intermediate,
            intermediate_offset: l1_partial.intermediate_start,
            experts: total_e,
            gated: true,
            tile_order: ExpertTileOrder::InputMajor,
            tiers: l1_res.tiers.clone(),
            projection_counts: l1_res.projection_counts.clone(),
        };
        let master = MasterResidentTable::new(
            vec![MasterLayerInit {
                layer_id: 1,
                layout: l1_res,
                gated: true,
                expert_codes: vec![code; total_e],
                descriptor_map: l1_partial.descriptor_map.clone(),
                resident_bitset: l1_partial.resident_bitset(),
                spark_resident: None,
                bitset_device_offset: 0,
            }],
            1,
        )?;
        let bad_shares = BTreeMap::from([(
            (1u32, cold_target as u32),
            wrong_ranks
                .iter()
                .map(|&rank| Share { rank, bytes: share_b })
                .collect::<Vec<_>>(),
        )]);
        let policy_cfg = OnlinePolicyConfig {
            max_in_flight: 1,
            max_swaps_per_step: 1,
            min_hold_ns: 0,
            retry_cooldown_ns: 1_000,
            base_hysteresis: 1.0,
            max_hysteresis: 1.0,
            ..Default::default()
        };
        let mut coord = OnlineSwapCoordinator::new(
            policy_cfg,
            master,
            BTreeMap::from([(1, l1_geom)]),
            1,
            2,
            slot_stride,
            spark_world,
            Some(EpPull {
                world: spark_world,
                shares: Mutex::new(bad_shares),
                board: Board::default(),
                serial: Mutex::new(0),
                requests: Mutex::new(Vec::new()),
            }),
            ReadyRepack { expected_tp: routed_tp, seq: 0 },
            1_000,
        )?
        .with_routed_tp(routed_tp)?;

        let hot_cold = RouteDeltaBatch {
            hot_routes: 0,
            cold_routes: 50,
            observed_waves: 5,
            layers: vec![(1, 5, vec![(cold_target, 50)])],
        };
        let s_bad = coord.tick(10_000_000, Some(&hot_cold), |_| Ok(true))?;
        assert_eq!(
            s_bad.swaps_requested, 0,
            "{label}: contiguous ranks {wrong_ranks:?} for interleaved expert {cold_target} must fail pre-DMA"
        );
        assert_eq!(coord.telemetry().pull_failed_mismatch, 1, "{label}");
        assert!(coord.pull_client().unwrap().requests.lock().unwrap().is_empty(), "{label}");

        let good_ranks: Vec<Share> = (0..routed_tp)
            .map(|tp| Share {
                rank: (cold_slot.ep_rank * routed_tp + tp) as u8,
                bytes: share_b,
            })
            .collect();
        coord
            .pull_client()
            .unwrap()
            .shares
            .lock()
            .unwrap()
            .insert((1u32, cold_target as u32), good_ranks);
        let s1 = coord.tick(20_000_000, Some(&hot_cold), |_| Ok(true))?;
        assert_eq!(s1.swaps_requested, 1, "{label}");
        let _ = coord.tick(21_000_000, None, |_| Ok(true))?;
        let s3 = coord.tick(22_000_000, None, |_| Ok(true))?;
        assert_eq!(s3.swaps_committed, 1, "{label}");
        assert!(coord.master().layer(1).unwrap().is_resident(cold_target), "{label}");
    }
    Ok(())
}

/// `#1571` online swap SUH/SVH invariant:
/// - On a shared-`sign_in` layer, promoting cold expert 3 (evicting expert 1) populates expert 3's
///   `gate_suh`, `up_suh`, `down_svh`, and `intermediate_rotations` from the 2-Spark pull and
///   preserves `fitq_ws_a8::uniform_suh_resident` over the post-swap resident bitset `[0, 3]`
///   while uncached slot `2` remains zeroed.
/// - On a PerExpertGU layer where expert 3 carries its own distinct `sign_in`, promoting expert 3
///   writes expert 3's exact distinct SUH without mutating resident expert 0, and
///   `uniform_suh_resident` over `[0, 3]` fails closed with the `one-SUH` error.
#[test]
fn online_swap_repack_preserves_uniform_suh_and_detects_mismatched_swapped_in_suh() -> Result<()> {
    use crate::shared::experts::exl3::fitq_ws_a8::uniform_suh_resident;
    use cuteafd_loader_io::formats::fitq2::fixture::{FixtureLinearSpec, generate_custom_checkpoint};
    use cuteafd_loader_placement::formats::fitq2::plan_routed_layer_staging;

    let halves = |bytes: &[u8]| -> Vec<u16> {
        bytes
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .collect()
    };

    for ragged_swap_in in [false, true] {
        let dir = tempfile::tempdir()?;
        let hidden = 128usize;
        let inter = 256usize;
        let spark_world = 2usize;
        let mut signs = vec![
            ("L0.in", hidden, 0i64, 0usize),
            ("L0.e0.d", inter, 0, 0),
            ("L0.e1.d", inter, 0, 0),
            ("L0.e2.d", inter, 0, 0),
            ("L0.e3.d", inter, 0, 0),
        ];
        if ragged_swap_in {
            signs.push(("L0.e3.in", hidden, 0, 0));
        }
        let mut linears = Vec::new();
        for e in 0..4usize {
            let sign_in = if ragged_swap_in && e == 3 { "L0.e3.in" } else { "L0.in" };
            let down_sign = format!("L0.e{e}.d");
            for (role, shape, sign) in [
                ("gate", [inter, hidden], sign_in),
                ("up", [inter, hidden], sign_in),
                ("down", [hidden, inter], down_sign.as_str()),
            ] {
                linears.push(FixtureLinearSpec {
                    record_name: format!("model.layers.0.mlp.experts.{e}.{role}_proj.weight"),
                    layer: 0,
                    role: role.into(),
                    shape,
                    code: "fq4".into(),
                    sign_in: sign.into(),
                    shard: 0,
                });
            }
        }
        generate_custom_checkpoint(dir.path(), 1, 1, Some(Some(128)), &signs, &linears, &[]);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;

        // Ground-truth RTX TP1 full layer + 2 Spark TP2 ranks.
        let rtx_full_plan = plan_routed_layer_staging(
            &view,
            "model.layers.0.mlp",
            1,
            0,
            false,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        let mut rtx_full_sink = HostArenaSink::new(rtx_full_plan.arena_layout("rtx-full")?);
        stage_routed_layer(view.snapshot(), &rtx_full_plan, &mut rtx_full_sink)?;

        let mut spark_sinks = Vec::with_capacity(spark_world);
        let mut spark_specs = Vec::with_capacity(spark_world);
        for rank in 0..spark_world {
            let sp = plan_routed_layer_staging(
                &view,
                "model.layers.0.mlp",
                spark_world,
                rank,
                true,
                false,
                ExpertTileOrder::InputMajor,
            )?;
            let mut ss = HostArenaSink::new(sp.arena_layout(&format!("spark-{rank}"))?);
            stage_routed_layer(view.snapshot(), &sp, &mut ss)?;
            let res = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
                V41Exl3Layer::Backbone(0),
                &sp,
            )?;
            spark_specs.push(build_fitq2_spark_export_spec(&res, ExpertTileOrder::InputMajor)?);
            spark_sinks.push(ss);
        }

        // Initial partial RTX residency: experts [0, 1] resident, [2, 3] cold/zeroed.
        let partial_plan = plan_partial_routed_layer_staging(
            &view,
            "model.layers.0.mlp",
            1,
            0,
            false,
            false,
            ExpertTileOrder::InputMajor,
            &[0, 1],
        )?;
        let mut partial_sink = HostArenaSink::new(partial_plan.arena_layout("rtx-partial")?);
        stage_routed_layer(view.snapshot(), &partial_plan, &mut partial_sink)?;
        let init_mask = build_resident_bitset(4, &[0, 1])?;
        assert_eq!(
            uniform_suh_resident(
                &halves(partial_sink.view_bytes("gate_suh")?),
                &halves(partial_sink.view_bytes("up_suh")?),
                hidden,
                Some(&init_mask),
            )?,
            true,
            "initial resident [0, 1] must share one SUH"
        );
        // Uncached rows 2 and 3 start zeroed.
        assert!(partial_sink.view_bytes("gate_suh")?[2 * hidden * 2..4 * hidden * 2].iter().all(|&b| b == 0));

        // Promote cold expert 3 into local slot 1 (evicting expert 1) via Fitq2RepackPlan.
        let mut partial_bufs: BTreeMap<String, Vec<u8>> = partial_plan
            .arena_regions
            .iter()
            .map(|(n, _)| Ok((n.clone(), partial_sink.view_bytes(n)?.to_vec())))
            .collect::<Result<_>>()?;
        let partial_res = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
            V41Exl3Layer::Backbone(0),
            &partial_plan,
        )?;
        let geom = Fitq2TargetGeometry {
            layer_id: 0,
            world: 1,
            rank: 0,
            hidden,
            global_intermediate: inter,
            local_intermediate: inter,
            intermediate_offset: 0,
            experts: 4,
            gated: true,
            tile_order: ExpertTileOrder::InputMajor,
            tiers: partial_res.tiers.clone(),
            projection_counts: partial_res.projection_counts.clone(),
        };
        let mut pull_slot = Vec::new();
        let mut share_lens = Vec::new();
        for rank in 0..spark_world {
            let exp_spec = &spark_specs[rank].experts[3];
            share_lens.push(exp_spec.total_bytes);
            for ext in &exp_spec.extents {
                let src = spark_sinks[rank].view_bytes(&ext.buffer_name)?;
                pull_slot.extend_from_slice(&src[ext.offset..ext.offset + ext.bytes]);
            }
        }
        let repack = Fitq2RepackPlan::build(
            &geom,
            spark_world,
            3,
            ExpertCodePair {
                fc1_marker: spark_specs[0].experts[3].fc1_marker,
                fc2_marker: spark_specs[0].experts[3].fc2_marker,
            },
            SlotBundle { fc1_tier: 0, fc1_local: 1, fc2_tier: 0, fc2_local: 1 },
            &share_lens,
        )?;
        repack.execute_cpu(&pull_slot, &mut partial_bufs)?;

        // Expert 0's SUH/SVH untouched, cold expert 2 still zeroed, promoted expert 3 exact!
        for rot in ["gate_suh", "up_suh", "down_svh"] {
            assert_eq!(
                &partial_bufs[rot][0..hidden * 2],
                &rtx_full_sink.view_bytes(rot)?[0..hidden * 2],
                "swapping in expert 3 must not alter resident expert 0 {rot}"
            );
            assert!(
                partial_bufs[rot][2 * hidden * 2..3 * hidden * 2].iter().all(|&b| b == 0),
                "cold expert 2 {rot} must stay zeroed"
            );
            assert_eq!(
                &partial_bufs[rot][3 * hidden * 2..4 * hidden * 2],
                &rtx_full_sink.view_bytes(rot)?[3 * hidden * 2..4 * hidden * 2],
                "promoted expert 3 {rot} must match RTX full ground truth"
            );
        }

        let post_mask = build_resident_bitset(4, &[0, 3])?;
        let post_res = uniform_suh_resident(
            &halves(&partial_bufs["gate_suh"]),
            &halves(&partial_bufs["up_suh"]),
            hidden,
            Some(&post_mask),
        );
        if ragged_swap_in {
            let err = post_res.unwrap_err().to_string();
            assert!(err.contains("gate SUH row 3 differs from gate row 0"), "{err}");
        } else {
            assert!(post_res?);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// `#1657` PR 2 Dual-Card (`CARDS = 2`) Coordinator, Driver & Seam Tests
// ---------------------------------------------------------------------------

struct DualCardMockPullTicket {
    ticket: Ticket,
    card: u8,
    offset: u64,
    ranks: Vec<u8>,
    state: State,
    cancel_calls: usize,
    close_calls: usize,
}

struct DualCardMockPullInner {
    board: Board,
    serial: u64,
    spark_world: usize,
    shares_by_rank: Vec<u32>,
    fail_request_on_card: BTreeMap<u8, PullError>,
    tickets: Vec<DualCardMockPullTicket>,
    live_ranges: BTreeMap<(u8, u64), Ticket>,
    request_log: Vec<(ExpertKey, u8, u64, Vec<u8>)>,
}

struct DualCardMockPull {
    inner: RefCell<DualCardMockPullInner>,
}

impl DualCardMockPull {
    fn new(spark_world: usize, shares_by_rank: Vec<u32>) -> Self {
        assert_eq!(shares_by_rank.len(), spark_world);
        Self {
            inner: RefCell::new(DualCardMockPullInner {
                board: Board::default(),
                serial: 0,
                spark_world,
                shares_by_rank,
                fail_request_on_card: BTreeMap::new(),
                tickets: Vec::new(),
                live_ranges: BTreeMap::new(),
                request_log: Vec::new(),
            }),
        }
    }

    fn set_state(&self, ticket: Ticket, state: State) {
        let mut inner = self.inner.borrow_mut();
        let mut remove_key = None;
        if let Some(t) = inner.tickets.iter_mut().find(|t| t.ticket == ticket) {
            t.state = state;
            if state.ended() {
                remove_key = Some((t.card, t.offset));
            }
        }
        if let Some(k) = remove_key {
            inner.live_ranges.remove(&k);
        }
    }

    fn inject_request_error(&self, card: u8, err: PullError) {
        self.inner.borrow_mut().fail_request_on_card.insert(card, err);
    }

    fn close_calls(&self, ticket: Ticket) -> usize {
        self.inner
            .borrow()
            .tickets
            .iter()
            .find(|t| t.ticket == ticket)
            .map_or(0, |t| t.close_calls)
    }

    fn cancel_calls(&self, ticket: Ticket) -> usize {
        self.inner
            .borrow()
            .tickets
            .iter()
            .find(|t| t.ticket == ticket)
            .map_or(0, |t| t.cancel_calls)
    }

    fn request_log(&self) -> Vec<(ExpertKey, u8, u64, Vec<u8>)> {
        self.inner.borrow().request_log.clone()
    }
}

impl ExpertPullClient for DualCardMockPull {
    fn spark_world(&self) -> usize {
        self.inner.borrow().spark_world
    }

    fn card_count(&self) -> usize {
        2
    }

    fn shares(&self, _key: ExpertKey) -> Result<Vec<Share>, PullError> {
        let inner = self.inner.borrow();
        Ok(inner
            .shares_by_rank
            .iter()
            .enumerate()
            .map(|(r, &bytes)| Share { rank: r as u8, bytes })
            .collect())
    }

    fn request(&self, _key: ExpertKey, _offset: u64) -> Result<Ticket, PullError> {
        Err(PullError::Range)
    }

    fn request_on_card(
        &self,
        key: ExpertKey,
        card: u8,
        offset: u64,
        ranks: &[u8],
    ) -> Result<Ticket, PullError> {
        let mut inner = self.inner.borrow_mut();
        if let Some(err) = inner.fail_request_on_card.remove(&card) {
            return Err(err);
        }
        assert!(
            !inner.live_ranges.contains_key(&(card, offset)),
            "SAFETY VIOLATION: reused card {card} staging offset {offset} while prior ticket live/Cancelling!"
        );
        inner.serial += 1;
        let serial = inner.serial;
        let ticket = inner.board.open(serial).ok_or(PullError::Full)?;
        inner.live_ranges.insert((card, offset), ticket);
        inner
            .request_log
            .push((key, card, offset, ranks.to_vec()));
        inner.tickets.push(DualCardMockPullTicket {
            ticket,
            card,
            offset,
            ranks: ranks.to_vec(),
            state: State::Queued,
            cancel_calls: 0,
            close_calls: 0,
        });
        Ok(ticket)
    }

    fn state(&self, ticket: Ticket) -> State {
        self.inner
            .borrow()
            .tickets
            .iter()
            .find(|t| t.ticket == ticket)
            .map_or(State::Closed, |t| t.state)
    }

    fn cancel(&self, ticket: Ticket) {
        let mut inner = self.inner.borrow_mut();
        if let Some(t) = inner.tickets.iter_mut().find(|t| t.ticket == ticket) {
            t.cancel_calls += 1;
            if !t.state.ended() {
                t.state = State::Cancelling;
            }
        }
    }

    fn close(&self, ticket: Ticket) {
        let mut inner = self.inner.borrow_mut();
        if let Some(t) = inner.tickets.iter_mut().find(|t| t.ticket == ticket) {
            assert!(
                t.state.ended(),
                "SAFETY VIOLATION: close() called on non-ended ticket {:?}",
                t.state
            );
            t.close_calls += 1;
            t.state = State::Closed;
            inner.board.close(ticket);
        }
    }
}

struct DualCardMockRepack {
    next_fence: u64,
    ready: BTreeMap<u64, Result<bool>>,
    fail_start_on_card: BTreeMap<usize, bool>, // true = PostEnqueue, false = PreEnqueue
    started: Vec<(usize, usize, u64, usize, usize)>,
}

impl DualCardMockRepack {
    fn new() -> Self {
        Self {
            next_fence: 1,
            ready: BTreeMap::new(),
            fail_start_on_card: BTreeMap::new(),
            started: Vec::new(),
        }
    }

    fn set_ready(&mut self, fence: u64, val: Result<bool>) {
        self.ready.insert(fence, val);
    }

    fn fail_start(&mut self, card: usize, post_enqueue: bool) {
        self.fail_start_on_card.insert(card, post_enqueue);
    }
}

impl RepackExecutor for DualCardMockRepack {
    fn start_repack(
        &mut self,
        slot: usize,
        slot_offset: u64,
        plan: &Fitq2RepackPlan,
    ) -> std::result::Result<u64, RepackStartError> {
        self.start_repack_on_card(0, slot, slot_offset, plan)
    }

    fn start_repack_on_card(
        &mut self,
        card: usize,
        slot: usize,
        slot_offset: u64,
        plan: &Fitq2RepackPlan,
    ) -> std::result::Result<u64, RepackStartError> {
        assert_eq!(plan.target_world, 2);
        assert_eq!(plan.target_rank, card);
        if let Some(post) = self.fail_start_on_card.remove(&card) {
            return if post {
                Err(RepackStartError::PostEnqueue(anyhow::anyhow!(
                    "injected card {card} post-enqueue failure"
                )))
            } else {
                Err(RepackStartError::PreEnqueue(anyhow::anyhow!(
                    "injected card {card} pre-enqueue failure"
                )))
            };
        }
        let fence = self.next_fence;
        self.next_fence += 1;
        self.ready.insert(fence, Ok(false));
        self.started
            .push((card, slot, slot_offset, plan.layer_id, plan.expert_id));
        Ok(fence)
    }

    fn poll_repack(&mut self, fence_id: u64) -> Result<bool> {
        match self.ready.get(&fence_id) {
            Some(Ok(true)) => {
                self.ready.remove(&fence_id);
                Ok(true)
            }
            Some(Ok(false)) => Ok(false),
            Some(Err(e)) => bail!("{e}"),
            None => bail!("unknown repack fence_id {fence_id}"),
        }
    }

    fn drain_repack_fallback(&mut self, fence_id: u64) -> Result<()> {
        self.ready.remove(&fence_id);
        Ok(())
    }
}

#[test]
fn inverse_checks_card_zero_before_building_dma_plans() -> Result<()> {
    let mut coord = make_dual_card_coordinator(640, 2, true, 2, 2)?;
    coord.targets[0].get_mut(&3).unwrap().intermediate_offset = 128;
    let layer = coord.master().layer(3).unwrap();
    let error = coord.resident_inverse(layer, 1).err().context("accepted wrong source")?;
    assert!(error.to_string().contains("canonical card-zero residency"), "{error}");
    Ok(())
}

#[test]
fn inverse_addresses_physical_ranks_and_splits_large_wire_images() -> Result<()> {
    // EP3 interleaves experts. Expert one belongs on ranks 2 and 3, with
    // different share lengths because there is an odd number of H128 blocks.
    let coord = make_dual_card_coordinator(65 * 128, 6, true, 2, 2)?.with_routed_tp(2)?;
    let layer = coord.master().layer(3).unwrap();
    let inverse = coord.resident_inverse(layer, 1)?;
    assert_eq!(inverse.rank_bytes.keys().copied().collect::<Vec<_>>(), [2, 3]);
    assert!(inverse.rank_bytes[&2] > inverse.rank_bytes[&3]);
    for (card, plan) in inverse.cards.iter().enumerate() {
        let bytes = inverse.rank_bytes[&(2 + card)];
        assert!(bytes > pull_ring::PIECE);
        let mut offset = 0;
        for write in plan.staging_writes() {
            assert_eq!(write.source_card, card);
            assert_eq!(write.dest_spark_rank, 2 + card);
            assert_eq!(write.staging_offset, offset);
            assert_eq!(write.dest_byte_offset, offset);
            assert_eq!(write.exact_length, pull_ring::PIECE.min(bytes - offset));
            offset += write.exact_length;
        }
        assert_eq!(offset, bytes);
    }
    Ok(())
}

fn make_dual_card_coordinator(
    global_inter: usize,
    spark_world: usize,
    gated: bool,
    k_stage: usize,
    staging_slots: usize,
) -> Result<OnlineSwapCoordinator<DualCardMockPull, DualCardMockRepack>> {
    use cuteafd_loader_placement::formats::fitq2::routed_shard;

    let fq4 = ExpertCodePair { fc1_marker: CODE_FQ4, fc2_marker: CODE_FQ4 };
    let total_experts = 8usize;
    let initial_resident = [0usize, 1, 2, 3];
    let cap = initial_resident.len();
    let mut desc = vec![-1i32; 3 * total_experts];
    for (local, &eid) in initial_resident.iter().enumerate() {
        if gated {
            desc[eid] = local as i32;
        }
        desc[total_experts + eid] = local as i32;
        desc[2 * total_experts + eid] = local as i32;
    }
    let bitset = build_resident_bitset(total_experts, &initial_resident)?;
    let s0 = routed_shard(global_inter, 2, 0)?;
    let s1 = routed_shard(global_inter, 2, 1)?;
    let mk_buf = |name: &str, bytes: usize| V41Exl3ResidentBuffer {
        name: name.into(),
        bytes,
        initial_words: Vec::new(),
    };
    let mut bufs = vec![
        mk_buf("up_suh", total_experts * TEST_H * 2),
        mk_buf("down_svh", total_experts * TEST_H * 2),
        mk_buf(
            "intermediate_rotations",
            total_experts * (if gated { 3 } else { 2 }) * s0.width * 2,
        ),
        mk_buf("descriptor_map", 3 * total_experts * 4),
    ];
    if gated {
        bufs.push(mk_buf("gate_suh", total_experts * TEST_H * 2));
    }
    let layout = V41Exl3Residency {
        layer: V41Exl3Layer::Backbone(3),
        world: 2,
        rank: 0,
        ep_groups: 1,
        ep_rank: 0,
        total_experts,
        codebook: Exl3Codebook::FitqF32,
        ergo_unit_major: false,
        ergo_spark_grouped: false,
        fitq2_abi: Default::default(),
        partial_residency: true,
        resident_bitset: Some(bitset.clone()),
        intermediate_start: s0.first,
        experts: total_experts,
        intermediate: s0.width,
        tiers: vec![CODE_FQ4 as usize],
        projection_counts: vec![[if gated { cap } else { 0 }, cap, cap]],
        unit_map: None,
        buffers: bufs,
        loads: Vec::new(),
    };
    let master = MasterResidentTable::new(
        vec![MasterLayerInit {
            layer_id: 3,
            layout,
            gated,
            expert_codes: vec![fq4; total_experts],
            descriptor_map: desc,
            resident_bitset: bitset,
            spark_resident: None,
            bitset_device_offset: 0,
        }],
        k_stage,
    )?;

    let mk_geom = |rank: usize, first: usize, width: usize| Fitq2TargetGeometry {
        layer_id: 3,
        world: 2,
        rank,
        hidden: TEST_H,
        global_intermediate: global_inter,
        local_intermediate: width,
        intermediate_offset: first,
        experts: total_experts,
        gated,
        tile_order: ExpertTileOrder::InputMajor,
        tiers: vec![CODE_FQ4 as usize],
        projection_counts: vec![[if gated { cap } else { 0 }, cap, cap]],
    };
    let g0 = mk_geom(0, s0.first, s0.width);
    let g1 = mk_geom(1, s1.first, s1.width);
    let pull0 = fitq2_card_pull_bytes(&g0, spark_world, fq4)? as u64;
    let pull1 = fitq2_card_pull_bytes(&g1, spark_world, fq4)? as u64;
    let (stride0, _) =
        cuteafd_core::expert_cache::online_pull_area_logical_bytes(pull0, staging_slots)?;
    let (stride1, _) =
        cuteafd_core::expert_cache::online_pull_area_logical_bytes(pull1, staging_slots)?;
    let shares_by_rank: Vec<u32> = (0..spark_world)
        .map(|tp| {
            fitq2_spark_share_bytes_for_rank(TEST_H, global_inter, spark_world, tp, gated, fq4)
                .map(|b| b as u32)
        })
        .collect::<Result<_>>()?;
    let cfg = OnlinePolicyConfig {
        base_hysteresis: 1.0,
        max_hysteresis: 1.0,
        min_hold_ns: 0,
        retry_cooldown_ns: 1_000,
        max_in_flight: staging_slots,
        max_swaps_per_step: staging_slots,
        ..Default::default()
    };
    OnlineSwapCoordinator::new_multi_card(
        cfg,
        master,
        vec![BTreeMap::from([(3, g0)]), BTreeMap::from([(3, g1)])],
        2,
        staging_slots,
        vec![stride0, stride1],
        spark_world,
        Some(DualCardMockPull::new(spark_world, shares_by_rank)),
        DualCardMockRepack::new(),
        0,
    )?
    .with_routed_tp(spark_world)
}

#[test]
fn dual_card_uneven_h128_and_straddling_spark_tp3_synchronized_commit_and_round_pin() -> Result<()> {
    for (label, global_inter, spark_world, gated, want_ranks0, want_ranks1) in [
        // Uneven H128: I=640 -> RTX card 0 = [0..384), card 1 = [384..640); Spark TP2 matches 1:1.
        ("uneven-I640-tp2-ungated", 640usize, 2usize, false, vec![0u8], vec![1u8]),
        // Straddling Spark TP3: I=768 -> RTX card 0 = [0..384), card 1 = [384..768);
        // Spark TP3 = [0..256), [256..512), [512..768) -> rank 1 straddles onto BOTH cards!
        ("straddling-I768-tp3-gated", 768usize, 3usize, true, vec![0u8, 1], vec![1u8, 2]),
    ] {
        let mut coord = make_dual_card_coordinator(global_inter, spark_world, gated, 2, 2)?;
        assert_eq!(coord.card_count(), 2, "{label}");
        assert_eq!(coord.master().spark_pool_mode(), SparkPoolMode::Complete, "{label}");
        if global_inter == 640 {
            assert!(
                coord.staging().slot_stride_bytes_for_card(0).unwrap()
                    > coord.staging().slot_stride_bytes_for_card(1).unwrap(),
                "{label}: card 0 (384 cols) must have strictly larger pull stride than card 1 (256 cols)"
            );
        }

        assert!(coord.plan_writeback(3, 5).is_err(), "cold expert has no source");
        // Trigger promotion of cold expert 5 on layer 3.
        let hot = RouteDeltaBatch {
            hot_routes: 0,
            cold_routes: 50,
            observed_waves: 5,
            layers: vec![(3, 5, vec![(5, 50)])],
        };
        let s0 = coord.tick(10_000, Some(&hot), |_| Ok(true))?;
        assert_eq!(s0.swaps_requested, 1, "{label}");
        let log = coord.pull_client().unwrap().request_log();
        assert_eq!(log.len(), 2, "{label}: one pull request per RTX card");
        assert_eq!((log[0].1, &log[0].3), (0u8, &want_ranks0), "{label} card 0 overlapping ranks");
        assert_eq!((log[1].1, &log[1].3), (1u8, &want_ranks1), "{label} card 1 overlapping ranks");

        let (t0, t1) = match coord.slot_card_states(0).unwrap() {
            [CardTransferState::Pulling { ticket: t0 }, CardTransferState::Pulling { ticket: t1 }] => (*t0, *t1),
            other => panic!("{label}: unexpected card states {other:?}"),
        };

        // Card 0 finishes pull + repack FIRST while card 1 is still Pulling -> MUST NOT commit!
        coord.pull_client().unwrap().set_state(t0, State::Complete);
        let s1 = coord.tick(20_000, None, |_| Ok(true))?;
        assert_eq!((s1.swaps_committed, coord.global_epoch().0), (0, 0), "{label}");
        assert_eq!(coord.pull_client().unwrap().close_calls(t0), 1, "{label}: pre-enqueue close(t0)");
        let f0 = match coord.slot_card_states(0).unwrap() {
            [CardTransferState::Repacking { repack_fence_id }, CardTransferState::Pulling { .. }] => *repack_fence_id,
            other => panic!("{label}: expected [Repacking, Pulling], got {other:?}"),
        };
        coord.repack_mut().set_ready(f0, Ok(true));
        let s2 = coord.tick(30_000, None, |_| Ok(true))?;
        assert_eq!((s2.swaps_committed, coord.global_epoch().0), (0, 0), "{label}: card 0 RepackReady alone must NOT advance epoch");
        assert!(
            matches!(
                coord.slot_card_states(0),
                Some([CardTransferState::RepackReady, CardTransferState::Pulling { .. }])
            ),
            "{label}"
        );
        assert!(!coord.master().layer(3).unwrap().is_resident(5), "{label}");

        // Now card 1 finishes pull -> starts repack (still NOT committed until card 1 repack finishes!).
        coord.pull_client().unwrap().set_state(t1, State::Complete);
        let s3 = coord.tick(40_000, None, |_| Ok(true))?;
        assert_eq!((s3.swaps_committed, coord.global_epoch().0), (0, 0), "{label}");
        let f1 = match coord.slot_card_states(0).unwrap() {
            [CardTransferState::RepackReady, CardTransferState::Repacking { repack_fence_id }] => *repack_fence_id,
            other => panic!("{label}: expected [RepackReady, Repacking], got {other:?}"),
        };
        coord.repack_mut().set_ready(f1, Ok(true));
        let s4 = coord.tick(50_000, None, |_| Ok(true))?;
        assert_eq!((s4.swaps_committed, coord.global_epoch().0), (1, 1), "{label}: atomic dual-card epoch flip");
        assert!(coord.master().layer(3).unwrap().is_resident(5), "{label}");
        assert!(matches!(coord.staging().state(0), Some(StagingSlotState::Free)), "{label}");

        // Inverse DMA must use the newly published slots, including slots
        // reserved at startup. A clean duplicate still issues no return.
        assert!(coord.plan_writeback(3, 5)?.is_none());
        let layer = coord.master().layer(3).unwrap();
        let inverse = coord.resident_inverse(layer, 5)?;
        assert_eq!(inverse.layer_epoch, SwapEpoch(1));
        assert_eq!(Some(inverse.source), layer.decode_bundle(5)?);
        assert_eq!(inverse.cards.len(), 2);
        assert_eq!(inverse.rank_bytes.len(), spark_world);
        for (&rank, &bytes) in &inverse.rank_bytes {
            let written: usize = inverse.cards.iter()
                .flat_map(|card| card.staging_writes())
                .filter(|w| w.dest_spark_rank == rank)
                .map(|w| w.exact_length)
                .sum();
            assert_eq!(written, bytes, "{label} rank {rank}");
        }

        // Round pin (`begin_spec_round`) freezes BOTH cards at epoch 1 while a second dual-card swap
        // completes into `ready_commits`, then commits atomically after `end_spec_round`!
        let (pin, pinned_ep) = coord.begin_spec_round();
        assert_eq!(pinned_ep, SwapEpoch(1), "{label}");
        let hot2 = RouteDeltaBatch {
            hot_routes: 0,
            cold_routes: 100,
            observed_waves: 5,
            layers: vec![(3, 5, vec![(6, 100)])],
        };
        let sp0 = coord.tick(60_000, Some(&hot2), |_| Ok(true))?;
        assert_eq!(sp0.swaps_requested, 1, "{label}");
        let (pt0, pt1) = match coord.slot_card_states(0).unwrap() {
            [CardTransferState::Pulling { ticket: a }, CardTransferState::Pulling { ticket: b }] => (*a, *b),
            other => panic!("{label}: {other:?}"),
        };
        coord.pull_client().unwrap().set_state(pt0, State::Complete);
        coord.pull_client().unwrap().set_state(pt1, State::Complete);
        let _ = coord.tick(70_000, None, |_| Ok(true))?;
        let (pf0, pf1) = match coord.slot_card_states(0).unwrap() {
            [CardTransferState::Repacking { repack_fence_id: a }, CardTransferState::Repacking { repack_fence_id: b }] => (*a, *b),
            other => panic!("{label}: {other:?}"),
        };
        coord.repack_mut().set_ready(pf0, Ok(true));
        coord.repack_mut().set_ready(pf1, Ok(true));
        let sp2 = coord.tick(80_000, None, |_| Ok(true))?;
        assert_eq!(
            (sp2.swaps_committed, sp2.swaps_deferred, sp2.ready_commits_pending, coord.global_epoch().0),
            (0, 1, 1, 1),
            "{label}: round pin must freeze epoch across both cards while freeing staging slot"
        );
        assert!(matches!(coord.staging().state(0), Some(StagingSlotState::Free)), "{label}");
        assert!(!coord.master().layer(3).unwrap().is_resident(6), "{label}");

        // Enter a synchronized dual-card step at epoch 1, unpin, commit to epoch 2, verify retiring bundle
        // waits for `end_all_lanes_step` fence!
        let (step_ep, changed) = coord.begin_all_lanes_step(SwapEpoch(0))?;
        assert_eq!((step_ep, changed), (SwapEpoch(1), vec![3]), "{label}");
        coord.end_spec_round(pin)?;
        let sc = coord.tick(90_000, None, |_| Ok(false))?;
        assert_eq!((sc.swaps_committed, coord.global_epoch().0), (1, 2), "{label}");
        assert!(coord.master().layer(3).unwrap().is_resident(6), "{label}");
        assert_eq!(coord.master().retiring_count(), 1, "{label}: retiring bundle pinned by active dual-card lanes");
        coord.end_all_lanes_step(step_ep, 42)?;
        let s_wait = coord.tick(100_000, None, |_| Ok(false))?;
        assert_eq!((s_wait.bundles_reclaimed, coord.master().retiring_count()), (0, 1), "{label}");
        let s_done = coord.tick(110_000, None, |fid| Ok(fid == 42))?;
        assert_eq!((s_done.bundles_reclaimed, coord.master().retiring_count()), (1, 0), "{label}");
    }
    Ok(())
}

#[test]
fn dual_card_reservation_rejects_stale_cancel_and_crossed_projection_pairs() -> Result<()> {
    let mut coord = make_dual_card_coordinator(640, 2, false, 2, 2)?;
    let master = &mut coord.master;
    let key = master.policy_specs()[0].expert_pools[0].unwrap();
    let first = master.reserve_promotion(PromotionId(1), 3, key, 5, 1)?.unwrap();
    let second = master.reserve_promotion(PromotionId(2), 3, key, 6, 0)?.unwrap();
    let crossed = SlotBundle { fc2_local: second.fc2_local, ..first };
    assert!(master.cancel_promotion(3, crossed, PromotionId(1)).is_err());
    assert!(master.cancel_promotion(3, second, PromotionId(1)).is_err());
    assert!(master.commit_promotion(3, 5, 0, first, &coord.epochs, PromotionId(1)).is_err());
    assert_eq!(master.global_epoch(), SwapEpoch(0));
    master.cancel_promotion(3, first, PromotionId(1))?;
    let retry = master.reserve_promotion(PromotionId(3), 3, key, 5, 1)?.unwrap();
    assert_eq!(retry, first);
    assert!(master.cancel_promotion(3, first, PromotionId(1)).is_err());
    assert!(master.commit_promotion(3, 5, 1, first, &coord.epochs, PromotionId(1)).is_err());
    master.commit_promotion(3, 6, 0, second, &coord.epochs, PromotionId(2))?;
    master.commit_promotion(3, 5, 1, retry, &coord.epochs, PromotionId(3))?;
    let layer = master.layer(3).unwrap();
    assert_eq!(layer.resident_experts(), [5, 6]);
    assert_eq!((layer.fc1_free[0].len(), layer.fc2_free[0].len()), (2, 2));
    layer.validate()
}

#[test]
fn dual_card_partial_failure_on_card1_rolls_back_card0_cleanly_without_publishing() -> Result<()> {
    let hot = |expert: usize| RouteDeltaBatch {
        hot_routes: 0,
        cold_routes: 60,
        observed_waves: 5,
        layers: vec![(3, 5, vec![(expert, 60)])],
    };
    let free_slots = |c: &OnlineSwapCoordinator<DualCardMockPull, DualCardMockRepack>| {
        let l = c.master().layer(3).unwrap();
        (l.fc1_free[0].len(), l.fc2_free[0].len())
    };

    // (a) Card 1 hits Failed(Link) AFTER card 0 reached RepackReady -> clean rollback, dst_bundle reclaimed, epoch stays 0!
    {
        let mut coord = make_dual_card_coordinator(640, 2, false, 2, 2)?;
        let init_free = free_slots(&coord);
        coord.tick(10_000, Some(&hot(5)), |_| Ok(true))?;
        let (t0, t1) = match coord.slot_card_states(0).unwrap() {
            [CardTransferState::Pulling { ticket: a }, CardTransferState::Pulling { ticket: b }] => (*a, *b),
            other => panic!("{other:?}"),
        };
        coord.pull_client().unwrap().set_state(t0, State::Complete);
        coord.tick(20_000, None, |_| Ok(true))?;
        let f0 = match coord.slot_card_states(0).unwrap()[0] {
            CardTransferState::Repacking { repack_fence_id } => repack_fence_id,
            other => panic!("{other:?}"),
        };
        coord.repack_mut().set_ready(f0, Ok(true));
        coord.tick(30_000, None, |_| Ok(true))?;
        assert_eq!(coord.slot_card_states(0).unwrap()[0], CardTransferState::RepackReady);

        // Card 1 fails on link -> card 0's RepackReady discards cleanly, NO publication!
        coord.pull_client().unwrap().set_state(t1, State::Failed(Failure::Link));
        let s = coord.tick(40_000, None, |_| Ok(true))?;
        assert_eq!((s.swaps_committed, s.slots_quarantined, coord.global_epoch().0), (0, 0, 0));
        assert!(!coord.master().layer(3).unwrap().is_resident(5));
        assert!(matches!(coord.staging().state(0), Some(StagingSlotState::Free)));
        assert_eq!(free_slots(&coord), init_free, "dst_bundle must be returned on clean rollback");
    }

    // (b) Card 1 hits Cancelled WHILE card 0 is mid-Repacking -> card 0 transitions to AbortingRepack
    //     and holds slot + dst_bundle until card 0's repack fence finishes draining!
    {
        let mut coord = make_dual_card_coordinator(640, 2, false, 2, 2)?;
        let init_free = free_slots(&coord);
        coord.tick(10_000, Some(&hot(5)), |_| Ok(true))?;
        let (t0, t1) = match coord.slot_card_states(0).unwrap() {
            [CardTransferState::Pulling { ticket: a }, CardTransferState::Pulling { ticket: b }] => (*a, *b),
            other => panic!("{other:?}"),
        };
        coord.pull_client().unwrap().set_state(t0, State::Complete);
        coord.tick(20_000, None, |_| Ok(true))?;
        let f0 = match coord.slot_card_states(0).unwrap()[0] {
            CardTransferState::Repacking { repack_fence_id } => repack_fence_id,
            other => panic!("{other:?}"),
        };
        coord.pull_client().unwrap().set_state(t1, State::Cancelled);
        coord.tick(30_000, None, |_| Ok(true))?;
        assert!(matches!(
            coord.slot_card_states(0),
            Some([CardTransferState::AbortingRepack { repack_fence_id }, CardTransferState::Aborted]) if *repack_fence_id == f0
        ));
        assert!(matches!(coord.staging().state(0), Some(StagingSlotState::AbortingRepack { .. })));
        assert_eq!(free_slots(&coord), (init_free.0 - 1, init_free.1 - 1), "dst_bundle held while draining");

        // The shared victim stays pinned through the last card's fence.
        let transfer = coord.slot_transfers[0].as_ref().unwrap();
        let (victim, pool) = (transfer.evict_expert, transfer.pool);
        let conflict = coord.master.reserve_promotion(PromotionId(99), 3, pool, 6, victim);
        assert!(conflict.is_err());
        assert_eq!(free_slots(&coord), (init_free.0 - 1, init_free.1 - 1));

        // Pause new orders briefly so we verify slot 0 and dst_bundle return cleanly to Free/init_free
        // before Step 4 immediately re-schedules expert 5 (Cancelled has no retry cooldown).
        coord.set_controls(trace::Controls { order: false, ..Default::default() });
        coord.repack_mut().set_ready(f0, Ok(true));
        let s = coord.tick(40_000, None, |_| Ok(true))?;
        assert_eq!((s.swaps_committed, s.slots_quarantined, coord.global_epoch().0), (0, 0, 0));
        assert!(matches!(coord.staging().state(0), Some(StagingSlotState::Free)));
        assert_eq!(free_slots(&coord), init_free, "dst_bundle returned after proven repack drain");
        // Re-enabling orders immediately reuses the cleanly freed slot & bundle!
        coord.set_controls(trace::Controls::default());
        let s_retry = coord.tick(50_000, None, |_| Ok(true))?;
        assert_eq!(s_retry.swaps_requested, 1);
    }

    // (c) Card 1 repack hits PostEnqueue AFTER card 0 reached RepackReady -> slot Quarantined AND
    //     dst_bundle permanently retained (`bundle_tainted == true`), epoch stays 0!
    {
        let mut coord = make_dual_card_coordinator(640, 2, false, 2, 2)?;
        let init_free = free_slots(&coord);
        coord.tick(10_000, Some(&hot(5)), |_| Ok(true))?;
        let (t0, t1) = match coord.slot_card_states(0).unwrap() {
            [CardTransferState::Pulling { ticket: a }, CardTransferState::Pulling { ticket: b }] => (*a, *b),
            other => panic!("{other:?}"),
        };
        coord.pull_client().unwrap().set_state(t0, State::Complete);
        coord.tick(20_000, None, |_| Ok(true))?;
        let f0 = match coord.slot_card_states(0).unwrap()[0] {
            CardTransferState::Repacking { repack_fence_id } => repack_fence_id,
            other => panic!("{other:?}"),
        };
        coord.repack_mut().set_ready(f0, Ok(true));
        coord.tick(30_000, None, |_| Ok(true))?;
        coord.repack_mut().fail_start(1, true);
        coord.pull_client().unwrap().set_state(t1, State::Complete);
        let s = coord.tick(40_000, None, |_| Ok(true))?;
        assert_eq!((s.swaps_committed, s.slots_quarantined, coord.global_epoch().0), (0, 1, 0));
        assert!(matches!(coord.staging().state(0), Some(StagingSlotState::Quarantined { .. })));
        assert_eq!(
            free_slots(&coord),
            (init_free.0 - 1, init_free.1 - 1),
            "tainted dst_bundle must NEVER be returned to MasterResidentTable"
        );
    }

    // (d) Card 1 poll_repack fails AFTER card 0 reached RepackReady -> slot Quarantined & dst_bundle retained!
    {
        let mut coord = make_dual_card_coordinator(640, 2, false, 2, 2)?;
        let init_free = free_slots(&coord);
        coord.tick(10_000, Some(&hot(5)), |_| Ok(true))?;
        let (t0, t1) = match coord.slot_card_states(0).unwrap() {
            [CardTransferState::Pulling { ticket: a }, CardTransferState::Pulling { ticket: b }] => (*a, *b),
            other => panic!("{other:?}"),
        };
        coord.pull_client().unwrap().set_state(t0, State::Complete);
        coord.pull_client().unwrap().set_state(t1, State::Complete);
        coord.tick(20_000, None, |_| Ok(true))?;
        let (f0, f1) = match coord.slot_card_states(0).unwrap() {
            [CardTransferState::Repacking { repack_fence_id: a }, CardTransferState::Repacking { repack_fence_id: b }] => (*a, *b),
            other => panic!("{other:?}"),
        };
        coord.repack_mut().set_ready(f0, Ok(true));
        coord.repack_mut().set_ready(f1, Err(anyhow::anyhow!("injected card 1 cuda_event_query error")));
        let s = coord.tick(30_000, None, |_| Ok(true))?;
        assert_eq!((s.swaps_committed, s.slots_quarantined, coord.global_epoch().0), (0, 1, 0));
        assert!(matches!(coord.staging().state(0), Some(StagingSlotState::Quarantined { .. })));
        assert_eq!(free_slots(&coord), (init_free.0 - 1, init_free.1 - 1));
    }

    // (e) Partial launch failure: card 0 opens ticket, card 1 request_on_card fails with PullError::Full
    //     -> card 0 ticket MUST be cancelled and tracked in Cancelling until ended() before slot frees!
    {
        let mut coord = make_dual_card_coordinator(640, 2, false, 2, 2)?;
        let init_free = free_slots(&coord);
        coord.pull_client().unwrap().inject_request_error(1, PullError::Full);
        let s = coord.tick(10_000, Some(&hot(5)), |_| Ok(true))?;
        assert_eq!(s.swaps_requested, 0);
        let t0 = match coord.slot_card_states(0).unwrap() {
            [CardTransferState::Cancelling { ticket, .. }, CardTransferState::Aborted] => *ticket,
            other => panic!("expected [Cancelling, Aborted], got {other:?}"),
        };
        assert_eq!(coord.pull_client().unwrap().cancel_calls(t0), 1);
        assert!(matches!(coord.staging().state(0), Some(StagingSlotState::Cancelling { .. })));
        // Tick while still Cancelling -> slot stays occupied!
        coord.tick(20_000, None, |_| Ok(true))?;
        assert!(matches!(coord.staging().state(0), Some(StagingSlotState::Cancelling { .. })));
        // Once card 0 reaches terminal Cancelled -> slot & dst_bundle reclaim cleanly!
        coord.set_controls(trace::Controls { order: false, ..Default::default() });
        coord.pull_client().unwrap().set_state(t0, State::Cancelled);
        coord.tick(30_000, None, |_| Ok(true))?;
        assert_eq!(coord.pull_client().unwrap().close_calls(t0), 1);
        assert!(matches!(coord.staging().state(0), Some(StagingSlotState::Free)));
        assert_eq!(free_slots(&coord), init_free);
    }

    Ok(())
}

#[test]
fn capped_host_plan_cannot_start_online_paging() -> Result<()> {
    use cuteafd_loader_placement::placement::expert_cache::OnlinePullTopology;
    let (mut init, geom) = make_synthetic_layer_init(3, 6, &[0, 1, 2], 0);
    init.spark_resident = Some(build_resident_bitset(6, &[0, 1, 3, 4, 5])?);
    let topology = OnlinePullTopology { rtx_world: 1, spark_world: TEST_WORLD, routed_tp: TEST_WORLD };
    let master = MasterResidentTable::new_capped(vec![init], 1, topology)?;
    let result = OnlineSwapCoordinator::new(
        Default::default(), master, BTreeMap::from([(3, geom)]), 1, 1, 4096, TEST_WORLD,
        None::<MockPullClient>, MockRepack::new(), 0,
    );
    let err = result.err().expect("even EP1 must reject capped serving");
    assert!(err.to_string().contains("awaits writeback qualification"));
    Ok(())
}

#[test]
fn spark_pool_mode_complete_seam_invariants() -> Result<()> {
    let (mut init, _) = make_synthetic_layer_init(3, 8, &[0, 1, 2, 3], 0);
    // Default (`spark_resident: None`) under `SparkPoolMode::Complete` populates all-1s across 0..8.
    let master = MasterResidentTable::new(vec![init], 1)?;
    assert_eq!(master.spark_pool_mode(), SparkPoolMode::Complete);
    let layer = master.layer(3).unwrap();
    assert_eq!(layer.spark_resident_bitset(), &[0xFFu64]);
    assert_eq!(layer.card_only_bitset(), vec![0u64]);
    assert_eq!(layer.movable_resident_bitset(), layer.resident_bitset);
    for eid in 0..8 {
        assert!(layer.is_spark_resident(eid));
    }

    // Explicit non-complete `spark_resident` under `SparkPoolMode::Complete` MUST fail closed!
    let (mut bad_init, _) = make_synthetic_layer_init(3, 8, &[0, 1, 2, 3], 0);
    bad_init.spark_resident = Some(vec![0xFEu64]);
    let err = MasterResidentTable::new(vec![bad_init], 1)
        .unwrap_err()
        .to_string();
    assert!(err.contains("SparkPoolMode::Complete requires all-1s"), "{err}");
    // Keep clippy/compiler happy on unused mut.
    init = make_synthetic_layer_init(4, 8, &[0, 1], 0).0;
    assert!(init.spark_resident.is_none());
    Ok(())
}

#[test]
fn dual_card_online_step_driver_and_partial_cache_sync_identical_tables_on_both_cards() -> Result<()> {
    use crate::shared::memory::{
        device::{Allocation, Device, Stream},
        Tag,
    };
    use cuteafd_core::expert_cache::{
        plan_balanced_static_startup_fill, ExpertSwapBoundary, StartupFillBudget,
    };
    use cuteafd_loader_placement::{
        formats::fitq2::{plan_partial_routed_layer_staging, ExpertTileOrder},
        placement::expert_cache::{
            Fitq2OnlineCacheAdmission, Fitq2PartialCacheAdmission, Fitq2PartialCacheCard,
            Fitq2SplitWorkSizing, OnlinePullPlanSizing, OnlinePullTopology,
        },
        serving_capacity::WeightArenaLayout,
    };

    let (_fixture_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.configure_memory(&library, 1, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let d0 = Device { library: &library, id: 0 };
    let d1 = Device { library: &library, id: 1 };
    let s0 = Stream::new(d0)?;
    let s1 = Stream::new(d1)?;

    // Build real FITQ 2.0 3-code checkpoint (H=128, I=256 -> RTX TP2: card 0 = [0..128), card 1 = [128..256)).
    let snap_dir = tempfile::tempdir()?;
    materialize_fitq2_writer_3code(snap_dir.path())?;
    let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
    let layer_id = 0usize;
    let prefix = "model.layers.0.mlp";
    let resident_init = [0usize, 1, 2];
    let staging0 = plan_partial_routed_layer_staging(
        &view,
        prefix,
        2,
        0,
        false,
        false,
        ExpertTileOrder::InputMajor,
        &resident_init,
    )?;
    let staging1 = plan_partial_routed_layer_staging(
        &view,
        prefix,
        2,
        1,
        false,
        false,
        ExpertTileOrder::InputMajor,
        &resident_init,
    )?;
    let num_experts = staging0.experts;
    let res0 = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
        V41Exl3Layer::Backbone(layer_id),
        &staging0,
    )?;
    let res1 = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
        V41Exl3Layer::Backbone(layer_id),
        &staging1,
    )?;

    // Allocate real per-card device buffers for `Fitq2LayerDeviceTarget` on GPU 0 and GPU 1.
    fn alloc_target<'a>(
        dev: Device<'a>,
        layer_id: usize,
        rank: usize,
        staging: &cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging,
        res: &V41Exl3Residency,
    ) -> Result<(Fitq2LayerDeviceTarget, Vec<Allocation<'a>>)> {
        let mut owned = Vec::new();
        let mut mk = |name: &str| -> Result<CuteafdDeviceBuffer> {
            let bytes = res
                .buffers
                .iter()
                .find(|b| b.name == name)
                .with_context(|| format!("missing {name}"))?
                .bytes;
            let a = Allocation::new(dev, bytes, Tag::workspace("test/rtx2-target"))?;
            let buf = a.buffer;
            owned.push(a);
            Ok(buf)
        };
        let descriptor_map = mk("descriptor_map")?;
        let gate_suh = staging.gated.then(|| mk("gate_suh")).transpose()?;
        let up_suh = mk("up_suh")?;
        let down_svh = mk("down_svh")?;
        let intermediate_rotations = mk("intermediate_rotations")?;
        let mut tier_w13 = Vec::new();
        let mut tier_w2 = Vec::new();
        let mut tier_w13_srow = Vec::new();
        let mut tier_w2_srow = Vec::new();
        for t in 0..res.tiers.len() {
            tier_w13.push(mk(&format!("tier{t}_w13"))?);
            tier_w2.push(mk(&format!("tier{t}_w2"))?);
            tier_w13_srow.push(mk(&format!("tier{t}_w13_srow"))?);
            tier_w2_srow.push(mk(&format!("tier{t}_w2_srow"))?);
        }
        let target = Fitq2LayerDeviceTarget {
            layer_id,
            world: 2,
            rank,
            hidden: staging.hidden,
            global_intermediate: staging.global_intermediate,
            local_intermediate: staging.local_intermediate,
            intermediate_offset: staging.intermediate_start,
            experts: staging.experts,
            gated: staging.gated,
            tile_order: staging.tile_order,
            tiers: res.tiers.clone(),
            projection_counts: res.projection_counts.clone(),
            descriptor_map,
            ragged_map: None,
            gate_suh,
            up_suh,
            down_svh,
            intermediate_rotations,
            tier_w13,
            tier_w2,
            tier_w13_srow,
            tier_w2_srow,
        };
        Ok((target, owned))
    }

    let (t0, owners0) = alloc_target(d0, layer_id, 0, &staging0, &res0)?;
    let (t1, owners1) = alloc_target(d1, layer_id, 1, &staging1, &res1)?;
    let targets = [t0, t1];
    let split = Fitq2SplitWorkSizing::compute(8, staging0.hidden, 2, num_experts, 1)?
        .with_prefill_for_cards(2, 16, 2, staging0.hidden, 2, 1)?;
    let prefill_sizing = split.prefill.unwrap();
    let online_sizing = OnlinePullPlanSizing::compute_with_tp_for_cards(
        &view,
        staging0.hidden,
        staging0.global_intermediate,
        num_experts,
        staging0.gated,
        OnlinePullTopology {
            rtx_world: 2,
            spark_world: 2,
            routed_tp: 2,
        },
        1,
    )?
    .with_prefill_bitsets(num_experts, 1)?;
    let specs = cuteafd_loader_placement::placement::expert_cache::fitq2_startup_layer_specs(
        &view,
        &[(layer_id, prefix.to_owned(), 0, false)],
        2,
        0,
    )?;
    let online_admission = Fitq2OnlineCacheAdmission {
        sizing: online_sizing,
        expert_codes: cuteafd_loader_placement::placement::expert_cache::extract_online_expert_codes(
            &specs,
            &[layer_id],
        ),
        start: Default::default(),
    };

    let bitset_bytes = usize::try_from(split.bitset_bytes)?;
    let words = cuteafd_core::expert_cache::resident_bitset_words(num_experts);
    let mut host_bitsets = vec![0u8; bitset_bytes];
    let mut layer_skip_spark = BTreeMap::from([(layer_id, (0usize, false))]);

    // Reject capped admission before even an empty layer list can
    // take the all-complete fallback.
    let capped = OnlineStepDriver::start_multi(
        "test-rtx2", &library, &[0, 1], num_experts, &[],
        SparkPoolMode::Capped, &online_admission, &[],
        |_, _| panic!("must reject before target lookup"),
        vec![vec![], vec![]], &mut host_bitsets, &mut layer_skip_spark,
    );
    let err = capped.err().expect("capped driver cannot fall back to complete");
    assert!(err.to_string().contains("awaits writeback qualification"));

    let mut driver = OnlineStepDriver::start_multi(
        "test-rtx2",
        &library,
        &[0, 1],
        num_experts,
        &[(layer_id, &staging0, 0)],
        SparkPoolMode::Complete,
        &online_admission,
        &[], // CPU static fallback (transport_down = true) while full dual-card driver + sync runs!
        |card, lid| {
            assert_eq!(lid, layer_id);
            Ok(Some(targets[card].clone()))
        },
        vec![vec![Box::new(owners0)], vec![Box::new(owners1)]],
        &mut host_bitsets,
        &mut layer_skip_spark,
    )?
    .expect("partial layer must instantiate dual-card OnlineStepDriver");
    assert_eq!(driver.card_count(), 2);
    assert_eq!(driver.observer().cards(), 2);
    assert!(driver.is_transport_down());

    let mut share = PrefillShare::all(&mut host_bitsets, prefill_sizing.bitset_table_offset, words, [(layer_id, 0, true)])?;
    driver.enable_prefill_share()?;
    assert_eq!(driver.observer().prefill().unwrap().cards(), 2);

    let bs0 = Allocation::new(d0, bitset_bytes, Tag::workspace(cuteafd_core::expert_cache::OWNER_LANE_META))?;
    let bs1 = Allocation::new(d1, bitset_bytes, Tag::workspace(cuteafd_core::expert_cache::OWNER_LANE_META))?;
    d0.run(|| library.copy_h2d(bs0.buffer, &host_bitsets))?;
    d1.run(|| library.copy_h2d(bs1.buffer, &host_bitsets))?;

    // 1. Startup tables match identically across host, GPU 0, and GPU 1!
    let m0 = driver.map_state_multi(&[&bs0, &bs1], Some(&share), true)?;
    assert_eq!(m0.host, m0.card, "startup host and both GPUs must agree identically");
    // Swapped device IDs and undersized bitset buffers must be refused fail-closed.
    assert!(driver.map_state_multi(&[&bs1, &bs0], Some(&share), false).is_err());
    let short_prefill_bs1 = Allocation::new(
        d1,
        prefill_sizing.bitset_table_offset + words * 8 - 1,
        Tag::workspace(cuteafd_core::expert_cache::OWNER_LANE_META),
    )?;
    assert!(driver.map_state_multi(&[&bs0, &short_prefill_bs1], Some(&share), false).is_err());
    let short_res_bs1 = Allocation::new(
        d1,
        words * 8 - 1,
        Tag::workspace(cuteafd_core::expert_cache::OWNER_LANE_META),
    )?;
    assert!(driver.map_state_multi(&[&bs0, &short_res_bs1], None, false).is_err());

    // 2. Update PrefillShare wanted mask -> host diverges until `begin_step_multi_with_prefill`
    //    publishes the EXACT same updated prefill bitset to BOTH GPU 0 and GPU 1 atomically!
    let resident_now = driver.resident_experts(layer_id).unwrap();
    assert!(!resident_now.is_empty());
    let first_res = resident_now[0];
    let mut wanted = vec![0u64; words];
    wanted[first_res / 64] |= 1u64 << (first_res % 64);
    share.set_wanted(layer_id, &wanted)?;
    let m_dirty = driver.map_state_multi(&[&bs0, &bs1], Some(&share), true)?;
    assert_ne!(m_dirty.host, m_dirty.card, "cards must keep old prefill share before step boundary");

    // SAFETY: `bs0`/`bs1` and `s0`/`s1` are live per-device allocations/streams drained before drop.
    let token = unsafe {
        driver.begin_step_multi_with_prefill(
            &[bs0.buffer.ptr, bs1.buffer.ptr],
            Some(&mut share),
            &[s0.raw, s1.raw],
        )?
    };
    assert!(driver.is_map_in_use());
    unsafe { driver.end_step_multi(token, &[s0.raw, s1.raw])? };
    s0.drain()?;
    s1.drain()?;

    // Verify BOTH GPU 0 and GPU 1 received identical updated tables!
    let m_after = driver.map_state_multi(&[&bs0, &bs1], Some(&share), true)?;
    assert_eq!(m_after.host, m_dirty.host);
    assert_eq!(m_after.card, m_after.host, "both GPU 0 and GPU 1 must publish identical prefill share");
    assert_eq!(m_after.steps, 1);
    driver.tick()?;
    assert!(!driver.is_map_in_use(), "after both cards complete, map is idle");
    driver.drain_repack_shutdown()?;
    drop(driver);

    // 3. Also verify shared `PartialExpertCache::new_multi` on 2 GPUs!
    let (pt0, powners0) = alloc_target(d0, layer_id, 0, &staging0, &res0)?;
    let (pt1, powners1) = alloc_target(d1, layer_id, 1, &staging1, &res1)?;
    let ptargets = [pt0, pt1];
    let split_decode_only = Fitq2SplitWorkSizing::compute(8, staging0.hidden, 2, num_experts, 1)?;
    let online_decode_only = Fitq2OnlineCacheAdmission {
        sizing: OnlinePullPlanSizing::compute_with_tp_for_cards(
            &view,
            staging0.hidden,
            staging0.global_intermediate,
            num_experts,
            staging0.gated,
            OnlinePullTopology {
                rtx_world: 2,
                spark_world: 2,
                routed_tp: 2,
            },
            1,
        )?,
        expert_codes: online_admission.expert_codes.clone(),
        start: Default::default(),
    };
    let plan = plan_balanced_static_startup_fill(
        &specs,
        &StartupFillBudget {
            boundary: ExpertSwapBoundary::On,
            cache_bytes: 16 << 20,
            per_layer_local_cap: cuteafd_core::expert_cache::V1_MAX_LOCAL_SLOTS_PER_LAYER,
            arena_alignment_bytes: 256,
            exec_workspace_bytes: 0,
            decode_lanes: 1,
            split_work_bytes: 0,
        },
        None,
    )?;
    let admission = Fitq2PartialCacheAdmission {
        plan,
        rtx_layers: vec![(layer_id, staging0)],
        partial_layer_ids: vec![layer_id],
        arena_layout: WeightArenaLayout::new("r0", vec![("w".into(), 256)])?,
        card1: Some(Fitq2PartialCacheCard {
            rtx_layers: vec![(layer_id, staging1)],
            arena_layout: WeightArenaLayout::new("r1", vec![("w".into(), 256)])?,
        }),
        spark_pool_mode: SparkPoolMode::Complete,
        workspace_rows: 8,
        card_workspace: [0, 0],
        card_scratch: Vec::new(),
        split: split_decode_only,
        online: Some(online_decode_only),
        saved_use: None,
        reference_off_onboard_layers: 0,
        reference_off_arena_bytes: 0,
    };
    let mut partial = PartialExpertCache::new_multi(
        "test-rtx2-shared",
        &library,
        &[d0, d1],
        num_experts,
        8,
        &admission,
        &[],
        |card, _| Ok(Some(ptargets[card].clone())),
        vec![vec![Box::new(powners0)], vec![Box::new(powners1)]],
    )?;
    assert_eq!(partial.card_count(), 2);
    assert_eq!(partial.observer().expect("online observer").cards(), 2);
    assert_eq!(partial.card_bitsets(0).buffer.device_id, 0);
    assert_eq!(partial.card_bitsets(1).buffer.device_id, 1);
    assert_eq!(partial.card_rtx_ids(1).buffer.device_id, 1);
    assert_eq!(partial.card_cold_masks(1).buffer.device_id, 1);
    assert_eq!(partial.hot_plus_shared().buffer.device_id, 0);
    // SAFETY: live per-card streams drained before drop.
    let tok = unsafe { partial.begin_step_multi(&[s0.raw, s1.raw])? }.expect("online token");
    unsafe { partial.end_step_multi(tok, &[s0.raw, s1.raw])? };
    s0.drain()?;
    s1.drain()?;
    partial.tick()?;
    partial.drain_repack_shutdown()?;
    Ok(())
}

/// Shared dual-card (`GPU 0` + `GPU 1`) real `OnlineStepDriver` + real `#1518` `PullTransport` +
/// real `GpuRepackExecutor::new_multi_card` harness for deterministic card-1 event-hold tests
/// (Review #5779 `[IMPORTANT]` #2).
fn build_dual_card_live_driver_harness<'a>(
    library: &'a Arc<NativeLibrary>,
    snap_dir: &std::path::Path,
) -> Result<(
    OnlineStepDriver<'a>,
    crate::shared::memory::device::Allocation<'a>,
    crate::shared::memory::device::Allocation<'a>,
    crate::shared::memory::device::Stream<'a>,
    crate::shared::memory::device::Stream<'a>,
    usize,
)> {
    build_dual_card_live_driver_harness_from(library, snap_dir, Default::default())
}

/// The same with the start of a launch.
fn build_dual_card_live_driver_harness_from<'a>(
    library: &'a Arc<NativeLibrary>,
    snap_dir: &std::path::Path,
    start: cuteafd_loader_placement::placement::saved_use::StartOrder,
) -> Result<(
    OnlineStepDriver<'a>,
    crate::shared::memory::device::Allocation<'a>,
    crate::shared::memory::device::Allocation<'a>,
    crate::shared::memory::device::Stream<'a>,
    crate::shared::memory::device::Stream<'a>,
    usize,
)> {
    use crate::shared::experts::pull::{Link, Op, Stamps};
    use crate::shared::experts::pull_ring::{
        self as ring,
        testing::Arena,
        Catalog, Copier, Producer, BATCH, HEAD_WORDS, ORDERS, PIECE, STATUS,
    };
    use crate::shared::experts::pull_transport::{AreaMemory, PullTransport};
    use crate::shared::memory::{
        device::{Allocation, Device, Stream},
        Tag,
    };
    use cuteafd_loader_placement::{
        formats::fitq2::{
            plan_partial_routed_layer_staging, plan_routed_layer_staging_ep, ExpertTileOrder,
        },
        placement::expert_cache::{
            Fitq2OnlineCacheAdmission, Fitq2SplitWorkSizing, OnlinePullPlanSizing,
            OnlinePullTopology,
        },
    };
    use std::sync::atomic::Ordering::{Acquire, Release};

    struct HostRankCopier {
        base: *mut u8,
        payloads: BTreeMap<(u32, u32), Vec<u8>>,
        queued: Vec<(u32, u32, usize, usize, usize)>,
        marked: usize,
    }
    // SAFETY: `base` points into the paired `Arc<Arena>` retained inside `DualCardRingLink`.
    unsafe impl Send for HostRankCopier {}
    impl Copier for HostRankCopier {
        fn copy(&mut self, layer: u32, expert: u32, from: usize, to: usize, bytes: usize) -> Result<()> {
            anyhow::ensure!(to + bytes <= ring::RING, "copy past ring");
            self.queued.push((layer, expert, from, to, bytes));
            Ok(())
        }
        fn mark(&mut self) -> Result<()> {
            self.marked = self.queued.len();
            Ok(())
        }
        fn done(&mut self) -> Result<bool> {
            for (layer, expert, from, to, bytes) in self.queued.drain(..self.marked) {
                let src = &self.payloads[&(layer, expert)][from..from + bytes];
                // SAFETY: bounds checked in `copy` and `Arena` stays live for `self`.
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), self.base.add(to), bytes);
                }
            }
            self.marked = 0;
            Ok(true)
        }
    }

    struct DualCardRingLink {
        sparks: Vec<(Arc<Arena>, Producer<HostRankCopier>)>,
        heads: Vec<Vec<u64>>,
        /// `(host_backed_device_ptr, bytes)` per card; owned `Allocation`s outlive the pull thread
        /// because `PullTransport::drop` joins the pull thread before dropping its `Area`s.
        card_ptrs: Vec<(*mut u8, usize)>,
    }
    // SAFETY: `sparks` pointers stay inside their owned `Arc<Arena>`s, and `card_ptrs` stay valid
    // until after `PullTransport::drop` joins this thread.
    unsafe impl Send for DualCardRingLink {}
    impl Link for DualCardRingLink {
        fn ranks(&self) -> usize {
            self.sparks.len()
        }
        fn start(&mut self, rank: usize, op: Op, _card: u8) -> Result<bool> {
            let (arena, producer) = &mut self.sparks[rank];
            match op {
                Op::Write { index, words, count } => {
                    for i in 0..count {
                        arena.word(ORDERS, index + i).store(words[i], Release);
                    }
                    producer.step(BATCH)?;
                    producer.step(0)?;
                }
                Op::Head => {
                    producer.step(BATCH)?;
                    producer.step(0)?;
                    for i in 0..HEAD_WORDS {
                        self.heads[rank][i] = arena.word(STATUS, i).load(Acquire);
                    }
                }
                Op::Data { slot, bytes, card, offset } => {
                    let src = arena.bytes(slot * PIECE, bytes);
                    let (base, len) = self.card_ptrs[usize::from(card)];
                    let off = usize::try_from(offset)?;
                    anyhow::ensure!(off + bytes <= len, "card {card} pull data exceeds area");
                    // SAFETY: `off + bytes <= len`, host-backed CPU fixture allocation stays live.
                    unsafe {
                        std::ptr::copy_nonoverlapping(src.as_ptr(), base.add(off), bytes);
                    }
                }
            }
            Ok(true)
        }
        fn done(&mut self, _rank: usize) -> Result<bool> {
            Ok(true)
        }
        fn head(&self, rank: usize, index: usize) -> u64 {
            self.heads[rank][index]
        }
        fn fail(&mut self, _reason: &str) -> bool {
            true
        }
    }

    struct DeviceAreaMemory<'a>(Allocation<'a>);
    impl AreaMemory for DeviceAreaMemory<'_> {
        fn buffer(&self) -> CuteafdDeviceBuffer {
            self.0.buffer
        }
    }

    let d0 = Device { library, id: 0 };
    let d1 = Device { library, id: 1 };
    let s0 = Stream::new(d0)?;
    let s1 = Stream::new(d1)?;

    materialize_fitq2_writer_3code(snap_dir)?;
    let view = CheckpointView::select(snap_dir, CoreView::Original)?;
    let layer_id = 2usize;
    let prefix = "model.layers.2.mlp";
    let spark_world = 2usize;
    // Initial residents `[0, 1]` with `k_stage = 1` keeps expert 0 resident and leaves local slot 1
    // free; cold expert 3 has the same code pair as expert 0 and can swap into slot 1 immediately!
    let resident_init = [0usize, 1];

    let staging0 = plan_partial_routed_layer_staging(
        &view,
        prefix,
        2,
        0,
        false,
        false,
        ExpertTileOrder::InputMajor,
        &resident_init,
    )?;
    let staging1 = plan_partial_routed_layer_staging(
        &view,
        prefix,
        2,
        1,
        false,
        false,
        ExpertTileOrder::InputMajor,
        &resident_init,
    )?;
    let num_experts = staging0.experts;
    let res0 = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
        V41Exl3Layer::Backbone(layer_id),
        &staging0,
    )?;
    let res1 = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
        V41Exl3Layer::Backbone(layer_id),
        &staging1,
    )?;

    fn alloc_target<'a>(
        dev: Device<'a>,
        layer_id: usize,
        rank: usize,
        staging: &cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging,
        res: &V41Exl3Residency,
    ) -> Result<(Fitq2LayerDeviceTarget, Vec<Allocation<'a>>)> {
        let mut owned = Vec::new();
        let mut mk = |name: &str| -> Result<CuteafdDeviceBuffer> {
            let bytes = res
                .buffers
                .iter()
                .find(|b| b.name == name)
                .with_context(|| format!("missing {name}"))?
                .bytes;
            let a = Allocation::new(dev, bytes, Tag::workspace("test/rtx2-wait-target"))?;
            let buf = a.buffer;
            owned.push(a);
            Ok(buf)
        };
        let descriptor_map = mk("descriptor_map")?;
        let gate_suh = staging.gated.then(|| mk("gate_suh")).transpose()?;
        let up_suh = mk("up_suh")?;
        let down_svh = mk("down_svh")?;
        let intermediate_rotations = mk("intermediate_rotations")?;
        let mut tier_w13 = Vec::new();
        let mut tier_w2 = Vec::new();
        let mut tier_w13_srow = Vec::new();
        let mut tier_w2_srow = Vec::new();
        for t in 0..res.tiers.len() {
            tier_w13.push(mk(&format!("tier{t}_w13"))?);
            tier_w2.push(mk(&format!("tier{t}_w2"))?);
            tier_w13_srow.push(mk(&format!("tier{t}_w13_srow"))?);
            tier_w2_srow.push(mk(&format!("tier{t}_w2_srow"))?);
        }
        Ok((
            Fitq2LayerDeviceTarget {
                layer_id,
                world: 2,
                rank,
                hidden: staging.hidden,
                global_intermediate: staging.global_intermediate,
                local_intermediate: staging.local_intermediate,
                intermediate_offset: staging.intermediate_start,
                experts: staging.experts,
                gated: staging.gated,
                tile_order: staging.tile_order,
                tiers: res.tiers.clone(),
                projection_counts: res.projection_counts.clone(),
                descriptor_map,
                ragged_map: None,
                gate_suh,
                up_suh,
                down_svh,
                intermediate_rotations,
                tier_w13,
                tier_w2,
                tier_w13_srow,
                tier_w2_srow,
            },
            owned,
        ))
    }

    let (t0, owners0) = alloc_target(d0, layer_id, 0, &staging0, &res0)?;
    let (t1, owners1) = alloc_target(d1, layer_id, 1, &staging1, &res1)?;
    let targets = [t0, t1];

    // Stage both Spark ranks and construct real `#1518` `Producer`s + `Catalog`s.
    let mut sparks = Vec::with_capacity(spark_world);
    let mut catalogs = Vec::with_capacity(spark_world);
    for rank in 0..spark_world {
        let sp_plan = plan_routed_layer_staging_ep(
            &view,
            prefix,
            spark_world,
            rank,
            1,
            0,
            true,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        let mut sink = HostArenaSink::new(
            cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
                format!("rtx2-wait-spark-{rank}"),
                sp_plan.arena_regions.clone(),
            )?,
        );
        stage_routed_layer(view.snapshot(), &sp_plan, &mut sink)?;
        let sp_res = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
            V41Exl3Layer::Backbone(layer_id),
            &sp_plan,
        )?;
        let spec = build_fitq2_spark_export_spec(&sp_res, ExpertTileOrder::InputMajor)?;
        let mut sizes = Vec::with_capacity(spec.experts.len());
        let mut payloads = BTreeMap::new();
        for (eid, exp) in spec.experts.iter().enumerate() {
            let mut bytes = Vec::with_capacity(exp.total_bytes);
            for ext in &exp.extents {
                let src = sink.view_bytes(&ext.buffer_name)?;
                bytes.extend_from_slice(&src[ext.offset..ext.offset + ext.bytes]);
            }
            sizes.push(exp.total_bytes as u32);
            payloads.insert((layer_id as u32, eid as u32), bytes);
        }
        let catalog = Catalog::new([(layer_id as u32, sizes)]);
        let arena = Arc::new(Arena::new());
        arena.word(ORDERS, ring::EPOCH).store(1, Release);
        let copier = HostRankCopier {
            base: arena.base(),
            payloads,
            queued: Vec::new(),
            marked: 0,
        };
        // SAFETY: `arena` lives alongside `producer` inside `sparks`.
        let mut producer = unsafe { Producer::new(arena.base(), copier, catalog.clone()) }?;
        producer.step(0)?;
        sparks.push((arena, producer));
        catalogs.push(catalog);
    }

    // With room for a prefill share, which only some tests attach.
    let split = Fitq2SplitWorkSizing::compute(8, staging0.hidden, 2, num_experts, 1)?
        .with_prefill_for_cards(2, 8, 1, staging0.hidden, 2, 1)?;
    let online_sizing = OnlinePullPlanSizing::compute_with_tp_for_cards(
        &view,
        staging0.hidden,
        staging0.global_intermediate,
        num_experts,
        staging0.gated,
        OnlinePullTopology {
            rtx_world: 2,
            spark_world,
            routed_tp: spark_world,
        },
        1,
    )?
    .with_prefill_bitsets(num_experts, 1)?;
    let specs = cuteafd_loader_placement::placement::expert_cache::fitq2_startup_layer_specs(
        &view,
        &[(layer_id, prefix.to_owned(), 0, false)],
        2,
        0,
    )?;
    let online_admission = Fitq2OnlineCacheAdmission {
        sizing: online_sizing,
        expert_codes: cuteafd_loader_placement::placement::expert_cache::extract_online_expert_codes(
            &specs,
            &[layer_id],
        ),
        start,
    };

    let area0_bytes = usize::try_from(online_sizing.card_pull(0)?.pull_area_logical_bytes)?;
    let area1_bytes = usize::try_from(online_sizing.card_pull(1)?.pull_area_logical_bytes)?;
    let area0 = Allocation::new(d0, area0_bytes, Tag::workspace("test/rtx2-pull-area0"))?;
    let area1 = Allocation::new(d1, area1_bytes, Tag::workspace("test/rtx2-pull-area1"))?;
    let card_ptrs = vec![
        (area0.buffer.ptr.cast::<u8>(), area0.buffer.bytes),
        (area1.buffer.ptr.cast::<u8>(), area1.buffer.bytes),
    ];
    let link = DualCardRingLink {
        sparks,
        heads: vec![vec![0; HEAD_WORDS]; spark_world],
        card_ptrs,
    };
    let stamps: &'static Stamps = Box::leak(Box::default());
    stamps.restart(0);
    let areas: Vec<Box<dyn AreaMemory + 'a>> =
        vec![Box::new(DeviceAreaMemory(area0)), Box::new(DeviceAreaMemory(area1))];
    let transport = PullTransport::start(link, areas, &catalogs, stamps, |_, _| {})?;
    let pull_client = PullTransportClient::new_multi(transport, 2, spark_world)?;

    let bitset_bytes = usize::try_from(split.bitset_bytes)?;
    let mut host_bitsets = vec![0u8; bitset_bytes];
    let mut layer_skip_spark = BTreeMap::from([(layer_id, (0usize, false))]);
    let driver = OnlineStepDriver::start_multi_with_pull_for_test(
        "test-rtx2-card1-wait",
        library,
        &[0, 1],
        num_experts,
        &[(layer_id, &staging0, 0)],
        SparkPoolMode::Complete,
        &online_admission,
        Some(pull_client),
        |card, lid| {
            assert_eq!(lid, layer_id);
            Ok(Some(targets[card].clone()))
        },
        vec![vec![Box::new(owners0)], vec![Box::new(owners1)]],
        &mut host_bitsets,
        &mut layer_skip_spark,
    )?
    .expect("partial layer must instantiate dual-card OnlineStepDriver");
    assert_eq!(driver.card_count(), 2);
    assert!(!driver.is_transport_down());

    let bs0 = Allocation::new(d0, bitset_bytes, Tag::workspace(cuteafd_core::expert_cache::OWNER_LANE_META))?;
    let bs1 = Allocation::new(d1, bitset_bytes, Tag::workspace(cuteafd_core::expert_cache::OWNER_LANE_META))?;
    d0.run(|| library.copy_h2d(bs0.buffer, &host_bitsets))?;
    d1.run(|| library.copy_h2d(bs1.buffer, &host_bitsets))?;

    Ok((driver, bs0, bs1, s0, s1, layer_id))
}

/// Review #5779 `[IMPORTANT]` #2 (Fault 4: `cache/mod.rs:721` — polling card 0's repack event for
/// card 1): holding back card 1's CUDA events while card 0's repack completes MUST prevent the
/// swap from finishing repack, queueing into `ready_commits`, or committing until card 1 completes.
#[test]
fn dual_card_card1_repack_event_hold_blocks_commit_until_card1_completes() -> Result<()> {
    let (_fixture_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.configure_memory(&library, 1, 1 << 30)?;
    fixture.immediate_copies(&library)?;

    struct ReleaseOnDrop<'a>(&'a cuteafd_ffi::native_library_lifetime_fixture::Fixture, &'a NativeLibrary);
    impl Drop for ReleaseOnDrop<'_> {
        fn drop(&mut self) {
            let _ = self.0.hold_device_events(self.1, 1, false);
        }
    }

    let snap_dir = tempfile::tempdir()?;
    let (mut driver, bs0, bs1, s0, s1, layer_id) =
        build_dual_card_live_driver_harness(&library, snap_dir.path())?;
    let _release = ReleaseOnDrop(&fixture, &library);

    // Hold ONLY device 1's recorded CUDA events; device 0 completes immediately.
    fixture.hold_device_events(&library, 1, true)?;

    // Drive hot misses on cold expert 3 (same code pair as resident expert 0).
    let obs = driver.observer();
    let routes = vec![ExpertProtocolV2RouteEntry {
        row_index: 0,
        expert_id: 3,
        gate_weight: 1.0,
    }];
    for _ in 0..8 {
        obs.record_masked_wave(layer_id, 1, &routes, &[0b1u32]);
    }
    let s = driver.tick_at(10_000_000, true)?;
    assert_eq!(s.swaps_requested, 1, "expected 1 dual-card swap requested");

    // Advance until both #1518 pulls complete and card 0's repack reaches RepackReady while card 1
    // stays in Repacking because device 1's repack event is held.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut t_ns = 20_000_000u64;
    loop {
        driver.tick_at(t_ns, true)?;
        t_ns += 2_000_000;
        let t = driver.telemetry();
        assert_eq!(
            t.swaps_committed, 0,
            "NOTHING must commit while card 1's repack event is held (catches polling card 0's repack event for card 1)"
        );
        assert_eq!(t.current_epoch, 0, "epoch must stay 0 while card 1's repack event is held");
        assert_eq!(driver.ready_commit_count(), 0, "swap must not queue ready while card 1 repacks");
        if matches!(
            driver.coordinator_slot_card_states(0),
            Some([CardTransferState::RepackReady, CardTransferState::Repacking { .. }])
        ) {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for [RepackReady, Repacking], got {:?} (telemetry={:?})",
            driver.coordinator_slot_card_states(0),
            t
        );
        std::thread::sleep(std::time::Duration::from_millis(2));
    }

    // Extra ticks while card 1 is still held MUST leave card 1 in Repacking and commit nothing!
    for _ in 0..5 {
        t_ns += 2_000_000;
        let tick = driver.tick_at(t_ns, true)?;
        assert_eq!(tick.swaps_committed, 0);
        assert_eq!(driver.telemetry().current_epoch, 0);
        assert_eq!(driver.telemetry().active_staging_slots, 1);
        assert_eq!(driver.ready_commit_count(), 0);
        assert!(matches!(
            driver.coordinator_slot_card_states(0),
            Some([CardTransferState::RepackReady, CardTransferState::Repacking { .. }])
        ));
    }

    // Release device 1 -> card 1's repack event completes and the swap commits cleanly!
    fixture.hold_device_events(&library, 1, false)?;
    t_ns += 2_000_000;
    let commit = driver.tick_at(t_ns, true)?;
    assert_eq!(commit.swaps_committed, 1);
    assert_eq!(driver.telemetry().current_epoch, 1);
    assert_eq!(driver.telemetry().active_staging_slots, 0);

    // Publish epoch 1 onto both cards and prove both cards match host identically.
    let tok = unsafe { driver.begin_step_multi(&[bs0.buffer.ptr, bs1.buffer.ptr], &[s0.raw, s1.raw])? };
    assert_eq!(tok.0, SwapEpoch(1));
    unsafe { driver.end_step_multi(tok, &[s0.raw, s1.raw])? };
    s0.drain()?;
    s1.drain()?;
    let m = driver.map_state_multi(&[&bs0, &bs1], None, true)?;
    assert_eq!(m.host, m.card);
    driver.drain_repack_shutdown()?;
    Ok(())
}

/// Review #5779 `[IMPORTANT]` #2 (Faults 1, 2, 3):
/// - Fault 1 (`driver.rs:747`): skip card 1's step event when polling,
/// - Fault 2 (`driver.rs:1137`): never record card 1's step event,
/// - Fault 3 (`driver.rs:964`): skip card 1 in the wait on a full ring.
///
/// Holds back ONLY device 1's recorded CUDA events while device 0 completes immediately, then
/// asserts: (a) evicted `SlotBundle` is NOT reclaimed while card 1's step event is pending,
/// (b) none of the 8 ring frames are reused while card 1 holds them, and (c) the 9th
/// `begin_step_multi` blocks in `cuda_event_synchronize` on card 1's oldest event until card 1 is
/// released, after which the ring slot reuses and the retiring bundle reclaims cleanly.
#[test]
fn dual_card_card1_step_event_hold_protects_retiring_bundle_and_full_ring_wait() -> Result<()> {
    use std::sync::atomic::{AtomicBool, Ordering::Acquire, Ordering::Release};

    let (_fixture_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.configure_memory(&library, 1, 1 << 30)?;
    fixture.immediate_copies(&library)?;

    struct ReleaseOnDrop<'a>(&'a cuteafd_ffi::native_library_lifetime_fixture::Fixture, &'a NativeLibrary);
    impl Drop for ReleaseOnDrop<'_> {
        fn drop(&mut self) {
            let _ = self.0.hold_device_events(self.1, 1, false);
        }
    }
    let _release = ReleaseOnDrop(&fixture, &library);

    let snap_dir = tempfile::tempdir()?;
    let ready_for_ninth = Arc::new(AtomicBool::new(false));
    let ninth_returned = Arc::new(AtomicBool::new(false));
    let library_worker = Arc::clone(&library);
    let snap_path = snap_dir.path().to_path_buf();
    let ready_worker = Arc::clone(&ready_for_ninth);
    let ninth_worker = Arc::clone(&ninth_returned);
    let fixture_worker = &fixture;

    std::thread::scope(|scope| -> Result<()> {
        let worker = scope.spawn(move || -> Result<()> {
            let (mut driver, bs0, bs1, s0, s1, layer_id) =
                build_dual_card_live_driver_harness(&library_worker, &snap_path)?;

            // 1. Pin the map and complete a dual-card swap repack (device 1 unheld) so the swap
            //    waits in `ready_commits` at epoch 0.
            let _pin_epoch = driver.begin_spec_round();
            let obs = driver.observer();
            let routes = vec![ExpertProtocolV2RouteEntry {
                row_index: 0,
                expert_id: 3,
                gate_weight: 1.0,
            }];
            for _ in 0..8 {
                obs.record_masked_wave(layer_id, 1, &routes, &[0b1u32]);
            }
            driver.tick_at(10_000_000, true)?;
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            let mut t_ns = 20_000_000u64;
            while driver.ready_commit_count() == 0 {
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out staging ready dual-card swap: {:?}",
                    driver.telemetry()
                );
                std::thread::sleep(std::time::Duration::from_millis(2));
                t_ns += 2_000_000;
                driver.tick_at(t_ns, true)?;
            }
            assert_eq!(driver.telemetry().current_epoch, 0);

            // 2. Hold ONLY device 1's CUDA events; device 0 completes immediately.
            fixture_worker.hold_device_events(&library_worker, 1, true)?;

            // 3. Run step 0 on epoch 0: card 0's step event completes immediately, card 1's stays held.
            let tok0 = unsafe {
                driver.begin_step_multi(&[bs0.buffer.ptr, bs1.buffer.ptr], &[s0.raw, s1.raw])?
            };
            assert_eq!(tok0, (SwapEpoch(0), 0));
            unsafe { driver.end_step_multi(tok0, &[s0.raw, s1.raw])? };

            // 4. Unpin and commit the ready swap (epoch 0 -> 1). Because step 0's epoch-0 fence is
            //    still held on card 1, the evicted SlotBundle MUST enter retiring_bundles and MUST
            //    NOT be reclaimed across ticks! (Catches Faults 1 & 2!)
            driver.end_spec_round()?;
            t_ns += 2_000_000;
            let commit = driver.tick_at(t_ns, true)?;
            assert_eq!(commit.swaps_committed, 1);
            assert_eq!(driver.telemetry().current_epoch, 1);
            for _ in 0..3 {
                t_ns += 2_000_000;
                driver.tick_at(t_ns, true)?;
                assert!(
                    driver.is_map_in_use(),
                    "epoch-0 fence MUST remain active while card 1's step event is held (Fault 1/2)"
                );
                assert_eq!(
                    driver.telemetry().retiring_bundles,
                    1,
                    "evicted SlotBundle MUST NOT be reclaimed while card 1 still reads epoch 0 (Fault 1/2)"
                );
            }

            // 5. Fill the remaining ONLINE_STEP_EVENT_RING - 1 ring slots while card 1 stays held:
            //    every slot 1..ONLINE_STEP_EVENT_RING must be distinct (slot 0 NEVER reused!).
            let ring_depth = cuteafd_core::expert_cache::ONLINE_STEP_EVENT_RING;
            for expected_slot in 1..ring_depth {
                let tok = unsafe {
                    driver.begin_step_multi(&[bs0.buffer.ptr, bs1.buffer.ptr], &[s0.raw, s1.raw])?
                };
                assert_eq!(
                    tok,
                    (SwapEpoch(1), expected_slot),
                    "ring frame must not reuse slot 0 while card 1's step event is held"
                );
                unsafe { driver.end_step_multi(tok, &[s0.raw, s1.raw])? };
            }
            assert_eq!(driver.telemetry().retiring_bundles, 1);
            assert_eq!(fixture_worker.held_event_sync_stats(&library_worker, 1)?, (0, 0));

            // 6. All 8 ring frames are full and held by card 1 (while card 0 completed all 8!).
            //    Signal coordinator and call the 9th `begin_step_multi`, which MUST block in
            //    `cuda_event_synchronize` on card 1's oldest event until card 1 is released!
            ready_worker.store(true, Release);
            let tok8 = unsafe {
                driver.begin_step_multi(&[bs0.buffer.ptr, bs1.buffer.ptr], &[s0.raw, s1.raw])?
            };
            ninth_worker.store(true, Release);
            assert_eq!(tok8, (SwapEpoch(1), 0), "after card 1 completes, oldest ring slot 0 reuses");
            unsafe { driver.end_step_multi(tok8, &[s0.raw, s1.raw])? };

            // 7. With card 1 released, ticking MUST retire all step fences and reclaim the bundle!
            t_ns += 2_000_000;
            driver.tick_at(t_ns, true)?;
            assert!(!driver.is_map_in_use(), "after card 1 release, all step fences must retire");
            assert_eq!(
                driver.telemetry().retiring_bundles,
                0,
                "evicted SlotBundle must reclaim once card 1 completes"
            );
            s0.drain()?;
            s1.drain()?;
            driver.drain_repack_shutdown()?;
            Ok(())
        });

        // Wait for worker to fill all 8 ring frames and enter the 9th `begin_step_multi`.
        let wait_deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !ready_for_ninth.load(Acquire) {
            if worker.is_finished() {
                return worker.join().unwrap();
            }
            assert!(std::time::Instant::now() < wait_deadline, "worker stalled before 9th step");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }

        // Wait for the 9th `begin_step_multi` to block on card 1's oldest step event in
        // `cuda_event_synchronize` — if Fault 3 skips card 1, `ninth_returned` flips true
        // immediately with `waiting == 0` and this assertion fails deterministically!
        let sync_deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        loop {
            let (waiting, _total) = fixture.held_event_sync_stats(&library, 1)?;
            if waiting >= 1 {
                assert!(
                    !ninth_returned.load(Acquire),
                    "9th begin_step_multi reused ring frame before card 1 released (Fault 3)"
                );
                break;
            }
            assert!(
                !ninth_returned.load(Acquire),
                "9th begin_step_multi returned WITHOUT waiting on card 1's held event (Fault 3)"
            );
            assert!(
                std::time::Instant::now() < sync_deadline,
                "timed out waiting for 9th begin_step_multi to synchronize card 1's oldest step event"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }

        // Release device 1 so the 9th `begin_step_multi` unblocks and finishes cleanly.
        fixture.hold_device_events(&library, 1, false)?;
        worker.join().unwrap()?;
        let (_waiting, total_waits) = fixture.held_event_sync_stats(&library, 1)?;
        assert!(
            total_waits >= 1,
            "full-ring wait must have synchronized on card 1's held step event (total_waits={total_waits})"
        );
        Ok(())
    })?;
    Ok(())
}

/// The results of a split wave exist for the admitted rows only, also where the byte length would wrap to a small one (#1685).
#[test]
fn split_prefill_results_refuse_rows_that_were_not_admitted() -> Result<()> {
    const ROWS: usize = 256;
    const WIDTH: usize = 128;
    let (_fixture_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = fixture.load()?;
    let devices = [0, 1].map(|id| crate::shared::memory::device::Device { library: &library, id });
    for id in 0..2 { fixture.configure_memory(&library, id, 1 << 30)?; }
    let sizing = cuteafd_loader_placement::placement::expert_cache::Fitq2SplitWorkSizing::compute(64, WIDTH, 2, 16, 1)?
        .with_prefill_for_cards(2, ROWS, 2, WIDTH, 2, 1)?;
    let mut host = vec![0; sizing.bitset_bytes as usize];
    let split = PrefillSplit::admitted(&devices, &sizing, 16, &mut host, &BTreeMap::from([(0, (0, false))]), None)?
        .context("no split")?;
    for rows in [1, ROWS] {
        assert_eq!((split.hot(1, 1, rows)?.bytes, split.hot_reduced(rows)?.bytes), (rows * WIDTH * 4, rows * WIDTH * 2));
    }
    // The last two are 0 bytes and the bytes of one row when the multiplication wraps.
    for rows in [0, ROWS + 1, 1 << 56, (1 << 56) + 1] {
        assert!(split.hot(1, 1, rows).is_err() && split.hot_reduced(rows).is_err(), "{rows} rows");
    }
    Ok(())
}

/// A split prefill wave takes the experts of its card from the tables of one step. A swap that gets ready between the Sparks'
/// half and the card's half, and is committed by a tick there, reaches the cards with the next step only; and no other
/// step can begin in between, as a decode step of another lane would (#1685).
#[test]
fn a_swap_between_the_halves_of_a_split_prefill_wave_waits_for_the_next_step() -> Result<()> {
    let (_fixture_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.configure_memory(&library, 1, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let snap_dir = tempfile::tempdir()?;
    let (mut driver, bs0, bs1, s0, s1, layer_id) = build_dual_card_live_driver_harness(&library, snap_dir.path())?;
    let tables = |card: &crate::shared::memory::device::Allocation<'_>| -> Result<Vec<u8>> {
        let mut bytes = vec![0; card.buffer.bytes];
        library.copy_d2h_quiescent(&mut bytes, card.buffer)?;
        Ok(bytes)
    };
    // One word of residents, and the card's share behind it.
    let table = 8;
    let mut host = tables(&bs0)?;
    let mut share = PrefillShare::all(&mut host, table, 1, [(layer_id, 0, true)])?;
    driver.enable_prefill_share()?;
    for (card, bitsets) in [(0, &bs0), (1, &bs1)] {
        crate::shared::memory::device::Device { library: &library, id: card }.run(|| library.copy_h2d(bitsets.buffer, &host))?;
    }
    let (bases, streams) = ([bs0.buffer.ptr, bs1.buffer.ptr], [s0.raw, s1.raw]);

    // A swap gets ready while a round holds the map.
    driver.begin_spec_round();
    let routes = [ExpertProtocolV2RouteEntry { row_index: 0, expert_id: 3, gate_weight: 1.0 }];
    let observer = driver.observer();
    for _ in 0..8 { observer.record_masked_wave(layer_id, 1, &routes, &[1]); }
    let mut now = 10_000_000;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    driver.tick_at(now, true)?;
    while driver.ready_commit_count() == 0 {
        assert!(std::time::Instant::now() < deadline, "no swap got ready: {:?}", driver.telemetry());
        std::thread::sleep(std::time::Duration::from_millis(2));
        now += 2_000_000;
        driver.tick_at(now, true)?;
    }
    driver.end_spec_round()?;

    // SAFETY: both bitset buffers hold two tables, and the streams are drained before anything is dropped.
    let step = unsafe { driver.begin_step_multi_with_prefill(&bases, Some(&mut share), &streams)? };
    let before = [tables(&bs0)?, tables(&bs1)?];
    assert_eq!(before[0][..table], before[0][table..2 * table], "the card shall compute all it holds");
    // The Sparks' half is out. Now the swap commits, and a decode step tries to begin.
    now += 2_000_000;
    assert_eq!(driver.tick_at(now, true)?.swaps_committed, 1);
    // SAFETY: as above.
    let nested = unsafe { driver.begin_step_multi_with_prefill(&bases, Some(&mut share), &streams) };
    assert!(nested.unwrap_err().to_string().contains("online step begun inside another one"));
    s0.drain()?;
    s1.drain()?;
    assert_eq!([tables(&bs0)?, tables(&bs1)?], before, "the card's half would run on another map than the Sparks' half");
    assert_eq!(driver.telemetry().retiring_bundles, 1, "the expert that leaves must stay readable for the card's half");
    // SAFETY: as above.
    unsafe { driver.end_step_multi(step, &streams)? };

    // SAFETY: as above.
    let step = unsafe { driver.begin_step_multi_with_prefill(&bases, Some(&mut share), &streams)? };
    let after = [tables(&bs0)?, tables(&bs1)?];
    assert_ne!(after[0], before[0], "the next step has the new map");
    assert!(after.iter().all(|bits| bits[..table] == bits[table..2 * table]) && after[0] == after[1]);
    // SAFETY: as above.
    unsafe { driver.end_step_multi(step, &streams)? };
    s0.drain()?;
    s1.drain()?;
    now += 2_000_000;
    driver.tick_at(now, true)?;
    assert_eq!(driver.telemetry().retiring_bundles, 0);
    Ok(())
}

/// `OnlineStepDriver::start_multi` with 2 cards constructs a `WaveRouteObserver` expecting 2 cards
/// (`WaveRouteObserver::with_cards(2)`): neither card 0 alone nor card 1 alone closes a timed
/// decode wave, the later of card 0 / card 1 determines `card_ns`, and a missing card 1 word ends
/// as `Finish::Missing` (`overdue`) after `LATEST_NS` (#1657 / #1667).
#[test]
fn dual_card_driver_observer_requires_both_cards_and_takes_later_finish() -> Result<()> {
    const CHILD: &str = "CUTEAFD_RTX2_DRIVER_OBSERVER_CARDS_CHILD";
    const RAN: &str = "dual-card OnlineStepDriver observer enforced 2-card finish timing";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "shared::experts::cache::tests::dual_card_driver_observer_requires_both_cards_and_takes_later_finish",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()?;
        anyhow::ensure!(
            output.status.success() && String::from_utf8_lossy(&output.stdout).contains(RAN),
            "dual-card observer child failed: {}\n{}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return Ok(());
    }

    use crate::shared::experts::staging::RouteStaging;
    use crate::shared::memory::device::{Allocation, Device};
    use crate::shared::spark_waves::{
        single_reply_eligible, test_support::MockExchange, BuildRequest, Counter, MAX_CARDS,
    };
    use cuteafd_core::expert_balance::Finish;
    use cuteafd_transport::{
        ExpertProtocolV2Request, ExpertProtocolV2RowDescriptor, ExpertV2Dtype, ExpertV2SourceKind,
    };
    use std::time::Duration;

    const ROWS: usize = 2;
    const HANG: Duration = Duration::from_secs(5);
    const WAIT_MS: Duration = Duration::from_millis(1);
    const MAX_ATTEMPTS: usize = 20;

    let _ = cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::DEEPSEEK_V41);
    let geometry = cuteafd_core::expert_geometry();
    let (hidden, topk) = (geometry.hidden as usize, geometry.topk as usize);
    let wire_row = hidden * 2;
    let reply_row = geometry.reply_row_bytes().context("reply row")?;

    let (_fixture_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = Arc::new(fixture.load()?);
    for dev in [0, 1] {
        fixture.configure_memory(&library, dev, 1 << 30)?;
    }
    fixture.configure_device_flags(&library, 0)?;
    fixture.immediate_copies(&library)?;

    let snap_dir = tempfile::tempdir()?;
    let (driver, _bs0, _bs1, s0, s1, layer_id) =
        build_dual_card_live_driver_harness(&library, snap_dir.path())?;
    let observer = driver.observer();
    assert_eq!(driver.card_count(), 2);
    assert_eq!(observer.cards(), 2);
    assert_eq!(WaveRouteObserver::new(vec![layer_id], 8)?.cards(), 1);
    assert!(WaveRouteObserver::new(vec![layer_id], 8)?.with_cards(0).is_err());
    assert!(WaveRouteObserver::new(vec![layer_id], 8)?.with_cards(MAX_CARDS + 1).is_err());

    let finishes = observer.finish_times(8)?;
    let dev0 = Device { library: &library, id: 0 };
    let dev1 = Device { library: &library, id: 1 };
    let upload = |bytes: Vec<u8>| -> Result<Allocation<'_>> {
        let buf = Allocation::new(dev0, bytes.len(), crate::shared::memory::TEST)?;
        dev0.run(|| library.copy_h2d(buf.buffer, &bytes))?;
        Ok(buf)
    };
    // Experts 1, 2 on card; expert 0 on Sparks (all < fixture num_experts = 8).
    let ids_vec: Vec<u32> = (0..ROWS * topk)
        .map(|route| match route {
            0 => 1,
            r if r == topk => 2,
            _ => 0,
        })
        .collect();
    let all = (1u32 << topk) - 1;
    let to_bytes = |words: &[u32]| words.iter().flat_map(|w| w.to_ne_bytes()).collect::<Vec<_>>();
    let ids = upload(to_bytes(&ids_vec))?;
    let weights = upload(vec![0; ROWS * topk * 4])?;
    let wire = upload(vec![0; ROWS * wire_row])?;
    let masks = upload(to_bytes(&[all & !1, all & !1]))?;
    let layout = RouteStaging::with_masks(ROWS, topk, wire_row)?;
    let mut mock = MockExchange::new_observed(
        &library,
        0,
        2,
        ROWS,
        reply_row,
        topk,
        wire_row,
        true,
        false,
        None,
        Some(Arc::clone(&observer)),
    )?;

    let make_build = |sequence: u32| -> BuildRequest {
        Box::new(move |routes, wire| {
            let rows = (0..ROWS as u32)
                .map(|row| ExpertProtocolV2RowDescriptor {
                    row_id: row.into(),
                    source_kind: ExpertV2SourceKind::Decode,
                    source_request_id: 1,
                    token_position: row.into(),
                    route_offset: row * topk as u32,
                    route_count: topk as u32,
                })
                .collect();
            let mut req = ExpertProtocolV2Request::new_bytes(
                sequence.into(),
                1,
                layer_id as u32,
                hidden as u32,
                ExpertV2Dtype::Bf16,
                rows,
                routes,
                wire,
            )?;
            req.header.flags |= cuteafd_transport::expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
            Ok(req)
        })
    };
    let combined = single_reply_eligible(ROWS, ExpertV2SourceKind::Decode);
    let words = mock.waves.words();

    // 1. Card 1 finishes first, then card 0 lands later (`card0_first = false`).
    // 2. Card 0 lands first, then card 1 finishes later (`card0_first = true`).
    // Neither card alone closes a 2-card wave with a finish time, and the later finisher
    // determines `card_ns > spark_ns`. Under host load, preemption past `LATEST_NS` (5 ms) or a
    // delayed worker look can close an attempt as `Finish::Missing` (overdue/unordered) or tied
    // (`card_ns == spark_ns`), so retry with a fresh sequence (matching
    // `the_side_that_is_last_is_told_also_in_the_last_layer` in `spark_waves_finish_tests.rs`).
    let mut seq = 0u32;
    let mut checked_ticket_bounds = false;
    for card0_first in [false, true] {
        let mut both_after_sparks = 0usize;
        for _ in 0..MAX_ATTEMPTS {
            seq += 1;
            let ticket = dev0.run(|| unsafe {
                mock.waves.send_masked(
                    ROWS,
                    ROWS * reply_row,
                    layout,
                    [ids.buffer, weights.buffer, wire.buffer],
                    masks.buffer,
                    s0.raw,
                    combined,
                    make_build(seq),
                )
            })?;
            if !checked_ticket_bounds {
                assert!(ticket.is_timed());
                assert!(mock.waves.card_done(&ticket, MAX_CARDS, s0.raw).is_err());
                checked_ticket_bounds = true;
            }
            let slot = ticket.slot();
            mock.wait_landed(&ticket)?;

            // Stamp only the first card and confirm it does not close the wave with a finish time.
            let mut ticket = Some(ticket);
            if card0_first {
                dev0.run(|| mock.waves.land(ticket.take().unwrap(), s0.raw))?;
                assert_eq!(words.load(Counter::CardDone { slot, card: 0 }), seq);
                assert_ne!(words.load(Counter::CardDone { slot, card: 1 }), seq);
            } else {
                dev1.run(|| mock.waves.card_done(ticket.as_ref().unwrap(), 1, s1.raw))?;
                assert_eq!(words.load(Counter::CardDone { slot, card: 1 }), seq);
                assert_ne!(words.load(Counter::CardDone { slot, card: 0 }), seq);
            }

            std::thread::sleep(WAIT_MS);
            let early = match finishes.try_recv() {
                Err(std::sync::mpsc::TryRecvError::Empty) => None,
                Ok((_, obs)) => {
                    assert_eq!(
                        (obs.layer, obs.rows, obs.card_experts, obs.spark_experts),
                        (0, ROWS, 2, 1)
                    );
                    assert_eq!(
                        obs.finish,
                        Finish::Missing,
                        "single card (card0_first={card0_first}, seq={seq}) must not close a 2-card wave with a finish time: {obs:?}"
                    );
                    Some(obs)
                }
                Err(err) => return Err(err.into()),
            };

            // Stamp the second card and mark the slot consumed so the exchange stays in lockstep.
            if card0_first {
                // Simulate GPU 1's queued `cuStreamWriteValue32` completing after GPU 0's `land`.
                words.store(Counter::CardDone { slot, card: 1 }, seq);
            } else {
                dev0.run(|| mock.waves.land(ticket.take().unwrap(), s0.raw))?;
                assert_eq!(words.load(Counter::CardDone { slot, card: 0 }), seq);
            }
            dev0.run(|| mock.waves.consumed(slot, s0.raw))?;

            let obs = match early {
                Some(obs) => obs,
                None => {
                    let (_, obs) = finishes.recv_timeout(HANG)?;
                    assert_eq!(
                        (obs.layer, obs.rows, obs.card_experts, obs.spark_experts),
                        (0, ROWS, 2, 1)
                    );
                    obs
                }
            };
            match obs.finish {
                Finish::Both { card_ns, spark_ns } if card_ns > spark_ns => {
                    both_after_sparks += 1;
                    break;
                }
                // `Missing` (overdue/unordered) or tied (`card_ns == spark_ns`) can occur when the
                // test or worker is preempted under load; never accept `card_ns < spark_ns`.
                Finish::Missing => continue,
                Finish::Both { card_ns, spark_ns } if card_ns == spark_ns => continue,
                other => {
                    panic!(
                        "unexpected finish for 2-card wave (card0_first={card0_first}, seq={seq}): {other:?}"
                    );
                }
            }
        }
        assert!(
            both_after_sparks > 0,
            "expected at least one Finish::Both with card_ns > spark_ns within {MAX_ATTEMPTS} attempts (card0_first={card0_first})"
        );
    }

    // 3. Card 1 missing: ends as `Finish::Missing` (overdue after 5 ms).
    seq += 1;
    let t3 = dev0.run(|| unsafe {
        mock.waves.send_masked(
            ROWS,
            ROWS * reply_row,
            layout,
            [ids.buffer, weights.buffer, wire.buffer],
            masks.buffer,
            s0.raw,
            combined,
            make_build(seq),
        )
    })?;
    let slot3 = t3.slot();
    mock.wait_landed(&t3)?;
    dev0.run(|| mock.waves.land(t3, s0.raw))?;
    assert_ne!(words.load(Counter::CardDone { slot: slot3, card: 1 }), seq);
    dev0.run(|| mock.waves.consumed(slot3, s0.raw))?;
    let (_, obs3) = finishes.recv_timeout(HANG)?;
    assert_eq!((obs3.layer, obs3.rows, obs3.card_experts, obs3.spark_experts), (0, ROWS, 2, 1));
    assert_eq!(obs3.finish, Finish::Missing, "missing card 1 word must end as overdue Missing");

    drop(mock);
    driver.drain_repack_shutdown()?;
    drop(driver);
    println!("{RAN}");
    Ok(())
}

/// The decode set of layer 3 over several boundaries, for one card and for two (#1718). `ready` brings the swap of an expert
/// so far that the next tick commits it.
fn decode_set_changes_at_boundaries<C: ExpertPullClient, R: RepackExecutor>(
    coord: &mut OnlineSwapCoordinator<C, R>,
    ready: impl Fn(&mut OnlineSwapCoordinator<C, R>, usize, u64) -> Result<()>,
) -> Result<()> {
    let sets = |coord: &OnlineSwapCoordinator<C, R>| {
        let layer = coord.master().layer(3).unwrap();
        let mut device = [0u8; 8];
        layer.write_bitset_le(&mut device).unwrap();
        assert_eq!(u64::from_le_bytes(device), layer.decode_on_card()[0], "the cards get the decode set");
        (layer.resident_bitset[0], layer.decode_on_card()[0], coord.global_epoch().0)
    };
    let done = |_: u64| Ok(true);
    assert_eq!(sets(coord), (0b0111, 0b0111, 0), "at first every resident");
    assert!(coord.set_decode_on_card(3, &[]).is_err() && coord.set_decode_on_card(9, &[0]).is_err());

    // Nothing changes before a boundary, and only residents are taken over.
    coord.set_decode_on_card(3, &[0b1010])?;
    coord.pump_transfers(1, None, done)?;
    assert_eq!(sets(coord), (0b0111, 0b0111, 0));
    coord.tick(2, None, done)?;
    assert_eq!(sets(coord), (0b0111, 0b0010, 1));
    assert_eq!(coord.master().changed_layers_since(SwapEpoch(0)), [3]);
    // The same set is no change, and the last one before a boundary counts.
    coord.set_decode_on_card(3, &[0b0010])?;
    coord.tick(3, None, done)?;
    assert_eq!((sets(coord), coord.telemetry().decode_shares_committed), ((0b0111, 0b0010, 1), 1));
    coord.set_decode_on_card(3, &[0])?;
    coord.set_decode_on_card(3, &[0b0101])?;
    coord.tick(4, None, done)?;
    assert_eq!(sets(coord), (0b0111, 0b0101, 2));

    // A round holds the set together with the residents. Then a swap and a set asked for before it change the map at one
    // boundary: the newcomer is computed on the card, the others as asked for.
    let (pin, epoch) = coord.begin_spec_round();
    coord.set_decode_on_card(3, &[0b0010])?;
    ready(coord, 6, 10)?;
    coord.tick(20, None, done)?;
    assert_eq!((sets(coord), coord.ready_commit_count()), ((0b0111, 0b0101, 2), 1), "the round holds the map");
    assert_eq!(coord.end_spec_round(pin)?, epoch);
    assert_eq!(coord.tick(30, None, done)?.swaps_committed, 1);
    let (resident, on_card, epoch) = sets(coord);
    let gone = 0b0111 & !resident;
    assert_eq!((resident, gone.count_ones(), epoch), (0b0100_0111 & !gone, 1, 4), "a swap and a share, one epoch each");
    assert_eq!(on_card, 0b0100_0010 & !gone);
    let (step, changed) = coord.begin_all_lanes_step(SwapEpoch(2))?;
    assert_eq!((step, changed), (SwapEpoch(4), vec![3]), "one step brings both to the cards");
    coord.end_all_lanes_step(step, 1)?;

    // An expert that the Sparks computed when it left is computed on the card when it is back.
    let asleep = resident & !(1 << 6);
    coord.set_decode_on_card(3, &[1 << 6])?;
    coord.tick(40, None, done)?;
    assert_eq!(sets(coord), (resident, 1 << 6, 5));
    ready(coord, gone.trailing_zeros() as usize, 50)?;
    assert_eq!(coord.tick(60, None, done)?.swaps_committed, 1);
    let (now, on_card, _) = sets(coord);
    assert!(now & gone != 0 && now & asleep != 0, "{now:#b}");
    assert_eq!(on_card, now & (1 << 6 | gone), "the Sparks keep what they were given");
    Ok(())
}

#[test]
fn the_decode_set_changes_at_map_boundaries_on_one_card_and_on_two() -> Result<()> {
    let hot = |expert, now: u64| RouteDeltaBatch { layers: vec![(3, 1, vec![(expert, 9 * now)])], ..Default::default() };
    let mut one = make_coordinator(1, 2)?;
    decode_set_changes_at_boundaries(&mut one, |coord, expert, now| {
        assert_eq!(coord.tick(now, Some(&hot(expert, now)), |_| Ok(true))?.swaps_requested, 1);
        let ticket = coord.pull_client().unwrap().last_ticket();
        coord.pull_client().unwrap().set_state(ticket, State::Complete);
        coord.tick(now + 1, None, |_| Ok(true))?;
        let Some([CardTransferState::Repacking { repack_fence_id }]) = coord.slot_card_states(0) else { panic!("no repack") };
        let fence = *repack_fence_id;
        coord.repack_mut().set_ready(fence, Ok(true));
        Ok(())
    })?;
    // Several layers change in one epoch.
    let before = one.global_epoch();
    for layer in [3, 4] { one.set_decode_on_card(layer, &[0])?; }
    one.tick(1_000, None, |_| Ok(true))?;
    assert_eq!((one.global_epoch(), one.master().changed_layers_since(before)), (before.next(), vec![3, 4]));
    decode_set_changes_at_boundaries(&mut make_dual_card_coordinator(640, 2, false, 1, 2)?, |coord, expert, now| {
        assert_eq!(coord.tick(now, Some(&hot(expert, now)), |_| Ok(true))?.swaps_requested, 1);
        let Some([CardTransferState::Pulling { ticket: a }, CardTransferState::Pulling { ticket: b }]) = coord.slot_card_states(0)
            else { panic!("no pull") };
        for ticket in [*a, *b] { coord.pull_client().unwrap().set_state(ticket, State::Complete); }
        coord.tick(now + 1, None, |_| Ok(true))?;
        let Some([CardTransferState::Repacking { repack_fence_id: a }, CardTransferState::Repacking { repack_fence_id: b }]) =
            coord.slot_card_states(0) else { panic!("no repack") };
        for fence in [*a, *b] { coord.repack_mut().set_ready(fence, Ok(true)); }
        Ok(())
    })
}

/// The tables on both cards, and what a wave split by them asks of card and Sparks: a set that is asked for comes with the
/// next step behind a free boundary, also together with a swap, and leaves the prefill set alone (#1718).
#[test]
fn both_cards_split_decode_waves_by_the_same_decode_set() -> Result<()> {
    use crate::shared::memory::device::{Allocation, Device};
    for with_prefill in [false, true] {
        let (_fixture_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = Arc::new(fixture.load()?);
        for card in 0..2 { fixture.configure_memory(&library, card, 1 << 30)?; }
        fixture.immediate_copies(&library)?;
        let snap_dir = tempfile::tempdir()?;
        let (mut driver, bs0, bs1, s0, s1, layer) = build_dual_card_live_driver_harness(&library, snap_dir.path())?;
        let (bases, streams) = ([bs0.buffer.ptr, bs1.buffer.ptr], [s0.raw, s1.raw]);
        let experts = 4usize;
        let mut share = with_prefill.then(|| -> Result<_> {
            let mut host = vec![0; bs0.buffer.bytes];
            library.copy_d2h_quiescent(&mut host, bs0.buffer)?;
            let share = PrefillShare::all(&mut host, 8, 1, [(layer, 0, true)])?;
            driver.enable_prefill_share()?;
            for bitsets in [&bs0, &bs1] { bitsets.device.run(|| library.copy_h2d(bitsets.buffer, &host))?; }
            Ok(share)
        }).transpose()?;

        // One row per expert, split on each card by its own table: the experts of the card in decode, and in prefill.
        let split = |bitsets: &Allocation<'_>, table: usize, stream: *mut c_void| -> Result<(u64, Vec<u32>)> {
            let device: Device<'_> = bitsets.device;
            let [ids, card_ids, masks] = [(); 3].map(|()| Allocation::new(device, experts * 4, crate::shared::memory::TEST));
            let (ids, card_ids, masks) = (ids?, card_ids?, masks?);
            let mut read = vec![0u8; experts * 4];
            device.run(|| {
                library.copy_h2d(ids.buffer, &(0..experts as u32).flat_map(u32::to_ne_bytes).collect::<Vec<_>>())?;
                // SAFETY: live buffers of one route per row on this device; the fixture copies and splits at once.
                unsafe {
                    library.split_routes_by_bitset(ids.buffer.ptr, bitsets.buffer.ptr.wrapping_byte_add(table), card_ids.buffer.ptr,
                        masks.buffer.ptr, experts, 1, experts, stream)?;
                }
                library.copy_d2h_quiescent(&mut read, masks.buffer)
            })?;
            let masks = read.chunks_exact(4).map(|mask| u32::from_ne_bytes(mask.try_into().unwrap())).collect::<Vec<_>>();
            Ok((masks.iter().enumerate().fold(0, |set, (expert, mask)| set | u64::from(*mask == 0) << expert), masks))
        };
        let observer = driver.observer();
        let mut step = |driver: &mut OnlineStepDriver<'_>, decode: u64, prefill: u64, label: &str| -> Result<()> {
            // SAFETY: both bitset buffers hold the tables, and the streams are drained before anything is dropped.
            unsafe {
                let token = driver.begin_step_multi_with_prefill(&bases, share.as_mut(), &streams)?;
                driver.end_step_multi(token, &streams)?;
            }
            for stream in [&s0, &s1] { stream.drain()?; }
            for (card, stream) in [(&bs0, s0.raw), (&bs1, s1.raw)] {
                let (on_card, masks) = split(card, 0, stream)?;
                assert_eq!(on_card, decode, "{label}, card {}", card.device.id);
                if with_prefill { assert_eq!(split(card, 8, stream)?.0, prefill, "{label}, prefill, card {}", card.device.id); }
                // Every counter goes by who computes the route.
                let routes = (0..experts as u32).map(|expert_id| ExpertProtocolV2RouteEntry { row_index: expert_id, expert_id, gate_weight: 1.0 });
                let before = observer.totals();
                let wave = observer.record_masked_wave(layer, 1, &routes.collect::<Vec<_>>(), &masks).unwrap();
                let on_card = decode.count_ones() as usize;
                assert_eq!((wave.card_experts, wave.spark_experts), (on_card, experts - on_card), "{label}");
                let after = observer.totals();
                assert_eq!((after.0 - before.0, after.1 - before.1), (on_card as u64, (experts - on_card) as u64), "{label}");
            }
            let map = driver.map_state_multi(&[&bs0, &bs1], share.as_ref(), true)?;
            assert_eq!(map.host, map.card, "{label}");
            Ok(())
        };

        // Expert 0 is resident, and 3 fits into its slot.
        assert_eq!(driver.resident_experts(layer), Some(vec![0]));
        let mut now = 10_000_000;
        step(&mut driver, 0b0001, 0b0001, "at startup")?;
        driver.set_decode_on_card(layer, &[0])?;
        step(&mut driver, 0b0001, 0b0001, "no boundary yet")?;
        driver.tick_at(now, true)?;
        step(&mut driver, 0, 0b0001, "all to the Sparks")?;
        driver.set_decode_on_card(layer, &[u64::MAX])?;
        driver.tick_at(now, true)?;
        step(&mut driver, 0b0001, 0b0001, "all back")?;

        // A boundary for the set alone, also right behind a round, never within one.
        driver.set_decode_on_card(layer, &[0])?;
        driver.begin_spec_round();
        assert!(driver.take_decode_sets().is_err());
        driver.end_spec_round()?;
        assert_eq!(driver.take_decode_sets()?.decode_shares_committed, 3);
        step(&mut driver, 0, 0b0001, "without a tick")?;
        driver.set_decode_on_card(layer, &[u64::MAX])?;
        driver.take_decode_sets()?;

        driver.begin_spec_round();
        driver.set_decode_on_card(layer, &[0])?;
        let hot = [ExpertProtocolV2RouteEntry { row_index: 0, expert_id: 3, gate_weight: 1.0 }];
        for _ in 0..64 { driver.observer().record_masked_wave(layer, 1, &hot, &[1]); }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while driver.ready_commit_count() == 0 {
            assert!(std::time::Instant::now() < deadline, "no swap got ready: {:?}", driver.telemetry());
            now += 2_000_000;
            driver.tick_at(now, true)?;
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        step(&mut driver, 0b0001, 0b0001, "draft step of the round")?;
        step(&mut driver, 0b0001, 0b0001, "verify step of the round")?;
        driver.end_spec_round()?;
        let alone = driver.take_decode_sets()?;
        assert_eq!((alone.swaps_committed, driver.ready_commit_count()), (0, 1), "the swap waits for a tick");
        step(&mut driver, 0, 0b0001, "the set alone")?;
        now += 2_000_000;
        assert_eq!(driver.tick_at(now, true)?.swaps_committed, 1);
        step(&mut driver, 0b1000, 0b1000, "the newcomer on the card")?;
        driver.set_decode_on_card(layer, &[0])?;
        driver.tick_at(now, true)?;
        step(&mut driver, 0, 0b1000, "and to the Sparks")?;
        driver.drain_repack_shutdown()?;
    }
    Ok(())
}

// ---- The rule for the share in decode (#1722).

/// One wave of `used` on `layer`, split by the decode set the coordinator has now, as the exchange worker records it.
fn record_wave(
    observer: &WaveRouteObserver, coord: &OnlineSwapCoordinator<MockPullClient, MockRepack>, layer: usize, used: &[u32],
) -> finish::DecodeWave {
    let on_card = coord.master().layer(layer).unwrap().decode_on_card();
    let cold = |id: u32| u32::from(on_card[id as usize / 64] >> (id % 64) & 1 == 0);
    let routes: Vec<_> = used.iter().enumerate()
        .map(|(row, &expert_id)| ExpertProtocolV2RouteEntry { row_index: row as u32, expert_id, gate_weight: 1.0 }).collect();
    let masks: Vec<u32> = used.iter().map(|&id| cold(id)).collect();
    observer.record_masked_wave(layer, 1, &routes, &masks).unwrap()
}

/// The swaps don't see who computes an expert: with any decode set they get the same use, ask for the same experts and
/// value a swap the same.
#[test]
fn use_counts_and_swaps_do_not_depend_on_the_decode_set() -> Result<()> {
    const MS: u64 = 1_000_000;
    let run = |share: &dyn Fn(usize) -> Option<u64>| -> Result<_> {
        let observer = Arc::new(WaveRouteObserver::new(vec![3, 4], 8)?);
        let mut coord = make_coordinator(1, 2)?.with_observer(Arc::clone(&observer));
        let (mut log, mut routes, mut delta) = (Vec::new(), (0, 0), RouteDeltaBatch::default());
        for step in 0..400usize {
            let now = (step as u64 + 1) * 20 * MS;
            for layer in [3, 4] {
                if let Some(set) = share(step) { coord.set_decode_on_card(layer, &[set])?; }
                // The residents 0 to 3 are used most at first, and later 5 and 6, which come by swaps.
                let used: &[u32] = if step < 150 { &[0, 1, 2, 3, 0, 5] } else { &[5, 6, 5, 1, 6, (step % 8) as u32] };
                record_wave(&observer, &coord, layer, &used[step % 3..]);
            }
            observer.drain_deltas(&mut delta);
            routes = (routes.0 + delta.hot_routes, routes.1 + delta.cold_routes);
            let ticks = coord.tick(now, Some(&delta), |_| Ok(true))?;
            let mut uses = Vec::new();
            for layer in [3, 4] { coord.policy().uses(layer, &mut uses); }
            assert_eq!(uses.len(), 16);
            assert!((0..8).all(|expert| Some(uses[8 + expert]) == coord.policy().expert_score(4, expert)));
            let residents: Vec<_> = coord.master().layers().map(|(_, layer)| layer.resident_bitset[0]).collect();
            log.push((delta.layers.clone(), uses, residents, ticks.swaps_requested, ticks.swaps_committed));
            // Every pull and repack is done one step later.
            let live: Vec<_> = coord.pull_client().unwrap().inner.borrow().tickets.iter()
                .filter(|ticket| !ticket.state.ended()).map(|ticket| ticket.ticket).collect();
            for ticket in live { coord.pull_client().unwrap().set_state(ticket, State::Complete); }
            for ready in coord.repack_mut().ready.values_mut() { *ready = Ok(true); }
        }
        let told = coord.telemetry();
        assert!(told.swaps_committed >= 4 && told.swaps_matured >= 2 && told.swap_hits_gained > 0, "{told:?}");
        Ok((log, (told.swaps_requested, told.swaps_committed, told.swaps_matured, told.swap_hits_gained, told.swap_hits_lost), routes))
    };
    let all = run(&|_| None)?;
    let none = run(&|_| Some(0))?;
    let changing = run(&|step| Some([0b0101_0101, 0, 0b1111_0000, 0b0110_1010][step / 7 % 4]))?;
    for (name, other) in [("none", &none), ("changing", &changing)] {
        for (step, (a, b)) in all.0.iter().zip(&other.0).enumerate() { assert_eq!(a, b, "{name}, step {step}"); }
        assert_eq!(all.1, other.1, "{name}");
        assert!(other.2 .0 < all.2 .0, "{name}: the routes did move, {:?} {:?}", all.2, other.2);
        assert_eq!(all.2 .0 + all.2 .1, other.2 .0 + other.2 .1);
    }
    Ok(())
}

/// Card and Sparks as they are measured on NemoChonk with two cards and four Sparks, about: (fixed, per expert), in us.
const CARD_US: (f64, f64) = (180.0, 6.0);
const SPARKS_US: (f64, f64) = (41.0, 17.0);

fn tell_finish(observer: &WaveRouteObserver, now_ns: u64, wave: finish::DecodeWave, scale: f64) -> u64 {
    let ns = |(fixed, each): (f64, f64), experts: usize| ((fixed + each * experts as f64) * scale * 1e3) as u64;
    let (card_ns, spark_ns) = (ns(CARD_US, wave.card_experts), ns(SPARKS_US, wave.spark_experts));
    let finish = match wave.spark_experts {
        0 => cuteafd_core::expert_balance::Finish::NoSparkRoute { card_ns },
        _ => cuteafd_core::expert_balance::Finish::Both { card_ns, spark_ns },
    };
    let (layer, rows, card_experts, spark_experts) = (wave.layer, wave.rows, wave.card_experts, wave.spark_experts);
    observer.finished(&finish::Finished {
        now_ns, sequence: 0, told: finish::Told::Measured,
        wave: cuteafd_core::expert_balance::Observation { layer, rows, card_experts, spark_experts, finish },
    });
    if wave.spark_experts == 0 { card_ns } else { card_ns.max(spark_ns) }
}

/// The rule at the boundaries of a coordinator, from recorded waves to the published sets.
#[test]
fn the_decode_share_follows_the_load_and_changes_only_at_free_boundaries() -> Result<()> {
    const MS: u64 = 1_000_000;
    const EXPERTS: usize = 128;
    let layers = [3, 5, 8, 13];
    let observer = Arc::new(WaveRouteObserver::new(layers.to_vec(), EXPERTS)?);
    let mut coord = make_coordinator_of(1, 2, &layers, EXPERTS, 64)?.with_observer(Arc::clone(&observer));
    // No swaps here.
    coord.policy_mut().set_decide_every_ns(u64::MAX / 2);
    let mut share = decode_share::DecodeShare::new(&observer)?;
    assert!(observer.finish_times(1).is_err(), "one reader");
    let sets = |coord: &OnlineSwapCoordinator<MockPullClient, MockRepack>| -> Vec<Vec<u64>> {
        coord.master().layers().map(|(_, layer)| layer.decode_on_card().to_vec()).collect()
    };
    // A slot of each layer stays free for swaps.
    let residents: u32 = coord.master().layers().flat_map(|(_, layer)| &layer.resident_bitset).map(|word| word.count_ones()).sum();
    let part = |sets: &[Vec<u64>]| sets.iter().flatten().map(|word| word.count_ones()).sum::<u32>() as f64 / f64::from(residents);
    let (mut now, mut random, mut delta) = (0, 7u64, RouteDeltaBatch::default());
    // One step: every request uses six experts of each layer, residents more often than the others.
    let mut step = |coord: &mut OnlineSwapCoordinator<MockPullClient, MockRepack>, share: &mut decode_share::DecodeShare, free: bool,
        noise: f64| -> Result<(u64, usize)> {
        now += 13 * MS;
        let mut spent = 0;
        for &layer in &layers {
            let used: Vec<u32> = (0..6 * share.requests).map(|_| {
                random = random.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let (at, off) = ((random >> 40) as u32, random >> 33 & 3 == 0);
                at % 64 + if off { 64 } else { 0 }
            }).collect();
            let wave = record_wave(&observer, coord, layer, &used);
            random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
            let scale = 1.0 + noise * ((random >> 40) as f64 / (1u64 << 24) as f64 - 0.5);
            spent += tell_finish(&observer, now, wave, scale);
        }
        observer.drain_deltas(&mut delta);
        let changed = if free { share.step(now, coord)? } else { 0 };
        if free { coord.tick(now, Some(&delta), |_| Ok(true))?; } else { coord.pump_transfers(now, Some(&delta), |_| Ok(true))?; }
        Ok((spent, changed))
    };

    // Warm-up tells nothing: no request count yet.
    assert_eq!(part(&sets(&coord)), 1.0);
    let told_before = route_observer::CACHE_STATS.decode_share().map_or(0, |(.., changed)| changed);
    let mut sets_changed = 0;
    let (mut ended, mut settled) = (Vec::new(), Vec::new());
    for (stretch, requests) in [1, 16, 1, 16, 1].into_iter().enumerate() {
        share.requests = requests;
        let (mut spent, mut parts) = (0, Vec::new());
        for index in 0..900 {
            let before = (sets(&coord), coord.global_epoch());
            // Every fifth boundary lies in a round that holds the map.
            let free = index % 5 != 4;
            let (ns, changed) = step(&mut coord, &mut share, free, 0.3)?;
            let after = sets(&coord);
            let differ = before.0.iter().zip(&after).filter(|(a, b)| a != b).count();
            if stretch >= 2 && index == 0 { assert_eq!(after, settled[stretch - 2], "a load seen before gets its sets back at once"); }
            assert_eq!(coord.master().changed_layers_since(before.1).len(), changed, "only the changed layers are published");
            assert_eq!(differ, changed, "stretch {stretch}, step {index}");
            assert!(free || changed == 0);
            sets_changed += changed;
            for (_, layer) in coord.master().layers() {
                assert!(layer.decode_on_card().iter().zip(&layer.resident_bitset).all(|(set, resident)| set & !resident == 0));
            }
            if index >= 600 { spent += ns; }
            if index >= 600 && index % 100 == 0 { parts.push(part(&after)); }
        }
        ended.push((spent, parts));
        settled.push(sets(&coord));
    }
    println!("{ended:.2?}");
    let last = |stretch: usize| *ended[stretch].1.last().unwrap();
    assert!(last(0) < 0.5 && last(1) > last(0) + 0.1, "1 request leaves more to the Sparks than 16: {ended:?}");
    for stretch in 0..ended.len() {
        let (low, high) = ended[stretch].1.iter().fold((1.0, 0.0), |(low, high), &p| (f64::min(low, p), f64::max(high, p)));
        assert!(high - low < 0.25, "stretch {stretch} swings: {ended:?}");
        if stretch >= 2 { assert!((ended[stretch].0 as f64 / ended[stretch - 2].0 as f64 - 1.0).abs() < 0.03, "{ended:?}"); }
    }
    // Other tests of the process can only add a few.
    let told = route_observer::CACHE_STATS.decode_share().unwrap().2 - told_before;
    assert!(sets_changed > 8 && told >= sets_changed as u64, "{told} of {sets_changed}");
    Ok(())
}

/// The order in which a layer's residents go to the Sparks is that of their use in this layer.
#[test]
fn each_layer_sends_its_own_most_used_experts_first() -> Result<()> {
    const MS: u64 = 1_000_000;
    let observer = Arc::new(WaveRouteObserver::new(vec![3, 4], 64)?);
    let mut coord = make_coordinator_of(1, 2, &[3, 4], 64, 32)?.with_observer(Arc::clone(&observer));
    coord.policy_mut().set_decide_every_ns(u64::MAX / 2);
    let mut share = decode_share::DecodeShare::new(&observer)?;
    share.requests = 1;
    let (mut delta, mut sent_once) = (RouteDeltaBatch::default(), [false; 2]);
    for step in 1..300u64 {
        // Each layer uses eight residents all the time and the others now and then, and one expert of the Sparks.
        for (index, layer) in [3, 4].into_iter().enumerate() {
            let first = 8 * index as u32;
            let used: Vec<u32> = (first..first + 8).chain([(step % 32) as u32, 40]).collect();
            tell_finish(&observer, step * 13 * MS, record_wave(&observer, &coord, layer, &used), 1.0);
        }
        observer.drain_deltas(&mut delta);
        share.step(step * 13 * MS, &mut coord)?;
        coord.tick(step * 13 * MS, Some(&delta), |_| Ok(true))?;
        for (index, layer) in [3, 4].into_iter().enumerate() {
            let state = coord.master().layer(layer).unwrap();
            let (resident, on_card) = (state.resident_bitset[0], state.decode_on_card()[0]);
            let (hot, sent) = (resident & 0xff << (8 * index), resident & !on_card);
            assert!(sent & !hot == 0 || sent & hot == hot, "layer {layer}, step {step}: {sent:#b} of {hot:#b}");
            sent_once[index] |= sent != 0;
        }
    }
    assert_eq!(sent_once, [true; 2]);
    Ok(())
}

#[test]
fn the_stats_show_the_decode_share_only_while_a_rule_runs() {
    let stats = route_observer::CacheStats::new();
    stats.record(4, &[0b0011, 0b0001], false);
    assert!(stats.snapshot().get("decode_share").is_none());
    stats.share(0.75, 0.3, 2);
    stats.share(0.5, 0.25, 3);
    assert_eq!(stats.snapshot()["decode_share"], serde_json::json!({"kept": 0.5, "sparks_last_target": 0.25, "sets_changed": 5}));
    // Every server with partial layers says what its start map follows; here nothing was saved (#1744).
    assert_eq!(stats.snapshot()["start"], serde_json::json!({"from": "none"}));
}

/// The real driver saves what its waves used when it is dropped, without a minute having passed.
#[test]
fn a_dropped_driver_leaves_its_use_for_the_next_start() -> Result<()> {
    use cuteafd_loader_placement::placement::saved_use::{SavedUse, StartOrder};
    let (_fixture_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = Arc::new(fixture.load()?);
    for card in 0..2 { fixture.configure_memory(&library, card, 1 << 30)?; }
    fixture.immediate_copies(&library)?;
    let (snap_dir, usage) = (tempfile::tempdir()?, tempfile::tempdir()?);
    // The layer and the experts of the harness's package.
    let open = || SavedUse::for_test(usage.path(), "org/model", &[2], 4);
    let (mut driver, _bs0, _bs1, _s0, _s1, layer) =
        build_dual_card_live_driver_harness_from(&library, snap_dir.path(), StartOrder::from_saved_for_test(open()))?;
    for step in 1..=5 {
        let route = [0, 1].map(|e| ExpertProtocolV2RouteEntry { row_index: e, expert_id: e, gate_weight: 1.0 });
        let rows = if step > 3 { 1 } else { 2 };
        driver.observer().record_masked_wave(layer, 1, &route[..rows], &[0, 1][..rows]).unwrap();
        driver.tick_at(step * 1_000_000, true)?;
    }
    assert!(!open().path().exists(), "written at a step");
    // The server ends before the next step boundary.
    let route = [0, 1].map(|e| ExpertProtocolV2RouteEntry { row_index: e, expert_id: e, gate_weight: 1.0 });
    for _ in 0..2 { driver.observer().record_masked_wave(layer, 1, &route, &[0, 1]).unwrap(); }
    drop(driver);
    let saved = open();
    let (seen, uses) = saved.layer(layer).expect("nothing saved");
    assert_eq!((seen.round(), uses[0].round(), uses[1].round()), (7.0, 7.0, 5.0));

    // A session so short that no decision came.
    let (driver, _bs0, _bs1, _s0, _s1, layer) =
        build_dual_card_live_driver_harness_from(&library, snap_dir.path(), StartOrder::from_saved_for_test(saved))?;
    driver.observer().record_masked_wave(layer, 1, &route, &[0, 1]).unwrap();
    drop(driver);
    assert_eq!(open().layer(layer).unwrap().0.round(), 8.0);
    Ok(())
}

/// The driver of two cards: without a decode share finish times change nothing; with one both cards get the set, at a
/// boundary, with or without swaps, and not within a round. The prefill set stays, whatever the rule does.
#[test]
fn a_driver_follows_finish_times_only_with_a_decode_share() -> Result<()> {
    const MS: u64 = 1_000_000;
    for (enabled, with_prefill, without_swaps) in [(false, false, false), (true, false, false), (true, true, false), (true, false, true)] {
        let (_fixture_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = Arc::new(fixture.load()?);
        for card in 0..2 { fixture.configure_memory(&library, card, 1 << 30)?; }
        fixture.immediate_copies(&library)?;
        let snap_dir = tempfile::tempdir()?;
        let (mut driver, bs0, bs1, s0, s1, layer) = build_dual_card_live_driver_harness(&library, snap_dir.path())?;
        let mut prefill = with_prefill.then(|| -> Result<_> {
            let mut host = vec![0; bs0.buffer.bytes];
            library.copy_d2h_quiescent(&mut host, bs0.buffer)?;
            let share = PrefillShare::all(&mut host, 8, 1, [(layer, 0, true)])?;
            driver.enable_prefill_share()?;
            for bitsets in [&bs0, &bs1] { bitsets.device.run(|| library.copy_h2d(bitsets.buffer, &host))?; }
            Ok(share)
        }).transpose()?;
        if enabled {
            // Whatever was asked for before, the rule begins with every resident on the card, and then nobody else decides.
            driver.set_decode_on_card(layer, &[0])?;
            driver.take_decode_sets()?;
            assert_eq!(driver.decode_share(), None);
            driver.enable_decode_share()?;
            assert_eq!(driver.decode_share(), Some((1.0, 0)));
            assert!(driver.enable_decode_share().is_err() && driver.set_decode_on_card(layer, &[0]).is_err());
        }
        let observer = driver.observer();
        let mut now = 10 * MS;
        let boundary = |driver: &mut OnlineStepDriver<'_>, now| {
            if without_swaps { driver.take_decode_sets_at(now).map(drop) } else { driver.tick_at(now, true).map(drop) }
        };
        // The card is far later, so the rule wants its only resident on the Sparks.
        let mut waves = |driver: &mut OnlineStepDriver<'_>, count: usize, then: &dyn Fn(&mut OnlineStepDriver<'_>, u64) -> Result<()>| -> Result<()> {
            for _ in 0..count {
                now += 13 * MS;
                let route = [ExpertProtocolV2RouteEntry { row_index: 0, expert_id: 0, gate_weight: 1.0 },
                    ExpertProtocolV2RouteEntry { row_index: 1, expert_id: 1, gate_weight: 1.0 }];
                let mut wave = observer.record_masked_wave(layer, 1, &route, &[0, 1]).unwrap();
                wave.card_experts = 1;
                tell_finish(&observer, now, wave, 1.0);
                then(driver, now)?;
            }
            Ok(())
        };
        let mut on_card = |driver: &mut OnlineStepDriver<'_>| -> Result<[u64; 2]> {
            // SAFETY: both bitset buffers hold the tables, and the streams are drained before anything is dropped.
            unsafe {
                let token = driver.begin_step_multi_with_prefill(&[bs0.buffer.ptr, bs1.buffer.ptr], prefill.as_mut(), &[s0.raw, s1.raw])?;
                driver.end_step_multi(token, &[s0.raw, s1.raw])?;
            }
            for stream in [&s0, &s1] { stream.drain()?; }
            let mut sets = [0; 2];
            for (set, bitsets) in sets.iter_mut().zip([&bs0, &bs1]) {
                let mut host = vec![0u8; bitsets.buffer.bytes];
                bitsets.device.run(|| library.copy_d2h_quiescent(&mut host, bitsets.buffer))?;
                *set = u64::from_le_bytes(host[..8].try_into()?);
                if with_prefill { assert_eq!(host[8..16], 1u64.to_le_bytes(), "the prefill set stays"); }
            }
            Ok(sets)
        };
        waves(&mut driver, 60, &boundary)?;
        assert_eq!(on_card(&mut driver)?, [1, 1], "no request yet, as in warm-up");
        driver.decoding(1);
        driver.begin_spec_round();
        waves(&mut driver, 60, &|driver, now| driver.tick_at(now, true).map(drop))?;
        assert!(driver.take_decode_sets().is_err());
        assert_eq!(on_card(&mut driver)?, [1, 1], "a round holds the map");
        // Nor does the rule decide in between: all its waves were measured with the set of the round.
        assert_eq!(driver.decode_share(), enabled.then_some((1.0, 0)));
        driver.end_spec_round()?;
        // Nor where only the transfers go on.
        waves(&mut driver, 60, &|driver, now| driver.tick_at(now, false).map(drop))?;
        assert_eq!((on_card(&mut driver)?, driver.decode_share()), ([1, 1], enabled.then_some((1.0, 0))));
        waves(&mut driver, 60, &boundary)?;
        assert_eq!(on_card(&mut driver)?, if enabled { [0, 0] } else { [1, 1] });
        // It wants less than the whole expert on the card, so the expert goes.
        assert!(match driver.decode_share() { Some((kept, 1)) => enabled && kept < 1.0, None => !enabled, _ => false }, "{:?}", driver.decode_share());
        // To the Sparks before the rule and back with it, and then its own change.
        assert_eq!(driver.telemetry().decode_shares_committed, if enabled { 3 } else { 0 });
        assert_eq!(driver.resident_experts(layer), Some(vec![0]), "no expert moved");
        driver.drain_repack_shutdown()?;
    }
    Ok(())
}

/// A driver of two cards with a decode share, and the clock of its decode waves.
struct ShareRun<'a> {
    library: &'a Arc<NativeLibrary>,
    driver: OnlineStepDriver<'a>,
    bitsets: [crate::shared::memory::device::Allocation<'a>; 2],
    streams: [crate::shared::memory::device::Stream<'a>; 2],
    layer: usize,
    now: u64,
}

impl<'a> ShareRun<'a> {
    fn start(library: &'a Arc<NativeLibrary>, snap_dir: &std::path::Path) -> Result<Self> {
        let (mut driver, bs0, bs1, s0, s1, layer) = build_dual_card_live_driver_harness(library, snap_dir)?;
        driver.enable_decode_share()?;
        Ok(Self { library, driver, bitsets: [bs0, bs1], streams: [s0, s1], layer, now: 0 })
    }

    /// Decode steps of one request, each with a wave of `resident` and expert 1 of the Sparks, in which the card is far later. The
    /// numbers of experts vary, so that the costs become known.
    fn decode(&mut self, steps: usize, resident: u32) -> Result<()> {
        for step in 0..steps {
            self.now += 13_000_000;
            self.driver.decoding(1);
            let route = [(0, resident), (1, 1)].map(|(row_index, expert_id)| ExpertProtocolV2RouteEntry { row_index, expert_id, gate_weight: 1.0 });
            let observer = self.driver.observer();
            let mut wave = observer.record_masked_wave(self.layer, 1, &route, &[0, 1]).unwrap();
            (wave.card_experts, wave.spark_experts) = (1 + step % 2, 1 + step / 2 % 2);
            tell_finish(&observer, self.now, wave, 1.0);
            self.driver.tick_at(self.now, true)?;
        }
        Ok(())
    }

    /// The decode sets the cards get with the next step.
    fn on_card(&mut self) -> Result<[u64; 2]> {
        let (bases, streams) = (self.bitsets.each_ref().map(|set| set.buffer.ptr), self.streams.each_ref().map(|stream| stream.raw));
        // SAFETY: both bitset buffers hold the tables, and the streams are drained before anything is dropped.
        unsafe {
            let token = self.driver.begin_step_multi(&bases, &streams)?;
            self.driver.end_step_multi(token, &streams)?;
        }
        let mut sets = [0; 2];
        for ((set, bitsets), stream) in sets.iter_mut().zip(&self.bitsets).zip(&self.streams) {
            stream.drain()?;
            let mut host = vec![0u8; bitsets.buffer.bytes];
            bitsets.device.run(|| self.library.copy_d2h_quiescent(&mut host, bitsets.buffer))?;
            *set = u64::from_le_bytes(host[..8].try_into()?);
        }
        Ok(sets)
    }

    /// Everything the rule knows: shares, sets, costs, target and times.
    fn rule(&self) -> String { format!("{:?}", self.driver.decode_share_rule().unwrap()) }
}

/// Prefills without a decode step between them are no running time, however often they land transfers: the share keeps what it
/// learned, and the next decode steps decide as after a pause without landings (#1767).
#[test]
fn landings_after_prefill_leave_the_decode_share_alone() -> Result<()> {
    const LANDINGS: u64 = 60;
    let run = |land: bool| -> Result<(String, [u64; 2])> {
        let (_fixture_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = Arc::new(fixture.load()?);
        for card in 0..2 { fixture.configure_memory(&library, card, 1 << 30)?; }
        fixture.immediate_copies(&library)?;
        let snap_dir = tempfile::tempdir()?;
        let mut run = ShareRun::start(&library, snap_dir.path())?;
        run.decode(120, 0)?;
        let learned = (run.driver.decode_share().unwrap(), run.driver.decode_share_rule().unwrap().target(), run.on_card()?);
        let ((kept, _), target, sets) = learned;
        assert!(kept < 1.0 && sets == [0, 0], "nothing learned: {learned:?}");
        assert!((target - CARD_US.1 / (CARD_US.1 + SPARKS_US.1)).abs() < 1e-3, "the target follows the costs: {target}");
        let rule = run.rule();
        for _ in 0..LANDINGS {
            run.now += 200_000_000;
            if land { run.driver.land_transfers_at(run.now)?; }
        }
        let after = (run.driver.decode_share().unwrap(), run.driver.decode_share_rule().unwrap().target(), run.on_card()?);
        assert_eq!(after, learned, "share, sets changed, target and the sets on the cards");
        assert_eq!(run.rule(), rule, "also the costs and the running time");
        run.decode(1, 0)?;
        assert_eq!((run.driver.decode_share().unwrap(), run.on_card()?), (learned.0, learned.2), "the first decode step after it");
        run.decode(60, 0)?;
        run.driver.drain_repack_shutdown()?;
        Ok((run.rule(), run.on_card()?))
    };
    assert_eq!(run(true)?, run(false)?, "decides on as without landings");
    Ok(())
}

/// A swap that a landing commits changes the decode set by itself: the expert that left is gone from it, and the card computes the
/// newcomer until the share decides on it at a decode step (#1767).
#[test]
fn a_swap_committed_by_a_landing_leaves_a_valid_decode_set() -> Result<()> {
    let (_fixture_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = Arc::new(fixture.load()?);
    for card in 0..2 { fixture.configure_memory(&library, card, 1 << 30)?; }
    fixture.immediate_copies(&library)?;
    for sent in [false, true] {
        let snap_dir = tempfile::tempdir()?;
        let mut run = ShareRun::start(&library, snap_dir.path())?;
        // The expert that leaves is computed by the Sparks or, before the share has decided, by the card.
        run.decode(if sent { 120 } else { 1 }, 0)?;
        assert_eq!((run.on_card()?, run.driver.resident_experts(run.layer)), ([u64::from(!sent); 2], Some(vec![0])));
        // Expert 3 fits into the slot of expert 0. Decode orders it, and only landings follow.
        let hot = [ExpertProtocolV2RouteEntry { row_index: 0, expert_id: 3, gate_weight: 1.0 }];
        for _ in 0..4096 { run.driver.observer().record_masked_wave(run.layer, 1, &hot, &[1]); }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while run.driver.telemetry().swaps_requested == 0 {
            assert!(std::time::Instant::now() < deadline, "no swap ordered: {:?}", run.driver.telemetry());
            run.now += 2_000_000;
            run.driver.tick_at(run.now, true)?;
        }
        assert_eq!(run.driver.telemetry().swaps_committed, 0);
        let (rule, share) = (run.rule(), run.driver.decode_share());
        while run.driver.telemetry().swaps_committed == 0 {
            assert!(std::time::Instant::now() < deadline, "no swap landed: {:?}", run.driver.telemetry());
            run.now += 2_000_000;
            run.driver.land_transfers_at(run.now)?;
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert_eq!(run.driver.resident_experts(run.layer), Some(vec![3]));
        assert_eq!(run.on_card()?, [0b1000; 2], "only the newcomer");
        assert_eq!(run.rule(), rule);

        // The next ordinary tick leaves the newcomer on the card, and with new times the share sends it away too.
        run.now += 2_000_000;
        run.driver.tick_at(run.now, true)?;
        assert_eq!((run.on_card()?, run.driver.decode_share()), ([0b1000; 2], share));
        let placement = run.driver.placement(run.layer).unwrap();
        assert_eq!(run.driver.decode_share_rule().unwrap().decode_on_card(0, &placement), [0b1000], "the share's own set agrees");
        run.decode(120, 3)?;
        assert_eq!((run.on_card()?, run.driver.resident_experts(run.layer)), ([0; 2], Some(vec![3])));
        run.driver.drain_repack_shutdown()?;
    }
    Ok(())
}

/// The map check replays the verification one row at a time before the boundary, and sometimes
/// runs more controls behind it. Neither their request count nor their times describe the load.
#[test]
fn map_lossless_share_tracks_the_verify_group_through_serial_replay() -> Result<()> {
    use cuteafd_core::expert_balance::{Finish, Observation};
    let (_fixture_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = Arc::new(fixture.load()?);
    for card in 0..2 { fixture.configure_memory(&library, card, 1 << 30)?; }
    fixture.immediate_copies(&library)?;
    let snap_dir = tempfile::tempdir()?;
    let (mut driver, _bs0, _bs1, _s0, _s1, layer) = build_dual_card_live_driver_harness(&library, snap_dir.path())?;
    driver.enable_decode_share()?;
    let observer = driver.observer();
    let mut now = 0;
    let mut round = |driver: &mut OnlineStepDriver<'_>, requests: usize| -> Result<()> {
        now += 13_000_000;
        let finish = |rows, card_ns, spark_ns| observer.finished(&finish::Finished {
            now_ns: now, sequence: 0, told: finish::Told::Measured,
            wave: Observation { layer: 0, rows, card_experts: 1, spark_experts: 1, finish: Finish::Both { card_ns, spark_ns } },
        });
        driver.begin_spec_round();
        driver.map_verify(requests);
        driver.decoding(requests);
        // Only the verify waves have the card last. A serial majority would leave everything on the card.
        let route = [ExpertProtocolV2RouteEntry { row_index: 0, expert_id: 0, gate_weight: 1.0 },
            ExpertProtocolV2RouteEntry { row_index: 1, expert_id: 1, gate_weight: 1.0 }];
        observer.record_masked_wave(layer, 1, &route, &[0, 1]);
        finish(requests * 2, 100_000, 10_000);
        for _ in 0..requests {
            driver.decoding(1);
            finish(1, 10_000, 100_000);
        }
        driver.tick_at(now, true)?;
        driver.end_spec_round()?;
        driver.take_decode_sets_at(now)?;
        // Fill the channel with controls after the boundary.
        for _ in 0..4 {
            driver.decoding(1);
            finish(1, 10_000, 100_000);
        }
        Ok(())
    };
    for _ in 0..60 { round(&mut driver, 4)?; }
    let (kept, changed) = driver.decode_share().unwrap();
    assert!(kept < 1.0 && changed > 0, "the rule must learn from verify waves: {kept}, {changed}");
    round(&mut driver, 1)?;
    assert_eq!(driver.decode_share(), Some((1.0, changed + 1)), "a new group starts with every resident");
    round(&mut driver, 4)?;
    assert_eq!(driver.decode_share(), Some((kept, changed + 2)), "four requests recover their set");
    driver.drain_repack_shutdown()?;
    Ok(())
}

/// The driver tells how many decode waves had both finish times, and in how many of them the Sparks were last.
#[test]
fn a_driver_tells_how_often_the_sparks_were_last() -> Result<()> {
    use cuteafd_core::expert_balance::{Finish, Observation};
    let (_fixture_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = Arc::new(fixture.load()?);
    for card in 0..2 { fixture.configure_memory(&library, card, 1 << 30)?; }
    fixture.immediate_copies(&library)?;
    let snap_dir = tempfile::tempdir()?;
    let (mut driver, ..) = build_dual_card_live_driver_harness(&library, snap_dir.path())?;
    let before = driver.telemetry();
    // Far more than other tests of the process add: 30,000 with the Sparks last, 10,000 with the card last, and as many that tell nothing.
    for (count, finish) in [(30_000, Finish::Both { card_ns: 1, spark_ns: 2 }), (10_000, Finish::Both { card_ns: 2, spark_ns: 1 }),
        (40_000, Finish::Missing), (40_000, Finish::NoSparkRoute { card_ns: 1 })] {
        let wave = Observation { layer: 0, rows: 1, card_experts: 1, spark_experts: 1, finish };
        for _ in 0..count { route_observer::CACHE_STATS.finished(&finish::Finished { now_ns: 0, sequence: 0, told: finish::Told::Measured, wave }); }
    }
    let after = driver.telemetry();
    assert!((40_000..45_000).contains(&(after.split_waves - before.split_waves)), "{after:?}");
    assert!((30_000..35_000).contains(&(after.sparks_last - before.sparks_last)), "{after:?}");
    driver.drain_repack_shutdown()?;
    Ok(())
}

/// Host time of the decode share per boundary, from the finish times to the tables for the cards.
#[test]
#[ignore = "dev-tier: prints host times; run with --release --nocapture"]
fn cost_of_the_decode_share() -> Result<()> {
    const MS: u64 = 1_000_000;
    // Layers, experts, residents: about NemoChonk, Ling-3.3-flash 2bpw and GLM-5.4.
    for (count, experts, residents) in [(36, 512, 206), (68, 512, 217), (75, 256, 40)] {
        let layers: Vec<usize> = (3..3 + count).collect();
        let observer = Arc::new(WaveRouteObserver::new(layers.clone(), experts)?);
        let mut coord = make_coordinator_of(1, 2, &layers, experts, residents)?.with_observer(Arc::clone(&observer));
        coord.policy_mut().set_decide_every_ns(u64::MAX / 2);
        let mut share = decode_share::DecodeShare::new(&observer)?;
        let (mut random, mut delta) = (3u64, RouteDeltaBatch::default());
        // By what happened: nothing, layers decided or changed, another number of requests.
        let mut times: [Vec<f64>; 3] = Default::default();
        let mut bytes = vec![0u8; 3 * experts * 4 + experts.div_ceil(64) * 8];
        let mut synced = coord.global_epoch();
        for step in 1..12_000u64 {
            let now = step * 13 * MS;
            let switched = step % 3_000 == 1;
            if switched { share.requests = if step / 3_000 % 2 == 0 { 1 } else { 16 }; }
            for &layer in &layers {
                let used: Vec<u32> = (0..6 * share.requests).map(|_| {
                    random = random.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let at = (random >> 40) as u32 as usize;
                    (if random >> 33 & 3 == 0 { residents + at % (experts - residents) } else { at % residents }) as u32
                }).collect();
                let wave = record_wave(&observer, &coord, layer, &used);
                tell_finish(&observer, now, wave, 1.0 + 0.3 * ((random >> 40) as f64 / (1u64 << 24) as f64 - 0.5));
            }
            observer.drain_deltas(&mut delta);
            let start = std::time::Instant::now();
            let changed = share.step(now, &mut coord)?;
            let decided = start.elapsed();
            // Everything else a tick does is not the share's.
            coord.tick(now, Some(&delta), |_| Ok(true))?;
            let start = std::time::Instant::now();
            for layer in coord.master().changed_layers_since(synced) {
                let state = coord.master().layer(layer).unwrap();
                let (maps, bits) = bytes.split_at_mut(3 * experts * 4);
                state.write_maps_le(maps)?;
                state.write_bitset_le(bits)?;
            }
            synced = coord.global_epoch();
            let us = (decided + start.elapsed()).as_secs_f64() * 1e6;
            if step > 100 { times[if switched { 2 } else { usize::from(changed > 0) }].push(us); }
        }
        for (name, times) in ["no set changed", "sets changed", "other request count"].iter().zip(&mut times) {
            times.sort_by(f64::total_cmp);
            let at = |part: f64| times[((times.len() - 1) as f64 * part) as usize];
            println!("{count} layers, {name}: {} steps, us median {:.1}, p99 {:.1}, most {:.1}", times.len(), at(0.5), at(0.99), at(1.0));
        }
    }
    Ok(())
}

/// `#1750` Review #6124 BLOCKER #1a: `CardStepStreams` multi-stream step fences fan out a
/// strictly device-local publication event from `publish_stream` to every distinct reader stream on
/// the same card, join every reader stream back onto `publish_stream` BEFORE recording the ring
/// slot's authoritative `step_event`, fail closed above `MAX_CARD_READER_STREAMS`, emit ZERO
/// cross-card event waits, and protect retiring bundles while card 1's events are held.
#[test]
fn dual_card_multi_stream_step_fences_fan_out_publish_and_join_readers_without_cross_card_waits(
) -> Result<()> {
    use crate::shared::experts::cache::{CardStepStreams, MAX_CARD_READER_STREAMS};
    use crate::shared::memory::device::{Device, Stream};
    use std::collections::BTreeSet;

    let (_fixture_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.configure_memory(&library, 1, 1 << 30)?;
    fixture.immediate_copies(&library)?;

    struct ReleaseOnDrop<'a>(
        &'a cuteafd_ffi::native_library_lifetime_fixture::Fixture,
        &'a NativeLibrary,
    );
    impl Drop for ReleaseOnDrop<'_> {
        fn drop(&mut self) {
            let _ = self.0.hold_device_events(self.1, 1, false);
        }
    }
    let _release = ReleaseOnDrop(&fixture, &library);

    let snap_dir = tempfile::tempdir()?;
    let (mut driver, bs0, bs1, s0, s1, layer_id) =
        build_dual_card_live_driver_harness(&library, snap_dir.path())?;
    let d0 = Device { library: &library, id: 0 };
    let d1 = Device { library: &library, id: 1 };
    let r0a = Stream::new(d0)?;
    let r0b = Stream::new(d0)?;
    let r1a = Stream::new(d1)?;
    let r1b = Stream::new(d1)?;

    // 1. Overflow > MAX_CARD_READER_STREAMS fails closed on begin_step_multi_streams.
    let too_many_raw: Vec<*mut c_void> = (0..=MAX_CARD_READER_STREAMS)
        .map(|i| (0x10000usize + i * 16) as *mut c_void)
        .collect();
    let bad_cards = [
        CardStepStreams::new(s0.raw, &too_many_raw),
        CardStepStreams::single(s1.raw),
    ];
    let err = unsafe {
        driver.begin_step_multi_streams(&[bs0.buffer.ptr, bs1.buffer.ptr], &bad_cards)
    }
    .unwrap_err();
    assert!(
        err.to_string().contains("MAX_CARD_READER_STREAMS"),
        "expected MAX_CARD_READER_STREAMS error, got: {err:#}"
    );

    // 2. Stage and commit one swap (epoch 0 -> 1) so `begin_step_multi_streams` actually publishes
    //    updated metadata and exercises the full `publish_event` fan-out!
    let _pin = driver.begin_spec_round();
    let obs = driver.observer();
    let routes = vec![ExpertProtocolV2RouteEntry {
        row_index: 0,
        expert_id: 3,
        gate_weight: 1.0,
    }];
    for _ in 0..8 {
        obs.record_masked_wave(layer_id, 1, &routes, &[0b1u32]);
    }
    driver.tick_at(10_000_000, true)?;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut t_ns = 20_000_000u64;
    while driver.ready_commit_count() == 0 {
        assert!(std::time::Instant::now() < deadline, "timed out staging swap");
        std::thread::sleep(std::time::Duration::from_millis(2));
        t_ns += 2_000_000;
        driver.tick_at(t_ns, true)?;
    }

    // Hold GPU 1 events during step 0 (epoch 0) before committing the swap, proving the multi-stream
    // end_step fence protects the retiring bundle until GPU 1 completes.
    fixture.hold_device_events(&library, 1, true)?;
    let r0_readers = [r0a.raw, r0b.raw, s0.raw];
    let r1_readers = [r1a.raw, r1b.raw];
    let cards0 = [
        CardStepStreams::new(s0.raw, &r0_readers),
        CardStepStreams::new(s1.raw, &r1_readers),
    ];
    let tok0 = unsafe {
        driver.begin_step_multi_streams(&[bs0.buffer.ptr, bs1.buffer.ptr], &cards0)?
    };
    assert_eq!(tok0, (SwapEpoch(0), 0));
    // Also verify end_step_multi_streams rejects > MAX_CARD_READER_STREAMS before consuming token.
    let err_end = unsafe { driver.end_step_multi_streams(tok0, &bad_cards) }.unwrap_err();
    assert!(err_end.to_string().contains("MAX_CARD_READER_STREAMS"));
    unsafe { driver.end_step_multi_streams(tok0, &cards0)? };

    driver.end_spec_round()?;
    t_ns += 2_000_000;
    let commit = driver.tick_at(t_ns, true)?;
    assert_eq!(commit.swaps_committed, 1);
    assert_eq!(driver.telemetry().current_epoch, 1);
    assert_eq!(
        driver.telemetry().retiring_bundles,
        1,
        "multi-stream card-1 step fence must keep retiring SlotBundle alive while GPU 1 is held"
    );

    // Release GPU 1 and run step 1 at epoch 1 (changed_layers > 0), inspecting exact stream_events!
    fixture.hold_device_events(&library, 1, false)?;
    t_ns += 2_000_000;
    driver.tick_at(t_ns, true)?;
    assert_eq!(driver.telemetry().retiring_bundles, 0);

    let before_ops = fixture.stream_events(&library)?.len();
    let tok1 = unsafe {
        driver.begin_step_multi_streams(&[bs0.buffer.ptr, bs1.buffer.ptr], &cards0)?
    };
    assert_eq!(tok1.0, SwapEpoch(1));
    let after_begin_ops = fixture.stream_events(&library)?;
    let begin_slice = &after_begin_ops[before_ops..];

    let card0_streams: BTreeSet<usize> =
        [s0.raw as usize, r0a.raw as usize, r0b.raw as usize].into_iter().collect();
    let card1_streams: BTreeSet<usize> =
        [s1.raw as usize, r1a.raw as usize, r1b.raw as usize].into_iter().collect();

    // `begin_step_multi_streams` on changed epoch MUST record one publish_event on s0 and wait on
    // r0a & r0b (NOT s0 itself), and record one publish_event on s1 and wait on r1a & r1b!
    let rec_s0: Vec<_> = begin_slice
        .iter()
        .filter(|op| !op.is_wait && op.stream == s0.raw as usize)
        .collect();
    let rec_s1: Vec<_> = begin_slice
        .iter()
        .filter(|op| !op.is_wait && op.stream == s1.raw as usize)
        .collect();
    assert_eq!(rec_s0.len(), 1, "expected 1 publish_event record on card 0: {begin_slice:?}");
    assert_eq!(rec_s1.len(), 1, "expected 1 publish_event record on card 1: {begin_slice:?}");
    let pub_ev0 = rec_s0[0].event;
    let pub_ev1 = rec_s1[0].event;
    assert_ne!(pub_ev0, pub_ev1);
    let waits0: BTreeSet<usize> = begin_slice
        .iter()
        .filter(|op| op.is_wait && op.event == pub_ev0)
        .map(|op| op.stream)
        .collect();
    let waits1: BTreeSet<usize> = begin_slice
        .iter()
        .filter(|op| op.is_wait && op.event == pub_ev1)
        .map(|op| op.stream)
        .collect();
    assert_eq!(
        waits0,
        BTreeSet::from([r0a.raw as usize, r0b.raw as usize]),
        "card 0 publish_event must fan out ONLY to distinct card-0 reader streams"
    );
    assert_eq!(
        waits1,
        BTreeSet::from([r1a.raw as usize, r1b.raw as usize]),
        "card 1 publish_event must fan out ONLY to distinct card-1 reader streams"
    );

    // Now run `end_step_multi_streams` and inspect reader-join + final step_event ordering!
    let before_end = after_begin_ops.len();
    unsafe { driver.end_step_multi_streams(tok1, &cards0)? };
    let after_end_ops = fixture.stream_events(&library)?;
    let end_slice = &after_end_ops[before_end..];

    // Verify ZERO cross-card events in BOTH begin and end: every event recorded on card 0 is
    // waited ONLY by card-0 streams, and every event recorded on card 1 is waited ONLY by card-1!
    let check_no_cross_card = |ops: &[cuteafd_ffi::native_library_lifetime_fixture::StreamEventOp]| {
        let mut owner_card: BTreeMap<usize, usize> = BTreeMap::new();
        for op in ops {
            let card = if card0_streams.contains(&op.stream) {
                0
            } else if card1_streams.contains(&op.stream) {
                1
            } else {
                panic!("unexpected stream {:#x}", op.stream);
            };
            if !op.is_wait {
                owner_card.insert(op.event, card);
            } else {
                assert_eq!(
                    owner_card.get(&op.event).copied(),
                    Some(card),
                    "cross-card wait detected on event {:#x} by card {card}",
                    op.event
                );
            }
        }
    };
    check_no_cross_card(begin_slice);
    check_no_cross_card(end_slice);

    // On card 0: r0a & r0b each record a distinct join_event, s0 waits on both, then s0 records step_event.
    for (pub_s, readers) in [
        (s0.raw as usize, [r0a.raw as usize, r0b.raw as usize]),
        (s1.raw as usize, [r1a.raw as usize, r1b.raw as usize]),
    ] {
        let mut join_events = Vec::new();
        for reader in readers {
            let rec_pos = end_slice
                .iter()
                .position(|op| !op.is_wait && op.stream == reader)
                .expect("reader must record join_event");
            let ev = end_slice[rec_pos].event;
            join_events.push((rec_pos, ev));
            let wait_pos = end_slice
                .iter()
                .position(|op| op.is_wait && op.stream == pub_s && op.event == ev)
                .expect("publish_stream must wait on reader join_event");
            assert!(wait_pos > rec_pos, "wait must follow record");
        }
        let step_rec_pos = end_slice
            .iter()
            .rposition(|op| !op.is_wait && op.stream == pub_s)
            .expect("publish_stream must record step_event");
        for (_, ev) in &join_events {
            let wait_pos = end_slice
                .iter()
                .position(|op| op.is_wait && op.stream == pub_s && op.event == *ev)
                .unwrap();
            assert!(
                step_rec_pos > wait_pos,
                "publish_stream step_event MUST be recorded AFTER waiting on all reader join_events"
            );
        }
    }

    for s in [&s0, &s1, &r0a, &r0b, &r1a, &r1b] {
        s.drain()?;
    }
    driver.drain_repack_shutdown()?;
    Ok(())
}

/// `#1750` Review #6124: `PartialExpertCache::new_multi_with_landing(..., landing_card = 1, ...)`
/// allocates `hot_plus_shared` on GPU 1, per-card `bitsets`/`rtx_ids`/`cold_masks` on both cards,
/// checks `whole_pinned` against `self.card_count()`, and refuses out-of-range `landing_card`.
#[test]
fn partial_expert_cache_multi_with_landing_places_accumulator_on_card1_and_checks_card_count(
) -> Result<()> {
    use crate::shared::experts::cache::{
        CardStepStreams, Fitq2LayerDeviceTarget, PartialExpertCache,
    };
    use crate::shared::memory::device::{Device, Stream};
    use cuteafd_core::expert_cache::{
        plan_deterministic_startup_fill, ExpertSwapBoundary, SparkPoolMode, StartupFillBudget,
        PRIORITY_TIER_STANDARD,
    };
    use cuteafd_loader_io::formats::fitq2::fixture::{
        generate_custom_checkpoint, FixtureLinearSpec,
    };
    use cuteafd_loader_placement::{
        formats::fitq2::{plan_partial_routed_layer_staging, ExpertTileOrder},
        placement::expert_cache::{
            fitq2_startup_layer_specs, Fitq2PartialCacheAdmission, Fitq2PartialCacheCard,
            Fitq2SplitWorkSizing,
        },
        plan::checkpoint::{CheckpointView, CoreView},
        serving_capacity::WeightArenaLayout,
    };

    let (_fixture_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.configure_memory(&library, 1, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let d0 = Device { library: &library, id: 0 };
    let d1 = Device { library: &library, id: 1 };
    let s0 = Stream::new(d0)?;
    let s1 = Stream::new(d1)?;

    let dir = tempfile::tempdir()?;
    let (hidden, inter, num_experts, layer_id) = (128usize, 256usize, 8usize, 1usize);
    let mut signs = vec![("L1.in.mlp".to_owned(), hidden, 1i64)];
    let mut linears = Vec::new();
    for e in 0..num_experts {
        let down_sign = format!("L1.in.e{e}.down");
        signs.push((down_sign.clone(), inter, 1i64));
        linears.push(FixtureLinearSpec {
            record_name: format!("layers.1.experts.{e}.gate_up"),
            layer: 1,
            role: "expert".into(),
            shape: [inter * 2, hidden],
            code: "fq2".into(),
            sign_in: "L1.in.mlp".into(),
            shard: 0,
        });
        linears.push(FixtureLinearSpec {
            record_name: format!("layers.1.experts.{e}.down"),
            layer: 1,
            role: "expert".into(),
            shape: [hidden, inter],
            code: "fq2".into(),
            sign_in: down_sign,
            shard: 0,
        });
    }
    let sign_refs: Vec<(&str, usize, i64, usize)> =
        signs.iter().map(|(n, len, l)| (n.as_str(), *len, *l, 0)).collect();
    let exacts = [("norm.weight", "BF16", vec![hidden], -1i64, "norm", 0usize)];
    generate_custom_checkpoint(dir.path(), 1, 2, Some(Some(128)), &sign_refs, &linears, &exacts);
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;

    let staging0 = plan_partial_routed_layer_staging(
        &view,
        "layers.1",
        2,
        0,
        false,
        false,
        ExpertTileOrder::InputMajor,
        &[0, 1, 2, 3],
    )?;
    let staging1 = plan_partial_routed_layer_staging(
        &view,
        "layers.1",
        2,
        1,
        false,
        false,
        ExpertTileOrder::InputMajor,
        &[0, 1, 2, 3],
    )?;
    let specs = fitq2_startup_layer_specs(
        &view,
        &[(layer_id, "layers.1".to_owned(), PRIORITY_TIER_STANDARD, false)],
        2,
        0,
    )?;
    use cuteafd_loader_placement::placement::saved_use::SavedUse;
    let usage = tempfile::tempdir()?;
    let open = || SavedUse::for_test(usage.path(), "org/model", &[layer_id, 39], num_experts);
    let mut remote = specs[0].clone();
    remote.layer_id = 39;
    let mut budget = StartupFillBudget {
        boundary: ExpertSwapBoundary::Static,
        cache_bytes: 16 << 20,
        per_layer_local_cap: 4,
        arena_alignment_bytes: 256,
        exec_workspace_bytes: 0,
        decode_lanes: 1,
        split_work_bytes: 0,
    };
    budget.cache_bytes = plan_deterministic_startup_fill(&specs, &budget)?.ledger.total_card_bytes;
    let plan = plan_deterministic_startup_fill(&[specs[0].clone(), remote], &budget)?;
    assert_eq!(plan.layer(layer_id).unwrap().resident_experts, [0, 1, 2, 3]);
    assert_eq!(plan.layer(39).unwrap().resident_count, 0);
    let split = Fitq2SplitWorkSizing::compute(8, hidden, 2, num_experts, 1)?;
    let admission = Fitq2PartialCacheAdmission {
        plan,
        rtx_layers: vec![(layer_id, staging0)],
        partial_layer_ids: vec![layer_id],
        arena_layout: WeightArenaLayout::new("r0", vec![("w".into(), 256)])?,
        card1: Some(Fitq2PartialCacheCard {
            rtx_layers: vec![(layer_id, staging1)],
            arena_layout: WeightArenaLayout::new("r1", vec![("w".into(), 256)])?,
        }),
        spark_pool_mode: SparkPoolMode::Complete,
        workspace_rows: 8,
        card_workspace: [0, 0],
        card_scratch: Vec::new(),
        split,
        online: None,
        saved_use: Some(Arc::new(open())),
        reference_off_onboard_layers: 0,
        reference_off_arena_bytes: 0,
    };

    // Out-of-range landing_card must fail closed.
    assert!(PartialExpertCache::new_multi_with_landing(
        "v41-test",
        &library,
        &[d0, d1],
        2,
        num_experts,
        8,
        &admission,
        &[],
        |_, _| Ok::<Option<Fitq2LayerDeviceTarget>, _>(None),
        vec![Vec::new(), Vec::new()],
    )
    .is_err());

    let mut partial = PartialExpertCache::new_multi_with_landing(
        "v41-test",
        &library,
        &[d0, d1],
        1,
        num_experts,
        8,
        &admission,
        &[],
        |_, _| Ok::<Option<Fitq2LayerDeviceTarget>, _>(None),
        vec![Vec::new(), Vec::new()],
    )?;
    assert_eq!(partial.card_count(), 2);
    assert_eq!(partial.landing_card(), 1);
    assert!(!partial.has_online());
    let observer = partial.observer().expect("one shared counter for the pair");
    assert_eq!(observer.cards(), 2);
    assert!(!observer.is_timed() && observer.for_phase(true).is_none());
    let routes = [1, 7, 7].map(|expert_id| cuteafd_transport::ExpertProtocolV2RouteEntry {
        row_index: 0, expert_id, gate_weight: 1.0,
    });
    assert!(observer.record_masked_wave(layer_id, 3, &routes, &[0b110]).is_none());
    observer.record_remote_wave(39, &routes);
    assert_eq!(observer.totals(), (1, 2, 1), "remote waves do not change masked telemetry");
    assert_eq!(partial.hot_plus_shared().buffer.device_id, 1);
    for card in 0..2 {
        assert_eq!(partial.card_bitsets(card).buffer.device_id, card as i32);
        assert_eq!(partial.card_rtx_ids(card).buffer.device_id, card as i32);
        assert_eq!(partial.card_cold_masks(card).buffer.device_id, card as i32);
    }
    // `whole_pinned` enforces `cards == self.card_count()` (accepts 2, rejects 1).
    let installed = BTreeSet::from([0usize, 1usize]);
    assert!(partial.whole_pinned("v41-test", 1, installed.clone(), None).is_err());
    assert_eq!(
        partial.whole_pinned("v41-test", 2, installed, None)?,
        BTreeSet::from([0usize])
    );
    // Static mode `begin_step_multi_streams` is a clean no-op returning `Ok(None)`.
    let cards = [CardStepStreams::single(s0.raw), CardStepStreams::single(s1.raw)];
    assert!(unsafe { partial.begin_step_multi_streams(&cards)? }.is_none());
    drop(partial);
    let saved = open();
    for layer in [layer_id, 39] {
        let (seen, hits) = saved.layer(layer).expect("both split and remote waves saved");
        assert_eq!(seen.round(), 1.0);
        assert_eq!(hits[1], seen);
        assert_eq!(hits[7], seen);
        assert_eq!(hits[0], 0.0);
    }
    Ok(())
}

/// `#1769` wiring proof on the real two-card `OnlineStepDriver` harness:
/// - In `Mode::Locked`, drains in-flight/ready work while reporting `Locking`, settles to `Locked`
///   with `settled_epoch`, then keeps `map_state_multi` digests, `decode_on_card`,
///   `prefill_on_card`, `epoch`, `committed`, and `writes` strictly identical across the full
///   disturbance script (request-group switches, finish times, 11 s staleness, hot cold-expert
///   misses, `land_transfers_at`, direct `take_decode_sets_at`, and `set_prefill_on_card`), while
///   still counting expert use and dropping finish times so none replay after unlock.
/// - Also verifies direct `driver.set_decode_on_card` (without `DecodeShare`) and dirty-only
///   `PrefillShare` publication are gated while `Locked`.
/// - Counter-check: the exact same disturbance script in `Mode::Run` mutates residency, `epoch`,
///   `decode_on_card`, AND `prefill_on_card`.
#[test]
fn dual_card_driver_locked_freezes_map_share_prefill_with_run_countercheck() -> Result<()> {
    use super::control::{Mode, ReportedMode};
    const MS: u64 = 1_000_000;

    let read_tables = |library: &NativeLibrary,
                       driver: &mut OnlineStepDriver<'_>,
                       bs0: &crate::shared::memory::device::Allocation<'_>,
                       bs1: &crate::shared::memory::device::Allocation<'_>,
                       s0: &crate::shared::memory::device::Stream<'_>,
                       s1: &crate::shared::memory::device::Stream<'_>,
                       prefill: &mut PrefillShare|
     -> Result<(ExpertMapState, [[u64; 2]; 2])> {
        // SAFETY: both bitset buffers cover decode and prefill tables; streams drain immediately.
        unsafe {
            let token = driver.begin_step_multi_with_prefill(
                &[bs0.buffer.ptr, bs1.buffer.ptr],
                Some(prefill),
                &[s0.raw, s1.raw],
            )?;
            driver.end_step_multi(token, &[s0.raw, s1.raw])?;
        }
        for stream in [s0, s1] {
            stream.drain()?;
        }
        let mut tables = [[0u64; 2]; 2];
        for (dst, bitsets) in tables.iter_mut().zip([bs0, bs1]) {
            let mut host = vec![0u8; bitsets.buffer.bytes];
            bitsets
                .device
                .run(|| library.copy_d2h_quiescent(&mut host, bitsets.buffer))?;
            dst[0] = u64::from_le_bytes(host[..8].try_into()?);
            dst[1] = u64::from_le_bytes(host[8..16].try_into()?);
        }
        let map = driver.map_state_multi(&[bs0, bs1], Some(prefill), true)?;
        assert_eq!(map.host, map.card, "both cards must match host map digest");
        Ok((map, tables))
    };

    let run_script = |locked: bool| -> Result<(
        ExpertMapState,
        [[u64; 2]; 2],
        ExpertMapState,
        [[u64; 2]; 2],
        Vec<usize>,
        Vec<usize>,
        Option<(f64, u64)>,
        Option<(f64, u64)>,
        f64,
    )> {
        let (_fixture_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = Arc::new(fixture.load()?);
        for card in 0..2 {
            fixture.configure_memory(&library, card, 1 << 30)?;
        }
        fixture.immediate_copies(&library)?;
        let snap_dir = tempfile::tempdir()?;
        let (mut driver, bs0, bs1, s0, s1, layer) =
            build_dual_card_live_driver_harness(&library, snap_dir.path())?;
        let mut host = vec![0u8; bs0.buffer.bytes];
        library.copy_d2h_quiescent(&mut host, bs0.buffer)?;
        let mut prefill = PrefillShare::all(&mut host, 8, 1, [(layer, 0, true)])?;
        driver.enable_prefill_share()?;
        for bitsets in [&bs0, &bs1] {
            bitsets.device.run(|| library.copy_h2d(bitsets.buffer, &host))?;
        }
        driver.enable_decode_share()?;
        let handle = driver.controller_handle();
        let observer = driver.observer();
        let mut now = 10 * MS;

        if locked {
            // Queue one real swap while a speculative round pins the map, then request Locked
            // while pinned: must defer until unpinned, report Locking while draining, and settle
            // to Locked only once in_flight == 0 && ready_to_commit == 0.
            driver.begin_spec_round();
            let hot = [ExpertProtocolV2RouteEntry {
                row_index: 0,
                expert_id: 3,
                gate_weight: 1.0,
            }];
            for _ in 0..64 {
                observer.record_masked_wave(layer, 1, &hot, &[1]);
            }
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while driver.ready_commit_count() == 0 {
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out preparing ready swap: {:?}",
                    driver.telemetry()
                );
                now += 2 * MS;
                driver.tick_at(now, true)?;
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            handle.set_mode(Mode::Locked);
            driver.tick_at(now, true)?;
            assert_eq!(
                handle.status().reported_mode,
                ReportedMode::Run,
                "Mode::Locked request must wait while round is pinned"
            );
            driver.end_spec_round()?;
            let status_draining = handle.status();
            assert_eq!(status_draining.reported_mode, ReportedMode::Locking);
            assert_eq!(status_draining.settled_epoch, None);
            assert_eq!(status_draining.ready_to_commit, 1);

            // Next tick drains the ready swap and settles Locked with settled_epoch.
            now += 2 * MS;
            driver.tick_at(now, true)?;
            let status_locked = handle.status();
            assert_eq!(status_locked.reported_mode, ReportedMode::Locked);
            assert_eq!(
                status_locked.settled_epoch,
                Some(driver.telemetry().current_epoch)
            );
            assert_eq!(status_locked.in_flight, 0);
            assert_eq!(status_locked.ready_to_commit, 0);
        }

        let (before_map, before_tables) =
            read_tables(&library, &mut driver, &bs0, &bs1, &s0, &s1, &mut prefill)?;
        let before_res = driver.resident_experts(layer).unwrap();
        let before_share = driver.decode_share();
        let before_waves = driver.telemetry().observed_waves;
        let cold_expert = if before_res == [0] { 3u32 } else { 0u32 };
        let res_expert = before_res[0] as u32;

        // Disturbance script: request groups 1 -> 8 -> 16 -> 1 with slow-card finish times,
        // hot misses on the cold expert, 11 s untimed staleness, pinned landing, direct
        // take_decode_sets_at, and set_prefill_on_card.
        for group in [1usize, 8, 16, 1] {
            // 45 * 13 ms = 585 ms > DECIDE_EVERY_NS (500 ms) so each group crosses a decision turn
            // and 4 * 45 = 180 waves > FEWEST_COST_WAVES (50) in Mode::Run.
            for _ in 0..45 {
                now += 13 * MS;
                driver.decoding(group);
                let route = [
                    ExpertProtocolV2RouteEntry {
                        row_index: 0,
                        expert_id: res_expert,
                        gate_weight: 1.0,
                    },
                    ExpertProtocolV2RouteEntry {
                        row_index: 1,
                        expert_id: cold_expert,
                        gate_weight: 1.0,
                    },
                ];
                let mut wave = observer.record_masked_wave(layer, 1, &route, &[0, 1]).unwrap();
                wave.card_experts = 1;
                tell_finish(&observer, now, wave, 1.0);
                driver.tick_at(now, true)?;
            }
            driver.take_decode_sets_at(now)?;
        }
        // 11 s without finish times (triggers 10 s untimed expiry when unlocked).
        now += 11_000 * MS;
        driver.decoding(1);
        driver.tick_at(now, true)?;
        driver.take_decode_sets_at(now)?;

        // Held round + landing + direct take_decode_sets_at + set_prefill_on_card.
        driver.begin_spec_round();
        now += 2 * MS;
        driver.land_transfers_at(now)?;
        driver.end_spec_round()?;
        now += 2 * MS;
        driver.land_transfers_at(now)?;
        driver.take_decode_sets_at(now)?;
        driver.set_prefill_on_card(&mut prefill, layer, &[0])?;

        // Drive extra hot misses on the cold expert so Run definitely completes a swap.
        let hot_cold = [ExpertProtocolV2RouteEntry {
            row_index: 0,
            expert_id: cold_expert,
            gate_weight: 1.0,
        }];
        for _ in 0..256 {
            observer.record_masked_wave(layer, 1, &hot_cold, &[1]);
        }
        if locked {
            for _ in 0..10 {
                now += 10 * MS;
                driver.tick_at(now, true)?;
            }
        } else {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while driver.resident_experts(layer).unwrap() == before_res {
                assert!(
                    std::time::Instant::now() < deadline,
                    "Run counter-check timed out waiting for swap: {:?}",
                    driver.telemetry()
                );
                now += 10 * MS;
                driver.tick_at(now, true)?;
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }

        let (after_map, after_tables) =
            read_tables(&library, &mut driver, &bs0, &bs1, &s0, &s1, &mut prefill)?;
        let after_res = driver.resident_experts(layer).unwrap();
        let after_share = driver.decode_share();
        let target_after = driver.decode_share_rule().unwrap().target();

        if locked {
            assert!(
                driver.telemetry().observed_waves > before_waves,
                "use counting must continue while Locked"
            );
            assert_eq!(handle.status().reported_mode, ReportedMode::Locked);
            assert_eq!(handle.status().settled_epoch, Some(before_map.epoch));

            // Even if PrefillShare::set_wanted is called directly bypassing set_prefill_on_card,
            // begin_step_multi_with_prefill must refuse to publish dirty prefill sets while Locked.
            prefill.set_wanted(layer, &[0])?;
            unsafe {
                let token = driver.begin_step_multi_with_prefill(
                    &[bs0.buffer.ptr, bs1.buffer.ptr],
                    Some(&mut prefill),
                    &[s0.raw, s1.raw],
                )?;
                driver.end_step_multi(token, &[s0.raw, s1.raw])?;
            }
            for stream in [&s0, &s1] {
                stream.drain()?;
            }
            for (c, bitsets) in [&bs0, &bs1].iter().enumerate() {
                let mut check = vec![0u8; bitsets.buffer.bytes];
                bitsets
                    .device
                    .run(|| library.copy_d2h_quiescent(&mut check, bitsets.buffer))?;
                assert_eq!(
                    u64::from_le_bytes(check[8..16].try_into()?),
                    before_tables[c][1],
                    "dirty prefill set leaked onto card {c} while Locked"
                );
            }

            // Unlock with NO new finish times: buffered finish times from Locked must be dropped.
            handle.set_mode(Mode::Run);
            now += 13 * MS;
            driver.tick_at(now, true)?;
            assert_eq!(handle.status().reported_mode, ReportedMode::Run);
            assert_eq!(driver.decode_share(), before_share);
            assert!(
                (driver.decode_share_rule().unwrap().target() - 0.3).abs() < 1e-12,
                "finish times recorded while Locked survived unlock and moved target: {}",
                driver.decode_share_rule().unwrap().target()
            );
        }

        driver.drain_repack_shutdown()?;
        Ok((
            before_map,
            before_tables,
            after_map,
            after_tables,
            before_res,
            after_res,
            before_share,
            after_share,
            target_after,
        ))
    };

    // 1. Locked run: exact invariance across map digests, decode/prefill bitsets, epoch, commits, writes.
    let (lb, lt, la, lat, lrb, lra, lsb, lsa, l_target) = run_script(true)?;
    assert_eq!(la.epoch, lb.epoch, "epoch drifted while Locked");
    assert_eq!(la.host, lb.host, "host map digest drifted while Locked");
    assert_eq!(la.card, lb.card, "card map digest drifted while Locked");
    assert_eq!(lat, lt, "card decode/prefill tables drifted while Locked");
    assert_eq!(la.committed, lb.committed, "swap committed while Locked");
    assert_eq!(la.writes, lb.writes, "new swap write started while Locked");
    assert_eq!((la.in_flight, la.ready), (0, 0));
    assert_eq!(lra, lrb, "residency drifted while Locked");
    assert_eq!(lsa, lsb, "decode share drifted while Locked");
    assert!((l_target - 0.3).abs() < 1e-12, "decode share learned while Locked: {l_target}");

    // 2. Counter-check: exact same disturbance script in Mode::Run mutates residency, epoch, decode, and prefill.
    let (rb, rt, ra, rat, rrb, rra, rsb, rsa, _r_target) = run_script(false)?;
    assert_ne!(ra.epoch, rb.epoch, "Run counter-check must advance epoch");
    assert_ne!(ra.host, rb.host, "Run counter-check must mutate host digest");
    assert_ne!(ra.card, rb.card, "Run counter-check must mutate card digest");
    assert_ne!(rra, rrb, "Run counter-check must swap residents");
    assert_ne!(rsa, rsb, "Run counter-check must mutate decode share");
    assert_ne!(rat[0][0], rt[0][0], "Run counter-check must mutate card 0 decode bitset");
    assert_ne!(rat[1][0], rt[1][0], "Run counter-check must mutate card 1 decode bitset");
    assert_ne!(rat[0][1], rt[0][1], "Run counter-check must mutate card 0 prefill bitset");
    assert_ne!(rat[1][1], rt[1][1], "Run counter-check must mutate card 1 prefill bitset");

    // 3. Direct driver.set_decode_on_card (without DecodeShare) is also gated in Mode::Locked.
    let (_fixture_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = Arc::new(fixture.load()?);
    for card in 0..2 {
        fixture.configure_memory(&library, card, 1 << 30)?;
    }
    fixture.immediate_copies(&library)?;
    let snap_dir = tempfile::tempdir()?;
    let (mut driver, _bs0, _bs1, _s0, _s1, layer) =
        build_dual_card_live_driver_harness(&library, snap_dir.path())?;
    let handle = driver.controller_handle();
    handle.set_mode(Mode::Locked);
    driver.tick_at(10 * MS, true)?;
    assert_eq!(handle.status().reported_mode, ReportedMode::Locked);
    let epoch_locked = driver.telemetry().current_epoch;
    driver.set_decode_on_card(layer, &[0])?;
    driver.take_decode_sets_at(20 * MS)?;
    assert_eq!(driver.telemetry().current_epoch, epoch_locked);
    assert_eq!(driver.telemetry().decode_shares_committed, 0);
    handle.set_mode(Mode::Run);
    driver.tick_at(30 * MS, true)?;
    driver.set_decode_on_card(layer, &[0])?;
    driver.take_decode_sets_at(40 * MS)?;
    assert_eq!(driver.telemetry().current_epoch, epoch_locked + 1);
    assert_eq!(driver.telemetry().decode_shares_committed, 1);
    driver.drain_repack_shutdown()?;
    Ok(())
}

/// `#1769` Review `#6234` `[NIT] 2` + goal-directed swap/install proof on the real two-card
/// `OnlineStepDriver` harness:
/// - Simulates a cross-thread `set_goal` racing between `needs_residents_snapshot(epoch)` and
///   `apply_boundary` (`ControlError::MissingResidentsSnapshot`), proving the driver builds the
///   committed snapshot, retries once without failing, installs `decode_on_card`, confirms
///   `decode_goal_installed`, and settles `Locked`.
/// - Then queues an unmatched goal moving resident 0 -> cold 3 with no hot-miss bias, proving
///   `next_goal_moves` + `projected_residents` drives the real swap, confirms
///   `decode_goal_installed(resulting_epoch)` even when `resulting_epoch == epoch`, and settles
///   `Locked` identically on both cards.
#[test]
fn dual_card_driver_missing_residents_snapshot_retry_and_goal_directed_swap() -> Result<()> {
    use super::control::{Goal, LayerGoal, Mode, ReportedMode};
    const MS: u64 = 1_000_000;

    let (_fixture_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = Arc::new(fixture.load()?);
    for card in 0..2 {
        fixture.configure_memory(&library, card, 1 << 30)?;
    }
    fixture.immediate_copies(&library)?;
    let snap_dir = tempfile::tempdir()?;
    let (mut driver, bs0, bs1, s0, s1, layer) =
        build_dual_card_live_driver_harness(&library, snap_dir.path())?;
    let handle = driver.controller_handle();

    // Part A: matched goal with decode_on_card = {} (forces epoch 0 -> 1 on install), delivered
    // via sync_controller_with_hint(false) to exercise the MissingResidentsSnapshot retry seam.
    let goal_empty_decode = Goal::new(BTreeMap::from([(
        layer,
        LayerGoal::new(BTreeSet::from([0]), Some(BTreeSet::new())),
    )]));
    handle.set_goal(goal_empty_decode, Mode::Locked)?;
    driver.sync_controller_with_hint(false)?;
    let status = handle.status();
    assert_eq!(status.reported_mode, ReportedMode::Locked);
    assert_eq!(status.settled_epoch, Some(1));
    assert_eq!(status.map_epoch, 1);
    assert_eq!(driver.telemetry().decode_shares_committed, 1);
    unsafe {
        let tok = driver.begin_step_multi(&[bs0.buffer.ptr, bs1.buffer.ptr], &[s0.raw, s1.raw])?;
        driver.end_step_multi(tok, &[s0.raw, s1.raw])?;
    }
    for s in [&s0, &s1] {
        s.drain()?;
    }
    for bitsets in [&bs0, &bs1] {
        let mut host = vec![0u8; bitsets.buffer.bytes];
        bitsets
            .device
            .run(|| library.copy_d2h_quiescent(&mut host, bitsets.buffer))?;
        assert_eq!(u64::from_le_bytes(host[..8].try_into()?), 0);
    }

    // Part B: unmatched goal moving resident 0 -> cold 3 with decode_on_card = None (all residents).
    // No hot-miss waves are fed to expert 3, so only controller goal_diff can order the swap.
    let goal_expert_3 = Goal::from_resident_maps(BTreeMap::from([(layer, BTreeSet::from([3]))]));
    handle.set_goal(goal_expert_3, Mode::Locked)?;
    let mut now = 10 * MS;
    driver.tick_at(now, true)?;
    let mid = handle.status();
    assert_eq!(mid.reported_mode, ReportedMode::Locking);
    assert_eq!(mid.settled_epoch, None);
    assert_eq!(mid.goal_remaining_moves, 1);

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while handle.status().reported_mode != ReportedMode::Locked {
        assert!(
            std::time::Instant::now() < deadline,
            "timed out reaching goal: {:?}",
            handle.status()
        );
        now += 10 * MS;
        driver.tick_at(now, true)?;
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let done = handle.status();
    assert_eq!(done.reported_mode, ReportedMode::Locked);
    assert_eq!(done.goal_remaining_moves, 0);
    assert_eq!(done.in_flight, 0);
    assert_eq!(done.ready_to_commit, 0);
    assert_eq!(done.settled_epoch, Some(driver.telemetry().current_epoch));
    assert_eq!(driver.resident_experts(layer), Some(vec![3]));

    // Verify both cards receive resident 3 with decode_on_card = {3} (0b1000).
    unsafe {
        let tok = driver.begin_step_multi(&[bs0.buffer.ptr, bs1.buffer.ptr], &[s0.raw, s1.raw])?;
        driver.end_step_multi(tok, &[s0.raw, s1.raw])?;
    }
    for s in [&s0, &s1] {
        s.drain()?;
    }
    for bitsets in [&bs0, &bs1] {
        let mut host = vec![0u8; bitsets.buffer.bytes];
        bitsets
            .device
            .run(|| library.copy_d2h_quiescent(&mut host, bitsets.buffer))?;
        assert_eq!(u64::from_le_bytes(host[..8].try_into()?), 0b1000);
    }
    let map = driver.map_state_multi(&[&bs0, &bs1], None, true)?;
    assert_eq!(map.host, map.card);
    driver.drain_repack_shutdown()?;
    Ok(())
}
