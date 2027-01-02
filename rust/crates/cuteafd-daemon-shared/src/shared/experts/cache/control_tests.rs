use super::*;
use crate::shared::experts::cache::policy::ExpertCodePair;
use sha2::{Digest, Sha256};
use std::sync::Barrier;
use std::thread;
use std::time::Instant;

fn set_of(items: &[usize]) -> BTreeSet<usize> {
    items.iter().copied().collect()
}

fn two_layer_multi_pool_layout() -> GoalLayout {
    // Layer 0: pool 0 = {0,1,2,3} (quota 2), pool 1 = {4,5,6,7} (quota 1),
    // fixed resident = {8}, ineligible cold = {9}.
    let l0 = LayerLayout::new(
        0,
        10,
        vec![
            Some(0),
            Some(0),
            Some(0),
            Some(0),
            Some(1),
            Some(1),
            Some(1),
            Some(1),
            None,
            None,
        ],
        set_of(&[8]),
        BTreeMap::from([(0, 2), (1, 1)]),
    )
    .unwrap();
    // Layer 1: single uniform pool = {0,1,2,3} (quota 2).
    let l1 = LayerLayout::uniform(1, 4, 2).unwrap();
    GoalLayout::new(BTreeMap::from([(0, l0), (1, l1)]))
}

fn base_residents() -> BTreeMap<usize, BTreeSet<usize>> {
    BTreeMap::from([(0, set_of(&[0, 1, 4, 8])), (1, set_of(&[0, 1]))])
}

fn snap<'a>(
    epoch: u64,
    pinned: bool,
    in_flight: usize,
    ready_to_commit: usize,
    current_residents: &'a BTreeMap<usize, BTreeSet<usize>>,
) -> BoundarySnapshot<'a> {
    BoundarySnapshot {
        epoch,
        pinned,
        in_flight,
        ready_to_commit,
        current_residents: Some(current_residents),
    }
}

fn snap_none(
    epoch: u64,
    pinned: bool,
    in_flight: usize,
    ready_to_commit: usize,
) -> BoundarySnapshot<'static> {
    BoundarySnapshot {
        epoch,
        pinned,
        in_flight,
        ready_to_commit,
        current_residents: None,
    }
}

fn assert_gates(
    ctrl: &Controller,
    new_swaps: bool,
    commits: bool,
    share_decide: bool,
    share_change: bool,
    prefill_change: bool,
    drops_finish: bool,
) {
    assert_eq!(ctrl.allows_new_swaps(), new_swaps, "allows_new_swaps");
    assert_eq!(ctrl.allows_commits(), commits, "allows_commits");
    assert_eq!(
        ctrl.allows_decode_share_decide(),
        share_decide,
        "allows_decode_share_decide"
    );
    assert_eq!(
        ctrl.allows_decode_share_change(),
        share_change,
        "allows_decode_share_change"
    );
    assert_eq!(
        ctrl.allows_prefill_set_change(),
        prefill_change,
        "allows_prefill_set_change"
    );
    assert_eq!(
        ctrl.drops_finish_times(),
        drops_finish,
        "drops_finish_times"
    );
}

#[test]
fn lifecycle_run_hold_locking_locked_run_and_settled_epoch() {
    let layout = two_layer_multi_pool_layout();
    let res = base_residents();
    let mut ctrl = Controller::new(layout, 10);

    let s = ctrl.status();
    assert_eq!(s.requested_mode, Mode::Run);
    assert_eq!(s.reported_mode, ReportedMode::Run);
    assert_eq!(s.settled_epoch, None);
    assert_eq!(s.map_epoch, 10);
    assert_gates(&ctrl, true, true, true, true, true, false);

    // Run without goal keeps settled_epoch None even when quiet.
    let out = ctrl.apply_boundary(snap(10, false, 0, 0, &res)).unwrap();
    assert_eq!(out.status.settled_epoch, None);
    assert_eq!(out.status.reported_mode, ReportedMode::Run);

    // Hold with work in flight: orders nothing, keeps committing, not settled yet.
    ctrl.set_mode(Mode::Hold);
    assert!(ctrl.status().pending_request);
    let out = ctrl.apply_boundary(snap(10, false, 2, 0, &res)).unwrap();
    assert!(out.applied_pending);
    assert_eq!(out.status.requested_mode, Mode::Hold);
    assert_eq!(out.status.reported_mode, ReportedMode::Hold);
    assert_eq!(out.status.settled_epoch, None);
    assert_gates(&ctrl, false, true, true, true, true, false);

    // Hold drains to 0/0 -> settled_epoch set.
    let out = ctrl.apply_boundary(snap(11, false, 0, 0, &res)).unwrap();
    assert_eq!(out.status.settled_epoch, Some(11));

    // Another epoch settles anew.
    let out = ctrl.apply_boundary(snap(12, false, 0, 0, &res)).unwrap();
    assert_eq!((out.status.settled_epoch, out.status.map_epoch), (Some(12), 12));

    // Locked while in_flight > 0 -> reports Locking, freezes share/prefill/finish, commits allowed.
    ctrl.set_mode(Mode::Locked);
    let out = ctrl.apply_boundary(snap(12, false, 1, 0, &res)).unwrap();
    assert_eq!(out.status.requested_mode, Mode::Locked);
    assert_eq!(out.status.reported_mode, ReportedMode::Locking);
    assert_eq!(out.status.settled_epoch, None);
    assert_gates(&ctrl, false, true, false, false, false, true);

    // Locked while in_flight == 0 but ready_to_commit > 0 -> STILL Locking!
    let out = ctrl.apply_boundary(snap(12, false, 0, 1, &res)).unwrap();
    assert_eq!(out.status.reported_mode, ReportedMode::Locking);
    assert_eq!(out.status.settled_epoch, None);
    assert_gates(&ctrl, false, true, false, false, false, true);

    // Locked once both reach 0 -> reports Locked, settled_epoch set, commits disabled.
    let out = ctrl.apply_boundary(snap(13, false, 0, 0, &res)).unwrap();
    assert_eq!(out.status.reported_mode, ReportedMode::Locked);
    assert_eq!(out.status.settled_epoch, Some(13));
    assert_gates(&ctrl, false, false, false, false, false, true);

    // Unexpected non-zero work clears settled_epoch and demotes back to Locking fail-safely.
    ctrl.apply_boundary(snap(13, false, 0, 1, &res)).unwrap();
    assert_eq!(ctrl.status().reported_mode, ReportedMode::Locking);
    assert_eq!(ctrl.status().settled_epoch, None);
    assert!(ctrl.allows_commits());

    // Back to 0/0 -> Locked again.
    let out = ctrl.apply_boundary(snap(13, false, 0, 0, &res)).unwrap();
    assert_eq!(out.status.reported_mode, ReportedMode::Locked);
    assert_eq!(out.status.settled_epoch, Some(13));
    assert_gates(&ctrl, false, false, false, false, false, true);

    // Back to Run -> settled_epoch cleared and all gates open.
    ctrl.set_mode(Mode::Run);
    let out = ctrl.apply_boundary(snap(13, false, 0, 0, &res)).unwrap();
    assert_eq!(out.status.requested_mode, Mode::Run);
    assert_eq!(out.status.reported_mode, ReportedMode::Run);
    assert_eq!(out.status.settled_epoch, None);
    assert_gates(&ctrl, true, true, true, true, true, false);
}

/// Requests nobody waits for any more cost one copy together, and one made during a copy waits for the next.
#[test]
fn a_view_answers_those_who_asked_before_its_copy() {
    let residents = base_residents();
    let mut ctrl = Controller::new(two_layer_multi_pool_layout(), 1);
    let view = |epoch| View { epoch, map: Goal::from_resident_maps(residents.clone()), to_come: residents.clone(),
        policy: AdaptivePerLayerPolicy::new(Default::default(), &[], Default::default()).unwrap() };
    let handle = ctrl.handle();
    for _ in 0..10 { assert!(handle.view(Duration::ZERO).is_none()); }
    let first = ctrl.apply_boundary(snap(1, false, 0, 0, &residents)).unwrap().view_wanted.unwrap();
    std::thread::scope(|scope| {
        let reader = scope.spawn(|| handle.view(Duration::from_secs(60)).unwrap().epoch);
        let deadline = Instant::now() + Duration::from_secs(20);
        let second = loop {
            let wanted = ctrl.apply_boundary(snap(1, false, 0, 0, &residents)).unwrap().view_wanted.unwrap();
            if wanted != first { break wanted; }
            assert!(Instant::now() < deadline, "the reader doesn't ask");
            std::thread::yield_now();
        };
        ctrl.show(first, view(1));
        std::thread::sleep(Duration::from_millis(20));
        ctrl.show(second, view(2));
        assert_eq!(reader.join().unwrap(), 2);
    });
    assert_eq!(ctrl.apply_boundary(snap(1, false, 0, 0, &residents)).unwrap().view_wanted, None);
}

#[test]
fn round_pin_defers_mode_and_goal_transitions_until_unpinned() {
    let layout = two_layer_multi_pool_layout();
    let res = base_residents();
    let goal = Goal::from_resident_maps(BTreeMap::from([
        (0, set_of(&[2, 3, 5, 8])),
        (1, set_of(&[2, 3])),
    ]));
    let mut ctrl = Controller::new(layout, 1);

    // Queue Locked while pinned: must stay in Run with Run gates.
    ctrl.set_mode(Mode::Locked);
    let out = ctrl.apply_boundary(snap(1, true, 0, 0, &res)).unwrap();
    assert!(!out.applied_pending);
    assert!(out.status.pending_request);
    assert_eq!(out.status.requested_mode, Mode::Locked);
    assert_eq!(out.status.reported_mode, ReportedMode::Run);
    assert_gates(&ctrl, true, true, true, true, true, false);

    // Queue goal while still pinned; FIFO applies after Locked -> goal wins with after = Hold.
    ctrl.set_goal(goal.clone(), Mode::Hold).unwrap();
    let out = ctrl.apply_boundary(snap(1, true, 0, 0, &res)).unwrap();
    assert!(!out.applied_pending);
    assert!(!out.status.has_goal);
    assert_gates(&ctrl, true, true, true, true, true, false);

    // Unpin boundary applies both in FIFO order.
    let out = ctrl.apply_boundary(snap(1, false, 0, 0, &res)).unwrap();
    assert!(out.applied_pending);
    assert!(!out.status.pending_request);
    assert_eq!(out.status.requested_mode, Mode::Hold);
    assert_eq!(out.status.reported_mode, ReportedMode::Hold);
    assert!(out.status.has_goal);
    assert_eq!(out.status.goal_remaining_moves, 5);
    assert!(ctrl.allows_new_swaps());

    // Clear goal + request Locked while pinned; stays Hold with active goal until unpinned.
    ctrl.clear_goal();
    ctrl.set_mode(Mode::Locked);
    let out = ctrl.apply_boundary(snap(2, true, 0, 0, &res)).unwrap();
    assert!(!out.applied_pending);
    assert!(out.status.has_goal);
    assert_eq!(out.status.reported_mode, ReportedMode::Hold);

    // Unpin: goal cleared, transitions to Locking (1 in flight), then stays Locking while pinned.
    let out = ctrl.apply_boundary(snap(2, false, 1, 0, &res)).unwrap();
    assert!(out.applied_pending);
    assert!(!out.status.has_goal);
    assert_eq!(out.status.reported_mode, ReportedMode::Locking);

    let out = ctrl.apply_boundary(snap(3, true, 0, 0, &res)).unwrap();
    assert_eq!(out.status.reported_mode, ReportedMode::Locking);
    assert_eq!(out.status.settled_epoch, None);

    let out = ctrl.apply_boundary(snap(3, false, 0, 0, &res)).unwrap();
    assert_eq!(out.status.reported_mode, ReportedMode::Locked);
    assert_eq!(out.status.settled_epoch, Some(3));
}

#[test]
fn goal_and_layout_validation_rejects_all_invalid_inputs() {
    let layout = two_layer_multi_pool_layout();
    let ctrl = Controller::new(layout.clone(), 0);

    // Missing layer.
    let missing = Goal::from_resident_maps(BTreeMap::from([(0, set_of(&[0, 1, 4, 8]))]));
    assert!(matches!(
        ctrl.set_goal(missing, Mode::Locked),
        Err(ControlError::MissingLayer { layer_id: 1 })
    ));

    // Unknown layer.
    let unknown = Goal::from_resident_maps(BTreeMap::from([
        (0, set_of(&[0, 1, 4, 8])),
        (1, set_of(&[0, 1])),
        (9, set_of(&[0])),
    ]));
    assert!(matches!(
        ctrl.set_goal(unknown, Mode::Locked),
        Err(ControlError::UnknownLayer { layer_id: 9 })
    ));

    // Wrong pool slot count (total count preserved: 3 in pool 0, 0 in pool 1!).
    let cross_pool = Goal::from_resident_maps(BTreeMap::from([
        (0, set_of(&[0, 1, 2, 8])),
        (1, set_of(&[0, 1])),
    ]));
    assert!(matches!(
        ctrl.set_goal(cross_pool, Mode::Locked),
        Err(ControlError::PoolQuotaMismatch {
            layer_id: 0,
            pool_id: 0,
            expected: 2,
            actual: 3,
        })
    ));

    // Wrong resident count in uniform layer.
    let too_few = Goal::from_resident_maps(BTreeMap::from([
        (0, set_of(&[0, 1, 4, 8])),
        (1, set_of(&[0])),
    ]));
    assert!(matches!(
        ctrl.set_goal(too_few, Mode::Locked),
        Err(ControlError::PoolQuotaMismatch {
            layer_id: 1,
            pool_id: 0,
            expected: 2,
            actual: 1,
        })
    ));

    // Out-of-range expert ID.
    let oor = Goal::from_resident_maps(BTreeMap::from([
        (0, set_of(&[0, 1, 4, 8])),
        (1, set_of(&[0, 4])),
    ]));
    assert!(matches!(
        ctrl.set_goal(oor, Mode::Locked),
        Err(ControlError::ExpertOutOfRange {
            layer_id: 1,
            expert_id: 4,
            total_experts: 4,
        })
    ));

    // Fixed resident evicted.
    let missing_fixed = Goal::from_resident_maps(BTreeMap::from([
        (0, set_of(&[0, 1, 4])),
        (1, set_of(&[0, 1])),
    ]));
    assert!(matches!(
        ctrl.set_goal(missing_fixed, Mode::Locked),
        Err(ControlError::FixedResidentMissing {
            layer_id: 0,
            expert_id: 8,
        })
    ));

    // Ineligible cold expert made resident.
    let ineligible = Goal::from_resident_maps(BTreeMap::from([
        (0, set_of(&[0, 1, 4, 8, 9])),
        (1, set_of(&[0, 1])),
    ]));
    assert!(matches!(
        ctrl.set_goal(ineligible, Mode::Locked),
        Err(ControlError::IneligibleExpert {
            layer_id: 0,
            expert_id: 9,
        })
    ));

    // Duplicate expert IDs via slice constructor.
    assert!(matches!(
        LayerGoal::from_slices(0, &[0, 1, 1, 4, 8], None),
        Err(ControlError::DuplicateExpert {
            layer_id: 0,
            expert_id: 1,
            field: "resident",
        })
    ));
    assert!(matches!(
        LayerGoal::from_slices(0, &[0, 1, 4, 8], Some(&[0, 0])),
        Err(ControlError::DuplicateExpert {
            layer_id: 0,
            expert_id: 0,
            field: "decode_on_card",
        })
    ));

    // decode_on_card not a subset of resident.
    let bad_decode = Goal::new(BTreeMap::from([
        (
            0,
            LayerGoal::new(set_of(&[0, 1, 4, 8]), Some(set_of(&[0, 2]))),
        ),
        (1, LayerGoal::new(set_of(&[0, 1]), None)),
    ]));
    assert!(matches!(
        ctrl.set_goal(bad_decode, Mode::Locked),
        Err(ControlError::DecodeNotSubsetOfResident {
            layer_id: 0,
            expert_id: 2,
        })
    ));

    // Failed validations must not queue any pending request or alter state.
    let s = ctrl.status();
    assert!(!s.pending_request);
    assert!(!s.has_goal);
    assert_eq!(s.requested_mode, Mode::Run);

    // Invalid LayerLayout cases.
    assert!(LayerLayout::new(0, 0, vec![], BTreeSet::new(), BTreeMap::new()).is_err());
    assert!(LayerLayout::new(
        0,
        2,
        vec![Some(0)],
        BTreeSet::new(),
        BTreeMap::from([(0, 1)])
    )
    .is_err());
    assert!(LayerLayout::new(
        0,
        2,
        vec![Some(0), Some(0)],
        set_of(&[0]),
        BTreeMap::from([(0, 1)])
    )
    .is_err());
    assert!(LayerLayout::new(
        0,
        2,
        vec![Some(0), Some(0)],
        BTreeSet::new(),
        BTreeMap::new()
    )
    .is_err());
    assert!(LayerLayout::new(
        0,
        2,
        vec![Some(0), Some(0)],
        BTreeSet::new(),
        BTreeMap::from([(0, 3)])
    )
    .is_err());

    // GoalLayout::from_policy_specs preserves pool keys and validates duplicates.
    let code_a = ExpertCodePair {
        fc1_marker: 4,
        fc2_marker: 4,
    };
    let code_b = ExpertCodePair {
        fc1_marker: 6,
        fc2_marker: 4,
    };
    let spec = LayerPolicySpec {
        layer_id: 5,
        total_experts: 5,
        expert_pools: vec![
            Some(code_a.uniform()),
            Some(code_a.uniform()),
            Some(code_b.uniform()),
            Some(code_b.uniform()),
            None,
        ],
        initial_resident: vec![0, 2, 4],
    };
    let derived = GoalLayout::from_policy_specs(&[spec.clone()]).unwrap();
    assert_eq!(derived.pool_key(5, 0), Some(code_a.uniform()));
    assert_eq!(derived.pool_key(5, 1), Some(code_b.uniform()));
    assert_eq!(derived.layer(5).unwrap().fixed_residents, set_of(&[4]));
    assert!(GoalLayout::from_policy_specs(&[spec.clone(), spec]).is_err());
}

#[test]
fn goal_diff_exact_most_used_first_no_threshold_and_after_modes() {
    let layout = two_layer_multi_pool_layout();
    let mut cur = base_residents();
    let goal = Goal::new(BTreeMap::from([
        (0, LayerGoal::new(set_of(&[2, 3, 5, 8]), Some(set_of(&[2, 8])))),
        // decode_on_card None -> defaults to all residents {2, 3}.
        (1, LayerGoal::new(set_of(&[2, 3]), None)),
    ]));

    // Zero score everywhere still yields ALL 5 moves (zero threshold, zero throttle).
    let zero_moves = goal_diff(&layout, &cur, &goal, |_, _| 0.0).unwrap();
    assert_eq!(zero_moves.len(), 5);
    assert_eq!(goal_remaining_count(&layout, &cur, &goal).unwrap(), 5);

    // Distinct scores: verify hottest admit first, coldest victim paired first per pool.
    let score = |layer: usize, expert: usize| match (layer, expert) {
        (0, 2) => 5.0,
        (0, 3) => 50.0,
        (0, 0) => 1.0,
        (0, 1) => 10.0,
        (0, 5) => 20.0,
        (0, 4) => 2.0,
        (1, 2) => 15.0,
        (1, 3) => 40.0,
        (1, 0) => 3.0,
        (1, 1) => 0.5,
        _ => 0.0,
    };
    let moves = goal_diff(&layout, &cur, &goal, score).unwrap();
    let summary: Vec<(usize, usize, usize, usize)> = moves
        .iter()
        .map(|m| (m.layer_id, m.pool_id, m.promote_expert, m.evict_expert))
        .collect();
    assert_eq!(
        summary,
        vec![
            (0, 0, 3, 0), // score 50 vs victim 1
            (1, 0, 3, 1), // score 40 vs victim 0.5
            (0, 1, 5, 4), // score 20 vs victim 2
            (1, 0, 2, 0), // score 15 vs victim 3
            (0, 0, 2, 1), // score 5 vs victim 10
        ]
    );

    // Matching goal returns empty diff.
    let matched = Goal::from_resident_maps(cur.clone());
    assert!(goal_diff(&layout, &cur, &matched, score).unwrap().is_empty());

    // Effective decode_on_card defaults to all residents when None, preserves explicit subset.
    assert_eq!(goal.layers[&0].effective_decode_on_card(), &set_of(&[2, 8]));
    assert_eq!(goal.layers[&1].effective_decode_on_card(), &set_of(&[2, 3]));
    assert_eq!(
        goal.layers[&0].decode_on_card_words(0, 10).unwrap(),
        vec![(1u64 << 2) | (1u64 << 8)]
    );
    assert_eq!(
        goal.layers[&1].decode_on_card_words(1, 4).unwrap(),
        vec![(1u64 << 2) | (1u64 << 3)]
    );

    // Controller migration with after = Mode::Locked.
    let mut ctrl = Controller::new(layout.clone(), 100);
    ctrl.set_goal(goal.clone(), Mode::Locked).unwrap();
    let out = ctrl.apply_boundary(snap(100, false, 0, 0, &cur)).unwrap();
    assert_eq!(out.status.reported_mode, ReportedMode::Locking);
    assert_eq!(out.status.goal_remaining_moves, 5);
    assert_eq!(out.status.settled_epoch, None);
    assert!(out.apply_decode_goal.is_none());
    assert!(ctrl.is_moving_to_goal());
    assert_gates(&ctrl, true, true, false, false, false, true);

    // Apply all 5 moves; leave 1 in flight -> still Locking, no decode goal emitted yet.
    for (idx, m) in moves.iter().enumerate() {
        cur.get_mut(&m.layer_id).unwrap().remove(&m.evict_expert);
        cur.get_mut(&m.layer_id).unwrap().insert(m.promote_expert);
        let in_flight = usize::from(idx + 1 == moves.len());
        let out = ctrl
            .apply_boundary(snap(101 + idx as u64, false, in_flight, 0, &cur))
            .unwrap();
        assert_eq!(out.status.reported_mode, ReportedMode::Locking);
        assert_eq!(out.status.settled_epoch, None);
        assert!(out.apply_decode_goal.is_none());
    }
    assert!(!ctrl.is_moving_to_goal());
    assert!(!ctrl.allows_new_swaps());

    // Final transfer finishes -> offers decode_on_card, stays Locking with settled_epoch = None
    // until decode_goal_installed confirms the install.
    let out = ctrl.apply_boundary(snap(106, false, 0, 0, &cur)).unwrap();
    assert_eq!(out.status.reported_mode, ReportedMode::Locking);
    assert_eq!(out.status.settled_epoch, None);
    assert_eq!(
        out.apply_decode_goal,
        Some(BTreeMap::from([(0, set_of(&[2, 8])), (1, set_of(&[2, 3]))]))
    );
    assert_gates(&ctrl, false, true, false, false, false, true);

    // Repeating apply_boundary before confirmation re-offers decode_on_card and stays Locking.
    let out = ctrl.apply_boundary(snap(106, false, 0, 0, &cur)).unwrap();
    assert_eq!(out.status.reported_mode, ReportedMode::Locking);
    assert_eq!(out.status.settled_epoch, None);
    assert_eq!(
        out.apply_decode_goal,
        Some(BTreeMap::from([(0, set_of(&[2, 8])), (1, set_of(&[2, 3]))]))
    );

    // Engine confirms install -> enters Locked immediately with settled_epoch = Some(106).
    ctrl.decode_goal_installed(106);
    assert_eq!(ctrl.status().reported_mode, ReportedMode::Locked);
    assert_eq!(ctrl.status().settled_epoch, Some(106));
    assert_gates(&ctrl, false, false, false, false, false, true);

    // Second boundary after confirmation does not re-emit decode_on_card.
    let out = ctrl.apply_boundary(snap(106, false, 0, 0, &cur)).unwrap();
    assert!(out.apply_decode_goal.is_none());

    // after = Mode::Hold stays unsettled until decode_goal_installed confirms.
    ctrl.set_goal(Goal::from_resident_maps(cur.clone()), Mode::Hold)
        .unwrap();
    let out = ctrl.apply_boundary(snap(107, false, 0, 0, &cur)).unwrap();
    assert_eq!(out.status.reported_mode, ReportedMode::Hold);
    assert!(out.status.has_goal);
    assert_eq!(out.status.settled_epoch, None);
    assert_eq!(
        out.apply_decode_goal,
        Some(BTreeMap::from([
            (0, set_of(&[2, 3, 5, 8])),
            (1, set_of(&[2, 3])),
        ]))
    );
    assert_gates(&ctrl, false, true, true, true, true, false);

    ctrl.decode_goal_installed(107);
    assert_eq!(ctrl.status().reported_mode, ReportedMode::Hold);
    assert_eq!(ctrl.status().settled_epoch, Some(107));
    let out = ctrl.apply_boundary(snap(107, false, 0, 0, &cur)).unwrap();
    assert!(out.apply_decode_goal.is_none());

    // after = Mode::Run keeps the goal active and settled_epoch = None until confirmed.
    ctrl.set_goal(Goal::from_resident_maps(cur.clone()), Mode::Run)
        .unwrap();
    let out = ctrl.apply_boundary(snap(108, false, 0, 0, &cur)).unwrap();
    assert_eq!(out.status.reported_mode, ReportedMode::Run);
    assert!(out.status.has_goal);
    assert_eq!(out.status.settled_epoch, None);
    assert!(out.apply_decode_goal.is_some());
    assert!(!ctrl.allows_new_swaps());

    ctrl.decode_goal_installed(108);
    assert_eq!(ctrl.status().reported_mode, ReportedMode::Run);
    assert!(!ctrl.status().has_goal);
    assert_eq!(ctrl.status().settled_epoch, None);
    assert_gates(&ctrl, true, true, true, true, true, false);
}

#[derive(Default, Clone, Copy)]
struct PlantedFaults {
    bypass_new_swaps: bool,
    bypass_commits: bool,
    bypass_share_decide_tick: bool,
    bypass_share_decide_take: bool,
    bypass_share_change: bool,
    bypass_prefill_change: bool,
    report_locked_while_ready: bool,
    keep_finish_times_while_locked: bool,
}

#[derive(Clone, PartialEq, Eq, Debug)]
struct MapDigest {
    epoch: u64,
    slot_writes: u64,
    card_layers: [BTreeMap<usize, String>; 2],
}

struct TwoCardHarness {
    ctrl: Controller,
    residents: BTreeMap<usize, BTreeSet<usize>>,
    slot_table: [BTreeMap<usize, Vec<i32>>; 2],
    decode_on_card: BTreeMap<usize, BTreeSet<usize>>,
    prefill_on_card: BTreeMap<usize, BTreeSet<usize>>,
    in_flight: Option<(usize, usize, usize)>,
    ready: Option<(usize, usize, usize)>,
    epoch: u64,
    slot_writes: u64,
    pending_decode_change: Option<(usize, BTreeSet<usize>)>,
    pending_finish_times: Vec<u64>,
    applied_finish_times: usize,
    use_counts: BTreeMap<(usize, usize), u64>,
    last_group: usize,
    last_timed_ns: u64,
    faults: PlantedFaults,
}

impl TwoCardHarness {
    fn new(faults: PlantedFaults) -> Self {
        let layout = GoalLayout::new(BTreeMap::from([(0, LayerLayout::uniform(0, 8, 4).unwrap())]));
        let residents = BTreeMap::from([(0, set_of(&[0, 1, 2, 3]))]);
        let slots = vec![0, 1, 2, 3, -1, -1, -1, -1];
        Self {
            ctrl: Controller::new(layout, 5),
            residents,
            slot_table: [
                BTreeMap::from([(0, slots.clone())]),
                BTreeMap::from([(0, slots)]),
            ],
            decode_on_card: BTreeMap::from([(0, set_of(&[0, 1, 2]))]), // learned share
            prefill_on_card: BTreeMap::from([(0, set_of(&[0, 1, 2, 3]))]),
            in_flight: Some((0, 4, 0)),
            ready: Some((0, 5, 1)),
            epoch: 5,
            slot_writes: 2,
            pending_decode_change: None,
            pending_finish_times: Vec::new(),
            applied_finish_times: 0,
            use_counts: BTreeMap::new(),
            last_group: 1,
            last_timed_ns: 0,
            faults,
        }
    }

    fn counts(&self) -> (usize, usize) {
        (
            usize::from(self.in_flight.is_some()),
            usize::from(self.ready.is_some()),
        )
    }

    fn digest(&self) -> MapDigest {
        let card_layers = std::array::from_fn(|card| {
            let mut map = BTreeMap::new();
            let mut h = Sha256::new();
            for &slot in &self.slot_table[card][&0] {
                h.update(slot.to_le_bytes());
            }
            for &e in &self.decode_on_card[&0] {
                h.update((e as u64).to_le_bytes());
            }
            h.update(b"|prefill|");
            for &e in &self.prefill_on_card[&0] {
                h.update((e as u64).to_le_bytes());
            }
            let digest: String = h.finalize()[..8]
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            map.insert(0, digest);
            map
        });
        MapDigest {
            epoch: self.epoch,
            slot_writes: self.slot_writes,
            card_layers,
        }
    }

    fn observe_use(&mut self, layer: usize, expert: usize) {
        *self.use_counts.entry((layer, expert)).or_insert(0) += 1;
    }

    fn commit_ready(&mut self) {
        if !(self.ctrl.allows_commits() || self.faults.bypass_commits) {
            return;
        }
        let Some((layer, promote, evict)) = self.ready.take() else {
            return;
        };
        let res = self.residents.get_mut(&layer).unwrap();
        let slot = self.slot_table[0][&layer][evict];
        res.remove(&evict);
        res.insert(promote);
        for card in 0..2 {
            let table = self.slot_table[card].get_mut(&layer).unwrap();
            table[evict] = -1;
            table[promote] = slot;
        }
        let dec = self.decode_on_card.get_mut(&layer).unwrap();
        if dec.remove(&evict) {
            dec.insert(promote);
        }
        let pre = self.prefill_on_card.get_mut(&layer).unwrap();
        if pre.remove(&evict) {
            pre.insert(promote);
        }
        self.epoch += 1;
    }

    fn apply_decode_change(&mut self, layer: usize, wanted: BTreeSet<usize>) -> bool {
        if !(self.ctrl.allows_decode_share_change() || self.faults.bypass_share_change) {
            return false;
        }
        let res = &self.residents[&layer];
        let next: BTreeSet<usize> = wanted.intersection(res).copied().collect();
        if next != self.decode_on_card[&layer] {
            self.decode_on_card.insert(layer, next);
            self.epoch += 1;
        }
        true
    }

    fn decide_share_tick(&mut self, now_ns: u64, group: usize, finish_ns: Option<u64>) {
        if let Some(t) = finish_ns {
            if self.ctrl.drops_finish_times() && !self.faults.keep_finish_times_while_locked {
                // Drop finish times immediately while Locking/Locked.
            } else {
                self.pending_finish_times.push(t);
            }
        }
        if !(self.ctrl.allows_decode_share_decide() || self.faults.bypass_share_decide_tick) {
            return;
        }
        if group != self.last_group {
            self.last_group = group;
            let trimmed = self.residents[&0].iter().take(2).copied().collect();
            self.pending_decode_change = Some((0, trimmed));
        }
        if !self.pending_finish_times.is_empty() {
            self.applied_finish_times += self.pending_finish_times.len();
            self.pending_finish_times.clear();
            self.last_timed_ns = now_ns;
            let trimmed = self.residents[&0].iter().take(2).copied().collect();
            self.pending_decode_change = Some((0, trimmed));
        }
        // 10 s untimed expiry resets share to all residents.
        if now_ns.saturating_sub(self.last_timed_ns) >= 10_000_000_000 {
            self.pending_decode_change = Some((0, self.residents[&0].clone()));
        }
    }

    fn take_decode_sets(&mut self, now_ns: u64, group: usize) {
        if self.ctrl.allows_decode_share_decide() || self.faults.bypass_share_decide_take {
            if group != self.last_group || now_ns.saturating_sub(self.last_timed_ns) >= 10_000_000_000
            {
                let target = self.residents[&0].iter().take(1).copied().collect();
                self.pending_decode_change = Some((0, target));
            }
        }
        if let Some((layer, wanted)) = self.pending_decode_change.clone() {
            if self.apply_decode_change(layer, wanted) {
                self.pending_decode_change = None;
            }
        }
    }

    fn set_prefill_on_card(&mut self, layer: usize, wanted: BTreeSet<usize>) {
        if !(self.ctrl.allows_prefill_set_change() || self.faults.bypass_prefill_change) {
            return;
        }
        let next: BTreeSet<usize> = wanted.intersection(&self.residents[&layer]).copied().collect();
        if next != self.prefill_on_card[&layer] {
            self.prefill_on_card.insert(layer, next);
            self.epoch += 1;
        }
    }

    fn maybe_order_swap(&mut self, promote: usize, evict: usize) {
        if !(self.ctrl.allows_new_swaps() || self.faults.bypass_new_swaps) {
            return;
        }
        if self.in_flight.is_none() && self.ready.is_none() {
            self.in_flight = Some((0, promote, evict));
            self.slot_writes += 1;
        }
    }

    fn reported_mode(&self) -> ReportedMode {
        let s = self.ctrl.status();
        if self.faults.report_locked_while_ready && s.ready_to_commit > 0 && s.requested_mode == Mode::Locked {
            ReportedMode::Locked
        } else {
            s.reported_mode
        }
    }

    fn run_disturbance_script(&mut self) {
        let mut now_ns = 1_000_000_000u64;
        // Request groups 1 -> 8 -> 16 -> 1, finish times, 11 s staleness, topic shift, direct calls.
        for (group, finish) in [(8, Some(1200)), (16, Some(2400)), (1, None)] {
            now_ns += 500_000_000;
            self.observe_use(0, 6);
            self.decide_share_tick(now_ns, group, finish);
            if self.ready.is_none() {
                self.ready = self.in_flight.take();
            }
            self.commit_ready();
            self.take_decode_sets(now_ns, group);
            self.maybe_order_swap(6, 2);
            let (inf, rdy) = self.counts();
            self.ctrl
                .apply_boundary(snap(self.epoch, false, inf, rdy, &self.residents))
                .unwrap();
        }
        // 11 s without finish times (triggers 10 s expiry when ungated).
        now_ns += 11_000_000_000;
        self.observe_use(0, 7);
        self.decide_share_tick(now_ns, 1, None);
        self.take_decode_sets(now_ns, 1);

        // Held round + landing + direct take_decode_sets + set_prefill_on_card.
        self.ctrl
            .apply_boundary(snap(self.epoch, true, self.counts().0, self.counts().1, &self.residents))
            .unwrap();
        self.commit_ready();
        if self.ctrl.allows_decode_share_change() || self.faults.bypass_share_change {
            self.apply_decode_change(0, set_of(&[0]));
        }
        self.take_decode_sets(now_ns, 8);
        self.set_prefill_on_card(0, set_of(&[0]));
        self.maybe_order_swap(7, 3);
        let (inf, rdy) = self.counts();
        self.ctrl
            .apply_boundary(snap(self.epoch, false, inf, rdy, &self.residents))
            .unwrap();

        // Advance any newly ordered swap through ready -> commit (tests bypass_new_swaps/bypass_commits).
        if let Some(move_spec) = self.in_flight.take() {
            self.ready = Some(move_spec);
        }
        self.commit_ready();
        let (inf, rdy) = self.counts();
        self.ctrl
            .apply_boundary(snap(self.epoch, false, inf, rdy, &self.residents))
            .unwrap();
    }
}

fn check_locked_invariance(faults: PlantedFaults) -> Result<(), String> {
    let mut h = TwoCardHarness::new(faults);
    h.ctrl.set_mode(Mode::Locked);
    // Start with in_flight=1, ready=1: must report Locking before drain.
    let (inf, rdy) = h.counts();
    h.ctrl
        .apply_boundary(snap(h.epoch, false, inf, rdy, &h.residents))
        .unwrap();
    if h.reported_mode() != ReportedMode::Locking {
        return Err("reported Locked while ready/in_flight remained".to_owned());
    }
    // Commit ready move, promote in-flight to ready -> still Locking.
    h.commit_ready();
    h.ready = h.in_flight.take();
    let (inf, rdy) = h.counts();
    h.ctrl
        .apply_boundary(snap(h.epoch, false, inf, rdy, &h.residents))
        .unwrap();
    if h.reported_mode() != ReportedMode::Locking {
        return Err("reported Locked while ready move remained".to_owned());
    }
    // Drain final ready move -> Locked + settled_epoch.
    h.commit_ready();
    let (inf, rdy) = h.counts();
    let out = h
        .ctrl
        .apply_boundary(snap(h.epoch, false, inf, rdy, &h.residents))
        .unwrap();
    if out.status.reported_mode != ReportedMode::Locked || out.status.settled_epoch != Some(h.epoch)
    {
        return Err("failed to enter Locked with settled_epoch".to_owned());
    }

    let baseline = h.digest();
    assert_eq!(baseline.card_layers[0], baseline.card_layers[1]);
    // Plant a ready move after Locked to verify bypass_commits is caught by invariance test.
    if faults.bypass_commits {
        h.ready = Some((0, 7, 3));
    }

    h.run_disturbance_script();
    let after = h.digest();
    if after != baseline {
        return Err(format!(
            "map/share/prefill digest drifted: {baseline:?} vs {after:?}"
        ));
    }
    if h.pending_decode_change.is_some() {
        return Err("decode share decision escaped while locked".to_owned());
    }
    // Use counts must still accumulate while Locked.
    if h.use_counts.get(&(0, 6)).copied().unwrap_or(0) == 0
        || h.use_counts.get(&(0, 7)).copied().unwrap_or(0) == 0
    {
        return Err("use counts did not advance while locked".to_owned());
    }
    // Unlocking must NOT replay finish times collected during Locked.
    h.ctrl.set_mode(Mode::Run);
    h.ctrl
        .apply_boundary(snap(h.epoch, false, h.counts().0, h.counts().1, &h.residents))
        .unwrap();
    h.decide_share_tick(20_000_000_000, 1, None);
    if h.applied_finish_times != 0 {
        return Err("finish times recorded while locked survived unlock".to_owned());
    }
    Ok(())
}

#[test]
fn locked_freezes_two_card_map_share_and_prefill_with_countercheck_and_planted_faults() {
    // 1. Clean locked run preserves two-card digests, epoch, slot_writes, counts use, drops finish times.
    check_locked_invariance(PlantedFaults::default()).unwrap();

    // 2. Counter-check: same script in Run MUST mutate both map/slot_writes AND decode share AND prefill.
    let mut run_h = TwoCardHarness::new(PlantedFaults::default());
    let run_before = run_h.digest();
    let res_before = run_h.residents.clone();
    let dec_before = run_h.decode_on_card.clone();
    let pre_before = run_h.prefill_on_card.clone();
    run_h.run_disturbance_script();
    let run_after = run_h.digest();
    assert_ne!(run_after.card_layers, run_before.card_layers);
    assert_ne!(run_after.epoch, run_before.epoch);
    assert!(run_after.slot_writes > run_before.slot_writes);
    assert_ne!(run_h.residents, res_before, "Run must change resident map");
    assert_ne!(
        run_h.decode_on_card, dec_before,
        "Run must change decode share"
    );
    assert_ne!(
        run_h.prefill_on_card, pre_before,
        "Run must change prefill set"
    );

    // 3. Every single planted fault must turn the check red.
    let cases = [
        (
            "bypass_new_swaps",
            PlantedFaults {
                bypass_new_swaps: true,
                ..Default::default()
            },
        ),
        (
            "bypass_commits",
            PlantedFaults {
                bypass_commits: true,
                ..Default::default()
            },
        ),
        (
            "bypass_share_decide_tick",
            PlantedFaults {
                bypass_share_decide_tick: true,
                ..Default::default()
            },
        ),
        (
            "bypass_share_decide_take",
            PlantedFaults {
                bypass_share_decide_take: true,
                ..Default::default()
            },
        ),
        (
            "bypass_share_change",
            PlantedFaults {
                bypass_share_change: true,
                ..Default::default()
            },
        ),
        (
            "bypass_prefill_change",
            PlantedFaults {
                bypass_prefill_change: true,
                ..Default::default()
            },
        ),
        (
            "report_locked_while_ready",
            PlantedFaults {
                report_locked_while_ready: true,
                ..Default::default()
            },
        ),
        (
            "keep_finish_times_while_locked",
            PlantedFaults {
                keep_finish_times_while_locked: true,
                ..Default::default()
            },
        ),
    ];
    for (name, faults) in cases {
        assert!(
            check_locked_invariance(faults).is_err(),
            "planted fault {name} was NOT caught!"
        );
    }
}

#[test]
fn cross_thread_handle_requests_and_engine_boundaries() {
    let layout = two_layer_multi_pool_layout();
    let res = base_residents();
    let goal = Goal::from_resident_maps(res.clone());
    let mut ctrl = Controller::new(layout, 1);
    let h1 = ctrl.handle();
    let h2 = ctrl.handle();
    let h3 = ctrl.handle();
    let barrier = std::sync::Arc::new(Barrier::new(4));

    let b1 = std::sync::Arc::clone(&barrier);
    let t1 = thread::spawn(move || {
        b1.wait();
        for i in 0..200 {
            match i % 3 {
                0 => h1.set_mode(Mode::Hold),
                1 => h1.set_mode(Mode::Locked),
                _ => h1.set_mode(Mode::Run),
            }
        }
    });

    let b2 = std::sync::Arc::clone(&barrier);
    let t2 = thread::spawn(move || {
        b2.wait();
        for i in 0..200 {
            if i % 2 == 0 {
                h2.set_goal(goal.clone(), Mode::Locked).unwrap();
            } else {
                h2.clear_goal();
            }
        }
    });

    let b3 = std::sync::Arc::clone(&barrier);
    let t3 = thread::spawn(move || {
        b3.wait();
        let mut last_epoch = 0u64;
        for _ in 0..400 {
            let s = h3.status();
            assert!(s.map_epoch >= last_epoch);
            last_epoch = s.map_epoch;
            if s.reported_mode == ReportedMode::Locked {
                assert_eq!(s.in_flight, 0);
                assert_eq!(s.ready_to_commit, 0);
                assert_eq!(s.goal_remaining_moves, 0);
            }
        }
    });

    barrier.wait();
    for step in 1u64..=300 {
        let pinned = step % 2 == 1;
        let in_flight = usize::from(step % 5 == 0);
        let ready = usize::from(step % 7 == 0);
        let out = ctrl
            .apply_boundary(snap(step, pinned, in_flight, ready, &res))
            .unwrap();
        if pinned {
            assert!(!out.applied_pending);
        }
        if out.status.reported_mode == ReportedMode::Locked {
            assert_eq!(in_flight, 0);
            assert_eq!(ready, 0);
        }
    }

    t1.join().unwrap();
    t2.join().unwrap();
    t3.join().unwrap();

    // Final unpinned quiet boundary drains all pending requests cleanly.
    let final_out = ctrl.apply_boundary(snap(301, false, 0, 0, &res)).unwrap();
    assert!(!final_out.status.pending_request);
    assert_eq!(final_out.status.map_epoch, 301);
}

#[test]
fn decode_goal_unconfirmed_never_reports_locked_or_settled_cross_thread() {
    let layout = two_layer_multi_pool_layout();
    let res = base_residents();
    let goal = Goal::new(BTreeMap::from([
        (0, LayerGoal::new(set_of(&[0, 1, 4, 8]), Some(set_of(&[0, 8])))),
        (1, LayerGoal::new(set_of(&[0, 1]), None)),
    ]));
    let expected_decode = BTreeMap::from([(0, set_of(&[0, 8])), (1, set_of(&[0, 1]))]);
    let mut ctrl = Controller::new(layout, 20);
    let reader = ctrl.handle();
    let b_offered = std::sync::Arc::new(Barrier::new(2));
    let b_read = std::sync::Arc::new(Barrier::new(2));
    let b_confirmed = std::sync::Arc::new(Barrier::new(2));

    let bo = std::sync::Arc::clone(&b_offered);
    let br = std::sync::Arc::clone(&b_read);
    let bc = std::sync::Arc::clone(&b_confirmed);
    let t = thread::spawn(move || {
        // Phase 1: after apply_boundary returns Some(...), status must never be Locked or settled.
        bo.wait();
        for _ in 0..32 {
            let s = reader.status();
            assert_eq!(s.reported_mode, ReportedMode::Locking);
            assert_eq!(s.settled_epoch, None);
            assert!(s.has_goal);
            assert_eq!(s.goal_remaining_moves, 0);
        }
        br.wait();
        // Phase 2: after decode_goal_installed(21), status reports Locked on epoch 21.
        bc.wait();
        let s = reader.status();
        assert_eq!(s.reported_mode, ReportedMode::Locked);
        assert_eq!(s.settled_epoch, Some(21));
        assert_eq!(s.map_epoch, 21);
    });

    ctrl.set_goal(goal.clone(), Mode::Locked).unwrap();
    let out1 = ctrl.apply_boundary(snap(20, false, 0, 0, &res)).unwrap();
    assert_eq!(out1.apply_decode_goal.as_ref(), Some(&expected_decode));
    assert_eq!(out1.status.reported_mode, ReportedMode::Locking);
    assert_eq!(out1.status.settled_epoch, None);

    // Repeating apply_boundary (with Some and with None at same epoch) keeps re-offering.
    let out2 = ctrl.apply_boundary(snap(20, false, 0, 0, &res)).unwrap();
    assert_eq!(out2.apply_decode_goal.as_ref(), Some(&expected_decode));
    assert_eq!(out2.status.reported_mode, ReportedMode::Locking);
    assert_eq!(out2.status.settled_epoch, None);

    let out3 = ctrl.apply_boundary(snap_none(20, false, 0, 0)).unwrap();
    assert_eq!(out3.apply_decode_goal.as_ref(), Some(&expected_decode));
    assert_eq!(out3.status.reported_mode, ReportedMode::Locking);
    assert_eq!(out3.status.settled_epoch, None);

    // Let reader thread inspect status across the unconfirmed window.
    b_offered.wait();
    b_read.wait();

    // Confirming while pinned or with work in flight must NOT settle.
    let _ = ctrl.apply_boundary(snap(20, false, 1, 0, &res)).unwrap();
    ctrl.decode_goal_installed(20);
    assert_eq!(ctrl.status().reported_mode, ReportedMode::Locking);
    assert_eq!(ctrl.status().settled_epoch, None);
    let _ = ctrl.apply_boundary(snap(20, true, 0, 0, &res)).unwrap();
    ctrl.decode_goal_installed(20);
    assert_eq!(ctrl.status().reported_mode, ReportedMode::Locking);
    assert_eq!(ctrl.status().settled_epoch, None);

    // Clear pinned and in_flight, re-offer, then confirm with new epoch 21.
    let out4 = ctrl.apply_boundary(snap(20, false, 0, 0, &res)).unwrap();
    assert_eq!(out4.apply_decode_goal.as_ref(), Some(&expected_decode));
    assert_eq!(out4.status.reported_mode, ReportedMode::Locking);
    assert_eq!(out4.status.settled_epoch, None);

    ctrl.decode_goal_installed(21);
    b_confirmed.wait();
    t.join().unwrap();

    // Next boundary at epoch 21 verifies residents once and does not re-offer decode_on_card.
    let out5 = ctrl.apply_boundary(snap(21, false, 0, 0, &res)).unwrap();
    assert!(out5.apply_decode_goal.is_none());
    assert_eq!(out5.status.reported_mode, ReportedMode::Locked);
    assert_eq!(out5.status.settled_epoch, Some(21));

    // Hold goal confirmed at epoch 22 does NOT re-offer when share rules advance epoch to 23.
    ctrl.set_goal(goal.clone(), Mode::Hold).unwrap();
    let out = ctrl.apply_boundary(snap(22, false, 0, 0, &res)).unwrap();
    assert!(out.apply_decode_goal.is_some());
    assert_eq!(out.status.settled_epoch, None);
    ctrl.decode_goal_installed(22);
    assert_eq!(ctrl.status().settled_epoch, Some(22));
    let out = ctrl.apply_boundary(snap(23, false, 0, 0, &res)).unwrap();
    assert!(out.apply_decode_goal.is_none());
    assert_eq!(out.status.reported_mode, ReportedMode::Hold);
    assert_eq!(out.status.settled_epoch, Some(23));

    // Canceling an unconfirmed goal via set_mode, set_goal, and clear_goal works cleanly.
    ctrl.set_goal(goal.clone(), Mode::Locked).unwrap();
    assert!(ctrl.apply_boundary(snap(23, false, 0, 0, &res)).unwrap().apply_decode_goal.is_some());
    ctrl.set_mode(Mode::Hold);
    let out = ctrl.apply_boundary(snap(23, false, 0, 0, &res)).unwrap();
    assert!(out.apply_decode_goal.is_none());
    assert!(!out.status.has_goal);
    assert_eq!(out.status.reported_mode, ReportedMode::Hold);

    ctrl.set_goal(goal.clone(), Mode::Locked).unwrap();
    assert!(ctrl.apply_boundary(snap(23, false, 0, 0, &res)).unwrap().apply_decode_goal.is_some());
    let alt_goal = Goal::from_resident_maps(BTreeMap::from([
        (0, set_of(&[2, 3, 5, 8])),
        (1, set_of(&[2, 3])),
    ]));
    ctrl.set_goal(alt_goal, Mode::Locked).unwrap();
    let out = ctrl.apply_boundary(snap(23, false, 0, 0, &res)).unwrap();
    assert!(out.apply_decode_goal.is_none());
    assert_eq!(out.status.goal_remaining_moves, 5);
    assert_eq!(out.status.reported_mode, ReportedMode::Locking);

    ctrl.set_goal(goal, Mode::Run).unwrap();
    assert!(ctrl.apply_boundary(snap(23, false, 0, 0, &res)).unwrap().apply_decode_goal.is_some());
    ctrl.clear_goal();
    let out = ctrl.apply_boundary(snap(23, false, 0, 0, &res)).unwrap();
    assert!(out.apply_decode_goal.is_none());
    assert!(!out.status.has_goal);
    assert_eq!(out.status.reported_mode, ReportedMode::Run);
}

#[test]
fn next_goal_moves_uses_projected_residents_without_duplicates_or_early_lock() {
    let layout = GoalLayout::new(BTreeMap::from([(0, LayerLayout::uniform(0, 8, 4).unwrap())]));
    let committed = BTreeMap::from([(0, set_of(&[0, 1, 2, 3]))]);
    let goal = Goal::from_resident_maps(BTreeMap::from([(0, set_of(&[0, 1, 4, 5]))]));
    let mut ctrl = Controller::new(layout, 1);

    // (a) Partial and full in-flight goal moves with changing use scores.
    ctrl.set_goal(goal.clone(), Mode::Locked).unwrap();
    let out = ctrl.apply_boundary(snap(1, false, 0, 0, &committed)).unwrap();
    assert_eq!(out.status.goal_remaining_moves, 2);

    let scores_v1 = |_: usize, e: usize| match e {
        5 => 100.0,
        4 => 10.0,
        2 => 1.0,
        3 => 5.0,
        _ => 0.0,
    };
    let initial: Vec<(usize, usize)> = ctrl
        .next_goal_moves(&committed, scores_v1)
        .unwrap()
        .into_iter()
        .map(|m| (m.promote_expert, m.evict_expert))
        .collect();
    assert_eq!(initial, vec![(5, 2), (4, 3)]);

    // Order (5<-2); flip use scores completely and query with projected residents {0,1,3,5}.
    let projected_one = BTreeMap::from([(0, set_of(&[0, 1, 3, 5]))]);
    let scores_v2 = |_: usize, e: usize| match e {
        4 => 100.0,
        5 => 1.0,
        3 => 1.0,
        2 => 100.0,
        _ => 0.0,
    };
    let rem_moves: Vec<(usize, usize)> = ctrl
        .next_goal_moves(&projected_one, scores_v2)
        .unwrap()
        .into_iter()
        .map(|m| (m.promote_expert, m.evict_expert))
        .collect();
    assert_eq!(rem_moves, vec![(4, 3)]);

    // Order (4<-3) too (in_flight=2, committed still {0,1,2,3}): projected matches goal -> empty.
    let projected_both = BTreeMap::from([(0, set_of(&[0, 1, 4, 5]))]);
    assert!(ctrl.next_goal_moves(&projected_both, scores_v1).unwrap().is_empty());
    assert!(ctrl.next_goal_moves(&projected_both, scores_v2).unwrap().is_empty());

    // apply_boundary stays on committed map -> remaining stays 2 and Locked cannot settle.
    let out = ctrl.apply_boundary(snap(1, false, 2, 0, &committed)).unwrap();
    assert_eq!(out.status.goal_remaining_moves, 2);
    assert_eq!(out.status.reported_mode, ReportedMode::Locking);
    assert_eq!(out.status.settled_epoch, None);
    assert!(out.apply_decode_goal.is_none());

    // Commit both moves -> offers decode_on_card, settles on decode_goal_installed.
    let out = ctrl.apply_boundary(snap(3, false, 0, 0, &projected_both)).unwrap();
    assert_eq!(out.status.goal_remaining_moves, 0);
    assert_eq!(out.status.reported_mode, ReportedMode::Locking);
    assert!(out.apply_decode_goal.is_some());
    ctrl.decode_goal_installed(3);
    assert_eq!(ctrl.status().reported_mode, ReportedMode::Locked);
    assert_eq!(ctrl.status().settled_epoch, Some(3));

    // (b) Opposing policy swap (6<-0) is still in flight when goal {0,1,4,5} arrives.
    let projected_with_policy_swap = BTreeMap::from([(0, set_of(&[1, 2, 3, 6]))]);
    ctrl.set_goal(goal, Mode::Locked).unwrap();
    let out = ctrl.apply_boundary(snap(4, false, 1, 0, &committed)).unwrap();
    assert_eq!(out.status.goal_remaining_moves, 2);
    assert_eq!(out.status.reported_mode, ReportedMode::Locking);
    let comp_moves: Vec<(usize, usize)> = ctrl
        .next_goal_moves(&projected_with_policy_swap, |_, e| match e {
            0 => 50.0,
            5 => 40.0,
            4 => 30.0,
            6 => 1.0,
            2 => 2.0,
            3 => 3.0,
            _ => 0.0,
        })
        .unwrap()
        .into_iter()
        .map(|m| (m.promote_expert, m.evict_expert))
        .collect();
    assert_eq!(comp_moves, vec![(0, 6), (5, 2), (4, 3)]);
}

#[test]
fn lazy_residents_snapshot_skips_when_unneeded_and_errors_when_required() {
    let layout = two_layer_multi_pool_layout();
    let res = base_residents();
    let matched_goal = Goal::from_resident_maps(res.clone());
    let unmatched_goal = Goal::from_resident_maps(BTreeMap::from([
        (0, set_of(&[2, 3, 5, 8])),
        (1, set_of(&[2, 3])),
    ]));
    let mut ctrl = Controller::new(layout, 10);

    // Run / Hold / Locked without a goal never require a residents snapshot.
    assert!(ctrl.apply_boundary(snap_none(10, false, 0, 0)).is_ok());
    assert!(ctrl.apply_boundary(snap_none(11, false, 0, 0)).is_ok());

    ctrl.set_mode(Mode::Hold);
    let out = ctrl.apply_boundary(snap_none(11, false, 0, 0)).unwrap();
    assert_eq!(out.status.reported_mode, ReportedMode::Hold);
    assert_eq!(out.status.settled_epoch, Some(11));

    ctrl.set_mode(Mode::Locked);
    let out = ctrl.apply_boundary(snap_none(12, false, 0, 0)).unwrap();
    assert_eq!(out.status.reported_mode, ReportedMode::Locked);
    assert_eq!(out.status.settled_epoch, Some(12));

    // Pending SetGoal requires a snapshot when unpinned (but NOT when pinned).
    ctrl.set_goal(matched_goal.clone(), Mode::Locked).unwrap();
    let out = ctrl.apply_boundary(snap_none(12, true, 0, 0)).unwrap();
    assert!(!out.applied_pending);
    assert!(out.status.pending_request);

    // Missing snapshot fails atomically without dropping the queued SetGoal.
    assert_eq!(
        ctrl.apply_boundary(snap_none(12, false, 0, 0)),
        Err(ControlError::MissingResidentsSnapshot)
    );
    assert!(ctrl.status().pending_request);

    // Retry with Some(&res) succeeds and confirms on epoch 12.
    let out = ctrl.apply_boundary(snap(12, false, 0, 0, &res)).unwrap();
    assert!(out.applied_pending);
    assert!(out.apply_decode_goal.is_some());
    ctrl.decode_goal_installed(12);
    assert_eq!(ctrl.status().reported_mode, ReportedMode::Locked);
    assert_eq!(ctrl.status().settled_epoch, Some(12));

    // Reached goal on the SAME epoch skips snapshot validation/diffing.
    let out = ctrl.apply_boundary(snap_none(12, false, 0, 0)).unwrap();
    assert_eq!(out.status.reported_mode, ReportedMode::Locked);
    assert_eq!(out.status.settled_epoch, Some(12));

    // Epoch change in snapshot forces a residents snapshot again.
    assert_eq!(
        ctrl.apply_boundary(snap_none(13, false, 0, 0)),
        Err(ControlError::MissingResidentsSnapshot)
    );
    let out = ctrl.apply_boundary(snap(13, false, 0, 0, &res)).unwrap();
    assert_eq!(out.status.reported_mode, ReportedMode::Locked);
    assert_eq!(out.status.settled_epoch, Some(13));

    // Active unmatched goal always requires a snapshot, even on the same epoch.
    ctrl.set_goal(unmatched_goal, Mode::Locked).unwrap();
    let out = ctrl.apply_boundary(snap(13, false, 0, 0, &res)).unwrap();
    assert_eq!(out.status.goal_remaining_moves, 5);
    assert_eq!(
        ctrl.apply_boundary(snap_none(13, false, 0, 0)),
        Err(ControlError::MissingResidentsSnapshot)
    );
}

/// Each request rings once, whoever makes it, and a ring is kept for a wait that begins later. A goal that is refused does not ring.
#[test]
fn every_request_rings_and_a_refused_one_does_not() {
    use std::{sync::Arc, time::Duration};
    let wake = Arc::new(tokio::sync::Notify::new());
    let ctrl = Controller::new(GoalLayout::new(BTreeMap::from([(0, LayerLayout::uniform(0, 4, 1).unwrap())])), 0)
        .with_wake(Arc::clone(&wake));
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let rings = || runtime.block_on(async { tokio::time::timeout(Duration::from_millis(5), wake.notified()).await.is_ok() });
    let goal = |set: &[usize]| Goal::from_resident_maps(BTreeMap::from([(0, set_of(set))]));
    let handle = ctrl.handle();
    assert!(!rings());
    handle.set_mode(Mode::Locked);
    assert!(rings() && !rings());
    handle.set_goal(goal(&[2]), Mode::Hold).unwrap();
    assert!(rings() && !rings());
    handle.clear_goal();
    assert!(rings() && !rings());
    ctrl.set_mode(Mode::Run);
    assert!(rings() && !rings());
    handle.set_goal(goal(&[2, 3]), Mode::Hold).unwrap_err();
    assert!(!rings());
}

/// A goal asked for by another thread while the one before it is being installed doesn't change which sets that one leaves alone.
#[test]
fn a_goal_asked_for_during_an_install_comes_after_it() {
    let residents = base_residents();
    let goal = Goal::from_resident_maps(residents.clone());
    let mut ctrl = Controller::new(two_layer_multi_pool_layout(), 1);
    ctrl.set_goal(goal.clone(), Mode::Hold).unwrap();
    ctrl.decode_set_asked(1);
    let out = ctrl.apply_boundary(snap(1, false, 0, 0, &residents)).unwrap();
    ctrl.set_goal(goal, Mode::Hold).unwrap();
    assert!(out.apply_decode_goal.is_some());
    assert_eq!(out.asked_behind_goal, set_of(&[1]));
}
