use super::*;

const GIB: u64 = 1 << 30;
const UNIT: u64 = 4 << 20;

/// Two equal GPUs measured with `free` bytes each, `layers` MoE layers of
/// 1 GiB (+256 MiB staging), 4 MiB per pool unit of 256 tokens over all
/// layers (2M tokens: 8192 units, 32 GiB).
fn request(gpus: usize, free: u64, layers: usize, sparks: usize, onboard: Onboard) -> PlacementRequest {
    PlacementRequest {
        resident_weight_limit: None,
        attention_placement: None,
        context_buffers: ContextBuffers::default(),
        layers_first_gpu: 0,
        inventory: Inventory {
            gpus: vec![GpuBudget { capacity_bytes: 96 * GIB, reserve_bytes: 0,
                baseline: Baseline::Measured { free_bytes: free } }; gpus],
            spark_ranks: sparks, peer_access: gpus == 2 },
        pool: prepare_pool(crate::plan::testing::pool_facts(&vec![96 * GIB; gpus], 131_072, None, 256, &vec![UNIT; gpus])).unwrap(),
        layers: (0..layers).map(|_| LayerDemand { kind: AttentionClass::Csa, weights: ModeBytes::default(),
            kv_unit: ModeBytes::default().into(), colocate: None,
            fixed_bytes: ModeBytes::default(), extra: Vec::new(), context_indexer: false,
            experts: Some(ExpertCost { whole: Bytes2 { resident: GIB, staging: GIB / 4 }, half: [Bytes2::default(); 2], tp2: false, whole_supported: true, spark_ok: true }),
            modes: vec![LayerMode::HeadSplit, LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner }] }).collect(),
        pool_bounded: Vec::new(),
        pool_overhead: vec![UNIT; gpus],
        fixed: Vec::new(),
        startup: Vec::new(),
        movables: Vec::new(),
        expert_workspace: GIB / 4,
        tp2_workspace: [0; 2],
        onboard,
        minimum_expert_layers: 0,
        expert_gpus: gpus,
        policy: LayerPolicy { default: vec![LayerMode::HeadSplit], by_kind: Vec::new(), ..LayerPolicy::default() },
        hops: HopSpec { storage: HopStorage::ReceiveSlots, row_bytes: 0, rows: 0, lanes: 0, entry_gpu: 0, head_gpu: 0,
            terminal: if gpus == 2 { TerminalHome::Replicated } else { TerminalHome::AttentionOwner } },
        executor: V4_HEADS,
    }
}

/// V4 as `deepseek_v4::request` builds it without the C4 context programs: heads or GPU0 only.
const V4_HEADS: ExecutorModes = ExecutorModes { modes: &[LayerMode::HeadSplit, LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner }],
    attention: AttentionPlacement::Heads, ..families::DEEPSEEK_V4 };

#[test]
fn unsupported_native_format_stops_tp1_and_tp2_prefixes() {
    for gpus in [1, 2] {
        for tp2 in [false, true] {
            if tp2 && gpus == 1 { continue; }
            let mut req = request(gpus, 64 * GIB, 4, 4, Onboard::Auto);
            for (layer, demand) in req.layers.iter_mut().enumerate() {
                let cost = demand.experts.as_mut().unwrap();
                cost.half = [Bytes2 { resident: GIB / 2, staging: 0 }; 2];
                cost.tp2 = tp2 && layer < 2;
                cost.whole_supported = layer < 2;
            }
            let placed = solve(&req).unwrap();
            assert_eq!(placed.onboard_layers, 2);
            assert!(placed.layers[2..].iter().all(|layer| layer.experts == ExpertHome::Spark));
            req.onboard = Onboard::Layers(3);
            assert!(solve(&req).is_err());
        }
    }
}

#[test]
fn resident_weight_cap_counts_loaded_facts_independently_of_allocation_and_category() {
    cuteafd_core::memory_policy::MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
        let mut req = request(1, 64 * GIB, 0, 4, Onboard::Auto);
        req.resident_weight_limit = Some(ResidentWeights(10 * GIB));
        req.fixed.push(Demand::new(0, Category::Workspace, "already loaded checkpoint", 0, Basis::Exact)
            .with_resident_weights(ResidentWeights(10 * GIB)));
        req.fixed.push(Demand::new(0, Category::Weights, "runtime allocation, not a weight fact", GIB, Basis::Exact));
        let placed = solve(&req).unwrap();
        assert_eq!(placed.pool_tokens, 2 << 20);
        assert!(placed.items[0].iter().all(|item| item.bytes > 0));
        assert!(placed.items[0].iter().all(|item| item.group != "already loaded checkpoint"));
        assert!(placed.items[0].iter().any(|item|
            item.group == "runtime allocation, not a weight fact" && item.bytes == GIB));
        req.fixed.push(Demand::new(0, Category::Drafter, "loaded draft weight", 0, Basis::Exact)
            .with_resident_weights(ResidentWeights(1)));
        assert_eq!(solve(&req), Err(PlacementError::ResidentWeightLimit {
            gpu: 0, required: 10 * GIB + 1, limit: 10 * GIB,
        }));
        assert_eq!(solve_frozen(&req, &placed), Err(PlacementError::ResidentWeightLimit {
            gpu: 0, required: 10 * GIB + 1, limit: 10 * GIB,
        }));
    });
}

#[test]
fn resident_weight_cap_stops_optional_experts_without_shrinking_pool() {
    cuteafd_core::memory_policy::MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
        let mut req = request(1, 64 * GIB, 10, 4, Onboard::Auto);
        req.fixed.push(Demand::new(0, Category::Weights, "target weights", 2 * GIB, Basis::Exact)
            .with_resident_weights(ResidentWeights(2 * GIB)));
        req.movables.push(Movable { id: MovableId::Drafter, allowed: vec![0], expert_arena: false,
            conditional: vec![], parts: vec![MovablePart::new(
                Bytes2 { resident: 5 * GIB, staging: 0 }, ResidentWeights(3 * GIB))] });
        req.expert_workspace = 2 * GIB;
        for layer in &mut req.layers { layer.experts.as_mut().unwrap().whole.staging = GIB; }
        let uncapped = solve(&req).unwrap();
        req.resident_weight_limit = Some(ResidentWeights(7 * GIB));
        let capped = solve(&req).unwrap();
        assert_eq!(capped.pool_tokens, uncapped.pool_tokens);
        assert_eq!(capped.onboard_layers, 2);
        assert!(uncapped.onboard_layers > capped.onboard_layers);
        req.minimum_expert_layers = 3;
        assert_eq!(solve(&req), Err(PlacementError::ResidentWeightLimit {
            gpu: 0, required: 8 * GIB, limit: 7 * GIB,
        }));
        req.minimum_expert_layers = 0;
        req.onboard = Onboard::Layers(3);
        assert!(matches!(solve(&req), Err(PlacementError::ResidentWeightLimit { .. })));
        req.onboard = Onboard::Auto;
        req.inventory.spark_ranks = 0;
        assert!(matches!(solve(&req), Err(PlacementError::ResidentWeightLimit { .. })));
    });
}

#[test]
fn resident_weight_cap_filters_ordinary_movable_homes_before_choice() {
    let mut req = request(2, 64 * GIB, 0, 4, Onboard::Auto);
    req.inventory.gpus[1].baseline = Baseline::Measured { free_bytes: 60 * GIB };
    req.resident_weight_limit = Some(ResidentWeights(10 * GIB));
    req.fixed.push(Demand::new(0, Category::Weights, "loaded target", 0, Basis::Exact)
        .with_resident_weights(ResidentWeights(9 * GIB)));
    req.movables.push(Movable { id: MovableId::Drafter, allowed: vec![0, 1], expert_arena: false,
        conditional: vec![], parts: vec![MovablePart::new(
            Bytes2 { resident: 4 * GIB, staging: 0 }, ResidentWeights(2 * GIB))] });
    assert_eq!(solve(&req).unwrap().movables, [(MovableId::Drafter, 1)]);
    req.fixed.push(Demand::new(1, Category::Weights, "second loaded target", 0, Basis::Exact)
        .with_resident_weights(ResidentWeights(9 * GIB)));
    assert!(matches!(solve(&req), Err(PlacementError::ResidentWeightLimit { .. })));
}

#[test]
fn resident_weight_cap_checks_conditional_peer_facts_and_preserves_rehoming() {
    let mut req = request(2, 64 * GIB, 0, 4, Onboard::Auto);
    req.resident_weight_limit = Some(ResidentWeights(10 * GIB));
    req.fixed.push(Demand::new(0, Category::Weights, "loaded target", 0, Basis::Exact)
        .with_resident_weights(ResidentWeights(9 * GIB)));
    let owner = Demand::new(0, Category::Drafter, "draft weight", GIB, Basis::Exact)
        .with_resident_weights(ResidentWeights(GIB));
    assert_eq!(owner.clone().on(1).resident_weights, ResidentWeights(GIB));
    let peer = Demand::new(0, Category::Drafter, "peer checkpoint operand", 0, Basis::Exact)
        .with_resident_weights(ResidentWeights(2 * GIB));
    let mut draft = draft::DrafterDemand::itemized(vec![owner], 0);
    draft.bridge = Some(vec![peer]);
    req.movables.push(draft.movable(2).unwrap());
    assert_eq!(solve(&req).unwrap().movables, [(MovableId::Drafter, 0)]);
    req.movables[0].allowed = vec![1];
    assert_eq!(solve(&req), Err(PlacementError::ResidentWeightLimit {
        gpu: 0, required: 11 * GIB, limit: 10 * GIB,
    }));
}

#[test]
fn resident_weight_cap_adds_tp1_draft_and_actual_tp2_rank_halves() {
    cuteafd_core::memory_policy::MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
        let mut req = tp2_request([64 * GIB; 2], Onboard::Auto);
        req.layers.truncate(6);
        req.resident_weight_limit = Some(ResidentWeights(10 * GIB));
        req.fixed.push(Demand::new(0, Category::Weights, "rank zero target", 0, Basis::Exact)
            .with_resident_weights(ResidentWeights(8 * GIB)));
        req.fixed.push(Demand::new(1, Category::Weights, "rank one target", 0, Basis::Exact)
            .with_resident_weights(ResidentWeights(7 * GIB)));
        req.movables.push(Movable { id: MovableId::DsparkExperts, allowed: vec![0], expert_arena: true,
            conditional: vec![], parts: vec![MovablePart::new(
                Bytes2 { resident: GIB, staging: 2 * GIB }, ResidentWeights(GIB))] });
        for layer in &mut req.layers {
            layer.experts.as_mut().unwrap().half = [
                Bytes2 { resident: GIB / 2, staging: GIB },
                Bytes2 { resident: 3 * GIB / 2, staging: GIB },
            ];
        }
        let placed = solve(&req).unwrap();
        assert_eq!(placed.onboard_layers, 2);
        assert_eq!(placed.pool_tokens, 2 << 20);
        assert_eq!(placed.tp2.unwrap().layers, 2);
        req.onboard = Onboard::Layers(3);
        assert!(matches!(solve(&req), Err(PlacementError::ResidentWeightLimit { .. })));
    });
}

#[test]
fn resident_weight_cap_preserves_accepted_layout_and_reports_overflow() {
    let req = tp2_request([44 * GIB; 2], Onboard::Auto);
    let original = solve(&req).unwrap();
    let mut capped = req;
    capped.resident_weight_limit = Some(ResidentWeights::DEFAULT_LIMIT);
    assert_eq!(solve(&capped).unwrap(), original);
    let mut req = request(1, 64 * GIB, 0, 4, Onboard::Auto);
    for bytes in [u64::MAX, 1] {
        req.fixed.push(Demand::new(0, Category::Drafter, "loaded weight", 0, Basis::Exact)
            .with_resident_weights(ResidentWeights(bytes)));
    }
    assert_eq!(solve(&req), Err(PlacementError::Overflow("resident weights")));
}

#[test]
fn v4_defaults_to_pool_first() {
    assert_eq!(families::deepseek_v4::default_onboard(), Onboard::Auto);
}

#[test]
fn pool_precedes_contiguous_layers_on_both_gpus() {
    cuteafd_core::memory_policy::MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
        // 2M tokens = 8192 units x 4 MiB = 32 GiB per GPU.
        let placement = solve(&request(2, 44 * GIB, 60, 4, Onboard::Auto)).unwrap();
        assert_eq!(placement.pool_tokens, 2 << 20);
        // 12 GiB left: 0.25 workspace + n GiB + 0.25 staging <= 12 -> 11 layers per GPU.
        assert_eq!(placement.expert_ranges.iter().map(|r| (r.first, r.layers)).collect::<Vec<_>>(), [(0, 11), (11, 11)]);
        assert_eq!(placement.onboard_layers, 22);
        assert!(placement.layers.iter().all(|l| l.mode == LayerMode::HeadSplit));
        assert_eq!(placement.layers[11].experts, ExpertHome::RtxWhole { gpu: 1 });
        assert_eq!(placement.layers[22].experts, ExpertHome::Spark);
    });
}

#[test]
fn one_gpu_runs_whole_layers_and_shrinks_the_pool_before_failing() {
    let placement = solve(&request(1, 12 * GIB, 60, 4, Onboard::Auto)).unwrap();
    assert!(placement.layers.iter().all(|l| l.mode == LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner }));
    assert_eq!(placement.pool_tokens, 12 * GIB / UNIT * 256);
    assert_eq!(placement.onboard_layers, 0);
}

#[test]
fn explicit_pool_requires_compiled_context_in_live_and_frozen_solves() {
    let mut req = request(2, 44 * GIB, 2, 6, Onboard::Auto);
    let original = solve(&req).unwrap();
    // Auto searches may change floor, never the original compiled extent.
    req.pool.floor = 0;
    for requested in [1, 32768, 131071] {
        req.pool.requested = Some(requested);
        let expected = PlacementError::RequestedBelowContext { requested, floor: 131072 };
        assert_eq!(solve(&req), Err(expected.clone()));
        assert_eq!(solve_frozen(&req, &original), Err(expected.clone()));
        let text = expected.to_string();
        for required in [requested.to_string(), "131072".into(), "--pool-tokens".into(), "MAX_CONTEXT_TOKENS".into()] {
            assert!(text.contains(&required), "{text}");
        }
    }
    req.pool.requested = Some(131072);
    assert_eq!(solve(&req).unwrap().pool_tokens, 131072);
    req.pool = prepare_pool(PoolFacts::new(32768, Some(32768), 256)).unwrap();
    assert_eq!(solve(&req).unwrap().pool_tokens, 32768);
}

#[test]
fn explicit_diagnostic_pool_clamps_only_automatic_context() {
    let mut req = request(1, GIB, 2, 4, Onboard::Auto);
    req.pool = prepare_pool(PoolFacts::new(crate::placement::planner::Context::automatic(131072), Some(32768), 256)).unwrap();
    let placed = solve(&req).unwrap();
    assert_eq!(placed.pool_tokens, 32768);
    assert_eq!(crate::serving_capacity::pool_context(crate::placement::planner::Context::automatic(131072),
        placed.pool_tokens as usize).unwrap(), 32768);
    req.pool = prepare_pool(PoolFacts::new(131072, Some(32768), 256)).unwrap();
    assert_eq!(solve(&req), Err(PlacementError::RequestedBelowContext {
        requested: 32768, floor: 131072,
    }));
}

#[test]
fn spark_auto_pool_can_shrink_below_context() {
    let req = request(1, GIB, 40, 4, Onboard::Auto);
    let placement = solve(&req).unwrap();
    assert_eq!(placement.pool_tokens, 65_536);
    assert!(placement.pool_tokens < req.pool.floor);
    let mut measured = req.clone();
    measured.pool.pin_selected(placement.pool_tokens);
    assert_eq!(measured.pool.requested, None);
    assert_eq!(solve_frozen(&measured, &placement).unwrap(), placement);
}

#[test]
fn fixed_onboard_makes_the_pool_the_output() {
    let placement = solve(&request(2, 44 * GIB, 60, 4, Onboard::Layers(10))).unwrap();
    assert_eq!(placement.onboard_layers, 10);
    // The split that leaves the most pool: 5 + 5 (each GPU 0.25 + 5 + 0.25 GiB).
    assert_eq!(placement.expert_ranges.iter().map(|r| r.layers).collect::<Vec<_>>(), [5, 5]);
    // A pinned onboard is a fixed layout chosen by the operator: the pool is
    // the output and fills what is left (up to the index limit, not KV max).
    assert_eq!(placement.pool_tokens, (44 * GIB - (5 * GIB + GIB / 2)) / UNIT * 256);
    assert!(placement.pool_tokens > 2 << 20);
    let none = solve(&request(2, 44 * GIB, 60, 4, Onboard::Layers(0))).unwrap();
    assert_eq!((none.onboard_layers, none.expert_ranges[0].peak_bytes), (0, 0));
    // More than fits beside the fixed demands is a refusal that names how many fit.
    assert!(matches!(solve(&request(2, 44 * GIB, 100, 4, Onboard::Layers(90))),
        Err(PlacementError::ExpertLayers { requested: 90, placed: 86 })));
    // Fitting the layers but not the floor (the compiled context) is refused too.
    assert!(matches!(solve(&request(1, 33 * GIB, 60, 4, Onboard::Layers(32))),
        Err(PlacementError::BelowFloor { floor: 131_072, layers: 32, .. })));
}

#[test]
fn max_pool_without_onboard_is_one_extra_solve_and_never_below_the_admitted_pool() {
    for onboard in [Onboard::Layers(10), Onboard::Auto] {
        let req = request(2, 44 * GIB, 60, 4, onboard);
        let placement = solve(&req).unwrap();
        let maximum = placement.max_pool_tokens_no_onboard.expect("legacy solve computes the counterfactual");
        assert!(maximum >= placement.pool_tokens, "{onboard:?}");
        // The same request with the onboarding set emptied, filled to its ceiling.
        let mut free = req.clone();
        free.onboard = Onboard::Layers(0);
        free.pool.target = free.pool.ceiling;
        let none = solve(&free).unwrap();
        assert_eq!(maximum, none.pool_tokens, "{onboard:?}");
        if placement.onboard_layers > 0 {
            assert!(maximum > placement.pool_tokens, "{onboard:?}");
        }
        assert!(placement.summary().contains(&format!("max_pool_tokens_no_onboard={maximum}")));
    }
    // Nothing onboarded: the maximum is the admitted pool.
    let none = solve(&request(2, 44 * GIB, 60, 4, Onboard::Layers(0))).unwrap();
    assert_eq!(none.max_pool_tokens_no_onboard, Some(none.pool_tokens));
    // Spark-free layouts cannot drop their routed layers.
    let spark_free = solve(&request(2, 80 * GIB, 8, 0, Onboard::Auto)).unwrap();
    assert_eq!(spark_free.max_pool_tokens_no_onboard, Some(spark_free.pool_tokens));
}

#[test]
fn absent_counterfactual_is_omitted_from_placement_summary_and_json() {
    let mut placement = solve(&request(2, 44 * GIB, 60, 4, Onboard::Layers(0))).unwrap();
    placement.max_pool_tokens_no_onboard = None;
    for tp2 in [None, Some(Tp2Range { first: 4, layers: 2, peak_bytes: [1024, 1024] })] {
        placement.tp2 = tp2;
        let summary = placement.summary();
        assert!(summary.contains(&format!("pool {} tokens", placement.pool_tokens)));
        assert!(!summary.contains("max_pool_tokens_no_onboard"));
        assert!(!summary.contains("null"));
        let json = serde_json::to_value(&placement).unwrap();
        assert!(json.get("max_pool_tokens_no_onboard").is_none());
        let restored: Placement = serde_json::from_value(json).unwrap();
        assert_eq!(restored.max_pool_tokens_no_onboard, None);
    }
}

#[test]
fn spark_free_layouts_need_every_layer_and_the_model_bounded_floor() {
    let placement = solve(&request(2, 44 * GIB, 30, 0, Onboard::Auto)).unwrap();
    assert_eq!(placement.onboard_layers, 30);
    assert!(placement.pool_tokens >= pool::AGENTIC_FLOOR_TOKENS);
    assert!(matches!(solve(&request(2, 44 * GIB, 100, 0, Onboard::Auto)), Err(PlacementError::SparkFree { .. })));
    assert!(matches!(solve(&request(2, 44 * GIB, 30, 0, Onboard::Layers(10))), Err(PlacementError::SparkFree { .. })));
    // All routed layers with no pool room left is below the floor.
    assert!(matches!(solve(&request(2, 17 * GIB, 30, 0, Onboard::Auto)), Err(PlacementError::BelowFloor { .. })
        | Err(PlacementError::Mandatory { .. })));
}

#[test]
fn explicit_pool_is_strict_and_movables_share_the_arena() {
    let mut req = request(2, 44 * GIB, 60, 4, Onboard::Auto);
    req.pool.requested = Some(4 << 20);
    assert!(matches!(solve(&req), Err(PlacementError::PoolDoesNotFit { requested: 4194304, .. })));
    req.pool.requested = Some(1 << 20);
    req.movables.push(Movable { id: MovableId::DsparkExperts, allowed: vec![0], expert_arena: true, conditional: vec![],
        parts: vec![MovablePart::new(Bytes2 { resident: 2 * GIB, staging: GIB / 4 }, ResidentWeights(2 * GIB)); 3] });
    let placement = solve(&req).unwrap();
    assert_eq!(placement.pool_tokens, 1 << 20);
    assert_eq!(placement.movables, [(MovableId::DsparkExperts, 0)]);
    // GPU0 holds the 6 GiB of stage experts in its arena: 6 fewer layers.
    assert_eq!(placement.expert_ranges[0].layers + 6, placement.expert_ranges[1].layers);
    // A movable that cannot fit at all is a refusal naming its GPU.
    req.movables[0].parts = vec![MovablePart::new(Bytes2 { resident: 50 * GIB, staging: 0 }, ResidentWeights(50 * GIB))];
    assert!(matches!(solve(&req), Err(PlacementError::Mandatory { gpu: 0, .. })));
}

#[test]
fn experts_stay_on_gpu0_when_the_peer_cannot_run_them() {
    cuteafd_core::memory_policy::MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
        let mut req = request(2, 44 * GIB, 60, 4, Onboard::Auto);
        req.expert_gpus = 1;
        let placement = solve(&req).unwrap();
        assert_eq!(placement.pool_tokens, 2 << 20);
        assert_eq!((placement.expert_ranges[0].layers, placement.expert_ranges[1].layers), (11, 0));
        req.onboard = Onboard::Layers(5);
        let fixed = solve(&req).unwrap();
        assert_eq!((fixed.expert_ranges[0].layers, fixed.expert_ranges[1].layers), (5, 0));
        // Without a pool reserved first GPU0 alone holds 43, never GPU1.
        req.onboard = Onboard::Layers(50);
        assert!(matches!(solve(&req), Err(PlacementError::ExpertLayers { requested: 50, placed: 43 })));
    });
}

#[test]
fn v4_dense_startup_retains_weights_beside_step_scratch() {
    use crate::families::deepseek_v4::resident::{StartupInventory, StartupItem};
    let scratch = crate::shared::dense_read::STEP_BYTES as u64;
    let startup = StartupInventory { device: vec![
        StartupItem { rank: 0, name: "weights/coordinator-dense", bytes: 12 * GIB },
        StartupItem { rank: 0, name: "staging/coordinator-dense-device", bytes: scratch },
    ] };
    let mut req = request(1, 12 * GIB + scratch - 1, 40, 4, Onboard::Layers(0));
    req.startup = startup.device_phases(1).unwrap();
    assert!(matches!(solve(&req), Err(PlacementError::StartupPeak { required, available, .. })
        if required == 12 * GIB + scratch && available == required - 1));
    req.inventory.gpus[0].baseline = Baseline::Measured { free_bytes: 12 * GIB + scratch };
    let after = solve(&req).unwrap();
    req.startup.clear();
    assert_eq!(solve(&req).unwrap().items, after.items);
}

#[test]
fn startup_phases_are_independent_and_not_retained_with_the_pool() {
    use cuteafd_core::memory_layout::{Basis, Category};
    let mut req = request(1, 12 * GIB, 40, 4, Onboard::Layers(0));
    req.inventory.gpus[0].reserve_bytes = GIB;
    let before = solve(&req).unwrap();
    req.startup = vec![
        Demand::new(0, Category::Staging, "vocabulary packing", 12 * GIB, Basis::Formula),
        Demand::new(0, Category::Staging, "draft loading", 11 * GIB, Basis::Formula),
    ];
    let after = solve(&req).unwrap();
    assert_eq!(before.pool_tokens, after.pool_tokens);
    assert_eq!(before.items, after.items);
    req.startup[0].bytes += 1;
    assert!(matches!(solve(&req), Err(PlacementError::StartupPeak {
        gpu: 0, required, available, ..
    }) if required == 12 * GIB + 1 && available == 12 * GIB));
    req.startup[0].gpu = 1;
    assert!(matches!(solve(&req), Err(PlacementError::Inventory("startup phase on an absent GPU"))));
}

#[test]
fn startup_peak_uses_the_same_baseline_for_planned_and_measured_inventory() {
    use cuteafd_core::memory_layout::{Basis, Category};
    let mut measured = request(1, 12 * GIB, 40, 4, Onboard::Layers(0));
    measured.startup.push(Demand::new(0, Category::Staging, "load", 12 * GIB, Basis::Formula));
    let mut planned = measured.clone();
    planned.inventory.gpus[0].baseline = Baseline::Planned {
        context_bytes: GIB, loaded_bytes: 83 * GIB,
    };
    assert_eq!(solve(&measured).unwrap().pool_tokens, solve(&planned).unwrap().pool_tokens);
    for req in [&mut measured, &mut planned] {
        req.startup[0].bytes += 1;
        assert!(matches!(solve(req), Err(PlacementError::StartupPeak {
            available, ..
        }) if available == 12 * GIB));
    }
}

#[test]
fn onboard_parses_auto_and_exact_counts() {
    assert_eq!("auto".parse::<Onboard>(), Ok(Onboard::Auto));
    assert_eq!("12".parse::<Onboard>(), Ok(Onboard::Layers(12)));
    assert!("all".parse::<Onboard>().is_err() && "max".parse::<Onboard>().is_err());
    assert!("50%".parse::<Onboard>().is_err() && "x".parse::<Onboard>().is_err());
    assert_eq!(Onboard::Layers(99).layers(43), Some(43));
    assert_eq!(Onboard::Layers(12).to_string(), "12");
    // The unresolved setting keeps `all` and turns it into the exact count.
    assert_eq!("auto".parse::<OnboardSetting>(), Ok(OnboardSetting::Auto));
    assert_eq!("all".parse::<OnboardSetting>(), Ok(OnboardSetting::All));
    assert_eq!("12".parse::<OnboardSetting>(), Ok(OnboardSetting::Layers(12)));
    assert!("max".parse::<OnboardSetting>().is_err() && "50%".parse::<OnboardSetting>().is_err());
    assert_eq!(OnboardSetting::All.resolve(43), Onboard::Layers(43));
    assert_eq!(OnboardSetting::Auto.resolve(43), Onboard::Auto);
    assert_eq!(OnboardSetting::Layers(12).resolve(43), Onboard::Layers(12));
}

const W0: LayerMode = LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner };
const W1: LayerMode = LayerMode::Whole { gpu: 1, ffn: FfnMode::Owner };
const S0: LayerMode = LayerMode::Whole { gpu: 0, ffn: FfnMode::Split };
const S1: LayerMode = LayerMode::Whole { gpu: 1, ffn: FfnMode::Split };
/// V4/V4.1-sized mHC hop: `[4096,4,4096]` BF16 per lane slot = 128 MiB.
const MHC: HopSpec = HopSpec { storage: crate::placement::HopStorage::ReceiveSlots, row_bytes: 4 * 4096 * 2, rows: 4096, lanes: 2, entry_gpu: 0, head_gpu: 0, terminal: TerminalHome::AttentionOwner };
const ANY: ExecutorModes = ExecutorModes { family: "test", modes: &[LayerMode::HeadSplit, W0, W1, S0, S1], draft_experts: &[], hops: true, attention: AttentionPlacement::Heads };

#[test]
fn residual_transitions_follow_the_section_3_table() {
    use ResidualHome::*;
    let t = |from: ResidualHome, next| { let t = from.transition(next); (t.before, t.after_attention, t.home) };
    // Into a head split: an owned residual is broadcast first; the split leaves it replicated.
    assert_eq!(t(Replicated, LayerMode::HeadSplit), (None, None, Replicated));
    assert_eq!(t(Owned(0), LayerMode::HeadSplit), (Some((0, 1, HopKind::Broadcast)), None, Replicated));
    assert_eq!(t(Owned(1), LayerMode::HeadSplit), (Some((1, 0, HopKind::Broadcast)), None, Replicated));
    // A split FFN needs its input on the peer after attention; the all-reduce replicates.
    assert_eq!(t(Replicated, S1), (None, Some((1, 0)), Replicated));
    assert_eq!(t(Owned(1), S1), (None, Some((1, 0)), Replicated));
    assert_eq!(t(Owned(0), S1), (Some((0, 1, HopKind::Boundary)), Some((1, 0)), Replicated));
    // An owner FFN keeps the residual on its GPU; crossing owners is one boundary hop.
    assert_eq!(t(Replicated, W1), (None, None, Owned(1)));
    assert_eq!(t(Owned(1), W1), (None, None, Owned(1)));
    assert_eq!(t(Owned(0), W1), (Some((0, 1, HopKind::Boundary)), None, Owned(1)));
}

#[test]
fn layer_ranges_hop_once_per_boundary_and_back_to_the_head() {
    // V4.1: layers 0-19 on GPU0, 20-39 on GPU1, head on GPU0.
    let modes: Vec<_> = (0..40).map(|l| if l < 20 { W0 } else { W1 }).collect();
    let hops = plan_hops(&modes, &MHC).unwrap();
    assert_eq!(hops.iter().map(|h| (h.at, h.from, h.to, h.kind)).collect::<Vec<_>>(), [
        (HopPoint::BeforeLayer(20), 0, 1, HopKind::Boundary),
        (HopPoint::Exit, 1, 0, HopKind::Boundary),
    ]);
    // One receive pair per lane on each GPU: 2 lanes x 1 hop x 128 MiB.
    assert_eq!(hop_buffer_bytes(&hops, &MHC, 2), Some(vec![256 << 20, 256 << 20]));
    // Head on GPU1 with the last range: no exit hop.
    let tail = plan_hops(&modes, &HopSpec { head_gpu: 1, ..MHC }).unwrap();
    assert_eq!(tail.len(), 1);
    assert_eq!(hop_buffer_bytes(&tail, &MHC, 2), Some(vec![0, 256 << 20]));
}

#[test]
fn head_split_stacks_only_hop_at_entry_and_charge_nothing() {
    // Today's V4/GLM/MiMo head split: the embedding broadcast lands in the step input.
    let hops = plan_hops(&[LayerMode::HeadSplit; 61], &HopSpec { terminal: TerminalHome::Replicated, ..MHC }).unwrap();
    assert_eq!(hops.len(), 1);
    assert_eq!((hops[0].at, hops[0].kind, hops[0].charged()), (HopPoint::Entry, HopKind::Broadcast, false));
    assert_eq!(hop_buffer_bytes(&hops, &MHC, 2), Some(vec![0, 0]));
}

#[test]
fn mixed_split_and_whole_layers_broadcast_into_split_ffns() {
    // GLM Flash's mixed policy: KDA head split, DSA layers whole on alternating GPUs with a split FFN.
    let modes = [LayerMode::HeadSplit, S0, LayerMode::HeadSplit, S1, LayerMode::HeadSplit];
    let hops = plan_hops(&modes, &HopSpec { terminal: TerminalHome::Replicated, ..MHC }).unwrap();
    assert_eq!(hops.iter().map(|h| (h.at, h.from, h.to)).collect::<Vec<_>>(), [
        (HopPoint::Entry, 0, 1), (HopPoint::AfterAttention(1), 0, 1), (HopPoint::AfterAttention(3), 1, 0),
    ]);
    // Each GPU receives one charged hop per lane.
    assert_eq!(hop_buffer_bytes(&hops, &MHC, 2), Some(vec![256 << 20, 256 << 20]));
    // Many hops into one GPU alternate between two slots per lane.
    let many = plan_hops(&[S0, S0, S0, S0], &HopSpec { terminal: TerminalHome::Replicated, ..MHC }).unwrap();
    assert_eq!(many.len(), 4);
    assert_eq!(hop_buffer_bytes(&many, &MHC, 2), Some(vec![0, 512 << 20]));
}

#[test]
fn placement_records_residual_homes_and_charges_hops_as_fixed_demands() {
    let mut req = request(2, 44 * GIB, 4, 4, Onboard::Layers(0));
    req.hops = MHC;
    req.executor = ANY;
    req.policy.default = vec![W0];
    for (index, layer) in req.layers.iter_mut().enumerate() {
        layer.modes = vec![if index < 2 { W0 } else { W1 }];
    }
    let ranges = solve(&req).unwrap();
    assert_eq!(ranges.residual, [ResidualHome::Owned(0), ResidualHome::Owned(0), ResidualHome::Owned(0),
        ResidualHome::Owned(1), ResidualHome::Owned(1)]);
    assert_eq!(ranges.hops.len(), 2);
    for gpu in 0..2 {
        assert!(ranges.items[gpu].iter().any(|i| i.group == "residual hops" && i.bytes == 256 << 20), "gpu{gpu}");
    }
    assert!(ranges.summary().ends_with("; 2 residual hops"));
    // The hop buffers come out of the pool: 256 MiB = 64 units of 4 MiB fewer.
    let mut split = req.clone();
    split.hops = HopSpec { row_bytes: 0, rows: 0, lanes: 0, ..req.hops };
    assert_eq!(solve(&split).unwrap().pool_tokens - ranges.pool_tokens, 64 * 256);
    // Today's V4 request: head split, the residual replicated after layer 0, nothing charged.
    let v4 = solve(&request(2, 44 * GIB, 4, 4, Onboard::Auto)).unwrap();
    assert_eq!(v4.residual[0], ResidualHome::Owned(0));
    assert!(v4.residual[1..].iter().all(|h| *h == ResidualHome::Replicated));
    assert_eq!(v4.hops.iter().map(|h| h.at).collect::<Vec<_>>(), [HopPoint::Entry]);
    assert!(!v4.items.iter().flatten().any(|i| i.group == "residual hops"));
    // One GPU never hops.
    let one = solve(&request(1, 44 * GIB, 4, 4, Onboard::Auto)).unwrap();
    assert!(one.hops.is_empty() && one.residual.iter().all(|h| *h == ResidualHome::Owned(0)));
}

#[test]
fn executors_refuse_modes_they_cannot_run_at_plan_time() {
    // V4 runs head split or whole-on-GPU0 only: a layer that allows only GPU1 ownership is refused.
    let mut req = request(2, 44 * GIB, 4, 4, Onboard::Auto);
    req.layers[2].modes = vec![W1];
    assert_eq!(solve(&req), Err(PlacementError::NoMode { layer: 2, allowed: vec![W1] }));
    // The policy's preference falls through to a mode the executor runs.
    let mut req = request(2, 44 * GIB, 4, 4, Onboard::Auto);
    req.policy.default = vec![W1, LayerMode::HeadSplit];
    for layer in &mut req.layers { layer.modes = vec![W1, LayerMode::HeadSplit]; }
    assert!(solve(&req).unwrap().layers.iter().all(|l| l.mode == LayerMode::HeadSplit));
    // An executor without hop points refuses modes that need them (ranges need a boundary hop).
    let mut req = request(2, 44 * GIB, 4, 4, Onboard::Layers(0));
    req.hops.terminal = TerminalHome::AttentionOwner;
    req.executor = ExecutorModes { family: "nohops", modes: &[W0, W1], draft_experts: &[], hops: false, attention: AttentionPlacement::Heads };
    req.policy.default = vec![W0];
    req.layers[3].modes = vec![W1];
    assert!(matches!(solve(&req), Err(PlacementError::UnsupportedHop { family: "nohops",
        hop: Hop { at: HopPoint::BeforeLayer(3), from: 0, to: 1, .. } })));
    // Without peer access, GPU1-owned and split layers are not executable at all.
    let mut req = request(2, 44 * GIB, 4, 4, Onboard::Auto);
    req.inventory.peer_access = false;
    req.hops.terminal = TerminalHome::AttentionOwner;
    req.executor = ANY;
    req.policy.default = vec![S1, W1, W0];
    for layer in &mut req.layers { layer.modes = vec![S1, W1, W0]; }
    assert!(solve(&req).unwrap().layers.iter().all(|l| l.mode == W0));
    // Engines check the placement they are handed against the same set.
    let mut handed = solve(&request(2, 44 * GIB, 4, 4, Onboard::Auto)).unwrap();
    assert_eq!(families::DEEPSEEK_V4.check(&handed), Ok(()));
    handed.layers[1].mode = S1;
    assert_eq!(families::DEEPSEEK_V4.check(&handed),
        Err(PlacementError::UnsupportedMode { family: "deepseek_v4", layer: 1, mode: S1 }));
    assert!(families::DEEPSEEK_V41.runs(W1) && !families::QWEN4.runs(LayerMode::HeadSplit));
    assert_eq!(families::executor("glm5_flash").map(|e| e.hops), Some(true));
}

fn tp2_request(free: [u64; 2], onboard: Onboard) -> PlacementRequest {
    let mut req = request(2, free[0], 60, 4, onboard);
    req.inventory.gpus[1].baseline = Baseline::Measured { free_bytes: free[1] };
    req.tp2_workspace = [GIB / 2, GIB / 4];
    for layer in &mut req.layers {
        let cost = layer.experts.as_mut().unwrap();
        cost.tp2 = true;
        cost.half = [Bytes2 { resident: GIB / 2, staging: GIB / 8 }; 2];
    }
    req
}

#[test]
fn tp2_auto_and_fixed_use_the_tighter_rank() {
    for free in [[44 * GIB; 2], [48 * GIB, 44 * GIB], [44 * GIB, 48 * GIB]] {
        for onboard in [Onboard::Auto, Onboard::Layers(10)] {
            let req = tp2_request(free, onboard);
            let placement = solve(&req).unwrap();
            assert!(placement.expert_ranges.iter().all(|r| r.layers == 0 && r.peak_bytes == 0));
            assert!(placement.layers.iter().all(|l| !matches!(l.experts, ExpertHome::RtxWhole { .. })));
            let t = placement.tp2.unwrap();
            assert_eq!(t.layers, placement.onboard_layers);
            assert!(placement.layers[..t.layers].iter().all(|l| l.experts == ExpertHome::RtxTp2));
            assert_eq!(t.peak_bytes, [GIB / 2 + t.layers as u64 * GIB / 2 + GIB / 8,
                GIB / 4 + t.layers as u64 * GIB / 2 + GIB / 8]);
            if onboard == Onboard::Auto {
                assert_eq!(placement.pool_tokens, (0..2).map(|gpu|
                    (free[gpu] - t.peak_bytes[gpu]) / UNIT * 256).min().unwrap());
                assert_eq!(t.layers, if free[0] == 44 * GIB { 22 } else { 23 });
            } else {
                assert_eq!(t.layers, 10);
                let fit = (0..2).map(|g| (free[g] - t.peak_bytes[g]) / UNIT * 256).min().unwrap();
                assert_eq!(placement.pool_tokens, fit);
            }
        }
    }
    let mut req = tp2_request([12 * GIB, 48 * GIB], Onboard::Auto);
    let p = solve(&req).unwrap();
    assert_eq!(p.pool_tokens, 12 * GIB / UNIT * 256);
    assert!(p.tp2.is_none());
    req.onboard = Onboard::Layers(30);
    assert!(matches!(solve(&req), Err(PlacementError::ExpertLayers { .. })));
    req = tp2_request([31 * GIB; 2], Onboard::Layers(60));
    assert!(matches!(solve(&req), Err(PlacementError::BelowFloor { .. })));
}

#[test]
fn v4_payload_is_charged_only_when_the_tp2_arena_opens() {
    let payload = crate::serving_capacity::deepseek_v4_tp2_payload_bytes(4096, 2752, 64, 3).unwrap();
    for layers in [0, 2] {
        let req = tp2_request([44 * GIB; 2], Onboard::Layers(layers));
        let baseline = solve(&req).unwrap();
        let mut charged = req;
        charged.tp2_workspace.iter_mut().for_each(|bytes| *bytes += payload);
        let actual = solve(&charged).unwrap();
        if layers == 0 {
            assert!(actual.tp2.is_none());
            assert_eq!(actual, baseline, "a closed TP2 arena must not reserve payload storage");
        } else {
            let before = baseline.tp2.unwrap();
            let after = actual.tp2.unwrap();
            assert_eq!(before.layers, after.layers);
            for gpu in 0..2 {
                assert_eq!(after.peak_bytes[gpu] - before.peak_bytes[gpu], payload);
            }
            assert!(actual.pool_tokens < baseline.pool_tokens,
                "negative control: an open arena must consume the payload bytes");
        }
    }
}

#[test]
fn tp2_keeps_dspark_tp1_arena_separate() {
    let mut req = tp2_request([44 * GIB; 2], Onboard::Auto);
    req.movables.push(Movable { id: MovableId::DsparkExperts, allowed: vec![0], expert_arena: true, conditional: vec![],
        parts: vec![MovablePart::new(Bytes2 { resident: 2 * GIB, staging: GIB / 4 }, ResidentWeights(2 * GIB)); 3] });
    let p = solve(&req).unwrap();
    assert_eq!(p.movables, [(MovableId::DsparkExperts, 0)]);
    assert_eq!(p.expert_ranges[0].peak_bytes, 6 * GIB + GIB / 2);
    assert_eq!(p.expert_ranges[1].peak_bytes, 0);
    let t = p.tp2.unwrap();
    assert_eq!(t.layers, 9);
    for g in 0..2 {
        let charge: u64 = p.items[g].iter().filter(|i| i.category == cuteafd_core::memory_layout::Category::Experts).map(|i| i.bytes).sum();
        assert_eq!(charge, t.peak_bytes[g] + p.expert_ranges[g].peak_bytes);
    }
}

#[test]
fn one_gpu_placements_ignore_tp2_costs_byte_for_byte() {
    for onboard in [Onboard::Auto, Onboard::Layers(10)] {
        let req = request(1, 44 * GIB, 60, 4, onboard);
        let expected = solve(&req).unwrap();
        let mut half = req;
        half.tp2_workspace = [u64::MAX; 2];
        for layer in &mut half.layers {
            layer.experts.as_mut().unwrap().tp2 = true;
            layer.experts.as_mut().unwrap().half = [Bytes2 { resident: u64::MAX, staging: u64::MAX }; 2];
        }
        assert_eq!(solve(&half).unwrap(), expected);
    }
}

#[test]
fn tp2_staging_peak_is_reserved_beside_every_half() {
    let mut req = tp2_request([44 * GIB; 2], Onboard::Layers(2));
    req.layers[0].experts.as_mut().unwrap().half[0].staging = 3 * GIB;
    let t = solve(&req).unwrap().tp2.unwrap();
    assert_eq!(t.peak_bytes[0], GIB / 2 + GIB + 3 * GIB);
}

#[test]
fn attention_selectors_follow_declared_executor_capabilities() {
    for executor in families::EXECUTORS {
        // Auto is the recorded default on two peer GPUs (GLM 5.3: context, K3; GLM Flash: context,
        // #57; V4: context, #58), heads on one.
        let recorded = executor.attention_default();
        assert_eq!(executor.check_attention(None, 2, true).unwrap(), recorded);
        assert_eq!(executor.check_attention(None, 1, false).unwrap(), AttentionPlacement::Heads);
        for mode in [AttentionPlacement::Context, AttentionPlacement::Layers] {
            let supported = match mode {
                AttentionPlacement::Context => executor.runs(LayerMode::ContextSplit),
                AttentionPlacement::Layers => (0..2).all(|gpu| executor.whole_mode(gpu).is_some()),
                AttentionPlacement::Heads => unreachable!(),
            };
            let result = executor.check_attention(Some(mode), 2, true);
            if supported { assert_eq!(result.unwrap(), mode); }
            else { assert!(matches!(result,
                Err(PlacementError::AttentionPlacement { family, mode: refused, .. }) if family == executor.family && refused == mode)); }
        }
    }
    assert_eq!(attention::parse("auto"), Ok(None));
    assert_eq!(attention::parse("context"), Ok(Some(AttentionPlacement::Context)));
    assert!(attention::parse("CONTEXT").is_err());
}

const CONTEXT: ExecutorModes = ExecutorModes { family: "fixture", modes: &[
    LayerMode::HeadSplit, LayerMode::ContextSplit, S0, S1, W0], draft_experts: &[], hops: true, attention: AttentionPlacement::Heads };

#[test]
fn context_residuals_and_buffers_match_heads_and_section_6() {
    for from in [ResidualHome::Replicated, ResidualHome::Owned(0), ResidualHome::Owned(1)] {
        assert_eq!(from.transition(LayerMode::ContextSplit), from.transition(LayerMode::HeadSplit));
    }
    for (token, q, p, c, stage) in [(788, 36_864, 32_896, 16_384, 1.54),
        (179, 32_768, 32_896, 4_096, 0.35), (179, 65_536, 65_792, 8_192, 0.35),
        (561, 32_768, 32_896, 4_096, 1.10)] {
        let buffers = ContextBuffers { staging_unit_bytes: token, staging_unit_rows: 1, query_row_bytes: q, partial_row_bytes: p,
            candidate_row_bytes: c, compiled_extent: 1 << 20, decode_rows: 64, lanes: 2, workspace_bytes: 0 };
        let demands = buffers.demands().unwrap();
        assert!((demands[0].bytes as f64 / GIB as f64 - stage).abs() < 0.005);
        // Two parities x two lanes of [64 rows x (both query halves + partial + both
        // candidate lists)], plus three 16-byte flags per slot: what ContextExchange allocates.
        assert_eq!(demands[1].bytes, 2 * 2 * 64 * (2 * q + p + 2 * c) + 2 * 2 * 3 * 16);
        assert_eq!(demands[0].bytes, demands[2].bytes);
    }
    assert!(ContextBuffers { staging_unit_bytes: u64::MAX, compiled_extent: 2, ..Default::default() }.demands().is_err());
}

#[test]
fn context_halves_units_but_keeps_other_layers_and_fixed_bytes_replicated() {
    cuteafd_core::memory_policy::MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
        let mut req = request(2, 44 * GIB, 2, 4, Onboard::Auto);
        req.pool_overhead = vec![0; 2];
        req.executor = CONTEXT;
        req.attention_placement = Some(AttentionPlacement::Context);
        req.layers[0].kv_unit = KvDemand { unit_bytes_whole: UNIT, unit_bytes_split: [UNIT; 2], unit_bytes_context: Some([UNIT / 2; 2]) };
        req.layers[0].modes.push(LayerMode::ContextSplit);
        req.layers[0].fixed_bytes = ModeBytes::replicated(GIB);
        req.layers[1].kv_unit = ModeBytes::replicated(UNIT / 8).into();
        let plan = solve(&req).unwrap();
        assert_eq!(plan.layers[0].mode, LayerMode::ContextSplit);
        assert_eq!(plan.layers[1].mode, LayerMode::HeadSplit);
        for items in plan.items {
            assert_eq!(items.iter().find(|i| i.group == "records").unwrap().bytes, (UNIT / 2 + UNIT / 8) * 8192);
            assert_eq!(items.iter().find(|i| i.group == "layer state and marks").unwrap().bytes, GIB);
        }
    });
}

#[test]
fn only_auto_uses_the_memory_lever_and_colocate_groups_keep_their_owner() {
    cuteafd_core::memory_policy::MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
        let mut req = request(2, 20 * GIB, 4, 4, Onboard::Auto);
        req.pool_overhead = vec![0; 2];
        req.executor = CONTEXT;
        for (index, layer) in req.layers.iter_mut().enumerate() {
            layer.kv_unit = KvDemand { unit_bytes_whole: UNIT / 4, unit_bytes_split: [UNIT / 4; 2],
                unit_bytes_context: Some([UNIT / 8; 2]) };
            layer.modes = vec![LayerMode::HeadSplit, LayerMode::ContextSplit, S0, S1];
            layer.colocate = Some((index / 2) as u16);
        }
        req.attention_placement = Some(AttentionPlacement::Heads);
        let heads = solve(&req).unwrap();
        assert!(heads.pool_tokens < req.pool.target);
        req.attention_placement = None;
        let context = solve(&req).unwrap();
        assert_eq!(context.pool_tokens, req.pool.target);
        assert_eq!(context.attention_placement, AttentionPlacement::Context);
        req.attention_placement = Some(AttentionPlacement::Layers);
        let layers = solve(&req).unwrap();
        assert_eq!(layers.layers.iter().map(|l| l.mode).collect::<Vec<_>>(), [S0, S0, S1, S1]);
        req.attention_placement = Some(AttentionPlacement::Context);
        req.inventory.peer_access = false;
        assert!(solve(&req).is_err());
    });
}

#[test]
fn layers_selector_supports_gqa_gdn_owner_reduction_and_prefers_split() {
    const OWNERS: ExecutorModes = ExecutorModes { family: "owner", modes: &[W0, W1], draft_experts: &[], hops: true, attention: AttentionPlacement::Heads };
    let mut req = request(2, 96 * GIB, 4, 0, Onboard::Auto);
    req.executor = OWNERS;
    req.attention_placement = Some(AttentionPlacement::Layers);
    req.pool_overhead = vec![0; 2];
    req.hops = MHC;
    for (i, layer) in req.layers.iter_mut().enumerate() {
        layer.kv_unit = ModeBytes::replicated(UNIT / 4).into();
        layer.kind = if i % 2 == 0 { AttentionClass::Gqa } else { AttentionClass::Gdn };
        layer.modes = vec![W0, W1];
        layer.experts = None;
    }
    assert_eq!(OWNERS.check_attention(req.attention_placement, 2, true).unwrap(), AttentionPlacement::Layers);
    let plan = solve(&req).unwrap();
    assert_eq!(plan.layers.iter().map(|l| l.mode).collect::<Vec<_>>(), [W0, W0, W1, W1]);
    assert_eq!(plan.hops.len(), 2);
    assert_eq!(plan.hops[0].at, HopPoint::BeforeLayer(2));
    assert_eq!(plan.hops[1].at, HopPoint::Exit);
    assert!(OWNERS.check_attention(req.attention_placement, 1, true).is_err());
    req.executor = ExecutorModes { family: "both", modes: &[W0, W1, S0, S1], draft_experts: &[], hops: true, attention: AttentionPlacement::Heads };
    for layer in &mut req.layers { layer.modes = vec![W0, W1, S0, S1]; }
    assert_eq!(req.executor.whole_mode(0), Some(S0));
    req.hops.terminal = TerminalHome::Replicated;
    assert_eq!(solve(&req).unwrap().layers.iter().map(|l| l.mode).collect::<Vec<_>>(), [S0, S0, S1, S1]);
    // A kind with no owner-capable layer kernels stays split even though
    // other kinds in the same executor support whole ownership.
    req.layers[1].modes = vec![LayerMode::HeadSplit];
    req.executor = CONTEXT;
    assert_eq!(solve(&req).unwrap().layers[1].mode, LayerMode::HeadSplit);
}

#[test]
fn section_6_glm_memory_uses_one_latent_and_charges_every_exchange_slot() {
    cuteafd_core::memory_policy::MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
        // P2's fixed demands, taken from the design's plan JSON after records.
        // Full indexers on 0/1/2 and each fourth layer thereafter: 21 in 78.
        let fixed = [30_180_346_250u64, 18_353_380_746];
        let buffers = ContextBuffers { staging_unit_bytes: 788, staging_unit_rows: 1, query_row_bytes: 36_864,
            partial_row_bytes: 32_896, candidate_row_bytes: 16_384,
            compiled_extent: 1 << 20, decode_rows: 64, lanes: 2, workspace_bytes: 0 };
        for nvfp4 in [false, true] {
            let mut req = request(2, inventory::PRO_TOTAL_BYTES - 2 * GIB, 78, 6, Onboard::Auto);
            req.pool_overhead = vec![0; 2];
            req.context_buffers = buffers;
            req.layers_first_gpu = 1;
            req.executor = CONTEXT;
            for (layer, demand) in req.layers.iter_mut().enumerate() {
                let indexer = layer <= 2 || (layer >= 6 && (layer - 6) % 4 == 0);
                let token = 656 + if indexer { 132 } else { 0 };
                demand.kind = AttentionClass::Mla;
                demand.experts = None;
                demand.context_indexer = indexer;
                demand.kv_unit = KvDemand { unit_bytes_whole: token * 64, unit_bytes_split: [token * 64; 2],
                    unit_bytes_context: Some([token * 32; 2]) };
                demand.colocate = Some(if layer < 2 { layer as u16 } else { (2 + (layer - 2) / 4) as u16 });
                demand.modes = vec![LayerMode::HeadSplit, LayerMode::ContextSplit, S1, S0];
            }
            req.pool.unit_rows = 64;
            req.fixed = fixed.into_iter().enumerate().map(|(gpu, bytes)| Demand::new(gpu as u8, Category::Workspace,
                "P2 fixed", bytes + if nvfp4 { 8_685_388_318 } else { 0 }, Basis::Estimated)).collect();
            req.hops = HopSpec { storage: crate::placement::HopStorage::ReceiveSlots, row_bytes: 12_288, rows: 4096, lanes: 4, entry_gpu: 0, head_gpu: 0, terminal: TerminalHome::Replicated };
            req.attention_placement = Some(AttentionPlacement::Heads);
            let heads = solve(&req).unwrap();
            print_attention_fixture(if nvfp4 { "GLM 5.3 NVFP4" } else { "GLM 5.3 EXL3" }, AttentionPlacement::Heads, &heads);
            req.attention_placement = Some(AttentionPlacement::Context);
            let context = solve(&req).unwrap();
            print_attention_fixture(if nvfp4 { "GLM 5.3 NVFP4" } else { "GLM 5.3 EXL3" }, AttentionPlacement::Context, &context);
            let mut max_req = req.clone();
            max_req.onboard = Onboard::Layers(0);
            max_req.pool = cuteafd_core::memory_policy::MemoryPolicy::default().scoped(||
                request(2, inventory::PRO_TOTAL_BYTES - 2 * GIB, 78, 6, Onboard::Layers(0)).pool);
            max_req.pool.unit_rows = 64;
            let max_pool = solve(&max_req).unwrap().pool_tokens;
            assert!((max_pool as f64 / 1e6 - if nvfp4 { 2.20 } else { 2.52 }).abs() < 0.005);
            eprintln!("K0 GLM context max_pool={max_pool}");
            assert_eq!(context.pool_tokens, 2 << 20);
            assert_eq!(context.peer_row_bytes, 78 * (36_864 + 32_896) + 21 * 16_384);
            let used = context.items.iter().map(|items| items.iter().map(|i| i.bytes).sum::<u64>() as f64 / GIB as f64).collect::<Vec<_>>();
            let expected = if nvfp4 { [90.4, 79.4] } else { [82.3, 71.3] };
            for gpu in 0..2 { assert!((used[gpu] - expected[gpu]).abs() < 0.07, "NVFP4={nvfp4} GPU{gpu}: {}", used[gpu]); }
            assert!((heads.pool_tokens as f64 / 1e6 - if nvfp4 { 1.13 } else { 1.29 }).abs() < 0.015);
            req.attention_placement = Some(AttentionPlacement::Layers);
            // The design drops 1.386 GiB replicated operands, half from each GPU.
            for d in &mut req.fixed { d.bytes -= (1_287_508_185 + 200_991_168) / 2; }
            let layers = solve(&req).unwrap();
            print_attention_fixture(if nvfp4 { "GLM 5.3 NVFP4" } else { "GLM 5.3 EXL3" }, AttentionPlacement::Layers, &layers);
            let mut max_req = req.clone();
            max_req.onboard = Onboard::Layers(0);
            max_req.pool = cuteafd_core::memory_policy::MemoryPolicy::default().scoped(||
                request(2, inventory::PRO_TOTAL_BYTES - 2 * GIB, 78, 6, Onboard::Layers(0)).pool);
            max_req.pool.unit_rows = 64;
            let max_pool = solve(&max_req).unwrap().pool_tokens;
            eprintln!("K0 GLM layers max_pool={max_pool}");
            assert_eq!(max_pool, if nvfp4 { 2_471_424 } else { 2_808_000 });
            let records = layers.items.iter().map(|items| items.iter().find(|i| i.group == "records").unwrap().bytes / (2 << 20)).collect::<Vec<_>>();
            let k = layers.layers.iter().position(|l| l.mode == S0).unwrap();
            eprintln!("K0 GLM layers switch={k} hops={}", layers.hops.len());
            assert!(layers.layers[..k].iter().all(|l| l.mode == S1));
            assert!(layers.layers[k..].iter().all(|l| l.mode == S0));
            eprintln!("K0 GLM layers records={records:?}");
            let used = layers.items.iter().map(|items| items.iter().map(|i| i.bytes).sum::<u64>() as f64 / GIB as f64).collect::<Vec<_>>();
            eprintln!("K0 GLM layers used={used:?}");
            let expected = if nvfp4 { [84.32, 81.77] } else { [76.23, 73.68] };
            for gpu in 0..2 { assert!((used[gpu] - expected[gpu]).abs() < 0.01); }
        }
    });
}


#[test]
fn section_6_v4_and_glm_flash_memory_savings() {
    let records = (2u64 << 20) * 11 * (528 + 512 + 33);
    let compact = (2u64 << 20) * 11 * (528 + 33);
    assert!((records as f64 / GIB as f64 - 23.05).abs() < 0.01);
    let staging = ContextBuffers { staging_unit_bytes: 256 * 528 + 64 * 132,
        staging_unit_rows: 256, compiled_extent: 1 << 20, ..Default::default() }.demands().unwrap()[0].bytes;
    let exchange = 4 * 64 * (2 * 32_768 + 32_896 + 2 * 4_096) + 4 * 3 * 16;
    let freed = (records - compact / 2 - staging - exchange) as f64 / GIB as f64;
    assert!((freed - 15.9).abs() < 0.05);
    let hop = 2 * 2 * 4096 * 32_784;
    let layers_freed = [(records - compact * 5 / 11 - hop) as f64 / GIB as f64,
        (records - compact * 6 / 11 - hop) as f64 / GIB as f64];
    assert!((layers_freed[0] - 17.1).abs() < 0.05 && (layers_freed[1] - 16.0).abs() < 0.05);
    assert!((98.6 - freed - 82.7).abs() < 0.07 && (99.4 - freed - 83.5).abs() < 0.07);
}


fn print_attention_fixture(family: &str, mode: AttentionPlacement, placement: &Placement) {
    let fixed = placement.items.iter().map(|items| items.iter()
        .filter(|i| i.group != "records" && i.category != Category::Experts)
        .map(|i| i.bytes).sum::<u64>()).collect::<Vec<_>>();
    eprintln!("K0 {family} {mode}: pool={} onboard={} fixed={fixed:?}", placement.pool_tokens, placement.onboard_layers);
}

#[test]
fn section_6_tp2_counts_use_exact_pages_and_real_layer_ownership() {
    cuteafd_core::memory_policy::MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
        // Calibrated section-six admission model, not a runtime executor: the P4
        // table supplies per-half bytes and slack; geometry supplies exact pages.
        for (name, count, c4, dim, state, half, pairs, slack, expected) in [
            ("V4 Flash", 43usize, 21usize, 4096u64, 2.048f64, 1.594f64, 36usize, 0.074110f64, [36, 38, 38]),
            ("V4 Pro", 61, 30, 7168, 2.487, 2.9921875, 10, 0.734058, [10, 11, 12]),
        ] {
            let available = inventory::PRO_TOTAL_BYTES - 2 * GIB;
            let mut req = request(2, available, count, 4, Onboard::Auto);
            req.executor = CONTEXT;
            req.pool_overhead = vec![0; 2];
            req.context_buffers = ContextBuffers { staging_unit_bytes: 45_888, staging_unit_rows: 256,
                query_row_bytes: if dim == 4096 { 32_768 } else { 65_536 },
                partial_row_bytes: if dim == 4096 { 32_896 } else { 65_792 },
                candidate_row_bytes: if dim == 4096 { 4_096 } else { 8_192 },
                compiled_extent: 1 << 20, decode_rows: 64, lanes: 2, workspace_bytes: 0 };
            req.hops = HopSpec { storage: crate::placement::HopStorage::ReceiveSlots, row_bytes: 4 * dim * 2 + 16, rows: 4096, lanes: 2, entry_gpu: 0, head_gpu: 0, terminal: TerminalHome::Replicated };
            let half = (half * GIB as f64) as u64;
            let state_unit = (state * GIB as f64 / count as f64) as u64;
            for (i, layer) in req.layers.iter_mut().enumerate() {
                // Official configs: C4 layers 2,4,...; Pro begins with two C128.
                let ratio = if i >= 2 && i % 2 == 0 { 4 } else if name == "V4 Pro" || i >= 2 { 128 } else { 0 };
                let unit = crate::serving_capacity::deepseek_v4_layer_unit_bytes(ratio);
                layer.kv_unit = KvDemand { unit_bytes_whole: unit, unit_bytes_split: [unit; 2],
                    unit_bytes_context: (ratio == 4).then_some([unit / 2; 2]) };
                layer.context_indexer = ratio == 4;
                layer.fixed_bytes = ModeBytes::replicated(state_unit);
                layer.modes = vec![LayerMode::HeadSplit, LayerMode::ContextSplit, S0, S1];
                layer.experts = (i >= 2).then_some(ExpertCost { whole: Bytes2::default(),
                    half: [Bytes2 { resident: half, staging: 0 }; 2], tp2: true, whole_supported: true, spark_ok: true });
            }
            assert_eq!(req.layers.iter().filter(|l| l.context_indexer).count(), c4);
            let records = req.layers.iter().map(|l| l.kv_unit.unit_bytes_whole).sum::<u64>() * 8192;
            let base = available - records - state_unit * count as u64 - pairs as u64 * half - (slack * GIB as f64) as u64;
            req.fixed = (0..2).map(|gpu| Demand::new(gpu, Category::Workspace, "P4 adjusted fixed", base, Basis::Estimated)).collect();
            for (mode, layers) in [AttentionPlacement::Heads, AttentionPlacement::Context, AttentionPlacement::Layers].into_iter().zip(expected) {
                req.attention_placement = Some(mode);
                let p = solve(&req).unwrap();
                print_attention_fixture(name, mode, &p);
                assert_eq!(p.pool_tokens, 2 << 20);
                assert_eq!(p.onboard_layers, layers, "{name} {mode}");
                let kv = p.items.iter().map(|items| items.iter().filter(|i| i.group == "records").map(|i| i.bytes).sum::<u64>()).collect::<Vec<_>>();
                eprintln!("K0 {name} {mode}: kv={kv:?} hops={}", p.hops.len());
                if mode == AttentionPlacement::Layers {
                    let k = p.layers.iter().position(|l| l.mode == S1).unwrap_or(p.layers.len());
                    eprintln!("K0 {name} layers switch={k}");
                    assert!(p.layers[..k].iter().all(|l| l.mode == S0));
                    assert!(p.layers[k..].iter().all(|l| l.mode == S1));
                }
            }
        }
        // GLM Flash P6 hypothetical TP2 admission: current production has no
        // such executor. Compact pages on 11 MLA owners; KDA remains split.
        let mut req = request(2, inventory::PRO_TOTAL_BYTES - 2 * GIB, 45, 4, Onboard::Auto);
        req.executor = CONTEXT;
        req.layers_first_gpu = 1;
        req.pool_overhead = vec![0; 2];
        req.context_buffers = ContextBuffers { staging_unit_bytes: 256 * 528 + 64 * 132, staging_unit_rows: 256,
            query_row_bytes: 32_768, partial_row_bytes: 32_896, candidate_row_bytes: 4_096,
            compiled_extent: 1 << 20, decode_rows: 64, lanes: 2, workspace_bytes: 0 };
        req.hops = HopSpec { storage: crate::placement::HopStorage::ReceiveSlots, row_bytes: 32_784, rows: 4096, lanes: 2, entry_gpu: 0, head_gpu: 0, terminal: TerminalHome::Replicated };
        for (i, layer) in req.layers.iter_mut().enumerate() {
            let mla = i % 4 == 3;
            layer.kind = if mla { AttentionClass::Mla } else { AttentionClass::Kda };
            layer.kv_unit = if mla { KvDemand { unit_bytes_whole: 256 * 561, unit_bytes_split: [256 * 1073; 2],
                unit_bytes_context: Some([256 * 561 / 2; 2]) } } else { KvDemand::default() };
            layer.context_indexer = mla;
            layer.modes = if mla { vec![LayerMode::HeadSplit, LayerMode::ContextSplit, S0, S1] }
                else { vec![LayerMode::HeadSplit] };
            layer.experts = (i >= 3).then_some(ExpertCost { whole: Bytes2::default(),
                half: [Bytes2 { resident: (115.59 * GIB as f64 / 42.0 / 2.0) as u64, staging: 0 }; 2], tp2: true, whole_supported: true, spark_ok: true });
        }
        req.fixed = [20_100_569_073, 15_815_582_073].into_iter().enumerate().map(|(gpu, bytes)|
            Demand::new(gpu as u8, Category::Workspace, "P2 fixed", bytes, Basis::Estimated)).collect();
        let spark_req = req.clone();
        for (mode, layers) in [(AttentionPlacement::Heads, 37), (AttentionPlacement::Context, 42), (AttentionPlacement::Layers, 42)] {
            req.attention_placement = Some(mode);
            let p = solve(&req).unwrap();
            print_attention_fixture("GLM Flash", mode, &p);
            let kv = p.items.iter().map(|items| items.iter().filter(|i| i.group == "records").map(|i| i.bytes).sum::<u64>()).collect::<Vec<_>>();
            eprintln!("K0 GLM Flash {mode}: kv={kv:?} hops={}", p.hops.len());
            assert_eq!(p.pool_tokens, 2 << 20);
            assert_eq!(p.onboard_layers, layers);
            if mode == AttentionPlacement::Layers {
                let k = p.layers.iter().position(|l| l.mode == S0).unwrap();
                eprintln!("K0 GLM Flash layers switch={k}");
            }
        }
        let mut free_req = spark_req;
        free_req.inventory.spark_ranks = 0;
        for mode in [AttentionPlacement::Context, AttentionPlacement::Layers] {
            free_req.attention_placement = Some(mode);
            let p = solve(&free_req).unwrap();
            assert_eq!(p.onboard_layers, 42);
            assert!(p.pool_tokens >= 2 << 20);
            print_attention_fixture("GLM Flash Spark-free", mode, &p);
        }
    });
}


#[test]
fn context_pool_rounding_never_crosses_floor_and_explicit_units_are_even() {
    let mut req = request(2, GIB, 1, 4, Onboard::Layers(0));
    req.executor = CONTEXT;
    req.attention_placement = Some(AttentionPlacement::Context);
    req.pool_overhead = vec![0; 2];
    req.pool.unit_rows = 1;
    req.pool.compiled_context = 3;
    req.pool.context = crate::placement::planner::Context::pinned(3);
    req.pool.floor = 3;
    req.pool.target = 3;
    req.pool.ceiling = 3;
    req.layers[0].kv_unit = KvDemand { unit_bytes_whole: 2, unit_bytes_split: [2; 2], unit_bytes_context: Some([1; 2]) };
    req.layers[0].modes.push(LayerMode::ContextSplit);
    req.layers[0].experts = None;
    assert!(matches!(solve(&req), Err(PlacementError::BelowFloor { pool: 2, .. })));
    req.pool.floor = 1;
    req.pool.requested = Some(3);
    assert!(matches!(solve(&req), Err(PlacementError::Inventory(_))));
}


#[test]
fn qwen4_moe_executor_registers_2rtx_layers_and_hops_while_staying_planned() {
    let executor = families::executor("qwen4_moe").unwrap();
    assert_eq!(executor.modes, &[W0, W1]);
    assert_eq!(executor.attention_default(), AttentionPlacement::Layers);
    assert!(executor.hops);
    assert!(executor.runs(W0) && executor.runs(W1));
    for mode in [S0, S1, LayerMode::HeadSplit, LayerMode::ContextSplit] {
        assert!(!executor.runs(mode), "{mode:?}");
    }
    assert_eq!(executor.check_attention(None, 2, true).unwrap(), AttentionPlacement::Layers);
    assert_eq!(executor.check_attention(Some(AttentionPlacement::Layers), 2, true).unwrap(), AttentionPlacement::Layers);
    assert_eq!(executor.check_attention(None, 1, false).unwrap(), AttentionPlacement::Heads);
    assert!(matches!(executor.check_attention(Some(AttentionPlacement::Context), 2, true),
        Err(PlacementError::AttentionPlacement { family: "qwen4_moe", mode: AttentionPlacement::Context, .. })));
    assert!(matches!(executor.check_attention(Some(AttentionPlacement::Layers), 1, false),
        Err(PlacementError::AttentionPlacement { family: "qwen4_moe", mode: AttentionPlacement::Layers, .. })));
    assert!(matches!(executor.check_attention(Some(AttentionPlacement::Layers), 2, false),
        Err(PlacementError::AttentionPlacement { family: "qwen4_moe", mode: AttentionPlacement::Layers, .. })));

    let family = crate::plan::family::registry().iter().copied()
        .find(|entry| entry.id() == executor.family).unwrap();
    assert_eq!(family.runtime(), crate::plan::RuntimeStatus::Planned);

    let mut req = request(1, 20 * GIB, 2, 0, Onboard::Auto);
    req.executor = executor;
    let local = solve(&req).unwrap();
    assert!(local.layers.iter().all(|layer| layer.mode == W0));
    assert!(local.hops.is_empty());
    executor.check(&local).unwrap();
    for mode in [S0, S1, LayerMode::HeadSplit, LayerMode::ContextSplit] {
        let mut unsupported = local.clone();
        unsupported.layers[0].mode = mode;
        assert!(matches!(executor.check(&unsupported),
            Err(PlacementError::UnsupportedMode { family: "qwen4_moe", layer: 0, mode: refused }) if refused == mode));
    }

    // Shared ExecutorModes::draft_experts check: QWEN4_MOE permits Whole rank-0 draft
    // experts with non-empty fingerprints, and refuses TP2, GPU1, Spark, mismatched mode,
    // missing fingerprints, or zero arena bytes. Families with draft_experts=&[] refuse all.
    assert_eq!(executor.draft_experts, &[ExpertHome::RtxWhole { gpu: 0 }]);
    let valid_draft = DraftExpertPlacement {
        mode: W0,
        experts: ExpertHome::RtxWhole { gpu: 0 },
        layers: vec![40],
        arena_bytes: 805_503_488,
        unit_map_fingerprints: vec!["layer40-u4-fp".into()],
    };
    let mut with_draft = local.clone();
    with_draft.draft_experts = Some(valid_draft.clone());
    executor.check(&with_draft).unwrap();
    for bad in [
        DraftExpertPlacement { experts: ExpertHome::RtxTp2, ..valid_draft.clone() },
        DraftExpertPlacement { experts: ExpertHome::RtxWhole { gpu: 1 }, mode: W1, ..valid_draft.clone() },
        DraftExpertPlacement { experts: ExpertHome::Spark, ..valid_draft.clone() },
        DraftExpertPlacement { mode: W1, ..valid_draft.clone() },
        DraftExpertPlacement { layers: vec![], unit_map_fingerprints: vec![], ..valid_draft.clone() },
        DraftExpertPlacement { arena_bytes: 0, ..valid_draft.clone() },
        DraftExpertPlacement { unit_map_fingerprints: vec![], ..valid_draft.clone() },
        DraftExpertPlacement { unit_map_fingerprints: vec![String::new()], ..valid_draft.clone() },
    ] {
        let mut p = local.clone();
        p.draft_experts = Some(bad);
        assert!(matches!(executor.check(&p), Err(PlacementError::UnsupportedDraftExperts { family: "qwen4_moe", .. })));
    }
    assert!(matches!(families::QWEN4.check(&with_draft),
        Err(PlacementError::UnsupportedDraftExperts { family: "qwen4", .. })));
    assert!(matches!(families::DEEPSEEK_V41.check(&with_draft),
        Err(PlacementError::UnsupportedDraftExperts { family: "deepseek_v41", .. })));
}

#[test]
fn qwen4_moe_2rtx_layer_placement_and_tp2_pass_executor_check() {
    let executor = families::executor("qwen4_moe").unwrap();
    let mut req = request(2, 96 * GIB, 4, 0, Onboard::Auto);
    req.executor = executor;
    req.attention_placement = None;
    req.policy.ownership = LayerOwnership::NonemptyRanges;
    req.pool_overhead = vec![0; 2];
    req.hops = HopSpec { terminal: TerminalHome::AttentionOwner, ..MHC };
    for (i, layer) in req.layers.iter_mut().enumerate() {
        layer.kv_unit = ModeBytes::replicated(UNIT / 4).into();
        layer.kind = if i % 4 == 3 { AttentionClass::Gqa } else { AttentionClass::Gdn };
        layer.modes = vec![W0, W1];
        layer.experts = None;
    }
    let dual = solve(&req).unwrap();
    assert_eq!(dual.attention_placement, AttentionPlacement::Layers);
    assert_eq!(dual.layers.iter().map(|l| l.mode).collect::<Vec<_>>(), [W0, W0, W1, W1]);
    assert_eq!(dual.hops.len(), 2);
    assert_eq!((dual.hops[0].at, dual.hops[0].from, dual.hops[0].to, dual.hops[0].kind),
        (HopPoint::BeforeLayer(2), 0, 1, HopKind::Boundary));
    assert_eq!((dual.hops[1].at, dual.hops[1].from, dual.hops[1].to, dual.hops[1].kind),
        (HopPoint::Exit, 1, 0, HopKind::Boundary));
    executor.check(&dual).unwrap();

    // 2-RTX with TP2 routed experts keeps whole-layer owner modes + hops and ExpertHome::RtxTp2.
    let mut tp2_req = tp2_request([44 * GIB; 2], Onboard::Auto);
    tp2_req.executor = executor;
    tp2_req.attention_placement = Some(AttentionPlacement::Layers);
    tp2_req.policy.ownership = LayerOwnership::NonemptyRanges;
    tp2_req.hops = HopSpec { terminal: TerminalHome::AttentionOwner, ..MHC };
    for layer in &mut tp2_req.layers {
        layer.modes = vec![W0, W1];
    }
    let dual_tp2 = solve(&tp2_req).unwrap();
    assert_eq!(dual_tp2.attention_placement, AttentionPlacement::Layers);
    assert!(dual_tp2.tp2.is_some());
    assert!(dual_tp2.layers.iter().any(|l| l.mode == W0));
    assert!(dual_tp2.layers.iter().any(|l| l.mode == W1));
    assert!(dual_tp2.layers[..dual_tp2.onboard_layers].iter().all(|l| l.experts == ExpertHome::RtxTp2));
    assert_eq!(dual_tp2.hops.len(), 2);
    assert!(matches!(dual_tp2.hops[0].at, HopPoint::BeforeLayer(_)));
    assert_eq!(dual_tp2.hops[1].at, HopPoint::Exit);
    executor.check(&dual_tp2).unwrap();

    for mode in [S0, S1, LayerMode::HeadSplit, LayerMode::ContextSplit] {
        let mut unsupported = dual.clone();
        unsupported.layers[2].mode = mode;
        assert!(matches!(executor.check(&unsupported),
            Err(PlacementError::UnsupportedMode { family: "qwen4_moe", layer: 2, mode: refused }) if refused == mode));
    }
}

#[test]
fn auto_cannot_flip_to_an_unqualified_executor_mode() {
    for executor in families::EXECUTORS {
        let mut req = request(2, 20 * GIB, 2, 4, Onboard::Auto);
        req.executor = executor;
        let terminal = |mode| if (mode == AttentionPlacement::Layers && !executor.runs(S0))
            || (mode == AttentionPlacement::Heads && !executor.runs(LayerMode::HeadSplit)
                && !executor.runs(LayerMode::ContextSplit) && !executor.runs(S0)) {
            TerminalHome::AttentionOwner
        } else { TerminalHome::Replicated };
        req.hops.terminal = terminal(executor.attention_default());
        for layer in &mut req.layers {
            layer.modes = vec![LayerMode::HeadSplit, LayerMode::ContextSplit, S0, S1, W0, W1];
            layer.kv_unit = KvDemand { unit_bytes_whole: UNIT, unit_bytes_split: [UNIT; 2], unit_bytes_context: Some([UNIT / 2; 2]) };
        }
        req.pool_overhead = vec![0; 2];
        let auto = solve(&req).unwrap();
        req.attention_placement = Some(AttentionPlacement::Heads);
        req.hops.terminal = terminal(AttentionPlacement::Heads);
        let heads = solve(&req).unwrap();
        req.hops.terminal = terminal(executor.attention_default());
        req.policy.attention.clear();
        if executor.attention_default() != AttentionPlacement::Heads {
            // A recorded non-heads default is not a flip: auto runs it outright.
            req.attention_placement = Some(executor.attention_default());
            assert_eq!(auto, solve(&req).unwrap(), "{}", executor.family);
        } else if executor.check_attention(Some(AttentionPlacement::Layers), 2, true).is_err() {
            assert_eq!(auto, heads, "{}", executor.family);
        } else {
            assert!(auto.pool_tokens >= heads.pool_tokens);
        }
        assert!(auto.layers.iter().all(|l| executor.runs(l.mode)));
        assert!(auto.attention_by_kind.iter().all(|(_, mode)|
            executor.check_attention(Some(*mode), 2, true).is_ok()));
    }
}

#[test]
fn mixed_memory_flips_are_explicit_in_plan_and_summary() {
    let mut req = request(2, 15 * UNIT / 4, 3, 4, Onboard::Auto);
    req.pool_overhead = vec![0; 2];
    req.executor = CONTEXT;
    req.context_buffers = ContextBuffers { query_row_bytes: 64, partial_row_bytes: 128,
        decode_rows: 1, lanes: 1, ..ContextBuffers::default() };
    req.layers[0].kind = AttentionClass::Mla;
    req.layers[0].kv_unit = KvDemand { unit_bytes_whole: UNIT, unit_bytes_split: [UNIT; 2], unit_bytes_context: Some([UNIT / 2; 2]) };
    req.layers[0].modes = vec![LayerMode::HeadSplit, LayerMode::ContextSplit];
    req.layers[1].kind = AttentionClass::Dsa;
    req.layers[1].kv_unit = KvDemand { unit_bytes_whole: UNIT / 4, unit_bytes_split: [UNIT / 4; 2], unit_bytes_context: None };
    req.layers[1].modes = vec![LayerMode::HeadSplit, S0, S1];
    req.layers[2] = req.layers[1].clone();
    req.pool.target = 1024;
    req.pool.max = Some(1024);
    req.pool.floor = 1;
    for layer in &mut req.layers { layer.experts = None; }
    let mixed = solve(&req).unwrap();
    assert_eq!(mixed.pool_tokens, 1024);
    assert_eq!(mixed.attention_by_kind, [(AttentionClass::Mla, AttentionPlacement::Context), (AttentionClass::Dsa, AttentionPlacement::Layers)]);
    assert!(mixed.summary().contains("mixed (Mla=context, Dsa=layers)"));
    assert_eq!(mixed.peer_row_bytes, 192);
    // If the Dsa flip alone reaches an odd-unit target, pruning the Mla
    // context stepping stone recovers the unit and removes its peer traffic.
    req.pool.target = 768;
    req.pool.max = Some(768);
    let pruned = solve(&req).unwrap();
    assert_eq!(pruned.pool_tokens, 768);
    assert_eq!(pruned.attention_by_kind, [(AttentionClass::Mla, AttentionPlacement::Heads), (AttentionClass::Dsa, AttentionPlacement::Layers)]);
    assert_eq!(pruned.peer_row_bytes, 0);
    // Beyond the available pool, removing context leaves the final four-unit
    // pool unchanged; the equal-pool stepping stone must still be pruned.
    for gpu in &mut req.inventory.gpus {
        gpu.baseline = Baseline::Measured { free_bytes: 5 * UNIT };
    }
    req.pool.target = 1280;
    req.pool.ceiling = req.pool.target;
    let pruned = solve(&req).unwrap();
    assert_eq!(pruned.pool_tokens, 1024);
    assert_eq!(pruned.attention_by_kind, [(AttentionClass::Mla, AttentionPlacement::Heads), (AttentionClass::Dsa, AttentionPlacement::Layers)]);
    assert_eq!(pruned.peer_row_bytes, 0);
}


#[test]
fn measured_per_kind_policy_interleaves_owned_mla_and_partitioned_kda() {
    let mut req = request(2, 32 * GIB, 8, 4, Onboard::Auto);
    req.executor = CONTEXT;
    req.pool_overhead = vec![0; 2];
    req.policy.attention = vec![(AttentionClass::Mla, AttentionPlacement::Layers),
        (AttentionClass::Kda, AttentionPlacement::Heads)];
    req.policy.ownership = LayerOwnership::Alternating;
    req.layers_first_gpu = 1;
    for (index, layer) in req.layers.iter_mut().enumerate() {
        layer.experts = None;
        layer.kind = if index % 2 == 0 { AttentionClass::Mla } else { AttentionClass::Kda };
        layer.kv_unit = if index % 2 == 0 { ModeBytes::replicated(UNIT).into() } else { KvDemand::default() };
        layer.modes = if index % 2 == 0 { vec![LayerMode::HeadSplit, S0, S1] } else { vec![LayerMode::HeadSplit] };
    }
    req.layers[0].colocate = Some(7);
    req.layers[4].colocate = Some(7);
    let placed = solve(&req).unwrap();
    assert_eq!(placed.layers.iter().map(|layer| layer.mode).collect::<Vec<_>>(),
        [S1, LayerMode::HeadSplit, S0, LayerMode::HeadSplit, S1, LayerMode::HeadSplit, S1, LayerMode::HeadSplit]);
    assert_eq!(placed.attention_placement, AttentionPlacement::Layers);
    assert_eq!(placed.attention_by_kind, req.policy.attention);
    assert!(placed.hops.iter().filter(|hop| hop.at != HopPoint::Entry)
        .all(|hop| matches!(hop.at, HopPoint::AfterAttention(index) if index % 2 == 0)));
    // A policy is still strict when memory is short, not silently changed to context/heads.
    req.inventory.gpus.iter_mut().for_each(|gpu| gpu.baseline = Baseline::Measured { free_bytes: 2 * UNIT });
    assert!(solve(&req).is_err());
    // Explicit heads bypasses the recorded auto policy for reference measurements.
    req.attention_placement = Some(AttentionPlacement::Heads);
    req.inventory.gpus.iter_mut().for_each(|gpu| gpu.baseline = Baseline::Measured { free_bytes: 32 * GIB });
    assert!(solve(&req).unwrap().layers.iter().all(|layer| layer.mode == LayerMode::HeadSplit));
}

#[test]
fn measured_kind_does_not_flip_even_when_context_would_grow_the_pool() {
    let mut req = request(2, GIB, 1, 4, Onboard::Auto);
    req.executor = CONTEXT;
    req.pool_overhead = vec![0; 2];
    req.pool.target = 2 << 20;
    req.pool.ceiling = req.pool.target;
    req.pool.floor = 256;
    req.layers[0].experts = None;
    req.layers[0].kind = AttentionClass::Mla;
    req.layers[0].modes = vec![LayerMode::HeadSplit, LayerMode::ContextSplit];
    req.layers[0].kv_unit = KvDemand { unit_bytes_whole: UNIT, unit_bytes_split: [UNIT; 2],
        unit_bytes_context: Some([UNIT / 2; 2]) };
    req.policy.attention = vec![(AttentionClass::Mla, AttentionPlacement::Heads)];
    let measured = solve(&req).unwrap();
    assert_eq!(measured.pool_tokens, 65_536);
    assert_eq!(measured.layers[0].mode, LayerMode::HeadSplit);
    req.policy.attention.clear();
    let memory_driven = solve(&req).unwrap();
    assert!(memory_driven.pool_tokens > measured.pool_tokens);
    assert_eq!(memory_driven.layers[0].mode, LayerMode::ContextSplit);
}

#[test]
fn per_kind_attention_policy_is_strict_only_on_peer_tp2() {
    let mut req = request(2, 32 * GIB, 1, 4, Onboard::Auto);
    req.policy.attention = vec![(AttentionClass::Mla, AttentionPlacement::Context)];
    req.layers[0].kind = AttentionClass::Mla;
    assert!(matches!(solve(&req), Err(PlacementError::AttentionPlacement { .. })));
    req.inventory.peer_access = false;
    req.hops.terminal = TerminalHome::AttentionOwner;
    assert!(solve(&req).is_ok(), "no-peer layout retains the legacy single-device policy");
    req.inventory.peer_access = true;
    req.policy.attention.push(req.policy.attention[0]);
    assert!(matches!(solve(&req), Err(PlacementError::Inventory(_))));
}

#[test]
fn contiguous_layer_switch_keeps_groups_and_breaks_equal_bytes_by_pool() {
    let mut req = request(2, 32 * GIB, 4, 4, Onboard::Auto);
    req.executor = CONTEXT;
    req.attention_placement = Some(AttentionPlacement::Layers);
    req.pool_overhead = vec![0; 2];
    for layer in &mut req.layers {
        layer.experts = None;
        layer.modes = vec![LayerMode::HeadSplit, S0, S1];
        layer.kv_unit = ModeBytes::replicated(UNIT / 4).into();
    }
    req.layers[1].colocate = Some(7);
    req.layers[2].colocate = Some(7);
    // k=1 and k=3 have equal largest owned bytes; the asymmetric fixed
    // demand makes GPU1's larger suffix worse, so choose k=3.
    // Explicit paired declaration keeps these asymmetric bytes in secondary fit.
    req.fixed = [0, 8 * GIB].into_iter().enumerate().map(|(gpu, bytes)|
        Demand::new(gpu as u8, Category::Workspace, "rank fixed", bytes, Basis::Exact)).collect();
    let p = solve(&req).unwrap();
    assert_eq!(p.layers.iter().map(|l| l.mode).collect::<Vec<_>>(), [S0, S0, S0, S1]);
    req.fixed.clear();
    let p = solve(&req).unwrap();
    assert_eq!(p.layers.iter().map(|l| l.mode).collect::<Vec<_>>(), [S0, S1, S1, S1]);
}


fn conditional_request() -> PlacementRequest {
    let mut req = request(2, 44 * GIB, 0, 4, Onboard::Auto);
    req.movables.push(Movable { id: MovableId::Drafter, parts: vec![MovablePart::new(Bytes2 { resident: 3 * GIB, staging: 0 }, ResidentWeights(3 * GIB))],
        allowed: vec![0, 1], expert_arena: false, conditional: vec![MovableDemands { placement_gpu: 1,
            demands: vec![Demand::new(0, Category::Workspace, "bridge", GIB, Basis::Formula),
                Demand::new(1, Category::Transport, "controls", 256, Basis::Exact)] }] });
    req
}

fn group_bytes(p: &Placement, gpu: usize, group: &str) -> u64 {
    p.items[gpu].iter().filter(|i| i.group == group).map(|i| i.bytes).sum()
}

#[test]
fn fixed_and_conditional_lifetimes_survive_without_changing_admission() {
    use cuteafd_core::memory_layout::ItemLifetime::{PostReadyReserve, ReadyResident};
    let mut req = conditional_request();
    req.movables[0].allowed = vec![1];
    req.fixed.push(Demand::new(0, Category::Reserved, "fixed reserve", 20 * GIB, Basis::Formula));
    let resident = solve(&req).unwrap();
    req.fixed[0].lifetime = PostReadyReserve;
    req.movables[0].conditional[0].demands[0].lifetime = PostReadyReserve;
    let reserved = solve(&req).unwrap();
    assert_eq!(reserved.pool_tokens, resident.pool_tokens);
    assert!(reserved.pool_tokens < solve(&conditional_request()).unwrap().pool_tokens);
    for (gpu, group, lifetime) in [(0, "fixed reserve", PostReadyReserve),
            (0, "bridge", PostReadyReserve), (1, "controls", ReadyResident)] {
        let item = reserved.items[gpu].iter().find(|i| i.group == group).unwrap();
        assert_eq!(item.lifetime, lifetime);
    }
    let mut normalized = reserved;
    for items in &mut normalized.items {
        for item in items { item.lifetime = ReadyResident; }
    }
    assert_eq!(normalized, resident);
    req.fixed[0].bytes = 45 * GIB;
    assert!(matches!(solve(&req), Err(PlacementError::Mandatory { gpu: 0, .. })));
}

#[test]
fn conditional_movable_charges_only_selected_home_and_all_affected_devices() {
    let mut req = conditional_request();
    req.movables[0].allowed = vec![0]; // Dormant GPU1 inventory is legal.
    let local = solve(&req).unwrap();
    assert_eq!(local.movables, [(MovableId::Drafter, 0)]);
    assert_eq!(group_bytes(&local, 0, "bridge"), 0);
    assert_eq!(group_bytes(&local, 1, "controls"), 0);
    req.movables[0].allowed = vec![0, 1];
    req.inventory.gpus[1].baseline = Baseline::Measured { free_bytes: 60 * GIB };
    assert_eq!(solve(&req).unwrap().movables, [(MovableId::Drafter, 1)]);
    req.movables[0].allowed = vec![1];
    let remote = solve(&req).unwrap();
    assert_eq!(remote.movables, [(MovableId::Drafter, 1)]);
    assert_eq!(group_bytes(&remote, 0, "bridge"), GIB);
    assert_eq!(group_bytes(&remote, 1, "controls"), 256);
    assert_eq!(group_bytes(&remote, 1, "Drafter"), 3 * GIB);
}

#[test]
fn conditional_movable_ties_are_deterministic_and_following_costs_accumulate_once() {
    let mut req = conditional_request();
    req.movables[0].conditional = vec![MovableDemands { placement_gpu: 0, demands: vec![] },
        MovableDemands { placement_gpu: 1, demands: vec![] }];
    let first = solve(&req).unwrap();
    assert_eq!(first.movables, [(MovableId::Drafter, 0)]);
    req.movables[0].allowed.reverse();
    assert_eq!(solve(&req).unwrap(), first);
    req.movables[0].conditional.clear();
    assert_eq!(solve(&req).unwrap(), first);
    let mut another = conditional_request().movables.remove(0);
    another.id = MovableId::Vision;
    another.allowed = vec![1];
    req.movables.push(another);
    let placed = solve(&req).unwrap();
    assert_eq!(placed.movables, [(MovableId::Drafter, 0), (MovableId::Vision, 1)]);
    assert_eq!(group_bytes(&placed, 0, "bridge"), GIB);
    assert_eq!(group_bytes(&placed, 1, "controls"), 256);
}

#[test]
fn conditional_movable_bridge_pressure_falls_back_before_pool_admission() {
    let mut req = conditional_request();
    req.inventory.gpus[1].baseline = Baseline::Measured { free_bytes: 60 * GIB };
    req.movables[0].conditional[0].demands[0].bytes = 43 * GIB;
    let placed = solve(&req).unwrap();
    assert_eq!(placed.movables, [(MovableId::Drafter, 0)]);
    assert_eq!(group_bytes(&placed, 0, "bridge"), 0);
    req.movables[0].allowed = vec![1];
    assert!(matches!(solve(&req), Err(PlacementError::BelowFloor { .. })));
    req.movables[0].allowed = vec![0, 1];
    req.pool.requested = Some(2 << 20);
    assert_eq!(solve(&req).unwrap().movables, [(MovableId::Drafter, 0)]);
    req.movables[0].allowed = vec![1];
    assert!(matches!(solve(&req), Err(PlacementError::PoolDoesNotFit { .. })));
    req.movables[0].conditional[0].demands[0].bytes = 45 * GIB;
    assert!(matches!(solve(&req), Err(PlacementError::Mandatory { gpu: 0, what }) if what.contains("bridge")));
    req.movables[0].allowed = vec![0, 1];
    req.movables[0].parts[0].memory.resident = 61 * GIB;
    assert!(matches!(solve(&req), Err(PlacementError::Mandatory { .. })));
}

#[test]
fn conditional_movable_validates_keys_destinations_and_checked_sums() {
    let req = conditional_request();
    let mut invalid = req.clone();
    let duplicate = invalid.movables[0].conditional[0].clone();
    invalid.movables[0].conditional.push(duplicate);
    assert!(matches!(solve(&invalid), Err(PlacementError::Inventory(_))));
    invalid = req.clone();
    invalid.movables[0].conditional[0].placement_gpu = 2;
    assert!(matches!(solve(&invalid), Err(PlacementError::Inventory(_))));
    invalid = req.clone();
    invalid.movables[0].conditional[0].demands[0].gpu = 2;
    assert!(matches!(solve(&invalid), Err(PlacementError::Inventory(_))));
    invalid = req;
    invalid.movables[0].allowed = vec![1];
    invalid.movables[0].conditional[0].demands[0].bytes = u64::MAX;
    invalid.movables[0].conditional[0].demands.push(Demand::new(0, Category::Workspace, "overflow", 1, Basis::Exact));
    assert!(matches!(solve(&invalid), Err(PlacementError::Overflow(_))));
}

#[test]
fn conditional_movable_preserves_arena_peak_and_strict_pool() {
    let mut req = conditional_request();
    req.movables[0].allowed = vec![1];
    req.movables[0].expert_arena = true;
    req.movables[0].parts = vec![MovablePart::new(Bytes2 { resident: 3 * GIB, staging: GIB }, ResidentWeights(3 * GIB))];
    req.pool.requested = Some(2 << 20);
    let placed = solve(&req).unwrap();
    assert_eq!(placed.pool_tokens, 2 << 20);
    assert_eq!(placed.expert_ranges[1].peak_bytes, 4 * GIB + GIB / 4);
    assert_eq!(group_bytes(&placed, 1, "Drafter"), 0);
    req.pool.requested = Some(4 << 20);
    assert!(matches!(solve(&req), Err(PlacementError::PoolDoesNotFit { .. })));
}

#[test]
fn conditional_movable_selected_device_scratch_and_planned_measured_agree() {
    let mut req = conditional_request();
    // Synthetic per-SM scratch: common residency plus SM170 minimum, then
    // the exact selected-device delta (real families supply their own formula).
    req.movables[0].parts[0].memory.resident += 170 * 1024;
    req.movables[0].conditional.insert(0, MovableDemands { placement_gpu: 0,
        demands: vec![Demand::new(0, Category::Workspace, "SM188 scratch delta", (188 - 170) * 1024, Basis::Formula)] });
    req.movables[0].conditional[1].demands.push(Demand::new(1, Category::Workspace,
        "SM170 scratch delta", 0, Basis::Formula));
    for home in [0, 1] {
        req.movables[0].allowed = vec![home];
        let measured = solve(&req).unwrap();
        let mut planned = req.clone();
        for gpu in &mut planned.inventory.gpus {
            gpu.baseline = Baseline::Planned { context_bytes: 52 * GIB, loaded_bytes: 0 };
        }
        assert_eq!(solve(&planned).unwrap(), measured);
        assert_eq!(group_bytes(&measured, home as usize, if home == 0 { "SM188 scratch delta" }
            else { "SM170 scratch delta" }), u64::from(if home == 0 { 18u32 } else { 0u32 }) * 1024);
        assert_eq!(group_bytes(&measured, home as usize, "Drafter"), 3 * GIB + 170 * 1024);
    }
}

fn owner_balance_request() -> PlacementRequest {
    let mut req = request(2, 16 * GIB, 4, 4, Onboard::Auto);
    req.executor = CONTEXT;
    req.attention_placement = Some(AttentionPlacement::Layers);
    req.pool_overhead = vec![0; 2];
    for layer in &mut req.layers {
        layer.experts = None;
        layer.modes = vec![LayerMode::HeadSplit, S0, S1];
        // 2 GiB per layer at the wanted 2M pool.
        layer.kv_unit = ModeBytes::replicated(UNIT / 16).into();
    }
    req
}

fn owner_cut(req: &PlacementRequest) -> usize {
    let p = solve(req).unwrap();
    p.layers.iter().take_while(|layer| layer.mode == S0).count()
}

#[test]
fn nonempty_layer_ranges_keep_both_owners_under_extreme_entry_skew() {
    let mut req = owner_balance_request();
    req.fixed.push(Demand::new(0, Category::Weights, "entry weights", 12 * GIB, Basis::Exact));
    assert_eq!(owner_cut(&req), 0);
    req.policy.ownership = LayerOwnership::NonemptyRanges;
    assert_eq!(owner_cut(&req), 1);
    req.fixed[0].gpu = 1;
    assert_eq!(owner_cut(&req), 3);
    req.layers.truncate(1);
    assert!(matches!(solve(&req), Err(PlacementError::Inventory("no legal layer ownership boundary"))));
}

#[test]
fn layer_extra_rows_follow_the_cutover_and_reduce_available_pool() {
    let mut req = owner_balance_request();
    req.layers[1].extra = vec![LayerExtraDemand::new(Category::Tables, "side table", GIB,
        LayerResidency::Owner, Basis::Exact)];
    let first = solve(&req).unwrap();
    assert_eq!(owner_cut(&req), 2);
    assert!(first.items[0].iter().any(|i| i.category == Category::Tables && i.group == "side table" && i.bytes == GIB));
    assert!(!first.items[1].iter().any(|i| i.group == "side table"));
    req.fixed.push(Demand::new(0, Category::Weights, "entry weights", 8 * GIB, Basis::Exact));
    let moved = solve(&req).unwrap();
    assert_eq!(owner_cut(&req), 1);
    assert!(moved.items[1].iter().any(|i| i.group == "side table" && i.bytes == GIB));
    assert!(!moved.items[0].iter().any(|i| i.group == "side table"));
    req.layers[1].extra[0].bytes = 8 * GIB;
    req.fixed.clear();
    // The side table reduces physical KV capacity on its selected owner;
    // spreading the remaining records over two layers per GPU wins.
    assert_eq!(owner_cut(&req), 2);
    req.layers[0].extra = std::mem::take(&mut req.layers[1].extra);
    assert_eq!(owner_cut(&req), 1);
    req.layers[1].extra = std::mem::take(&mut req.layers[0].extra);
    req.attention_placement = Some(AttentionPlacement::Heads);
    req.layers[1].extra[0].bytes = GIB;
    assert!(matches!(solve(&req), Err(PlacementError::OwnerDemand { layer: 1, .. })));
    req.layers[1].extra[0].residency = LayerResidency::Replicated;
    let split = solve(&req).unwrap();
    assert!(split.items.iter().all(|rank| rank.iter().any(|i| i.group == "side table" && i.bytes == GIB)));
    req.inventory.gpus.iter_mut().for_each(|gpu| gpu.baseline = Baseline::Measured { free_bytes: 2 * GIB });
    req.pool.target = 2 << 20;
    req.pool.ceiling = req.pool.target;
    req.pool.floor = 1;
    let limited = solve(&req).unwrap();
    assert_eq!(limited.pool_tokens, GIB / (UNIT / 4) * 256);
    req.layers[1].extra[0].bytes = u64::MAX;
    req.layers[1].extra.push(LayerExtraDemand::new(Category::Tables, "scale", 256,
        LayerResidency::Replicated, Basis::Formula));
    assert!(matches!(solve(&req), Err(PlacementError::Overflow(_))));
}

#[test]
fn layer_switch_balances_complete_fixed_costs_independent_of_group_names() {
    let mut req = owner_balance_request();
    assert_eq!(owner_cut(&req), 2);
    req.fixed.push(Demand::new(0, Category::Weights, "Qwen head", 7 * GIB, Basis::Exact));
    req.fixed.push(Demand::new(0, Category::Drafter, "Qwen MTP", GIB, Basis::Exact));
    assert_eq!(owner_cut(&req), 1);
    // Diagnostic names and zero-byte paired rows cannot hide real costs.
    req.fixed.push(Demand::new(1, Category::Weights, "Qwen head", 0, Basis::Exact));
    req.fixed.push(Demand::new(1, Category::Drafter, "Qwen MTP", 0, Basis::Exact));
    assert_eq!(owner_cut(&req), 1);
    // An unrelated workspace cannot change the accounting either.
    req.fixed.retain(|d| d.gpu == 0 || d.category != Category::Weights);
    req.fixed.push(Demand::new(1, Category::Workspace, "Qwen head", 0, Basis::Exact));
    assert_eq!(owner_cut(&req), 1);
    req.fixed.clear();
    req.layers[0].weights.whole = 8 * GIB;
    // Isolate the heavy first layer to maximize the tighter GPU's capacity.
    assert_eq!(owner_cut(&req), 1);
}

#[test]
fn layer_switch_balances_mandatory_unequal_tp2_not_optional_residency() {
    let mut req = owner_balance_request();
    for layer in &mut req.layers {
        layer.experts = Some(ExpertCost { whole: Bytes2::default(),
            half: [Bytes2 { resident: 3 * GIB, staging: 0 }, Bytes2 { resident: 2 * GIB, staging: 0 }],
            tp2: true, whole_supported: true, spark_ok: true });
    }
    req.pool.target = 128 << 20;
    req.pool.ceiling = req.pool.target;
    // No optional expert fits after this large automatic pool.
    assert_eq!(owner_cut(&req), 2);
    req.onboard = Onboard::Layers(4);
    assert_eq!(owner_cut(&req), 1);
    req.onboard = Onboard::Auto;
    req.inventory.spark_ranks = 0;
    assert_eq!(owner_cut(&req), 1);
    // An unequal mandatory workspace participates in the same primary score.
    req.inventory.gpus.iter_mut().for_each(|g| g.baseline = Baseline::Measured { free_bytes: 32 * GIB });
    req.tp2_workspace = [0, 16 * GIB];
    assert_eq!(owner_cut(&req), 3);
}

#[test]
fn qwen_refuses_shared_solver_empty_owner_chain() {
    let mut req = owner_balance_request();
    req.fixed.push(Demand::new(1, Category::Workspace, "owner1 fixed", 16 * GIB, Basis::Exact));
    assert_eq!(owner_cut(&req), 4);
    let p = solve(&req).unwrap();
    let owners = p.layers.iter().map(|layer| match layer.mode {
        LayerMode::Whole { gpu, .. } => usize::from(gpu), _ => unreachable!(),
    }).collect::<Vec<_>>();
    assert!(families::qwen4::check_dual_layer_owners(&owners).is_err());
    req.fixed[0].gpu = 0;
    assert_eq!(owner_cut(&req), 0);
    assert!(families::qwen4::check_dual_layer_owners(&[1; 4]).is_err());
    assert!(families::qwen4::check_dual_layer_owners(&[]).is_err());
    families::qwen4::check_dual_layer_owners(&[0, 0, 1, 1]).unwrap();
}


#[test]
fn frozen_admission_keeps_loaded_owners_and_still_checks_memory_and_executor() {
    let req = request(2, 44 * GIB, 8, 4, Onboard::Auto);
    let original = solve(&req).unwrap();
    let checked = solve_frozen(&req, &original).unwrap();
    assert_eq!(checked.layers, original.layers);
    assert_eq!(checked.hops, original.hops);
    assert_eq!(checked.pool_tokens, original.pool_tokens);
    let mut invalid = original.clone();
    invalid.layers.pop();
    assert!(matches!(solve_frozen(&req, &invalid), Err(PlacementError::Inventory(_))));
    invalid = original.clone();
    invalid.layers[0].mode = LayerMode::Whole { gpu: 1, ffn: FfnMode::Split };
    assert!(matches!(solve_frozen(&req, &invalid), Err(PlacementError::UnsupportedMode { .. })));
    let mut insufficient = req;
    insufficient.inventory.gpus[0].baseline = Baseline::Measured { free_bytes: 1 };
    insufficient.pool.requested = Some(original.pool_tokens);
    assert!(solve_frozen(&insufficient, &original).is_err());
}


#[test]
fn frozen_owned_admission_does_not_rechoose_after_measured_rank_balance_changes() {
    let mut req = request(2, 32 * GIB, 3, 4, Onboard::Layers(0));
    req.pool.requested = Some(2 << 20);
    req.executor = CONTEXT;
    req.attention_placement = Some(AttentionPlacement::Layers);
    req.pool_overhead = vec![0; 2];
    req.hops = HopSpec { terminal: TerminalHome::Replicated, ..MHC };
    for layer in &mut req.layers {
        layer.experts = None;
        layer.modes = vec![LayerMode::HeadSplit, S0, S1];
        layer.weights = ModeBytes { whole: GIB, split: [GIB / 2; 2] };
        layer.kv_unit = ModeBytes::replicated(UNIT / 4).into();
    }
    let original = solve(&req).unwrap();
    req.inventory.gpus[0].baseline = Baseline::Measured { free_bytes: 48 * GIB };
    req.inventory.gpus[1].baseline = Baseline::Measured { free_bytes: 20 * GIB };
    req.pool.requested = Some(original.pool_tokens);
    req.pool.floor = original.pool_tokens;
    assert_ne!(solve(&req).unwrap().layers, original.layers);
    let frozen = solve_frozen(&req, &original).unwrap();
    assert_eq!(frozen.layers, original.layers);
    assert_eq!(frozen.hops, original.hops);
    assert_eq!(frozen.residual, original.residual);
    assert_eq!(frozen.pool_tokens, original.pool_tokens);
    let mut changed = req.clone();
    changed.attention_placement = Some(AttentionPlacement::Heads);
    assert!(matches!(solve_frozen(&changed, &original), Err(PlacementError::Inventory(_))));
    changed = req.clone();
    changed.attention_placement = None;
    changed.policy.attention = vec![(AttentionClass::Csa, AttentionPlacement::Layers); 2];
    assert!(matches!(solve_frozen(&changed, &original), Err(PlacementError::Inventory(_))));
    let mut invalid = original.clone();
    invalid.attention_by_kind.push(invalid.attention_by_kind[0]);
    assert!(matches!(solve_frozen(&req, &invalid), Err(PlacementError::Inventory(_))));
    invalid = original.clone();
    invalid.layers[0].mode = LayerMode::HeadSplit;
    assert!(matches!(solve_frozen(&req, &invalid), Err(PlacementError::Inventory(_))));
}

#[test]
fn terminal_home_is_explicit_and_validated_for_every_final_mode() {
    use ResidualHome::{Owned, Replicated};
    for mode in [LayerMode::HeadSplit, LayerMode::ContextSplit, S0, S1] {
        let replicated = HopSpec { terminal: TerminalHome::Replicated, ..MHC };
        let head = HopSpec { terminal: TerminalHome::Head, ..MHC };
        assert_eq!(residual_homes(&[mode], &replicated).unwrap().last(), Some(&Replicated));
        assert_eq!(residual_homes(&[mode], &head).unwrap().last(), Some(&Owned(0)));
        assert_eq!(plan_hops(&[mode], &head), plan_hops(&[mode], &replicated),
            "a head-only terminal post needs no extra residual publication");
        assert!(matches!(residual_homes(&[mode], &MHC), Err(LayerPlanError::Terminal { .. })));
    }
    assert_eq!(residual_homes(&[W0, W1], &MHC).unwrap().last(), Some(&Owned(1)));
    assert!(matches!(residual_homes(&[W1], &HopSpec { terminal: TerminalHome::Head, ..MHC }),
        Err(LayerPlanError::Terminal { .. })));
    assert!(matches!(residual_homes(&[W0], &HopSpec { terminal: TerminalHome::Replicated, ..MHC }),
        Err(LayerPlanError::Terminal { .. })));
    let mut req = request(2, 44 * GIB, 4, 4, Onboard::Layers(0));
    req.hops = HopSpec { terminal: TerminalHome::Head, ..MHC };
    let mut p = solve(&req).unwrap();
    assert_eq!(p.residual.last(), Some(&Owned(0)));
    assert!(p.residual[1..p.residual.len() - 1].iter().all(|home| *home == Replicated));
    LayerExecutionPlan::new(&p, req.hops).unwrap();
    let replicated = HopSpec { terminal: TerminalHome::Replicated, ..req.hops };
    assert_eq!(LayerExecutionPlan::new(&p, replicated), Err(LayerPlanError::Residual));
    p.residual.last_mut().map(|home| *home = Replicated);
    assert_eq!(LayerExecutionPlan::new(&p, req.hops), Err(LayerPlanError::Residual));
    req.hops.head_gpu = 2;
    assert!(matches!(solve(&req), Err(PlacementError::Inventory(_))));
    let mut one = request(1, 44 * GIB, 4, 4, Onboard::Layers(0));
    one.hops.terminal = TerminalHome::Replicated;
    assert!(matches!(solve(&one), Err(PlacementError::Inventory(_))));
    one.hops.terminal = TerminalHome::Head;
    let p = solve(&one).unwrap();
    assert!(p.residual.iter().all(|home| *home == Owned(0)));
}

#[test]
fn bounded_pool_demands_grow_then_saturate_and_reserve_before_experts() {
    for fixed in [false, true] {
        for (free, expected) in [(65, 3), (75, 4), (85, 5), (100, 7)] {
            let mut req = request(1, free, 0, 4, if fixed { Onboard::Layers(0) } else { Onboard::Auto });
            req.pool = PoolPolicy { context: (1).into(), compiled_context: 1, raw_requested: None, requested: None, target: 100, floor: 1, floor_configured: false, ceiling: 100, max: Some(100), unit_rows: 1 };
            req.pool_overhead = vec![10];
            req.pool_bounded = vec![BoundedDemand { gpu: 0, category: Category::Kv,
                group: "bounded table".into(), bytes_per_unit: 5, offset_units: 2, cap_units: 6, basis: Basis::Formula }];
            let p = solve(&req).unwrap();
            assert_eq!(p.pool_tokens, expected);
            assert_eq!(p.items[0].iter().map(|i| i.bytes).sum::<u64>(), expected * 10 + (expected + 2).min(6) * 5);
            req.pool.requested = Some(expected + 1);
            assert!(solve(&req).is_err());
        }
    }
    let mut req = request(1, 200, 1, 4, Onboard::Auto);
    req.pool = PoolPolicy { context: (5).into(), compiled_context: 5, raw_requested: Some(5), requested: Some(5), target: 5, floor: 5, floor_configured: false, ceiling: 5, max: Some(5), unit_rows: 1 };
    req.pool_overhead = vec![10];
    req.expert_workspace = 0;
    req.layers[0].experts.as_mut().unwrap().whole = Bytes2 { resident: 121, staging: 0 };
    req.pool_bounded = vec![BoundedDemand { gpu: 0, category: Category::Kv,
        group: "table".into(), bytes_per_unit: 5, offset_units: 2, cap_units: 6, basis: Basis::Formula }];
    assert_eq!(solve(&req).unwrap().onboard_layers, 0);
    req.layers[0].experts.as_mut().unwrap().whole.resident = 120;
    assert_eq!(solve(&req).unwrap().onboard_layers, 1);
}

#[test]
fn pool_failures_name_rank_demands_and_retain_selected_expert_arena() {
    for onboard in [Onboard::Auto, Onboard::Layers(0)] {
        let mut req = request(2, 100, 0, 4, onboard);
        req.pool = PoolPolicy { context: (1).into(), compiled_context: 1, raw_requested: Some(6), requested: Some(6), target: 6, floor: 1, floor_configured: false, ceiling: 100, max: Some(100), unit_rows: 1 };
        req.pool_overhead = vec![1, 2];
        req.pool_bounded = vec![BoundedDemand { gpu: 1, category: Category::Prefix,
            group: "recurrent marks".into(), bytes_per_unit: 20, offset_units: 1,
            cap_units: u64::MAX, basis: Basis::Formula }];
        let error = solve(&req).unwrap_err();
        let PlacementError::PoolDoesNotFit { fit, ref limits, .. } = error else { panic!("{error}") };
        assert_eq!(fit, 3);
        assert_eq!(limits.0[0].max_units, 100);
        assert_eq!(limits.0[1].max_units, 3);
        let text = error.to_string();
        assert!(text.contains("rtx1 limiting fits 3 units"), "{text}");
        assert!(text.contains("recurrent marks 20 bytes/unit (offset 1"), "{text}");
        assert!(text.contains("KV records and metadata 2 bytes/unit"), "{text}");
        req.onboard = Onboard::Layers(0);
        req.pool.requested = None;
        req.pool.floor = 4;
        let error = solve(&req).unwrap_err();
        assert!(matches!(error, PlacementError::BelowFloor { pool: 3, .. }));
        assert!(error.to_string().contains("recurrent marks 20 bytes/unit"));
    }
    let mut req = request(2, 44 * GIB, 60, 4, Onboard::Layers(10));
    req.pool.requested = Some(4 << 20);
    let error = solve(&req).unwrap_err();
    let PlacementError::PoolDoesNotFit { limits, .. } = error else { panic!("{error}") };
    for rank in limits.0 {
        assert_eq!(rank.available_bytes, 44 * GIB - (5 * GIB + GIB / 2));
    }
}

#[test]
fn successful_pool_limits_retain_auto_onboarded_arenas() {
    for gpus in [1, 2] {
        let mut req = request(gpus, 44 * GIB, 60, 4, Onboard::Auto);
        let automatic = solve(&req).unwrap();
        assert!(automatic.onboard_layers > 0);
        for rank in &automatic.pool_limits.0 {
            let gpu = usize::from(rank.gpu);
            let arena = automatic.expert_ranges[gpu].peak_bytes
                + automatic.tp2.map_or(0, |range| range.peak_bytes[gpu]);
            assert!(arena > 0);
            assert_eq!(rank.available_bytes, req.inventory.gpus[gpu].available() - arena);
        }
        req.onboard = Onboard::Layers(automatic.onboard_layers);
        req.pool.requested = Some(automatic.pool_tokens);
        let fixed = solve_frozen(&req, &automatic).unwrap();
        assert_eq!(fixed.pool_limits, automatic.pool_limits);
    }
}

#[test]
fn bounded_only_pool_and_invalid_demands_are_checked() {
    let mut req = request(1, 49, 0, 4, Onboard::Auto);
    req.pool = PoolPolicy { context: (1).into(), compiled_context: 1, raw_requested: None, requested: None, target: 100, floor: 1, floor_configured: false, ceiling: 100, max: Some(100), unit_rows: 1 };
    req.pool_overhead = vec![0];
    req.pool_bounded = vec![BoundedDemand { gpu: 0, category: Category::Kv, group: "table".into(),
        bytes_per_unit: 10, offset_units: 0, cap_units: 5, basis: Basis::Formula }];
    assert_eq!(solve(&req).unwrap().pool_tokens, 4);
    req.inventory.gpus[0].baseline = Baseline::Measured { free_bytes: 50 };
    assert_eq!(solve(&req).unwrap().pool_tokens, 100);
    req.pool_bounded[0].gpu = 1;
    assert!(matches!(solve(&req), Err(PlacementError::Inventory(_))));
    req.pool_bounded[0].gpu = 0;
    req.pool_bounded[0].bytes_per_unit = u64::MAX;
    assert!(req.pool_bounded[0].bytes(2).is_err());
    req.pool_bounded[0].bytes_per_unit = 1;
    req.pool_bounded[0].offset_units = u64::MAX;
    assert_eq!(req.pool_bounded[0].bytes(1).unwrap(), 5);
}

#[test]
fn compulsory_prefix_reserves_exact_costs_before_an_automatic_pool() {
    for gpus in [1, 2] {
        let mut req = request(gpus, 10 * GIB, 12, 4, Onboard::Auto);
        req.minimum_expert_layers = 4;
        let placement = solve(&req).unwrap();
        assert!(placement.onboard_layers >= 4);
        assert!(placement.pool_tokens < req.pool.target);
        assert_eq!(placement.expert_ranges.iter().map(|r| r.layers).sum::<usize>(), 4);
        // A split prefix must balance the two owners, not all land on GPU0.
        if gpus == 2 {
            assert_eq!(placement.expert_ranges.iter().map(|r| r.layers).collect::<Vec<_>>(), [2, 2]);
        }
        req.pool.requested = Some(req.pool.target);
        assert!(solve(&req).is_err());
        req.pool.requested = None;
        req.pool.floor = req.pool.target;
        assert!(solve(&req).unwrap().pool_tokens < req.pool.floor);
        req.pool.floor = 131_072;
        req.onboard = Onboard::Layers(3);
        assert!(matches!(solve(&req), Err(PlacementError::Inventory(_))));
        req.onboard = Onboard::Auto;
        req.minimum_expert_layers = 13;
        assert!(matches!(solve(&req), Err(PlacementError::Inventory(_))));
    }
}

#[test]
fn spark_budget_feeds_existing_tp2_pool_first_and_mark_selection() {
    let mut req = request(2, 8 * GIB, 4, 6, Onboard::Auto);
    req.pool = prepare_pool(PoolFacts::new(1 << 20, Some(1 << 20), 64)).unwrap();
    req.pool_overhead = vec![128 * 1024; 2]; // 2 GiB per GPU at the fixed 1M extent.
    for layer in &mut req.layers {
        let cost = layer.experts.as_mut().unwrap();
        cost.tp2 = true;
        cost.half = [Bytes2 { resident: GIB, staging: GIB / 4 }; 2];
    }
    req.tp2_workspace = [GIB / 4; 2];
    let marks = (0..2).map(|gpu| Demand::new(gpu, Category::Prefix,
        "exact marks", GIB, cuteafd_core::memory_layout::Basis::Exact)).collect::<Vec<_>>();
    req.fixed = marks.iter().cloned().map(|mut demand| { demand.bytes *= 4; demand }).collect();
    let budget = SparkBudgetInventory { load_owners: Vec::new(), rank_budgets: Vec::new(), layers: vec![0, 1, 2, 3],
        resident: vec![vec![GIB; 4], vec![GIB, GIB, 2 * GIB, GIB]],
        overhead: vec![GIB; 2], budget: 4 * GIB
            + cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(3 * GIB) };
    assert_eq!(budget.rank_bytes(1, 2).unwrap(), budget.budget);
    for reserve in [0, 7] {
        cuteafd_core::memory_policy::MemoryPolicy { spark_reserve: Some(reserve), ..Default::default() }.scoped(|| {
            // The inventory's overhead already contains the selected reserve;
            // changing policy must never discard the separate arena metadata.
            assert_eq!(budget.rank_bytes(1, 2).unwrap(), budget.budget);
        });
    }
    assert_eq!(budget.rank_bytes(1, 3).unwrap(), 2 * GIB
        + cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(GIB));
    assert_eq!(budget.minimum_rtx_layers().unwrap(), 2); // The asymmetric rank is binding.
    budget.constrain(&mut req).unwrap();
    assert_eq!(req.minimum_expert_layers, 2);
    let (placed, selected_marks) = solve_with_marks(&req, 4, 1, &marks).unwrap();
    assert_eq!(placed.onboard_layers, 2);
    assert_eq!(placed.pool_tokens, 1 << 20);
    assert_eq!(selected_marks.slots, 3);
    assert!(placed.layers[..2].iter().all(|layer| layer.experts == ExpertHome::RtxTp2));
    req.resident_weight_limit = Some(ResidentWeights(2 * GIB));
    let (capped, capped_marks) = solve_with_marks(&req, 4, 1, &marks).unwrap();
    assert_eq!(capped, placed);
    assert_eq!(capped_marks.slots, selected_marks.slots);
    req.resident_weight_limit = Some(ResidentWeights(2 * GIB - 1));
    assert!(matches!(solve_with_marks(&req, 4, 1, &marks),
        Err(PlacementError::ResidentWeightLimit { gpu: 0 | 1, required, limit })
            if required == 2 * GIB && limit == 2 * GIB - 1));
    assert_eq!(req.minimum_expert_layers, 2);
    assert_eq!(req.pool.requested, Some(1 << 20));
    req.resident_weight_limit = None;
    req.onboard = Onboard::Layers(1);
    let error = budget.constrain(&mut req).unwrap_err().to_string();
    assert!(error.contains("--rtx-expert-layers 1") && error.contains("--spark-memory-cap"));
    req.onboard = Onboard::Layers(2);
    budget.constrain(&mut req).unwrap();
    let all = SparkBudgetInventory { budget: 1, ..budget.clone() };
    assert_eq!(all.minimum_rtx_layers().unwrap(), 4);
    assert_eq!(all.rank_bytes(0, 4).unwrap(), 0);
    let invalid = SparkBudgetInventory { budget: 0, ..budget };
    assert!(invalid.minimum_rtx_layers().is_err());
}

#[test]
fn compulsory_prefix_fails_when_even_the_weights_do_not_fit() {
    let mut req = request(1, GIB, 2, 4, Onboard::Auto);
    req.minimum_expert_layers = 1;
    assert!(matches!(solve(&req), Err(PlacementError::ExpertLayers { requested: 1, placed: 0 })));
}

#[test]
fn onboard_all_pin_refuses_with_the_routed_layer_count_instead_of_shrinking() {
    use crate::placement::OnboardSetting;
    // `all` is an exact pin: when every routed-expert layer does not fit, the
    // refusal names the count rather than placing fewer layers.
    let mut req = request(2, 44 * GIB, 60, 4, Onboard::Auto);
    req.expert_gpus = 1;
    req.onboard = OnboardSetting::All.resolve(50);
    assert!(matches!(solve(&req), Err(PlacementError::ExpertLayers { requested: 50, placed: 43 })));
    req.onboard = Onboard::Layers(50);
    assert!(matches!(solve(&req), Err(PlacementError::ExpertLayers { requested: 50, placed: 43 })));
}

#[test]
fn pool_ceiling_is_strict_for_automatic_and_explicit_pools() {
    let mut req = request(1, 32 * GIB, 0, 4, Onboard::Auto);
    req.pool.floor = 0;
    req.pool.compiled_context = 512;
    req.pool.context = crate::placement::planner::Context::pinned(512);
    req.pool.ceiling = 512;
    req.pool.target = 1024;
    assert_eq!(solve(&req).unwrap().pool_tokens,512);
    req.pool.requested = Some(1024);
    assert!(matches!(solve(&req),Err(PlacementError::PoolDoesNotFit {..})));
}

#[test]
fn drafter_home_refusal_names_the_family_and_gpu() {
    let mut req = conditional_request();
    req.movables[0].allowed = vec![1];
    let placed = solve(&req).unwrap();
    assert_eq!(draft::require_home(&placed, "GLM Flash", &[0, 1]), Ok(Some(1)));
    let error = draft::require_home(&placed, "GLM Flash", &[0]).unwrap_err();
    assert_eq!(error, PlacementError::DrafterHome { family: "GLM Flash", gpu: 1 });
    assert_eq!(error.to_string(), "GLM Flash drafter was placed on rtx1, where this build has no executor for it");
}

#[test]
fn pool_inventory_settle_requires_pool_and_layout_fixed_point() {
    let mut calls = Vec::new();
    let result = settle_pool((128, 0u8), |pool, &layout| {
        calls.push((pool, layout));
        let next = match (pool, layout) { (128, 0) => (64, 1), _ => (64, 2) };
        Ok::<_, PlacementError>((next.0, next.1, next))
    }).unwrap();
    assert_eq!(result, (64, 2));
    assert_eq!(calls, [(128, 0), (64, 1), (64, 2)]);
    assert!(matches!(settle_pool((64, 0u8), |pool, &layout|
        Ok::<_, PlacementError>((pool, 1 - layout, ()))), Err(PlacementError::Inventory("pool-dependent inventory cycle"))));
    assert!(matches!(settle_pool((64, ()), |pool, _|
        Ok::<_, PlacementError>((pool + 1, (), ()))), Err(PlacementError::Inventory("pool-dependent inventory did not descend"))));
}

#[test]
fn alternating_owner_function_preserves_noncontiguous_colocate_groups() {
    for first in [0, 1] {
        assert_eq!(attention::alternating_owners([
            (true, Some(7)), (false, None), (true, Some(8)), (true, Some(7)), (true, None)], first).unwrap(),
            [first, 0, 1 - first, first, first]);
    }
    assert!(attention::alternating_owners([], 2).is_err());
}

#[test]
fn fitting_glm_flash_and_mimo_pro_keep_their_budgeted_mark_counts() {
    for (mark_bytes, expected) in [(147_619_840, 14), (39_321_600, 42)] {
        let slots = cuteafd_core::prefix::mark_slots_for(16, 20, mark_bytes, 2 << 30);
        assert_eq!(slots, expected);
        let mut req = request(2, 44 * GIB, 2, 6, Onboard::Auto);
        let parts = (0..2).map(|gpu| Demand::new(gpu, Category::Prefix,
            "exact marks", mark_bytes / 2, Basis::Exact)).collect::<Vec<_>>();
        req.fixed.extend(parts.iter().cloned().map(|mut d| { d.bytes *= slots; d }));
        let (placement, selection) = solve_with_marks(&req, slots, 1, &parts).unwrap();
        assert_eq!(selection.slots, expected);
        assert!(selection.reduction_reason.is_none());
        assert_eq!(placement, solve(&req).unwrap());
        assert!(selection.summary().contains("legacy"));
    }
}

#[test]
fn kimi_c8_marks_reduce_only_after_context_and_fixed_floors() {
    let mut req = request(2, 44 * GIB, 2, 6, Onboard::Layers(0));
    req.pool.requested = Some(1 << 20);
    req.pool.floor = 1 << 20;
    req.pool.target = 1 << 20;
    req.pool.ceiling = req.pool.target;
    // This fixture's KV rate is 16 GiB/rank at 1M tokens. All other
    // operands are fixed: 8 active states plus weights and workspaces.
    let mark = 224_686_080;
    let legacy = cuteafd_core::prefix::mark_slots_for(8, 8, 2 * mark, 16 << 30);
    assert_eq!(legacy, 18);
    let parts = (0..2).map(|gpu| Demand::new(gpu, Category::Prefix,
        "Kimi exact KDA marks", mark, Basis::Exact)).collect::<Vec<_>>();
    for gpu in 0..2 {
        req.fixed.push(Demand::new(gpu, Category::Kv, "C8 active states", 8 * mark, Basis::Exact));
        req.fixed.push(Demand::new(gpu, Category::Weights, "weights and workspaces",
            44 * GIB - 16 * GIB - 12 * mark, Basis::Exact));
    }
    req.fixed.extend(parts.iter().cloned().map(|mut d| { d.bytes *= legacy; d }));
    let original = req.clone();
    let (placed, selection) = solve_with_marks(&req, legacy, 1, &parts).unwrap();
    assert_eq!(selection.slots, 4);
    assert_eq!(placed.pool_tokens, 1 << 20);
    assert!(selection.reduction_reason.is_some());
    assert!(selection.summary().contains("capacity-constrained"));
    assert_eq!(req, original);
    for gpu in 0..2 {
        assert_eq!(placed.items[gpu].iter().find(|d| d.group == "Kimi exact KDA marks").unwrap().bytes, 4 * mark);
        assert_eq!(placed.items[gpu].iter().find(|d| d.group == "C8 active states").unwrap().bytes, 8 * mark);
    }
    // Even one byte short of one complete mark is a typed refusal.
    for gpu in &mut req.inventory.gpus { gpu.baseline = Baseline::Measured { free_bytes: 44 * GIB - 3 * mark - 1 }; }
    let mut final_attempt = req.clone();
    for demand in &mut final_attempt.fixed {
        if demand.group == "Kimi exact KDA marks" { demand.bytes = mark; }
    }
    let expected = solve(&final_attempt).unwrap_err().to_string();
    let Err(PlacementError::PrefixMarks { minimum: 1, reason, .. }) = solve_with_marks(&req, legacy, 1, &parts)
        else { panic!("one-mark shortfall must be a typed refusal") };
    assert!(reason.contains("tried 18 complete-mark counts (18 down to 1)"));
    assert!(reason.ends_with(&format!("final attempt with 1 marks: {expected}")));
    let Err(PlacementError::PrefixMarks { reason, .. }) = solve_with_marks(&final_attempt, 1, 1, &parts)
        else { panic!("single attempted count must retain its diagnostic") };
    assert!(reason.contains("tried 1 complete-mark counts (1 down to 1)"));
    assert!(reason.ends_with(&expected));
    req.fixed[0].bytes -= 1;
    assert!(matches!(solve_with_marks(&req, legacy, 1, &parts),
        Err(PlacementError::Inventory(_)) | Err(PlacementError::PrefixMarks { .. })));
    let mut invalid = original;
    invalid.fixed.last_mut().unwrap().bytes -= 1;
    assert!(matches!(solve_with_marks(&invalid, legacy, 1, &parts), Err(PlacementError::Inventory(_))));
}

#[test]
fn owner_candidates_admit_pinned_and_conditional_draft_costs_before_pool() {
    let mut req = owner_balance_request();
    // Make KV capacity, not the target ceiling, decide the winning boundary.
    req.pool.target = 128 << 20;
    req.pool.ceiling = 128 << 20;
    req.movables.push(Movable {
        id: MovableId::Drafter, allowed: vec![1], expert_arena: false,
        parts: vec![MovablePart::new(Bytes2 { resident: 8 * GIB, staging: 0 }, ResidentWeights(8 * GIB))], conditional: vec![],
    });
    let pinned = solve(&req).unwrap();
    assert_eq!(owner_cut(&req), 3);
    req.movables[0].parts.clear();
    req.movables[0].conditional = vec![MovableDemands { placement_gpu: 1,
        demands: vec![Demand::new(1, Category::Drafter, "predictor stages", 8 * GIB, Basis::Exact)] }];
    let conditional = solve(&req).unwrap();
    assert_eq!(conditional.layers, pinned.layers);
    assert_eq!(conditional.pool_tokens, pinned.pool_tokens);
    assert_eq!(conditional.pool_limits, pinned.pool_limits);
    // Admission of loaded modes uses exactly the costs that selected them.
    let frozen = solve_frozen(&req, &conditional).unwrap();
    assert_eq!(frozen.items, conditional.items);
    assert_eq!(frozen.pool_limits, conditional.pool_limits);
    assert_eq!(frozen.movables, conditional.movables);
    req.movables[0].allowed = vec![0];
    req.movables[0].conditional[0].placement_gpu = 0;
    req.movables[0].conditional[0].demands[0].gpu = 0;
    assert_eq!(owner_cut(&req), 1);
}

#[test]
fn owner_candidates_find_fit_that_balanced_boundary_refuses() {
    let mut req = owner_balance_request();
    req.inventory.gpus.iter_mut().for_each(|g| g.baseline = Baseline::Measured { free_bytes: 16 * GIB });
    req.policy.ownership = LayerOwnership::NonemptyRanges;
    req.pool.requested = Some(2 << 20);
    req.pool.floor = 2 << 20;
    req.movables.push(Movable { id: MovableId::Drafter, allowed: vec![0], expert_arena: false,
        parts: vec![MovablePart::new(Bytes2 { resident: 13 * GIB, staging: 0 }, ResidentWeights(13 * GIB))], conditional: vec![] });
    let solved = solve(&req).unwrap();
    assert_eq!(owner_cut(&req), 1);
    let mut balanced = solved.clone();
    balanced.layers[1].mode = S0;
    assert!(solve_frozen(&req, &balanced).is_err());
}

#[test]
fn shared_owner_boundaries_keep_colocation_and_skip_duplicate_split_stretches() {
    use attention::owner_boundaries;
    let groups = [(false, None), (true, Some(7)), (true, Some(7)),
        (false, None), (true, None), (false, None)];
    assert_eq!(owner_boundaries(&groups, false), [0, 3, 5]);
    assert_eq!(owner_boundaries(&groups, true), [3]);
    assert_eq!(owner_boundaries(&[], false), [0]);
    assert!(owner_boundaries(&[], true).is_empty());
}

#[test]
fn owner_solver_charges_pooled_draft_inventory_without_slot_context_replication() {
    let req = owner_balance_request();
    let tokens = 1usize << 20;
    let full = tokens * 1152;
    let windows = 4 * 8 * 4160 * 1152;
    let cache = crate::formats::dflash::DraftCacheLayout { target_tokens: tokens,
        page_rows: 64, pages: tokens / 64, record_bytes: 1152, full_layers: 1,
        window_bytes: windows as u64, full_bytes: full as u64,
        page_table_bytes: 532736, layer_bytes: vec![windows / 4; 4].into_iter()
            .chain(std::iter::once(full)).collect() };
    let groups = req.layers.iter().map(|_| (true, None)).collect::<Vec<_>>();
    let (placed, inventory) = attention::solve_owners(&groups, LayerOwnership::Ranges, 0,
        |owners| -> Result<_, PlacementError> {
            let mut candidate = req.clone();
            for (layer, &owner) in candidate.layers.iter_mut().zip(owners) {
                layer.modes = vec![if owner == 0 { S0 } else { S1 }];
            }
            candidate.movables.push(draft::DrafterDemand::itemized(cache.demands(1).unwrap(), 1).movable(2)?);
            Ok((solve(&candidate)?, candidate))
        }).unwrap();
    assert_eq!(solve_frozen(&inventory, &placed).unwrap(), placed);
    assert_eq!(group_bytes(&placed, 1, "draft shared full-context KV pool"), full as u64);
    assert_eq!(group_bytes(&placed, 1, "draft bounded window rings"), windows as u64);
    assert_eq!(group_bytes(&placed, 1, "draft page tables"), cache.page_table_bytes);
    assert_eq!(group_bytes(&placed, 0, "draft shared full-context KV pool"), 0);
}

#[test]
fn owner_specific_inventory_callback_matches_frozen_admission() {
    let req = owner_balance_request();
    let groups = req.layers.iter().map(|_| (true, None)).collect::<Vec<_>>();
    let (placed, inventory) = attention::solve_owners(&groups, LayerOwnership::Ranges, 0,
        |owners| -> Result<_, PlacementError> {
            let mut candidate = req.clone();
            // Header/native inventory may depend on the owners; its payload must
            // come from the winning candidate, not a prior alternating layout.
            for (layer, &owner) in candidate.layers.iter_mut().zip(owners) {
                layer.modes = vec![if owner == 0 { S0 } else { S1 }];
            }
            candidate.fixed.push(Demand::new(1, Category::Drafter, "native predictor", 8 * GIB, Basis::Exact));
            let placed = solve(&candidate)?;
            Ok((placed, candidate))
        }).unwrap();
    assert_eq!(placed.layers.iter().filter(|l| l.mode == S0).count(), 3);
    let checked = solve_frozen(&inventory, &placed).unwrap();
    assert_eq!(checked, placed);
    assert_eq!(group_bytes(&placed, 1, "native predictor"), 8 * GIB);

    let mut attempted = 0;
    let (valid, ()) = attention::solve_owners(&groups, LayerOwnership::Ranges, 0,
        |_| -> Result<_, PlacementError> {
            attempted += 1;
            if attempted == 1 { Err(PlacementError::Overflow("refused boundary")) }
            else { Ok((placed.clone(), ())) }
        }).unwrap();
    assert_eq!(attempted, 5);
    assert_eq!(valid, placed);
    let mut smaller = placed.clone();
    smaller.onboard_layers = placed.onboard_layers + 1;
    smaller.pool_tokens /= 2;
    assert!(attention::owner_score(&placed) > attention::owner_score(&smaller));

    let refused: Result<(Placement, ()), PlacementError> = attention::solve_owners(&groups,
        LayerOwnership::Ranges, 0, |_| Err(PlacementError::Overflow("candidate")));
    assert_eq!(refused, Err(PlacementError::Overflow("candidate")));
    let invalid: Result<(Placement, ()), PlacementError> = attention::solve_owners(&groups,
        LayerOwnership::Ranges, 2, |_| unreachable!());
    assert!(matches!(invalid, Err(PlacementError::Inventory(_))));
}

#[test]
fn fixed_expert_refusal_includes_experts_after_conditional_draft() {
    let mut req = owner_balance_request();
    req.onboard = Onboard::Layers(1);
    req.pool.requested = Some(128 << 20);
    req.pool.floor = 128 << 20;
    req.pool.ceiling = 128 << 20;
    for layer in &mut req.layers { layer.modes = vec![S0]; }
    req.layers[0].experts = Some(ExpertCost { whole: Bytes2 { resident: GIB, staging: 0 },
        half: [Bytes2 { resident: GIB / 2, staging: 0 }; 2], tp2: true, whole_supported: true, spark_ok: true });
    req.expert_gpus = 2;
    req.tp2_workspace = [GIB / 4; 2];
    let plain = solve(&req).unwrap_err();
    req.movables.push(Movable { id: MovableId::Drafter, allowed: vec![1], expert_arena: false,
        parts: vec![], conditional: vec![MovableDemands { placement_gpu: 1,
            demands: vec![Demand::new(1, Category::Drafter, "draft workspace", 256, Basis::Exact)] }] });
    let draft = solve(&req).unwrap_err();
    let PlacementError::PoolDoesNotFit { limits: plain, .. } = plain else { panic!("{plain}") };
    let PlacementError::PoolDoesNotFit { limits: draft, .. } = draft else { panic!("{draft}") };
    assert_eq!(draft.0[0].available_bytes, plain.0[0].available_bytes);
    assert_eq!(draft.0[1].available_bytes + 256, plain.0[1].available_bytes);
}

#[test]
fn owner_refusal_reports_largest_pool_and_selected_split_through_marks_and_context() {
    let groups = [(false, None), (true, None), (false, None), (true, None)];
    let mut attempted = 0;
    let refused: anyhow::Result<(Placement, ())> = attention::solve_owners(&groups,
        LayerOwnership::Ranges, 0, |_| {
            let fit = [100, 300, 200][attempted];
            attempted += 1;
            Err(anyhow::Error::new(PlacementError::PrefixMarks { minimum: 1,
                reason: "one complete mark".into(),
                source: Box::new(PlacementError::PoolDoesNotFit {
                    requested: 400, fit, limits: PoolLimits(vec![]) }) }).context("native admission"))
        });
    assert_eq!(attempted, 3);
    let error = refused.unwrap_err();
    assert!(matches!(error.downcast_ref::<PlacementError>(), Some(PlacementError::OwnerCandidates {
        fit: 300, rank0: 1, rank1: 1, .. })));
    assert!(error.to_string().contains("rtx0=1, rtx1=1"));
    // Equal failures retain the first legal candidate, as successful ties do.
    let refused: Result<(Placement, ()), PlacementError> = attention::solve_owners(&groups,
        LayerOwnership::Ranges, 1, |_| Err(PlacementError::BelowFloor {
            pool: 100, floor: 400, layers: 0, short: 300, limits: PoolLimits(vec![]) }));
    assert!(matches!(refused, Err(PlacementError::OwnerCandidates { fit: 100, rank0: 2, rank1: 0, .. })));
}

#[test]
fn owner_search_matches_exhaustive_frozen_pool_with_bounded_draft_storage() {
    let mut req = owner_balance_request();
    req.pool.target = 128 << 20;
    req.pool.ceiling = 128 << 20;
    req.pool_bounded.push(BoundedDemand { gpu: 1, category: Category::Drafter,
        group: "paged draft KV".into(), bytes_per_unit: UNIT / 3,
        offset_units: 1, cap_units: 32_768, basis: Basis::Formula });
    let accepted = solve(&req).unwrap();
    let best = (0..=req.layers.len()).filter_map(|boundary| {
        let mut frozen = accepted.clone();
        for (index, layer) in frozen.layers.iter_mut().enumerate() {
            layer.mode = if index < boundary { S0 } else { S1 };
        }
        solve_frozen(&req, &frozen).ok()
    }).map(|p| attention::owner_score(&p)).max().unwrap();
    assert_eq!(attention::owner_score(&accepted), best);
    assert_eq!(solve_frozen(&req, &accepted).unwrap(), accepted);
}

#[test]
fn kv_max_grows_the_automatic_pool_after_the_onboarded_layout_is_fixed() {
    use cuteafd_core::memory_policy::MemoryPolicy;
    // 40 GiB: the 2M target (32 GiB) first, then both 1 GiB layers in what is left.
    let target = MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }
        .scoped(|| solve(&request(1, 40 * GIB, 2, 4, Onboard::Auto))).unwrap();
    assert_eq!((target.pool_tokens, target.onboard_layers), (2 << 20, 2));
    let grown_request = request(1, 40 * GIB, 2, 4, Onboard::Auto);
    let grown = solve(&grown_request).unwrap();
    assert!(grown_request.pool.maximum_tokens() >= grown.pool_tokens);
    // Same layout (onboarding fixed at the target), larger pool from the remainder.
    assert_eq!(grown.onboard_layers, target.onboard_layers);
    assert!(grown.pool_tokens > target.pool_tokens && grown.pool_tokens < 4 << 20, "{}", grown.pool_tokens);
    // The growth uses exactly the free whole units after the arena peak: two
    // layers' residency, one staging buffer at a time, and the expert workspace.
    let fixed = 2 * GIB + GIB / 4 + GIB / 4;
    assert_eq!(grown.pool_tokens / 256, (40 * GIB - fixed) / UNIT);
    // GPU_RESERVE is kept free inside the cap.
    let reserved = MemoryPolicy { gpu_reserve: Some(GIB), kv_max: Some(4 << 20), ..Default::default() }
        .scoped(|| solve(&request(1, 40 * GIB, 2, 4, Onboard::Auto))).unwrap();
    assert_eq!(reserved.pool_tokens / 256, (40 * GIB - GIB - fixed) / UNIT);
}
