use super::*;
use crate::{families::glm5::GlmDsaConfig, families::glm5::core::CoreStageLayout};
use cuteafd_loader_placement::{placement::planner, placement::planner::Baseline, placement::planner::Budget, placement::planner::Contract, placement::planner::Facts, placement::planner::PrefillShape, placement::planner::Variable};

fn layouts() -> HookBuffers {
    let cfg = GlmDsaConfig::from_hf(&crate::plan::testing::glm5_config()).unwrap();
    HookBuffers {
        device: 1,
        maximum_pages: 16,
        core: Some(CoreRankLayout {
            body: vec![], native: vec![], native_scratch: [0; 2], attention_partial_bytes: 2, down_partial_bytes: 2,
            stages: Some([
                CoreStageLayout::new(&cfg, 64, 2, false).unwrap(),
                CoreStageLayout::new(&cfg, 128, 2, false).unwrap(),
            ]),
            decode: Some(ProjectionScratchLayout::new(128, 256, 64).unwrap()),
            prefill: Some(ProjectionScratchLayout::new(128, 256, 128).unwrap()),
            target_head: Some(ProjectionScratchLayout::new(128, 256, 64).unwrap()),
            draft_head: Some(ProjectionScratchLayout::new(128, 256, 96).unwrap()),
            fp8_head_scratch: None, fp8_draft_head_scratch: None,
            retained_rows: 448,
            receive_suffix: 7,
        }),
    }
}

#[test]
fn native_hooks_name_physical_owners_and_k6_route_aliases_once() {
    let hooks = layouts();
    let mut contract = Contract::fixed(
        64,
        16,
        2,
        Facts { allocation_granularity: vec![], driver_page_tables: vec![], resident_weights: vec![],
            phase_order: cuteafd_loader_placement::placement::planner::PhaseOrder::DRAFT_THEN_TARGET,
            allocations: vec![],
            deferred: vec![],
            sequential: vec![],
            reservations: vec![], allowances: vec![],
        },
    );
    contract.variables = vec![
        Variable::Prefill(vec![PrefillShape {
            rows: 128,
            waves: 3,
        }]),
        Variable::Lanes(vec![1]),
    ];
    contract.components = hooks.components().unwrap();
    let facts = contract.facts(&[0, 0], 8).unwrap();
    let get = |suffix: &str| {
        facts
            .allocations
            .iter()
            .find(|a| a.id.ends_with(suffix))
            .unwrap()
    };
    assert_eq!(get("decode.core.projection.storage.table").bytes, 8);
    assert_eq!(get("decode.core.projection.storage.scales").bytes, 2);
    let partial = get("decode.core.projection.view.partial");
    assert_eq!(partial.bytes, 64 * 256 * 4);
    assert_eq!(
        partial.view.as_ref().unwrap().backing,
        "glm.target.gpu.1.decode.core.projection.storage.route_arena"
    );
    assert_eq!(
        get("prefill.core.projection.storage.route_arena").bytes,
        128 * 256 * 4
    );
    assert_eq!(
        get("core.draft_head.storage.rotated").bytes,
        96 * 128 * 2 + cuteafd_loader_placement::formats::trellis_core::ROTATED_ALIGN as u64
    );
    assert_eq!(
        get("core.draft_head.storage.rotated").category,
        Category::Drafter
    );
    assert_eq!(
        get("core.target_head.storage.rotated").lifetime,
        Lifetime::TARGET
    );
    assert!(
        facts
            .allocations
            .iter()
            .all(|a| a.location == Location::coordinator(1))
    );
    // Retained row planes and peer suffix belong to their own recipes, not these hooks.
    // Serving prefill hooks live in lanes the first live prefill allocates, after
    // Ready, so Ready charges only the decode halo and the two heads.
    let expected: u64 = hooks
        .core
        .as_ref()
        .unwrap()
        .decode
        .as_ref()
        .unwrap()
        .bytes()
        .unwrap() as u64
        + hooks
            .core
            .as_ref()
            .unwrap()
            .target_head
            .as_ref()
            .unwrap()
            .bytes()
            .unwrap() as u64
        + hooks
            .core
            .as_ref()
            .unwrap()
            .draft_head
            .as_ref()
            .unwrap()
            .bytes()
            .unwrap() as u64
        + hooks
            .core
            .as_ref()
            .unwrap()
            .stages
            .as_ref()
            .unwrap()[0]
            .bytes()
            .unwrap() as u64;
    let budget = Budget {
        id: "physical".into(),
        locations: vec![Location::coordinator(1)],
        physical_bytes: 1 << 40,
        logical_bytes: 1 << 40,
        baseline: Baseline::Forecast {
            occupied: 0,
            source: "test".into(),
            assumed: false,
        },
        headroom: 0,
    };
    let phases = planner::evaluate(&facts, &[budget]).unwrap();
    assert_eq!(
        phases
            .iter()
            .find(|p| p.phase == Phase::Ready)
            .unwrap()
            .owned,
        expected
    );
    let early = phases
        .iter()
        .find(|p| p.phase == Phase::PostTargetKv)
        .unwrap()
        .owned;
    let head = hooks.core.as_ref().unwrap();
    assert_eq!(
        early,
        (head.target_head.as_ref().unwrap().bytes().unwrap()
            + head.draft_head.as_ref().unwrap().bytes().unwrap()) as u64
    );
}

#[test]
fn hook_facts_reject_empty_physical_owners_and_invalid_capacity() {
    let mut hooks = layouts();
    hooks.device = 2;
    assert!(hooks.components().is_err());
    hooks.device = 0;
    hooks.maximum_pages = 0;
    assert!(hooks.components().is_err());
    hooks.maximum_pages = 16;
    hooks
        .core
        .as_mut()
        .unwrap()
        .decode
        .as_mut()
        .unwrap()
        .extents
        .remove("partial");
    assert!(hooks.components().is_err());
}
