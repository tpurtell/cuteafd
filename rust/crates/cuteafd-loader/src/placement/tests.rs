use super::*;

use cuteafd_core::memory_layout::{Basis, Category};

use cuteafd_loader_placement::placement::{attention, executor_modes as families, inventory, planner, pool, residual::ResidualHome};

use cuteafd_loader_plan::placement::draft;

#[allow(dead_code)]
const GIB: u64 = 1 << 30;

#[allow(dead_code)]
const UNIT: u64 = 4 << 20;

#[allow(dead_code)]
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
        pool: prepare_pool(cuteafd_loader_placement::plan::testing::pool_facts(&vec![96 * GIB; gpus], 131_072, None, 256, &vec![UNIT; gpus])).unwrap(),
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

#[allow(dead_code)]
/// V4 as `deepseek_v4::request` builds it without the C4 context programs: heads or GPU0 only.
const V4_HEADS: ExecutorModes = ExecutorModes { modes: &[LayerMode::HeadSplit, LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner }],
    attention: AttentionPlacement::Heads, ..families::DEEPSEEK_V4 };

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
fn v4_defaults_to_pool_first() {
    assert_eq!(cuteafd_loader_deepseek::placement::families::deepseek_v4::default_onboard(), Onboard::Auto);
}

#[test]
fn v4_dense_startup_retains_weights_beside_step_scratch() {
    use cuteafd_loader_deepseek::families::deepseek_v4::resident::{StartupInventory, StartupItem};
    let scratch = cuteafd_loader_placement::shared::dense_read::STEP_BYTES as u64;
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

#[allow(dead_code)]
const W0: LayerMode = LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner };

#[allow(dead_code)]
const W1: LayerMode = LayerMode::Whole { gpu: 1, ffn: FfnMode::Owner };

#[allow(dead_code)]
const S0: LayerMode = LayerMode::Whole { gpu: 0, ffn: FfnMode::Split };

#[allow(dead_code)]
const S1: LayerMode = LayerMode::Whole { gpu: 1, ffn: FfnMode::Split };

#[allow(dead_code)]
/// V4/V4.1-sized mHC hop: `[4096,4,4096]` BF16 per lane slot = 128 MiB.
const MHC: HopSpec = HopSpec { storage: cuteafd_loader_placement::placement::HopStorage::ReceiveSlots, row_bytes: 4 * 4096 * 2, rows: 4096, lanes: 2, entry_gpu: 0, head_gpu: 0, terminal: TerminalHome::AttentionOwner };

#[allow(dead_code)]
const ANY: ExecutorModes = ExecutorModes { family: "test", modes: &[LayerMode::HeadSplit, W0, W1, S0, S1], draft_experts: &[], hops: true, attention: AttentionPlacement::Heads };

#[allow(dead_code)]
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
fn v4_payload_is_charged_only_when_the_tp2_arena_opens() {
    let payload = cuteafd_loader_deepseek::serving_capacity::deepseek_v4_tp2_payload_bytes(4096, 2752, 64, 3).unwrap();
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

#[allow(dead_code)]
const CONTEXT: ExecutorModes = ExecutorModes { family: "fixture", modes: &[
    LayerMode::HeadSplit, LayerMode::ContextSplit, S0, S1, W0], draft_experts: &[], hops: true, attention: AttentionPlacement::Heads };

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
            req.hops = HopSpec { storage: cuteafd_loader_placement::placement::HopStorage::ReceiveSlots, row_bytes: 4 * dim * 2 + 16, rows: 4096, lanes: 2, entry_gpu: 0, head_gpu: 0, terminal: TerminalHome::Replicated };
            let half = (half * GIB as f64) as u64;
            let state_unit = (state * GIB as f64 / count as f64) as u64;
            for (i, layer) in req.layers.iter_mut().enumerate() {
                // Official configs: C4 layers 2,4,...; Pro begins with two C128.
                let ratio = if i >= 2 && i % 2 == 0 { 4 } else if name == "V4 Pro" || i >= 2 { 128 } else { 0 };
                let unit = cuteafd_loader_deepseek::serving_capacity::deepseek_v4_layer_unit_bytes(ratio);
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
        req.hops = HopSpec { storage: cuteafd_loader_placement::placement::HopStorage::ReceiveSlots, row_bytes: 32_784, rows: 4096, lanes: 2, entry_gpu: 0, head_gpu: 0, terminal: TerminalHome::Replicated };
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
fn qwen4_moe_executor_registers_2rtx_layers_and_hops() {
    let executor = families::executor("qwen4_moe").unwrap();
    assert_eq!(executor.modes, &[W0, W1, LayerMode::HeadSplit]);
    assert_eq!(executor.attention_default(), AttentionPlacement::Layers);
    assert!(executor.hops);
    assert!(executor.runs(W0) && executor.runs(W1) && executor.runs(LayerMode::HeadSplit));
    for mode in [S0, S1, LayerMode::ContextSplit] {
        assert!(!executor.runs(mode), "{mode:?}");
    }
    assert_eq!(executor.check_attention(None, 2, true).unwrap(), AttentionPlacement::Layers);
    assert_eq!(executor.check_attention(Some(AttentionPlacement::Layers), 2, true).unwrap(), AttentionPlacement::Layers);
    assert_eq!(executor.check_attention(Some(AttentionPlacement::Heads), 2, true).unwrap(), AttentionPlacement::Heads);
    assert_eq!(executor.check_attention(None, 1, false).unwrap(), AttentionPlacement::Heads);
    assert!(matches!(executor.check_attention(Some(AttentionPlacement::Context), 2, true),
        Err(PlacementError::AttentionPlacement { family: "qwen4_moe", mode: AttentionPlacement::Context, .. })));
    assert!(matches!(executor.check_attention(Some(AttentionPlacement::Layers), 1, false),
        Err(PlacementError::AttentionPlacement { family: "qwen4_moe", mode: AttentionPlacement::Layers, .. })));
    assert!(matches!(executor.check_attention(Some(AttentionPlacement::Layers), 2, false),
        Err(PlacementError::AttentionPlacement { family: "qwen4_moe", mode: AttentionPlacement::Layers, .. })));

    let family = crate::plan::family_registry::registry().iter().copied()
        .find(|entry| entry.id() == executor.family).unwrap();
    assert_eq!(family.runtime(), cuteafd_loader_plan::plan::RuntimeStatus::Serving);

    let mut req = request(1, 20 * GIB, 2, 0, Onboard::Auto);
    req.executor = executor;
    let local = solve(&req).unwrap();
    assert!(local.layers.iter().all(|layer| layer.mode == W0));
    assert!(local.hops.is_empty());
    executor.check(&local).unwrap();
    for mode in [S0, S1, LayerMode::ContextSplit] {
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

#[allow(dead_code)]
fn group_bytes(p: &Placement, gpu: usize, group: &str) -> u64 {
    p.items[gpu].iter().filter(|i| i.group == group).map(|i| i.bytes).sum()
}

#[allow(dead_code)]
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

#[test]
fn qwen_refuses_shared_solver_empty_owner_chain() {
    let mut req = owner_balance_request();
    req.fixed.push(Demand::new(1, Category::Workspace, "owner1 fixed", 16 * GIB, Basis::Exact));
    assert_eq!(owner_cut(&req), 4);
    let p = solve(&req).unwrap();
    let owners = p.layers.iter().map(|layer| match layer.mode {
        LayerMode::Whole { gpu, .. } => usize::from(gpu), _ => unreachable!(),
    }).collect::<Vec<_>>();
    assert!(cuteafd_loader_qwen4::placement::families::qwen4::check_dual_layer_owners(&owners).is_err());
    req.fixed[0].gpu = 0;
    assert_eq!(owner_cut(&req), 0);
    assert!(cuteafd_loader_qwen4::placement::families::qwen4::check_dual_layer_owners(&[1; 4]).is_err());
    assert!(cuteafd_loader_qwen4::placement::families::qwen4::check_dual_layer_owners(&[]).is_err());
    cuteafd_loader_qwen4::placement::families::qwen4::check_dual_layer_owners(&[0, 0, 1, 1]).unwrap();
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
fn owner_solver_charges_pooled_draft_inventory_without_slot_context_replication() {
    let req = owner_balance_request();
    let tokens = 1usize << 20;
    let full = tokens * 1152;
    let windows = 4 * 8 * 4160 * 1152;
    let cache = cuteafd_loader_plan::formats::dflash::DraftCacheLayout { target_tokens: tokens,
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


fn print_attention_fixture(family: &str, mode: AttentionPlacement, placement: &Placement) {
    let fixed = placement.items.iter().map(|items| items.iter()
        .filter(|i| i.group != "records" && i.category != Category::Experts)
        .map(|i| i.bytes).sum::<u64>()).collect::<Vec<_>>();
    eprintln!("K0 {family} {mode}: pool={} onboard={} fixed={fixed:?}", placement.pool_tokens, placement.onboard_layers);
}

fn conditional_request() -> PlacementRequest {
    let mut req = request(2, 44 * GIB, 0, 4, Onboard::Auto);
    req.movables.push(Movable { id: MovableId::Drafter, parts: vec![MovablePart::new(Bytes2 { resident: 3 * GIB, staging: 0 }, ResidentWeights(3 * GIB))],
        allowed: vec![0, 1], expert_arena: false, conditional: vec![MovableDemands { placement_gpu: 1,
            demands: vec![Demand::new(0, Category::Workspace, "bridge", GIB, Basis::Formula),
                Demand::new(1, Category::Transport, "controls", 256, Basis::Exact)] }] });
    req
}

fn owner_cut(req: &PlacementRequest) -> usize {
    let p = solve(req).unwrap();
    p.layers.iter().take_while(|layer| layer.mode == S0).count()
}
