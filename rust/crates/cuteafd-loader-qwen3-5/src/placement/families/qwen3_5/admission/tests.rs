use super::*;
use crate::families::qwen3_5::tests::native_planner_fixture;
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_placement::{placement::planner, placement::planner::Operation, placement::planner::Pin, placement::planner::Request};
use cuteafd_loader_placement::placement::ResidentWeights;

fn fixture() -> (Qwen35Config, NativeWeights, NativeBuffers, cuteafd_loader_placement::serving_capacity::WeightArenaLayout) {
    let (dir, _, buffers, _) = native_planner_fixture();
    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    let cfg = Qwen35Config::from_hf(&checkpoint.config).unwrap();
    let weights = NativeWeights::native(&checkpoint, &cfg, cuteafd_core::DType::F32).unwrap();
    let arena = crate::families::qwen3_5::weight_layout::target_arena(&checkpoint, &cfg,
        cuteafd_core::DType::F32, crate::families::qwen3_5::weight_layout::DenseFormat::Bf16).unwrap();
    (cfg, weights, buffers, arena)
}

fn budgets() -> Vec<Budget> {
    forecast_budgets(&cuteafd_loader_placement::placement::ARCH_CONTEXTS[1], 96 << 30, 0,
        cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram).unwrap()
}

fn request() -> Request {
    Request { context: (262144).into(), pool: Pin::Auto, onboard: Pin::Auto, prefill: Pin::Auto,
        operation: Operation::Serving, resident_weight_limit: None,
        spark_reply_formats: Default::default() }
}

fn facts<'a>(cfg: &'a Qwen35Config, weights: &'a NativeWeights, buffers: &'a NativeBuffers,
    target_arena: &'a cuteafd_loader_placement::serving_capacity::WeightArenaLayout) -> DenseFacts<'a> {
    DenseFacts { target_pool: None, graph_variant: "fixture".into(), graphs_enabled: true, cfg, weights, target_arena, buffers, slots: 4, record_bytes: 4096, drafter: None, blas_head: serving::BlasHead::TensorLt, serving: None,
        host_prefix: serving::HostPrefixOwners { quota_bytes: 0, chunk_bytes: 0 }, verify_check: false }
}

#[test]
fn sampled_preweight_occupancy_is_one_capacity_neutral_named_owner() {
    let (cfg, weights, buffers, arena) = fixture();
    let occupied = 682_885_120;
    for logical in [96 << 30, 80 << 30] {
        for sampled in [0, occupied] {
            let input = facts(&cfg, &weights, &buffers, &arena);
            let live = sampled_budgets((96 << 30) - sampled, 96 << 30, Some(logical),
                cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram).unwrap();
            let plan = admit(request(), live.clone(), input.clone()).unwrap();
            let previous = solve_prepared(request(), cuteafd_loader_placement::placement::sampled_baseline::testing::budget_side(&live),
                &input, &plan.pool_policy.unwrap()).unwrap();
            assert_eq!(plan.pool_tokens, previous.pool_tokens);
            assert_eq!(plan.decisions, previous.decisions);
            assert_eq!(plan.budgets[0].logical_bytes, logical);
            assert!(matches!(plan.budgets[0].baseline, Baseline::Forecast { occupied: 0, .. }));
            assert_eq!(plan.budgets[1], previous.budgets[1], "host sample is not moved");
            for phase in [Phase::Load, Phase::Ready, Phase::Growth] {
                let items = plan.items_at(Location::coordinator(0), phase).unwrap();
                let owners = items.iter().filter(|item|
                    cuteafd_loader_placement::placement::sampled_baseline::is_source(&item.group)).collect::<Vec<_>>();
                assert_eq!(owners.len(), usize::from(sampled > 0));
                assert_eq!(owners.iter().map(|owner| owner.bytes).sum::<u64>(), sampled);
                let breakdown = cuteafd_loader_placement::placement::reserve::breakdown("rtx0",
                    cuteafd_core::memory_policy::DeviceKind::Gpu, 96 << 30,
                    plan.budgets[0].headroom, &items);
                assert_eq!(breakdown.reserve.iter().filter(|owner|
                    owner.name == "sampled baseline")
                    .map(|owner| owner.bytes).sum::<u64>(), sampled);
                let now = plan.phases.iter().find(|row| row.budget == "rtx0" && row.phase == phase).unwrap();
                let before = previous.phases.iter().find(|row| row.budget == "rtx0" && row.phase == phase).unwrap();
                assert_eq!(now.available - now.owned - now.opaque,
                    before.available - before.owned - before.opaque);
            }
        }
    }
    let offline = admit(request(), budgets(), facts(&cfg, &weights, &buffers, &arena)).unwrap();
    assert!(!offline.facts.allowances.iter().any(|owner|
        cuteafd_loader_placement::placement::sampled_baseline::is_source(&owner.source)));
    assert!(sampled_budgets((96 << 30) + 1, 96 << 30, None,
        cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram).is_err());
}

#[test]
fn sampled_preweight_owner_survives_gpu_reserve_override_without_changing_capacity() {
    use cuteafd_core::memory_policy::MemoryPolicy;
    let (cfg, weights, buffers, arena) = fixture();
    let occupied = 682_885_120;
    for reserve in [0, 200 << 20] {
        MemoryPolicy { gpu_reserve: Some(reserve), ..Default::default() }.scoped(|| {
            let live = sampled_budgets((96 << 30) - occupied, 96 << 30, Some(80 << 30),
                cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram).unwrap();
            let plan = admit(request(), live.clone(), facts(&cfg, &weights, &buffers, &arena)).unwrap();
            let previous = solve_prepared(request(), cuteafd_loader_placement::placement::sampled_baseline::testing::budget_side(&live),
                &facts(&cfg, &weights, &buffers, &arena),
                &plan.pool_policy.unwrap()).unwrap();
            assert_eq!(plan.pool_tokens, previous.pool_tokens);
            assert_eq!(plan.decisions, previous.decisions);
            assert_eq!(plan.budgets[0].headroom, reserve);
            let owners = plan.facts.allowances.iter().filter(|owner|
                cuteafd_loader_placement::placement::sampled_baseline::is_source(&owner.source)).collect::<Vec<_>>();
            assert_eq!(owners.len(), 1);
            assert_eq!(owners[0].bytes, occupied);
            for phase in [Phase::Load, Phase::Ready, Phase::Growth] {
                let now = plan.phases.iter().find(|row| row.budget == "rtx0" && row.phase == phase).unwrap();
                let before = previous.phases.iter().find(|row| row.budget == "rtx0" && row.phase == phase).unwrap();
                assert_eq!(now.available - now.owned - now.opaque,
                    before.available - before.owned - before.opaque);
            }
        });
    }
}

#[test]
fn blas_heads_share_one_pool_only_for_genuine_bf16_drafts() {
    let (cfg, weights, buffers, arena) = fixture();
    for head in [serving::BlasHead::Native, serving::BlasHead::TensorLt, serving::BlasHead::Gemm] {
        for draft in [None, Some(false), Some(true)] {
            let mut input = facts(&cfg, &weights, &buffers, &arena);
            input.blas_head = head;
            input.drafter = draft.map(|gemm_head| DrafterBytes { gemm_head, ..Default::default() });
            let contract = input.prepare(&request()).unwrap();
            let selected = contract.facts(&vec![0; contract.variables.len()], 4).unwrap();
            for phase in [Phase::Load, Phase::DraftLoad, Phase::Ready] {
                let handles = selected.allowances.iter().filter(|owner|
                    owner.source.starts_with("cuBLAS handles:")
                        && owner.lifetime.contains(phase, contract.phase_order))
                    .map(|owner| owner.bytes).sum::<u64>();
                assert_eq!(handles, u64::from(phase != Phase::Load
                    && (head.gemm() || draft == Some(true))) * (64 << 20),
                    "head {head:?}, draft {draft:?}, phase {phase:?}");
            }
        }
    }
}

#[test]
fn auto_pool_matches_the_declared_owners_and_never_shrinks_context() {
    let (cfg, weights, buffers, arena) = fixture();
    let plan = admit(request(), budgets(), facts(&cfg, &weights, &buffers, &arena)).unwrap();
    assert!(plan.pool_tokens > 2 << 20, "an unbounded max grows into the admitted memory");
    assert_eq!(plan.pool_tokens % PAGE_ROWS, 0);
    assert_eq!(plan.decisions.embedding, Some(planner::EmbeddingHome::Device(0)));
    assert!(plan.decisions.onboard_layers.iter().all(Vec::is_empty));
    assert!(plan.decisions.expert_homes.is_empty());
    assert_eq!(plan.decisions.prefill, PrefillShape { rows: PREFILL_ROWS as u64, waves: 1 });
    assert_eq!(plan.decisions.lanes, 1);
    // The admitted plan's owners are exactly the physical declarations at the
    // admitted page count, not a second estimate.
    let contract = facts(&cfg, &weights, &buffers, &arena).prepare(&plan.request).unwrap();
    let declared = contract.facts(&vec![0; contract.variables.len()], plan.pool_tokens / PAGE_ROWS).unwrap();
    let map = |facts: &Facts| {
        facts.allocations.iter().map(|a| (a.id.clone(), (a.bytes, a.shape.clone(), a.view.clone(), a.lifetime)))
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    let left = map(&plan.facts);
    let right = map(&declared);
    // Staging is a named physical owner (or nothing); no pinned allowance
    // stands in for an unmeasured upload buffer any more.
    assert!(!plan.facts.allowances.iter().any(|allowance| allowance.location == Location::PINNED));
    // The retained driver stream slab has a second live stream only when the
    // host prefix cache exists; this plan has no host cache and pays none.
    assert!(!plan.facts.allowances.iter()
        .any(|allowance| allowance.source.starts_with("dense Qwen driver stream slabs")));
    assert_eq!(left.len(), plan.facts.allocations.len(), "duplicate owner id");
    assert_eq!(left.len(), right.len());
    for id in left.keys().chain(right.keys()).collect::<std::collections::BTreeSet<_>>() {
        assert_eq!(left.get(id), right.get(id), "{id}");
    }
    let residency = |facts: &Facts| facts.resident_weights.iter()
        .map(|owner| (owner.id.clone(), owner.weights.0)).collect::<std::collections::BTreeMap<_, _>>();
    assert_eq!(residency(&plan.facts), residency(&declared));
    assert_eq!(plan.facts.resident_weights.iter().map(|owner| owner.weights.0).sum::<u64>(), arena.bytes() as u64);
    assert_arena_charge(&plan.facts, arena.id(), arena.bytes() as u64, Lifetime::RESIDENT);
    assert!(!plan.facts.allocations.iter().any(|owner| owner.location == Location::coordinator(0)
        && owner.id.starts_with("weights.")));
    let pages = plan.pool_tokens / PAGE_ROWS;
    let kv: u64 = plan.facts.allocations.iter()
        .filter(|owner| owner.id.starts_with("kv.") && owner.view.is_none())
        .map(|owner| owner.bytes).sum();
    let full = cfg.attention.iter().filter(|&&kind| kind == HybridAttention::Full).count() as u64;
    // One cudaMalloc per full-attention layer, each rounded to the SM120
    // allocation granularity.
    let per_layer = (pages * PAGE_ROWS * 4096).div_ceil(SM120_ALLOCATION_GRANULARITY_BYTES)
        * SM120_ALLOCATION_GRANULARITY_BYTES;
    assert_eq!(kv, full * per_layer);
    // No drafter: the only compiled extent is the 64-row page table itself.
    let contract = facts(&cfg, &weights, &buffers, &arena).prepare(&plan.request).unwrap();
    assert_eq!(contract.maximum_pages, u32::MAX as u64 / PAGE_ROWS);
}

#[test]
fn drafter_owners_track_pages_and_lower_the_compiled_extent() {
    let (cfg, weights, buffers, arena) = fixture();
    let drafter = DrafterBytes { owned: 4096, weights: ResidentWeights(1024),
        weight_arena: Some(("qwen3_5/mtp/gpu0", 1280)), scratch: 512, shared_scratch: 0, native_programs: vec![], pools: vec![4096],
        workspace_requests: vec![2048, 1024], page_table_bytes: 0, landing: 0, staging: vec![],
        host_prefetch: 2_720_000_000, gemm_head: false };
    let mut input = facts(&cfg, &weights, &buffers, &arena);
    input.drafter = Some(drafter);
    let contract = input.prepare(&request()).unwrap();
    assert_eq!(contract.maximum_pages, i32::MAX as u64 / PAGE_ROWS);
    let plan = admit(request(), budgets(), input.clone()).unwrap();
    let pages = plan.pool_tokens / PAGE_ROWS;
    let owner = |id: &str| plan.facts.allocations.iter().find(|owner| owner.id == id).unwrap();
    assert_eq!(owner("draft.kv.0").bytes,
        (pages * 4096).div_ceil(SM120_ALLOCATION_GRANULARITY_BYTES) * SM120_ALLOCATION_GRANULARITY_BYTES);
    assert_eq!(plan.decisions.draft_home, Some(0));
    assert_eq!(owner("draft.prefetch").bytes, 2_720_000_000);
    assert_eq!(owner("draft.prefetch").location, Location::HOST);
    assert_eq!(owner("draft.prefetch").lifetime, Lifetime { first: Phase::DraftLoad, last: Phase::DraftLoad });
    assert_eq!(owner("qwen3_5/mtp/gpu0").bytes, 1280);
    assert!(!plan.facts.allocations.iter().any(|owner| owner.id == "draft.weights"));
    assert_eq!(owner("draft.runtime").bytes, owned_rest());
    assert_eq!(owner("draft.scratch").bytes, 512);
    assert_eq!(owner("draft.kv.0").lifetime, Lifetime { first: Phase::DraftLoad, last: Phase::Growth });
    assert!(plan.facts.resident_weights.contains(&ResidentWeight { id: "qwen3_5/mtp/gpu0".into(),
        location: Location::coordinator(0), weights: ResidentWeights(1280) }));
    // Direct cudaMalloc requests through 1 MiB share driver blocks (#1607);
    // only larger requests own a rounded 2 MiB backing, not a full-context pool.
    for (pages, expected) in [(4, 16_384), (256, 1_048_576), (257, 2_097_152)] {
        let mut smaller = request();
        smaller.context = (pages * PAGE_ROWS).into();
        smaller.pool = Pin::Exact(pages * PAGE_ROWS);
        let small = admit(smaller, budgets(), input.clone()).unwrap();
        assert_eq!(small.pool_tokens, pages * PAGE_ROWS);
        assert_eq!(small.facts.allocations.iter().find(|owner| owner.id == "draft.kv.0").unwrap().bytes,
            expected, "{pages} draft KV pages");
    }
}

fn owned_rest() -> u64 { 4096 - 1024 }

fn assert_arena_charge(facts: &Facts, id: &str, bytes: u64, lifetime: Lifetime) {
    let roots: Vec<_> = facts.allocations.iter().filter(|owner| owner.id == id).collect();
    assert_eq!(roots.len(), 1);
    let root = roots[0];
    assert_eq!((root.bytes, root.location, root.lifetime), (bytes, Location::coordinator(0), lifetime));
    assert!(root.view.is_none());
    assert_eq!(root.group, "weight arena");
    assert_eq!(facts.resident_weights.iter().filter(|owner| owner.id == id)
        .map(|owner| owner.weights.0).collect::<Vec<_>>(), [bytes]);
    let tails: Vec<_> = facts.allocation_granularity.iter().filter(|tail| tail.id == format!("{id}.tail")).collect();
    assert_eq!(tails.len(), 1);
    let tail = tails[0];
    assert_eq!((tail.location, tail.lifetime), (root.location, lifetime));
    assert_eq!(tail.backings, [GranularityBacking { backing: id.into(), requests: vec![bytes] }]);
    assert_eq!(tail.bytes().unwrap(), allocation_granularity_forecast(&[bytes]).unwrap());
    assert!(matches!(tail.evidence, GranularityEvidence::Forecast));
}

#[test]
fn padded_weight_backings_replace_payload_and_activate_with_their_single_tails() {
    let (cfg, weights, buffers, _) = fixture();
    let payload = weights.layers.iter().sum::<u64>() + weights.norm + weights.head + weights.embedding;
    let arena = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("qwen3_5/target/gpu0",
        [("first".into(), 257), ("rest".into(), payload as usize - 257)]).unwrap();
    assert_eq!(arena.padding_bytes(), 255);
    let mut input = facts(&cfg, &weights, &buffers, &arena);
    input.drafter = Some(DrafterBytes { owned: 4096, weights: ResidentWeights(1024),
        weight_arena: Some(("qwen3_5/mtp/gpu0", 1280)), pools: vec![4096],
        workspace_requests: vec![2048, 1024], ..Default::default() });
    let contract = input.prepare(&request()).unwrap();
    let home = contract.variables.iter().position(|v| matches!(v, Variable::DraftHome(_))).unwrap();
    let components = |id: &str| contract.components.iter().filter(|component| match &component.kind {
        ComponentKind::Allocation { template, .. } => template.id == id,
        ComponentKind::ResidentWeight(owner) => owner.id == id,
        ComponentKind::AllocationGranularity(tail) => tail.id == format!("{id}.tail"),
        _ => false,
    }).collect::<Vec<_>>();
    let target = components(arena.id());
    assert_eq!(target.len(), 3);
    assert!(target.iter().all(|component| component.activation == Activation::always()));
    let draft = components("qwen3_5/mtp/gpu0");
    assert_eq!(draft.len(), 3);
    assert!(draft.iter().all(|component| component.activation == Activation::choice(home, 0)));
    let plan = admit(request(), budgets(), input.clone()).unwrap();
    assert_eq!(plan.facts.phase_order, PhaseOrder::TARGET_THEN_DRAFT);
    assert_arena_charge(&plan.facts, arena.id(), arena.bytes() as u64, Lifetime::RESIDENT);
    assert_arena_charge(&plan.facts, "qwen3_5/mtp/gpu0", 1280,
        Lifetime { first: Phase::DraftLoad, last: Phase::Growth });
    // Two weight-arena tails plus one tail for each side's fixed runtime
    // owners; pool-shaped KV owners price their own tail in `pool_curve`.
    assert_eq!(plan.facts.allocation_granularity.len(), 4);
    assert!(plan.facts.allocation_granularity.iter().any(|tail| tail.id == "dense.runtime.tail"));
    assert!(plan.facts.allocation_granularity.iter().any(|tail| tail.id == "draft.runtime.tail"));
    assert_eq!(plan.facts.allocations.iter().filter(|owner| owner.location == Location::coordinator(0)
        && owner.category == Category::Weights).map(|owner| owner.bytes).sum::<u64>(), arena.bytes() as u64);
    assert_eq!(plan.facts.allocations.iter().find(|owner| owner.id == "qwen3_5/mtp/gpu0").unwrap().category,
        cuteafd_core::memory_layout::MemoryKind::DrafterWeights.category());
    assert_eq!(plan.facts.allocations.iter().find(|owner| owner.id == "draft.runtime").unwrap().bytes, 3072);
    let mut missing = input;
    missing.drafter.as_mut().unwrap().weight_arena = None;
    assert!(matches!(admit(request(), budgets(), missing), Err(Refusal::InvalidFact(_))));
}

#[test]
fn exact_pools_report_typed_refusals_instead_of_shrinking_the_context() {
    let (cfg, weights, buffers, arena) = fixture();
    let input = facts(&cfg, &weights, &buffers, &arena);
    let page_bytes = super::super::host_prefix_geometry(&cfg, input.record_bytes, 0, None).page_bytes;
    let bound = ((96u64 << 30) / page_bytes * PAGE_ROWS).min(u32::MAX as u64) / PAGE_ROWS * PAGE_ROWS;
    for (pool, expected) in [
        (Pin::Exact(PAGE_ROWS), "below context"),
        (Pin::Exact(3 * PAGE_ROWS + 1), "misaligned"),
        (Pin::Exact((32 << 20) * PAGE_ROWS), "beyond the memory bound"),
    ] {
        let mut ask = request();
        ask.pool = pool;
        let refusal = admit(ask, budgets(), input.clone()).unwrap_err();
        match expected {
            "below context" => assert!(matches!(&refusal, Refusal::PoolBelowContext { .. }), "{refusal}"),
            "misaligned" => assert!(matches!(&refusal, Refusal::MisalignedPool { .. }), "{refusal}"),
            _ => assert_eq!(refusal, Refusal::PoolExceedsMemoryBound {
                requested: (32 << 20) * PAGE_ROWS, bound }),
        }
    }
    // Exact pools above the index domain retain the same memory-bound refusal.
    let mut ask = request();
    let requested = (u32::MAX as u64 / PAGE_ROWS) * PAGE_ROWS + PAGE_ROWS;
    ask.pool = Pin::Exact(requested);
    assert_eq!(admit(ask, budgets(), input).unwrap_err(),
        Refusal::PoolExceedsMemoryBound { requested, bound });
}

#[test]
fn serving_selector_and_sampler_owners_keep_their_domains() {
    use super::super::decode::DecodeShape;
    let (cfg, weights, buffers, arena) = fixture();
    for device_sampling in [false, true] {
        let mut previous = None;
        for rows in [64, 1, 16, 32] {
            let mut input = facts(&cfg, &weights, &buffers, &arena);
            let decode = DecodeShape::for_rows(rows).unwrap();
            input.serving = Some(ServingFacts { decode, device_sampling });
            let mut ask = request();
            ask.pool = Pin::Exact(262144);
            let plan = admit(ask, budgets(), input.clone()).unwrap();
            assert!(assert_pooled_small_rounding(&plan, Location::coordinator(0)) >= rows as u64 * 12);
            let selector: Vec<_> = plan.facts.allocations.iter()
                .filter(|owner| owner.id.starts_with("selector")).collect();
            assert_eq!(selector.len(), if device_sampling { 24 } else { 2 });
            assert_eq!(selector[0].id, "selector.output");
            assert_eq!(selector[0].bytes, rows as u64 * 12);
            assert_eq!(selector[0].location, Location::coordinator(0));
            assert_eq!(selector[1].id, "selector.landing");
            assert_eq!(selector[1].bytes, rows as u64 * 12);
            assert_eq!(selector[1].location, Location::PINNED);
            if device_sampling {
                let expected = cuteafd_core::target_sampler_allocations(rows, cfg.vocab).unwrap();
                for owner in expected {
                    let id = format!("selector.sampler.{}", owner.id);
                    let observed = selector.iter().find(|a| a.id == id).unwrap();
                    assert_eq!(observed.bytes, owner.bytes as u64, "{id}");
                    assert_eq!(observed.location, if owner.pinned { Location::PINNED } else { Location::coordinator(0) });
                }
            }
            for owner in &selector {
                let first = if owner.id.starts_with("selector.sampler.") { Phase::Growth } else { Phase::Ready };
                assert_eq!(owner.lifetime, Lifetime { first, last: Phase::Growth });
            }
            for location in [Location::coordinator(0), Location::PINNED] {
                for phase in [Phase::Ready, Phase::Growth] {
                    let items = plan.items_at(location, phase).unwrap();
                    assert_eq!(items.iter().any(|item| item.group == "target sampler"),
                        device_sampling && phase == Phase::Growth);
                    assert!(items.iter().any(|item| item.group == "token selector"));
                }
            }
            let ready = plan.items(Location::coordinator(0)).unwrap();
            assert!(ready.iter().any(|item| item.group == "token selector"));
            let pinned: u64 = selector.iter().filter(|owner| owner.location == Location::PINNED)
                .map(|owner| owner.bytes).sum();
            let host = plan.phases.iter().filter(|row| row.budget == "host")
                .map(|row| row.owned).max().unwrap();
            assert!(host >= pinned);
            for allocation in selector {
                if allocation.location == Location::PINNED {
                    let mapping = plan.facts.driver_page_tables.iter().find(|owner| owner.backing == allocation.id).unwrap();
                    assert_eq!(mapping.mapped_bytes, allocation.bytes);
                } else {
                    let backing = plan.facts.allocation_granularity.iter().flat_map(|owner| &owner.backings)
                        .find(|backing| backing.backing == allocation.id).unwrap();
                    assert_eq!(backing.requests, vec![allocation.bytes]);
                }
            }
            let other = plan.facts.allocations.iter().filter(|owner| !owner.id.starts_with("selector")).cloned().collect::<Vec<_>>();
            if let Some(prior) = &previous { assert_eq!(&other, prior); }
            else { previous = Some(other); }
            assert_eq!(plan.pool_tokens, 262144);
        }
        let mut input = facts(&cfg, &weights, &buffers, &arena);
        input.serving = Some(ServingFacts { decode: DecodeShape::for_rows(128).unwrap(), device_sampling });
        assert!(matches!(admit(request(), budgets(), input), Err(Refusal::InvalidFact(_))));
    }
}

#[test]
fn gdn_slots_and_prefix_marks_are_exact_partitions_of_their_backings() {
    let (cfg, weights, buffers, arena) = fixture();
    let plan = admit(request(), budgets(), facts(&cfg, &weights, &buffers, &arena)).unwrap();
    let layers = cfg.attention.iter().filter(|&&kind| kind == HybridAttention::Gdn).count() as u64;
    let slots = 4u64;
    let conv = (cfg.gdn.conv_kernel - 1) as u64 * cfg.gdn.conv_width() as u64 * 2;
    for (backing, prefix, per_slot) in [
        ("gdn.conv", "gdn.conv.", conv),
        ("gdn.state", "gdn.state.", buffers.state_per_layer as u64 - conv),
    ] {
        let owner = plan.facts.allocations.iter().find(|owner| owner.id == backing).unwrap();
        let mut views: Vec<_> = plan.facts.allocations.iter()
            .filter(|view| view.id.starts_with(prefix)).collect();
        views.sort_by_key(|view| view.view.as_ref().unwrap().offset);
        assert_eq!(views.len() as u64, layers * slots);
        let mut cursor = 0;
        for view in &views {
            assert_eq!(view.view.as_ref().unwrap().backing, backing);
            assert_eq!(view.view.as_ref().unwrap().offset, cursor);
            assert_eq!(view.bytes, per_slot);
            assert_eq!(view.slot, Some((cursor / per_slot % slots) as u32));
            assert!(view.lifetime == Lifetime::TARGET);
            cursor += view.bytes;
        }
        assert_eq!(cursor, owner.bytes);
    }
    let marks: Vec<_> = plan.facts.allocations.iter().filter(|view| view.id.starts_with("prefix.mark."))
        .collect();
    assert_eq!(marks.len(), buffers.marks);
    let prefix = plan.facts.allocations.iter().find(|owner| owner.id == "prefix").unwrap();
    let end = marks.iter().filter_map(|view| view.view.as_ref().map(|view| view.offset + buffers.mark_bytes as u64))
        .max().unwrap();
    assert_eq!(end, prefix.bytes);
    assert!(marks.iter().all(|view| view.view.as_ref().unwrap().backing == "prefix"));
    // Every view's backing is a plain allocation of the same device domain.
    for view in plan.facts.allocations.iter().filter(|owner| owner.view.is_some()) {
        let backing = plan.facts.allocations.iter()
            .find(|owner| owner.id == view.view.as_ref().unwrap().backing).unwrap();
        assert_eq!(backing.location, view.location);
        assert!(backing.view.is_none());
    }
}

#[test]
fn host_memory_is_a_required_fact_and_live_samples_replace_the_forecast() {
    let (_, _, _, _) = fixture();
    assert!(matches!(forecast_budgets(&cuteafd_loader_placement::placement::ARCH_CONTEXTS[1], 96 << 30, 0, (0, 0)),
        Err(Refusal::InvalidFact(_))));
    // No CUDA total reported yet: the nominal 32 GiB class is explicit.
    let forecast = forecast_budgets(&cuteafd_loader_placement::placement::ARCH_CONTEXTS[0], 96 << 30, 0,
        (128 << 30, 64 << 30)).unwrap();
    assert_eq!(forecast[0].physical_bytes, 32 << 30);
    assert!(matches!(forecast[0].baseline, Baseline::Forecast { assumed: true, .. }));
    assert_eq!(forecast[1].locations, [Location::HOST, Location::PINNED]);
    let sampled = sampled_budgets(90 << 30, 96 << 30, None, (128 << 30, 64 << 30)).unwrap();
    assert_eq!(sampled[0].physical_bytes, 96 << 30);
    assert_eq!(sampled[0].logical_bytes, 96 << 30);
    assert!(matches!(sampled[0].baseline, Baseline::Sampled { free, phase: Phase::Load, .. }
        if free == 90 << 30));
    assert!(sampled_budgets(200 << 30, 96 << 30, None, (128 << 30, 64 << 30)).is_err());
}

#[test]
fn onboarding_pins_are_auto_zero_and_refuse_random_layer_counts() {
    let (cfg, weights, buffers, arena) = fixture();
    for onboard in [Pin::Auto, Pin::Exact(0)] {
        let mut ask = request();
        ask.onboard = onboard;
        let plan = admit(ask, budgets(), facts(&cfg, &weights, &buffers, &arena)).unwrap();
        assert!(plan.decisions.onboard_layers.iter().all(Vec::is_empty));
        assert!(plan.decisions.expert_homes.is_empty());
    }
    for layers in [1, 2, u64::MAX] {
        let mut ask = request();
        ask.onboard = Pin::Exact(layers);
        assert!(matches!(admit(ask, budgets(), facts(&cfg, &weights, &buffers, &arena)).unwrap_err(),
            Refusal::InvalidPin("model has 0 routed-expert layers")));
    }
    // A resident-weight limit is a pure policy refusal, not a silent trim.
    let mut ask = request();
    ask.resident_weight_limit = Some(ResidentWeights(1));
    assert!(matches!(admit(ask, budgets(), facts(&cfg, &weights, &buffers, &arena)).unwrap_err(),
        Refusal::ResidentWeightLimit { gpu: 0, .. }));
}

#[test]
fn serving_and_scoring_share_bounded_head_rows_and_validate_geometry() {
    let (cfg, weights, buffers, arena) = fixture();
    let mut ask = request();
    ask.operation = Operation::Scoring;
    assert_eq!(buffers.head_rows, 64);
    assert!(admit(ask, budgets(), facts(&cfg, &weights, &buffers, &arena)).is_ok());
    let mut input = facts(&cfg, &weights, &buffers, &arena);
    input.slots = 0;
    assert!(matches!(admit(request(), budgets(), input).unwrap_err(), Refusal::InvalidFact(_)));
    let mut input = facts(&cfg, &weights, &buffers, &arena);
    input.record_bytes = 0;
    assert!(matches!(admit(request(), budgets(), input).unwrap_err(), Refusal::InvalidFact(_)));
}

#[test]
fn solved_allowances_are_the_only_estimates_in_the_ready_ledger() {
    let (cfg, weights, buffers, arena) = fixture();
    let mut input = facts(&cfg, &weights, &buffers, &arena);
    input.serving = Some(ServingFacts { decode: super::super::decode::DecodeShape::for_rows(64).unwrap(), device_sampling: true });
    let plan = admit(request(), budgets(), input).unwrap();
    let ready = plan.items(Location::coordinator(0)).unwrap();
    assert!(ready.iter().any(|item| item.basis == cuteafd_core::memory_layout::Basis::Estimated));
    let calibrated = plan.facts.allowances.iter().filter(|allowance| !allowance.assumed).collect::<Vec<_>>();
    assert!(!calibrated.is_empty());
    assert!(calibrated.iter().all(|allowance| allowance.source.starts_with("BLAS device initialization")
        || allowance.source.starts_with(SUB_MIB_POOL_GROUP)
        || cuteafd_loader_placement::placement::graph_reserve::is_source(&allowance.source)));
    // Exact items are physical owners; BLAS residency and graph capacity are allowances.
    let exact: u64 = ready.iter().filter(|item| item.basis == cuteafd_core::memory_layout::Basis::Exact)
        .map(|item| item.bytes).sum();
    let declared: u64 = plan.facts.allocations.iter()
        .filter(|owner| owner.view.is_none() && owner.location == Location::coordinator(0)
            && owner.lifetime.contains(Phase::Ready, plan.facts.phase_order))
        .map(|owner| owner.bytes).sum();
    assert_eq!(exact, declared);
    // Phase evaluation reconciles against the sample, never a second solve.
    let row = planner::evaluate(&plan.facts, &plan.budgets).unwrap();
    assert_eq!(row, plan.phases);
}

#[test]
fn host_chunks_and_diagnostic_staging_are_physical_owners_not_allowances() {
    let (cfg, weights, buffers, arena) = fixture();
    let mut input = facts(&cfg, &weights, &buffers, &arena);
    input.host_prefix = serving::HostPrefixOwners { quota_bytes: (1 << 30) + 17, chunk_bytes: 256 << 20 };
    input.verify_check = true;
    let plan = admit(request(), budgets(), input.clone()).unwrap();
    let owners = &plan.facts.allocations;
    let chunks: Vec<_> = owners.iter().filter(|owner| owner.id.starts_with("host.prefix.")).collect();
    assert_eq!(chunks.len(), 4);
    assert!(chunks.iter().all(|owner| owner.location == Location::PINNED && owner.bytes == 256 << 20));
    let reset: u64 = owners.iter().filter(|owner| owner.group == "diagnostic GDN reset staging")
        .map(|owner| owner.bytes).sum();
    let gdn = cfg.attention.iter().filter(|&&kind| kind == HybridAttention::Gdn).count();
    assert_eq!(reset, (buffers.state_per_layer * input.slots * gdn) as u64);
    assert!(!owners.iter().any(|owner| owner.id.starts_with("selector")));
    input.host_prefix.quota_bytes = 0;
    input.host_prefix.chunk_bytes = 0;
    input.verify_check = false;
    let plain = admit(request(), budgets(), input).unwrap();
    assert!(!plain.facts.allocations.iter().any(|owner|
        owner.id.starts_with("host.prefix.") || owner.group == "diagnostic GDN reset staging"));
}

#[test]
fn graph_reserve_is_one_canonical_owner_before_pool_sizing() {
    let (cfg, weights, buffers, arena) = fixture();
    let plan = admit(request(), budgets(), facts(&cfg, &weights, &buffers, &arena)).unwrap();
    let items = plan.reservation_items_at(Location::coordinator(0), Phase::Growth).unwrap();
    let breakdown = cuteafd_loader_placement::placement::reserve::breakdown("rtx0",
        cuteafd_core::memory_policy::DeviceKind::Gpu, 96 << 30, 0, &items);
    let graphs = breakdown.reserve.iter().filter(|row| row.name.contains("graph")).collect::<Vec<_>>();
    assert_eq!(graphs.len(), 1);
    assert_eq!(graphs[0].name, "graph reserve");
    assert_eq!(graphs[0].bytes, crate::serving_capacity::qwen35_graphs::reserve("fixture").unwrap().bytes);
    assert!(graphs[0].bytes > 0);
    let mut disabled = facts(&cfg, &weights, &buffers, &arena);
    disabled.graphs_enabled = false;
    let off = admit(request(), budgets(), disabled).unwrap();
    assert!(!off.facts.allowances.iter().any(|allowance|
        cuteafd_loader_placement::placement::graph_reserve::is_source(&allowance.source)));
    assert!(off.pool_tokens >= plan.pool_tokens);
}

#[test]
fn prepared_pool_matches_plan_and_runtime_and_preserves_strict_requests() {
    use cuteafd_core::memory_policy::MemoryPolicy;
    let (cfg, weights, buffers, arena) = fixture();
    let default = admit(request(), budgets(), facts(&cfg, &weights, &buffers, &arena)).unwrap();
    assert!(default.pool_tokens > 2 << 20, "an unbounded max grows into the admitted memory");
    MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
        let planned = admit(request(), budgets(), facts(&cfg, &weights, &buffers, &arena)).unwrap();
        let live = sampled_budgets(96 << 30, 96 << 30, None,
            cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram).unwrap();
        let served = admit(request(), live, facts(&cfg, &weights, &buffers, &arena)).unwrap();
        assert_eq!(planned.pool_policy, served.pool_policy);
        let pool = planned.pool_policy.unwrap();
        assert_eq!(pool.ceiling(), 2 << 20);
        assert_eq!(pool.maximum_tokens(), 2 << 20);
        assert_eq!(planned.pool_tokens, 2 << 20);
        assert_eq!(planned.decisions.onboard_layers, default.decisions.onboard_layers);
        let mut strict = request();
        strict.pool = Pin::Exact(262_144);
        let pinned = admit(strict, budgets(), facts(&cfg, &weights, &buffers, &arena)).unwrap();
        assert_eq!(pinned.pool_tokens, 262_144);
    });
}

#[test]
fn bms_admission_charges_named_owners_uses_header_stride_and_refuses_native_mtp_and_missing_exports() {
    use cuteafd_core::GqaRowServingLayout;
    let (cfg, weights, plain_buffers, arena) = fixture();
    let full_layers = cfg.full_layer_count();
    assert!(full_layers > 0);
    for (layout, stride, channels, choice, suffix) in [
        (GqaRowServingLayout::I4m, 74_880u64, 2048usize, "i4m", "_kv_i4m"),
        (GqaRowServingLayout::I8I4m, 106_560, 1024, "i8:i4m", "_kv_i8_i4m"),
    ] {
        let buffers = NativeBuffers::new_for_kv(&cfg, 1 << 20, 4, 8, layout).unwrap();
        assert_eq!(buffers.gdn_mark_bytes, plain_buffers.gdn_mark_bytes);
        assert_eq!(
            buffers.mark_bytes - buffers.gdn_mark_bytes,
            full_layers * 64 * channels * 2
        );
        assert_eq!(buffers.verify[0], plain_buffers.verify[0]);
        let mut input = facts(&cfg, &weights, &buffers, &arena);
        input.record_bytes = layout.record_bytes(cfg.kv_heads, cfg.head_dim) as u64;
        assert_eq!(input.kv_page_bytes().unwrap(), stride);
        let plan = admit(request(), budgets(), input.clone()).unwrap();
        let ready = plan.items(Location::coordinator(0)).unwrap();
        let find = |group: &str| ready.iter().find(|i| i.group == group).map(|i| i.bytes);
        assert_eq!(find(cuteafd_core::KV_BMS_STAGING_OWNER), Some((4 * full_layers * 64 * channels * 2) as u64));
        assert_eq!(find(cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER), Some((4096 * channels * 2) as u64));
        assert_eq!(find(cuteafd_core::KV_BMS_SEAL_LIST_OWNER), Some(((8 + 4096 / 64) * cuteafd_core::KV_BMS_PREPARED_SEAL_ENTRY_BYTES) as u64));
        assert_eq!(find(cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER), Some((4096 * 4) as u64));
        let mut mirrors = plan.facts.allocations.iter().filter(|item| item.location == Location::PINNED
            && item.group == cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER && item.view.is_none())
            .map(|item| item.bytes).collect::<Vec<_>>();
        mirrors.sort_unstable();
        assert_eq!(mirrors, [4 * 8, (4 + 4096 / 64) * 8]);
        assert!(ready.iter().all(|item| item.group != "other"));

        // Native MTP (gemm_head == false) with BMS fails closed per RFC #402 C2.
        let mut with_mtp = input.clone();
        with_mtp.drafter = Some(DrafterBytes {
            owned: 1 << 20,
            weights: cuteafd_loader_placement::placement::ResidentWeights(1 << 20),
            weight_arena: None,
            host_prefetch: 0,
            shared_scratch: 0,
            scratch: 0,
            workspace_requests: vec![],
            page_table_bytes: 0,
            landing: 0,
            staging: vec![],
            pools: vec![],
            gemm_head: false,
            native_programs: vec![],
        });
        assert!(admit(request(), budgets(), with_mtp).is_err(), "{layout} native MTP must fail closed");

        // Missing BMS programs in manifest fail closed with typed BmsKernelsNotExported.
        let err = super::super::validate_program_inventory(&cfg, &[], "qwen35", layout, false).unwrap_err();
        let bms = err.downcast_ref::<cuteafd_core::BmsKernelsNotExported>()
            .expect("missing dense BMS programs must surface typed BmsKernelsNotExported");
        assert_eq!((bms.family, bms.key, bms.choice), ("qwen3_5", "GQA_KV_CACHE", choice));
        for expected in [
            format!("qwen35_attn_post{suffix}"),
            format!("qwen35_full_gqa{suffix}_m64"),
            format!("qwen35_full_gqa{suffix}_m4096"),
            format!("qwen35_bms_seal{suffix}"),
            format!("qwen35_bms_seal_from{suffix}"),
        ] {
            assert!(bms.missing.contains(&expected), "missing {} lacks {expected}", bms.missing);
        }
    }
    // Mixed rotated i8:i4mr and uncertified dense widths are refused at public NativeBuffers admission.
    let mut uncertified = cfg.clone();
    uncertified.hidden = 2560;
    uncertified.intermediate = 9216;
    assert!(NativeBuffers::new_for_kv(&uncertified, 1 << 20, 4, 8, GqaRowServingLayout::I4mr).is_err());
    assert!(NativeBuffers::new_for_kv(&cfg, 1 << 20, 4, 8, GqaRowServingLayout::I8I4mr).is_err());
}

#[test]
fn rht128_i4mr_global_plan_2rtx_seed_immunity_public_fail_closed_and_candidate_admission() {
    use cuteafd_core::{GqaRowServingLayout, Rht128Role};
    use cuteafd_loader_io::{qwen::GdnGeometry, qwen::GdnOutputGate, qwen::HybridAttention};
    use crate::{placement::families::qwen3_5::admit, placement::families::qwen3_5::admit_bms_candidate, placement::families::qwen3_5::bms_programs, placement::families::qwen3_5::rht128_prefix_digest, placement::families::qwen3_5::rht128_table_plan, placement::families::qwen3_5::validate_program_inventory, placement::families::qwen3_5::validate_program_inventory_bms_candidate};

    // 1. Exact Rht128SignArena bytes for qwen35 (32 layers, 8 full -> 4,096 B) & qwen38 (64 layers, 16 full -> 8,192 B).
    let make_dense_cfg = |layers: usize| Qwen35Config {
        hidden: 5120, intermediate: 17408, vocab: 248320,
        attention: (0..layers).map(|l| if l % 4 == 3 { HybridAttention::Full } else { HybridAttention::Gdn }).collect(),
        heads: 24, kv_heads: 4, head_dim: 256,
        gdn: GdnGeometry { key_heads: 16, value_heads: 48, key_dim: 128, value_dim: 128,
            conv_kernel: 4, output_gate: GdnOutputGate::Silu },
        rope_dim: 64, rope_theta: 1e7, rms_norm_eps: 1e-6, max_context: 262144, mtp_layers: 0, tied_embeddings: false,
    };
    let q35 = make_dense_cfg(32);
    let q38 = make_dense_cfg(64);
    assert_eq!(rht128_table_plan(&q35, &vec![0; 32], 0, GqaRowServingLayout::I4mr).unwrap().total_bytes(), 4_096);
    assert_eq!(rht128_table_plan(&q38, &vec![0; 64], 0, GqaRowServingLayout::I4mr).unwrap().total_bytes(), 8_192);
    assert_eq!(rht128_table_plan(&q35, &vec![0; 32], 0, GqaRowServingLayout::I4m).unwrap().total_bytes(), 0);
    assert_eq!(rht128_table_plan(&q38, &vec![0; 64], 0, GqaRowServingLayout::Bf16).unwrap().total_bytes(), 0);

    // 2. 2-RTX rank 1 preserves GLOBAL HF layer 35 sign words (explicitly immune to local_cfg.attention compaction!).
    let q38_all0 = vec![0usize; 64];
    let q38_dual: Vec<usize> = (0..64).map(|l| usize::from(l >= 32)).collect();
    let single_plan = rht128_table_plan(&q38, &q38_all0, 0, GqaRowServingLayout::I4mr).unwrap();
    let dual_r0 = rht128_table_plan(&q38, &q38_dual, 0, GqaRowServingLayout::I4mr).unwrap();
    let dual_r1 = rht128_table_plan(&q38, &q38_dual, 1, GqaRowServingLayout::I4mr).unwrap();
    assert_eq!((dual_r0.total_bytes(), dual_r1.total_bytes()), (4_096, 4_096));
    let s_bytes = single_plan.materialize_host_bytes();
    let r1_bytes = dual_r1.materialize_host_bytes();
    let s35 = single_plan.layer_offsets(35).unwrap();
    let d35 = dual_r1.layer_offsets(35).unwrap();
    let s_k35 = &s_bytes[s35.k_offset.unwrap()..s35.k_offset.unwrap() + 32];
    let d_k35 = &r1_bytes[d35.k_offset.unwrap()..d35.k_offset.unwrap() + 32];
    let s_v35 = &s_bytes[s35.v_offset.unwrap()..s35.v_offset.unwrap() + 32];
    let d_v35 = &r1_bytes[d35.v_offset.unwrap()..d35.v_offset.unwrap() + 32];
    assert_eq!(d_k35, s_k35, "2-RTX rank 1 layer 35 K signs must match 1-RTX global layer 35");
    assert_eq!(d_v35, s_v35, "2-RTX rank 1 layer 35 V signs must match 1-RTX global layer 35");
    let read_u32s = |slice: &[u8]| slice.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
    assert_eq!(read_u32s(d_k35), cuteafd_core::rht128_sign_words(35, Rht128Role::K, 256).unwrap());
    assert_ne!(read_u32s(d_k35), cuteafd_core::rht128_sign_words(3, Rht128Role::K, 256).unwrap());

    // Prefix digest is None on unrotated and topology-distinct Some(digest) on i4mr.
    assert_eq!(rht128_prefix_digest(&q38, &q38_all0, 1, GqaRowServingLayout::I4m).unwrap(), None);
    let d_single = rht128_prefix_digest(&q38, &q38_all0, 1, GqaRowServingLayout::I4mr).unwrap().unwrap();
    let d_dual = rht128_prefix_digest(&q38, &q38_dual, 2, GqaRowServingLayout::I4mr).unwrap().unwrap();
    assert_ne!(d_single, d_dual);

    // 3. Reused base i4m sealers in bms_programs; public validators stay fail-closed; private candidate admits i4mr.
    assert_eq!(
        bms_programs("qwen35", GqaRowServingLayout::I4mr),
        vec![
            "qwen35_attn_post_kv_i4mr",
            "qwen35_full_gqa_kv_i4mr_m64",
            "qwen35_full_gqa_kv_i4mr_m4096",
            "qwen35_bms_seal_kv_i4m",
            "qwen35_bms_seal_from_kv_i4m",
        ]
    );
    let (cfg, weights, _, arena) = fixture();
    let mut uncertified = cfg.clone();
    uncertified.hidden = 2560;
    uncertified.intermediate = 9216;
    // Public validator reaches manifest check (BmsKernelsNotExported) on promoted 9B qwen35,
    // while keeping uncertified geometries, mismatched prefixes, and i8:i4mr fail-closed.
    let pub_missing = validate_program_inventory(&cfg, &[], "qwen35", GqaRowServingLayout::I4mr, false).unwrap_err();
    assert!(pub_missing.downcast_ref::<cuteafd_core::BmsKernelsNotExported>().is_some(), "{pub_missing}");
    let uncert_err = validate_program_inventory(&uncertified, &[], "qwen35", GqaRowServingLayout::I4mr, false).unwrap_err();
    assert!(uncert_err.to_string().contains("not supported yet"), "{uncert_err}");
    assert!(validate_program_inventory(&cfg, &[], "qwen35", GqaRowServingLayout::I8I4mr, false).is_err());
    assert!(validate_program_inventory_bms_candidate(&cfg, &[], "qwen35", GqaRowServingLayout::I8I4mr, false).is_err());
    let missing_err = validate_program_inventory_bms_candidate(&cfg, &[], "qwen35", GqaRowServingLayout::I4mr, false).unwrap_err();
    let missing = missing_err.downcast_ref::<cuteafd_core::BmsKernelsNotExported>().unwrap();
    assert_eq!((missing.family, missing.key, missing.choice), ("qwen3_5", "GQA_KV_CACHE", "i4mr"));

    // 4. Public admit refuses uncertified widths and 2xRTX admit_dual even with candidate NativeBuffers;
    //    public 1xRTX 9B admit and private candidate admit both charge rht128-sign-tables with other_bytes == 0.
    assert!(NativeBuffers::new_bms_candidate(&cfg, 1 << 20, 4, 8, GqaRowServingLayout::I8I4mr).is_err());
    let cand_buffers = NativeBuffers::new_bms_candidate(&cfg, 1 << 20, 4, 8, GqaRowServingLayout::I4mr).unwrap();
    let expected_rht = (cfg.full_layer_count() * 512) as u64;
    assert_eq!(cand_buffers.bms.unwrap().rht128_bytes, expected_rht);
    let mut input = facts(&cfg, &weights, &cand_buffers, &arena);
    input.record_bytes = GqaRowServingLayout::I4mr.record_bytes(cfg.kv_heads, cfg.head_dim) as u64;

    let uncert_buffers = NativeBuffers::new_bms_candidate(&uncertified, 1 << 20, 4, 8, GqaRowServingLayout::I4mr).unwrap();
    let mut uncert_input = facts(&uncertified, &weights, &uncert_buffers, &arena);
    uncert_input.record_bytes = GqaRowServingLayout::I4mr.record_bytes(uncertified.kv_heads, uncertified.head_dim) as u64;
    let pub_err = admit(request(), budgets(), uncert_input).unwrap_err();
    assert!(pub_err.to_string().contains("BMS page format"), "{pub_err}");

    for plan in [
        admit(request(), budgets(), input.clone()).unwrap(),
        admit_bms_candidate(request(), budgets(), input.clone()).unwrap(),
    ] {
        let ready = plan.items(Location::coordinator(0)).unwrap();
        let signs = ready.iter().find(|i| i.group == cuteafd_core::RHT128_SIGN_TABLES_OWNER)
            .expect("dense i4mr must charge rht128-sign-tables");
        assert_eq!(signs.bytes, expected_rht);
        let bd = cuteafd_loader_placement::placement::reserve::breakdown(
            "rtx0", cuteafd_core::memory_policy::DeviceKind::Gpu, 96 << 30, 0, &ready,
        );
        assert_eq!(bd.other_bytes, 0);
        let upload = plan.facts.allocations.iter().find(|a| a.group == "shared/rht128-upload")
            .expect("dense i4mr must charge load-only rht128 upload");
        assert_eq!((upload.location, upload.bytes, upload.lifetime),
            (Location::PINNED, expected_rht, Lifetime { first: Phase::Load, last: Phase::Load }));
    }

    // Dual-GPU public admit_dual refuses i4mr; private admit_dual_bms_candidate admits cleanly.
    let mut dual_budgets = budgets();
    let mut rtx1 = dual_budgets[0].clone();
    rtx1.id = "rtx1".into();
    rtx1.locations = vec![Location::coordinator(1)];
    dual_budgets.insert(1, rtx1);
    let pub_dual_err = super::super::dual::admit_dual(request(), dual_budgets.clone(), input.clone()).err()
        .expect("public admit_dual must refuse i4mr");
    assert!(pub_dual_err.to_string().contains("BMS page format"), "{pub_dual_err}");
    let dual_adm = super::super::dual::admit_dual_bms_candidate(request(), dual_budgets, input).unwrap();
    let mut dual_signs = 0u64;
    for rank in 0u8..2 {
        let items = dual_adm.plan.items(Location::coordinator(rank)).unwrap();
        if let Some(s) = items.iter().find(|i| i.group == cuteafd_core::RHT128_SIGN_TABLES_OWNER) {
            dual_signs += s.bytes;
        }
        let bd = cuteafd_loader_placement::placement::reserve::breakdown(
            format!("rtx{rank}"), cuteafd_core::memory_policy::DeviceKind::Gpu, 96 << 30, 0, &items,
        );
        assert_eq!(bd.other_bytes, 0);
    }
    assert_eq!(dual_signs, expected_rht);
}

#[test]
fn wave1_public_dense_qwen_1rtx_i4mr_admits_27b_and_9b_while_2rtx_uncertified_i8i4mr_and_mtp_stay_refused() {
    use cuteafd_core::{GqaRowServingLayout, RHT128_SIGN_TABLES_OWNER};
    use cuteafd_loader_io::{qwen::GdnGeometry, qwen::GdnOutputGate, qwen::HybridAttention};
    use crate::{placement::families::qwen3_5::admit, placement::families::qwen3_5::is_public_rht128_i4mr, placement::families::qwen3_5::is_qwen35_9b_geometry, placement::families::qwen3_5::is_qwen38_geometry, placement::families::qwen3_5::public_rht128_i4mr_prefix, placement::families::qwen3_5::validate_program_inventory};

    let q35 = Qwen35Config {
        hidden: 4096, intermediate: 12288, vocab: 64,
        attention: vec![HybridAttention::Gdn, HybridAttention::Gdn, HybridAttention::Gdn, HybridAttention::Full],
        heads: 16, kv_heads: 4, head_dim: 256,
        gdn: GdnGeometry { key_heads: 16, value_heads: 32, key_dim: 128, value_dim: 128,
            conv_kernel: 4, output_gate: GdnOutputGate::Silu },
        rope_dim: 64, rope_theta: 1e7, rms_norm_eps: 1e-6, max_context: 262144, mtp_layers: 0, tied_embeddings: false,
    };
    let q38 = Qwen35Config {
        hidden: 5120, intermediate: 17408, vocab: 64,
        attention: (0..4).map(|l| if l == 3 { HybridAttention::Full } else { HybridAttention::Gdn }).collect(),
        heads: 24, kv_heads: 4, head_dim: 256,
        gdn: GdnGeometry { key_heads: 16, value_heads: 48, key_dim: 128, value_dim: 128,
            conv_kernel: 4, output_gate: GdnOutputGate::Silu },
        rope_dim: 64, rope_theta: 1e7, rms_norm_eps: 1e-6, max_context: 262144, mtp_layers: 0, tied_embeddings: false,
    };
    let q4b = Qwen35Config { hidden: 2560, intermediate: 9216, ..q35.clone() };

    // 1. Predicate matrix: ONLY (qwen3_8 27B | qwen3_5 9B, I4mr, ranks == 1) are publicly unlocked.
    assert!(is_qwen35_9b_geometry(&q35) && !is_qwen38_geometry(&q35));
    assert!(is_qwen38_geometry(&q38) && !is_qwen35_9b_geometry(&q38));
    assert!(!is_qwen35_9b_geometry(&q4b) && !is_qwen38_geometry(&q4b));
    assert_eq!(public_rht128_i4mr_prefix(&q38, GqaRowServingLayout::I4mr, 1), Some("qwen38"));
    assert_eq!(public_rht128_i4mr_prefix(&q35, GqaRowServingLayout::I4mr, 1), Some("qwen35"));
    assert_eq!(public_rht128_i4mr_prefix(&q4b, GqaRowServingLayout::I4mr, 1), None);
    assert!(is_public_rht128_i4mr(&q38, GqaRowServingLayout::I4mr, 1));
    assert!(is_public_rht128_i4mr(&q35, GqaRowServingLayout::I4mr, 1));
    for cfg in [&q38, &q35] {
        assert!(!is_public_rht128_i4mr(cfg, GqaRowServingLayout::I4mr, 0));
        assert!(!is_public_rht128_i4mr(cfg, GqaRowServingLayout::I4mr, 2));
        assert!(!is_public_rht128_i4mr(cfg, GqaRowServingLayout::I8I4mr, 1));
        assert!(!is_public_rht128_i4mr(cfg, GqaRowServingLayout::I4m, 1));
    }
    // Every single per-layer dim perturbation of qwen3_5 9B fails closed.
    let perturbations = [
        Qwen35Config { hidden: 3072, ..q35.clone() },
        Qwen35Config { intermediate: 14336, ..q35.clone() },
        Qwen35Config { heads: 20, ..q35.clone() },
        Qwen35Config { gdn: GdnGeometry { value_heads: 40, ..q35.gdn }, ..q35.clone() },
        Qwen35Config { kv_heads: 8, ..q35.clone() },
        Qwen35Config { head_dim: 128, ..q35.clone() },
    ];
    for bad in &perturbations {
        assert!(!is_qwen35_9b_geometry(bad));
        assert!(!is_public_rht128_i4mr(bad, GqaRowServingLayout::I4mr, 1));
        assert!(NativeBuffers::new_for_kv(bad, 1 << 20, 4, 8, GqaRowServingLayout::I4mr).is_err());
    }

    // 2. Public NativeBuffers, validate_program_inventory, and admit accept BOTH 1xRTX 27B and 9B,
    //    while refusing mismatched prefixes, 2xRTX, uncertified geometries, i8:i4mr, and native MTP.
    let (_, weights, _, arena) = fixture();
    for (label, cfg, own_prefix, wrong_prefix) in [
        ("qwen3_8 27B", &q38, "qwen38", "qwen35"),
        ("qwen3_5 9B", &q35, "qwen35", "qwen38"),
    ] {
        let buffers = NativeBuffers::new_for_kv(cfg, 1 << 20, 4, 8, GqaRowServingLayout::I4mr).unwrap();
        let expected_rht = (cfg.full_layer_count() * 512) as u64;
        assert_eq!(buffers.bms.unwrap().rht128_bytes, expected_rht, "{label}");
        assert!(NativeBuffers::new_for_owners(cfg, &[0, 0, 0, 0], 0, 1 << 20, 4, 8, GqaRowServingLayout::I4mr).is_ok(), "{label}");
        assert!(NativeBuffers::new_for_owners(cfg, &[0, 0, 1, 1], 0, 1 << 20, 4, 8, GqaRowServingLayout::I4mr).is_err(), "{label}");
        assert!(NativeBuffers::new_for_owners(cfg, &[0, 0, 1, 1], 1, 1 << 20, 4, 8, GqaRowServingLayout::I4mr).is_err(), "{label}");
        assert!(NativeBuffers::new_for_kv(cfg, 1 << 20, 4, 8, GqaRowServingLayout::I8I4mr).is_err(), "{label}");

        let missing_err = validate_program_inventory(cfg, &[], own_prefix, GqaRowServingLayout::I4mr, false).unwrap_err();
        let missing = missing_err.downcast_ref::<cuteafd_core::BmsKernelsNotExported>()
            .unwrap_or_else(|| panic!("{label}: expected BmsKernelsNotExported, got {missing_err}"));
        assert_eq!((missing.family, missing.key, missing.choice), ("qwen3_5", "GQA_KV_CACHE", "i4mr"), "{label}");
        let cross_err = validate_program_inventory(cfg, &[], wrong_prefix, GqaRowServingLayout::I4mr, false).unwrap_err();
        assert!(cross_err.to_string().contains("not supported yet"), "{label} cross-prefix: {cross_err}");
        let mixed_err = validate_program_inventory(cfg, &[], own_prefix, GqaRowServingLayout::I8I4mr, false).unwrap_err();
        assert!(mixed_err.to_string().contains("not supported yet"), "{label} i8:i4mr: {mixed_err}");

        let mut input = facts(cfg, &weights, &buffers, &arena);
        input.record_bytes = GqaRowServingLayout::I4mr.record_bytes(cfg.kv_heads, cfg.head_dim) as u64;

        let plan = admit(request(), budgets(), input.clone()).unwrap();
        let ready = plan.items(Location::coordinator(0)).unwrap();
        let signs = ready.iter().find(|i| i.group == RHT128_SIGN_TABLES_OWNER)
            .unwrap_or_else(|| panic!("{label}: public 1xRTX i4mr must charge rht128-sign-tables"));
        assert_eq!(signs.bytes, expected_rht, "{label}");
        let bd = cuteafd_loader_placement::placement::reserve::breakdown(
            "rtx0", cuteafd_core::memory_policy::DeviceKind::Gpu, 96 << 30, 0, &ready,
        );
        assert_eq!(bd.other_bytes, 0, "{label}");

        // Native MTP with i4mr stays strictly refused.
        let mut mtp_input = input.clone();
        mtp_input.drafter = Some(DrafterBytes {
            owned: 4096, weights: ResidentWeights(1024), weight_arena: Some(("qwen3_5/mtp/gpu0", 1280)),
            pools: vec![4096], gemm_head: false, ..Default::default()
        });
        let mtp_err = admit(request(), budgets(), mtp_input).unwrap_err();
        assert!(mtp_err.to_string().contains("refuses native MTP"), "{label}: {mtp_err}");

        // 2xRTX budgets passed to public admit or public admit_dual stay strictly fail-closed (NeedsBmsRollout).
        let mut dual_budgets = budgets();
        let mut rtx1 = dual_budgets[0].clone();
        rtx1.id = "rtx1".into();
        rtx1.locations = vec![Location::coordinator(1)];
        dual_budgets.insert(1, rtx1);
        let dual_admit_err = admit(request(), dual_budgets.clone(), input.clone()).unwrap_err();
        assert!(dual_admit_err.to_string().contains("BMS page format"), "{label}: {dual_admit_err}");
        let dual_err = super::super::dual::admit_dual(request(), dual_budgets, input).err()
            .unwrap_or_else(|| panic!("{label}: public admit_dual must refuse 2xRTX i4mr"));
        assert!(dual_err.to_string().contains("BMS page format"), "{label}: {dual_err}");
    }
    assert!(validate_program_inventory(&q4b, &[], "qwen35", GqaRowServingLayout::I4mr, false)
        .unwrap_err().to_string().contains("not supported yet"));
}

#[test]
fn wave1_public_dense_qwen_i4mr_rejects_multirank_and_invalid_coordinator_budgets() {
    use cuteafd_core::GqaRowServingLayout;
    use cuteafd_loader_io::{qwen::GdnGeometry, qwen::GdnOutputGate, qwen::HybridAttention};
    use crate::placement::families::qwen3_5::admit;

    let q35 = Qwen35Config {
        hidden: 4096, intermediate: 12288, vocab: 64,
        attention: (0..4).map(|l| if l == 3 { HybridAttention::Full } else { HybridAttention::Gdn }).collect(),
        heads: 16, kv_heads: 4, head_dim: 256,
        gdn: GdnGeometry { key_heads: 16, value_heads: 32, key_dim: 128, value_dim: 128,
            conv_kernel: 4, output_gate: GdnOutputGate::Silu },
        rope_dim: 64, rope_theta: 1e7, rms_norm_eps: 1e-6, max_context: 262144, mtp_layers: 0, tied_embeddings: false,
    };
    let q38 = Qwen35Config {
        hidden: 5120, intermediate: 17408, heads: 24,
        gdn: GdnGeometry { value_heads: 48, ..q35.gdn },
        ..q35.clone()
    };
    let (_, weights, _, arena) = fixture();

    for (label, cfg) in [("qwen3_8 27B", &q38), ("qwen3_5 9B", &q35)] {
        let buffers = NativeBuffers::new_for_kv(cfg, 1 << 20, 4, 8, GqaRowServingLayout::I4mr).unwrap();
        let mut input = facts(cfg, &weights, &buffers, &arena);
        input.record_bytes = GqaRowServingLayout::I4mr.record_bytes(cfg.kv_heads, cfg.head_dim) as u64;

        // Review #1485 (3): a single budget listing both Coordinator(0) and Coordinator(1)
        // has 2 distinct coordinator ranks and MUST fail closed (NeedsBmsRollout).
        let mut combined_two_rank = budgets();
        combined_two_rank[0].locations = vec![Location::coordinator(0), Location::coordinator(1)];
        let combined_err = admit(request(), combined_two_rank, input.clone()).unwrap_err();
        assert!(combined_err.to_string().contains("BMS page format"), "{label} combined 2-rank budget: {combined_err}");

        // Single budget with non-zero coordinator rank only (missing rank 0) MUST fail closed.
        let mut rank1_only = budgets();
        rank1_only[0].locations = vec![Location::coordinator(1)];
        let rank1_err = admit(request(), rank1_only, input.clone()).unwrap_err();
        assert!(rank1_err.to_string().contains("BMS page format"), "{label} rank1-only budget: {rank1_err}");

        // Missing coordinator budget (host-only) MUST fail closed.
        let host_only = vec![budgets().remove(1)];
        let host_only_err = admit(request(), host_only, input.clone()).unwrap_err();
        assert!(host_only_err.to_string().contains("BMS page format"), "{label} host-only budget: {host_only_err}");

        // Duplicate Coordinator(0) across two budgets MUST fail closed.
        let mut dup_rank0 = budgets();
        let mut extra_rtx0 = dup_rank0[0].clone();
        extra_rtx0.id = "rtx0_dup".into();
        dup_rank0.insert(1, extra_rtx0);
        let dup_err = admit(request(), dup_rank0, input.clone()).unwrap_err();
        assert!(dup_err.to_string().contains("BMS page format"), "{label} duplicate rank0 budgets: {dup_err}");

        // Review #1490 (2): presence of any Device::Spark(_) budget MUST fail closed (no-Spark 1xRTX only).
        let mut with_spark = budgets();
        let mut spark_budget = with_spark[0].clone();
        spark_budget.id = "spark0".into();
        spark_budget.locations = vec![Location { device: Device::Spark(0), domain: cuteafd_loader_placement::placement::planner::Domain::Device }];
        with_spark.push(spark_budget);
        let spark_err = admit(request(), with_spark, input).unwrap_err();
        assert!(spark_err.to_string().contains("BMS page format"), "{label} spark mixed budget: {spark_err}");
    }
}

#[test]
fn wide_graph_golden_charges_target_owners_and_stays_out_of_public_admission() {
    use super::super::decode::DecodeCapacity;
    let (cfg, weights, _, arena) = fixture();
    let buffers = NativeBuffers::for_decode_candidate(&cfg, None, 1 << 20, 1, 0,
        cuteafd_core::GqaRowServingLayout::Bf16, DecodeCapacity::M128).unwrap();
    let mut input = facts(&cfg, &weights, &buffers, &arena);
    input.slots = 1;
    assert!(admit_wide_golden(request(), budgets(), input.clone()).is_err());
    input.graph_variant.push_str("-m128-golden");
    assert!(admit(request(), budgets(), input.clone()).is_err());
    let plan = admit_wide_golden(request(), budgets(), input.clone()).unwrap();
    let bytes = |id: &str| plan.facts.allocations.iter().find(|a| a.id == id).unwrap().bytes as usize;
    assert_eq!(bytes("verify.1"), 128 * cfg.vocab * 4);
    assert_eq!(bytes("verify.2"), 128 * cfg.hidden * cfg.attention.len() * 2);
    assert_eq!(bytes("gdn.replay"), buffers.replay_per_layer * (cfg.attention.len() - cfg.full_layer_count()));
    let ready = plan.items(Location::coordinator(0)).unwrap();
    assert_eq!(cuteafd_loader_placement::placement::reserve::breakdown(
        "rtx0", cuteafd_core::memory_policy::DeviceKind::Gpu, 96 << 30, 0, &ready).other_bytes, 0);
    input.serving = Some(ServingFacts {
        decode: super::super::decode::DecodeShape::for_rows(128).unwrap(), device_sampling: true,
    });
    assert!(admit_wide_golden(request(), budgets(), input).is_err());
}
