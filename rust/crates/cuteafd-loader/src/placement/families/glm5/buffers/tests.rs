use super::*;
use crate::placement::planner::{self, Budget, Contract, Facts, Variable};

/// The searched extent: an independent cudaMalloc request rounds to its own
/// driver block; sub-block requests stay exact and share blocks.
fn searched(exact: u64) -> u64 {
    if planner::independent_request(exact) {
        exact + planner::allocation_granularity_forecast(&[exact]).unwrap()
    } else { exact }
}

pub(super) fn cfg() -> GlmDsaConfig {
    GlmDsaConfig::from_hf(&crate::plan::testing::glm5_config()).unwrap()
}

pub(super) fn target(device: u8) -> TargetBuffers {
    TargetBuffers {
        device,
        lead: device == 0,
        page_tokens: 128,
        maximum_pages: 128,
        context: 4096,
        partitioned: true,
        owned_layers: vec![true, false],
        split_heads: true,
        router: false,
        native_head: false,
        decode: Some(GlmScratch {
            programs: 81,
            topk: 1024,
        }),
        prefill: Some((
            PrefillShape { rows: 64, waves: 3 },
            GlmScratch {
                programs: 2048,
                topk: 7,
            },
        )),
        payload_row_bytes: 0,
        core_rows: false, attention_partial_bytes: 2, down_partial_bytes: 2,
    }
}

fn facts(target: &TargetBuffers, pages: u64) -> Facts {
    facts_for_config(target, pages, &cfg())
}

fn facts_for_config(target: &TargetBuffers, pages: u64, config: &GlmDsaConfig) -> Facts {
    let mut contract = Contract::fixed(
        target.page_tokens,
        target.maximum_pages,
        2,
        Facts { allocation_granularity: vec![], driver_page_tables: vec![], resident_weights: vec![],
            phase_order: crate::placement::planner::PhaseOrder::DRAFT_THEN_TARGET,
            allocations: vec![],
            deferred: vec![],
            sequential: vec![],
            reservations: vec![], allowances: vec![],
        },
    );
    contract.variables = vec![
        Variable::Prefill(vec![target.prefill.as_ref().unwrap().0]),
        Variable::Lanes(vec![1]),
    ];
    contract.components = target.components(config).unwrap();
    contract.facts(&[0, 0], pages).unwrap()
}

fn budgets() -> Vec<Budget> {
    [
        Location::coordinator(0),
        Location::coordinator(1),
        Location::PINNED,
    ]
    .into_iter()
    .enumerate()
    .map(|(i, location)| Budget {
        id: format!("test.{i}"),
        locations: vec![location],
        physical_bytes: 1 << 40,
        logical_bytes: 1 << 40,
        baseline: planner::Baseline::Forecast {
            occupied: 0,
            source: "test only".into(),
            assumed: false,
        },
        headroom: 0,
    })
    .collect()
}

#[test]
fn glm_and_ml4_serving_heads_keep_exact_bounded_charges_across_shapes() {
    let configs = [cfg(), GlmDsaConfig::from_hf(&crate::plan::testing::mistral_large4_config()).unwrap()];
    for config in configs {
        for device in [0, 1] {
            for rows in [64, 512, 2048, 2752, 4096] {
                for waves in [1, 2, 4] {
                    let mut target = target(device);
                    target.prefill.as_mut().unwrap().0 = PrefillShape { rows, waves };
                    let facts = facts_for_config(&target, 32, &config);
                    for (phase, head_rows) in [("decode", 64), ("prefill", rows.min(64))] {
                        let id = format!("glm.target.gpu.{device}.{phase}.logits");
                        let owner = facts.allocations.iter().find(|a| a.id == id).unwrap();
                        let bytes = if device == 0 { head_rows * config.vocab_size as u64 * 4 } else { 256 };
                        assert_eq!(owner.bytes, searched(bytes));
                        assert!(owner.view.is_none());
                        assert_eq!(facts.allocations.iter().filter(|a| a.id == id).count(), 1);
                    }
                }
            }
        }
    }
}

#[test]
fn synchronous_upload_successor_uses_one_checked_workspace_span_and_decode_floor() {
    for (rows, waves, expected) in [(1, 1, 256), (64, 1, 256), (128, 3, 1536),
        (2752, 3, 33024), (4096, 4, 65536)] {
        let owner = sync_h2d_successor(PrefillShape { rows, waves }).unwrap();
        assert_eq!(owner.bytes, expected);
        assert_eq!(owner.shape, [expected]);
        assert_eq!(owner.id, "glm.upload.sync-successor");
        assert_eq!(owner.location, Location::PINNED);
        assert_eq!(owner.category, Category::Staging);
        assert_eq!(owner.lifetime, Lifetime { first: Phase::Warmup, last: Phase::Growth });
        assert!(owner.view.is_none());
    }
    for shape in [PrefillShape { rows: 0, waves: 1 }, PrefillShape { rows: 64, waves: 0 }] {
        assert!(matches!(sync_h2d_successor(shape), Err(Refusal::InvalidFact(_))));
    }
    for shape in [PrefillShape { rows: u64::MAX, waves: 2 },
        PrefillShape { rows: u64::MAX / 4 + 1, waves: 1 }] {
        assert!(matches!(sync_h2d_successor(shape), Err(Refusal::Overflow(_))));
    }
}

#[test]
fn prefix_backings_charge_tail_and_window_marks_but_no_target_or_draft_aliases() {
    let life = Lifetime { first: Phase::Warmup, last: Phase::Growth };
    for device in [0, 1] {
        for windows in [None, Some(0), Some(1), Some(8192)] {
            for slots in [0, 1, 3] {
                let spec = PrefixBuffers { device, draft_windows: windows, mark_slots: slots };
                let owners = spec.allocations(life).unwrap();
                assert_eq!(owners.len(), 1 + usize::from(windows.is_some() && slots > 0));
                assert_eq!(owners[0].id, "glm.prefix.scratch");
                assert_eq!(owners[0].bytes, 8192);
                if let Some(windows) = windows.filter(|_| slots > 0) {
                    let logical = if windows == 0 { 256 } else { ((windows + 16) * slots).max(256) };
                    let expected = cuteafd_core::remote_arena::dmabuf_overalloc_bytes(
                        logical as usize,
                        cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN,
                    )
                    .unwrap() as u64;
                    assert_eq!(owners[1].bytes, expected);
                    assert_eq!(owners[1].id, "glm.prefix.draft_marks");
                }
                assert!(owners.iter().all(|a| a.view.is_none() && a.lifetime == life
                    && a.location == Location::coordinator(device) && a.category == Category::Prefix));
                let mut contract = Contract::fixed(64, 16, 2, Facts { allocation_granularity: vec![], driver_page_tables: vec![], resident_weights: vec![],
                    phase_order: planner::PhaseOrder::DRAFT_THEN_TARGET, allocations: vec![],
                    deferred: vec![], sequential: vec![], reservations: vec![], allowances: vec![] });
                contract.variables = vec![Variable::Prefill(vec![PrefillShape {rows: 64, waves: 1}]), Variable::Lanes(vec![1])];
                contract.components = spec.components(16).unwrap();
                for pages in [1, 8, 16] {
                    assert_eq!(contract.facts(&[0, 0], pages).unwrap().allocations, owners);
                }
                assert!(spec.components(0).is_err());
            }
        }
    }
    for spec in [
        PrefixBuffers {device: 2, draft_windows: None, mark_slots: 0},
        PrefixBuffers {device: 0, draft_windows: Some(u64::MAX), mark_slots: 1},
        PrefixBuffers {device: 0, draft_windows: Some(1), mark_slots: u64::MAX},
    ] { assert!(spec.allocations(life).is_err()); }
}

#[test]
fn named_target_buffers_match_independent_pool_geometry_and_aliases() {
    for device in [0, 1] {
        let target = target(device);
        for pages in [1, 2, 31, 32, 33, 128] {
            let facts = facts(&target, pages);
            planner::evaluate(&facts, &budgets()).unwrap();
            let prefix = format!("glm.target.gpu.{device}");
            let get = |name: &str| {
                facts
                    .allocations
                    .iter()
                    .find(|a| a.id == format!("{prefix}.{name}"))
                    .unwrap()
            };
            assert_eq!(get("kv.0").bytes, searched((pages + 1) * 41984));
            assert_eq!(get("kv.1").bytes, 256);
            assert_eq!(get("index.0").bytes, searched((pages + 1) * 8448));
            assert!(!facts
                .allocations
                .iter()
                .any(|a| a.id == format!("{prefix}.index.1")));
            assert!(!facts.allocations.iter().any(|a| a.id == format!("{prefix}.rope")));
            assert_eq!(get("decode.page_table.0").bytes, 64 * pages * 2 * 4);
            assert_eq!(get("decode.step_header").bytes, FLOOR);
            assert_eq!(get("decode.step_header").location, Location::coordinator(device));
            assert_eq!(get("decode.step_header").category, Category::Workspace);
            assert_eq!(get("decode.upload.0.step_header").bytes, FLOOR);
            assert_eq!(get("decode.upload.0.step_header").location, Location::PINNED);
            assert_eq!(get("decode.upload.0.step_header").category, Category::Staging);
            assert!(!facts.allocations.iter().any(|a| a.id == format!("{prefix}.prefill.step_header")));
            assert!(!facts.allocations.iter().any(|a| a.id == format!("{prefix}.prefill.upload.0.step_header")));
            assert_eq!(get("prefill.page_table.2").bytes, (pages * 2 * 4).max(256));
            assert_eq!(
                get("prefill.upload.2.page_table").bytes,
                (pages * 2 * 4).max(256)
            );
            assert_eq!(get("prefill.rows.h").bytes, 192 * 6144 * 2);
            assert_eq!(
                get("prefill.slot.2.h").view.as_ref().unwrap().offset,
                128 * 6144 * 2
            );
            assert_eq!(get("prefill.slot.2.h").slot, Some(2));
            assert_eq!(
                get("prefill.logits").bytes,
                if device == 0 { 64 * 64 * 4 } else { 256 }
            );
            assert_eq!(get("prefill.slot.2.logits").slot, None);
            if device == 1 {
                assert_eq!(get("prefill.rows.wire").bytes, 256);
                assert_eq!(get("prefill.slot.2.wire").slot, None);
                assert!(!facts
                    .allocations
                    .iter()
                    .any(|a| a.id == format!("{prefix}.decode.upload.0.ids")));
            }
            // Views do not charge a second physical arena or shared logits allocation.
            // Serving prefill lanes are allocated by the first live prefill (Growth),
            // so they are absent from the Ready charge.
            let phase = planner::evaluate(&facts, &budgets()).unwrap();
            let physical: u64 = facts
                .allocations
                .iter()
                .filter(|a| {
                    a.view.is_none()
                        && a.location == Location::coordinator(device)
                        && a.lifetime.contains(Phase::Ready, facts.phase_order)
                })
                .map(|a| a.bytes)
                .sum();
            assert_eq!(
                phase
                    .iter()
                    .find(|r| r.budget == format!("test.{device}") && r.phase == Phase::Ready)
                    .unwrap()
                    .owned,
                physical
            );
        }
    }
}

#[test]
fn ml4_target_caches_preserve_nope_and_shared_latent_geometry() {
    let cfg = GlmDsaConfig::from_hf(&crate::plan::testing::mistral_large4_config()).unwrap();
    assert!((0..cfg.layers).any(|layer| !cfg.owns_kv(layer)));
    assert!((0..cfg.layers).any(|layer| !cfg.rope(layer) && cfg.owns_kv(layer)));
    for partitioned in [false, true] {
        let mut target = target(0);
        target.partitioned = partitioned;
        target.page_tokens = if partitioned { 128 } else { 64 };
        target.owned_layers = (0..cfg.layers).map(|layer| layer % 3 != 2).collect();
        let components = target.components(&cfg).unwrap();
        for pages in [1, 17, 128] {
            let mut contract = Contract::fixed(target.page_tokens, target.maximum_pages, 2,
                Facts { allocation_granularity: vec![], driver_page_tables: vec![], phase_order: planner::PhaseOrder::DRAFT_THEN_TARGET,
                    allocations: vec![], deferred: vec![], sequential: vec![],
                    reservations: vec![], allowances: vec![], resident_weights: vec![] });
            contract.variables = vec![
                Variable::Prefill(vec![target.prefill.as_ref().unwrap().0]),
                Variable::Lanes(vec![1]),
            ];
            contract.components = components.clone();
            let facts = contract.facts(&[0, 0], pages).unwrap();
            for (layer, &owned) in target.owned_layers.iter().enumerate() {
                let get = |suffix: &str| facts.allocations.iter().find(|owner|
                    owner.id == format!("glm.target.gpu.0.{suffix}.{layer}"));
                let bytes = if owned && cfg.owns_kv(layer) {
                    searched((pages + 1) * 64 * if cfg.rope(layer) { 656 } else { 528 })
                } else { 256 };
                assert_eq!(get("kv").unwrap().bytes, bytes, "layer {layer}");
                assert_eq!(get("index").map(|owner| owner.bytes),
                    (owned && cfg.indexers[layer] == GlmIndexer::Full)
                        .then_some(searched((pages + 1) * 8448)));
            }
        }
    }
}

/// Every record on both models' real layers: each latent owner's pool has its own record's size
/// (written by hand), and every other layer has the floor.
#[test]
fn target_caches_charge_every_layers_own_record() {
    use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I4RopeI8, I8RopeI8, I4, I8};
    for config in [crate::plan::testing::glm5_full_config(), crate::plan::testing::mistral_large4_config()] {
        for (record, rope, nope) in [(Fp8, 656, 528), (Bf16, 1152, 1024), (I8, 672, 544), (I8RopeI8, 608, 544), (I4, 416, 288), (I4RopeI8, 352, 288)] {
            let cfg = GlmDsaConfig::from_hf(&config).unwrap().with_kv_cache(record);
            for partitioned in [false, true] {
                let mut target = target(0);
                target.partitioned = partitioned;
                target.page_tokens = if partitioned { 128 } else { 64 };
                target.owned_layers = (0..cfg.layers).map(|layer| layer % 3 != 2).collect();
                let mut contract = Contract::fixed(target.page_tokens, target.maximum_pages, 2,
                    Facts { allocation_granularity: vec![], driver_page_tables: vec![], phase_order: planner::PhaseOrder::DRAFT_THEN_TARGET,
                        allocations: vec![], deferred: vec![], sequential: vec![],
                        reservations: vec![], allowances: vec![], resident_weights: vec![] });
                contract.variables = vec![Variable::Prefill(vec![target.prefill.as_ref().unwrap().0]), Variable::Lanes(vec![1])];
                contract.components = target.components(&cfg).unwrap();
                let facts = contract.facts(&[0, 0], 17).unwrap();
                for (layer, &owned) in target.owned_layers.iter().enumerate() {
                    let bytes = if owned && cfg.owns_kv(layer) {
                        searched(18 * 64 * if cfg.rope(layer) { rope } else { nope })
                    } else { 256 };
                    let id = format!("glm.target.gpu.0.kv.{layer}");
                    assert_eq!(facts.allocations.iter().find(|owner| owner.id == id).unwrap().bytes, bytes,
                        "{} {record} layer {layer}", cfg.family_id());
                }
            }
        }
    }
}

#[test]
fn target_buffer_curves_cover_floor_breaks_and_reject_invalid_geometry() {
    let mut target = target(1);
    target.partitioned = false;
    target.page_tokens = 64;
    target.core_rows = true;
    target.payload_row_bytes = 6144 * 2;
    target.prefill.as_mut().unwrap().0.rows = 128;
    for pages in [1, 63, 64, 65, 128] {
        let facts = facts(&target, pages);
        planner::evaluate(&facts, &budgets()).unwrap();
        let get = |suffix: &str| {
            facts
                .allocations
                .iter()
                .find(|a| a.id.ends_with(suffix))
                .unwrap()
        };
        assert_eq!(get("prefill.page_table.0").bytes, (pages * 4).max(256));
        assert_eq!(get("prefill.rows.core.reduction").bytes, 384 * 6144 * 4);
        assert_eq!(
            get("prefill.slot.2.payload").view.as_ref().unwrap().offset,
            256 * 6144 * 2
        );
    }
    target.page_tokens = 65;
    assert!(matches!(
        target.components(&cfg()),
        Err(Refusal::InvalidFact(_))
    ));
    target.page_tokens = 64;
    target.partitioned = true;
    assert!(matches!(
        target.components(&cfg()),
        Err(Refusal::InvalidFact(_))
    ));
    target.page_tokens = 128;
    target.prefill.as_mut().unwrap().0.waves = 5;
    assert!(matches!(
        target.components(&cfg()),
        Err(Refusal::InvalidFact(_))
    ));
    target.prefill.as_mut().unwrap().0.waves = 3;
    target.payload_row_bytes = u64::MAX;
    assert!(matches!(
        target.components(&cfg()),
        Err(Refusal::Overflow(_))
    ));
}

/// #419: every existing record keeps its plain 64-record pages and adds no owner, so its charges
/// are unchanged; a BMS record's pages carry four 272 B headers, and the GPU charges its open-page
/// staging, seal list and launch rows under their named owners (never `other_bytes`).
#[test]
fn bms_records_charge_header_pages_and_their_named_owners() {
    use cuteafd_core::{MlaKvLayout, PhysicalKvLayout as _};
    let ml4 = GlmDsaConfig::from_hf(&crate::plan::testing::mistral_large4_config()).unwrap();
    for base in [cfg(), ml4.clone()] {
        for &record in MlaKvLayout::ALL {
            let config = base.clone().with_kv_cache(record);
            for layer in 0..config.layers { assert_eq!(config.page_bytes(layer), 64 * config.record_bytes(layer)); }
            assert!(target(0).bms_owners(&config).unwrap().is_empty(), "{record}");
            let ids: Vec<String> = facts_for_config(&target(0), 32, &config).allocations.into_iter().map(|a| a.id).collect();
            assert!(ids.iter().all(|id| !id.contains("kv bms")), "{record}");
        }
    }
    // A record page follows the checkpoint's own latent width, not BMS's 512-wide page.
    let mut narrow = cfg();
    narrow.kv_lora_rank = 256;
    for &record in MlaKvLayout::ALL {
        let narrow = narrow.clone().with_kv_cache(record);
        assert_eq!(narrow.page_bytes(0), 64 * narrow.record_bytes(0), "{record}");
    }
    let config = cfg().with_kv_cache(MlaKvLayout::I4mRopeI8);
    let target = |device| TargetBuffers { partitioned: false, ..target(device) };
    assert_eq!((config.page_bytes(0), config.record_bytes(0)), (64 * 352 + 4 * 272, 352));
    // One owned latent layer, 64 decode slots, three 64-row prefill units in flight.
    let owners = target(0).bms_owners(&config).unwrap();
    // The writers' staging-slot tables: one decode step's 64 rows and the 192 launch rows.
    assert_eq!(owners, [(cuteafd_core::KV_BMS_STAGING_OWNER, 64 * 64 * 512 * 2),
        (cuteafd_core::KV_BMS_SEAL_LIST_OWNER, (64 + 3) * 16), (cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER, 192 * 512 * 2),
        (cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER, (64 + 192) * 4)]);
    // The engine allocates from the same charges.
    let charges = GlmBmsCharges::new(1, target(0).prefill.map(|(shape, _)| shape)).unwrap();
    assert_eq!(charges.owners().unwrap(), owners);
    assert_eq!((charges.slot_rows, charges.launch.rows, charges.staging.layers), ([64, 192], 192, 1));
    assert_eq!(GlmBmsCharges::new(2, None).unwrap().slot_rows, [64, 64], "no prefill: one decode step's launch rows");
    let facts = facts_for_config(&target(0), 32, &config);
    for (owner, bytes) in owners {
        let id = format!("glm.target.gpu.0.{owner}");
        let found: Vec<_> = facts.allocations.iter().filter(|a| a.id == id).collect();
        assert_eq!(found.len(), 1, "{id}");
        assert_eq!(found[0].bytes, searched(bytes), "{id}");
    }
    // ML4: its NoPE owners' pages carry the same headers; its shared-latent readers own none.
    // Context attention (partitioned pages) has no BMS page writer.
    assert!(TargetBuffers { partitioned: true, ..target(0) }.bms_owners(&config).is_err());
    let ml4 = ml4.with_kv_cache(MlaKvLayout::I4mRopeI8);
    let nope = (0..ml4.layers).find(|&l| ml4.owns_kv(l) && !ml4.rope(l)).unwrap();
    assert_eq!(ml4.page_bytes(nope), 64 * 288 + 4 * 272);
}
