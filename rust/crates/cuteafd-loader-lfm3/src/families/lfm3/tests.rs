use super::*;
use crate::placement::families::lfm3 as lfm3_placement;
use cuteafd_loader_plan::{plan, plan::family::RuntimeStatus, plan::Family};
use crate::plan::families::lfm3::LFM3;
use cuteafd_core::{GqaRowServingLayout, KvPrecision, PhysicalKvLayout};
use std::path::PathBuf;

#[test]
fn physical_records_preserve_independent_full_and_sliding_choices() -> Result<()> {
    for &full in GqaRowServingLayout::ALL {
        assert!(cache::KvFormats::resolve(Some(full.format()), Some(KvPrecision::I4)).is_err());
        for sliding in [KvPrecision::Bf16, KvPrecision::Fp8, KvPrecision::I8] {
            let formats = cache::KvFormats::resolve(Some(full.format()), Some(sliding))?;
            assert_eq!(formats.full, full);
            assert_eq!(
                formats.sliding().format(),
                cuteafd_core::GqaKvFormat::uniform(sliding)
            );
        }
    }
    Ok(())
}

#[test]
fn bms_full_pages_resolve_unrotated_and_keep_rotated_fail_closed() -> Result<()> {
    let cfg = Config::parse(&synthetic_checkpoint())?;
    assert_eq!(cache::KvFormats::default().full, GqaRowServingLayout::Fp8);
    for &layout in GqaRowServingLayout::BMS {
        let mut formats = cache::KvFormats::default();
        formats.full = layout;
        if layout.bms_layout().is_some_and(|bms| bms.rotated()) {
            assert!(matches!(
                cache::KvFormats::resolve(Some(layout.format()), None),
                Err(cuteafd_core::KvFormatError::NeedsBmsRollout { .. })
            ));
            for ranks in [1, 2] {
                assert!(cfg.cache_geometry(formats, ranks, 64).is_err());
            }
        } else {
            let resolved = cache::KvFormats::resolve(Some(layout.format()), None)?;
            assert_eq!(resolved.full, layout);
            for ranks in [1, 2] {
                let geom = cfg.cache_geometry(resolved, ranks, 64)?;
                let plan = cfg.bms_full_plan(layout, ranks, 1, 1)?;
                assert_eq!(geom.ranks[0].persistent_unit_bytes, plan.page_bytes as u64);
                let base_geom = cfg.cache_geometry(cache::KvFormats::default(), ranks, 64)?;
                let (_, expected_mark) = plan.mark_extent(base_geom.ranks[0].retained_mark_bytes as usize)?;
                assert_eq!(geom.ranks[0].retained_mark_bytes, expected_mark as u64);
            }
        }
    }
    Ok(())
}

#[test]
fn bms_full_plan_accounts_only_full_layers_and_exact_mark_extent() -> Result<()> {
    let cfg = Config::parse(&synthetic_checkpoint())?;
    for (world, layout, page_bytes, slot_bytes) in [
        (1, GqaRowServingLayout::I4m, 228096, 786432),
        (1, GqaRowServingLayout::I8I4m, 319872, 393216),
        (2, GqaRowServingLayout::I4m, 117504, 393216),
        (2, GqaRowServingLayout::I8I4m, 163200, 196608),
    ] {
        let plan = cfg.bms_full_plan(layout, world, 3, 64)?;
        assert_eq!(plan.page_bytes, page_bytes);
        assert_eq!(plan.staging.layers, 6);
        assert_eq!(plan.staging.slot_bytes()?, slot_bytes);
        assert_eq!(plan.staging_slot_stride()?, (slot_bytes / 2) as i64);
        let owner = plan.staging.owner()?;
        assert_eq!(owner.name, cuteafd_core::KV_BMS_STAGING_OWNER);
        assert_eq!(owner.bytes, (3 * slot_bytes) as u64);
        assert_eq!(plan.mark_extent(17)?, (32, 32 + slot_bytes));
        assert_eq!(plan.staging.offset(2, 5), Some(2 * slot_bytes + 5 * slot_bytes / 6));
        assert_eq!(plan.staging.offset(2, 6), None);
        let stale = plan.staging.mark_segment().stale(64 + 1).collect::<Vec<_>>();
        assert_eq!(stale.len(), 6);
        assert_eq!(stale[0], 2 * plan.layout.channels..slot_bytes / 6);
        assert!(cfg.bms_full_plan(layout, world, 3, 65).is_err());
    }
    assert!(cfg.bms_full_plan(GqaRowServingLayout::I4mr, 1, 1, 1).is_err());
    assert!(cfg.bms_full_plan(GqaRowServingLayout::I4m, 3, 1, 1).is_err());
    assert!(cfg.bms_full_plan(GqaRowServingLayout::I4m, 1, 0, 1).is_err());
    Ok(())
}

pub(super) use super::testing::synthetic_checkpoint;

#[test]
fn qkvg_weight_packing_preserves_exact_payload_and_tp_slices() -> Result<()> {
    let checkpoint = synthetic_checkpoint();
    let cfg = Config::parse(&checkpoint)?;
    let weight_map = ModelWeights::open(&cfg, &checkpoint)?;
    assert_eq!(checkpoint.tensors.len(), 502);

    let tp1 = weight_map.rank_weights(&checkpoint, 0, 1)?;
    assert_eq!(tp1.arena.payload_bytes(), 1_829_689_408);
    let qkvg_l2 = "model.layers.2.self_attn.qkvg_proj.weight";
    assert_eq!(tp1.arena.view(qkvg_l2).unwrap().bytes(), 3088 * 2048 * 2);
    assert_eq!(
        tp1.sources[qkvg_l2],
        [
            "model.layers.2.self_attn.q_proj.weight",
            "model.layers.2.self_attn.k_proj.weight",
            "model.layers.2.self_attn.v_proj.weight",
            "model.layers.2.self_attn.gate_proj.weight",
        ]
    );
    for separate in ["q_proj", "k_proj", "v_proj", "gate_proj"] {
        assert!(tp1
            .arena
            .view(&format!("model.layers.2.self_attn.{separate}.weight"))
            .is_none());
    }

    for rank in 0..2 {
        let tp2 = weight_map.rank_weights(&checkpoint, rank, 2)?;
        assert_eq!(tp2.arena.view(qkvg_l2).unwrap().bytes(), 1544 * 2048 * 2);
        assert_eq!(
            tp2.slices["model.layers.2.self_attn.q_proj.weight"][0].rows,
            rank * 1024..(rank + 1) * 1024
        );
        assert_eq!(
            tp2.slices["model.layers.2.self_attn.k_proj.weight"][0].rows,
            rank * 256..(rank + 1) * 256
        );
        assert_eq!(
            tp2.slices["model.layers.2.self_attn.v_proj.weight"][0].rows,
            rank * 256..(rank + 1) * 256
        );
        assert_eq!(
            tp2.slices["model.layers.2.self_attn.gate_proj.weight"][0].rows,
            rank * 8..(rank + 1) * 8
        );
    }
    Ok(())
}

#[test]
fn decode_head_must_fit_the_prefill_workspace() {
    assert!(lfm3_placement::validate_rows(4, 64, 64).is_ok());
    let err = lfm3_placement::validate_rows(4, 65, 64).unwrap_err();
    assert_eq!(
        err.to_string(),
        "LFM3 prefill rows (64) are fewer than decode rows (65)"
    );
}

#[test]
fn public_plan_prices_the_resolved_width_and_keeps_the_shipping_cap() -> Result<()> {
    use cuteafd_loader_placement::placement::planner::serving::{CUBLAS_HANDLE_OWNER, SM120_BLAS_HANDLE_BYTES};
    use cuteafd_loader_plan::plan::{
        layout::LayoutOptions, testing::BudgetedPlanInput, ExpertPlacement, PlanOptions,
    };
    let dir = tempfile::tempdir()?;
    let input = BudgetedPlanInput::from_checkpoint_with_families(synthetic_checkpoint(), crate::FAMILIES);
    for world in [1, 2] {
        let plan = |heads, capacity| {
            let path = dir.path().join(format!("M{capacity}.json"));
            std::fs::write(
                &path,
                serde_json::to_vec(&programs::tests::synthetic_fused_manifest(capacity, 4096)).unwrap(),
            )
            .unwrap();
            input.plan(&PlanOptions {
                placement: ExpertPlacement::Local,
                decode_rows: heads,
                layout: Some(LayoutOptions {
                    rtx_bytes: vec![32 << 30; world],
                    head_split: world == 2,
                    host_memory: Some((128 << 30, 96 << 30)),
                    concurrency: 4,
                    pool_tokens: Some(32768),
                    context_tokens: 8192,
                    workspace_manifest: Some(path),
                    ..Default::default()
                }),
                ..Default::default()
            })
        };
        let target = plan(None, 64)?;
        assert!(target.memory_layout.unwrap().devices.iter().flat_map(|dev| &dev.items)
            .all(|item| !item.group.starts_with(CUBLAS_HANDLE_OWNER)));
        let default = target.phase_ledger.unwrap().phases;
        for heads in [4, 33, 64] {
            let exact = plan(Some(heads), heads as usize)?.phase_ledger.unwrap();
            assert_eq!(exact.phases == default, heads == 64);
            for capacity in [64, 128] {
                let wide = plan(Some(heads), capacity)?.phase_ledger.unwrap();
                assert_eq!(exact.phases, wide.phases);
            }
        }
        assert_eq!(plan(None, 128)?.phase_ledger.unwrap().phases, default);
        let refused = plan(Some(33), 32)?;
        assert!(refused.phase_ledger.is_none());
        let layout = refused.memory_layout.unwrap();
        assert!(layout.devices.is_empty());
        assert!(
            layout
                .notes
                .iter()
                .any(|note| note.contains("decode rows exceed the private program manifest")),
            "{:?}",
            layout.notes
        );
        for rows in [65, 128] {
            let err = plan(Some(rows), 128).unwrap_err();
            if world == 2 {
                assert!(
                    matches!(err, plan::PlanError::UnsupportedDecodeRows { capacity: 64, .. }),
                    "world={world} rows={rows}: {err}"
                );
            } else {
                assert!(
                    matches!(err, plan::PlanError::InvalidOption { option: "--decode-rows", .. }),
                    "world={world} rows={rows}: {err}"
                );
            }
        }
        assert!(matches!(
            plan(Some(129), 128),
            Err(plan::PlanError::UnsupportedDecodeRows { capacity, .. })
                if capacity == if world == 1 { 128 } else { 64 }
        ));
    }
    // With the DFlash2 drafter on one RTX, DECODE_ROWS=128 is admitted and priced (default stays 64).
    let drafter_dir = dir.path().join("drafter");
    testing::write_drafter(&drafter_dir, &cuteafd_loader_plan::draft_physical::lfm3_drafter_config());
    let target_dir = dir.path().join("target");
    testing::write_target(&target_dir);
    let target_input = BudgetedPlanInput::from_checkpoint_with_families(
        cuteafd_loader_placement::plan::Checkpoint::open(&target_dir)?,
        crate::FAMILIES,
    );
    let draft_plan = |heads, capacity, concurrency| {
        let path = dir.path().join(format!("D{capacity}.json"));
        std::fs::write(
            &path,
            serde_json::to_vec(&programs::synthetic_drafter_manifest(capacity, 4096)).unwrap(),
        )
        .unwrap();
        target_input.plan(&PlanOptions {
            placement: ExpertPlacement::Local,
            decode_rows: heads,
            layout: Some(LayoutOptions {
                rtx_bytes: vec![96 << 30],
                head_split: false,
                host_memory: Some((128 << 30, 96 << 30)),
                concurrency,
                pool_tokens: Some(32768),
                context_tokens: 8192,
                workspace_manifest: Some(path),
                lfm3_drafter_snapshot: Some(drafter_dir.clone()),
                ..Default::default()
            }),
            ..Default::default()
        })
    };
    let default_draft = draft_plan(None, 128, 16)?.phase_ledger.unwrap().phases;
    let explicit_64 = draft_plan(Some(64), 128, 16)?.phase_ledger.unwrap().phases;
    assert_eq!(default_draft, explicit_64);
    for concurrency in [8, 16, 64] {
        let wide = draft_plan(Some(128), 128, concurrency)?;
        assert_eq!(wide.decode_rows, 128);
        let handles = wide.memory_layout.as_ref().unwrap().devices.iter().flat_map(|dev| &dev.items)
            .filter(|item| item.group.starts_with(CUBLAS_HANDLE_OWNER))
            .map(|item| item.bytes).collect::<Vec<_>>();
        assert_eq!(handles, [SM120_BLAS_HANDLE_BYTES]);
        assert!(wide.phase_ledger.is_some());
        if concurrency == 16 {
            assert_ne!(wide.phase_ledger.unwrap().phases, default_draft);
        }
    }
    let narrow_manifest = draft_plan(Some(128), 64, 16)?;
    assert!(narrow_manifest.phase_ledger.is_none());
    assert!(
        narrow_manifest
            .memory_layout
            .unwrap()
            .notes
            .iter()
            .any(|note| note.contains("decode rows exceed the private program manifest"))
    );
    assert!(matches!(
        draft_plan(Some(129), 128, 64),
        Err(plan::PlanError::UnsupportedDecodeRows { capacity: 128, .. })
    ));
    Ok(())
}

#[test]
fn serving_lfm3_admits_deployments_only_with_native_layout() -> Result<()> {
    use cuteafd_loader_placement::placement::AttentionPlacement;
    use cuteafd_loader_plan::{plan::deployment::DeploymentOptions, plan::deployment::DeploymentSpec, plan::layout::LayoutOptions, plan::testing::BudgetedPlanInput, plan::ExpertPlacement, plan::PlanOptions};

    assert_eq!(LFM3.runtime(), RuntimeStatus::Serving);
    assert_eq!(
        cuteafd_loader_placement::placement::executor_modes::executor("lfm3"),
        Some(lfm3_placement::EXECUTOR)
    );

    let dir = tempfile::tempdir()?;
    let manifest_path = dir.path().join("PROGRAMS.json");
    std::fs::write(
        &manifest_path,
        serde_json::to_vec(&programs::tests::synthetic_fused_manifest(64, 4096))?,
    )?;

    let input = BudgetedPlanInput::from_checkpoint_with_families(synthetic_checkpoint(), crate::FAMILIES);
    let inventory_only = input.plan(&PlanOptions {
        placement: ExpertPlacement::Local,
        ..Default::default()
    })?;
    assert_eq!(inventory_only.runtime, Some(RuntimeStatus::Serving));
    assert!(!inventory_only.native_serving_admitted);
    assert!(!inventory_only.executable());
    assert!(!inventory_only.wip_launchable());

    for ranks in [1usize, 2] {
        let report = input.plan(&PlanOptions {
            placement: ExpertPlacement::Local,
            layout: Some(LayoutOptions {
                rtx_bytes: vec![32 << 30; ranks],
                head_split: ranks == 2,
                host_memory: Some((128 << 30, 96 << 30)),
                concurrency: 16,
                workspace_manifest: Some(manifest_path.clone()),
                ..Default::default()
            }),
            ..Default::default()
        })?;
        assert_eq!(report.runtime, Some(RuntimeStatus::Serving));
        assert!(report.native_serving_admitted, "ranks={ranks}: {:?}", report.hints);
        assert!(report.fits && report.placement_supported, "ranks={ranks}: {:?}", report.hints);
        assert!(report.executable(), "ranks={ranks}: serving family with an admitted layout is executable");
        assert!(report.wip_launchable());
        assert_eq!(report.attention_placement, AttentionPlacement::Heads);

        let deploy_opts = DeploymentOptions {
            rtx_gpus: ranks,
            speculator: "off".into(),
            ..Default::default()
        };
        let deployment = DeploymentSpec::from_report(&report, &deploy_opts)?;
        assert!(deployment.executable);
        assert!(deployment.wip_launchable);
        assert_eq!(deployment.prefill_unit_rows, 4096);
        assert_eq!(deployment.prefill_waves, 1);
    }

    // Pins go through the shared prefill shape: a page multiple below the
    // compiled capacity fits; a second wave or a wider unit is a typed refusal.
    let pinned = |rows: u64, waves: u64| {
        input.plan(&PlanOptions {
            placement: ExpertPlacement::Local,
            layout: Some(LayoutOptions {
                rtx_bytes: vec![32 << 30],
                host_memory: Some((128 << 30, 96 << 30)),
                concurrency: 16,
                prefill_rows: rows,
                prefill_waves: waves,
                workspace_manifest: Some(manifest_path.clone()),
                ..Default::default()
            }),
            ..Default::default()
        })
    };
    let report = pinned(2048, 1)?;
    assert!(report.fits, "{:?}", report.hints);
    assert_eq!(
        (report.prefill_unit_rows, report.prefill_waves, report.prefill_span_rows),
        (Some(2048), Some(1), Some(2048))
    );
    for (rows, waves, refusal) in [
        (0, 2, "executor supports at most 1 waves x 4096 rows"),
        (8192, 1, "units must be page-aligned"),
        (96, 1, "units must be page-aligned"),
    ] {
        let report = pinned(rows, waves)?;
        assert!(!report.fits && !report.wip_launchable(), "{rows}x{waves}");
        assert!(
            report.hints.iter().any(|hint| hint.what.contains(refusal)),
            "{rows}x{waves}: {:?}",
            report.hints
        );
    }

    for unsupported in [AttentionPlacement::Layers, AttentionPlacement::Context] {
        let refused = input.plan(&PlanOptions {
            placement: ExpertPlacement::Local,
            attention_placement: Some(unsupported),
            layout: Some(LayoutOptions {
                rtx_bytes: vec![32 << 30; 2],
                head_split: true,
                host_memory: Some((128 << 30, 96 << 30)),
                workspace_manifest: Some(manifest_path.clone()),
                ..Default::default()
            }),
            ..Default::default()
        })?;
        assert!(!refused.fits && !refused.placement_supported);
        assert!(!refused.wip_launchable());
    }
    Ok(())
}

/// The live daemon hands each rank a pre-weight `Baseline::Sampled` budget. The
/// recipe must charge that sample once, as one named owner per rank: a budget
/// that stays sampled beside an owner would subtract it twice, and a budget that
/// stays sampled without one leaves `memory_report::reconcile` short by the sample.
#[test]
fn live_admission_charges_each_rank_sample_once_as_a_named_owner() -> Result<()> {
    use cuteafd_loader_placement::{placement::graph_reserve, placement::planner as p, placement::sampled_baseline};
    use cuteafd_core::memory_policy::MemoryPolicy;
    // Measured LFM3 TP1 pre-weight occupancy: CUDA context plus selected modules.
    const SAMPLE: u64 = 680_787_968;
    const PHYSICAL: u64 = 6 << 30;
    let checkpoint = synthetic_checkpoint();
    let host = p::Budget {
        id: "host".into(),
        locations: vec![p::Location::HOST, p::Location::PINNED],
        physical_bytes: 128 << 30,
        logical_bytes: 128 << 30,
        headroom: 8 << 30,
        baseline: p::Baseline::Sampled {
            free: 96 << 30,
            phase: p::Phase::Load,
            source: "host fixture".into(),
        },
    };
    let rtx = |rank: usize, physical: u64, baseline: p::Baseline| p::Budget {
        id: format!("rtx{rank}"),
        locations: vec![p::Location::coordinator(rank as u8)],
        physical_bytes: physical,
        logical_bytes: physical,
        headroom: 1 << 30,
        baseline,
    };
    let sampled = |physical: u64| p::Baseline::Sampled {
        free: physical - SAMPLE,
        phase: p::Phase::Load,
        source: "CPU fixture".into(),
    };
    for world in [1usize, 2] {
        let graphs = (0..world).map(graph_reserve::disabled).collect::<Vec<_>>();
        let solve = |physical: u64, baseline: &dyn Fn(u64) -> p::Baseline| {
            let mut budgets = (0..world)
                .map(|rank| rtx(rank, physical, baseline(physical)))
                .collect::<Vec<_>>();
            budgets.push(host.clone());
            MemoryPolicy::default().scoped(|| {
                lfm3_placement::solve(
                    &checkpoint,
                    lfm3_placement::Settings {
                        formats: cache::KvFormats::default(),
                        context: p::Context::automatic(262144),
                        pool: None,
                        target: None,
                        slots: 4,
                        rows: 256,
                        head_rows: 64,
                        mark_slots: 4,
                        device_sampling: true,
                        peer_diagnostics: false,
                        weight_limit: cuteafd_loader_placement::placement::ResidentWeights(u64::MAX),
                        host_prefix: None,
                        kv_tier_host: None,
                        graphs: &graphs,
                        drafter: None,
                    },
                    budgets,
                    64 << 20,
                )
            })
        };
        let live = solve(PHYSICAL, &sampled)?;
        for rank in 0..world {
            let location = p::Location::coordinator(rank as u8);
            let owners = live
                .facts
                .allowances
                .iter()
                .filter(|owner| owner.location == location && sampled_baseline::is_source(&owner.source))
                .collect::<Vec<_>>();
            assert_eq!(owners.len(), 1, "world={world} rank={rank}");
            assert_eq!(
                (owners[0].bytes, owners[0].lifetime, owners[0].assumed),
                (SAMPLE, p::Lifetime::RESIDENT, false)
            );
            assert!(
                matches!(live.budgets[rank].baseline, p::Baseline::Forecast { occupied: 0, assumed: false, .. }),
                "world={world} rank={rank}: the sample stays charged on the budget too"
            );
        }
        assert_eq!(
            live.budgets[world].baseline, host.baseline,
            "host MemAvailable is other processes' occupancy and stays sampled"
        );
        // Charged once: the same bytes as a budget-side forecast, never twice.
        let forecast = |_: u64| p::Baseline::Forecast {
            occupied: SAMPLE,
            source: "fixture forecast".into(),
            assumed: false,
        };
        let budgeted = solve(PHYSICAL, &forecast)?;
        assert!(!budgeted.facts.allowances.iter().any(|owner| sampled_baseline::is_source(&owner.source)));
        assert_eq!(live.pool_tokens, budgeted.pool_tokens, "world={world}");
        // The pool is memory-bound here, so a second charge would have shrunk it.
        assert!(solve(PHYSICAL + (1 << 30), &sampled)?.pool_tokens > live.pool_tokens);
    }
    Ok(())
}

/// The TP2 engine allocates every alternating receive slot separately, each at
/// least 256 B (`PeerExchange`); admission charges all of them as `peer.recv`.
#[test]
fn tp2_peer_receive_owner_charges_every_engine_slot() -> Result<()> {
    use cuteafd_loader_placement::{placement::graph_reserve, placement::planner as p};
    use cuteafd_core::memory_policy::MemoryPolicy;
    let checkpoint = synthetic_checkpoint();
    let budget = |id: &str, locations: Vec<p::Location>| p::Budget {
        id: id.into(),
        locations,
        physical_bytes: 32 << 30,
        logical_bytes: 32 << 30,
        headroom: 1 << 30,
        baseline: p::Baseline::Sampled { free: 30 << 30, phase: p::Phase::Load, source: "CPU fixture".into() },
    };
    let graphs = (0..2).map(graph_reserve::disabled).collect::<Vec<_>>();
    for rows in [64, 256, 768, 4096] {
        let budgets = vec![
            budget("rtx0", vec![p::Location::coordinator(0)]),
            budget("rtx1", vec![p::Location::coordinator(1)]),
            budget("host", vec![p::Location::HOST, p::Location::PINNED]),
        ];
        let plan = MemoryPolicy::default().scoped(|| {
            lfm3_placement::solve(
                &checkpoint,
                lfm3_placement::Settings {
                    formats: cache::KvFormats::default(),
                    context: p::Context::pinned(8192),
                    pool: Some(32768),
                    target: None,
                    slots: 4,
                    rows,
                    head_rows: 64,
                    mark_slots: 4,
                    device_sampling: true,
                    peer_diagnostics: false,
                    weight_limit: cuteafd_loader_placement::placement::ResidentWeights(u64::MAX),
                    host_prefix: None,
                    kv_tier_host: None,
                    graphs: &graphs,
                    drafter: None,
                },
                budgets,
                64 << 20,
            )
        })?;
        let engine: usize = reduce_receive_sizes(rows).iter().map(|&bytes| bytes.max(256)).sum();
        assert_eq!(engine, REDUCE_SLOTS * (rows * 4096).max(256));
        for rank in 0..2u8 {
            let id = format!("lfm3.r{rank}.peer.recv");
            let owners = plan.facts.allocations.iter().filter(|owner| owner.id == id).collect::<Vec<_>>();
            assert_eq!(owners.len(), 1, "{id}");
            assert_eq!(owners[0].location, p::Location::coordinator(rank));
            assert_eq!(owners[0].bytes, engine as u64, "{id} at {rows} rows");
            let gpu = p::Location::coordinator(rank);
            p::assert_pooled_small_rounding(&plan, gpu);
            if rows == 768 {
                // Two 3 MiB slots commit 8 MiB. The aggregate alone is block-aligned.
                assert_eq!(p::assert_tails_bind(&plan, &[&format!("{id}.tail")], gpu), 2 << 20);
            }
        }
    }
    Ok(())
}

/// Startup reconciles retained owners against these admitted ones by name and
/// exact bytes: each rank's workspace arena is admitted under the name the
/// engine gives its layout, and its paged KV at the backing the engine
/// allocates, 2 MiB tail included.
#[test]
fn admitted_workspace_and_kv_owners_match_the_engine_backings() -> Result<()> {
    use cuteafd_loader_placement::{placement::graph_reserve, placement::planner as p};
    use cuteafd_core::memory_policy::MemoryPolicy;
    let checkpoint = synthetic_checkpoint();
    let cfg = Config::parse(&checkpoint)?;
    let budget = |id: &str, locations: Vec<p::Location>| p::Budget {
        id: id.into(),
        locations,
        physical_bytes: 32 << 30,
        logical_bytes: 32 << 30,
        headroom: 1 << 30,
        baseline: p::Baseline::Sampled { free: 30 << 30, phase: p::Phase::Load, source: "CPU fixture".into() },
    };
    let (rows, context, head_rows, scratch) = (4096, 8192, 64, 64 << 20);
    for world in [1usize, 2] {
        for pool in [None, Some(32768 + 64 * 7)] {
            let graphs = (0..world).map(graph_reserve::disabled).collect::<Vec<_>>();
            let mut budgets = (0..world)
                .map(|rank| budget(&format!("rtx{rank}"), vec![p::Location::coordinator(rank as u8)]))
                .collect::<Vec<_>>();
            budgets.push(budget("host", vec![p::Location::HOST, p::Location::PINNED]));
            let plan = MemoryPolicy::default().scoped(|| {
                lfm3_placement::solve(
                    &checkpoint,
                    lfm3_placement::Settings {
                        formats: cache::KvFormats::default(),
                        context: p::Context::pinned(context as u64),
                        pool,
                        target: None,
                        slots: 4,
                        rows,
                        head_rows,
                        mark_slots: 4,
                        device_sampling: true,
                        peer_diagnostics: false,
                        weight_limit: cuteafd_loader_placement::placement::ResidentWeights(u64::MAX),
                        host_prefix: None,
                        kv_tier_host: None,
                        graphs: &graphs,
                        drafter: None,
                    },
                    budgets,
                    scratch,
                )
            })?;
            let pages = usize::try_from(plan.pool_tokens / 64)?;
            let page_bytes = usize::try_from(
                cfg.cache_geometry(cache::KvFormats::default(), world, rows as u64)?.ranks[0].persistent_unit_bytes,
            )?;
            for rank in 0..world {
                let owned = |id: &str| {
                    plan.facts.allocations.iter().filter(|owner| owner.id == id && owner.view.is_none())
                        .map(|owner| (owner.location, owner.bytes)).collect::<Vec<_>>()
                };
                let location = p::Location::coordinator(rank as u8);
                let work = workspace::workspace_layout(rank, world, rows, context, head_rows,
                    cache::KvFormats::default(), scratch)?;
                assert_eq!(work.id(), workspace::workspace_id(rank));
                assert_eq!(owned(work.id()), [(location, work.bytes() as u64)], "world={world}");
                let full = lfm3_placement::full_kv_backing(page_bytes, pages)? as u64;
                assert_eq!(owned(&format!("lfm3.r{rank}.full")), [(location, full)], "world={world} pool={pool:?}");
                assert!(full >= (page_bytes * pages) as u64 && full - ((page_bytes * pages) as u64) < 2 << 20);
            }
        }
    }
    Ok(())
}

/// Sub-MiB device requests share SM120 driver blocks, so each GPU charges one
/// rounding per phase over every live small request. Measured LFM3 1.7B
/// graphs-off runs (2026-12-12, b650bf2b22, TP1 and TP2 rtx0): the 15 device
/// sampler planes (2,779,136 B) and the 768 B selector output occupied two
/// blocks, 1,414,400 B the plan did not hold.
#[test]
fn sub_mib_requests_charge_the_shared_driver_block_rounding() -> Result<()> {
    use cuteafd_loader_placement::{placement::graph_reserve, placement::planner as p};
    use cuteafd_core::memory_policy::MemoryPolicy;
    let checkpoint = synthetic_checkpoint();
    let budget = |id: &str, locations: Vec<p::Location>| p::Budget {
        id: id.into(),
        locations,
        physical_bytes: 32 << 30,
        logical_bytes: 32 << 30,
        headroom: 1 << 30,
        baseline: p::Baseline::Sampled { free: 30 << 30, phase: p::Phase::Load, source: "CPU fixture".into() },
    };
    for world in [1usize, 2] {
        let graphs = (0..world).map(graph_reserve::disabled).collect::<Vec<_>>();
        let mut budgets = (0..world)
            .map(|rank| budget(&format!("rtx{rank}"), vec![p::Location::coordinator(rank as u8)]))
            .collect::<Vec<_>>();
        budgets.push(budget("host", vec![p::Location::HOST, p::Location::PINNED]));
        let plan = MemoryPolicy::default().scoped(|| {
            lfm3_placement::solve(
                &checkpoint,
                lfm3_placement::Settings {
                    formats: cache::KvFormats::default(),
                    context: p::Context::pinned(8192),
                    pool: None,
                    target: None,
                    slots: 4,
                    rows: 4096,
                    head_rows: 64,
                    mark_slots: 4,
                    device_sampling: true,
                    peer_diagnostics: false,
                    weight_limit: cuteafd_loader_placement::placement::ResidentWeights(u64::MAX),
                    host_prefix: None,
                    kv_tier_host: None,
                    graphs: &graphs,
                    drafter: None,
                },
                budgets,
                64 << 20,
            )
        })?;
        for rank in 0..world {
            let small = p::assert_pooled_small_rounding(&plan, p::Location::coordinator(rank as u8));
            assert!(small > 0, "world={world} rank={rank}");
            if world == 1 {
                assert_eq!(small, 2_779_904, "measured TP1 sampler planes and selector output");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the published LiquidAI checkpoint at LFM3_TEST_SNAPSHOT"]
fn published_checkpoint_headers_roles_and_pages() -> Result<()> {
    let snapshot =
        PathBuf::from(std::env::var_os("LFM3_TEST_SNAPSHOT").context("LFM3_TEST_SNAPSHOT")?);
    let mut checkpoint = Checkpoint::open(&snapshot)?;
    checkpoint.quantize_config = None;
    let cfg = Config::parse(&checkpoint)?;
    let weight_map = ModelWeights::open(&cfg, &checkpoint)?;
    assert_eq!(checkpoint.tensors.len(), 502);
    assert_eq!(weight_map.modules.len(), 286);
    let whole = weight_map.rank_weights(&checkpoint, 0, 1)?;
    assert_eq!(whole.arena.payload_bytes(), 1_829_689_408);
    for rank in 0..2 {
        let rank_weights = weight_map.rank_weights(&checkpoint, rank, 2)?;
        let conv = &rank_weights.slices["model.layers.0.conv.in_proj.weight"];
        assert_eq!(conv.len(), 3);
        for (plane, slice) in conv.iter().enumerate() {
            assert_eq!(
                slice.rows,
                2048 * plane + 1024 * rank..2048 * plane + 1024 * (rank + 1)
            );
        }
        for (suffix, bytes) in [("weight", 3840), ("weight_scale", 480)] {
            let name = format!("model.layers.0.feed_forward.w2.{suffix}");
            assert_eq!(
                rank_weights.slices[&name][0].columns,
                rank * bytes / 2..(rank + 1) * bytes / 2
            );
        }
        let scales = "model.layers.0.feed_forward.w3.weight_scale";
        assert_eq!(
            rank_weights.arena.view(scales).unwrap().bytes(),
            3840 * 128 + 8
        );
        assert_eq!(
            rank_weights.sources[scales],
            [
                scales,
                "model.layers.0.feed_forward.w3.weight_scale_2",
                "model.layers.0.feed_forward.w3.input_scale"
            ]
        );
        assert_eq!(
            rank_weights
                .arena
                .view("model.embed_tokens.weight")
                .unwrap()
                .bytes(),
            128_000 * 2048
        );
    }
    let global_freq = cfg.rope_parameters.full_attention.frequencies(128);
    assert_eq!(global_freq.len(), 64);
    assert_eq!(global_freq[31], 1.0 / 1_000_000f32.powf(62.0 / 128.0));
    assert!(global_freq[32..].iter().all(|&v| v == 0.0));
    assert!(cfg.rope_parameters.sliding_attention.frequencies(128)[63] > 0.0);
    assert_eq!(LFM3.runtime(), RuntimeStatus::Serving);

    let model = LFM3.open(&checkpoint)?;
    for (stem, members) in cuteafd_loader_placement::plan::format::group_by_stem(&checkpoint.tensors) {
        let name = &members.values().next().unwrap().meta.name;
        let role = LFM3
            .classify(model.spec(), name)
            .context("unclassified LFM3 tensor")?;
        let mut operand = cuteafd_loader_placement::plan::format::detect(&members)?;
        model
            .accepts(&role, &stem, &mut operand)
            .map_err(anyhow::Error::msg)?;
    }
    let formats = cache::KvFormats::resolve(Some("i8:i4".parse()?), Some(KvPrecision::Bf16))?;
    for ranks in [1, 2] {
        let geometry = cfg.cache_geometry(formats, ranks, 4096)?;
        let record = formats.full.record_bytes(4 / ranks, 128) as u64;
        let bf16 = formats.sliding().record_bytes(4 / ranks, 128) as u64;
        let conv = (13 * 2048 / ranks * 7 * 2) as u64;
        for owner in geometry.ranks {
            assert_eq!(owner.persistent_unit_bytes, 6 * 64 * record);
            assert_eq!(owner.retained_mark_bytes, conv + 5 * 256 * bf16);
            assert_eq!(
                owner.active_state_per_sequence_bytes,
                conv + 5 * (256 + 4096) * bf16
            );
        }
    }

    let opts = plan::PlanOptions {
        lfm3_kv: formats,
        placement: plan::ExpertPlacement::Local,
        ..Default::default()
    };
    let report = cuteafd_loader_plan::plan::testing::plan_with_families(&snapshot, &opts, crate::FAMILIES)?;
    assert!(report.config_error.is_none(), "{:?}", report.config_error);
    assert!(report.unclassified.is_empty());
    assert!(report
        .components
        .iter()
        .all(|component| component.rejected == 0));
    assert!(!report.wip_launchable());
    assert_eq!(
        report
            .components
            .iter()
            .map(|component| component.tensors)
            .sum::<usize>(),
        502
    );
    let layouts = &report
        .cache_requirements
        .context("missing LFM3 cache report")?
        .target_only_layouts;
    assert_eq!(layouts[0], cfg.cache_geometry(formats, 1, 4096)?);

    let scale = "model.layers.0.feed_forward.w1.input_scale";
    let meta = &mut checkpoint
        .tensors
        .iter_mut()
        .find(|x| x.meta.name == scale)
        .unwrap()
        .meta;
    meta.shape = vec![1, 1];
    let err = ModelWeights::open(&cfg, &checkpoint)
        .err()
        .context("accepted invalid scale")?;
    assert!(err.to_string().contains(scale), "{err}");
    Ok(())
}

#[test]
fn bms_candidate_admission_reconciles_actual_k1_owner_replacements() -> Result<()> {
    use super::bms_admission::{CandidateAdmission, RequestShape};
    use cuteafd_loader_placement::{placement::graph_reserve, placement::planner as p};
    use cuteafd_core::memory_policy::MemoryPolicy;
    let checkpoint = synthetic_checkpoint();
    let cfg = Config::parse(&checkpoint)?;
    let shape = RequestShape {
        slots: 4, pages: 519, mark_slots: 4, rows: 4096, head_rows: 64,
        context: 8192, decode_rows: 1, prefill_waves: 1,
    };
    let scratch = 64 << 20;
    let budget = |id: &str, locations: Vec<p::Location>| p::Budget {
        id: id.into(), locations, physical_bytes: 32 << 30, logical_bytes: 32 << 30,
        headroom: 1 << 30,
        baseline: p::Baseline::Sampled { free: 30 << 30, phase: p::Phase::Load, source: "CPU fixture".into() },
    };
    for world in [1, 2] {
        for (bms, k1) in [
            (GqaRowServingLayout::I4m, GqaRowServingLayout::I4),
            (GqaRowServingLayout::I8I4m, GqaRowServingLayout::I8I4),
        ] {
            let mut formats = cache::KvFormats::default();
            formats.full = bms;
            let candidate = CandidateAdmission::new(&cfg, formats, world, shape, scratch)?;
            let mut base = formats;
            base.full = k1;
            let graphs = (0..world).map(graph_reserve::disabled).collect::<Vec<_>>();
            let mut budgets = (0..world)
                .map(|rank| budget(&format!("rtx{rank}"), vec![p::Location::coordinator(rank as u8)]))
                .collect::<Vec<_>>();
            budgets.push(budget("host", vec![p::Location::HOST, p::Location::PINNED]));
            let old = MemoryPolicy::default().scoped(|| {
                lfm3_placement::solve(
                    &checkpoint,
                    lfm3_placement::Settings {
                        formats: base, context: p::Context::pinned(shape.context as u64),
                        pool: Some((shape.pages * 64) as u64), target: None,
                        slots: shape.slots, rows: shape.rows, head_rows: shape.head_rows,
                        mark_slots: shape.mark_slots, device_sampling: true, peer_diagnostics: false,
                        weight_limit: cuteafd_loader_placement::placement::ResidentWeights(u64::MAX), host_prefix: None,
                        kv_tier_host: None,
                        graphs: &graphs,
                        drafter: None,
                    }, budgets, scratch)
            })?;
            assert_eq!(old.pool_tokens as usize, shape.pages * 64);
            for (rank, r) in candidate.ranks.iter().enumerate() {
                r.verify_base(&old.facts.allocations)?;
                let owner = |name: &str| r.owners.iter().find(|c| c.after.id == format!("lfm3.r{rank}.{name}")).unwrap();
                assert_eq!(owner("full").after.bytes as usize, lfm3_placement::full_kv_backing(r.full.page_bytes, shape.pages)?);
                assert_eq!(owner("marks").after.bytes as usize, r.mark_bytes * shape.mark_slots);
                assert_eq!(owner("active").before, Some(r.active as u64));
                assert_eq!(owner("bms_staging").after.bytes, r.full.staging.bytes()?);
                assert_eq!(owner("bms_launch_rows").after.bytes, r.launch.bytes()?);
                assert_eq!(owner("bms_seal_list").after.bytes, r.seals.bytes()?);
                assert_eq!(owner("upload.bms_seal_prefill").after.bytes, r.seals.prefill_bytes);
                assert_eq!(owner("upload.bms_seal_commit").after.bytes, r.seals.commit_bytes);
                assert_eq!(r.seals.prefill_bytes, 8 * (shape.slots + shape.rows / 64) as u64);
                assert_eq!(r.seals.commit_bytes, 8 * shape.slots as u64);
                assert_eq!(owner("upload.bms_staging_slots").after.bytes, (shape.rows * 4) as u64);
                assert!(r.owners.iter().all(|c| c.after.id != format!("lfm3.r{rank}.bms_staging_slots")));
                assert_eq!(candidate.host_geometry.page_bytes, (r.full.page_bytes * world) as u64);
                assert_eq!(candidate.host_geometry.mark_bytes, (r.mark_bytes * world) as u64);
                // Real request extents, fake addresses for CPU reconciliation only.
                let mut address = 1u64 << 32;
                let mut receipts = r.owners.iter().map(|c| {
                    let receipt = p::Receipt { allocation: c.after.clone(), address };
                    address += c.after.bytes + 256;
                    receipt
                }).collect::<Vec<_>>();
                r.reconcile(&receipts)?;
                receipts[0].allocation.bytes += 1;
                assert!(r.reconcile(&receipts).is_err());
                receipts[0].allocation.bytes -= 1;
                let duplicate = receipts[0].clone();
                receipts.push(duplicate);
                assert!(r.reconcile(&receipts).is_err());
                receipts.pop();
                receipts.pop();
                assert!(r.reconcile(&receipts).is_err());
            }
            let chunk = candidate.host_geometry.chunk_bytes();
            let host = candidate.host_prefix_owners(chunk * 2 + 1)?;
            assert_eq!(host.len(), 2);
            assert!(host.iter().all(|a| a.location == p::Location::PINNED && a.bytes == chunk));
            assert!(candidate.host_prefix_owners(0)?.is_empty());
            // Public cache geometry now matches the admitted BMS full page & mark extents.
            let bms_geom = cfg.cache_geometry(formats, world, shape.rows as u64)?;
            assert_eq!(bms_geom.ranks[0].persistent_unit_bytes, candidate.ranks[0].full.page_bytes as u64);
            assert_eq!(bms_geom.ranks[0].retained_mark_bytes, candidate.ranks[0].mark_bytes as u64);
        }
    }
    Ok(())
}

/// Uses actual pinned native exporter records plus the published checkpoint
/// headers; this is an offline ABI and solver witness, not a device run.
#[test]
#[ignore = "requires published checkpoint headers and actual private LFM3 BMS AOT manifest"]
fn bms_postpin_candidate_inventory_and_solver() -> Result<()> {
    use super::bms_admission::{CandidateAdmission, RequestShape};
    use cuteafd_loader_placement::{placement::graph_reserve, placement::planner as p};
    use cuteafd_core::memory_policy::MemoryPolicy;
    let snapshot = std::env::var_os("LFM3_TEST_SNAPSHOT").context("LFM3_TEST_SNAPSHOT")?;
    let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open(std::path::Path::new(&snapshot))?;
    let cfg = Config::parse(&checkpoint)?;
    let path = std::env::var_os("LFM3_TEST_BMS_PROGRAMS").context("LFM3_TEST_BMS_PROGRAMS")?;
    let native = super::programs::manifest(std::path::Path::new(&path))?;
    let shape = RequestShape {
        slots: 4, pages: 519, mark_slots: 4, rows: 4096, head_rows: 64,
        context: 8192, decode_rows: 1, prefill_waves: 1,
    };
    let budget = |id: &str, locations: Vec<p::Location>, free| p::Budget {
        id: id.into(), locations, physical_bytes: 32 << 30, logical_bytes: 32 << 30,
        headroom: 1 << 30,
        baseline: p::Baseline::Sampled {
            free, phase: p::Phase::Load, source: "fixed offline witness".into(),
        },
    };
    for world in [1, 2] {
        for full in [GqaRowServingLayout::I4m, GqaRowServingLayout::I8I4m] {
            let mut formats = cache::KvFormats::default();
            formats.full = full;
            let inv = super::programs::inventory(&native, world, formats)?;
            let names = cuteafd_core::bms_seal_names(&format!("lfm3_tp{world}"), full.program_suffix());
            assert!(names.iter().all(|name| inv.programs.names.contains(name)));
            let mut bad = native.clone();
            bad["programs"].as_array_mut().unwrap().retain(|p| p["name"] != names[1]);
            assert!(super::programs::inventory(&bad, world, formats).is_err());
            let scratch = inv.scratch_bytes;
            let candidate = CandidateAdmission::new(&cfg, formats, world, shape, scratch)?;
            let graphs = (0..world).map(graph_reserve::disabled).collect::<Vec<_>>();
            let settings = || lfm3_placement::Settings {
                formats, context: p::Context::pinned(shape.context as u64),
                pool: Some((shape.pages * 64) as u64), target: None,
                slots: shape.slots, rows: shape.rows, head_rows: shape.head_rows,
                mark_slots: shape.mark_slots, device_sampling: true, peer_diagnostics: false,
                weight_limit: cuteafd_loader_placement::placement::ResidentWeights(u64::MAX), host_prefix: None,
                kv_tier_host: None,
                graphs: &graphs,
                drafter: None,
            };
            let budgets = |last_free| {
                let mut v = (0..world).map(|rank| budget(&format!("rtx{rank}"),
                    vec![p::Location::coordinator(rank as u8)],
                    if rank == world - 1 { last_free } else { 30 << 30 })).collect::<Vec<_>>();
                v.push(budget("host", vec![p::Location::HOST, p::Location::PINNED], 30 << 30));
                v
            };
            MemoryPolicy::default().scoped(|| -> Result<()> {
                let plan = lfm3_placement::solve(
                    &checkpoint, settings(), budgets(30 << 30), scratch)?;
                assert_eq!(plan.pool_tokens as usize, shape.pages * 64);
                for r in &candidate.ranks {
                    r.verify_plan(&plan.facts.allocations)?;
                }
                assert!(lfm3_placement::solve_bms_candidate(
                    &checkpoint, settings(), budgets(256 << 20), scratch, shape.decode_rows).is_err());
                Ok(())
            })?;
        }
    }
    Ok(())
}

#[test]
fn lfm3_plan_refuses_undersized_host_cache_and_accepts_zero_and_minimum() -> Result<()> {
    use cuteafd_loader_plan::plan::{
        layout::LayoutOptions, testing::BudgetedPlanInput, ExpertPlacement, PlanOptions,
    };
    let dir = tempfile::tempdir()?;
    let manifest_path = dir.path().join("PROGRAMS.json");
    std::fs::write(
        &manifest_path,
        serde_json::to_vec(&programs::tests::synthetic_fused_manifest(64, 4096))?,
    )?;
    let input = BudgetedPlanInput::from_checkpoint_with_families(synthetic_checkpoint(), crate::FAMILIES);
    let run = |host_cache_bytes| {
        input.plan(&PlanOptions {
            placement: ExpertPlacement::Local,
            decode_rows: Some(64),
            layout: Some(LayoutOptions {
                rtx_bytes: vec![32 << 30],
                host_memory: Some((128 << 30, 96 << 30)),
                host_cache_bytes,
                concurrency: 4,
                mimo_prefix_entries: 8,
                pool_tokens: Some(32768),
                context_tokens: 8192,
                workspace_manifest: Some(manifest_path.clone()),
                ..Default::default()
            }),
            ..Default::default()
        })
    };
    // 0 disables host prefix cache cleanly.
    let off = run(Some(0))?;
    assert!(off.fits && off.placement_supported, "{:?}", off.hints);
    // Undersized explicit values are refused with exact minimum (512 MiB) and 0-off guidance.
    for (bad, label) in [(1u64, "1 B"), (511 << 20, "511 MiB")] {
        let msg = match run(Some(bad)) {
            Err(err) => format!("{err:#}"),
            Ok(report) => {
                assert!(!report.fits || !report.placement_supported, "LFM3 must refuse {bad}");
                report.hints.iter().map(|h| format!("{}: {}", h.what, h.how)).collect::<Vec<_>>().join(" | ")
            }
        };
        assert!(
            msg.contains(label)
                && msg.contains("HOST_CACHE_BYTES to at least 512 MiB")
                && msg.contains("or to 0 to turn it off"),
            "LFM3 HOST_CACHE_BYTES={bad}: {msg}"
        );
    }
    // Exact minimum (512 MiB) succeeds.
    let at_min = run(Some(512 << 20))?;
    assert!(at_min.fits && at_min.placement_supported, "{:?}", at_min.hints);
    // Auto on a 1 GiB host (cap 256 MiB < 512 MiB min) cleanly disables the host tier.
    let small_auto = input.plan(&PlanOptions {
        placement: ExpertPlacement::Local,
        decode_rows: Some(64),
        layout: Some(LayoutOptions {
            rtx_bytes: vec![32 << 30],
            host_memory: Some((1 << 30, 900 << 20)),
            host_cache_bytes: None,
            concurrency: 4,
            mimo_prefix_entries: 8,
            pool_tokens: Some(32768),
            context_tokens: 8192,
            workspace_manifest: Some(manifest_path),
            ..Default::default()
        }),
        ..Default::default()
    })?;
    assert_eq!(small_auto.host_budget_bytes, 0);
    assert!(
        small_auto
            .hints
            .iter()
            .all(|h| !h.what.contains("can store nothing") && !h.what.contains("resolves to zero")),
        "{:?}",
        small_auto.hints
    );
    Ok(())
}

#[test]
fn lfm3_automatic_pool_with_sampled_card_memory_does_not_double_count() -> Result<()> {
    use cuteafd_loader_plan::plan::{
        card_memory::CardMemorySamples, layout::LayoutOptions, testing::BudgetedPlanInput,
        ExpertPlacement, PlanOptions,
    };
    const TOTAL: u64 = 32 << 30;
    const OCCUPIED: u64 = 680_787_968;
    let dir = tempfile::tempdir()?;
    let manifest_path = dir.path().join("PROGRAMS.json");
    std::fs::write(&manifest_path, serde_json::to_vec(&programs::tests::synthetic_fused_manifest(64, 4096))?)?;
    let input = BudgetedPlanInput::from_checkpoint_with_families(synthetic_checkpoint(), crate::FAMILIES);
    for world in [1usize, 2] {
        let log: String = (0..world).map(|d| format!(
            "runtime inventory device={d} family=\"lfm3\" total_bytes={TOTAL} free_bytes={} context_bytes={OCCUPIED} sms=188 phase=PreWeight\n",
            TOTAL - OCCUPIED
        )).collect();
        let report = input.plan(&PlanOptions {
            placement: ExpertPlacement::Local,
            layout: Some(LayoutOptions {
                rtx_bytes: vec![TOTAL; world],
                head_split: world == 2,
                host_memory: Some((128 << 30, 96 << 30)),
                concurrency: 4,
                pool_tokens: None,
                context_tokens: 8192,
                workspace_manifest: Some(manifest_path.clone()),
                card_memory_samples: Some(CardMemorySamples::parse_log("lfm3.log", &log)?),
                ..Default::default()
            }),
            ..Default::default()
        })?;
        assert!(report.fits && report.placement_supported, "lfm3 tp{world}: {:?}", report.hints);
        let mem = report.memory_layout.as_ref().expect("memory_layout");
        assert!(mem.pool_tokens > 0);
        for dev in mem.devices.iter().filter(|d| d.capacity_bytes > 0) {
            assert!(dev.used_bytes() <= dev.capacity_bytes,
                "lfm3 tp{world} {}: used {} > cap {}", dev.name(), dev.used_bytes(), dev.capacity_bytes);
            assert!(dev.items.iter().all(|i| i.group != "pre-weight card occupancy"));
        }
    }
    Ok(())
}

/// `#1623`: LFM3 `KV_TIER=host-ddr5` charges exact shared byte-based `plan_kv_tier_host_vault`
/// pinned bytes in `report.host_budget_bytes` and `report.host_ledger` (not coarse raw quota),
/// and fails closed on `KV_TIER=spark`.
#[test]
fn lfm3_kv_tier_host_ddr5_charges_exact_shared_vault_bytes() -> Result<()> {
    use cuteafd_core::prefix::{
        plan_kv_tier_host_vault, HostCacheGeometry, KvTierHostVaultRequest, KvTierPlanMode,
        DEFAULT_KV_TIER_MIN_TOKENS,
    };
    use cuteafd_loader_plan::plan::{
        layout::LayoutOptions, testing::BudgetedPlanInput, ExpertPlacement, PlanOptions,
    };

    let dir = tempfile::tempdir()?;
    let manifest_path = dir.path().join("PROGRAMS.json");
    std::fs::write(
        &manifest_path,
        serde_json::to_vec(&programs::tests::synthetic_fused_manifest(64, 4096))?,
    )?;
    let checkpoint = synthetic_checkpoint();
    let cfg = Config::parse(&checkpoint)?;
    let geom = cfg.cache_geometry(cache::KvFormats::default(), 1, 4096)?;
    let host_geom = HostCacheGeometry {
        unit_rows: geom.logical_unit_rows,
        page_bytes: geom.ranks.iter().map(|r| r.persistent_unit_bytes).sum(),
        mark_bytes: geom.ranks.iter().map(|r| r.retained_mark_bytes).sum(),
        draft_bytes: 0,
        draft_page_bytes: 0,
    };
    let input = BudgetedPlanInput::from_checkpoint_with_families(checkpoint, crate::FAMILIES);
    let quota_in = 16u64 << 30;
    let report = input.plan(&PlanOptions {
        placement: ExpertPlacement::Local,
        decode_rows: Some(64),
        layout: Some(LayoutOptions {
            rtx_bytes: vec![32 << 30],
            host_memory: Some((128 << 30, 96 << 30)),
            host_cache_bytes: Some(quota_in),
            concurrency: 4,
            mimo_prefix_entries: 16,
            pool_tokens: Some(32768),
            context_tokens: 8192,
            kv_tier: KvTierPlanMode::HostDdr5,
            workspace_manifest: Some(manifest_path.clone()),
            ..Default::default()
        }),
        ..Default::default()
    })?;
    assert!(report.fits && report.placement_supported, "{:?}", report.hints);
    let expected = plan_kv_tier_host_vault(KvTierHostVaultRequest {
        mode: KvTierPlanMode::HostDdr5,
        host_quota_bytes: quota_in,
        explicit_host_budget: true,
        spark_vault_units: 0,
        native_unit_rows: 64,
        min_tokens: DEFAULT_KV_TIER_MIN_TOKENS,
        page_bytes: host_geom.page_bytes,
        mark_bytes: host_geom.mark_bytes,
        cache_max_entries: 16,
    })?;
    assert_eq!(report.host_budget_bytes, expected.total_pinned_bytes);
    assert_eq!(
        report.host_ledger.as_ref().unwrap().host_budget_bytes,
        expected.total_pinned_bytes
    );
    assert!(
        report
            .memory_layout
            .as_ref()
            .unwrap()
            .notes
            .iter()
            .any(|n| n.contains(&format!("KV_TIER={}:", KvTierPlanMode::HostDdr5.label()))),
        "expected KV_TIER=host-ddr5 summary note"
    );

    // Spark mode must fail closed on RTX-only LFM3.
    let bad_spark = input.plan(&PlanOptions {
        placement: ExpertPlacement::Local,
        decode_rows: Some(64),
        layout: Some(LayoutOptions {
            rtx_bytes: vec![32 << 30],
            host_memory: Some((128 << 30, 96 << 30)),
            host_cache_bytes: Some(quota_in),
            concurrency: 4,
            mimo_prefix_entries: 16,
            pool_tokens: Some(32768),
            context_tokens: 8192,
            kv_tier: KvTierPlanMode::Spark,
            workspace_manifest: Some(manifest_path),
            ..Default::default()
        }),
        ..Default::default()
    })?;
    assert!(!bad_spark.fits || !bad_spark.placement_supported);
    Ok(())
}
