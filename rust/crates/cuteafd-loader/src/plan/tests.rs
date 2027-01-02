use cuteafd_loader_plan::plan::Family;
use super::testing::plan;
use super::testing::{self, BudgetedPlanInput, SimulatedHost};
use super::*;
use cuteafd_loader_placement::plan::{checkpoint, format, Checkpoint, Encoding, Malformed, QuantOperand, ScaleEncoding};
use cuteafd_loader_placement::plan::testing::*;
use cuteafd_loader_plan::plan::{
    budget_bytes, deployment, empty_report, encoder, family, family_layout, largest_fitting_prefill,
    layout, numerics_deviations, precision_optimizations, qwen_mtp_layers, render, resolve_audio,
    spark_range, spec, AttentionKind, Component, ComponentPlan, ExpertPlacement, FamilyModel,
    FfnKind, ManifestCache, MediaMode, ModelSpec, Owner, PlanError, PlanInput, PlanOptions,
    PlanReport, ReportCensus, RuntimeStatus, SolvedPhaseLedger, Status,
};
use cuteafd_loader_plan::plan::testing::SimCluster;
use cuteafd_loader_deepseek::plan::testing::{
    write_v4_pro_exl3_snapshot, write_v4_snapshot, write_v4_snapshot_with_dspark,
};
use cuteafd_loader_ergo::plan::testing::write_ergo_mc_snapshot;
use cuteafd_loader_glm5_flash::plan::testing::{glm5_flash_tensors, glm5_flash_vision_tensors};
use cuteafd_loader_kimi_k3::plan::testing::{write_kimi_installed_inventory, write_kimi_snapshot};
use cuteafd_loader_qwen4::plan::testing::qwen4_coordinator;

use cuteafd_loader_io::formats::exl3_storage::Exl3StorageSource;
use cuteafd_loader_mimo_v2::{families::mimo_v2::MimoAttention, families::mimo_v2::MimoV2Config};
use cuteafd_loader_placement::placement::AttentionPlacement;
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn plan_spark_count(snapshot: &std::path::Path, options: &PlanOptions, available: usize,
    explicit: Option<usize>) -> Result<PlanReport, PlanError> {
    let mut options = options.clone();
    options.inventory_host_memory.get_or_insert_with(|| SimulatedHost::raptor().host_ram);
    if let Some(layout) = &mut options.layout {
        layout.host_memory.get_or_insert_with(|| SimulatedHost::raptor().host_ram);
        let manifest = snapshot.join("share/PROGRAMS.json");
        if layout.workspace_manifest.is_none() && manifest.is_file() { layout.workspace_manifest = Some(manifest); }
    }
    super::plan_spark_count(snapshot, &options, available, explicit)
}

#[test]
fn solved_phase_ledger_preserves_chronology_and_renders_each_physical_peak() {
    use cuteafd_loader_placement::{placement::planner, placement::planner::Allocation, placement::planner::Allowance, placement::planner::Baseline, placement::planner::Budget, placement::planner::Contract, placement::planner::Facts, placement::planner::Lifetime, placement::planner::Location, placement::planner::Operation, placement::planner::Phase, placement::planner::PhaseOrder, placement::planner::Pin, placement::planner::PrefillShape, placement::planner::Recipe, placement::planner::Refusal, placement::planner::Request, placement::planner::Reservation, placement::planner::Sequential, placement::planner::Variable};
    use cuteafd_core::memory_layout::Category;
    struct Fixed(Facts);
    impl Recipe for Fixed {
        fn prepare(&self, _: &Request) -> Result<Contract, Refusal> {
            let mut contract = Contract::fixed(64, 1, 2, self.0.clone());
            contract.variables = vec![
                Variable::Attention { layer: 0, values: vec![cuteafd_loader_placement::placement::LayerMode::ContextSplit] },
                Variable::Prefill(vec![PrefillShape { rows: 64, waves: 1 }]),
                Variable::Lanes(vec![1]),
            ];
            Ok(contract)
        }
    }
    let at = |phase| Lifetime { first: phase, last: phase };
    let owner = |id, location, bytes, lifetime| Allocation::buffer(id, location, bytes,
        lifetime, Category::Workspace, id);
    let facts = Facts { allocation_granularity: vec![], driver_page_tables: vec![], phase_order: PhaseOrder::DRAFT_THEN_TARGET,
        resident_weights: vec![], deferred: vec![],
        allocations: vec![
            owner("gpu0.load", Location::coordinator(0), 700, at(Phase::Load)),
            owner("gpu0.resident", Location::coordinator(0), 100, Lifetime::TARGET),
            owner("gpu1.warm", Location::coordinator(1), 200, at(Phase::Warmup)),
            owner("gpu1.resident", Location::coordinator(1), 50, Lifetime::TARGET),
            owner("prefix", Location::PINNED, 200,
                Lifetime { first: Phase::Warmup, last: Phase::Growth }),
        ],
        sequential: vec![Sequential { id: "load slices".into(), members: vec![
            owner("slice0", Location::PINNED, 400, at(Phase::Load)),
            owner("slice1", Location::PINNED, 600, at(Phase::Load)),
        ] }],
        reservations: vec![Reservation { id: "draft pool".into(), location: Location::PINNED,
            bytes: 300, lifetime: at(Phase::DraftLoad), source: "bounded load pool".into() }],
        allowances: vec![
            Allowance { location: Location::coordinator(0), bytes: 20, lifetime: Lifetime::RESIDENT,
                source: "gpu0 runtime".into(), assumed: false },
            Allowance { location: Location::coordinator(1), bytes: 10, lifetime: Lifetime::RESIDENT,
                source: "gpu1 runtime".into(), assumed: true },
            Allowance { location: Location::HOST, bytes: 1000,
                lifetime: Lifetime { first: Phase::Load, last: Phase::Warmup },
                source: "load RSS".into(), assumed: false },
            Allowance { location: Location::HOST, bytes: 800,
                lifetime: Lifetime { first: Phase::Ready, last: Phase::Growth },
                source: "steady RSS".into(), assumed: true },
        ],
    };
    let budgets = vec![
        Budget { id: "gpu.0".into(), locations: vec![Location::coordinator(0)],
            physical_bytes: (2 << 20) + 4096, logical_bytes: (2 << 20) + 2048, headroom: 32,
            baseline: Baseline::Forecast { occupied: 16, source: "maintained baseline".into(), assumed: false } },
        Budget { id: "gpu.1".into(), locations: vec![Location::coordinator(1)],
            physical_bytes: (2 << 20) + 4096, logical_bytes: (2 << 20) + 2048, headroom: 32,
            baseline: Baseline::Forecast { occupied: 16, source: "preload estimate".into(), assumed: true } },
        Budget { id: "host".into(), locations: vec![Location::HOST, Location::PINNED],
            physical_bytes: 8192, logical_bytes: 4096, headroom: 64,
            baseline: Baseline::Sampled { free: 8064, phase: Phase::Load, source: "host sample".into() } },
    ];
    let solved = planner::solve(Request { context: (64).into(), pool: Pin::Exact(64), onboard: Pin::Auto,
        prefill: Pin::Auto, operation: Operation::Serving, resident_weight_limit: None,
        spark_reply_formats: Default::default() }, budgets, &Fixed(facts)).unwrap();
    let dir = snapshot(mimo_flash_config(), &mimo_flash_tensors());
    let input = crate::plan::open(dir.path()).unwrap();
    let mut report = empty_report(&input, &PlanOptions::default()).unwrap();
    assert!(serde_json::to_value(&report).unwrap().get("phase_ledger").is_none());
    report.phase_ledger = Some(SolvedPhaseLedger::from(&solved));
    let json = serde_json::to_value(&report).unwrap();
    assert_eq!(json["phase_ledger"]["budgets"], serde_json::to_value(&solved.budgets).unwrap());
    assert_eq!(json["phase_ledger"]["phases"], serde_json::to_value(&solved.phases).unwrap());
    assert_eq!(solved.phases.len(), 18);
    assert_eq!(solved.phases[1].phase, Phase::DraftLoad);
    assert!(report.memory_layout.is_none(), "startup peaks never become Ready items");
    assert_eq!(solved.items(Location::coordinator(0)).unwrap().iter().map(|item| item.bytes).sum::<u64>(), 120 + (2 << 20));
    let text = render(&report);
    for expected in [
        "memory peak gpu.0 [coordinator GPU 0 device]: checkpoint loading; 2097872 bytes (owned 700, opaque 2097172); available 2099152 bytes",
        "memory peak gpu.1 [coordinator GPU 1 device]: decode warm-up; 2097412 bytes (owned 250, opaque 2097162); available 2099152 bytes",
        "memory peak host [host RAM ordinary + host RAM pinned]: checkpoint loading; 1600 bytes (owned 600, opaque 1000); available 3904 bytes",
        "baseline 16 bytes (calibrated: maintained baseline); headroom 32 bytes",
        "baseline 16 bytes (estimated: preload estimate); headroom 32 bytes",
        "baseline 128 bytes (sampled: host sample); headroom 64 bytes",
    ] { assert!(text.contains(expected), "missing {expected}: {text}"); }
    assert_eq!(text.matches("memory peak ").count(), 3);

    let mut refused = empty_report(&input, &PlanOptions::default()).unwrap();
    let error = Refusal::Capacity { budget: "host RAM (ordinary + pinned)".into(),
        phase: Phase::DraftLoad, required: 4097, available: 4096, owners: vec![] };
    refused.refuse_placement(error.to_string(), "Increase the host RAM budget or reduce an explicit allocation.");
    assert!(!refused.fits && !refused.placement_supported);
    let text = render(&refused);
    assert!(text.contains("memory budget 'host RAM (ordinary + pinned)' during draft loading needs 4097 bytes, has 4096 bytes available"), "{text}");
    assert!(text.contains("Increase the host RAM budget"), "{text}");
    assert!(!text.contains("memory peak "));
    assert!(serde_json::to_value(&refused).unwrap().get("phase_ledger").is_none());
}

#[test]
fn glm5_native_head_members_classify_and_validate_as_one_operand() {
    let mut config = glm5_config();
    config["vocab_size"] = json!(128);
    let mut tensors = glm5_tensors(|name, n, k| exl3(name, n, k, 4));
    tensors.retain(|t| t.0 != "lm_head.weight");
    tensors.extend(exl3("lm_head", 128, 6144, 6));
    let dir = snapshot(config, &tensors);
    let report = plan(dir.path(), &sparks(4)).unwrap();
    assert!(report.unclassified.is_empty(), "{}", render(&report));
    let head = component(&report, Component::LmHead);
    assert_eq!(head.status, Status::Ready, "{}", render(&report));
    assert_eq!(head.bytes, 128 * 6144 * 6 / 8 + (128 + 6144) * 2 + 4);
    assert!(head.rejections.is_empty());

    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    let family = &cuteafd_loader_glm5::plan::families::glm::GLM5;
    let model = family.open(&checkpoint).unwrap();
    for suffix in ["trellis", "suh", "svh", "mcg", "weight", "unknown"] {
        assert_eq!(family.classify(model.spec(), &format!("lm_head.{suffix}")).unwrap().component,
            Component::LmHead);
    }
    assert!(family.classify(model.spec(), "lm_head_other.trellis").is_none());
}

fn glm_flash_native_core_plan(bits: usize) {
    let mut config = glm5_flash_config(2);
    config["text_config"]["vocab_size"] = json!(128);
    let cfg = cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextConfig::from_hf(&config).unwrap();
    let shapes = cuteafd_loader_glm5_flash::families::glm5_flash::core::expected(&cfg);
    let mut tensors = glm5_flash_tensors(&config);
    tensors.retain(|(name, _, _)| {
        let (stem, _) = format::split_stem(name);
        !shapes.contains_key(&format!("{stem}.weight"))
    });
    for (name, shape) in &shapes {
        tensors.extend(exl3(name.strip_suffix(".weight").unwrap(), shape[0], shape[1], bits));
    }
    let dir = snapshot(config, &tensors);
    let report = plan(dir.path(), &PlanOptions::default()).unwrap();
    // Header admission is independent of installed workspace exports. The CLI
    // fixture check covers full placement with the matching PROGRAMS.json.
    for component in &report.components {
        assert_eq!(component.rejected, 0, "{}", render(&report));
    }
    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    let core = cuteafd_loader_glm5_flash::families::glm5_flash::core::CoreInventory::from_checkpoint(&cfg, &checkpoint).unwrap();
    assert_eq!(core.projections.len(), shapes.len());
    assert!(core.projections.values().all(|projection| projection.bits == bits));
    for kind in [Component::Attention, Component::DenseFfn, Component::SharedExpert, Component::LmHead] {
        assert!(component(&report, kind).formats.contains_key(&format!("exl3-k{bits}")), "{kind:?}");
    }
}

#[test]
fn glm_flash_k8_native_core_admission() {
    glm_flash_native_core_plan(8);
}

#[test]
fn glm_flash_k4_native_core_admission() {
    glm_flash_native_core_plan(4);
}

#[test]
fn glm_flash_unsupported_native_core_width_is_actionable() {
    let config = glm5_flash_config(2);
    let mut tensors = glm5_flash_tensors(&config);
    let stem = "model.language_model.layers.0.self_attn.q_proj";
    tensors.retain(|(name, _, _)| name != &format!("{stem}.weight"));
    tensors.extend(exl3(stem, 8192, 4096, 5));
    let dir = snapshot(config, &tensors);
    let report = plan(dir.path(), &PlanOptions::default()).unwrap();
    assert!(!report.executable());
    let reasons = rejected(&report, Component::Attention);
    assert!(reasons.iter().any(|reason| reason.contains(stem)
        && reason.contains("unsupported dense core width K5")
        && reason.contains("shipping widths [4, 6, 8, fq0p5, fq0p75, fq1, fq1p25, fq1p5, fq1p75, fq2, fq2p5, fq3, fq3p5, fq4p5, fq5, fq5p5]")
        && reason.contains("trellis_linear exporter program and family dispatch")), "{reasons:?}");
}

#[test]
fn glm_and_ml4_planner_native_core_widths_equal_loader_contracts() {
    let flash = glm5_flash_config(2);
    let ml4 = tempfile::tempdir().unwrap();
    write_mistral_large4_snapshot(ml4.path(), Some(&[1]), false);
    let dirs = [
        snapshot(glm5_config(), &glm5_tensors(|name, n, k| fp8(name, n, k, None))),
        snapshot(flash.clone(), &glm5_flash_tensors(&flash)),
        ml4,
    ];
    let cases: [(&dyn family::Family, &str, Vec<usize>, &[usize]); 3] = [
        (&cuteafd_loader_glm5::plan::families::glm::GLM5, "lm_head", vec![64, 6144], cuteafd_loader_glm5::families::glm5::core::NATIVE_CORE_WIDTHS),
        (&cuteafd_loader_glm5_flash::plan::families::glm5_flash::GLM5_FLASH, "lm_head", vec![64, 4096], cuteafd_loader_glm5_flash::families::glm5_flash::core::NATIVE_CORE_WIDTHS),
        (&cuteafd_loader_glm5::plan::families::mistral_large4::MISTRAL_LARGE4, "output", vec![204800, 6144], cuteafd_loader_glm5::families::glm5::core::ML4_CORE_WIDTHS),
    ];
    for ((family, stem, shape, widths), dir) in cases.into_iter().zip(&dirs) {
        let checkpoint = Checkpoint::open(dir.path()).unwrap();
        let model = family.open(&checkpoint).unwrap();
        let role = family.classify(model.spec(), &format!("{stem}.weight")).unwrap();
        let accepted = (1..=8).filter(|&bits| {
            let mut operand = format::QuantOperand { encoding: format::Encoding::Exl3 { bits },
                container: "I16".into(), logical: shape.clone(), stored: vec![], scale: None,
                global_scale: None, input_scale: None, companions: vec![], expert_scale: None };
            model.accepts(&role, stem, &mut operand).is_ok()
        }).collect::<Vec<_>>();
        // EXL3 has no codebook in the FITQ codes with a width of their own.
        assert_eq!(accepted, widths.iter().copied().filter(|&width| width <= 8).collect::<Vec<_>>(), "{}", family.id());
    }
}

#[test]
fn planner_timings_charge_metadata_once_and_preserve_reports() {
    let dir = snapshot(mimo_flash_config(), &mimo_flash_tensors());
    let input = crate::plan::open(dir.path()).unwrap();
    let options = PlanOptions { inventory_host_memory: Some(SimulatedHost::raptor().host_ram), ..Default::default() };
    let (first, cold) = input.plan_with_timings(&options);
    let (second, warm) = input.plan_with_timings(&options);
    assert_eq!(serde_json::to_value(first.unwrap()).unwrap(), serde_json::to_value(second.unwrap()).unwrap());
    assert!(cold.open > std::time::Duration::ZERO);
    assert!(cold.catalog > std::time::Duration::ZERO);
    assert_eq!(warm.open, std::time::Duration::ZERO);
    assert_eq!(warm.catalog, std::time::Duration::ZERO);
    assert!(cold.total() >= cold.open + cold.catalog);
    assert!(warm.report > std::time::Duration::ZERO);
}

#[test]
fn step5_catalog_reuses_open_checkpoint_inventory() {
    let dir = cuteafd_loader_step5::plan::families::step5::tests::exl3_snapshot();
    let input = crate::plan::open(dir.path()).unwrap();
    // An open input owns its immutable index; catalog construction must not reopen it.
    std::fs::write(dir.path().join("model.safetensors.index.json"), "not JSON").unwrap();
    let catalog = input.expert_catalog().unwrap();
    assert!(catalog.exl3().is_some());
    assert_eq!(catalog.routed_experts().routed_layers(), 88);
}

#[test]
fn plan_manifest_cache_parses_each_path_once_across_candidates() {
    let dir = snapshot(glm5_config(), &glm5_tensors(|name, n, k| fp8(name, n, k, None)));
    let input = crate::plan::open(dir.path()).unwrap();
    let options = wave_plan_options(dir.path(), 6);
    let programs = options.layout.as_ref().unwrap().workspace_manifest.as_ref().unwrap().clone();
    std::fs::write(&programs, json!({"capacities":{"prefill_rows":4096,"decode_rows":64}}).to_string()).unwrap();
    for rows in [1024, 2048, 1024] {
        let mut candidate = options.clone();
        candidate.layout.as_mut().unwrap().prefill_rows = rows;
        input.plan(&candidate).unwrap();
    }
    assert_eq!(input.manifests.parses.lock().unwrap().get(&programs), Some(&1));
    let original = input.manifest(&programs).unwrap();
    std::fs::write(&programs, "not JSON").unwrap();
    assert!(std::sync::Arc::ptr_eq(&original, &input.manifest(&programs).unwrap()));

    let package = dir.path().join("capacities");
    for capacity in cuteafd_core::Exl3RowPolicy::for_geometry(cuteafd_core::ExpertGeometry::KIMI_K3)
        .capacities(1024).unwrap() {
        let path = package.join(format!("m{capacity}/v41_exl3.json"));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, json!({"hidden":3584,"intermediate":3072,"experts":896,
            "top_k":16,"capacity":capacity,"output_dtype":"fp32","input_format":"e4m3_k32",
            "trellis_lut":{"bytes":32},"buffers":{"scratch":{"allocation":"scratch",
                "bytes":capacity * 64,"dtype":"f32","zero_on_create":false}}}).to_string()).unwrap();
    }
    for rows in [256, 1024, 512, 1024] {
        let cached = cuteafd_loader_kimi_k3::families::kimi_k3::allocation::expert_workspace_for_ranks_with(
            &package, rows, 1, |path| input.manifest(path)).unwrap();
        let direct = cuteafd_loader_kimi_k3::families::kimi_k3::allocation::expert_workspace_for_ranks(&package, rows, 1).unwrap();
        assert_eq!(cached, direct);
    }
    assert!(input.manifests.parses.lock().unwrap().values().all(|&count| count == 1));
    let fresh = crate::plan::open(dir.path()).unwrap();
    assert!(fresh.manifest(&programs).is_err());
    std::fs::write(&programs, "{}").unwrap();
    assert!(fresh.manifest(&programs).is_err());
    assert_eq!(fresh.manifests.parses.lock().unwrap().get(&programs), Some(&1));
    let separate = dir.path().join("other.json");
    std::fs::write(&separate, "{}").unwrap();
    assert_eq!(*fresh.manifest(&separate).unwrap(), json!({}));
}

#[test]
fn typed_program_manifest_cache_reuses_successes_and_failures() {
    let dir = snapshot(glm5_config(), &glm5_tensors(|name, n, k| fp8(name, n, k, None)));
    let input = crate::plan::open(dir.path()).unwrap();
    let path = dir.path().join("typed-programs.json");
    std::fs::write(&path, json!({"programs":[]}).to_string()).unwrap();
    let first = input.programs_manifest(&path).unwrap();
    std::fs::write(&path, "not JSON").unwrap();
    for _ in 0..4 {
        assert!(std::sync::Arc::ptr_eq(&first, &input.programs_manifest(&path).unwrap()));
    }
    assert_eq!(input.manifests.program_parses.lock().unwrap().get(&path), Some(&1));
    assert_eq!(input.manifests.parses.lock().unwrap().get(&path), Some(&1));
    let fresh = crate::plan::open(dir.path()).unwrap();
    assert!(fresh.programs_manifest(&path).is_err());
    std::fs::write(&path, json!({"programs":[]}).to_string()).unwrap();
    assert!(fresh.programs_manifest(&path).is_err());
    let malformed = dir.path().join("malformed-native.json");
    std::fs::write(&malformed, json!({"programs":[{"name":"draft_bf16_k4096_n8192"}]}).to_string()).unwrap();
    assert!(fresh.programs_manifest(&malformed).is_err());
    std::fs::write(&malformed, json!({"programs":[]}).to_string()).unwrap();
    assert!(fresh.programs_manifest(&malformed).is_err());
    assert!(fresh.manifests.program_parses.lock().unwrap().values().all(|&count| count == 1));
    assert!(fresh.manifests.parses.lock().unwrap().values().all(|&count| count == 1));
    assert!(crate::plan::open(dir.path()).unwrap().programs_manifest(&malformed).is_ok());
}

#[test]
fn global_manifest_cache_deduplicates_concurrent_builds_and_does_not_cache_errors() {
    use std::sync::{Arc, Barrier};

    let dir = tempfile::tempdir().unwrap();

    // 1. Concurrent typed program-manifest builds share ONE read + ONE typed build.
    let prog_path = dir.path().join("global-concurrent-programs.json");
    std::fs::write(&prog_path, json!({"programs":[]}).to_string()).unwrap();
    let workers = 8;
    let barrier = Barrier::new(workers);
    let results: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                let barrier = &barrier;
                let prog_path = &prog_path;
                scope.spawn(move || {
                    let cache = ManifestCache::default();
                    barrier.wait();
                    let parsed = cache.programs_with_global(prog_path, true).unwrap();
                    let prog_parses = *cache.program_parses.lock().unwrap().get(prog_path).unwrap_or(&0);
                    let json_parses = *cache.parses.lock().unwrap().get(prog_path).unwrap_or(&0);
                    (parsed, prog_parses, json_parses)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (parsed, _, _) in &results {
        assert!(Arc::ptr_eq(parsed, &results[0].0), "all concurrent callers must share one Arc<ProgramsManifest>");
    }
    assert_eq!(results.iter().map(|(_, p, _)| *p).sum::<usize>(), 1, "typed manifest must build once");
    assert_eq!(results.iter().map(|(_, _, j)| *j).sum::<usize>(), 1, "JSON manifest must parse once");

    // 2. Concurrent raw JSON manifest reads share ONE read + parse.
    let raw_path = dir.path().join("global-concurrent-raw.json");
    std::fs::write(&raw_path, json!({"programs":[]}).to_string()).unwrap();
    let barrier = Barrier::new(workers);
    let raw_results: Vec<_> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                let barrier = &barrier;
                let raw_path = &raw_path;
                scope.spawn(move || {
                    let cache = ManifestCache::default();
                    barrier.wait();
                    let parsed = cache.read_with_global(raw_path, true).unwrap();
                    let json_parses = *cache.parses.lock().unwrap().get(raw_path).unwrap_or(&0);
                    (parsed, json_parses)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (parsed, _) in &raw_results {
        assert!(Arc::ptr_eq(parsed, &raw_results[0].0), "all concurrent callers must share one Arc<Value>");
    }
    assert_eq!(raw_results.iter().map(|(_, j)| *j).sum::<usize>(), 1, "raw JSON must parse once");

    // 3. After raw JSON is globally cached, a fresh ManifestCache building the typed manifest
    //    reuses the cached JSON (0 JSON parses, 1 typed build), and the next hits both (0, 0).
    let typed_after_raw = ManifestCache::default();
    let typed = typed_after_raw.programs_with_global(&raw_path, true).unwrap();
    assert_eq!(typed_after_raw.parses.lock().unwrap().get(&raw_path), None);
    assert_eq!(typed_after_raw.program_parses.lock().unwrap().get(&raw_path), Some(&1));

    let fully_cached = ManifestCache::default();
    let cached_typed = fully_cached.programs_with_global(&raw_path, true).unwrap();
    assert!(Arc::ptr_eq(&typed, &cached_typed));
    assert_eq!(fully_cached.parses.lock().unwrap().get(&raw_path), None);
    assert_eq!(fully_cached.program_parses.lock().unwrap().get(&raw_path), None);

    // 4. Transient errors are NOT permanently cached in the global slots.
    let transient = dir.path().join("global-transient-error.json");
    std::fs::write(&transient, "not JSON").unwrap();
    let failing = ManifestCache::default();
    assert!(failing.programs_with_global(&transient, true).is_err());
    assert_eq!(failing.program_parses.lock().unwrap().get(&transient), Some(&1));
    assert_eq!(failing.parses.lock().unwrap().get(&transient), Some(&1));

    std::fs::write(&transient, json!({"programs":[]}).to_string()).unwrap();
    // Same ManifestCache keeps its per-input snapshot error.
    assert!(failing.programs_with_global(&transient, true).is_err());
    assert_eq!(failing.program_parses.lock().unwrap().get(&transient), Some(&1));

    // A fresh ManifestCache retries the global slot and succeeds, populating the global cache.
    let recovered = ManifestCache::default();
    let ok = recovered.programs_with_global(&transient, true).unwrap();
    assert_eq!(recovered.program_parses.lock().unwrap().get(&transient), Some(&1));
    assert_eq!(recovered.parses.lock().unwrap().get(&transient), Some(&1));

    let reused = ManifestCache::default();
    assert!(Arc::ptr_eq(&ok, &reused.programs_with_global(&transient, true).unwrap()));
    assert_eq!(reused.program_parses.lock().unwrap().get(&transient), None);
    assert_eq!(reused.parses.lock().unwrap().get(&transient), None);
}

#[test]
fn report_census_reuses_only_checkpoint_facts_across_options() {
    let mut tensors = mimo_flash_tensors();
    tensors.extend([
        t("model.mtp.layers.0.enorm.weight", "BF16", &[128]),
        t("visual.unknown.weight", "F16", &[2, 2]),
        t("audio.unknown.weight", "F16", &[2, 2]),
        t("unclassified.weight", "BF16", &[2]),
    ]);
    let dir = snapshot(mimo_flash_config(), &tensors);
    for missing in [false, true] {
        let make_input = || {
            let mut checkpoint = Checkpoint::open(dir.path()).unwrap();
            if missing {
                checkpoint.weight_map.insert("model.mtp.layers.0.missing.weight".into(), "missing-draft.safetensors".into());
                checkpoint.weight_map.insert("visual.missing.weight".into(), "missing-vision.safetensors".into());
                checkpoint.missing_shards = vec!["missing-draft.safetensors".into(), "missing-vision.safetensors".into()];
            }
            crate::plan::from_checkpoint(checkpoint)
        };
        let input = make_input();
        let mut census_address = None;
        for (ranks, media, draft, reserve) in [
            (4, MediaMode::Off, spec::DraftOwnership::None, 1024),
            (0, MediaMode::Auto, spec::DraftOwnership::NativeMtp, 2048),
            (3, MediaMode::Rtx(Some(0)), spec::DraftOwnership::None, 4096),
            (4, MediaMode::Off, spec::DraftOwnership::NativeMtp, 1024),
        ] {
            let options = PlanOptions { vision: media,
                audio: if media == MediaMode::Auto { MediaMode::Auto } else { MediaMode::Off },
                draft_ownership: Some(draft),
                mapped_scale_host_budget_bytes: Some(64 << 30),
                mapped_scale_preload: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(reserve),
                layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                    host_cache_bytes: Some(0), pool_tokens: Some(4096), prefill_reserve_rows: Some(reserve),
                    glm5_drafter_disabled: true, glmf_drafter_disabled: true, ..Default::default() }),
                ..sparks(ranks) };
            let expected = make_input().plan(&options).unwrap();
            let actual = input.plan(&options).unwrap();
            assert_eq!(serde_json::to_vec(&actual).unwrap(), serde_json::to_vec(&expected).unwrap(),
                "missing={missing} ranks={ranks} media={media:?} draft={draft:?}");
            assert_eq!(component(&actual, Component::Speculator).bytes == 0, !draft.uses_checkpoint());
            assert!(!component(&actual, Component::Vision).rejections.is_empty());
            assert_eq!(component(&actual, Component::Vision).status == Status::Disabled, media == MediaMode::Off);
            assert_eq!(actual.unclassified, vec!["unclassified.weight"]);
            let address = input.census.get().unwrap() as *const ReportCensus;
            assert_eq!(*census_address.get_or_insert(address), address);
            assert!(input.model.get().is_some() && input.modelopt.get().is_some()
                && input.module_numerics.get().is_some());
        }
        // Explicit audio requires a bundled tower; a warm census must not
        // bypass that option-dependent refusal or change its error.
        let options = PlanOptions { audio: MediaMode::Rtx(Some(0)), ..sparks(4) };
        assert_eq!(input.plan(&options).unwrap_err().to_string(),
            make_input().plan(&options).unwrap_err().to_string());
    }
}

#[test]
fn invalid_option_does_not_initialize_checkpoint_census() {
    let dir = snapshot(mimo_flash_config(), &mimo_flash_tensors());
    let input = crate::plan::open(dir.path()).unwrap();
    assert!(input.plan(&PlanOptions { decode_lanes: Some(2), ..Default::default() }).is_err());
    assert!(input.model.get().is_none() && input.census.get().is_none());
    let expected = crate::plan::open(dir.path()).unwrap().plan(&sparks(4)).unwrap();
    let actual = input.plan(&sparks(4)).unwrap();
    assert_eq!(serde_json::to_vec(&actual).unwrap(), serde_json::to_vec(&expected).unwrap());
}

#[test]
fn native_spark_resident_reuses_headers_without_reusing_placement_totals() {
    use cuteafd_loader_placement::{placement::SparkAssignment, placement::SparkResidentLayout, placement::SparkWorkingSet};
    for v41 in [true, false] {
        let dir = if v41 { strict_v41_snapshot(false) } else { v4_snapshot() };
        let input = crate::plan::open(dir.path()).unwrap();
        let catalog = input.expert_catalog().unwrap();
        assert!(input.native_spark_headers.get().is_none());
        let initialized = || input.native_spark_headers.get().unwrap().iter()
            .filter(|entry| entry.get().is_some()).count();
        for world in 2..=cuteafd_core::MAX_SPARK_WORLD {
            for layers in [vec![0], vec![1], vec![0, 1], vec![]] {
                let working = SparkWorkingSet { spark_layers: layers, spark_ranks: world,
                    prefill_lanes: 1, ..Default::default() };
                for rank in 0..world {
                    let expected = SparkAssignment::resident_from_catalog(catalog, &working, rank,
                        SparkResidentLayout::Native { world, rank }).unwrap().resident_bytes;
                    assert_eq!(input.native_spark_resident(&working, rank).unwrap(), Some(expected),
                        "v41={v41} world={world} rank={rank} layers={:?}", working.spark_layers);
                }
            }
            assert_eq!(initialized(), 2, "world/rotation/onboarding changes reuse only the checked headers");
        }
        let invalid = SparkWorkingSet { spark_layers: vec![0, 0], spark_ranks: 4,
            prefill_lanes: 1, ..Default::default() };
        assert!(input.native_spark_resident(&invalid, 0).unwrap_err().to_string().contains("sorted and unique"));
        let invalid = SparkWorkingSet { spark_layers: vec![catalog.routed_experts().layers], ..invalid };
        assert!(input.native_spark_resident(&invalid, 0).unwrap_err().to_string().contains("outside routed"));
        assert_eq!(initialized(), 2);
    }
}

#[test]
fn spark_count_resolution_reuses_the_preflight_checkpoint() {
    let dir = snapshot(mimo_flash_config(), &mimo_flash_tensors());
    let input = crate::plan::open(dir.path()).unwrap();
    let options = PlanOptions { inventory_host_memory: Some(SimulatedHost::raptor().host_ram), ..Default::default() };
    let normalize = |report| {
        let mut value = serde_json::to_value(report).unwrap();
        if let Some(host) = value.get_mut("host_ledger").and_then(Value::as_object_mut) {
            host.remove("available_bytes");
            host.remove("headroom_bytes");
        }
        value
    };
    for explicit in [None, Some(0), Some(4), Some(7)] {
        let expected = normalize(plan_spark_count(dir.path(), &options, 6, explicit).unwrap());
        let actual = normalize(input.plan_spark_count(&options, 6, explicit).unwrap());
        assert_eq!(actual, expected, "{explicit:?}");
    }
    std::fs::remove_file(dir.path().join("config.json")).unwrap();
    assert!(input.plan_spark_count(&options, 6, Some(4)).is_ok());
    assert!(plan_spark_count(dir.path(), &options, 6, Some(4)).is_err());
}

#[test]
fn planner_rejects_unsupported_decode_views_before_family_layout() {
    let glm = snapshot(glm5_config(), &glm5_tensors(|name, n, k| fp8(name, n, k, None)));
    for (path, family, lanes) in [(glm.path(), "glm5", 2)] {
        let options = PlanOptions { decode_lanes: Some(lanes), ..Default::default() };
        let error = plan(path, &options).unwrap_err();
        assert!(matches!(&error, PlanError::UnsupportedOption { family: actual, value, .. } if actual == family && *value == lanes));
        assert!(error.to_string().contains("unsupported --decode-lanes"));
    }
    let mimo = snapshot(mimo_flash_config(), &mimo_flash_tensors());
    for concurrency in [1, 16] {
        let options = PlanOptions { decode_lanes: Some(2),
            layout: Some(layout::LayoutOptions { concurrency, ..Default::default() }), ..Default::default() };
        assert!(matches!(plan(mimo.path(), &options), Err(PlanError::UnsupportedOption { value: 2, .. })));
    }
    for (requested, concurrency, expected) in [(None, 16, 1), (Some(1), 16, 1), (Some(1), 1, 1)] {
        let options = PlanOptions { decode_lanes: requested,
            layout: Some(layout::LayoutOptions { concurrency, host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                ..Default::default() }), ..Default::default() };
        let report = plan(mimo.path(), &options).unwrap();
        assert_eq!(report.decode_lanes, expected);
        assert_eq!(serde_json::to_value(&report).unwrap()["decode_lanes"], expected);
    }
}

#[test]
fn host_ledger_charges_resolved_quota_and_reports_other_owners_and_refusal() {
    use cuteafd_core::memory_layout::ItemLifetime;
    let dir = snapshot(mimo_flash_config(), &mimo_flash_tensors());
    let input = BudgetedPlanInput::open(dir.path()).unwrap();
    for (total, expected) in [(183u64, 32u64), (64, 16)] {
        let mut report = input.plan(&PlanOptions::default()).unwrap();
        let mut options = layout::LayoutOptions { host_memory: Some((total << 30, total << 30)), context_tokens: 1 << 40,
            prefill_unit_rows: Some(4096), ..Default::default() };
        layout::charge_host(&mut report, &options, input.raw(), false).unwrap();
        let host = report.host_ledger.as_ref().unwrap();
        assert_eq!(report.host_budget_bytes, expected << 30);
        assert_eq!(host.host_budget_bytes, report.host_budget_bytes);
        assert!(host.items.iter().all(|i| i.lifetime == ItemLifetime::PostReadyReserve));
        // This directly exercises the legacy ledger, not MiMo's Recipe route.
        for owner in ["staging/tables-and-sync", "scoring/full-logits"] {
            assert!(host.items.iter().any(|i| i.group == owner && i.bytes > 0), "{owner}");
        }
        assert!(host.host_budget_bytes + host.deferred_bytes + host.reserve_bytes <= host.total_bytes);
        assert_eq!(host.shortfall_bytes, 0);
        options.host_memory = Some((total << 30, 8 << 30));
        layout::charge_host(&mut report, &options, input.raw(), false).unwrap();
        assert!(!report.fits);
        assert!(report.host_ledger.as_ref().unwrap().shortfall_bytes > 0);
        assert!(report.hints.iter().any(|h| h.what.contains("coordinator host memory shortfall")));
        options.host_cache_bytes = Some(40 << 30);
        layout::charge_host(&mut report, &options, input.raw(), false).unwrap();
        assert_eq!(report.host_budget_bytes, 40 << 30); // Explicit quota bypasses both caps.
        options.host_cache_bytes = Some(0);
        layout::charge_host(&mut report, &options, input.raw(), false).unwrap();
        assert_eq!(report.host_budget_bytes, 0);
    }
}

#[test]
fn native_host_ledger_charges_six_spark_ranks_without_spark_device_entries() {
    use cuteafd_core::{ExpertGeometry, SparkEndpoint, SparkIngress, SparkRings};
    use cuteafd_core::memory_layout::{DeviceKind, DeviceLayout, MemoryLayout, ItemLifetime};
    let dir = snapshot(glm5_config(), &glm5_tensors(|name, n, k| fp8(name, n, k, None)));
    let input = crate::plan::open(dir.path()).unwrap();
    let mut report = input.plan(&sparks(6)).unwrap();
    assert_eq!(report.spark_ranks, 6);
    report.prefill_span_rows = Some(4096);
    report.prefill_transports = Some(3);
    report.memory_layout = Some(MemoryLayout { devices: vec![DeviceLayout {
        kind: DeviceKind::Rtx, index: 0, capacity_bytes: 96 << 30, worker_budget_bytes: 0, items: vec![], kv_tokens: 0,
    }], pool_tokens: 0, waste: vec![], notes: vec![] });
    let options = layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
        host_cache_bytes: Some(0), prefill_unit_rows: Some(4096), ..Default::default() };
    let spec = report.spec.as_ref().unwrap();
    let moe = spec.moe.as_ref().unwrap();
    let geometry = ExpertGeometry::from_wire_dims(spec.hidden as u32, moe.experts as u32,
        moe.top_k as u32, moe.intermediate as u32, spec.layers.len() as u32);
    let endpoint = SparkEndpoint { ring_depth: None, capacity: 4096, ingress: SparkIngress::Fp8K32, partial_reply_bytes: None };
    let (request, response) = endpoint.wire_bytes(geometry).unwrap();
    let rings = SparkRings { max_frame_bytes: (64 << 20).max(request).max(response),
        depth: 8, slot_bytes: 8 << 20, alignment: 4096 };
    // Two endpoints per rank (decode link + one prefill link) over six ranks.
    let expected = endpoint.ring_bytes(geometry, rings).unwrap() as u64 * 2 * 6;
    layout::charge_host(&mut report, &options, &input, true).unwrap();
    let host = report.host_ledger.as_ref().unwrap();
    let registered = host.items.iter().find(|i| i.group == "transport/rdma-rings").unwrap();
    assert_eq!(registered.bytes, expected);
    assert_eq!(registered.lifetime, ItemLifetime::PostReadyReserve);
    let intake = host.items.iter().find(|i| i.group == "spark-intake").unwrap();
    assert_eq!(intake.bytes, 4096 * geometry.hidden as u64 * 4 * 2 * 6);
    assert_eq!(host.shortfall_bytes, 0);
    report.spark_ranks = 0;
    layout::charge_host(&mut report, &options, &input, true).unwrap();
    assert!(!report.host_ledger.as_ref().unwrap().items.iter()
        .any(|i| matches!(i.group.as_str(), "transport/rdma-rings" | "spark-intake")));
}

#[test]
fn mimo_split_links_charge_decode_and_each_prefill_return_slot() {
    use cuteafd_loader_mimo_v2::{families::mimo_v2::admission, families::mimo_v2::MimoExpertInput, families::mimo_v2::MimoKvFormats, families::mimo_v2::MimoPrefillOutput};
    use cuteafd_core::{ExpertGeometry, SparkEndpoint, SparkIngress, SparkRings};
    let cfg = MimoV2Config::from_hf(&mimo_pro_config()).unwrap();
    let geometry = ExpertGeometry { hidden: cfg.hidden as u32, experts: cfg.experts as u32,
        topk: cfg.topk as u32, intermediate: cfg.moe_intermediate as u32, layers: cfg.layers as u32,
        activation: cuteafd_core::ExpertActivation::SiluUnclamped };
    // The decode endpoint, intake plane and egress slot follow the boot decode capacity (#438).
    for (capacity, decode_rows) in [(admission::MimoDecodeCapacity::M64, 64usize), (admission::MimoDecodeCapacity::M128, 128)] {
        for rows in [64usize, 2048, 4096] {
            for waves in [1usize, 2, 3] {
                for input in [MimoExpertInput::Fp8, MimoExpertInput::Bf16, MimoExpertInput::Bf16Decode] {
                    let host = admission::future_host_workspaces(&cfg, rows, waves, 2, 0, 4096, 6,
                        input, MimoKvFormats::default(), MimoPrefillOutput::LastRow, true, 0, 0, 20, 16384, capacity).unwrap();
                    let bytes = |name: &str| host.iter().find(|(n, _)| n == name).unwrap().1;
                    let ingress = match input { MimoExpertInput::Fp8 => SparkIngress::Fp8K32,
                        MimoExpertInput::Bf16 => SparkIngress::Bf16,
                        MimoExpertInput::Bf16Decode => SparkIngress::Fp8K32 };
                    // Prefill endpoints cover every verify row too (a 64-row unit under the m128 capacity).
                    let prefill_rows = rows.max(decode_rows);
                    let endpoint = SparkEndpoint { capacity: prefill_rows as u32, ingress, ring_depth: None, partial_reply_bytes: None };
                    let decode = SparkEndpoint { capacity: decode_rows as u32, ingress: if input.bf16(true) { SparkIngress::Bf16 }
                        else { SparkIngress::Fp8K32 }, ring_depth: Some(1), partial_reply_bytes: None };
                    assert_eq!(admission::spark_endpoints(rows, input, capacity).unwrap(), [decode, endpoint]);
                    let (request, response) = endpoint.wire_bytes(geometry).unwrap();
                    let rings = SparkRings { max_frame_bytes: (64 << 20).max(request).max(response),
                        depth: 8, slot_bytes: 8 << 20, alignment: 4096 };
                    assert_eq!(layout::spark_endpoints("mimo_v2", waves as u64), 2);
                    assert_eq!(bytes("mimo/transport/rdma-rings"), (endpoint.ring_bytes(geometry, rings).unwrap() + decode.ring_bytes(geometry, rings).unwrap()) as u64 * 6);
                    assert_eq!(bytes("mimo/transport/response-prefix"), (endpoint.response_prefix_bytes().unwrap() + decode.response_prefix_bytes().unwrap()) as u64 * 6);
                    let plane = prefill_rows as u64 * cfg.hidden as u64 * 2;
                    assert_eq!(bytes("mimo/spark-intake-upper-bound"), (plane * waves as u64 + decode_rows as u64 * cfg.hidden as u64 * 2) * 6);
                    assert_eq!(bytes("mimo/transport/egress"),
                        (geometry.compact_wire_bytes(prefill_rows as u32, input.bf16(false)).unwrap().0 * waves
                            + geometry.compact_wire_bytes(decode_rows as u32, input.bf16(true)).unwrap().0) as u64);
                    for format in [cuteafd_core::SparkReplyFormat::Bf16, cuteafd_core::SparkReplyFormat::Fp8,
                        cuteafd_core::SparkReplyFormat::Nvfp4] {
                        let device = admission::transport_reservations(&cfg, 2, 0, rows, waves, 6, format, capacity).unwrap();
                        let intake = device.iter().find(|item| item.name == "transport.spark_intake_planes").unwrap();
                        assert_eq!(intake.bytes, 6 * (
                            cuteafd_core::serving_capacity::spark_intake_allocation_bytes((waves * rows.max(decode_rows) * cfg.hidden * 2) as u64).unwrap()
                            + cuteafd_core::serving_capacity::spark_intake_allocation_bytes((decode_rows * cfg.hidden * 2) as u64).unwrap()));
                        let peer = admission::transport_reservations(&cfg, 2, 1, rows, waves, 6, format, capacity).unwrap();
                        assert!(!peer.iter().any(|item| item.name == "transport.spark_intake_planes"));
                    }
                }
            }
        }
    }
}

#[test]
fn host_prefill_waves_keep_unit_scratch_and_independent_return_slots() {
    use cuteafd_core::{SparkIngress, SparkRings};
    use cuteafd_loader_glm5::placement::families::glm5::admission::production_links;
    use cuteafd_loader_placement::{placement::planner::Location, placement::planner::PrefillShape, placement::SparkWaveStaging};
    let cfg = cuteafd_loader_glm5::families::glm5::GlmDsaConfig::from_hf(&glm5_config()).unwrap();
    let rings = SparkRings { max_frame_bytes: 128 << 20, depth: 8,
        slot_bytes: 8 << 20, alignment: 4096 };
    for ingress in [SparkIngress::Bf16, SparkIngress::Fp8K32] {
        for (rows, waves) in [(4096, 1), (4096, 2), (2752, 3), (2048, 4), (2048, 2)] {
            let (decode, prefill) = production_links(&cfg, 4, PrefillShape { rows, waves },
                ingress, rings, Default::default()).unwrap();
            for (link, rows, waves) in [(decode.unwrap(), 64, 1), (prefill.unwrap(), rows, waves)] {
                let geometry = link.geometry();
                assert_eq!((geometry.intake.rows, geometry.intake.waves), (rows, waves as usize));
                let expected_rings = geometry.endpoints.endpoint.ring_bytes(
                    geometry.endpoints.geometry, rings).unwrap() as u64 * 4;
                let expected_return = cuteafd_core::serving_capacity::spark_intake_allocation_bytes(
                    rows * waves * cfg.hidden as u64 * 2).unwrap();
                let expected_slot = geometry.endpoints.geometry.compact_wire_bytes(rows as u32,
                    ingress == SparkIngress::Bf16).unwrap().0 as u64;
                assert!(matches!(geometry.waves.staging, SparkWaveStaging::Registered { slot_bytes }
                    if slot_bytes == expected_slot));
                for candidate in link.candidates() {
                    let rings: u64 = candidate.owners.iter().filter(|a|
                        a.group == "Spark endpoint rings").map(|a| a.bytes).sum();
                    assert_eq!(rings, expected_rings);
                    let returns: Vec<_> = candidate.owners.iter().filter(|a|
                        a.location == Location::coordinator(0) && a.group == "Spark intake").collect();
                    assert_eq!(returns.len(), 4);
                    assert!(returns.iter().all(|a| a.bytes == expected_return));
                }
            }
        }
    }
}

#[test]
fn onboard_all_resolves_to_each_target_models_routed_layer_count() {
    use cuteafd_loader_placement::{placement::Onboard, placement::OnboardSetting};
    // Each fixture's checkpoint declares its routed-expert layer count; the
    // drafter's and MTP's own experts are not part of it. Plan and serve
    // resolve `all` against these same counts.
    let glm5 = snapshot(glm5_config(), &glm5_tensors(|name, n, k| fp8(name, n, k, None)));
    let glm5_routed = {
        let cfg = cuteafd_loader_glm5::families::glm5::GlmDsaConfig::from_hf(&glm5_config()).unwrap();
        let declared = cfg.layers - cfg.first_moe_layer;
        assert_eq!(declared, 1, "GLM 5.3 fixture: one layer follows first_k_dense_replace");
        assert_eq!(crate::read_expert_catalog(glm5.path()).unwrap().routed_experts().routed_layers(),
            declared, "GLM 5.3 serve resolves the same routed extent as the planner");
        declared
    };
    let flash_config = glm5_flash_config(3);
    let flash = snapshot(flash_config.clone(), &glm5_flash_tensors(&flash_config));
    let flash_routed = crate::read_expert_catalog(flash.path()).unwrap().routed_experts().routed_layers();
    assert_eq!(flash_routed, 2, "GLM Flash fixture: three layers, the first dense");
    let mimo_config = mimo_flash_config();
    let mimo = snapshot(mimo_config.clone(), &mimo_flash_tensors());
    let mimo_routed = cuteafd_loader_mimo_v2::families::mimo_v2::MimoV2Config::from_hf(&mimo_config).unwrap()
        .dense.iter().filter(|dense| !**dense).count();
    assert_eq!(mimo_routed, 1, "MiMo fixture: moe_layer_freq marks one routed layer");
    let v41 = strict_v41_snapshot(false);
    let v41_routed = crate::read_expert_catalog(v41.path()).unwrap().routed_experts().routed_layers();
    assert_eq!(v41_routed, 40, "V4.1 fixture: every layer is routed");
    for (family, dir, routed) in [
        ("glm5", glm5, glm5_routed),
        ("glm5_flash", flash, flash_routed),
        ("mimo_v2", mimo, mimo_routed),
        ("deepseek_v41", v41, v41_routed),
    ] {
        assert_eq!(OnboardSetting::All.resolve(routed), Onboard::Layers(routed), "{family}");
        let planned = |onboard: OnboardSetting| {
            let mut options = wave_plan_options(dir.path(), 2);
            options.layout.as_mut().unwrap().onboard = Some(onboard);
            match plan(dir.path(), &options) {
                Ok(report) => Ok((report.onboard_layers, report.memory_layout, report.placement, report.fits)),
                Err(error) => Err(error.to_string()),
            }
        };
        assert_eq!(planned(OnboardSetting::All), planned(OnboardSetting::Layers(routed)),
            "{family}: `all` must plan identically to {routed} routed-expert layers");
    }
}

fn qwen4_matrix_snapshot() -> (tempfile::TempDir, std::path::PathBuf) {
    let config = qwen4_config(4);
    let mut tensors = qwen4_coordinator(&config, false);
    let (experts, storage) = qwen4_exl3(4, 4);
    tensors.extend(experts);
    let dir = snapshot(config, &tensors);
    write_quantize_config(dir.path(), &storage);
    let manifest = write_qwen4_exl3_capacities(dir.path(), "45");
    for (rank, width) in [384, 256].into_iter().enumerate() {
        for capacity in cuteafd_loader_placement::placement::inventory::exl3_capacities(4096) {
            let path = dir.path().join(format!("lib/exl3/exl3-qwen4-k45/rtx-tp2-rank{rank}/m{capacity}"));
            std::fs::create_dir_all(&path).unwrap();
            std::fs::write(path.join("v41_exl3.json"), serde_json::to_vec(&json!({
                "hidden": 2560, "intermediate": width, "experts": 512, "top_k": 10,
                "capacity": capacity, "output_dtype": "fp32", "tile": [64, 128, 64, 128],
                "trellis_lut": {"bytes": 32}, "buffers": {
                    "scratch": {"allocation": "scratch", "dtype": "f16", "bytes": capacity * width,
                        "zero_on_create": false}}
            })).unwrap()).unwrap();
        }
    }
    (dir, manifest)
}

fn write_mistral_large4_matrix_manifest(root: &Path) -> std::path::PathBuf {
    let checkpoint = Checkpoint::open(root).unwrap();
    let cfg = cuteafd_loader_glm5::families::glm5::GlmDsaConfig::from_hf(&checkpoint.config).unwrap();
    let core = cuteafd_loader_glm5::families::glm5::core::CoreInventory::from_checkpoint(&cfg, &checkpoint).unwrap();
    let manifest = root.join("PROGRAMS.json");
    let mut programs = testing::glm_k6_programs(&cfg, &core).unwrap();
    let entries = programs["programs"].as_array_mut().unwrap();
    let mut context: Vec<String> = cuteafd_loader_glm5::placement::families::glm5::context_program_list(&cfg)
        .split(", ").map(|name| name.replace("_s*_", "_s2_")).collect();
    context.extend(cuteafd_loader_glm5::families::glm5::core::ml4_split_programs(&cfg, true).unwrap());
    for name in context {
        if !entries.iter().any(|entry| entry["name"] == name) {
            entries.push(json!({"name": name, "scratch_bytes_at_capacity": {"scratch": 256}}));
        }
    }
    std::fs::write(&manifest, programs.to_string()).unwrap();
    manifest
}

#[test]
fn cpu_limit_ignores_waiting_and_catches_real_work() {
    use std::time::Duration;
    let spin = |time: Duration| {
        let cpu = || cuteafd_ffi::thread_cpu_seconds().unwrap();
        let end = cpu() + time.as_secs_f64();
        while cpu() < end { std::hint::spin_loop(); }
    };
    let (limit, work) = (Duration::from_millis(200), Duration::from_millis(400));
    // This thread only waits, first asleep and then for work on another thread.
    let real = std::time::Instant::now();
    within_cpu_limit(limit, "asleep", || std::thread::sleep(work));
    within_cpu_limit(limit, "waiting for another thread", || std::thread::spawn(move || spin(work)).join().unwrap());
    assert!(real.elapsed() > limit * 2, "both waits must take longer than the limit");
    // The same work on this thread is over the limit.
    let error = std::panic::catch_unwind(|| within_cpu_limit(limit, "working", || spin(work))).unwrap_err();
    assert!(error.downcast_ref::<String>().unwrap().starts_with("working: used "));
}

#[test]
fn budgeted_plan_input_enforces_thread_cpu_time() {
    let dir = snapshot(mimo_flash_config(), &mimo_flash_tensors());
    let input = BudgetedPlanInput::open(dir.path()).unwrap();
    let options = PlanOptions::default();
    // A 1ns CPU budget must fail on real work (proving nonzero thread CPU time is charged).
    let error = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = input.plan_with_cpu_limit(&options, std::time::Duration::from_nanos(1));
    })).unwrap_err();
    assert!(error.downcast_ref::<String>().unwrap().contains("full plan exceeded 1ns CPU time"));
    // The normal full-plan CPU budget succeeds on the same input.
    assert!(input.plan(&options).is_ok());
}

fn check_concurrency_plan_cell(
    input: &PlanInput,
    family: &str,
    label: &str,
    gpus: usize,
    ranks: usize,
    c: u64,
    options: &PlanOptions,
) -> PlanReport {
    let mut options = options.clone();
    if let Some(layout) = &mut options.layout {
        let manifest = input.checkpoint().snapshot.join("share/PROGRAMS.json");
        if layout.workspace_manifest.is_none() && manifest.is_file() { layout.workspace_manifest = Some(manifest); }
    }
    let report = within_cpu_limit(PLAN_CPU_LIMIT, &format!("{label} C{c} GPUs={gpus} Sparks={ranks}"),
        || input.plan(&options)).unwrap();
    assert_eq!(report.family.as_deref(), Some(family));
    if let Err(error) = cuteafd_core::concurrency::validate(family, c) {
        assert!(!report.fits && !report.placement_supported && !report.executable(),
            "{label} C{c} GPUs={gpus} Sparks={ranks}: {}", render(&report));
        assert!(report.hints.iter().any(|hint| hint.what.contains(&error.to_string())),
            "{label} C{c} GPUs={gpus} Sparks={ranks}: {}", render(&report));
    } else {
        let cache = report.cache_requirements.as_ref().unwrap_or_else(|| panic!(
            "{label} C{c} GPUs={gpus} Sparks={ranks}: missing cache requirements: {}", render(&report)));
        assert_eq!(u64::from(cache.concurrency), c);
        assert_eq!(u64::from(cache.state_slots), cuteafd_core::concurrency::state_slots(c));
        let status = report.runtime.expect("planned shape must report its runtime qualification");
        if status == family::RuntimeStatus::Planned && !report.native_serving_admitted {
            assert!(!report.wip_launchable() && !report.executable(),
                "{label} C{c} GPUs={gpus} Sparks={ranks}: {}", render(&report));
            if report.sizing_admitted {
                assert!(report.fits && report.placement_supported && report.solver_placement.is_some(),
                    "{label} C{c} GPUs={gpus} Sparks={ranks}: {}", render(&report));
            } else {
                assert!(!report.fits && !report.placement_supported,
                    "{label} C{c} GPUs={gpus} Sparks={ranks}: {}", render(&report));
                assert!(report.hints.iter().any(|hint|
                    hint.what == "planned family has no executable serving admission in this build"),
                    "{label} C{c} GPUs={gpus} Sparks={ranks}: {}", render(&report));
            }
        } else {
            assert!(report.fits && report.placement_supported,
                "{label} C{c} GPUs={gpus} Sparks={ranks}: {}", render(&report));
        }
        if family == "minimax_m3" {
            assert!(report.phase_ledger.is_some() && report.solver_placement.is_some(),
                "{label} C{c} GPUs={gpus} Sparks={ranks}: missing solved admission: {}", render(&report));
        }
        assert_eq!(report.executable(), status == family::RuntimeStatus::Serving,
            "{label} C{c} GPUs={gpus} Sparks={ranks}: {}", render(&report));
    }
    report
}

#[test]
fn release_matrix_current_cells_have_measured_shape_reports() {
    let matrix: Value = serde_json::from_str(include_str!("../../../../../benchmarks/current-matrix.json")).unwrap();
    let root = cuteafd_core::paths::crate_manifest_dir("cuteafd-loader").join("../../..");
    for cell in matrix["cells"].as_array().unwrap() {
        for column in ["5090", "1rtx", "2rtx"] {
            if cell[column]["status"] != "current" { continue; }
            let path = cell[column]["report"].as_str().expect("current cell must pin its shape report");
            let report: Value = serde_json::from_slice(&std::fs::read(root.join(path).join("report.json"))
                .unwrap_or_else(|error| panic!("{path}: {error}"))).unwrap();
            assert_eq!(report["server"]["family"], cell["family"], "{path}");
            let gpus = report["server"]["hardware"]["gpus"].as_array().expect("measured GPU inventory");
            let used = gpus.iter().filter(|gpu| gpu["used"] == true).count();
            assert_eq!(used, if column == "2rtx" { 2 } else { 1 }, "{path}: card shape");
            assert!(report["baseline"].is_object(), "{path}: current shape needs a measured basic card");
            assert!(matches!(report["profile"].as_str(), Some("smoke" | "share")), "{path}");
        }
    }
}

#[test]
fn boot_concurrency_full_plan_matrix() {
    const ALL_CONCURRENCIES: &[u64] = &[16, 17];
    struct Case {
        family: &'static str,
        label: &'static str,
        dir: tempfile::TempDir,
        topologies: &'static [(usize, usize)],
        concurrencies: &'static [u64],
        manifest: Option<std::path::PathBuf>,
        base_options: Option<PlanOptions>,
    }
    type Builder = Box<dyn FnOnce() -> Case + Send>;
    let builders: Vec<Builder> = vec![
        Box::new(|| {
            let dir = tempfile::tempdir().unwrap();
            cuteafd_loader_muse_glimmer::families::muse_glimmer::testing::fixture(dir.path()).unwrap();
            Case { family: "muse_glimmer", label: "muse_glimmer", dir, topologies: &[(1, 0)],
                concurrencies: &[16, 64, 128], manifest: None,
                base_options: Some(cuteafd_loader_plan::plan::testing::SimCluster::zero_spark(1).plan_options()) }
        }),
        Box::new(|| {
            let (dir, manifest) = cuteafd_loader_minimax_m3::plan::families::minimax::tests::concurrency_matrix_snapshot();
            let mut options = wave_plan_options(dir.path(), 4);
            options.attention_placement = None;
            options.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
            Case { family: "minimax_m3", label: "minimax_m3", dir,
                // This tiny fixture supports 2..4 Sparks; the release model
                // supports 3..8. Six/eight only passed while Planned hid the
                // executable range check. Keep admitted boot-C coverage here.
                topologies: &[(1, 2), (2, 2), (1, 4), (2, 4)],
                concurrencies: ALL_CONCURRENCIES, manifest: Some(manifest), base_options: Some(options) }
        }),
        Box::new(|| {
            let dir = tempfile::tempdir().unwrap();
            write_kimi_snapshot(dir.path(), true);
            let manifest = write_kimi_installed_inventory(dir.path(), false);
            Case { family: "kimi_k3", label: "kimi_k3", dir, topologies: &[(2, 6)], concurrencies: ALL_CONCURRENCIES, manifest: Some(manifest), base_options: None }
        }),
        Box::new(|| {
            let dir = cuteafd_loader_step5::plan::families::step5::tests::snapshot("fp8");
            let manifest = testing::step5_native_manifest(dir.path());
            Case { family: "step5", label: "step5_fp8", dir, topologies: &[(2, 6)], concurrencies: ALL_CONCURRENCIES, manifest: Some(manifest), base_options: None }
        }),
        Box::new(|| {
            let dir = cuteafd_loader_step5::plan::families::step5::tests::exl3_snapshot();
            let manifest = testing::step5_native_manifest(dir.path());
            testing::install_step5_exl3_rtx_package(&manifest);
            Case { family: "step5", label: "step5_exl3", dir, topologies: &[(1, 4), (2, 6)], concurrencies: ALL_CONCURRENCIES, manifest: Some(manifest), base_options: None }
        }),
        Box::new(|| {
            Case { family: "deepseek_v41", label: "deepseek_v41", dir: strict_v41_snapshot(false), topologies: &[(1, 3), (2, 6)], concurrencies: ALL_CONCURRENCIES, manifest: None, base_options: None }
        }),
        Box::new(|| {
            // Supported concurrencies C=1..64 are covered in `boot_concurrency_full_plan_matrix_muse_spark`.
            let dir = tempfile::tempdir().unwrap();
            write_muse_spark_snapshot(dir.path(), &(0..62).collect::<Vec<_>>());
            let manifest = write_muse_exl3_capacities(dir.path());
            Case { family: "muse_spark", label: "muse_spark", dir, topologies: &[(1, 4), (2, 4)], concurrencies: &[128], manifest: Some(manifest), base_options: None }
        }),
        Box::new(|| {
            let dir = tempfile::tempdir().unwrap();
            write_ergo_mxfp4_snapshot(dir.path());
            let manifest = write_ergo_installed_inventory(dir.path());
            Case { family: "ergo", label: "ergo_mxfp4", dir, topologies: &[(2, 4)], concurrencies: ALL_CONCURRENCIES, manifest: Some(manifest), base_options: None }
        }),
        Box::new(|| {
            let dir = tempfile::tempdir().unwrap();
            write_ergo_mc_snapshot(dir.path());
            let manifest = write_ergo_installed_inventory(dir.path());
            Case { family: "ergo", label: "ergo_exl3_mc", dir, topologies: &[(2, 4)], concurrencies: ALL_CONCURRENCIES, manifest: Some(manifest), base_options: None }
        }),
        Box::new(|| {
            let dir = tempfile::tempdir().unwrap();
            write_mistral_large4_snapshot(dir.path(), None, true);
            let manifest = write_mistral_large4_matrix_manifest(dir.path());
            Case { family: "mistral_large4", label: "mistral_large4", dir, topologies: &[(1, 6), (2, 6)], concurrencies: ALL_CONCURRENCIES, manifest: Some(manifest), base_options: None }
        }),
        Box::new(|| {
            let (dir, manifest) = qwen4_matrix_snapshot();
            Case { family: "qwen4", label: "qwen4", dir, topologies: &[(1, 0), (2, 0), (1, 4), (2, 4)], concurrencies: ALL_CONCURRENCIES, manifest: Some(manifest), base_options: None }
        }),
        Box::new(|| {
            let dir = snapshot(glm5_config(), &glm5_tensors(|name, n, k| fp8(name, n, k, None)));
            Case { family: "glm5", label: "glm5", dir, topologies: &[(1, 4), (2, 4)], concurrencies: ALL_CONCURRENCIES, manifest: None, base_options: None }
        }),
        Box::new(|| {
            let flash = glm5_flash_config(2);
            let dir = snapshot(flash.clone(), &glm5_flash_tensors(&flash));
            Case { family: "glm5_flash", label: "glm5_flash", dir, topologies: &[(1, 4), (2, 4)], concurrencies: ALL_CONCURRENCIES, manifest: None, base_options: None }
        }),
        Box::new(|| {
            // All its layouts and packages are covered in `boot_concurrency_full_plan_matrix_glm54`.
            let dir = tempfile::tempdir().unwrap();
            let options = glm54_plan_options(dir.path(), |_| "fq4");
            Case { family: "glm54", label: "glm54", dir, topologies: &[(1, 4)], concurrencies: ALL_CONCURRENCIES, manifest: None, base_options: Some(options) }
        }),
        Box::new(|| {
            Case { family: "deepseek_v4", label: "deepseek_v4", dir: v4_snapshot(), topologies: &[(1, 4), (2, 4)], concurrencies: ALL_CONCURRENCIES, manifest: None, base_options: None }
        }),
        Box::new(|| {
            let dir = snapshot(mimo_flash_config(), &mimo_flash_tensors());
            Case { family: "mimo_v2", label: "mimo_v2", dir, topologies: &[(1, 4), (2, 4)], concurrencies: ALL_CONCURRENCIES, manifest: None, base_options: None }
        }),
        Box::new(|| {
            let (dir, options, _, _) = cuteafd_loader_qwen3_5::families::qwen3_5::tests::native_planner_fixture();
            Case { family: "qwen3_5", label: "qwen3_5", dir, topologies: &[(1, 0)], concurrencies: ALL_CONCURRENCIES, manifest: None, base_options: Some(options) }
        }),
        Box::new(|| {
            let (dir, manifest) = cuteafd_loader_hy4::plan::families::hy4_flash::tests::concurrency_matrix_snapshot();
            let mut options = wave_plan_options(dir.path(), 0);
            options.attention_placement = None;
            Case { family: "hy4_flash", label: "hy4_flash", dir, topologies: &[(2, 0), (1, 2)], concurrencies: ALL_CONCURRENCIES, manifest: Some(manifest), base_options: Some(options) }
        }),
        Box::new(|| {
            let (dir, manifest) = cuteafd_loader_hy4::plan::families::hy4::tests::concurrency_matrix_snapshot();
            let mut options = wave_plan_options(dir.path(), 4);
            options.attention_placement = None;
            Case { family: "hy4", label: "hy4", dir, topologies: &[(1, 4), (2, 6)], concurrencies: ALL_CONCURRENCIES, manifest: Some(manifest), base_options: Some(options) }
        }),
        Box::new(|| {
            let (dir, manifest) = cuteafd_loader_ernie55_flash::plan::families::ernie55_flash::tests::concurrency_matrix_snapshot();
            let mut options = wave_plan_options(dir.path(), 0);
            options.attention_placement = None;
            options.draft_ownership = Some(spec::DraftOwnership::None);
            let layout = options.layout.as_mut().unwrap();
            layout.native_mtp_layers = 0;
            layout.decode_graphs = false;
            layout.prefix_slots = None;
            Case { family: "ernie55_flash", label: "ernie55_flash", dir, topologies: &[(2, 0), (1, 2)], concurrencies: ALL_CONCURRENCIES, manifest: Some(manifest), base_options: Some(options) }
        }),
        Box::new(|| {
            let dir = tempfile::tempdir().unwrap();
            let options = ling33_plan_options(
                dir.path(),
                testing::ling33_dense_code_4bpw,
                testing::ling33_expert_code_4bpw,
            );
            Case { family: "ling33", label: "ling33", dir, topologies: &[(1, 2)], concurrencies: ALL_CONCURRENCIES, manifest: None, base_options: Some(options) }
        }),
        Box::new(|| {
            let (dir, options) = cuteafd_loader_nemochonk::plan::families::nemochonk::tests::concurrency_matrix_case();
            Case { family: "nemochonk", label: "nemochonk", dir, topologies: &[(1, 0)], concurrencies: ALL_CONCURRENCIES, manifest: None, base_options: Some(options) }
        }),
    ];

    let queue = std::sync::Mutex::new(builders.into_iter());
    let seen = std::sync::Mutex::new(std::collections::BTreeSet::new());
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                loop {
                    let Some(build) = ({
                        let mut guard = queue.lock().unwrap();
                        guard.next()
                    }) else {
                        break;
                    };
                    let case = build();
                    let family = case.family;
                    seen.lock().unwrap().insert(family);
                    let input = within_cpu_limit(PLAN_CPU_LIMIT, &format!("{} open", case.label),
                        || crate::plan::open(case.dir.path())).unwrap();
                    // GLM-5.4 and Ling-3.3-flash have FITQ 2.0 packages only, which this catalog does not describe.
                    if !matches!(family, "qwen3_5" | "nemochonk" | "muse_glimmer" | "glm54" | "ling33") {
                        input.expert_catalog().unwrap();
                    }
                    for &(gpus, ranks) in case.topologies.iter().take(1) {
                        for &c in case.concurrencies {
                            let mut options = case.base_options.clone()
                                .unwrap_or_else(|| wave_plan_options(case.dir.path(), ranks));
                            options.placement = ExpertPlacement::from_spark_ranks(ranks);
                            if family == "kimi_k3" { options.vision = MediaMode::Off; }
                            if matches!(family, "qwen4" | "minimax_m3") && gpus == 2 {
                                // MiniMax's reduced four-layer fixture exercises explicit split-wire
                                // costs; release-geometry auto Heads has its own runtime parity oracle.
                                options.attention_placement = Some(AttentionPlacement::Layers);
                            }
                            if family == "step5" {
                                options.draft_ownership = Some(spec::DraftOwnership::None);
                            }
                            let layout = options.layout.as_mut().unwrap();
                            layout.state_slots = None;
                            layout.rtx_bytes = vec![96 << 30; gpus];
                            layout.concurrency = c;
                            if let Some(manifest) = &case.manifest {
                                layout.workspace_manifest = Some(manifest.clone());
                            }
                            if family == "deepseek_v41" {
                                layout.workspace_manifest = v41_workspace(case.dir.path());
                                layout.native_mtp_layers = 3;
                                layout.pool_tokens = Some(262_144);
                            } else if family == "kimi_k3" {
                                layout.context_tokens = 262_144;
                                layout.pool_tokens = Some(262_144);
                            } else if family == "step5" {
                                layout.context_tokens = 262_144;
                                layout.pool_tokens = Some(262_144);
                                layout.prefix_slots = None;
                            }
                            if family == "minimax_m3" && gpus == 2
                                && cuteafd_core::concurrency::validate(family, c).is_ok() {
                                use cuteafd_loader_minimax_m3::families::minimax_m3::execution::WirePrecision;
                                assert_eq!(options.layout.as_ref().unwrap().minimax_split_wire,
                                    Some(WirePrecision::F32));
                                let default = check_concurrency_plan_cell(&input, family, case.label,
                                    gpus, ranks, c, &options);
                                assert!(default.solver_placement.is_some() && default.phase_ledger.is_some(),
                                    "{}", render(&default));
                                let mut charged = Vec::new();
                                for wire in [WirePrecision::Bf16, WirePrecision::F32] {
                                    options.layout.as_mut().unwrap().minimax_split_wire = Some(wire);
                                    let report = check_concurrency_plan_cell(&input, family, case.label, gpus, ranks, c, &options);
                                    let rows = c + report.prefill_unit_rows.unwrap() * report.prefill_waves.unwrap();
                                    let bytes = report.memory_layout.as_ref().unwrap().devices.iter()
                                        .filter(|device| device.kind == cuteafd_core::memory_layout::DeviceKind::Rtx)
                                        .map(|device| device.items.iter().filter(|item| item.group == "MiniMax native MSA")
                                            .map(|item| item.bytes).sum::<u64>()).collect::<Vec<_>>();
                                    assert_eq!(bytes.len(), 2);
                                    charged.push((rows, bytes));
                                }
                                assert_eq!(charged[0].0, charged[1].0);
                                // Only two hidden-width wire planes change by two bytes per element.
                                for (f32, bf16) in charged[1].1.iter().zip(&charged[0].1) {
                                    assert_eq!(f32 - bf16, charged[0].0 * 6144 * 2 * 2);
                                }
                            } else {
                                check_concurrency_plan_cell(&input, family, case.label, gpus, ranks, c, &options);
                            }
                        }
                    }
                }
            });
        }
    });
    let mut seen = seen.into_inner().unwrap();
    // Qwen4 MoE declares a boot concurrency contract and cache geometry, but has
    // no stock ProgramKit or qualified serving admission. Exercise the real
    // planned report at the same matrix concurrencies (plus its invalid upper
    // bound) without manufacturing a complete owner inventory or launchable fit.
    assert_kitless_qwen4_moe_concurrency_matrix();
    seen.insert("qwen4_moe");
    for family in ["deepseek_v41", "deepseek_v4", "glm5", "glm5_flash", "glm54", "mimo_v2",
        "qwen4", "qwen4_moe", "qwen3_5", "kimi_k3", "step5", "muse_spark", "ergo", "mistral_large4", "minimax_m3",
        "ernie55_flash", "ling33", "nemochonk"] {
        assert!(seen.contains(family), "missing concurrency family {family}");
    }
    for entry in family_registry::registry() {
        let id = entry.id();
        if cuteafd_core::concurrency::validate(id, 0).unwrap_err().cause != "boot-time concurrency" {
            assert!(seen.contains(id), "missing declared concurrency family {id}");
        }
    }
}

/// Writes a header-only GLM-5.4 package with experts in `code` into `dir`, and returns the default options of a launch.
fn glm54_plan_options(dir: &Path, code: fn(usize) -> &'static str) -> PlanOptions {
    let inputs = testing::write_glm54_planner_inputs(dir, code);
    PlanOptions { layout: Some(layout::LayoutOptions {
        host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
        workspace_manifest: Some(inputs.programs), glm5_drafter_snapshot: Some(inputs.drafter), ..Default::default()
    }), ..Default::default() }
}

/// Writes a header-only stock FITQ 2.0 Ling-3.3-flash package into `dir`, and returns default launch options.
fn ling33_plan_options(
    dir: &Path,
    dense_code: fn(&str) -> &'static str,
    expert_code: fn(usize) -> &'static str,
) -> PlanOptions {
    let programs = testing::write_ling33_planner_inputs(dir, dense_code, expert_code);
    PlanOptions {
        layout: Some(layout::LayoutOptions {
            host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            workspace_manifest: Some(programs),
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// Both packages on every layout, at the default and the largest concurrency and one above it.
#[test]
fn boot_concurrency_full_plan_matrix_glm54() {
    let packages = [("fq4", (|_| "fq4") as fn(usize) -> &'static str), ("fq3", |_| "fq3")].map(|(label, code)| {
        let dir = tempfile::tempdir().unwrap();
        let options = glm54_plan_options(dir.path(), code);
        (label, dir, options)
    });
    std::thread::scope(|scope| {
        for (label, dir, base) in &packages {
            for gpus in [1, 2] {
                scope.spawn(move || {
                    let input = crate::plan::open(dir.path()).unwrap();
                    // The experts' programs as a build for the Sparks installs them.
                    let installed = tempfile::tempdir().unwrap();
                    let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(dir.path(),
                        cuteafd_loader_placement::plan::checkpoint::CoreView::Original).unwrap();
                    let routed = cuteafd_loader_glm54::families::glm54::catalog::Catalog::open(&view).unwrap().routed_programs(&view).unwrap();
                    cuteafd_loader_glm54::families::glm54::testing::write_programs(installed.path(), routed, &[], &[2, 4]);
                    for ranks in [2, 4] {
                        let mut options = PlanOptions { placement: ExpertPlacement::from_spark_ranks(ranks), ..base.clone() };
                        options.layout.as_mut().unwrap().rtx_bytes =
                            vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus];
                        if (*label, gpus, ranks) == ("fq4", 1, 2) {
                            let report = input.plan(&options).unwrap();
                            assert!(!report.fits && report.hints.iter().any(|hint| hint.what.contains("spark0 lacks")), "{}", render(&report));
                            continue;
                        }
                        for c in [options.layout.as_ref().unwrap().resolved_concurrency("glm54"), 64, 65] {
                            options.layout.as_mut().unwrap().concurrency = c;
                            let report = check_concurrency_plan_cell(&input, "glm54", label, gpus, ranks, c, &options);
                            if c == 65 { continue; }
                            assert_eq!(report.decode_rows, 64);
                            let pool = report.solver_placement.as_ref().unwrap().pool_tokens;
                            assert!(pool >= 262_144, "{label} C{c} GPUs={gpus} Sparks={ranks}: {pool}");
                            // What the launcher looks for on every Spark before a start is there.
                            let options = deployment::DeploymentOptions { rtx_gpus: gpus, ..Default::default() };
                            let deployment = deployment::DeploymentSpec::from_report(&report, &options).unwrap();
                            let packages = &deployment.artifact_requirements.spark_packages;
                            let wanted = packages.iter().flat_map(|(package, layouts)| {
                                let package = installed.path().join(package);
                                layouts.iter().map(move |layout| package.join(layout).join("v41_exl3.json"))
                            }).collect::<Vec<_>>();
                            use cuteafd_loader_placement::plan::fitq_decode::ROUTED_CAPACITIES;
                            let expected = (0..ranks).flat_map(|rank| {
                                ROUTED_CAPACITIES.map(move |cap| format!("tp{ranks}-rank{rank}/m{cap}-a8-decode"))
                            }).collect::<Vec<_>>();
                            assert_eq!(packages.len(), 1, "{packages:?}");
                            assert_eq!(packages.values().next().unwrap(), &expected);
                            assert!(wanted.iter().all(|path| path.is_file()), "{packages:?}");
                        }
                    }
                });
            }
        }
    });
}

fn qwen4_moe_snapshot() -> tempfile::TempDir {
    let mut config: Value = serde_json::from_str(
        include_str!("../../tests/fixtures/qwen4_moe_text_config.json")).unwrap();
    let excerpt: Value = serde_json::from_str(
        include_str!("../../tests/fixtures/qwen4_moe_fp8_first_expert.json")).unwrap();
    config["vision_config"] = excerpt["vision_config"].clone();
    config["quantization_config"] = excerpt["quantization_config"].clone();
    // Reuse the six actual official first-expert headers and the repo's
    // header-only fixture generator; never an invented full checkpoint/kit.
    let tensors = excerpt["headers"].as_array().unwrap().iter()
        .filter(|header| header[0].as_str().unwrap().contains(".layers.0.mlp.experts.0."))
        .map(|header| {
            let dtype = match header[1].as_str().unwrap() {
                "F8_E4M3" => "F8_E4M3", "F32" => "F32", other => panic!("unexpected header dtype {other}"),
            };
            let shape = header[2].as_array().unwrap().iter()
                .map(|d| usize::try_from(d.as_u64().unwrap()).unwrap()).collect::<Vec<_>>();
            t(header[0].as_str().unwrap(), dtype, &shape)
        }).collect::<Vec<_>>();
    assert_eq!(tensors.len(), 6);
    snapshot(config, &tensors)
}

fn qwen4_moe_options(dir: &Path, rtx_gpus: usize, attention_placement: Option<AttentionPlacement>,
    concurrency: u64) -> PlanOptions {
    let mut options = wave_plan_options(dir, 0);
    options.vision = MediaMode::Off;
    options.audio = MediaMode::Off;
    options.attention_placement = attention_placement;
    options.draft_ownership = Some(spec::DraftOwnership::None);
    let layout = options.layout.as_mut().unwrap();
    layout.rtx_bytes = vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; rtx_gpus];
    layout.head_split = rtx_gpus == 2;
    layout.native_mtp_layers = 0;
    layout.concurrency = concurrency;
    layout.state_slots = None;
    layout.prefill_rows = 128;
    options
}

fn assert_kitless_qwen4_moe_concurrency_matrix() {
    let dir = qwen4_moe_snapshot();
    let input = crate::plan::open(dir.path()).unwrap();
    for c in [16, 17, 64, 65] {
        let options = qwen4_moe_options(dir.path(), 1, None, c);
        let report = within_cpu_limit(PLAN_CPU_LIMIT, &format!("qwen4_moe C{c}"),
            || input.plan(&options)).unwrap();
        assert_eq!(report.family.as_deref(), Some("qwen4_moe"));
        assert_eq!(report.runtime, Some(family::RuntimeStatus::Serving));
        assert!(!report.native_serving_admitted && !report.sizing_admitted);
        assert!(!report.fits && !report.placement_supported && !report.executable() && !report.wip_launchable());
        match cuteafd_core::concurrency::validate("qwen4_moe", c) {
            Ok(()) => {
                assert_eq!(report.attention_placement, AttentionPlacement::Layers);
                assert!(report.config_error.is_none());
                assert!(report.hints.iter().any(|hint| hint.what.contains("sealed qwen4moe program kit")));
                let cache = report.cache_requirements.as_ref().unwrap_or_else(|| panic!(
                    "qwen4_moe C{c}: expected declared cache requirements: {}", render(&report)));
                assert_eq!(u64::from(cache.concurrency), c);
                assert_eq!(u64::from(cache.state_slots), cuteafd_core::concurrency::state_slots(c));
                assert_eq!(cache.target_only_layouts.len(), 2);
                assert!(cache.unavailable_layouts.is_empty());
            }
            Err(error) => assert!(report.hints.iter().any(|hint| hint.what.contains(&error.to_string())),
                "{}", render(&report)),
        }
    }
}

#[test]
fn qwen4_moe_2rtx_plan_passes_executor_check_and_names_the_missing_kit() {
    let dir = qwen4_moe_snapshot();
    let input = crate::plan::open(dir.path()).unwrap();
    // 2-RTX auto and explicit layers pass the generic executor gate; without the sealed kit the
    // plan is refused and names it.
    for requested in [None, Some(AttentionPlacement::Layers)] {
        let options = qwen4_moe_options(dir.path(), 2, requested, 16);
        let report = within_cpu_limit(PLAN_CPU_LIMIT, &format!("qwen4_moe 2-RTX {requested:?}"),
            || input.plan(&options)).unwrap();
        assert_eq!(report.family.as_deref(), Some("qwen4_moe"));
        assert_eq!(report.runtime, Some(family::RuntimeStatus::Serving));
        assert_eq!(report.attention_placement, AttentionPlacement::Layers);
        assert!(report.config_error.is_none(), "{:?}", report.config_error);
        assert!(!report.native_serving_admitted && !report.sizing_admitted);
        assert!(!report.fits && !report.placement_supported && !report.executable() && !report.wip_launchable());
        assert!(report.hints.iter().any(|hint| hint.what.contains("sealed qwen4moe program kit")));
        assert_eq!(report.cache_requirements.as_ref().unwrap().target_only_layouts.len(), 2);
    }
    let ctx_options = qwen4_moe_options(dir.path(), 2, Some(AttentionPlacement::Context), 16);
    let ctx_report = within_cpu_limit(PLAN_CPU_LIMIT, "qwen4_moe 2-RTX context",
        || input.plan(&ctx_options)).unwrap();
    assert!(ctx_report.config_error.is_some());
    assert!(!ctx_report.fits && !ctx_report.placement_supported && !ctx_report.executable());
    let heads_options = qwen4_moe_options(dir.path(), 2, Some(AttentionPlacement::Heads), 16);
    let heads_report = within_cpu_limit(PLAN_CPU_LIMIT, "qwen4_moe 2-RTX heads",
        || input.plan(&heads_options)).unwrap();
    assert!(!heads_report.fits && !heads_report.placement_supported && !heads_report.executable());
}

fn assert_pool_max_growth(input: &BudgetedPlanInput, options: &PlanOptions) {
    use cuteafd_core::memory_policy::MemoryPolicy;
    let default = MemoryPolicy::default().scoped(|| input.plan(options)).unwrap();
    assert!(default.fits && default.placement_supported, "{}", render(&default));
    let target = default.phase_ledger.as_ref().unwrap().pool_policy.unwrap().target();
    let capped = MemoryPolicy { kv_max: Some(target), ..Default::default() }
        .scoped(|| input.plan(options)).unwrap();
    assert_eq!(default.onboard_layers, capped.onboard_layers,
        "unbounded default must preserve target-sized onboarding");
    assert_eq!(default.prefill_unit_rows, capped.prefill_unit_rows);
    assert_eq!(default.prefill_waves, capped.prefill_waves);
    let grown = MemoryPolicy { kv_max: Some(100_000_000), ..Default::default() }
        .scoped(|| input.plan(options)).unwrap();
    assert!(grown.fits && grown.placement_supported, "{}", render(&grown));
    assert_eq!(grown.onboard_layers, capped.onboard_layers, "KV growth must not displace onboarding");
    assert_eq!(grown.prefill_unit_rows, capped.prefill_unit_rows);
    assert_eq!(grown.prefill_waves, capped.prefill_waves);
    let pool = |report: &PlanReport| report.memory_layout.as_ref().unwrap().pool_tokens;
    assert!(pool(&grown) > pool(&capped), "{}: {} -> {}", default.family.as_deref().unwrap(), pool(&capped), pool(&grown));
    assert_eq!(pool(&grown), pool(&default).min(100_000_000));
    let witness = default.phase_ledger.as_ref().unwrap();
    assert!(witness.pool_policy.unwrap().maximum_tokens() >= pool(&default));
    println!("{}: KV {} -> {}, onboarding {:?} -> {:?}", default.family.as_deref().unwrap(),
        pool(&capped), pool(&grown), capped.onboard_layers, grown.onboard_layers);
    let mut exact = options.clone();
    exact.layout.as_mut().unwrap().pool_tokens = Some(pool(&capped));
    let pinned = MemoryPolicy { kv_max: Some(100_000_000), ..Default::default() }
        .scoped(|| input.plan(&exact)).unwrap();
    assert!(pinned.fits && pinned.placement_supported, "{}", render(&pinned));
    assert_eq!(pool(&pinned), pool(&capped), "explicit pools must not grow");
}

#[test]
fn pool_max_grows_after_onboarding_on_local_and_distributed_planners() {
    // Exercise a constrained local MoE and an installed distributed MoE, rather
    // than replaying the same pool solver contract over every shipping card.
    let dir = snapshot(mimo_flash_config(), &mimo_flash_tensors());
    let mut small = wave_plan_options(dir.path(), 4);
    small.layout.as_mut().unwrap().pool_tokens = None;
    small.layout.as_mut().unwrap().rtx_bytes = vec![32 << 30];
    let input = BudgetedPlanInput::open(dir.path()).unwrap();
    let report = input.plan(&small).unwrap();
    assert_eq!(report.phase_ledger.as_ref().unwrap().pool_policy.unwrap().target(), 2 << 20);
    assert_pool_max_growth(&input, &small);
    let (dir, manifest) = qwen4_matrix_snapshot();
    let mut options = wave_plan_options(dir.path(), 4);
    options.layout.as_mut().unwrap().pool_tokens = None;
    options.layout.as_mut().unwrap().workspace_manifest = Some(manifest);
    assert_pool_max_growth(&BudgetedPlanInput::open(dir.path()).unwrap(), &options);

    // Dense Qwen already indexes the type's full extent, not maximum_tokens.
    let (dir, mut options, _, _) = cuteafd_loader_qwen3_5::families::qwen3_5::tests::native_planner_fixture();
    options.layout.as_mut().unwrap().pool_tokens = None;
    assert_pool_max_growth(&BudgetedPlanInput::open(dir.path()).unwrap(), &options);
}

#[test]
fn boot_concurrency_full_plan_matrix_muse_spark() {
    let dir = tempfile::tempdir().unwrap();
    write_muse_spark_snapshot(dir.path(), &(0..62).collect::<Vec<_>>());
    let manifest = write_muse_exl3_capacities(dir.path());
    let input = within_cpu_limit(PLAN_CPU_LIMIT, "muse_spark open", || crate::plan::open(dir.path())).unwrap();
    input.expert_catalog().unwrap();
    for (gpus, ranks, c) in [(1, 4, 1), (2, 4, 128)] {
        let mut options = wave_plan_options(dir.path(), ranks);
        let layout = options.layout.as_mut().unwrap();
        layout.state_slots = None;
        layout.rtx_bytes = vec![96 << 30; gpus];
        layout.concurrency = c;
        layout.workspace_manifest = Some(manifest.clone());
        check_concurrency_plan_cell(&input, "muse_spark", "muse_spark", gpus, ranks, c, &options);
    }
}

#[test]
fn v41_full_concurrency_launcher_admission_at_the_native_draft_block() {
    use cuteafd_core::memory_layout::Category;
    let dir = strict_v41_snapshot(false);
    let input = crate::plan::open(dir.path()).unwrap();
    for (gpus, ranks) in [(1, 3), (2, 6)] {
        for concurrency in [17, 32, 33, 64] {
            let mut options = wave_plan_options(dir.path(), ranks);
            let layout = options.layout.as_mut().unwrap();
            layout.rtx_bytes = vec![96 << 30; gpus];
            layout.concurrency = concurrency;
            layout.context_tokens = 262_144;
            layout.pool_tokens = Some(0);
            layout.workspace_manifest = v41_workspace(dir.path());
            layout.native_mtp_layers = 3;
            let report = within_cpu_limit(PLAN_CPU_LIMIT, &format!("deepseek_v41 C{concurrency} GPUs={gpus} Sparks={ranks}"),
                || input.plan_spark_count(&options, 6, Some(ranks))).unwrap();
            assert!(report.fits && report.placement_supported && report.executable(),
                "C{concurrency} GPUs={gpus}: {}", render(&report));
            assert_eq!(usize::from(report.decode_lanes), gpus);
            let memory = report.memory_layout.as_ref().unwrap();
            assert!(memory.devices.iter().flat_map(|d| &d.items)
                .filter(|i| i.category == Category::Drafter).map(|i| i.bytes).sum::<u64>() > 0);
            // Compare the public plan with explicit native-seven owners, not the
            // planner's chosen width or a nonzero aggregate that width five could pass.
            let manifest: Value = serde_json::from_slice(&std::fs::read(dir.path().join("share/V41_FP8_AOT.json")).unwrap()).unwrap();
            let experts: Value = serde_json::from_slice(&std::fs::read(dir.path().join("share/V41_EXPERT_AOT.json")).unwrap()).unwrap();
            let sms = cuteafd_loader_placement::placement::ArchContext::for_device("sm_120", 96 << 30).sms;
            let programs = cuteafd_loader_deepseek::placement::families::deepseek_v41::owners::NativePrograms::new(&manifest, sms).unwrap();
            let expected = programs.dspark(&experts, 4096,
                u64::from(report.decode_rows), concurrency, u64::from(report.decode_lanes), 7, gpus,
                cuteafd_loader_deepseek::placement::families::deepseek_v41::resident::Fp8Head::Packed).unwrap();
            for owner in expected.iter().filter(|owner| owner.group == "dSpark request lanes") {
                let actual: u64 = memory.devices[usize::from(owner.gpu)].items.iter()
                    .filter(|item| item.group == owner.group).map(|item| item.bytes).sum();
                assert_eq!(actual, owner.bytes, "native-seven lane owner GPU{} C{concurrency}", owner.gpu);
            }
        }
    }
}

/// V4.1 at `DECODE_LANES=1`: the report names one lane, the coordinator
/// charges no lane-1 owner, one Spark decode execution and link are charged,
/// and the freed bytes go to the KV pool. At concurrency one both requests
/// resolve one lane.
#[test]
fn v41_one_decode_lane_charges_one_lane_and_returns_the_rest_to_kv() {
    let dir = strict_v41_snapshot(false);
    let input = crate::plan::open(dir.path()).unwrap();
    let plan = |lanes: Option<u8>, concurrency: u64| {
        let mut options = wave_plan_options(dir.path(), 6);
        options.decode_lanes = lanes;
        let layout = options.layout.as_mut().unwrap();
        layout.rtx_bytes = vec![96 << 30; 2];
        layout.concurrency = concurrency;
        layout.context_tokens = 262_144;
        layout.pool_tokens = None;
        layout.workspace_manifest = v41_workspace(dir.path());
        layout.native_mtp_layers = 3;
        input.plan_spark_count(&options, 6, Some(6)).unwrap()
    };
    let items = |report: &PlanReport, prefix: &str| -> u64 { report.memory_layout.as_ref().unwrap().devices.iter()
        .filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Rtx).flat_map(|d| &d.items)
        .filter(|i| i.group.starts_with(prefix)).map(|i| i.bytes).sum() };
    let two = plan(None, 16);
    let one = plan(Some(1), 16);
    assert!(two.fits && one.fits, "{}\n{}", render(&two), render(&one));
    assert_eq!((two.decode_lanes, one.decode_lanes), (2, 1));
    assert!(items(&two, "lane 1 ") > 0);
    assert_eq!(items(&one, "lane 1 "), 0, "{}", render(&one));
    assert_eq!(items(&one, "lane 0 "), items(&two, "lane 0 "));
    assert!(one.memory_layout.as_ref().unwrap().pool_tokens >= two.memory_layout.as_ref().unwrap().pool_tokens);
    // Spark ranks charge one fewer decode execution owner and link.
    let spark = |report: &PlanReport, group: &str| -> u64 { report.memory_layout.as_ref().unwrap().devices.iter()
        .filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Spark).flat_map(|d| &d.items)
        .filter(|i| i.group == group).map(|i| i.bytes).sum() };
    for group in ["execution owners", "rdma rings"] {
        assert!(spark(&one, group) < spark(&two, group), "{group}");
    }
    for lanes in [None, Some(1), Some(2)] {
        assert_eq!(plan(lanes, 1).decode_lanes, 1);
    }
}

/// V4.1 default decode lanes follow the coordinator RTX count: 1×RTX resolves
/// to 1 lane (128 rows), 2×RTX resolves to 2 lanes (64 rows), with explicit
/// 1|2 overrides on either layout, 1 lane at C1, and plan/admission/graph
/// reserve all following the resolved lane count.
#[test]
fn v41_default_decode_lanes_follows_rtx_count() {
    let dir = strict_v41_snapshot(false);
    let input = crate::plan::open(dir.path()).unwrap();
    let placed = |gpus: usize, lanes: Option<u8>, concurrency: u64, attention| {
        let sparks = if gpus == 1 { 3 } else { 6 };
        let mut options = wave_plan_options(dir.path(), sparks);
        // wave_plan_options pins heads. Exercise automatic placement separately.
        options.attention_placement = attention;
        options.decode_lanes = lanes;
        let layout = options.layout.as_mut().unwrap();
        layout.rtx_bytes = vec![96 << 30; gpus];
        layout.concurrency = concurrency;
        layout.context_tokens = 262_144;
        layout.pool_tokens = None;
        layout.workspace_manifest = v41_workspace(dir.path());
        layout.native_mtp_layers = 3;
        input.plan_spark_count(&options, sparks, Some(sparks)).unwrap()
    };
    let plan = |gpus, lanes, concurrency| placed(gpus, lanes, concurrency, None);
    let graph_bytes = |report: &PlanReport, gpu: usize| -> u64 {
        report.memory_layout.as_ref().unwrap().devices.iter()
            .find(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Rtx && d.index == gpu as u32)
            .unwrap().items.iter()
            .find(|i| i.group.starts_with("graph reserve")).unwrap().bytes
    };
    let lane_bytes = |report: &PlanReport, prefix: &str| -> u64 {
        report.memory_layout.as_ref().unwrap().devices.iter()
            .filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Rtx)
            .flat_map(|d| &d.items).filter(|i| i.group.starts_with(prefix)).map(|i| i.bytes).sum()
    };

    // 1×RTX defaults to 1 lane (128 verify rows), charges no lane-1 owners, and uses 1-lane graph reserve.
    let min_default = plan(1, None, 16);
    assert!(min_default.fits, "{}", render(&min_default));
    assert_eq!(min_default.decode_lanes, 1);
    assert_eq!(min_default.decode_rows, 128);
    assert!(render(&min_default).contains("decode     1 lane(s), 128 verify rows"));
    assert_eq!(lane_bytes(&min_default, "lane 1 "), 0);
    assert_eq!(graph_bytes(&min_default, 0),
        cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::graph_allowance(1, 0, 1, 128, true, cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::Auto).unwrap().bytes);

    // Explicit DECODE_LANES=2 override works on 1×RTX and scales reserve & lane owners up.
    let min_two = plan(1, Some(2), 16);
    assert!(min_two.fits, "{}", render(&min_two));
    assert_eq!(min_two.decode_lanes, 2);
    assert!(lane_bytes(&min_two, "lane 1 ") > 0);
    assert_eq!(graph_bytes(&min_two, 0),
        cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::graph_allowance(1, 0, 2, 64, true, cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::Auto).unwrap().bytes);
    // Default `auto` buckets: the 1x one-lane 128-row census (1150 MiB) sits below two
    // exact 64-row lanes (no bucketed 64-row single-RTX census yet).
    assert!(graph_bytes(&min_two, 0) > graph_bytes(&min_default, 0));

    // 2×RTX defaults to 2 lanes (64 verify rows), charges lane-1 owners, and uses 2-lane graph reserve.
    let max_default = plan(2, None, 16);
    assert!(max_default.fits, "{}", render(&max_default));
    assert_eq!(max_default.attention_placement, AttentionPlacement::Layers);
    assert_eq!(max_default.decode_lanes, 2);
    assert_eq!(max_default.decode_rows, 64);
    assert!(render(&max_default).contains("decode     2 lane(s), 64 verify rows"));
    assert!(lane_bytes(&max_default, "lane 1 ") > 0);
    for gpu in [0usize, 1] {
        assert_eq!(graph_bytes(&max_default, gpu),
            cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::graph_allowance(2, gpu, 2, 64, true, cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::Auto).unwrap().bytes);
    }

    let heads = placed(2, None, 16, Some(AttentionPlacement::Heads));
    assert!(heads.fits, "{}", render(&heads));
    assert_eq!(heads.attention_placement, AttentionPlacement::Heads);
    assert_eq!((heads.decode_lanes, heads.decode_rows), (2, 64));
    for gpu in 0..2 {
        assert_eq!(graph_bytes(&heads, gpu), graph_bytes(&max_default, gpu) + (628 << 20));
    }

    // Explicit DECODE_LANES=1 override works on 2×RTX; C1 always resolves to 1 lane on both layouts.
    let max_one = plan(2, Some(1), 16);
    assert_eq!(max_one.decode_lanes, 1);
    assert_eq!(lane_bytes(&max_one, "lane 1 "), 0);
    assert_eq!(plan(1, Some(2), 1).decode_lanes, 1);
    assert_eq!(plan(2, None, 1).decode_lanes, 1);
    assert_eq!(plan(2, Some(2), 1).decode_lanes, 1);
}

/// Wider V4.1 decode rows increase lane and Spark execution charges. With
/// placement held fixed, the KV pool cannot grow. Demand and 256-row caps
/// apply before layout.
#[test]
fn v41_decode_rows_admits_wider_lanes_and_refuses_over_cap() {
    let dir = strict_v41_snapshot(false);
    let input = crate::plan::open(dir.path()).unwrap();
    let plan = |rows: u32, concurrency: u64, gpus: usize, onboard: Option<usize>| {
        let mut options = wave_plan_options(dir.path(), 6);
        options.decode_lanes = Some(1);
        options.decode_rows = Some(rows);
        let layout = options.layout.as_mut().unwrap();
        layout.onboard = onboard.map(cuteafd_loader_placement::placement::OnboardSetting::Layers);
        layout.rtx_bytes = vec![96 << 30; gpus];
        layout.concurrency = concurrency;
        layout.context_tokens = 262_144;
        layout.pool_tokens = None;
        layout.workspace_manifest = v41_workspace(dir.path());
        layout.native_mtp_layers = 3;
        input.plan_spark_count(&options, 6, Some(6))
    };
    let lane0 = |report: &PlanReport| -> u64 {
        report.memory_layout.as_ref().unwrap().devices.iter()
            .filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Rtx)
            .flat_map(|d| &d.items).filter(|i| i.group.starts_with("lane 0 "))
            .map(|i| i.bytes).sum()
    };
    let spark_exec = |report: &PlanReport| -> u64 {
        report.memory_layout.as_ref().unwrap().devices.iter()
            .filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Spark)
            .flat_map(|d| &d.items).filter(|i| i.group == "execution owners")
            .map(|i| i.bytes).sum()
    };
    for gpus in [1, 2] {
        let r64 = plan(64, 16, gpus, None).unwrap();
        let r128 = plan(128, 16, gpus, None).unwrap();
        let r256 = plan(256, 32, gpus, None).unwrap();
        assert!(r64.fits && r128.fits && r256.fits);
        assert_eq!((r64.decode_rows, r128.decode_rows, r256.decode_rows), (64, 128, 256));
        for report in [&r64, &r128, &r256] {
            for rank in 0..gpus {
                let graph = report.memory_layout.as_ref().unwrap().devices[rank].items.iter()
                    .find(|item| item.group.starts_with("graph reserve")).unwrap();
                assert_eq!(report.attention_placement, AttentionPlacement::Heads);
                let (owner, _) = cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::graph_allowance_for_layout(
                    gpus, rank, report.decode_lanes, report.decode_rows, true,
                    cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::Auto, gpus == 2).unwrap();
                assert_eq!(graph.bytes, owner.bytes);
            }
        }
        assert!(lane0(&r128) > lane0(&r64), "gpus={gpus}: 128 rows must cost more decode-lane bytes");
        assert!(lane0(&r256) > lane0(&r128), "gpus={gpus}: 256 rows must cost more decode-lane bytes");
        assert!(spark_exec(&r128) > spark_exec(&r64), "gpus={gpus}: 128 rows must raise Spark decode execution from 64 to 256");

        // After meeting the KV target, auto placement may fit an extra RTX
        // expert layer at 64 rows, leaving less room for the pool to grow.
        let layers = r128.onboard_layers.unwrap();
        assert!(r64.onboard_layers.unwrap() >= layers);
        let matched64 = plan(64, 16, gpus, Some(layers)).unwrap();
        assert!(matched64.fits, "{}", render(&matched64));
        assert_eq!(matched64.solver_placement.as_ref().unwrap().layers,
            r128.solver_placement.as_ref().unwrap().layers);
        let pool64 = matched64.memory_layout.as_ref().unwrap().pool_tokens;
        let pool128 = r128.memory_layout.as_ref().unwrap().pool_tokens;
        assert!(pool128 <= pool64, "gpus={gpus}, onboard={layers}: KV grew from {pool64} to {pool128}");
    }
    // Demand cap: C16 * (7 + 1) = 128, so 129 is refused at C16; 257 is refused above 256 at C64.
    assert!(plan(129, 16, 2, None).is_err());
    assert!(matches!(plan(257, 64, 2, None), Err(PlanError::UnsupportedDecodeRows { capacity: 256, .. })));
}

fn shared_wave_snapshots() -> Vec<(&'static str, tempfile::TempDir)> {
    let flash = glm5_flash_config(2);
    let qwen = qwen4_config(4);
    vec![
        ("glm5", snapshot(glm5_config(), &glm5_tensors(|name, n, k| fp8(name, n, k, None)))),
        ("glm5_flash", snapshot(flash.clone(), &glm5_flash_tensors(&flash))),
        ("deepseek_v4", v4_snapshot()),
        ("qwen4", snapshot(qwen.clone(), &qwen4_coordinator(&qwen, false))),
    ]
}

fn wave_plan_options(path: &Path, ranks: usize) -> PlanOptions {
    PlanOptions { layout: Some(layout::LayoutOptions {
        rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], context_tokens: 32768, pool_tokens: Some(32768),
        prefix_slots: Some(0), host_cache_bytes: Some(0),
        host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
        workspace_manifest: Some(if path.join("share/PROGRAMS.json").is_file() {
            path.join("share/PROGRAMS.json") } else { path.join("absent.json") }),
        glm5_drafter_disabled: true, glmf_drafter_disabled: true,
        ..Default::default()
    }), attention_placement: Some(AttentionPlacement::Heads), ..sparks(ranks) }
}

#[test]
fn shared_prefill_public_plan_family_by_spark_matrix() {
    for (family, dir) in shared_wave_snapshots() {
        for ranks in 0..=8 {
            let mut options = wave_plan_options(dir.path(), ranks);
            if family == "deepseek_v4" && ranks > 0 {
                // This matrix exercises remote executor capacities; automatic
                // all-local ownership is covered by the V4 placement regression.
                options.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
            }
            let report = plan(dir.path(), &options).unwrap();
            assert_eq!(report.family.as_deref(), Some(family));
            let descriptor = family_registry::registry().iter().find(|entry| entry.id() == family).unwrap().prefill_limits();
            let expert_world = if family == "glm5_flash" {
                let cfg = cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextConfig::from_hf(
                    &Checkpoint::open(dir.path()).unwrap().config).unwrap();
                let remote = ranks > 0 && report.experts.as_ref().is_some_and(|contract|
                    experts::spark_recipe(&contract.package, cfg.moe_intermediate, ranks).is_ok());
                if !remote {
                    assert!(!report.executable() && !report.native_serving_admitted,
                        "the incomplete header fixture has no local expert package: {}", render(&report));
                    assert!(report.hints.iter().any(|hint|
                        hint.what.contains("GLM Flash pool-first placement")), "{}", render(&report));
                    assert_eq!(report.prefill_transports, Some(0));
                }
                if remote { ranks } else { 0 }
            } else { ranks };
            let expected = cuteafd_loader_placement::serving_capacity::prefill_waves::prefill_shape(expert_world, descriptor, Default::default()).unwrap();
            let (unit, waves) = (expected.unit_rows, expected.waves);
            // Header fixtures may independently lack kernels, rank divisibility,
            // local experts or memory. Shape resolution does not imply fit.
            assert_eq!((report.prefill_unit_rows, report.prefill_waves, report.prefill_span_rows),
                (Some(unit), Some(waves), Some(expected.span_rows)),
                "{family} ranks={ranks}: {}", render(&report));
            for (unit, waves) in [(1024, 1), (2048, 2), (2752, 3), (2048, 4)] {
                let layout = options.layout.as_mut().unwrap();
                layout.prefill_rows = unit;
                layout.prefill_lanes = waves;
                layout.prefill_span_rows = Some(unit * waves);
                let report = plan(dir.path(), &options).unwrap();
                let max_waves = if expert_world == 0 { 1 } else { descriptor.max_waves };
                if waves > max_waves {
                    assert!(!report.placement_supported, "{family} ranks={ranks}: {}", render(&report));
                    assert!(report.hints.iter().any(|hint| hint.what.contains("unsupported prefill shape")),
                        "{}", render(&report));
                } else {
                    assert_eq!((report.prefill_unit_rows, report.prefill_waves, report.prefill_span_rows),
                        (Some(unit), Some(waves), Some(unit * waves)), "{family} ranks={ranks}: {}", render(&report));
                }
            }
        }
    }
}

#[test]
fn shared_prefill_public_plan_rejects_invalid_shapes_and_mismatching_spans() {
    for (family, dir) in shared_wave_snapshots() {
        // These fail shape admission before unrelated fixture capability checks.
        for (unit, waves, span, reason) in [
            (4096, 3, None, "unsupported prefill shape"),
            (4096, 4, None, "unsupported prefill shape"),
            (65, 2, None, "unsupported prefill shape"),
            (4160, 1, None, "unsupported prefill shape"),
            (2048, 5, None, "unsupported prefill shape"),
            (4096, 2, Some(4096), "unsupported prefill span"),
            (4096, 2, Some(8256), "unsupported prefill span"),
            (4096, 2, Some(16384), "unsupported prefill span"),
        ] {
            let mut options = wave_plan_options(dir.path(), 4);
            let layout = options.layout.as_mut().unwrap();
            layout.prefill_rows = unit;
            layout.prefill_lanes = waves;
            layout.prefill_span_rows = span;
            let report = plan(dir.path(), &options).unwrap();
            assert!(!report.placement_supported && !report.executable(), "{family}: {}", render(&report));
            assert!(report.hints.iter().any(|hint| hint.what.contains(reason)), "{family}: {}", render(&report));
            assert!(report.memory_layout.as_ref().unwrap().devices.is_empty(),
                "invalid shapes must be refused before memory admission");
        }
        // The internal wave field is also an explicit pin, not just the CLI lane field.
        let mut options = wave_plan_options(dir.path(), 4);
        options.layout.as_mut().unwrap().prefill_waves = 2;
        options.layout.as_mut().unwrap().prefill_unit_rows = Some(1024);
        let report = plan(dir.path(), &options).unwrap();
        assert_eq!((report.prefill_unit_rows, report.prefill_waves, report.prefill_span_rows),
            (Some(1024), Some(2), Some(2048)), "{family}: {}", render(&report));
    }
}

#[test]
fn shared_prefill_public_plan_honors_a_real_manifest_unit_bound() {
    for (family, dir) in shared_wave_snapshots() {
        let manifest = dir.path().join("PROGRAMS.json");
        std::fs::write(&manifest, r#"{"capacities":{"prefill_rows":2048}}"#).unwrap();
        for unit in [1024, 2048, 4096] {
            let mut options = wave_plan_options(dir.path(), 4);
            let layout = options.layout.as_mut().unwrap();
            layout.workspace_manifest = Some(manifest.clone());
            layout.prefill_rows = unit;
            layout.prefill_lanes = 2;
            let report = plan(dir.path(), &options).unwrap();
            if unit <= 2048 {
                assert_eq!((report.prefill_unit_rows, report.prefill_waves, report.prefill_span_rows),
                    (Some(unit), Some(2), Some(unit * 2)), "{family}: {}", render(&report));
            } else {
                assert!(!report.placement_supported, "{family}: {}", render(&report));
                assert!(report.hints.iter().any(|hint| hint.what.contains("at most")
                    && hint.what.contains("2048 rows")), "{family}: {}", render(&report));
                assert!(report.memory_layout.as_ref().unwrap().devices.is_empty());
            }
        }
    }
}

#[test]
fn shared_prefill_family_estimates_match_runtime_and_pins_keep_hard_limits() {
    use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillError, serving_capacity::prefill_waves::PrefillOverrides};
    let dir = snapshot(glm5_config(), &glm5_tensors(|name, n, k| fp8(name, n, k, None)));
    let input = crate::plan::open(dir.path()).unwrap();
    let mut report = input.plan(&wave_plan_options(dir.path(), 6)).unwrap();
    let manifest = dir.path().join("bounded.json");
    std::fs::write(&manifest, r#"{"capacities":{"prefill_rows":1024}}"#).unwrap();
    for family in family_registry::registry() {
        report.family = Some(family.id().into());
        let limits = family.prefill_limits();
        for (unit, waves) in [(0, 0), (0, 2), (4096, 2)] {
            let mut options = wave_plan_options(dir.path(), 6).layout.unwrap();
            options.prefill_rows = unit;
            options.prefill_lanes = waves;
            let daemon = prefill_shape(6, limits, PrefillOverrides {
                unit_rows: (unit != 0).then_some(unit), waves: (waves != 0).then_some(waves), span_rows: None,
                reserve_rows: None,
            });
            let planned = layout::resolve_prefill(&input, &mut report, &mut options, 6, limits);
            let daemon = match daemon {
                Ok(shape) => shape,
                Err(error) => {
                    // Local dense executors retain one wave only. Both shared paths
                    // must reject a two-wave pin with the identical capacity error.
                    assert_eq!(limits.max_waves, 1, "{}", family.id());
                    assert!(matches!(error, PrefillError::ExecutorCapacity { max_waves: 1, .. }));
                    assert_eq!(planned.unwrap_err().downcast_ref::<PrefillError>(), Some(&error));
                    continue;
                }
            };
            let shape = planned.unwrap();
            assert_eq!(shape, daemon, "planner/daemon prefill mismatch: {}", family.id());
            let expected = daemon.unit_rows;
            assert_eq!((options.prefill_rows, options.spark_capacity_rows), (expected, expected));
            assert_eq!((report.prefill_unit_rows, report.prefill_waves, report.prefill_span_rows),
                (Some(expected), Some(daemon.waves), Some(daemon.span_rows)));
        }
        let mut options = wave_plan_options(dir.path(), 6).layout.unwrap();
        options.workspace_manifest = Some(manifest.clone());
        options.prefill_rows = 2048;
        options.prefill_lanes = 2.min(limits.max_waves);
        let error = layout::resolve_prefill(&input, &mut report, &mut options, 6, limits).unwrap_err();
        assert!(matches!(error.downcast_ref::<PrefillError>(),
            Some(PrefillError::ExecutorCapacity { max_unit_rows: 1024, .. })), "{}: {error}", family.id());
    }
}

#[test]
fn every_family_caps_the_shared_reserve_only_to_fit_a_fake_card() {
    use cuteafd_loader_placement::{serving_capacity::prefill_waves::depth, serving_capacity::prefill_waves::unit_rows_in, serving_capacity::prefill_waves::RESERVE_ROWS, serving_capacity::prefill_waves::ROW_PAGE};
    let dir = snapshot(glm5_config(), &glm5_tensors(|name, n, k| fp8(name, n, k, None)));
    let input = crate::plan::open(dir.path()).unwrap();
    let template = input.plan(&wave_plan_options(dir.path(), 6)).unwrap();
    for family in family_registry::registry() {
        let limits = family.prefill_limits();
        let waves = depth(6, limits);
        let candidates: Vec<_> = (1..=RESERVE_ROWS / ROW_PAGE).rev().map(|n| n * ROW_PAGE)
            .filter(|&reserve| unit_rows_in(waves, reserve) >= limits.min_unit_rows).collect();
        // Fixed owners plus one byte per live row: no KV target influences fit.
        for capacity in [16384, 4096] {
            let mut tried = Vec::new();
            let selected = largest_fitting_prefill(&candidates, |reserve| {
                tried.push(reserve);
                let mut report = template.clone();
                let mut options = wave_plan_options(dir.path(), 6).layout.unwrap();
                options.prefill_reserve_rows = Some(reserve);
                let shape = layout::resolve_prefill(&input, &mut report, &mut options, 6, limits).unwrap();
                assert_eq!(shape.waves, waves, "{}", family.id());
                assert_eq!(options.spark_capacity_rows, shape.unit_rows);
                Ok((1024 + shape.span_rows <= capacity).then_some((reserve, shape)))
            }).unwrap().unwrap();
            let (reserve, shape) = selected;
            assert_eq!(reserve % ROW_PAGE, 0, "{}", family.id());
            assert!(shape.unit_rows >= limits.min_unit_rows, "{}", family.id());
            assert_eq!(shape.unit_rows, unit_rows_in(waves, reserve));
            if capacity == 16384 {
                assert_eq!(reserve, RESERVE_ROWS, "{}", family.id());
                assert_eq!(tried, [RESERVE_ROWS]);
            } else {
                assert!(reserve < RESERVE_ROWS, "{}", family.id());
                assert!(1024 + waves * unit_rows_in(waves, reserve + ROW_PAGE) > capacity,
                    "{} must select the largest fitting reserve", family.id());
            }
        }
    }
}

#[test]
fn shared_prefill_reserve_refusals_are_typed() {
    use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillError, serving_capacity::prefill_waves::PrefillLimits, serving_capacity::prefill_waves::PrefillOverrides};
    for waves in [3, 4] {
        let error = prefill_shape(6, PrefillLimits::default(), PrefillOverrides {
            unit_rows: Some(4096), waves: Some(waves), ..Default::default()
        }).unwrap_err();
        assert!(matches!(error, PrefillError::ReserveExceeded { unit_rows: 4096, waves: actual, .. } if actual == waves));
    }
    let error = prefill_shape(4, PrefillLimits { max_unit_rows: 2048, ..Default::default() },
        PrefillOverrides { unit_rows: Some(4096), waves: Some(2), ..Default::default() }).unwrap_err();
    assert!(matches!(error, PrefillError::ExecutorCapacity { unit_rows: 4096, max_unit_rows: 2048, .. }));
}

#[test]
fn family_executor_prefill_markers_do_not_claim_shared_wave_ports() {
    let v41 = tempfile::tempdir().unwrap();
    write_v41_snapshot(v41.path());
    let mimo = snapshot(mimo_flash_config(), &mimo_flash_tensors());
    for ranks in 0..=8 {
        let options = wave_plan_options(v41.path(), ranks);
        let rendered = render(&plan(v41.path(), &options).unwrap());
        assert!(rendered.contains("prefill shape: ") && !rendered.contains("family executor"), "{rendered}");
    }
    for (dir, marker) in [(mimo, "#671 / #709")] {
        for ranks in 0..=8 {
            let options = wave_plan_options(dir.path(), ranks);
            let report = plan(dir.path(), &options).unwrap();
            let rendered = render(&report);
            assert!(rendered.contains("prefill shape: family executor"), "{rendered}");
            assert!(rendered.contains(marker), "{rendered}");
            assert!(!rendered.contains("prefill shape: 3 waves x 2752"), "{rendered}");
        }
    }
}

/// A checkpoint whose headers name the projections but not the coordinator
/// tensors the loader allocates (here: no stream mixer or hyper-connections)
/// cannot serve. `cuteafd plan` refuses it with the resident-layout hint and
/// charges no partial payload sum as if it fit.
#[test]
fn qwen_incomplete_coordinator_headers_refuse_instead_of_charging_a_partial_payload() {
    let config = qwen4_config(4);
    let mut complete = qwen4_coordinator(&config, false);
    let (experts, _) = qwen4_exl3(4, 4);
    complete.extend(experts);
    let incomplete = complete.iter().filter(|(name, ..)| !name.contains("hyper_connection")).cloned()
        .collect::<Vec<_>>();
    assert!(incomplete.len() < complete.len());
    let options = PlanOptions { layout: Some(layout::LayoutOptions { rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES],
        context_tokens: 32768, prefix_slots: Some(0), host_cache_bytes: Some(0),
        host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default() }), ..sparks(4) };
    let hint = "Qwen resident weights: checkpoint headers do not describe the serve-qwen4 resident layout";
    let resident_item = |report: &PlanReport| report.memory_layout.as_ref().unwrap().devices.iter()
        .flat_map(|d| &d.items).any(|item| item.group == "weight arena" && item.category == cuteafd_core::memory_layout::Category::Weights);
    // The complete headers describe the layout: no such refusal, weights charged.
    let complete = plan(snapshot(config.clone(), &complete).path(), &options).unwrap();
    assert!(complete.fits && !complete.hints.iter().any(|h| h.what == hint), "{}", render(&complete));
    assert!(resident_item(&complete), "{}", render(&complete));
    let refused = plan(snapshot(config, &incomplete).path(), &options).unwrap();
    assert!(!refused.placement_supported && !refused.executable(), "{}", render(&refused));
    assert!(refused.hints.iter().any(|h| h.what == hint), "{}", render(&refused));
    // No payload-sum weight item stands in for the missing arena.
    assert!(!resident_item(&refused), "{}", render(&refused));
}

#[test]
fn qwen_prefill_publishes_unit_waves_and_span_before_host_admission() {
    let config = qwen4_config(4);
    let mut tensors = qwen4_coordinator(&config, false);
    tensors.extend(qwen4_exl3(4, 4).0);
    let dir = snapshot(config.clone(), &tensors);
    // Qwen's mapped-PLE ring is a hard two-wave executor limit (#717).
    for (unit, waves) in [(512, 1), (1024, 2), (2048, 2), (4096, 2)] {
        let report = plan(dir.path(), &PlanOptions {
            layout: Some(layout::LayoutOptions { rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES],
                prefill_rows: unit, prefill_lanes: waves, context_tokens: 32768,
                onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)),
                prefix_slots: Some(0), host_cache_bytes: Some(0),
                host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default() }),
            ..sparks(4)
        }).unwrap();
        assert!(report.solver_placement.is_some(), "{}", render(&report));
        assert_eq!((report.prefill_unit_rows, report.prefill_waves, report.prefill_span_rows,
            report.prefill_transports), (Some(unit), Some(waves), Some(unit * waves), Some(1)));
        let host = report.host_ledger.as_ref().unwrap();
        let intake = host.items.iter().find(|item| item.group == "spark-intake").unwrap();
        assert_eq!(intake.bytes, unit * waves * 2560 * 2 * 4);
    }
}

#[test]
fn qwen_mapped_ple_host_staging_matches_runtime_allocations() {
    use cuteafd_loader_io::formats::mapped_table::MappedStaging;
    for (dtype, row_bytes) in [("BF16", 320usize), ("F8_E4M3", 160)] {
        let mut config = qwen4_config(4);
        config["text_config"]["ple_layer_ids"] = json!([2]);
        config["text_config"]["ple_embed_dim"] = json!(2560);
        let cfg = cuteafd_loader_qwen4::families::qwen4::Qwen4Config::from_hf(&config).unwrap();
        let mut tensors = qwen4_coordinator(&config, false);
        let (experts, storage) = qwen4_exl3(4, 4);
        tensors.extend(experts);
        tensors.push(t("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", dtype, &[1000, 160]));
        if dtype == "F8_E4M3" {
            tensors.push(t("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale", "BF16", &[1]));
        }
        let dir = snapshot(config, &tensors);
        write_quantize_config(dir.path(), &storage);
        let catalog = crate::read_expert_catalog(dir.path()).unwrap();
        let tiers = catalog.exl3().unwrap().decoder_tiers().iter().map(usize::to_string).collect::<String>();
        let manifest = write_qwen4_exl3_capacities(dir.path(), &tiers);
        for (rank, width) in [384, 256].into_iter().enumerate() {
            for capacity in cuteafd_loader_placement::placement::inventory::exl3_capacities(4096) {
                let path = dir.path().join(format!("lib/exl3/exl3-qwen4-k{tiers}/rtx-tp2-rank{rank}/m{capacity}"));
                std::fs::create_dir_all(&path).unwrap();
                std::fs::write(path.join("v41_exl3.json"), serde_json::to_vec(&json!({
                    "hidden": 2560, "intermediate": width, "experts": 512, "top_k": 10,
                    "capacity": capacity, "output_dtype": "fp32", "tile": [64, 128, 64, 128],
                    "trellis_lut": {"bytes": 32}, "buffers": {
                        "scratch": {"allocation": "scratch", "dtype": "f16", "bytes": capacity * width,
                            "zero_on_create": false}}
                })).unwrap()).unwrap();
            }
        }
        let input = crate::plan::open(dir.path()).unwrap();
        for (gpus, ranks) in [(1, 0), (2, 0), (1, 4)] {
            // Both planner and runtime charge the admitted depth, including lookahead.
            for (unit, k) in [(512usize, 1usize), (1024, 2), (2048, 3), (2048, 4), (4096, 2)] {
                if ranks == 0 && k != 1 { continue; }
                let report = input.plan(&PlanOptions {
                    layout: Some(layout::LayoutOptions { rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus],
                        head_split: gpus == 2, prefill_rows: unit as u64, prefill_lanes: k as u64,
                        context_tokens: 32768, prefix_slots: Some(0), host_cache_bytes: Some(0),
                        workspace_manifest: Some(manifest.clone()),
                        host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default() }),
                    ..sparks(ranks)
                }).unwrap();
                assert!(report.solver_placement.is_some(), "{}", render(&report));
                assert!(report.memory_layout.as_ref().unwrap().pool_tokens >= 32768);
                assert_eq!((report.prefill_unit_rows, report.prefill_waves), (Some(unit as u64), Some(k as u64)));
                let host = report.host_ledger.as_ref().unwrap();
                let staging = host.items.iter().filter(|item| item.group == "staging/mapped-table").collect::<Vec<_>>();
                assert_eq!(staging.len(), 1, "a dual-owner engine still has one PLE table");
                let reactors: Vec<_> = host.items.iter().filter(|item| item.group == "workspace/table-read-reactor").collect();
                assert_eq!(reactors.len(), 1);
                assert_eq!(reactors[0].bytes, 18 << 20);
                let runtime = MappedStaging::new(unit * cfg.ple_rows(), k, 64 * cfg.ple_rows(), row_bytes).unwrap();
                assert_eq!(staging[0].bytes as usize, runtime.slot_bytes().sum::<usize>() + runtime.workspace_bytes);
                assert_eq!(staging[0].bytes as usize, 2 * (k * unit + 64) * cfg.ple_rows() * row_bytes + runtime.workspace_bytes);
                // The row cache matches the runtime's shares: the look-ahead window plus decode.
                use cuteafd_loader_io::formats::mapped_table::token_table::TokenTable;
                let cache = host.items.iter().find(|item| item.group == "mapped-table/row-cache").expect("PLE row cache");
                let shares = TokenTable::shares(unit, k, 64, cfg.ple_rows());
                assert_eq!(cache.bytes as usize, TokenTable::cache_bytes(row_bytes, shares));
                assert_eq!(shares, [(2 * k + 1) * unit * cfg.ple_rows(), 2 * 64 * cfg.ple_rows()]);
            }
        }
    }
}

#[test]
fn qwen_local_and_dual_publish_whole_step_geometry_without_a_transport() {
    let config = qwen4_config(4);
    let dir = snapshot(config.clone(), &qwen4_coordinator(&config, false));
    let manifest = dir.path().join("programs.json");
    std::fs::write(&manifest, r#"{"capacities":{"prefill_rows":4096}}"#).unwrap();
    for gpus in [1, 2] {
        for (requested, expected) in [(0, 4096), (1024, 1024), (4096, 4096)] {
            let report = plan(dir.path(), &PlanOptions {
                layout: Some(layout::LayoutOptions { rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus],
                    workspace_manifest: Some(manifest.clone()), prefill_rows: requested,
                    context_tokens: 32768, prefix_slots: Some(0), host_cache_bytes: Some(0),
                    host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default() }),
                placement: ExpertPlacement::Local, ..Default::default()
            }).unwrap();
            assert_eq!((report.prefill_unit_rows, report.prefill_waves, report.prefill_span_rows,
                report.prefill_transports), (Some(expected), Some(1), Some(expected), Some(0)), "{}", render(&report));
        }
        let report = plan(dir.path(), &PlanOptions {
            layout: Some(layout::LayoutOptions { rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus],
                prefill_waves: 2, context_tokens: 32768, prefix_slots: Some(0),
                host_cache_bytes: Some(0), host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default() }),
            placement: ExpertPlacement::Local, ..Default::default()
        }).unwrap();
        assert!(!report.placement_supported);
        assert!(report.hints.iter().any(|hint| hint.what.contains("unsupported prefill shape")));
    }
}

#[test]
fn spark_host_layout_requires_explicit_family_unit_even_for_one_wave() {
    let config = glm5_flash_config(4);
    let dir = snapshot(config.clone(), &glm5_flash_tensors(&config));
    let input = crate::plan::open(dir.path()).unwrap();
    for native in [false, true] {
        for waves in [1, 2] {
            let mut report = input.plan(&sparks(4)).unwrap();
            report.prefill_span_rows = Some(2048 * waves);
            let mut options = layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                host_cache_bytes: Some(0), prefill_rows: 4096, prefill_waves: waves, ..Default::default() };
            let error = layout::charge_host(&mut report, &options, &input, native).unwrap_err();
            assert!(error.to_string().contains("requires family-resolved prefill_unit_rows"), "{error:#}");
            assert_eq!(report.prefill_span_rows, Some(2048 * waves));
            options.prefill_unit_rows = Some(0);
            assert!(layout::charge_host(&mut report, &options, &input, native).is_err());
            options.prefill_unit_rows = Some(2048);
            layout::charge_host(&mut report, &options, &input, native).unwrap();
            assert_eq!(report.prefill_span_rows, Some(2048 * waves));
        }
    }
}

#[test]
fn real_layout_charges_host_and_names_unsupported_snapshot_geometry() {
    let mut config = mimo_flash_config();
    config.as_object_mut().unwrap().remove("max_position_embeddings");
    let dir = snapshot(config, &mimo_flash_tensors());
    let mut options = PlanOptions { layout: Some(layout::LayoutOptions {
        host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default()
    }), ..sparks(4) };
    let report = plan(dir.path(), &options).unwrap();
    assert!(report.spec.is_some() && report.host_ledger.is_none());
    assert!(!report.fits && !report.placement_supported);
    assert!(report.hints.iter().any(|h| h.what.contains("MiMo placement")
        && h.what.contains("max_position_embeddings")), "{}", render(&report));
    options.layout.as_mut().unwrap().host_cache_bytes = Some(1234567);
    let explicit = plan(dir.path(), &options).unwrap();
    assert!(!explicit.fits && explicit.host_ledger.is_none());
    assert_eq!(explicit.hints[0].what, report.hints[0].what,
        "an explicit host quota must not replace the first context refusal");
}

#[test]
fn host_automatic_quota_depends_on_concurrency_not_device_entries() {
    let dir = snapshot(mimo_flash_config(), &mimo_flash_tensors());
    let input = BudgetedPlanInput::open(dir.path()).unwrap();
    let mut report = input.plan(&PlanOptions::default()).unwrap();
    let geometry = &report.cache_requirements.as_ref().unwrap().target_only_layouts[0];
    let rank = &geometry.ranks[0];
    let (rows, page, mark) = (geometry.logical_unit_rows, rank.persistent_unit_bytes, rank.retained_mark_bytes);
    let chunk = (256u64 << 20).max(page).max(mark);
    for concurrency in [1, 16] {
        let expected = cuteafd_core::prefix::HostCacheGeometry { unit_rows: rows, page_bytes: page,
            mark_bytes: mark, draft_bytes: 0, draft_page_bytes: 0 }
            .required_bytes(1 << 20, concurrency, chunk).unwrap().min(32 << 30);
        for entries in [1, 2000] {
            let options = layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                context_tokens: 1 << 20, concurrency, mimo_prefix_entries: entries,
                prefill_unit_rows: Some(4096), ..Default::default() };
            layout::charge_host(&mut report, &options, input.raw(), false).unwrap();
            assert_eq!(report.host_budget_bytes, expected);
        }
    }
}

#[test]
fn host_media_quota_is_charged_only_for_supported_loaded_towers() {
    use cuteafd_loader_plan::plan::encoder::{EncoderKind, EncoderPlacement};
    let placement = |mode| Some(EncoderPlacement {
        kind: match mode {
            MediaMode::Off => EncoderKind::Off,
            MediaMode::Spark(_) => EncoderKind::Spark { rank: 0 },
            _ => EncoderKind::Rtx { gpu: 0 },
        },
        weights: 1024, scratch: 512, replicas: vec![], reason: "admitted fixture".into(), shortfall: 0,
    });
    let dir = snapshot(mimo_flash_config(), &mimo_flash_tensors());
    let input = BudgetedPlanInput::open(dir.path()).unwrap();
    let mut report = input.plan(&PlanOptions::default()).unwrap();
    let mut options = layout::LayoutOptions { host_memory: Some((64 << 30, 64 << 30)),
        host_cache_bytes: Some(0), prefill_unit_rows: Some(4096), ..Default::default() };
    for (vision, audio, quota, expected) in [
        (MediaMode::Rtx(Some(0)), MediaMode::Off, None, (64u64 << 30) / 20),
        (MediaMode::Spark(Some(0)), MediaMode::Off, Some(2 << 30), 2 << 30),
        (MediaMode::Rtx(Some(0)), MediaMode::Off, Some(0), 0),
        (MediaMode::Off, MediaMode::Off, Some(2 << 30), 0),
        (MediaMode::Off, MediaMode::Rtx(Some(0)), None, (64u64 << 30) / 20),
        (MediaMode::Off, MediaMode::Spark(Some(0)), Some(2 << 30), 2 << 30),
        (MediaMode::Off, MediaMode::Rtx(Some(0)), Some(0), 0),
        (MediaMode::Rtx(Some(0)), MediaMode::Rtx(Some(0)), Some(2 << 30), 2 << 30),
    ] {
        report.vision = vision;
        report.audio = audio;
        report.encoder = placement(vision);
        report.audio_encoder = placement(audio);
        options.media_cache_bytes = quota;
        layout::charge_host(&mut report, &options, input.raw(), false).unwrap();
        let media: u64 = report.host_ledger.as_ref().unwrap().items.iter()
            .filter(|item| item.group == "media/embedding-cache").map(|item| item.bytes).sum();
        assert_eq!(media, expected);
    }
    // Requested media without an admitted tower cannot allocate a runtime cache.
    report.vision = MediaMode::Rtx(Some(0));
    report.audio = MediaMode::Rtx(Some(0));
    for admitted in [None, placement(MediaMode::Off)] {
        report.encoder = admitted.clone();
        report.audio_encoder = admitted;
        layout::charge_host(&mut report, &options, input.raw(), false).unwrap();
        assert!(!report.host_ledger.as_ref().unwrap().items.iter()
            .any(|item| item.group == "media/embedding-cache"));
    }
}

#[test]
fn host_scoring_tile_is_independent_of_prefill_span_and_lanes() {
    let dir = snapshot(mimo_flash_config(), &mimo_flash_tensors());
    let input = BudgetedPlanInput::open(dir.path()).unwrap();
    let mut report = input.plan(&PlanOptions::default()).unwrap();
    report.prefill_span_rows = Some(4096);
    let options = layout::LayoutOptions { host_memory: Some((183 << 30, 183 << 30)),
        host_cache_bytes: Some(0), prefill_lanes: 3,
        prefill_unit_rows: Some(4096), ..Default::default() };
    let vocab = report.spec.as_ref().unwrap().vocab as u64;
    for family in ["mimo_v2", "glm5_flash", "glm5"] {
        report.family = Some(family.into());
        report.prefill_transports = None;
        layout::charge_host(&mut report, &options, input.raw(), false).unwrap();
        let logits = report.host_ledger.as_ref().unwrap().items.iter()
            .find(|item| item.group == "scoring/full-logits").unwrap().bytes;
        assert_eq!(logits, 64 * vocab * 4, "{family}");
    }
}

#[test]
fn family_native_placement_bypasses_legacy_layout_and_refuses_closed() {
    struct Native { spec: spec::ModelSpec, refuse: bool }
    impl FamilyModel for Native {
        fn spec(&self) -> &spec::ModelSpec { &self.spec }
        fn placement(&self, _: &PlanInput, _: &mut PlanReport, _: &mut layout::LayoutOptions, _: ExpertPlacement)
            -> Option<anyhow::Result<cuteafd_core::memory_layout::MemoryLayout>> {
            Some(if self.refuse { Err(anyhow::anyhow!("native test refusal")) } else {
                Ok(cuteafd_core::memory_layout::MemoryLayout { devices: vec![], pool_tokens: 123456,
                    waste: vec![], notes: vec!["native hook sentinel".into()] })
            })
        }
    }
    let dir = snapshot(mimo_flash_config(), &mimo_flash_tensors());
    let input = BudgetedPlanInput::open(dir.path()).unwrap();
    let mut report = input.plan(&PlanOptions::default()).unwrap();
    let native = Native { spec: report.spec.clone().unwrap(), refuse: false };
    // An unknown family has no adapter of its own. The sentinel can only
    // come from the hook, independent of any registered family's dispatch.
    report.family = Some("test_native_placement".into());
    let mut options = layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default() };
    let memory = family_layout(&native, input.raw(), &mut report, &mut options, ExpertPlacement::Local).unwrap();
    assert_eq!(memory.pool_tokens, 123456);
    assert_eq!(memory.notes, ["native hook sentinel"]);
    let refusal = Native { refuse: true, ..native };
    let memory = family_layout(&refusal, input.raw(), &mut report, &mut options, ExpertPlacement::Local).unwrap();
    assert!(memory.devices.is_empty());
    assert!(!report.fits && !report.placement_supported);
    assert!(report.hints.iter().any(|hint| hint.what.contains("native test refusal")));
}

#[test]
fn declared_numerics_report_preserves_optimizations_and_names_pending_kernel() {
    use checkpoint::ModuleNumerics;
    let modules = BTreeMap::from([("mtp.layers.0.mlp.experts.0.down_proj".into(), ModuleNumerics::W8A8)]);
    let deviations = numerics_deviations("qwen4", &modules);
    assert_eq!(deviations.len(), 1);
    assert!(deviations[0].contains("deviation from declared W8A8, kernel pending"));
    assert!(numerics_deviations("glm5", &modules).is_empty());
    assert!(numerics_deviations("qwen4", &BTreeMap::new()).is_empty());
    let options = PlanOptions::default();
    assert!(precision_optimizations("qwen4", &options).is_empty());
    let defaults = precision_optimizations("glm5_flash", &options);
    assert!(!defaults.iter().any(|text| text.contains("KDA")));
    assert!(defaults.iter().any(|text| text.contains("head:")));
    let options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
        glmf_representation: cuteafd_loader_glm5_flash::families::glm5_flash::resident::GlmfRepresentation {
            kda_fp8: false, head: cuteafd_loader_glm5_flash::families::glm5_flash::resident::GlmfHeadFormat::Bf16, output_shard: false },
        glmf_drafter_disabled: true, ..Default::default() }), ..Default::default() };
    let overridden = precision_optimizations("glm5_flash", &options);
    assert!(!overridden.iter().any(|text| text.contains("KDA") || text.contains("head:") || text.contains("drafter:")));
}

fn snapshot(config: Value, tensors: &[Tensor]) -> tempfile::TempDir {
    snapshot_tp(config, tensors, None)
}

fn snapshot_tp(config: Value, tensors: &[Tensor], tp: Option<usize>) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    write_snapshot(dir.path(), &config, tensors, tp);
    dir
}

/// One Qwen layer with all 512 EXL3 experts and its storage map.
fn qwen_snapshot(bits: usize) -> tempfile::TempDir {
    let (mut tensors, manifest) = qwen4_exl3(1, bits);
    let mut config = qwen4_config(1);
    config["quantization_config"] = exl3_compact(bits);
    tensors.extend(qwen4_coordinator(&config, false));
    let dir = snapshot(config, &tensors);
    write_quantize_config(dir.path(), &manifest);
    dir
}

#[test]
fn native_mtp_selection_preserves_checkpoint_ownership() {
    use spec::DraftOwnership;
    for family in family_registry::registry().iter().filter(|family| family.id() != "step5") {
        for selected in ["off", "mtp", "dspark", "dflash2", "unknown"] {
            let previous = match (family.id(), selected) {
                ("mimo_v2" | "qwen4" | "qwen4_moe" | "qwen3_5" | "nemochonk", "mtp") => DraftOwnership::NativeMtp,
                // Mistral Large 4's mtp_dspark ships in its own checkpoint.
                ("deepseek_v4" | "deepseek_v41" | "mistral_large4" | "minimax_m3" | "inkling2" | "inkling2_mini"
                    | "ernie55_flash", "dspark") => DraftOwnership::BundledDspark,
                _ => DraftOwnership::None,
            };
            assert_eq!(DraftOwnership::selected(family.id(), selected), previous,
                "{} {selected}", family.id());
        }
    }
}

fn assert_pre_step5_role_sets_unchanged(checkpoint: &Checkpoint) {
    use files::{required_tensors, ReadRole};
    use spec::DraftOwnership;
    let family = family_registry::detect(checkpoint).unwrap();
    assert_ne!(family.id(), "step5");
    let model = family.open(checkpoint).unwrap();
    for role in [ReadRole::Coordinator { local_experts: false, speculator: false },
        ReadRole::Coordinator { local_experts: false, speculator: true },
        ReadRole::Coordinator { local_experts: true, speculator: true },
        ReadRole::Spark { rank: 0, world: 4 }, ReadRole::Drafter, ReadRole::ExternalDrafter,
        ReadRole::Vision, ReadRole::Audio] {
        // Freeze the ownership selection before Step-5 was added, independently
        // of the current selector used by required_tensors.
        let previous = match role {
            ReadRole::Coordinator { speculator: true, .. } | ReadRole::Drafter => match family.id() {
                "mimo_v2" | "qwen4" => DraftOwnership::NativeMtp,
                "deepseek_v4" | "deepseek_v41" => DraftOwnership::BundledDspark,
                _ => DraftOwnership::None,
            },
            _ => DraftOwnership::None,
        };
        let before = checkpoint.tensor_names().filter(|name| {
            let Some(tensor) = family.classify(model.spec(), name) else { return false };
            if !previous.includes(tensor.component) { return false; }
            match role {
                ReadRole::Coordinator { local_experts, speculator } => match tensor.component {
                    Component::RoutedExpert => local_experts,
                    Component::Speculator | Component::SpeculatorExpert => speculator,
                    Component::Vision | Component::Audio => false,
                    _ => true,
                },
                ReadRole::Spark { .. } => tensor.component == Component::RoutedExpert,
                ReadRole::Drafter => matches!(tensor.component, Component::Speculator | Component::SpeculatorExpert),
                ReadRole::ExternalDrafter => false,
                ReadRole::Vision => tensor.component == Component::Vision,
                ReadRole::Audio => tensor.component == Component::Audio,
            }
        }).map(str::to_owned).collect::<std::collections::BTreeSet<_>>();
        let after = required_tensors(checkpoint, role).unwrap();
        assert_eq!(serde_json::to_vec(&before).unwrap(), serde_json::to_vec(&after).unwrap(),
            "{} {role:?}: resident tensor sets must remain byte-identical", family.id());
    }
}

fn unused_checkpoint_draft_bytes(config: Value, native: Tensor, v4: bool) {
    use spec::DraftOwnership;
    use files::{required_tensors, ReadRole};
    let dir = tempfile::tempdir().unwrap();
    let expert_name = if native.0.starts_with("mtp.0.") {
        "mtp.0.ffn.experts.0.w1.weight".to_owned()
    } else {
        let prefix = native.0.strip_suffix("enorm.weight").unwrap();
        format!("{prefix}mlp.experts.0.gate_proj.weight")
    };
    let natives = [native, t(expert_name, "BF16", &[128, 128])];
    if v4 {
        write_v4_snapshot(dir.path());
        let config: Value = serde_json::from_slice(&std::fs::read(dir.path().join("config.json")).unwrap()).unwrap();
        write_snapshot(dir.path(), &config, &natives, None);
    } else { write_snapshot(dir.path(), &config, &natives, None); }
    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    assert_pre_step5_role_sets_unchanged(&checkpoint);
    let family = family_registry::detect(&checkpoint).unwrap();
    for selected in ["off", "dflash2"] {
        let ownership = DraftOwnership::selected(family.id(), selected);
        assert!(!ownership.uses_checkpoint());
        let report = plan(dir.path(), &PlanOptions { draft_ownership: Some(ownership), ..Default::default() }).unwrap();
        let draft: Vec<_> = report.components.iter().filter(|c|
            matches!(c.component, Component::Speculator | Component::SpeculatorExpert)).collect();
        assert!(!draft.is_empty(), "native fixture must be classified for {}", family.id());
        assert!(draft.iter().all(|c| c.bytes == 0 && c.status == Status::Disabled));
        for role in [ReadRole::Coordinator { local_experts: true, speculator: false }, ReadRole::Spark { rank: 0, world: 4 }] {
            let required = required_tensors(&checkpoint, role).unwrap();
            assert!(natives.iter().all(|tensor| !required.contains(&tensor.0)));
        }
    }
    if matches!(family.id(), "deepseek_v4" | "deepseek_v41" | "mimo_v2" | "qwen4") {
        let selected = if matches!(family.id(), "deepseek_v4" | "deepseek_v41") { "dspark" } else { "mtp" };
        let ownership = DraftOwnership::selected(family.id(), selected);
        assert!(ownership.uses_checkpoint());
        let report = plan(dir.path(), &PlanOptions { draft_ownership: Some(ownership), ..Default::default() }).unwrap();
        assert!(report.components.iter().any(|c| c.component == Component::Speculator && c.bytes > 0));
        let required = required_tensors(&checkpoint, ReadRole::Coordinator { local_experts: false, speculator: true }).unwrap();
        assert!(natives.iter().all(|tensor| required.contains(&tensor.0)));
    }
}

#[test]
fn glm5_unused_native_draft_bytes_are_absent() {
    unused_checkpoint_draft_bytes(glm5_config(), t("model.layers.78.enorm.weight", "BF16", &[128]), false);
}
#[test]
fn glmf_unused_native_draft_bytes_are_absent() {
    unused_checkpoint_draft_bytes(glm5_flash_config(4), t("model.language_model.layers.4.enorm.weight", "BF16", &[128]), false);
}
#[test]
fn mimo_unused_native_draft_bytes_are_absent() {
    unused_checkpoint_draft_bytes(mimo_flash_config(), t("model.mtp.layers.0.enorm.weight", "BF16", &[128]), false);
}
#[test]
fn bundled_mimo_dflash_default_does_not_charge_native_mtp() {
    let native = t("model.mtp.layers.0.enorm.weight", "BF16", &[128]);
    let dir = snapshot(mimo_flash_config(), &[native]);
    std::fs::create_dir(dir.path().join("dflash")).unwrap();
    let report = plan(dir.path(), &PlanOptions::default()).unwrap();
    let draft = component(&report, Component::Speculator);
    assert_eq!(draft.bytes, 0);
    assert_eq!(draft.status, Status::Disabled);
}

#[test]
fn qwen_unused_native_draft_bytes_are_absent() {
    unused_checkpoint_draft_bytes(qwen4_config(4), t("mtp.layers.0.enorm.weight", "BF16", &[128]), false);
}
#[test]
fn v4_unused_native_draft_bytes_are_absent_and_selected_dspark_stays() {
    unused_checkpoint_draft_bytes(json!({}), t("mtp.0.main_norm.weight", "BF16", &[4096]), true);
}
#[test]
fn v4_selected_dspark_accepts_native_operands_and_rejects_unsupported_ones() {
    let dir = tempfile::tempdir().unwrap();
    write_v4_snapshot_with_dspark(dir.path(), 1);
    let options = PlanOptions { draft_ownership: Some(spec::DraftOwnership::selected("deepseek_v4", "dspark")),
        ..sparks(4) };
    let report = plan(dir.path(), &options).unwrap();
    for which in [Component::Speculator, Component::SpeculatorExpert] {
        let draft = component(&report, which);
        assert!(draft.bytes > 0);
        assert_ne!(draft.status, Status::Disabled);
        assert!(rejected(&report, which).is_empty(), "{which:?}: {:?}", rejected(&report, which));
    }
    let config: Value = serde_json::from_slice(&std::fs::read(dir.path().join("config.json")).unwrap()).unwrap();
    write_snapshot(dir.path(), &config, &[t("mtp.0.main_proj.weight", "F16", &[4096, 12288])], None);
    let rejected_report = plan(dir.path(), &options).unwrap();
    assert!(!rejected(&rejected_report, Component::Speculator).is_empty(),
        "accepting dSpark must not bypass operand capability checks");
}

#[test]
fn v41_unused_native_draft_bytes_are_absent_and_selected_dspark_stays() {
    unused_checkpoint_draft_bytes(v41_config(), t("mtp.0.main_norm.weight", "BF16", &[5120]), false);
}

fn sparks(ranks: usize) -> PlanOptions {
    PlanOptions { placement: ExpertPlacement::from_spark_ranks(ranks),
        inventory_host_memory: Some(SimulatedHost::raptor().host_ram),
        // Fixtures compare repeated plans, independent of concurrent host allocations.
        mapped_scale_host_budget_bytes: Some(64 << 30), ..PlanOptions::default() }
}

fn component(report: &PlanReport, component: Component) -> &ComponentPlan {
    report.components.iter().find(|c| c.component == component).unwrap_or_else(|| panic!("{component:?}"))
}

fn rejected(report: &PlanReport, which: Component) -> Vec<String> {
    component(report, which).rejections.iter().map(|r| format!("{}: {}", r.tensor, r.reason)).collect()
}

/// Detects one group from (suffix, dtype, shape) members.
fn detect_group(stem: &str, members: &[(&str, &'static str, &[usize])]) -> Result<QuantOperand, Malformed> {
    let tensors: Vec<Tensor> = members
        .iter()
        .map(|(suffix, dtype, shape)| t(if suffix.is_empty() { stem.to_string() } else { format!("{stem}.{suffix}") },
            dtype, shape))
        .collect();
    let dir = tempfile::tempdir().unwrap();
    write_safetensors(&dir.path().join("x.safetensors"), &tensors);
    let tensors: Vec<checkpoint::CheckpointTensor> = cuteafd_loader_io::read_safetensors_metadata(&dir.path().join("x.safetensors"))
        .unwrap()
        .into_iter()
        .map(|meta| checkpoint::CheckpointTensor { shard: "x".into(), meta })
        .collect();
    let groups = format::group_by_stem(&tensors);
    assert_eq!(groups.len(), 1, "{:?}", groups.keys().collect::<Vec<_>>());
    format::detect(groups.values().next().unwrap())
}

fn v41_config() -> Value {
    json!({
        "architectures": ["DeepseekV41ForCausalLM"],
        "text_config": {
            "hidden_size": 5120, "vocab_size": 128, "num_hidden_layers": 2,
            "n_routed_experts": 384, "num_experts_per_tok": 6, "moe_intermediate_size": 2304,
            "n_shared_experts": 1, "compress_ratios": [0, 2], "scoring_func": "sqrtsoftplus",
            "engram_layer_ids": [1]
        }
    })
}

fn strict_v41_snapshot(nvfp4: bool) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    if nvfp4 { write_v41_nvfp4_snapshot(dir.path()); }
    else { write_v41_snapshot(dir.path()); }
    write_v41_workspaces(dir.path());
    dir
}

fn v41_workspace(dir: &std::path::Path) -> Option<std::path::PathBuf> {
    Some(dir.join("share/PROGRAMS.json"))
}

#[test]
fn deepseek_v41_components_formats_and_placement() {
    let dir = snapshot(
        v41_config(),
        &[
            t("embed.weight", "BF16", &[128, 5120]),
            t("head.weight", "BF16", &[128, 5120]),
            t("norm.weight", "BF16", &[5120]),
            t("layers.0.attn.wq_a.weight", "F8_E4M3", &[64, 5120]),
            t("layers.0.attn.wq_a.scale", "F8_E8M0", &[2, 160]),
            t("layers.0.attn.attn_sink", "F32", &[4]),
            t("layers.1.attn.indexer.wq_b.weight", "F8_E4M3", &[64, 64]),
            t("layers.1.attn.indexer.wq_b.scale", "F8_E8M0", &[2, 2]),
            t("layers.0.ffn.gate.weight", "BF16", &[384, 5120]),
            t("layers.0.ffn.experts.0.w1.weight", "I8", &[2304, 2560]),
            t("layers.0.ffn.experts.0.w1.scale", "F8_E8M0", &[2304, 160]),
            t("layers.1.engram.embed.weight", "F8_E4M3", &[16, 64]),
            t("layers.1.engram.embed.scale", "F8_E8M0", &[16, 2]),
            t("mtp.0.ffn.experts.0.w2.weight", "I8", &[5120, 1152]),
            t("mtp.0.ffn.experts.0.w2.scale", "F8_E8M0", &[5120, 72]),
        ],
    );
    let report = plan(dir.path(), &PlanOptions::default()).unwrap();
    assert_eq!(report.family.as_deref(), Some("deepseek_v41"));
    assert!(report.unclassified.is_empty(), "{:?}", report.unclassified);
    assert_eq!(component(&report, Component::RoutedExpert).owner, Owner::SparkSliced);
    assert!(component(&report, Component::RoutedExpert).formats.contains_key("mxfp4-g32"));
    assert!(component(&report, Component::Attention).formats.contains_key("fp8-block32x32/ue8m0"));
    assert_eq!(component(&report, Component::MappedTable).owner, Owner::HostMapped);
    assert!(component(&report, Component::MappedTable).formats.contains_key("fp8-block1x32/ue8m0"));
    assert_eq!(component(&report, Component::SpeculatorExpert).owner, Owner::Rtx);
    assert_eq!(report.experts.as_ref().unwrap().spark_worlds, (2..=8).collect::<Vec<_>>());
    assert!(!report.executable());
    assert!(report.hints.iter().any(|h| h.what.contains("native placement refused")));
}

#[test]
fn strided_engram_preload_plan_counts_two_logical_maps_and_all_part_bytes() {
    let mut config = v41_config();
    let mut parts = serde_json::Map::new();
    let mut tensors = Vec::new();
    for layer in [1, 14] {
        let declarations: Vec<_> = [3, 5, 2].into_iter().enumerate().map(|(part, rows)| {
            let name = format!("layers.{layer}.engram.embed.strided_{part:05}");
            tensors.push((name.clone(), "U8", vec![rows, 264]));
            json!({"tensor": name, "rows": rows})
        }).collect();
        parts.insert(layer.to_string(), json!(declarations));
    }
    config["engram_storage"] = json!({"layout":"fp8_row_interleaved_v1", "weight_bytes":256,
        "scale_bytes":8, "tensor_suffix":"strided", "parts":parts});
    let dir = snapshot(config, &tensors);
    let bytes = 2 * 10 * 264;
    for (cap, host, count) in [(0, bytes, 0), (bytes - 1, bytes, 0),
        (bytes, bytes - 1, 0), (bytes, bytes, 2)] {
        let report = plan(dir.path(), &PlanOptions {
            mapped_scale_preload: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(cap),
            mapped_scale_host_budget_bytes: Some(host), ..Default::default() }).unwrap();
        let p = &report.mapped_placement;
        assert_eq!((p.mapped, p.preloaded, p.scale_bytes, p.table_bytes), (2 - count, count, 0, bytes));
        assert_eq!(p.preloaded_bytes, if count == 2 { bytes } else { 0 });
        assert_eq!(report.bytes_by_owner.get("host-preloaded").copied().unwrap_or(0), p.preloaded_bytes);
        assert!(report.hints.iter().all(|h| !h.what.contains("strided engram")), "{:?}", report.hints);
    }
}

#[test]
fn strided_engram_planner_detects_headers_and_requires_matching_config() {
    let mut config = v41_config();
    config["engram_storage"] = serde_json::json!({"layout": "fp8_row_interleaved_v1",
        "weight_bytes": 256, "scale_bytes": 8, "tensor_suffix": "strided", "parts": {
            "1": [{"tensor":"layers.1.engram.embed.strided_00000", "rows":7},
                  {"tensor":"layers.1.engram.embed.strided_00001", "rows":9}],
            "14": [{"tensor":"layers.14.engram.embed.strided_00000", "rows":1}]}});
    let dir = snapshot(config.clone(), &[t("layers.1.engram.embed.strided_00000", "U8", &[7, 264]),
        t("layers.1.engram.embed.strided_00001", "U8", &[9, 264])]);
    let report = plan(dir.path(), &PlanOptions::default()).unwrap();
    let mapped = component(&report, Component::MappedTable);
    assert_eq!(mapped.bytes, 16 * 264);
    assert!(mapped.formats.contains_key("fp8-strided264/ue8m0"));
    assert_eq!(report.mapped_placement.mapped, 1);
    assert_eq!(report.mapped_placement.scale_bytes, 0);
    assert!(report.hints.iter().all(|h| !h.what.contains("strided engram")), "{:?}", report.hints);
    // Matching total bytes cannot hide a changed part boundary.
    let changed = snapshot(config.clone(), &[t("layers.1.engram.embed.strided_00000", "U8", &[8, 264]),
        t("layers.1.engram.embed.strided_00001", "U8", &[8, 264])]);
    let changed_report = plan(changed.path(), &PlanOptions::default()).unwrap();
    assert!(changed_report.hints.iter().any(|h| h.what.contains("strided engram")));
    for (cfg, shape) in [(v41_config(), vec![16, 264]), (config, vec![16, 263])] {
        let dir = snapshot(cfg, &[t("layers.1.engram.embed.strided_00000", "U8", &shape)]);
        let report = plan(dir.path(), &PlanOptions::default()).unwrap();
        assert!(report.hints.iter().any(|h| h.what.contains("strided engram")), "{:?}", report.hints);
    }
}

#[test]
fn v41_tp3_tp6_layout_charges_packed_residency_and_bf16_rings() {
    use cuteafd_core::memory_layout::{Category, DeviceKind};
    for nvfp4 in [false, true] {
        let dir = strict_v41_snapshot(nvfp4);
        let input = testing::BudgetedPlanInput::open(dir.path()).unwrap();
        let catalog = crate::read_expert_catalog(dir.path()).unwrap();
        for (ranks, gpus) in [(3, 1), (4, 1), (6, 2)] {
            let options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus], onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(1)),
                workspace_manifest: v41_workspace(dir.path()),
                pool_tokens: Some(2_097_152), ..Default::default()
            }), ..sparks(ranks) };
            let report = input.plan(&options).unwrap();
            assert!(report.placement_supported, "{}", render(&report));
            let memory = report.memory_layout.as_ref().unwrap();
            let experts = report.experts.as_ref().unwrap();
            assert_eq!(experts.package, if nvfp4 { "v41:nvfp4 (expertd-native)" }
                else { "v41:mxfp4 (expertd-native)" });
            let packed = |tp: u64| {
                let (hidden, logical, experts) = (5120u64, 2304 / tp, 384u64);
                let stored = if nvfp4 { logical.div_ceil(128) * 128 } else {
                    cuteafd_core::mxfp4_layouts::stored_width(hidden as usize, logical as usize).unwrap() as u64
                };
                if nvfp4 { experts * (3 * hidden * stored * 9 / 16 + 16) }
                else {
                    let payloads = hidden * stored + hidden * stored / 2;
                    // One base byte plus a uint16 per K128 block, per stored row.
                    let gate_up = 2 * stored * (1 + 2 * (hidden / 128));
                    let down = hidden * (1 + 2 * logical.div_ceil(128));
                    experts * (payloads + gate_up + down)
                }
            };
            for device in &memory.devices {
                match device.kind {
                    DeviceKind::Spark => {
                        assert_eq!(device.by_category()[&Category::Experts], packed(ranks as u64) * 39);
                        let rings = device.items.iter().find(|item| item.group == "rdma rings").unwrap();
                        let ingress = if nvfp4 { cuteafd_core::SparkIngress::Bf16 }
                            else { cuteafd_core::SparkIngress::Fp8K32 };
                        // Only the prefill link needs the full unit. Each decode lane
                        // carries at most the resolved decode rows in that unit.
                        let prefill = cuteafd_core::SparkEndpoint { ring_depth: None,
                            capacity: report.prefill_unit_rows.unwrap() as u32,
                            ingress, partial_reply_bytes: None };
                        let decode = cuteafd_core::SparkEndpoint {
                            capacity: report.decode_rows.min(prefill.capacity), ..prefill
                        };
                        let mut endpoints = vec![decode; usize::from(report.decode_lanes)];
                        endpoints.push(prefill);
                        let configured = layout::configured_spark_rings().unwrap();
                        assert_eq!(rings.bytes, endpoints.iter().map(|endpoint| endpoint.ring_bytes(
                            cuteafd_core::ExpertGeometry::DEEPSEEK_V41, configured).unwrap() as u64).sum::<u64>());
                    }
                    DeviceKind::Rtx => {
                        let local = device.items.iter().find(|item| item.group == "routed experts").unwrap();
                        let (costs, workspace) = cuteafd_loader_deepseek::placement::families::deepseek_v41::expert_inventory(
                            &catalog, &dir.path().join("share/PROGRAMS.json"),
                            report.prefill_unit_rows.unwrap(), gpus, 188, report.prefill_waves.unwrap() as usize,
                            report.prefill_waves.unwrap() * report.prefill_unit_rows.unwrap(),
                            u64::from(report.decode_rows), report.decode_lanes, Default::default(), Default::default()).unwrap();
                        let cost = if gpus == 1 { costs[0].whole } else { costs[0].half[device.index as usize] };
                        assert_eq!(cost.resident, packed(gpus as u64));
                        assert_eq!(local.bytes, cost.resident + cost.staging + workspace.iter().sum::<u64>());
                    }
                    _ => {}
                }
            }
        }
    }
}

#[test]
fn v41_rejects_an_unsupported_expert_format_with_a_hint() {
    let dir = snapshot(
        v41_config(),
        &[t("embed.weight", "BF16", &[128, 5120]), t("layers.0.ffn.experts.0.w1.weight", "BF16", &[2304, 5120])],
    );
    let report = plan(dir.path(), &PlanOptions::default()).unwrap();
    assert_eq!(component(&report, Component::RoutedExpert).status, Status::MissingKernel);
    assert!(!report.executable());
    assert!(report.hints.iter().any(|hint| hint.what.contains("routed_expert")));
    assert!(rejected(&report, Component::RoutedExpert)[0].starts_with("layers.0.ffn.experts.0.w1: "));
}

#[test]
fn unknown_architecture_is_reported_not_fatal() {
    let dir = snapshot(json!({"architectures": ["SomethingNew"], "model_type": "new"}), &[t("w", "BF16", &[2])]);
    for layout in [None, Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default() })] {
        let report = plan(dir.path(), &PlanOptions { layout, ..Default::default() }).unwrap();
        assert!(report.family.is_none());
        assert!(!report.fits);
        assert!(!report.placement_supported);
        assert!(!report.executable()); // --require-ready uses this verdict.
        assert!(report.memory_layout.is_none());
        assert!(report.hints[0].what.contains("SomethingNew"));
        assert!(report.hints[0].how.contains("Family"));
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["fits"], false);
        assert_eq!(json["placement_supported"], false);
        assert_eq!(json["family"], Value::Null);
    }
}

// --- R06: lossless formats and the loaders' tensor contracts ---------------

/// The review's observation: an E5M2 expert and an EXL3 trellis without its
/// companions planned as ready. Both are now unsupported, by tensor name.
#[test]
fn observed_e5m2_and_incomplete_exl3_are_ready() {
    let dir = snapshot(glm5_config(), &glm5_tensors(|name, n, k| {
        if name.ends_with("gate_proj") {
            vec![t(format!("{name}.weight"), "F8_E5M2", &[n, k]), t(format!("{name}.weight_scale_inv"), "F32",
                &[n / 128, k / 128])]
        } else if name.ends_with("up_proj") {
            vec![t(format!("{name}.trellis"), "I16", &[k / 16, n / 16, 64])]
        } else {
            fp8(name, n, k, None)
        }
    }));
    let report = plan(dir.path(), &PlanOptions::default()).unwrap();
    let experts = component(&report, Component::RoutedExpert);
    assert_eq!(experts.status, Status::MissingKernel, "{}", render(&report));
    // Two operands, and the expert staging's own refusal of the E5M2 weight.
    assert_eq!(experts.rejected, 3);
    let reasons = rejected(&report, Component::RoutedExpert);
    assert!(reasons[0].starts_with("routed experts (read_expert_catalog): ") && reasons[0].contains("expected E4M3"),
        "{reasons:?}");
    assert!(reasons.iter().any(|r| r.starts_with("model.layers.1.mlp.experts.0.gate_proj: ") && r.contains("fp8e5m2")),
        "{reasons:?}");
    assert!(reasons.iter().any(|r| r.starts_with("model.layers.1.mlp.experts.0.up_proj.") && r.contains("missing EXL3")),
        "{reasons:?}");
    assert!(experts.formats.contains_key("fp8e5m2-block128x128/f32") && experts.formats.contains_key("malformed"));
    assert!(!report.executable());
}

#[test]
fn e4m3_and_e5m2_are_distinct_operands() {
    let e4m3 = detect_group("w", &[("weight", "F8_E4M3", &[256, 256]), ("weight_scale_inv", "F32", &[2, 2])]).unwrap();
    let e5m2 = detect_group("w", &[("weight", "F8_E5M2", &[256, 256]), ("weight_scale_inv", "F32", &[2, 2])]).unwrap();
    assert_eq!(e4m3.encoding, Encoding::E4m3);
    assert_eq!(e5m2.encoding, Encoding::E5m2);
    assert_ne!(e4m3.label(), e5m2.label());
    assert!(e4m3.is_fp8_block(128, &[ScaleEncoding::F32]) && !e5m2.is_fp8_block(128, &[ScaleEncoding::F32]));
    // Scale encodings stay distinct too: E8M0 grids are not FP32 grids.
    let ue8m0 = detect_group("w", &[("weight", "F8_E4M3", &[256, 256]), ("scale", "F8_E8M0", &[2, 2])]).unwrap();
    assert!(ue8m0.is_fp8_block(128, &[ScaleEncoding::Ue8m0]) && !ue8m0.is_fp8_block(128, &[ScaleEncoding::F32]));
    // Both rows of a GLM routed expert: E4M3 accepted, E5M2 rejected.
    let dir = snapshot(glm5_config(), &glm5_tensors(|name, n, k| fp8(name, n, k, None)));
    let report = plan(dir.path(), &PlanOptions::default()).unwrap();
    assert!(report.executable(), "{}", render(&report));
}

#[test]
fn glm5_local_contract_distinguishes_tp2_prefix_from_standalone_placement() {
    let dir = snapshot(glm5_config(), &glm5_tensors(|name, n, k| fp8(name, n, k, None)));
    let report = plan(dir.path(), &PlanOptions::default()).unwrap();
    let reason = report.experts.as_ref().unwrap().local.as_ref().unwrap_err();
    assert!(reason.contains("solver-selected local RTX TP2 prefix"), "{reason}");
    assert!(reason.contains("not standalone --local-experts placement"), "{reason}");
    assert!(!reason.contains("has no local expert path"), "{reason}");
}

#[test]
fn glm5_layout_explicit_span_matches_the_admitted_shape() {
    let dir = snapshot(glm5_config(), &glm5_tensors(|name, n, k| fp8(name, n, k, None)));
    let plan_with = |span| {
        let options = layout::LayoutOptions { rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], context_tokens: 65536,
            prefill_rows: 4096, prefill_lanes: 2, prefill_span_rows: span, glm5_drafter_disabled: true,
            host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default() };
        plan(dir.path(), &PlanOptions { layout: Some(options),
            attention_placement: Some(cuteafd_loader_placement::placement::AttentionPlacement::Heads), ..sparks(4) }).unwrap()
    };
    let (default, explicit) = (plan_with(None), plan_with(Some(8192)));
    assert_eq!(default.prefill_span_rows, Some(8192));
    assert_eq!((explicit.prefill_unit_rows, explicit.prefill_waves, explicit.prefill_span_rows),
        (Some(4096), Some(2), Some(8192)));
    assert_eq!(default.memory_layout.unwrap().pool_tokens, explicit.memory_layout.unwrap().pool_tokens,
        "an explicit matching span must preserve admission");
}

#[test]
fn glm5_attention_auto_requires_complete_context_programs() {
    use cuteafd_loader_glm5::placement::families::glm5 as glm;
    use cuteafd_loader_placement::placement::AttentionPlacement;
    let config = glm5_config();
    let cfg = cuteafd_loader_glm5::families::glm5::GlmDsaConfig::from_hf(&config).unwrap();
    let dir = snapshot(config, &glm5_tensors(|name, n, k| fp8(name, n, k, None)));
    let mut names = Vec::new();
    for (capacity, mode) in [("m64", "decode"), ("m4096", "prefill")] {
        for prefix in ["glm", "glm2"] {
            let divisor = if prefix == "glm2" { 2 } else { 1 };
            names.extend([format!("{prefix}_producer_{capacity}"),
                format!("{prefix}_sparse_mla_{mode}_{capacity}"), format!("{prefix}_o_{capacity}"),
                format!("{prefix}_ffn_i{}_{capacity}", cfg.moe_intermediate / divisor),
                format!("{prefix}_ffn_i{}_{capacity}", cfg.dense_intermediate / divisor)]);
        }
        names.extend([format!("glm_index_producer_{capacity}"), format!("glm_index_topk_{mode}_{capacity}")]);
    }
    let context: Vec<String> = glm::CONTEXT_PROGRAMS.iter().map(|n| format!("glm_{n}"))
        .chain(["glm_paged_staging_gather_kv".to_string()]).collect();
    names.extend(context.iter().cloned());
    names.extend(["glm_sparse_mla_partial_h0_s1_m64", "glm_sparse_mla_partial_h32_s1_m64"].map(str::to_string));
    let path = dir.path().join("PROGRAMS.json");
    // Both partials and every primitive are required for Context. Auto falls
    // back to whole-layer attention; explicit Context still fails closed.
    let missing = std::iter::once(None).chain(names.iter().filter(|name|
        context.contains(name) || name.starts_with("glm_sparse_mla_partial_"))
        .map(|name| Some(name.as_str()))).chain([Some("no-manifest")]);
    for omitted in missing {
        let programs: Vec<_> = names.iter().filter(|name| omitted != Some(name.as_str()))
            .map(|name| json!({"name": name, "scratch_bytes_at_capacity": {"scratch": 4096}})).collect();
        let manifest = json!({"capacities": {"max_context": 65536}, "programs": programs});
        std::fs::write(&path, manifest.to_string()).unwrap();
        for gpus in [1, 2] {
            let options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus],
                context_tokens: 65536, pool_tokens: Some(65536), glm5_drafter_disabled: true,
                workspace_manifest: Some(if omitted == Some("no-manifest") { dir.path().join("absent.json") }
                    else { path.clone() }), ..Default::default()
            }), ..sparks(4) };
            let auto = plan(dir.path(), &options).unwrap();
            let heads = plan(dir.path(), &PlanOptions {
                attention_placement: Some(AttentionPlacement::Heads), ..options.clone()
            }).unwrap();
            let layers = plan(dir.path(), &PlanOptions {
                attention_placement: Some(AttentionPlacement::Layers), ..options.clone()
            }).unwrap();
            if gpus == 2 {
                assert!(layers.executable(), "layers, omitted {omitted:?}: {}", render(&layers));
                assert_eq!(layers.attention_placement, AttentionPlacement::Layers);
            } else {
                assert!(!layers.executable(), "one GPU cannot run layers");
            }
            // Heads runs whatever the manifest holds.
            assert!(heads.executable(), "omitted {omitted:?}, gpus {gpus}: {}", render(&heads));
            assert_eq!(heads.attention_placement, AttentionPlacement::Heads);
            let context = plan(dir.path(), &PlanOptions {
                attention_placement: Some(AttentionPlacement::Context), ..options.clone()
            }).unwrap();
            if gpus == 1 {
                // One GPU is always heads; an explicit context is refused at plan time.
                assert!(auto.executable(), "omitted {omitted:?}: {}", render(&auto));
                assert_eq!(auto.attention_placement, AttentionPlacement::Heads);
                assert_eq!(auto.memory_layout, heads.memory_layout);
                assert!(context.config_error.as_deref().is_some_and(|error| error.contains("context")),
                    "omitted {omitted:?}: {}", render(&context));
            } else if omitted.is_none() {
                // The manifest carries every program: auto and context agree.
                assert!(auto.executable() && context.executable(), "{}", render(&auto));
                assert_eq!(auto.attention_placement, AttentionPlacement::Context);
                assert_eq!(auto.memory_layout, context.memory_layout);
            } else {
                assert!(auto.executable(), "omitted {omitted:?}, gpus {gpus}: {}", render(&auto));
                assert_eq!(auto.attention_placement, AttentionPlacement::Layers);
                assert_eq!(auto.solver_placement, layers.solver_placement);
                assert_eq!(auto.memory_layout.as_ref().unwrap().devices,
                    layers.memory_layout.as_ref().unwrap().devices);
                assert!(auto.memory_layout.as_ref().unwrap().notes.iter().any(|note|
                    note.starts_with("auto attention fallback: layers")));
                assert!(!context.executable() && !context.placement_supported);
                assert_eq!(context.attention_placement, AttentionPlacement::Context);
                assert!(context.memory_layout.as_ref().unwrap().notes.iter().any(|note|
                    note.contains("context-split programs") && note.contains("glm_dsa_candidate_merge")),
                    "omitted {omitted:?}, gpus {gpus}: {}", render(&context));
            }
        }
    }
}

#[test]
fn glm5_heads_pool_refusal_reports_heads_not_context() {
    use cuteafd_loader_placement::placement::AttentionPlacement;
    let config = glm5_config();
    let cfg = cuteafd_loader_glm5::families::glm5::GlmDsaConfig::from_hf(&config).unwrap();
    let dir = snapshot(config, &glm5_tensors(|name, n, k| fp8(name, n, k, None)));
    // A manifest without the context programs plus an explicit heads request:
    // the heads solve refuses a pool past the device budget, and the report must
    // name heads (the mode actually attempted), never context (#202).
    let mut names = Vec::new();
    for (capacity, mode) in [("m64", "decode"), ("m4096", "prefill")] {
        for prefix in ["glm", "glm2"] {
            let divisor = if prefix == "glm2" { 2 } else { 1 };
            names.extend([format!("{prefix}_producer_{capacity}"),
                format!("{prefix}_sparse_mla_{mode}_{capacity}"), format!("{prefix}_o_{capacity}"),
                format!("{prefix}_ffn_i{}_{capacity}", cfg.moe_intermediate / divisor),
                format!("{prefix}_ffn_i{}_{capacity}", cfg.dense_intermediate / divisor)]);
        }
        names.extend([format!("glm_index_producer_{capacity}"), format!("glm_index_topk_{mode}_{capacity}")]);
    }
    let programs: Vec<_> = names.iter().map(|name|
        json!({"name": name, "scratch_bytes_at_capacity": {"scratch": 4096}})).collect();
    std::fs::write(dir.path().join("PROGRAMS.json"),
        json!({"capacities": {"max_context": 1_048_576}, "programs": programs}).to_string()).unwrap();
    let options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
        rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2],
        context_tokens: 1_048_576, pool_tokens: Some(1 << 40), glm5_drafter_disabled: true,
        workspace_manifest: Some(dir.path().join("PROGRAMS.json")), ..Default::default()
    }), attention_placement: Some(AttentionPlacement::Heads), ..sparks(0) };
    let report = plan(dir.path(), &options).unwrap();
    assert!(!report.executable(), "{}", render(&report));
    assert!(!report.placement_supported, "{}", render(&report));
    assert_eq!(report.attention_placement, AttentionPlacement::Heads);
    let notes = &report.memory_layout.as_ref().unwrap().notes;
    assert!(notes.iter().any(|note| note == "attention placement heads"), "{}", render(&report));
    assert!(!notes.iter().any(|note| note.contains("placement context")), "{}", render(&report));
    let hint = report.hints.iter().find(|hint| hint.what.contains("GLM placement")).unwrap();
    assert!(hint.how.contains("heads") && !hint.how.contains("Use supported heads attention"), "{}", hint.how);
}

#[test]
fn malformed_trellis_and_scales_name_the_tensor() {
    let exl3 = |trellis: (&'static str, &'static [usize]), suh: &'static [usize], mcg: &'static [usize]| {
        detect_group("p", &[("trellis", trellis.0, trellis.1), ("suh", "F16", suh), ("svh", "F16", &[32]),
            ("mcg", "I32", mcg)])
    };
    let good = exl3(("I16", &[4, 2, 48]), &[64], &[]).unwrap();
    assert_eq!((good.encoding, good.logical.clone()), (Encoding::Exl3 { bits: 3 }, vec![32, 64]));
    // exllamav3 writes a scalar MCG marker, other exporters a one-element vector.
    assert_eq!(exl3(("I16", &[4, 2, 48]), &[64], &[1]).unwrap(), good);
    let cases: [(Result<QuantOperand, Malformed>, &str, &str); 10] = [
        (exl3(("I16", &[4, 96]), &[64], &[]), "p.trellis", "rank 2"),
        (exl3(("I32", &[4, 2, 48]), &[64], &[]), "p.trellis", "dtype i32"),
        (exl3(("I16", &[4, 2, 40]), &[64], &[]), "p.trellis", "not 16 x bits"),
        (exl3(("I16", &[4, 2, 48]), &[48], &[]), "p.suh", "expected f16 [64]"),
        (exl3(("I16", &[4, 2, 48]), &[64], &[2]), "p.mcg", "expected i32 [] or [1]"),
        (detect_group("p", &[("trellis", "I16", &[4, 2, 48]), ("suh", "F16", &[64]), ("svh", "F16", &[32])]),
            "p.trellis", "3INST codebook"),
        (detect_group("p", &[("trellis", "I16", &[4, 2, 48]), ("suh", "F16", &[64]), ("svh", "F16", &[32]),
            ("mul1", "I32", &[]), ("mcg", "I32", &[])]), "p.mul1", "multiple EXL3 codebook markers"),
        (detect_group("p", &[("trellis", "I16", &[4, 2, 48]), ("su", "I16", &[4]), ("sv", "I16", &[2]),
            ("mcg", "I32", &[])]), "p.su", "packed EXL3 sign bitfield"),
        (detect_group("p", &[("trellis", "I16", &[4, 2, 48]), ("suh", "F16", &[64]), ("mcg", "I32", &[])]),
            "p.svh", "missing EXL3 companion"),
        (detect_group("p", &[("suh", "F16", &[64]), ("svh", "F16", &[32]), ("mcg", "I32", &[1])]),
            "p.mcg", "without a trellis"),
    ];
    for (result, tensor, reason) in cases {
        let error = result.unwrap_err();
        assert_eq!(error.tensor, tensor, "{error}");
        assert!(error.reason.contains(reason), "{error}");
    }
    // Scales: a grid that tiles neither axis, an MXFP4 grid that does not divide K, a BF16 weight with a scale.
    let bad_fp8 = detect_group("w", &[("weight", "F8_E4M3", &[256, 256]), ("weight_scale_inv", "F32", &[2, 3])]);
    assert_eq!(bad_fp8.unwrap_err().tensor, "w.weight_scale_inv");
    let bad_mx = detect_group("e", &[("weight", "U8", &[64, 96]), ("weight_scale", "U8", &[64, 5])]);
    assert!(bad_mx.unwrap_err().reason.contains("does not tile"));
    let bf16_scaled = detect_group("n", &[("weight", "BF16", &[64]), ("scale", "F32", &[1])]);
    assert_eq!(bf16_scaled.unwrap_err().tensor, "n.scale");
    let mx = detect_group("e", &[("weight", "U8", &[64, 96]), ("weight_scale", "U8", &[64, 6])]).unwrap();
    assert!(mx.is_mxfp4(32) && mx.logical == [64, 192]);
}

#[test]
fn nvfp4_operand_carries_its_global_and_input_scales() {
    let nvfp4 = detect_group("e", &[("weight", "U8", &[64, 64]), ("weight_scale", "F8_E4M3", &[64, 8]),
        ("weight_scale_2", "F32", &[]), ("input_scale", "F32", &[])]).unwrap();
    assert!(nvfp4.is_nvfp4() && nvfp4.input_scale.is_some());
    assert_eq!((nvfp4.label(), nvfp4.logical.clone()), ("nvfp4-g16".to_string(), vec![64, 128]));
    // An E4M3 per-16 grid without the FP32 global scale is not NVFP4.
    let partial = detect_group("e", &[("weight", "U8", &[64, 64]), ("weight_scale", "F8_E4M3", &[64, 8])]).unwrap();
    assert!(!partial.is_nvfp4());
}

#[test]
fn compressed_nvfp4_preserves_divisor_scales_and_rejects_modelopt_aliasing() {
    use format::{ScaleDirection, ScaleEncoding, TensorScale};
    let compressed = detect_group("e", &[("weight_packed", "U8", &[64, 64]),
        ("weight_scale", "F8_E4M3", &[64, 8]), ("weight_global_scale", "F32", &[]),
        ("input_global_scale", "F32", &[1])]).unwrap();
    assert!(compressed.is_compressed_nvfp4());
    assert!(!compressed.is_nvfp4());
    assert_eq!(compressed.logical, [64, 128]);
    assert_eq!(compressed.stored, [64, 64]);
    assert_eq!(compressed.label(), "nvfp4-g16-divisor");
    let divisor = Some(TensorScale { encoding: ScaleEncoding::F32, direction: ScaleDirection::Divide });
    assert_eq!(compressed.global_scale, divisor);
    assert_eq!(compressed.input_scale, divisor);
    assert_eq!(compressed.scale.as_ref().unwrap().direction, ScaleDirection::Multiply);
    let modelopt = detect_group("e", &[("weight", "U8", &[64, 64]),
        ("weight_scale", "F8_E4M3", &[64, 8]), ("weight_scale_2", "F32", &[]),
        ("input_scale", "F32", &[])]).unwrap();
    assert!(modelopt.is_nvfp4());
    assert!(!modelopt.is_compressed_nvfp4());
    assert_ne!(modelopt, compressed);
    assert_eq!(modelopt.global_scale.unwrap().direction, ScaleDirection::Multiply);
    assert_eq!(modelopt.input_scale.unwrap().direction, ScaleDirection::Multiply);
}

#[test]
fn compressed_nvfp4_reports_missing_and_malformed_members() {
    let valid = [("weight_packed", "U8", &[64, 64][..]),
        ("weight_scale", "F8_E4M3", &[64, 8][..]), ("weight_global_scale", "F32", &[][..]),
        ("input_global_scale", "F32", &[][..])];
    for omitted in 0..valid.len() {
        let members = valid.iter().enumerate().filter(|(i, _)| *i != omitted).map(|(_, m)| *m).collect::<Vec<_>>();
        let error = detect_group("e", &members).unwrap_err();
        assert!(error.reason.contains(valid[omitted].0), "{error}");
    }
    for (slot, dtype, shape) in [(0, "I8", &[64, 64][..]), (0, "U8", &[64, 63][..]),
        (0, "U8", &[64][..]), (0, "U8", &[0, 64][..]), (1, "U8", &[64, 8][..]),
        (1, "F8_E4M3", &[64, 4][..]), (2, "BF16", &[][..]), (3, "F32", &[2][..])] {
        let mut members = valid;
        members[slot] = (valid[slot].0, dtype, shape);
        let error = detect_group("e", &members).unwrap_err();
        assert_eq!(error.tensor, format!("e.{}", valid[slot].0), "{error}");
    }
    let mut extra = valid.to_vec();
    extra.push(("input_scale", "F32", &[]));
    assert_eq!(detect_group("e", &extra).unwrap_err().tensor, "e.input_scale");
}

#[test]
fn segmented_fused_qkv_resolves_checkpoint_shards() {
    let dir = snapshot_tp(mimo_pro_config(), &mimo_pro_tensors(), Some(8));
    let report = plan(dir.path(), &sparks(6)).unwrap();
    let attention = component(&report, Component::Attention);
    assert_eq!(attention.status, Status::Ready, "{}", render(&report));
    // 8 shards x [q | k | v]: one grid segment per whole checkpoint shard.
    assert!(attention.formats.contains_key("fp8-block128x128/f32-segmented8"), "{:?}", attention.formats);
    assert!(report.executable(), "{}", render(&report));
    // The same rows read as TP4 shards do not tile the 216-row grid.
    let dir = snapshot_tp(mimo_pro_config(), &mimo_pro_tensors(), Some(4));
    let report = plan(dir.path(), &sparks(6)).unwrap();
    assert_eq!(component(&report, Component::Attention).status, Status::MissingKernel);
    assert!(rejected(&report, Component::Attention)[0].contains("fused qkv_proj"), "{}", render(&report));
}

/// serve-glm's FP8 decode operands come from FP8 blocks, ModelOpt per-tensor
/// FP8 (a uniform grid) or BF16 quantized at load (nvidia/GLM-5.3-NVFP4); FP32
/// is still refused.
#[test]
fn glm5_coordinator_takes_bf16_and_per_tensor_fp8_where_decode_reads_fp8() {
    let mut tensors = glm5_tensors(|name, n, k| fp8(name, n, k, None));
    tensors.retain(|(name, ..)| !name.contains("layers.1.self_attn.q_b_proj") && !name.contains("layers.1.self_attn.o_proj")
        && !name.contains("layers.1.self_attn.kv_b_proj"));
    tensors.push(t("model.layers.1.self_attn.q_b_proj.weight", "BF16", &[16384, 2048]));
    tensors.push(t("model.layers.1.self_attn.o_proj.weight", "F32", &[6144, 16384]));
    // kv_b_proj is staged through BF16 rows: BF16 is fine there.
    tensors.push(t("model.layers.1.self_attn.kv_b_proj.weight", "BF16", &[28672, 512]));
    let dir = snapshot(glm5_config(), &tensors);
    let report = plan(dir.path(), &PlanOptions::default()).unwrap();
    let attention = component(&report, Component::Attention);
    assert_eq!((attention.status, attention.rejected), (Status::MissingKernel, 1), "{}", render(&report));
    let reasons = rejected(&report, Component::Attention).join("\n");
    assert!(reasons.contains("model.layers.1.self_attn.o_proj: serve-glm's decode programs read o_proj as FP8 128x128 \
        blocks") && reasons.contains("found f32"), "{reasons}");
    // Per-tensor FP8 (E4M3 + one FP32 weight_scale) is the same bytes under a uniform grid.
    let mut tensors = glm5_tensors(|name, n, k| fp8(name, n, k, None));
    tensors.retain(|(name, ..)| !name.contains("layers.0.mlp.down_proj"));
    tensors.push(t("model.layers.0.mlp.down_proj.weight", "F8_E4M3", &[6144, 12288]));
    tensors.push(t("model.layers.0.mlp.down_proj.weight_scale", "F32", &[]));
    let report = plan(snapshot(glm5_config(), &tensors).path(), &PlanOptions::default()).unwrap();
    assert_eq!(component(&report, Component::DenseFfn).status, Status::Ready, "{}", render(&report));
    // A BF16 router bias (FP32 in every GLM checkpoint) is refused too.
    let mut tensors = glm5_tensors(|name, n, k| fp8(name, n, k, None));
    tensors.retain(|(name, ..)| !name.ends_with("e_score_correction_bias"));
    tensors.push(t("model.layers.1.mlp.gate.e_score_correction_bias", "BF16", &[256]));
    let report = plan(snapshot(glm5_config(), &tensors).path(), &PlanOptions::default()).unwrap();
    assert_eq!(component(&report, Component::Router).status, Status::MissingKernel);
}

#[test]
fn routed_exl3_multitier_selects_native_menu_and_names_overflow_tensors() {
    for tiers in [4, 5] {
        let mut config = glm5_flash_config(2);
        let mut tensors = glm5_flash_tensors(&config);
        tensors.retain(|(name, ..)| !name.contains(".mlp.experts."));
        for expert in 0..288 {
            let bits = 2 + expert % tiers;
            for (proj, n, k) in [("gate_proj", 2048, 4096), ("up_proj", 2048, 4096),
                ("down_proj", 4096, 2048)] {
                tensors.extend(exl3(&format!("model.language_model.layers.1.mlp.experts.{expert}.{proj}"), n, k, bits));
            }
        }
        config["quantization_config"] = exl3_compact(2);
        let dir = snapshot(config, &tensors);
        let report = plan(dir.path(), &sparks(4)).unwrap();
        assert!(!report.executable());
        assert_eq!(component(&report, Component::RoutedExpert).status, Status::MissingKernel);
        let output = render(&report);
        if tiers == 4 {
            // GLM Flash still restricts its family contract to K3/K4. The
            // shared catalog can stage four widths without treating them as k34.
            let catalog = crate::read_expert_catalog(dir.path()).unwrap();
            let manifest = catalog.exl3().unwrap();
            assert_eq!(manifest.package_name("glmf"), "exl3-glmf-k23456");
            assert_eq!(report.experts.as_ref().unwrap().package, "glmf:exl3-k23456");
            let layout = manifest.balanced_residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(1), 4, 1).unwrap();
            assert_eq!(layout.tiers, [2, 3, 4, 5]);
            assert_eq!(layout.package_tiers().unwrap(), [2, 3, 4, 5, 6]);
            // All MCG menu codes are whole widths. Even then the standalone
            // package has no row-addressed kernel or paired calibration.
            let geometry = catalog.routed_experts().geometry().unwrap();
            assert_eq!(layout::spark_slots::exl3_segment_width(geometry, 4), Some(512));
            assert_eq!(layout::spark_slots::exl3_catalog_segment_width(&catalog, geometry, 4), None);
            let working = cuteafd_loader_placement::placement::SparkWorkingSet {
                spark_ranks: 4, rtx_layers: vec![], spark_layers: vec![1], prefill_lanes: 2 };
            let extent = cuteafd_core::OwnerExtent { owner: cuteafd_core::ExecutionOwner::Prefill,
                capacity: 1024, compiled: 1024, staging_rows: 1024, buffered_units: 2 };
            let missing = layout::spark_slots::catalog_owner_bytes_with(&catalog, "glm5_flash", &working, 1,
                extent, Default::default(), Some(&dir.path().join("PROGRAMS.json"))).unwrap_err();
            assert!(format!("{missing:#}").contains("require installed exl3-glmf-k23456/tp4-rank1"), "{missing:#}");
            assert!(manifest.balanced_residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(1), 3, 1).is_err());
            continue;
        }
        assert!(output.contains("5 expert tiers in one layer (4 slots)"), "{output}");
        for bits in 2..2 + tiers {
            assert!(output.contains(&format!("(K{bits})")), "{output}");
        }
        assert!(output.contains("model.language_model.layers.1.mlp.experts."), "{output}");
        assert!(crate::read_expert_catalog(dir.path()).is_err());
    }
}

#[test]
fn glm5_flash_mixed_exl3_tiers_share_one_package() {
    let quant_options = |ranks| PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), drafter_bytes: 256 << 20, ..Default::default() }), ..sparks(ranks) };
    let mut tensors = glm5_flash_tensors(&glm5_flash_config(2));
    tensors.retain(|(name, ..)| !name.contains(".mlp.experts."));
    let mut projections = Vec::new();
    for expert in 0..288 {
        let bits = 3 + expert % 2;
        for (proj, n, k) in [("gate_proj", 2048, 4096), ("up_proj", 2048, 4096), ("down_proj", 4096, 2048)] {
            let name = format!("model.language_model.layers.1.mlp.experts.{expert}.{proj}");
            tensors.extend(exl3(&name, n, k, bits));
            projections.push((name, bits, k, n));
        }
    }
    let mut config = glm5_flash_config(2);
    config["quantization_config"] = exl3_compact(3);
    let dir = snapshot(config, &tensors);
    write_quantize_config(dir.path(), &exl3_manifest(&exl3_compact(3), &projections));
    let report = plan(dir.path(), &quant_options(3)).unwrap();
    let experts = component(&report, Component::RoutedExpert);
    assert_eq!(experts.status, Status::Ready, "{}", render(&report));
    assert_eq!(experts.formats.len(), 2);
    let contract = report.experts.as_ref().unwrap();
    assert_eq!((contract.package.as_str(), contract.spark_worlds.as_slice()), ("glmf:exl3-k34", &[2, 3, 4, 5, 6, 7, 8][..]));
    assert!(report.executable(), "{}", render(&report));
    assert_eq!(report.expert_storage, Some(Exl3StorageSource::GptqModel));
    // A storage map that disagrees with the tensors is refused, by module.
    let mut lying = exl3_manifest(&exl3_compact(3), &projections);
    lying["tensor_storage"]["model.language_model.layers.1.mlp.experts.0.gate_proj"]["bits_per_weight"] = json!(4);
    lying["tensor_storage"]["model.language_model.layers.1.mlp.experts.0.gate_proj"]["stored_tensors"]
        ["model.language_model.layers.1.mlp.experts.0.gate_proj.trellis"]["shape"] = json!([256, 128, 64]);
    write_quantize_config(dir.path(), &lying);
    let report = plan(dir.path(), &quant_options(3)).unwrap();
    let reason = &rejected(&report, Component::RoutedExpert)[0];
    assert!(reason.contains("quantize_config.json disagrees with the safetensors headers at \
        model.language_model.layers.1.mlp.experts.0.gate_proj: map K4"), "{reason}");
    assert!(!report.executable());
    // Without its storage map the expert service derives the same layout.
    std::fs::remove_file(dir.path().join("quantize_config.json")).unwrap();
    let report = plan(dir.path(), &quant_options(3)).unwrap();
    assert!(report.executable(), "{}", render(&report));
    assert_eq!(report.expert_storage, Some(Exl3StorageSource::Headers));
}

#[test]
fn plain_exl3_fitq_is_rejected_before_family_planning() {
    for mut config in [glm5_flash_config(3), qwen4_moe_mc_config("mul1", 4)] {
        config["quantization_config"] = json!({"quant_method":"exl3", "bits":4, "codebook":"fitq"});
        let dir = snapshot(config, &[]);
        let error = Checkpoint::open(dir.path()).err().unwrap();
        assert!(format!("{error:#}").contains("standalone FITQ 2.0"), "{error:#}");
    }
}

/// A standard exllamav3 GLM 5.3 Flash checkpoint: the exllamav3 config
/// block, no storage map, uniform K4 with
/// `[1]` MCG markers. Its experts run on the K3/K4 package with an empty K3
/// tier; its BF16 coordinator block projections are quantized to FP8 blocks at load.
#[test]
fn glm5_flash_standard_exllamav3_checkpoint_is_ready() {
    let quant_options = |ranks| PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), drafter_bytes: 256 << 20, ..Default::default() }), ..sparks(ranks) };
    let mut tensors = glm5_flash_tensors(&glm5_flash_config(2));
    tensors.retain(|(name, ..)| !name.contains(".mlp.experts."));
    for expert in 0..288 {
        for (proj, n, k) in [("gate_proj", 2048, 4096), ("up_proj", 2048, 4096), ("down_proj", 4096, 2048)] {
            let name = format!("model.language_model.layers.1.mlp.experts.{expert}.{proj}");
            let mut projection = exl3(&name, n, k, 4);
            projection[3].2 = vec![1];
            tensors.extend(projection);
        }
    }
    let mut config = glm5_flash_config(2);
    config["quantization_config"] = json!({"quant_method": "exl3", "version": "0.0.43", "bits": 4, "head_bits": 16,
        "codebook": "mcg", "scope": "glm53_routed_experts_only", "non_routed_dtype_policy": "official_source_native",
        "serving_reader_qualified": false});
    let dir = snapshot(config.clone(), &tensors);
    let report = plan(dir.path(), &quant_options(4)).unwrap();
    assert!(report.executable(), "{}", render(&report));
    assert_eq!(report.expert_storage, Some(Exl3StorageSource::Headers));
    assert!(render(&report).contains("exl3 map   derived from config.json and the tensor headers"), "{}", render(&report));
    assert_eq!(report.experts.as_ref().unwrap().package, "glmf:exl3-k34");
    let catalog = crate::read_expert_catalog(dir.path()).unwrap();
    assert_eq!(catalog.exl3().unwrap().decoder_tiers(), &[3, 4]);
    let costs = cuteafd_loader_glm5_flash::placement::families::glm5_flash::expert_costs(&catalog, true).unwrap();
    let manifest = catalog.exl3().unwrap();
    let exact = |tp, rank| manifest.residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(1), tp, rank)
        .unwrap().device_arena_layout().unwrap().1 as u64;
    assert_eq!(costs[0].whole.resident, exact(1, 0));
    assert_eq!(costs[0].half.map(|c| c.resident), [exact(2, 0), exact(2, 1)]);
    assert!(costs[0].tp2);
    assert!(cuteafd_loader_glm5_flash::placement::families::glm5_flash::expert_workspace(&catalog,
        Some(&dir.path().join("PROGRAMS.json")), 4096, 2).is_err());
    let share = dir.path().join("share");
    let root = share.join("exl3/exl3-glmf-k34");
    std::fs::create_dir_all(&share).unwrap();
    for tp in [1, 2] {
        for capacity in cuteafd_loader_placement::placement::inventory::exl3_capacities(4096) {
            let path = root.join(format!("rtx-tp{tp}/m{capacity}"));
            std::fs::create_dir_all(&path).unwrap();
            let manifest = json!({"hidden":4096,"intermediate":2048/tp,"experts":288,
                "capacity":capacity,"input_format":"e4m3_k32","trellis_lut":{"bytes":32},
                "buffers":{"scratch":{"bytes":capacity*16,"allocation":"scratch","dtype":"f32","zero_on_create":false},
                    "state":{"bytes":256,"allocation":"state","dtype":"i32","zero_on_create":true}}});
            std::fs::write(path.join("v41_exl3.json"), manifest.to_string()).unwrap();
        }
        let scratch = cuteafd_loader_glm5_flash::placement::families::glm5_flash::expert_workspace(&catalog,
            Some(&share.join("PROGRAMS.json")), 4096, tp).unwrap();
        // Eight private capacities: 1/80/128/256/1024/2048/2752/4096 (no m16 under K64).
        assert_eq!(scratch, 4096*16 + 8*(32+256) + 4096*4096*4);
        for rows in [2, 4, 9, 16] {
            let scratch = cuteafd_loader_glm5_flash::placement::families::glm5_flash::expert_workspace(&catalog,
                Some(&share.join("PROGRAMS.json")), rows, tp).unwrap();
            assert_eq!(scratch, 80*16 + 2*(32+256) + rows*4096*4);
        }
        // Narrow admission must require m80 even though m16 fits the live rows.
        std::fs::remove_file(root.join(format!("rtx-tp{tp}/m80/v41_exl3.json"))).unwrap();
        assert!(cuteafd_loader_glm5_flash::placement::families::glm5_flash::expert_workspace(&catalog,
            Some(&share.join("PROGRAMS.json")), 16, tp).is_err());
        assert!(cuteafd_loader_glm5_flash::placement::families::glm5_flash::expert_workspace(&catalog,
            Some(&share.join("PROGRAMS.json")), 1, tp).is_ok());
    }
    assert!(cuteafd_loader_glm5_flash::placement::families::glm5_flash::expert_workspace(&catalog,
        Some(&dir.path().join("PROGRAMS.json")), 4097, 2).is_err());
    // The real publication's BF16 coordinator block projections run FP8 blocks
    // quantized at load (one resident copy).
    let mut with_bf16_projection = tensors.clone();
    with_bf16_projection.retain(|(name, ..)| !name.starts_with("model.language_model.layers.0.mlp.gate_proj."));
    with_bf16_projection.push(t("model.language_model.layers.0.mlp.gate_proj.weight", "BF16", &[12288, 4096]));
    let direct = plan(snapshot(config.clone(), &with_bf16_projection).path(), &quant_options(4)).unwrap();
    assert_eq!(component(&direct, Component::RoutedExpert).status, Status::Ready);
    assert_eq!(component(&direct, Component::DenseFfn).status, Status::Ready, "{}", render(&direct));
    // Unsupported codebooks and config/header codebook disagreements fail closed,
    // while .mul1 routed expert headers select glmf:exl3-k34-mul1 without changing dense core rules.
    let mut three_inst = config.clone();
    three_inst["quantization_config"]["codebook"] = json!("3inst");
    let report = plan(snapshot(three_inst, &tensors).path(), &quant_options(4)).unwrap();
    let reason = &rejected(&report, Component::RoutedExpert)[0];
    assert!(reason.contains("quantization_config.codebook=\"3inst\": this build runs the MCG or MUL1 codebook"), "{reason}");

    let mut mul1 = config.clone();
    mul1["quantization_config"]["codebook"] = json!("mul1");
    let report = plan(snapshot(mul1.clone(), &tensors).path(), &quant_options(4)).unwrap();
    let reason = &rejected(&report, Component::RoutedExpert)[0];
    assert!(reason.contains("quantization_config.codebook=\"mul1\" disagrees with the safetensors headers (mcg)"), "{reason}");

    let mul1_tensors: Vec<_> = tensors.iter().map(|(name, dtype, shape)| {
        let name = if name.contains(".mlp.experts.") {
            name.strip_suffix(".mcg").map(|stem| format!("{stem}.mul1")).unwrap_or_else(|| name.clone())
        } else {
            name.clone()
        };
        (name, dtype.clone(), shape.clone())
    }).collect();
    let mul1_dir = snapshot(mul1, &mul1_tensors);
    let mul1_report = plan(mul1_dir.path(), &quant_options(4)).unwrap();
    assert!(mul1_report.executable(), "{}", render(&mul1_report));
    assert_eq!(mul1_report.experts.as_ref().unwrap().package, "glmf:exl3-k34-mul1");
    let mul1_catalog = crate::read_expert_catalog(mul1_dir.path()).unwrap();
    assert_eq!(mul1_catalog.exl3().unwrap().codebook(), cuteafd_loader_io::Exl3Codebook::Mul1);
    // A MUL1 routed checkpoint with only installed MCG programs (exl3-glmf-k34)
    // fails closed with an actionable programs-not-exported error and never
    // falls back to MCG or consults unindexed side files.
    std::fs::write(mul1_dir.path().join("codebook.json"), r#"{"codebook":"mcg"}"#).unwrap();
    let reopened = crate::read_expert_catalog(mul1_dir.path()).unwrap();
    assert_eq!(reopened.exl3().unwrap().codebook(), cuteafd_loader_io::Exl3Codebook::Mul1);
    let missing_err = cuteafd_loader_glm5_flash::placement::families::glm5_flash::expert_workspace(
        &reopened, Some(&share.join("PROGRAMS.json")), 1, 1,
    ).unwrap_err();
    let missing_msg = format!("{missing_err:#}");
    assert!(missing_msg.contains("EXL3 MUL1 routed-expert programs are not exported"), "{missing_msg}");
    assert!(missing_msg.contains("only MCG package exl3-glmf-k34 is installed"), "{missing_msg}");
    assert!(missing_msg.contains("refusing fallback to MCG"), "{missing_msg}");
    assert!(missing_msg.contains("--codebook mul1"), "{missing_msg}");

    let mul1_root = share.join("exl3/exl3-glmf-k34-mul1/rtx-tp1/m1");
    std::fs::create_dir_all(&mul1_root).unwrap();
    // Missing "codebook": "mul1" in v41_exl3.json fails closed.
    let mut aot_manifest = json!({"hidden":4096,"intermediate":2048,"experts":288,
        "capacity":1,"input_format":"e4m3_k32","trellis_lut":{"bytes":32},
        "buffers":{"scratch":{"bytes":16,"allocation":"scratch","dtype":"f32","zero_on_create":false},
            "state":{"bytes":256,"allocation":"state","dtype":"i32","zero_on_create":true}}});
    std::fs::write(mul1_root.join("v41_exl3.json"), aot_manifest.to_string()).unwrap();
    assert!(cuteafd_loader_glm5_flash::placement::families::glm5_flash::expert_workspace(&mul1_catalog,
        Some(&share.join("PROGRAMS.json")), 1, 1).is_err());
    aot_manifest["codebook"] = json!("mul1");
    std::fs::write(mul1_root.join("v41_exl3.json"), aot_manifest.to_string()).unwrap();
    assert!(cuteafd_loader_glm5_flash::placement::families::glm5_flash::expert_workspace(&mul1_catalog,
        Some(&share.join("PROGRAMS.json")), 1, 1).is_ok());

    // Native trellis dense core supports MUL1 (K6 and K8) as well as MCG for GLM Flash.
    for dense_bits in [6usize, 8] {
        let mut mul1_dense = mul1_tensors.clone();
        mul1_dense.retain(|(name, ..)| !name.starts_with("model.language_model.layers.0.mlp.gate_proj."));
        let mut dense_proj = exl3("model.language_model.layers.0.mlp.gate_proj", 12288, 4096, dense_bits);
        dense_proj[3].0 = "model.language_model.layers.0.mlp.gate_proj.mul1".into();
        mul1_dense.extend(dense_proj);
        let mut mul1_cfg = config.clone();
        mul1_cfg["quantization_config"]["codebook"] = json!("mul1");
        let dense_report = plan(snapshot(mul1_cfg, &mul1_dense).path(), &quant_options(4)).unwrap();
        assert_eq!(component(&dense_report, Component::DenseFfn).status, Status::Ready, "{}", render(&dense_report));
    }
}

#[test]
fn glm5_flash_block_projection_policy_distinguishes_mla_dense_and_shared_from_kda() {
    // BF16 MLA, dense and shared projections are quantized to FP8 blocks at load.
    let tensors = [
        t("model.language_model.layers.1.self_attn.q_a_proj.weight", "BF16", &[1536, 4096]),
        t("model.language_model.layers.0.self_attn.o_proj.weight", "BF16", &[4096, 8192]),
        t("model.language_model.layers.0.mlp.gate_proj.weight", "BF16", &[12288, 4096]),
        t("model.language_model.layers.1.mlp.shared_experts.down_proj.weight", "BF16", &[4096, 2048]),
    ];
    let report = plan(snapshot(glm5_flash_config(2), &tensors).path(), &PlanOptions::default()).unwrap();
    for which in [Component::Attention, Component::DenseFfn, Component::SharedExpert] {
        assert_eq!(component(&report, which).status, Status::Ready, "{}", render(&report));
    }
    // Another source format, or the wrong geometry, names the block consumer; KDA's
    // BF16 o_proj is not an MLA FP8 operand and stays supported.
    let tensors = [
        t("model.language_model.layers.1.self_attn.q_a_proj.weight", "F16", &[1536, 4096]),
        t("model.language_model.layers.0.self_attn.o_proj.weight", "BF16", &[4096, 8192]),
        t("model.language_model.layers.0.mlp.gate_proj.weight", "BF16", &[4096, 12288]),
        t("model.language_model.layers.1.mlp.shared_experts.down_proj.weight", "F16", &[4096, 2048]),
    ];
    let report = plan(snapshot(glm5_flash_config(2), &tensors).path(), &PlanOptions::default()).unwrap();
    for which in [Component::Attention, Component::DenseFfn, Component::SharedExpert] {
        let section = component(&report, which);
        assert_eq!((section.status, section.rejected), (Status::MissingKernel, 1), "{}", render(&report));
        assert!(rejected(&report, which)[0].contains("runs FP8 128x128 blocks"));
    }
    let attention = component(&report, Component::Attention);
    assert_eq!(attention.tensors - attention.rejected, 1);
}

#[test]
fn glm5_flash_native_block_projections_and_matching_fp32_scales_are_ready() {
    let mut tensors = Vec::new();
    for (name, n, k) in [
        ("model.language_model.layers.1.self_attn.q_a_proj", 1536, 4096),
        ("model.language_model.layers.1.self_attn.kv_a_proj_with_mqa", 512, 4096),
        ("model.language_model.layers.1.self_attn.q_b_proj", 16384, 1536),
        ("model.language_model.layers.1.self_attn.o_proj", 4096, 16384),
        ("model.language_model.layers.0.mlp.gate_proj", 12288, 4096),
        ("model.language_model.layers.0.mlp.up_proj", 12288, 4096),
        ("model.language_model.layers.0.mlp.down_proj", 4096, 12288),
        ("model.language_model.layers.1.mlp.shared_experts.gate_proj", 2048, 4096),
        ("model.language_model.layers.1.mlp.shared_experts.up_proj", 2048, 4096),
        ("model.language_model.layers.1.mlp.shared_experts.down_proj", 4096, 2048),
    ] { tensors.extend(fp8(name, n, k, None)); }
    let report = plan(snapshot(glm5_flash_config(2), &tensors).path(), &PlanOptions::default()).unwrap();
    for which in [Component::Attention, Component::DenseFfn, Component::SharedExpert] {
        assert_eq!(component(&report, which).status, Status::Ready, "{}", render(&report));
    }
}

#[test]
fn glm5_flash_native_block_projection_rejects_wrong_scale_dtype_grid_or_missing_scale() {
    let name = "model.language_model.layers.1.self_attn.q_b_proj";
    for scale in [Some(t(format!("{name}.weight_scale_inv"), "BF16", &[128, 12])),
                  Some(t(format!("{name}.weight_scale_inv"), "F32", &[127, 12])), None] {
        let mut tensors = vec![t(format!("{name}.weight"), "F8_E4M3", &[16384, 1536])];
        tensors.extend(scale);
        let report = plan(snapshot(glm5_flash_config(2), &tensors).path(), &PlanOptions::default()).unwrap();
        assert_ne!(component(&report, Component::Attention).status, Status::Ready, "{}", render(&report));
        assert!(rejected(&report, Component::Attention).iter().any(|reason| reason.contains(name)),
            "{}", render(&report));
    }
}

/// nvidia/GLM-5.3-Flash-NVFP4's shape: ModelOpt NVFP4 routed experts read
/// from the checkpoint's own hf_quant_config.json; the experts run on the
/// fp8_moe NVFP4 packages (`glmf:nvfp4`, 16-value slices: TP3 too).
#[test]
fn glm5_flash_modelopt_nvfp4_experts_are_ready() {
    let dense = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(dense.path(), json!({"layouts": {"tp1": {"abi_version":7,"projection":"bf16","activation":"silu_bf16_product","swiglu_limit":0.0,"swiglu_alpha":1.0,"swiglu_beta":0.0,"weights":"fp8","capacities": [{"capacity":4096,"scratch_bytes":1024}]}}}).to_string()).unwrap();
    let quant_options = |ranks| PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), drafter_bytes: 256 << 20, glmf_dense_manifest: Some(dense.path().to_path_buf()), ..Default::default() }), ..sparks(ranks) };
    let mut tensors = glm5_flash_tensors(&glm5_flash_config(2));
    tensors.retain(|(name, ..)| !name.contains(".mlp.experts.") && !name.starts_with("model.language_model.layers.0.mlp."));
    for (proj, n, k) in [("gate_proj", 12288, 4096), ("up_proj", 12288, 4096), ("down_proj", 4096, 12288)] {
        tensors.extend(nvfp4(&format!("model.language_model.layers.0.mlp.{proj}"), n, k));
    }
    for expert in 0..288 {
        for (proj, n, k) in [("gate_proj", 2048, 4096), ("up_proj", 2048, 4096), ("down_proj", 4096, 2048)] {
            tensors.extend(nvfp4(&format!("model.language_model.layers.1.mlp.experts.{expert}.{proj}"), n, k));
        }
    }
    let mut config = glm5_flash_config(2);
    config["quantization_config"] = json!({"quant_method": "modelopt", "quant_algo": "NVFP4",
        "config_groups": {"group_0": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}}},
        "ignore": ["lm_head", "model.language_model.layers.1.mlp.gate", "*.shared_experts.*", "*.self_attn.*"], "producer": {"name": "modelopt"}});
    let dir = snapshot(config, &tensors);
    let hf = json!({"producer": {"name": "modelopt", "version": "0.47"}, "quantization": {"quant_algo": "NVFP4",
        "group_size": 16, "kv_cache_quant_algo": "FP8", "exclude_modules": ["lm_head", "model.language_model.layers.1.mlp.gate", "*.shared_experts.*", "*.self_attn.*"]}});
    std::fs::write(dir.path().join("hf_quant_config.json"), serde_json::to_vec(&hf).unwrap()).unwrap();
    let report = plan(dir.path(), &quant_options(3)).unwrap();
    assert_eq!(component(&report, Component::RoutedExpert).status, Status::Ready, "{}", render(&report));
    assert_eq!(component(&report, Component::DenseFfn).status, Status::Ready, "{}", render(&report));
    let contract = report.experts.as_ref().unwrap();
    assert_eq!((contract.package.as_str(), contract.block, contract.spark_worlds.as_slice()),
        ("glmf:nvfp4", 16, &[2, 3, 4, 5, 6][..]));
    assert!(contract.local.is_ok());
    assert!(report.executable(), "{}", render(&report));
    assert!(render(&report).contains("quant      modelopt 0.47 (hf_quant_config.json) NVFP4: every Linear NVFP4 g16"),
        "{}", render(&report));
    // TP3 of 128 blocks: 43 blocks (688 rows) stored 768 wide.
    assert!((report.spark_rank_share - 768.0 / 2048.0).abs() < 1e-9);
    let catalog = crate::read_expert_catalog(dir.path()).unwrap();
    let tensors = catalog.fp8().unwrap();
    assert_eq!(tensors.format(), cuteafd_loader_placement::formats::fp8_experts::ExpertFormat::Nvfp4);
    assert_eq!(tensors.rank_range(3, 2).unwrap(), (688, 688));
    let report_tp5 = plan(dir.path(), &quant_options(5)).unwrap();
    assert!(report_tp5.executable(), "{}", render(&report_tp5));
    assert_eq!(component(&report_tp5, Component::RoutedExpert).status, Status::Ready, "{}", render(&report_tp5));
    assert!((report_tp5.spark_rank_share - 512.0 / 2048.0).abs() < 1e-9);
    // A geometry-valid remote world still requires its native width exports
    // when Flash defers remote-package admission to the joint solve.
    assert!(super::experts::spark_recipe("glmf:nvfp4", 2048, 7).is_err());
    let mut frozen = quant_options(7);
    frozen.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
    let refused = plan(dir.path(), &frozen).unwrap();
    assert!(!refused.executable(), "{}", render(&refused));
    assert!(refused.hints.iter().any(|hint| hint.what.contains("pool-first placement")), "{:?}", refused.hints);
    // Metadata that excludes the experts contradicts their NVFP4 tensors.
    let hf = json!({"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "NVFP4", "group_size": 16,
        "exclude_modules": ["model.language_model.layers.1.mlp.experts*", "*.shared_experts.*", "*.self_attn.*"]}});
    std::fs::write(dir.path().join("hf_quant_config.json"), serde_json::to_vec(&hf).unwrap()).unwrap();
    let report = plan(dir.path(), &quant_options(3)).unwrap();
    let reason = &rejected(&report, Component::RoutedExpert)[0];
    assert!(reason.contains("hf_quant_config.json excludes model.language_model.layers.1.mlp.experts.0.down_proj \
        (model.language_model.layers.1.mlp.experts*), but its tensors store NVFP4"), "{reason}");
    assert!(!report.executable());
    // An algorithm this build does not read is a typed refusal, not a guess.
    let hf = json!({"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "MIXED_PRECISION",
        "quantized_layers": {"model.language_model.layers.1.mlp.experts": {"quant_algo": "W4A8_AWQ"}}}});
    std::fs::write(dir.path().join("hf_quant_config.json"), serde_json::to_vec(&hf).unwrap()).unwrap();
    let report = plan(dir.path(), &quant_options(3)).unwrap();
    assert!(report.config_error.as_deref().is_some_and(|e| e.contains("W4A8_AWQ")), "{}", render(&report));
    assert!(!report.executable());
}

// --- R07: MiMo serves, with a precise contract ------------------------------

/// The review's observation: the MiMo family reported Planned although
/// serve-mimo runs it. It is Serving now.
#[test]
fn observed_mimo_runtime_still_planned() {
    let report = plan(snapshot_tp(mimo_flash_config(), &mimo_flash_tensors(), Some(1)).path(), &sparks(4)).unwrap();
    assert_eq!(report.runtime, Some(RuntimeStatus::Serving));
    assert!(report.components.iter().all(|c| c.status != Status::Planned), "{}", render(&report));
}

#[test]
fn mimo_flash_complete_inventory_is_ready() {
    let dir = snapshot_tp(mimo_flash_config(), &mimo_flash_tensors(), Some(1));
    let report = plan(dir.path(), &sparks(4)).unwrap();
    assert!(report.executable(), "{}", render(&report));
    // The full layer's k_proj grid restarts per 192-row head (4 heads).
    assert!(component(&report, Component::Attention).formats.contains_key("fp8-block128x128/f32-segmented4"));
    let contract = report.experts.as_ref().unwrap();
    assert_eq!((contract.package.as_str(), contract.block), ("mimo:fp8", 128));
    assert_eq!(contract.spark_worlds, [2, 3, 4, 5, 6, 7, 8]);
    assert!(contract.local.is_ok());
    // Unequal whole-H128 slices are now packaged; memory still gates execution.
    let report = plan(dir.path(), &sparks(3)).unwrap();
    assert!(report.placement_supported && report.executable(), "{}", render(&report));
    let tight = PlanOptions { spark_budget_bytes: Some(1), ..sparks(3) };
    let report = plan(dir.path(), &tight).unwrap();
    assert!(!report.executable());
    assert!(report.hints.iter().any(|h| h.what.contains("budget")), "{}", render(&report));
}

#[test]
fn mimo_pro_complete_inventory_needs_its_packaged_worlds() {
    let dir = snapshot_tp(mimo_pro_config(), &mimo_pro_tensors(), Some(8));
    // No generated local manifest is present in this fixture. Checkpoint
    // support alone cannot advertise unadmitted Spark-free expert residency.
    for (ranks, executable) in [(0, false), (2, true), (3, false), (4, false), (6, true)] {
        let report = plan(dir.path(), &sparks(ranks)).unwrap();
        assert_eq!(report.executable(), executable, "{ranks} ranks\n{}", render(&report));
        if ranks == 0 {
            assert!(report.hints.iter().any(|hint| hint.what.contains("BF16 package manifest")));
        }
    }
    let report = plan(dir.path(), &sparks(6)).unwrap();
    let contract = report.experts.as_ref().unwrap();
    assert_eq!((contract.package.as_str(), contract.block, contract.spark_worlds.as_slice()),
        ("mimop:fp8 (MXFP4)", 32, &[2, 6, 7, 8][..]));
    // Admission charges the widest physical package, independently of ownership.
    let recipe = experts::spark_recipe("mimop:fp8", 2048, 6).unwrap();
    let widest = recipe.widths.iter().map(|&logical|
        cuteafd_core::mxfp4_layouts::generic_stored_width(6144, logical)).max().unwrap();
    assert!((report.spark_rank_share - widest as f64 / 2048.0).abs() < 1e-12);
}

#[test]
fn mimo_flash_mopd_tp4_qkv_and_mxfp4_are_ready_without_multimodal_towers() {
    let mut config = mimo_flash_mopd_config();
    config["vision_config"] = json!({"hidden_size": 64});
    let mut tensors = mimo_flash_mopd_tensors();
    tensors.extend([t("visual.blocks.0.norm.weight", "BF16", &[64]),
        t("audio_encoder.norm.weight", "BF16", &[64])]);
    let dir = snapshot_tp(config, &tensors, Some(4));
    // This two-layer fixture is size-capped at four, unlike the full checkpoint.
    for (ranks, executable) in [(0, false), (2, true), (3, true), (4, true), (5, false), (6, false), (7, false), (8, false)] {
        let report = plan(dir.path(), &sparks(ranks)).unwrap();
        assert_eq!(report.executable(), executable, "{ranks}: {}", render(&report));
        if ranks > 4 {
            assert!(report.hints.iter().any(|hint| hint.what.contains("supported range 0..=4")), "{}", render(&report));
            continue;
        }
        let experts = report.experts.as_ref().unwrap();
        assert_eq!((experts.package.as_str(), experts.block, experts.spark_worlds.as_slice()),
            ("mimof:fp8 (MXFP4)", 32, &[2, 3, 4, 5, 6, 7, 8][..]));
        assert_eq!(component(&report, Component::Vision).status, Status::Unused);
        assert!(report.spec.as_ref().unwrap().notes.iter().any(|note| note.contains("family mimof")));
        assert!(report.spec.as_ref().unwrap().notes.iter().any(|note|
            note.contains("default target weights preserve checkpoint precision")));
    }
    let mut wrong = mimo_flash_mopd_tensors();
    wrong.iter_mut().find(|(name, ..)| name == "model.layers.1.mlp.gate.weight").unwrap().1 = "F32";
    let report = plan(snapshot_tp(mimo_flash_mopd_config(), &wrong, Some(4)).path(), &sparks(4)).unwrap();
    assert!(rejected(&report, Component::Router)[0].contains("Bf16"));
    let report = plan(snapshot_tp(mimo_flash_mopd_config(), &tensors, None).path(), &sparks(4)).unwrap();
    assert!(rejected(&report, Component::Attention).iter().any(|error| error.contains("metadata.tp_size")));
}

#[test]
fn audio_defaults_off_without_qualified_bundle_and_explicit_placement_refuses() {
    for config in [mimo_flash_mopd_config(), v41_config(), qwen4_config(1),
        json!({"model_type": "glm5_next"}), json!({"model_type": "deepseek_v4"})] {
        let dir = snapshot(config, &[]);
        assert_eq!(resolve_audio(PlanOptions::default().audio, dir.path()).unwrap(), MediaMode::Off);
        assert_eq!(resolve_audio(MediaMode::Off, dir.path()).unwrap(), MediaMode::Off);
        for mode in [MediaMode::Rtx(None), MediaMode::Spark(Some(0))] {
            assert!(resolve_audio(mode, dir.path()).is_err());
        }
    }
    let dir = snapshot_tp(mimo_flash_mopd_config(), &mimo_flash_mopd_tensors(), Some(4));
    let off = plan(dir.path(), &PlanOptions { audio: MediaMode::Off, ..sparks(4) }).unwrap();
    let auto = plan(dir.path(), &sparks(4)).unwrap();
    assert_eq!(auto.audio, MediaMode::Off);
    assert!(auto.audio_encoder.is_none());
    assert_eq!(off.encoder_plan_hash, auto.encoder_plan_hash);
    assert_eq!(off.hints.iter().map(|h| &h.what).collect::<Vec<_>>(), auto.hints.iter().map(|h| &h.what).collect::<Vec<_>>());
}

#[test]
fn declared_audio_kind_is_checkpoint_native_and_invalid_towers_never_disable_auto() {
    use cuteafd_loader_io::media::AudioTowerKind;
    let cases = [
        (json!({"model_type":"muse_spark", "audio_config":{"model_type":"muse_spark_audio"}}),
            Some(AudioTowerKind::MusePcm), "MusePcm"),
        (json!({"model_type":"mimo_v2", "audio_config":{"audio_channels":20}}),
            Some(AudioTowerKind::MimoRvq), "MimoRvq"),
        (json!({"model_type":"mimo_v2", "audio_config":{"model_type":"unknown_audio"}}),
            None, "unknown_audio"),
        (json!({"model_type":"qwen4_exp", "audio_config":{}}), None, "qwen4_exp"),
    ];
    for (config, kind, named) in cases {
        let declared = AudioTowerKind::from_config(&config);
        if let Some(kind) = kind { assert_eq!(declared.unwrap(), Some(kind)); }
        else { assert!(declared.unwrap_err().contains(named)); }
        let dir = snapshot(config, &[]);
        let error = resolve_audio(MediaMode::Auto, dir.path()).unwrap_err().to_string();
        assert!(error.contains(named), "{error}");
        assert_eq!(resolve_audio(MediaMode::Off, dir.path()).unwrap(), MediaMode::Off);
    }
}

#[test]
#[ignore = "slow tier: scans mounted multimodal checkpoint inventories (>60s); cpu-gate --slow"]
fn mounted_mimo_audio_inventory_is_independently_admitted() {
    use encoder::EncoderKind;
    use cuteafd_core::memory_layout::DeviceKind;
    const GIB: u64 = 1 << 30;
    let hub = std::path::Path::new("/mnt/sparknest/hf-home/hub");
    for (model, revision, ranks, gpus) in [
        ("Flash", "2479e2d0029eca9a34cc7e7f55a121925f81908e", 4, 1),
        ("Pro", "adea8e2c5373181e5a973fa1ecb343cb31af214b", 6, 2),
    ] {
        let snapshot = hub.join(format!("models--XiaomiMiMo--MiMo-V2.6-{model}-MOPD/snapshots/{revision}"));
        if !snapshot.exists() { continue; }
        assert_eq!(resolve_audio(PlanOptions::default().audio, &snapshot).unwrap(), MediaMode::Auto);
        assert_eq!(resolve_audio(MediaMode::Off, &snapshot).unwrap(), MediaMode::Off);
        let options = PlanOptions { vision: MediaMode::Auto,
            layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![96 * GIB; gpus], spark_bytes: 121 * GIB,
                ..Default::default() }), ..sparks(ranks) };
        let on = plan(&snapshot, &options).unwrap();
        let audio = on.audio_encoder.as_ref().unwrap();
        assert!(matches!(audio.kind, EncoderKind::Spark { .. }), "{}", render(&on));
        assert!(audio.weights > 2 * GIB && audio.scratch > GIB);
        assert_eq!(component(&on, Component::Audio).status, Status::Ready, "{}", render(&on));
        let owner = match audio.kind { EncoderKind::Spark { rank } => format!("spark{rank} audio"), _ => unreachable!() };
        assert_eq!(on.bytes_by_owner[&owner], audio.admitted_bytes());
        let memory = on.memory_layout.as_ref().unwrap();
        assert_eq!(memory.devices.iter().filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Spark).flat_map(|d| &d.items).filter(|item| item.group == "audio tower")
            .map(|item| item.bytes).sum::<u64>(), audio.weights);
        assert!(!memory.devices.iter().filter(|d| d.kind == DeviceKind::Rtx).flat_map(|d| &d.items).any(|item| item.group == "audio tower" || item.group == "audio"));
        let off = plan(&snapshot, &PlanOptions { audio: MediaMode::Off, ..options }).unwrap();
        assert!(off.audio_encoder.is_none());
        assert_eq!(on.bytes_by_owner.get("rtx"), off.bytes_by_owner.get("rtx"), "Spark audio must not charge RTX weights");
        assert_ne!(on.encoder_plan_hash, off.encoder_plan_hash);
        let constrained = PlanOptions { vision: MediaMode::Off, layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            rtx_bytes: vec![1; gpus], spark_bytes: 1, ..Default::default()
        }), ..sparks(ranks) };
        let fallback = plan(&snapshot, &constrained).unwrap();
        assert_eq!(fallback.audio, MediaMode::Off);
        assert_eq!(component(&fallback, Component::Audio).status, Status::Disabled);
        assert!(!fallback.placement_supported, "one-byte target budget cannot admit mandatory MiMo state");
        assert!(fallback.audio_encoder.as_ref().unwrap().shortfall > 0);
        let explicit = plan(&snapshot, &PlanOptions { audio: MediaMode::Spark(Some(0)), ..constrained }).unwrap();
        assert!(!explicit.placement_supported);
    }
}

#[test]
fn mimo_vision_accepts_only_resident_tower_geometry_and_bf16() {
    let mut config = mimo_flash_mopd_config();
    config["vision_config"] = json!({"depth":28,"hidden_size":1280,"intermediate_size":4608,
        "num_heads":32,"num_key_value_heads":8,"out_hidden_size":4096,"patch_size":16,
        "temporal_patch_size":2,"spatial_merge_size":2,"hidden_act":"silu"});
    let mut tensors = mimo_flash_mopd_tensors();
    tensors.extend([t("visual.patch_embed.proj.weight", "BF16", &[1280,3,2,16,16]),
        t("visual.merger.mlp.2.weight", "BF16", &[4096,5120]),
        t("visual.blocks.0.norm1.weight", "BF16", &[1280])]);
    let report = plan(snapshot_tp(config.clone(), &tensors, Some(4)).path(), &sparks(2)).unwrap();
    assert_eq!(component(&report, Component::Vision).status, Status::Ready);
    let mut wrong = tensors.clone();
    wrong.last_mut().unwrap().1 = "F16";
    let report = plan(snapshot_tp(config.clone(), &wrong, Some(4)).path(), &sparks(2)).unwrap();
    assert!(rejected(&report, Component::Vision)[0].contains("BF16"));
    config["vision_config"]["patch_size"] = json!(14);
    let report = plan(snapshot_tp(config, &tensors, Some(4)).path(), &sparks(2)).unwrap();
    assert!(rejected(&report, Component::Vision)[0].contains("patch_size"));
}

#[test]
fn mimo_unsupported_inventories_name_the_tensors() {
    // V2 Flash geometry with MXFP4 experts: the mimo package runs E4M3.
    let mut tensors = mimo_flash_tensors();
    tensors.retain(|(name, ..)| !name.contains(".experts."));
    for (proj, n, k) in [("gate_proj", 2048, 4096), ("up_proj", 2048, 4096), ("down_proj", 4096, 2048)] {
        tensors.extend(mxfp4(&format!("model.layers.1.mlp.experts.0.{proj}"), n, k));
    }
    let report = plan(snapshot_tp(mimo_flash_config(), &tensors, Some(1)).path(), &sparks(4)).unwrap();
    assert_eq!(component(&report, Component::RoutedExpert).status, Status::MissingKernel);
    assert!(rejected(&report, Component::RoutedExpert)[0].contains("mimo:fp8 runs E4M3"));
    // Sinks on a full-attention layer.
    let mut tensors = mimo_flash_tensors();
    tensors.push(t("model.layers.0.self_attn.attention_sink_bias", "BF16", &[64]));
    let report = plan(snapshot_tp(mimo_flash_config(), &tensors, Some(1)).path(), &sparks(4)).unwrap();
    assert!(rejected(&report, Component::Attention)[0].contains("sinks on a full-attention layer"));
    // A configuration with full-layer sinks: the programs refuse every coordinator part.
    let mut config = mimo_flash_config();
    config["add_full_attention_sink_bias"] = json!(true);
    let report = plan(snapshot_tp(config, &mimo_flash_tensors(), Some(1)).path(), &sparks(4)).unwrap();
    assert!(!report.executable());
    assert!(rejected(&report, Component::Embedding)[0].contains("sinks on SWA layers only"));
    // A geometry no program family is built for.
    let mut config = mimo_flash_config();
    config["num_attention_heads"] = json!(32);
    config["swa_num_attention_heads"] = json!(32);
    let report = plan(snapshot_tp(config, &mimo_flash_tensors(), Some(1)).path(), &sparks(4)).unwrap();
    assert!(rejected(&report, Component::Embedding)[0].contains("no mimo program for query/full KV/SWA KV heads"), "{}", render(&report));
}

// --- R08: one canonical configuration per family ----------------------------

fn transformers_spelling(mut config: Value) -> Value {
    let object = config.as_object_mut().unwrap();
    let pattern = object.remove("hybrid_layer_pattern").unwrap();
    let freq = object.remove("moe_layer_freq").unwrap();
    object.insert("layer_types".into(), pattern.as_array().unwrap().iter()
        .map(|p| if p == 0 { "full_attention" } else { "sliding_attention" }).collect());
    object.insert("mlp_layer_types".into(), freq.as_array().unwrap().iter()
        .map(|f| if f == 0 { "dense" } else { "sparse" }).collect());
    config
}

/// The planner's layer, compared field by field with the runtime's reading.
fn assert_layers_match_runtime(spec: &ModelSpec, cfg: &MimoV2Config) {
    assert_eq!(spec.layers.len(), cfg.layers);
    for (layer, planned) in spec.layers.iter().enumerate() {
        let attention = cfg.attention[layer];
        let expected = match attention {
            MimoAttention::Full => AttentionKind::Gqa { heads: cfg.heads, kv_heads: cfg.full_kv_heads, head_dim: cfg.head_dim },
            MimoAttention::Sliding => AttentionKind::SlidingGqa { heads: cfg.heads, kv_heads: cfg.swa_kv_heads,
                head_dim: cfg.head_dim, window: cfg.window, sinks: cfg.swa_sinks },
        };
        assert_eq!(planned.attention, expected, "layer {layer}");
        assert_eq!(planned.ffn == FfnKind::Moe, !cfg.dense[layer], "layer {layer}");
        assert_eq!(planned.rope, Some(spec::RopeSpec { dims: cfg.rope_dim, theta: cfg.rope_theta(attention) }));
    }
    let moe = spec.moe.as_ref().unwrap();
    assert_eq!((moe.experts, moe.top_k, moe.intermediate, moe.routed_scaling),
        (cfg.experts, cfg.topk, cfg.moe_intermediate, Some(cfg.routed_scale)));
}

/// The review's observation: the runtime read `layer_types` / `mlp_layer_types`
/// while the planner fell back to all-full, all-dense. Both now read the one
/// canonical configuration.
#[test]
fn observed_mimo_planner_disagrees_with_runtime_layer_types() {
    let config = transformers_spelling(mimo_flash_config());
    let report = plan(snapshot_tp(config.clone(), &mimo_flash_tensors(), Some(1)).path(), &sparks(4)).unwrap();
    let spec = report.spec.as_ref().unwrap();
    assert!(matches!(spec.layers[1].attention, AttentionKind::SlidingGqa { sinks: true, window: 128, .. }));
    assert_eq!(spec.layers[1].ffn, FfnKind::Moe);
    assert_layers_match_runtime(spec, &MimoV2Config::from_hf(&config).unwrap());
    assert!(report.executable(), "{}", render(&report));
}

#[test]
fn mimo_spellings_give_identical_planner_and_runtime_geometry() {
    let hub = mimo_flash_config();
    let transformers = transformers_spelling(hub.clone());
    let mut both = hub.clone();
    both["layer_types"] = transformers["layer_types"].clone();
    both["mlp_layer_types"] = transformers["mlp_layer_types"].clone();
    let runtime = MimoV2Config::from_hf(&hub).unwrap();
    let mut specs = Vec::new();
    for config in [hub, transformers, both] {
        assert_eq!(MimoV2Config::from_hf(&config).unwrap(), runtime);
        let report = plan(snapshot_tp(config, &mimo_flash_tensors(), Some(1)).path(), &sparks(4)).unwrap();
        let spec = report.spec.unwrap();
        assert_layers_match_runtime(&spec, &runtime);
        specs.push((spec.layers, spec.moe));
    }
    assert!(specs.windows(2).all(|pair| pair[0] == pair[1]));
}

#[test]
fn mimo_partial_or_conflicting_patterns_are_refused_alike() {
    let base = mimo_flash_config();
    let mut short = base.clone();
    short["moe_layer_freq"] = json!([0]);
    let mut scalar = base.clone();
    scalar["moe_layer_freq"] = json!(1);
    let mut conflict = base.clone();
    conflict["layer_types"] = json!(["full_attention", "full_attention"]);
    let mut unknown = base.clone();
    unknown["hybrid_layer_pattern"] = json!([0, 2]);
    for config in [short, scalar, conflict, unknown] {
        let runtime = MimoV2Config::from_hf(&config).map(|_| ()).unwrap_err();
        let report = plan(snapshot_tp(config, &mimo_flash_tensors(), Some(1)).path(), &sparks(4)).unwrap();
        assert_eq!(report.config_error.as_deref(), Some(format!("{runtime:#}").as_str()));
        assert!(!report.executable() && report.components.is_empty());
    }
}

#[test]
fn mimo_defaults_are_the_runtime_defaults() {
    // No patterns and no sink flags: full attention on layer 0 and every sixth
    // layer, layer 0 dense, SWA sinks on (the runtime's defaults).
    let mut config = mimo_flash_config();
    for key in ["hybrid_layer_pattern", "moe_layer_freq", "add_swa_attention_sink_bias", "add_full_attention_sink_bias",
        "sliding_window_size"] {
        config.as_object_mut().unwrap().remove(key);
    }
    let runtime = MimoV2Config::from_hf(&config).unwrap();
    assert!(runtime.swa_sinks && !runtime.full_sinks);
    let report = plan(snapshot_tp(config, &mimo_flash_tensors(), Some(1)).path(), &sparks(4)).unwrap();
    assert_layers_match_runtime(report.spec.as_ref().unwrap(), &runtime);
    assert!(report.executable(), "{}", render(&report));
}

#[test]
fn glm_and_qwen_patterns_follow_their_runtime_readers() {
    // GLM 5.x: dense layers are a prefix; GLM Flash and Qwen: patterns cover exactly every layer.
    let mut gap = glm5_config();
    gap["mlp_layer_types"] = json!(["sparse", "dense"]);
    gap["first_k_dense_replace"] = json!(0);
    let mut short_flash = glm5_flash_config(2);
    short_flash["text_config"]["layer_types"] = json!(["linear_attention"]);
    let mut short_qwen = qwen4_config(4);
    short_qwen["text_config"]["layer_types"] = json!(vec!["linear_attention"; 3]);
    for (config, needle) in [(gap, "prefix"), (short_flash, "layer_types has 1 entries"), (short_qwen, "layer_types has 3")] {
        let report = plan(snapshot(config, &[t("lm_head.weight", "BF16", &[64, 64])]).path(), &sparks(4)).unwrap();
        assert!(report.config_error.as_deref().is_some_and(|e| e.contains(needle)), "{:?}", report.config_error);
    }
    // GLM 5.3's spec is the runtime's: indexers, dense prefix and RoPE.
    let report = plan(snapshot(glm5_config(), &glm5_tensors(|n, r, k| fp8(n, r, k, None))).path(), &sparks(4)).unwrap();
    let cfg = cuteafd_loader_glm5::families::glm5::GlmDsaConfig::from_hf(&glm5_config()).unwrap();
    let spec = report.spec.unwrap();
    assert_eq!(spec.layers[1].attention, AttentionKind::MlaDsa { indexer: false });
    assert_eq!(spec.layers.iter().filter(|l| l.ffn != FfnKind::Moe).count(), cfg.first_moe_layer);
    assert_eq!(spec.layers[0].rope, Some(spec::RopeSpec { dims: 64, theta: 8e6 }));
}


fn v4_snapshot() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    write_v4_snapshot(dir.path());
    dir
}

#[test]
fn v4_actual_plan_preserves_exact_resident_weight_refusal_with_and_without_layout() {
    use cuteafd_loader_placement::placement::OnboardSetting;
    let dir = v4_snapshot();
    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    let cfg = cuteafd_loader_deepseek::families::deepseek_v4::DeepseekV4Config::read(dir.path(), 0).unwrap();
    // The admitted claim is rank 0's whole target arena B (embedding and
    // inter-view padding included), not the operand payload sum.
    let weights = cuteafd_loader_deepseek::families::deepseek_v4::resident::WeightInventory::from_headers(&cfg, 1,
        false, true, checkpoint.tensors.iter().map(|tensor| &tensor.meta)).unwrap();
    assert!(weights.draft.is_none());
    let required = weights.target[0].bytes() as u64;
    assert!(required > weights.target[0].payload_bytes() as u64);
    for full_layout in [false, true] {
        let options = PlanOptions { coordinator_budget_bytes: required,
            layout: full_layout.then(|| layout::LayoutOptions {
                rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], context_tokens: 32768, pool_tokens: Some(32768),
                onboard: Some(OnboardSetting::Layers(0)), host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                host_cache_bytes: Some(0), ..Default::default()
            }), ..sparks(4) };
        let accepted = plan(dir.path(), &options).unwrap();
        assert!(accepted.fits && accepted.executable(), "{}", render(&accepted));
        if let Some(memory) = &accepted.memory_layout {
            assert_eq!(memory.pool_tokens, 32768);
            assert_eq!(accepted.onboard_layers, Some(0));
        }
        let limit = required - 1;
        let refused = plan(dir.path(), &PlanOptions {
            coordinator_budget_bytes: limit, ..options
        }).unwrap();
        let diagnostic = format!("rtx0 resident weights need {required} bytes, over the {limit} byte weight budget");
        assert!(!refused.fits && !refused.placement_supported && !refused.executable()
            && refused.hints.iter().any(|hint| hint.what.starts_with("V4 pool-first placement:")
                && hint.what.contains(&diagnostic)), "{}", render(&refused));
        assert_eq!(refused.memory_layout.is_some(), full_layout);
    }
}

#[test]
fn glm5_actual_plan_preserves_exact_resident_weight_refusal_with_and_without_layout() {
    use cuteafd_loader_placement::placement::OnboardSetting;
    let dir = snapshot(glm5_config(), &glm5_tensors(|name, rows, columns| fp8(name, rows, columns, None)));
    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    let cfg = cuteafd_loader_glm5::families::glm5::GlmDsaConfig::from_hf(&checkpoint.config).unwrap();
    let checkpoint_bytes = cuteafd_loader_glm5::plan::layout::glm5::device_bytes(&checkpoint, 1, cfg.layers, false, None).unwrap()[0];
    assert!(checkpoint_bytes > 0);
    for full_layout in [false, true] {
        let context = if full_layout { 32768 } else { 1 << 20 };
        let required = checkpoint_bytes + context * cfg.qk_rope_head_dim as u64 * 4;
        let options = PlanOptions { coordinator_budget_bytes: required,
            layout: full_layout.then(|| layout::LayoutOptions {
                rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], context_tokens: 32768, pool_tokens: Some(32768),
                onboard: Some(OnboardSetting::Layers(0)), glm5_drafter_disabled: true,
                host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), host_cache_bytes: Some(0),
                ..Default::default()
            }), ..sparks(4) };
        let accepted = plan(dir.path(), &options).unwrap();
        assert!(accepted.fits && accepted.executable(), "{}", render(&accepted));
        if let Some(memory) = &accepted.memory_layout {
            assert_eq!(memory.pool_tokens, 32768);
            assert_eq!(accepted.onboard_layers, Some(0));
        }
        let limit = required - 1;
        let refused = plan(dir.path(), &PlanOptions {
            coordinator_budget_bytes: limit, ..options
        }).unwrap();
        let diagnostic = format!("rtx0 resident weights need {required} bytes, over the {limit} byte weight budget");
        assert!(!refused.fits && !refused.placement_supported && !refused.executable()
            && refused.hints.iter().any(|hint| hint.what.starts_with("GLM placement:")
                && hint.what.contains(&diagnostic)), "{}", render(&refused));
        assert_eq!(refused.memory_layout.is_some(), full_layout);
    }
}

#[test]
fn deepseek_v4_plan_reads_the_runtime_config_source() {
    let dir = v4_snapshot();
    let report = plan(dir.path(), &sparks(4)).unwrap();
    let spec = report.spec.as_ref().expect("planned from inference/config.json");
    let cfg = cuteafd_loader_deepseek::families::deepseek_v4::DeepseekV4Config::read(dir.path(), 0).unwrap();
    let ratios: Vec<usize> = spec.layers.iter().map(|l| match l.attention {
        AttentionKind::CompressedMla { ratio, .. } => ratio,
        _ => unreachable!(),
    }).collect();
    assert_eq!(ratios, cfg.compress_ratios);
    assert_eq!(spec.layers[1].rope, Some(spec::RopeSpec { dims: 64, theta: 160000.0 }));
}

#[test]
fn native_display_suffix_does_not_skip_v41_or_v4_resident_census() {
    use cuteafd_core::memory_layout::{Basis, Category, DeviceKind};
    for v41 in [true, false] {
        let dir = if v41 { strict_v41_snapshot(false) } else { v4_snapshot() };
        let report = plan(dir.path(), &PlanOptions { layout: Some(layout::LayoutOptions {
            host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), host_cache_bytes: Some(0),
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(1)),
            workspace_manifest: v41.then(|| dir.path().join("share/PROGRAMS.json")),
            context_tokens: 262_144, pool_tokens: Some(262_144), prefill_rows: 256, ..Default::default()
        }), ..sparks(4) }).unwrap();
        assert!(report.placement_supported, "{}", render(&report));
        assert_eq!(report.experts.as_ref().unwrap().package,
            if v41 { "v41:mxfp4 (expertd-native)" } else { "dsv4f:mxfp4 (expertd-native)" });
        // Independent resident-plane arithmetic, after the single local layer.
        let (hidden, logical, experts, remote) = if v41 {
            (5120u64, 576u64, 384u64, 39u64)
        } else { (4096, 512, 256, 3) };
        let stored = cuteafd_core::mxfp4_layouts::stored_width(hidden as usize, logical as usize).unwrap() as u64;
        let payload = hidden * stored * 3 / 2;
        let scales = if v41 {
            2 * stored * (1 + 2 * (hidden / 128))
                + hidden * (1 + 2 * (logical / 32).div_ceil(4))
        } else { hidden * stored * 3 / 32 };
        let expected = remote * experts * (payload + scales);
        let memory = report.memory_layout.as_ref().unwrap();
        assert_eq!(memory.devices.iter().filter(|device| device.kind == DeviceKind::Spark).count(), 4);
        for device in memory.devices.iter().filter(|device| device.kind == DeviceKind::Spark) {
            let resident = device.items.iter().find(|item| item.group == "routed_expert").unwrap();
            assert_eq!(resident.basis, Basis::Formula);
            assert_eq!(resident.bytes, expected, "{}", render(&report));
            assert_eq!(device.by_category()[&Category::Experts], expected);
        }
    }
}

#[test]
fn v4_plan_shared_span_matches_unit_rows_and_waves() {
    let dir = v4_snapshot();
    for (unit, waves) in [(2048, 1), (2048, 2), (2048, 3), (4096, 1), (4096, 2), (2752, 3)] {
        let reports: Vec<_> = [None, Some(unit * waves)].into_iter().map(|span| {
            let report = plan(dir.path(), &PlanOptions { layout: Some(layout::LayoutOptions {
                host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), host_cache_bytes: Some(0),
                prefill_rows: unit, prefill_unit_rows: Some(unit), prefill_lanes: waves,
                prefill_span_rows: span, pool_tokens: Some(32768), ..Default::default()
            }), ..sparks(4) }).unwrap();
            assert_eq!((report.prefill_unit_rows, report.prefill_waves, report.prefill_span_rows),
                (Some(unit), Some(waves), Some(unit * waves)));
            report
        }).collect();
        assert_eq!(reports[0].memory_layout, reports[1].memory_layout);
    }
}

#[test]
fn v4_plan_resolves_serving_wave_default_and_explicit_requests() {
    let dir = v4_snapshot();
    // With actual remote experts, unset follows k3 (#785); pins override it.
    for (requested, expected, unit) in [(0, 3, 2752), (1, 1, 4096), (2, 2, 4096), (3, 3, 2752), (4, 4, 2048)] {
        let report = plan(dir.path(), &PlanOptions { layout: Some(layout::LayoutOptions {
            host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), host_cache_bytes: Some(0),
            prefill_lanes: requested, prefill_waves: requested.max(1),
            onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)),
            pool_tokens: Some(32768), ..Default::default()
        }), ..sparks(4) }).unwrap();
        assert_eq!((report.prefill_unit_rows, report.prefill_waves, report.prefill_span_rows),
            (Some(unit), Some(expected), Some(unit * expected)));
    }
}

#[test]
fn v4_prefill_shape_follows_solved_experts_not_available_sparks() {
    use cuteafd_loader_placement::{placement::ExpertHome, placement::OnboardSetting};
    let dir = v4_snapshot();
    let options = PlanOptions { layout: Some(layout::LayoutOptions {
        host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), host_cache_bytes: Some(0),
        rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], pool_tokens: Some(32768), ..Default::default()
    }), ..sparks(4) };
    let local = plan_spark_count(dir.path(), &options, 4, Some(4)).unwrap();
    assert!(local.placement_supported, "{}", render(&local));
    assert!(!local.solver_placement.as_ref().unwrap().layers.iter().any(|layer|
        layer.experts == ExpertHome::Spark));
    assert_eq!((local.prefill_unit_rows, local.prefill_waves, local.prefill_span_rows,
        local.prefill_transports), (Some(4096), Some(1), Some(4096), Some(0)));
    let direct = plan(dir.path(), &PlanOptions { placement: ExpertPlacement::Local,
        ..options.clone() }).unwrap();
    assert_eq!(local.solver_placement.as_ref().unwrap().items,
        direct.solver_placement.as_ref().unwrap().items);
    assert_eq!(serde_json::to_value(&local.phase_ledger).unwrap(),
        serde_json::to_value(&direct.phase_ledger).unwrap());
    let deployment_options = deployment::DeploymentOptions { rtx_gpus: 1, ..Default::default() };
    let local_deployment = deployment::DeploymentSpec::from_report(&local, &deployment_options).unwrap();
    assert_eq!((local_deployment.spark_expert_world, local_deployment.prefill_unit_rows,
        local_deployment.prefill_waves), (0, 4096, 1));

    let mut remote_options = options;
    remote_options.layout.as_mut().unwrap().onboard = Some(OnboardSetting::Layers(0));
    let remote = plan_spark_count(dir.path(), &remote_options, 4, Some(4)).unwrap();
    assert!(remote.placement_supported, "{}", render(&remote));
    assert!(remote.solver_placement.as_ref().unwrap().layers.iter().any(|layer|
        layer.experts == ExpertHome::Spark));
    assert_eq!((remote.prefill_unit_rows, remote.prefill_waves, remote.prefill_span_rows,
        remote.prefill_transports), (Some(2752), Some(3), Some(8256), Some(1)));
}

#[test]
fn v4_contract_owns_exact_host_tier_and_refuses_host_shortfall() {
    use cuteafd_loader_placement::{placement::planner::Location, placement::planner::Phase};
    let dir = v4_snapshot();
    let options = |host: (u64, u64), cache: Option<u64>| PlanOptions { layout: Some(layout::LayoutOptions {
        host_memory: Some(host), host_cache_bytes: cache, pool_tokens: Some(32768), ..Default::default() }),
        ..sparks(4) };
    let planned = plan(dir.path(), &options(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram, Some(0))).unwrap();
    assert!(planned.placement_supported, "{}", render(&planned));
    // The contract declares the host tier; no generic estimate runs beside it.
    assert!(planned.host_ledger.is_none());
    let ledger = planned.phase_ledger.as_ref().expect("V4 solved phase ledger");
    let host = ledger.budgets.iter().find(|budget| budget.id == "coordinator host RAM").unwrap();
    assert_eq!(host.locations, [Location::HOST, Location::PINNED]);
    let owned = |ledger: &cuteafd_loader_plan::plan::SolvedPhaseLedger, phase| ledger.phases.iter()
        .find(|row| row.budget == "coordinator host RAM" && row.phase == phase).unwrap().owned;
    // Decode tables and logits are post-load. No checkpoint push staging is reserved.
    assert_eq!(owned(ledger, Phase::Load), 0);
    assert!(owned(ledger, Phase::Ready) > 0);
    assert!(planned.memory_layout.unwrap().devices.iter().all(|device|
        device.items.iter().all(|item| item.group != "Spark egress")));
    // A retained prefix quota is a host owner resolved before admission.
    let quota = 4 << 30;
    let prefixed = plan(dir.path(), &options(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram, Some(quota))).unwrap();
    assert!(prefixed.placement_supported, "{}", render(&prefixed));
    assert_eq!(prefixed.host_budget_bytes, quota);
    let ready = owned(prefixed.phase_ledger.as_ref().unwrap(), Phase::Ready);
    assert_eq!(ready - owned(ledger, Phase::Ready), quota);
    // Host memory that cannot hold every owner refuses in the one solve.
    let tight = plan(dir.path(), &options((16 << 30, 8 << 30), Some(quota))).unwrap();
    assert!(!tight.placement_supported);
    assert!(tight.hints.iter().any(|hint| hint.what.contains("coordinator host RAM")), "{}", render(&tight));
}

#[test]
fn v4_workspace_plan_matches_runtime_below_compiled_context() {
    use cuteafd_loader_deepseek::{serving_capacity::compiled_c128_width, serving_capacity::deepseek_v4_workspace_geometry, serving_capacity::deepseek_v4_workspace_scratch};
    use cuteafd_core::memory_layout::Basis;
    let dir = v4_snapshot();
    let manifest = json!({"capacities": {"decode_rows": 64, "prefill_rows": 4096, "max_context": 131072},
        "programs": [
            {"family": "dsv4f", "name": "dsv4f_sparse_mla_decode_c128_m64", "params": {"indexed_width": 1024}},
            {"family": "dsv4f", "name": "dsv4f_sparse_mla_prefill_c128_m4096", "params": {"indexed_width": 1024}},
            {"name": "dsv4f_index_topk_decode_m64", "scratch_bytes_at_capacity": {"scratch": 8653824}},
            {"name": "dsv4f_index_topk_prefill_m4096", "scratch_bytes_at_capacity": {"scratch": 558007296}}
        ]});
    let path = dir.path().join("PROGRAMS.json");
    std::fs::write(&path, manifest.to_string()).unwrap();
    let cfg = cuteafd_loader_deepseek::families::deepseek_v4::DeepseekV4Config::read(dir.path(), 0).unwrap();
    let scratch = deepseek_v4_workspace_scratch(&manifest, "dsv4f", false, 4096, 64).unwrap();
    let runtime = deepseek_v4_workspace_geometry(&cfg, 4096, 64,
        compiled_c128_width(&manifest, "dsv4f").unwrap() * 128, 1, 2, scratch).unwrap();
    for gib in [31.8, 95.5] {
        let total = cuteafd_core::serving_capacity::GpuMemoryBudget::from_gib(gib).unwrap().0;
        for context in [16384, 32512, 32768] {
            // Pin the 4096 x 2 shape the runtime geometry above is built for;
            // unpinned, the descriptor estimate selects k3.
            let report = plan(dir.path(), &PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                rtx_bytes: vec![total], context_tokens: context, pool_tokens: Some(32768),
                prefill_lanes: 2, prefill_waves: 2,
                workspace_manifest: Some(path.clone()), ..Default::default()
            }), ..sparks(2) }).unwrap();
            let mut layout = report.memory_layout.unwrap();
            let notes = layout.notes.clone();
            let device = layout.devices.remove(0);
            let steps = device.items.iter().find(|i| i.group == "steps").unwrap_or_else(|| panic!("{gib} {context}: {notes:?}"));
            let intake = 2 * cuteafd_core::serving_capacity::spark_intake_allocation_bytes(2 * 4096 * cfg.dim as u64 * 2).unwrap()
                + 2 * cuteafd_core::serving_capacity::spark_intake_allocation_bytes(64 * cfg.dim as u64 * 2).unwrap();
            // Shared Recipe allocations are exact against the admitted facts.
            assert_eq!((steps.bytes, steps.basis), (runtime[0].fixed_device_bytes + intake, Basis::Exact));
            // The steps owner prices its shared cudaMalloc backing: the 2 MiB
            // tails are named owners beside it, never folded into the payload.
            let workspace_tail: u64 = runtime[0].requests.iter().filter(|&&bytes| bytes > (1 << 20))
                .map(|&bytes| bytes.div_ceil(2 << 20) * (2 << 20) - bytes).sum();
            let tails: u64 = device.items.iter()
                .filter(|item| item.group == cuteafd_loader_placement::placement::planner::ALLOCATION_GRANULARITY_GROUP)
                .map(|item| item.bytes).sum();
            assert!(workspace_tail > 0 && tails >= workspace_tail, "{workspace_tail} {tails}");
            let cache = cuteafd_loader_deepseek::serving_capacity::deepseek_v4_cache_geometry(&cfg, 1, 4096, 0).unwrap();
            assert_eq!(runtime[0].pool_unit_device_bytes, (2 * cuteafd_loader_deepseek::serving_capacity::V4_PACKED_MEMBERS as u64 + 64) * 4);
            // Records, rings, carry, RoPE and page tables share one request;
            // its payload and single allocation tail are charged exactly once.
            let sequences = cuteafd_core::serving_capacity::default_concurrency(total);
            let units = 32768 / 256 + sequences;
            let ring = cuteafd_core::prefix::swa_ring(cfg.window_size as u64, 4096, 256).unwrap().rows / 256;
            let packed = cuteafd_loader_deepseek::serving_capacity::V4KvLayout::new(&cfg, sequences as usize,
                ring as usize, units as usize, false, 0, context as usize,
                runtime[0].prefill_waves as usize, 64).unwrap();
            let kv = device.items.iter().filter(|item| item.group == "KV arena").collect::<Vec<_>>();
            assert_eq!(kv.len(), 1);
            assert_eq!(kv[0].bytes, cuteafd_loader_placement::placement::planner::sm120_request_backing(packed.bytes() as u64).unwrap());
            assert!(device.items.iter().all(|item| !matches!(item.group.as_str(), "records" | "lane page tables")));
            assert_eq!(cache.ranks[0].persistent_unit_bytes, cfg.compress_ratios.iter()
                .map(|&ratio| cuteafd_loader_deepseek::serving_capacity::deepseek_v4_layer_unit_bytes(ratio)).sum::<u64>());
            // The named reserve is the V4 family constant (0), independent of
            // the separately charged workspaces, code and graphs.
            assert_eq!(total - device.capacity_bytes, cuteafd_loader_placement::placement::reserve::gpu("deepseek_v4"));
        }
    }
}

#[test]
fn v4_missing_workspace_manifest_keeps_only_the_named_reserve() {
    use cuteafd_core::serving_capacity::GpuMemoryBudget;
    let dir = v4_snapshot();
    let total = GpuMemoryBudget::from_gib(31.8).unwrap().0;
    let solve = || plan(dir.path(), &PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
        rtx_bytes: vec![total], workspace_manifest: Some(dir.path().join("absent.json")),
        ..Default::default()
    }), ..sparks(2) }).unwrap().memory_layout.unwrap().devices.remove(0);
    // No small-card floor or 3 GiB minimum: family reserve plus 100MiB release padding.
    assert_eq!(total - solve().capacity_bytes, cuteafd_loader_placement::placement::reserve::gpu("deepseek_v4"));
    let reserved = cuteafd_core::memory_policy::MemoryPolicy { family_reserve: Some(3 << 30), ..Default::default() }
        .scoped(solve);
    // FAMILY_RESERVE replaces only the family constant, not 100MiB release padding.
    assert_eq!(total - reserved.capacity_bytes,
        (3 << 30) + cuteafd_core::memory_policy::MemoryPolicy::current().release_padding());
}

#[test]
fn v4_pool_first_defaults_and_explicit_layer_failure() {
    let dir = v4_snapshot();
    let solve = |bytes, pool_tokens, layers: Option<usize>| plan(dir.path(), &PlanOptions {
        layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![bytes], pool_tokens,
            onboard: Some(layers.map_or(cuteafd_loader_placement::placement::OnboardSetting::Auto, cuteafd_loader_placement::placement::OnboardSetting::Layers)), ..Default::default() }),
        ..sparks(2)
    }).unwrap();
    let large = solve(96 << 30, None, None);
    assert_eq!(large.phase_ledger.as_ref().unwrap().pool_policy.unwrap().target(), 2 << 20);
    assert!(large.memory_layout.unwrap().pool_tokens >= 2 << 20);
    let small = solve(24 << 30, None, None);
    assert_eq!(small.phase_ledger.as_ref().unwrap().pool_policy.unwrap().target(), 2 << 20);
    assert!(small.memory_layout.unwrap().pool_tokens > 0);
    let explicit = solve(24 << 30, Some(262144), Some(2));
    assert!(explicit.placement_supported);
    assert_eq!(explicit.memory_layout.unwrap().pool_tokens, 262144);
    // Explicit layers that do not fit beside the fixed demands keep the
    // solver's typed refusal, not a counterfactual second solve.
    let rejected = solve(16 << 30, Some(2 << 20), Some(4));
    assert!(!rejected.placement_supported);
    assert!(rejected.memory_layout.as_ref().unwrap().notes.iter().any(|n|
        n.starts_with("V4 pool-first placement:") && n.contains("memory budget 'rtx0'")),
        "{:?}", rejected.memory_layout.as_ref().unwrap().notes);
    // A count beyond the routed layers is refused, never clamped.
    let routed = crate::plan::open(dir.path()).unwrap().expert_catalog().unwrap().routed_experts().routed_layers();
    let beyond = solve(96 << 30, None, Some(routed + 1));
    assert!(!beyond.placement_supported);
    assert!(beyond.memory_layout.as_ref().unwrap().notes.iter().any(|n|
        n.contains(&format!("--rtx-expert-layers {} exceeds the {routed} routed layers", routed + 1))),
        "{:?}", beyond.memory_layout.as_ref().unwrap().notes);
    // Fixed onboarding leaves the automatic pool free to consume the remainder.
    let fixed = plan(dir.path(), &PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![24 << 30],
        onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(1)), ..Default::default() }), ..sparks(2) }).unwrap();
    assert!(fixed.placement_supported);
    assert_eq!(fixed.phase_ledger.as_ref().unwrap().pool_policy.unwrap().target(), 2 << 20);
    assert!(fixed.memory_layout.unwrap().pool_tokens > 1 << 20);
}

#[test]
fn launch_descriptions_match_the_shared_fixtures() {
    let fixtures: Vec<Value> =
        serde_json::from_str(include_str!("../../tests/fixtures/launch-families.json")).unwrap();
    assert!(fixtures.len() >= 10);
    for case in fixtures {
        let described = launch::describe(&case["config"]).map(|d| d.line()).ok();
        assert_eq!(described.as_deref(), case["line"].as_str(), "{}", case["name"]);
    }
}

// --- R09: placement options --------------------------------------------------

/// The review's observation: `--spark-ranks 0` divided by zero. Zero ranks is
/// the local-only placement: every routed expert on the coordinator GPU.
#[test]
fn observed_zero_ranks_panics() {
    let dir = qwen_snapshot(4);
    let report = plan(dir.path(), &sparks(0)).unwrap();
    assert_eq!((report.placement, report.spark_ranks), (ExpertPlacement::Local, 0));
    assert!(report.placement_supported && report.fits, "{}", render(&report));
    assert_eq!(component(&report, Component::RoutedExpert).owner.label(report.placement), "rtx (local)");
    // Over the coordinator budget: the shortfall is named.
    let tight = PlanOptions { coordinator_budget_bytes: 1 << 20, ..sparks(0) };
    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    let cfg = cuteafd_loader_qwen4::families::qwen4::Qwen4Config::from_hf(&checkpoint.config).unwrap();
    let mtp = cfg.mtp_layers > 0;
    let required = cuteafd_loader_qwen4::placement::families::qwen4::single_owner_weights(&checkpoint, &cfg, cfg.layers, mtp,
        layout::LayoutOptions::default().qwen_representation, false).unwrap()
        .checked_add(cuteafd_loader_qwen4::placement::families::qwen4::single_expert_weights(
            &crate::read_expert_catalog(dir.path()).unwrap(), cfg.layers, true, mtp).unwrap()).unwrap().0;
    let report = plan(dir.path(), &tight).unwrap();
    let refusal = format!("rtx0 resident weights need {required} bytes, over the {} byte weight budget", 1 << 20);
    assert!(!report.fits && report.hints.iter().any(|h| h.what.contains(&refusal)), "{}", render(&report));
    // GLM 5.x has no local expert package.
    let report = plan(snapshot(glm5_config(), &glm5_tensors(|n, r, k| fp8(n, r, k, None))).path(), &sparks(0)).unwrap();
    assert!(!report.placement_supported && !report.executable());
    assert!(report.hints.iter().any(|h| h.what.contains("unsupported: no local expert package for glm5")));
}

#[test]
fn spark_rank_options_follow_transport_and_packages() {
    let flash = snapshot_tp(mimo_flash_config(), &mimo_flash_tensors(), Some(1));
    let qwen = qwen_snapshot(4);
    let dsv41 = strict_v41_snapshot(false);
    let mimo_input = BudgetedPlanInput::open(flash.path()).unwrap();
    let qwen_input = BudgetedPlanInput::open(qwen.path()).unwrap();
    let v41_input = BudgetedPlanInput::open(dsv41.path()).unwrap();
    for ranks in 0..=9 {
        let options = PlanOptions { layout: None, ..sparks(ranks) };
        if ranks > cuteafd_core::MAX_SPARK_WORLD {
            let error = plan(flash.path(), &options).unwrap_err();
            assert!(matches!(error, PlanError::InvalidOption { option: "spark ranks", .. }), "{ranks}: {error}");
            continue;
        }
        // The small FP8 fixture retains its shipped six-rank ceiling; width
        // coverage alone does not override the checkpoint size policy.
        let mimo = mimo_input.plan(&options).unwrap();
        assert_eq!(mimo.placement_supported, matches!(ranks, 2..=6), "mimo {ranks}");
        if ranks > 6 {
            assert!(mimo.hints.iter().any(|hint| hint.what.contains("supported range")), "{}", render(&mimo));
        }
        if ranks == 0 { assert!(mimo.hints.iter().any(|h| h.what.contains("BF16 package manifest"))); }
        assert_eq!(qwen_input.plan(&options).unwrap().placement_supported, matches!(ranks, 0..=4), "qwen {ranks}");
        let v41_options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            workspace_manifest: v41_workspace(dsv41.path()), ..Default::default()
        }), ..options.clone() };
        let v41 = v41_input.plan(&v41_options).unwrap();
        assert_eq!(v41.placement_supported, matches!(ranks, 2..=8), "v41 {ranks}: {}", render(&v41));
    }
}

#[test]
fn qwen_empty_h128_spark_ranks_are_geometry_invalid_not_fit() {
    let qwen = qwen_snapshot(4);
    for ranks in [6] {
        let options = sparks(ranks);
        let report = plan(qwen.path(), &options).unwrap();
        assert!(!report.fits && !report.placement_supported && !report.executable());
        assert!(report.hints.iter().any(|hint| hint.what.contains("geometry-invalid")), "{}", render(&report));
    }
    // A missing TP5 package is distinct from invalid geometry: all five
    // ranks own one H128 block, even before its hardware gate qualifies it.
    let report = plan(qwen.path(), &sparks(5)).unwrap();
    assert!(report.fits);
    assert!(!report.hints.iter().any(|hint| hint.what.contains("geometry-invalid")));
}

#[test]
fn exl3_tp6_geometry_remains_supported_for_glm_and_flash() {
    // V4.1 EXL3 TP6 stays refused until it qualifies on remote experts (c7fb59ce).
    for (mut config, prefix, hidden, intermediate) in [
        (glm5_config(), "model.layers.1.mlp.experts.0.gate_proj", 6144, 2048),
        (glm5_flash_config(2), "model.language_model.layers.1.mlp.experts.0.gate_proj", 4096, 2048),
    ] {
        config["quantization_config"] = exl3_compact(4);
        // The GLM solver validates resident headers independently of expert geometry.
        let mut tensors = if hidden == 6144 { glm5_tensors(|_, _, _| Vec::new()) } else {
            let mut tensors = glm5_flash_tensors(&config);
            tensors.retain(|(name, ..)| !name.contains(".mlp.experts."));
            tensors
        };
        let mut projections = Vec::new();
        if prefix.starts_with("layers.") {
            tensors.extend(exl3(prefix, intermediate, hidden, 4));
            projections.push((prefix.to_string(), 4, hidden, intermediate));
        } else {
            let stem = prefix.strip_suffix("0.gate_proj").unwrap();
            let count = if hidden == 6144 { 256 } else { 288 };
            for expert in 0..count {
                for (projection, n, k) in [("gate_proj", intermediate, hidden), ("up_proj", intermediate, hidden),
                    ("down_proj", hidden, intermediate)] {
                    let name = format!("{stem}{expert}.{projection}");
                    tensors.extend(exl3(&name, n, k, 4));
                    projections.push((name, 4, k, n));
                }
            }
        }
        let dir = snapshot(config, &tensors);
        write_quantize_config(dir.path(), &exl3_manifest(&exl3_compact(4), &projections));
        let report = plan(dir.path(), &sparks(6)).unwrap();
        assert!(report.placement_supported && report.fits && report.executable(), "{}", render(&report));
        assert!(report.experts.as_ref().unwrap().spark_worlds.contains(&6));
        assert!(!report.hints.iter().any(|hint| hint.what.contains("geometry-invalid")), "{}", render(&report));
    }
}

#[test]
fn qwen_nvfp4_preserves_shipped_six_and_refuses_seven_and_eight() {
    let mut config = qwen4_config(1);
    config["quantization_config"] = json!({"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16});
    let mut tensors = Vec::new();
    for expert in 0..512 {
        for (projection, n, k) in [("gate_proj", 640, 2560), ("up_proj", 640, 2560), ("down_proj", 2560, 640)] {
            let prefix = format!("model.language_model.layers.0.mlp.experts.{expert}.{projection}");
            tensors.extend([
                t(format!("{prefix}.weight"), "U8", &[n, k / 2]),
                t(format!("{prefix}.weight_scale"), "F8_E4M3", &[n, k / 16]),
                t(format!("{prefix}.weight_scale_2"), "F32", &[]),
                t(format!("{prefix}.input_scale"), "F32", &[]),
            ]);
        }
    }
    tensors.extend(qwen4_coordinator(&config, false));
    let dir = snapshot(config, &tensors);
    let legacy = plan(dir.path(), &sparks(6)).unwrap();
    assert!(legacy.placement_supported, "{}", render(&legacy));
    assert!(legacy.spark_range_refusal.is_none());
    let recipe = experts::spark_recipe("qwen4:nvfp4", 640, 6).unwrap();
    assert_eq!(recipe.slicing, cuteafd_loader_placement::formats::fp8_experts::Slicing::Padded);
    assert_eq!(recipe.widths, [128; 6]);
    let columns = crate::plan::open(dir.path()).unwrap().spark_ranges(&PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default() }), ..Default::default() }).unwrap();
    assert_eq!(columns.len(), 2);
    if let Some(single) = &columns[0].range {
        assert!(columns[1].range.as_ref().unwrap().minimum <= single.minimum);
    }
    for column in &columns {
        assert_eq!(column.policy.maximum, 6);
        assert_eq!(column.policy.width_cap, 2);
        let six = column.counts.iter().find(|count| count.sparks == 6).unwrap();
        assert!(six.padded && six.shipped_exception);
        assert_eq!((six.unit_columns, six.source_block_columns), (128, 16));
        assert_eq!(recipe.rule, cuteafd_core::tp_units::UnitRule::LayerRotation);
        assert_eq!(six.rule, recipe.rule);
        assert_eq!(six.resolved_width_columns, Some(vec![128; 6]));
    }
    let text = spark_range::render(&columns);
    assert!(text.contains("width_cap=2") && text.contains("shipped exception"), "{text}");
    for ranks in [7, 8] {
        let report = plan(dir.path(), &sparks(ranks)).unwrap();
        assert!(!report.executable());
        assert!(matches!(report.spark_range_refusal,
            Some(spark_range::RangeRefusal::Unsupported { maximum: 6, .. })), "{}", render(&report));
    }
}

#[test]
fn invalid_budgets_are_typed_option_errors() {
    for gib in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0, 1e30, f64::MIN_POSITIVE] {
        assert!(matches!(budget_bytes("--spark-budget-gib", gib), Err(PlanError::InvalidOption { .. })), "{gib}");
    }
    assert_eq!(budget_bytes("--spark-budget-gib", 100.0).unwrap(), 100 << 30);
    let dir = qwen_snapshot(4);
    for options in [PlanOptions { spark_budget_bytes: Some(0), ..sparks(4) }, PlanOptions { coordinator_budget_bytes: 0, ..sparks(0) }] {
        assert!(matches!(plan(dir.path(), &options), Err(PlanError::InvalidOption { .. })));
    }
}

#[test]
fn explicit_spark_ceiling_updates_all_layout_budgets_without_changing_defaults() {
    let mut options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default() }), ..Default::default() };
    options.apply_spark_budget();
    assert_eq!(options.spark_budget_bytes, None);
    assert_eq!(options.layout.as_ref().unwrap().spark_capacities(6), cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes());
    assert_eq!(options.layout.as_ref().unwrap().spark_allocation_budget_bytes, None);
    for budget in [82 << 30, 112 << 30] {
        options.spark_budget_bytes = Some(budget);
        options.apply_spark_budget();
        assert_eq!(options.spark_capacities(1), vec![budget]);
        assert_eq!(options.layout.as_ref().unwrap().spark_bytes, budget);
        assert_eq!(options.layout.as_ref().unwrap().spark_allocation_budget_bytes, Some(budget));
    }
}

#[test]
fn capacity_suggests_a_packaged_rank_count() {
    // One layer of Qwen EXL3 K4 experts.
    let dir = qwen_snapshot(4);
    let routed = component(&plan(dir.path(), &sparks(2)).unwrap(), Component::RoutedExpert).bytes;
    // Qwen's 5 blocks over 2, 3, 4 ranks: the widest holds 3/5, 2/5, 2/5 (padded to 128 rows).
    let budget = (routed as f64 * 0.45) as u64;
    let report = plan(dir.path(), &PlanOptions { spark_budget_bytes: Some(budget), ..sparks(2) }).unwrap();
    assert!(!report.fits && report.min_spark_ranks == Some(3), "{}", render(&report));
    let report = plan(dir.path(), &PlanOptions { spark_budget_bytes: Some(budget), ..sparks(3) }).unwrap();
    assert!(report.fits && report.executable(), "{}", render(&report));
}

#[test]
fn qwen_spark_encoder_candidate_enforces_its_physical_budget() {
    use cuteafd_core::memory_layout::DeviceKind;
    let mut config = qwen4_config(1);
    config["vision_config"] = json!({"depth":27,"hidden_size":1152,"intermediate_size":4304,
        "num_heads":16,"num_position_embeddings":2304,"out_hidden_size":2560,
        "patch_size":16,"temporal_patch_size":2,"spatial_merge_size":2,
        "hidden_act":"gelu_pytorch_tanh","deepstack_visual_indexes":[]});
    let (mut tensors, manifest) = qwen4_exl3(1, 4);
    tensors.extend(qwen4_coordinator(&config, false));
    tensors.extend([
        t("model.visual.patch_embed.proj.weight", "BF16", &[1152, 3, 2, 16, 16]),
        t("model.visual.patch_embed.proj.bias", "BF16", &[1152]),
        t("model.visual.blocks.0.norm1.weight", "BF16", &[1152]),
        t("model.visual.blocks.0.norm1.bias", "BF16", &[1152]),
    ]);
    let dir = snapshot(config, &tensors);
    write_quantize_config(dir.path(), &manifest);
    let mut options = PlanOptions {
        vision: MediaMode::Spark(Some(0)),
        layout: Some(layout::LayoutOptions {
            host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), host_cache_bytes: Some(0),
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], pool_tokens: Some(32768), target_pool_tokens: Some(32768),
            onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(1)), ..Default::default()
        }), ..sparks(1)
    };
    let roomy = plan(dir.path(), &options).unwrap();
    assert!(roomy.executable(), "{}", render(&roomy));
    assert_eq!(roomy.encoder.as_ref().unwrap().kind, cuteafd_loader_plan::plan::encoder::EncoderKind::Spark { rank: 0 });
    let spark = roomy.memory_layout.as_ref().unwrap().devices.iter()
        .find(|device| device.kind == DeviceKind::Spark).unwrap();
    let required = spark.used_bytes();
    assert!(spark.items.iter().any(|item| item.group.starts_with("cuBLAS handles:")));
    assert!(spark.items.iter().any(|item| item.group.starts_with("cuBLAS first use")));
    options.layout.as_mut().unwrap().spark_bytes = required;
    let exact = plan(dir.path(), &options).unwrap();
    assert!(exact.executable(), "{}", render(&exact));
    options.layout.as_mut().unwrap().spark_bytes = required - 1;
    let short = plan(dir.path(), &options).unwrap();
    assert!(!short.executable() && !short.placement_supported, "{}", render(&short));
    assert!(short.hints.iter().any(|hint| hint.what.contains("memory budget 'spark0'")), "{}", render(&short));
}

#[test]
fn capacity_counts_the_widest_rank_of_an_uneven_split() {
    // 2048 = 16 whole 128-blocks: six ranks hold 3, 3, 3, 3, 2, 2 of them, so the
    // widest carries 3/16 of the routed bytes, not 1/6.
    let mut tensors = glm5_flash_tensors(&glm5_flash_config(2));
    tensors.retain(|(name, ..)| !name.contains(".mlp.experts."));
    for proj in ["gate_proj", "up_proj"] {
        tensors.extend(fp8(&format!("model.language_model.layers.1.mlp.experts.0.{proj}"), 2048, 4096, None));
    }
    tensors.extend(fp8("model.language_model.layers.1.mlp.experts.0.down_proj", 4096, 2048, None));
    let dir = snapshot(glm5_flash_config(2), &tensors);
    let routed = component(&plan(dir.path(), &sparks(6)).unwrap(), Component::RoutedExpert).bytes as f64;
    let report = plan(dir.path(), &PlanOptions { spark_budget_bytes: Some((routed * 0.18) as u64), ..sparks(6) }).unwrap();
    assert!((report.spark_rank_share - 3.0 / 16.0).abs() < 1e-12, "{}", report.spark_rank_share);
    assert!(!report.fits, "3/16 of the routed bytes exceeds 0.18");
    let report = plan(dir.path(), &PlanOptions { spark_budget_bytes: Some((routed * 0.19) as u64), ..sparks(6) }).unwrap();
    assert!(report.fits && report.min_spark_ranks == Some(6), "{}", render(&report));
}

#[test]
fn glm5_flash_layout_charges_the_engine_step_workspaces_and_headroom() {
    use cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextConfig;
    use cuteafd_loader_glm5_flash::{serving_capacity::glmf_manifest_scratch, serving_capacity::glmf_step_scratch, serving_capacity::glmf_step_workspaces, serving_capacity::GlmfStepShape};
    use cuteafd_core::memory_layout::{Basis, Category};
    let config = glm5_flash_config(2);
    let dir = snapshot(config.clone(), &glm5_flash_tensors(&config));
    // The GLM programs' scratch of an export (the engine reads the same manifest).
    let programs: Vec<Value> = [("glmf_mhc_pre", 26_214_400u64), ("glmf_index_producer_m64", 561_152),
        ("glmf_index_topk_decode_m64", 8_653_824), ("glmf_mhc_post_pre_m64", 409_600), ("glmf_kda_m64", 10_526_720), ("glmf_kda_w8_m64", 10_526_720),
        ("glmf_mla_producer_m64", 2_359_296), ("glmf_o_m64", 2_097_152), ("glmf_sparse_mla_decode_m64", 8_404_992),
        ("glmf_ffn_i2048_m64", 786_432), ("glmf_ffn_i12288_m64", 4_718_592), ("glmf_index_producer_m4096", 35_913_728),
        ("glmf_index_topk_prefill_m4096", 558_007_296), ("glmf_mhc_post_pre_m4096", 26_214_400),
        ("glmf_kda_m4096", 782_236_672), ("glmf_kda_w8_m4096", 782_236_672), ("glmf_mla_producer_m4096", 168_296_448), ("glmf_o_m4096", 203_423_744),
        ("glmf_sparse_mla_prefill_m4096", 1_048_576), ("glmf_ffn_i2048_m4096", 67_633_152),
        ("glmf_ffn_i12288_m4096", 353_894_400)].into_iter()
        .map(|(name, bytes)| json!({"name": name, "scratch_bytes_at_capacity": {"scratch": bytes}})).collect();
    let manifest = json!({"capacities": {"decode_rows": 64, "prefill_rows": 4096, "max_context": 131_072},
        "programs": programs});
    let path = dir.path().join("PROGRAMS.json");
    std::fs::write(&path, manifest.to_string()).unwrap();
    let cfg = GlmNextConfig::from_hf(&config).unwrap();
    let lookup = glmf_manifest_scratch(&manifest);
    // Per-slot native scratch supports every admitted wave count and unit width.
    for (lanes, rows, headroom) in [(2u64, 4096u64, 2u64 << 30), (3, 2752, 1 << 30), (4, 2048, 1 << 30)] {
        let options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), drafter_bytes: 256 << 20, rtx_bytes: vec![32 << 30], prefill_lanes: lanes,
            prefill_rows: rows, context_tokens: 131_072, workspace_manifest: Some(path.clone()),
            ..Default::default() }), ..sparks(4) };
        let memory = cuteafd_core::memory_policy::MemoryPolicy { family_reserve: Some(headroom), ..Default::default() }
            .scoped(|| plan(dir.path(), &options)).unwrap().memory_layout.unwrap();
        let gpu = &memory.devices[0];
        // The card budget excludes both family headroom and 100MiB release padding.
        assert_eq!(gpu.capacity_bytes, (32 << 30) - headroom
            - cuteafd_core::memory_policy::MemoryPolicy::current().release_padding());
        // What the engine allocates from the same arithmetic and manifest.
        let shape = GlmfStepShape { lead: true, split: false, local_experts: false, tp2_experts: false, spark: true, partial_bytes: 2,
            output_shard: false, table_pages: 2048, table_pool_pages: 512 };
        let engine = glmf_step_workspaces(&cfg, lanes as usize, rows, 64, &shape,
            glmf_step_scratch(&lookup, &cfg, Default::default(), 64, true).unwrap(),
            glmf_step_scratch(&lookup, &cfg, Default::default(), rows, false).unwrap()).device_bytes();
        let steps = gpu.items.iter().find(|i| i.category == Category::Workspace && i.group == "steps").unwrap();
        assert_eq!((steps.bytes, steps.basis), (engine, Basis::Exact),
            "the step workspaces and every lane's intake planes");
    }
    // A 32 GiB plan must use the selected precision, including state and marks.
    let planned = |state, fp8, manifest_path: &std::path::Path| {
        let options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            rtx_bytes: vec![32 << 30], drafter_bytes: 256 << 20, context_tokens: 131_072,
            workspace_manifest: Some(manifest_path.to_path_buf()),
            glmf_representation: cuteafd_loader_glm5_flash::families::glm5_flash::resident::GlmfRepresentation {
                kda_fp8: fp8, ..Default::default() }, kda_state: state,
            ..Default::default() }), ..sparks(4) };
        plan(dir.path(), &options).unwrap().memory_layout.unwrap()
    };
    let mut s16 = manifest.clone();
    for (name, bytes) in [("glmf_kda_s16_m64", 10_526_720), ("glmf_kda_s16_m4096", 782_236_672),
        ("glmf_kda_s16t_m4096", 782_236_672), ("glmf_kda_w8_s16_m64", 10_526_720),
        ("glmf_kda_w8_s16_m4096", 782_236_672), ("glmf_kda_w8_s16t_m4096", 782_236_672)] {
        s16["programs"].as_array_mut().unwrap().push(json!({"name":name,"scratch_bytes_at_capacity":{"scratch":bytes}}));
    }
    let s16_path = dir.path().join("S16.json");
    std::fs::write(&s16_path, s16.to_string()).unwrap();
    use cuteafd_loader_placement::family_options::KdaStateStorage;
    let f32 = planned(KdaStateStorage::F32, false, &s16_path);
    let bf16 = planned(KdaStateStorage::Bf16, false, &s16_path);
    let tile = planned(KdaStateStorage::Bf16Tile, false, &s16_path);
    // State, not the grown KV pool: the pool absorbs whatever memory the
    // precision leaves, so it must not mask the state comparison.
    let state_bytes = |memory: &cuteafd_core::memory_layout::MemoryLayout| memory.devices[0].items.iter()
        .filter(|i| i.category == Category::Kv && i.group != "KV pool").map(|i| i.bytes).sum::<u64>();
    assert!(state_bytes(&f32) > state_bytes(&bf16));
    assert_eq!(state_bytes(&bf16), state_bytes(&tile));
    let w8_s16 = planned(KdaStateStorage::Bf16, true, &s16_path);
    assert!(!w8_s16.devices[0].items.is_empty(), "{:?}", w8_s16.notes);
    assert_eq!(state_bytes(&w8_s16), state_bytes(&bf16));
    let weights = |m: &cuteafd_core::memory_layout::MemoryLayout| m.devices[0].items.iter()
        .filter(|i| i.category == Category::Weights).map(|i| i.bytes).sum::<u64>();
    assert!(weights(&w8_s16) < weights(&bf16));
    let mut missing_s16 = s16.clone();
    missing_s16["programs"].as_array_mut().unwrap().retain(|p| p["name"] != "glmf_kda_w8_s16_m4096");
    let missing_s16_path = dir.path().join("MISSING-W8-S16.json");
    std::fs::write(&missing_s16_path, missing_s16.to_string()).unwrap();
    assert!(planned(KdaStateStorage::Bf16, true, &missing_s16_path).notes.iter()
        .any(|n| n.contains("lacks the requested step scratch")));
    let mut missing = s16.clone();
    missing["programs"].as_array_mut().unwrap().retain(|p| p["name"] != "glmf_kda_w8_m4096");
    let missing_path = dir.path().join("MISSING-W8.json");
    std::fs::write(&missing_path, missing.to_string()).unwrap();
    assert!(planned(KdaStateStorage::F32, true, &missing_path).notes.iter()
        .any(|n| n.contains("lacks the requested step scratch")));
    // Without a manifest: the one-GPU allowance, never below the default lanes' rows in flight.
    let options = |lanes: u64, rows: u64| PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), drafter_bytes: 256 << 20, rtx_bytes: vec![32 << 30],
        prefill_lanes: lanes, prefill_rows: rows, workspace_manifest: Some(dir.path().join("absent.json")),
        ..Default::default() }), ..sparks(4) };
    let steps = |lanes, rows| plan(dir.path(), &options(lanes, rows)).unwrap().memory_layout.unwrap().devices[0].items
        .iter().find(|i| i.group == "steps").unwrap().bytes;
    let allowance = 268 * (1 << 30) / 100;
    assert_eq!(steps(2, 4096), allowance);
    assert_eq!(steps(3, 2752), allowance * 8256 / 8192);
    assert_eq!(steps(4, 2048), allowance);
    let refused = plan(dir.path(), &options(4, 4096)).unwrap();
    assert!(!refused.placement_supported);
    assert!(refused.hints.iter().any(|hint| hint.what.contains("live-slot reserve")));
}

/// `--fp8-head packed` reaches the plan: its notes name the exact 12-bit head, the target weights
/// charge its PackedHeadLayout bytes instead of the FP8 or BF16 ones, the drafter's coarse-plane
/// scratch is a workspace of its own, and a head split refuses it.
#[test]
fn glm5_flash_layout_charges_the_packed_head_on_one_gpu() {
    use cuteafd_loader_glm5_flash::families::glm5_flash::resident::{GlmfHeadFormat, GlmfRepresentation};
    use cuteafd_core::memory_layout::{Category, MemoryLayout};
    let config = glm5_flash_config(2);
    let dir = snapshot(config.clone(), &glm5_flash_tensors(&config));
    let planned = |head, gpus: usize| {
        let options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            rtx_bytes: vec![32 << 30; gpus], head_split: gpus == 2, drafter_bytes: 256 << 20, context_tokens: 131_072,
            glmf_representation: GlmfRepresentation { head, ..Default::default() }, ..Default::default() }), ..sparks(4) };
        plan(dir.path(), &options).unwrap()
    };
    // Arena tails inherit Weights; compare requested bytes, not rounded physical backings.
    let weights = |memory: &MemoryLayout| memory.devices[0].items.iter()
        .filter(|item| item.category == Category::Weights && item.group == "weight arena")
        .map(|item| item.bytes).sum::<u64>();
    let draft_scratch = |memory: &MemoryLayout| memory.devices[0].items.iter()
        .filter(|item| item.group == "packed head draft scratch").map(|item| item.bytes).sum::<u64>();
    let [bf16, fp8, packed] = [GlmfHeadFormat::Bf16, GlmfHeadFormat::Fp8, GlmfHeadFormat::Packed].map(|head| {
        let report = planned(head, 1);
        assert!(report.placement_supported, "{head:?}: {:?}", report.hints);
        let memory = report.memory_layout.unwrap();
        assert!(memory.notes.iter().any(|note| note.contains(&format!("shared target/draft head: {}", head.name()))),
            "{:?}", memory.notes);
        memory
    });
    // The fixture's [64, 4096] head: BF16 512 KiB, FP8 values and row128 scales, exact 12-bit layout.
    assert_eq!(weights(&bf16) - weights(&fp8), 524_288 - 270_336);
    assert_eq!(weights(&packed) - weights(&fp8), 395_776 - 270_336);
    assert_eq!([draft_scratch(&bf16), draft_scratch(&fp8), draft_scratch(&packed)], [0, 0, 1 << 20]);
    for ranks in [1, 2] {
        let report = planned(GlmfHeadFormat::Auto, ranks);
        assert!(report.placement_supported, "auto TP{ranks}: {:?}", report.hints);
        let memory = report.memory_layout.unwrap();
        assert!(memory.notes.iter().any(|note|
            note.contains(&format!("shared target/draft head: {}", GlmfHeadFormat::Bf16.name()))));
        // DFlash borrows the BF16 head through tensor-op GEMM even with an Lt target head.
        let handles: u64 = memory.devices.iter().flat_map(|device| &device.items)
            .filter(|item| item.group.starts_with("cuBLAS handles: glmf/blas/serve"))
            .map(|item| item.bytes).sum();
        assert_eq!(handles, 64 << 20);
        let initialization: u64 = memory.devices.iter().flat_map(|device| &device.items)
            .filter(|item| item.group.starts_with("BLAS device initialization"))
            .map(|item| item.bytes).sum();
        assert_eq!(initialization, 2 << 20);
    }
    let split = planned(GlmfHeadFormat::Packed, 2);
    assert!(!split.placement_supported);
    assert!(split.hints.iter().any(|hint| hint.what.contains("one coordinator GPU")), "{:?}", split.hints);
}

#[test]
fn glm5_flash_selected_working_set_drives_plan_request_and_runtime_buffers() {
    use cuteafd_loader_glm5_flash::placement::families::glm5_flash as glmf;
    use cuteafd_loader_placement::{placement, placement::Baseline, placement::Onboard};
    use cuteafd_loader_glm5_flash::families::glm5_flash::{GlmNextConfig, resident};
    use cuteafd_loader_glm5_flash::{serving_capacity::glmf_manifest_scratch, serving_capacity::glmf_step_scratch, serving_capacity::glmf_step_workspaces, serving_capacity::glmf_table_pages, serving_capacity::GlmfScratchOptions, serving_capacity::GlmfStepShape};
    use cuteafd_core::memory_layout::{Category, DeviceKind};
    let mut config = glm5_flash_config(4);
    config["text_config"]["num_nextn_predict_layers"] = json!(1);
    let cfg = GlmNextConfig::from_hf(&config).unwrap();
    let mut tensors = glm5_flash_tensors(&config);
    let native: Vec<_> = tensors.iter().filter(|(name, ..)| name.contains(".layers.3.mlp.experts.0."))
        .map(|(name, dtype, shape)| (name.replace(".layers.3.", ".layers.4."), *dtype, shape.clone())).collect();
    tensors.extend(native);
    // Native local admission owns every expert, not just the example expert headers.
    let expert_zero: Vec<_> = tensors.iter().filter(|(name, ..)| name.contains(".mlp.experts.0.")).cloned().collect();
    for expert in 1..cfg.experts {
        tensors.extend(expert_zero.iter().map(|(name, dtype, shape)|
            (name.replace(".mlp.experts.0.", &format!(".mlp.experts.{expert}.")), *dtype, shape.clone())));
    }
    let dir = snapshot(config, &tensors);
    let share = dir.path().join("share");
    let package = dir.path().join("lib/fp8/fp8-glmf");
    std::fs::create_dir_all(&share).unwrap();
    std::fs::create_dir_all(&package).unwrap();
    std::fs::write(package.join("manifest.json"), json!({"layouts":{"tp2":{
        "abi_version":7,"projection":"bf16","activation":"silu_bf16_product","swiglu_limit":0.0,"swiglu_alpha":1.0,"swiglu_beta":0.0,"weights":"fp8","capacities":[{"capacity":4096,"scratch_bytes":12345}]}}}).to_string()).unwrap();
    let programs: Vec<_> = ["mhc_post_pre", "kda", "mla_producer", "o", "ffn_i2048",
        "ffn_i12288", "index_producer"].into_iter().flat_map(|name|
            ["m64", "m4096"].map(move |cap| format!("glmf_{name}_{cap}")))
        .chain(["glmf_mhc_pre", "glmf_sparse_mla_decode_m64", "glmf_sparse_mla_prefill_m4096",
            "glmf_index_topk_decode_m64", "glmf_index_topk_prefill_m4096"].map(str::to_string))
        .map(|name| json!({"name":name,"scratch_bytes_at_capacity":{"scratch":4096}})).collect();
    let manifest = json!({"capacities":{"max_context":262144},"programs":programs});
    let path = share.join("PROGRAMS.json");
    std::fs::write(&path, manifest.to_string()).unwrap();
    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    let mut catalog = crate::read_expert_catalog(dir.path()).unwrap();
    assert_eq!(catalog.routed_experts().layers, cfg.layers);
    assert!(catalog.fp8().unwrap().has_layer(cfg.layers));
    crate::expert_catalog_dispatch::select_catalog_draft(&mut catalog, spec::DraftOwnership::None).unwrap();
    assert!(!catalog.fp8().unwrap().has_layer(cfg.layers));
    assert!(catalog.fp8().unwrap().has_layer(cfg.layers - 1));
    let lookup = glmf_manifest_scratch(&manifest);
    let scratch = GlmfScratchOptions { split: true, ..Default::default() };
    let decode = glmf_step_scratch(&lookup, &cfg, scratch, 64, true).unwrap();
    let prefill = glmf_step_scratch(&lookup, &cfg, scratch, 4096, false).unwrap();
    let (table_pages, table_pool_pages) = glmf_table_pages(262144);
    let shape = GlmfStepShape { lead: true, split: true, local_experts: false, tp2_experts: true,
        spark: true, partial_bytes: 2, output_shard: false,
        table_pages, table_pool_pages };
    // Configured peers with all RTX, mixed, all Spark, then the serial zero-peer deployment.
    // Heads is requested: a two-GPU build whose manifest lacks the context programs refuses
    // `context` (the default there, #202), and this fixture plans heads' working set.
    for (peers, setting, expected_rtx) in [(4, cuteafd_loader_placement::placement::OnboardSetting::Auto, 3),
        (4, cuteafd_loader_placement::placement::OnboardSetting::Layers(1), 1), (4, cuteafd_loader_placement::placement::OnboardSetting::Layers(0), 0),
        (0, cuteafd_loader_placement::placement::OnboardSetting::Auto, 3)] {
        let lanes = if expected_rtx == 3 { 1 } else { 2 };
        let onboard = setting.resolve(cfg.dense.iter().filter(|dense| !**dense).count());
        let options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            rtx_bytes: vec![placement::inventory::PRO_TOTAL_BYTES; 2], head_split: true,
            context_tokens: 262144, pool_tokens: Some(2 << 20), onboard: Some(setting),
            prefill_rows: 4096, prefill_lanes: lanes, state_slots: Some(8), prefix_slots: Some(8),
            glmf_drafter_disabled: true, glmf_prefill_expanded: false, host_cache_bytes: Some(0),
            glmf_representation: resident::GlmfRepresentation { kda_fp8: false, head: cuteafd_loader_glm5_flash::families::glm5_flash::resident::GlmfHeadFormat::Bf16, output_shard: false },
            workspace_manifest: Some(path.clone()), ..Default::default() }),
            attention_placement: Some(AttentionPlacement::Heads), ..sparks(peers) };
        let report = plan(dir.path(), &options).unwrap();
        assert!(report.placement_supported, "{}", render(&report));
        let opts = options.layout.as_ref().unwrap();
        let input = glmf::GlmfInputs { native_core: None, decode_graphs: true, target_pool_tokens: None,
            blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
        resident_weight_limit: None, spark_reply_format: cuteafd_core::SparkReplyFormat::Bf16, context: cuteafd_loader_placement::placement::planner::Context::pinned(opts.context_tokens), attention: Default::default(), cfg: &cfg, layers: cfg.layers, local_tp2_exl3: false,
            gpus: opts.rtx_bytes.iter().map(|&total| (total, Baseline::Planned {
                context_bytes: placement::ArchContext::coordinator(total, None).context_bytes,
                loaded_bytes: 0 })).collect(),
            pending_code: opts.rtx_bytes.iter().enumerate().map(|(rank, &total)|
                placement::inventory::loaded_code_allowance("glmf", "fp8", true, rank as u8,
                    placement::ArchContext::for_device("sm_120", total),
                    Some(&placement::ProgramSet::from_manifest(&manifest, &["glmf", "glmf2"]))).bytes).collect(),
            headroom_bytes: cuteafd_loader_placement::placement::reserve::gpu("glm5_flash"),
            spark_ranks: peers, prefill_lanes: lanes, prefill_rows: 4096, decode_rows: 64, partial_bytes: 2,
            max_context: 262144, sequences: 8, speculation: false, state_slots: 8, mark_slots: 8,
            mark_rings: [0; 2], pool_marks: false, index: opts.glmf_index, kda_state_bytes: 4, shared_replay: false,
            representation: opts.glmf_representation,
            resident: resident::resident_weights(&checkpoint, &cfg, cfg.layers, 2, opts.glmf_representation).unwrap(),
            workspace: glmf::step_workspace_demands(&cfg, lanes as usize, 4096, 64, shape, decode, prefill),
            local_workspace: glmf::step_workspace_demands(&cfg, lanes as usize, 4096, 64,
                GlmfStepShape { spark: false, ..shape }, decode, prefill),
            // The plan's own startup graph bound (no graph-budget user key).
            experts: glmf::expert_costs(&catalog, true).unwrap(),
            expert_workspace: 0, tp2_workspace: [glmf::expert_workspace(&catalog, Some(&path), 4096, 2).unwrap(); 2],
            drafter_bytes: 0, drafter_weights: placement::ResidentWeights::default(), drafter_scratch: vec![0; 2], drafter_requests: None, drafter_bridge: None, requested_pool: Some(2 << 20), onboard,
            expert_swap_boundary: cuteafd_core::expert_cache::ExpertSwapBoundary::Off,
            expert_static_ranking: None,
            saved_use: None,
            expert_static_budget_bytes: None,
        };
        let mut process = glmf::admission::ProcessOwners::new((512 << 30, 512 << 30), 8 << 30).with_spark_capacities(cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes());
        process.target(&checkpoint, &input).unwrap();
        process.serving(&input, 0, 0, 0, 0).unwrap();
        process.spark_link(&input, checkpoint.spark_input_is_bf16()).unwrap();
        let selected = glmf::admission::prepare(&input, 188, true, process).unwrap().admit().unwrap();
        assert_eq!(report.phase_ledger.as_ref().unwrap().pool_policy, selected.solved.pool_policy);
        let (placed, working) = (&selected.placement, &selected.working);
        assert_eq!(working.rtx_layers.len(), expected_rtx);
        assert_eq!(placed.onboard_layers, expected_rtx);
        let spark = !working.spark_layers.is_empty();
        assert_eq!((working.spark_ranks, working.prefill_lanes), if spark { (4, lanes) } else { (0, lanes) });
        assert_eq!(selected.solved.decisions.prefill.waves, working.prefill_lanes);
        if expected_rtx == 0 {
            assert!(!selected.solved.facts.allocations.iter().any(|owner| owner.group == "RTX expert arena"));
        }
        if peers == 0 {
            let rank_weights: Vec<_> = input.resident.iter().enumerate().map(|(rank, resident)|
                resident.embedding + resident.weights
                    + input.experts.iter().map(|cost| cost.half[rank].resident).sum::<u64>()).collect();
            let budget = rank_weights.iter().copied().max().unwrap() + (1 << 20);
            let local = PlanOptions { coordinator_budget_bytes: budget, ..options.clone() };
            let fitted = plan(dir.path(), &local).unwrap();
            assert!(fitted.executable(), "{}", render(&fitted));
            assert!(!fitted.hints.iter().any(|hint| hint.what.contains("resident weights need")));
            let weight_rejected = plan(dir.path(), &PlanOptions {
                coordinator_budget_bytes: budget - (2 << 20), ..local.clone()
            }).unwrap();
            assert!(!weight_rejected.fits && !weight_rejected.executable());
            assert!(weight_rejected.hints.iter().any(|hint| hint.what.contains("resident weights need")));
            let weight_only = plan(dir.path(), &PlanOptions { layout: None, ..local.clone() }).unwrap();
            assert!(!weight_only.fits && !weight_only.executable());
            // The inventory-only request has no package manifest: native
            // compatibility refuses it before the weight boundary is reached.
            assert!(weight_only.hints.iter().any(|hint|
                hint.what.contains("GLM Flash pool-first placement: missing fp8-glmf package")),
                "{}", render(&weight_only));
            let mut strict = local;
            strict.layout.as_mut().unwrap().pool_tokens = Some(1 << 40);
            let rejected = plan(dir.path(), &strict).unwrap();
            assert!(!rejected.placement_supported && !rejected.executable());
            assert_eq!(rejected.memory_layout.unwrap().pool_tokens, 0);
            strict.layout.as_mut().unwrap().rtx_bytes.truncate(1);
            strict.layout.as_mut().unwrap().pool_tokens = Some(2 << 20);
            let single = plan(dir.path(), &strict).unwrap();
            assert!(!single.placement_supported && !single.executable());
        }
        let memory = report.memory_layout.unwrap();
        assert_eq!(memory.devices.iter().filter(|d| d.kind == DeviceKind::Spark).count(), working.spark_ranks);
        for device in memory.devices.iter().filter(|d| d.kind == DeviceKind::Spark) {
            let geometry = cuteafd_core::ExpertGeometry { hidden: cfg.hidden as u32, experts: cfg.experts as u32,
                topk: cfg.topk as u32, intermediate: cfg.moe_intermediate as u32, layers: cfg.layers as u32,
                activation: cuteafd_core::ExpertActivation::SiluClamp10 };
            let io = working.rank_io(device.index as usize, geometry, 4096, checkpoint.spark_input_is_bf16(),
                placement::SparkRingGeometry { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20,
                    alignment: 4096, endpoints: 1 }).unwrap();
            // The FP8 execution buffers already cover intake on every active rank.
            assert!(io.intake > 0);
            assert!(device.items.iter().all(|item| item.group != "expert intake"));
            assert_eq!(device.items.iter().filter(|item| item.group == "execution owners").count(), 1);
            for (group, bytes) in [("host expert exchange", io.host_exchange),
                ("expert row indices", io.row_indices), ("endpoint response prefixes", io.endpoint_staging),
                ("rdma rings", io.mapped_rings)] {
                let item = device.items.iter().find(|item| item.group == group).unwrap();
                assert_eq!((item.bytes, item.basis), (bytes, cuteafd_core::memory_layout::Basis::Formula));
            }
        }
        for rank in 0..2 {
            // Plan ledger is exactly the selected request's solver ledger, not configured-peer rows.
            let plan_rows: Vec<_> = memory.devices[rank].items.iter().filter(|item| item.group != "context+modules").collect();
            assert_eq!(plan_rows, placed.items[rank].iter().filter(|item| item.group != "context+modules").collect::<Vec<_>>());
            let selected_shape = GlmfStepShape { lead: rank == 0, spark: rank == 0 && spark,
                local_experts: false, tp2_experts: expected_rtx > 0, ..shape };
            let allocated = glmf_step_workspaces(&cfg, working.prefill_lanes as usize, 4096, 64,
                &selected_shape, decode, prefill).device_bytes();
            let charged = |group: &str| placed.items[rank].iter().filter(|d| d.group == group)
                .map(|d| d.bytes).sum::<u64>();
            assert_eq!(charged("steps"), allocated);
            let main_slots = 4 * working.prefill_lanes;
            assert_eq!(charged("peer exchange"), main_slots * 4096 * 4096 * 2 + ((main_slots + 1) * 16).max(256));
            let slots = 2 * working.prefill_lanes;
            assert_eq!(charged("route exchange"), if expected_rtx == 0 { 0 } else {
                slots * (4096 * 8 * 8) + ((slots + 1) * 16).max(256) });
            let link = placement::PreparedSparkLink::endpoint("glmf.spark", 0, placement::SparkEndpointOwners {
                ranks: peers, geometry: cuteafd_core::ExpertGeometry { hidden: cfg.hidden as u32,
                    experts: cfg.experts as u32, topk: cfg.topk as u32,
                    intermediate: cfg.moe_intermediate as u32, layers: cfg.layers as u32,
                    activation: cuteafd_core::ExpertActivation::SiluClamp10 },
                endpoint: cuteafd_core::SparkEndpoint { capacity: 4096,
                    ingress: if checkpoint.spark_input_is_bf16() { cuteafd_core::SparkIngress::Bf16 }
                        else { cuteafd_core::SparkIngress::Fp8K32 }, ring_depth: None, partial_reply_bytes: None },
                rings: cuteafd_core::SparkRings { max_frame_bytes: 64 << 20, depth: 8,
                    slot_bytes: 8 << 20, alignment: 4096 } }, working.prefill_lanes as usize,
                true, true, placement::SparkIntakeCandidates::Probed,
                cuteafd_core::SparkReplyFormat::Bf16, placement::planner::Lifetime::TARGET);
            // Candidate-invariant coordinator device storage is a named owner;
            // only the probe-selected pinned/host storage stays an envelope.
            let charged_link = selected.solved.facts.allocations.iter().filter(|owner|
                owner.location == placement::planner::Location::coordinator(rank as u8)
                    && owner.group == "Spark intake").map(|owner| owner.bytes).sum::<u64>();
            assert_eq!(charged_link, if rank == 0 && spark {
                link.unwrap().envelope()[&placement::planner::Location::coordinator(0)]
            } else { 0 });
            assert!(placed.items[rank].iter().filter(|d| d.category == Category::Workspace)
                .map(|d| d.bytes).sum::<u64>() > 0);
        }
    }
}

/// `--decode-rows 128` in the planner charges what the engine allocates for it: the decode workspace of
/// 128 rows over both program sets' scratch (planned = allocated, from the same arithmetic and
/// manifest), the wide token selector and sampler, and the speculative replay records and commit tables
/// of 128 rows (with `--replay-records shared`, the KDA records of 128 rows in the prefill scratch), and
/// past a narrower prefill lane the Spark intake planes of 128 rows. A manifest without the wide
/// programs, or a head split, is refused.
#[test]
fn glm5_flash_layout_charges_the_wide_decode_rows() {
    use cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextConfig;
    use cuteafd_loader_glm5_flash::{serving_capacity::glm_flash_kda_replay_bytes_rows, serving_capacity::glm_flash_rank_cache_geometry_rows, serving_capacity::glmf_manifest_scratch, serving_capacity::glmf_step_scratch, serving_capacity::glmf_step_workspaces, serving_capacity::GlmfStepShape};
    use cuteafd_loader_placement::serving_capacity::GlmfIndexCache;
    use cuteafd_core::memory_layout::{Basis, Category};
    let mut config = glm5_flash_config(2);
    config["text_config"]["vocab_size"] = 154_880.into();
    let dir = snapshot(config.clone(), &glm5_flash_tensors(&config));
    let base: Vec<(&str, u64)> = vec![("glmf_mhc_pre", 26_214_400u64), ("glmf_index_producer_m64", 561_152),
        ("glmf_index_topk_decode_m64", 8_653_824), ("glmf_mhc_post_pre_m64", 409_600), ("glmf_kda_m64", 10_526_720), ("glmf_kda_w8_m64", 10_526_720),
        ("glmf_mla_producer_m64", 2_359_296), ("glmf_o_m64", 2_097_152), ("glmf_sparse_mla_decode_m64", 8_404_992),
        ("glmf_ffn_i2048_m64", 786_432), ("glmf_ffn_i12288_m64", 4_718_592), ("glmf_index_producer_m4096", 35_913_728),
        ("glmf_index_topk_prefill_m4096", 558_007_296), ("glmf_mhc_post_pre_m4096", 26_214_400),
        ("glmf_kda_m4096", 782_236_672), ("glmf_kda_w8_m4096", 782_236_672), ("glmf_mla_producer_m4096", 168_296_448), ("glmf_o_m4096", 203_423_744),
        ("glmf_sparse_mla_prefill_m4096", 1_048_576), ("glmf_ffn_i2048_m4096", 67_633_152),
        ("glmf_ffn_i12288_m4096", 353_894_400)];
    // The offline SM 12.0 export of the 16 wide programs (170 SMs, the sparse MLA at one split).
    let wide = [("glmf_index_producer_m128", 1_122_304u64), ("glmf_index_topk_decode_m128", 17_304_576),
        ("glmf_mhc_post_pre_m128", 819_200), ("glmf_kda_m128", 21_053_440), ("glmf_kda_w8_m128", 21_053_440), ("glmf_mla_producer_m128", 4_718_592),
        ("glmf_o_m128", 4_194_304), ("glmf_sparse_mla_decode_m128", 16_809_984), ("glmf_ffn_i2048_m128", 1_572_864),
        ("glmf_ffn_i12288_m128", 9_437_184)];
    let write = |name: &str, programs: &[(&str, u64)]| {
        let programs: Vec<Value> = programs.iter().map(|(name, bytes)|
            json!({"name": name, "scratch_bytes_at_capacity": {"scratch": bytes}})).collect();
        let manifest = json!({"capacities": {"decode_rows": 64, "prefill_rows": 4096, "max_context": 131_072},
            "programs": programs});
        let path = dir.path().join(name);
        std::fs::write(&path, manifest.to_string()).unwrap();
        (path, manifest)
    };
    let (narrow_path, _) = write("narrow.json", &base);
    let (wide_path, manifest) = write("wide.json", &[base.clone(), wide.to_vec()].concat());
    let cfg = GlmNextConfig::from_hf(&config).unwrap();
    let lookup = glmf_manifest_scratch(&manifest);
    let options = |decode_rows: u64, path: &std::path::Path, gpus: usize| PlanOptions {
        decode_rows: Some(decode_rows as u32),
        layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), drafter_bytes: 256 << 20,
            rtx_bytes: vec![32 << 30; gpus], context_tokens: 131_072, workspace_manifest: Some(path.to_path_buf()),
            concurrency: 16, state_slots: Some(8), ..Default::default() }), ..sparks(4) };
    let item = |report: &PlanReport, group: &str| {
        let items = &report.memory_layout.as_ref().unwrap().devices[0].items;
        if group == "state" { Some((Category::Kv, items.iter().filter(|i| ["KDA state and replay", "DSA index tails and replay", "commit tables"].contains(&i.group.as_str())).map(|i| i.bytes).sum(), Basis::Formula)) }
        else { items.iter().find(|i| i.group == group).map(|i| (i.category, i.bytes, i.basis)) }
    };
    let refused = |report: &PlanReport, why: &str| report.memory_layout.as_ref().unwrap().notes.iter()
        .any(|note| note.contains(why));
    let (wide_build, one_gpu) = ("CUTEAFD_GLMF_WIDE_DECODE_ROWS=128", "a head split takes --decode-rows 64");
    let shape = GlmfStepShape { lead: true, split: false, local_experts: false, tp2_experts: false, spark: true, partial_bytes: 2,
        output_shard: false, table_pages: 2048, table_pool_pages: 512 };
    let narrow = plan(dir.path(), &options(64, &wide_path, 1)).unwrap();
    let broad = plan(dir.path(), &options(128, &wide_path, 1)).unwrap();
    assert_eq!(broad.placement_supported, narrow.placement_supported);
    assert!(!refused(&broad, wide_build) && !refused(&broad, one_gpu));
    for (report, rows) in [(&narrow, 64u64), (&broad, 128)] {
        // What the engine allocates from the same arithmetic and manifest.
        // The fixed depth: three 2752-row lanes with Sparks.
        let engine = glmf_step_workspaces(&cfg, 3, 2752, rows, &shape,
            glmf_step_scratch(&lookup, &cfg, Default::default(), rows, true).unwrap(),
            glmf_step_scratch(&lookup, &cfg, Default::default(), 2752, false).unwrap()).device_bytes();
        assert_eq!(item(report, "steps"), Some((Category::Workspace, engine, Basis::Exact)), "{rows} rows");
        // The engine's caches: 2 layers (one KDA, one MLA) of records and commit tables of `rows` rows.
        let geometry = glm_flash_rank_cache_geometry_rows(&cfg, 2, 1, GlmfIndexCache::Keys, 4, rows).unwrap();
        let rank = &geometry.ranks[0];
        assert_eq!(item(report, "state").map(|(_, bytes, _)| bytes), Some(rank.fixed_state_bytes
            + rank.active_state_per_sequence_bytes * 8 + rank.speculative_replay_bytes));
    }
    // 128 rows: +64,606,464 B of decode workspace, the wide selector, one KDA layer's 64 more record rows.
    let steps = |report| item(report, "steps").unwrap().1;
    assert_eq!(steps(&broad) - steps(&narrow), 64_606_464);
    for (report, rows) in [(&narrow, 64usize), (&broad, 128)] {
        assert_eq!(item(report, "token selector"), Some((Category::Workspace, rows as u64 * 12, Basis::Exact)));
        let expected = cuteafd_core::target_sampler_allocations(rows, cfg.vocab_size).unwrap()
            .into_iter().filter(|owner| !owner.pinned).map(|owner| owner.bytes as u64).sum::<u64>();
        let actual = report.memory_layout.as_ref().unwrap().devices[0].items.iter()
            .filter(|owner| owner.group == "target sampler").map(|owner| owner.bytes).sum::<u64>();
        assert_eq!(actual, expected, "full physical sampler at {rows} rows");
    }
    let state = |report| item(report, "state").unwrap().1;
    assert_eq!(state(&broad) - state(&narrow), 9_453_568 + 768);
    // A build without the wide programs cannot run 128 rows; a 2-GPU build without `glmf2_*_m128`
    // is refused naming the missing head-split exports, while a manifest with `glmf2_*_m128` succeeds.
    let missing = plan(dir.path(), &options(128, &narrow_path, 1)).unwrap();
    assert!(!missing.placement_supported && refused(&missing, wide_build));
    assert!(!refused(&plan(dir.path(), &options(64, &narrow_path, 1)).unwrap(), wide_build));
    let split_missing = plan(dir.path(), &options(128, &wide_path, 2)).unwrap();
    assert!(!split_missing.placement_supported && refused(&split_missing, "glmf2_*_m128"));
    let split_wide = [
        ("glmf2_mhc_post_pre_m64", 409_600u64), ("glmf2_kda_m64", 10_526_720), ("glmf2_kda_w8_m64", 10_526_720),
        ("glmf2_mla_producer_m64", 2_359_296), ("glmf2_o_m64", 2_097_152), ("glmf2_sparse_mla_decode_m64", 8_404_992),
        ("glmf2_ffn_i1024_m64", 786_432), ("glmf2_ffn_i6144_m64", 4_718_592),
        ("glmf2_mhc_post_pre_m4096", 26_214_400), ("glmf2_kda_m4096", 782_236_672), ("glmf2_kda_w8_m4096", 782_236_672),
        ("glmf2_kda_w8_expanded_m4096", 782_236_672),
        ("glmf2_mla_producer_m4096", 168_296_448), ("glmf2_o_m4096", 203_423_744), ("glmf2_sparse_mla_prefill_m4096", 1_048_576),
        ("glmf2_ffn_i1024_m4096", 67_633_152), ("glmf2_ffn_i6144_m4096", 353_894_400),
        ("glmf2_mhc_post_pre_m128", 819_200), ("glmf2_kda_m128", 21_053_440), ("glmf2_kda_w8_m128", 21_053_440),
        ("glmf2_mla_producer_m128", 4_718_592), ("glmf2_o_m128", 4_194_304), ("glmf2_sparse_mla_decode_m128", 16_809_984),
        ("glmf2_ffn_i1024_m128", 1_572_864), ("glmf2_ffn_i6144_m128", 9_437_184),
    ];
    let (split_wide_path, _) = write("split-wide.json", &[base.clone(), wide.to_vec(), split_wide.to_vec()].concat());
    let split_ok = plan(dir.path(), &options(128, &split_wide_path, 2)).unwrap();
    assert!(split_ok.placement_supported && !refused(&split_ok, wide_build) && !refused(&split_ok, one_gpu),
        "supported={} hints={:?} notes={:?}", split_ok.placement_supported, split_ok.hints,
        split_ok.memory_layout.as_ref().map(|m| &m.notes));
    assert!(!refused(&plan(dir.path(), &options(64, &wide_path, 2)).unwrap(), one_gpu));
    // Shared replay records at either row count: the state sheds the KDA layer's records of those rows
    // (18,907,136 B at 128), which the 782,236,672-byte prefill scratch holds without growing.
    let shared = |rows: u64| {
        let mut shared = options(rows, &wide_path, 1);
        shared.layout.as_mut().unwrap().glmf_shared_replay = true;
        plan(dir.path(), &shared).unwrap()
    };
    let (narrow_shared, broad_shared) = (shared(64), shared(128));
    for (report, shared, rows) in [(&narrow, &narrow_shared, 64u64), (&broad, &broad_shared, 128)] {
        let records = glm_flash_kda_replay_bytes_rows(&cfg, 2, 1, rows).unwrap();
        assert_eq!(records, rows / 64 * 9_453_568);
        assert_eq!(state(report) - state(shared), records, "{rows} rows");
        assert_eq!(steps(shared), steps(report), "{rows} rows");
    }
    // Compact producers carry their key|gate rows in scratch: planning must use
    // the same program union as runtime, not only the smaller cache geometry.
    for rows in [64, 128] {
        let mut programs = [base.clone(), wide.to_vec()].concat();
        programs.extend([("glmf_index_producer_c_m64", 16 << 20),
            ("glmf_index_producer_c_m128", 32 << 20), ("glmf_index_producer_c_m4096", 64 << 20)]);
        let (path, compact_manifest) = write("compact.json", &programs);
        let mut compact = options(rows, &path, 1);
        compact.layout.as_mut().unwrap().glmf_index = GlmfIndexCache::Compact;
        let report = plan(dir.path(), &compact).unwrap();
        let lookup = glmf_manifest_scratch(&compact_manifest);
        let scratch_options = cuteafd_loader_glm5_flash::serving_capacity::GlmfScratchOptions {
            index_compact: true, ..Default::default()
        };
        let engine = glmf_step_workspaces(&cfg, 3, 2752, rows, &shape,
            glmf_step_scratch(&lookup, &cfg, scratch_options, rows, true).unwrap(),
            glmf_step_scratch(&lookup, &cfg, scratch_options, 2752, false).unwrap()).device_bytes();
        assert_eq!(item(&report, "steps"), Some((Category::Workspace, engine, Basis::Exact)));
    }
    // A prefill lane narrower than a verify step (`--prefill-rows 64 --decode-rows 128`): every lane's
    // intake planes hold the widest step's rows, as the engine's Spark transports do; lanes of 4,096
    // rows keep theirs.
    let lane = |prefill_rows: u64, decode_rows: u64| {
        let mut options = options(decode_rows, &wide_path, 1);
        options.layout.as_mut().unwrap().prefill_rows = prefill_rows;
        plan(dir.path(), &options).unwrap()
    };
    // Explicit rows pin the unit; the depth stays the fixed three lanes.
    for (rows, decode_rows, intake_rows) in [(64u64, 64u64, 64u64), (64, 128, 128), (2752, 128, 2752)] {
        let engine = glmf_step_workspaces(&cfg, 3, rows, decode_rows, &shape,
            glmf_step_scratch(&lookup, &cfg, Default::default(), decode_rows, true).unwrap(),
            glmf_step_scratch(&lookup, &cfg, Default::default(), rows, false).unwrap()).device_bytes();
        let intake = cuteafd_loader_placement::serving_capacity::prefill_return_bytes(3, intake_rows, 4, 4096);
        assert_eq!(intake, 4 * cuteafd_core::serving_capacity::spark_intake_allocation_bytes(3 * intake_rows * 4096 * 2).unwrap());
        assert_eq!(item(&lane(rows, decode_rows), "steps"), Some((Category::Workspace, engine, Basis::Exact)),
            "{rows} prefill rows, {decode_rows} decode rows");
    }
    // 128 rows past a 64-row lane: the wide decode workspace and 64 more intake rows per lane and Spark.
    assert_eq!(steps(&lane(64, 128)) - steps(&lane(64, 64)), 64_606_464);
}

#[test]
fn glm5_flash_index_layout_pool_matches_runtime_geometry() {
    use cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextConfig;
    use cuteafd_loader_glm5_flash::serving_capacity::glm_flash_rank_cache_geometry_rows;
    use cuteafd_loader_placement::serving_capacity::GlmfIndexCache;
    use cuteafd_core::memory_layout::Category;
    let config = glm5_flash_config(2);
    let dir = snapshot(config.clone(), &glm5_flash_tensors(&config));
    let cfg = GlmNextConfig::from_hf(&config).unwrap();
    for gpus in [1, 2] {
        for index in [GlmfIndexCache::Keys, GlmfIndexCache::Compact] {
            for rows in if gpus == 1 { vec![64, 128] } else { vec![64] } {
                for pool_marks in [false, true] {
                    for shared in [false, true] {
                        let options = PlanOptions { decode_rows: Some(rows as u32), layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), drafter_bytes: 256 << 20,
                            rtx_bytes: vec![24 << 30; gpus], context_tokens: 131_072, concurrency: 16,
                            glmf_index: index, glmf_pool_marks: pool_marks,
                            glmf_shared_replay: shared, state_slots: Some(8), ..Default::default()
                        }), attention_placement: Some(AttentionPlacement::Heads), ..sparks(2) };
                        let report = plan(dir.path(), &options).unwrap();
                        // Heads is requested: two GPUs with no programs manifest refuse `context`
                        // (the default there, #202). Heads honors the requested index cache (`keys`
                        // or `compact`), matching the runtime's served index cache; shared replay is single-GPU.
                        if gpus == 2 && shared { assert!(!report.placement_supported); continue; }
                        let memory = report.memory_layout.unwrap();
                        let served_index = index;
                        let geometry = glm_flash_rank_cache_geometry_rows(&cfg, cfg.layers, gpus,
                            served_index, 4, rows).unwrap();
                        let unit = geometry.logical_unit_rows;
                        let slopes = geometry.ranks.iter().map(|rank| rank.persistent_unit_bytes).collect::<Vec<_>>();
                        // The default KV max is unbounded: start from the declared
                        // memory extent and shrink it to what each device affords.
                        let mut served_pool = cuteafd_loader_placement::placement::prepare_pool(cuteafd_loader_placement::plan::testing::pool_facts(
                            &vec![24 << 30; gpus], 131_072, None, 256, &slopes)).unwrap().maximum_tokens();
                        let pieces = cuteafd_loader_glm5_flash::serving_capacity::glm_flash_mla_unit_pieces(&cfg, served_index,
                            AttentionPlacement::Heads);
                        for (device, rank) in memory.devices.iter().filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Rtx)
                            .zip(&geometry.ranks) {
                            // One request per pool piece and resident MLA layer, each rounded to
                            // its own driver granule; the unit-index map is one linear allocation.
                            let layers = rank.persistent_unit_bytes / pieces.iter().map(|&(_, per_layer)| per_layer).sum::<u64>();
                            let metadata = rank.pool_metadata_unit_bytes + rank.glmf_pool_mark_backing_unit_bytes(pool_marks);
                            let cost = |units: u64| pieces.iter().filter(|&&(_, per_layer)| per_layer > 0)
                                .map(|&(_, per_layer)| cuteafd_loader_placement::placement::planner::ByteCurve::paged(per_layer * layers,
                                    per_layer * layers, cuteafd_loader_placement::placement::planner::SM120_ALLOCATION_GRANULARITY_BYTES,
                                    layers, u64::MAX).at(units).unwrap()).sum::<u64>() + metadata * units;
                            let pool: u64 = device.items.iter().filter(|i| i.category == Category::Kv && i.group == "KV pool")
                                .map(|i| i.bytes).sum();
                            let bytes = rank.persistent_unit_bytes + metadata;
                            assert_eq!(pool, cost(memory.pool_tokens.div_ceil(unit)));
                            let available = (device.free_bytes() + pool as i64).max(0) as u64;
                            let mut affordable = served_pool / unit;
                            while affordable > 0 && cost(affordable) > available { affordable -= 1; }
                            served_pool = served_pool.min(affordable * unit);
                            let state: u64 = device.items.iter().filter(|i| i.category == Category::Kv && ["KDA state and replay", "DSA index tails and replay", "commit tables"].contains(&i.group.as_str())).map(|i| i.bytes).sum();
                            let replay = if shared && gpus == 1 {
                                cuteafd_loader_glm5_flash::serving_capacity::glm_flash_kda_replay_bytes_rows(&cfg, cfg.layers, 1, rows).unwrap()
                            } else { 0 };
                            assert_eq!(state, rank.fixed_state_bytes + rank.active_state_per_sequence_bytes * 8
                                + rank.speculative_replay_bytes - replay);
                            if pool_marks {
                                let reserve = device.items.iter().find(|i| i.group == "reserved units").unwrap().bytes;
                                assert_eq!(reserve, bytes * cuteafd_loader_placement::serving_capacity::GLMF_POOL_MARK_RESERVED_UNITS);
                            }
                        }
                        assert!(served_pool > 0,
                            "{index:?} gpus={gpus} rows={rows} pool_marks={pool_marks} shared={shared}: {memory:?}");
                        assert_eq!(memory.pool_tokens, served_pool,
                            "{index:?} gpus={gpus} rows={rows} pool_marks={pool_marks} shared={shared}");
                    }
                }
            }
        }
    }
}

#[test]
fn glm5_flash_layout_moves_shared_replay_records_into_the_prefill_scratch() {
    use cuteafd_loader_glm5_flash::serving_capacity::glm_flash_kda_replay_bytes;
    use cuteafd_core::memory_layout::Category;
    let config = glm5_flash_config(2);
    let dir = snapshot(config.clone(), &glm5_flash_tensors(&config));
    // `small`: every prefill program's scratch 1 MiB, under the records.
    let manifest = |small: bool| {
        let prefill = |bytes: u64| if small { 1 << 20 } else { bytes };
        let programs: Vec<Value> = [("glmf_mhc_pre", prefill(26_214_400)), ("glmf_index_producer_m64", 561_152),
            ("glmf_index_topk_decode_m64", 8_653_824), ("glmf_mhc_post_pre_m64", 409_600), ("glmf_kda_m64", 10_526_720), ("glmf_kda_w8_m64", 10_526_720),
            ("glmf_mla_producer_m64", 2_359_296), ("glmf_o_m64", 2_097_152), ("glmf_sparse_mla_decode_m64", 8_404_992),
            ("glmf_ffn_i2048_m64", 786_432), ("glmf_ffn_i12288_m64", 4_718_592),
            ("glmf_index_producer_m4096", prefill(35_913_728)), ("glmf_index_topk_prefill_m4096", 558_007_296),
            ("glmf_mhc_post_pre_m4096", prefill(26_214_400)), ("glmf_kda_m4096", prefill(782_236_672)), ("glmf_kda_w8_m4096", prefill(782_236_672)),
            ("glmf_mla_producer_m4096", prefill(168_296_448)), ("glmf_o_m4096", prefill(203_423_744)),
            ("glmf_sparse_mla_prefill_m4096", prefill(1_048_576)), ("glmf_ffn_i2048_m4096", prefill(67_633_152)),
            ("glmf_ffn_i12288_m4096", prefill(353_894_400))].into_iter()
            .map(|(name, bytes)| json!({"name": name, "scratch_bytes_at_capacity": {"scratch": bytes}})).collect();
        json!({"capacities": {"decode_rows": 64, "prefill_rows": 4096, "max_context": 131_072}, "programs": programs})
    };
    let cfg = cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextConfig::from_hf(&config).unwrap();
    // One KDA layer's records (the fixture has one KDA and one MLA layer).
    let records = glm_flash_kda_replay_bytes(&cfg, 2, 1).unwrap();
    assert_eq!(records, 9_453_568);
    let report = |path: &std::path::Path, shared: bool, pool: Option<u64>| {
        let options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), drafter_bytes: 256 << 20, rtx_bytes: vec![32 << 30],
            context_tokens: 131_072, workspace_manifest: Some(path.to_path_buf()), glmf_shared_replay: shared,
            pool_tokens: pool, ..Default::default() }), ..sparks(4) };
        plan(dir.path(), &options).unwrap()
    };
    let item = |path: &std::path::Path, shared: bool, pool: Option<u64>, category: Category, group: &str| {
        report(path, shared, pool).memory_layout.unwrap().devices[0].items.iter()
            .filter(|i| i.category == category && (i.group == group || (group == "state" && ["KDA state and replay", "DSA index tails and replay", "commit tables"].contains(&i.group.as_str())))).map(|i| i.bytes).sum::<u64>()
    };
    // The export's prefill scratch (782 MB, the 4,096-row KDA programs) holds the records: the state
    // sheds them and the step workspaces do not grow.
    let path = dir.path().join("PROGRAMS.json");
    std::fs::write(&path, manifest(false).to_string()).unwrap();
    assert_eq!(item(&path, false, None, Category::Kv, "state") - item(&path, true, None, Category::Kv, "state"), records);
    assert_eq!(item(&path, false, None, Category::Workspace, "steps"), item(&path, true, None, Category::Workspace, "steps"));
    // A prefill scratch smaller than the records grows to hold them.
    let small = dir.path().join("SMALL.json");
    std::fs::write(&small, manifest(true).to_string()).unwrap();
    assert_eq!(item(&small, true, None, Category::Workspace, "steps"),
        item(&small, false, None, Category::Workspace, "steps") + records - (1 << 20));
    assert_eq!(item(&small, false, None, Category::Kv, "state") - item(&small, true, None, Category::Kv, "state"), records);
    // Explicit pools use the same shared scratch and omit the same state copy.
    for tokens in [131_072, 524_288, 1_572_864] {
        let fixed = Some(tokens);
        let shared = report(&path, true, fixed);
        assert!(shared.executable(), "{shared:?}");
        assert_eq!(shared.memory_layout.unwrap().pool_tokens, tokens);
        assert_eq!(item(&path, false, fixed, Category::Kv, "state") - item(&path, true, fixed, Category::Kv, "state"), records);
        assert_eq!(item(&path, false, fixed, Category::Workspace, "steps"), item(&path, true, fixed, Category::Workspace, "steps"));
    }
    let automatic = report(&path, true, None);
    assert_eq!(automatic.phase_ledger.as_ref().unwrap().pool_policy.unwrap().target(), 2 << 20);
    assert!(automatic.memory_layout.unwrap().pool_tokens >= 2 << 20);
    assert_eq!(report(&path, true, None).replay_records, Some("shared"));
    assert_eq!(report(&path, false, None).replay_records, Some("own"));
    let auto_report = |placement: ExpertPlacement, pool: Option<u64>, onboard: Option<cuteafd_loader_placement::placement::OnboardSetting>| {
        let options = PlanOptions { placement, layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            drafter_bytes: 256 << 20, rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], context_tokens: 131_072,
            workspace_manifest: Some(path.clone()), glmf_auto_replay: true, pool_tokens: pool,
            onboard, ..Default::default() }), ..Default::default() };
        plan(dir.path(), &options).unwrap()
    };
    let auto_spark = auto_report(ExpertPlacement::Sparks { ranks: 4 }, None, None);
    assert_eq!(auto_spark.replay_records, Some("shared"));
    let auto_fixed = auto_report(ExpertPlacement::Sparks { ranks: 4 }, Some(131_072), None);
    assert_eq!(auto_fixed.replay_records, Some("own"));
    let auto_local = auto_report(ExpertPlacement::Local, None, None);
    assert_eq!(auto_local.replay_records, Some("own"));
    let auto_onboard_all = auto_report(ExpertPlacement::Sparks { ranks: 4 }, None, Some(cuteafd_loader_placement::placement::OnboardSetting::All));
    assert_eq!(auto_onboard_all.replay_records, Some("own"));
}

#[test]
fn glm5_flash_spark_count_refusal_preserves_pool_and_replay_constraints() {
    let config = glm5_flash_config(2);
    let dir = snapshot(config.clone(), &glm5_flash_tensors(&config));
    let options = |gpus, pool| PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
        drafter_bytes: 256 << 20, rtx_bytes: vec![32 << 30; gpus],
        context_tokens: 131_072, glmf_shared_replay: true,
        pool_tokens: Some(pool), ..Default::default()
    }), attention_placement: Some(AttentionPlacement::Heads), ..sparks(4) };
    let supported = plan_spark_count(dir.path(), &options(1, 524_288), 4, Some(4)).unwrap();
    assert!(supported.executable(), "{supported:?}");
    assert_eq!(supported.memory_layout.unwrap().pool_tokens, 524_288);
    let split = plan_spark_count(dir.path(), &options(2, 524_288), 4, Some(4)).unwrap();
    assert!(!split.fits && !split.placement_supported);
    let reasons = split.hints.iter().map(|hint| hint.what.as_str()).collect::<Vec<_>>().join("; ");
    assert!(reasons.contains("--replay-records shared needs one coordinator GPU"), "{reasons}");
    assert!(reasons.contains("GLM Flash pool-first placement"), "{reasons}");
    assert!(!reasons.contains("checkpoint tensors or required package artifacts unavailable"), "{reasons}");
    let oversized = plan_spark_count(dir.path(), &options(1, 1 << 40), 4, Some(4)).unwrap();
    assert!(!oversized.fits && !oversized.placement_supported);
    let reasons = oversized.hints.iter().map(|hint| hint.what.as_str()).collect::<Vec<_>>().join("; ");
    assert!(reasons.contains("GLM Flash pool-first placement:"), "{reasons}");
    assert!(!reasons.contains("checkpoint tensors or required package artifacts unavailable"), "{reasons}");
}

/// Missing Context programs select owned MLA under Auto, never replicated KV.
/// Explicit Context still fails closed, and explicit Heads remains supported.
#[test]
fn glm5_flash_two_gpu_auto_without_context_programs_uses_layers() {
    use cuteafd_loader_placement::placement::AttentionPlacement;
    let config = glm5_flash_config(2);
    let dir = snapshot(config.clone(), &glm5_flash_tensors(&config));
    // The exported step programs only: this build carries no context programs.
    let programs: Vec<Value> = [("glmf_mhc_pre", 26_214_400u64), ("glmf_index_producer_m64", 561_152),
        ("glmf_index_topk_decode_m64", 8_653_824), ("glmf_mhc_post_pre_m64", 409_600), ("glmf_kda_m64", 10_526_720),
        ("glmf_mla_producer_m64", 2_359_296), ("glmf_o_m64", 2_097_152),
        ("glmf_sparse_mla_decode_m64", 8_404_992), ("glmf_ffn_i2048_m64", 786_432),
        ("glmf_ffn_i12288_m64", 4_718_592), ("glmf_index_producer_m4096", 35_913_728),
        ("glmf_index_topk_prefill_m4096", 558_007_296), ("glmf_mhc_post_pre_m4096", 26_214_400),
        ("glmf_kda_m4096", 782_236_672), ("glmf_mla_producer_m4096", 168_296_448),
        ("glmf_o_m4096", 203_423_744), ("glmf_sparse_mla_prefill_m4096", 1_048_576),
        ("glmf_ffn_i2048_m4096", 67_633_152), ("glmf_ffn_i12288_m4096", 353_894_400)].into_iter()
        .map(|(name, bytes)| json!({"name": name, "scratch_bytes_at_capacity": {"scratch": bytes}})).collect();
    let manifest = json!({"capacities": {"decode_rows": 64, "prefill_rows": 4096, "max_context": 131_072},
        "programs": programs});
    let path = dir.path().join("PROGRAMS.json");
    std::fs::write(&path, manifest.to_string()).unwrap();
    let options = |attention| PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), drafter_bytes: 256 << 20,
        rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2], context_tokens: 131_072, head_split: true,
        prefill_rows: 4096, prefill_lanes: 2, workspace_manifest: Some(path.clone()),
        // The fixture manifest is the plain program set: no W8 KDA, no expanded prefill, no
        // sharded output.
        glmf_representation: cuteafd_loader_glm5_flash::families::glm5_flash::resident::GlmfRepresentation {
            kda_fp8: false, head: cuteafd_loader_glm5_flash::families::glm5_flash::resident::GlmfHeadFormat::Bf16, output_shard: false }, glmf_prefill_expanded: false,
        ..Default::default() }),
        attention_placement: attention, ..sparks(4) };
    let heads = plan(dir.path(), &options(Some(AttentionPlacement::Heads))).unwrap();
    assert!(heads.placement_supported && heads.executable(), "{}", render(&heads));
    assert_eq!(heads.attention_placement, AttentionPlacement::Heads);
    let auto = plan(dir.path(), &options(None)).unwrap();
    let layers = plan(dir.path(), &options(Some(AttentionPlacement::Layers))).unwrap();
    assert!(auto.executable() && auto.placement_supported, "{}", render(&auto));
    assert_eq!(auto.attention_placement, AttentionPlacement::Layers);
    assert_eq!(auto.solver_placement, layers.solver_placement);
    assert_eq!(auto.memory_layout.as_ref().unwrap().devices, layers.memory_layout.as_ref().unwrap().devices);
    assert!(auto.memory_layout.as_ref().unwrap().notes.iter().any(|note|
        note.starts_with("auto attention fallback: layers")));
    for report in [plan(dir.path(), &options(Some(AttentionPlacement::Context))).unwrap()] {
        assert!(!report.executable() && !report.placement_supported, "{}", render(&report));
        assert_eq!(report.attention_placement, AttentionPlacement::Context);
        let notes = &report.memory_layout.as_ref().unwrap().notes;
        assert!(notes.iter().any(|note| note.contains("context-split programs")
            && note.contains("glmf_dsa_candidate_merge")), "{}", render(&report));
        let hint = report.hints.iter().find(|hint| hint.what.contains("GLM Flash pool-first placement")).unwrap();
        assert!(hint.how.contains("CUTEAFD_CONTEXT_SPLIT_AOT") && hint.how.contains("heads"), "{}", hint.how);
    }
}

#[test]
fn glmf_tp2_dflash_preserves_selected_prefill_options() {
    let config = glm5_flash_config(2);
    let dir = snapshot(config.clone(), &glm5_flash_tensors(&config));
    let manifest = write_glm5_flash_workspaces(dir.path());
    let draft = tempfile::tempdir().unwrap();
    let config = json!({"hidden_size":4096, "intermediate_size":12288, "num_hidden_layers":5,
        "num_attention_heads":32, "num_key_value_heads":8, "head_dim":128, "vocab_size":154880,
        "rms_norm_eps":1e-5, "sliding_window":2048, "rope_theta":10000,
        "dflash_config":{"target_layer_ids":[0,8,16,24,32], "conv_group_size":16,
            "conv_kernel_size":2, "mask_token_id":0, "selector_rank":256,
            "selector_top_k":16, "block_size":8}});
    cuteafd_loader_glm5_flash::plan::testing::write_drafter(draft.path(), &config);
    for ranks in [0, 4] {
        let mut options = PlanOptions { attention_placement: Some(AttentionPlacement::Heads),
            layout: Some(layout::LayoutOptions {
                host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2],
                head_split: true, context_tokens: 32768, pool_tokens: Some(32768),
                tp2_dflash: true, glmf_drafter_snapshot: Some(draft.path().into()),
                workspace_manifest: Some(manifest.clone()), ..Default::default()
            }), ..sparks(ranks) };
        let split = plan(dir.path(), &options).unwrap();
        let placement = split.solver_placement.as_ref().unwrap_or_else(|| panic!("{}", render(&split)));
        assert_eq!(split.tp2_dflash, Some(true));
        assert!(placement.items.iter().all(|items| items.iter().any(|item|
            item.group == "weight arena" && item.category == cuteafd_core::memory_layout::Category::Drafter)));
        options.layout.as_mut().unwrap().tp2_dflash = false;
        let whole = plan(dir.path(), &options).unwrap();
        assert!(whole.solver_placement.is_some(), "{}", render(&whole));
        assert_eq!(whole.tp2_dflash, Some(false));
        assert!(split.prefill_unit_rows.is_some());
        assert_eq!((split.prefill_unit_rows, split.prefill_waves, split.prefill_span_rows),
            (whole.prefill_unit_rows, whole.prefill_waves, whole.prefill_span_rows));
    }
}

#[test]
fn glmf_tp2_dflash_refuses_manual_budget_and_spark_range_keeps_whole_single_gpu() {
    let config = glm5_flash_config(2);
    let dir = snapshot(config.clone(), &glm5_flash_tensors(&config));
    let manifest = write_glm5_flash_workspaces(dir.path());
    let mut options = PlanOptions { attention_placement: Some(AttentionPlacement::Heads),
        layout: Some(layout::LayoutOptions {
            host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2],
            pool_tokens: Some(32768), context_tokens: 32768, drafter_bytes: 256 << 20,
            tp2_dflash: true,
            workspace_manifest: Some(manifest), ..Default::default()
        }), ..sparks(4) };
    let report = plan(dir.path(), &options).unwrap();
    assert!(report.solver_placement.is_none());
    assert!(render(&report).contains("TP2 DFlash requires two coordinator GPUs and checkpoint-derived physical owners"));
    options.layout.as_mut().unwrap().tp2_dflash = false;
    let whole = plan(dir.path(), &options).unwrap();
    assert!(whole.solver_placement.is_some(), "{}", render(&whole));
    assert_eq!(whole.tp2_dflash, Some(false));
    options.layout.as_mut().unwrap().tp2_dflash = true;
    let columns = crate::plan::open(dir.path()).unwrap().spark_ranges(&options).unwrap();
    let single = columns.iter().find(|column| column.rtx_gpus == 1).unwrap();
    assert!(single.range.is_some(), "{single:?}");
    assert!(single.counts.iter().any(|count| count.currently_launchable), "{single:?}");
    assert!(single.counts.iter().all(|count| count.executable_blockers.iter()
        .all(|blocker| !blocker.contains("TP2 DFlash requires"))), "{single:?}");
}

#[test]
fn glm5_flash_layout_uses_physical_candidate_scratch_without_double_counting_override() {
    use cuteafd_core::memory_layout::{Category, DeviceKind};
    use cuteafd_loader_plan::draft_representation::GlmDraftRepresentation;
    let dir = snapshot(glm5_flash_config(2), &glm5_flash_tensors(&glm5_flash_config(2)));
    let draft = tempfile::tempdir().unwrap();
    let config = json!({"hidden_size":4096, "intermediate_size":12288, "num_hidden_layers":5,
        "num_attention_heads":32, "num_key_value_heads":8, "head_dim":128, "vocab_size":154880,
        "rms_norm_eps":1e-5, "sliding_window":2048, "rope_theta":10000,
        "dflash_config":{"target_layer_ids":[0,8,16,24,32], "conv_group_size":16,
            "conv_kernel_size":2, "mask_token_id":0, "selector_rank":256,
            "selector_top_k":16, "block_size":8}});
    cuteafd_loader_glm5_flash::plan::testing::write_drafter(draft.path(), &config);
    for draft_kv_cache in [cuteafd_core::GqaPlaneKvLayout::Bf16,
        cuteafd_core::GqaPlaneKvLayout::Fp8] {
        let mut options = layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![32 << 30, 96 << 30], concurrency:8,
            draft_sequences:Some(8), draft_context_slots:Some(8), draft_kv_cache, glmf_draft_fp8_mode:2, glmf_drafter_snapshot:Some(draft.path().into()),
            context_tokens:131_072, ..Default::default() };
        let run = |options: &layout::LayoutOptions| {
            let report = plan(dir.path(), &PlanOptions { layout:Some(options.clone()),
                attention_placement: Some(AttentionPlacement::Heads), ..sparks(4) }).unwrap();
            assert!(report.placement_supported, "{:?}", report.memory_layout.as_ref().unwrap().notes);
            report.memory_layout.unwrap()
        };
        let bytes = |memory: &cuteafd_core::memory_layout::MemoryLayout, rank, category| memory.devices.iter()
            .filter(|d| d.kind == DeviceKind::Rtx && d.index == rank).flat_map(|d| &d.items)
            .filter(|i| i.category == category && (if category == Category::Drafter {
                i.group != "weight arena" && i.group != cuteafd_loader_placement::placement::planner::ALLOCATION_GRANULARITY_GROUP
            } else { i.group == "DFlash linear/attention scratch" }))
            .map(|i| i.bytes).sum::<u64>();
        let (native_draft, scratch) = cuteafd_loader_glm5_flash::placement::families::glm5_flash::drafter_inventory(&config,8,8,
            &[170,188],GlmDraftRepresentation::Fp8Only,2, draft_kv_cache).unwrap();
        let owned = native_draft.memory.resident;
        let natural = run(&options);
        assert_eq!(bytes(&natural,0,Category::Drafter), owned - native_draft.resident_weights.0);
        assert_eq!(bytes(&natural,0,Category::Workspace), scratch[0]);
        assert_eq!(bytes(&natural,1,Category::Workspace), 0);
        options.physical_sms = Some(188);
        let simulated = run(&options);
        assert_eq!(bytes(&simulated,0,Category::Drafter), owned - native_draft.resident_weights.0);
        assert_eq!(bytes(&simulated,0,Category::Workspace), scratch[1]);
        options.drafter_bytes = native_draft.resident_weights.0;
        // An explicit weight-only override has no inferred runtime scratch.
        options.glmf_drafter_snapshot = None;
        let explicit = run(&options);
        assert_eq!(bytes(&explicit,0,Category::Drafter), 0);
        let weight_bytes = |memory: &cuteafd_core::memory_layout::MemoryLayout| memory.devices.iter()
            .filter(|d| d.kind == DeviceKind::Rtx).flat_map(|d| &d.items)
            .filter(|i| i.group == "weight arena").map(|i| i.bytes).sum::<u64>();
        assert!(weight_bytes(&explicit) >= options.drafter_bytes);
        assert_eq!(bytes(&explicit,0,Category::Workspace), 0);
        assert!(explicit.pool_tokens > simulated.pool_tokens,
            "the weight-only override returns the inferred drafter's runtime to the grown pool: {} vs {}",
            explicit.pool_tokens, simulated.pool_tokens);
        options.glmf_drafter_disabled = true;
        let disabled = run(&options);
        assert_eq!(bytes(&disabled,0,Category::Drafter), 0);
        assert_eq!(bytes(&disabled,0,Category::Workspace), 0);
    }
}

#[test]
fn glm5_flash_startup_inventory_preserves_reference_plan_json() {
    let dir = snapshot(glm5_flash_config(45),
        &[t("model.language_model.layers.0.self_attn.A_log", "F32", &[64])]);
    let mut plans = serde_json::Map::new();
    for (name, gpus, ranks) in [("min", 1, 4), ("max", 2, 4), ("two-rtx-no-spark", 2, 0)] {
        let options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus], pool_tokens: Some(2_097_152),
            context_tokens: 1_048_576, ..Default::default()
        }), ..sparks(ranks) };
        let mut value = serde_json::to_value(plan(dir.path(), &options).unwrap()).unwrap();
        value["snapshot"] = json!("<fixture>");
        let fields = value.as_object_mut().unwrap();
        assert_eq!(fields.shift_remove("module_numerics"), Some(json!({})));
        assert_eq!(fields.shift_remove("numerics_deviations"), Some(json!([])));
        let precision = fields.shift_remove("precision_optimizations").unwrap();
        assert_eq!(precision, serde_json::to_value(precision_optimizations("glm5_flash", &options)).unwrap());
        plans.insert(name.into(), value);
    }
    let actual = Value::Object(plans);
    let historical: Value = serde_json::from_str(include_str!(
        "../../tests/fixtures/glmf-startup-plans.json")).unwrap();
    let mut expected = historical.clone();
    // Normalize a clone for current admission; the raw historical value only pins provenance.
    for report in expected.as_object_mut().unwrap().values_mut() {
        report["cache_requirements"]["checkpoint_max_context_tokens"] = json!(1_048_576);
        report["cache_requirements"]["concurrency"] = json!(16);
        report["cache_requirements"]["state_slots"] = json!(16);
    }
    // The shared solver cannot admit this historical A_log-only checkpoint.
    // Preserve the old snapshot/hash as provenance, but require a named refusal
    // instead of manufacturing resident weights and an executable layout.
    // This header-only fixture has no Context programs. Auto selects Heads on
    // one GPU and owned MLA on two; both still name the missing resident operand.
    for (name, report) in actual.as_object().unwrap() {
        let requested = if name == "min" { json!("heads") } else { json!("layers") };
        assert_eq!(report["attention_placement"], requested);
        assert_eq!(report["cache_requirements"], expected[name]["cache_requirements"]);
        assert_eq!(report["placement_supported"], json!(false));
        let memory = &report["memory_layout"];
        assert_eq!(memory["pool_tokens"], json!(0));
        assert!(memory["devices"].as_array().unwrap().iter().all(|device|
            device["kind"] == json!("rtx") && device["items"].as_array().unwrap().is_empty()));
        let notes = memory["notes"].as_array().unwrap();
        let named = |text: &str| notes.iter().any(|note| note.as_str().unwrap().contains(text));
        assert!(named("resident operand missing: model.language_model.embed_tokens.weight"));
        if name != "min" { assert!(named("auto attention fallback: layers")); }
    }
    // Complete-header solver/working-set tests check the admitted inventory and
    // exact Spark I/O; this fixture remains the unchanged historical reference.
    let mut legacy = historical;
    for report in legacy.as_object_mut().unwrap().values_mut() {
        assert_eq!(report.as_object_mut().unwrap().shift_remove("attention_placement"), Some(json!("heads")));
        let notes = report["memory_layout"]["notes"].as_array_mut().unwrap();
        assert_eq!(notes.remove(1), json!("attention placement heads"));
    }
    // Removing only K0's heads metadata must recover the pre-rebase full plan:
    // every byte, startup inventory, and admission field remains unchanged.
    use sha2::{Digest, Sha256};
    assert_eq!(format!("{:x}", Sha256::digest(serde_json::to_vec(&legacy).unwrap())),
        "c8e254afb255deb186853608e055d56e7f1bd841f1b12cf3cab108e92794c67f");
}

#[test]
fn glm5_flash_disabled_draft_omits_arenas_and_preserves_the_graph_reserve() {
    use cuteafd_loader_glm5_flash::families::glm5_flash::resident::GlmfHeadFormat;
    use cuteafd_core::memory_layout::Category;
    let dir = snapshot(glm5_flash_config(2), &glm5_flash_tensors(&glm5_flash_config(2)));
    for head in [GlmfHeadFormat::Auto, GlmfHeadFormat::Bf16, GlmfHeadFormat::Fp8, GlmfHeadFormat::Packed] {
    let bf16 = head.resolve(false, 1) == GlmfHeadFormat::Bf16;
    let options = |disabled| PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), drafter_bytes: 256 << 20,
        glmf_representation: cuteafd_loader_glm5_flash::families::glm5_flash::resident::GlmfRepresentation {
            head, ..Default::default() },
        glmf_drafter_disabled: disabled, context_tokens: 131_072, ..Default::default() }), ..sparks(4) };
    let enabled = plan(dir.path(), &options(false)).unwrap().memory_layout.unwrap();
    let disabled = plan(dir.path(), &options(true)).unwrap().memory_layout.unwrap();
    let weights = |layout: &cuteafd_core::memory_layout::MemoryLayout| layout.devices[0].items.iter()
        .filter(|i| i.group == "weight arena").map(|i| i.bytes).sum::<u64>();
    assert_eq!(weights(&enabled) - weights(&disabled), 256 << 20);
    assert!(!disabled.devices[0].items.iter().any(|i| i.category == Category::Drafter));
    let graphs = |layout: &cuteafd_core::memory_layout::MemoryLayout| {
        let owner = layout.devices[0].items.iter()
            .find(|i| i.group == "graph reserve: glmf.graphs.0").unwrap();
        // The launch's configured reserve, not a census estimate awaiting capture.
        assert_eq!(owner.basis, cuteafd_core::memory_layout::Basis::Calibrated);
        owner.bytes
    };
    assert_eq!(graphs(&disabled), graphs(&enabled));
    // Packed (including TP1 auto) and FP8 serve both projections natively;
    // only BF16 target Lt and its enabled drafter's GEMM borrow BLAS.
    for (layout, draft) in [(&enabled, true), (&disabled, false)] {
        let items = &layout.devices[0].items;
        assert!(!items.iter().any(|i| i.group == "workspace runtime overhead"));
        let context = items.iter().find(|i| i.group == "context+modules").unwrap().bytes;
        assert_eq!(context, cuteafd_loader_placement::placement::ArchContext::coordinator(cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES,
            None).context_bytes);
        let code = items.iter().find(|i| i.group.starts_with("selected-program loaded code estimate")).unwrap();
        assert_eq!(code.basis, cuteafd_core::memory_layout::Basis::Estimated);
        assert_eq!(items.iter().filter(|i| i.group.starts_with("cuBLAS handles:"))
            .map(|i| i.bytes).sum::<u64>(), u64::from(bf16 && draft) * (64 << 20));
        assert_eq!(items.iter().filter(|i| i.group.starts_with("BLAS device initialization"))
            .map(|i| i.bytes).sum::<u64>(), u64::from(bf16) * (2 << 20));
    }
    }
}

#[test]
fn glm_next_facts_and_dflash2_drafter_are_described() {
    let dir = snapshot(glm5_flash_config(2), &glm5_flash_tensors(&glm5_flash_config(2)));
    let report = plan(dir.path(), &PlanOptions::default()).unwrap();
    let notes = report.spec.as_ref().unwrap().notes.join("\n");
    assert!(notes.contains("record 528 B"), "{notes}");
    assert!(notes.contains("dense causal up to 2051 tokens"), "{notes}");
    assert!(notes.contains("recurrent state 4.0 MiB"), "{notes}");
    assert!(notes.contains("SwiGLU clamp 10"), "{notes}");

    let draft = snapshot(
        json!({"architectures": ["DFlash2DraftModel"], "hidden_size": 64, "vocab_size": 16,
               "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 16,
               "sliding_window": 2048, "intermediate_size": 128, "num_target_layers": 45,
               "dflash_config": {"block_size": 8, "target_layer_ids": [5, 14]}}),
        &[t("fc.weight", "BF16", &[64, 128])],
    );
    let report = plan(draft.path(), &PlanOptions::default()).unwrap();
    assert_eq!(report.family.as_deref(), Some("dflash2"));
    assert!(!report.wip_launchable() && !report.native_serving_admitted);
    assert!(report.spec.unwrap().notes[0].contains("taps [5, 14] of a 45-layer target"));
}

#[test]
fn formats_count_logical_weights() {
    let dir = snapshot_tp(mimo_flash_config(), &mimo_flash_tensors(), Some(1));
    let report = plan(dir.path(), &sparks(4)).unwrap();
    let total: BTreeMap<Component, usize> =
        report.components.iter().map(|c| (c.component, c.formats.values().sum())).collect();
    // q, k, v, o for two layers, plus one sink.
    assert_eq!(total[&Component::Attention], 9);
}

#[test]
fn layout_places_every_device_and_names_compact_spark_slices() {
    use cuteafd_loader_placement::{plan::testing::mimo_pro_config, plan::testing::mimo_pro_tensors, plan::testing::write_snapshot};
    use cuteafd_core::memory_layout::{Category, DeviceKind};
    let dir = tempfile::tempdir().unwrap();
    write_snapshot(dir.path(), &mimo_pro_config(), &mimo_pro_tensors(), Some(8));
    let gib = 1u64 << 30;
    let options = PlanOptions {
        layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![96 * gib, 96 * gib], ..Default::default() }),
        ..sparks(6)
    };
    let report = plan(dir.path(), &options).unwrap();
    let layout = report.memory_layout.as_ref().expect("layout requested");
    let rtx = layout.devices.iter().filter(|d| d.kind == DeviceKind::Rtx).count();
    let spark = layout.devices.iter().filter(|d| d.kind == DeviceKind::Spark).count();
    assert_eq!((rtx, spark), (2, 6));
    // Head split: both GPUs hold attention weights; only the lead holds the embedding.
    assert!(layout.devices[1].by_category().get(&Category::Weights).copied().unwrap_or(0) > 0);
    assert_eq!(layout.devices[1].by_category().get(&Category::Embedding), None);
    // The pool fills the tighter GPU's remainder in whole pages.
    assert!(layout.pool_tokens > 0);
    assert!(report.phase_ledger.as_ref().unwrap().pool_policy.unwrap().maximum_tokens() >= layout.pool_tokens);
    assert_eq!(layout.pool_tokens % 64, 0);
    assert!(layout.devices.iter().filter(|d| d.kind == DeviceKind::Rtx).all(|d| d.free_bytes() >= 0));
    // Logical K32 ranges rotate; Pro stores each owner at its exact width.
    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    let model = cuteafd_loader_mimo_v2::plan::families::mimo::MIMO_V2.open(&checkpoint).unwrap();
    assert_eq!(report.spark_rank_share, 352. / 2048.);
    let (projected, _) = layout::spark_slices(&report, model.as_ref(), 6, 2048 * 1024);
    assert_eq!(projected, [352, 352, 352, 352, 320, 320].map(|width| width * 1024));
    let experts = |i: usize| layout.devices[2 + i].by_category()[&Category::Experts];
    let recipe = experts::spark_recipe("mimop:fp8", 2048, 6).unwrap();
    for rank in 0..6 {
        let stored = recipe.stored_width_for_layer(rank, 1).unwrap() as u64;
        let hidden = 6144;
        let expected = 384 * (3 * hidden * stored / 2 + 2 * stored * hidden / 32
            + hidden * stored.div_ceil(128) * 4);
        assert_eq!(experts(rank), expected, "rank {rank}");
    }
    assert!(experts(4) > experts(0));
    assert!(!layout.waste.iter().any(|w| w.what.contains("padded")), "{:?}", layout.waste);
}

#[test]
fn host_embedding_removes_only_the_lead_copy_before_pool_admission() {
    use cuteafd_loader_placement::{plan::testing::mimo_pro_config, plan::testing::mimo_pro_tensors, plan::testing::write_snapshot};
    use cuteafd_core::memory_layout::Category;
    let dir = tempfile::tempdir().unwrap();
    let mut config = mimo_pro_config();
    config["tie_word_embeddings"] = json!(false);
    // A real-sized embedding spans driver blocks; the 64-row fixture can
    // disappear inside the same rounded arena backing when moved to host.
    config["vocab_size"] = json!(4096);
    let mut tensors = mimo_pro_tensors();
    for (name, _, shape) in &mut tensors {
        if name == "model.embed_tokens.weight" || name == "lm_head.weight" { shape[0] = 4096; }
    }
    write_snapshot(dir.path(), &config, &tensors, Some(8));
    let mut options = PlanOptions {
        layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![24 << 30, 96 << 30], force_gpu_embedding: true,
            context_tokens: 4096, pool_tokens: Some(4096),
            onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)), ..Default::default() }),
        ..sparks(6)
    };
    let probe_report = plan(dir.path(), &options).unwrap();
    let bytes = component(&probe_report, Component::Embedding).bytes;
    assert!(bytes > 0);
    // Put the cap halfway through the removable embedding, accounting for
    // the real phase peak, baseline and the arena's separate driver tail.
    let ledger = probe_report.phase_ledger.unwrap();
    let budget = ledger.budgets.iter().find(|budget| budget.id == "rtx0").unwrap();
    let cuteafd_loader_placement::placement::planner::Baseline::Forecast { occupied, .. } = budget.baseline else { panic!("forecast") };
    let peak = ledger.phases.iter().filter(|phase| phase.budget == "rtx0")
        .map(|phase| phase.owned + phase.opaque).max().unwrap();
    options.layout.as_mut().unwrap().rtx_bytes[0] = peak + occupied + budget.headroom - bytes / 2;
    let gpu_report = plan(dir.path(), &options).unwrap();
    assert!(!gpu_report.fits, "the GPU plan cannot reach the context floor");
    assert_eq!(gpu_report.memory_layout.as_ref().unwrap().devices[1].by_category()
        .get(&Category::Embedding), None);
    options.layout.as_mut().unwrap().host_embedding = true;
    let report = plan(dir.path(), &options).unwrap();
    assert!(report.fits, "{:?}", report.hints);
    let gpu = gpu_report.memory_layout.unwrap();
    let host = report.memory_layout.unwrap();
    // Refused plans retain named fixed reservations rather than solved root groups.
    // Compare backing extents in either report, excluding derived allocation tails.
    let weight_bytes = |device: &cuteafd_core::memory_layout::DeviceLayout| device.items.iter()
        .filter(|item| item.category == Category::Weights
            && item.group != cuteafd_loader_placement::placement::planner::ALLOCATION_GRANULARITY_GROUP)
        .map(|item| item.bytes).sum::<u64>();
    assert_eq!(weight_bytes(&gpu.devices[0]) - weight_bytes(&host.devices[0]), bytes);
    assert!(host.pool_tokens > gpu.pool_tokens, "host={} GPU={} host_notes={:?} gpu_notes={:?}",
        host.pool_tokens, gpu.pool_tokens, host.notes, gpu.notes);
    assert_eq!(weight_bytes(&host.devices[1]), weight_bytes(&gpu.devices[1]));
    assert!(host.notes.iter().any(|n| n.contains(&format!("{bytes} device bytes freed"))));
    config["tie_word_embeddings"] = json!(true);
    write_snapshot(dir.path(), &config, &tensors, Some(8));
    let tied = plan(dir.path(), &options).unwrap();
    assert!(!tied.fits);
    assert!(tied.hints.iter().any(|h| h.what.contains("tie_word_embeddings")));
    assert_eq!(weight_bytes(&tied.memory_layout.unwrap().devices[0]), weight_bytes(&gpu.devices[0]));
}

#[test]
fn mimo_small_card_auto_embedding_and_full_context() {
    use cuteafd_core::memory_layout::Category;
    let dir = tempfile::tempdir().unwrap();
    let mut config = mimo_pro_config();
    config["max_position_embeddings"] = json!(1_048_576);
    config["tie_word_embeddings"] = json!(false);
    write_snapshot(dir.path(), &config, &mimo_pro_tensors(), Some(8));
    let mut options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
        rtx_bytes: vec![32 << 30], ..Default::default()
    }), ..sparks(4) };
    let base = plan(dir.path(), &options).unwrap().memory_layout.unwrap();
    assert!(!base.devices[0].by_category().contains_key(&Category::Embedding));
    // No small-card floor: the cap less the named reserve (0 by default).
    // The drained Spark intake probe is startup-only, not serving headroom.
    assert_eq!(base.devices[0].capacity_bytes, (32u64 << 30) - cuteafd_loader_mimo_v2::placement::families::mimo_v2::admission::device_headroom());
    assert!(base.pool_tokens >= 1_048_576, "{}", base.render());
    assert!(!base.devices[0].items.iter().any(|i| i.group == "DFlash context marks"));
    options.layout.as_mut().unwrap().force_gpu_embedding = true;
    let gpu_report = plan(dir.path(), &options).unwrap();
    let embedding = component(&gpu_report, Component::Embedding).bytes;
    let gpu = gpu_report.memory_layout.unwrap();
    let weight_bytes = |device: &cuteafd_core::memory_layout::DeviceLayout| device.items.iter()
        .filter(|item| item.category == Category::Weights && item.group == "weight arena")
        .map(|item| item.bytes).sum::<u64>();
    assert_eq!(weight_bytes(&gpu.devices[0]) - weight_bytes(&base.devices[0]), embedding);
}

#[test]
fn mimo_logical_capacity_concurrency_matches_serving_and_rings_follow_overrides() {
    let dir = tempfile::tempdir().unwrap();
    write_snapshot(dir.path(), &mimo_pro_config(), &mimo_pro_tensors(), Some(8));
    for gib in [32, 96] {
        let expected = cuteafd_core::serving_capacity::default_concurrency(gib << 30);
        let mut options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            rtx_bytes: vec![gib << 30], ..Default::default()
        }), ..sparks(4) };
        let automatic = plan(dir.path(), &options).unwrap().memory_layout.unwrap();
        options.layout.as_mut().unwrap().concurrency = expected;
        let explicit = plan(dir.path(), &options).unwrap().memory_layout.unwrap();
        assert_eq!(automatic.pool_tokens, explicit.pool_tokens);
        assert_eq!(automatic.devices[0].used_bytes(), explicit.devices[0].used_bytes());
        options.layout.as_mut().unwrap().concurrency = 32;
        let overridden = plan(dir.path(), &options).unwrap().memory_layout.unwrap();
        let state = |layout: &cuteafd_core::memory_layout::MemoryLayout| layout.devices[0].items.iter()
            .find(|item| item.group == "state").unwrap().bytes;
        // Active rings follow C; retention is a separate budget.
        assert!(state(&overridden) > state(&automatic));
        options.layout.as_mut().unwrap().mimo_rings = 32;
        let more_rings = plan(dir.path(), &options).unwrap().memory_layout.unwrap();
        assert!(state(&more_rings) > state(&automatic));
    }
}

#[test]
fn all_family_concurrency_defaults_match_explicit_logical_capacity() {
    let flash = glm5_flash_config(2);
    let snapshots = [v4_snapshot(), qwen_snapshot(4), snapshot(v41_config(), &[]),
        snapshot(glm5_config(), &glm5_tensors(|name, n, k| fp8(name, n, k, None))),
        snapshot(flash.clone(), &glm5_flash_tensors(&flash)),
        snapshot(mimo_flash_config(), &mimo_flash_tensors()),
        snapshot(mimo_pro_config(), &mimo_pro_tensors())];
    for dir in snapshots {
        for bytes in [32u64 << 30, (32u64 << 30) + 1, 96u64 << 30] {
            let mut options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                rtx_bytes: vec![bytes; 2], head_split: true, workspace_manifest: Some(dir.path().join("absent.json")),
                glm5_drafter_disabled: true, glmf_drafter_disabled: true, ..Default::default()
            }), ..sparks(4) };
            let automatic = plan(dir.path(), &options).unwrap();
            options.layout.as_mut().unwrap().concurrency = cuteafd_core::serving_capacity::default_concurrency(bytes);
            let explicit = plan(dir.path(), &options).unwrap();
            assert_eq!(automatic.memory_layout, explicit.memory_layout, "family {:?}, {bytes}", automatic.family);
            assert_eq!(automatic.placement_supported, explicit.placement_supported);
            assert_eq!(automatic.config_error, explicit.config_error);
        }
    }
}

#[test]
fn mimo_marks_are_planned_with_the_drafters_rings() {
        cuteafd_core::memory_policy::MemoryPolicy { kv_max: Some(2 << 20), ..Default::default() }.scoped(|| {
        for (mimo_draft_kv, plane_bytes) in [
            (cuteafd_core::WindowedPlaneKvLayout::Bf16, 2048),
            (cuteafd_core::WindowedPlaneKvLayout::Fp8, 1056),
            (cuteafd_core::WindowedPlaneKvLayout::I8, 1072),
        ] {
            let dir = tempfile::tempdir().unwrap();
            write_snapshot(dir.path(), &mimo_pro_config(), &mimo_pro_tensors(), Some(8));
            let mut options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                concurrency: 16, mimo_draft_kv, prefix_draft: cuteafd_core::prefix::PrefixDraft::Off, ..Default::default()
            }), ..sparks(4) };
            let base = plan(dir.path(), &options).unwrap().memory_layout.unwrap();
            assert!(!base.devices[0].items.iter().any(|i| i.group == "DFlash context marks"));
            let draft = dir.path().join("dflash");
            std::fs::create_dir(&draft).unwrap();
            std::fs::write(draft.join("config.json"), json!({"num_hidden_layers": 5,
                "num_key_value_heads": 8, "head_dim": 128}).to_string()).unwrap();
            let disabled = plan(dir.path(), &options).unwrap().memory_layout.unwrap();
            assert!(!disabled.devices[0].items.iter().any(|i| i.group == "DFlash context marks"));
            // A present DFlash borrows the BF16 head through GEMM, independently of prefix marks.
            let handles = |memory: &cuteafd_core::memory_layout::MemoryLayout| memory.devices[0].items.iter()
                .filter(|item| item.group.starts_with("cuBLAS handles: mimo/blas/serve"))
                .map(|item| item.bytes).sum::<u64>();
            assert_eq!(handles(&base), 0);
            assert_eq!(handles(&disabled), 64 << 20);
            assert_eq!(disabled.devices[0].used_bytes() - base.devices[0].used_bytes(), handles(&disabled));
            options.layout.as_mut().unwrap().prefix_draft = Default::default();
            let marked = plan(dir.path(), &options).unwrap().memory_layout.unwrap();
            let bytes = marked.devices[0].items.iter().find(|i| i.group == "DFlash context marks").unwrap().bytes;
            let mark_bytes = 5 * 1024 * 2 * plane_bytes;
            let slots = cuteafd_core::prefix::mark_slots_with_host(16, 20, 1, u64::MAX, true);
            let expected_marks = cuteafd_core::remote_arena::dmabuf_aligned_export_bytes(
                (mark_bytes * slots) as usize,
                cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN,
            )
            .unwrap() as u64;
            assert_eq!(bytes, expected_marks);
            options.layout.as_mut().unwrap().draft_context_slots = Some(25);
            let overridden = plan(dir.path(), &options).unwrap().memory_layout.unwrap();
            assert!(overridden.notes.iter().any(|note| note.contains("context slots 25")));
            std::fs::write(draft.join("config.json"), "{}").unwrap();
            let malformed = plan(dir.path(), &options).unwrap();
            assert!(!malformed.placement_supported);
            assert!(!malformed.executable());
        }
        })
    }

#[test]
fn qwen_default_attention_follows_spark_free_coordinator_layout() {
    use cuteafd_loader_placement::placement::AttentionPlacement;
    let dir = snapshot(qwen4_config(48), &[]);
    for (gpus, peer, ranks, expected) in [
        (2, true, 0, AttentionPlacement::Layers),
        (1, true, 0, AttentionPlacement::Heads),
        (2, false, 0, AttentionPlacement::Heads),
        (2, true, 1, AttentionPlacement::Layers),
        (2, true, 4, AttentionPlacement::Layers),
    ] {
        let options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus], head_split: peer, ..Default::default()
        }), ..sparks(ranks) };
        let report = plan(dir.path(), &options).unwrap();
        assert_eq!(report.attention_placement, expected, "GPUs={gpus}, peer={peer}, Sparks={ranks}");
        assert!(report.config_error.is_none(), "{:?}", report.config_error);
    }
}

#[test]
fn qwen_split_off_reserves_recurrent_state_before_auto_pool_and_leaves_peer_idle() {
    use cuteafd_core::memory_layout::Category;
    let config = qwen4_config(4);
    let (mut tensors, manifest) = qwen4_exl3(4, 4);
    tensors.extend(qwen4_coordinator(&config, false));
    let dir = snapshot(config, &tensors);
    write_quantize_config(dir.path(), &manifest);
    let options = PlanOptions {
        layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            rtx_bytes: vec![12 << 30, 96 << 30], head_split: false, pool_tokens: Some(0),
            context_tokens: 32768, ..Default::default()
        }), ..sparks(0)
    };
    let report = plan(dir.path(), &options).unwrap();
    let memory = report.memory_layout.as_ref().unwrap();
    assert!(memory.pool_tokens > 0);
    assert_eq!(memory.pool_tokens % 256, 0);
    assert!(memory.devices[0].free_bytes() >= 0, "{}", memory.render());
    assert!(memory.devices[0].by_category()[&Category::Kv] > 0);
    assert_eq!(memory.devices[1].used_bytes(), 0);
    assert_eq!(memory.devices[1].kv_tokens, 0);
    let mut implicit = options.clone();
    implicit.layout.as_mut().unwrap().pool_tokens = None;
    assert_eq!(plan(dir.path(), &implicit).unwrap().memory_layout.unwrap().pool_tokens, memory.pool_tokens);
}

#[test]
fn v41_graph_reserve_is_one_card_size_independent_arena() {
    // One measured layout/rank arena per coordinator GPU, independent of
    // card size; the same resolved policy reaches planning and runtime.
    let dir = strict_v41_snapshot(false);
    for gib in [32, 96] {
        let options = PlanOptions {
            layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![gib << 30], prefill_rows: 256, onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)),
                context_tokens: 262_144, pool_tokens: Some(262_144), workspace_manifest: v41_workspace(dir.path()), ..Default::default() }),
            ..sparks(4)
        };
        let report = plan(dir.path(), &options).unwrap();
        assert!(report.executable(), "{}", render(&report));
        let memory = report.memory_layout.unwrap();
        let graph = memory.devices[0].items.iter().find(|item| item.group.starts_with("graph reserve")).unwrap();
        assert_eq!(graph.bytes, cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::graph_allowance(1, 0, report.decode_lanes, report.decode_rows, true,
            cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::Auto).unwrap().bytes);
    }
}

#[test]
fn v41_auto_layout_honors_occupancy_and_disabled_prefix_arenas() {
    use cuteafd_core::memory_layout::Category;
    let dir = strict_v41_snapshot(false);
    let mut options = sparks(4);
    options.layout = Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], context_tokens: 512, pool_tokens: Some(0),
        prefix_slots: Some(0), native_mtp_layers: 0, workspace_manifest: v41_workspace(dir.path()), ..Default::default() });
    let auto_report = plan(dir.path(), &options).unwrap();
    let auto_lanes = auto_report.decode_lanes;
    let auto_rows = auto_report.decode_rows;
    let automatic = auto_report.memory_layout.unwrap();
    assert_eq!(automatic.devices[0].capacity_bytes, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES);
    // The graph arena is one configured owner; automatic admission does not
    // grow it.
    assert_eq!(automatic.devices[0].items.iter().find(|i| i.group.starts_with("graph reserve")).unwrap().bytes, cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::graph_allowance(1, 0, auto_lanes, auto_rows, true,
        cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::Auto).unwrap().bytes);
    assert_eq!(automatic.devices[0].by_category().get(&Category::Prefix).copied().unwrap_or(0), 0);
    let state = automatic.devices[0].items.iter().find(|i| i.group == "window state, table headers and compressor carry").unwrap().bytes;
    let cache = cuteafd_loader_deepseek::serving_capacity::deepseek_v41_cache_geometry(&cuteafd_loader_io::read_json_file::<Value>(&dir.path().join("config.json")).unwrap(), 1).unwrap();
    let rank = cache.ranks[0];
    assert_eq!(state, (rank.active_state_per_sequence_bytes - 4 * 4096 * 4) * 16);
    options.layout.as_mut().unwrap().pool_tokens = Some(512);
    let explicit_report = plan(dir.path(), &options).unwrap();
    let explicit_lanes = explicit_report.decode_lanes;
    let explicit_rows = explicit_report.decode_rows;
    let explicit = explicit_report.memory_layout.unwrap();
    assert_eq!(explicit.devices[0].capacity_bytes, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES);
    assert_eq!(explicit.devices[0].items.iter().find(|i| i.group.starts_with("graph reserve")).unwrap().bytes, cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::graph_allowance(1, 0, explicit_lanes, explicit_rows, true,
        cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::Auto).unwrap().bytes);
}

#[test]
fn v41_auto_pool_and_count_admission_preserve_one_recipe() {
    let dir = strict_v41_snapshot(false);
    let input = testing::BudgetedPlanInput::open(dir.path()).unwrap();
    let options = PlanOptions { layout: Some(layout::LayoutOptions {
        host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES],
        context_tokens: 262_144, workspace_manifest: v41_workspace(dir.path()),
        ..Default::default()
    }), ..sparks(4) };
    let unset = input.plan_spark_count(&options, 6, Some(4)).unwrap();
    assert!(unset.executable(), "{}", render(&unset));
    // CLI zero selects automatic admission, identically to an omitted pool.
    let mut zero = options.clone();
    zero.layout.as_mut().unwrap().pool_tokens = Some(0);
    let automatic = input.plan_spark_count(&zero, 6, Some(4)).unwrap();
    assert!(automatic.wip_launchable(), "{}", render(&automatic));
    assert_eq!(automatic.memory_layout, unset.memory_layout);
    assert_eq!(automatic.prefill_unit_rows, unset.prefill_unit_rows);
    assert_eq!(automatic.prefill_reserve_rows, unset.prefill_reserve_rows);
    // A pool below the context keeps the family's first typed refusal with the
    // same hints whether the plan runs directly or through the count selector.
    zero.layout.as_mut().unwrap().pool_tokens = Some(4096);
    let direct = input.plan(&zero).unwrap();
    let counted = input.plan_spark_count(&zero, 6, Some(4)).unwrap();
    assert!(!counted.wip_launchable());
    assert_eq!(direct.prefill_unit_rows, counted.prefill_unit_rows);
    assert_eq!(direct.prefill_reserve_rows, counted.prefill_reserve_rows);
    for hint in &direct.hints {
        assert!(counted.hints.iter().any(|other| other.what == hint.what));
    }
    assert!(!counted.hints.iter().any(|hint| hint.what.contains("reserve does not fit")));
}

#[test]
fn v41_host_capacity_is_a_boundary_of_the_same_contract() {
    let dir = strict_v41_snapshot(false);
    let input = testing::BudgetedPlanInput::open(dir.path()).unwrap();
    let mut options = PlanOptions { layout: Some(layout::LayoutOptions {
        host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES],
        context_tokens: 262_144, host_cache_bytes: Some(1 << 30),
        // Pin HostCache local so shrinking host RAM to `peak - 1` tests the coordinator host RAM
        // refusal boundary rather than overflowing the 1 GiB HostCache onto Sparks (#821).
        host_cache_placement: cuteafd_core::remote_arena::HostCachePlacementMode::Local,
        workspace_manifest: v41_workspace(dir.path()), ..Default::default()
    }), ..sparks(4) };
    let roomy = input.plan(&options).unwrap();
    assert!(roomy.executable(), "{}", render(&roomy));
    let host = roomy.host_ledger.as_ref().unwrap();
    let peak = host.resident_bytes + host.host_budget_bytes;
    options.layout.as_mut().unwrap().host_memory = Some((128 << 30, peak));
    let exact = input.plan(&options).unwrap();
    assert!(exact.executable(), "{}", render(&exact));
    options.layout.as_mut().unwrap().host_memory = Some((128 << 30, peak - 1));
    let short = input.plan(&options).unwrap();
    assert!(!short.executable());
    let counted = input.plan_spark_count(&options, 6, Some(4)).unwrap();
    for hint in &short.hints {
        assert!(counted.hints.iter().any(|other| other.what == hint.what));
    }
    assert!(!counted.hints.iter().any(|hint| hint.what.contains("reserve does not fit")));
    // With HOST_CACHE_PLACEMENT=auto on the exact same `peak - 1` coordinator RAM, overflowing the
    // 1 GiB HostCache onto 4 Sparks frees 1 GiB of coordinator RAM and makes the plan executable (#821).
    let mut auto_overflow = options.clone();
    auto_overflow.layout.as_mut().unwrap().host_cache_placement =
        cuteafd_core::remote_arena::HostCachePlacementMode::Auto;
    let rescued = input.plan(&auto_overflow).unwrap();
    assert!(rescued.executable(), "{}", render(&rescued));
    assert_eq!(
        rescued.host_cache_placement.as_ref().map(|p| p.resolved),
        Some(cuteafd_core::remote_arena::ResolvedHostCachePlacement::Spark)
    );
}

#[test]
fn v41_vision_off_removes_only_the_tower_from_fixed_layout() {
    let dir = strict_v41_snapshot(false);
    let input = testing::BudgetedPlanInput::open(dir.path()).unwrap();
    let mut options = sparks(4);
    options.vision = MediaMode::Auto;
    options.layout = Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![32 << 30], context_tokens: 512, pool_tokens: Some(512),
        onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)), native_mtp_layers: 0, prefill_rows: 256,
        // Pin Engram local so removing Spark rank 0's vision tower does not cross the 47.21 GiB
        // Cell-1 Spark leftover threshold and flip `ENGRAM_PLACEMENT=auto` from Local to Spark.
        engram_placement: cuteafd_core::remote_arena::EngramPlacementMode::Local,
        workspace_manifest: v41_workspace(dir.path()), ..Default::default() });
    use cuteafd_loader_plan::plan::encoder::EncoderKind;
    let auto_report = input.plan(&options).unwrap();
    assert_eq!(auto_report.encoder.as_ref().unwrap().kind, EncoderKind::Spark { rank: 0 });
    let auto = auto_report.memory_layout.unwrap();
    let vision_item = |i: &&cuteafd_core::memory_layout::Item| i.group.starts_with("vision ");
    assert!(auto.devices[0].items.iter().all(|i| !i.group.starts_with("vision ")));
    let tower: u64 = auto.devices[1].items.iter().filter(vision_item).map(|i| i.bytes).sum();
    assert!(tower > 0);
    options.vision = MediaMode::Rtx(Some(0));
    let local = input.plan(&options).unwrap().memory_layout.unwrap();
    let local_tower: u64 = local.devices[0].items.iter().filter(vision_item).map(|i| i.bytes).sum();
    assert!(local_tower > 0);
    options.vision = MediaMode::Off;
    let off = input.plan(&options).unwrap().memory_layout.unwrap();
    assert!(off.devices.iter().all(|d| d.items.iter().all(|i| !i.group.starts_with("vision "))));
    assert_eq!(auto.devices[0].used_bytes(), off.devices[0].used_bytes());
    assert_eq!(auto.devices[1].used_bytes() - off.devices[1].used_bytes(), tower);
    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    let vision = cuteafd_loader_deepseek::placement::families::deepseek_v41::weight_layout::vision_layout_from_headers(
        checkpoint.tensors.iter().map(|tensor| &tensor.meta)).unwrap();
    let vision_b = vision.bytes() as u64;
    let vision_tail = cuteafd_loader_placement::placement::planner::allocation_granularity_forecast(&[vision_b]).unwrap();
    let handles = |device: &cuteafd_core::memory_layout::DeviceLayout| device.items.iter()
        .filter(|item| item.group.starts_with("cuBLAS handles:")).map(|item| item.bytes).sum::<u64>();
    assert_eq!(handles(&local.devices[0]) - handles(&off.devices[0]), 64 << 20);
    use cuteafd_loader_placement::placement::planner::{independent_backing_slack, ALLOCATION_GRANULARITY_GROUP, SUB_MIB_POOL_GROUP};
    use cuteafd_loader_deepseek::placement::families::deepseek_v41::{resident::vision_scratch_requests, streams::{LATE_STREAM_SLABS, STREAM_SLABS}};
    let group = |device: &cuteafd_core::memory_layout::DeviceLayout, names: &[&str]| device.items.iter()
        .filter(|item| names.iter().any(|name| item.group.starts_with(name))).map(|item| item.bytes).sum::<u64>();
    let tails = |device| group(device, &[ALLOCATION_GRANULARITY_GROUP]);
    assert_eq!(tails(&local.devices[0]) - tails(&off.devices[0]),
        vision_tail + independent_backing_slack(vision_scratch_requests()).unwrap());
    let owned = |device: &cuteafd_core::memory_layout::DeviceLayout|
        device.used_bytes() - group(device, &[ALLOCATION_GRANULARITY_GROUP, SUB_MIB_POOL_GROUP, STREAM_SLABS, LATE_STREAM_SLABS]);
    assert_eq!(owned(&local.devices[0]) - owned(&off.devices[0]), local_tower + vision_b + (64 << 20));
    assert_eq!(auto.pool_tokens, off.pool_tokens);
    assert_eq!(local.pool_tokens, off.pool_tokens);
    use cuteafd_core::memory_layout::Category;
    assert!(!auto.devices[0].by_category().contains_key(&Category::Embedding));
    options.layout.as_mut().unwrap().force_gpu_embedding = true;
    let gpu = input.plan(&options).unwrap().memory_layout.unwrap();
    assert!(!gpu.devices[0].by_category().contains_key(&Category::Embedding));
    let embedding = component(&input.plan(&options).unwrap(), Component::Embedding).bytes;
    let target = |embedding| cuteafd_loader_deepseek::placement::families::deepseek_v41::weight_layout::TargetLayout::from_headers(
        checkpoint.tensors.iter().map(|tensor| &tensor.meta), &Default::default(), None, embedding,
        cuteafd_loader_deepseek::placement::families::deepseek_v41::resident::Fp8Head::configured(), false, false).unwrap();
    let host_target = target(false);
    let gpu_target = target(true);
    assert_eq!(gpu_target.ranks[0].payload_bytes() - host_target.ranks[0].payload_bytes(), embedding as usize);
    let charged = |layout: &cuteafd_loader_placement::serving_capacity::WeightArenaLayout| {
        let b = layout.bytes() as u64;
        b + cuteafd_loader_placement::placement::planner::allocation_granularity_forecast(&[b]).unwrap()
    };
    // Moving the embedding releases only the blocks that other live
    // portable mappings no longer occupy.
    let tables = |device: &cuteafd_core::memory_layout::DeviceLayout| device.items.iter()
        .filter(|item| item.group == cuteafd_core::memory_layout::DRIVER_PAGE_TABLES_GROUP)
        .map(|item| item.bytes).sum::<u64>();
    let released = tables(&off.devices[0]) - tables(&gpu.devices[0]);
    assert_eq!(released, 2 << 20);
    assert_eq!(gpu.devices[0].used_bytes() - off.devices[0].used_bytes(),
        charged(&gpu_target.ranks[0]) - charged(&host_target.ranks[0]) - released);
    options.layout.as_mut().unwrap().force_gpu_embedding = false;
    options.layout.as_mut().unwrap().rtx_bytes = vec![96 << 30];
    let pro = input.plan(&options).unwrap().memory_layout.unwrap();
    assert_eq!(pro.devices[0].items.iter().filter(|item| item.group == "weight arena")
        .map(|item| item.bytes).sum::<u64>(), gpu_target.ranks[0].bytes() as u64);
}

#[test]
fn prefill_scoring_has_no_separate_span_output_reservation() {
    let dir = qwen_snapshot(4);
    let options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
        rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], prefill_rows: 128, pool_tokens: Some(256), ..Default::default() }), ..sparks(0) };
    let memory = plan(dir.path(), &options).unwrap().memory_layout.unwrap();
    assert!(memory.devices.iter().all(|device| device.items.iter().all(|item| item.group != "probe prefill logits")));
}

#[test]
fn layout_charges_local_routed_experts_to_the_coordinator() {
    use cuteafd_core::memory_layout::Category;
    let dir = qwen_snapshot(4);
    let report = plan(dir.path(), &PlanOptions {
        layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), pool_tokens: Some(256), ..Default::default() }), ..sparks(0)
    }).unwrap();
    let routed = component(&report, Component::RoutedExpert).bytes;
    assert!(routed > 0);
    let memory = report.memory_layout.unwrap();
    let expert_weights: u64 = memory.devices[0].items.iter()
        .filter(|item| item.category == Category::Experts && item.group == "weight arena")
        .map(|item| item.bytes).sum();
    assert!(expert_weights >= routed);
    let tails: u64 = memory.devices[0].items.iter().filter(|item| item.category == Category::Experts
        && item.group == "allocation granularity").map(|item| item.bytes).sum();
    assert_eq!((expert_weights + tails) % (2 * 1024 * 1024), 0);
    // Tier-specific rotations, maps and arena padding add a small overhead;
    // charge them without duplicating the trellis payload itself.
    assert!(expert_weights - routed < routed / 50);
    // Resident EXL3 execution arenas also consume the coordinator budget.
    assert!(memory.devices[0].by_category()[&Category::Experts] > routed);
    assert_eq!(memory.devices.len(), 1);
}

#[test]
fn default_uses_all_sparks_and_explicit_unsupported_count_refuses() {
    let dir = qwen_snapshot(4);
    let options = PlanOptions {
        // This single linear-layer package has no paged KV host tier.
        layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), pool_tokens: Some(32768), host_cache_bytes: Some(0), ..Default::default() }),
        ..sparks(6)
    };
    let all = plan_spark_count(dir.path(), &options, 4, None).unwrap();
    assert_eq!(all.spark_ranks, 4, "{}", render(&all));
    assert!(all.spark_count_warning.is_none());
    let fallback = plan_spark_count(dir.path(), &options, 5, None).unwrap();
    assert_eq!(fallback.spark_ranks, 4, "{}", render(&fallback));
    let warning = fallback.spark_count_warning.unwrap();
    assert!(warning.contains("5") && warning.contains("using 4 Sparks"), "{warning}");
    let refused = plan_spark_count(dir.path(), &options, 6, Some(5)).unwrap();
    assert_eq!(refused.spark_ranks, 5);
    assert!(!refused.executable());
    assert!(refused.spark_count_warning.is_none());
    assert!(refused.hints.last().unwrap().what.contains("counts that work:"));
}

#[test]
fn v41_32gib_counts_share_pool_and_local_layer_admission() {
    let dir = strict_v41_snapshot(false);
    let input = testing::BudgetedPlanInput::open(dir.path()).unwrap();
    let workspace = v41_workspace(dir.path());
    for ranks in [2, 3, 4, 6] {
        let options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            rtx_bytes: vec![32 << 30], workspace_manifest: workspace.clone(), context_tokens: 262_144, pool_tokens: Some(262_144), prefill_rows: 256,
            ..Default::default()
        }), ..sparks(ranks) };
        let report = input.plan_spark_count(&options, 6, Some(ranks)).unwrap();
        assert_eq!(report.spark_ranks, ranks);
        if ranks == 2 {
            assert!(!report.executable(), "two native shards exceed Spark memory");
            assert!(report.hints.last().unwrap().what.contains("spark0 full memory layout"));
            assert!(report.hints.last().unwrap().what.contains("counts that work: [3, 4, 5, 6]"));
        } else {
            assert!(report.executable(), "{}", render(&report));
            assert_eq!(report.memory_layout.as_ref().unwrap().pool_tokens, 262_144);
        }
        if matches!(ranks, 2 | 3 | 6) {
            let too_large = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                pool_tokens: Some(1 << 40), ..options.layout.unwrap()
            }), ..sparks(ranks) };
            let refused = input.plan_spark_count(&too_large, 6, Some(ranks)).unwrap();
            assert!(!refused.executable());
            assert!(refused.hints.last().unwrap().what.contains("refused:"));
        }
    }
    let options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
        rtx_bytes: vec![32 << 30], workspace_manifest: workspace, context_tokens: 262_144, pool_tokens: Some(262_144), prefill_rows: 256,
        ..Default::default()
    }), ..sparks(6) };
    let all = input.plan_spark_count(&options, 6, None).unwrap();
    assert!(all.executable(), "{}", render(&all));
    assert_eq!(all.spark_ranks, 6);
    assert!(all.spark_count_warning.is_none());
    let fixed = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
        onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(1)),
        ..options.layout.as_ref().unwrap().clone()
    }), ..options.clone() };
    let local = input.plan_spark_count(&fixed, 6, Some(4)).unwrap();
    assert!(local.executable(), "{}", render(&local));
    assert!(local.memory_layout.as_ref().unwrap().notes.iter()
        .any(|note| note == "1 routed backbone layers resident on RTX"));
    let default_prefill = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
        prefill_rows: 0, ..options.layout.as_ref().unwrap().clone()
    }), ..options.clone() };
    // The default is the fixed depth: three units of 2752 rows; the same
    // admission as passing that unit explicitly.
    let explicit_prefill = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
        prefill_unit_rows: Some(2752), ..default_prefill.layout.as_ref().unwrap().clone()
    }), ..options.clone() };
    let default_report = input.plan(&default_prefill).unwrap();
    assert_eq!((default_report.prefill_unit_rows, default_report.prefill_waves), (Some(2752), Some(3)));
    assert_eq!(default_report.memory_layout, input.plan(&explicit_prefill).unwrap().memory_layout);
    let unavailable = input.plan_spark_count(&options, 4, Some(6)).unwrap();
    assert!(!unavailable.executable());
    assert_eq!(unavailable.spark_ranks, 6);
    assert!(unavailable.hints.last().unwrap().what.contains("only 4 are available"));
}

#[test]
fn v41_prefill_reserve_is_the_largest_that_fits_never_shrunk_for_kv() {
    // TJ 2026-10-27: the reserve is sized first, the largest that fits the
    // card (8192, else a multiple of 64 rows), split into roundup64(R / k)
    // units; the pool takes what remains. Only an explicit pin changes it.
    use cuteafd_loader_placement::serving_capacity::prefill_waves::unit_rows_in;
    use cuteafd_loader_deepseek::placement::families::deepseek_v41::resident::Fp8Head;
    let dir = strict_v41_snapshot(false);
    let input = testing::BudgetedPlanInput::open(dir.path()).unwrap();
    // This synthetic boundary includes an extra 4 GiB drafter. Preserve its
    // original E4M3-relative and graph-relative headroom, not a real-card claim.
    let source = 129280 * 5120 * 2;
    let head_delta = Fp8Head::configured().resident(source).0 - Fp8Head::All.resident(source).0;
    let graph_reserve = cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::graph_allowance(1, 0, 1, 64, true,
        cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::Auto).unwrap().bytes;
    let layout = layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
        rtx_bytes: vec![32 << 30], workspace_manifest: v41_workspace(dir.path()), pool_tokens: Some(0), context_tokens: 1 << 20,
        drafter_bytes: (4 << 30) - head_delta + 1_048_576_000 - graph_reserve, prefill_rows: 0, ..Default::default() };
    let roomy = PlanOptions { decode_rows: Some(64), layout: Some(layout::LayoutOptions { rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], ..layout.clone() }), ..sparks(4) };
    let roomy = input.plan_spark_count(&roomy, 6, Some(4)).unwrap();
    assert!(roomy.executable(), "{}", render(&roomy));
    // Three units of roundup64(reserve / 3).
    assert_eq!((roomy.prefill_reserve_rows, roomy.prefill_unit_rows, roomy.prefill_waves),
        (Some(8192), Some(2752), Some(3)));
    let options = PlanOptions { decode_rows: Some(64), layout: Some(layout.clone()), ..sparks(4) };
    let capped = input.plan_spark_count(&options, 6, Some(4)).unwrap();
    // Full physical capacity now fits the 1M pool without shrinking the
    // reserve. The former automatic ceiling made this same card refuse.
    assert!(capped.executable(), "{}", render(&capped));
    assert_eq!((capped.prefill_reserve_rows, capped.prefill_unit_rows, capped.prefill_waves),
        (Some(8192), Some(2752), Some(3)));
    assert_eq!(capped.phase_ledger.as_ref().unwrap().pool_policy.unwrap().target(), 2 << 20);
    assert!(capped.memory_layout.as_ref().unwrap().pool_tokens >= 1 << 20);
    // The BLAS/code split retires the mixed 2 GiB row, not the independent
    // graph reserve. This synthetic 31 GiB card now fits as well.
    let compact = PlanOptions { decode_rows: Some(64), layout: Some(layout::LayoutOptions {
        rtx_bytes: vec![31 << 30], ..layout.clone() }), ..sparks(4) };
    let compact = input.plan_spark_count(&compact, 6, Some(4)).unwrap();
    assert!(compact.executable(), "{}", render(&compact));
    assert_eq!((compact.prefill_reserve_rows, compact.prefill_unit_rows, compact.prefill_waves),
        (Some(8192), Some(2752), Some(3)));
    let items = &compact.memory_layout.as_ref().unwrap().devices[0].items;
    let bytes = |prefix: &str| items.iter().filter(|item| item.group.starts_with(prefix))
        .map(|item| item.bytes).sum::<u64>();
    let arch = cuteafd_loader_placement::placement::ArchContext::coordinator(31 << 30, None);
    assert_eq!(bytes("CUDA context"), arch.context_bytes);
    let modules = bytes("V4.1 native modules");
    assert_eq!(modules, cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::MODULE_BYTES);
    let blas = bytes("cuBLAS handles:") + bytes("BLAS device initialization");
    assert_eq!(blas, 66 << 20);
    assert_eq!(bytes("graph reserve"), cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::graph_allowance(1, 0, compact.decode_lanes, 64, true,
        cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::Auto).unwrap().bytes);
    assert_eq!(bytes("native LoadedCode estimate"), 0);
    let retired = (2u64 << 30) + arch.cublas_bytes - modules - blas;
    eprintln!("V4.1 synthetic 31 GiB: modules {modules}, named BLAS {blas}, retired mixed allowance delta {retired} B; one graph reserve");
    // Less physical capacity still refuses rather than shrinking the reserve.
    let limited = PlanOptions { decode_rows: Some(64), layout: Some(layout::LayoutOptions {
        rtx_bytes: vec![28 << 30], ..layout.clone() }), ..sparks(4) };
    let limited = input.plan_spark_count(&limited, 6, Some(4)).unwrap();
    assert!(!limited.executable(), "{}", render(&limited));
    assert_eq!((limited.prefill_reserve_rows, limited.prefill_unit_rows, limited.prefill_waves),
        (Some(8192), Some(2752), Some(3)));
    assert!(limited.hints.iter().any(|hint| hint.what.contains("cannot fit")), "{}", render(&limited));
    let explicit = PlanOptions { decode_rows: Some(64), layout: Some(layout::LayoutOptions {
        prefill_reserve_rows: Some(4096), ..layout.clone() }), ..sparks(4) };
    let explicit = input.plan_spark_count(&explicit, 6, Some(4)).unwrap();
    assert!(explicit.executable(), "{}", render(&explicit));
    assert_eq!((explicit.prefill_reserve_rows, explicit.prefill_unit_rows, explicit.prefill_waves),
        (Some(4096), Some(unit_rows_in(3, 4096)), Some(3)), "{}", render(&explicit));
    // An explicit pin keeps its shape whether or not it fits.
    let pinned = PlanOptions { decode_rows: Some(64), layout: Some(layout::LayoutOptions { prefill_rows: 1024, prefill_waves: 2, ..layout }), ..sparks(4) };
    let pinned = input.plan_spark_count(&pinned, 6, Some(4)).unwrap();
    // The pinned shape reports the standard reserve the launcher forwards.
    assert_eq!((pinned.prefill_unit_rows, pinned.prefill_waves, pinned.prefill_reserve_rows), (Some(1024), Some(2), Some(8192)));
    assert!(pinned.executable(), "{}", render(&pinned));
}

#[test]
fn v41_two_rtx_prefill_runs_three_units_and_pins_still_override() {
    // TJ 2026-10-28: fixed 3 everywhere. A 2-RTX deployment with every
    // encoder layer onboarded (no Spark traffic in prefill) runs three units
    // like every other (cards47: k3 beat one 4096-row unit by 9-13%); an
    // explicit depth still pins (measurement arms).
    let dir = strict_v41_snapshot(false);
    let input = testing::BudgetedPlanInput::open(dir.path()).unwrap();
    let two = |gib: u64, waves: u64, rows: u64| PlanOptions { layout: Some(layout::LayoutOptions {
        host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost { host_ram: (256 << 30, 256 << 30), ..cuteafd_loader_plan::plan::testing::SimulatedHost::raptor() }.host_ram), rtx_bytes: vec![gib << 30, gib << 30],
        workspace_manifest: v41_workspace(dir.path()), pool_tokens: Some(0), context_tokens: 1 << 20,
        prefill_rows: rows, prefill_waves: waves, ..Default::default() }), ..sparks(4) };
    let auto = input.plan_spark_count(&two(96, 0, 0), 6, Some(4)).unwrap();
    assert!(auto.executable(), "{}", render(&auto));
    assert_eq!((auto.prefill_unit_rows, auto.prefill_waves, auto.prefill_span_rows, auto.prefill_reserve_rows),
        (Some(2752), Some(3), Some(8256), Some(8192)), "{}", render(&auto));
    for (waves, rows) in [(2, 4096), (4, 2048)] {
        let pinned = input.plan_spark_count(&two(96, waves, 0), 6, Some(4)).unwrap();
        assert!(pinned.executable(), "{}", render(&pinned));
        assert_eq!((pinned.prefill_unit_rows, pinned.prefill_waves), (Some(rows), Some(waves)), "{}", render(&pinned));
        cuteafd_loader_placement::EngramStagingShape::new(rows as usize, waves as usize, pinned.decode_lanes).unwrap();
    }
    // Verify local-mmap host-resident owners and scale-preload budget under explicit Local placement
    // (unblocked `ENGRAM_PLACEMENT=auto` promotes 2x96GB+4xSpark to Spark RemoteArena offload).
    let two_local = || PlanOptions {
        layout: Some(layout::LayoutOptions {
            engram_placement: cuteafd_core::remote_arena::EngramPlacementMode::Local,
            ..two(96, 0, 0).layout.unwrap()
        }),
        ..sparks(4)
    };
    let local = input.plan_spark_count(&two_local(), 6, Some(4)).unwrap();
    assert!(local.executable(), "{}", render(&local));
    let shape = cuteafd_loader_placement::EngramStagingShape::new(2752, 3, local.decode_lanes).unwrap();
    let host = local.host_ledger.as_ref().expect("V4.1 host owners");
    for (group, bytes) in [
        ("v41/engram-prefill", shape.host_resident_bytes()),
        ("v41/engram-decode", shape.decode_host_resident_bytes()),
        ("v41/engram-prefill-worker", shape.host_workspace_bytes()),
        ("v41/engram-decode-worker", shape.decode_host_workspace_bytes()),
        ("v41/engram-row-cache", shape.cache_bytes(264)),
    ] {
        let item = host.items.iter().find(|item| item.group == group).expect(group);
        assert_eq!(item.bytes, bytes as u64);
    }
    let future = (shape.host_bytes() + shape.decode_host_bytes() + shape.cache_bytes(264)
        + cuteafd_loader_io::formats::mapped_table::TABLE_REACTOR_WORKSPACE_BYTES) as u64;
    let tables = local.mapped_placement.table_bytes;
    for (budget, all) in [(future + tables - 1, false), (future + tables, true)] {
        let options = PlanOptions {
            mapped_scale_preload: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(tables),
            mapped_scale_host_budget_bytes: Some(budget), ..two_local() };
        let report = input.plan_spark_count(&options, 6, Some(4)).unwrap();
        assert_eq!(report.mapped_placement.host_budget_bytes, shape.preload_budget(budget, 264));
        assert_eq!(report.mapped_placement.tables_preloaded(), all);
    }
}

#[test]
fn v41_native_explicit_rtx_expert_layers_matches_auto_and_refuses_infeasible() {
    // #1700: native V4.1 on 2x RTX PRO 6000 (PRO_TOTAL_BYTES = 97,250 MiB) accepts the
    // exact explicit layer count auto picks (above the retired rough card check's 21-layer
    // ceiling) and refuses any infeasible explicit count fail-closed with exact byte reporting.
    let dir = strict_v41_snapshot(false);
    let input = testing::BudgetedPlanInput::open(dir.path()).unwrap();
    let options = |onboard: cuteafd_loader_placement::placement::OnboardSetting| PlanOptions {
        layout: Some(layout::LayoutOptions {
            host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost {
                host_ram: (256 << 30, 256 << 30),
                ..cuteafd_loader_plan::plan::testing::SimulatedHost::raptor()
            }.host_ram),
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2],
            workspace_manifest: v41_workspace(dir.path()),
            pool_tokens: Some(0),
            onboard: Some(onboard),
            ..Default::default()
        }),
        ..sparks(4)
    };

    let auto = input
        .plan_spark_count(&options(cuteafd_loader_placement::placement::OnboardSetting::Auto), 6, Some(4))
        .unwrap();
    assert!(auto.executable(), "{}", render(&auto));
    let auto_layers = auto.onboard_layers.expect("auto V4.1 onboard_layers");
    assert!(
        auto_layers >= 22,
        "expected native 2x96GB auto onboarding above the retired 21-layer card check, got {auto_layers}"
    );

    let explicit = input
        .plan_spark_count(
            &options(cuteafd_loader_placement::placement::OnboardSetting::Layers(auto_layers)),
            6,
            Some(4),
        )
        .unwrap();
    assert!(explicit.executable() && explicit.fits, "{}", render(&explicit));
    assert_eq!(explicit.onboard_layers, Some(auto_layers));
    assert_eq!(
        explicit.memory_layout.as_ref().unwrap().pool_tokens,
        auto.memory_layout.as_ref().unwrap().pool_tokens,
    );

    // Explicitly requesting more layers than physically fit must fail closed with exact bytes.
    let infeasible_layers = (auto_layers + 2).min(40);
    let refused = input
        .plan_spark_count(
            &options(cuteafd_loader_placement::placement::OnboardSetting::Layers(infeasible_layers)),
            6,
            Some(4),
        )
        .unwrap();
    assert!(!refused.fits && !refused.placement_supported && !refused.executable(), "{}", render(&refused));
    let rendered = render(&refused);
    assert!(
        rendered.contains("memory budget") && (rendered.contains("GiB") || rendered.contains("MiB") || rendered.contains("bytes")),
        "expected exact byte budget refusal for {infeasible_layers} layers, got:\n{rendered}"
    );
}

fn v41_exl3_workspaces(dir: &std::path::Path) -> std::path::PathBuf {
    let manifest = write_v41_workspaces(dir);
    write_v41_exl3_packages(&manifest, &V41_EXL3_PACKAGES);
    manifest
}

/// Two 96 GiB RTX and no Spark: the embedding in host memory and 2048-row prefill leave room for a pool.
fn v41_exl3_two_rtx(manifest: &std::path::Path) -> PlanOptions {
    let mut options = wave_plan_options(manifest.parent().unwrap().parent().unwrap(), 0);
    options.vision = MediaMode::Rtx(None);
    options.coordinator_budget_bytes = 96 << 30;
    let layout = options.layout.as_mut().unwrap();
    layout.rtx_bytes = vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2];
    layout.workspace_manifest = Some(manifest.to_owned());
    (layout.native_mtp_layers, layout.tp2_dspark_experts) = (3, true);
    (layout.host_embedding, layout.prefill_rows) = (true, 2048);
    options
}

#[test]
fn native_exl3_plans_warn_for_the_selected_target_or_draft() -> anyhow::Result<()> {
    use cuteafd_loader_deepseek::placement::families::deepseek_v41::exl3_draft_arenas;
    let home = tempfile::tempdir()?;
    let manifest = write_v41_workspaces(home.path());
    let root = manifest.with_file_name("exl3");
    let target = "exl3-v41-k22p53456-mul1";
    let draft = "exl3-v41_dspark-k22p53456-mul1";
    write_v41_exl3_packages(&manifest, &[V41_EXL3_PACKAGES[0], V41_EXL3_PACKAGES[1],
        (target, 384, 6), (draft, 128, 3)]);
    let draft_snapshot = write_v41_exl3_hub(home.path(), V41_EXL3_NATIVE_DRAFT);
    let catalog = crate::read_expert_catalog(&draft_snapshot)?;
    let exl3 = catalog.exl3().unwrap();
    assert_eq!(exl3.native_slot_warnings("deepseek_v41", false).count(), 0);
    // The installed directory alone cannot attest that it contains a slot program.
    let error = exl3_draft_arenas(&catalog, &manifest, 64, true).unwrap_err();
    assert!(format!("{error:#}").contains("requires standalone native A16"), "{error:#}");
    install_v41_native_slots(&root.join(draft).join("rtx-tp2"), false);
    exl3_draft_arenas(&catalog, &manifest, 64, true)?;
    let target_snapshot = write_v41_exl3_hub(home.path(), V41_EXL3_NATIVE);
    for tp in [1, 2] {
        install_v41_native_slots(&root.join(target).join(format!("rtx-tp{tp}")), false);
    }
    for (snapshot, role, sparks) in [(&target_snapshot, "target", 0), (&target_snapshot, "target", 2),
        (&draft_snapshot, "draft", 0)] {
        let mut options = v41_exl3_two_rtx(&manifest);
        if sparks > 0 {
            options.placement = ExpertPlacement::Sparks { ranks: sparks };
            options.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
            for rank in 0..sparks {
                let dir = root.join(target).join(format!("tp2-rank{rank}"));
                for cap in cuteafd_core::EXL3_CAPACITIES {
                    let path = format!("m{cap}/v41_exl3.json");
                    std::fs::create_dir_all(dir.join(format!("m{cap}")))?;
                    std::fs::copy(root.join(target).join("rtx-tp2").join(&path), dir.join(path))?;
                }
                install_v41_native_slots(&dir, true);
            }
        }
        let report = crate::plan::open(snapshot)?.plan(&options)?;
        assert!(report.executable(), "{}", render(&report));
        let warnings = report.unqualified_work_warnings.iter().filter(|w| w.area == "native_exl3_a16").collect::<Vec<_>>();
        assert_eq!(warnings.len(), 1, "{role} with {sparks} Sparks: {:?}", report.unqualified_work_warnings);
        assert_eq!(warnings[0].family, "deepseek_v41");
        assert_eq!(warnings[0].cell, format!("{role}/exl3-k22p53456-mul1"));
        assert!(report.memory_layout.as_ref().unwrap().notes.contains(&warnings[0].format()));
        if sparks != 0 { assert_eq!(report.spark_expert_world(), sparks); }
    }

    // TP2 now lacks rank one, and TP4 has no exact H128 cut. Neither
    // constraint applies when every expert stays on the two cards.
    use cuteafd_loader_placement::placement::OnboardSetting::{Auto, Layers};
    std::fs::remove_dir_all(root.join(target).join("tp2-rank1"))?;
    let input = crate::plan::open(&target_snapshot)?;
    for ranks in [2, 4] {
        for (gpus, onboard) in [(2, Auto), (2, Layers(40)), (2, Layers(12)), (2, Layers(0)), (1, Auto)] {
            let mut options = v41_exl3_two_rtx(&manifest);
            options.placement = ExpertPlacement::Sparks { ranks };
            let layout = options.layout.as_mut().unwrap();
            layout.onboard = Some(onboard);
            layout.rtx_bytes.truncate(gpus);
            layout.tp2_dspark_experts = gpus == 2;
            let report = input.plan(&options)?;
            let local = gpus == 2 && matches!(onboard, Auto | Layers(40));
            assert_eq!(report.executable(), local, "{gpus} RTX, {ranks} Sparks, {onboard:?}: {:?}", report.hints);
            if local {
                assert_eq!(report.onboard_layers, Some(40));
                assert_eq!(report.spark_expert_world(), 0);
                let waste = &report.memory_layout.as_ref().unwrap().waste;
                assert!(!waste.iter().any(|w| w.device.starts_with("spark")), "{waste:?}");
            } else if ranks == 2 {
                assert!(report.hints.iter().any(|h| h.what.contains("tp2-rank1")), "{:?}", report.hints);
            } else {
                assert!(report.hints.iter().any(|h| h.what.contains("even H128")), "{:?}", report.hints);
            }
        }
    }
    Ok(())
}

#[test]
fn v41_exl3_plans_two_rtx_with_vision_and_split_drafter() {
    use cuteafd_core::memory_layout::Category;
    let home = tempfile::tempdir().unwrap();
    let snapshot = write_v41_exl3_hub(home.path(), V41_EXL3_MAX);
    let input = crate::plan::open(&snapshot).unwrap();
    let manifest = v41_exl3_workspaces(home.path());
    // Split drafter experts run the halves alone.
    std::fs::remove_dir_all(manifest.with_file_name("exl3").join("exl3-v41_dspark-k34-mul1/rtx-tp1")).unwrap();
    let mut options = v41_exl3_two_rtx(&manifest);
    let report = input.plan(&options).unwrap();
    let text = render(&report);
    assert!(report.executable(), "{text}");
    let companion = report.companion.as_ref().unwrap();
    assert_eq!((companion.model_id.as_deref(), companion.revision.as_deref()),
        (Some(cuteafd_core::launch_settings::V41_ENGRAM), Some(cuteafd_core::launch_settings::V41_ENGRAM_REVISION)));
    assert!(text.contains(&format!("companion  {}: layers.1.engram.embed.scale", companion.source)), "{text}");
    assert_eq!(companion.tensors.len(), 8);
    let unmeasured = |report: &PlanReport| report.unqualified_work_warnings.iter().filter(|w| w.area == "graph_reserve").count();
    let automatic = input.plan(&PlanOptions { attention_placement: None, ..options.clone() }).unwrap();
    assert!(automatic.executable(), "{}", render(&automatic));
    assert_eq!(automatic.attention_placement, AttentionPlacement::Layers);
    assert_eq!(unmeasured(&automatic), 1);
    assert_eq!(report.attention_placement, AttentionPlacement::Heads);
    assert_eq!(unmeasured(&report), 3);
    for rank in 0..2 {
        assert!(report.unqualified_work_warnings.iter().any(|w| w.area == "graph_reserve"
            && w.cell.starts_with(&format!("dual GPU {rank},"))));
    }
    assert!(report.memory_layout.as_ref().unwrap().notes.iter().any(|note|
        note.starts_with("[UNQUALIFIED_WORK] area=graph_reserve family=deepseek_v41 cell=2xRTX EXL3")));
    options.layout.as_mut().unwrap().decode_graphs = false;
    assert_eq!(unmeasured(&input.plan(&options).unwrap()), 0, "no graphs, no reserve to measure");
    options.layout.as_mut().unwrap().decode_graphs = true;

    // The whole package set, independently of the planner's arenas: payloads halve across the cards, rotation
    // vectors and page rounding add less than two percent.
    let devices = &report.memory_layout.as_ref().unwrap().devices;
    let charged = |category, group: &str| devices.iter().flat_map(|d| &d.items)
        .filter(|item| item.category == category && item.group.contains(group)).map(|item| item.bytes).sum::<u64>();
    let trellis = |modules: u64, eighths: u64| modules * 5120 * 2304 * eighths / 64;
    for (bytes, payload) in [(charged(Category::Drafter, "expert"), trellis(3 * 128 * 3, 24)),
        (charged(Category::Experts, ""), trellis(40 * 384 * 3, 20))] {
        assert!(bytes > payload && bytes < payload + payload / 20, "{bytes} against {payload}");
    }
    let layout = options.layout.as_mut().unwrap();
    layout.engram_placement = cuteafd_core::remote_arena::EngramPlacementMode::Spark;
    let refused = render(&input.plan(&options).unwrap());
    assert!(refused.contains("ENGRAM_PLACEMENT=spark is unsupported for an EXL3 checkpoint"), "{refused}");
}

/// The source declares its interleaved rows in its own configuration.
#[test]
fn v41_exl3_plans_on_an_interleaved_engram_source() {
    use cuteafd_loader_placement::{families::deepseek_v41::v41_catalog::exl3::with_engram_source,
        plan::checkpoint::{CheckpointView, CoreView}};
    let home = tempfile::tempdir().unwrap();
    let snapshot = write_v41_exl3_hub(home.path(), V41_EXL3_MAX);
    let source = home.path().join("hub/models--someone--strided/snapshots/rev");
    write_v41_engram_source(&source);
    let mut config: Value = serde_json::from_slice(&std::fs::read(source.join("config.json")).unwrap()).unwrap();
    let mut index = json!({"weight_map": {}});
    let mut parts = json!({});
    for (layer, rows) in [(1, [128_002_056usize; 3]), (14, [128_005_561, 128_005_561, 128_005_560])] {
        let prefix = format!("layers.{layer}.engram");
        let mut tensors = vec![(format!("{prefix}.wkv.weight"), "F8_E4M3", vec![25600, 6144]),
            (format!("{prefix}.wkv.scale"), "F8_E8M0", vec![800, 192])];
        parts[layer.to_string()] = rows.into_iter().enumerate().map(|(part, rows)| {
            let name = format!("{prefix}.embed.strided_{part:05}");
            tensors.push((name.clone(), "U8", vec![rows, 264]));
            json!({"tensor": name, "rows": rows})
        }).collect();
        let shard = format!("engram-{layer}.safetensors");
        write_safetensors(&source.join(&shard), &tensors);
        for (name, ..) in &tensors { index["weight_map"][name] = shard.clone().into(); }
    }
    config["engram_storage"] = json!({"layout": "fp8_row_interleaved_v1", "weight_bytes": 256, "scale_bytes": 8,
        "tensor_suffix": "strided", "parts": parts});
    std::fs::write(source.join("config.json"), config.to_string()).unwrap();
    std::fs::write(source.join("model.safetensors.index.json"), index.to_string()).unwrap();

    let view = with_engram_source(CheckpointView::select(&snapshot, CoreView::Original).unwrap(), Some(&source)).unwrap();
    let mut report = crate::plan::open_view(&view).unwrap().plan(&v41_exl3_two_rtx(&v41_exl3_workspaces(home.path()))).unwrap();
    let text = render(&report);
    assert!(report.executable(), "{text}");
    assert!(text.contains("layers.14.engram.embed.strided_00002"), "{text}");
    // A source of hundreds of tensors (a vision tower) is counted, not listed.
    report.companion.as_mut().unwrap().tensors = (0..12).map(|i| format!("model.{i}")).chain((0..441).map(|i| format!("vit.{i}"))).collect();
    let text = render(&report);
    assert!(text.contains("companion  someone/strided@rev: model.* (12 tensors), vit.* (441 tensors)"), "{text}");
}

/// With the drafter off, neither its routed package nor its dense programs are asked for.
#[test]
fn v41_exl3_plans_without_its_drafter() {
    let home = tempfile::tempdir().unwrap();
    let snapshot = write_v41_exl3_hub(home.path(), V41_EXL3_MAX);
    let manifest = v41_exl3_workspaces(home.path());
    let share = manifest.parent().unwrap();
    std::fs::remove_dir_all(share.join("exl3/exl3-v41_dspark-k34-mul1")).unwrap();
    let mut programs: Value = serde_json::from_slice(&std::fs::read(&manifest).unwrap()).unwrap();
    programs["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap()
        .retain(|policy| !matches!(policy["bits"].as_u64(), Some(3 | 4)));
    programs["families"]["dense_trellis_k6"]["v41_programs"].as_array_mut().unwrap()
        .retain(|name| !["_k3_", "_k4_"].iter().any(|bits| name.as_str().unwrap().contains(bits)));
    std::fs::write(&manifest, serde_json::to_vec(&programs).unwrap()).unwrap();
    let mut options = v41_exl3_two_rtx(&manifest);
    options.draft_ownership = Some(cuteafd_loader_plan::plan::spec::DraftOwnership::selected("deepseek_v41", "off"));
    let layout = options.layout.as_mut().unwrap();
    (layout.native_mtp_layers, layout.tp2_dspark_experts) = (0, false);
    let report = crate::plan::open(&snapshot).unwrap().plan(&options).unwrap();
    assert!(report.executable(), "{}", render(&report));
    assert!(report.memory_layout.as_ref().unwrap().devices.iter().flat_map(|device| &device.items)
        .all(|item| item.category != cuteafd_core::memory_layout::Category::Drafter));
}

#[test]
fn v41_exl3_plans_name_the_packages_they_lack() {
    let home = tempfile::tempdir().unwrap();
    let input = crate::plan::open(&write_v41_exl3_hub(home.path(), V41_EXL3_MAX)).unwrap();
    let manifest = v41_exl3_workspaces(home.path());
    let share = manifest.parent().unwrap().to_owned();
    let refusal = || {
        let report = crate::plan::open(&input.checkpoint().snapshot).unwrap().plan(&v41_exl3_two_rtx(&manifest)).unwrap();
        assert!(!report.executable());
        render(&report)
    };
    let mut programs: Value = serde_json::from_slice(&std::fs::read(&manifest).unwrap()).unwrap();
    // The programs only V4.1 has, held but not stated: an older package.
    let stated = programs["families"]["dense_trellis_k6"].as_object_mut().unwrap().remove("v41_programs").unwrap();
    std::fs::write(&manifest, serde_json::to_vec(&programs).unwrap()).unwrap();
    let text = refusal();
    assert!(text.contains("dense_trellis_k6 package lacks V4.1 dense programs: v41_h128_ingress_bf16, v41_mul1_decode_k3_s1_i1280_o32768_bf16")
        && !text.contains("_k4_"), "{text}");
    programs["families"]["dense_trellis_k6"]["v41_programs"] = stated;
    programs["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap()
        .retain(|policy| policy["input_features"] != 1280 || policy["output_features"] != 32768);
    std::fs::write(&manifest, serde_json::to_vec(&programs).unwrap()).unwrap();
    let text = refusal();
    assert!(text.contains("dense_trellis_k6 package lacks V4.1 dense programs: 1280x32768 K")
        && text.contains("1280x32768 K5 mul1") && text.contains("1280x32768 K3 mul1") && !text.contains("5120x1280 K"), "{text}");
    for package in ["exl3-v41_dspark-k34-mul1", "exl3-v41-k2p53-mul1"] {
        std::fs::remove_dir_all(share.join("exl3").join(package)).unwrap();
        let text = refusal();
        assert!(text.contains(&format!("{package}/rtx-tp")) && text.contains("missing"), "{text}");
    }
}

#[test]
fn v4_flash_exl3_is_unsupported_without_a_loader_crash() {
    let dir = tempfile::tempdir().unwrap();
    write_v4_snapshot(dir.path());
    let config_path = dir.path().join("config.json");
    let mut config: serde_json::Value = serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
    config["quantization_config"] = exl3_compact(2);
    std::fs::write(config_path, serde_json::to_vec(&config).unwrap()).unwrap();
    let report = plan(dir.path(), &sparks(4)).unwrap();
    assert!(!report.executable());
    assert!(render(&report).contains("unsupported: EXL3 for DeepSeek V4 Flash"), "{}", render(&report));
}

#[test]
fn v4_pro_exl3_tp6_and_explicit_refusal_keep_default_fallback_reason() {
    let dir = tempfile::tempdir().unwrap();
    write_v4_pro_exl3_snapshot(dir.path());
    let options = PlanOptions { layout: Some(layout::LayoutOptions {
        host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), host_cache_bytes: Some(0),
        rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], pool_tokens: Some(262_144), prefill_rows: 256,
        ..Default::default()
    }), ..sparks(6) };
    let tp6 = plan_spark_count(dir.path(), &options, 6, Some(6)).unwrap();
    assert!(tp6.executable(), "{}", render(&tp6));
    assert_eq!(tp6.spark_ranks, 6);
    // A uniform K2 checkpoint serves the shipped k23 decoder-tier package, so the
    // deployment's Spark packages name what WIP and release images build.
    assert_eq!(tp6.experts.as_ref().unwrap().package, "dsv4p:exl3-k23 (expertd-native)");
    // Seven ranks exceed the qualified package range; automatic selection still
    // chooses the largest supported count, while an explicit request refuses.
    let refused = plan_spark_count(dir.path(), &options, 7, Some(7)).unwrap();
    assert!(!refused.executable(), "{}", render(&refused));
    assert_eq!(refused.spark_ranks, 7);
    assert!(refused.hints.last().unwrap().what.contains("counts that work:"));
    let fallback = plan_spark_count(dir.path(), &options, 7, None).unwrap();
    assert!(fallback.executable(), "{}", render(&fallback));
    assert_eq!(fallback.spark_ranks, 6);
    assert!(fallback.spark_count_warning.as_ref().unwrap().contains("using 6 Sparks"));
}

#[test]
fn direct_launch_spark_ring_overrides() -> anyhow::Result<()> {
    use cuteafd_loader_hy4::placement::families::{hy4, hy4_flash};
    use cuteafd_loader_inkling2::placement::families::inkling2;
    use cuteafd_loader_minimax_m3::placement::families::minimax_m3;
    use cuteafd_loader_placement::placement::planner::PrefillShape;
    use cuteafd_loader_placement::serving_capacity::DEFAULT_SPARK_RINGS;

    const CHILD: &str = "CUTEAFD_TEST_DIRECT_RING_CHILD";
    const DEPTH: &str = "CUTEAFD_VERBS_HOST_RING_DEPTH";
    const SLOT: &str = "CUTEAFD_VERBS_HOST_RING_SLOT_BYTES";
    let Ok(case) = std::env::var(CHILD) else {
        for (case, depth, slot) in [("default", "", ""), ("custom", "3", "4194304"),
            (DEPTH, "9", ""), (SLOT, "", "0")] {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["direct_launch_spark_ring_overrides", "--nocapture"])
                .env(CHILD, case).env(DEPTH, depth).env(SLOT, slot).output()?;
            assert!(output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                "{case}: {}", String::from_utf8_lossy(&output.stderr));
        }
        return Ok(());
    };
    use cuteafd_loader_ergo::{families::ergo::{ErgoConfig, replies::{ErgoPhases, PartialFormat}}, placement::families::ergo};
    use cuteafd_loader_muse_spark::{families::muse_spark::{MuseSparkConfig, replies::Cutoff}, placement::families::muse_spark};
    use cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan;
    let prefill = PrefillPlan { unit_rows: 2752, waves: 3, span_rows: 8256 };
    let muse = MuseSparkConfig::from_hf(&muse_spark_config())?;
    let cutoff = Cutoff::new(64, 1)?;
    let ergo = ErgoConfig::from_hf(&ergo_config())?;
    let policy = ErgoPhases::plain(PartialFormat::I8, PartialFormat::Bf16);
    assert_eq!(muse_spark::host_transport(&muse, prefill, cutoff, 16, 0)?.rings, 0);
    assert_eq!(ergo::host_transport(&ergo, prefill, policy, 64, 0)?.rings, 0);
    for (family, result) in [
        ("Muse", muse_spark::host_transport(&muse, prefill, cutoff, 16, 2).map(|host| host.rings)),
        ("Ergo", ergo::host_transport(&ergo, prefill, policy, 64, 2).map(|host| host.rings)),
        ("Ergo", ergo::prepared_spark_link(&ergo, prefill, policy, 64, 2, 0)
            .map(|link| link.geometry().endpoints.endpoint.ring_depth.unwrap() as u64)),
    ] {
        if case == "default" {
            assert!(result? > 0);
        } else {
            let key = if case == "custom" { DEPTH } else { &case };
            let error = result.unwrap_err().to_string();
            assert!(error.contains(key) && error.contains(&format!("unsupported for {family}")), "{error}");
        }
    }

    let shape = PrefillShape { rows: 256, waves: 1 };
    let ingress = cuteafd_core::SparkIngress::Fp8K32;
    for ranks in [0, 2] {
        for result in [
            hy4::spark_link(0, ranks, shape, Default::default()),
            hy4_flash::spark_link(0, ranks, shape, Default::default()),
            inkling2::spark_link(0, ranks, shape, Default::default(), ingress),
            minimax_m3::spark_link(0, ranks, shape, Default::default(), ingress),
        ] {
            if ranks == 0 {
                assert!(result?.is_empty());
            } else if case == DEPTH || case == SLOT {
                assert!(result.unwrap_err().to_string().contains(&case));
            } else {
                let expected = if case == "custom" {
                    cuteafd_core::SparkRings { depth: 3, slot_bytes: 4 << 20, ..DEFAULT_SPARK_RINGS }
                } else { DEFAULT_SPARK_RINGS };
                assert_eq!(result?[0].geometry().endpoints.rings, expected);
            }
        }
    }
    Ok(())
}

#[test]
fn auto_onboard_preserves_invalid_ring_refusals() -> anyhow::Result<()> {
    const CHILD: &str = "CUTEAFD_TEST_INVALID_RING_CHILD";
    const KEY: &str = "CUTEAFD_VERBS_HOST_RING_DEPTH";
    if std::env::var_os(CHILD).is_none() {
        for value in ["bad", "0", "9"] {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["auto_onboard_preserves_invalid_ring_refusals", "--nocapture"])
                .env(CHILD, "1").env(KEY, value).output()?;
            assert!(output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                "{value}: {}", String::from_utf8_lossy(&output.stderr));
        }
        return Ok(());
    }
    let cfg = glm5_flash_config(2);
    for (dir, ranks) in [(qwen_snapshot(4), 1), (snapshot(cfg.clone(), &glm5_flash_tensors(&cfg)), 4)] {
        let report = plan(dir.path(), &PlanOptions {
            layout: Some(layout::LayoutOptions {
                rtx_bytes: vec![96 << 30], context_tokens: 131_072, pool_tokens: Some(262_144),
                prefill_waves: 1, prefill_lanes: 1, prefill_rows: 4096, host_cache_bytes: Some(0),
                host_memory: Some(SimulatedHost::raptor().host_ram), ..Default::default()
            }), ..sparks(ranks)
        })?;
        assert!(!report.executable() && report.hints.iter().any(|hint| hint.what.contains(KEY)),
            "ranks={ranks}: {:?}", report.hints);
    }
    Ok(())
}

#[test]
fn qwen_flashnext_shared_link_covers_decode_without_widening_prefill() -> anyhow::Result<()> {
    use cuteafd_core::{memory_layout::DeviceKind, ExpertGeometry, SparkEndpoint, SparkIngress};
    let dir = qwen_snapshot(4);
    let geometry = ExpertGeometry::QWEN4;
    for (decode, waves) in [(64u32, 1u64), (96, 2), (128, 1), (128, 3)] {
        let report = plan(dir.path(), &PlanOptions { decode_rows: Some(decode), layout: Some(layout::LayoutOptions {
            onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)),
            rtx_bytes: vec![32 << 30], pool_tokens: Some(262_144), context_tokens: 262_144,
            concurrency: 32, prefill_rows: 64, prefill_waves: waves, prefill_lanes: waves,
            host_cache_bytes: Some(0), host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            ..Default::default()
        }), ..sparks(1) })?;
        assert!(report.executable(), "{}", render(&report));
        assert_eq!((report.prefill_unit_rows, report.prefill_span_rows), (Some(64), Some(64 * waves)));
        let layout = report.memory_layout.unwrap();
        let device = |kind| layout.devices.iter().find(|d| d.kind == kind).unwrap();
        let worker = device(DeviceKind::Spark);
        let item = |name: &str| worker.items.iter().find(|i| i.group == name).unwrap().bytes;
        let host = report.host_ledger.unwrap();
        let pinned = |name: &str| host.items.iter().find(|i| i.group == name).unwrap().bytes;
        let capacity = if decode == 64 { 64 } else { 128 };
        assert_eq!(report.decode_rows, decode);
        let link = SparkEndpoint { capacity, ring_depth: None,
            ingress: SparkIngress::Fp8K32, partial_reply_bytes: None };
        let rings = link.ring_bytes(geometry, layout::configured_spark_rings()?).unwrap() as u64;
        assert_eq!(item("rdma rings"), rings);
        assert_eq!(pinned("transport/rdma-rings"), rings);
        assert_eq!(item("endpoint response prefixes"), link.response_prefix_bytes().unwrap() as u64);
        assert_eq!(item("expert row indices"), u64::from(capacity) * 4);
        let rows = u64::from(capacity);
        let hidden = u64::from(geometry.hidden);
        assert_eq!(pinned("spark-intake"), waves * rows * hidden * 2);
        assert_eq!(device(DeviceKind::Rtx).items.iter().find(|i| i.group == "Spark intake planes").unwrap().bytes,
            cuteafd_loader_placement::serving_capacity::prefill_return_bytes(waves, rows, 1, hidden));
    }
    Ok(())
}

#[test]
fn qwen_small_card_one_spark_buffers_three_waves_with_one_compute_slot() {
    use cuteafd_core::memory_layout::DeviceKind;
    let dir = qwen_snapshot(4);
    let report = plan(dir.path(), &PlanOptions { layout: Some(layout::LayoutOptions {
        onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)),
        rtx_bytes: vec![32 << 30], pool_tokens: Some(262_144), context_tokens: 262_144,
        host_cache_bytes: Some(0), host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
        ..Default::default()
    }), ..sparks(1) }).unwrap();
    assert!(report.executable(), "{}", render(&report));
    assert_eq!((report.prefill_unit_rows, report.prefill_waves, report.prefill_span_rows),
        (Some(2752), Some(3), Some(8256)));
    let memory = report.memory_layout.unwrap();
    assert_eq!(memory.pool_tokens, 262_144);
    let spark = memory.devices.iter().find(|d| d.kind == DeviceKind::Spark).unwrap();
    // Three buffered waves, one prefill owner: scratch once at m2752 plus the
    // m80 decode owner; only the per-unit route staging scales with waves.
    let owners = spark.items.iter().find(|item| item.group == "execution owners").unwrap();
    let staging = spark.items.iter().find(|item| item.group == "execution staging").unwrap();
    let residual = spark.items.iter().filter(|item| item.group == "expert waves")
        .map(|item| item.bytes).sum::<u64>();
    let geometry = cuteafd_core::ExpertGeometry::QWEN4;
    let row = u64::from(geometry.hidden) + u64::from(geometry.hidden) / 32 + 8 * u64::from(geometry.topk);
    let extent = cuteafd_core::OwnerExtent { owner: cuteafd_core::ExecutionOwner::Prefill,
        capacity: 2752, compiled: 2752, staging_rows: 2752, buffered_units: 3 };
    let prefill_owner = layout::spark_slots::exl3_owner_bytes("qwen4", geometry, extent, Some(640)).unwrap();
    let prefill = prefill_owner.scratch + prefill_owner.io;
    let decode = 51 * (1 << 20) + 64 * row;
    assert_eq!(owners.bytes, prefill + decode - residual.min(prefill));
    assert_eq!(staging.bytes, 64 * 8 * u64::from(geometry.topk) + 3 * prefill_owner.pinned_staging);
    assert!(memory.devices.iter().all(|d| d.free_bytes() >= 0), "{}", memory.render());
}

#[test]
fn memory_constrained_spark_refuses_by_typed_owner_charge_not_waves() {
    use cuteafd_core::memory_layout::DeviceKind;
    let dir = qwen_snapshot(4);
    let plan_at = |spark_bytes: u64, waves: u64| plan(dir.path(), &PlanOptions { layout: Some(layout::LayoutOptions {
        onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)),
        rtx_bytes: vec![32 << 30], pool_tokens: Some(262_144), context_tokens: 262_144, spark_bytes,
        prefill_lanes: waves, prefill_waves: waves,
        host_cache_bytes: Some(0), host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default()
    }), ..sparks(1) }).unwrap();
    let spark = |report: &PlanReport| report.memory_layout.as_ref().unwrap().devices.iter()
        .find(|d| d.kind == DeviceKind::Spark).unwrap().clone();
    let roomy = plan_at(121 << 30, 2);
    assert!(roomy.executable(), "{}", render(&roomy));
    let device = spark(&roomy);
    let owners = device.items.iter().find(|item| item.group == "execution owners").unwrap().bytes;
    let used = device.used_bytes();
    // The device budget adds the host reserve to `spark_bytes`.
    let required = used - (device.capacity_bytes - (121 << 30));
    // A Spark exactly at the requirement admits; one byte less is refused,
    // naming the shortfall, before any worker allocates.
    assert!(plan_at(required, 2).executable());
    let tight = plan_at(required - 1, 2);
    assert!(!tight.executable());
    assert!(tight.hints.iter().any(|hint| hint.what.starts_with("spark0") && hint.what.contains("shortfall 1 bytes")),
        "{:?}", tight.hints);
    let placement = roomy.solver_placement.as_ref().unwrap();
    // The shared Recipe runs one solve, so there is no legacy no-onboard
    // counterfactual to report (same as GLM 5.3 and Mistral Large 4).
    assert_eq!(placement.max_pool_tokens_no_onboard, None);
    let json = serde_json::to_value(&roomy).unwrap();
    assert!(json.get("max_pool_tokens_no_onboard").is_none());
    assert_eq!(json["onboard_layers"], placement.onboard_layers);
    let text = render(&roomy);
    assert!(text.contains(&format!("{} tokens admitted with {} RTX expert layers", roomy.memory_layout.as_ref().unwrap().pool_tokens, placement.onboard_layers)));
    assert!(!text.contains("max_pool_tokens_no_onboard") && !text.contains("null tokens"));
    // One wave fits the same budget: the k units divide the reserve and never
    // add a second prefill scratch; multi-wave noncompact layouts add only the
    // shared merged-wave segments arena and staged plane once.
    let one = spark(&plan_at(121 << 30, 1));
    let one_extent = cuteafd_core::OwnerExtent { owner: cuteafd_core::ExecutionOwner::Prefill,
        capacity: 4096, compiled: 4096, staging_rows: 4096, buffered_units: 1 };
    let two_extent = cuteafd_core::OwnerExtent { buffered_units: 2, ..one_extent };
    let one_owner = layout::spark_slots::exl3_owner_bytes("qwen4", cuteafd_core::ExpertGeometry::QWEN4, one_extent, Some(640)).unwrap();
    let two_owner = layout::spark_slots::exl3_owner_bytes("qwen4", cuteafd_core::ExpertGeometry::QWEN4, two_extent, Some(640)).unwrap();
    let wave_delta = (two_owner.scratch + two_owner.io) - (one_owner.scratch + one_owner.io);
    assert_eq!(one.items.iter().find(|item| item.group == "execution owners").unwrap().bytes + wave_delta, owners);
    assert!(one.used_bytes() < used);
}

#[test]
fn qwen_spark_layout_keeps_only_native_mtp_experts_on_coordinator() {
    use cuteafd_core::memory_layout::Category;
    let (mut tensors, _) = qwen4_exl3(1, 4);
    let draft: Vec<Tensor> = tensors.iter().map(|(name, dtype, shape)|
        (name.replace("model.language_model.layers.0", "mtp.layers.0"), *dtype, shape.clone())).collect();
    tensors.extend(draft);
    let mut config = qwen4_config(1);
    config["text_config"]["mtp_num_hidden_layers"] = json!(1);
    tensors.extend(qwen4_coordinator(&config, true));
    let dir = snapshot(config, &tensors);
    let manifest = write_qwen4_exl3_capacities(dir.path(), "45");
    let mut options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
        onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)),
        rtx_bytes: vec![32 << 30], pool_tokens: Some(32768), native_mtp_layers: 1,
        workspace_manifest: Some(manifest), ..Default::default()
    }), ..sparks(1) };
    let with_mtp = plan(dir.path(), &options).unwrap().memory_layout.unwrap();
    let lead = &with_mtp.devices[0];
    assert!(lead.items.iter().any(|i| i.group == "weight arena" && i.category == Category::Experts && i.bytes > 0), "{}", with_mtp.render());
    assert!(lead.items.iter().any(|i| i.group.starts_with("MTP EXL3")));
    options.layout.as_mut().unwrap().native_mtp_layers = 0;
    let without_mtp = plan(dir.path(), &options).unwrap().memory_layout.unwrap();
    assert!(!without_mtp.devices[0].items.iter().any(|i| i.group == "weight arena" && i.category == Category::Experts));
    assert!(lead.by_category()[&Category::Kv] > without_mtp.devices[0].by_category()[&Category::Kv]);
    assert_eq!(with_mtp.devices[1].by_category()[&Category::Experts],
        without_mtp.devices[1].by_category()[&Category::Experts]);
}

#[test]
fn split_off_local_qwen_memory_layout_charges_experts_to_the_lead_gpu() {
    use cuteafd_core::memory_layout::Category;
    let dir = qwen_snapshot(4);
    let report = plan(dir.path(), &PlanOptions {
        layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 96 << 30], head_split: false, pool_tokens: Some(32768), ..Default::default()
        }),
        ..sparks(0)
    }).unwrap();
    let layout = report.memory_layout.as_ref().unwrap();
    assert!(layout.devices[0].by_category()[&Category::Experts] >
        component(&report, Component::RoutedExpert).bytes);
    assert!(!layout.devices[1].by_category().contains_key(&Category::Experts));
    assert!(layout.devices[1].items.is_empty());
    assert_eq!(layout.devices[1].kv_tokens, 0);
    assert!(!layout.notes.iter().any(|n| n.contains("only one coordinator")));
    let one = plan(dir.path(), &PlanOptions {
        layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), pool_tokens: Some(32768), ..Default::default() }),
        ..sparks(0)
    }).unwrap();
    assert_eq!(layout.devices[0].by_category(), one.memory_layout.as_ref().unwrap().devices[0].by_category());
}

#[test]
fn media_off_is_disabled_and_saves_checkpoint_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let config = mimo_flash_config();
    let mut tensors = mimo_flash_tensors();
    tensors.push(("visual.patch_embed.proj.weight".into(), "BF16".into(), vec![1280, 3, 2, 16, 16]));
    write_snapshot(dir.path(), &config, &tensors, None);
    let report = plan(dir.path(), &PlanOptions { vision: MediaMode::Off, ..Default::default() }).unwrap();
    let vision = report.components.iter().find(|c| c.component == Component::Vision).unwrap();
    assert_eq!(vision.status, Status::Disabled);
    assert_eq!(vision.bytes, 0);
    assert!(report.disabled_media_bytes > 0);
}

#[test]
fn v41_encoder_preserves_experts_and_falls_back_at_runtime_budget() {
    use cuteafd_loader_plan::plan::encoder::EncoderKind;
    use cuteafd_core::memory_layout::{Category, DeviceKind};
    let dir = strict_v41_snapshot(false);
    let options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
        rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)), context_tokens: 32768, pool_tokens: Some(32768),
        prefill_rows: 256, workspace_manifest: v41_workspace(dir.path()),
        spark_allocation_budget_bytes: Some(100 << 30), ..Default::default()
    }), ..Default::default() };
    let auto = plan(dir.path(), &options).unwrap();
    assert_eq!(auto.encoder.as_ref().unwrap().kind, EncoderKind::Spark { rank: 0 });
    assert_eq!(auto.encoder.as_ref().unwrap().scratch,
        617_439_296 + cuteafd_loader_plan::plan::encoder::V41_SPARK_CUDA_OVERHEAD_BYTES);
    let local = plan(dir.path(), &PlanOptions { vision: MediaMode::Rtx(Some(0)), ..options.clone() }).unwrap();
    let off = plan(dir.path(), &PlanOptions { vision: MediaMode::Off, ..options.clone() }).unwrap();
    assert_eq!(local.encoder.as_ref().unwrap().scratch, 617_439_296);
    let experts = |report: &PlanReport| report.memory_layout.as_ref().unwrap().devices.iter()
        .filter(|d| d.kind == DeviceKind::Spark).map(|d| d.items.iter()
        .filter(|i| i.category == Category::Experts).map(|i| i.bytes).sum::<u64>()).collect::<Vec<_>>();
    assert_eq!(experts(&auto), experts(&off));
    assert_eq!(experts(&local), experts(&off));
    let mut limited = options;
    limited.layout.as_mut().unwrap().spark_allocation_budget_bytes = Some(1);
    let fallback = plan(dir.path(), &limited).unwrap();
    assert_eq!(fallback.encoder.as_ref().unwrap().kind, EncoderKind::Rtx { gpu: 0 });
    assert_eq!(experts(&fallback), experts(&off));
    assert_ne!(auto.encoder_plan_hash, local.encoder_plan_hash);
    assert_ne!(auto.encoder_plan_hash, off.encoder_plan_hash);
}

#[test]
fn encoder_plan_g9_charges_before_pool_and_hashes_off() {
    use cuteafd_loader_plan::plan::encoder::EncoderKind;
    let mut cfg = mimo_flash_config();
    cfg["vision_config"] = json!({"depth":28});
    let mut tensors = mimo_flash_tensors();
    tensors.push(t("visual.patch_embed.proj.weight", "BF16", &[1280,3,2,16,16]));
    let dir = snapshot_tp(cfg, &tensors, Some(1));
    let options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], target_pool_tokens: Some(32_768), pool_tokens: Some(32_768), ..Default::default() }), ..Default::default() };
    let spark = plan(dir.path(), &options).unwrap();
    assert!(matches!(spark.encoder.as_ref().unwrap().kind, EncoderKind::Spark { .. }));
    let local = plan(dir.path(), &PlanOptions { vision: MediaMode::Rtx(Some(0)), ..options.clone() }).unwrap();
    assert_eq!(local.encoder.as_ref().unwrap().kind, EncoderKind::Rtx { gpu:0 });
    let memory = local.memory_layout.as_ref().unwrap();
    let tower = memory.devices[0].items.iter().position(|i| i.group == cuteafd_loader_placement::media::still_tower::vision_weight_arena_label()).unwrap();
    let pool = memory.devices[0].items.iter().position(|i| i.group == "records").unwrap();
    assert!(tower < pool, "{:?}", memory.devices[0].items);
    let off = plan(dir.path(), &PlanOptions { vision: MediaMode::Off, ..options }).unwrap();
    assert_eq!(off.encoder.as_ref().unwrap().admitted_bytes(),0);
    assert_eq!(off.components.iter().find(|c| c.component == Component::Vision).unwrap().bytes,0);
    assert_ne!(spark.encoder_plan_hash,off.encoder_plan_hash);
    assert_ne!(spark.encoder_plan_hash,local.encoder_plan_hash);
    assert!(off.memory_layout.unwrap().devices.iter().flat_map(|d| &d.items).all(|i| !i.group.starts_with("vision")));
}

#[test]
fn glm_flash_vision_plan_matches_resident_admission_and_mimo_shape() {
    use cuteafd_loader_plan::plan::encoder::EncoderKind;
    let mut cfg = glm5_flash_config(2);
    cfg["vision_config"] = json!({"depth":24,"hidden_size":1024,"intermediate_size":4096,
        "num_heads":16,"out_hidden_size":4096,"patch_size":14,"temporal_patch_size":2,
        "spatial_merge_size":2,"projection_intermediate_size":10240,"in_channels":3,
        "attention_bias":true,"hidden_act":"silu","rms_norm_eps":1e-5,"swiglu_limit":10.0});
    let mut tensors = glm5_flash_tensors(&cfg);
    tensors.extend(glm5_flash_vision_tensors());
    let tower_only = snapshot_tp(cfg.clone(), &glm5_flash_vision_tensors(), Some(4));
    let refused = plan(tower_only.path(), &sparks(4)).unwrap();
    assert!(!refused.executable());
    assert!(refused.solver_placement.is_none() && refused.phase_ledger.is_none());
    let unadmitted = refused.encoder.as_ref().expect("tower discovery survives backbone refusal");
    assert_eq!(unadmitted.kind, EncoderKind::Off);
    assert_eq!(unadmitted.weights, 1_128_026_176);
    assert_eq!(unadmitted.admitted_bytes(), 0);
    assert!(unadmitted.reason.contains("encoder not admitted:"));
    let dir = snapshot_tp(cfg.clone(), &tensors, Some(4));
    let manifest = write_glm5_flash_workspaces(dir.path());
    let base = PlanOptions { attention_placement: Some(AttentionPlacement::Heads),
        layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            workspace_manifest: Some(manifest), drafter_bytes: 256 << 20,
            context_tokens: 32768, pool_tokens: Some(32768), ..Default::default() }),
        ..Default::default() };
    for (gpus, gib, ranks) in [(1, 96, 4), (2, 96, 4), (1, 32, 4), (1, 96, 0)] {
        let options = PlanOptions { layout: Some(layout::LayoutOptions { rtx_bytes: vec![gib << 30; gpus],
            onboard: (ranks > 0).then_some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)),
            ..base.layout.clone().unwrap()
        }), placement: ExpertPlacement::from_spark_ranks(ranks), ..base.clone() };
        let report = plan(dir.path(), &options).unwrap();
        let encoder = report.encoder.as_ref().unwrap();
        assert_eq!(encoder.weights, 1_128_026_176);
        assert_eq!(encoder.admitted_bytes(), 1_919_933_760, "{gpus} GPUs: {}", render(&report));
        let selected_sparks = report.memory_layout.as_ref().unwrap().devices.iter()
            .filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Spark).count();
        assert_eq!(selected_sparks, ranks);
        assert_eq!(encoder.kind, if ranks > 0 { EncoderKind::Spark { rank: 0 } }
            else { EncoderKind::Rtx { gpu: gpus - 1 } });
        let vision = report.components.iter().find(|c| c.component == Component::Vision).unwrap();
        assert_eq!(vision.status, Status::Ready);
        assert_eq!(vision.rejected, 0);
        assert_eq!(vision.bytes, 1_127_254_016);
        assert_eq!(vision.formats.keys().collect::<Vec<_>>(), vec!["bf16"]);
        let off = plan(dir.path(), &PlanOptions { vision: MediaMode::Off, ..options }).unwrap();
        assert_eq!(off.encoder.unwrap().admitted_bytes(), 0);
        assert_eq!(off.components.iter().find(|c| c.component == Component::Vision).unwrap().bytes, 0);
    }
    let mut bad = cfg.clone(); bad["vision_config"]["num_heads"] = json!(8);
    let invalid = snapshot_tp(bad, &tensors, Some(4));
    let report = plan(invalid.path(), &PlanOptions { placement: ExpertPlacement::from_spark_ranks(4), ..base.clone() }).unwrap();
    assert_ne!(report.components.iter().find(|c| c.component == Component::Vision).unwrap().status, Status::Ready);
    assert_eq!(report.encoder.as_ref().unwrap().admitted_bytes(), 0);
    assert!(!report.placement_supported);
    let mut missing = tensors.clone(); missing.pop();
    let incomplete = snapshot_tp(cfg.clone(), &missing, Some(4));
    let report = plan(incomplete.path(), &PlanOptions { placement: ExpertPlacement::from_spark_ranks(4), ..base.clone() }).unwrap();
    assert_ne!(report.components.iter().find(|c| c.component == Component::Vision).unwrap().status, Status::Ready);
    let mut wrong_dtype = tensors.clone(); wrong_dtype.iter_mut().find(|(name, ..)| name.starts_with("model.visual.")).unwrap().1 = "F16";
    let mut extra_tensor = tensors.clone();
    extra_tensor.push(t("model.visual.unrecognized.weight", "BF16", &[1024]));
    for unsupported in [wrong_dtype, extra_tensor] {
        let invalid = snapshot_tp(cfg.clone(), &unsupported, Some(4));
        let report = plan(invalid.path(), &PlanOptions { placement: ExpertPlacement::from_spark_ranks(4), ..base.clone() }).unwrap();
        assert_ne!(component(&report, Component::Vision).status, Status::Ready);
        assert_eq!(report.encoder.as_ref().unwrap().admitted_bytes(), 0);
    }
    let mut mimo_config = mimo_flash_mopd_config();
    mimo_config["vision_config"] = json!({"depth":28,"hidden_size":1280,"intermediate_size":4608,
        "num_heads":32,"num_key_value_heads":8,"out_hidden_size":4096,"patch_size":16,
        "temporal_patch_size":2,"spatial_merge_size":2,"hidden_act":"silu"});
    let mut mimo_tensors = mimo_flash_mopd_tensors();
    mimo_tensors.push(t("visual.patch_embed.proj.weight", "BF16", &[1280,3,2,16,16]));
    let mimo = snapshot(mimo_config, &mimo_tensors);
    let report = plan(mimo.path(), &sparks(4)).unwrap();
    let glm = plan(dir.path(), &PlanOptions { placement: ExpertPlacement::Local, ..base.clone() }).unwrap();
    let component = |report: &super::PlanReport| serde_json::to_value(report.components.iter()
        .find(|c| c.component == Component::Vision).unwrap()).unwrap().as_object().unwrap().keys().cloned().collect::<Vec<_>>();
    // Both families expose the same component/encoder schema, not a GLM-only side channel.
    assert_eq!(component(&glm), component(&report));
    let mimo_vision = report.components.iter().find(|c| c.component == Component::Vision).unwrap();
    assert_eq!(mimo_vision.status, Status::Ready);
    assert_eq!(mimo_vision.formats.keys().collect::<Vec<_>>(), vec!["bf16"]);
    let encoder_keys = |report: &super::PlanReport| serde_json::to_value(report.encoder.as_ref().unwrap())
        .unwrap().as_object().unwrap().keys().cloned().collect::<Vec<_>>();
    assert_eq!(encoder_keys(&glm), encoder_keys(&report));
    assert_eq!(glm.encoder.as_ref().unwrap().kind, EncoderKind::Rtx { gpu: 0 });
    assert_eq!(report.encoder.as_ref().unwrap().kind, EncoderKind::Spark { rank: 0 });
    let rendered = cuteafd_loader_plan::plan::render(&glm);
    assert!(rendered.contains("Rtx { gpu: 0 }") && rendered.contains("1128026176"));
    assert!(!rendered.contains("MiMo key-0"));
}

#[test]
fn mimo_local_media_weights_share_the_native_cap_without_charging_scratch() {
    use cuteafd_loader_plan::plan::encoder::EncoderKind;
    use cuteafd_loader_placement::placement::OnboardSetting;
    let mut config = mimo_flash_mopd_config();
    config["vision_config"] = json!({"depth":28,"hidden_size":1280,"intermediate_size":4608,
        "num_heads":32,"num_key_value_heads":8,"out_hidden_size":4096,"patch_size":16,
        "temporal_patch_size":2,"spatial_merge_size":2,"hidden_act":"silu"});
    let mut tensors = mimo_flash_mopd_tensors();
    tensors.push(t("visual.patch_embed.proj.weight", "BF16", &[1280,3,2,16,16]));
    let dir = snapshot_tp(config, &tensors, Some(4));
    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    let cfg = MimoV2Config::from_hf(&checkpoint.config).unwrap();
    let owners = cuteafd_loader_mimo_v2::families::mimo_v2::resident::MimoResidentLayout::new(&checkpoint, &cfg,
        &cuteafd_loader_mimo_v2::families::mimo_v2::resident::MimoResidentOptions {
            layers: cfg.layers, coordinator_ranks: 1, checkpoint_tp: 4, native_mtp_layers: 0,
            gpu_embedding: true, head_format: cuteafd_loader_mimo_v2::families::mimo_v2::projection::MimoProjectionRepresentation::Bf16,
            output_formats: (0..cfg.layers).map(|layer| (format!("model.layers.{layer}.self_attn.o_proj.weight"),
                cuteafd_loader_mimo_v2::families::mimo_v2::projection::MimoProjectionRepresentation::Bf16)).collect(),
        }).unwrap();
    let target = owners.ranks[0].iter().map(|owner| owner.bytes).sum::<u64>();
    let options = PlanOptions { vision: MediaMode::Rtx(Some(0)),
        layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            pool_tokens: Some(32768), context_tokens: 32768, concurrency: 4,
            onboard: Some(OnboardSetting::Layers(0)), ..Default::default() }), ..sparks(4) };
    let roomy = plan(dir.path(), &options).unwrap();
    assert!(roomy.executable(), "{}", render(&roomy));
    let encoder = roomy.encoder.as_ref().unwrap();
    assert_eq!(encoder.kind, EncoderKind::Rtx { gpu: 0 });
    assert!(encoder.weights > 0 && encoder.scratch > 0);
    let required = target + encoder.weights;
    let exact = PlanOptions { coordinator_budget_bytes: required, ..options.clone() };
    let admitted = plan(dir.path(), &exact).unwrap();
    assert!(admitted.executable(), "{}", render(&admitted));
    assert_eq!(admitted.memory_layout.as_ref().unwrap().pool_tokens, 32768);
    assert_eq!(admitted.solver_placement.as_ref().unwrap().onboard_layers, 0);
    assert_eq!(admitted.encoder, roomy.encoder);
    let refused = plan(dir.path(), &PlanOptions { coordinator_budget_bytes: required - 1,
        ..options.clone() }).unwrap();
    let refusal = format!("rtx0 resident weights need {required} bytes, over the {} byte weight budget", required - 1);
    assert!(!refused.executable() && refused.hints.iter().any(|h| h.what.contains(&refusal)),
        "{}", render(&refused));
    // A remote tower still owns physical worker storage, but no RTX weights.
    for vision in [MediaMode::Off, MediaMode::Spark(None)] {
        let remote = plan(dir.path(), &PlanOptions { vision, coordinator_budget_bytes: target,
            ..options.clone() }).unwrap();
        assert!(remote.executable(), "{}", render(&remote));
        assert!(!matches!(remote.encoder.as_ref().unwrap().kind, EncoderKind::Rtx { .. }));
        assert_eq!(remote.memory_layout.as_ref().unwrap().pool_tokens, 32768);
    }
}

#[test]
fn qwen_native_resident_admission_includes_padding_not_source_inventory() {
    let dir = qwen_snapshot(4);
    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    let cfg = cuteafd_loader_qwen4::families::qwen4::Qwen4Config::from_hf(&checkpoint.config).unwrap();
    let required = cuteafd_loader_qwen4::placement::families::qwen4::single_owner_weights(&checkpoint, &cfg, cfg.layers, false,
        layout::LayoutOptions::default().qwen_representation, false).unwrap()
        .checked_add(cuteafd_loader_qwen4::placement::families::qwen4::single_expert_weights(
            &crate::read_expert_catalog(dir.path()).unwrap(), cfg.layers, true, false).unwrap()).unwrap().0;
    let options = PlanOptions { coordinator_budget_bytes: required, ..sparks(0) };
    let report = plan(dir.path(), &options).unwrap();
    let source = report.components.iter().filter(|c| matches!(c.owner, Owner::Rtx | Owner::SparkSliced))
        .map(|c| c.bytes).sum::<u64>();
    // Source inventory over the fixture's complete coordinator headers.
    assert_eq!(source, 1_436_704_192);
    // The TP1 target arena's backing B (target 168,080,128 + BF16 head 327,680 +
    // device embedding 327,680, inter-view padding 0 at these shapes) plus the
    // native expert arenas (1,279,262,720): `layout.bytes()`, not a payload sum.
    let arena = cuteafd_loader_qwen4::families::qwen4::weight_layout::single_arena_bytes(&checkpoint, &cfg, cfg.layers, false,
        layout::LayoutOptions::default().qwen_representation,
        cuteafd_loader_qwen4::families::qwen4::weight_layout::embedding_table_bytes(&checkpoint).unwrap()).unwrap();
    assert_eq!(arena, 168_735_488);
    assert_eq!(required, 1_447_998_208);
    assert_eq!(required - arena, 1_279_262_720);
    assert!(report.executable(), "{}", render(&report));
    // Expert arena padding makes the resident backing larger than the source inventory.
    // A budget that fits the source inventory must still refuse native owners.
    for limit in [source, required - 1] {
        let refused = plan(dir.path(), &PlanOptions { coordinator_budget_bytes: limit, ..options.clone() }).unwrap();
        let refusal = format!("rtx0 resident weights need {required} bytes, over the {limit} byte weight budget");
        assert!(!refused.fits && !refused.executable()
            && refused.hints.iter().any(|h| h.what.contains(&refusal)), "{}", render(&refused));
    }
}

/// A Spark-hosted MiMo tower is admitted against what each worker holds after
/// its selected rank I/O (rings, intake, exchange, row indices), and the final
/// layout keeps every Spark's allocations inside --spark-budget-gib.
#[test]
fn mimo_spark_tower_sees_rank_io_under_a_tight_spark_budget() {
    use cuteafd_loader_plan::plan::encoder::EncoderKind;
    use cuteafd_core::memory_layout::{Category, DeviceKind};
    let mut config = mimo_flash_mopd_config();
    config["vision_config"] = json!({"depth":28,"hidden_size":1280,"intermediate_size":4608,
        "num_heads":32,"num_key_value_heads":8,"out_hidden_size":4096,"patch_size":16,
        "temporal_patch_size":2,"spatial_merge_size":2,"hidden_act":"silu"});
    let mut tensors = mimo_flash_mopd_tensors();
    tensors.push(t("visual.patch_embed.proj.weight", "BF16", &[1280,3,2,16,16]));
    let dir = snapshot_tp(config, &tensors, Some(4));
    let options = |budget: u64| PlanOptions { vision: cuteafd_loader_plan::plan::MediaMode::Spark(None), spark_budget_bytes: Some(budget),
        layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), pool_tokens: Some(32768),
            context_tokens: 32768, concurrency: 4,
            spark_allocation_budget_bytes: Some(budget),
            onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)), ..Default::default() }), ..sparks(4) };
    let roomy = plan(dir.path(), &options(100 << 30)).unwrap();
    assert!(roomy.executable(), "{}", render(&roomy));
    let EncoderKind::Spark { rank } = roomy.encoder.as_ref().unwrap().kind else { panic!("{}", render(&roomy)) };
    let memory = roomy.memory_layout.as_ref().unwrap();
    let host = memory.devices.iter().find(|d| d.kind == DeviceKind::Spark && d.index as usize == rank).unwrap();
    let sum = |groups: &[&str]| host.items.iter().filter(|i| groups.contains(&i.group.as_str())).map(|i| i.bytes).sum::<u64>();
    let io = sum(&["expert waves", "expert intake", "host expert exchange", "expert row indices", "rdma rings"]);
    let tower = sum(&[cuteafd_loader_placement::media::still_tower::vision_weight_arena_label(), "vision scratch"]);
    assert!(io > 0 && tower > 0, "{}", memory.render());
    let allocated: u64 = host.items.iter().filter(|i| i.category != Category::Reserved).map(|i| i.bytes).sum();
    // Room for the tower and its 1 GiB guard only if the rank I/O were invisible.
    // Room for the tower and its 1 GiB guard only if half the rank I/O were invisible:
    // refused, short by exactly that half.
    let tight = allocated - io / 2 + (1 << 30);
    let report = plan(dir.path(), &options(tight)).unwrap();
    let encoder = report.encoder.as_ref().unwrap();
    assert_eq!(encoder.kind, EncoderKind::Off, "{}", render(&report));
    assert_eq!(encoder.shortfall, io / 2, "{}", render(&report));
    assert!(!report.executable());
    // With the whole I/O budgeted the same rank hosts it, and every Spark stays in budget.
    let report = plan(dir.path(), &options(allocated + (1 << 30))).unwrap();
    assert_eq!(report.encoder.as_ref().unwrap().kind, EncoderKind::Spark { rank }, "{}", render(&report));
    assert!(report.executable(), "{}", render(&report));
}

/// Explicit VISION=spark on a GLM Flash layout whose routed experts never
/// open a Spark worker. The launcher attaches the encoder to an expert rank,
/// so the planner refuses instead of inventing a vision-only worker.
#[test]
fn glm5_flash_auto_vision_preserves_pool_floor_but_explicit_rtx_is_strict() {
    use cuteafd_loader_plan::plan::encoder::EncoderKind;
    let mut cfg = glm5_flash_config(16);
    cfg["text_config"]["n_routed_experts"] = json!(8);
    cfg["vision_config"] = json!({"depth":24,"hidden_size":1024,"intermediate_size":4096,
        "num_heads":16,"out_hidden_size":4096,"patch_size":14,"temporal_patch_size":2,
        "spatial_merge_size":2,"projection_intermediate_size":10240,"in_channels":3,
        "attention_bias":true,"hidden_act":"silu","rms_norm_eps":1e-5,"swiglu_limit":10.0});
    let mut tensors = glm5_flash_tensors(&cfg);
    tensors.extend(cuteafd_loader_glm5_flash::plan::families::glm5_flash::glm_flash_vision_tensors().into_iter()
        .map(|(name, shape)| t(format!("model.visual.{name}"), "BF16", &shape)));
    let dir = snapshot(cfg, &tensors);
    let share = dir.path().join("share");
    let package = dir.path().join("lib/fp8/fp8-glmf");
    std::fs::create_dir_all(&share).unwrap();
    std::fs::create_dir_all(&package).unwrap();
    std::fs::write(package.join("manifest.json"), json!({"layouts":{"tp1":{
        "abi_version":7,"projection":"bf16","activation":"silu_bf16_product","swiglu_limit":0.0,"swiglu_alpha":1.0,"swiglu_beta":0.0,"weights":"fp8","capacities":[{"capacity":4096,"scratch_bytes":12345}]}}}).to_string()).unwrap();
    let programs: Vec<_> = ["mhc_post_pre", "kda", "kda_w8", "mla_producer", "o", "ffn_i2048",
        "ffn_i12288", "index_producer"].into_iter().flat_map(|name|
            ["m64", "m4096"].map(move |cap| format!("glmf_{name}_{cap}")))
        .chain(["glmf_mhc_pre", "glmf_sparse_mla_decode_m64", "glmf_sparse_mla_prefill_m4096",
            "glmf_index_topk_decode_m64", "glmf_index_topk_prefill_m4096"].map(str::to_string))
        .map(|name| json!({"name":name,"scratch_bytes_at_capacity":{"scratch":4096}})).collect();
    let manifest = share.join("PROGRAMS.json");
    std::fs::write(&manifest, json!({"capacities":{"max_context":262144},"programs":programs}).to_string()).unwrap();
    let options = PlanOptions { vision: MediaMode::Off,
        layout: Some(layout::LayoutOptions { rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], context_tokens: 262144,
            workspace_manifest: Some(manifest),
            pool_tokens: Some(262144), host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default() }),
        ..sparks(0) };
    let reference = plan(dir.path(), &options).unwrap();
    assert!(reference.fits, "{}", render(&reference));
    let gpu = &reference.memory_layout.as_ref().unwrap().devices[0];
    let required: u64 = gpu.items.iter().map(|item| item.bytes).sum();
    let mut constrained = options.clone();
    let layout = constrained.layout.as_mut().unwrap();
    layout.rtx_bytes = vec![required + cuteafd_loader_placement::placement::reserve::gpu("glm5_flash") + (256 << 20)];
    layout.pool_tokens = None;
    let off = plan(dir.path(), &constrained).unwrap();
    assert!(off.fits, "{}", render(&off));
    let auto = plan(dir.path(), &PlanOptions { vision: MediaMode::Auto, ..constrained.clone() }).unwrap();
    assert!(auto.fits && auto.placement_supported, "{}", render(&auto));
    assert_eq!(auto.vision, MediaMode::Auto);
    assert_eq!(auto.encoder.as_ref().unwrap().kind, EncoderKind::Off);
    assert!(auto.encoder.as_ref().unwrap().reason.contains("KV pool floor"), "{}", render(&auto));
    assert_eq!(auto.memory_layout.as_ref().unwrap().pool_tokens, off.memory_layout.as_ref().unwrap().pool_tokens);
    assert!(auto.memory_layout.as_ref().unwrap().devices.iter().flat_map(|device| &device.items)
        .all(|item| !item.group.starts_with("vision ")));
    let strict = plan(dir.path(), &PlanOptions { vision: MediaMode::Rtx(None), ..constrained }).unwrap();
    assert!(!strict.fits && !strict.placement_supported, "{}", render(&strict));
    assert!(strict.hints.iter().any(|hint| hint.what.contains("pool-first placement")), "{:?}", strict.hints);
}

#[test]
fn glm_flash_all_onboarded_preserves_tower_only_spark() {
    use cuteafd_loader_plan::plan::encoder::EncoderKind;
    let mut cfg = glm5_flash_config(2);
    cfg["vision_config"] = json!({"depth":24,"hidden_size":1024,"intermediate_size":4096,
        "num_heads":16,"out_hidden_size":4096,"patch_size":14,"temporal_patch_size":2,
        "spatial_merge_size":2,"projection_intermediate_size":10240,"in_channels":3,
        "attention_bias":true,"hidden_act":"silu","rms_norm_eps":1e-5,"swiglu_limit":10.0});
    let mut tensors = glm5_flash_tensors(&cfg);
    tensors.extend(glm5_flash_vision_tensors());
    let dir = snapshot_tp(cfg, &tensors, Some(4));
    let base = PlanOptions { attention_placement: Some(AttentionPlacement::Heads), layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
        rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2], pool_tokens: Some(32768),
        workspace_manifest: Some(write_glm5_flash_workspaces(dir.path())),
        drafter_bytes: 256 << 20, context_tokens: 32768,
        onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(1)), ..Default::default()
    }), ..sparks(4) };
    for rank in [0, 2] {
        let report = plan(dir.path(), &PlanOptions { vision: MediaMode::Spark(Some(rank)), ..base.clone() }).unwrap();
        assert!(report.executable(), "{}", render(&report));
        let placement = report.solver_placement.as_ref().unwrap();
        assert!(placement.layers.iter().all(|layer| layer.experts != cuteafd_loader_placement::placement::ExpertHome::Spark));
        let encoder = report.encoder.as_ref().unwrap();
        assert_eq!(encoder.kind, EncoderKind::Spark { rank });
        let device = report.memory_layout.as_ref().unwrap().devices.iter().find(|device|
            device.kind == cuteafd_core::memory_layout::DeviceKind::Spark && device.index as usize == rank).unwrap();
        assert_eq!(device.items.iter().filter(|item| item.group.starts_with("vision")).map(|item| item.bytes).sum::<u64>(),
            encoder.admitted_bytes());
        let options = cuteafd_loader_plan::plan::deployment::DeploymentOptions { rtx_gpus: 2, ..Default::default() };
        let deployment = cuteafd_loader_plan::plan::deployment::DeploymentSpec::from_report(&report, &options).unwrap();
        assert_eq!(deployment.spark_expert_world, 0);
        assert_eq!(deployment.spark_roles.iter().map(|role| role.rank).collect::<Vec<_>>(), vec![rank]);
        assert!(!deployment.spark_roles[0].experts && deployment.peers.is_empty());
        assert_eq!(deployment.spark_roles[0].encoder.as_ref(), Some(encoder));
    }
    let mut missing_remote = base.clone();
    missing_remote.placement = ExpertPlacement::Sparks { ranks: 1 };
    missing_remote.vision = MediaMode::Spark(Some(0));
    missing_remote.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Auto);
    let report = plan(dir.path(), &missing_remote).unwrap();
    assert!(!report.experts.as_ref().unwrap().spark_worlds.contains(&1));
    assert!(report.executable(), "{}", render(&report));
    assert_eq!(report.onboard_layers, Some(1));
    assert_eq!(report.prefill_waves, Some(1));
    let deployment_options = cuteafd_loader_plan::plan::deployment::DeploymentOptions { rtx_gpus: 2, ..Default::default() };
    let deployment = cuteafd_loader_plan::plan::deployment::DeploymentSpec::from_report(&report, &deployment_options).unwrap();
    assert_eq!((deployment.spark_ranks, deployment.spark_expert_world), (1, 0));
    missing_remote.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
    let refused = plan(dir.path(), &missing_remote).unwrap();
    assert!(!refused.executable());
    assert!(refused.hints.iter().any(|hint| hint.what.contains("pool-first placement")));
    let idle = plan(dir.path(), &PlanOptions { vision: MediaMode::Off, ..base }).unwrap();
    assert!(idle.executable(), "{}", render(&idle));
    let options = cuteafd_loader_plan::plan::deployment::DeploymentOptions { rtx_gpus: 2, ..Default::default() };
    let deployment = cuteafd_loader_plan::plan::deployment::DeploymentSpec::from_report(&idle, &options).unwrap();
    assert_eq!((deployment.spark_ranks, deployment.spark_expert_world), (0, 0));
    assert!(deployment.spark_roles.is_empty() && deployment.roles.is_empty() && deployment.peers.is_empty());
}

#[test]
fn explicit_encoder_failure_and_small_pool_admission() {
    use cuteafd_loader_plan::plan::encoder::EncoderKind;
    let mut cfg = mimo_flash_config();
    cfg["vision_config"] = json!({"depth":28});
    let mut tensors = mimo_flash_tensors();
    tensors.push(t("visual.patch_embed.proj.weight", "BF16", &[1280,3,2,16,16]));
    let dir = snapshot_tp(cfg, &tensors, Some(1));
    let options = PlanOptions { vision: MediaMode::Rtx(Some(0)), layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
        rtx_bytes: vec![32<<30], context_tokens: 32768, pool_tokens: Some(32768), ..Default::default()
    }), ..Default::default() };
    let local = plan(dir.path(), &options).unwrap();
    assert_eq!(local.encoder.as_ref().unwrap().kind, EncoderKind::Rtx { gpu:0 });
    for vision in [MediaMode::Rtx(Some(8)), MediaMode::Spark(Some(8))] {
        let invalid = plan(dir.path(), &PlanOptions { vision, ..options.clone() }).unwrap();
        assert!(!invalid.placement_supported);
        assert!(!invalid.executable());
        assert_ne!(invalid.components.iter().find(|c| c.component == Component::Vision).unwrap().status, Status::Disabled);
    }
}

#[test]
fn qwen_image_cap_is_visible_and_auto_preserves_zero_spark_kv() {
    use cuteafd_loader_plan::plan::encoder::EncoderKind;
    let mut cfg = qwen4_config(1);
    cfg["vision_config"] = json!({"depth":27,"hidden_size":1152,"intermediate_size":4304,
        "num_heads":16,"num_position_embeddings":2304,"out_hidden_size":2560,
        "patch_size":16,"temporal_patch_size":2,"spatial_merge_size":2,
        "hidden_act":"gelu_pytorch_tanh","deepstack_visual_indexes":[]});
    let (mut tensors, manifest) = qwen4_exl3(1, 4);
    tensors.extend(qwen4_coordinator(&cfg, false));
    tensors.extend([t("model.visual.patch_embed.proj.weight", "BF16", &[1152,3,2,16,16]),
        t("model.visual.patch_embed.proj.bias", "BF16", &[1152]),
        t("model.visual.blocks.0.norm1.weight", "BF16", &[1152]),
        t("model.visual.blocks.0.norm1.bias", "BF16", &[1152])]);
    let dir = snapshot(cfg.clone(), &tensors);
    write_quantize_config(dir.path(), &manifest);
    let options = PlanOptions { placement: ExpertPlacement::Local, layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
        rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], pool_tokens: Some(32768), target_pool_tokens: Some(32768),
        ..Default::default()
    }), ..Default::default() };
    let auto = plan(dir.path(), &options).unwrap();
    assert_eq!(auto.max_image_tokens, Some(1024));
    assert_eq!(serde_json::to_value(&auto).unwrap()["max_image_tokens"], 1024);
    assert!(render(&auto).contains("image cap  1024 merged tokens per image (detail=low 256)"));
    assert_eq!(auto.spark_ranks, 0);
    assert_eq!(auto.encoder.as_ref().unwrap().kind, EncoderKind::Rtx { gpu: 0 });
    assert_eq!(auto.encoder.as_ref().unwrap().weights, 898_680_904);
    assert_eq!(auto.encoder.as_ref().unwrap().scratch, 447_778_048);
    assert_eq!(auto.encoder.as_ref().unwrap().admitted_bytes(), 1_346_458_952);
    assert_eq!(auto.memory_layout.as_ref().unwrap().pool_tokens, 32768);
    let vision = auto.components.iter().find(|c| c.component == Component::Vision).unwrap();
    assert_eq!(vision.status, Status::Ready);
    // The tower is the solve's choice: its owners are admitted device items.
    let rtx = &auto.memory_layout.as_ref().unwrap().devices[0];
    let tower = |group: &str| rtx.items.iter().filter(|i| i.group == group).map(|i| i.bytes).sum::<u64>();
    assert_eq!((tower(cuteafd_loader_placement::media::still_tower::vision_weight_arena_label()), tower("vision scratch")), (898_680_904, 447_778_048));
    let ledger = auto.phase_ledger.as_ref().expect("recipe phase ledger");
    assert!(ledger.budgets.iter().any(|b| b.id == "host"));
    // When the tower and the pinned pool cannot both fit, Auto
    // turns vision off with the solver's reason instead of shrinking the pool.
    let base = plan(dir.path(), &PlanOptions { vision: MediaMode::Off, ..options.clone() }).unwrap();
    let used = base.memory_layout.as_ref().unwrap().devices[0].used_bytes();
    // 1 GiB of slack: below the 1.35 GB tower (no family reserve hides it now).
    let tight = layout::LayoutOptions { rtx_bytes: vec![used + (1 << 30)], ..options.layout.clone().unwrap() };
    let crowded = plan(dir.path(), &PlanOptions { layout: Some(tight), ..options.clone() }).unwrap();
    let declined = crowded.encoder.as_ref().unwrap();
    assert_eq!(declined.kind, EncoderKind::Off, "{}", render(&crowded));
    assert!(declined.reason.contains("KV pool floor"), "{}", declined.reason);
    assert_eq!(crowded.memory_layout.as_ref().unwrap().pool_tokens, 32768);
    assert!(!crowded.memory_layout.as_ref().unwrap().devices[0].items.iter().any(|i| i.group == cuteafd_loader_placement::media::still_tower::vision_weight_arena_label()));
    let off = plan(dir.path(), &PlanOptions { vision: MediaMode::Off, ..options.clone() }).unwrap();
    assert_eq!(off.max_image_tokens, Some(1024));
    assert_eq!(off.encoder.as_ref().unwrap().kind, EncoderKind::Off);
    assert_eq!(off.encoder.as_ref().unwrap().admitted_bytes(), 0);
    assert_ne!(auto.encoder_plan_hash, off.encoder_plan_hash);
    cfg["vision_config"]["intermediate_size"] = json!(4305);
    let invalid = snapshot(cfg, &tensors);
    let invalid = plan(invalid.path(), &options).unwrap();
    assert!(invalid.components.iter().find(|c| c.component == Component::Vision).unwrap()
        .rejections.iter().any(|r| r.reason.contains("intermediate_size")));
}

/// GLM 5.3 Flash's layout reserves the mark arena its server allocates at the default knobs
/// (`MarkArena::slots_for`: 14 complete 147.6 MB FP32 marks in the 2 GiB budget),
/// and its state carries the speculative replay records.
#[test]
fn glm5_flash_layout_reserves_the_mark_arena_its_server_allocates() {
    use cuteafd_core::memory_layout::Category;
    let marks = |memory: &cuteafd_core::memory_layout::MemoryLayout| memory.devices[0].by_category()
        .get(&Category::Prefix).copied().unwrap_or(0);
    let layout = |rtx: u64, concurrency: u64| PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), drafter_bytes: 256 << 20,
        rtx_bytes: vec![rtx], concurrency, pool_tokens: Some(0), host_cache_bytes: Some(0), ..Default::default() }), ..sparks(4) };
    // GLM 5.3 Flash: 34 KDA layers, 147.6 MB marks: 14 fit independently of C.
    let mut config = glm5_flash_config(45);
    config["text_config"]["layer_types"] = json!((0..45)
        .map(|l| if l % 4 == 3 { "deepseek_sparse_attention" } else { "linear_attention" }).collect::<Vec<_>>());
    let cfg = cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextConfig::from_hf(&config).unwrap();
    let rank = cuteafd_loader_glm5_flash::serving_capacity::glm_flash_cache_geometry(&cfg, 45).unwrap().ranks[0];
    assert_eq!((rank.retained_mark_bytes, rank.speculative_replay_bytes), (147_619_840, 321_421_312));
    let tensors = glm5_flash_tensors(&config);
    let dir = snapshot(config, &tensors);
    for (concurrency, slots) in [(1, 14), (8, 14), (16, 14)] {
        let memory = plan(dir.path(), &layout(96 << 30, concurrency)).unwrap().memory_layout.unwrap();
        assert_eq!(cuteafd_core::prefix::mark_slots_for(concurrency, 20, rank.retained_mark_bytes, 2 << 30), slots);
        assert_eq!(marks(&memory), slots * rank.retained_mark_bytes);
        let state: u64 = memory.devices[0].items.iter().filter(|i| ["KDA state and replay", "DSA index tails and replay", "commit tables"].contains(&i.group.as_str())).map(|i| i.bytes).sum();
        assert_eq!(state, rank.fixed_state_bytes + rank.active_state_per_sequence_bytes * concurrency
            + rank.speculative_replay_bytes);
    }
    // At the default 2M pool cap the released arena becomes reported free headroom.
    let mut capped = layout(96 << 30, 16);
    capped.layout.as_mut().unwrap().pool_tokens = Some(2_097_152);
    let legacy = plan(dir.path(), &capped).unwrap().memory_layout.unwrap();
    capped.layout.as_mut().unwrap().host_cache_bytes = None;
    let staged = plan(dir.path(), &capped).unwrap().memory_layout.unwrap();
    let released = (14 - cuteafd_core::prefix::HOST_MARK_STAGING_SLOTS) * rank.retained_mark_bytes;
    assert_eq!((legacy.pool_tokens, staged.pool_tokens), (2_097_152, 2_097_152));
    assert_eq!(marks(&legacy) - marks(&staged), released);
    let prefix_driver = |memory: &cuteafd_core::memory_layout::MemoryLayout| memory.devices[0].items.iter()
        .filter(|item| item.group == cuteafd_core::memory_layout::DRIVER_PAGE_TABLES_GROUP
            && item.format.starts_with("glmf.host.prefix."))
        .map(|item| item.bytes).sum::<u64>();
    let mapped_prefix = prefix_driver(&staged) - prefix_driver(&legacy);
    assert_eq!(mapped_prefix, (32u64 << 30) / 512);
    assert_eq!(staged.devices[0].free_bytes() - legacy.devices[0].free_bytes(),
        released as i64 - mapped_prefix as i64);
    assert_eq!(released, 1_771_438_080);
    // An explicit arena (0: none) is taken as given.
    let mut none = layout(96 << 30, 16);
    none.layout.as_mut().unwrap().prefix_slots = Some(0);
    assert_eq!(marks(&plan(dir.path(), &none).unwrap().memory_layout.unwrap()), 0);
    // `--prefix-cache-entries` and `--prefix-cache-mark-mib` size it as they size the server's:
    // 1,971 MiB holds 14 marks at 5 sequences and 6 entries, one or two GPUs (each its half of
    // every mark under a head split, which keeps the token keys planned here; heads is requested,
    // since a two-GPU build with no manifest refuses `context`, #202); no entries, none.
    let knobs = |rtx: usize, entries: u64| PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), drafter_bytes: 256 << 20,
        rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; rtx], concurrency: 5, pool_tokens: Some(0), mimo_prefix_entries: entries,
        mimo_prefix_mark_bytes: 1971 << 20, host_cache_bytes: Some(0), ..Default::default() }),
        attention_placement: Some(AttentionPlacement::Heads), ..sparks(4) };
    assert_eq!(cuteafd_core::prefix::mark_slots_for(5, 6, rank.retained_mark_bytes, 1971 << 20), 14);
    let one = plan(dir.path(), &knobs(1, 6)).unwrap().memory_layout.unwrap();
    assert_eq!(marks(&one), 14 * rank.retained_mark_bytes);
    let split = plan(dir.path(), &knobs(2, 6)).unwrap().memory_layout.unwrap();
    let half = cuteafd_loader_glm5_flash::serving_capacity::glm_flash_rank_cache_geometry(&cfg, 45, 2,
        cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Keys, 4).unwrap().ranks[0].retained_mark_bytes;
    assert_eq!((marks(&split), 2 * half), (14 * half, rank.retained_mark_bytes));
    assert_eq!(marks(&plan(dir.path(), &knobs(1, 0)).unwrap().memory_layout.unwrap()), 0);
}

/// Without `PREFIX_CACHE_MARK_MIB` the plan gives marks a tenth of the pool, on one card and on two of different size, and
/// is then the plan of that budget as a setting. What is set, staged for a host tier, or cannot pay stays as it was.
#[test]
fn an_unset_mark_budget_takes_its_share_of_the_pool_and_nothing_else() {
    use cuteafd_core::memory_layout::Category;
    use cuteafd_loader_plan::plan::prefix_marks::plan_automatic;
    let mut config = glm5_flash_config(45);
    config["text_config"]["layer_types"] = json!((0..45)
        .map(|l| if l % 4 == 3 { "deepseek_sparse_attention" } else { "linear_attention" }).collect::<Vec<_>>());
    let tensors = glm5_flash_tensors(&config);
    let dir = snapshot(config.clone(), &tensors);
    let options = |rtx: &[u64], edit: &dyn Fn(&mut layout::LayoutOptions)| {
        let mut layout = layout::LayoutOptions { host_memory: Some(SimulatedHost::raptor().host_ram), drafter_bytes: 256 << 20,
            rtx_bytes: rtx.to_vec(), concurrency: 16, pool_tokens: Some(0), host_cache_bytes: Some(0), ..Default::default() };
        edit(&mut layout);
        PlanOptions { layout: Some(layout), attention_placement: Some(AttentionPlacement::Heads), ..sparks(4) }
    };
    let pool = |report: &PlanReport| report.memory_layout.as_ref().unwrap().pool_tokens;
    let marks = |report: &PlanReport| report.memory_layout.as_ref().unwrap().devices.iter()
        .map(|device| device.by_category().get(&Category::Prefix).copied().unwrap_or(0)).sum::<u64>();
    let text = |report: &PlanReport| serde_json::to_value(report.memory_layout.as_ref().unwrap()).unwrap();
    let with_slots = |options: &PlanOptions, slots: u64| {
        let mut options = options.clone();
        let layout = options.layout.as_mut().unwrap();
        layout.mimo_prefix_mark_bytes = layout.planned_marks.get().unwrap().budget_mib(slots) << 20;
        plan(dir.path(), &options).unwrap()
    };
    for rtx in [&[96u64 << 30][..], &[96 << 30, 96 << 30], &[96 << 30, 80 << 30]] {
        let options = options(rtx, &|_| {});
        let default = plan(dir.path(), &options).unwrap();
        let (report, raised) = plan_automatic(&options, &config, |options| plan(dir.path(), options)).unwrap();
        let raised = raised.unwrap_or_else(|| panic!("{rtx:?}: no more than the default"));
        assert_eq!((raised.default_slots, raised.default_pool_tokens), (14, pool(&default)), "{rtx:?}");
        assert!(raised.slots > 14 && raised.slots <= 42, "{rtx:?}: {raised:?}");
        assert_eq!(marks(&report) * 14, marks(&default) * raised.slots, "{rtx:?}: whole marks on every card");
        assert_eq!((report.onboard_layers, report.spark_ranks), (default.onboard_layers, default.spark_ranks), "{rtx:?}");
        // As a setting, the budget gives the same plan: what the server admits is what was priced.
        assert_eq!(text(&with_slots(&options, raised.slots)), text(&report), "{rtx:?}");
        // The largest number that costs a tenth: one more would cost more, or the lanes' number at a fifth.
        let cost = |report: &PlanReport| (pool(&default) - pool(report)) as f64 / pool(&default) as f64;
        if cost(&report) > 0.1 {
            assert!(raised.slots == 34 && cost(&report) <= 0.2, "{rtx:?}: {raised:?}");
        } else if raised.slots < 42 {
            assert!(cost(&with_slots(&options, raised.slots + 1)) > 0.1, "{rtx:?}: {raised:?}");
        }
    }
    // A tower that would give way ends the search, also if only the sound tower moves, loses a copy or goes off.
    use cuteafd_loader_plan::plan::encoder::{EncoderKind, EncoderPlacement};
    let tower = |kind, replicas: &[usize]| Some(EncoderPlacement { kind, weights: 1 << 30, scratch: 0,
        replicas: replicas.to_vec(), reason: String::new(), shortfall: 0 });
    let one_card = options(&[96 << 30], &|_| {});
    let budget = one_card.layout.as_ref().unwrap().mimo_prefix_mark_bytes;
    let planned = |vision: [Option<EncoderPlacement>; 2], audio: [Option<EncoderPlacement>; 2]| plan_automatic(&one_card, &config, |options| {
        let raised = usize::from(options.layout.as_ref().unwrap().mimo_prefix_mark_bytes > budget);
        let mut report = plan(dir.path(), options)?;
        (report.encoder, report.audio_encoder) = (vision[raised].clone(), audio[raised].clone());
        Ok(report)
    }).unwrap();
    let on = || tower(EncoderKind::Spark { rank: 0 }, &[1]);
    assert!(planned([on(), on()], [on(), on()]).1.is_some(), "towers that stay are no obstacle");
    for other in [tower(EncoderKind::Off, &[]), tower(EncoderKind::Rtx { gpu: 0 }, &[1]), tower(EncoderKind::Spark { rank: 0 }, &[]), None] {
        let (report, raised) = planned([on(), on()], [on(), other.clone()]);
        assert_eq!((raised, report.audio_encoder.map(|tower| tower.kind)), (None, on().map(|tower| tower.kind)), "sound: {other:?}");
        assert_eq!(planned([on(), other.clone()], [on(), on()]).1, None, "pictures: {other:?}");
    }
    // A set count, a host tier, a KV tier, marks in the pool and no retention keep their plan and never ask for a second.
    for (name, edit) in [("slots", (&|l: &mut layout::LayoutOptions| l.prefix_slots = Some(7)) as &dyn Fn(&mut layout::LayoutOptions)),
        ("host", &|l| l.host_cache_bytes = None), ("pool marks", &|l| l.glmf_pool_marks = true),
        ("KV tier", &|l| l.kv_tier = cuteafd_core::prefix::KvTierPlanMode::HostDdr5),
        ("no entries", &|l| l.mimo_prefix_entries = 0)] {
        let options = options(&[96 << 30], edit);
        let mut plans = 0;
        let (report, raised) = plan_automatic(&options, &config, |options| { plans += 1; plan(dir.path(), options) }).unwrap();
        assert_eq!((raised, plans), (None, 1), "{name}");
        assert_eq!(text(&report), text(&plan(dir.path(), &options).unwrap()), "{name}");
    }
}

/// `--prefix-marks pool` for GLM 5.3 Flash: no mark arena, and the units pool marks reserve
/// (`GLMF_POOL_MARK_RESERVED_UNITS`, never handed out) charged beside the pool, so the pool the
/// layout admits is the pool requests can use.
#[test]
fn glm_flash_pool_marks_charge_their_reserved_unit_beside_the_pool() {
    use cuteafd_loader_placement::serving_capacity::GLMF_POOL_MARK_RESERVED_UNITS;
    let mut config = glm5_flash_config(45);
    config["text_config"]["layer_types"] = json!((0..45)
        .map(|l| if l % 4 == 3 { "deepseek_sparse_attention" } else { "linear_attention" }).collect::<Vec<_>>());
    let cfg = cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextConfig::from_hf(&config).unwrap();
    let rank = cuteafd_loader_glm5_flash::serving_capacity::glm_flash_cache_geometry(&cfg, 45).unwrap().ranks[0];
    let unit = rank.persistent_unit_bytes + rank.pool_metadata_unit_bytes;
    let tensors = glm5_flash_tensors(&config);
    let dir = snapshot(config, &tensors);
    let layout = |pool_marks: bool, prefix_slots: Option<u64>| plan(dir.path(), &PlanOptions {
        layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), drafter_bytes: 256 << 20, rtx_bytes: vec![48 << 30], concurrency: 16, pool_tokens: Some(0),
            glmf_pool_marks: pool_marks, prefix_slots, host_cache_bytes: Some(0), ..Default::default() }), ..sparks(4) })
        .unwrap().memory_layout.unwrap();
    let item = |memory: &cuteafd_core::memory_layout::MemoryLayout, group: &str| memory.devices[0].items.iter()
        .filter(|i| i.group == group).map(|i| i.bytes).sum::<u64>();
    let (pool, none) = (layout(true, None), layout(false, Some(0)));
    assert_eq!((item(&pool, "marks"), item(&pool, "reserved units")), (0, GLMF_POOL_MARK_RESERVED_UNITS * unit));
    // No entries, no marks: pool marks keep no unit back, as serve-glmf then keeps none.
    let off = plan(dir.path(), &PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), drafter_bytes: 256 << 20, rtx_bytes: vec![48 << 30],
        concurrency: 16, pool_tokens: Some(0), glmf_pool_marks: true, mimo_prefix_entries: 0, ..Default::default() }),
        ..sparks(4) }).unwrap().memory_layout.unwrap();
    assert_eq!((item(&off, "marks"), item(&off, "reserved units")), (0, 0));
    assert_eq!((item(&none, "marks"), item(&none, "reserved units")), (0, 0));
    // Pool marks ignore an arena request; the reserved unit's bytes come out of the pool.
    assert_eq!(item(&layout(true, Some(34)), "marks"), 0);
    // The table block shifts the binding KV staircase. One logical
    // reserved unit now crosses four 256-token steps in this fixture.
    assert_eq!((none.pool_tokens, pool.pool_tokens), (2_650_112, 2_649_088));
    let fewer = item(&none, "KV pool") as i64 - item(&pool, "KV pool") as i64;
    assert_eq!(none.devices[0].free_bytes() - pool.devices[0].free_bytes(),
        (GLMF_POOL_MARK_RESERVED_UNITS * unit) as i64 - fewer);
    // Against the budgeted arena (14 marks of 147.6 MB), pool marks
    // free the arena's bytes less the reserved unit, for the pool (up to its target) or as free memory.
    let arena = layout(false, None);
    assert_eq!(item(&arena, "marks"), 14 * rank.retained_mark_bytes);
    assert!(pool.pool_tokens >= arena.pool_tokens, "{} {}", pool.pool_tokens, arena.pool_tokens);
    // The pool's charged bytes, not a token linearization, explain the free
    // delta once the unbounded default grows into every byte the arena returns.
    let more = item(&pool, "KV pool") as i64 - item(&arena, "KV pool") as i64;
    assert_eq!(pool.devices[0].free_bytes() - arena.devices[0].free_bytes(),
        (14 * rank.retained_mark_bytes - GLMF_POOL_MARK_RESERVED_UNITS * unit) as i64 - more);
}


#[test]
fn attention_placement_declared_default_preserves_layout_and_modes_refuse_at_plan_time() {
    use cuteafd_loader_placement::placement::AttentionPlacement;
    let snapshots = [v4_snapshot(), qwen_snapshot(4), snapshot(v41_config(), &[]),
        snapshot(glm5_config(), &glm5_tensors(|name, n, k| fp8(name, n, k, None))),
        snapshot(glm5_flash_config(45), &[]),
        snapshot(mimo_flash_config(), &mimo_flash_tensors()), snapshot(mimo_pro_config(), &mimo_pro_tensors())];
    for dir in snapshots {
        for gpus in [1, 2] {
            let options = PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus],
                workspace_manifest: Some(dir.path().join("absent.json")), glm5_drafter_disabled: true,
                ..Default::default()
            }), ..sparks(4) };
            let auto = plan(dir.path(), &options).unwrap();
            let executor = cuteafd_loader_placement::placement::executor_modes::executor(auto.family.as_deref().unwrap()).unwrap();
            // No context programs here; Qwen whole-layer ownership now also
            // applies when a selected coordinator pair has Spark expert fallback.
            let peer = gpus == 2;
            // Standard GLM variants can own whole layers without Context programs;
            // V4 has no qualified Layers executor and keeps its fail-closed default.
            let default = if matches!(auto.family.as_deref(), Some("glm5" | "glm5_flash" | "qwen4")) && peer {
                AttentionPlacement::Layers
            } else if !peer {
                AttentionPlacement::Heads
            } else { executor.attention };
            assert_eq!(auto.attention_placement, default);
            if auto.family.as_deref() == Some("qwen4") {
                assert_eq!(auto.spark_ranks, 4);
                assert_eq!(auto.attention_placement, if gpus == 2 { AttentionPlacement::Layers }
                    else { AttentionPlacement::Heads });
            }
            if auto.family.as_deref() == Some("glm5") {
                assert!(auto.memory_layout.is_some(), "{}", render(&auto));
                assert!(auto.placement_supported, "{}", render(&auto));
            }
            let explicit_default = plan(dir.path(), &PlanOptions {
                attention_placement: Some(default), ..options.clone()
            }).unwrap();
            let mut auto_memory = auto.memory_layout.clone();
            if let Some(memory) = &mut auto_memory {
                memory.notes.retain(|note| !note.starts_with("auto attention fallback: layers"));
            }
            assert_eq!(auto_memory, explicit_default.memory_layout);
            assert_eq!(auto.config_error, explicit_default.config_error);
            assert_eq!(auto.placement_supported, explicit_default.placement_supported);
            for mode in [AttentionPlacement::Heads, AttentionPlacement::Context, AttentionPlacement::Layers] {
                let unsupported = plan(dir.path(), &PlanOptions { attention_placement: Some(mode), ..options.clone() }).unwrap();
                // GLM Flash's explicit context needs the build's programs, which this fixture lacks:
                // the placement refuses it (the executor runs it where built).
                if auto.family.as_deref() == Some("glm5_flash") && mode == AttentionPlacement::Context && gpus == 2 {
                    assert!(unsupported.config_error.is_none() && !unsupported.placement_supported, "{}", render(&unsupported));
                    continue;
                }
                if executor.check_attention(Some(mode), gpus, peer).is_ok() {
                    assert!(unsupported.config_error.is_none());
                } else {
                    assert!(!unsupported.executable() && !unsupported.fits && !unsupported.placement_supported);
                    let reason = unsupported.config_error.unwrap();
                    assert!(reason.contains(auto.family.as_deref().unwrap()) && reason.contains(&mode.to_string()), "{reason}");
                    assert!(unsupported.memory_layout.is_none());
                }
            }
        }
    }
}

#[test]
fn mapped_scale_plan_is_all_or_nothing_and_charges_host_bytes() {
    let dir = snapshot(v41_config(), &[
        t("layers.1.engram.embed.weight", "F8_E4M3", &[16, 64]),
        t("layers.1.engram.embed.scale", "F8_E8M0", &[16, 2]),
        t("layers.14.engram.embed.weight", "F8_E4M3", &[16, 64]),
        t("layers.14.engram.embed.scale", "F8_E8M0", &[16, 2]),
    ]);
    for (cap, host, preloaded) in [(64, 64, 2), (63, 64, 0), (64, 63, 0), (0, 64, 0)] {
        let report = plan(dir.path(), &PlanOptions {
            mapped_scale_preload: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(cap),
            mapped_scale_host_budget_bytes: Some(host), ..Default::default() }).unwrap();
        let p = &report.mapped_placement;
        assert_eq!((p.mapped, p.preloaded, p.scale_bytes), (4 - preloaded, preloaded, 64));
        assert_eq!(p.preloaded_bytes, if preloaded > 0 { 64 } else { 0 });
        assert_eq!(report.bytes_by_owner.get("host-preloaded").copied().unwrap_or(0), p.preloaded_bytes);
        assert!(render(&report).contains(&p.label()));
    }
    // Default `Auto` policy applies an 8 GiB cap to the 2 separate scale tensors when
    // host_total >= 60 GiB (64 GB installed, e.g. ~62.5 GiB MemTotal) and budget fits, stays
    // mapped-only below 60 GiB (48 GiB / 59.9 GiB), never promotes full row tables even when
    // total table bytes < 8 GiB on a 512 GiB host, and rejects scale tensors > 8 GiB unless an
    // explicit numeric cap covers them.
    for below in [48u64 << 30, (60u64 << 30) - (100 << 20)] {
        let auto_below = super::plan(dir.path(), &PlanOptions {
            inventory_host_memory: Some((below, below)),
            ..Default::default()
        }).unwrap();
        assert_eq!((auto_below.mapped_placement.mapped, auto_below.mapped_placement.preloaded, auto_below.mapped_placement.preloaded_bytes, auto_below.mapped_placement.cap_bytes), (4, 0, 0, 0));
        assert!(auto_below.mapped_placement.auto_scale_preload);
    }
    for (total, avail) in [
        (60u64 << 30, 56u64 << 30),
        ((62u64 << 30) + (512 << 20), 58u64 << 30),
        ((64u64 << 30) - (100 << 20), 58u64 << 30),
        (512u64 << 30, 460u64 << 30),
    ] {
        let auto_on = super::plan(dir.path(), &PlanOptions {
            inventory_host_memory: Some((total, avail)),
            ..Default::default()
        }).unwrap();
        assert_eq!(
            (auto_on.mapped_placement.mapped, auto_on.mapped_placement.preloaded, auto_on.mapped_placement.preloaded_bytes, auto_on.mapped_placement.cap_bytes),
            (2, 2, 64, cuteafd_loader_io::formats::mapped_preload::AUTO_SCALE_PRELOAD_CAP_BYTES)
        );
        assert!(!auto_on.mapped_placement.tables_preloaded());
        assert!(render(&auto_on).contains(&format!("cap auto ({} bytes)", cuteafd_loader_io::formats::mapped_preload::AUTO_SCALE_PRELOAD_CAP_BYTES)));
    }

    // Synthetic > 8 GiB scale tensors (9 GiB total across 2 layers) are rejected under `Auto`
    // even on 512 GiB host RAM, while an explicit 12 GiB cap admits them.
    let rows_for_4_5g_scale = (4_500usize << 20) / 8; // 4.5 GiB per layer -> 9 GiB scales total
    let big_scale_dir = snapshot(v41_config(), &[
        t("layers.1.engram.embed.weight", "F8_E4M3", &[rows_for_4_5g_scale, 256]),
        t("layers.1.engram.embed.scale", "F8_E8M0", &[rows_for_4_5g_scale, 8]),
        t("layers.14.engram.embed.weight", "F8_E4M3", &[rows_for_4_5g_scale, 256]),
        t("layers.14.engram.embed.scale", "F8_E8M0", &[rows_for_4_5g_scale, 8]),
    ]);
    let big_auto = super::plan(big_scale_dir.path(), &PlanOptions {
        inventory_host_memory: Some((512u64 << 30, 460u64 << 30)),
        ..Default::default()
    }).unwrap();
    assert_eq!(big_auto.mapped_placement.preloaded, 0);
    assert_eq!(big_auto.mapped_placement.preloaded_bytes, 0);
    assert_eq!(big_auto.mapped_placement.cap_bytes, cuteafd_loader_io::formats::mapped_preload::AUTO_SCALE_PRELOAD_CAP_BYTES);
    assert!(big_auto.mapped_placement.reason.contains("8 GiB auto scale preload cap"), "{}", big_auto.mapped_placement.reason);
    let big_explicit = super::plan(big_scale_dir.path(), &PlanOptions {
        mapped_scale_preload: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(12u64 << 30),
        inventory_host_memory: Some((512u64 << 30, 460u64 << 30)),
        ..Default::default()
    }).unwrap();
    assert_eq!(big_explicit.mapped_placement.preloaded, 2);
    assert_eq!(big_explicit.mapped_placement.preloaded_bytes, (rows_for_4_5g_scale as u64) * 8 * 2);
}

#[test]
fn ple_plan_counts_row_spaces_not_shards_or_global_scale() {
    let mut config = qwen4_config(2);
    config["text_config"]["ple_layer_ids"] = json!([1, 2]);
    let mut tensors = qwen4_coordinator(&config, false);
    for layer in 0..2 {
        let prefix = format!("model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding");
        tensors.push((format!("{prefix}.shard_0.weight"), "F8_E4M3", vec![16, 160]));
        tensors.push((format!("{prefix}.shard_1.weight"), "F8_E4M3", vec![16, 160]));
        tensors.push((format!("{prefix}.weight_scale"), "BF16", vec![1]));
    }
    let dir = snapshot(config, &tensors);
    let report = plan(dir.path(), &PlanOptions::default()).unwrap();
    assert_eq!(report.mapped_placement.label(), "PLE 2 mapped");
    assert_eq!(report.mapped_placement.scale_bytes, 0);
    // Qwen's runtime keeps its rows mapped: even a cap that holds them preloads nothing.
    let report = plan(dir.path(), &PlanOptions {
        mapped_scale_preload: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(1 << 40),
        mapped_scale_host_budget_bytes: Some(1 << 40), ..Default::default() }).unwrap();
    assert_eq!(report.mapped_placement.label(), "PLE 2 mapped");
    assert_eq!(report.mapped_placement.table_bytes, 0);
}

#[test]
fn mapped_table_plan_preloads_every_v41_table_when_the_cap_holds_them() {
    let dir = snapshot(v41_config(), &[
        t("layers.1.engram.embed.weight", "F8_E4M3", &[16, 64]),
        t("layers.1.engram.embed.scale", "F8_E8M0", &[16, 2]),
        t("layers.14.engram.embed.weight", "F8_E4M3", &[16, 64]),
        t("layers.14.engram.embed.scale", "F8_E8M0", &[16, 2]),
    ]);
    let (scales, tables) = (2 * 16 * 2, 2 * 16 * 64 + 2 * 16 * 2);
    // (cap, host budget) -> preloaded tables and bytes: all four, the two scale tables, or none.
    for (cap, host, preloaded, bytes) in [(tables, tables, 4, tables), (tables - 1, tables, 2, scales),
        (tables, tables - 1, 2, scales), (0, tables, 0, 0)] {
        let report = plan(dir.path(), &PlanOptions {
            mapped_scale_preload: cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(cap),
            mapped_scale_host_budget_bytes: Some(host), ..Default::default() }).unwrap();
        let p = &report.mapped_placement;
        assert_eq!((p.mapped, p.preloaded, p.preloaded_bytes, p.table_bytes), (4 - preloaded, preloaded, bytes, tables));
        assert_eq!(p.tables_preloaded(), preloaded == 4);
        assert_eq!(report.bytes_by_owner.get("host-preloaded").copied().unwrap_or(0), bytes);
        assert!(render(&report).contains(&p.label()));
    }
}

#[test]
#[ignore = "CPU geometry ceilings; requires the release-smoke checkpoints under HF_HOME"]
fn release_smoke_prefix_working_set_geometry_ceilings() -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use cuteafd_loader_placement::{serving_capacity as capacity, serving_capacity::CacheOptions, serving_capacity::GlmfIndexCache, serving_capacity::KvPlacement};
    use cuteafd_core::prefix::{HostCacheGeometry, mark_slots_for, mark_slots_with_host};
    let root = cuteafd_core::paths::crate_manifest_dir("cuteafd-loader").join("../../..");
    let matrix: Value = serde_json::from_slice(&std::fs::read(root.join("scripts/bench/release-smoke-v3.json"))?)?;
    let hf = std::env::var_os("HF_HOME").context("set HF_HOME to the checkpoint cache")?;
    let hub = std::path::PathBuf::from(hf).join("hub");
    let gib = (1u64 << 30) as f64;
    println!("Record-storage ceilings only: no weights, solver redistribution, pool ceilings or lane-table growth; TP2 auto assumes bundled context programs. Host RAM=128 GiB, auto cap=32 GiB. Capacities count one shared KV extent and old one/new two marks per conversation.");
    println!("| Card | Layout | C | Context | Mark MiB/rank | Slots old/new | Arena GiB old/new aggregate | KV token ceiling gain | Host GiB old/new | Conversations max old/new | Conversations 50K old/new |");
    println!("| --- | --- | ---: | ---: | --- | --- | --- | ---: | --- | --- | --- |");
    for entry in matrix["entries"].as_array().context("smoke entries")? {
        let name = entry["name"].as_str().context("card name")?;
        let mut settings = BTreeMap::<String, String>::new();
        for line in std::fs::read_to_string(root.join(entry["config"].as_str().context("card config")?))?.lines() {
            if let Some((key, value)) = line.trim().split_once('=') {
                if !key.starts_with('#') { settings.insert(key.to_owned(), value.to_owned()); }
            }
        }
        for values in [&matrix["defaults"]["set"], &entry["set"]] {
            if let Some(values) = values.as_object() {
                for (key, value) in values { settings.insert(key.clone(), value.as_str().context("string setting")?.to_owned()); }
            }
        }
        let model_id = settings.get("MODEL_ID").context("MODEL_ID")?;
        let revision = settings.get("MODEL_REVISION").context("MODEL_REVISION")?;
        let snapshot = hub.join(format!("models--{}", model_id.replace('/', "--"))).join("snapshots").join(revision);
        let config = checkpoint::read_json(&snapshot.join("config.json"))?;
        // Configuration geometry needs names to discover native stages, not tensor payloads/headers.
        let index = checkpoint::read_json(&snapshot.join("model.safetensors.index.json"))?;
        let checkpoint = Checkpoint { view: None, snapshot, config, quantize_config: None,
            weight_map: serde_json::from_value(index["weight_map"].clone())?, tensors: vec![], missing_shards: vec![], shard_bytes: 0 };
        let family = family_registry::detect(&checkpoint).context("recognized family")?;
        let model = family.open(&checkpoint)?;
        let id = family.id();
        let ranks = entry["gpus"].as_array().context("card GPUs")?.len();
        let number = |key: &str, default: u64| -> anyhow::Result<u64> {
            settings.get(key).map(|s| s.parse().map_err(anyhow::Error::from)).unwrap_or(Ok(default))
        };
        let concurrency = number("CONCURRENCY", if name.ends_with("5090") { 8 } else { 16 })?;
        let context = number("MAX_CONTEXT_TOKENS", capacity::checkpoint_context_limit(&checkpoint.config)?.context("checkpoint context")?)?;
        let entries = number("PREFIX_CACHE_ENTRIES", 20)?;
        let stages = match &model.spec().speculator {
            Some(spec::SpeculatorSpec::NativeMtp { layers }) => *layers,
            Some(spec::SpeculatorSpec::Dspark { stages, .. }) => *stages,
            Some(spec::SpeculatorSpec::BundledDspark { .. } | spec::SpeculatorSpec::Dfly2 { .. }) => 0,
            None => 0,
        };
        let attention = settings.get("ATTENTION_PLACEMENT").filter(|v| v.as_str() != "auto")
            .map(|v| v.parse::<AttentionPlacement>().map_err(anyhow::Error::msg)).transpose()?
            .unwrap_or(if ranks == 2 && matches!(id, "glm5_flash" | "deepseek_v4") {
                AttentionPlacement::Context
            } else { AttentionPlacement::Heads });
        let mut options = CacheOptions { coordinator_ranks: ranks,
            native_mtp_layers: if id == "deepseek_v4" { stages } else if id == "qwen4" { usize::from(stages > 0) } else { 0 },
            ..Default::default() };
        options.glmf_index = if ranks == 1 || attention == AttentionPlacement::Context { GlmfIndexCache::Compact } else { GlmfIndexCache::Keys };
        let mut geometry = if id == "glm5_flash" {
            let cfg = cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextConfig::from_hf(&checkpoint.config)?;
            cuteafd_loader_glm5_flash::serving_capacity::glm_flash_placed_cache_geometry_rows(&cfg, cfg.layers, ranks, options.glmf_index, 4, options.decode_rows, attention, 0)?
        } else { model.cache_geometry(options)?.context("family cache geometry")? };
        if id == "deepseek_v41" && settings.get("SPECULATOR").is_some_and(|v| v == "dspark") {
            geometry.ranks[0].retained_mark_bytes += 3 * 128 * 528;
        }
        // Host snapshots store one complete logical page, not the sum of physical
        // Context records (which include a C128 replica on each peer).
        let host_pages = if geometry.placement == KvPlacement::Replicated { &geometry.ranks[..1] } else { &geometry.ranks[..] };
        let host_page_bytes = host_pages.iter().map(|r| r.persistent_unit_bytes).sum();
        if id == "deepseek_v4" && ranks == 2 && attention == AttentionPlacement::Context {
            let cfg = cuteafd_loader_deepseek::families::deepseek_v4::DeepseekV4Config::read(&checkpoint.snapshot, stages)?;
            let units: u64 = cfg.compress_ratios.iter().map(|&ratio| {
                let bytes = cuteafd_loader_deepseek::serving_capacity::deepseek_v4_layer_unit_bytes(ratio);
                if ratio == 4 { bytes / 2 } else { bytes }
            }).sum();
            for rank in &mut geometry.ranks { rank.persistent_unit_bytes = units; }
            geometry.placement = KvPlacement::PartitionedContext;
        }
        ensure!(!settings.get("PREFIX_DRAFT").is_some_and(|v| v == "on"), "add the drafter's rings before using this ceiling with marks that hold them");
        let mark: u64 = geometry.ranks.iter().map(|r| r.retained_mark_bytes).sum();
        let (lanes, budget) = if id == "deepseek_v41" { (0, u64::MAX) }
            else { (concurrency, number("PREFIX_CACHE_MARK_MIB", 2048)? * (1 << 20)) };
        let (old_slots, new_slots) = if mark == 0 { (0, 0) } else {
            (mark_slots_for(lanes, entries, if id == "deepseek_v41" { 1 } else { mark }, budget),
                mark_slots_with_host(lanes, entries, mark, budget, true))
        };
        let gain = geometry.ranks.iter().filter(|r| r.persistent_unit_bytes > 0)
            .map(|r| (old_slots - new_slots) * r.retained_mark_bytes / (r.persistent_unit_bytes + r.pool_metadata_unit_bytes))
            .min().unwrap_or(0) * geometry.logical_unit_rows;
        let host_mark = if id == "deepseek_v4" { geometry.ranks[0].retained_mark_bytes } else { mark };
        let host = HostCacheGeometry { unit_rows: geometry.logical_unit_rows,
            page_bytes: host_page_bytes, mark_bytes: host_mark, draft_bytes: 0, draft_page_bytes: 0 };
        let chunk = host.chunk_bytes();
        let packed = |n: u64, context: u64, marks: u64| -> u64 {
            let pages = context.div_ceil(host.unit_rows) * n;
            [(pages, host.page_bytes), (n * marks, host_mark.max(1))].into_iter()
                .map(|(count, size)| count.div_ceil(chunk / size) * chunk).sum()
        };
        let old_quota = packed(concurrency + 4, context, 1).min(32 << 30) / chunk * chunk;
        let new_quota = host.resolve(None, context, concurrency, 128 << 30, chunk).context("host quota")?;
        let old_capacity = |quota: u64, context: u64| {
            let (mut low, mut high) = (0, quota / host.page_bytes);
            while low < high { let mid = low + (high - low) / 2 + 1;
                if packed(mid, context, 1) <= quota { low = mid; } else { high = mid - 1; }
            }
            low
        };
        println!("{name}: mark_bytes_per_rank={:?}", geometry.ranks.iter().map(|r| r.retained_mark_bytes).collect::<Vec<_>>());
        if id == "deepseek_v4" {
            let cfg = cuteafd_loader_deepseek::families::deepseek_v4::DeepseekV4Config::read(&checkpoint.snapshot, stages)?;
            let heads = cuteafd_loader_deepseek::serving_capacity::deepseek_v4_cache_geometry(&cfg, 2, 4096, stages)?;
            let bytes: u64 = heads.ranks.iter().map(|rank| rank.retained_mark_bytes).sum();
            let slots = mark_slots_with_host(concurrency, entries, bytes, budget, false);
            println!("{name}: TP2 Heads host-off follow-up: slots={slots}->2 requires multi-replica host restore; freed_GiB_per_GPU={:?}",
                heads.ranks.iter().map(|rank| (slots - 2) as f64 * rank.retained_mark_bytes as f64 / gib).collect::<Vec<_>>());
        }
        let rank_marks = geometry.ranks.iter().map(|r| format!("{:.3}", r.retained_mark_bytes as f64 / (1 << 20) as f64)).collect::<Vec<_>>().join("/");
        println!("| {name} | {attention} | {concurrency} | {context} | {rank_marks} | {old_slots}/{new_slots} | {:.3}/{:.3} | {gain} | {:.3}/{:.3} | {}/{} | {}/{} |",
            (mark * old_slots) as f64 / gib, (mark * new_slots) as f64 / gib, old_quota as f64 / gib, new_quota as f64 / gib,
            old_capacity(old_quota, context), host.conversations(new_quota, context, chunk),
            old_capacity(old_quota, 50_000), host.conversations(new_quota, 50_000, chunk));
    }
    Ok(())
}

#[test]
fn glm_tied_embedding_keeps_device_owner_in_shared_admission() {
    use cuteafd_core::memory_layout::Category;
    let mut config = glm5_config();
    config["tie_word_embeddings"] = json!(true);
    let dir = snapshot(config, &glm5_tensors(|name, n, k| fp8(name, n, k, None)));
    let report = plan(dir.path(), &PlanOptions { layout: Some(layout::LayoutOptions {
        rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], context_tokens: 65536, glm5_drafter_disabled: true,
        host_embedding: true, host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default()
    }), ..sparks(4) }).unwrap();
    assert!(!report.fits);
    assert!(report.placement_supported, "{:?}", report.hints);
    let memory = report.memory_layout.unwrap();
    assert!(memory.notes.iter().any(|note| note.contains("GPU residency retained")));
    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    let cfg = cuteafd_loader_glm5::families::glm5::GlmDsaConfig::from_hf(&checkpoint.config).unwrap();
    let mut weights = cuteafd_loader_glm5::placement::families::glm5::weights::WeightInventory::from_checkpoint(
        &checkpoint, 1, cfg.layers, None, true, false,
        cuteafd_loader_placement::placement::planner::EmbeddingHome::Device(0)).unwrap();
    weights.add_rotary(65536, cfg.qk_rope_head_dim).unwrap();
    let embedding = weights.owners.iter().find(|owner| owner.allocation.id == "glm.weights.embedding").unwrap();
    assert_eq!(embedding.allocation.location, cuteafd_loader_placement::placement::planner::Location::coordinator(0));
    let arenas = weights.coordinator_arenas().unwrap();
    assert_eq!(arenas[0].view(&embedding.allocation.id).unwrap().bytes() as u64, embedding.allocation.bytes);
    testing::assert_weight_arena_items(&memory.devices[0], &arenas.iter()
        .map(|arena| (arena, cuteafd_core::memory_layout::MemoryKind::Weights)).collect::<Vec<_>>());
    assert!(!memory.devices[0].items.iter().any(|item| item.category == Category::Embedding
        || item.group == "GLM target weights"));
    assert!(report.host_ledger.is_none());
}

#[test]
fn step5_auto_pool_and_count_admission_preserve_one_recipe() {
    // This tests the shared Step5 pool/count contract, not EXL3 storage.
    // The complete official FP8 fixture preserves the real planner path
    // without rebuilding the 371k-tensor EXL3 census for all four options.
    let dir = cuteafd_loader_step5::plan::families::step5::tests::snapshot("fp8");
    let manifest = testing::step5_native_manifest(dir.path());
    let options = PlanOptions { draft_ownership: Some(spec::DraftOwnership::None),
        layout: Some(layout::LayoutOptions {
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2], context_tokens: 262_144, prefix_slots: None,
            host_cache_bytes: Some(0), host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            workspace_manifest: Some(manifest), ..Default::default()
        }), ..sparks(6) };
    let unset = plan_spark_count(dir.path(), &options, 6, Some(6)).unwrap();
    // Retain the public path entry above, but reuse the complete immutable
    // checkpoint inventory across the remaining options.
    let input = BudgetedPlanInput::open(dir.path()).unwrap();
    let mut zero = options.clone();
    zero.layout.as_mut().unwrap().pool_tokens = Some(0);
    let automatic = input.plan_spark_count(&zero, 6, Some(6)).unwrap();
    assert!(automatic.wip_launchable(), "{}", render(&automatic));
    assert_eq!(automatic.memory_layout.as_ref().unwrap().pool_tokens,
        unset.memory_layout.as_ref().unwrap().pool_tokens);
    assert_eq!(automatic.prefill_unit_rows, unset.prefill_unit_rows);
    // One typed refusal: the first solve's, not a smaller-prefill-reserve retry.
    zero.layout.as_mut().unwrap().pool_tokens = Some(64);
    let direct = input.plan(&zero).unwrap();
    let counted = input.plan_spark_count(&zero, 6, Some(6)).unwrap();
    assert!(!counted.wip_launchable());
    assert_eq!(direct.prefill_unit_rows, counted.prefill_unit_rows);
    for hint in &direct.hints {
        assert!(counted.hints.iter().any(|other| other.what == hint.what), "{:?}", counted.hints);
    }
    assert!(!counted.hints.iter().any(|hint| hint.what.contains("reserve does not fit")));
}

#[test]
fn glm_auto_pool_and_count_admission_preserve_one_recipe() {
    let dir = snapshot(glm5_config(), &glm5_tensors(|name, n, k| fp8(name, n, k, None)));
    let options = PlanOptions { layout: Some(layout::LayoutOptions {
        rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], context_tokens: 65536, glm5_drafter_disabled: true,
        host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), host_cache_bytes: Some(0),
        ..Default::default()
    }), ..sparks(4) };
    let unset = plan_spark_count(dir.path(), &options, 4, Some(4)).unwrap();
    let mut zero = options.clone();
    zero.layout.as_mut().unwrap().pool_tokens = Some(0);
    let automatic = plan_spark_count(dir.path(), &zero, 4, Some(4)).unwrap();
    assert!(automatic.wip_launchable(), "{}", render(&automatic));
    assert_eq!(automatic.memory_layout.as_ref().unwrap().pool_tokens,
        unset.memory_layout.as_ref().unwrap().pool_tokens);
    assert_eq!(automatic.prefill_unit_rows, unset.prefill_unit_rows);
    zero.layout.as_mut().unwrap().pool_tokens = Some(64);
    let input = crate::plan::open(dir.path()).unwrap();
    assert!(input.family_model().unwrap().contract_admission());
    let direct = plan(dir.path(), &zero).unwrap();
    let counted = plan_spark_count(dir.path(), &zero, 4, Some(4)).unwrap();
    assert!(!counted.wip_launchable());
    assert!(!direct.placement_supported);
    assert!(direct.host_ledger.is_none());
    assert!(counted.host_ledger.is_none());
    assert!(counted.prefill_reserve_rows.is_none());
    assert_eq!(serde_json::to_value(&direct.hints[0]).unwrap(), serde_json::to_value(&counted.hints[0]).unwrap());
    assert_eq!(direct.prefill_unit_rows, counted.prefill_unit_rows);
    for hint in &direct.hints {
        assert!(counted.hints.iter().any(|other| other.what == hint.what));
    }
    assert!(!counted.hints.iter().any(|hint| hint.what.contains("reserve does not fit")));
}

#[test]
fn qwen_auto_pool_normalization_keeps_one_admission_and_its_refusal() {
    let (dir, mut options, _, _) = cuteafd_loader_qwen3_5::families::qwen3_5::tests::native_planner_fixture();
    options.layout.as_mut().unwrap().pool_tokens = None;
    let unset = plan(dir.path(), &options).unwrap();
    assert!(unset.wip_launchable(), "{}", render(&unset));
    let automatic_pool = unset.memory_layout.as_ref().unwrap().pool_tokens;
    assert!(automatic_pool >= 262144, "{automatic_pool}");
    let mut zero = options.clone();
    zero.layout.as_mut().unwrap().pool_tokens = Some(0);
    let automatic = plan(dir.path(), &zero).unwrap();
    // An unset POOL_TOKENS and the launcher's explicit zero name one pool, one
    // prefill shape and one admission.
    assert_eq!(automatic.memory_layout.as_ref().unwrap().pool_tokens, automatic_pool);
    assert_eq!(automatic.prefill_unit_rows, unset.prefill_unit_rows);
    assert_eq!(automatic.prefill_waves, unset.prefill_waves);
    zero.layout.as_mut().unwrap().pool_tokens = Some(64);
    let small = plan(dir.path(), &zero).unwrap();
    assert!(small.wip_launchable(), "{}", render(&small));
    assert_eq!(small.phase_ledger.as_ref().unwrap().served_context_tokens, 64);
    zero.layout.as_mut().unwrap().context_tokens = 262144;
    let refused = plan(dir.path(), &zero).unwrap();
    assert!(!refused.wip_launchable());
    // An explicit context pin preserves the typed refusal instead of a second
    // solve with a smaller prefill reserve.
    assert!(refused.hints.iter().any(|hint| hint.what.contains("native placement refused")
            && hint.what.contains("cannot hold selected context")), "{}", render(&refused));
    assert!(!refused.hints.iter().any(|hint| hint.what.contains("reserve does not fit")));
}

#[test]
fn mimo_auto_pool_and_count_admission_preserve_one_recipe() {
    let dir = snapshot_tp(mimo_flash_mopd_config(), &mimo_flash_mopd_tensors(), Some(4));
    let options = PlanOptions { layout: Some(layout::LayoutOptions {
        rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], context_tokens: 65536,
        host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), host_cache_bytes: Some(0),
        ..Default::default()
    }), ..sparks(4) };
    let unset = plan_spark_count(dir.path(), &options, 4, Some(4)).unwrap();
    assert!(unset.wip_launchable(), "{}", render(&unset));
    let automatic_pool = unset.memory_layout.as_ref().unwrap().pool_tokens;
    let mut zero = options.clone();
    zero.layout.as_mut().unwrap().pool_tokens = Some(0);
    let automatic = plan_spark_count(dir.path(), &zero, 4, Some(4)).unwrap();
    assert_eq!(automatic.memory_layout.as_ref().unwrap().pool_tokens, automatic_pool);
    assert_eq!(automatic.prefill_unit_rows, unset.prefill_unit_rows);
    assert_eq!(automatic.prefill_waves, unset.prefill_waves);
    let direct = plan(dir.path(), &options).unwrap();
    assert_eq!(direct.memory_layout.as_ref().unwrap().pool_tokens, automatic_pool);
    // An explicit pool that cannot hold the selected context is one typed
    // refusal at every candidate count, never a silent context clamp.
    zero.layout.as_mut().unwrap().pool_tokens = Some(64);
    let refused = plan(dir.path(), &zero).unwrap();
    assert!(!refused.fits);
    let typed = refused.hints.iter().find(|hint|
        hint.what.contains("pool 64 cannot hold selected context 65536"))
        .unwrap_or_else(|| panic!("{}", render(&refused))).what.clone();
    assert!(typed.contains("pass a lower explicit context"), "{typed}");
    let counted = plan_spark_count(dir.path(), &zero, 4, Some(4)).unwrap();
    assert!(!counted.wip_launchable());
    assert!(counted.hints.iter().any(|hint| hint.what == typed), "{}", render(&counted));
    assert!(!counted.hints.iter().any(|hint| hint.what.contains("reserve does not fit")));
}

#[test]
fn qwen_explicit_live_decode_plan_refuses_graphs_off() {
    use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
    let (dir, manifest) = qwen4_matrix_snapshot();
    let input = BudgetedPlanInput::open(dir.path()).unwrap();
    for (gpus, head_split) in [(1, false), (2, true)] {
        let options = PlanOptions { layout: Some(layout::LayoutOptions {
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus],
            context_tokens: 8192, prefix_slots: Some(0),
            host_cache_bytes: Some(0), host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            workspace_manifest: Some(manifest.clone()), head_split,
            decode_graphs: false, decode_graph_buckets: BucketsMode::On,
            ..Default::default()
        }), placement: ExpertPlacement::Local, ..Default::default() };
        let refused = input.plan(&options).unwrap();
        assert!(!refused.wip_launchable(), "{}", render(&refused));
        assert!(refused.hints.iter().any(|hint|
            hint.what == "Qwen4 live decode requires DECODE_GRAPHS=on"), "{}", render(&refused));
    }
}

/// `ATTENTION_PLACEMENT=heads` launches without MTP; with native MTP it is priced in full and refused (#863).
#[test]
fn qwen_head_split_launches_without_mtp_and_names_what_it_refuses() {
    use cuteafd_loader_placement::placement::{AttentionPlacement, LayerMode};
    use cuteafd_loader_qwen4::families::qwen4::head_split;
    let (dir, manifest) = qwen4_matrix_snapshot();
    let input = BudgetedPlanInput::open(dir.path()).unwrap();
    // Manifests are cached by path, so the image without the half programs is a file of its own.
    let mut programs: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest).unwrap()).unwrap();
    programs["programs"] = json!([]);
    let without = manifest.with_file_name("PROGRAMS-without-halves.json");
    std::fs::write(&without, programs.to_string()).unwrap();
    programs["programs"] = head_split::programs(cuteafd_core::GqaRowServingLayout::Fp8).into_iter()
        .map(|name| json!({"name": name, "scratch_bytes_at_capacity": {"scratch": 4096}})).collect();
    std::fs::write(&manifest, programs.to_string()).unwrap();
    let options = |attention| PlanOptions { attention_placement: attention, layout: Some(layout::LayoutOptions {
        rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2], context_tokens: 8192, prefix_slots: Some(4),
        host_cache_bytes: Some(0), host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
        workspace_manifest: Some(manifest.clone()), head_split: true, ..Default::default()
    }), placement: ExpertPlacement::Local, ..Default::default() };
    let heads = || options(Some(AttentionPlacement::Heads));
    let refusal = |options: &PlanOptions, expected: &str| {
        let report = input.plan(options).unwrap();
        assert!(!report.wip_launchable(), "{expected} launches: {}", render(&report));
        (report.hints.iter().map(|hint| hint.what.clone()).collect::<Vec<_>>().join("\n"), report)
    };
    // `auto` stays whole layers and keeps running.
    let auto = input.plan(&options(None)).unwrap();
    assert!(auto.placement_supported && auto.attention_placement == AttentionPlacement::Layers, "{}", render(&auto));

    let mut old_image = heads();
    old_image.layout.as_mut().unwrap().workspace_manifest = Some(without);
    assert!(refusal(&old_image, "an old image").0.contains("qwen42_gdn_commit"));

    let report = input.plan(&heads()).unwrap();
    assert!(report.wip_launchable() && report.placement_supported, "{}", render(&report));
    let placement = report.solver_placement.as_ref().expect("the head split is priced");
    assert!(placement.pool_tokens > 0 && placement.layers.iter().all(|layer| layer.mode == LayerMode::HeadSplit), "{}", render(&report));
    assert_eq!(report.attention_placement, AttentionPlacement::Heads);

    // With Sparks offered, every routed layer still fits the two RTX and the launch leaves the Sparks out.
    let mut sparks = heads();
    sparks.placement = ExpertPlacement::Sparks { ranks: 4 };
    let offered = input.plan(&sparks).unwrap();
    assert!(offered.wip_launchable() && offered.spark_expert_world() == 0, "{}", render(&offered));
    sparks.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(1));
    let mut rows = heads();
    rows.layout.as_mut().unwrap().decode_rows = 128;
    rows.layout.as_mut().unwrap().concurrency = 32;
    let mut decoded = heads();
    decoded.layout.as_mut().unwrap().qwen_representation.fp8_projections = true;
    for (options, words) in [(sparks, "EXL3 experts with all routed layers"),
        (rows, "DECODE_ROWS up to 64"), (decoded, "BF16 core only"), (options(Some(AttentionPlacement::Context)), "context")] {
        let (what, report) = refusal(&options, words);
        let what = format!("{what}\n{}", report.config_error.unwrap_or_default());
        assert!(what.contains(words), "{words}: {what}");
    }
}

#[test]
fn qwen_auto_pool_is_one_recipe_and_keeps_its_typed_refusal() {
    let (dir, manifest) = qwen4_matrix_snapshot();
    let options = PlanOptions { layout: Some(layout::LayoutOptions {
        rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], context_tokens: 65536, prefix_slots: Some(0),
        host_cache_bytes: Some(0), host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
        workspace_manifest: Some(manifest), ..Default::default()
    }), placement: ExpertPlacement::Local, ..Default::default() };
    let unset = plan(dir.path(), &options).unwrap();
    assert!(unset.wip_launchable(), "{}", render(&unset));
    // CLI zero and an omitted pool select the same automatic admission.
    let mut zero = options.clone();
    zero.layout.as_mut().unwrap().pool_tokens = Some(0);
    let automatic = plan(dir.path(), &zero).unwrap();
    assert_eq!(automatic.memory_layout.as_ref().unwrap().pool_tokens,
        unset.memory_layout.as_ref().unwrap().pool_tokens);
    assert_eq!((automatic.prefill_unit_rows, automatic.prefill_waves),
        (unset.prefill_unit_rows, unset.prefill_waves));
    // A pool below the compiled context is the recipe's typed refusal, not a
    // smaller-prefill second solve.
    zero.layout.as_mut().unwrap().pool_tokens = Some(1024);
    let refused = plan(dir.path(), &zero).unwrap();
    assert!(!refused.wip_launchable(), "{}", render(&refused));
    assert!(refused.hints.iter().any(|hint|
        hint.what.contains("Qwen admission: pool 1024 cannot hold selected context 65536")),
        "{:?}", refused.hints);
    assert!(!refused.hints.iter().any(|hint| hint.what.contains("reserve does not fit")));
}

#[test]
fn v4_auto_pool_and_count_admission_preserve_one_recipe() {
    let dir = v4_snapshot();
    let options = PlanOptions { layout: Some(layout::LayoutOptions {
        rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], context_tokens: 65536,
        host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), host_cache_bytes: Some(0),
        ..Default::default()
    }), ..sparks(4) };
    let unset = plan_spark_count(dir.path(), &options, 4, Some(4)).unwrap();
    let mut zero = options.clone();
    zero.layout.as_mut().unwrap().pool_tokens = Some(0);
    let automatic = plan_spark_count(dir.path(), &zero, 4, Some(4)).unwrap();
    assert!(automatic.wip_launchable(), "{}", render(&automatic));
    assert_eq!(automatic.memory_layout.as_ref().unwrap().pool_tokens,
        unset.memory_layout.as_ref().unwrap().pool_tokens);
    assert_eq!(automatic.prefill_unit_rows, unset.prefill_unit_rows);
    zero.layout.as_mut().unwrap().pool_tokens = Some(64);
    let direct = plan(dir.path(), &zero).unwrap();
    let counted = plan_spark_count(dir.path(), &zero, 4, Some(4)).unwrap();
    assert!(!counted.wip_launchable());
    assert!(!direct.placement_supported);
    assert!(direct.host_ledger.is_none());
    assert!(counted.host_ledger.is_none());
    assert!(counted.prefill_reserve_rows.is_none());
    assert_eq!(serde_json::to_value(&direct.hints[0]).unwrap(), serde_json::to_value(&counted.hints[0]).unwrap());
    assert_eq!(direct.prefill_unit_rows, counted.prefill_unit_rows);
    for hint in &direct.hints {
        assert!(counted.hints.iter().any(|other| other.what == hint.what));
    }
    assert!(!counted.hints.iter().any(|hint| hint.what.contains("reserve does not fit")));
}

#[test]
fn qwen_auto_mtp_matches_explicit_memory_and_deployment() {
    use spec::DraftOwnership;
    let mut config = qwen4_config(4);
    config["text_config"]["mtp_num_hidden_layers"] = json!(1);
    let dir = snapshot(config, &[t("mtp.layers.0.enorm.weight", "BF16", &[2560])]);
    for ranks in [0, 2] {
        let options = PlanOptions { qwen_auto_mtp: true,
            layout: Some(layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                host_cache_bytes: Some(0), ..Default::default() }), ..sparks(ranks) };
        let auto = plan(dir.path(), &options).unwrap();
        let selected = "mtp";
        assert_eq!(auto.speculator, Some(selected));
        let explicit = plan(dir.path(), &PlanOptions { qwen_auto_mtp: false,
            draft_ownership: Some(DraftOwnership::selected("qwen4", selected)), ..options }).unwrap();
        assert_eq!(serde_json::to_value(&auto.components).unwrap(), serde_json::to_value(&explicit.components).unwrap());
        assert_eq!(serde_json::to_value(&auto.memory_layout).unwrap(), serde_json::to_value(&explicit.memory_layout).unwrap());
        if ranks == 0 {
            let deployment = deployment::DeploymentOptions { rtx_gpus: 1, speculator: "auto".into(), ..Default::default() };
            let resolved = deployment::DeploymentSpec::from_report(&auto, &deployment).unwrap();
            assert_eq!(resolved.speculator, selected);
        }
        assert_eq!(component(&auto, Component::Speculator).status == Status::Disabled, selected == "off");
    }
    for (quant, stages, qualified) in [
        (json!({"quant_method":"exl3"}), 1, true),
        (json!({"quant_method":"exl3"}), 2, true),
        (json!({"quant_method":"fp8"}), 1, true),
        (json!({"quant_method":"nvfp4"}), 1, true),
        (json!({}), 0, false),
        (json!({}), 1, true),
        (json!({"quant_method":"modelopt", "config_groups":{"g":{"weights":{"num_bits":4}}}}), 1, true),
    ] {
        let cfg = json!({"quantization_config":quant, "text_config":{"mtp_num_hidden_layers":stages}});
        assert_eq!(qwen_mtp_layers(&cfg) > 0, qualified);
    }
}

#[test]
fn qwen_auto_mtp_real_inventory_selects_local_without_losing_mtp() {
    let mut config = qwen4_config(4);
    config["text_config"]["mtp_num_hidden_layers"] = json!(1);
    let mut tensors = qwen4_coordinator(&config, true);
    let (mut experts, storage) = qwen4_exl3(5, 4);
    for tensor in &mut experts {
        tensor.0 = tensor.0.replace("model.language_model.layers.4.", "mtp.layers.0.");
    }
    tensors.extend(experts);
    let storage: Value = serde_json::from_str(&serde_json::to_string(&storage).unwrap()
        .replace("model.language_model.layers.4.", "mtp.layers.0.")).unwrap();
    let dir = snapshot(config, &tensors);
    write_quantize_config(dir.path(), &storage);
    let manifest = write_qwen4_exl3_capacities(dir.path(), "45");
    let options = PlanOptions { qwen_auto_mtp: true,
        vision: MediaMode::Off, audio: MediaMode::Off,
        layout: Some(layout::LayoutOptions { workspace_manifest: Some(manifest),
            context_tokens: 32768,
            host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), host_cache_bytes: Some(0),
            prefix_slots: Some(0), ..Default::default() }), ..sparks(2) };
    let input = crate::plan::open(dir.path()).unwrap();
    // Keep this arm genuinely remote: Auto may onboard the complete small
    // fixture now; native MTP stays enabled in either admitted expert world.
    let mut remote = options.clone();
    remote.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
    let spark = input.plan(&remote).unwrap();
    assert!(spark.solver_placement.is_some(), "{}", render(&spark));
    assert_eq!(spark.spark_expert_world(), 2);
    assert_eq!(spark.speculator, Some("mtp"));
    // Inventory is nonzero; the selected expert count is independently local.
    let auto = input.plan_spark_count(&options, 2, Some(0)).unwrap();
    assert!(auto.solver_placement.is_some(), "{}", render(&auto));
    assert!(auto.placement_supported, "{}", render(&auto));
    assert_eq!(auto.spark_ranks, 0);
    assert_eq!(auto.spark_expert_world(), 0);
    assert_eq!(auto.speculator, Some("mtp"));
    let explicit = input.plan_spark_count(&PlanOptions { qwen_auto_mtp: false,
        draft_ownership: Some(spec::DraftOwnership::NativeMtp), ..options.clone() }, 2, Some(0)).unwrap();
    assert_eq!(serde_json::to_value(&auto.components).unwrap(), serde_json::to_value(&explicit.components).unwrap());
    assert_eq!(serde_json::to_value(&auto.memory_layout).unwrap(), serde_json::to_value(&explicit.memory_layout).unwrap());
    for which in [Component::Speculator, Component::SpeculatorExpert] {
        let owner = component(&auto, which);
        assert!(owner.bytes > 0 && owner.status != Status::Disabled, "{which:?}: {owner:?}");
    }
    let deployment = deployment::DeploymentOptions { rtx_gpus: 1, speculator: "auto".into(), ..Default::default() };
    assert_eq!(deployment::DeploymentSpec::from_report(&auto, &deployment).unwrap().speculator, "mtp");

    // The candidate still requests Sparks, but its actual solve puts all experts
    // on RTX. Native draft ownership is identical regardless of that solve.
    let mut onboarded_options = options;
    onboarded_options.layout.as_mut().unwrap().onboard =
        Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(4));
    let onboarded = input.plan(&onboarded_options).unwrap();
    assert!(onboarded.executable(), "{}", render(&onboarded));
    assert_eq!(onboarded.spark_ranks, 2);
    assert_eq!(onboarded.spark_expert_world(), 0);
    assert_eq!(onboarded.speculator, Some("mtp"));
    let explicit = input.plan(&PlanOptions { qwen_auto_mtp: false,
        draft_ownership: Some(spec::DraftOwnership::NativeMtp), ..onboarded_options }).unwrap();
    assert_eq!(serde_json::to_value(&onboarded.components).unwrap(), serde_json::to_value(&explicit.components).unwrap());
    assert_eq!(serde_json::to_value(&onboarded.memory_layout).unwrap(), serde_json::to_value(&explicit.memory_layout).unwrap());
    let resolved = deployment::DeploymentSpec::from_report(&onboarded, &deployment).unwrap();
    assert_eq!(resolved.spark_expert_world, 0);
    assert_eq!(resolved.speculator, "mtp");
}

#[test]
fn mimo_and_qwen_all_onboarded_preserve_media_only_spark_and_refuse_unavailable_worker() {
    use cuteafd_loader_plan::plan::encoder::EncoderKind;
    use cuteafd_core::memory_layout::{Category, DeviceKind};

    let assert_media_only_spark = |report: &PlanReport, gpus: usize, rank: usize| {
        assert!(report.executable(), "{}", render(report));
        let encoder = report.encoder.as_ref().unwrap();
        assert_eq!(encoder.kind, EncoderKind::Spark { rank }, "{}", render(report));
        let sparks: Vec<_> = report.memory_layout.as_ref().unwrap().devices.iter()
            .filter(|device| device.kind == DeviceKind::Spark).collect();
        assert_eq!(sparks.len(), 1, "{}", render(report));
        let device = sparks[0];
        assert_eq!(device.index as usize, rank);
        assert!(device.items.iter().all(|item| item.category != Category::Experts), "{:?}", device.items);
        assert!(device.items.iter().any(|item| item.category == Category::Runtime && item.bytes > 0), "{:?}", device.items);
        assert_eq!(device.items.iter().filter(|item| item.group.starts_with("vision")).map(|item| item.bytes).sum::<u64>(),
            encoder.admitted_bytes());
        let deployment_options = cuteafd_loader_plan::plan::deployment::DeploymentOptions { rtx_gpus: gpus, ..Default::default() };
        let deployment = cuteafd_loader_plan::plan::deployment::DeploymentSpec::from_report(report, &deployment_options).unwrap();
        let json = serde_json::to_value(&deployment).unwrap();
        assert_eq!(json["spark_ranks"], 1);
        assert_eq!(json["spark_expert_world"], 0);
        assert_eq!(json["roles"], json!([]));
        assert_eq!(json["peers"], json!([]));
        let roles = json["spark_roles"].as_array().unwrap();
        assert_eq!(roles.len(), 1);
        assert_eq!(roles[0]["rank"], rank);
        assert_eq!(roles[0]["experts"], false);
        assert_eq!(roles[0]["layers"], json!([]));
        assert_eq!(roles[0]["encoder"]["kind"], json!({"kind": "spark", "rank": rank}));
    };

    // 1. MiMo V2 all-onboarded + vision-at-spark:0
    let mut mimo_cfg = mimo_flash_mopd_config();
    mimo_cfg["vision_config"] = json!({"depth":28,"hidden_size":1280,"intermediate_size":4608,
        "num_heads":32,"num_key_value_heads":8,"out_hidden_size":4096,"patch_size":16,
        "temporal_patch_size":2,"spatial_merge_size":2,"hidden_act":"silu"});
    let mut mimo_tensors = mimo_flash_mopd_tensors();
    mimo_tensors.push(t("visual.patch_embed.proj.weight", "BF16", &[1280, 3, 2, 16, 16]));
    let mimo_dir = snapshot_tp(mimo_cfg, &mimo_tensors, Some(4));
    let mimo_manifest = mimo_dir.path().join("spark-free-tp1.json");
    std::fs::write(&mimo_manifest, serde_json::to_vec(&json!({"layouts": {"tp1": {
        "input": "bf16", "tp": 1, "hidden": 4096, "experts": 256, "top_k": 8,
        "intermediate": 2048, "slice": 2048, "weights": "mxfp4",
        "abi_version":7,"projection":"bf16","activation":"silu_bf16_product","swiglu_limit":0.0,"swiglu_alpha":1.0,"swiglu_beta":0.0,"capacities": [{"capacity": 4096, "scratch_bytes": 671_354_880}]
    }}})).unwrap()).unwrap();
    let mimo_base = PlanOptions {
        vision: MediaMode::Spark(Some(0)),
        layout: Some(layout::LayoutOptions {
            host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES],
            pool_tokens: Some(32768),
            context_tokens: 32768,
            concurrency: 4,
            mimo_expert_manifest: Some(mimo_manifest),
            onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(1)),
            ..Default::default()
        }),
        ..sparks(1)
    };
    let mimo_report = plan(mimo_dir.path(), &mimo_base).unwrap();
    assert_media_only_spark(&mimo_report, 1, 0);
    let mimo_unavail = plan(mimo_dir.path(), &PlanOptions { placement: ExpertPlacement::Local, ..mimo_base }).unwrap();
    assert!(!mimo_unavail.executable(), "{}", render(&mimo_unavail));
    assert!(mimo_unavail.hints.iter().any(|h| h.what.contains("vision-only Spark workers are not supported")),
        "{:?}", mimo_unavail.hints);

    // 2. Qwen4 all-onboarded + vision-at-spark:0
    let mut qwen4_cfg = qwen4_config(1);
    qwen4_cfg["vision_config"] = json!({"depth":27,"hidden_size":1152,"intermediate_size":4304,
        "num_heads":16,"num_position_embeddings":2304,"out_hidden_size":2560,
        "patch_size":16,"temporal_patch_size":2,"spatial_merge_size":2,
        "hidden_act":"gelu_pytorch_tanh","deepstack_visual_indexes":[]});
    let (mut qwen4_tensors, qwen4_manifest) = qwen4_exl3(1, 4);
    qwen4_tensors.extend(qwen4_coordinator(&qwen4_cfg, false));
    qwen4_tensors.extend([
        t("model.visual.patch_embed.proj.weight", "BF16", &[1152, 3, 2, 16, 16]),
        t("model.visual.patch_embed.proj.bias", "BF16", &[1152]),
        t("model.visual.blocks.0.norm1.weight", "BF16", &[1152]),
        t("model.visual.blocks.0.norm1.bias", "BF16", &[1152]),
    ]);
    let qwen4_dir = snapshot(qwen4_cfg, &qwen4_tensors);
    write_quantize_config(qwen4_dir.path(), &qwen4_manifest);
    let qwen4_base = PlanOptions {
        vision: MediaMode::Spark(Some(0)),
        layout: Some(layout::LayoutOptions {
            host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            host_cache_bytes: Some(0),
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES],
            pool_tokens: Some(32768),
            target_pool_tokens: Some(32768),
            onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(1)),
            ..Default::default()
        }),
        ..sparks(1)
    };
    let qwen4_report = plan(qwen4_dir.path(), &qwen4_base).unwrap();
    assert_media_only_spark(&qwen4_report, 1, 0);
    let qwen4_unavail = plan(qwen4_dir.path(), &PlanOptions { placement: ExpertPlacement::Local, ..qwen4_base }).unwrap();
    assert!(!qwen4_unavail.executable(), "{}", render(&qwen4_unavail));
    assert!(qwen4_unavail.hints.iter().any(|h| h.what.contains("vision-only Spark workers are not supported")),
        "{:?}", qwen4_unavail.hints);

    // 3. Qwen3.5 (dense) + vision-at-spark:0
    let (qwen35_dir, mut qwen35_options, _, _) = cuteafd_loader_qwen3_5::families::qwen3_5::tests::native_planner_fixture();
    let mut qwen35_raw: serde_json::Value = serde_json::from_slice(
        &std::fs::read(qwen35_dir.path().join("config.json")).unwrap()).unwrap();
    qwen35_raw["vision_config"] = json!({"depth":27,"hidden_size":1152,"intermediate_size":4304,
        "num_heads":16,"out_hidden_size":4096,"patch_size":16,"temporal_patch_size":2,
        "spatial_merge_size":2,"num_position_embeddings":2304,"in_channels":3,
        "hidden_act":"gelu_pytorch_tanh","deepstack_visual_indexes":[]});
    let mut qwen35_weights: Vec<_> = Checkpoint::open(qwen35_dir.path()).unwrap().tensors.into_iter()
        .map(|tensor| (tensor.meta.name, if tensor.meta.dtype == cuteafd_core::DType::F32 { "F32" } else { "BF16" }, tensor.meta.shape))
        .collect();
    let mut add_tower = |name: &str, shape: &[usize], bias: bool| {
        qwen35_weights.push(t(format!("model.visual.{name}.weight"), "BF16", shape));
        if bias { qwen35_weights.push(t(format!("model.visual.{name}.bias"), "BF16", &[shape[0]])); }
    };
    add_tower("patch_embed.proj", &[1152, 3, 2, 16, 16], true);
    add_tower("pos_embed", &[2304, 1152], false);
    add_tower("merger.norm", &[1152], true);
    add_tower("merger.linear_fc1", &[4608, 4608], true);
    add_tower("merger.linear_fc2", &[4096, 4608], true);
    for layer in 0..27 {
        for (name, shape) in [("norm1", vec![1152]), ("norm2", vec![1152]),
            ("attn.qkv", vec![3456, 1152]), ("attn.proj", vec![1152, 1152]),
            ("mlp.linear_fc1", vec![4304, 1152]), ("mlp.linear_fc2", vec![1152, 4304])] {
            add_tower(&format!("blocks.{layer}.{name}"), &shape, true);
        }
    }
    write_snapshot(qwen35_dir.path(), &qwen35_raw, &qwen35_weights, None);
    qwen35_options.vision = MediaMode::Spark(Some(0));
    qwen35_options.placement = ExpertPlacement::Sparks { ranks: 1 };
    let qwen35_report = plan(qwen35_dir.path(), &qwen35_options).unwrap();
    assert_media_only_spark(&qwen35_report, 1, 0);
    let qwen35_unavail = plan(qwen35_dir.path(), &PlanOptions { placement: ExpertPlacement::Local, ..qwen35_options }).unwrap();
    assert!(!qwen35_unavail.executable(), "{}", render(&qwen35_unavail));
    assert!(qwen35_unavail.hints.iter().any(|h| h.what.contains("vision-only Spark workers are not supported")),
        "{:?}", qwen35_unavail.hints);
}

#[test]
fn qwen4_auto_all_onboarded_re_admits_local_prefill_waves_and_preserves_vision_spark() {
    use encoder::EncoderKind;
    let mut cfg = qwen4_config(1);
    cfg["vision_config"] = json!({"depth":27,"hidden_size":1152,"intermediate_size":4304,
        "num_heads":16,"num_position_embeddings":2304,"out_hidden_size":2560,
        "patch_size":16,"temporal_patch_size":2,"spatial_merge_size":2,
        "hidden_act":"gelu_pytorch_tanh","deepstack_visual_indexes":[]});
    let (mut tensors, manifest) = qwen4_exl3(1, 4);
    tensors.extend(qwen4_coordinator(&cfg, false));
    tensors.extend([
        t("model.visual.patch_embed.proj.weight", "BF16", &[1152, 3, 2, 16, 16]),
        t("model.visual.patch_embed.proj.bias", "BF16", &[1152]),
        t("model.visual.blocks.0.norm1.weight", "BF16", &[1152]),
        t("model.visual.blocks.0.norm1.bias", "BF16", &[1152]),
    ]);
    let dir = snapshot(cfg, &tensors);
    write_quantize_config(dir.path(), &manifest);
    let base = PlanOptions {
        vision: MediaMode::Spark(Some(0)),
        layout: Some(layout::LayoutOptions {
            host_memory: Some(SimulatedHost::raptor().host_ram),
            host_cache_bytes: Some(0),
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES],
            pool_tokens: Some(32768),
            target_pool_tokens: Some(32768),
            onboard: None,
            ..Default::default()
        }),
        ..sparks(2)
    };

    // Auto onboarding places the sole routed layer on RTX while keeping Spark 0 for Vision:
    // planner must re-admit 1 x 4096 local prefill (not 3 x 2752).
    let auto_report = plan(dir.path(), &base).unwrap();
    assert!(auto_report.executable(), "{}", render(&auto_report));
    assert_eq!(auto_report.onboard_layers, Some(1));
    assert_eq!(auto_report.spark_expert_world(), 0);
    assert_eq!(auto_report.encoder.as_ref().map(|e| &e.kind), Some(&EncoderKind::Spark { rank: 0 }));
    assert_eq!(
        (auto_report.prefill_unit_rows, auto_report.prefill_waves, auto_report.prefill_span_rows, auto_report.prefill_transports),
        (Some(4096), Some(1), Some(4096), Some(0)),
        "{}", render(&auto_report)
    );
    let deploy_opts = deployment::DeploymentOptions {
        rtx_gpus: 1,
        peers: vec!["spark0:19441".into(), "spark1:19441".into()],
        ..Default::default()
    };
    let auto_deploy = deployment::DeploymentSpec::from_report(&auto_report, &deploy_opts).unwrap();
    assert_eq!((auto_deploy.spark_ranks, auto_deploy.spark_expert_world), (1, 0));
    assert_eq!((auto_deploy.prefill_unit_rows, auto_deploy.prefill_waves, auto_deploy.prefill_span_rows), (4096, 1, 4096));
    assert!(auto_deploy.peers.is_empty());

    // Explicit PREFILL_WAVES=3 when spark_expert_world == 0 is forced (explicit all-onboard or
    // 0 Sparks) is refused by name with cause & remedy; under Auto with Sparks available shared
    // admission retains remote Spark ownership so Plan == Engine never pairs spark_expert_world == 0
    // with waves > 1.
    let mut bad_all = base.clone();
    bad_all.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(1));
    bad_all.layout.as_mut().unwrap().prefill_lanes = 3;
    bad_all.layout.as_mut().unwrap().prefill_waves = 3;
    let refused_all = plan(dir.path(), &bad_all).unwrap();
    assert!(!refused_all.placement_supported && !refused_all.executable(), "explicit-all-onboard: {}", render(&refused_all));
    assert!(
        refused_all.hints.iter().any(|h| h.what.contains("unsupported prefill shape: 3 waves")
            && h.what.contains("executor supports at most 1 waves")
            && h.what.contains("all 1 routed layers are onboarded")
            && h.how.contains("RTX_EXPERT_LAYERS") && h.how.contains("PREFILL_WAVES=1")),
        "explicit-all-onboard: {:?}", refused_all.hints
    );

    let mut bad_local = base.clone();
    bad_local.placement = ExpertPlacement::Local;
    bad_local.vision = MediaMode::Off;
    bad_local.layout.as_mut().unwrap().prefill_lanes = 3;
    bad_local.layout.as_mut().unwrap().prefill_waves = 3;
    let refused_local = plan(dir.path(), &bad_local).unwrap();
    assert!(!refused_local.placement_supported && !refused_local.executable(), "zero-sparks: {}", render(&refused_local));
    assert!(
        refused_local.hints.iter().any(|h| h.what.contains("unsupported prefill shape: 3 waves")
            && h.what.contains("executor supports at most 1 waves")),
        "zero-sparks: {:?}", refused_local.hints
    );
    let mut auto_3w = base.clone();
    auto_3w.layout.as_mut().unwrap().prefill_lanes = 3;
    auto_3w.layout.as_mut().unwrap().prefill_waves = 3;
    let auto_3w_report = plan(dir.path(), &auto_3w).unwrap();
    assert!(auto_3w_report.executable(), "{}", render(&auto_3w_report));
    assert_eq!(auto_3w_report.onboard_layers, Some(0));
    assert_eq!(auto_3w_report.spark_expert_world(), 2);
    assert_eq!(
        (auto_3w_report.prefill_unit_rows, auto_3w_report.prefill_waves, auto_3w_report.prefill_span_rows),
        (Some(2752), Some(3), Some(8256))
    );

    // Control: RTX_EXPERT_LAYERS=0 retains Spark experts and 3 prefill waves.
    let mut remote = base;
    remote.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
    let remote_report = plan(dir.path(), &remote).unwrap();
    assert!(remote_report.executable(), "{}", render(&remote_report));
    assert_eq!(remote_report.spark_expert_world(), 2);
    assert_eq!(
        (remote_report.prefill_unit_rows, remote_report.prefill_waves, remote_report.prefill_span_rows, remote_report.prefill_transports),
        (Some(2752), Some(3), Some(8256), Some(1))
    );
}

#[test]
fn kimi_and_muse_refuse_host_embedding_before_placement() {
    use cuteafd_loader_kimi_k3::plan::testing::write_kimi_snapshot;
    use cuteafd_loader_placement::plan::testing::write_muse_spark_snapshot;
    for family in ["Kimi", "Muse Spark"] {
        let dir = tempfile::tempdir().unwrap();
        if family == "Kimi" { write_kimi_snapshot(dir.path(), false); }
        else { write_muse_spark_snapshot(dir.path(), &[]); }
        let mut options = sparks(6);
        options.layout = Some(layout::LayoutOptions { host_embedding: true,
            host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default() });
        let report = plan(dir.path(), &options).unwrap();
        assert!(!report.fits);
        assert!(report.hints.iter().any(|hint| hint.what ==
            format!("{family} does not support --embedding-placement host")), "{:?}", report.hints);
        assert!(report.memory_layout.unwrap().devices.is_empty());
    }
}

/// `EXL3_PREFILL=int8` is refused by one check in front of every family's layout (#898): a family without an int8
/// prefill path cannot plan as if nothing had been asked, with Sparks or without. The other values change no plan.
fn check_families_without_int8_prefill_refuse_it(cases: &[(&str, &dyn Fn(&std::path::Path))]) {
    use cuteafd_loader_placement::plan::fitq_prefill::Request;
    let hub = tempfile::tempdir().unwrap();
    for &(family, write) in cases {
        let dir = hub.path().join(format!("models--org--{family}/snapshots/0123"));
        std::fs::create_dir_all(&dir).unwrap();
        write(&dir);
        let input = BudgetedPlanInput::open(&dir).unwrap();
        let why = if family == "deepseek_v41" { "this launch runs no EXL3 experts".into() } else { format!("CuteAFD has none for {family}") };
        for ranks in [0, 2] {
            let report = |request| {
                let options = PlanOptions { placement: ExpertPlacement::from_spark_ranks(ranks),
                    layout: Some(layout::LayoutOptions { rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES],
                        host_memory: Some(SimulatedHost::raptor().host_ram), fitq_prefill: request, ..Default::default() }),
                    ..Default::default() };
                input.plan(&options).unwrap()
            };
            let asked = report(Request::Int8);
            assert_eq!(asked.family.as_deref(), Some(family));
            assert!(!asked.executable() && !asked.fits && asked.hints.iter().any(|hint| hint.what == format!("org/{family}: \
                EXL3_PREFILL=int8 needs int8 prefill programs, and {why}; leave EXL3_PREFILL at auto \
                or set it to exact to prefill at 16 bits")), "{family}, {ranks} Sparks: {:?}", asked.hints);
            let [auto, exact] = [Request::Auto, Request::Exact].map(|request| render(&report(request)));
            assert!(auto == exact && !auto.contains("EXL3_PREFILL"), "{family}, {ranks} Sparks: {auto}");
        }
    }
}

#[test]
fn every_family_without_int8_prefill_refuses_it_by_model_name() {
    check_families_without_int8_prefill_refuse_it(&[
        ("qwen4", &|dir| testing::write_snapshot(dir, &qwen4_config(4), &qwen4_coordinator(&qwen4_config(4), false), None)),
        ("kimi_k3", &|dir| write_kimi_snapshot(dir, true)),
    ]);
}

#[test]
fn every_family_without_int8_prefill_refuses_it_mimo_and_muse() {
    check_families_without_int8_prefill_refuse_it(&[
        ("mimo_v2", &|dir| testing::write_snapshot(dir, &mimo_flash_config(), &mimo_flash_tensors(), Some(1))),
        ("muse_spark", &|dir| write_muse_spark_snapshot(dir, &[4])),
    ]);
}

#[test]
fn every_family_without_int8_prefill_refuses_it_deepseek() {
    check_families_without_int8_prefill_refuse_it(&[
        ("deepseek_v4", &|dir| write_v4_snapshot(dir)),
        // V4.1 has one for its MUL1 experts, which this FP8 checkpoint does not have.
        ("deepseek_v41", &|dir| write_v41_snapshot(dir)),
    ]);
}

#[test]
fn every_family_without_int8_prefill_refuses_it_ml4_and_ergo() {
    check_families_without_int8_prefill_refuse_it(&[
        ("mistral_large4", &|dir| write_mistral_large4_snapshot(dir, None, true)),
        ("ergo", &|dir| write_ergo_mc_snapshot(dir)),
    ]);
}

#[test]
fn config_only_kimi_snapshot_does_not_fit() {
    let dir = tempfile::tempdir().unwrap();
    testing::write_snapshot(dir.path(), &testing::kimi_k3_config(), &[], None);
    let report = plan(dir.path(), &sparks(6)).unwrap();
    assert!(report.config_error.is_some());
    assert!(!report.fits);
    assert!(report.memory_layout.is_none());
    assert!(!report.executable());
}

#[test]
fn unreadable_quantization_metadata_does_not_fit() {
    let dir = snapshot_tp(mimo_flash_config(), &mimo_flash_tensors(), Some(1));
    std::fs::write(dir.path().join("hf_quant_config.json"), json!({
        "producer": {"name": "modelopt"}, "quantization": {}
    }).to_string()).unwrap();
    let report = plan(dir.path(), &sparks(4)).unwrap();
    assert!(report.config_error.is_some());
    assert!(!report.fits);
    assert!(report.memory_layout.is_none());
    assert!(!report.executable());
}


#[test]
fn missing_native_wave_program_is_a_named_unsupported_result() {
    let dir = v4_snapshot();
    let manifest = dir.path().join("missing-wave.json");
    std::fs::write(&manifest, json!({"programs":[]}).to_string()).unwrap();
    let options = PlanOptions { layout: Some(layout::LayoutOptions {
        host_memory: Some(SimulatedHost::raptor().host_ram),
        workspace_manifest: Some(manifest), rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES],
        onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)),
        context_tokens: 32768, pool_tokens: Some(32768), ..Default::default()
    }), ..sparks(2) };
    let report = plan_spark_count(dir.path(), &options, 2, Some(2)).unwrap();
    assert!(!report.wip_launchable());
    let reasons = report.hints.iter().map(|h| h.what.as_str()).collect::<Vec<_>>().join("; ");
    assert!(reasons.contains("missing native_experts_dsv4f_w1024_segments in PROGRAMS.json; republish placement inputs"), "{reasons}");
    assert!(!reasons.contains("checkpoint tensors or required package artifacts unavailable"), "{reasons}");
}

#[test]
fn partially_available_mixed_codebook_snapshot_fails_closed_for_kimi_and_muse() {
    use cuteafd_loader_kimi_k3::plan::testing::write_kimi_snapshot;
    use cuteafd_loader_placement::plan::testing::write_muse_spark_snapshot;

    // 1. Kimi: layer 1 shard is readable on disk with .mcg headers, while missing shard
    //    model-00099.safetensors in model.safetensors.index.json indexes layer 2 with .mul1.
    let kimi_dir = tempfile::tempdir().unwrap();
    write_kimi_snapshot(kimi_dir.path(), false);
    let kimi_index_path = kimi_dir.path().join("model.safetensors.index.json");
    let mut kimi_index: Value = serde_json::from_slice(&std::fs::read(&kimi_index_path).unwrap()).unwrap();
    let kimi_map = kimi_index["weight_map"].as_object_mut().unwrap();
    for suffix in ["trellis", "suh", "svh", "mul1"] {
        kimi_map.insert(
            format!("language_model.model.layers.2.block_sparse_moe.experts.0.w1.{suffix}"),
            json!("model-00099.safetensors"),
        );
    }
    std::fs::write(&kimi_index_path, kimi_index.to_string()).unwrap();
    let kimi_ckpt = checkpoint::Checkpoint::open(kimi_dir.path()).unwrap();
    assert!(!kimi_ckpt.missing_shards.is_empty());
    let kimi_err = cuteafd_loader_kimi_k3::plan::families::kimi::classify_routed_codebook(&kimi_ckpt).unwrap_err().to_string();
    assert!(kimi_err.contains("mix MCG and MUL1 codebooks"), "{kimi_err}");
    let kimi_report = plan(kimi_dir.path(), &sparks(6)).unwrap();
    assert!(
        kimi_report.config_error.as_deref().is_some_and(|e| e.contains("mix MCG and MUL1 codebooks")),
        "{:?}", kimi_report.config_error
    );
    assert!(!kimi_report.fits && !kimi_report.executable());

    // 2. Muse Spark: layer 0 shard is readable on disk with .mcg headers, while layers 1..62
    //    are missing shards indexed in model.safetensors.index.json; flip one missing-shard
    //    projection from .mcg to .mul1 (past the first marker) and verify strict rejection.
    let muse_dir = tempfile::tempdir().unwrap();
    write_muse_spark_snapshot(muse_dir.path(), &[0]);
    let muse_index_path = muse_dir.path().join("model.safetensors.index.json");
    let mut muse_index: Value = serde_json::from_slice(&std::fs::read(&muse_index_path).unwrap()).unwrap();
    let muse_map = muse_index["weight_map"].as_object_mut().unwrap();
    let target_mcg = "model.language_model.layers.61.mlp.experts.255.down_proj.mcg";
    let shard = muse_map.remove(target_mcg).expect("missing Muse indexed tail expert");
    muse_map.insert("model.language_model.layers.61.mlp.experts.255.down_proj.mul1".to_string(), shard);
    std::fs::write(&muse_index_path, muse_index.to_string()).unwrap();
    let muse_ckpt = checkpoint::Checkpoint::open(muse_dir.path()).unwrap();
    assert!(!muse_ckpt.missing_shards.is_empty());
    let muse_err = cuteafd_loader_muse_spark::plan::families::muse_spark::classify_routed_codebook(&muse_ckpt).unwrap_err().to_string();
    assert!(muse_err.contains("mix MCG and MUL1 codebooks"), "{muse_err}");
    let muse_report = plan(muse_dir.path(), &sparks(6)).unwrap();
    assert!(
        muse_report.config_error.as_deref().is_some_and(|e| e.contains("mix MCG and MUL1 codebooks")),
        "{:?}", muse_report.config_error
    );
    assert!(!muse_report.fits && !muse_report.executable());
}

#[test]
fn v4_decode_graphs_on_matches_default_and_off_matches_zero_reserve_plan() {
    const CHILD: &str = "CUTEAFD_TEST_V4_DECODE_GRAPHS_CHILD";
    let dir = v4_snapshot();
    let base_opts = |decode_graphs: bool| PlanOptions {
        attention_placement: Some(cuteafd_loader_placement::placement::AttentionPlacement::Heads),
        layout: Some(layout::LayoutOptions {
            host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            host_cache_bytes: Some(0),
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2],
            onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(1)),
            context_tokens: 262_144,
            pool_tokens: Some(262_144),
            prefill_rows: 256,
            decode_graphs,
            ..Default::default()
        }),
        ..sparks(4)
    };
    if let Ok(mode) = std::env::var(CHILD) {
        let on = mode != "off";
        let report = plan(dir.path(), &base_opts(on)).unwrap();
        assert!(report.placement_supported, "{}", render(&report));
        let memory = report.memory_layout.unwrap();
        let reserves: Vec<u64> = memory.devices.iter()
            .filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Rtx)
            .map(|d| d.items.iter().filter(|i| i.group.starts_with("graph reserve")).map(|i| i.bytes).sum())
            .collect();
        if mode == "on" {
            let expected = cuteafd_loader_deepseek::serving_capacity::v4_graphs::v4_reserves(2, true, true).unwrap();
            assert_eq!(reserves, expected);
            assert!(reserves.iter().all(|&b| b > 0));
        } else {
            assert_eq!(reserves, vec![0, 0]);
        }
        println!("LAYOUT={}", serde_json::to_string(&memory).unwrap());
        return;
    }
    let run = |mode: &str, reserve_env: Option<&str>| {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args(["plan::tests::v4_decode_graphs_on_matches_default_and_off_matches_zero_reserve_plan", "--exact", "--nocapture"])
            .args(["--format", "terse"])
            .env(CHILD, mode)
            .env_remove("CUTEAFD_GPU_GRAPH_RESERVE")
            .env_remove("CUTEAFD_GPU_GRAPH_RESERVE_EXTRA")
            .env_remove("CUTEAFD_GPU_GRAPH_RESERVE_EXTRA_CAP");
        if let Some(value) = reserve_env { cmd.env("CUTEAFD_GPU_GRAPH_RESERVE", value); }
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{mode} failed: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap().lines()
            .find_map(|line| line.strip_prefix("LAYOUT=").map(str::to_owned))
            .expect("child layout output")
    };
    let on_layout = run("on", None);
    let off_layout = run("off", None);
    let zero_reserve_layout = run("zero_reserve", Some("0"));
    assert_ne!(on_layout, off_layout);
    assert_eq!(off_layout, zero_reserve_layout, "V4 decode_graphs=off must match GPU_GRAPH_RESERVE=0 plan");
}

#[test]
fn v41_decode_graphs_on_matches_default_and_off_matches_zero_reserve_plan() {
    const CHILD: &str = "CUTEAFD_TEST_V41_DECODE_GRAPHS_CHILD";
    let dir = strict_v41_snapshot(false);
    let base_opts = |decode_graphs: bool| PlanOptions {
        layout: Some(layout::LayoutOptions {
            host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES],
            prefill_rows: 256,
            onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)),
            context_tokens: 262_144,
            pool_tokens: Some(262_144),
            workspace_manifest: v41_workspace(dir.path()),
            decode_graphs,
            ..Default::default()
        }),
        ..sparks(4)
    };
    if let Ok(mode) = std::env::var(CHILD) {
        let on = mode != "off";
        let report = plan(dir.path(), &base_opts(on)).unwrap();
        assert!(report.executable(), "{}", render(&report));
        let lanes = report.decode_lanes;
        let rows = report.decode_rows;
        let memory = report.memory_layout.unwrap();
        let reserve: u64 = memory.devices[0].items.iter()
            .filter(|i| i.group.starts_with("graph reserve"))
            .map(|i| i.bytes).sum();
        if mode == "on" {
            let expected = cuteafd_loader_deepseek::placement::families::deepseek_v41::admission::graph_allowance(1, 0, lanes, rows, true,
                cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::Auto).unwrap().bytes;
            assert_eq!(reserve, expected);
            assert!(reserve > 0);
        } else {
            assert_eq!(reserve, 0);
        }
        println!("LAYOUT={}", serde_json::to_string(&memory).unwrap());
        return;
    }
    let run = |mode: &str, reserve_env: Option<&str>| {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args(["plan::tests::v41_decode_graphs_on_matches_default_and_off_matches_zero_reserve_plan", "--exact", "--nocapture"])
            .args(["--format", "terse"])
            .env(CHILD, mode)
            .env_remove("CUTEAFD_GPU_GRAPH_RESERVE")
            .env_remove("CUTEAFD_GPU_GRAPH_RESERVE_EXTRA")
            .env_remove("CUTEAFD_GPU_GRAPH_RESERVE_EXTRA_CAP");
        if let Some(value) = reserve_env { cmd.env("CUTEAFD_GPU_GRAPH_RESERVE", value); }
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{mode} failed: {}", String::from_utf8_lossy(&out.stderr));
        String::from_utf8(out.stdout).unwrap().lines()
            .find_map(|line| line.strip_prefix("LAYOUT=").map(str::to_owned))
            .expect("child layout output")
    };
    let on_layout = run("on", None);
    let off_layout = run("off", None);
    let zero_reserve_layout = run("zero_reserve", Some("0"));
    assert_ne!(on_layout, off_layout);
    assert_eq!(off_layout, zero_reserve_layout, "V4.1 decode_graphs=off must match GPU_GRAPH_RESERVE=0 plan");
}

/// Regression for #801 Review #2864 I1: V4.1 converts SM120 cuBLAS handles and
/// BLAS initialization through `serving::blas_occupancy`, so both coordinator
/// GPUs must retain them (plus offline CUDA context & native modules and
/// the driver's stream slabs, #899) under `GPU_RESERVE=0` and non-zero `GPU_RESERVE`.
#[test]
fn v41_sm120_blas_occupancy_and_offline_context_persist_under_gpu_reserve_override() {
    use cuteafd_core::memory_policy::MemoryPolicy;
    use cuteafd_loader_placement::{placement::planner::serving::BLAS_INITIALIZATION_OWNER, placement::planner::serving::CUBLAS_HANDLE_OWNER};
    let dir = strict_v41_snapshot(false);
    let input = testing::BudgetedPlanInput::open(dir.path()).unwrap();
    let options = PlanOptions {
        vision: MediaMode::Rtx(Some(0)),
        layout: Some(layout::LayoutOptions {
            host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
            rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2],
            prefill_rows: 256,
            onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)),
            context_tokens: 262_144,
            pool_tokens: Some(262_144),
            workspace_manifest: v41_workspace(dir.path()),
            ..Default::default()
        }),
        ..sparks(4)
    };
    let baseline = input.plan(&options).unwrap();
    assert!(baseline.executable(), "{}", render(&baseline));
    let base_devices = &baseline.memory_layout.as_ref().unwrap().devices;
    let blas_bytes = |items: &[cuteafd_core::memory_layout::Item]| -> (u64, u64) {
        let handles = items.iter().filter(|i| i.group.starts_with(CUBLAS_HANDLE_OWNER)).map(|i| i.bytes).sum();
        let init = items.iter().filter(|i| i.group.starts_with(BLAS_INITIALIZATION_OWNER)).map(|i| i.bytes).sum();
        (handles, init)
    };
    let context_bytes = |items: &[cuteafd_core::memory_layout::Item]| -> u64 {
        items.iter().filter(|i| i.group == "CUDA context" || i.group == "V4.1 native modules")
            .map(|i| i.bytes).sum()
    };
    let slab_bytes = |items: &[cuteafd_core::memory_layout::Item]| -> u64 {
        use cuteafd_loader_deepseek::placement::families::deepseek_v41::streams::{LATE_STREAM_SLABS, STREAM_SLABS};
        items.iter().filter(|i| i.group.starts_with(STREAM_SLABS) || i.group.starts_with(LATE_STREAM_SLABS))
            .map(|i| i.bytes).sum()
    };
    for gpu in 0..2 {
        let (handles, init) = blas_bytes(&base_devices[gpu].items);
        assert!(handles >= 64 << 20 && init == 2 << 20, "gpu{gpu}: baseline BLAS ({handles}, {init})");
        assert!(context_bytes(&base_devices[gpu].items) > 0, "gpu{gpu}: baseline offline context+modules");
        assert!(slab_bytes(&base_devices[gpu].items) >= 40 << 20, "gpu{gpu}: baseline stream slabs");
    }
    for reserve in [0u64, 256 << 20] {
        let overridden = MemoryPolicy { gpu_reserve: Some(reserve), ..Default::default() }
            .scoped(|| input.plan(&options).unwrap());
        assert!(overridden.executable(), "GPU_RESERVE={reserve}: {}", render(&overridden));
        let devices = &overridden.memory_layout.as_ref().unwrap().devices;
        for gpu in 0..2 {
            assert_eq!(blas_bytes(&devices[gpu].items), blas_bytes(&base_devices[gpu].items),
                "gpu{gpu} GPU_RESERVE={reserve}: SM120 cuBLAS handles & BLAS init must persist");
            assert_eq!(context_bytes(&devices[gpu].items), context_bytes(&base_devices[gpu].items),
                "gpu{gpu} GPU_RESERVE={reserve}: offline CUDA context & native modules must persist");
            assert_eq!(slab_bytes(&devices[gpu].items), slab_bytes(&base_devices[gpu].items),
                "gpu{gpu} GPU_RESERVE={reserve}: driver stream slabs must persist");
        }
    }
}

/// Item #1256: every serving family's `plan()` path must refuse an explicit non-zero
/// `HOST_CACHE_BYTES` too small to store one conversation (reporting the exact smallest usable
/// size and `0` to turn it off), accept `0` (off), and accept the reported minimum size.
/// (`lfm3`, `inkling2`, and `inkling2_mini` are verified by their crate-local plan tests, so
/// together all 24 serving families in `family_registry::registry()` are covered.)
#[test]
fn every_serving_family_plan_refuses_undersized_host_cache_and_accepts_zero_and_minimum() {
    const MIB: u64 = 1 << 20;
    const KIB: u64 = 1 << 10;
    struct Case {
        family: &'static str,
        label: &'static str,
        dir: tempfile::TempDir,
        gpus: usize,
        ranks: usize,
        manifest: Option<std::path::PathBuf>,
        base_options: Option<PlanOptions>,
        expected_min_bytes: u64,
    }
    type Builder = Box<dyn FnOnce() -> Case + Send>;
    let builders: Vec<Builder> = vec![
        Box::new(|| {
            let dir = tempfile::tempdir().unwrap();
            cuteafd_loader_muse_glimmer::families::muse_glimmer::testing::fixture(dir.path()).unwrap();
            Case {
                family: "muse_glimmer", label: "muse_glimmer", dir, gpus: 1, ranks: 0, manifest: None,
                base_options: Some(cuteafd_loader_plan::plan::testing::SimCluster::zero_spark(1).plan_options()),
                expected_min_bytes: 512 * MIB,
            }
        }),
        Box::new(|| {
            let (dir, manifest) = cuteafd_loader_minimax_m3::plan::families::minimax::tests::concurrency_matrix_snapshot();
            let mut options = wave_plan_options(dir.path(), 2);
            options.attention_placement = None;
            options.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
            Case {
                family: "minimax_m3", label: "minimax_m3", dir, gpus: 1, ranks: 2,
                manifest: Some(manifest), base_options: Some(options), expected_min_bytes: 512 * MIB,
            }
        }),
        Box::new(|| {
            let dir = tempfile::tempdir().unwrap();
            write_kimi_snapshot(dir.path(), true);
            let manifest = write_kimi_installed_inventory(dir.path(), false);
            // Kimi K3 TP2 mark exceeds 256 MiB (438,840 KiB), so chunk grows to mark_bytes
            // and one conversation needs 1 page chunk + 2 mark chunks = 1,316,520 KiB.
            Case {
                family: "kimi_k3", label: "kimi_k3", dir, gpus: 2, ranks: 6,
                manifest: Some(manifest), base_options: None, expected_min_bytes: 1_316_520 * KIB,
            }
        }),
        Box::new(|| {
            let dir = cuteafd_loader_step5::plan::families::step5::tests::exl3_snapshot();
            let manifest = testing::step5_native_manifest(dir.path());
            testing::install_step5_exl3_rtx_package(&manifest);
            Case {
                family: "step5", label: "step5", dir, gpus: 1, ranks: 4,
                manifest: Some(manifest), base_options: None, expected_min_bytes: 512 * MIB,
            }
        }),
        Box::new(|| {
            Case {
                family: "deepseek_v41", label: "deepseek_v41", dir: strict_v41_snapshot(false),
                gpus: 1, ranks: 3, manifest: None, base_options: None, expected_min_bytes: 512 * MIB,
            }
        }),
        Box::new(|| {
            let dir = tempfile::tempdir().unwrap();
            write_muse_spark_snapshot(dir.path(), &(0..62).collect::<Vec<_>>());
            let manifest = write_muse_exl3_capacities(dir.path());
            // Muse Spark's positional mark exceeds 128 MiB (1 mark per 256 MiB chunk -> 2 mark
            // chunks + 1 page chunk = 768 MiB minimum for one conversation).
            Case {
                family: "muse_spark", label: "muse_spark", dir, gpus: 1, ranks: 4,
                manifest: Some(manifest), base_options: None, expected_min_bytes: 768 * MIB,
            }
        }),
        Box::new(|| {
            let dir = tempfile::tempdir().unwrap();
            write_ergo_mxfp4_snapshot(dir.path());
            let manifest = write_ergo_installed_inventory(dir.path());
            Case {
                family: "ergo", label: "ergo", dir, gpus: 2, ranks: 4,
                manifest: Some(manifest), base_options: None, expected_min_bytes: 512 * MIB,
            }
        }),
        Box::new(|| {
            let dir = tempfile::tempdir().unwrap();
            write_mistral_large4_snapshot(dir.path(), None, true);
            let manifest = write_mistral_large4_matrix_manifest(dir.path());
            Case {
                family: "mistral_large4", label: "mistral_large4", dir, gpus: 1, ranks: 6,
                manifest: Some(manifest), base_options: None, expected_min_bytes: 512 * MIB,
            }
        }),
        Box::new(|| {
            let (dir, manifest) = qwen4_matrix_snapshot();
            Case {
                family: "qwen4", label: "qwen4", dir, gpus: 1, ranks: 0,
                manifest: Some(manifest), base_options: None, expected_min_bytes: 512 * MIB,
            }
        }),
        Box::new(|| {
            let dir = tempfile::tempdir().unwrap();
            let kit_dir = dir.path().join("kit");
            let manifest = cuteafd_loader_qwen4::plan::testing::write_qwen4_moe_fixture(dir.path(), &kit_dir, false).unwrap();
            let mut options = wave_plan_options(dir.path(), 0);
            options.attention_placement = None;
            options.vision = MediaMode::Off;
            let layout = options.layout.as_mut().unwrap();
            layout.context_tokens = 32768;
            layout.prefill_rows = 128;
            layout.native_mtp_layers = 0;
            layout.pool_tokens = Some(32768);
            layout.target_pool_tokens = Some(32768);
            Case {
                family: "qwen4_moe", label: "qwen4_moe", dir, gpus: 1, ranks: 0,
                manifest: Some(manifest), base_options: Some(options), expected_min_bytes: 512 * MIB,
            }
        }),
        Box::new(|| {
            let dir = snapshot(glm5_config(), &glm5_tensors(|name, n, k| fp8(name, n, k, None)));
            Case {
                family: "glm5", label: "glm5", dir, gpus: 1, ranks: 4,
                manifest: None, base_options: None, expected_min_bytes: 512 * MIB,
            }
        }),
        Box::new(|| {
            let flash = glm5_flash_config(2);
            let dir = snapshot(flash.clone(), &glm5_flash_tensors(&flash));
            Case {
                family: "glm5_flash", label: "glm5_flash", dir, gpus: 1, ranks: 4,
                manifest: None, base_options: None, expected_min_bytes: 512 * MIB,
            }
        }),
        Box::new(|| {
            let dir = tempfile::tempdir().unwrap();
            let mut options = glm54_plan_options(dir.path(), |_| "fq4");
            options.vision = MediaMode::Off;
            Case {
                family: "glm54", label: "glm54", dir, gpus: 1, ranks: 4,
                manifest: None, base_options: Some(options), expected_min_bytes: 512 * MIB,
            }
        }),
        Box::new(|| {
            Case {
                family: "deepseek_v4", label: "deepseek_v4", dir: v4_snapshot(), gpus: 1, ranks: 4,
                manifest: None, base_options: None, expected_min_bytes: 512 * MIB,
            }
        }),
        Box::new(|| {
            let dir = snapshot(mimo_flash_config(), &mimo_flash_tensors());
            Case {
                family: "mimo_v2", label: "mimo_v2", dir, gpus: 1, ranks: 4,
                manifest: None, base_options: None, expected_min_bytes: 512 * MIB,
            }
        }),
        Box::new(|| {
            let (dir, options, _, _) = cuteafd_loader_qwen3_5::families::qwen3_5::tests::native_planner_fixture();
            Case {
                family: "qwen3_5", label: "qwen3_5", dir, gpus: 1, ranks: 0,
                manifest: None, base_options: Some(options), expected_min_bytes: 512 * MIB,
            }
        }),
        Box::new(|| {
            let (dir, manifest) = cuteafd_loader_hy4::plan::families::hy4_flash::tests::concurrency_matrix_snapshot();
            let mut options = wave_plan_options(dir.path(), 0);
            options.attention_placement = None;
            Case {
                family: "hy4_flash", label: "hy4_flash", dir, gpus: 2, ranks: 0,
                manifest: Some(manifest), base_options: Some(options), expected_min_bytes: 512 * MIB,
            }
        }),
        Box::new(|| {
            let (dir, manifest) = cuteafd_loader_hy4::plan::families::hy4::tests::concurrency_matrix_snapshot();
            let mut options = wave_plan_options(dir.path(), 4);
            options.attention_placement = None;
            Case {
                family: "hy4", label: "hy4", dir, gpus: 1, ranks: 4,
                manifest: Some(manifest), base_options: Some(options), expected_min_bytes: 512 * MIB,
            }
        }),
        Box::new(|| {
            let (dir, manifest) = cuteafd_loader_ernie55_flash::plan::families::ernie55_flash::tests::concurrency_matrix_snapshot();
            let mut options = wave_plan_options(dir.path(), 0);
            options.attention_placement = None;
            options.draft_ownership = Some(spec::DraftOwnership::None);
            let layout = options.layout.as_mut().unwrap();
            layout.native_mtp_layers = 0;
            layout.decode_graphs = false;
            layout.prefix_slots = None;
            Case {
                family: "ernie55_flash", label: "ernie55_flash", dir, gpus: 2, ranks: 0,
                manifest: Some(manifest), base_options: Some(options), expected_min_bytes: 512 * MIB,
            }
        }),
        Box::new(|| {
            let dir = tempfile::tempdir().unwrap();
            let mut options = ling33_plan_options(
                dir.path(),
                testing::ling33_dense_code_4bpw,
                testing::ling33_expert_code_4bpw,
            );
            options.vision = MediaMode::Off;
            Case {
                // 63 FP32 KDA layers + 63 conv states + 9 CSA open tails = 273,546,000 B/mark (> 256 MiB chunk),
                // so 1 conversation needs 3 chunks (1 KV page chunk + 2 mark chunks) = 820,638,000 B.
                family: "ling33", label: "ling33", dir, gpus: 1, ranks: 2,
                manifest: None, base_options: Some(options), expected_min_bytes: 820_638_000,
            }
        }),
        Box::new(|| {
            let (dir, options) = cuteafd_loader_nemochonk::plan::families::nemochonk::tests::concurrency_matrix_case();
            Case {
                family: "nemochonk", label: "nemochonk", dir, gpus: 1, ranks: 0,
                manifest: None, base_options: Some(options), expected_min_bytes: 512 * MIB,
            }
        }),
    ];

    let plan_refusal_message = |result: &Result<PlanReport, cuteafd_loader_plan::plan::PlanError>| -> Option<String> {
        match result {
            Err(error) => Some(format!("{error:#}")),
            Ok(report) if !report.fits || !report.placement_supported => Some(
                report
                    .hints
                    .iter()
                    .map(|hint| format!("{}: {}", hint.what, hint.how))
                    .collect::<Vec<_>>()
                    .join(" | "),
            ),
            Ok(_) => None,
        }
    };

    let queue = std::sync::Mutex::new(builders.into_iter());
    let seen = std::sync::Mutex::new(std::collections::BTreeSet::new());
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                loop {
                    let Some(build) = ({
                        let mut guard = queue.lock().unwrap();
                        guard.next()
                    }) else {
                        break;
                    };
                    let case = build();
                    let family = case.family;
                    let label = case.label;
                    seen.lock().unwrap().insert(family);
                    let input = crate::plan::open(case.dir.path()).unwrap();
                    let mut options = case.base_options.clone()
                        .unwrap_or_else(|| wave_plan_options(case.dir.path(), case.ranks));
                    options.placement = ExpertPlacement::from_spark_ranks(case.ranks);
                    if family == "kimi_k3" { options.vision = MediaMode::Off; }
                    if family == "step5" {
                        options.draft_ownership = Some(spec::DraftOwnership::None);
                    }
                    let layout = options.layout.as_mut().unwrap();
                    layout.state_slots = None;
                    layout.prefix_slots = None;
                    layout.rtx_bytes = vec![96 << 30; case.gpus];
                    layout.concurrency = 16;
                    layout.mimo_prefix_entries = layout.mimo_prefix_entries.max(8);
                    if let Some(manifest) = &case.manifest {
                        layout.workspace_manifest = Some(manifest.clone());
                    }
                    if family == "deepseek_v41" {
                        layout.workspace_manifest = v41_workspace(case.dir.path());
                        layout.native_mtp_layers = 3;
                        layout.pool_tokens = Some(262_144);
                    } else if family == "kimi_k3" {
                        layout.context_tokens = 262_144;
                        layout.pool_tokens = Some(262_144);
                    } else if family == "step5" {
                        layout.context_tokens = 262_144;
                        layout.pool_tokens = Some(262_144);
                    } else if family == "nemochonk" {
                        layout.native_mtp_layers = 0;
                    }

                    // 1. 0 disables the host prefix cache cleanly.
                    let mut off = options.clone();
                    off.layout.as_mut().unwrap().host_cache_bytes = Some(0);
                    let off_report = input.plan(&off).unwrap_or_else(|e| panic!("{label} HOST_CACHE_BYTES=0 failed: {e:#}"));
                    assert!(
                        off_report.fits && off_report.placement_supported,
                        "{label} HOST_CACHE_BYTES=0 refused: {:?}",
                        off_report.hints
                    );

                    // 2. Explicit 1 B and (min - 1) are refused with the exact minimum and 0-off hint.
                    let min_bytes = case.expected_min_bytes;
                    let expected_min_phrase = format!(
                        "HOST_CACHE_BYTES to at least {}",
                        cuteafd_core::prefix::format_host_cache_bytes(min_bytes)
                    );
                    for bad_bytes in [1u64, min_bytes - 1, min_bytes - MIB] {
                        let expected_size_text = cuteafd_core::prefix::format_host_cache_bytes(bad_bytes);
                        let mut bad = options.clone();
                        bad.layout.as_mut().unwrap().host_cache_bytes = Some(bad_bytes);
                        let bad_result = input.plan(&bad);
                        let msg = plan_refusal_message(&bad_result)
                            .unwrap_or_else(|| panic!("{label} must refuse HOST_CACHE_BYTES={bad_bytes}"));
                        assert!(
                            msg.contains(&expected_size_text)
                                && msg.contains(&expected_min_phrase)
                                && msg.contains("or to 0 to turn it off"),
                            "{label} HOST_CACHE_BYTES={bad_bytes} message mismatch: {msg}"
                        );
                    }

                    // 3. The exact reported minimum size is accepted.
                    let mut at_min = options.clone();
                    at_min.layout.as_mut().unwrap().host_cache_bytes = Some(min_bytes);
                    let min_report = input.plan(&at_min)
                        .unwrap_or_else(|e| panic!("{label} HOST_CACHE_BYTES={min_bytes} failed: {e:#}"));
                    assert!(
                        min_report.fits && min_report.placement_supported,
                        "{label} HOST_CACHE_BYTES={min_bytes} refused: {:?}",
                        min_report.hints
                    );

                    // 4. Auto (`None`) on a 1 GiB host (25% cap = 256 MiB < min) cleanly disables
                    //    the host tier (`0`) rather than refusing as an undersized host quota.
                    let mut small_auto = options.clone();
                    {
                        let small_layout = small_auto.layout.as_mut().unwrap();
                        small_layout.host_cache_bytes = None;
                        small_layout.host_memory = Some((1 << 30, 900 << 20));
                    }
                    let small_result = input.plan(&small_auto);
                    if let Some(msg) = plan_refusal_message(&small_result) {
                        assert!(
                            !msg.contains("can store nothing")
                                && !msg.contains("resolves to zero")
                                && !msg.contains("resolved to zero"),
                            "{label} small-host Auto must disable host tier instead of refusing host quota: {msg}"
                        );
                    }
                    if let Ok(report) = small_result {
                        assert_eq!(
                            report.host_budget_bytes, 0,
                            "{label} small-host Auto must disable host tier (host_budget_bytes == 0)"
                        );
                        // Verify Muse Spark's planner derives device-budgeted mark slots from the
                        // admitted quota (matching HOST_CACHE_BYTES=0), not the 2 host-staging slots.
                        if family == "muse_spark" {
                            let off_note = off_report
                                .memory_layout
                                .as_ref()
                                .and_then(|m| m.notes.iter().find(|n| n.contains("host prefix tier off: retains")))
                                .unwrap_or_else(|| panic!("{label} off report missing host-off mark note"));
                            let small_notes = &report
                                .memory_layout
                                .as_ref()
                                .unwrap_or_else(|| panic!("{label} small-host Auto missing memory_layout"))
                                .notes;
                            assert!(
                                small_notes.iter().any(|n| n == off_note),
                                "{label} small-host Auto must retain exact host-off device marks ({off_note:?}), got {small_notes:?}"
                            );
                        }
                    }
                }
            });
        }
    });

    let seen = seen.into_inner().unwrap();
    let expected: std::collections::BTreeSet<&'static str> = family_registry::registry()
        .iter()
        .map(|f| f.id())
        .filter(|id| !matches!(*id, "dflash2" | "dspark" | "lfm3" | "inkling2" | "inkling2_mini"))
        .collect();
    assert_eq!(seen, expected, "every serving family outside lfm3/inkling2/inkling2_mini must be covered here");
}
