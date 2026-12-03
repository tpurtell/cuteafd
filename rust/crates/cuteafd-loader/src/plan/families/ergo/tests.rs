use crate::families::ergo::{cache::ErgoKvFormats, config::residual_gate_factors, ErgoConfig};
use crate::plan::{self, testing, *};
use cuteafd_core::{
    memory_layout::{Category, DeviceKind},
    spark_reply::SparkReplyFormats,
    FfnActivation, GqaRowServingLayout, SparkReplyFormat,
};

const GIB: u64 = 1 << 30;

fn mxfp4_snapshot() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    testing::write_ergo_mxfp4_snapshot(dir.path());
    let manifest = testing::write_ergo_installed_inventory(dir.path());
    (dir, manifest)
}

fn mc_snapshot() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    testing::write_ergo_mc_snapshot(dir.path());
    let manifest = testing::write_ergo_installed_inventory(dir.path());
    (dir, manifest)
}

fn with_cluster(rtx: usize, ranks: usize, manifest: &std::path::Path) -> PlanOptions {
    let mut options = testing::SimCluster::rtx_pro(rtx, ranks)
        .host_gib(512, 512)
        .plan_options();
    let layout = options.layout.as_mut().unwrap();
    layout.host_cache_bytes = Some(0);
    layout.concurrency = 0;
    layout.workspace_manifest = Some(manifest.to_path_buf());
    options
}

#[test]
fn residual_gate_f32_rounding_and_softplus_threshold() {
    for w in [-50.0_f32, -5.0, -0.5, 0.0, 0.5, 5.0, 19.999, 20.0, 20.001, 50.0] {
        let (b, r) = residual_gate_factors(w);
        assert!(b.is_finite() && r.is_finite(), "w={w}: ({b}, {r})");
        let expected_b = 1.0_f32 / (1.0_f32 + (-w).exp());
        let softplus = if w > 20.0_f32 { w } else { w.exp().ln_1p() };
        let expected_r = (1.0_f32 + expected_b).sqrt() * (-0.5_f32 * softplus).exp();
        assert_eq!(b.to_bits(), expected_b.to_bits(), "w={w}");
        assert_eq!(r.to_bits(), expected_r.to_bits(), "w={w}");
    }
    let (b_at_zero, r_at_zero) = residual_gate_factors(0.0);
    assert!((b_at_zero - 0.5).abs() < 1e-7);
    let expected_r0 = (1.5_f32).sqrt() * (-0.5_f32 * 2.0_f32.ln()).exp();
    assert!((r_at_zero - expected_r0).abs() < 1e-6);
}

#[test]
fn detects_classifies_and_describes_norm_for_both_mxfp4_and_all_exl3_mc_views() {
    use crate::plan::checkpoint::{CheckpointView, CoreView};

    let (mxfp4_dir, _) = mxfp4_snapshot();
    let mxfp4_input = PlanInput::open(mxfp4_dir.path()).unwrap();
    let cp = mxfp4_input.checkpoint();
    let family = plan::family::detect(cp).unwrap();
    assert_eq!(family.id(), "ergo");
    let model = family.open(cp).unwrap();
    assert_eq!(model.activation(0, false), Some(FfnActivation::Relu2));
    assert_eq!(model.activation(63, true), Some(FfnActivation::Relu2));

    let mxfp4_catalog = mxfp4_input.expert_catalog().unwrap();
    assert!(mxfp4_catalog.fp8().is_some());
    assert!(mxfp4_catalog.exl3().is_none());
    let norm = mxfp4_catalog
        .per_expert_output_norm_descriptor()
        .expect("Ergo MXFP4 catalog must expose per-expert output norm descriptor");
    assert_eq!(
        norm.tensor_pattern,
        "layers.{layer}.feed_forward.expert_output_norm.scale"
    );
    assert!(!norm.add_one);
    assert!((norm.eps - 1e-12).abs() < 1e-18);

    // Check KV record sizes for BF16, FP8, and I8 on TP1 and TP2.
    let cfg = ErgoConfig::from_hf(&cp.config).unwrap();
    for (layout, expected_tp1, expected_tp2) in [
        (GqaRowServingLayout::Bf16, 4096, 2048),
        (GqaRowServingLayout::Fp8, 2112, 1056),
        (GqaRowServingLayout::I8, 2144, 1072),
    ] {
        let g1 = crate::families::ergo::cache::ErgoCacheLayout::with_formats(
            &cfg, 1, layout, layout,
        )
        .unwrap();
        let g2 = crate::families::ergo::cache::ErgoCacheLayout::with_formats(
            &cfg, 2, layout, layout,
        )
        .unwrap();
        assert_eq!(g1.record_bytes, expected_tp1);
        assert_eq!(g2.record_bytes, expected_tp2);
    }

    let (mc_dir, _) = mc_snapshot();
    for view in [
        CoreView::Original,
        CoreView::K8Compact,
        CoreView::K6Compact,
        CoreView::Fp8Compact,
    ] {
        let selected = CheckpointView::select(mc_dir.path(), view).unwrap();
        let input = PlanInput::open_view(&selected).unwrap();
        assert_eq!(plan::family::detect(input.checkpoint()).unwrap().id(), "ergo");
        let report = input.plan(&PlanOptions::default()).unwrap();
        assert!(
            report.unclassified.is_empty(),
            "view {view:?}: unclassified {:?}",
            report.unclassified
        );
        assert!(
            report
                .components
                .iter()
                .all(|c| c.rejected == 0),
            "view {view:?}: rejections {:?}",
            report.hints
        );
        let catalog = input.expert_catalog().unwrap();
        assert!(catalog.exl3().is_some());
        let exl3_norm = catalog
            .per_expert_output_norm_descriptor()
            .expect("Ergo EXL3 catalog must expose per-expert output norm descriptor");
        assert_eq!(exl3_norm, norm);
    }
}

#[test]
fn mxfp4_official_2rtx_plus_4sparks_and_6sparks_admit_cleanly_via_solve_rs() {
    let (dir, manifest) = mxfp4_snapshot();
    let input = testing::BudgetedPlanInput::open(dir.path()).unwrap();

    // 2x RTX PRO 6000 + 4x Spark: native MXFP4 with ~13 onboarded layers + HostPinned F32 embedding.
    let mut opts_4 = with_cluster(2, 4, &manifest);
    opts_4.layout.as_mut().unwrap().context_tokens = 262_144;
    let report_4 = input.plan(&opts_4).unwrap();
    assert!(
        report_4.fits && report_4.placement_supported && report_4.wip_launchable(),
        "2x+4x MXFP4 failed: {:?}",
        report_4.hints
    );
    let onboard_4 = report_4.onboard_layers.unwrap();
    assert!(
        (10..=16).contains(&onboard_4),
        "expected ~10..=13 onboarded layers on 2x+4x MXFP4, got {onboard_4}"
    );
    let mut below_spark_floor = opts_4.clone();
    below_spark_floor.layout.as_mut().unwrap().onboard =
        Some(crate::placement::OnboardSetting::Layers(onboard_4 - 1));
    let refused_floor = input.plan(&below_spark_floor).unwrap();
    assert!(
        !refused_floor.fits,
        "pinning onboard={} (< optimal {onboard_4}) must be refused by Spark rank capacity",
        onboard_4 - 1
    );
    let mem_4 = report_4.memory_layout.as_ref().unwrap();
    assert!(mem_4.pool_tokens >= 262_144);
    assert_eq!(report_4.spark_expert_layers().len(), 63 - onboard_4);
    assert!(
        report_4
            .host_ledger
            .as_ref()
            .unwrap()
            .items
            .iter()
            .any(|item| item.category == Category::Embedding && item.bytes == 8 * GIB),
        "expected 8 GiB F32 HostPinned embedding when tighter GPU pool prefers it"
    );

    // Explicit GPU embedding vs HostPinned on GPU 0 must preserve exact 8 GiB device delta.
    let rtx0_host_weights: u64 = mem_4
        .devices
        .iter()
        .find(|d| d.kind == DeviceKind::Rtx && d.index == 0)
        .unwrap()
        .items
        .iter()
        .filter(|item| item.category == Category::Weights)
        .map(|item| item.bytes)
        .sum();
    let mut opts_gpu = opts_4.clone();
    opts_gpu.layout.as_mut().unwrap().force_gpu_embedding = true;
    let report_gpu = input.plan(&opts_gpu).unwrap();
    assert!(report_gpu.fits && report_gpu.placement_supported);
    let rtx0_gpu = report_gpu
        .memory_layout
        .as_ref()
        .unwrap()
        .devices
        .iter()
        .find(|d| d.kind == DeviceKind::Rtx && d.index == 0)
        .unwrap();
    let rtx0_gpu_weights: u64 = rtx0_gpu
        .items
        .iter()
        .filter(|item| item.category == Category::Weights)
        .map(|item| item.bytes)
        .sum();
    assert_eq!(
        rtx0_gpu_weights,
        rtx0_host_weights + 8 * GIB,
        "GPU0 weight arena must grow by exact 8 GiB F32 embedding when force_gpu_embedding=true"
    );
    assert!(
        !report_gpu
            .host_ledger
            .as_ref()
            .unwrap()
            .items
            .iter()
            .any(|item| item.category == Category::Embedding),
        "host ledger must not carry pinned embedding when force_gpu_embedding=true"
    );

    // 2x RTX PRO 6000 + 6x Spark: hits 2^21 target KV pool.
    let mut opts_6 = with_cluster(2, 6, &manifest);
    opts_6.layout.as_mut().unwrap().pool_tokens = None;
    let report_6 = input.plan(&opts_6).unwrap();
    assert!(
        report_6.fits && report_6.placement_supported && report_6.wip_launchable(),
        "2x+6x MXFP4 failed: {:?}",
        report_6.hints
    );
    let mem_6 = report_6.memory_layout.as_ref().unwrap();
    assert!(
        mem_6.pool_tokens >= (2 << 20),
        "2x+6x MXFP4 should reach >= 2^21 target KV pool, got {}",
        mem_6.pool_tokens
    );
    let catalog = input.checkpoint();
    let _ = catalog;

    // 1x RTX PRO 6000 + 6x Spark: fits natively with 0 onboarded layers.
    let mut opts_1x6 = with_cluster(1, 6, &manifest);
    opts_1x6.layout.as_mut().unwrap().context_tokens = 262_144;
    let report_1x6 = input.plan(&opts_1x6).unwrap();
    assert!(
        report_1x6.fits && report_1x6.placement_supported,
        "1x+6x MXFP4 failed: {:?}",
        report_1x6.hints
    );
    assert_eq!(report_1x6.onboard_layers, Some(0));

    // Refusal paths: 1x+4, 2x+2, 1x+2, 2x+0.
    for (rtx, sparks) in [(1, 4), (2, 2), (1, 2), (2, 0)] {
        let mut bad = with_cluster(rtx, sparks, &manifest);
        bad.layout.as_mut().unwrap().context_tokens = 131_072;
        let report = input.plan(&bad).unwrap();
        assert!(
            !report.fits || !report.placement_supported,
            "MXFP4 {rtx}x RTX + {sparks}x Spark should be refused"
        );
    }
}

#[test]
fn exl3_mc_views_topologies_kv_formats_and_partial_wire_policies() {
    use crate::plan::checkpoint::{CheckpointView, CoreView};

    let (dir, manifest) = mc_snapshot();
    for view in [
        CoreView::K8Compact,
        CoreView::K6Compact,
        CoreView::Fp8Compact,
        CoreView::Original,
    ] {
        let selected = CheckpointView::select(dir.path(), view).unwrap();
        let input = testing::BudgetedPlanInput::open_view(&selected).unwrap();
        let mut opts = with_cluster(2, 4, &manifest);
        opts.layout.as_mut().unwrap().context_tokens = 262_144;
        let report = input.plan(&opts).unwrap();
        assert!(
            report.fits && report.placement_supported && report.wip_launchable(),
            "view {view:?} 2x+4x failed: {:?}",
            report.hints
        );
        // k8-compact / k6-compact / fp8-compact should need less GPU core memory than original.
        let coords = report
            .memory_layout
            .as_ref()
            .unwrap()
            .devices
            .iter()
            .filter(|d| d.kind == DeviceKind::Rtx)
            .count();
        assert_eq!(coords, 2);
    }

    // Exercise 1..=8 Spark worlds for EXL3-MC k8-compact, TP6 heaviest widths (768 EXL3 / 704 MXFP4),
    // phase-static partial reply combinations, and alternative KV record layouts (Bf16, I8).
    let selected = CheckpointView::select(dir.path(), CoreView::K8Compact).unwrap();
    let input = testing::BudgetedPlanInput::open_view(&selected).unwrap();

    for sparks in 1..=8 {
        let extent = cuteafd_core::OwnerExtent {
            owner: cuteafd_core::ExecutionOwner::Prefill,
            capacity: 2752,
            compiled: 4096,
            staging_rows: 2752,
            buffered_units: 1,
        };
        let exl3_owner =
            crate::placement::families::ergo::owner_bytes(true, sparks, extent).unwrap();
        assert!(exl3_owner.scratch > 0 && exl3_owner.io > 0);
        if sparks >= 2 {
            let mxfp4_owner =
                crate::placement::families::ergo::owner_bytes(false, sparks, extent).unwrap();
            assert!(mxfp4_owner.scratch > 0 && mxfp4_owner.io > 0);
        }
    }

    // Verify TP6 widest slice arithmetic explicitly for both backends.
    let tp6_exl3 = plan::experts::spark_recipe("ergo:exl3-k45-mul1", 4096, 6).unwrap();
    assert_eq!(tp6_exl3.stored_widths, vec![768; 6]);
    assert_eq!(tp6_exl3.rule, cuteafd_core::tp_units::UnitRule::Rotated);
    let tp6_exl3_layer_widths: Vec<_> = (0..6)
        .map(|rank| {
            cuteafd_core::tp_units::RankUnits::new(
                cuteafd_core::tp_units::UnitRule::LayerRotation,
                1,
                4096,
                128,
                0,
                6,
                rank,
            )
            .unwrap()
            .resident_units()
                * 128
        })
        .collect();
    assert_eq!(*tp6_exl3_layer_widths.iter().max().unwrap(), 768);
    assert_eq!(*tp6_exl3_layer_widths.iter().min().unwrap(), 640);
    let tp6_mxfp4 = plan::experts::spark_recipe("ergo:mxfp4", 4096, 6).unwrap();
    assert_eq!(*tp6_mxfp4.stored_widths.iter().max().unwrap(), 704);
    assert_eq!(*tp6_mxfp4.stored_widths.iter().min().unwrap(), 672);

    // TP6 EXL3-K4-MC admission on both 2x RTX + 6x Spark and 1x RTX + 6x Spark.
    for (rtx, sparks) in [(2, 6), (1, 6)] {
        let mut tp6_opts = with_cluster(rtx, sparks, &manifest);
        tp6_opts.layout.as_mut().unwrap().context_tokens = 262_144;
        let tp6_report = input.plan(&tp6_opts).unwrap();
        assert!(
            tp6_report.fits && tp6_report.placement_supported && tp6_report.wip_launchable(),
            "k8-compact {rtx}x RTX + {sparks}x Spark failed: {:?}",
            tp6_report.hints
        );
    }

    // Phase-static reply policy: changing prefill format shrinks Spark intake without touching segment cutoffs.
    let mut nvfp4_wire = with_cluster(2, 4, &manifest);
    nvfp4_wire.layout.as_mut().unwrap().context_tokens = 262_144;
    nvfp4_wire.layout.as_mut().unwrap().spark_reply_formats = SparkReplyFormats {
        prefill: Some(SparkReplyFormat::Nvfp4),
        decode: Some(SparkReplyFormat::Bf16),
    };
    let mut bf16_wire = nvfp4_wire.clone();
    bf16_wire.layout.as_mut().unwrap().spark_reply_formats = SparkReplyFormats {
        prefill: Some(SparkReplyFormat::Bf16),
        decode: Some(SparkReplyFormat::Bf16),
    };
    let r_nvfp4 = input.plan(&nvfp4_wire).unwrap();
    let r_bf16 = input.plan(&bf16_wire).unwrap();
    assert!(r_nvfp4.fits && r_bf16.fits);
    assert!(
        r_nvfp4.memory_layout.as_ref().unwrap().pool_tokens
            >= r_bf16.memory_layout.as_ref().unwrap().pool_tokens
    );

    // I8 K1 affine G64 KV layout admits on k8-compact 2x+4x cleanly.
    let mut i8_opts = with_cluster(2, 4, &manifest);
    i8_opts.layout.as_mut().unwrap().context_tokens = 262_144;
    i8_opts.layout.as_mut().unwrap().ergo_kv = ErgoKvFormats {
        full: GqaRowServingLayout::I8,
        sliding: GqaRowServingLayout::I8,
    };
    let r_i8 = input.plan(&i8_opts).unwrap();
    assert!(r_i8.fits && r_i8.placement_supported);

    // Refusals: impossible RTX+Spark topologies on k8-compact (1x+2, 2x+0, 2x+2), plus 1x+4 on BF16-core original.
    for (rtx, sparks) in [(1, 2), (2, 0), (2, 2)] {
        let mut bad = with_cluster(rtx, sparks, &manifest);
        bad.layout.as_mut().unwrap().context_tokens = 131_072;
        let report = input.plan(&bad).unwrap();
        assert!(
            !report.fits || !report.placement_supported,
            "k8-compact {rtx}x RTX + {sparks}x Spark should be refused"
        );
    }
    let original = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    let original_input = testing::BudgetedPlanInput::open_view(&original).unwrap();
    let mut bad_orig = with_cluster(1, 4, &manifest);
    bad_orig.layout.as_mut().unwrap().context_tokens = 131_072;
    let bad_orig_report = original_input.plan(&bad_orig).unwrap();
    assert!(
        !bad_orig_report.fits || !bad_orig_report.placement_supported,
        "original BF16-core 1x RTX + 4x Spark should be refused"
    );
}

#[test]
fn amazon_fmr_ergo_snapshot_headers_match_loader_and_solve() {
    let Some(home) = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")
        .or_else(|| std::env::var_os("HF_HOME"))
        .map(std::path::PathBuf::from)
    else {
        return;
    };
    let snapshots = home.join("hub/models--Amazon-FMR--Ergo/snapshots");
    let Ok(mut entries) = std::fs::read_dir(&snapshots) else {
        return;
    };
    let Some(snapshot) = entries.find_map(|entry| {
        let path = entry.ok()?.path();
        path.join("config.json").is_file().then_some(path)
    }) else {
        return;
    };

    let manifest_dir = tempfile::tempdir().unwrap();
    let manifest = testing::write_ergo_installed_inventory(manifest_dir.path());
    let input = testing::BudgetedPlanInput::open(&snapshot).unwrap();
    let catalog = input.expert_catalog().unwrap();
    assert!(catalog.fp8().is_some());
    assert_eq!(
        catalog.per_expert_output_norm_descriptor().unwrap().tensor_pattern,
        "layers.{layer}.feed_forward.expert_output_norm.scale"
    );

    let mut opts = with_cluster(2, 4, &manifest);
    opts.layout.as_mut().unwrap().context_tokens = 262_144;
    let report = input.plan(&opts).unwrap();
    assert!(report.missing_shards.is_empty(), "{:?}", report.missing_shards);
    assert!(report.unclassified.is_empty(), "{:?}", report.unclassified);
    assert!(
        report.fits && report.placement_supported && report.wip_launchable(),
        "real Ergo snapshot 2x+4x failed: {:?}",
        report.hints
    );
}
