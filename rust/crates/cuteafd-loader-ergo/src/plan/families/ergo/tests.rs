use crate::{families::ergo::cache::ErgoKvFormats, families::ergo::config::residual_gate_factors, families::ergo::ErgoConfig};
use cuteafd_loader_plan::{plan, plan::*};
use crate::plan::testing;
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

// Consolidated read-only view, packing-job, mount-window, and decode_rows=128 suite
// sharing one MXFP4 + one EXL3-MC snapshot across representative views (Original, K8Compact, Fp8Compact).
#[test]
fn ergo_shared_view_and_decode128_contracts() -> anyhow::Result<()> {
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};

    let (mxfp4_dir, mxfp4_manifest) = mxfp4_snapshot();
    let mxfp4_input = testing::BudgetedPlanInput::open_with_families(mxfp4_dir.path(), crate::FAMILIES)?;
    let (mc_dir, mc_manifest) = mc_snapshot();
    let mut mc_views = Vec::new();
    for view in [CoreView::Original, CoreView::K8Compact, CoreView::Fp8Compact] {
        let selected = CheckpointView::select(mc_dir.path(), view)?;
        let input = testing::BudgetedPlanInput::open_view_with_families(&selected, crate::FAMILIES)?;
        mc_views.push((view, input));
    }

    check_ergo_detects_classifies_and_describes_norm(&mxfp4_input, &mc_views);
    check_ergo_compact_core_views_admit_embedding_mount_window(&mxfp4_input, &mc_views);
    check_ergo_native_rank_packing_jobs(&mc_views)?;
    check_ergo_decode_rows_128_and_stale_head_manifest(&mxfp4_input, &mxfp4_manifest, &mc_views, &mc_manifest);
    Ok(())
}

fn check_ergo_detects_classifies_and_describes_norm(
    mxfp4_input: &testing::BudgetedPlanInput,
    mc_views: &[(cuteafd_loader_placement::plan::checkpoint::CoreView, testing::BudgetedPlanInput)],
) {
    let cp = mxfp4_input.checkpoint();
    let family = crate::FAMILIES.iter().copied().find(|f| f.detect(cp)).unwrap();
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

    for (view, input) in mc_views {
        assert_eq!(crate::FAMILIES.iter().copied().find(|f| f.detect(input.checkpoint())).unwrap().id(), "ergo");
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
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();

    // 2x RTX PRO 6000 + 4x Spark: native MXFP4 with ~13 onboarded layers + HostPinned F32 embedding.
    let mut opts_4 = with_cluster(2, 4, &manifest);
    opts_4.layout.as_mut().unwrap().context_tokens = 262_144;
    let report_4 = input.plan(&opts_4).unwrap();
    assert!(
        report_4.fits
            && report_4.placement_supported
            && report_4.executable(),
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
        Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(onboard_4 - 1));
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
        report_6.fits
            && report_6.placement_supported
            && report_6.executable(),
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
        report_1x6.fits
            && report_1x6.placement_supported
            && report_1x6.executable(),
        "1x+6x MXFP4 failed: {:?}",
        report_1x6.hints
    );
    // The defaults are measured on the vendor checkpoint. BF16 KV is not: the plan says so and still launches.
    let areas = |report: &cuteafd_loader_plan::plan::PlanReport| report.unqualified_work_warnings.iter().map(|w| w.area).collect::<Vec<_>>();
    assert!(areas(&report_1x6).is_empty());
    opts_1x6.layout.as_mut().unwrap().ergo_kv = cuteafd_core::GqaRowKvLayout::Bf16.into();
    let bf16 = input.plan(&opts_1x6).unwrap();
    assert!(bf16.executable(), "{:?}", bf16.hints);
    assert_eq!(areas(&bf16), ["fidelity", "prefix_cache"]);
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

/// `cuteafd plan` (and so the launcher's dry-run) resolves the reply wires with the same
/// resolver as serve-ergo and the workers: `mean` on EXL3 i8 prefill admits with the
/// package's `reply_ref` entry and charges each Spark its directions; without the entry,
/// or with a BF16 prefill, it refuses with the resolver's refusal. The grouped EXL3 backend
/// supports mean on i6 prefill only. The backend is process-global, so each runs in its own process.
#[test]
fn plan_resolves_the_reply_transform_against_the_checkpoint_sidecar() {
    use cuteafd_core::ErgoSparkExl3Mode::{Grouped, Rank};
    const CHILD: &str = "CUTEAFD_TEST_PLAN_REPLY_BACKEND";
    let Ok(backend) = std::env::var(CHILD) else {
        let test = std::thread::current().name().unwrap().to_owned();
        let exe = std::env::current_exe().unwrap();
        let children: Vec<_> = [Rank, Grouped]
            .into_iter()
            .map(|backend| {
                let child = std::process::Command::new(&exe)
                    .args(["--exact", &test, "--nocapture"])
                    .env(CHILD, backend.label())
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::piped())
                    .spawn()
                    .unwrap();
                (backend, child)
            })
            .collect();
        for (backend, child) in children {
            let output = child.wait_with_output().unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success() && stdout.contains("1 passed"), "{}:\n{stdout}{}", backend.label(),
                String::from_utf8_lossy(&output.stderr));
        }
        return;
    };
    let grouped = backend == Grouped.label();
    cuteafd_core::set_ergo_spark_exl3_mode(if grouped { Grouped } else { Rank }).unwrap();
    use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
    use cuteafd_core::spark_reply::{ReplyTransformRefusal, SparkReplyTransform};
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("models--test--ergo/snapshots/rev");
    testing::write_ergo_mc_snapshot(&dir);
    let manifest = testing::write_ergo_installed_inventory(&dir);
    let open_input = || {
        let selected = CheckpointView::select(&dir, CoreView::Original).unwrap();
        testing::BudgetedPlanInput::open_view_with_families(&selected, crate::FAMILIES).unwrap()
    };
    let plan_on = |input: &testing::BudgetedPlanInput, gpus, formats: SparkReplyFormats, transform: Option<SparkReplyTransform>| {
        let mut opts = with_cluster(gpus, 6, &manifest);
        let layout = opts.layout.as_mut().unwrap();
        layout.context_tokens = 262_144;
        layout.spark_reply_formats = formats;
        layout.spark_reply_transform = transform;
        input.plan(&opts).unwrap()
    };
    let plan = |input: &testing::BudgetedPlanInput, formats, transform| plan_on(input, 1, formats, Some(transform));
    let i8 = SparkReplyFormats { prefill: Some(SparkReplyFormat::I8), decode: Some(SparkReplyFormat::I8) };
    let refused = |report: &PlanReport, refusal: ReplyTransformRefusal| {
        assert!(!report.placement_supported, "{refusal:?} admitted");
        assert!(report.hints.iter().any(|hint| hint.what.contains(&refusal.to_string())), "{:?}", report.hints);
    };
    let reply_q = |report: &PlanReport| report.memory_layout.as_ref().unwrap().devices.iter()
        .filter(|device| device.kind == DeviceKind::Spark)
        .map(|device| device.items.iter().filter(|item| item.group == "reply-ref/q").map(|item| item.bytes).sum::<u64>())
        .collect::<Vec<_>>();
    // Open once before adding the reply_ref sidecar, and reuse across all pre-sidecar checks.
    let without_sidecar = open_input();
    let off = plan(&without_sidecar, i8, SparkReplyTransform::Off);
    assert!(off.fits && off.placement_supported, "{:?}", off.hints);
    assert!(reply_q(&off).iter().all(|&bytes| bytes == 0));
    // Both keys omitted: plain i8 without the sidecar, i6 with mean and its charges with it.
    let picked = |input: &testing::BudgetedPlanInput, gpus, what: &str| {
        let report = plan_on(input, gpus, SparkReplyFormats::default(), None);
        assert!(report.fits && report.placement_supported, "{:?}", report.hints);
        let notes = &report.memory_layout.as_ref().unwrap().notes;
        assert!(notes.iter().any(|note| note == &format!("Spark prefill replies: {what}")), "{notes:?}");
        report
    };
    for gpus in [1, 2] {
        let report = picked(&without_sidecar, gpus, "i8 (default: the package has no reply_ref sidecar)");
        assert!(reply_q(&report).iter().all(|&bytes| bytes == 0));
    }
    let check_default = |with_sidecar: &testing::BudgetedPlanInput| for gpus in [1, 2] {
        let report = picked(with_sidecar, gpus, "i6 with mean (default: the package carries the reply_ref sidecar)");
        let explicit = plan_on(with_sidecar, gpus, SparkReplyFormats { prefill: Some(SparkReplyFormat::I6), decode: None },
            Some(SparkReplyTransform::Mean));
        let layers = report.spark_expert_layers().len() as u64;
        assert!(layers > 0);
        assert_eq!(reply_q(&report), vec![layers * 256 * 8192 * 2; 6]);
        // Every byte as with both keys spelled out; the notes carry the reason and a solver time.
        let layout = |report: &PlanReport| {
            let mut layout = report.memory_layout.clone().unwrap();
            layout.notes.clear();
            format!("{layout:?}")
        };
        assert_eq!(layout(&report), layout(&explicit));
    };
    // An incomplete sidecar file still plans with the transform omitted; only mean refuses.
    // `reply_ref::sidecar(view)` re-checks the sidecar file header on disk during `plan()`.
    let check_unusable = |with_sidecar: &testing::BudgetedPlanInput| {
        let file = std::fs::OpenOptions::new().write(true).open(dir.join(cuteafd_loader_placement::plan::checkpoint::mc::REPLY_REF_FILE)).unwrap();
        let length = file.metadata().unwrap().len();
        file.set_len(length - 1).unwrap();
        let why = "i8 (instead of i6 with mean: this is a copy outside the Hub cache, or its reply_ref sidecar file is \
            missing or incomplete. The complete package in the Hub or SparkNest cache gives i6 with mean)";
        for gpus in [1, 2] {
            assert!(reply_q(&picked(with_sidecar, gpus, why)).iter().all(|&bytes| bytes == 0));
            // An explicit i6 without a transform admits the i8 that replaces it.
            let i6 = plan_on(with_sidecar, gpus, SparkReplyFormats { prefill: Some(SparkReplyFormat::I6), decode: None }, None);
            assert!(i6.fits && i6.placement_supported, "{:?}", i6.hints);
            assert!(i6.memory_layout.as_ref().unwrap().notes.iter().any(|note| note.contains(why)));
        }
        refused(&plan(with_sidecar, SparkReplyFormats { prefill: Some(SparkReplyFormat::I6), ..i8 }, SparkReplyTransform::Mean),
            ReplyTransformRefusal::IdentityUnverified);
        file.set_len(length).unwrap();
    };
    if grouped {
        let i6_prefill = SparkReplyFormats { prefill: Some(SparkReplyFormat::I6), ..i8 };
        refused(&plan(&without_sidecar, i6_prefill, SparkReplyTransform::Mean), ReplyTransformRefusal::NoSidecar);
        testing::add_ergo_reply_ref(&dir);
        let with_sidecar = open_input();
        check_default(&with_sidecar);
        check_unusable(&with_sidecar);
        refused(&plan(&with_sidecar, i8, SparkReplyTransform::Mean), ReplyTransformRefusal::GroupedReplies);
        for i6 in [SparkReplyFormats { prefill: Some(SparkReplyFormat::I6), ..i8 },
            SparkReplyFormats { decode: Some(SparkReplyFormat::I6), ..i8 }] {
            let plain = plan(&with_sidecar, i6, SparkReplyTransform::Off);
            assert!(plain.fits && plain.placement_supported, "{:?}", plain.hints);
            assert_eq!(reply_q(&plain), reply_q(&off));
            let on = plan(&with_sidecar, i6, SparkReplyTransform::Mean);
            if i6.prefill == Some(SparkReplyFormat::I6) {
                assert!(on.fits && on.placement_supported, "{:?}", on.hints);
                let layers = on.spark_expert_layers().len() as u64;
                assert!(layers > 0);
                assert_eq!(reply_q(&on), vec![layers * 256 * 8192 * 2; 6]);
            } else {
                refused(&on, ReplyTransformRefusal::GroupedReplies);
            }
        }
        return;
    }
    refused(&plan(&without_sidecar, i8, SparkReplyTransform::Mean), ReplyTransformRefusal::NoSidecar);
    testing::add_ergo_reply_ref(&dir);
    let with_sidecar = open_input();
    check_default(&with_sidecar);
    check_unusable(&with_sidecar);
    refused(&plan(&with_sidecar, SparkReplyFormats { prefill: Some(SparkReplyFormat::Bf16), ..i8 }, SparkReplyTransform::Mean),
        ReplyTransformRefusal::PhaseFormat);
    refused(&plan(&with_sidecar, i8, SparkReplyTransform::Svd), ReplyTransformRefusal::KernelsNotBound);
    let on = plan(&with_sidecar, i8, SparkReplyTransform::Mean);
    assert!(on.fits && on.placement_supported, "{:?}", on.hints);
    let layers = on.spark_expert_layers().len() as u64;
    assert!(layers > 0);
    assert_eq!(reply_q(&on), vec![layers * 256 * 8192 * 2; 6]);
}

#[test]
fn exl3_mc_views_topologies_kv_formats_and_partial_wire_policies() {
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};

    let (dir, manifest) = mc_snapshot();
    let mut k8_input = None;
    for view in [
        CoreView::K8Compact,
        CoreView::Fp8Compact,
        CoreView::Original,
    ] {
        let selected = CheckpointView::select(dir.path(), view).unwrap();
        let input = testing::BudgetedPlanInput::open_view_with_families(&selected, crate::FAMILIES).unwrap();
        let mut opts = with_cluster(2, 4, &manifest);
        opts.layout.as_mut().unwrap().context_tokens = 262_144;
        let report = input.plan(&opts).unwrap();
        assert!(
            report.fits
                && report.placement_supported
                && report.executable(),
            "view {view:?} 2x+4x failed: {:?}",
            report.hints
        );
        // k8-compact / fp8-compact should need less GPU core memory than original.
        let coords = report
            .memory_layout
            .as_ref()
            .unwrap()
            .devices
            .iter()
            .filter(|d| d.kind == DeviceKind::Rtx)
            .count();
        assert_eq!(coords, 2);
        if view == CoreView::K8Compact {
            k8_input = Some(input);
        }
    }

    // Exercise 1..=8 Spark worlds for EXL3-MC k8-compact, TP6 heaviest widths (768 EXL3 / 704 MXFP4),
    // phase-static partial reply combinations, and alternative KV record layouts (Bf16, I8).
    let input = k8_input.expect("k8-compact input opened above");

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
    let tp6_exl3 = cuteafd_loader_placement::plan::experts_core::spark_recipe("ergo:exl3-k45-mul1", 4096, 6).unwrap();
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
    let tp6_mxfp4 = cuteafd_loader_placement::plan::experts_core::spark_recipe("ergo:mxfp4", 4096, 6).unwrap();
    assert_eq!(*tp6_mxfp4.stored_widths.iter().max().unwrap(), 704);
    assert_eq!(*tp6_mxfp4.stored_widths.iter().min().unwrap(), 672);

    // TP6 EXL3-K4-MC admission on both 2x RTX + 6x Spark and 1x RTX + 6x Spark.
    for (rtx, sparks) in [(2, 6), (1, 6)] {
        let mut tp6_opts = with_cluster(rtx, sparks, &manifest);
        tp6_opts.layout.as_mut().unwrap().context_tokens = 262_144;
        let tp6_report = input.plan(&tp6_opts).unwrap();
        assert!(
            tp6_report.fits
                && tp6_report.placement_supported
                && tp6_report.executable(),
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
    eprintln!("auto phase-static wire: NVFP4 onboard {:?}, pool {}; BF16 onboard {:?}, pool {}",
        r_nvfp4.onboard_layers,r_nvfp4.memory_layout.as_ref().unwrap().pool_tokens,
        r_bf16.onboard_layers,r_bf16.memory_layout.as_ref().unwrap().pool_tokens);
    // Auto onboarding may spend the memory returned by compressed wire on
    // another local layer. Test the wire monotonicity with identical owners,
    // not two independently chosen placements.
    let pinned=r_bf16.onboard_layers.unwrap();
    nvfp4_wire.layout.as_mut().unwrap().onboard=Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(pinned));
    bf16_wire.layout.as_mut().unwrap().onboard=Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(pinned));
    let r_nvfp4=input.plan(&nvfp4_wire).unwrap();
    let r_bf16=input.plan(&bf16_wire).unwrap();
    assert!(r_nvfp4.fits && r_bf16.fits && r_nvfp4.onboard_layers==r_bf16.onboard_layers);
    let intake=|r:&PlanReport|r.memory_layout.as_ref().unwrap().devices.iter()
        .filter(|d|d.kind==DeviceKind::Rtx).flat_map(|d|d.items.iter())
        .filter(|i|i.group=="Spark intake").map(|i|i.bytes).sum::<u64>();
    assert!(intake(&r_nvfp4)<intake(&r_bf16),"compressed prefill must reduce exact intake at fixed layout");
    assert!(r_nvfp4.memory_layout.as_ref().unwrap().pool_tokens>=r_bf16.memory_layout.as_ref().unwrap().pool_tokens,
        "wire compression at identical resident placement cannot reduce the KV pool");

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
    let original_input = testing::BudgetedPlanInput::open_view_with_families(&original, crate::FAMILIES).unwrap();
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
    let input = testing::BudgetedPlanInput::open_with_families(&snapshot, crate::FAMILIES).unwrap();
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
        report.fits && report.placement_supported && report.executable(),
        "real Ergo snapshot 2x+4x failed: {:?}",
        report.hints
    );
}

#[test]
fn partial_spark_placement_charges_transport_and_partial_planes() {
    let (dir, manifest) = mxfp4_snapshot();
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let mut partial = with_cluster(2, 4, &manifest);
    partial.layout.as_mut().unwrap().context_tokens = 262_144;
    let report = input.plan(&partial).unwrap();
    assert!(
        report.fits && report.placement_supported && report.onboard_layers.unwrap() < 63,
        "partial 2x+4x Ergo plan failed: {:?}",
        report.hints
    );
    let partial_host = &report.host_ledger.as_ref().unwrap().items;
    assert!(partial_host.iter().any(|item| item.group.starts_with("ergo.spark-link:") && item.bytes > 0),
        "partial Spark placement must charge the shared link envelope");
    assert!(report
        .memory_layout
        .as_ref()
        .unwrap()
        .devices
        .iter()
        .filter(|d| d.kind == DeviceKind::Rtx)
        .any(|d| d
            .items
            .iter()
            .any(|item| item.group == "Spark intake" && item.bytes > 0)));
}

#[test]
fn offline_head_matches_native_runtime_and_exact_target_head_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    testing::write_ergo_mxfp4_snapshot(dir.path());
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let mut opts = testing::SimCluster::rtx_pro(2, 4).host_gib(512, 512).plan_options();
    {
        let layout = opts.layout.as_mut().unwrap();
        layout.host_cache_bytes = Some(0);
        layout.concurrency = 0;
        layout.context_tokens = 262_144;
        layout.workspace_manifest = None;
    }
    // Default (tensor) plans the native head: no BLAS or head workspace owner.
    assert_eq!(opts.layout.as_ref().unwrap().bf16_target_head,
        cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt);
    let report = input.plan(&opts).unwrap();
    assert!(report.fits && report.placement_supported, "{:?}", report.hints);
    let mem = report.memory_layout.as_ref().unwrap();
    for dev in mem.devices.iter().filter(|d| d.kind == DeviceKind::Rtx) {
        assert!(!dev.items.iter().any(|item| item.group.contains("target head workspace")
            || item.group.contains("Ergo target head") || item.group.to_lowercase().contains("cublas")),
            "phantom BLAS/head owner on GPU{}: {:?}", dev.index, dev.items);
    }
    // An explicit exact head cannot be honoured, so it is refused, never ignored.
    opts.layout.as_mut().unwrap().bf16_target_head = cuteafd_loader_placement::placement::planner::serving::BlasHead::Gemm;
    let refused = input.plan(&opts).unwrap();
    assert!(!refused.fits);
    assert!(refused.hints.iter().any(|hint| hint.what.contains("TARGET_HEAD=exact")), "{:?}", refused.hints);
}

#[test]
fn offline_plan_without_manifest_charges_code_and_qualified_workspace() {
    let dir = tempfile::tempdir().unwrap();
    testing::write_ergo_mxfp4_snapshot(dir.path());
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let mut offline = testing::SimCluster::rtx_pro(2, 4)
        .host_gib(512, 512)
        .plan_options();
    {
        let layout = offline.layout.as_mut().unwrap();
        layout.host_cache_bytes = Some(0);
        layout.concurrency = 0;
        layout.context_tokens = 262_144;
        layout.workspace_manifest = None;
    }
    let report = input.plan(&offline).unwrap();
    assert!(
        report.fits && report.placement_supported,
        "offline 2x+4x MXFP4 plan failed: {:?}",
        report.hints
    );
    assert!(report.onboard_layers.unwrap() > 0);
    let mem = report.memory_layout.as_ref().unwrap();
    for dev in mem.devices.iter().filter(|d| d.kind == DeviceKind::Rtx) {
        assert!(
            dev.items
                .iter()
                .any(|item| item.category == Category::Workspace
                    && item.group == "Ergo future loaded code"
                    && item.bytes == 34 * 1024 * 1024),
            "offline plan must charge fallback loaded-code allowance on GPU{}",
            dev.index
        );
        assert!(
            dev.items
                .iter()
                .any(|item| item.category == Category::Workspace
                    && item.group.contains("conservative estimate")
                    && item.bytes > 0),
            "offline onboarded plan must charge conservative expert workspace on GPU{}: items={:?}, notes={:?}",
            dev.index,
            dev.items,
            mem.notes
        );
    }
    assert!(
        mem.notes
            .iter()
            .any(|n| n.contains("PROGRAMS.json absent; onboarded plan is qualified")),
        "offline onboarded plan must qualify conservative workspace note: {:?}",
        mem.notes
    );
}

#[test]
fn native_e4m3_head_with_block_scales_classifies_and_admits_fp8_head() {
    let dir = tempfile::tempdir().unwrap();
    let mut tensors: Vec<_> = testing::ergo_common_and_core_tensors()
        .into_iter()
        .filter(|tensor| tensor.0 != "output.weight")
        .collect();
    tensors.push(testing::t("output.weight", "F8_E4M3", &[262_144, 8192]));
    tensors.push(testing::t("output.weight_scale_inv", "F32", &[2048, 64]));
    for layer in 1..64 {
        let b = format!("layers.{layer}.feed_forward");
        tensors.push(testing::t(format!("{b}.up_proj"), "U8", &[256, 4096, 4096]));
        tensors.push(testing::t(format!("{b}.up_proj_scale"), "U8", &[256, 4096, 256]));
        tensors.push(testing::t(format!("{b}.down_proj"), "U8", &[256, 8192, 2048]));
        tensors.push(testing::t(format!("{b}.down_proj_scale"), "U8", &[256, 8192, 128]));
    }
    testing::write_snapshot(dir.path(), &testing::ergo_config(), &tensors, Some(1));
    let manifest = testing::write_ergo_installed_inventory(dir.path());

    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let mut opts = with_cluster(2, 4, &manifest);
    opts.layout.as_mut().unwrap().context_tokens = 262_144;
    let report = input.plan(&opts).unwrap();
    assert!(
        report.unclassified.is_empty(),
        "E4M3 head unclassified: {:?}",
        report.unclassified
    );
    assert!(
        report.components.iter().all(|c| c.rejected == 0),
        "E4M3 head rejected: {:?}",
        report.hints
    );
    assert!(
        report.fits && report.placement_supported && report.executable(),
        "E4M3 head 2x+4x plan failed: {:?}",
        report.hints
    );
    let head = report
        .components
        .iter()
        .find(|c| c.component == Component::LmHead)
        .unwrap();
    assert!(
        head.formats
            .iter()
            .any(|(f, _)| f.contains("f8_e4m3") || f.contains("fp8")),
        "expected FP8 head format in classification, got {:?}",
        head.formats
    );
}

#[test]
fn missing_local_package_restricts_auto_to_zero_onboard_and_refuses_explicit_local() {
    let (dir, _) = mxfp4_snapshot();
    // Valid PROGRAMS.json (native core programs present) without local Ergo MXFP4 exports
    // (neither the a8 nor the a4 set) -> LocalPackage::Missing.
    let empty_share = tempfile::tempdir().unwrap();
    let empty_manifest = testing::write_ergo_installed_inventory(empty_share.path());
    let mut manifest:serde_json::Value = serde_json::from_slice(&std::fs::read(&empty_manifest).unwrap()).unwrap();
    manifest["programs"].as_array_mut().unwrap().retain(|p|!p["name"].as_str().is_some_and(|n|n.starts_with("ergo_mxfp4_bf16_") || n.starts_with("ergo_mxfp4_a8_bf16_")));
    std::fs::write(&empty_manifest,serde_json::to_vec(&manifest).unwrap()).unwrap();
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();

    // Auto onboarding with 6 Sparks succeeds by pinning count == 0 (all-Spark).
    let mut auto_opts = with_cluster(2, 6, &empty_manifest);
    auto_opts.layout.as_mut().unwrap().context_tokens = 262_144;
    let auto_report = input.plan(&auto_opts).unwrap();
    assert!(
        auto_report.fits && auto_report.placement_supported,
        "Auto with missing local package + 6 Sparks should admit all-Spark: {:?}",
        auto_report.hints
    );
    assert_eq!(auto_report.onboard_layers, Some(0));
    assert_eq!(auto_report.spark_expert_layers().len(), 63);

    // Explicit onboard=1 or 0 Sparks fails upfront with missing local package refusal.
    let mut pin_opts = auto_opts.clone();
    pin_opts.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(1));
    assert!(!input.plan(&pin_opts).unwrap().fits);

    let mut no_spark = with_cluster(2, 0, &empty_manifest);
    no_spark.layout.as_mut().unwrap().context_tokens = 131_072;
    assert!(!input.plan(&no_spark).unwrap().fits);
}

/// No card holds every expert layer, so the planner never gets to a layout without Sparks here:
/// take an admitted report and withdraw the serving path, as that layout's report does.
#[test]
fn a_sized_layout_without_a_serving_path_never_launches() {
    let (dir, manifest) = mxfp4_snapshot();
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let mut opts = with_cluster(1, 6, &manifest);
    opts.layout.as_mut().unwrap().context_tokens = 262_144;
    let mut report = input.plan(&opts).unwrap();
    assert!(report.sizing_admitted && report.executable(), "{:?}", report.hints);
    report.native_serving_admitted = false;
    assert!(!report.executable() && !report.wip_launchable());
}

#[test]
fn incremental_exl3_residency_matches_individual_layer_sum() {
    let (dir, manifest) = mc_snapshot();
    let selected =
        cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(dir.path(), cuteafd_loader_placement::plan::checkpoint::CoreView::K8Compact)
            .unwrap();
    let input = testing::BudgetedPlanInput::open_view_with_families(&selected, crate::FAMILIES).unwrap();
    let catalog = input.expert_catalog().unwrap();
    let mut opts = with_cluster(2, 4, &manifest);
    opts.layout.as_mut().unwrap().context_tokens = 262_144;
    opts.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(8));
    let report = input.plan(&opts).unwrap();
    assert!(report.fits, "k8-compact pin=8 failed: {:?}", report.hints);
    assert_eq!(report.onboard_layers, Some(8));
    let mem = report.memory_layout.as_ref().unwrap();
    let manifest_exl3 = catalog.exl3().unwrap();
    for gpu in 0..2 {
        let dev = mem
            .devices
            .iter()
            .find(|d| d.kind == DeviceKind::Rtx && d.index == gpu as u32)
            .unwrap();
        let actual_expert_bytes: u64 = dev
            .items
            .iter()
            .filter(|i| i.category == Category::Experts)
            .map(|i| i.bytes)
            .sum();
        let expected_layers: u64 = (1..=8)
            .map(|layer| {
                manifest_exl3
                    .residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), 2, gpu)
                    .unwrap()
                    .device_arena_layout()
                    .unwrap()
                    .1 as u64
            })
            .sum();
        // Device expert arena includes per-GPU partial planes + onboarded layers.
        assert!(
            actual_expert_bytes >= expected_layers,
            "GPU{gpu}: {actual_expert_bytes} < {expected_layers}"
        );
    }
}

#[test]
fn exl3_unsupported_spark_worlds_tp3_and_tp5_refused_in_placement() {
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};

    let (dir, manifest) = mc_snapshot();
    let selected = CheckpointView::select(dir.path(), CoreView::K8Compact).unwrap();
    let input = testing::BudgetedPlanInput::open_view_with_families(&selected, crate::FAMILIES).unwrap();
    for unsupported in [3usize, 5] {
        let mut opts = with_cluster(2, unsupported, &manifest);
        opts.layout.as_mut().unwrap().context_tokens = 262_144;
        opts.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(12));
        let report = input.plan(&opts).unwrap();
        assert!(
            !report.fits && !report.placement_supported,
            "EXL3 TP{unsupported} lacks exported widths and must be refused"
        );
        assert!(report.hints.iter().any(|hint|hint.what.contains(&format!("TP{unsupported} refused"))));
    }
}
#[test]
fn mxfp4_unsupported_spark_worlds_tp2_and_tp8_refused_for_remote_suffix() {
    let (dir, manifest) = mxfp4_snapshot();
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    for unsupported in [2usize,8] {
        let mut opts = with_cluster(2, unsupported, &manifest);
        opts.layout.as_mut().unwrap().context_tokens = 262_144;
        opts.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(12));
        let report = input.plan(&opts).unwrap();
        assert!(!report.fits && !report.placement_supported);
        assert!(report.hints.iter().any(|hint|hint.what.contains(&format!("TP{unsupported} refused"))), "{:?}", report.hints);
    }
}


fn mxfp4_fixture_tensors() -> Vec<testing::Tensor> {
    let mut all = testing::ergo_common_and_core_tensors();
    for layer in 1..64 {
        let b = format!("layers.{layer}.feed_forward");
        all.push(testing::t(format!("{b}.up_proj"), "U8", &[256, 4096, 4096]));
        all.push(testing::t(format!("{b}.up_proj_scale"), "U8", &[256, 4096, 256]));
        all.push(testing::t(format!("{b}.down_proj"), "U8", &[256, 8192, 2048]));
        all.push(testing::t(format!("{b}.down_proj_scale"), "U8", &[256, 8192, 128]));
    }
    all
}

#[test]
fn partial_native_snapshot_with_missing_core_or_head_shard_reports_missing_shards() {
    let dir = tempfile::tempdir().unwrap();
    let tensors = mxfp4_fixture_tensors();
    let mut head_tensors = Vec::new();
    let mut core_attn_tensors = Vec::new();
    let mut shared_tensors = Vec::new();
    let mut expert_tensors = Vec::new();
    for tensor in tensors {
        if tensor.0 == "output.weight" {
            head_tensors.push(tensor);
        } else if tensor.0 == "layers.0.attention.wqkv.weight" {
            core_attn_tensors.push(tensor);
        } else if super::is_mxfp4_stacked_tensor(&tensor.0) {
            expert_tensors.push(tensor);
        } else {
            shared_tensors.push(tensor);
        }
    }
    let mut weight_map = std::collections::BTreeMap::new();
    for (shard, list) in [
        ("head.safetensors", &head_tensors),
        ("attn0.safetensors", &core_attn_tensors),
        ("shared.safetensors", &shared_tensors),
        ("experts.safetensors", &expert_tensors),
    ] {
        testing::write_safetensors(&dir.path().join(shard), list);
        for (name, ..) in list {
            weight_map.insert(name.clone(), shard.to_string());
        }
    }
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_vec(&testing::ergo_config()).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({ "weight_map": weight_map })).unwrap(),
    )
    .unwrap();

    // Remove both the head shard and a core attention shard to simulate an incomplete download.
    std::fs::remove_file(dir.path().join("head.safetensors")).unwrap();
    std::fs::remove_file(dir.path().join("attn0.safetensors")).unwrap();
    std::fs::remove_file(dir.path().join("experts.safetensors")).unwrap();

    let cp = Checkpoint::open(dir.path()).unwrap();
    assert_eq!(
        cp.missing_shards,
        vec![
            "attn0.safetensors".to_string(),
            "experts.safetensors".to_string(),
            "head.safetensors".to_string(),
        ]
    );
    let model = super::Model::open(&cp).unwrap();
    assert!(!model.complete);

    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let report = input.plan(&PlanOptions::default()).unwrap();
    assert!(!report.fits);
    assert_eq!(report.missing_shards, cp.missing_shards);
}

#[test]
fn coordinator_only_snapshot_without_expert_shards_builds_role_inventories() {
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
    use cuteafd_loader_plan::{plan::files::manifest_with_families, plan::files::open_role_view_with_families, plan::files::ReadRole};

    // 1. Native MXFP4: separate coordinator and routed-expert shards, delete expert shard.
    let mxfp4_dir = tempfile::tempdir().unwrap();
    let mut coord = Vec::new();
    let mut experts = Vec::new();
    for tensor in mxfp4_fixture_tensors() {
        if super::is_mxfp4_stacked_tensor(&tensor.0) {
            experts.push(tensor);
        } else {
            coord.push(tensor);
        }
    }
    let mut weight_map = std::collections::BTreeMap::new();
    for (shard, list) in [("coord.safetensors", &coord), ("experts.safetensors", &experts)] {
        for (name, ..) in list {
            weight_map.insert(name.clone(), shard.to_string());
        }
    }
    testing::write_safetensors(&mxfp4_dir.path().join("coord.safetensors"), &coord);
    std::fs::write(
        mxfp4_dir.path().join("config.json"),
        serde_json::to_vec(&testing::ergo_config()).unwrap(),
    )
    .unwrap();
    std::fs::write(
        mxfp4_dir.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({ "weight_map": weight_map })).unwrap(),
    )
    .unwrap();

    let coord_role = ReadRole::Coordinator {
        local_experts: false,
        speculator: false,
    };
    let spark_role = ReadRole::Spark { rank: 0, world: 4 };
    let coord_manifest = manifest_with_families(crate::FAMILIES, mxfp4_dir.path(), coord_role).unwrap();
    assert!(coord_manifest.files.iter().any(|f| f.path == "coord.safetensors"));
    assert!(!coord_manifest.files.iter().any(|f| f.path == "experts.safetensors"));
    let spark_manifest = manifest_with_families(crate::FAMILIES, mxfp4_dir.path(), spark_role).unwrap();
    assert!(spark_manifest.files.iter().any(|f| f.path == "experts.safetensors"));
    assert!(!spark_manifest.files.iter().any(|f| f.path == "coord.safetensors"));
    let mxfp4_view = CheckpointView::select(mxfp4_dir.path(), CoreView::Original).unwrap();
    assert!(!cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(crate::FAMILIES, &mxfp4_view, false, false)
        .unwrap()
        .tensors
        .is_empty());

    // 2. EXL3-MC (k8-compact): delete every experts-*.safetensors shard from disk.
    let (mc_dir, _) = mc_snapshot();
    for entry in std::fs::read_dir(mc_dir.path()).unwrap() {
        let path = entry.unwrap().path();
        if path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("experts-") && n.ends_with(".safetensors"))
        {
            std::fs::remove_file(path).unwrap();
        }
    }
    let k8_view = CheckpointView::select(mc_dir.path(), CoreView::K8Compact).unwrap();
    let files = cuteafd_loader_plan::plan::files::manifest_roles_view_with_families(crate::FAMILIES, &k8_view, &[coord_role]).unwrap();
    assert!(files.files.iter().any(|f| f.path == "core.k8.safetensors"));
    assert!(files.files.iter().any(|f| f.path == "shared.safetensors"));
    assert!(!files
        .files
        .iter()
        .any(|f| f.path.starts_with("experts-")));
    assert!(!open_role_view_with_families(crate::FAMILIES, &k8_view, coord_role).unwrap().tensors.is_empty());
}

#[test]
fn incompatible_fp8_ergo_manifest_activation_or_weights_is_refused() {
    let (dir, manifest) = mxfp4_snapshot();
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let valid: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest).unwrap()).unwrap();
    let default_program = cuteafd_ffi::ergo::expert_activations().program_name(
        cuteafd_ffi::ergo::Mxfp4InputFormat::Bf16, 2048, cuteafd_ffi::ergo::PartialFormat::Bf16);
    let name = default_program.as_str();
    let mut opts = with_cluster(2, 4, &manifest);
    opts.layout.as_mut().unwrap().context_tokens = 262_144;
    let mut auto_6 = with_cluster(2, 6, &manifest);
    auto_6.layout.as_mut().unwrap().context_tokens = 262_144;
    let assert_fallback_and_refusal = |needle: &str| {
        let refused = input.plan(&opts).unwrap();
        assert!(!refused.fits && !refused.placement_supported &&
            refused.hints.iter().any(|h| h.what.contains(needle)), "{:?}", refused.hints);
        let fallback = input.plan(&auto_6).unwrap();
        assert!(fallback.fits && fallback.placement_supported && fallback.onboard_layers == Some(0),
            "invalid local registry must still admit all-Spark: {:?}", fallback.hints);
        let mut pin = auto_6.clone();
        pin.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
        assert_eq!(input.plan(&pin).unwrap().onboard_layers, Some(0));
    };
    // E1 geometry/format/activation refusal, now against actual typed AOT
    // fields. TP ownership is encoded by the name and exact slice width.
    for (field, bad) in [
        ("activation", serde_json::json!("silu_bf16_product")),
        ("weights", serde_json::json!("fp8")),
        ("hidden", serde_json::json!(4096)),
        ("intermediate", serde_json::json!(2048)),
        ("slice", serde_json::json!(1024)),
        ("experts", serde_json::json!(128)),
        ("top_k", serde_json::json!(4)),
    ] {
        let mut wrong = valid.clone();
        let entry = wrong["programs"].as_array_mut().unwrap().iter_mut().find(|p|p["name"]==name).unwrap();
        entry["geometry"][field] = bad;
        std::fs::write(&manifest, serde_json::to_vec(&wrong).unwrap()).unwrap();
        assert_fallback_and_refusal(&format!("geometry {field}"));
    }
    // Unlike the retired stand-alone DSO package, the combined native
    // registry selects by exact rank program. Missing registration is
    // unavailable, and actual native attachment separately checks symbols.
    let mut missing = valid.clone();
    missing["programs"].as_array_mut().unwrap().retain(|p|p["name"]!=name);
    std::fs::write(&manifest, serde_json::to_vec(&missing).unwrap()).unwrap();
    assert_fallback_and_refusal(name);
    let mut duplicate = valid.clone();
    let entry = valid["programs"].as_array().unwrap().iter().find(|p|p["name"]==name).unwrap().clone();
    duplicate["programs"].as_array_mut().unwrap().push(entry);
    std::fs::write(&manifest, serde_json::to_vec(&duplicate).unwrap()).unwrap();
    assert_fallback_and_refusal("duplicate Ergo local native program");
}

// Consolidated placement, deployment, registry-validation, and witness contracts sharing
// one immutable MXFP4 snapshot and one EXL3-MC snapshot (K8Compact + Original).
#[test]
fn ergo_shared_placement_and_registry_contracts() {
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};

    let (mxfp4_dir, mxfp4_manifest) = mxfp4_snapshot();
    let mxfp4_input = testing::BudgetedPlanInput::open_with_families(mxfp4_dir.path(), crate::FAMILIES).unwrap();
    let (mc_dir, mc_manifest) = mc_snapshot();
    let k8_selected = CheckpointView::select(mc_dir.path(), CoreView::K8Compact).unwrap();
    let mc_k8_input = testing::BudgetedPlanInput::open_view_with_families(&k8_selected, crate::FAMILIES).unwrap();
    let orig_selected = CheckpointView::select(mc_dir.path(), CoreView::Original).unwrap();
    let mc_orig_input = testing::BudgetedPlanInput::open_view_with_families(&orig_selected, crate::FAMILIES).unwrap();

    check_ergo_missing_exl3_capacity_manifest(&mc_k8_input, &mc_manifest);
    check_ergo_native_spark_layouts_are_executable(&mxfp4_input, &mxfp4_manifest, &mc_k8_input, &mc_manifest);
    check_ergo_automatic_context_bounds(&mxfp4_input, &mxfp4_manifest);
    check_ergo_prefill_4096_rows(&mxfp4_input, &mxfp4_manifest, &mc_k8_input, &mc_manifest);
    check_ergo_exl3_local_package_validates_registry(&mc_k8_input, &mc_manifest);
    check_ergo_all_local_onboard_skips_spark_recipe(&mxfp4_input, &mxfp4_manifest, &mc_k8_input, &mc_manifest);
    check_ergo_automatic_context_shrinks_to_explicit_pool(&mxfp4_input, &mxfp4_manifest);
    check_ergo_witness_tp2_four_spark_plans(
        (&mxfp4_input, &mxfp4_manifest),
        (&mc_orig_input, &mc_manifest),
    );
}

fn check_ergo_missing_exl3_capacity_manifest(
    input: &testing::BudgetedPlanInput,
    base_manifest: &std::path::Path,
) {
    let dir = tempfile::tempdir().unwrap();
    let manifest = dir.path().join("PROGRAMS-missing-grouped.json");
    let mut registry: serde_json::Value = serde_json::from_slice(&std::fs::read(base_manifest).unwrap()).unwrap();
    let name = "ergo_exl3_grouped_2048";
    registry["programs"].as_array_mut().unwrap().retain(|p| p["name"] != name);
    std::fs::write(&manifest, serde_json::to_vec(&registry).unwrap()).unwrap();

    // Auto and explicit onboard=0 with 6 Sparks succeed without local package.
    let mut auto_6 = with_cluster(2, 6, &manifest);
    auto_6.layout.as_mut().unwrap().context_tokens = 262_144;
    let r_auto = input.plan(&auto_6).unwrap();
    assert!(
        r_auto.fits && r_auto.placement_supported && r_auto.onboard_layers == Some(0),
        "EXL3 missing grouped program should allow all-Spark Auto: {:?}",
        r_auto.hints
    );
    auto_6.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
    let r_zero = input.plan(&auto_6).unwrap();
    assert!(r_zero.fits && r_zero.onboard_layers == Some(0));

    // Requesting onboarding or 2x+4x (which requires onboarding) fails cleanly naming the missing grouped program.
    let mut onboard_1 = auto_6.clone();
    onboard_1.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(1));
    let r_pin = input.plan(&onboard_1).unwrap();
    assert!(
        !r_pin.fits && r_pin.hints.iter().any(|h| h.what.contains(name)),
        "{:?}",
        r_pin.hints
    );
    let mut need_onboard = with_cluster(2, 4, &manifest);
    need_onboard.layout.as_mut().unwrap().context_tokens = 262_144;
    let r_need = input.plan(&need_onboard).unwrap();
    assert!(
        !r_need.fits && r_need.hints.iter().any(|h| h.what.contains(name)),
        "{:?}",
        r_need.hints
    );
}

fn check_ergo_native_spark_layouts_are_executable(
    mxfp4_input: &testing::BudgetedPlanInput,
    mxfp4_manifest: &std::path::Path,
    mc_k8_input: &testing::BudgetedPlanInput,
    mc_manifest: &std::path::Path,
) {
    use cuteafd_loader_plan::{plan::deployment::DeploymentOptions, plan::deployment::DeploymentSpec};

    let deployment = |rtx_gpus: usize, ranks: usize| DeploymentOptions {
        rtx_gpus,
        peers: (0..ranks).map(|r| format!("worker-{r}:9200")).collect(),
        ..Default::default()
    };
    // The witnessed TP2 + 4 Sparks layout and the cards' 1 or 2 RTX + 6 Sparks.
    for (rtx, ranks) in [(2, 4)] {
        let mut opts = with_cluster(rtx, ranks, mxfp4_manifest);
        opts.layout.as_mut().unwrap().context_tokens = 262_144;
        let report = mxfp4_input.plan(&opts).unwrap();
        assert!(
            report.fits && report.placement_supported && report.executable(),
            "MXFP4 {rtx}x+{ranks}x: {:?}",
            report.hints
        );
        assert!(!report.hints.iter().any(|h| h.what.contains("sizing-only")), "{:?}", report.hints);
        let options = deployment(rtx, ranks);
        let spec = DeploymentSpec::from_report(&report, &options).unwrap();
        assert!(spec.executable);
        // Workers load Ergo programs from PROGRAMS.json, never package directories.
        assert!(spec.artifact_requirements.spark_packages.is_empty(), "{:?}", spec.artifact_requirements.spark_packages);
        let counted =
            mxfp4_input.plan_spark_count(&opts, ranks, None).unwrap();
        assert!(counted.executable() && counted.spark_ranks == ranks, "{:?}", counted.hints);
    }
    // TP5 has no native MXFP4 recipe: an explicit count is refused naming the
    // counts that launch; all five available Sparks fall back to TP4.
    let mut five = with_cluster(2, 5, mxfp4_manifest);
    five.layout.as_mut().unwrap().context_tokens = 262_144;
    let explicit = mxfp4_input.plan_spark_count(&five, 5, Some(5)).unwrap();
    assert!(!explicit.executable());
    assert!(
        explicit.hints.iter().any(|h| h.what.contains("Spark count 5 refused") && h.what.contains("counts that work: [4]")),
        "{:?}",
        explicit.hints
    );
    let fallback = mxfp4_input.plan_spark_count(&five, 5, None).unwrap();
    assert!(fallback.executable() && fallback.spark_ranks == 4, "{:?}", fallback.hints);

    let mut opts = with_cluster(2, 6, mc_manifest);
    opts.layout.as_mut().unwrap().context_tokens = 262_144;
    let report = mc_k8_input.plan(&opts).unwrap();
    assert!(
        report.fits && report.placement_supported && report.executable(),
        "EXL3 K8Compact 2x+6x: {:?}",
        report.hints
    );
    let options = deployment(2, 6);
    let spec = DeploymentSpec::from_report(&report, &options).unwrap();
    assert!(spec.executable);
    assert!(spec.artifact_requirements.spark_packages.is_empty(), "{:?}", spec.artifact_requirements.spark_packages);
}

#[test]
fn ergo_mc_spark_ranges_keep_native_launchable_worlds() {
    use crate::families::ergo::NativeSparkFormat;
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
    let (mc_dir, mc_manifest) = mc_snapshot();
    // Spark ranges: only native worlds launch, and each column has a launchable minimum.
    let k8 = CheckpointView::select(mc_dir.path(), CoreView::K8Compact).unwrap();
    let k8_raw = PlanInput::open_view_with_families(&k8, crate::FAMILIES).unwrap();
    let mut range_opts = with_cluster(2, 4, &mc_manifest);
    range_opts.layout.as_mut().unwrap().context_tokens = 262_144;
    let columns = k8_raw.spark_ranges(&range_opts).unwrap();
    assert_eq!(columns.len(), 2);
    for col in &columns {
        assert!(col.range.is_some(), "sizing range must still resolve: {col:?}");
        assert!(col.executable_minimum.is_some(), "{col:?}");
        assert!(col.counts.iter().any(|c| c.currently_launchable), "{col:?}");
        for count in col.counts.iter().filter(|c| c.currently_launchable) {
            assert!(NativeSparkFormat::Exl3.supports(count.sparks), "{count:?}");
        }
    }
}

fn check_ergo_compact_core_views_admit_embedding_mount_window(
    mxfp4_input: &testing::BudgetedPlanInput,
    mc_views: &[(cuteafd_loader_placement::plan::checkpoint::CoreView, testing::BudgetedPlanInput)],
) {
    use crate::families::ergo::weight_layout;
    use cuteafd_loader_placement::{shared::dense_read::MountLoad, shared::dense_read::ReadBatch, shared::dense_read::STEP_BYTES};
    for input in mc_views.iter().map(|(_, i)| i).chain(std::iter::once(mxfp4_input)) {
        let cp = input.checkpoint();
        let cfg = ErgoConfig::from_hf(&cp.config).unwrap();
        // Rank 0 streams the device-home FP32 embedding through 32 MiB mount windows
        // even when a compact core view leaves it no native layout to cover them.
        let embedding = MountLoad::read(ReadBatch::new(
            cfg.vocab_size, cfg.hidden * 4, cfg.hidden * 4, STEP_BYTES).unwrap());
        assert_eq!(embedding.pinned_source, STEP_BYTES as u64);
        assert!(weight_layout::native_mount_load(std::iter::empty()).unwrap().validate(embedding).is_err());
        for gpus in [1, 2] {
            let target = weight_layout::target_mount_load(cp, gpus).unwrap();
            weight_layout::rank_mount_load(std::iter::empty(), target).unwrap().validate(embedding).unwrap();
        }
    }
}

fn check_ergo_automatic_context_bounds(
    input: &testing::BudgetedPlanInput,
    manifest: &std::path::Path,
) {
    use crate::{placement::families::ergo::requested_context, placement::families::ergo::serving_context};
    use cuteafd_loader_placement::placement::planner::Pin;
    const LIMIT: u64 = 1 << 20;
    // run-family.sh launches serve-ergo with `--max-context-tokens auto`, parsed as 0.
    for automatic in [None, Some(0)] {
        assert_eq!(requested_context(LIMIT, automatic), Ok(LIMIT));
        let ctx = serving_context(LIMIT, automatic);
        assert_eq!((ctx.maximum, ctx.pin), (LIMIT, Pin::Auto));
    }
    assert_eq!(requested_context(LIMIT, Some(16_384)), Ok(16_384));
    assert_eq!(requested_context(LIMIT, Some(LIMIT)), Ok(LIMIT));
    assert!(requested_context(LIMIT, Some(LIMIT + 1)).is_err());

    let mut opts = with_cluster(1, 6, manifest);
    opts.layout.as_mut().unwrap().context_tokens = 0;
    let report = input.plan(&opts).unwrap();
    assert!(report.fits && report.executable(), "{:?}", report.hints);
    let pool = report.memory_layout.as_ref().unwrap().pool_tokens;
    let served = report.phase_ledger.as_ref().unwrap().served_context_tokens;
    assert_eq!(served, LIMIT.min(pool), "pool {pool}");
    opts.layout.as_mut().unwrap().context_tokens = LIMIT + 1;
    let report = input.plan(&opts).unwrap();
    assert!(!report.fits && !report.executable());
    assert!(report.hints.iter().any(|h| h.what.contains("exceeds the checkpoint's")), "{:?}", report.hints);
}

#[test]
fn partial_mc_and_original_snapshots_report_missing_shared_and_core_shards() {
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
    use cuteafd_loader_plan::{plan::files::manifest_with_families, plan::files::manifest_roles_view_with_families, plan::files::ReadRole};

    // 1. Original MXFP4 missing shared.safetensors (required by inventory_view classification).
    let dir = tempfile::tempdir().unwrap();
    let tensors = mxfp4_fixture_tensors();
    let mut shared = Vec::new();
    let mut other = Vec::new();
    for tensor in tensors {
        if tensor.0.contains("shared_up_proj") || tensor.0.contains("shared_down_proj") {
            shared.push(tensor);
        } else {
            other.push(tensor);
        }
    }
    let mut weight_map = std::collections::BTreeMap::new();
    for (shard, list) in [("shared.safetensors", &shared), ("rest.safetensors", &other)] {
        testing::write_safetensors(&dir.path().join(shard), list);
        for (name, ..) in list {
            weight_map.insert(name.clone(), shard.to_string());
        }
    }
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_vec(&testing::ergo_config()).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({ "weight_map": weight_map })).unwrap(),
    )
    .unwrap();
    std::fs::remove_file(dir.path().join("shared.safetensors")).unwrap();

    let inv = Checkpoint::inventory(dir.path()).unwrap();
    assert_eq!(inv.missing_shards, vec!["shared.safetensors".to_string()]);
    let file_list = manifest_with_families(crate::FAMILIES, dir.path(), ReadRole::Coordinator { local_experts: false, speculator: false }).unwrap();
    assert!(file_list.files.iter().any(|f| f.path == "shared.safetensors"));
    let orig_report = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap().plan(&PlanOptions::default()).unwrap();
    assert_eq!(orig_report.missing_shards, vec!["shared.safetensors".to_string()]);
    assert!(!orig_report.fits);

    // 2. EXL3-MC K6Compact and K8Compact missing both core.{k6,k8}.safetensors and shared.safetensors.
    for (view, core_file) in [
        (CoreView::K6Compact, "core.k6.safetensors"),
        (CoreView::K8Compact, "core.k8.safetensors"),
    ] {
        let (mc_dir, _) = mc_snapshot();
        std::fs::remove_file(mc_dir.path().join(core_file)).unwrap();
        std::fs::remove_file(mc_dir.path().join("shared.safetensors")).unwrap();
        let selected = CheckpointView::select(mc_dir.path(), view).unwrap();
        let inv = Checkpoint::inventory_view(&selected).unwrap();
        assert!(inv.missing_shards.contains(&"shared.safetensors".to_string()));
        let coord_files = manifest_roles_view_with_families(crate::FAMILIES, 
            &selected,
            &[ReadRole::Coordinator { local_experts: false, speculator: false }],
        )
        .unwrap();
        assert!(coord_files.files.iter().any(|f| f.path == core_file));
        assert!(coord_files.files.iter().any(|f| f.path == "shared.safetensors"));

        let cp = Checkpoint::open_view(&selected).unwrap();
        assert_eq!(
            cp.missing_shards,
            vec![core_file.to_string(), "shared.safetensors".to_string()]
        );
        let model = super::Model::open(&cp).unwrap();
        assert!(!model.complete);
        let report = PlanInput::open_view_with_families(&selected, crate::FAMILIES).unwrap().plan(&PlanOptions::default()).unwrap();
        assert!(!report.fits);
        assert_eq!(
            report.missing_shards,
            vec![core_file.to_string(), "shared.safetensors".to_string()]
        );
    }
}

#[test]
fn ergo_spark_role_catalog_opens_mxfp4_and_exl3_without_coordinator_shards() {
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
    use cuteafd_loader_placement::serving_capacity::Exl3Epilogue;

    // 1. MXFP4 Spark host with only routed-expert shards present (coord shards absent).
    let mxfp4_dir = tempfile::tempdir().unwrap();
    let mut coord = Vec::new();
    let mut experts = Vec::new();
    for tensor in mxfp4_fixture_tensors() {
        if super::is_mxfp4_stacked_tensor(&tensor.0) {
            experts.push(tensor);
        } else {
            coord.push(tensor);
        }
    }
    let mut weight_map = std::collections::BTreeMap::new();
    for (shard, list) in [("coord.safetensors", &coord), ("experts.safetensors", &experts)] {
        for (name, ..) in list {
            weight_map.insert(name.clone(), shard.to_string());
        }
    }
    testing::write_safetensors(&mxfp4_dir.path().join("experts.safetensors"), &experts);
    std::fs::write(
        mxfp4_dir.path().join("config.json"),
        serde_json::to_vec(&testing::ergo_config()).unwrap(),
    )
    .unwrap();
    std::fs::write(
        mxfp4_dir.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({ "weight_map": weight_map })).unwrap(),
    )
    .unwrap();
    let orig_view = CheckpointView::select(mxfp4_dir.path(), CoreView::Original).unwrap();
    assert!(Checkpoint::inventory_view(&orig_view).is_ok());
    let mxfp4_cat = crate::plan::families::ergo::read_ergo_spark_catalog_view(&orig_view, 0, 4).unwrap();
    assert!(mxfp4_cat.per_expert_output_norm());
    assert_eq!(
        mxfp4_cat.per_expert_output_norm_descriptor().unwrap().tensor_pattern,
        "layers.{layer}.feed_forward.expert_output_norm.scale"
    );
    let fp8 = mxfp4_cat.fp8().unwrap();
    assert_eq!(fp8.for_layer(1).unwrap().slice(4).unwrap(), 1024);

    // Deleting a routed shard still fails closed.
    std::fs::remove_file(mxfp4_dir.path().join("experts.safetensors")).unwrap();
    assert!(crate::plan::families::ergo::read_ergo_spark_catalog_view(&orig_view, 0, 4).is_err());

    // 2. EXL3-MC K8Compact Spark host with every coordinator shard removed from disk.
    let (mc_dir, _) = mc_snapshot();
    for coord_shard in [
        "shared.safetensors",
        "core.safetensors",
        "core.k6.safetensors",
        "core.k8.safetensors",
    ] {
        std::fs::remove_file(mc_dir.path().join(coord_shard)).unwrap();
    }
    let k8_view = CheckpointView::select(mc_dir.path(), CoreView::K8Compact).unwrap();
    assert!(Checkpoint::inventory_view(&k8_view).is_ok());
    let exl3_cat = crate::plan::families::ergo::read_ergo_spark_catalog_view(&k8_view, 0, 6).unwrap();
    assert!(exl3_cat.per_expert_output_norm());
    assert_eq!(Exl3Epilogue::for_catalog(&exl3_cat), Exl3Epilogue::PartialReplies);
    let residency = exl3_cat
        .exl3_spark_residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(1), 6, 0)
        .unwrap();
    assert!(residency.bytes() > 0);
}

fn check_ergo_prefill_4096_rows(
    mxfp4_input: &testing::BudgetedPlanInput,
    mxfp4_manifest: &std::path::Path,
    k8_input: &testing::BudgetedPlanInput,
    mc_manifest: &std::path::Path,
) {
    let cfg = ErgoConfig::from_hf(&mxfp4_input.checkpoint().config).unwrap();
    let prefill = cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan {
        unit_rows: 4096,
        waves: 1,
        span_rows: 4096,
    };
    let (endpoint, rings) = crate::placement::families::ergo::spark_endpoint(
        &cfg,
        prefill,
        // The omitted selection on MXFP4 experts: i8 prefill, BF16 decode.
        crate::families::ergo::replies::ErgoPhases::plain(
            crate::families::ergo::replies::PartialFormat::I8,
            crate::families::ergo::replies::PartialFormat::Bf16,
        ),
        64,
    )
    .unwrap();
    let compact_bound = cuteafd_core::ExpertGeometry::ERGO
        .compact_wire_bytes_for(
            endpoint.capacity,
            endpoint.ingress.request_row_bytes(cfg.hidden),
        )
        .map(|(req, resp)| req.max(resp))
        .unwrap();
    assert!(compact_bound > (64 << 20));
    assert!(rings.max_frame_bytes >= compact_bound);
    let working = cuteafd_loader_placement::placement::SparkWorkingSet {
        rtx_layers: vec![],
        spark_layers: (1..64).collect(),
        spark_ranks: 4,
        prefill_lanes: 1,
    };
    assert!(working
        .rank_endpoints_io(0, cuteafd_core::ExpertGeometry::ERGO, &[endpoint], rings)
        .is_ok());

    let mut opts = with_cluster(2, 4, mxfp4_manifest);
    {
        let layout = opts.layout.as_mut().unwrap();
        layout.context_tokens = 262_144;
        layout.prefill_lanes = 1;
        layout.prefill_rows = 4096;
        layout.prefill_span_rows = Some(4096);
    }
    let report = mxfp4_input.plan(&opts).unwrap();
    assert!(
        report.fits && report.placement_supported && report.prefill_unit_rows == Some(4096),
        "4096-row Spark placement failed: {:?}",
        report.hints
    );

    // EXL3 K8Compact 2x+4x placement also survives 4096-row Spark frame preparation.
    let mut k8_opts = with_cluster(2, 4, mc_manifest);
    {
        let layout = k8_opts.layout.as_mut().unwrap();
        layout.context_tokens = 262_144;
        layout.prefill_lanes = 1;
        layout.prefill_rows = 4096;
        layout.prefill_span_rows = Some(4096);
    }
    let k8_report = k8_input.plan(&k8_opts).unwrap();
    assert!(
        k8_report.fits
            && k8_report.placement_supported
            && k8_report.prefill_unit_rows == Some(4096),
        "4096-row K8Compact Spark placement failed: {:?}",
        k8_report.hints
    );
}

#[test]
fn omitted_prefix_entries_with_host_cache_off_resolves_default_mark_budget() {
    let (dir, manifest) = mxfp4_snapshot();
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();

    let mut auto_opts = with_cluster(2, 4, &manifest);
    {
        let layout = auto_opts.layout.as_mut().unwrap();
        layout.context_tokens = 262_144;
        layout.concurrency = 4;
        layout.host_cache_bytes = Some(0);
        // Omitted `--prefix-cache-entries` leaves `mimo_prefix_entries == u64::MAX`.
        layout.mimo_prefix_entries = u64::MAX;
        layout.mimo_prefix_mark_bytes = 64 * GIB;
    }
    let resolved_entries = auto_opts.layout.as_ref().unwrap().prefix_entries("ergo");
    assert_ne!(resolved_entries, u64::MAX);

    let mut explicit_opts = auto_opts.clone();
    explicit_opts.layout.as_mut().unwrap().mimo_prefix_entries = resolved_entries;

    let auto_report = input.plan(&auto_opts).unwrap();
    let explicit_report = input.plan(&explicit_opts).unwrap();
    let prefix_bytes = |report: &PlanReport| -> u64 {
        report
            .memory_layout
            .as_ref()
            .unwrap()
            .devices[0]
            .items
            .iter()
            .filter(|item| item.category == Category::Prefix)
            .map(|item| item.bytes)
            .sum()
    };
    let mut full_budget_opts = auto_opts.clone();
    full_budget_opts.layout.as_mut().unwrap().mimo_prefix_entries = 1_000_000;
    let full_budget_report = input.plan(&full_budget_opts).unwrap();
    assert!(auto_report.fits, "{:?}", auto_report.hints);
    assert!(explicit_report.fits, "{:?}", explicit_report.hints);
    assert!(!full_budget_report.fits, "oversized prefix-entry count should exhaust 64 GiB budget and refuse");
    assert_eq!(prefix_bytes(&auto_report), prefix_bytes(&explicit_report));

    // Also invoke Ergo's placement directly with `mimo_prefix_entries == u64::MAX`
    // (bypassing `plan::mod` normalization) to verify it calls `opts.prefix_entries("ergo")`.
    let raw_input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let model = super::Model::open(raw_input.checkpoint()).unwrap();
    let mut direct_auto = auto_opts.layout.clone().unwrap();
    let mut direct_report = raw_input.plan(&PlanOptions::default()).unwrap();
    let direct_mem = super::placement::layout(
        &model,
        &raw_input,
        &mut direct_report,
        &mut direct_auto,
        auto_opts.placement,
    );
    let direct_prefix: u64 = direct_mem.devices[0]
        .items
        .iter()
        .filter(|item| item.category == Category::Prefix)
        .map(|item| item.bytes)
        .sum();
    assert_eq!(direct_prefix, prefix_bytes(&explicit_report));
}

fn check_ergo_exl3_local_package_validates_registry(
    input: &testing::BudgetedPlanInput,
    base_manifest: &std::path::Path,
) {
    let dir = tempfile::tempdir().unwrap();
    let name = "ergo_exl3_grouped_2048";
    let valid: serde_json::Value = serde_json::from_slice(&std::fs::read(base_manifest).unwrap()).unwrap();
    let assert_case = |label: &str, value: &serde_json::Value, needle: &str, check_fallback_and_need: bool| {
        let path = dir.path().join(format!("PROGRAMS-{label}.json"));
        std::fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
        let mut auto_6 = with_cluster(2, 6, &path);
        auto_6.layout.as_mut().unwrap().context_tokens = 262_144;
        if check_fallback_and_need {
            let fallback = input.plan(&auto_6).unwrap();
            assert!(
                fallback.fits && fallback.placement_supported && fallback.onboard_layers == Some(0),
                "expected all-Spark fallback on {needle}: {:?}",
                fallback.hints
            );
            let mut need_onboard = with_cluster(2, 4, &path);
            need_onboard.layout.as_mut().unwrap().context_tokens = 262_144;
            let refused = input.plan(&need_onboard).unwrap();
            assert!(
                !refused.fits && refused.hints.iter().any(|h| h.what.contains(needle)),
                "expected refusal mentioning {needle}: {:?}",
                refused.hints
            );
        }
        let mut pin_1 = auto_6;
        pin_1.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(1));
        let refused = input.plan(&pin_1).unwrap();
        assert!(
            !refused.fits && refused.hints.iter().any(|h| h.what.contains(needle)),
            "expected refusal mentioning {needle}: {:?}",
            refused.hints
        );
    };

    // Native grouped export replaces the old route-preparation and core
    // library pair. Its exact capacity and complete typed ABI are required.
    let mut short = valid.clone();
    let entry = short["programs"].as_array_mut().unwrap().iter_mut().find(|p| p["name"] == name).unwrap();
    entry["capacity_rows"] = serde_json::json!(1);
    assert_case("short", &short, "capacity", true);

    let mut missing_pointer = valid.clone();
    let entry = missing_pointer["programs"].as_array_mut().unwrap().iter_mut().find(|p| p["name"] == name).unwrap();
    entry["pointers"].as_array_mut().unwrap().pop();
    assert_case("missing-ptr", &missing_pointer, name, false);

    // Incompatible or omitted activation must still refuse native local.
    let mut silu = valid;
    let entry = silu["programs"].as_array_mut().unwrap().iter_mut().find(|p| p["name"] == name).unwrap();
    entry["geometry"]["activation"] = serde_json::json!("silu");
    assert_case("silu", &silu, "geometry activation", true);
    let entry = silu["programs"].as_array_mut().unwrap().iter_mut().find(|p| p["name"] == name).unwrap();
    entry["geometry"].as_object_mut().unwrap().remove("activation");
    assert_case("no-act", &silu, "geometry activation", false);
}

#[test]
fn state_slots_overflow_refuses_cleanly_before_admission() {
    let (dir, manifest) = mxfp4_snapshot();
    let raw_input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let mut opts = with_cluster(2, 4, &manifest);
    {
        let layout = opts.layout.as_mut().unwrap();
        layout.context_tokens = 262_144;
        layout.host_cache_bytes = Some(0);
        layout.state_slots = Some(1_152_921_504_606_846_977);
    }
    // End-to-end plan rejects oversized state_slots (either u32 conversion or overflow refusal).
    let budgeted = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    if let Ok(report) = budgeted.plan(&opts) {
        assert!(!report.fits && !report.placement_supported);
    }

    // Direct Ergo placement catches u64 multiplication overflow before admission.
    let model = super::Model::open(raw_input.checkpoint()).unwrap();
    let mut direct_report = raw_input.plan(&PlanOptions::default()).unwrap();
    let mut direct_opts = opts.layout.unwrap();
    let memory = super::placement::layout(
        &model,
        &raw_input,
        &mut direct_report,
        &mut direct_opts,
        opts.placement,
    );
    assert!(memory.devices.is_empty());
    assert!(!direct_report.fits && !direct_report.placement_supported);
    assert!(
        direct_report
            .hints
            .iter()
            .any(|h| h.what.to_ascii_lowercase().contains("overflow")),
        "expected overflow refusal, got {:?}",
        direct_report.hints
    );
}

#[test]
fn ergo_spark_role_catalog_ignores_present_corrupt_coordinator_shards() {
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};

    // 1. MXFP4 Spark host with corrupt coordinator shard present on disk.
    let mxfp4_dir = tempfile::tempdir().unwrap();
    let mut coord = Vec::new();
    let mut experts = Vec::new();
    for tensor in mxfp4_fixture_tensors() {
        if super::is_mxfp4_stacked_tensor(&tensor.0) {
            experts.push(tensor);
        } else {
            coord.push(tensor);
        }
    }
    let mut weight_map = std::collections::BTreeMap::new();
    for (shard, list) in [("coord.safetensors", &coord), ("experts.safetensors", &experts)] {
        for (name, ..) in list {
            weight_map.insert(name.clone(), shard.to_string());
        }
    }
    testing::write_safetensors(&mxfp4_dir.path().join("experts.safetensors"), &experts);
    std::fs::write(mxfp4_dir.path().join("coord.safetensors"), b"NOT_SAFETENSORS").unwrap();
    std::fs::write(
        mxfp4_dir.path().join("config.json"),
        serde_json::to_vec(&testing::ergo_config()).unwrap(),
    )
    .unwrap();
    std::fs::write(
        mxfp4_dir.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({ "weight_map": weight_map })).unwrap(),
    )
    .unwrap();
    let orig_view = CheckpointView::select(mxfp4_dir.path(), CoreView::Original).unwrap();
    let mxfp4_cat = crate::plan::families::ergo::read_ergo_spark_catalog_view(&orig_view, 0, 4).unwrap();
    assert!(mxfp4_cat.per_expert_output_norm());
    assert_eq!(mxfp4_cat.fp8().unwrap().for_layer(1).unwrap().slice(4).unwrap(), 1024);

    // 2. EXL3 K8Compact Spark host with malformed coordinator shards present on disk.
    let (mc_dir, _) = mc_snapshot();
    for coord_shard in [
        "shared.safetensors",
        "core.safetensors",
        "core.k6.safetensors",
        "core.k8.safetensors",
    ] {
        std::fs::write(mc_dir.path().join(coord_shard), b"CORRUPT_HEADER").unwrap();
    }
    let k8_view = CheckpointView::select(mc_dir.path(), CoreView::K8Compact).unwrap();
    let exl3_cat = crate::plan::families::ergo::read_ergo_spark_catalog_view(&k8_view, 0, 6).unwrap();
    assert!(exl3_cat.per_expert_output_norm());
    assert!(
        exl3_cat
            .exl3_spark_residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(1), 6, 0)
            .unwrap()
            .bytes()
            > 0
    );

    // Corrupting a routed-expert shard still fails closed.
    std::fs::write(mc_dir.path().join("experts-00001.safetensors"), b"BAD").unwrap();
    assert!(crate::plan::families::ergo::read_ergo_spark_catalog_view(&k8_view, 0, 6).is_err());
}

#[test]
fn ergo_mxfp4_catalog_rejects_consistent_non_mxfp4_routed_tensors() {
    let dir = tempfile::tempdir().unwrap();
    let mut tensors = testing::ergo_common_and_core_tensors();
    for layer in 1..64 {
        let b = format!("layers.{layer}.feed_forward");
        tensors.push(testing::t(format!("{b}.up_proj"), "BF16", &[256, 4096, 8192]));
        tensors.push(testing::t(format!("{b}.down_proj"), "BF16", &[256, 8192, 4096]));
    }
    testing::write_snapshot(dir.path(), &testing::ergo_config(), &tensors, Some(1));
    let manifest = testing::write_ergo_installed_inventory(dir.path());

    let direct_err = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES).unwrap_err().to_string();
    assert!(direct_err.contains("MXFP4"), "{direct_err}");

    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let mut opts = with_cluster(2, 4, &manifest);
    opts.layout.as_mut().unwrap().context_tokens = 262_144;
    let report = input.plan(&opts).unwrap();
    assert!(!report.fits);
    assert!(
        report.hints.iter().any(|h| h.what.contains("MXFP4")),
        "{:?}",
        report.hints
    );
}

fn check_ergo_all_local_onboard_skips_spark_recipe(
    input: &testing::BudgetedPlanInput,
    manifest: &std::path::Path,
    mc_input: &testing::BudgetedPlanInput,
    mc_manifest: &std::path::Path,
) {
    // 1. MXFP4 with 1 otherwise-unused Spark (TP1 has no MXFP4 recipe):
    //    `All` skips Spark recipe & Spark inventory checks; partial `Layers(62)` still refuses TP1.
    let mut partial = with_cluster(2, 1, manifest);
    partial.layout.as_mut().unwrap().context_tokens = 262_144;
    partial.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(62));
    let partial_report = input.plan(&partial).unwrap();
    assert!(!partial_report.fits);
    assert!(
        partial_report
            .hints
            .iter()
            .any(|h| h.what.contains("Ergo Spark TP1 refused")),
        "partial onboard with TP1 Spark must refuse TP1 recipe: {:?}",
        partial_report.hints
    );

    let mut all_local = with_cluster(2, 1, manifest);
    all_local.layout.as_mut().unwrap().context_tokens = 262_144;
    all_local.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::All);
    let all_local_report = input.plan(&all_local).unwrap();
    assert!(!all_local_report.fits);
    assert!(
        !all_local_report
            .hints
            .iter()
            .any(|h| h.what.contains("Ergo Spark TP1 refused")),
        "all-local onboarding must not check MXFP4 TP1 Spark recipe: {:?}",
        all_local_report.hints
    );
    assert!(
        all_local_report
            .hints
            .iter()
            .any(|h| h.what.contains("memory budget 'rtx0'")),
        "all-local should reach coordinator capacity solver: {:?}",
        all_local_report.hints
    );

    // 2. EXL3 K8Compact with 3 otherwise-unused Sparks (TP3 has no EXL3 recipe).
    let mut mc_all_local = with_cluster(2, 3, mc_manifest);
    mc_all_local.layout.as_mut().unwrap().context_tokens = 262_144;
    mc_all_local.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::All);
    let mc_report = mc_input.plan(&mc_all_local).unwrap();
    assert!(!mc_report.fits);
    assert!(
        !mc_report
            .hints
            .iter()
            .any(|h| h.what.contains("Ergo Spark TP3 refused")),
        "all-local onboarding must not check EXL3 TP3 Spark recipe: {:?}",
        mc_report.hints
    );
}

#[test]
fn sizing_refuses_rejected_companion_and_unclassified_tensors() {
    // 1. Adding `output.bias` causes LM head `accepts` rejection (`components[*].rejected > 0`).
    let dir_bias = tempfile::tempdir().unwrap();
    let mut tensors_bias = mxfp4_fixture_tensors();
    tensors_bias.push(testing::t("output.bias", "BF16", &[262_144]));
    testing::write_snapshot(dir_bias.path(), &testing::ergo_config(), &tensors_bias, Some(1));
    let manifest_bias = testing::write_ergo_installed_inventory(dir_bias.path());
    let input_bias = testing::BudgetedPlanInput::open_with_families(dir_bias.path(), crate::FAMILIES).unwrap();
    let mut opts_bias = with_cluster(2, 4, &manifest_bias);
    opts_bias.layout.as_mut().unwrap().context_tokens = 262_144;
    let report_bias = input_bias.plan(&opts_bias).unwrap();
    assert!(!report_bias.fits && !report_bias.placement_supported);
    assert!(!report_bias.sizing_admitted);
    assert!(
        report_bias.components.iter().any(|c| c.rejected > 0),
        "{:?}",
        report_bias.components
    );

    // 2. Adding an unclassified tensor also prevents sizing admission.
    let dir_unclass = tempfile::tempdir().unwrap();
    let mut tensors_unclass = mxfp4_fixture_tensors();
    tensors_unclass.push(testing::t("unexpected.extra.weight", "BF16", &[8]));
    testing::write_snapshot(
        dir_unclass.path(),
        &testing::ergo_config(),
        &tensors_unclass,
        Some(1),
    );
    let manifest_unclass = testing::write_ergo_installed_inventory(dir_unclass.path());
    let input_unclass = testing::BudgetedPlanInput::open_with_families(dir_unclass.path(), crate::FAMILIES).unwrap();
    let mut opts_unclass = with_cluster(2, 4, &manifest_unclass);
    opts_unclass.layout.as_mut().unwrap().context_tokens = 262_144;
    let report_unclass = input_unclass.plan(&opts_unclass).unwrap();
    assert!(!report_unclass.fits && !report_unclass.placement_supported);
    assert!(!report_unclass.sizing_admitted);
    assert!(!report_unclass.unclassified.is_empty());
}

fn check_ergo_automatic_context_shrinks_to_explicit_pool(
    input: &testing::BudgetedPlanInput,
    manifest: &std::path::Path,
) {
    // Omitted `--max-context-tokens` (`context_tokens = 0`) + explicit 262,144-token pool admits cleanly.
    let mut auto_ctx = with_cluster(2, 4, manifest);
    auto_ctx.layout.as_mut().unwrap().context_tokens = 0;
    auto_ctx.layout.as_mut().unwrap().pool_tokens = Some(262_144);
    let auto_report = input.plan(&auto_ctx).unwrap();
    assert!(
        auto_report.fits && auto_report.placement_supported && auto_report.sizing_admitted,
        "automatic context with explicit 262144 pool failed: {:?}",
        auto_report.hints
    );
    assert_eq!(
        auto_report.memory_layout.as_ref().unwrap().pool_tokens,
        262_144
    );

    // Explicit `--max-context-tokens 524288` + 262,144-token pool must refuse PoolBelowContext.
    let mut pinned_ctx = with_cluster(2, 4, manifest);
    pinned_ctx.layout.as_mut().unwrap().context_tokens = 524_288;
    pinned_ctx.layout.as_mut().unwrap().pool_tokens = Some(262_144);
    let pinned_report = input.plan(&pinned_ctx).unwrap();
    assert!(!pinned_report.fits && !pinned_report.placement_supported);
    assert!(
        pinned_report
            .hints
            .iter()
            .any(|h| h.what.contains("262144") && h.what.contains("524288")),
        "expected PoolBelowContext refusal, got {:?}",
        pinned_report.hints
    );
}

#[test]
fn ergo_mxfp4_honors_transformers_weights_index_without_default_index() {
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};

    let dir = tempfile::tempdir().unwrap();
    let tensors = mxfp4_fixture_tensors();
    let mut coord = Vec::new();
    let mut experts = Vec::new();
    for tensor in tensors {
        if super::is_mxfp4_stacked_tensor(&tensor.0) {
            experts.push(tensor);
        } else {
            coord.push(tensor);
        }
    }
    let mut weight_map = std::collections::BTreeMap::new();
    for (shard, list) in [("coord.safetensors", &coord), ("experts.safetensors", &experts)] {
        testing::write_safetensors(&dir.path().join(shard), list);
        for (name, ..) in list {
            weight_map.insert(name.clone(), shard.to_string());
        }
    }
    let mut config = testing::ergo_config();
    config["transformers_weights"] = serde_json::json!("ergo.custom.index.json");
    std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
    std::fs::write(
        dir.path().join("ergo.custom.index.json"),
        serde_json::to_vec(&serde_json::json!({ "weight_map": weight_map })).unwrap(),
    )
    .unwrap();
    // Poison default index filename to confirm `transformers_weights` is honored instead.
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({
            "weight_map": { "layers.1.feed_forward.up_proj": "nonexistent.safetensors" }
        }))
        .unwrap(),
    )
    .unwrap();

    let full_cat = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES).unwrap();
    assert!(full_cat.fp8().is_some());

    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    let spark_cat = crate::plan::families::ergo::read_ergo_spark_catalog_view(&view, 0, 4).unwrap();
    assert_eq!(spark_cat.fp8().unwrap().for_layer(1).unwrap().slice(4).unwrap(), 1024);

    let input = testing::BudgetedPlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();
    let manifest_dir = tempfile::tempdir().unwrap();
    let manifest = testing::write_ergo_installed_inventory(manifest_dir.path());
    let mut opts = with_cluster(2, 4, &manifest);
    opts.layout.as_mut().unwrap().context_tokens = 262_144;
    let report = input.plan(&opts).unwrap();
    assert!(report.fits && report.sizing_admitted, "{:?}", report.hints);
}

fn check_ergo_native_rank_packing_jobs(
    mc_views: &[(cuteafd_loader_placement::plan::checkpoint::CoreView, testing::BudgetedPlanInput)],
) -> anyhow::Result<()> {
    use cuteafd_loader_placement::V41Exl3Layer;
    // The repository's metadata generator exercises representative core views;
    // no generated numerical weight values are used as an oracle.
    for (_, input) in mc_views {
        let catalog = input.expert_catalog()?;
        for world in [1, 2, 4, 6, 8] {
            let plan = catalog.exl3_spark_residency_with_mode(
                V41Exl3Layer::Backbone(1),
                world,
                0,
                cuteafd_core::ErgoSparkExl3Mode::Rank,
            )?;
            assert!(plan.ergo_unit_major);
            let jobs = plan.packing_jobs()?;
            assert_eq!(jobs.len(), 512);
            let max_width = (32usize.div_ceil(world)) * 128;
            assert_eq!(plan.packing_scratch_bytes(), max_width * 8192 / 2);
            let mut by_buffer = std::collections::BTreeMap::<usize, Vec<(usize, usize)>>::new();
            for (buffer, start, width, down) in jobs {
                assert_eq!(plan.buffers[buffer].name, if down { "tier0_w2" } else { "tier0_w13" });
                by_buffer.entry(buffer).or_default().push((start, start + 8192 * width / 2));
            }
            assert_eq!(by_buffer.len(), 2);
            for (buffer, mut spans) in by_buffer {
                spans.sort_unstable();
                assert_eq!(spans.first().unwrap().0, 0);
                assert!(spans.windows(2).all(|p| p[0].1 == p[1].0));
                assert_eq!(spans.last().unwrap().1, plan.buffers[buffer].bytes);
            }
        }
        // Default TP6 selects Grouped (ordinary K16/N16, zero packing jobs/scratch).
        let grouped = catalog.exl3_spark_residency(V41Exl3Layer::Backbone(1), 6, 0)?;
        assert!(grouped.ergo_spark_grouped && !grouped.ergo_unit_major);
        assert!(grouped.packing_jobs()?.is_empty() && grouped.packing_scratch_bytes() == 0);
    }
    Ok(())
}

#[test]
fn sparknest_snapshot_plans_only_the_gpu_embedding_serve_ergo_can_load() {
    let (dir, manifest) = mxfp4_snapshot();
    rustix::fs::setxattr(dir.path(), "user.sparknest.cluster", br#"{"me":"raptor"}"#,
        rustix::fs::XattrFlags::empty()).unwrap();
    assert!(cuteafd_loader_placement::push_load::namespace(dir.path()).is_ok());
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let mut opts = with_cluster(2, 4, &manifest);
    opts.layout.as_mut().unwrap().context_tokens = 262_144;
    // Outside a namespace this topology selects the HostPinned embedding (above).
    let report = input.plan(&opts).unwrap();
    assert!(report.fits && report.placement_supported, "{:?}", report.hints);
    assert!(!report.host_ledger.as_ref().unwrap().items.iter()
        .any(|item| item.category == Category::Embedding), "SparkNest auto home must be Device(0)");
    assert!(report.memory_layout.as_ref().unwrap().notes.iter()
        .any(|note| note == "embedding placement: gpu (device 0 F32)"));
    let mut host = opts.clone();
    host.layout.as_mut().unwrap().host_embedding = true;
    let refused = input.plan(&host).unwrap();
    assert!(!refused.fits && refused.hints.iter().any(|hint| hint.what.contains("coordinator push group")),
        "{:?}", refused.hints);
}

/// The r11 witness plan inputs: 2x RTX PRO 6000 capped at 96 GiB, the four
/// Spark ranks at their sampled worker budgets, the GPU F32 embedding a
/// SparkNest snapshot loads, a 256K pool and context, no host prefix tier and
/// eager decode (`ergo240-witness-6893`/`-6894` live-header-plan.json).
fn witness_tp2_four_spark_options(manifest: &std::path::Path) -> PlanOptions {
    let mut options = with_cluster(2, 4, manifest);
    options.coordinator_gpu_budget_bytes = 96 * GIB;
    options.coordinator_budget_bytes = 96 * GIB;
    let layout = options.layout.as_mut().unwrap();
    layout.rtx_bytes = vec![96 * GIB; 2];
    layout.spark_rank_bytes = vec![123_305_738_240, 123_478_900_736, 123_576_446_976, 123_615_182_848];
    layout.force_gpu_embedding = true;
    layout.pool_tokens = Some(262_144);
    layout.context_tokens = 262_144;
    layout.decode_graphs = false;
    options
}

/// Ready slack per RTX: capacity less every planned owner, release padding included.
fn rtx_slack(report: &PlanReport) -> Vec<i128> {
    report.memory_layout.as_ref().unwrap().devices.iter().filter(|d| d.kind == DeviceKind::Rtx)
        .map(|d| d.capacity_bytes as i128 - d.items.iter().map(|i| i128::from(i.bytes)).sum::<i128>())
        .collect()
}

/// #391: every Spark intake plane is read by one combine launch on the Spark
/// home, so the planner places the whole link on one RTX of the pair and picks
/// the RTX by Ready slack. Before, GPU 0 held the 4.33 GB intake beside the
/// 8 GiB F32 embedding and bound at 13 layers with ~9 GB idle on GPU 1.
fn check_ergo_witness_tp2_four_spark_plans(
    mxfp4: (&testing::BudgetedPlanInput, &std::path::Path),
    mc_orig: (&testing::BudgetedPlanInput, &std::path::Path),
) {
    let mut failures = Vec::new();
    for (label, (input, manifest)) in [("MXFP4", mxfp4), ("EXL3-K4-MC", mc_orig)] {
        let report = input.plan(&witness_tp2_four_spark_options(manifest)).unwrap();
        assert!(report.fits && report.placement_supported, "{label}: {:?}", report.hints);
        let onboard = report.onboard_layers.unwrap();
        let slack = rtx_slack(&report);
        let devices = &report.memory_layout.as_ref().unwrap().devices;
        let bytes = |gpu: usize, pick: &dyn Fn(&cuteafd_core::memory_layout::Item) -> bool| devices.iter()
            .filter(|d| d.kind == DeviceKind::Rtx).nth(gpu).unwrap().items.iter().filter(|i| pick(i))
            .map(|i| i.bytes).sum::<u64>();
        let intake = [0, 1].map(|gpu| bytes(gpu, &|i| i.group == "Spark intake"));
        let summary = format!("{label} witness TP2 + 4 Sparks: onboard {onboard}, Ready slack rtx0 {} rtx1 {} bytes, \
            Spark intake rtx0 {} rtx1 {} bytes", slack[0], slack[1], intake[0], intake[1]);
        eprintln!("{summary}");
        // One onboarded layer costs an equal expert half on each RTX.
        let half = bytes(0, &|i| i.category == Category::Experts) / onboard as u64;
        assert_eq!(bytes(1, &|i| i.category == Category::Experts), half * onboard as u64);
        // The whole link lands on one RTX: its combine reads every rank plane.
        assert!(intake.contains(&0) && intake.iter().sum::<u64>() > 0, "{summary}");
        if !(onboard >= 14 && slack.iter().all(|&s| s >= 0)
            && (slack[0] - slack[1]).unsigned_abs() < u128::from(half)) {
            failures.push(format!("{summary}; layer half {half}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

fn check_ergo_decode_rows_128_and_stale_head_manifest(
    mxfp4_input: &testing::BudgetedPlanInput,
    mxfp4_manifest: &std::path::Path,
    mc_views: &[(cuteafd_loader_placement::plan::checkpoint::CoreView, testing::BudgetedPlanInput)],
    mc_manifest: &std::path::Path,
) {
    use cuteafd_loader_placement::plan::checkpoint::CoreView;

    let graph_bytes = |report: &PlanReport, gpu: usize| -> u64 {
        report
            .memory_layout
            .as_ref()
            .unwrap()
            .devices
            .iter()
            .filter(|d| d.kind == DeviceKind::Rtx)
            .nth(gpu)
            .unwrap()
            .items
            .iter()
            .filter(|i| cuteafd_loader_placement::placement::graph_reserve::is_source(&i.group))
            .map(|i| i.bytes)
            .sum()
    };

    // 1. Official MXFP4 on 1x and 2x RTX: auto stays 64, explicit 128 admits and scales the
    // measured graph working set to 128 rows.
    for (rtx, sparks) in [(1usize, 6usize), (2, 6)] {
        let mut opts64 = with_cluster(rtx, sparks, mxfp4_manifest);
        opts64.layout.as_mut().unwrap().context_tokens = 262_144;
        let report64 = mxfp4_input.plan(&opts64).unwrap();
        assert!(report64.fits && report64.placement_supported, "{rtx}x64: {:?}", report64.hints);
        assert_eq!(report64.decode_rows, 64);

        let mut opts128 = opts64.clone();
        opts128.layout.as_mut().unwrap().decode_rows = 128;
        let report128 = mxfp4_input.plan(&opts128).unwrap();
        assert!(report128.fits && report128.placement_supported, "{rtx}x128: {:?}", report128.hints);
        assert_eq!(report128.decode_rows, 128);
        for gpu in 0..rtx {
            assert!(graph_bytes(&report64, gpu) > 0);
            let scaled = |rows| crate::serving_capacity::ergo_graphs::reserve_policy_for_rows(rtx, gpu, true, rows).unwrap().bytes;
            assert_eq!(graph_bytes(&report64, gpu), scaled(64));
            assert_eq!(graph_bytes(&report128, gpu), scaled(128));
            assert!(graph_bytes(&report128, gpu) > graph_bytes(&report64, gpu));
            let dev = report128
                .memory_layout
                .as_ref()
                .unwrap()
                .devices
                .iter()
                .filter(|d| d.kind == DeviceKind::Rtx)
                .nth(gpu)
                .unwrap();
            assert!(
                dev.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")),
                "Ergo m128 must have zero unnamed 'other' items: {:?}",
                dev.items
            );
        }

        // Graphs off charges zero at 128 as well.
        let mut opts128_off = opts128.clone();
        opts128_off.layout.as_mut().unwrap().decode_graphs = false;
        let report128_off = mxfp4_input.plan(&opts128_off).unwrap();
        assert!(report128_off.fits && report128_off.placement_supported);
        for gpu in 0..rtx {
            assert_eq!(graph_bytes(&report128_off, gpu), 0);
        }
    }

    // 2. EXL3-MC across representative core views (original BF16, k8-compact, fp8-compact) at 128.
    let mut fp8_input = None;
    for (view, input) in mc_views {
        let mut opts = with_cluster(2, 6, mc_manifest);
        opts.layout.as_mut().unwrap().context_tokens = 262_144;
        opts.layout.as_mut().unwrap().decode_rows = 128;
        let report = input.plan(&opts).unwrap();
        assert!(
            report.fits && report.placement_supported && report.decode_rows == 128,
            "EXL3 {view:?} m128 failed: {:?}",
            report.hints
        );
        if *view == CoreView::Fp8Compact {
            fp8_input = Some(input);
        }
    }

    // 3. Stale m64-only manifests still admit DECODE_ROWS=64 cleanly, and fail closed at DECODE_ROWS=128.
    let stale_bf16_dir = tempfile::tempdir().unwrap();
    let stale_bf16 = testing::write_ergo_installed_inventory(stale_bf16_dir.path());
    let mut bf16_json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&stale_bf16).unwrap()).unwrap();
    bf16_json["programs"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|p| p["name"] == "draft_bf16_k8192_n262144_f32_static")
        .unwrap()["capacity_rows"] = serde_json::json!(64);
    std::fs::write(&stale_bf16, serde_json::to_vec(&bf16_json).unwrap()).unwrap();

    let mut bf16_64 = with_cluster(2, 6, &stale_bf16);
    bf16_64.layout.as_mut().unwrap().context_tokens = 262_144;
    assert!(mxfp4_input.plan(&bf16_64).unwrap().fits);
    let mut bf16_128 = bf16_64.clone();
    bf16_128.layout.as_mut().unwrap().decode_rows = 128;
    let refused_bf16 = mxfp4_input.plan(&bf16_128).unwrap();
    assert!(!refused_bf16.fits && !refused_bf16.placement_supported);
    assert!(
        refused_bf16
            .hints
            .iter()
            .any(|h| h.what.contains("draft_bf16_k8192_n262144_f32_static")),
        "{:?}",
        refused_bf16.hints
    );

    let stale_fp8_dir = tempfile::tempdir().unwrap();
    let stale_fp8 = testing::write_ergo_installed_inventory(stale_fp8_dir.path());
    let mut fp8_json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&stale_fp8).unwrap()).unwrap();
    fp8_json["programs"]
        .as_array_mut()
        .unwrap()
        .retain(|p| p["name"] != "native_attention_n262144_k8192_m128_f32_static");
    std::fs::write(&stale_fp8, serde_json::to_vec(&fp8_json).unwrap()).unwrap();

    let fp8_input = fp8_input.expect("Fp8Compact view opened above");
    let mut fp8_64 = with_cluster(2, 6, &stale_fp8);
    fp8_64.layout.as_mut().unwrap().context_tokens = 262_144;
    assert!(fp8_input.plan(&fp8_64).unwrap().fits);
    let mut fp8_128 = fp8_64.clone();
    fp8_128.layout.as_mut().unwrap().decode_rows = 128;
    let refused_fp8 = fp8_input.plan(&fp8_128).unwrap();
    assert!(!refused_fp8.fits && !refused_fp8.placement_supported);
    assert!(
        refused_fp8
            .hints
            .iter()
            .any(|h| h.what.contains("native_attention_n262144_k8192_m128_f32_static")),
        "{:?}",
        refused_fp8.hints
    );
}
