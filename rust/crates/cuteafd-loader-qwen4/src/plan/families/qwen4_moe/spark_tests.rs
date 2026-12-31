//! Spark layouts of the Qwen4-35B-A3B MC quants (#614, #691): the K4 routed experts past the
//! onboarded prefix run on GB10 Spark ranks at an even world (1, 2 or 4; no compact storage),
//! with every Spark rank's packed EXL3 arena, SM121 workspace/I/O/route staging,
//! RDMA/exchange transport, driver overhead,
//! and Load-phase mount/push staging priced directly in the `QwenMoe` contract.
use cuteafd_loader_placement::placement::OnboardSetting;
use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
use cuteafd_loader_placement::plan::fitq_prefill::Request;
use cuteafd_loader_plan::{plan::ExpertPlacement, plan::PlanInput, plan::PlanOptions};
use crate::plan::testing;
use cuteafd_core::memory_layout::{
    DeviceKind, DRIVER_PAGE_TABLES_GROUP, SPARK_WORKER_PROCESS_RESIDENT_BYTES,
    SPARK_WORKER_PROCESS_RESIDENT_GROUP,
};

pub(super) const CODEBOOKS: [&str; 2] = ["mcg", "mul1"];

fn options(rtx: usize, sparks: usize, onboard: Option<usize>, manifest: &std::path::Path) -> PlanOptions {
    use cuteafd_loader_plan::{plan::layout::LayoutOptions, plan::MediaMode};
    let mut layout = LayoutOptions::default();
    layout.rtx_bytes = vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; rtx];
    layout.head_split = rtx == 2;
    layout.host_memory = Some(testing::SimulatedHost::raptor().host_ram);
    layout.native_mtp_layers = 0;
    layout.concurrency = 16;
    layout.decode_graphs = false;
    layout.spark_bytes = 128 << 30;
    layout.onboard = onboard.map(OnboardSetting::Layers);
    layout.workspace_manifest = Some(manifest.to_path_buf());
    PlanOptions {
        placement: ExpertPlacement::from_spark_ranks(sparks),
        vision: MediaMode::Off,
        audio: MediaMode::Off,
        draft_ownership: Some(cuteafd_loader_plan::plan::spec::DraftOwnership::None),
        layout: Some(layout),
        ..Default::default()
    }
}

#[test]
fn auto_onboard_preserves_malformed_ring_diagnostic() -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::tests::build_union_program_kit;
    const DEPTH: &str = "CUTEAFD_VERBS_HOST_RING_DEPTH";
    const SLOT: &str = "CUTEAFD_VERBS_HOST_RING_SLOT_BYTES";
    const CASE: &str = "CUTEAFD_TEST_INVALID_AUTO_RING";
    let Ok(key) = std::env::var(CASE) else {
        for (key, value) in [(DEPTH, "9"), (SLOT, "bad")] {
            let status = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                .env_remove(DEPTH).env_remove(SLOT).env(key, value).env(CASE, key).status()?;
            assert!(status.success());
        }
        return Ok(());
    };
    let dir = tempfile::tempdir()?;
    testing::write_qwen4_moe_mc_snapshot(dir.path(), "mcg", 4);
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let kit = tempfile::tempdir()?;
    let (manifest, _) = build_union_program_kit(kit.path(), false)?;
    testing::install_qwen4_moe_exl3_rtx_package(&manifest, "mcg", [4, 5]);
    let report = input.plan(&options(1, 2, None, &manifest))?;
    assert!(!report.fits && report.hints.iter().any(|hint| hint.what.contains(&key)), "{:?}", report.hints);
    Ok(())
}

pub(super) fn check_spark_layout_snapshot(
    snapshot: &'static str,
    topologies: &[(usize, usize)],
    onboards: &[usize],
    compact_views: &[CoreView],
    check_rtx_only: bool,
) -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::tests::build_union_program_kit;
    let codebook = snapshot;
    let dir = tempfile::tempdir()?;
    testing::write_qwen4_moe_mc_snapshot(dir.path(), snapshot, 4);
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let kit = tempfile::tempdir()?;
    // No SM121 FP8 role in the kit: MC Spark ranks run their own EXL3 package.
    let (manifest, _) = build_union_program_kit(kit.path(), false)?;
    if codebook == "mul1" {
        testing::install_qwen4_moe_exl3_exports(&manifest, cuteafd_loader_io::Exl3Codebook::Mul1, [4, 5], true);
    } else {
        testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, [4, 5]);
    }
    let catalog = input.expert_catalog()?;
    for &(rtx, sparks) in topologies {
        for &onboard in onboards {
            let mut opts = options(rtx, sparks, Some(onboard), &manifest);
            opts.layout.as_mut().unwrap().fitq_prefill = Request::Exact;
            let report = input.plan(&opts)?;
            let label = format!("{snapshot} {rtx} RTX + {sparks} Sparks, onboard {onboard}");
            assert!(
                report.fits && report.native_serving_admitted,
                "{label}: {:?}",
                report.hints.iter().map(|h| &h.what).collect::<Vec<_>>()
            );
            assert_eq!(report.onboard_layers, Some(onboard), "{label}");
            assert_eq!(
                report.experts.as_ref().map(|c| c.spark_worlds.as_slice()),
                Some(&[1usize, 2, 4][..]),
                "{label}"
            );
            let layout = report.memory_layout.as_ref().expect("solved MemoryLayout");
            let spark_devices: Vec<_> = layout
                .devices
                .iter()
                .filter(|d| d.kind == DeviceKind::Spark)
                .collect();
            assert_eq!(spark_devices.len(), sparks, "{label}");
            let expected_arena = cuteafd_loader_placement::serving_capacity::PackedWeightRegions::new(
                (onboard..40)
                    .map(|layer| {
                        Ok(catalog
                            .exl3_spark_residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), sparks, 0)?
                            .device_arena_layout()?
                            .1)
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?,
            )?
            .bytes as u64;
            let expected_overhead =
                cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(expected_arena);
            for (rank, dev) in spark_devices.iter().enumerate() {
                assert_eq!(dev.index as usize, rank, "{label}");
                assert!(
                    dev.items.iter().all(|item| !item.group.eq_ignore_ascii_case("other")),
                    "{label} rank {rank}: unexpected Other item"
                );
                let group_bytes = |group: &str| -> u64 {
                    dev.items.iter().filter(|i| i.group == group).map(|i| i.bytes).sum()
                };
                assert_eq!(group_bytes("weight arena"), expected_arena, "{label} rank {rank}");
                let driver_rows: Vec<_> = dev
                    .items
                    .iter()
                    .filter(|i| i.group == DRIVER_PAGE_TABLES_GROUP)
                    .collect();
                assert_eq!(driver_rows.len(), 1, "{label} rank {rank}: must not duplicate driver page tables");
                assert_eq!(driver_rows[0].bytes, expected_overhead, "{label} rank {rank}");
                assert!(
                    driver_rows[0].format.contains(&format!("qwen4moe:exl3.spark{rank}.weights")),
                    "{label} rank {rank}: driver page table format = {}",
                    driver_rows[0].format
                );
                assert!(group_bytes("EXL3 Spark execution workspace") > 0, "{label} rank {rank}");
                assert!(group_bytes("EXL3 Spark execution I/O") > 0, "{label} rank {rank}");
                assert!(group_bytes("EXL3 Spark route staging") > 0, "{label} rank {rank}");
                assert_eq!(group_bytes("EXL3 Spark RDMA rings"), 183_468_032, "{label} rank {rank}");
                assert_eq!(group_bytes("EXL3 Spark host exchange"), 11_448_320, "{label} rank {rank}");
                assert_eq!(group_bytes("EXL3 Spark row indices"), 11_008, "{label} rank {rank}");
                assert_eq!(group_bytes("EXL3 Spark endpoint staging"), 11_136, "{label} rank {rank}");
                // Live GB10 #614 ostrich.log exact parity for MCG/MUL1 TP2 onboard=0 at default 3x2752 prefill
                // (excluding the offline-only `SPARK_WORKER_PROCESS_RESIDENT_GROUP` baseline and the
                // auto-promoted Spark Remote Engram PLE arena + registration items from Item #954).
                if matches!(codebook, "mcg" | "mul1") && sparks == 2 && onboard == 0 {
                    use cuteafd_core::remote_arena::{
                        OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_REGISTRATION,
                    };
                    assert_eq!(expected_arena, 8_388_608_000, "{label}");
                    assert_eq!(
                        group_bytes("EXL3 Spark execution workspace")
                            + group_bytes("EXL3 Spark execution I/O"),
                        189_455_088,
                        "{label}"
                    );
                    assert_eq!(group_bytes("EXL3 Spark route staging"), 532_480, "{label}");
                    assert_eq!(
                        group_bytes(SPARK_WORKER_PROCESS_RESIDENT_GROUP),
                        SPARK_WORKER_PROCESS_RESIDENT_BYTES,
                        "{label}"
                    );
                    let engram_bytes = group_bytes(OWNER_REMOTE_ARENA_ENGRAM);
                    let reg_bytes = group_bytes(OWNER_REMOTE_ARENA_REGISTRATION);
                    assert!(engram_bytes > 0 && reg_bytes > 0, "{label} expected auto Spark PLE items");
                    assert_eq!(
                        dev.used_bytes()
                            - SPARK_WORKER_PROCESS_RESIDENT_BYTES
                            - engram_bytes
                            - reg_bytes,
                        8_871_838_064,
                        "{label} exact ostrich serve_peak"
                    );
                }
            }
        }
    }
    let mut exact_opts = options(1, 2, Some(0), &manifest);
    exact_opts.layout.as_mut().unwrap().fitq_prefill = Request::Exact;
    let mut int8_opts = options(1, 2, Some(0), &manifest);
    int8_opts.layout.as_mut().unwrap().fitq_prefill = if codebook == "mul1" { Request::Int8 } else { Request::Auto };
    let exact_rep = input.plan(&exact_opts)?;
    let int8_rep = input.plan(&int8_opts)?;
    assert!(exact_rep.fits && int8_rep.fits, "{codebook}");
    let spark_ws = |rep: &cuteafd_loader_plan::plan::PlanReport| -> u64 {
        rep.memory_layout.as_ref().unwrap().devices.iter()
            .find(|d| d.kind == DeviceKind::Spark && d.index == 0)
            .unwrap()
            .items.iter()
            .filter(|i| i.group == "EXL3 Spark execution workspace")
            .map(|i| i.bytes)
            .sum()
    };
    assert_eq!(spark_ws(&int8_rep), spark_ws(&exact_rep));

    if check_rtx_only {
        // The same quant without Sparks still plans cleanly.
        let report = input.plan(&options(1, 0, None, &manifest))?;
        assert!(
            report.fits && report.native_serving_admitted,
            "{codebook} RTX-only: {:?}",
            report.hints.iter().map(|h| &h.what).collect::<Vec<_>>()
        );
    }

    // K8/K6 compact core views also admit with priced Spark ranks.
    for &view in compact_views {
        use crate::{families::qwen4::moe_fp8::Qwen4MoeMc, placement::families::qwen4::moe_plan::tests::build_union_program_kit_with};
        let view_input = PlanInput::open_view_with_families(&CheckpointView::select(dir.path(), view)?, crate::FAMILIES)?;
        let mc = Qwen4MoeMc::from_checkpoint(view_input.checkpoint())?;
        let dense = (!mc.core.is_empty()).then(|| testing::qwen4_moe_compact_programs(&mc.core));
        let kit = tempfile::tempdir()?;
        let (manifest, _) = build_union_program_kit_with(kit.path(), false, dense.as_ref())?;
        testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, [4, 5]);
        let mut opts = options(1, 2, Some(0), &manifest);
        opts.layout.as_mut().unwrap().fitq_prefill = Request::Exact;
        let report = view_input.plan(&opts)?;
        assert!(
            report.fits && report.native_serving_admitted,
            "{codebook} {view}: {:?}",
            report.hints.iter().map(|h| &h.what).collect::<Vec<_>>()
        );
        let spark0 = report.memory_layout.as_ref().unwrap().devices.iter()
            .find(|d| d.kind == DeviceKind::Spark && d.index == 0)
            .expect("spark0 ledger");
        assert!(spark0.used_bytes() > 8_000_000_000, "{codebook} {view}");
    }
    Ok(())
}

/// Min (1 RTX + 2 Sparks), TP1/TP4, and max (2 RTX + 4 Sparks), with every routed layer on
/// the Sparks or a partial onboarded prefix: every K4 Spark layout admits with exact Spark-side
/// EXL3 owners (weights, SM121 workspace/I/O/route staging, RDMA rings/exchange, arena driver
/// overhead, zero `"other"`), reconciling 1-to-1 with live GB10 #614 `ostrich.log` measurements
/// and respecting `EXL3_PREFILL=int8` vs `exact` (#691).
#[test]
fn mc_spark_layouts_admit_and_price_every_spark_owner() -> anyhow::Result<()> {
    check_spark_layout_snapshot(
        "mcg",
        &[(1, 2), (1, 1), (2, 4), (1, 4)],
        &[0, 12],
        &[],
        true,
    )
}

#[test]
fn mc_spark_layouts_admit_compact_core_views() -> anyhow::Result<()> {
    check_spark_layout_snapshot(
        "mcg",
        &[],
        &[],
        &[CoreView::K8Compact, CoreView::K6Compact],
        false,
    )
}

#[test]
fn mc_spark_layouts_admit_and_price_mul1() -> anyhow::Result<()> {
    // MUL1 verifies exact ostrich parity + A8==Exact.
    check_spark_layout_snapshot("mul1", &[(1, 2)], &[0], &[], false)
}

/// Undersized Spark budgets now actually constrain admission: pinning all 40 layers onto Sparks
/// refuses fail-closed when a rank cannot hold its arena + workspace + headroom, while automatic
/// onboarding shifts layers onto RTX so the remaining Spark suffix fits.
#[test]
fn undersized_spark_budget_refuses_all_spark_and_shifts_auto_onboarding() -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::tests::build_union_program_kit;
    let dir = tempfile::tempdir()?;
    testing::write_qwen4_moe_mc_snapshot(dir.path(), "mcg", 4);
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let kit = tempfile::tempdir()?;
    let (manifest, _) = build_union_program_kit(kit.path(), false)?;
    testing::install_qwen4_moe_exl3_rtx_package(&manifest, "mcg", [4, 5]);

    // 40 layers on TP2 need 8,871,838,064 B at serve peak (exceeding the DirectMount load peak of
    // 8,780,955,648 B), plus `SPARK_WORKER_PROCESS_RESIDENT_BYTES` in the offline full-device
    // layout (10,468,444,528 B total):
    // - exact offline total admits pinned `onboard=0`;
    // - 1 byte below the solver's serve peak refuses inside `QwenMoe::forecast()` itself;
    // - an 8 GiB Spark budget refuses pinned `onboard=0`, while `onboard=None` (auto) shifts
    //   layers onto RTX so the deployment admits.
    const EXACT_TP2_SERVE_PEAK: u64 = 8_871_838_064;
    let exact_offline_total = EXACT_TP2_SERVE_PEAK + SPARK_WORKER_PROCESS_RESIDENT_BYTES;
    let mut exact_fit = options(1, 2, Some(0), &manifest);
    exact_fit.layout.as_mut().unwrap().spark_bytes = exact_offline_total;
    let admitted = input.plan(&exact_fit)?;
    assert!(
        admitted.fits && admitted.native_serving_admitted,
        "exact TP2 offline total must admit onboard=0: {:?}",
        admitted.hints.iter().map(|h| &h.what).collect::<Vec<_>>()
    );

    let mut pinned = options(1, 2, Some(0), &manifest);
    pinned.layout.as_mut().unwrap().spark_bytes = EXACT_TP2_SERVE_PEAK - 1;
    let refused = input.plan(&pinned)?;
    assert!(
        !refused.fits
            && !refused.native_serving_admitted
            && refused.hints.iter().any(|h| h.what.contains("Qwen4 MoE placement refused")),
        "1 byte below serve peak must refuse inside QwenMoe::forecast(): {:?}",
        refused.hints.iter().map(|h| &h.what).collect::<Vec<_>>()
    );

    // With onboard=None (auto) and an 8 GiB Spark budget, the solver shifts layers onto RTX
    // so the deployment admits cleanly.
    let mut auto = options(1, 2, None, &manifest);
    auto.layout.as_mut().unwrap().spark_bytes = 8 << 30;
    let solved = input.plan(&auto)?;
    assert!(
        solved.fits && solved.native_serving_admitted,
        "auto onboarding should fit: {:?}",
        solved.hints.iter().map(|h| &h.what).collect::<Vec<_>>()
    );
    assert!(solved.onboard_layers.unwrap_or(0) > 0);
    Ok(())
}

/// When an installed `tp<world>-rank<r>` SM121 package sits beside `PROGRAMS.json`, `Exl3Experts`
/// reads and validates its capacity manifests directly and fails closed on wrong architecture
/// or missing/mislabeled manifests instead of silently falling back to the census.
#[test]
fn installed_spark_package_manifests_are_validated_fail_closed() -> anyhow::Result<()> {
    use crate::{placement::families::qwen4::moe_plan::tests::build_union_program_kit, placement::families::qwen4::moe_plan::Exl3Experts, placement::families::qwen4::moe_plan::MountMode};
    let dir = tempfile::tempdir()?;
    testing::write_qwen4_moe_mc_snapshot(dir.path(), "mcg", 4);
    let kit = tempfile::tempdir()?;
    let (manifest, _) = build_union_program_kit(kit.path(), false)?;
    testing::install_qwen4_moe_exl3_rtx_package(&manifest, "mcg", [4, 5]);
    let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(&CheckpointView::select(dir.path(), CoreView::Original)?, crate::FAMILIES)?;

    // Install valid SM121 manifests copied from the census for tp2-rank{0,1}.
    let pkg_root = manifest.parent().unwrap().join("exl3/exl3-qwen4moe-k45");
    for rank in 0..2 {
        let rank_dir = pkg_root.join(format!("tp2-rank{rank}"));
        let manifests = cuteafd_loader_plan::plan::layout::spark_slots::recorded_exl3_manifests(
            "qwen4_moe",
            cuteafd_core::ExpertGeometry::QWEN4_MOE,
            256,
            false,
            cuteafd_loader_io::Exl3Codebook::Mcg,
            Some(&[4, 5]),
            2752,
            Request::Exact,
        )?;
        for m in manifests {
            let cap = m["capacity"].as_u64().unwrap();
            let cap_dir = rank_dir.join(format!("m{cap}"));
            std::fs::create_dir_all(&cap_dir)?;
            std::fs::write(cap_dir.join("v41_exl3.json"), serde_json::to_vec(&m)?)?;
        }
    }
    let valid = Exl3Experts::read(&catalog, Some(&manifest), 40, 1, 2752, Request::Exact)?
        .with_sparks(&catalog, Some(&manifest), 2, 2752, 3, 64, MountMode::DirectMount, Request::Exact)?;
    assert_eq!(valid.spark.as_ref().unwrap().ranks[0].workspace.device_bytes, 189_455_088);

    // Tamper tp2-rank0/m2752/v41_exl3.json to SM120 -> must fail closed, never fall back to census.
    let bad_path = pkg_root.join("tp2-rank0/m2752/v41_exl3.json");
    let mut tampered: serde_json::Value = serde_json::from_slice(&std::fs::read(&bad_path)?)?;
    tampered["compute"] = serde_json::json!([12, 0]);
    std::fs::write(&bad_path, serde_json::to_vec(&tampered)?)?;
    assert!(
        Exl3Experts::read(&catalog, Some(&manifest), 40, 1, 2752, Request::Exact)?
            .with_sparks(&catalog, Some(&manifest), 2, 2752, 3, 64, MountMode::DirectMount, Request::Exact)
            .is_err(),
        "tampered installed SM121 manifest must fail closed"
    );

    Ok(())
}

/// Three Sparks split the four H128 blocks unevenly, which would need compact EXL3 storage;
/// no Qwen4 MoE codebook has it, so the plan refuses the world by name.
#[test]
fn mc_spark_layouts_refuse_uneven_worlds() -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::tests::build_union_program_kit;
    for codebook in CODEBOOKS {
        let dir = tempfile::tempdir()?;
        testing::write_qwen4_moe_mc_snapshot(dir.path(), codebook, 4);
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let kit = tempfile::tempdir()?;
        let (manifest, _) = build_union_program_kit(kit.path(), false)?;
        testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, [4, 5]);
        let report = input.plan(&options(1, 3, Some(0), &manifest))?;
        assert!(!report.native_serving_admitted, "{codebook}");
        assert!(
            report.hints.iter().any(|h| h.what.contains("TP3") && h.what.contains("unevenly")),
            "{codebook}: {:?}",
            report.hints.iter().map(|h| &h.what).collect::<Vec<_>>()
        );
    }
    Ok(())
}

pub(super) fn check_spark_quant_package(
    codebook: &'static str,
    bits: usize,
    tiers: [usize; 2],
    package: &'static str,
) -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::{tests::build_union_program_kit, Exl3Experts};
    let label = format!("{codebook} K{bits}");
    let dir = tempfile::tempdir()?;
    testing::write_qwen4_moe_mc_snapshot(dir.path(), codebook, bits);
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let kit = tempfile::tempdir()?;
    let (manifest, _) = build_union_program_kit(kit.path(), false)?;
    testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, tiers);
    let catalog = input.expert_catalog()?;
    let experts = Exl3Experts::read(&catalog, Some(&manifest), 40, 1, 2048, Default::default())?;
    assert_eq!((experts.package(), experts.tiers.as_slice()), (package.to_string(), &tiers[..]), "{label}");
    let spark_admitted = bits == 4;
    for sparks in [1usize, 2, 4] {
        let report = input.plan(&options(1, sparks, Some(0), &manifest))?;
        let refusal = report.hints.iter().find(|h| h.what.contains("no Spark layouts yet"));
        if spark_admitted {
            assert!(
                report.fits && report.native_serving_admitted && refusal.is_none(),
                "{label} {sparks} Sparks: {:?}",
                report.hints.iter().map(|h| &h.what).collect::<Vec<_>>()
            );
        } else {
            assert!(
                !report.native_serving_admitted
                    && refusal.is_some_and(|h| h.what.contains(package) && h.what.contains("#630")),
                "{label} {sparks} Sparks: {:?}",
                report.hints.iter().map(|h| &h.what).collect::<Vec<_>>()
            );
        }
    }
    if spark_admitted {
        let uneven = input.plan(&options(1, 3, Some(0), &manifest))?;
        assert!(
            !uneven.native_serving_admitted
                && uneven.hints.iter().any(|h| h.what.contains("TP3") && h.what.contains("unevenly")),
            "{label} TP3: {:?}",
            uneven.hints.iter().map(|h| &h.what).collect::<Vec<_>>()
        );
    }
    Ok(())
}

#[test]
fn mc_spark_layouts_use_each_quants_own_package() -> anyhow::Result<()> {
    for (codebook, bits, tiers, package) in [
        ("mcg", 4, [4, 5], "qwen4moe:exl3-k45"),
        ("mul1", 2, [2, 3], "qwen4moe:exl3-k23-mul1"),
    ] {
        check_spark_quant_package(codebook, bits, tiers, package)?;
    }
    Ok(())
}

/// `#1623`: Qwen4 MoE `KV_TIER=spark` + `HOST_CACHE_BYTES=auto` charges exact byte-bounded
/// mark-vault pinned bytes (`<= 4 GiB`, not 32 GiB!) in `report.host_budget_bytes` and
/// `report.host_ledger`, honors explicit `12 GiB` override, and matches `plan_kv_tier_host_vault`.
#[test]
fn qwen4_moe_kv_tier_spark_charges_exact_byte_bounded_mark_vault_bytes() -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::tests::build_union_program_kit;
    use cuteafd_core::prefix::{KvTierPlanMode, AUTO_SPARK_MARK_MAX_BYTES};
    use cuteafd_core::remote_arena::{OWNER_REMOTE_ARENA_KV, OWNER_REMOTE_ARENA_REGISTRATION};

    let dir = tempfile::tempdir()?;
    testing::write_qwen4_moe_mc_snapshot(dir.path(), "mcg", 4);
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let kit = tempfile::tempdir()?;
    let (manifest, _) = build_union_program_kit(kit.path(), false)?;
    testing::install_qwen4_moe_exl3_rtx_package(&manifest, "mcg", [4, 5]);

    // 1. `KV_TIER=spark` + `HOST_CACHE_BYTES=auto`: pinned mark vault <= 4 GiB (NOT 32 GiB).
    let mut opts_auto = options(1, 4, Some(0), &manifest);
    {
        let layout = opts_auto.layout.as_mut().unwrap();
        layout.fitq_prefill = Request::Exact;
        layout.kv_tier = KvTierPlanMode::Spark;
        layout.host_cache_bytes = None;
    }
    let rep_auto = input.plan(&opts_auto)?;
    assert!(
        rep_auto.fits && rep_auto.placement_supported,
        "qwen4_moe spark auto: {:?}",
        rep_auto.hints
    );
    assert!(
        rep_auto.host_budget_bytes > 0 && rep_auto.host_budget_bytes <= AUTO_SPARK_MARK_MAX_BYTES,
        "Qwen4 MoE Spark auto must stay <= 4 GiB, got {} B",
        rep_auto.host_budget_bytes
    );
    assert_eq!(
        rep_auto.host_ledger.as_ref().unwrap().host_budget_bytes,
        rep_auto.host_budget_bytes
    );
    let spark0 = rep_auto
        .memory_layout
        .as_ref()
        .unwrap()
        .devices
        .iter()
        .find(|d| d.kind == DeviceKind::Spark && d.index == 0)
        .expect("spark0");
    assert!(spark0.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_KV && i.bytes > 0));
    assert!(spark0.items.iter().any(|i| i.group == OWNER_REMOTE_ARENA_REGISTRATION && i.bytes > 0));

    // 2. Explicit `HOST_CACHE_BYTES=12 GiB` overrides the 4 GiB auto cap.
    let mut opts_explicit = options(1, 4, Some(0), &manifest);
    {
        let layout = opts_explicit.layout.as_mut().unwrap();
        layout.fitq_prefill = Request::Exact;
        layout.kv_tier = KvTierPlanMode::Spark;
        layout.host_cache_bytes = Some(12 << 30);
    }
    let rep_explicit = input.plan(&opts_explicit)?;
    assert!(
        rep_explicit.fits && rep_explicit.placement_supported,
        "qwen4_moe spark explicit: {:?}",
        rep_explicit.hints
    );
    assert!(
        rep_explicit.host_budget_bytes > AUTO_SPARK_MARK_MAX_BYTES
            && rep_explicit.host_budget_bytes <= (12 << 30),
        "Qwen4 MoE explicit 12 GiB override got {} B",
        rep_explicit.host_budget_bytes
    );
    assert_eq!(
        rep_explicit.host_ledger.as_ref().unwrap().host_budget_bytes,
        rep_explicit.host_budget_bytes
    );

    // 3. `KV_TIER=host-ddr5` succeeds and reports exact host_budget_bytes == host_ledger.
    let mut opts_ddr5 = options(1, 4, Some(0), &manifest);
    {
        let layout = opts_ddr5.layout.as_mut().unwrap();
        layout.fitq_prefill = Request::Exact;
        layout.kv_tier = KvTierPlanMode::HostDdr5;
        layout.host_cache_bytes = None;
    }
    let rep_ddr5 = input.plan(&opts_ddr5)?;
    assert!(
        rep_ddr5.fits && rep_ddr5.placement_supported,
        "qwen4_moe host-ddr5: {:?}",
        rep_ddr5.hints
    );
    assert_eq!(
        rep_ddr5.host_ledger.as_ref().unwrap().host_budget_bytes,
        rep_ddr5.host_budget_bytes
    );
    assert!(rep_ddr5.host_budget_bytes > AUTO_SPARK_MARK_MAX_BYTES);
    Ok(())
}
