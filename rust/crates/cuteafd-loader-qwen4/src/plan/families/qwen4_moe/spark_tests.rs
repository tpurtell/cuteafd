//! Spark layouts of the Qwen4-35B-A3B MC quants (#614, #691): the K4 routed experts past the
//! onboarded prefix run on GB10 Spark ranks at an even world (1, 2 or 4; no compact storage),
//! with every Spark rank's packed EXL3 arena, SM121 workspace/I/O/route staging (including
//! `m<c>-a8` siblings under `EXL3_PREFILL=int8`), RDMA/exchange transport, driver overhead,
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

const CODEBOOKS: [&str; 3] = ["mcg", "mul1", "fitq"];

/// The K4 quants' decoder tiers: FITQ t4/t6, MCG/MUL1 K4/K5.
fn k4_tiers(codebook: &str) -> [usize; 2] {
    if codebook == "fitq" { [4, 6] } else { [4, 5] }
}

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

/// Min (1 RTX + 2 Sparks), TP1/TP4, and max (2 RTX + 4 Sparks), with every routed layer on
/// the Sparks or a partial onboarded prefix, plus K8/K6 compact core views: every K4 Spark
/// layout admits with exact Spark-side EXL3 owners (weights, SM121 workspace/I/O/route staging,
/// RDMA rings/exchange, arena driver overhead, zero `"other"`), reconciling 1-to-1 with live
/// GB10 #614 `ostrich.log` measurements and respecting `EXL3_PREFILL=int8` vs `exact` (#691).
#[test]
fn mc_spark_layouts_admit_and_price_every_spark_owner() -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::tests::build_union_program_kit;
    // `fitq-wide`: routed gate / up inputs rotated in one 2048-wide block (#843). Every rank mixes its rows in
    // storage it already owns, so the layouts and their workspaces stay those of `fitq`.
    for snapshot in CODEBOOKS.into_iter().chain(["fitq-wide"]) {
        let codebook = snapshot.trim_end_matches("-wide");
        let dir = tempfile::tempdir()?;
        testing::write_qwen4_moe_mc_snapshot(dir.path(), snapshot, 4);
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let kit = tempfile::tempdir()?;
        // No SM121 FP8 role in the kit: MC Spark ranks run their own EXL3 package.
        let (manifest, _) = build_union_program_kit(kit.path(), false)?;
        testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, k4_tiers(codebook));
        if snapshot == "fitq-wide" {
            // Routed layers on Sparks alone still need the mix program of the build.
            use crate::placement::families::qwen4::moe_plan::tests::build_union_program_kit_without;
            let (name, kit) = (cuteafd_loader_placement::input_mix_program(2048, 2048), tempfile::tempdir()?);
            let (manifest, _) = build_union_program_kit_without(kit.path(), false, None, Some(&name))?;
            testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, k4_tiers(codebook));
            let reason = match input.plan(&options(1, 2, Some(0), &manifest)) {
                Ok(plan) => { assert!(!plan.native_serving_admitted); format!("{:?}", plan.hints) }
                Err(error) => format!("{error:#}"),
            };
            assert!(reason.contains(&name), "{reason}");
        }
        for (rtx, sparks) in [(1usize, 2usize), (1, 1), (2, 4), (1, 4)] {
            for onboard in [0usize, 12] {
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
                let catalog = input.expert_catalog()?;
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
        // EXL3_PREFILL=auto prices the smaller SM121 A8 prefill siblings on FITQ Sparks, while
        // MCG/MUL1 stay exact and keep identical Spark execution workspace bytes.
        let mut exact_opts = options(1, 2, Some(0), &manifest);
        exact_opts.layout.as_mut().unwrap().fitq_prefill = Request::Exact;
        let mut int8_opts = options(1, 2, Some(0), &manifest);
        int8_opts.layout.as_mut().unwrap().fitq_prefill = Request::Auto;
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
        if codebook == "fitq" {
            assert_eq!(spark_ws(&exact_rep), 12_874_412 + 164_971_076);
            assert_eq!(spark_ws(&int8_rep), 12_874_412 + 47_149_876);
            assert!(spark_ws(&int8_rep) < spark_ws(&exact_rep));
        } else {
            assert_eq!(spark_ws(&int8_rep), spark_ws(&exact_rep));
        }

        // The same quant without Sparks still plans cleanly.
        let report = input.plan(&options(1, 0, None, &manifest))?;
        assert!(
            report.fits && report.native_serving_admitted,
            "{codebook} RTX-only: {:?}",
            report.hints.iter().map(|h| &h.what).collect::<Vec<_>>()
        );

        // K8/K6 compact core views also admit with priced Spark ranks.
        for view in [CoreView::K8Compact, CoreView::K6Compact] {
            use crate::{placement::families::qwen4::moe_plan::tests::build_union_program_kit_with, placement::families::qwen4::moe_plan::Model};
            let model = Model::open_view(dir.path(), view)?;
            let dense = model.compact_core().map(testing::qwen4_moe_compact_programs);
            let kit = tempfile::tempdir()?;
            let (manifest, _) = build_union_program_kit_with(kit.path(), false, dense.as_ref())?;
            testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, k4_tiers(codebook));
            let mut opts = options(1, 2, Some(0), &manifest);
            opts.layout.as_mut().unwrap().fitq_prefill = Request::Exact;
            let report = PlanInput::open_view_with_families(&CheckpointView::select(dir.path(), view)?, crate::FAMILIES)?.plan(&opts)?;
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
    }
    Ok(())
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

    // Same fail-closed installed SM121 manifest validation for FITQ SyAv K3 and the FITQ Q pairs
    // (TP1, EXL3_PREFILL=int8): each package against its own census row.
    use cuteafd_loader_io::formats::exl3_storage::{FITQ_Q2K3, FITQ_Q2_TIERS, FITQ_Q3K3, FITQ_Q3_TIERS};
    for (bits, tiers, tag) in [(3, [2, 3], "k23"), (FITQ_Q3K3, FITQ_Q3_TIERS, "k23q3"), (FITQ_Q2K3, FITQ_Q2_TIERS, "k23q2")] {
        let k3_dir = tempfile::tempdir()?;
        testing::write_qwen4_moe_mc_snapshot(k3_dir.path(), "fitq", bits);
        testing::install_qwen4_moe_exl3_rtx_package(&manifest, "fitq", tiers);
        let k3_catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(&CheckpointView::select(k3_dir.path(), CoreView::Original)?, crate::FAMILIES)?;
        let k3_root = manifest.parent().unwrap().join(format!("exl3/exl3-qwen4moe-{tag}-fitq/tp1-rank0"));
        // As exported: every capacity in A16, and the A8 siblings of a package that ships them.
        for policy in [Request::Exact, Request::Auto] {
            for m in cuteafd_loader_plan::plan::layout::spark_slots::recorded_exl3_manifests("qwen4_moe",
                cuteafd_core::ExpertGeometry::QWEN4_MOE, 512, false, cuteafd_loader_io::Exl3Codebook::Fitq, Some(&tiers),
                2752, policy)? {
                let is_a8 = m.get("activations").and_then(|v| v.as_str()) == Some("a8");
                let cap_dir = k3_root.join(format!("m{}{}", m["capacity"], if is_a8 { "-a8" } else { "" }));
                std::fs::create_dir_all(&cap_dir)?;
                std::fs::write(cap_dir.join("v41_exl3.json"), serde_json::to_vec(&m)?)?;
            }
        }
        let k3_valid = Exl3Experts::read(&k3_catalog, Some(&manifest), 40, 1, 2752, Request::Auto)?
            .with_sparks(&k3_catalog, Some(&manifest), 1, 2752, 3, 64, MountMode::DirectMount, Request::Auto)?;
        assert_eq!(k3_valid.package(), format!("qwen4moe:exl3-{tag}-fitq"));
        assert_eq!(k3_valid.spark.as_ref().unwrap().ranks[0].width, 512);
        if tiers == [2, 3] {
            continue;
        }
        // The standard k23q3 package ships A8 programs and int8 is priced by them. The k23q2 one ships none:
        // auto prices the A16 ones it runs, unless a private `--fitq-q-a8` package adds them (#830).
        let workspace = |policy| -> anyhow::Result<_> {
            Ok(Exl3Experts::read(&k3_catalog, Some(&manifest), 40, 1, 2752, policy)?
                .with_sparks(&k3_catalog, Some(&manifest), 1, 2752, 3, 64, MountMode::DirectMount, policy)?
                .spark.unwrap().ranks[0].workspace)
        };
        let exact = workspace(Request::Exact)?;
        let ships = tiers == FITQ_Q3_TIERS;
        assert_eq!(workspace(Request::Auto)? != exact, ships, "{tag}");
        if ships {
            continue;
        }
        for mut m in cuteafd_loader_plan::plan::layout::spark_slots::recorded_exl3_manifests("qwen4_moe",
            cuteafd_core::ExpertGeometry::QWEN4_MOE, 512, false, cuteafd_loader_io::Exl3Codebook::Fitq, Some(&[2, 3]), 2752,
            Request::Auto)?.into_iter().filter(|m| m["activations"] == "a8") {
            m["bits"] = serde_json::json!(tiers);
            let dir = k3_root.join(format!("m{}-a8", m["capacity"]));
            std::fs::create_dir_all(&dir)?;
            std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec(&m)?)?;
        }
        assert_ne!(workspace(Request::Auto)?, exact, "{tag}");
        assert_eq!(workspace(Request::Exact)?, exact, "{tag}");
    }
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
        testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, k4_tiers(codebook));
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

/// Review #2364 & #726: the Spark recipe is the exact package of the checkpoint (codebook and
/// routed width, and the FITQ trellis family), never the codebook's K4 package. Each quant
/// resolves its own package; the K4 packages (#614, #691) and FITQ SyAv K2/K3 (#726) admit with
/// priced Spark owners at every even world (1, 2, 4) and refuse uneven TP3, while MCG-K2,
/// MUL1-K2 and FITQ t2p5 remain refused by name on the layout path (#630, #631) at every even world.
#[test]
fn mc_spark_layouts_use_each_quants_own_package() -> anyhow::Result<()> {
    use cuteafd_loader_io::formats::exl3_storage::{FITQ_Q2K2, FITQ_Q2K3, FITQ_Q2_TIERS, FITQ_Q3K2, FITQ_Q3K3, FITQ_Q3_TIERS, FITQ_T2P5};
    use crate::placement::families::qwen4::moe_plan::{tests::build_union_program_kit, Exl3Experts};
    for (codebook, bits, tiers, package) in [
        ("mcg", 4, [4, 5], "qwen4moe:exl3-k45"),
        ("mul1", 4, [4, 5], "qwen4moe:exl3-k45-mul1"),
        ("fitq", 4, [4, 6], "qwen4moe:exl3-k46-fitq"),
        ("mcg", 2, [2, 3], "qwen4moe:exl3-k23"),
        ("mul1", 2, [2, 3], "qwen4moe:exl3-k23-mul1"),
        ("fitq", 2, [2, 3], "qwen4moe:exl3-k23-fitq"),
        ("fitq", 3, [2, 3], "qwen4moe:exl3-k23-fitq"),
        ("fitq", FITQ_T2P5, [FITQ_T2P5, 3], "qwen4moe:exl3-k2p53-fitq"),
        ("fitq", FITQ_Q3K2, FITQ_Q3_TIERS, "qwen4moe:exl3-k23q3-fitq"),
        ("fitq", FITQ_Q3K3, FITQ_Q3_TIERS, "qwen4moe:exl3-k23q3-fitq"),
        ("fitq", FITQ_Q2K2, FITQ_Q2_TIERS, "qwen4moe:exl3-k23q2-fitq"),
        ("fitq", FITQ_Q2K3, FITQ_Q2_TIERS, "qwen4moe:exl3-k23q2-fitq"),
    ] {
        let label = format!("{codebook} K{bits}");
        let dir = tempfile::tempdir()?;
        testing::write_qwen4_moe_mc_snapshot(dir.path(), codebook, bits);
        let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let kit = tempfile::tempdir()?;
        let (manifest, _) = build_union_program_kit(kit.path(), false)?;
        testing::install_qwen4_moe_exl3_rtx_package(&manifest, codebook, tiers);
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(&CheckpointView::select(dir.path(), CoreView::Original)?, crate::FAMILIES)?;
        let experts = Exl3Experts::read(&catalog, Some(&manifest), 40, 1, 2048, Default::default())?;
        assert_eq!((experts.package(), experts.tiers.as_slice()), (package.to_string(), &tiers[..]), "{label}");
        let spark_admitted = bits == 4 || (codebook == "fitq" && bits != FITQ_T2P5);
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
    }
    Ok(())
}

/// The `FITQ-K3-MC` 1× RTX + 1 Spark layout (`CORE_VIEW=k8-compact` & `original`,
/// `RTX_EXPERT_LAYERS=0`, `SPECULATOR=off`, `DECODE_GRAPHS=off`, #726): plans cleanly with
/// `fits && native_serving_admitted`, zero `"other"` items, exact Spark weight arena + SM121
/// A8/Exact prefill workspace + RDMA owners. Also exercises the pinned real snapshot when
/// `CUTEAFD_DEPLOYMENT_TEST_HF_HOME` is present.
#[test]
fn fitq_k3_mc_k8_1rtx_1spark_card_plans_cleanly_with_exact_spark_owners() -> anyhow::Result<()> {
    use crate::{placement::families::qwen4::moe_plan::tests::build_union_program_kit_with, placement::families::qwen4::moe_plan::Model};
    let check_snapshot = |snap: &std::path::Path, label: &str| -> anyhow::Result<()> {
        let model = Model::open_view(snap, CoreView::K8Compact)?;
        let dense = model.compact_core().map(testing::qwen4_moe_compact_programs);
        let kit = tempfile::tempdir()?;
        let (manifest, _) = build_union_program_kit_with(kit.path(), false, dense.as_ref())?;
        testing::install_qwen4_moe_exl3_rtx_package(&manifest, "fitq", [2, 3]);

        // 1. Original view: exercises both EXL3_PREFILL=int8 (SM121 A8 prefill siblings) and exact.
        let orig_input = PlanInput::open_with_families(snap, crate::FAMILIES)?;
        let mut int8_opts = options(1, 1, Some(0), &manifest);
        int8_opts.layout.as_mut().unwrap().fitq_prefill = Request::Auto;
        let int8_rep = orig_input.plan(&int8_opts)?;
        assert!(
            int8_rep.fits && int8_rep.native_serving_admitted,
            "{label} original int8: {:?}",
            int8_rep.hints.iter().map(|h| &h.what).collect::<Vec<_>>()
        );
        assert_eq!(int8_rep.onboard_layers, Some(0), "{label}");
        assert_eq!(
            int8_rep.experts.as_ref().map(|c| (c.package.as_str(), c.spark_worlds.as_slice())),
            Some(("qwen4moe:exl3-k23-fitq", &[1usize, 2, 4][..])),
            "{label}"
        );

        let mut exact_opts = options(1, 1, Some(0), &manifest);
        exact_opts.layout.as_mut().unwrap().fitq_prefill = Request::Exact;
        let exact_rep = orig_input.plan(&exact_opts)?;
        assert!(
            exact_rep.fits && exact_rep.native_serving_admitted,
            "{label} original exact: {:?}",
            exact_rep.hints.iter().map(|h| &h.what).collect::<Vec<_>>()
        );

        // 2. K8-compact view (card core view; test fixture dense_trellis_k6 ships A16 core).
        let k8_view = CheckpointView::select(snap, CoreView::K8Compact)?;
        let k8_rep = PlanInput::open_view_with_families(&k8_view, crate::FAMILIES)?.plan(&exact_opts)?;
        assert!(
            k8_rep.fits && k8_rep.native_serving_admitted,
            "{label} k8-compact: {:?}",
            k8_rep.hints.iter().map(|h| &h.what).collect::<Vec<_>>()
        );

        let group_bytes = |dev: &cuteafd_core::memory_layout::DeviceLayout, group: &str| -> u64 {
            dev.items.iter().filter(|i| i.group == group).map(|i| i.bytes).sum()
        };
        for (tag, rep) in [("original-int8", &int8_rep), ("original-exact", &exact_rep), ("k8-compact", &k8_rep)] {
            let layout = rep.memory_layout.as_ref().expect("solved MemoryLayout");
            for dev in &layout.devices {
                assert!(
                    dev.items.iter().all(|item| !item.group.eq_ignore_ascii_case("other")),
                    "{label} {tag} {:?} {}: unexpected Other item",
                    dev.kind,
                    dev.index
                );
            }
        }
        fn spark0_of(rep: &cuteafd_loader_plan::plan::PlanReport) -> &cuteafd_core::memory_layout::DeviceLayout {
            rep.memory_layout
                .as_ref()
                .unwrap()
                .devices
                .iter()
                .find(|d| d.kind == DeviceKind::Spark && d.index == 0)
                .expect("spark0 device")
        }
        let spark0 = spark0_of(&int8_rep);
        let exact_spark0 = spark0_of(&exact_rep);
        let k8_spark0 = spark0_of(&k8_rep);
        let catalog = orig_input.expert_catalog()?;
        let expected_arena = cuteafd_loader_placement::serving_capacity::PackedWeightRegions::new(
            (0..40)
                .map(|layer| {
                    Ok(catalog
                        .exl3_spark_residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), 1, 0)?
                        .device_arena_layout()?
                        .1)
                })
                .collect::<anyhow::Result<Vec<_>>>()?,
        )?
        .bytes as u64;
        assert_eq!(group_bytes(spark0, "weight arena"), expected_arena, "{label}");
        assert_eq!(group_bytes(k8_spark0, "weight arena"), expected_arena, "{label} k8");
        assert_eq!(group_bytes(spark0, "EXL3 Spark execution workspace"), 13_857_452 + 54_186_804, "{label} int8 ws");
        assert_eq!(
            group_bytes(exact_spark0, "EXL3 Spark execution workspace"),
            13_857_452 + 198_722_628,
            "{label} exact ws"
        );
        let rings = cuteafd_loader_plan::plan::layout::configured_spark_rings()?;
        let span = |wire: u64| wire.max(rings.slot_bytes as u64).min(64 << 20).next_multiple_of(4096) * rings.depth as u64;
        let request = (96u64 + 2752 * (40 + 12 * 8)).next_multiple_of(16) + 2752 * 2048 * 2;
        let reply = 96 + 2752 * (4 + 2 * 2048);
        let expected = span(request) + span(reply);
        for rep in [&int8_rep, &exact_rep, &k8_rep] {
            assert_eq!(group_bytes(spark0_of(rep), "EXL3 Spark RDMA rings"), expected, "{label}");
            let host = rep.host_ledger.as_ref().unwrap().items.iter()
                .filter(|i| i.group == "transport/rdma-rings").map(|i| i.bytes).sum::<u64>();
            assert_eq!(host, expected, "{label}");
        }
        assert_eq!(group_bytes(spark0, "EXL3 Spark host exchange"), 11_448_320, "{label}");
        assert_eq!(group_bytes(spark0, "EXL3 Spark row indices"), 11_008, "{label}");
        assert_eq!(group_bytes(spark0, "EXL3 Spark endpoint staging"), 11_136, "{label}");
        eprintln!(
            "FITQ-K3-MC 1xRTX+1Spark ({label}): arena={} int8_ws={} exact_ws={} spark0_int8_used={} spark0_k8_used={}",
            expected_arena,
            group_bytes(spark0, "EXL3 Spark execution workspace"),
            group_bytes(exact_spark0, "EXL3 Spark execution workspace"),
            spark0.used_bytes(),
            k8_spark0.used_bytes(),
        );
        Ok(())
    };

    let synth = tempfile::tempdir()?;
    testing::write_qwen4_moe_mc_snapshot(synth.path(), "fitq", 3);
    check_snapshot(synth.path(), "synthetic")?;

    if let Some(hf_home) = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME") {
        let real = std::path::PathBuf::from(hf_home)
            .join("hub/models--wrldsuksgo2mars--Qwen4-35B-A3B-FITQ-K3-MC/snapshots/2d68fa3fd0121564a6088a4d7509b4aa888bc577");
        if real.is_dir() {
            check_snapshot(&real, "real-hf-snapshot")?;
        }
    }
    Ok(())
}
