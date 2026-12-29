//! Synthetic routed EXL3 checkpoint (#887): K2.5 + K3 backbone, K4 drafter, MUL1.
use super::{exl3, exl3_draft_package, exl3_package, local::LocalExpertWave, ExpertLayer};
use anyhow::Result;
use cuteafd_loader_io::formats::exl3_storage::{Exl3Codebook, Exl3StorageSource};
use cuteafd_loader_placement::{OfficialV41Catalog, V41Exl3Manifest, V41Exl3Naming, V41Exl3Projection, V41Exl3ProjectionKind};
use std::path::Path;

pub(super) fn catalog() -> OfficialV41Catalog { catalog_with_stages(3) }

/// `stages` is 0 when serving selects no drafter.
fn catalog_with_stages(stages: usize) -> OfficialV41Catalog {
    let config = cuteafd_loader_placement::OfficialV41Config::from_json(include_bytes!(
        "../../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json")).unwrap();
    let mut shape = cuteafd_loader_placement::families::deepseek_v41::v41_catalog::v41_routed_shape(&config);
    assert_eq!(shape.draft_stages, 3);
    shape.draft_stages = stages;
    let mut projections = std::collections::BTreeMap::new();
    for (prefix, experts, bits) in [("layers.0", 384, 25), ("layers.1", 384, 3),
        ("mtp.0", 128, 4), ("mtp.1", 128, 4), ("mtp.2", 128, 4)] {
        for expert in 0..experts {
            for (stem, kind) in [("w1", V41Exl3ProjectionKind::Gate), ("w3", V41Exl3ProjectionKind::Up),
                ("w2", V41Exl3ProjectionKind::Down)] {
                let name = format!("{prefix}.ffn.experts.{expert}.{stem}");
                let (input_features, output_features) = if stem == "w2" { (2304, 5120) } else { (5120, 2304) };
                projections.insert(name.clone(), V41Exl3Projection { name, kind,
                    codebook: Exl3Codebook::Mul1, bits, input_features, output_features });
            }
        }
    }
    OfficialV41Catalog::from_test_exl3(Some(config), shape, Default::default(), vec![], V41Exl3Manifest {
        experts: shape, naming: V41Exl3Naming::CheckpointNative, codebook: Exl3Codebook::Mul1, projections,
        decoder_tiers: vec![25, 3], draft_decoder_tiers: Some(vec![3, 4]), fitq2_abi: Default::default(), draft_fitq2_abi: Default::default(), storage: Exl3StorageSource::Headers,
        ling3: None, resident_bytes: Default::default() })
}

/// One export per shipped capacity; `workspace` bytes of scratch per row.
pub fn write_package(package: &Path, bits: [u32; 2], experts: u32, topk: u32, intermediate: u32) -> Result<()> {
    for capacity in cuteafd_core::EXL3_CAPACITIES {
        let directory = package.join(format!("m{capacity}"));
        std::fs::create_dir_all(&directory)?;
        std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(&serde_json::json!({
            "schema": "cuteafd.v41-exl3-aot.v1", "sparkinfer_revision": "test", "codebook": "mul1", "bits": bits,
            "hidden": 5120, "intermediate": intermediate, "experts": experts, "top_k": topk, "capacity": capacity,
            "decode_capacity": capacity <= 128, "tile": [64, 128, 64, 128], "swiglu_limit": 10.0, "direct": false,
            "output_dtype": "fp32", "route_block": 8, "trellis_lut": {"bytes": 32}, "buffers": {
                "scratch": {"allocation": "scratch", "dtype": "f32", "bytes": capacity * 64, "zero_on_create": false},
                "workspace": {"allocation": "workspace", "dtype": "torch.int32", "bytes": 128, "zero_on_create": true}}
        }))?)?;
    }
    Ok(())
}

/// Adds an int8 sibling, with half the scratch, for every prefill capacity of a [`write_package`] package.
pub fn write_a8_siblings(package: &Path) -> Result<()> {
    for capacity in cuteafd_core::EXL3_CAPACITIES.into_iter().filter(|&capacity| capacity > 128) {
        let mut export: serde_json::Value = serde_json::from_slice(&std::fs::read(package.join(format!("m{capacity}/v41_exl3.json")))?)?;
        export["activations"] = "a8".into();
        export["a8_form"] = "fc2_rows".into();
        export["buffers"]["scratch"]["bytes"] = (capacity * 32).into();
        let directory = package.join(format!("m{capacity}-a8"));
        std::fs::create_dir_all(&directory)?;
        std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(&export)?)?;
    }
    Ok(())
}

#[test]
fn packages_name_their_own_tiers_and_card_layout() {
    let (catalog, root) = (catalog(), Path::new("/native"));
    for (cards, layout) in [(1, "rtx-tp1"), (2, "rtx-tp2")] {
        assert_eq!(exl3_package(root, &catalog, cards).unwrap(),
            root.join("exl3/exl3-v41-k2p53-mul1").join(layout));
        assert_eq!(exl3_draft_package(root, &catalog, cards).unwrap(),
            root.join("exl3/exl3-v41_dspark-k34-mul1").join(layout));
    }
    for cards in [0, 3, 4] {
        assert!(exl3_package(root, &catalog, cards).is_err());
        assert!(exl3_draft_package(root, &catalog, cards).is_err());
    }
    let target = catalog_with_stages(0);
    assert!(exl3_package(root, &target, 1).is_ok());
    assert!(format!("{:#}", exl3_draft_package(root, &target, 1).unwrap_err()).contains("selected drafter"));
}

/// Each side's weights carry the tier slots its own package was compiled for, also when a
/// layer or the whole drafter uses only one of them.
#[test]
fn backbone_and_drafter_weights_keep_their_own_tier_slots() -> Result<()> {
    let catalog = catalog();
    for layer in [0, 1] {
        for plan in [ExpertLayer::BackboneFull { layer }, ExpertLayer::BackboneTp2 { layer, rank: 1 }] {
            assert_eq!(exl3::planned_residency(&catalog, plan)?.tiers, [25, 3], "{plan:?}");
        }
    }
    for stage in 0..3 {
        let whole = exl3::planned_residency(&catalog, ExpertLayer::Dspark { stage })?;
        assert_eq!((&whole.tiers[..], whole.experts, whole.intermediate), (&[3, 4][..], 128, 2304));
        let halves = [0, 1].map(|rank| exl3::planned_residency(&catalog, ExpertLayer::DsparkTp2 { stage, rank }).unwrap());
        for half in &halves {
            assert_eq!((&half.tiers[..], half.experts, half.intermediate), (&[3, 4][..], 128, 1152));
        }
    }
    Ok(())
}

#[test]
fn rtx_experts_refuse_a_router_that_leaves_their_rows_unwritten() {
    super::check_router_rows(false, false).unwrap(); // MXFP4 and EXL3
    super::check_router_rows(true, true).unwrap(); // NVFP4
    let error = super::check_router_rows(true, false).unwrap_err().to_string();
    assert!(error.contains("router writes BF16") && error.contains("read FP8 K32"), "{error}");
    assert!(super::check_router_rows(false, true).is_err());
}

#[test]
fn local_lane_prices_the_installed_package_and_refuses_a_missing_one() -> Result<()> {
    use crate::shared::experts::exl3::execution::Exl3Prefill::A16;
    let (catalog, root) = (catalog(), tempfile::tempdir()?);
    let package = exl3_package(root.path(), &catalog, 1)?;
    assert!(format!("{:#}", LocalExpertWave::exl3_device_bytes(&package, 64, A16).unwrap_err()).contains("exl3-v41-k2p53-mul1"));
    write_package(&package, [25, 3], 384, 6, 2304)?;
    let [narrow, wide] = [64u32, 80].map(|rows| LocalExpertWave::exl3_device_bytes(&package, rows, A16).unwrap());
    // 64 and 80 rows share the m80 ladder, so only token sums and finished rows differ.
    assert_eq!(wide - narrow, 16 * 5120 * (4 + 2));
    Ok(())
}

/// `EXL3_PREFILL` on V4.1's routed experts (#898): `auto` runs the int8 programs of a package that has them, on a
/// launch without Sparks only, `int8` runs them or is refused, and the lanes price and bind what was resolved.
#[test]
fn routed_prefill_follows_the_request_and_the_installed_package() -> Result<()> {
    use crate::shared::experts::exl3::execution::Exl3Prefill::{A16, A8};
    use cuteafd_loader_placement::plan::fitq_prefill::Policy;
    use clap::Parser;
    let (catalog, root) = (catalog(), tempfile::tempdir()?);
    let library = root.path().join("libcuteafd_native.so");
    let resolve = |cards: usize, request: Option<&str>, sparks: usize| -> Result<Policy> {
        let cards = cards.to_string();
        let mut arguments = vec!["cuteafd", "serve-native", "--snapshot", "/checkpoint", "--native-lib", library.to_str().unwrap(),
            "--rtx-gpus", &cards];
        if let Some(request) = request { arguments.extend(["--exl3-prefill", request]); }
        let peers = (1..=sparks).map(|spark| format!("10.55.0.{spark}:19441")).collect::<Vec<_>>().join(",");
        if sparks > 0 { arguments.extend(["--peers", &peers]); }
        let crate::cli::Commands::ServeNative(args) = crate::cli::Cli::try_parse_from(arguments)?.command else { unreachable!() };
        super::routed_prefill(&args, &catalog)
    };
    for cards in [1, 2] {
        let package = exl3_package(root.path(), &catalog, cards)?;
        write_package(&package, [25, 3], 384, 6, 2304 / cards as u32)?;
        for request in [None, Some("auto"), Some("exact")] { assert_eq!(resolve(cards, request, 0)?, Policy::Exact); }
        let error = format!("{:#}", resolve(cards, Some("int8"), 0).unwrap_err());
        assert!(error.contains("EXL3_PREFILL=int8 needs int8 prefill programs") && error.contains("MUL1"), "{error}");
        write_a8_siblings(&package)?;
        for request in [None, Some("auto"), Some("int8")] { assert_eq!(resolve(cards, request, 0)?, Policy::Int8); }
        assert_eq!(resolve(cards, Some("exact"), 0)?, Policy::Exact);
        for request in [None, Some("auto"), Some("exact")] { assert_eq!(resolve(cards, request, 2)?, Policy::Exact); }
        assert_eq!(resolve(cards, Some("int8"), 2)?, Policy::Int8);
        let error = format!("{:#}", resolve(cards, Some("int8"), 4).unwrap_err());
        assert!(error.contains("for 2, 3 or 6 Sparks, not for 4"), "{error}");
    }
    let package = exl3_package(root.path(), &catalog, 1)?;
    let bytes = |rows, prefill| LocalExpertWave::exl3_device_bytes(&package, rows, prefill);
    // Decode widths run the 16-bit programs either way; a prefill unit takes the int8 ones.
    for rows in [1, 64, 128] { assert_eq!(bytes(rows, A8)?, bytes(rows, A16)?, "{rows} rows"); }
    assert!(bytes(4096, A8)? < bytes(4096, A16)?);
    // A program of another form, or a missing one, is refused; its 16-bit sibling never stands in.
    let path = package.join("m1024-a8/v41_exl3.json");
    let mut export: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    export["a8_form"] = "fused".into();
    std::fs::write(&path, serde_json::to_vec(&export)?)?;
    let error = format!("{:#}", bytes(4096, A8).unwrap_err());
    assert!(error.contains("fc2_rows only") && error.contains("names fused"), "{error}");
    std::fs::remove_dir_all(package.join("m1024-a8"))?;
    assert!(format!("{:#}", bytes(4096, A8).unwrap_err()).contains("m1024-a8"));
    bytes(4096, A16)?;
    Ok(())
}

#[test]
fn the_startup_line_names_what_int8_prefill_leaves_in_16_bits() {
    use cuteafd_loader_placement::plan::fitq_prefill::Policy;
    for unused in [false, true] {
        let note = super::routed_prefill_note(Policy::Int8, unused);
        assert!(note.contains("the core and the drafter run in 16 bits"), "{note}");
    }
    assert!(super::routed_prefill_note(Policy::Exact, true).contains("auto leaves unused"));
    assert_eq!(super::routed_prefill_note(Policy::Exact, false), "");
}

/// The two-Spark layout runs through the shared worker: each rank's half names its own
/// directory of the target package.
#[test]
fn spark_halves_select_their_rank_of_the_target_package() -> Result<()> {
    let catalog = catalog();
    for layer in [0, 1] {
        for rank in 0..2 {
            let half = exl3::planned_residency(&catalog, ExpertLayer::BackboneExl3Tp { layer, rank, world: 2 })?;
            assert_eq!((&half.tiers[..], half.experts, half.intermediate), (&[25, 3][..], 384, 1152));
            assert_eq!(exl3::aot_layout_directory_for(Path::new("/native/libcuteafd_native.so"), &half.tiers, half.codebook,
                &half.aot_layout()), Path::new("/native/exl3/exl3-v41-k2p53-mul1").join(format!("tp2-rank{rank}")));
        }
    }
    Ok(())
}

#[test]
#[ignore = "set MUL1_DECODE_LAYOUTS to the RTX and both Spark rank directories"]
fn real_mul1_decode_slots_price_rtx_and_cover_spark_residencies() -> Result<()> {
    use crate::shared::experts::exl3::{execution::Exl3Exports, worker::Exl3Worker};
    use cuteafd_loader_placement::{placement::rtx_onboard, plan::{fitq_decode, fitq_prefill}, V41Exl3Layer};
    use cuteafd_loader_deepseek::placement::families::deepseek_v41::launch_decode;
    let source = std::env::var_os("MUL1_DECODE_LAYOUTS").expect("missing package paths");
    let layouts = std::env::split_paths(&source).collect::<Vec<_>>();
    assert_eq!(layouts.len(), 3);
    let (catalog, root) = (catalog(), tempfile::tempdir()?);
    let package = exl3_package(root.path(), &catalog, 1)?;
    std::fs::create_dir_all(package.parent().unwrap())?;
    std::os::unix::fs::symlink(&layouts[0], &package)?;
    let request = "rtx:int8".parse().unwrap();
    assert!(launch_decode(&catalog, request, 65, 2).is_err());
    let decode = launch_decode(&catalog, request, 64, 2)?;
    let programs = fitq_decode::RoutedPrograms {
        prefill: fitq_prefill::Policy::Exact, decode: decode.routed, c6_decode: false,
    };
    let manifest = root.path().join("PROGRAMS.json");
    for rows in [1, 16, 64] {
        let planned = rtx_onboard::exl3_workspace_with_decode(&catalog, Some(&manifest), rows, 1,
            fitq_prefill::Request::Exact, decode)?;
        assert_eq!(planned.iter().map(|(_, bytes)| bytes).sum::<u64>() + rows * 5120 * 2,
            LocalExpertWave::exl3_device_bytes(&package, rows as u32, programs)? as u64);
    }
    let exports = Exl3Exports { int8_decode: true, ..Default::default() };
    for (rank, layout) in layouts[1..].iter().enumerate() {
        Exl3Worker::validate_exports(layout, 64, rank, exports)?;
        let resident = catalog.exl3().unwrap().balanced_residency(V41Exl3Layer::Backbone(0), 2, rank)?;
        Exl3Worker::validate_planned_residency(layout, 64, exports, &resident, cuteafd_core::ExpertGeometry::DEEPSEEK_V41)?;
    }
    Ok(())
}
