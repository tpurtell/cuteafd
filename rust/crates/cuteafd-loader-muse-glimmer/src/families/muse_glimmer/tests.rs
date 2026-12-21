use super::testing::{config, fixture};
use super::*;
use anyhow::Result;
use cuteafd_core::GqaRowServingLayout;
use std::path::Path;

#[test]
fn decode_width_obeys_verify_demand() -> Result<()> {
    use cuteafd_loader_plan::plan::{decode_rows::DecodeRowsRequest, resolve_decode_rows};

    let resolve = |requested| {
        resolve_decode_rows(
            "muse_glimmer",
            DecodeRowsRequest {
                requested,
                concurrency: 16,
                decode_lanes: 1,
                rtx_gpus: 1,
                draft_length: None,
            },
        )
    };
    assert_eq!(resolve(None)?, 64);
    assert!(resolve(Some(128)).is_err());
    assert!(resolve(Some(129)).is_err());
    assert!(resolve(Some(15)).is_err());
    Ok(())
}

#[test]
fn validates_rotary_schedule_and_cache_records() -> Result<()> {
    let mut root = config();
    let cfg = Config::parse(&root)?;
    let mut wrong_base = root.clone();
    wrong_base["text_config"]["rope_parameters"]["rope_theta"] = 10_000.into();
    assert!(Config::parse(&wrong_base).is_err());
    root["text_config"]["layer_rope_theta"][3] = 500000.into();
    assert!(Config::parse(&root).is_err());
    let mixed = KvLayout::new(
        &cfg,
        2,
        MuseKvFormats {
            full: GqaRowServingLayout::I8,
            sliding: GqaRowServingLayout::Fp8,
        },
        64,
    )?;
    assert_eq!(mixed.ring.rows, 2112);
    assert_eq!(mixed.sliding_record_bytes, 272);
    assert_eq!(mixed.geometry.ranks[0].retained_mark_bytes, 39 * 2048 * 272);
    assert_eq!(
        mixed.geometry.ranks[0].persistent_unit_bytes,
        13 * 64 * mixed.record_bytes
    );
    for format in [
        GqaRowServingLayout::Bf16,
        GqaRowServingLayout::Fp8,
        GqaRowServingLayout::I8,
    ] {
        for ranks in [1, 2] {
            let kv = KvLayout::new(
                &cfg,
                ranks,
                MuseKvFormats {
                    full: format,
                    sliding: format,
                },
                128,
            )?;
            let bytes = if format == GqaRowServingLayout::Fp8 && ranks == 2 {
                272
            } else {
                format.record_bytes(2 / ranks, 128).next_multiple_of(16) as u64
            };
            assert_eq!(kv.geometry.ranks.len(), ranks);
            let r = &kv.geometry.ranks[0];
            assert_eq!(r.persistent_unit_bytes, 13 * 64 * bytes);
            assert_eq!(r.active_state_per_sequence_bytes, 39 * 2176 * bytes);
            assert_eq!(r.retained_mark_bytes, 39 * 2048 * bytes);
        }
    }
    Ok(())
}
#[test]
fn dense_fitq2_k6() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    let ck = Checkpoint::open(dir.path())?;
    deployment(dir.path(), true)?;
    for ranks in [1, 2] {
        let weights = ck.weights(ranks - 1, ranks)?;
        assert_eq!(weights.dense.len(), 52 * 8);
        assert_eq!(weights.slices.len(), 52 * 4 + 3);
        assert_eq!(weights.vision.is_some(), ranks == 1);
        assert_eq!(weights.slices["lm_head.weight"].rows.len(), 202048 / ranks);
    }
    Ok(())
}
#[test]
#[ignore = "requires cached meta-models/Muse-Glimmer-1.5-30B snapshot"]
fn native_bf16() -> Result<()> {
    deployment(Path::new(&std::env::var("GLIMMER_SNAPSHOT")?), false)?;
    let ck = Checkpoint::open(Path::new(&std::env::var("GLIMMER_SNAPSHOT")?))?;
    let one = ck.weights(0, 1)?;
    let a = ck.weights(0, 2)?;
    let b = ck.weights(1, 2)?;
    assert_eq!(one.arena.bytes(), 55_709_561_856);
    assert_eq!(a.arena.bytes(), b.arena.bytes());
    assert_eq!(one.vision.as_ref().unwrap().bytes(), 3_843_691_616);
    assert_eq!(one.vision.unwrap().bytes(), a.vision.unwrap().bytes());
    assert!(b.vision.is_none());
    assert_eq!(
        one.arena.bytes() + 2 * 6656 * (202048 + 4 * 52 + 1),
        a.arena.bytes() * 2
    );
    Ok(())
}

fn deployment(path: &Path, fitq: bool) -> Result<()> {
    use cuteafd_loader_plan::plan::{
        deployment::{DeploymentOptions, DeploymentSpec},
        testing::{env::SimCluster, BudgetedPlanInput},
    };
    let input = BudgetedPlanInput::open_with_families(path, crate::FAMILIES)?;
    for ranks in [1, 2] {
        let mut opts = SimCluster::zero_spark(ranks).plan_options();
        opts.decode_rows = Some(64);
        let report = input.plan(&opts)?;
        assert!(
            report.executable(),
            "{:?} {:?} {:?}",
            report.config_error,
            report.hints,
            report.unclassified
        );
        let options = DeploymentOptions {
            rtx_gpus: ranks,
            speculator: "off".into(),
            ..Default::default()
        };
        let deployment = DeploymentSpec::from_report(&report, &options)?;
        assert_eq!(deployment.spark_ranks, 0);
        assert_eq!(deployment.decode_rows, 64);
        assert_eq!(deployment.family, "muse_glimmer");
        assert_eq!(deployment.prefill_unit_rows, 4096);
        assert!(report.host_budget_bytes > 0);
        assert!(report.encoder.as_ref().unwrap().vision_on());
        assert_eq!(report.fitq2.is_some(), fitq);
        if let Some(inventory) = report.fitq2 {
            assert_eq!(inventory.routed_bytes, 0);
            assert_eq!(inventory.resident_accounting.unwrap().other_bytes, 0);
        }
        let layout = report.memory_layout.unwrap();
        assert_eq!(layout.devices.len(), ranks);
        assert!(layout.pool_tokens > 0);
        for device in layout.devices {
            assert!(device.used_bytes() <= device.capacity_bytes);
            let bytes = |group: &str| {
                device
                    .items
                    .iter()
                    .filter(|i| i.group.starts_with(group))
                    .map(|i| i.bytes)
                    .sum::<u64>()
            };
            assert_eq!(bytes("cuBLAS handles"), 0);
            assert_eq!(bytes("BLAS device initialization"), 0);
            assert_eq!(bytes("shared/blas/linear"), 0);
            assert_eq!(bytes("Glimmer vision AOT modules"), 0);
            assert_eq!(
                bytes("CUDA modules"),
                if device.index == 0 {
                    84 << 20
                } else {
                    82 << 20
                }
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires built cuteafd CLI"]
fn cli_dense_fitq_deployment() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    let binary = std::env::var("CUTEAFD_BIN")?;
    for gpus in ["1", "2"] {
        let output = std::process::Command::new(&binary)
            .arg("plan")
            .arg(dir.path())
            .args([
                "--rtx",
                gpus,
                "--spark-ranks",
                "0",
                "--no-speculator",
                "--vision",
                "auto",
                "--audio",
                "off",
                "--layout",
                "--deployment",
                "--require-ready",
            ])
            .output()?;
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let plan: serde_json::Value = serde_json::from_slice(&output.stdout)?;
        assert_eq!(plan["family"], "muse_glimmer");
        assert_eq!(plan["rtx_gpus"], gpus.parse::<u64>()?);
    }
    Ok(())
}

#[test]
fn admission_respects_capacity_and_optional_owners() -> Result<()> {
    use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
    use cuteafd_loader_plan::plan::{
        testing::{BudgetedPlanInput, SimCluster},
        MediaMode,
    };
    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    let input = BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let mut opts = SimCluster::zero_spark(1).context(32768).plan_options();
    opts.vision = MediaMode::Off;
    let layout = opts.layout.as_mut().unwrap();
    layout.host_cache_bytes = Some(0);
    layout.glimmer_kv = MuseKvFormats {
        full: GqaRowServingLayout::Fp8,
        sliding: GqaRowServingLayout::I8,
    };
    let report = input.plan(&opts)?;
    assert!(report.executable(), "{:?}", report.hints);
    assert_eq!(report.decode_rows, 64);
    assert_eq!(report.host_budget_bytes, 0);
    let graph_owners = |report: &cuteafd_loader_plan::plan::PlanReport| {
        report.memory_layout.as_ref().unwrap().devices[0]
            .items
            .iter()
            .filter(|item| {
                cuteafd_loader_placement::placement::graph_reserve::is_source(&item.group)
            })
            .map(|item| (item.group.clone(), item.bytes))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        graph_owners(&report),
        vec![("graph reserve: glimmer.graphs.0".into(), 4 << 20)]
    );
    opts.layout.as_mut().unwrap().decode_graphs = false;
    assert!(graph_owners(&input.plan(&opts)?).is_empty());
    opts.layout.as_mut().unwrap().decode_graphs = true;
    assert_eq!(report.phase_ledger.unwrap().served_context_tokens, 32768);
    assert!(!report.encoder.unwrap().vision_on());
    let device = &report.memory_layout.as_ref().unwrap().devices[0];
    assert!(!device
        .items
        .iter()
        .any(|i| i.group == "Glimmer vision AOT modules"));
    assert!(device
        .items
        .iter()
        .any(|i| i.group == "CUDA modules" && i.bytes == 82 << 20));
    let weights = Checkpoint::open(dir.path())?.weights(0, 1)?;
    let accounting = report.fitq2.unwrap().resident_accounting.unwrap();
    assert_eq!(
        accounting.total_resident_bytes,
        weights.arena.bytes() as u64
    );
    assert_eq!(
        accounting.dense_arena_alignment_bytes,
        weights.arena.padding_bytes() as u64
    );
    opts.layout.as_mut().unwrap().glimmer_kv.full = GqaRowServingLayout::I4mr;
    let rotated = input.plan(&opts)?;
    assert!(rotated.executable(), "{:?}", rotated.hints);
    opts.layout.as_mut().unwrap().decode_graph_buckets = BucketsMode::On;
    assert!(!input.plan(&opts)?.executable());
    opts.layout.as_mut().unwrap().decode_graph_buckets = BucketsMode::Auto;
    opts.layout.as_mut().unwrap().rtx_bytes = vec![16 << 30];
    assert!(!input.plan(&opts)?.executable());
    Ok(())
}

#[test]
fn full_low_bit_geometry_preserves_sliding_and_open_pages() -> Result<()> {
    use GqaRowServingLayout::*;
    let cfg = Config::parse(&config())?;
    for full in [I4, I8I4, I4m, I8I4m, I4mr, I8I4mr] {
        let mixed = matches!(full, I8I4 | I8I4m | I8I4mr);
        let rotated = matches!(full, I4mr | I8I4mr);
        let planes = match full {
            I4m | I4mr => 2,
            I8I4m | I8I4mr => 1,
            _ => 0,
        };
        let mut digest = None;
        for ranks in [1, 2] {
            let kv = KvLayout::new(&cfg, ranks, MuseKvFormats { full, sliding: Fp8 }, 128)?;
            let heads = 2 / ranks as u64;
            let stride = (heads * if mixed { 203u64 } else { 138u64 }).next_multiple_of(16);
            let header = (heads * 66).next_multiple_of(16) * planes;
            assert_eq!(kv.record_bytes, stride);
            assert_eq!(kv.page_bytes, 64 * stride + 4 * header);
            let segment = 13 * 64 * 2 * heads * 128 * planes;
            assert_eq!(kv.open_page.map_or(0, |s| s.bytes() as u64), segment);
            let rank = &kv.geometry.ranks[0];
            assert_eq!(rank.persistent_unit_bytes, 13 * kv.page_bytes);
            assert_eq!(
                rank.active_state_per_sequence_bytes,
                39 * 2176 * kv.sliding_record_bytes + segment
            );
            assert_eq!(
                rank.retained_mark_bytes,
                39 * 2048 * kv.sliding_record_bytes + segment
            );
            assert_eq!(
                kv.signs.total_bytes(),
                if rotated {
                    13 * 256 * planes as usize
                } else {
                    0
                }
            );
            assert_eq!(kv.digest.is_some(), rotated);
            if rotated {
                assert_ne!(digest, kv.digest);
            }
            digest = kv.digest;
            assert!(KvLayout::new(
                &cfg,
                ranks,
                MuseKvFormats {
                    full,
                    sliding: full
                },
                64
            )
            .is_err());
        }
    }
    Ok(())
}

#[test]
fn vision_owner_matches_tp2_admission() -> Result<()> {
    use crate::plan::admission::vision_owner;
    use cuteafd_loader_plan::plan::{
        encoder::EncoderKind,
        testing::{BudgetedPlanInput, SimCluster},
        MediaMode,
    };

    let second = MediaMode::Rtx(Some(1));
    assert!(vision_owner(second, 1, 1).is_err());
    assert!(vision_owner(second, 2, 2).is_err());
    assert!(vision_owner(MediaMode::Rtx(Some(2)), 1, 2).is_err());
    assert_eq!(vision_owner(MediaMode::Off, 1, 2)?, None);

    let dir = tempfile::tempdir()?;
    fixture(dir.path())?;
    let input = BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let mut opts = SimCluster::zero_spark(2).context(32768).plan_options();
    let checkpoint = Checkpoint::open(dir.path())?;
    for owner in [0, 1] {
        opts.vision = MediaMode::Rtx(Some(owner));
        let report = input.plan(&opts)?;
        assert!(report.executable(), "{:?}", report.hints);
        let encoder = report.encoder.unwrap();
        assert_eq!(encoder.kind, EncoderKind::Rtx { gpu: owner });
        assert_eq!(encoder.weights, 3_843_691_616);
        assert_eq!(encoder.scratch, 991_499_520);
        for device in report.memory_layout.unwrap().devices {
            let rank = device.index as usize;
            let selected = rank == owner;
            let bytes = |group: &str| {
                device
                    .items
                    .iter()
                    .filter(|i| i.group == group)
                    .map(|i| i.bytes)
                    .sum::<u64>()
            };
            let text = checkpoint.weights(rank, 2)?.arena.bytes() as u64;
            assert_eq!(
                bytes("weight arena"),
                text + if selected { encoder.weights } else { 0 }
            );
            assert_eq!(
                bytes("vision scratch"),
                if selected { encoder.scratch } else { 0 }
            );
            assert_eq!(
                bytes("CUDA modules"),
                if selected { 84 << 20 } else { 82 << 20 }
            );
        }
    }
    Ok(())
}
