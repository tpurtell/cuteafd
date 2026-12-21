use super::testing::{config, fixture};
use super::*;
use anyhow::Result;
use cuteafd_core::GqaRowServingLayout;
use std::path::Path;
#[test]
fn validates_rotary_schedule_and_cache_records() -> Result<()> {
    let mut root = config();
    let cfg = Config::parse(&root)?;
    root["text_config"]["layer_rope_theta"][3] = 500000.into();
    assert!(Config::parse(&root).is_err());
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
    assert_eq!(a.arena.bytes(), b.arena.bytes());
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
        opts.decode_rows = Some(128);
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
        assert_eq!(deployment.decode_rows, 128);
        assert_eq!(deployment.family, "muse_glimmer");
        assert!(deployment.prefill_unit_rows > 0);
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
