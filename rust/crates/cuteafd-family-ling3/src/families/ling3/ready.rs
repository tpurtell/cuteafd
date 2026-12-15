//! Bind both shared reconciliation samples to the allocating solve. The scheduler
//! captures first_request once, after joined request retirement.
use super::{options::Resolved, serve::ServeArgs};
use crate::shared::{inventory::RuntimeInventory, memory_report::ready::hash_file};
use anyhow::{Result, ensure};
use cuteafd_loader_placement::{placement::SparkWorkingSet, placement::graph_reserve, placement::planner::Location, placement::planner::ResolvedPlan, placement::reserve, placement::sampled_baseline};
use serde_json::{Value, json};
use std::path::Path;

pub(super) use crate::shared::memory_report::ready::{check_usage, selector_ready};

/// Both samples use these same admitted owner breakdowns. Reject missing or
/// unclassified rows before loading weights.
fn check_owners(inputs: &Value, ranks: usize, sparks: usize) -> Result<()> {
    for id in (0..ranks)
        .map(|rank| format!("rtx{rank}"))
        .chain((0..sparks).map(|rank| format!("spark{rank}")))
    {
        let other = &inputs[format!("device.{id}")]["other_bytes"];
        ensure!(
            other.as_u64() == Some(0),
            "Ling {id} requires other_bytes == 0, got {other}"
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn publish_inputs(
    args: &ServeArgs,
    native: &Path,
    inventory: &RuntimeInventory,
    solved: &ResolvedPlan,
    resolved: &Resolved,
    working: &SparkWorkingSet,
    quota: u64,
    reserves: &[graph_reserve::Resolved],
) -> Result<()> {
    use cuteafd_ffi::memory_ledger::fault;
    let ranks = resolved.ranks();
    ensure!(
        matches!(ranks, 1 | 2)
            && inventory.gpus.len() == ranks
            && reserves.len() == ranks,
        "Ling preweight sample count ({}) or graph reserve count ({}) differs from launch ranks ({ranks})",
        inventory.gpus.len(),
        reserves.len()
    );
    for (rank, gpu) in inventory.gpus.iter().enumerate() {
        ensure!(
            resolved.devices[rank] == gpu.device
                && sampled_baseline::charged_once(
                    solved,
                    Location::coordinator(rank as u8),
                    gpu.total_bytes,
                    gpu.free_bytes
                ),
            "Ling rank {rank} preweight sample differs from allocating plan"
        );
    }
    reserve::log_plan(solved, "ling3");
    check_owners(&fault::inputs(), ranks, working.spark_ranks)?;
    let frees: Vec<u64> = inventory.gpus.iter().map(|gpu| gpu.free_bytes).collect();
    inventory.record("ling3", &frees);
    fault::set_inputs(inputs(
        args,
        native,
        inventory,
        solved.pool_tokens,
        resolved,
        working,
        quota,
        reserves,
    )?);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn inputs(
    args: &ServeArgs,
    native: &Path,
    inventory: &RuntimeInventory,
    pool_tokens: u64,
    resolved: &Resolved,
    working: &SparkWorkingSet,
    quota: u64,
    reserves: &[graph_reserve::Resolved],
) -> Result<Value> {
    let prefill = resolved.prefill;
    Ok(json!({
        "memory_reconciliation_provenance": {
            "schema_version": 1, "family": "ling3",
            "source_commit": cuteafd_core::build_identity().commit(), "source_dirty": cuteafd_core::build_identity().dirty(),
            "toolchain": crate::shared::BUILD_TOOLCHAIN, "native_sha256": hash_file(native)?,
            "programs_sha256": hash_file(&args.manifest)?,
            "layout": format!("snapshot/{}; ranks/{}; sparks/{}; C{}; pool/{}", args.snapshot.display(),
                resolved.ranks(), working.spark_ranks, resolved.concurrency, pool_tokens),
            "devices": inventory.gpus, "device_sample_phase": "after native preload before weight allocation",
            "spark_world": working.spark_ranks, "onboard_layers": working.rtx_layers.len(), "spark_layers": working.spark_layers,
            "prefill": {"unit_rows": prefill.unit_rows, "waves": prefill.waves, "span_rows": prefill.span_rows},
            "decode_rows": resolved.decode_rows, "context_tokens": resolved.context, "pool_tokens": pool_tokens,
            "host_cache_bytes": quota,
            "graph_basis": {"basis": "bytes", "enabled": resolved.decode_graphs, "reserve_policy": reserves}
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::memory_report::reconcile::capture_and_qualify_with;
    use clap::Parser;
    use cuteafd_core::memory_policy::DeviceKind;

    #[derive(Parser)]
    struct Command {
        #[command(flatten)]
        args: ServeArgs,
    }

    #[test]
    fn allocating_provenance_reaches_ready_and_joined_first_request() -> Result<()> {
        let mut args = Command::try_parse_from([
            "ling3",
            "--snapshot",
            "fixture",
            "--native-lib",
            "fixture.so",
            "--device",
            "3",
            "--decode-graphs",
            "false",
        ])?
        .args;
        let file = tempfile::NamedTempFile::new()?;
        args.manifest = file.path().to_owned();
        let options = super::super::options::resolve(
            &args.engine,
            &super::super::options::tests::config(),
            2,
        )?;
        let inventory = RuntimeInventory {
            gpus: vec![cuteafd_core::RuntimeSample {
                device: 3,
                total_bytes: 1000,
                free_bytes: 900,
                context_bytes: 70,
                module_bytes: 30,
                sms: 188,
                arch: "sm_120".into(),
                driver: "test".into(),
            }],
        };
        let working = SparkWorkingSet {
            rtx_layers: vec![],
            spark_layers: (4..72).collect(),
            spark_ranks: 2,
            prefill_lanes: 1,
        };
        let mut published = inputs(
            &args,
            file.path(),
            &inventory,
            524288,
            &options,
            &working,
            0,
            &[graph_reserve::disabled(0)],
        )?;
        for (id, kind) in [
            ("rtx0", DeviceKind::Gpu),
            ("spark0", DeviceKind::Spark),
            ("spark1", DeviceKind::Spark),
        ] {
            published[format!("device.{id}")] = json!(reserve::breakdown(id, kind, 1000, 0, &[]));
        }
        check_owners(&published, 1, 2)?;
        let mut snapshot = json!({});
        for stage in ["ready", "first_request"] {
            capture_and_qualify_with(
                &mut snapshot,
                stage,
                &published,
                &Default::default(),
                &|device| {
                    assert_eq!(device, 3);
                    Ok(Some((200, 1000, 0)))
                },
                &|_, _| None,
            );
            let devices = snapshot[stage]["devices"].as_array().unwrap();
            assert_eq!(devices.len(), 3);
            for row in devices {
                assert_eq!(row["owners"]["other_bytes"], 0);
            }
            let rtx = devices.iter().find(|r| r["device"] == "rtx0").unwrap();
            assert_eq!(rtx["measured_bytes"], 800);
            let provenance = &rtx["provenance"];
            assert_eq!(provenance["family"], "ling3");
            assert_eq!(provenance["device_sample"]["free_bytes"], 900);
            assert_eq!(provenance["pool_tokens"], 524288);
            assert_eq!(provenance["spark_world"], 2);
            assert_eq!(provenance["graph_basis"]["enabled"], false);
            assert_eq!(provenance["native_sha256"].as_str().unwrap().len(), 64);
        }
        assert!(check_owners(&published, 1, 3).is_err());
        assert!(check_owners(&published, 2, 2).is_err());
        published["device.spark1"]["other_bytes"] = json!(1);
        assert!(check_owners(&published, 1, 2).is_err());
        // TP2 with zero Sparks records both coordinator ranks and zero Spark ranks.
        let mut tp2_args = Command::try_parse_from([
            "ling3", "--snapshot", "fixture", "--native-lib", "fixture.so",
            "--device", "0", "--split-device", "1", "--decode-graphs", "false",
        ])?.args;
        tp2_args.manifest = file.path().to_owned();
        let tp2_options = super::super::options::resolve(
            &tp2_args.engine, &super::super::options::tests::config(), 0,
        )?;
        let tp2_inventory = RuntimeInventory {
            gpus: vec![
                cuteafd_core::RuntimeSample { device: 0, total_bytes: 1000, free_bytes: 900, context_bytes: 70,
                    module_bytes: 30, sms: 188, arch: "sm_120".into(), driver: "test".into() },
                cuteafd_core::RuntimeSample { device: 1, total_bytes: 1000, free_bytes: 900, context_bytes: 70,
                    module_bytes: 30, sms: 188, arch: "sm_120".into(), driver: "test".into() },
            ],
        };
        let tp2_working = SparkWorkingSet { rtx_layers: (4..72).collect(), spark_layers: vec![], spark_ranks: 0, prefill_lanes: 1 };
        let mut tp2_pub = inputs(&tp2_args, file.path(), &tp2_inventory, 524288, &tp2_options, &tp2_working, 0,
            &[graph_reserve::disabled(0), graph_reserve::disabled(1)])?;
        for id in ["rtx0", "rtx1"] {
            tp2_pub[format!("device.{id}")] = json!(reserve::breakdown(id, DeviceKind::Gpu, 1000, 0, &[]));
        }
        check_owners(&tp2_pub, 2, 0)?;
        assert!(tp2_pub["memory_reconciliation_provenance"]["layout"].as_str().unwrap().contains("ranks/2; sparks/0"));
        Ok(())
    }
}
