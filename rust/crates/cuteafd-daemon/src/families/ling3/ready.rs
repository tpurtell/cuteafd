//! Bind both shared reconciliation samples to the allocating solve. The scheduler
//! captures first_request once, after joined request retirement.
use super::{options::Resolved, serve::ServeArgs};
use crate::shared::{inventory::RuntimeInventory, memory_report::ready::hash_file};
use anyhow::{Result, ensure};
use cuteafd_loader::placement::{
    SparkWorkingSet, graph_reserve,
    planner::{Location, ResolvedPlan},
    reserve, sampled_baseline,
};
use serde_json::{Value, json};
use std::path::Path;

pub(super) use crate::shared::memory_report::ready::{check_usage, selector_ready};

/// Both samples use these same admitted owner breakdowns. Reject missing or
/// unclassified rows before loading weights.
fn check_owners(inputs: &Value, sparks: usize) -> Result<()> {
    for id in
        std::iter::once("rtx0".to_owned()).chain((0..sparks).map(|rank| format!("spark{rank}")))
    {
        let other = &inputs[format!("device.{id}")]["other_bytes"];
        ensure!(
            other.as_u64() == Some(0),
            "Ling {id} requires other_bytes == 0, got {other}"
        );
    }
    Ok(())
}

pub(super) fn publish_inputs(
    args: &ServeArgs,
    native: &Path,
    inventory: &RuntimeInventory,
    solved: &ResolvedPlan,
    resolved: &Resolved,
    working: &SparkWorkingSet,
    quota: u64,
    policy: graph_reserve::Resolved,
) -> Result<()> {
    use cuteafd_ffi::memory_ledger::fault;
    let [gpu] = inventory.gpus.as_slice() else {
        anyhow::bail!("Ling requires a single preweight GPU sample")
    };
    ensure!(
        resolved.devices == [gpu.device]
            && sampled_baseline::charged_once(
                solved,
                Location::coordinator(0),
                gpu.total_bytes,
                gpu.free_bytes
            ),
        "Ling preweight sample differs from allocating plan"
    );
    reserve::log_plan(solved, "ling3");
    check_owners(&fault::inputs(), working.spark_ranks)?;
    inventory.record("ling3", &[gpu.free_bytes]);
    fault::set_inputs(inputs(
        args,
        native,
        inventory,
        solved.pool_tokens,
        resolved,
        working,
        quota,
        policy,
    )?);
    Ok(())
}

fn inputs(
    args: &ServeArgs,
    native: &Path,
    inventory: &RuntimeInventory,
    pool_tokens: u64,
    resolved: &Resolved,
    working: &SparkWorkingSet,
    quota: u64,
    policy: graph_reserve::Resolved,
) -> Result<Value> {
    let prefill = resolved.prefill;
    Ok(json!({
        "memory_reconciliation_provenance": {
            "schema_version": 1, "family": "ling3",
            "source_commit": cuteafd_core::build_identity().commit(), "source_dirty": cuteafd_core::build_identity().dirty(),
            "toolchain": env!("CUTEAFD_BUILD_TOOLCHAIN"), "native_sha256": hash_file(native)?,
            "programs_sha256": hash_file(&args.manifest)?,
            "layout": format!("snapshot/{}; ranks/1; sparks/{}; C{}; pool/{}", args.snapshot.display(),
                working.spark_ranks, resolved.concurrency, pool_tokens),
            "devices": inventory.gpus, "device_sample_phase": "after native preload before weight allocation",
            "spark_world": working.spark_ranks, "onboard_layers": working.rtx_layers.len(), "spark_layers": working.spark_layers,
            "prefill": {"unit_rows": prefill.unit_rows, "waves": prefill.waves, "span_rows": prefill.span_rows},
            "decode_rows": resolved.decode_rows, "context_tokens": resolved.context, "pool_tokens": pool_tokens,
            "host_cache_bytes": quota,
            "graph_basis": {"basis": "bytes", "enabled": resolved.decode_graphs, "reserve_policy": [policy]}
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
            graph_reserve::disabled(0),
        )?;
        for (id, kind) in [
            ("rtx0", DeviceKind::Gpu),
            ("spark0", DeviceKind::Spark),
            ("spark1", DeviceKind::Spark),
        ] {
            published[format!("device.{id}")] = json!(reserve::breakdown(id, kind, 1000, 0, &[]));
        }
        check_owners(&published, 2)?;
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
        assert!(check_owners(&published, 3).is_err());
        published["device.spark1"]["other_bytes"] = json!(1);
        assert!(check_owners(&published, 2).is_err());
        Ok(())
    }
}
