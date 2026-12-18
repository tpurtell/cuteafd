//! Memory reconciliation & readiness checks for NemoChonk (`other_bytes == 0`, `untagged == 0`).
use super::{options::Resolved, serve::ServeArgs};
use crate::shared::{inventory::RuntimeInventory, memory_report::ready::hash_file};
use anyhow::{ensure, Result};
use cuteafd_loader_placement::placement::{
    graph_reserve,
    planner::{Location, ResolvedPlan},
    reserve, sampled_baseline, SparkWorkingSet,
};
use cuteafd_loader_plan::plan::encoder::EncoderPlacement;
use serde_json::{json, Value};
use std::path::Path;

pub(super) use crate::shared::memory_report::ready::{check_usage, selector_ready};

/// Enforce `other_bytes == 0` on every device before allocating weights.
fn check_owners(inputs: &Value, ranks: usize, sparks: usize) -> Result<()> {
    for id in (0..ranks)
        .map(|rank| format!("rtx{rank}"))
        .chain((0..sparks).map(|rank| format!("spark{rank}")))
    {
        let other = &inputs[format!("device.{id}")]["other_bytes"];
        ensure!(
            other.as_u64() == Some(0),
            "NemoChonk {id} requires other_bytes == 0, got {other}"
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
    vision: Option<&EncoderPlacement>,
) -> Result<()> {
    use cuteafd_ffi::memory_ledger::fault;
    let ranks = resolved.ranks();
    ensure!(
        ranks == 1 && inventory.gpus.len() == ranks && reserves.len() == ranks,
        "NemoChonk preweight sample count ({}) or reserve count ({}) differs from ranks ({ranks})",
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
            "NemoChonk rank {rank} preweight sample differs from allocating plan"
        );
    }
    reserve::log_plan(solved, "nemochonk");
    check_owners(&fault::inputs(), ranks, working.spark_ranks)?;
    let frees: Vec<u64> = inventory.gpus.iter().map(|gpu| gpu.free_bytes).collect();
    inventory.record("nemochonk", &frees);
    fault::set_inputs(inputs(
        args,
        native,
        inventory,
        solved.pool_tokens,
        resolved,
        working,
        quota,
        reserves,
        vision,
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
    vision: Option<&EncoderPlacement>,
) -> Result<Value> {
    let prefill = resolved.prefill;
    Ok(json!({
        "memory_reconciliation_provenance": {
            "schema_version": 1,
            "family": "nemochonk",
            "source_commit": cuteafd_core::build_identity().commit(),
            "source_dirty": cuteafd_core::build_identity().dirty(),
            "toolchain": crate::shared::BUILD_TOOLCHAIN,
            "native_sha256": hash_file(native)?,
            "programs_sha256": hash_file(&args.manifest)?,
            "layout": format!(
                "snapshot/{}; core/{}; dsa_kv/{}; draft_kv/{}; ranks/{}; sparks/{}; C{}; pool/{}",
                args.snapshot.display(),
                resolved.core_mode.label(),
                resolved.kv.dsa.label(),
                resolved.kv.draft.label(),
                resolved.ranks(),
                working.spark_ranks,
                resolved.concurrency,
                pool_tokens
            ),
            "devices": inventory.gpus,
            "device_sample_phase": "after native preload before weight allocation",
            "spark_world": working.spark_ranks,
            "onboard_layers": working.rtx_layers.len(),
            "spark_layers": working.spark_layers,
            "prefill": {
                "unit_rows": prefill.unit_rows,
                "waves": prefill.waves,
                "span_rows": prefill.span_rows
            },
            "decode_rows": resolved.decode_rows,
            "context_tokens": resolved.context,
            "pool_tokens": pool_tokens,
            "host_cache_bytes": quota,
            "vision": vision,
            "graph_basis": {
                "basis": "bytes",
                "enabled": resolved.decode_graphs,
                "reserve_policy": reserves
            }
        }
    }))
}
