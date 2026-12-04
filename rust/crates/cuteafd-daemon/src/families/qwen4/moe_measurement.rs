//! Qualification-only Qwen4 MoE pre-weight observation. This is not an owner
//! qualification or an admission path; it records actual inventory provenance
//! and a deliberately incomplete receipt, before any model weight allocation.
use anyhow::{Context, Result, ensure};
use cuteafd_loader::placement::{
    families::qwen4::moe_plan::{
        CorePrograms, ExpertPrograms, MeasuredOwners, MeasurementProvenance, PhysicalReceipts, Shape,
    },
    planner::{Baseline, Budget, Phase},
};
use crate::shared::{inventory::RuntimeInventory, memory::device::Device};

pub(super) fn check_observation_shape(shape: &Shape, layers: usize) -> Result<()> {
    ensure!(shape.rtx == 1 && shape.sparks == 0 && shape.onboard == Some(layers)
        && shape.sequences == 1 && shape.prefill_rows == 128 && shape.decode_rows == 64
        && shape.separate_prefill_slot && shape.context_pin.is_some() && shape.pool_pin.is_some()
        && !shape.mtp && !shape.vision && !shape.graphs && shape.host_cache_bytes == Some(0)
        && shape.kv_format == cuteafd_core::GqaRowServingLayout::Fp8,
        "pre-weight observation requires one RTX, all experts local with explicit layer count, C1, FP8, 128 prefill/64 decode, explicit context/pool, MTP/vision/graphs/host-cache off");
    Ok(())
}

/// Resolve CUDA ordinal identity through actual PCI buses, not NVML ordinal
/// order (which can differ under CUDA_VISIBLE_DEVICES).
fn actual_provenance(
    devices: &[Device<'_>],
    snapshot: &std::path::Path,
    view: cuteafd_loader::plan::checkpoint::CoreView,
) -> Result<MeasurementProvenance> {
    ensure!(env!("CUTEAFD_BUILD_DIRTY") == "0", "physical measurements require a clean, source-stamped executable");
    let nvml = cuteafd_ffi::nvml::Nvml::open().context("open NVML for physical rank identity")?;
    let visible = nvml.devices()?;
    let mut uuids = Vec::with_capacity(devices.len());
    for device in devices {
        let bus = device.library.cuda_device_pci_bus_id(device.id)
            .context("CUDA rank has no reported PCI identity")?;
        let mut matching = visible.iter().filter(|d|
            !d.identity.pci_bus_id.is_empty() && d.identity.pci_bus_id.trim_start_matches('0')
                .eq_ignore_ascii_case(bus.trim_start_matches('0')));
        let gpu = matching.next().context("no matching NVML device for CUDA rank")?;
        ensure!(matching.next().is_none(), "ambiguous NVML device identity");
        uuids.push(gpu.identity.uuid.clone());
    }
    let checkpoint_view = cuteafd_loader::plan::checkpoint::CheckpointView::select(snapshot, view)?;
    let provenance = MeasurementProvenance {
        engine_commit_sha: env!("CUTEAFD_BUILD_COMMIT").into(),
        checkpoint_fingerprint: cuteafd_loader::plan::checkpoint::identity::CheckpointIdentity::from_view(&checkpoint_view, None)?.fingerprint,
        coordinator_device_uuids: uuids,
        spark_device_uuids: Vec::new(),
        measured_at: cuteafd_bench::report::now_rfc3339(),
        // Generated here, rather than taken from the external witness, so a
        // separate-process receipt cannot pretend to be a live measurement.
        session_id: std::fs::read_to_string("/proc/sys/kernel/random/uuid")?.trim().to_owned(),
    };
    provenance.validate(devices.len(), 0)?;
    Ok(provenance)
}

/// Fail closed on stale external witnesses. The public reader is useful for
/// audit, but a recorded budget cannot stand in for a different live session.
pub(super) fn validate_external_receipt(
    receipts: &PhysicalReceipts,
    shape: &Shape,
    devices: &[Device<'_>],
    snapshot: &std::path::Path,
    view: cuteafd_loader::plan::checkpoint::CoreView,
) -> Result<()> {
    ensure!(shape.sparks == 0, "physical Spark pre-weight worker identity is not qualified; idle MemAvailable is a forecast");
    let binding = receipts.binding().context("no measured receipt binding")?;
    binding.provenance.validate_runtime(&actual_provenance(devices, snapshot, view)?)
}

pub(super) fn write_preweight_observation(
    path: &std::path::Path,
    snapshot: &std::path::Path,
    view: cuteafd_loader::plan::checkpoint::CoreView,
    shape: &Shape,
    devices: &[Device<'_>],
    inventory: &RuntimeInventory,
    budgets: &[Budget],
    expert: &ExpertPrograms,
    core: &CorePrograms,
) -> Result<()> {
    let provenance = actual_provenance(devices, snapshot, view)?;
    let mut raw = Vec::new();
    let mut final_budgets = budgets.to_vec();
    for (rank, device) in devices.iter().enumerate() {
        let (raw_free, raw_total) = device.run(|| device.library.cuda_physical_memory_info())?;
        let (available, total) = device.run(|| device.library.cuda_allocatable_memory_info())?;
        let (effective_free, effective_total) = device.run(|| device.library.cuda_memory_info())?;
        ensure!(raw_free > 0 && raw_free <= raw_total && available > 0 && available <= total,
            "invalid physical pre-weight observation for CUDA rank {}", device.id);
        // Bind the partial receipt to this final observation, not the older
        // inventory sample from before UUID/checkpoint identity resolution.
        let budget = final_budgets.iter_mut().find(|b| b.id == format!("rtx{rank}"))
            .context("missing pre-weight coordinator budget")?;
        ensure!(budget.physical_bytes == total as u64, "physical rank total changed during observation");
        budget.baseline = Baseline::Sampled {
            free: available as u64, phase: Phase::Load,
            source: "final same-session allocatable pre-weight observation".into(),
        };
        raw.push(serde_json::json!({
            "device": device.id, "raw_free_bytes": raw_free, "raw_total_bytes": raw_total,
            "allocatable_free_bytes": available, "allocatable_total_bytes": total,
            "effective_free_bytes": effective_free, "effective_total_bytes": effective_total,
            "tracked_device_bytes": cuteafd_ffi::memory_ledger::snapshot()
                .total(cuteafd_ffi::memory_ledger::Space::Device, device.id),
        }));
    }
    // A live memory sample is real, but it cannot establish pending code,
    // upload staging, slot peaks or mount concurrency. Do not invent them.
    let partial = PhysicalReceipts::record_measured(provenance, shape.clone(), expert, core,
        &final_budgets, MeasuredOwners::default())?;
    let value = serde_json::json!({
        "schema": "qwen4moe.preweight-observation.v1",
        "admission_qualified": false,
        "phase": "after program preload, before model allocation",
        "inventory": inventory.gpus,
        "raw_samples": raw,
        "partial_receipt": partial.to_document()?,
    });
    // Distinct observation wrapper, no clobbering an existing evidence file.
    let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(path)
        .with_context(|| format!("create unused observation path {}", path.display()))?;
    serde_json::to_writer_pretty(&mut file, &value)?;
    use std::io::Write;
    file.write_all(b"\n")?;
    file.sync_all()?;
    tracing::info!(path = %path.display(), "Qwen4 MoE partial pre-weight observation written; not a qualified owner witness");
    Ok(())
}
