//! Qualification-only Qwen4 MoE pre-weight observation. This is not whole-engine
//! qualification or an admission path; it records actual inventory provenance
//! and a deliberately incomplete receipt, before any model weight allocation.
use anyhow::{Context, Result, ensure};
use cuteafd_loader::placement::{
    families::qwen4::moe_plan::{
        CorePrograms, ExpertPrograms, MeasuredOwners, MeasurementProvenance, Model,
        PhysicalReceipts, Shape, SlotScheduleReceipt, UploadStagingReceipt, MountConcurrencyReceipt, Unqualified,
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

/// Separate physical, allocatable and policy-effective observations. Only
/// exact sample deltas permit a typed slot candidate; unexplained residual
/// remains unqualified. These samples cannot see a driver's transient peak.
#[derive(serde::Serialize)]
pub(super) struct DeviceObservation {
    device: i32,
    pub raw_free_bytes: u64,
    raw_total_bytes: u64,
    allocatable_free_bytes: u64,
    allocatable_total_bytes: u64,
    effective_free_bytes: u64,
    effective_total_bytes: u64,
    tracked_device_bytes: u64,
    tracked_pinned_bytes: u64,
    host_raw_available_bytes: u64,
    host_total_bytes: u64,
}
impl DeviceObservation {
    pub(super) fn reconciles_retained(&self, sample: &Self, bytes: u64) -> bool {
        self.device == sample.device
            && self.raw_total_bytes == sample.raw_total_bytes
            && self.allocatable_total_bytes == sample.allocatable_total_bytes
            && self.effective_total_bytes == sample.effective_total_bytes
            && self.raw_free_bytes.checked_sub(sample.raw_free_bytes) == Some(bytes)
            && self.allocatable_free_bytes.checked_sub(sample.allocatable_free_bytes) == Some(bytes)
            && self.effective_free_bytes.checked_sub(sample.effective_free_bytes) == Some(bytes)
            && sample.tracked_device_bytes.checked_sub(self.tracked_device_bytes) == Some(bytes)
    }
    pub(super) fn cleanup_reconciles(&self, sample: &Self) -> bool {
        self.reconciles_retained(sample, 0) && self.tracked_pinned_bytes == sample.tracked_pinned_bytes
            && self.host_total_bytes == sample.host_total_bytes
    }
    pub(super) fn host_delta_matches(&self, sample: &Self, bytes: u64) -> bool {
        self.host_total_bytes == sample.host_total_bytes
            && self.host_raw_available_bytes.checked_sub(sample.host_raw_available_bytes) == Some(bytes)
    }
    pub(super) fn raw_residual(&self, sample: &Self, tracked: u64) -> i64 {
        (self.raw_free_bytes as i128 - sample.raw_free_bytes as i128 - tracked as i128)
            .clamp(i64::MIN as i128, i64::MAX as i128) as i64
    }
    pub(super) fn effective_free(&self) -> u64 { self.effective_free_bytes }
    pub(super) fn host_free(&self) -> u64 { self.host_raw_available_bytes }
}

/// Capture the three distinct memory views at an actual phase boundary.
pub(super) fn sample_device(device: Device<'_>) -> Result<DeviceObservation> {
    use cuteafd_ffi::memory_ledger::{self, Space};
    let (raw_free, raw_total) = device.run(|| device.library.cuda_physical_memory_info())?;
    let (available, total) = device.run(|| device.library.cuda_allocatable_memory_info())?;
    let (effective_free, effective_total) = device.run(|| device.library.cuda_memory_info())?;
    ensure!(raw_free <= raw_total && raw_total > 0 && available <= total && total > 0
        && effective_free <= effective_total && effective_total > 0, "invalid workspace memory sample");
    let ledger = memory_ledger::snapshot();
    let (host_total, host_free) = cuteafd_ffi::host_memory()?;
    Ok(DeviceObservation {
        device: device.id, raw_free_bytes: raw_free as u64, raw_total_bytes: raw_total as u64,
        allocatable_free_bytes: available as u64, allocatable_total_bytes: total as u64,
        effective_free_bytes: effective_free as u64, effective_total_bytes: effective_total as u64,
        tracked_device_bytes: ledger.total(Space::Device, device.id) as u64,
        tracked_pinned_bytes: ledger.total(Space::Pinned, -1) as u64,
        host_raw_available_bytes: host_free, host_total_bytes: host_total,
    })
}

pub(super) struct WorkspaceHistory {
    pub report: serde_json::Value,
    pub device_peak: u64,
    pub expected_spaces_only: bool,
}

/// Replay the actual scoped allocation stream, preserving exact lifetime and
/// checkpoint identity. This measures tracked allocation peaks, never a native
/// driver's unseen physical peak. Unknown releases invalidate the evidence.
pub(super) fn workspace_history(
    history: cuteafd_ffi::memory_ledger::AllocationHistory,
    prefill: (usize, &[cuteafd_ffi::memory_ledger::AllocationRecord]),
    both: (usize, &[cuteafd_ffi::memory_ledger::AllocationRecord]),
    device: i32,
    prefill_planes: u64,
    decode_planes: u64,
) -> Result<WorkspaceHistory> {
    use cuteafd_ffi::memory_ledger::{AllocationRecord, AllocationEvent, Space};
    use std::collections::BTreeMap;
    type Totals = BTreeMap<(Space, i32), u64>;
    let record_map = |records: &[AllocationRecord]| -> Result<BTreeMap<usize, AllocationRecord>> {
        let map: BTreeMap<_, _> = records.iter().map(|r| (r.address, *r)).collect();
        ensure!(map.len() == records.len(), "duplicate address in workspace audit");
        Ok(map)
    };
    let initial = record_map(&history.initial)?;
    ensure!(initial == record_map(&history.final_allocations)?,
        "workspace probe did not release all tracked storage or altered an existing owner");
    ensure!(prefill.0 > 0 && prefill.0 < both.0 && both.0 <= history.events.len(),
        "workspace audit lacks ordered retained-slot boundaries");
    let mut live = initial.clone();
    let mut current = Totals::new();
    let mut peak = Totals::new();
    let mut at_prefill = Totals::new();
    let mut at_both = Totals::new();
    let mut event_json = Vec::new();
    for (index, event) in history.events.iter().enumerate() {
        let (action, record) = match event {
            AllocationEvent::Allocated(r) => {
                ensure!(r.key.owner == Some("qwen4/moe-workspace-observation")
                    && !initial.contains_key(&r.address) && live.insert(r.address, *r).is_none(),
                    "allocation outside the isolated workspace probe scope");
                let k = (r.key.space, r.key.device);
                let bytes = current.entry(k).or_default();
                *bytes = bytes.checked_add(r.bytes as u64).context("workspace audit bytes overflow")?;
                let max = peak.entry(k).or_default();
                *max = (*max).max(*bytes);
                ("allocated", r)
            }
            AllocationEvent::Freed(r) => {
                ensure!(!initial.contains_key(&r.address) && live.remove(&r.address) == Some(*r),
                    "workspace audit free does not match its live allocation");
                let bytes = current.get_mut(&(r.key.space, r.key.device)).context("unknown workspace audit pool")?;
                *bytes = bytes.checked_sub(r.bytes as u64).context("workspace audit byte underflow")?;
                ("freed", r)
            }
            AllocationEvent::Enriched(r) => {
                let old = live.get_mut(&r.address).context("unknown workspace allocation enrichment")?;
                ensure!(!initial.contains_key(&r.address) && old.bytes == r.bytes
                    && old.key.space == r.key.space && old.key.device == r.key.device
                    && r.key.owner == Some("qwen4/moe-workspace-observation"),
                    "workspace enrichment changes physical identity");
                *old = *r;
                ("enriched", r)
            }
            AllocationEvent::UnobservedRelease(_) => anyhow::bail!("workspace audit contains an unobserved release"),
        };
        event_json.push(serde_json::json!({"action": action, "address": record.address,
            "space": record.key.space.label(), "device": record.key.device, "bytes": record.bytes,
            "tag": record.key.tag, "scope": record.key.scope}));
        if index + 1 == prefill.0 {
            ensure!(live == record_map(prefill.1)?, "prefill checkpoint differs from allocation replay");
            at_prefill = current.clone();
        }
        if index + 1 == both.0 {
            ensure!(live == record_map(both.1)?, "simultaneous slots checkpoint differs from allocation replay");
            at_both = current.clone();
        }
    }
    ensure!(live == initial && current.values().all(|&n| n == 0),
        "workspace audit did not return to its starting state");
    let key = (Space::Device, device);
    let prefill_device = at_prefill.get(&key).copied().unwrap_or(0);
    let both_device = at_both.get(&key).copied().unwrap_or(0);
    ensure!(prefill_device == prefill_planes
        && both_device == prefill_planes.checked_add(decode_planes).context("workspace plane overflow")?,
        "tracked device bytes do not reconcile to the disjoint workspace buffer census");
    let peak_json: Vec<_> = peak.iter().map(|(&(space, device), &n)| serde_json::json!({
        "space": space.label(), "device": device, "tracked_total_peak_bytes": n,
        "prefill_retained_bytes": at_prefill.get(&(space, device)).copied().unwrap_or(0),
        "both_retained_bytes": at_both.get(&(space, device)).copied().unwrap_or(0),
        "tracked_peak_above_both_retained_bytes": n.saturating_sub(at_both.get(&(space, device)).copied().unwrap_or(0)),
    })).collect();
    let report = serde_json::json!({
        "tracked_cleanup_verified": true, "prefill_device_bytes": prefill_device,
        "both_device_bytes": both_device, "decode_additional_device_bytes": both_device - prefill_device,
        "pool_peaks": peak_json, "prefill_event_count": prefill.0, "both_event_count": both.0,
        "events": event_json,
    });
    let expected_spaces_only = peak.keys().all(|&pool| pool == key || pool == (Space::Pinned, -1));
    Ok(WorkspaceHistory { report, device_peak: peak.get(&key).copied().unwrap_or(0), expected_spaces_only })
}

/// Rebind an intermediate diagnostic solve to the actual current preweight
/// budget, not the earlier sample before selected routed program binding.
pub(super) fn refresh_diagnostic_budgets(devices: &[Device<'_>], budgets: &[Budget]) -> Result<Vec<Budget>> {
    let mut refreshed=budgets.to_vec();
    for (rank,device) in devices.iter().enumerate() {
        let sample=sample_device(*device)?;
        let budget=refreshed.iter_mut().find(|b| b.id==format!("rtx{rank}")).context("missing diagnostic rank budget")?;
        ensure!(budget.physical_bytes==sample.allocatable_total_bytes, "diagnostic physical rank total changed");
        budget.baseline=Baseline::Sampled { free:sample.allocatable_free_bytes, phase:Phase::Load,
            source:"intermediate live preweight diagnostic sample".into() };
    }
    let (total,free)=cuteafd_loader::formats::mapped_preload::host_memory_before_process()?;
    let host=refreshed.iter_mut().find(|b| b.id=="host").context("missing diagnostic host budget")?;
    ensure!(host.physical_bytes==total, "diagnostic host total changed");
    host.baseline=Baseline::Sampled {free,phase:Phase::Load,source:"intermediate live host sample".into()};
    Ok(refreshed)
}

/// Deliberate terminal error after publishing an explicit diagnostic. The
/// caller returns it instead of falling through into normal admission.
pub(super) fn diagnostic_completed() -> anyhow::Error {
    anyhow::anyhow!("pre-weight observation completed; no admitted engine or Ready")
}

pub(super) fn write_preweight_observation(
    path: &std::path::Path,
    snapshot: &std::path::Path,
    view: cuteafd_loader::plan::checkpoint::CoreView,
    shape: &Shape,
    model: &Model,
    devices: &[Device<'_>],
    inventory: &RuntimeInventory,
    budgets: &[Budget],
    expert: &ExpertPrograms,
    core: &CorePrograms,
    routed_code_probe: Option<impl FnOnce() -> Result<serde_json::Value>>,
    workspace_probe: Option<impl FnOnce() -> Result<super::engine::WorkspaceProbeObservation>>,
    full_loader_probe: Option<impl FnOnce() -> Result<super::load_observation::FullLoaderObservation>>,
) -> Result<()> {
    ensure!(!path.exists(), "observation output already exists: {}", path.display());
    let provenance = actual_provenance(devices, snapshot, view)?;
    let routed_code_observation = routed_code_probe.map(|probe| probe()).transpose()?;
    let workspace_observation = workspace_probe.map(|probe| probe()).transpose()?;
    let full_loader_observation = full_loader_probe.map(|probe| probe()).transpose()?;
    let mut raw = Vec::new();
    let mut final_budgets = budgets.to_vec();
    let mut slot_peak = None;
    let mut upload_peak = None;
    let mut mount_peak = None;
    for (rank, device) in devices.iter().enumerate() {
        let sample = sample_device(*device)?;
        ensure!(sample.raw_free_bytes > 0 && sample.allocatable_free_bytes > 0,
            "invalid physical pre-weight observation for CUDA rank {}", device.id);
        // Bind the partial receipt to this final observation, not an older
        // inventory sample from before UUID/checkpoint identity resolution.
        let budget = final_budgets.iter_mut().find(|b| b.id == format!("rtx{rank}"))
            .context("missing pre-weight coordinator budget")?;
        ensure!(budget.physical_bytes == sample.allocatable_total_bytes, "physical rank total changed during observation");
        budget.baseline = Baseline::Sampled {
            free: sample.allocatable_free_bytes, phase: Phase::Load,
            source: "final same-session allocatable pre-weight observation".into(),
        };
        if rank == 0 {
            // Do not bind a probe to an altered live pre-weight baseline.
            slot_peak = workspace_observation.as_ref().and_then(|probe| probe.slot_peak_for(&sample));
            upload_peak = full_loader_observation.as_ref().and_then(|probe| probe.upload_for(&sample));
            mount_peak = full_loader_observation.as_ref().and_then(|probe| probe.mount_for(&sample));
        }
        raw.push(sample);
    }
    // Pinned owners have been released; resample the normalized host budget
    // as well. Keep raw host availability separate from process-RSS credit.
    let (host_raw_total, host_raw_free) = cuteafd_ffi::host_memory()?;
    let (host_total, host_free) = cuteafd_loader::formats::mapped_preload::host_memory_before_process()?;
    let host = final_budgets.iter_mut().find(|b| b.id == "host").context("missing host budget")?;
    ensure!(host_total == host.physical_bytes && host_raw_total == host_total,
        "host physical total changed during observation");
    host.baseline = Baseline::Sampled { free: host_free, phase: Phase::Load,
        source: "final same-session host sample with process RSS normalization".into() };
    if raw.first().is_none_or(|sample| sample.host_free() != host_raw_free) {
        // Ambient host state changed between the final device and host samples.
        upload_peak = None;
        mount_peak = None;
    }
    // Only the actual measured, reconciled single-rank slot allocation is
    // eligible. No assertion of router/sampler/activation numerical execution.
    // Full-loader candidates below must independently reconcile; pending code
    // remains absent until the selected serving module closure is verified.
    let mut owners = MeasuredOwners::default();
    if let Some(peak) = slot_peak {
        check_observation_shape(shape, model.geometry().layers)?;
        let role = expert.coordinator_identity();
        owners.slot_schedule = Some(SlotScheduleReceipt {
            rtx: shape.rtx, sparks: shape.sparks, prefill_rows: shape.prefill_rows,
            decode_rows: shape.decode_rows, separate_prefill_slot: shape.separate_prefill_slot,
            mtp: shape.mtp, kv_format: shape.kv_format,
            measured_workspace_bytes: [(0, peak)].into_iter().collect(),
            verified_router_sampler_ranks: Default::default(),
            verified_activation_workspace_ranks: Default::default(),
            mtp_verified: false,
            manifest_sha256: role.manifest_sha256.clone(), library_sha256: role.library_sha256.clone(),
            core_receipt_sha256: core.receipt_sha256().to_owned(),
        });
    }
    if let Some((pinned, device)) = upload_peak {
        let role = expert.coordinator_identity();
        owners.coordinator_upload_staging.insert(0, UploadStagingReceipt {
            mount_mode: shape.mount_mode, measured_pinned_bytes: pinned, measured_device_bytes: device,
            manifest_sha256: role.manifest_sha256.clone(), library_sha256: role.library_sha256.clone(),
        });
    }
    if let Some((concurrent, host, pinned)) = mount_peak {
        owners.mount_concurrency = Some(MountConcurrencyReceipt {
            mount_mode: shape.mount_mode, rtx: shape.rtx, sparks: shape.sparks,
            max_concurrent_mounts: concurrent, measured_host_staging_bytes: host,
            measured_pinned_staging_bytes: pinned, manifest_sha256: expert.coordinator_identity().manifest_sha256.clone(),
        });
    }
    let partial = PhysicalReceipts::record_measured(provenance, shape.clone(), expert, core,
        &final_budgets, owners)?;
    // Prove the actual partial receipt is consumed in this same session
    // against the final sampled budgets and pinned pool; never reach startup
    // allocation. The other physical owners must still remain unqualified.
    let slot = partial.slot_schedule.is_some();
    let upload = partial.coordinator_upload_staging.contains_key(&0);
    let mount = partial.mount_concurrency.is_some();
    let same_session_study = if slot || upload || mount {
        let study = model.study_with_receipts(shape, final_budgets.clone(), expert, core, partial.clone())?;
        let gaps = study.unqualified();
        let loc = cuteafd_loader::placement::planner::Location::coordinator(0);
        ensure!(Some(study.known().pool_tokens) == shape.pool_pin
            && gaps.contains(&Unqualified::PhysicalSlotSchedule) != slot
            && gaps.contains(&Unqualified::DirectMountConcurrency) != mount
            && gaps.contains(&Unqualified::CoreWeightUploadStaging(loc)) != upload
            && gaps.contains(&Unqualified::DeviceContextAndSelectedModuleResidency(loc)),
            "same-session partial full-load receipt did not preserve measured and unknown owner gaps");
        Some(serde_json::json!({"pool_tokens": study.known().pool_tokens,
            "slot_schedule_accepted": slot, "upload_staging_accepted": upload, "mount_concurrency_accepted": mount,
            "remaining_unqualified": gaps}))
    } else { None };
    let value = serde_json::json!({
        "schema": "qwen4moe.preweight-observation.v1",
        "admission_qualified": false,
        "phase": "after program preload, before model allocation",
        "inventory": inventory.gpus,
        "raw_samples": raw,
        "final_host_sample": {"raw_available_bytes": host_raw_free, "normalized_available_bytes": host_free,
            "total_bytes": host_total},
        "routed_code_observation": routed_code_observation,
        "workspace_observation": workspace_observation.as_ref().map(|probe| probe.report()),
        "full_loader_observation": full_loader_observation.as_ref().map(|probe| probe.report()),
        "same_session_study": same_session_study,
        "final_baseline_slot_peak_bytes": slot_peak,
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

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_ffi::memory_ledger::{AllocationEvent as Event, AllocationHistory, AllocationRecord, Key, Space, Tag};

    #[test]
    fn qwen4_workspace_boundary_reconciliation_rejects_residual_and_baseline_drift() {
        // Pure integer comparison test, not measured samples or a receipt fixture.
        let sample = |bytes: u64, residual: u64, device: i32| DeviceObservation {
            device, raw_free_bytes: 1024 - bytes - residual, raw_total_bytes: 2048,
            allocatable_free_bytes: 1024 - bytes - residual, allocatable_total_bytes: 2048,
            effective_free_bytes: 768 - bytes - residual, effective_total_bytes: 1792,
            tracked_device_bytes: bytes, tracked_pinned_bytes: 0,
            host_raw_available_bytes: 2048, host_total_bytes: 4096,
        };
        let before = sample(0, 0, 0);
        assert!(before.reconciles_retained(&sample(256, 0, 0), 256));
        assert!(!before.reconciles_retained(&sample(256, 1, 0), 256));
        assert!(!before.reconciles_retained(&sample(256, 0, 1), 256));
        assert!(!before.reconciles_retained(&sample(0, 1, 0), 0));
        assert!(before.cleanup_reconciles(&sample(0, 0, 0)));
        let mut unretired = sample(0, 0, 0);
        unretired.tracked_pinned_bytes = 1;
        assert!(!before.cleanup_reconciles(&unretired));
    }

    // Pure CPU lifetimes, not a physical measurement or a receipt fixture.
    // This exercises the same replay's exact retention and cleanup boundaries.
    #[test]
    fn qwen4_workspace_history_reconciles_slots_and_rejects_unobserved_release() -> Result<()> {
        let owner = "qwen4/moe-workspace-observation";
        let record = |address: usize, words: usize| AllocationRecord {
            address,
            key: Key { space: Space::Device, device: 0, tag: Tag::workspace("qwen4/step-workspace"),
                scope: "workspace", owner: Some(owner), tensor: None, format: None },
            bytes: words * size_of::<u64>(), endpoint: None,
        };
        let prefill = record(1, 2);
        let decode = record(2, 4);
        let temporary = record(3, 5);
        let events = vec![Event::Allocated(prefill), Event::Allocated(decode), Event::Allocated(temporary),
            Event::Freed(temporary), Event::Freed(decode), Event::Freed(prefill)];
        let history = |events| AllocationHistory {
            initial: Vec::new(), events, final_allocations: Vec::new(),
        };
        let replay = |events| workspace_history(history(events), (1, &[prefill]), (4, &[prefill, decode]),
            0, prefill.bytes as u64, decode.bytes as u64);
        let valid = replay(events.clone())?;
        assert_eq!(valid.report["tracked_cleanup_verified"], true);
        assert_eq!(valid.device_peak, (prefill.bytes + decode.bytes + temporary.bytes) as u64);
        assert!(valid.expected_spaces_only);
        let peak = &valid.report["pool_peaks"][0];
        assert_eq!(peak["tracked_total_peak_bytes"], prefill.bytes + decode.bytes + temporary.bytes);
        assert_eq!(peak["tracked_peak_above_both_retained_bytes"], temporary.bytes);
        let mut missing_release = events.clone();
        missing_release[3] = Event::UnobservedRelease(temporary);
        assert!(replay(missing_release).is_err());
        assert!(workspace_history(history(events.clone()), (1, &[prefill]), (4, &[prefill]),
            0, prefill.bytes as u64, decode.bytes as u64).is_err());
        assert!(workspace_history(history(events), (1, &[prefill]), (4, &[prefill, decode]),
            0, prefill.bytes as u64, 0).is_err());
        Ok(())
    }
}
