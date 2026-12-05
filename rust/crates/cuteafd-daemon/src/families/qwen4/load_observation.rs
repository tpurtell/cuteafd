//! Explicit full-loader diagnostic evidence. No engine, state, request or
//! serving readiness exists here. A known study bounds actual load owners but
//! never substitutes for complete physical admission.
use anyhow::{Context, Result, ensure};
use cuteafd_core::memory_layout::Category;
use cuteafd_ffi::memory_ledger::{self, AllocationAudit, AllocationEvent, AllocationHistory,
    AllocationRecord, MemoryKind, Space, load_diagnostic};
use cuteafd_loader::placement::{
    families::qwen4::moe_plan::MountMode,
    planner::{Location, Phase, ResolvedPlan},
};
use std::collections::BTreeMap;
use crate::shared::memory::device::Device;
use super::moe_measurement::{DeviceObservation, sample_device};

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub(super) struct StagingPeak {
    host: u64,
    pinned: u64,
    device: u64,
}
impl StagingPeak {
    fn observe(&mut self, current: Self) {
        self.host = self.host.max(current.host);
        self.pinned = self.pinned.max(current.pinned);
        self.device = self.device.max(current.device);
    }
}

struct LoadBounds {
    native: load_diagnostic::Bounds,
    core_pinned: u64,
    core_device: u64,
    mount_host: u64,
    mount_pinned: u64,
    persistent_device: u64,
}
impl LoadBounds {
    fn from_plan(device: Device<'_>, plan: &ResolvedPlan) -> Result<Self> {
        let bound = |id: &str| -> Result<(u64, u64)> {
            let budget = plan.budgets.iter().find(|b| b.id == id).context("missing load diagnostic budget")?;
            let phase = plan.phases.iter().find(|p| p.budget == id && p.phase == Phase::Load)
                .context("missing load phase budget")?;
            ensure!(phase.owned.checked_add(phase.opaque).is_some_and(|n| n <= phase.available)
                && phase.available == budget.available()?, "inconsistent load-phase diagnostic budget");
            Ok((phase.owned, budget.headroom))
        };
        let (device_bytes, device_reserve) = bound("rtx0")?;
        let (host_bytes, host_reserve) = bound("host")?;
        let mut result = Self {
            native: load_diagnostic::Bounds { device: device.id, device_bytes, host_bytes,
                device_reserve, host_reserve },
            core_pinned: 0, core_device: 0, mount_host: 0, mount_pinned: 0, persistent_device: 0,
        };
        for a in &plan.facts.allocations {
            if a.view.is_some() || !a.lifetime.contains(Phase::Load, plan.facts.phase_order) { continue; }
            if a.id == "qwen4moe.rtx0.core-upload-staging.pinned" && a.location == Location::PINNED {
                result.core_pinned = a.bytes;
            }
            if a.id == "qwen4moe.rtx0.core-upload-staging.device" && a.location == Location::coordinator(0) {
                result.core_device = a.bytes;
            }
            if a.id.starts_with("qwen4moe:fp8.mount.") || a.id.starts_with("qwen4moe:fp8.push.") {
                if a.location == Location::HOST { result.mount_host = result.mount_host.max(a.bytes); }
                if a.location == Location::PINNED { result.mount_pinned = result.mount_pinned.max(a.bytes); }
            }
            if a.location == Location::coordinator(0)
                && matches!(a.category, Category::Weights | Category::Embedding | Category::Experts) {
                result.persistent_device = result.persistent_device.checked_add(a.bytes).context("weight bound overflow")?;
            }
        }
        ensure!(result.core_pinned > 0 && result.mount_pinned > 0 && result.persistent_device > 0,
            "missing full-loader staging or resident weight bounds");
        Ok(result)
    }
}

struct Boundary {
    name: &'static str,
    position: usize,
    physical_position: usize,
    allocations: Vec<AllocationRecord>,
    sample: DeviceObservation,
}

pub(super) struct FullLoaderObservation {
    report: serde_json::Value,
    upload: Option<StagingPeak>,
    mount: Option<(usize, StagingPeak)>,
    last: DeviceObservation,
}
impl FullLoaderObservation {
    pub(super) fn report(&self) -> &serde_json::Value { &self.report }
    pub(super) fn upload_for(&self, sample: &DeviceObservation) -> Option<(u64,u64)> {
        (self.last.cleanup_reconciles(sample) && self.last.host_delta_matches(sample,0)).then_some(self.upload).flatten().map(|p| (p.pinned,p.device))
    }
    pub(super) fn mount_for(&self, sample: &DeviceObservation) -> Option<(usize,u64,u64)> {
        (self.last.cleanup_reconciles(sample) && self.last.host_delta_matches(sample,0)).then_some(self.mount).flatten().map(|(n,p)| (n,p.host,p.pinned))
    }
}

fn records(records: &[AllocationRecord]) -> Result<BTreeMap<usize, AllocationRecord>> {
    let map: BTreeMap<_,_> = records.iter().map(|r| (r.address,*r)).collect();
    ensure!(map.len() == records.len(), "duplicate full-load ledger identity");
    Ok(map)
}

fn staging<'a>(records: impl Iterator<Item=&'a AllocationRecord>) -> Result<StagingPeak> {
    let mut result = StagingPeak::default();
    for r in records.filter(|r| r.key.tag.kind == MemoryKind::Staging) {
        let slot = match (r.key.space, r.key.tag.owner) {
            // A registered push mapping is pinned by the real CUDA registration
            // and charged once to the host/pinned contract, never as device bytes.
            (Space::Host, "experts/rtx-push-ring") | (Space::Pinned, _) => &mut result.pinned,
            (Space::Host, _) => &mut result.host,
            (Space::Device, _) => &mut result.device,
            _ => anyhow::bail!("unexpected full-load staging space"),
        };
        *slot = slot.checked_add(r.bytes as u64).context("staging bytes overflow")?;
    }
    Ok(result)
}
fn live_totals<'a>(records: impl Iterator<Item=&'a AllocationRecord>, device: i32) -> Result<(u64,u64,u64)> {
    let (mut gpu,mut host,mut weights)=(0u64,0u64,0u64);
    for r in records {
        let bytes = r.bytes as u64;
        match r.key.space {
            Space::Device if r.key.device == device => {
                gpu = gpu.checked_add(bytes).context("device ledger overflow")?;
                if matches!(r.key.tag.kind, MemoryKind::Weights | MemoryKind::Experts | MemoryKind::Embedding) {
                    weights = weights.checked_add(bytes).context("weight ledger overflow")?;
                }
            }
            Space::Host | Space::Pinned if r.key.device == -1 => {
                host = host.checked_add(bytes).context("host ledger overflow")?;
            }
            _ => anyhow::bail!("unplanned device or pool in all-local full-load diagnostic"),
        }
    }
    Ok((gpu,host,weights))
}

struct Replay {
    core: StagingPeak,
    expert: StagingPeak,
    all_peak_device: u64,
    all_peak_host: u64,
    boundary_reconciled: bool,
    persistent_exact: bool,
    boundaries: Vec<serde_json::Value>,
}

/// Reconcile every ordered actual owner allocation (including temporary
/// storage), not a sum of independent per-owner maxima.
fn replay(history: &AllocationHistory, checkpoints: &[Boundary], before: &DeviceObservation,
    after: &DeviceObservation, device: i32, bounds: &LoadBounds) -> Result<Replay> {
    ensure!(checkpoints.len() == 3 && checkpoints.iter().map(|b| b.name).eq(["dense-complete","ple-mapped","experts-complete"]),
        "full loader did not complete every actual phase");
    ensure!(checkpoints.windows(2).all(|w| w[0].position <= w[1].position)
        && checkpoints[0].position > 0 && checkpoints[2].position <= history.events.len(),
        "invalid full-load checkpoint ordering");
    let initial = records(&history.initial)?;
    ensure!(initial == records(&history.final_allocations)?, "full-load tracked cleanup not restored");
    let mut live = initial.clone();
    let mut births = BTreeMap::<usize,usize>::new();
    let mut core = StagingPeak::default();
    let mut expert = StagingPeak::default();
    let mut all_peak_device=0;
    let mut all_peak_host=0;
    let mut boundary_reconciled=before.cleanup_reconciles(after) && before.host_delta_matches(after,0);
    let mut persistent_exact=false;
    let mut report=Vec::new();
    for (index,event) in history.events.iter().enumerate() {
        match event {
            AllocationEvent::Allocated(r) => {
                ensure!(!initial.contains_key(&r.address) && live.insert(r.address,*r).is_none(), "full-load reused live owner");
                births.insert(r.address,index);
            }
            AllocationEvent::Freed(r) => {
                ensure!(live.remove(&r.address)==Some(*r) && births.remove(&r.address).is_some(),
                    "full-load release differs from ledger");
            }
            AllocationEvent::Enriched(r) => {
                let old=live.get_mut(&r.address).context("unknown enriched backing")?;
                ensure!(births.contains_key(&r.address) && old.bytes==r.bytes
                    && old.key.space==r.key.space && old.key.device==r.key.device,
                    "full-load enrichment changes backing");
                *old=*r;
            }
            AllocationEvent::UnobservedRelease(_) => anyhow::bail!("unobserved full-load release"),
        }
        let new = || live.values().filter(|r| births.contains_key(&r.address));
        let (device_bytes,host_bytes,weights) = live_totals(new(),device)?;
        all_peak_device=all_peak_device.max(device_bytes);
        all_peak_host=all_peak_host.max(host_bytes);
        if index < checkpoints[0].position { core.observe(staging(new())?); }
        if index >= checkpoints[1].position && index < checkpoints[2].position {
            expert.observe(staging(new().filter(|r| births[&r.address] >= checkpoints[1].position))?);
        }
        for checkpoint in checkpoints.iter().filter(|c| c.position == index+1) {
            ensure!(records(&checkpoint.allocations)? == live, "full-load checkpoint differs from replay");
            let exact=before.reconciles_retained(&checkpoint.sample,device_bytes)
                && before.host_delta_matches(&checkpoint.sample,host_bytes);
            boundary_reconciled &= exact;
            if checkpoint.name=="experts-complete" { persistent_exact=weights==bounds.persistent_device; }
            report.push(serde_json::json!({"phase":checkpoint.name,"tracked_device_bytes":device_bytes,
                "tracked_host_bytes":host_bytes,"tracked_weight_bytes":weights,
                "sampled_exact":exact,"observed_untracked_device_delta_bytes":before.raw_residual(&checkpoint.sample,device_bytes)}));
        }
    }
    ensure!(live==initial && births.is_empty() && report.len()==3, "full-load history incomplete");
    ensure!(all_peak_device <= bounds.native.device_bytes && all_peak_host <= bounds.native.host_bytes,
        "actual load backing exceeds diagnostic budget");
    Ok(Replay { core,expert,all_peak_device,all_peak_host,boundary_reconciled,persistent_exact,boundaries:report })
}

fn expert_operation_peak(operations: &load_diagnostic::Operations, mode: MountMode) -> usize {
    let expected = match mode { MountMode::DirectMount=>"expert-direct-mount",MountMode::PushGroup=>"expert-push-group" };
    let (mut active,mut peak)=(0usize,0usize);
    for event in operations.events.iter().filter(|e| e.owner==expected) {
        if event.begin { active+=1; peak=peak.max(active); } else { active=active.saturating_sub(1); }
    }
    // Even an unmatched begin is evidence of the observed peak. Completeness
    // is checked separately before forming any typed receipt.
    peak
}

/// The actual selected linked expert program loader has no weight backing.
pub(super) fn observe_routed_bind(device: Device<'_>, reserve: u64,
    bind: impl FnOnce()->Result<usize>) -> Result<serde_json::Value> {
    device.run(|| {
        device.library.cuda_device_synchronize()?;
        let before=sample_device(device)?;
        let physical_trace = memory_ledger::physical_observation::Scope::begin("routed-bind")?;
        let audit=AllocationAudit::begin();
        let scratch=bind()?;
        device.library.cuda_device_synchronize()?;
        let physical_trace=physical_trace.finish()?;
        let history=audit.finish();
        let after=sample_device(device)?;
        ensure!(after.effective_free()>=reserve, "routed binding crossed the device reserve");
        let no_backing=history.initial==history.final_allocations && history.events.is_empty();
        ensure!(no_backing, "routed preweight binding unexpectedly allocated a tracked owner");
        Ok(serde_json::json!({"before":before,"after":after,
            "linked_routed_scratch_declared_bytes":scratch,
            "observed_raw_driver_delta_bytes":before.raw_residual(&after,0),
            "no_tracked_backing":no_backing,"physical_intervals":physical_trace,"pending_serving_code_bytes":null}))
    })
}

/// Applies the actual plan-derived cap to all shared native allocation paths
/// during this explicit diagnostic and records every real load phase.
pub(super) fn observe_full_loader(device: Device<'_>, plan: &ResolvedPlan, mode: MountMode,
    load: impl FnOnce(&mut dyn FnMut(&'static str, Option<serde_json::Value>)->Result<()>) -> Result<()>)
    -> Result<FullLoaderObservation> {
    device.run(|| {
        let library=device.library;
        library.cuda_device_synchronize()?;
        ensure!(library.sync_h2d_staging_buffer()?.is_none(),"full loader requires no existing synchronous staging");
        let bounds=LoadBounds::from_plan(device,plan)?;
        let before=sample_device(device)?;
        ensure!(before.effective_free().checked_sub(bounds.native.device_reserve).is_some_and(|n| n >= bounds.native.device_bytes)
            && before.host_free().checked_sub(bounds.native.host_reserve).is_some_and(|n| n >= bounds.native.host_bytes),
            "full-loader diagnostic known load budget no longer fits live pre-weight reserve");
        let scope=load_diagnostic::Scope::begin(load_diagnostic::Bounds {
            device:bounds.native.device, device_bytes:bounds.native.device_bytes, host_bytes:bounds.native.host_bytes,
            device_reserve:bounds.native.device_reserve,host_reserve:bounds.native.host_reserve,
        })?;
        let physical_trace = memory_ledger::physical_observation::Scope::begin("full-loader")?;
        let audit=AllocationAudit::begin();
        let mut checkpoints=Vec::new();
        let mut ple_host_backing=None;
        let loaded=load(&mut |name, ple_backing| {
            if name == "ple-mapped" { ple_host_backing=ple_backing; }
            library.cuda_device_synchronize()?;
            let (position,allocations)=audit.checkpoint_allocations();
            let sample=sample_device(device)?;
            let reserve_ok=sample.effective_free()>=bounds.native.device_reserve && sample.host_free()>=bounds.native.host_reserve;
            checkpoints.push(Boundary {name,position,physical_position:physical_trace.position()?,allocations,sample});
            ensure!(reserve_ok, "full-loader diagnostic crossed an actual reserve at {name}");
            scope.boundary(name)?;
            Ok(())
        });
        // The caller discarded loader owners on both success and failure.
        library.cuda_device_synchronize()?;
        let released_sync=library.release_sync_h2d_staging()?;
        let physical_trace = physical_trace.finish()?;
        let operations=scope.finish(loaded.is_ok())?;
        let history=audit.finish();
        let after=sample_device(device)?;
        let replayed=replay(&history,&checkpoints,&before,&after,device.id,&bounds);
        let events: Vec<_>=history.events.iter().map(|event| {
            let (action,r)=match event {
                AllocationEvent::Allocated(r)=>("allocated",r),AllocationEvent::Freed(r)=>("freed",r),
                AllocationEvent::Enriched(r)=>("enriched",r),AllocationEvent::UnobservedRelease(r)=>("unobserved-release",r)
            };
            serde_json::json!({"action":action,"space":r.key.space.label(),"device":r.key.device,
                "address":r.address,"bytes":r.bytes,"tag":r.key.tag,"scope":r.key.scope})
        }).collect();
        let expert_peak=expert_operation_peak(&operations,mode);
        let (upload,mount,reconciliation)=match replayed {
            Ok(r) => {
                // Only fully reconciled operations can produce typed owner
                // candidates. Unknown native residual or host-cache drift
                // leaves them absent, with all raw observations retained.
                let exact=operations.complete && loaded.is_ok() && r.boundary_reconciled && r.persistent_exact
                    && physical_trace.complete_samples()
                    && operations.untracked_host_envelope_bytes==0;
                let upload=(exact && r.core.host==0 && r.core.pinned>0 && r.core.pinned<=bounds.core_pinned
                    && r.core.device<=bounds.core_device).then_some(r.core);
                let mount=(exact && expert_peak>0 && r.expert.device==0
                    && r.expert.host<=bounds.mount_host && r.expert.pinned<=bounds.mount_pinned
                    && (bounds.mount_host==0 || r.expert.host>0) && r.expert.pinned>0)
                    .then_some((expert_peak,r.expert));
                (upload,mount,serde_json::json!({"tracked_cleanup_verified":true,"boundary_exact":r.boundary_reconciled,
                    "persistent_weights_exact":r.persistent_exact,"phase_reconciliation":r.boundaries,
                    "core_upload_peak":r.core,"expert_mount_peak":r.expert,
                    "tracked_device_peak":r.all_peak_device,"tracked_host_peak":r.all_peak_host}))
            }
            Err(e)=>(None,None,serde_json::json!({"error":format!("{e:#}"),"tracked_cleanup_verified":false})),
        };
        let samples:Vec<_>=checkpoints.iter().map(|c|serde_json::json!({"phase":c.name,"sample":c.sample,"event_position":c.position,"physical_interval_position":c.physical_position})).collect();
        let report=serde_json::json!({"completed_full_loader":operations.complete && loaded.is_ok(),
            "operation_history_incomplete":!operations.complete,
            "load_error":loaded.err().map(|e|format!("{e:#}")),"before":before,"samples":samples,"after":after,
            "observed_untracked_device_delta_after_cleanup_bytes":before.raw_residual(&after,0),
            "pending_code_bytes":null,"physical_transient_peak_bytes":null,
            "host_metadata_unmeasured":operations.untracked_host_envelope_bytes>0,
            "ple_host_backing":ple_host_backing,
            "native_modules_preloaded":library.native_modules_preloaded()?,
            "released_sync_staging_bytes":released_sync,"operations":operations,"expert_operation_peak":expert_peak,
            "allocation_events":events,"physical_intervals":physical_trace,"reconciliation":reconciliation,"upload_candidate":upload,
            "mount_candidate":mount,"no_engine_or_ready":true});
        Ok(FullLoaderObservation{report,upload,mount,last:after})
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_ffi::memory_ledger::{Key, Tag};

    #[test]
    fn qwen4_full_loader_counts_registered_ring_once_as_pinned() -> Result<()> {
        // Pure bookkeeping values, not hardware measurements or receipts.
        let record = |address,space,bytes,owner| AllocationRecord { address,
            key: Key {space,device:if space==Space::Device {0} else {-1},tag:Tag::staging(owner),
                scope:owner,owner:None,tensor:None,format:None},bytes,endpoint:None };
        let allocations=[
            record(1,Space::Host,32,"experts/rtx-push-ring"),
            record(2,Space::Pinned,8,"staging/coordinator-dense"),
            record(3,Space::Host,4,"qwen4moe/mount/source"),
            record(4,Space::Device,16,"staging/device"),
        ];
        let measured=staging(allocations.iter())?;
        assert_eq!((measured.pinned,measured.host,measured.device),(40,4,16));
        assert_eq!(live_totals(allocations.iter(),0)?,(16,44,0));
        Ok(())
    }

    #[test]
    fn qwen4_full_loader_whole_operation_peak_is_measured_not_ring_capacity() {
        let event=|id,owner,begin,active| load_diagnostic::OperationEvent{id,owner,begin,active};
        let operations=load_diagnostic::Operations{complete:true,load_succeeded:true,state_poisoned:false,started_count:3,
            completed_count:3,open_count:0,open_operations:Default::default(),
            peak:2,untracked_host_envelope_bytes:0,denied_requests:Vec::new(),events:vec![
            event(1,"core-direct-mount",true,1),event(2,"embedding-direct-mount",true,2),
            event(2,"embedding-direct-mount",false,1),event(1,"core-direct-mount",false,0),
            event(3,"expert-direct-mount",true,1),event(3,"expert-direct-mount",false,0),
        ]};
        assert_eq!(expert_operation_peak(&operations,MountMode::DirectMount),1);
        assert_eq!(expert_operation_peak(&operations,MountMode::PushGroup),0);
        let incomplete=load_diagnostic::Operations { complete:false,load_succeeded:false,state_poisoned:false,
            started_count:1,completed_count:0,open_count:1,
            open_operations:[(3,"expert-direct-mount")].into_iter().collect(),
            peak:1,untracked_host_envelope_bytes:0,denied_requests:Vec::new(),events:vec![event(3,"expert-direct-mount",true,1)] };
        assert_eq!(expert_operation_peak(&incomplete,MountMode::DirectMount),1);
        assert!(!incomplete.complete);
    }
}
