//! Independent same-process maps and system headroom; neither alone is CUDA attribution.
use anyhow::{ensure, Context, Result};
use cuteafd_core::expert_geometry::{spark_census_deltas, CensusDeviceKind, CensusDeviceWitness, SparkAllocationTerm, SparkProcessSample, SparkRuntimeDetail};
use cuteafd_ffi::{memory_ledger::{self, AllocationRecord, Snapshot, Space}, CuteafdDeviceBuffer, NativeLibrary};
use std::time::Instant;

// One live ledger snapshot for all lanes. Never log addresses or infer identity
// from matching tags or sizes. A null backing leaves that view unqualified.
fn device_view(allocations: &[AllocationRecord], name: &str, view: CuteafdDeviceBuffer) -> serde_json::Value {
    let mut record = serde_json::json!({"name": name, "bytes": view.bytes, "backing": null});
    if view.ptr.is_null() || view.bytes == 0 { return record; }
    let start = view.ptr as usize;
    let Some(end) = start.checked_add(view.bytes) else { return record; };
    let mut candidates: Vec<_> = allocations.iter().enumerate().filter(|(_, a)| {
        matches!(a.key.space, Space::Device | Space::Carveout | Space::Managed)
            && a.key.device == view.device_id && a.address <= start
            && a.address.checked_add(a.bytes).is_some_and(|limit| end <= limit)
    }).map(|(id, a)| serde_json::json!({
        "allocation_id": id, "offset": start - a.address, "backing_bytes": a.bytes,
        "space": a.key.space.label(), "component": a.key.tag.owner,
        "owner": a.key.owner, "scope": a.key.scope,
    })).collect();
    // Nested carveouts can match along with their arena. Preserve all relative
    // extents for inspection without choosing a winner or counting them twice.
    if candidates.len() == 1 {
        record["backing"] = candidates.pop().unwrap();
    } else if !candidates.is_empty() {
        record["backing_candidates"] = serde_json::Value::Array(candidates);
    }
    record
}

pub(super) fn device_views(executions: &[super::backend::Execution<'_, '_>],
    owners: &cuteafd_core::SparkExecutions) -> Option<Vec<serde_json::Value>> {
    let mut allocations = None;
    let mut records = Vec::new();
    for (extent, execution) in owners.owners().zip(executions) {
        use super::backend::Execution;
        let (backend, buffers) = match execution {
            Execution::Full(worker) => ("native", worker.census_views()),
            Execution::Exl3(worker) => ("exl3", worker.census_views()),
            Execution::Fp8(groups) => ("fp8", groups.census_views()),
            _ => continue,
        };
        let live = allocations.get_or_insert_with(memory_ledger::allocations);
        let views: Vec<_> = buffers.into_iter().map(|(name, view)| device_view(live, &name, view)).collect();
        records.push(serde_json::json!({
            "backend": backend, "execution": format!("{:?}", extent.owner), "capacity": extent.capacity,
            "compiled_capacity": extent.compiled, "views": views,
        }));
    }
    (!records.is_empty()).then_some(records)
}

// The coordinator retains the admission sample. Archive the later measurement
// on its owning worker, where the card runner collects PROFILE_DIR after stop.
// Each connection admission can trigger a new record with independent IDs.
pub(super) fn archive_steady(directory: &std::path::Path, host: &str, rank: usize,
    mut record: serde_json::Value, detail: &SparkRuntimeDetail) -> Result<()> {
    use std::io::Write;
    let host = super::super::execution::timing::safe_host(host);
    let path = directory.join(format!("spark-census-{host}-rank{rank}.jsonl"));
    record["host"] = host.into();
    record["runtime_detail"] = serde_json::to_value(detail)?;
    let mut line = serde_json::to_vec(&record)?;
    line.push(b'\n');
    std::fs::OpenOptions::new().create(true).append(true).open(&path)
        .and_then(|mut file| file.write_all(&line))
        .with_context(|| format!("writing Spark census to {}", path.display()))
}

pub(super) struct Census {
    start: Instant,
    samples: Vec<SparkProcessSample>,
    enabled: bool,
    device_kind: Option<CensusDeviceKind>,
}
impl Census {
    pub(super) fn new() -> Self {
        Self { start: Instant::now(), samples: vec![], device_kind: None,
            enabled: std::env::var("CUTEAFD_GRAPH_CENSUS").is_ok_and(|v| v == "1") }
    }
    pub(super) fn enabled(&self) -> bool { self.enabled }
    pub(super) fn identify_device(&mut self, library: &NativeLibrary) -> Result<()> {
        if !self.enabled { return Ok(()); }
        self.device_kind = Some(match library.cuda_device_info(library.cuda_get_device()?)?.integrated {
            0 => CensusDeviceKind::Discrete,
            1 => CensusDeviceKind::Integrated,
            _ => anyhow::bail!("unsupported CUDA integrated-device property"),
        });
        Ok(())
    }

    pub(super) fn sample(&mut self, phase: &str, library: Option<&NativeLibrary>) -> Result<()> {
        if !self.enabled { return Ok(()); }
        let text = std::fs::read_to_string("/proc/self/smaps")
            .context("reading process-attributable Spark census")?;
        let maps = parse_smaps(&text)?;
        let status = std::fs::read_to_string("/proc/self/status")?;
        let peak_rss = optional_kib_field(&status, "VmHWM:")?;
        let cgroup_memory = cuteafd_ffi::cgroup_memory_census()?;
        let meminfo = std::fs::read_to_string("/proc/meminfo")?;
        let available = kib_field(&meminfo, "MemAvailable:")?;
        let system_headroom = cuteafd_ffi::cgroup_memory_headroom(usize::try_from(available)?)? as u64;
        let witness = self.device_kind.map(|kind| match kind {
            CensusDeviceKind::Integrated => CensusDeviceWitness::SystemAvailable,
            CensusDeviceKind::Discrete => CensusDeviceWitness::CudaMappingPss,
        });
        let ledger = cuteafd_ffi::memory_ledger::snapshot();
        let device = library.map(|l| l.cuda_get_device()).transpose()?.unwrap_or(0);
        if phase == "steady_after_first_expert_request" {
            self.samples.retain(|sample| sample.phase != phase);
        }
        self.samples.push(SparkProcessSample { phase: phase.into(), pid: std::process::id(),
            monotonic_ns: self.start.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            rss_bytes: maps.rss, peak_rss_bytes: peak_rss, cgroup_memory,
            pss_bytes: maps.pss, private_bytes: maps.private,
            device_kind: self.device_kind, device_witness: witness,
            cuda_mapping_pss_bytes: maps.cuda_pss, anonymous_pss_bytes: maps.anon_pss,
            file_pss_bytes: maps.file_pss,
            system_available_bytes: available, system_headroom_bytes: system_headroom,
            system_total_bytes: kib_field(&meminfo, "MemTotal:")?,
            allocatable_bytes: library.map(|l| l.cuda_allocatable_memory_info()
                .map(|(free, _)| free as u64)).transpose()?,
            tracked_device_bytes: ledger.total(Space::Device, device) as u64,
            tracked_pinned_bytes: ledger.total(Space::Pinned, -1) as u64,
            raw_cuda_free_bytes: library.and_then(|l| l.cuda_physical_memory_info().ok()).map(|(free, _)| free as u64),
            method: "same_pid_status VmHWM and raw memory-cgroup current/peak/max (lifetime peaks, not isolated attribution); same_pid_smaps (CUDA device mapping PSS, anonymous PSS, file PSS); MemAvailable residency witness; cgroup-bounded headroom constrains host-charged bytes only; GB10 device admission uses MemAvailable; raw CUDA diagnostic only; device witness explicitly selected by integrated/discrete property; host-only maps/system agreement; quiet-host qualification external".into() });
        tracing::info!(target: "cuteafd::spark_memory", record = %serde_json::to_string(self.samples.last().unwrap())?,
            "Spark process census");
        Ok(())
    }
    pub(super) fn detail(&self, before: &Snapshot, after: &Snapshot, device: i32) -> Result<SparkRuntimeDetail> {
        let mut allocations = Vec::new();
        for row in &after.rows {
            if !(((row.key.space == Space::Device || row.key.space == Space::Carveout)
                && row.key.device == device)
                || row.key.space == Space::Pinned) { continue; }
            let old = before.rows.iter().find(|r| r.key == row.key);
            let bytes = row.bytes.saturating_sub(old.map_or(0, |r| r.bytes));
            if bytes == 0 { continue; }
            allocations.push(SparkAllocationTerm { space: row.key.space.label().into(),
                scope: row.key.scope.into(), tensor: row.key.tensor.map(str::to_owned),
                format: row.key.format.map(str::to_owned), bytes: bytes as u64,
                allocations: row.allocations.saturating_sub(old.map_or(0, |r| r.allocations)) as u64,
                method: "native allocation ledger owner delta; payload bytes, excludes driver granularity".into() });
        }
        let verdict = witness_verdict(&self.samples);
        let planned_context_bytes = cuteafd_loader_placement::placement::ArchContext::for_device(
            "sm_121", self.samples.first().map_or(0, |s| s.system_total_bytes)).context_bytes;
        tracing::info!(target: "cuteafd::spark_memory", %verdict, planned_context_bytes,
            "Spark dual-witness census qualification (quiet-host evidence required externally)");
        Ok(SparkRuntimeDetail { load_transient: vec![], allocations, process_samples: self.samples.clone(),
            runtime_sample_method: format!("{verdict}; PostLoad system/cache remainder is measured_residual, not CUDA context/modules calibration"),
            // A process cannot certify that the entire host was quiet. The offline
            // qualified proof constructor also requires that external evidence.
            context_modules_qualified: false, memory_reconciliation: None })
    }
}

fn optional_kib_field(text: &str, key: &str) -> Result<Option<u64>> {
    if text.lines().any(|line| line.starts_with(key)) { kib_field(text, key).map(Some) }
    else { Ok(None) }
}

fn kib_field(text: &str, key: &str) -> Result<u64> {
    let mut values = text.lines().filter_map(|line| line.strip_prefix(key));
    let line = values.next().with_context(|| format!("missing {key}"))?;
    ensure!(values.next().is_none(), "duplicate {key}");
    let mut tokens = line.split_whitespace();
    let number = tokens.next().context("missing memory number")?;
    ensure!(!number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()), "invalid memory number");
    let kib: u64 = number.parse()?;
    ensure!(tokens.next() == Some("kB") && tokens.next().is_none(), "unexpected memory unit");
    kib.checked_mul(1024).context("memory extent overflow")
}

#[derive(Default, Debug, PartialEq, Eq)]
struct Maps {
    rss: u64, pss: u64, private: u64, cuda_pss: u64, anon_pss: u64, file_pss: u64,
    // Subsets of file_pss, never additional charges.
    cublas_pss: u64, cublas_lt_pss: u64, driver_pss: u64, dev_zero_pss: u64,
}

// Sample outside the admission interval. These overlapping process and system
// witnesses are diagnostic only. Retain no addresses, paths or command lines.
pub(super) fn sidecar_memory_bytes() -> String {
    let maps = std::fs::read_to_string("/proc/self/smaps").ok()
        .and_then(|text| parse_smaps(&text).ok());
    let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let mut snapshot = format!("process={maps:?}");
    for field in ["MemAvailable:", "MemFree:", "Cached:", "AnonPages:", "Shmem:",
                  "SReclaimable:", "SUnreclaim:", "PageTables:", "KernelStack:"] {
        match kib_field(&meminfo, field) {
            Ok(bytes) => snapshot.push_str(&format!(" {field}{bytes}")),
            Err(_) => snapshot.push_str(&format!(" {field}unavailable")),
        }
    }
    snapshot
}

fn parse_smaps(text: &str) -> Result<Maps> {
    let mut maps = Maps::default();
    let mut block = String::new();
    let mut header = String::new();
    let mut add = |header: &str, block: &str| -> Result<()> {
        if header.is_empty() { return Ok(()); }
        let rss = kib_field(block, "Rss:")?;
        let pss = kib_field(block, "Pss:")?;
        let private = kib_field(block, "Private_Clean:")?.checked_add(kib_field(block, "Private_Dirty:")?)
            .context("private memory overflow")?;
        let path = header.split_whitespace().skip(5).collect::<Vec<_>>().join(" ");
        let target = if path.starts_with("/dev/nvidia") || path.starts_with("/dev/nvmap") {
            &mut maps.cuda_pss
        } else if path.starts_with('/') { &mut maps.file_pss } else { &mut maps.anon_pss };
        *target = target.checked_add(pss).context("mapping PSS overflow")?;
        if path.starts_with('/') {
            let module = match path.rsplit('/').next().unwrap_or_default() {
                name if name.starts_with("libcublas.so") => Some(&mut maps.cublas_pss),
                name if name.starts_with("libcublasLt.so") => Some(&mut maps.cublas_lt_pss),
                name if name.starts_with("libcuda.so") => Some(&mut maps.driver_pss),
                _ if matches!(path.as_str(), "/dev/zero" | "/dev/zero (deleted)") => Some(&mut maps.dev_zero_pss),
                _ => None,
            };
            if let Some(bytes) = module {
                *bytes = bytes.checked_add(pss).context("module PSS overflow")?;
            }
        }
        maps.rss = maps.rss.checked_add(rss).context("RSS overflow")?;
        maps.pss = maps.pss.checked_add(pss).context("PSS overflow")?;
        maps.private = maps.private.checked_add(private).context("private memory overflow")?;
        Ok(())
    };
    for line in text.lines() {
        let range = line.split_whitespace().next().unwrap_or("");
        let is_header = range.split_once('-').is_some_and(|(a,b)| !a.is_empty() && !b.is_empty()
            && a.bytes().chain(b.bytes()).all(|c| c.is_ascii_hexdigit()));
        if is_header {
            add(&header, &block)?;
            header = line.into(); block.clear();
        } else { block.push_str(line); block.push('\n'); }
    }
    add(&header, &block)?;
    ensure!(!header.is_empty(), "smaps has no mappings");
    Ok(maps)
}

fn witness_verdict(samples: &[SparkProcessSample]) -> String {
    if !samples.iter().any(|sample| sample.phase == "steady_after_first_expert_request") {
        return "pending: endpoint rings and first completed expert request not sampled; unqualified".into();
    }
    match spark_census_deltas(samples) {
        Ok(delta) => format!("witnesses consistent: {:?}; context_bytes={}; module_bytes={}; external quiet-host qualification required",
            delta.witness, delta.context, delta.modules),
        Err(error) => format!("unqualified: {error}; stop"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn census_distinguishes_equal_allocations_and_resolves_subviews() -> Result<()> {
        use crate::shared::memory::{tag, DeviceAllocation, MemoryKind};
        let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let allocate = || DeviceAllocation::new(&library, 4096, tag(MemoryKind::Workspace, "test/exl3-census"));
        let first = allocate()?;
        let second = allocate()?;
        let live = memory_ledger::allocations();
        let a = &device_view(&live, "a", first.buffer)["backing"];
        let b = &device_view(&live, "b", second.buffer)["backing"];
        assert_ne!(a["allocation_id"], b["allocation_id"]);
        let tail = CuteafdDeviceBuffer { ptr: first.buffer.ptr.cast::<u8>().wrapping_add(16).cast(),
            bytes: first.buffer.bytes - 16, ..first.buffer };
        let alias = &device_view(&live, "alias", tail)["backing"];
        assert_eq!(alias["allocation_id"], a["allocation_id"]);
        assert_eq!(alias["offset"], 16);
        assert!(device_view(&live, "bad", CuteafdDeviceBuffer { bytes: tail.bytes + 1, ..tail })["backing"].is_null());
        assert!(device_view(&live, "bad", CuteafdDeviceBuffer { device_id: -1, ..tail })["backing"].is_null());

        let parent = live[a["allocation_id"].as_u64().unwrap() as usize];
        let mut nested = parent;
        nested.key.space = Space::Carveout;
        nested.address += 8;
        nested.bytes -= 8;
        let ledger = [parent, nested];
        let ambiguous = device_view(&ledger, "nested", tail);
        assert!(ambiguous["backing"].is_null());
        let candidates = ambiguous["backing_candidates"].as_array().unwrap();
        assert_eq!(candidates.len(), 2);
        assert_eq!(candidates[0]["offset"], 16);
        assert_eq!(candidates[1]["offset"], 8);
        assert_eq!(candidates[1]["space"], "carveout");
        assert_eq!(candidates[1]["backing_bytes"], nested.bytes);
        let full = device_view(&ledger, "arena", first.buffer);
        assert_eq!(full["backing"]["allocation_id"], candidates[0]["allocation_id"]);
        assert_ne!(candidates[0]["allocation_id"], candidates[1]["allocation_id"]);
        assert!(full.get("backing_candidates").is_none());

        let directory = tempfile::tempdir()?;
        let detail = SparkRuntimeDetail { process_samples: samples(), ..Default::default() };
        for view in [full, ambiguous] {
            archive_steady(directory.path(), "worker", 2, serde_json::json!({"owners": [view]}), &detail)?;
        }
        let text = std::fs::read_to_string(directory.path().join("spark-census-worker-rank2.jsonl"))?;
        let records = text.lines().map(serde_json::from_str::<serde_json::Value>).collect::<Result<Vec<_>, _>>()?;
        assert_eq!(records.len(), 2);
        assert_eq!(records[0]["owners"][0]["backing"]["allocation_id"], 0);
        assert_eq!(records[1]["owners"][0]["backing_candidates"][1]["offset"], 8);
        assert_eq!(records[1]["runtime_detail"]["process_samples"][6]["phase"], "steady_after_first_expert_request");
        assert!(!text.contains(&parent.address.to_string()));
        Ok(())
    }

    #[test]
    fn lifetime_peak_rss_is_optional_but_malformed_samples_fail() {
        assert_eq!(optional_kib_field("Name: worker\nVmHWM: 123 kB\n", "VmHWM:").unwrap(), Some(123 * 1024));
        assert_eq!(optional_kib_field("Name: kernel\n", "VmHWM:").unwrap(), None);
        for text in ["VmHWM: 1 kB\nVmHWM: 2 kB", "VmHWM: nope kB", "VmHWM: 4 MB",
            "VmHWM: -1 kB", "VmHWM: 18446744073709551615 kB"] {
            assert!(optional_kib_field(text, "VmHWM:").is_err(), "{text}");
        }
    }

    fn samples() -> Vec<SparkProcessSample> {
        let phases = ["before_context", "after_context_before_media", "before_expert_modules",
            "after_expert_modules_before_weights", "after_retained_arenas", "serve_owners_before_endpoint_rings",
            "steady_after_first_expert_request"];
        phases.into_iter().enumerate().map(|(i, phase)| {
            let mib = 1 << 20;
            let cuda = [0, 32, 32, 96, 1120, 1120, 1120][i] * mib;
            SparkProcessSample { phase: phase.into(), pid: 42, monotonic_ns: i as u64 + 1,
                rss_bytes: cuda, peak_rss_bytes: Some(cuda), cgroup_memory: vec![], pss_bytes: cuda, private_bytes: 0,
                tracked_device_bytes: if i >= 4 { 1024 * mib } else { 0 }, tracked_pinned_bytes: 0,
                device_kind: Some(CensusDeviceKind::Discrete), device_witness: Some(CensusDeviceWitness::CudaMappingPss),
                cuda_mapping_pss_bytes: cuda, anonymous_pss_bytes: 0, file_pss_bytes: 0,
                system_headroom_bytes: 8192 * mib - cuda,
                system_available_bytes: 8192 * mib - cuda, system_total_bytes: 16384 * mib,
                allocatable_bytes: None, raw_cuda_free_bytes: None, method: "test maps/system".into() }
        }).collect()
    }
    #[test]
    fn witnesses_require_visible_cuda_in_both_isolated_phases() {
        assert!(witness_verdict(&samples()).starts_with("witnesses consistent"));
        for bad in 0..10 {
            let mut s = samples();
            match bad {
                0 => s[1].pid = 43,
                1 => s[2].monotonic_ns = s[1].monotonic_ns,
                2 => s[1].tracked_device_bytes = 1,
                3 => s[3].tracked_pinned_bytes = 1,
                4 => s[6].cuda_mapping_pss_bytes = s[3].cuda_mapping_pss_bytes,
                5 => s[1].cuda_mapping_pss_bytes = 0,
                6 => s[3].system_available_bytes -= 32 << 20,
                7 => s[1].system_total_bytes = 0,
                8 => s.push(s[0].clone()),
                _ => s[4].tracked_device_bytes = 0,
            }
            assert!(witness_verdict(&s).starts_with("unqualified:"), "case {bad}");
        }
    }
    #[test]
    fn integrated_uses_system_control_and_host_only_maps() {
        let mut data = samples();
        for s in &mut data {
            s.device_kind = Some(CensusDeviceKind::Integrated);
            s.device_witness = Some(CensusDeviceWitness::SystemAvailable);
            s.cuda_mapping_pss_bytes = 0;
        }
        let delta = spark_census_deltas(&data).unwrap();
        assert_eq!(delta.context, 32 << 20);
        assert_eq!(delta.modules, 64 << 20);
        assert_eq!(delta.witness, CensusDeviceWitness::SystemAvailable);
        // An already resident code module can have a genuine zero delta.
        data[3].system_available_bytes = data[2].system_available_bytes;
        data[3].system_headroom_bytes = data[2].system_headroom_bytes;
        for i in 4..data.len() {
            data[i].system_available_bytes += 64 << 20;
            data[i].system_headroom_bytes += 64 << 20;
        }
        assert_eq!(spark_census_deltas(&data).unwrap().modules, 0);
        for bad in 0..8 {
            let mut d = data.clone();
            match bad {
                0 => d[0].device_witness = Some(CensusDeviceWitness::CudaMappingPss),
                1 => d[1].device_kind = Some(CensusDeviceKind::Discrete),
                2 => d[0].device_kind = None,
                3 => d[6].system_available_bytes += 100 << 20,
                4 => d[6].system_available_bytes += 100 << 20,
                5 => d[5].anonymous_pss_bytes += 32 << 20,
                6 => d[5].tracked_device_bytes += 1,
                _ => d[0].system_headroom_bytes = d[0].system_available_bytes + 1,
            }
            assert!(spark_census_deltas(&d).is_err(), "case {bad}");
        }
    }
    #[test]
    fn isolated_system_noise_is_symmetric_and_bounded() {
        let mut data = samples();
        for sample in &mut data {
            sample.device_kind = Some(CensusDeviceKind::Integrated);
            sample.device_witness = Some(CensusDeviceWitness::SystemAvailable);
            sample.cuda_mapping_pss_bytes = 0;
        }
        for phase in [3, 5] {
            for noise in [1, 16 << 20, (16 << 20) + 1] {
                let mut noisy = data.clone();
                noisy[phase].system_available_bytes = noisy[phase - 1].system_available_bytes + noise;
                noisy[phase].system_headroom_bytes = noisy[phase - 1].system_headroom_bytes + noise;
                if phase == 3 {
                    let shift = noisy[phase].system_available_bytes - data[phase].system_available_bytes;
                    for later in &mut noisy[4..] {
                        later.system_available_bytes += shift;
                        later.system_headroom_bytes += shift;
                    }
                }
                assert_eq!(spark_census_deltas(&noisy).is_ok(), noise <= 16 << 20,
                    "phase {phase}, negative delta {noise}");
            }
            for cgroup_only in [false, true] {
                let mut noisy = data.clone();
                if cgroup_only {
                    noisy[phase].system_headroom_bytes = noisy[phase].system_available_bytes + 1;
                } else {
                    noisy[phase].system_available_bytes = noisy[phase - 1].system_available_bytes + (16 << 20) + 1;
                }
                assert!(spark_census_deltas(&noisy).is_err());
            }
        }
        // Retained payload control never uses the isolated-phase noise allowance.
        data[6].system_available_bytes = data[3].system_available_bytes + 1;
        data[6].system_headroom_bytes = data[3].system_headroom_bytes + 1;
        assert!(spark_census_deltas(&data).is_err());
    }
    #[test]
    fn unified_steady_control_ignores_reclaimed_cache_and_requires_real_sample() {
        let mut data = samples();
        for sample in &mut data {
            sample.device_kind = Some(CensusDeviceKind::Integrated);
            sample.device_witness = Some(CensusDeviceWitness::SystemAvailable);
            sample.raw_cuda_free_bytes = Some(1);
            sample.cuda_mapping_pss_bytes = 0;
            sample.system_headroom_bytes = 1; // Cache charge is not residency.
        }
        assert!(spark_census_deltas(&data).is_ok());
        // Endpoint rings are retained payload and must appear in both controls.
        data[6].tracked_pinned_bytes += 64 << 20;
        data[6].system_available_bytes -= 64 << 20;
        assert!(spark_census_deltas(&data).is_ok());
        data[6].system_available_bytes -= 64 << 20;
        assert!(spark_census_deltas(&data).is_err());
        data.pop();
        assert!(spark_census_deltas(&data).is_err());
        let source = include_str!("local.rs");
        let gate = source.find("if processed && executed && pending_steady_log").unwrap();
        let tail = &source[gate..];
        assert!(tail.find("cuda_device_synchronize()?").unwrap()
            < tail.find("census.sample(\"steady_after_first_expert_request\"").unwrap());
        // Skip-compute answers before any expert execution and is not counted as executed.
        let serve = &source[source.find("fn request(&mut self").unwrap()..];
        assert!(serve.find("if self.skip_compute").unwrap() < serve.find("Served { executed: request.rows() > 0 }").unwrap());
        assert!(serve[serve.find("if self.skip_compute").unwrap()..].find("Served { executed: false }").unwrap()
            < serve.find("Served { executed: request.rows() > 0 }").unwrap());
    }
    #[test]
    fn process_snapshot_requires_explicit_fields_and_units() {
        let block = "Rss: 12 kB\nPss: 8 kB\nPrivate_Clean: 2 kB\nPrivate_Dirty: 3 kB\n";
        let maps = parse_smaps(&format!("1000-2000 rw-s 00000000 00:00 0 /dev/nvidia0\n{block}")).unwrap();
        assert_eq!((maps.rss, maps.pss, maps.private, maps.cuda_pss), (12288,8192,5120,8192));
        assert!(kib_field("Rss: 12 MB", "Rss:").is_err());
        assert!(kib_field("Rss: 18446744073709551615 kB", "Rss:").is_err());
        assert!(kib_field("Rss: 1 kB\nRss: 2 kB", "Rss:").is_err());
        assert!(parse_smaps("Rss: 1 kB").is_err());
    }
    #[test]
    fn mapping_domains_are_disjoint_and_anonymous_is_not_cuda() {
        let fields = "Rss: 10 kB\nPss: 8 kB\nPrivate_Clean: 0 kB\nPrivate_Dirty: 2 kB\n";
        let maps = parse_smaps(&format!("1000-2000 rw-p 0 00:00 0\n{fields}2000-3000 r-xp 0 00:00 1 /lib/code.so\n{fields}3000-4000 rw-s 0 00:00 0 /dev/nvmap\n{fields}")).unwrap();
        assert_eq!(maps.pss, maps.cuda_pss + maps.anon_pss + maps.file_pss);
        assert_eq!((maps.cuda_pss, maps.anon_pss, maps.file_pss), (8192,8192,8192));
    }
    #[test]
    fn sidecar_mappings_are_subsets_of_file_pss() {
        let mut text = String::new();
        for (index, path) in ["/lib/libcublas.so.13", "/lib/libcublasLt.so.13", "/lib/libcuda.so.1",
                              "/dev/zero (deleted)", "/lib/libcublas.so.13", "/lib/libcudart.so"].iter().enumerate() {
            text.push_str(&format!("1000-2000 rw-s 0 00:00 0 {path}\nRss: 10 kB\nPss: {} kB\nPrivate_Clean: 0 kB\nPrivate_Dirty: 0 kB\n", index + 1));
        }
        let maps = parse_smaps(&text).unwrap();
        assert_eq!((maps.cublas_pss, maps.cublas_lt_pss, maps.driver_pss, maps.dev_zero_pss),
            (6 * 1024, 2 * 1024, 3 * 1024, 4 * 1024));
        assert_eq!(maps.pss, 21 * 1024);
        assert_eq!(maps.pss, maps.file_pss);
    }
    #[test]
    fn retained_scope_details_are_not_context_qualification() {
        let census = Census::new();
        let detail = census.detail(&Snapshot::default(), &Snapshot::default(), 0).unwrap();
        assert!(!detail.context_modules_qualified);
        assert!(detail.runtime_sample_method.contains("measured_residual"));
    }
    #[test]
    fn census_phases_isolate_context_and_retained_modules() {
        let source = include_str!("local.rs");
        let phases = ["census.sample(\"before_native_library\"", "let library = Arc::new(unsafe { NativeLibrary::load",
            "media_probe.mark(\"before_context_bind\"", "census.sample(\"before_context\"", "library.cuda_bind_first_context(library.cuda_get_device()?)?",
            "library.cuda_device_synchronize()?", "media_probe.mark(\"after_context_sync\"",
            "census.sample(\"after_context_before_media\"", "media_probe.read(\"pre_media\"",
            "crate::shared::vision::worker::start_encoders(", "media_probe.mark(\"before_staging_release\"",
            "library.release_sync_h2d_staging()?", "media_probe.mark(\"after_staging_release\"",
            "media_probe.read(\"rendezvous\"",
            "census.sample(\"before_expert_modules\"", "super::modules::WarmModules::load",
            "census.sample(\"after_expert_modules_before_weights\"", "load_weights(&library",
            "census.sample(\"before_retained_arenas\"", "weights.execution(&library",
            "census.sample(\"after_retained_arenas\"", "census.sample(\"serve_owners_before_endpoint_rings\""];
        let mut next = 0;
        for phase in phases {
            next += source[next..].find(phase).unwrap_or_else(|| panic!("missing ordered {phase}")) + phase.len();
        }
    }
}
