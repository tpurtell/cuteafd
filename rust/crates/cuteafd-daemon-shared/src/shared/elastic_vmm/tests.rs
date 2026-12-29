//! Exhaustive CPU & fault-injection unit suite for `elastic_vmm` coordinator, startup fail-closed
//! guards, `SidecarWakeChannel`, `residency_generation` monotonicity, `LaunchGate`/fence bounded
//! timeouts, checked `reconcile.rs` conservation, host mirror admission, and bounded shutdown.

use super::*;
use crate::shared::memory_report::reconcile::{
    self, record_sidecar_owners, sidecar_host_mirrors_snapshot, sidecar_owners_snapshot,
    QualificationExpectation, SidecarOwnerAccounting,
};
use crate::shared::prefix::budget::{
    admit_with_sidecar_mirrors_for_memory, resolve_bytes_with_sidecar_mirrors,
    sidecar_host_mirrors_stats_json, HostMemory, SidecarHostMirror,
};
use cuteafd_core::memory_policy::{DeviceBreakdown, ReserveComponent};
use cuteafd_core::remote_arena::HostCachePlacementMode;
use cuteafd_engine::elastic::{GatePhase, LaunchKind, SlabMap, MIN_SLAB_BYTES};
use cuteafd_engine::prefix::{FamilyLayout, PageOwners, RefPagePool, SlabReclaimer};
use cuteafd_ffi::elastic_vmm::{
    ElasticVmmProbe, MockVmmBackend, SteppedElasticVmmPool, VmmStep,
};
use cuteafd_ffi::CuteafdCudaDeviceInfo;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

fn make_device_info(name: &str, major: i32, minor: i32, integrated: i32) -> CuteafdCudaDeviceInfo {
    let mut info = CuteafdCudaDeviceInfo {
        device_id: 0,
        cuda_available: 1,
        compute_capability_major: major,
        compute_capability_minor: minor,
        integrated,
        can_map_host_memory: 1,
        unified_addressing: 1,
        total_memory_bytes: 96 * GIB,
        ..Default::default()
    };
    let bytes = name.as_bytes();
    for (i, &b) in bytes.iter().take(info.name.len() - 1).enumerate() {
        info.name[i] = b as std::ffi::c_char;
    }
    info
}

fn passing_probe() -> ElasticVmmProbe {
    ElasticVmmProbe {
        device_id: 0,
        vmm_supported: true,
        granularity_min: 2 << 20,
        granularity_recommended: 2 << 20,
        slab_aligned: true,
        prot_read_cu_result: 0,
        prot_read_cu_name: "CUDA_SUCCESS".into(),
        prot_read_supported: true,
        single_range_unmap_supported: true,
    }
}

fn valid_startup_inputs() -> StartupGuardInputs {
    let slab = MIN_SLAB_BYTES; // 16 MiB
    // 8 planes x 32 slabs x 16 MiB = 4 GiB total KV; above 25% floor => 3 GiB lendable >= 2 GiB slot!
    StartupGuardInputs {
        config: ElasticVmmConfig {
            enabled: true,
            ..Default::default()
        },
        proc_version: "Linux version 6.14.0-generic (buildd@lcy02) #1 SMP PREEMPT_DYNAMIC".into(),
        device_info: make_device_info("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 12, 0, 0),
        family: "qwen4".into(),
        page_owners: PageOwners::Uniform,
        host_cache_placement: HostCachePlacementMode::Local,
        spark_rdma_active: false,
        plane_page_bytes: vec![65_536; 8],
        plane_bytes: vec![32 * slab; 8],
        total_pages: (32 * slab) / 65_536,
        reserved_pages: 1,
        probe: passing_probe(),
        largest_sidecar_slot_bytes: 2 * GIB,
        host_memory: HostMemory {
            total: 128 * GIB,
            available: 96 * GIB,
        },
        host_headroom_bytes: 0,
        sidecar_host_mirrors: vec![SidecarHostMirror {
            sidecar_id: "lfm3".into(),
            bytes: 1_792 * MIB,
        }],
    }
}

#[test]
fn startup_fail_closed_guards_enforce_every_compatibility_rule() {
    // Baseline qualified native Linux SM120 RTX PRO 6000 + Qwen4 passes!
    validate_elastic_vmm_startup(&valid_startup_inputs()).unwrap();

    // ELASTIC_VMM=off bypasses every guard cleanly.
    let mut off = valid_startup_inputs();
    off.config.enabled = false;
    off.proc_version = "Linux 5.15.153.1-microsoft-standard-WSL2".into();
    off.family = "mimo_v2".into();
    validate_elastic_vmm_startup(&off).unwrap();

    // 1. Empty / unreadable /proc/version (fail closed) and WSL refusal.
    for empty in ["", "   \n\t "] {
        let mut inp = valid_startup_inputs();
        inp.proc_version = empty.into();
        assert!(
            matches!(
                validate_elastic_vmm_startup(&inp),
                Err(StartupGuardError::UnverifiableHostKernel)
            ),
            "empty /proc/version must fail closed"
        );
    }
    let host_proc_version = read_proc_version().expect("Linux /proc/version must be readable and non-empty");
    assert!(!host_proc_version.trim().is_empty());

    for kernel in [
        "Linux version 5.15.153.1-microsoft-standard-WSL2",
        "Linux version 6.6.36-Microsoft-custom",
        "Linux version 6.6.0-wsl-kernel",
    ] {
        let mut inp = valid_startup_inputs();
        inp.proc_version = kernel.into();
        assert!(
            matches!(
                validate_elastic_vmm_startup(&inp),
                Err(StartupGuardError::WslUnsupported { .. })
            ),
            "WSL kernel must be refused: {kernel}"
        );
    }

    // 2. RTX 5090 refusal, GB10 Spark integrated refusal, and non-PRO-6000 refusal.
    {
        let mut inp = valid_startup_inputs();
        inp.device_info = make_device_info("NVIDIA GeForce RTX 5090", 12, 0, 0);
        assert!(matches!(
            validate_elastic_vmm_startup(&inp),
            Err(StartupGuardError::Rtx5090Refused { .. })
        ));
    }
    {
        let mut inp = valid_startup_inputs();
        inp.device_info = make_device_info("NVIDIA GB10", 12, 1, 1);
        assert!(matches!(
            validate_elastic_vmm_startup(&inp),
            Err(StartupGuardError::IntegratedGpuUnsupported { .. })
        ));
    }
    {
        let mut inp = valid_startup_inputs();
        inp.device_info = make_device_info("NVIDIA H100 80GB HBM3", 9, 0, 0);
        assert!(matches!(
            validate_elastic_vmm_startup(&inp),
            Err(StartupGuardError::UnqualifiedGpu { .. })
        ));
    }

    // 3. Explicit startup family allowlist (`["qwen4"]` ONLY in PR 5a/5b).
    for non_allowlisted in ["mimo_v2", "glm5_flash", "glm5", "hy4_flash", "deepseek_v41", "lfm3"] {
        let mut inp = valid_startup_inputs();
        inp.family = non_allowlisted.into();
        assert!(
            matches!(
                validate_elastic_vmm_startup(&inp),
                Err(StartupGuardError::FamilyNotAllowlisted { .. })
            ),
            "family {non_allowlisted} must be refused by explicit allowlist"
        );
    }

    // 4. Mixed per-layer page_bytes (e.g. GLM5 656 B RoPE vs 528 B NoPE).
    {
        let mut inp = valid_startup_inputs();
        inp.plane_page_bytes = vec![656, 528, 656, 528, 656, 528, 656, 528];
        assert!(matches!(
            validate_elastic_vmm_startup(&inp),
            Err(StartupGuardError::InvalidPlaneGeometry { .. })
        ));
    }

    // 5. TP2 PageOwners::Parity refusal.
    {
        let mut inp = valid_startup_inputs();
        inp.page_owners = PageOwners::Parity;
        assert!(matches!(
            validate_elastic_vmm_startup(&inp),
            Err(StartupGuardError::Tp2ParityUnsupported)
        ));
    }

    // 6. Spark RemoteArena RDMA refusal (both HOST_CACHE_PLACEMENT=spark and active RDMA flag).
    {
        let mut inp = valid_startup_inputs();
        inp.host_cache_placement = HostCachePlacementMode::Spark;
        assert!(matches!(
            validate_elastic_vmm_startup(&inp),
            Err(StartupGuardError::SparkRdmaUnsupported)
        ));
    }
    {
        let mut inp = valid_startup_inputs();
        inp.spark_rdma_active = true;
        assert!(matches!(
            validate_elastic_vmm_startup(&inp),
            Err(StartupGuardError::SparkRdmaUnsupported)
        ));
    }

    // 7. ELASTIC_VMM_SLAB_MIB < 16 and distinct stage/voice timeout errors refused.
    for bad_mib in [0, 2, 4, 8, 12, 24] {
        let mut inp = valid_startup_inputs();
        inp.config.slab_mib = bad_mib;
        assert!(
            matches!(
                validate_elastic_vmm_startup(&inp),
                Err(StartupGuardError::Config(ElasticVmmConfigError::InvalidSlabMib(_)))
            ),
            "slab_mib={bad_mib} must be refused"
        );
    }
    {
        let mut inp = valid_startup_inputs();
        inp.config.stage_timeout_ms = 10;
        let err = validate_elastic_vmm_startup(&inp).unwrap_err();
        assert!(matches!(
            err,
            StartupGuardError::Config(ElasticVmmConfigError::InvalidStageTimeoutMs(10))
        ));
        assert!(err.to_string().contains("SIDECAR_STAGE_TIMEOUT_MS"));
    }
    {
        let mut inp = valid_startup_inputs();
        inp.config.voice_stage_timeout_ms = 10;
        let err = validate_elastic_vmm_startup(&inp).unwrap_err();
        assert!(matches!(
            err,
            StartupGuardError::Config(ElasticVmmConfigError::InvalidVoiceStageTimeoutMs(10))
        ));
        assert!(err.to_string().contains("SIDECAR_VOICE_STAGE_TIMEOUT_MS"));
    }

    // 8. Driver probe failures (VMM unsupported, PROT_READ unsupported, single-range unmap unsupported).
    {
        let mut inp = valid_startup_inputs();
        inp.probe.vmm_supported = false;
        assert!(matches!(
            validate_elastic_vmm_startup(&inp),
            Err(StartupGuardError::DriverProbeFailed { .. })
        ));
    }
    {
        let mut inp = valid_startup_inputs();
        inp.probe.prot_read_supported = false;
        assert!(matches!(
            validate_elastic_vmm_startup(&inp),
            Err(StartupGuardError::DriverProbeFailed { .. })
        ));
    }
    {
        let mut inp = valid_startup_inputs();
        inp.probe.single_range_unmap_supported = false;
        assert!(matches!(
            validate_elastic_vmm_startup(&inp),
            Err(StartupGuardError::DriverProbeFailed { .. })
        ));
    }

    // 9. Insufficient lendable KV (e.g. V4.1 Max 1.66 GiB < 2.0 GiB sidecar slot).
    {
        let mut inp = valid_startup_inputs();
        inp.largest_sidecar_slot_bytes = 4 * GIB;
        assert!(matches!(
            validate_elastic_vmm_startup(&inp),
            Err(StartupGuardError::InsufficientLendableKv { .. })
        ));
    }

    // 10. Insufficient host RAM for pinned sidecar mirrors (~6.15 GiB).
    {
        let mut inp = valid_startup_inputs();
        inp.host_memory = HostMemory {
            total: 16 * GIB,
            available: 5 * GIB,
        };
        inp.sidecar_host_mirrors = vec![
            SidecarHostMirror { sidecar_id: "lfm3".into(), bytes: 1_792 * MIB },
            SidecarHostMirror { sidecar_id: "asr".into(), bytes: 1_925 * MIB },
            SidecarHostMirror { sidecar_id: "tts".into(), bytes: 2_580 * MIB },
        ];
        assert!(matches!(
            validate_elastic_vmm_startup(&inp),
            Err(StartupGuardError::InsufficientHostRamForMirrors { .. })
        ));
    }
}

struct ControllableFence {
    result: BoundedFenceResult,
    calls: Vec<u32>,
}

impl ControllableFence {
    fn ok() -> Self {
        Self {
            result: BoundedFenceResult::Completed,
            calls: Vec::new(),
        }
    }
}

impl SidecarStreamFence for ControllableFence {
    fn fence_sidecar(&mut self, slot_id: u32, _timeout: Duration) -> BoundedFenceResult {
        self.calls.push(slot_id);
        self.result.clone()
    }
}

fn make_coordinator(
    planes: usize,
    slabs_per_plane: usize,
    page_bytes: usize,
    config: ElasticVmmConfig,
) -> (
    ElasticVmmCoordinator<SteppedElasticVmmPool<MockVmmBackend>, ControllableFence>,
    RefPagePool,
) {
    let slab_bytes = MIN_SLAB_BYTES;
    let plane_slabs = vec![slabs_per_plane; planes];
    let backend = MockVmmBackend::new(&plane_slabs, slab_bytes);
    let driver = SteppedElasticVmmPool::new(backend, 0, &plane_slabs, slab_bytes, std::ptr::null_mut())
        .unwrap();
    let total_pages = (slabs_per_plane * slab_bytes) / page_bytes;
    let slab_map = SlabMap::new(
        &vec![page_bytes; planes],
        &vec![slabs_per_plane * slab_bytes; planes],
        slab_bytes,
        total_pages,
        1,
    )
    .unwrap();
    let pool = RefPagePool::with_reserved(total_pages, 64, 1);
    let mut coord = ElasticVmmCoordinator::new(config, driver, slab_map, ControllableFence::ok());
    coord.set_timeouts(Duration::from_millis(25), Duration::from_millis(25));
    (coord, pool)
}

fn lfm3_slot_spec(slot_id: u32, sidecar_id: &str, slabs: usize) -> SidecarSlotSpec {
    let slot_bytes = slabs * MIN_SLAB_BYTES;
    let w = (slot_bytes as u64) / 2;
    let kv = (slot_bytes as u64) / 4;
    let ws = (slot_bytes as u64) / 8;
    // Remaining 1/8th is exact slab_rounding_slack_bytes!
    SidecarSlotSpec {
        slot_id,
        sidecar_id: sidecar_id.into(),
        priority: SidecarPriority::ActiveLlm,
        slot_bytes,
        active_weights_bytes: w,
        active_kv_bytes: kv,
        active_workspace_bytes: ws,
        static_graph_and_const_bytes: 128 * MIB,
        graphs_bytes: 122 * MIB,
        graphs_resident_bytes: Some((122 * MIB, 122 * MIB)),
        graph_namespace: None,
        host_weights_mirror_bytes: 1_792 * MIB,
        pool_tokens: 131_072,
        served_context: 131_072,
    }
}

#[test]
fn waking_to_evicting_and_idle_eviction_bump_residency_generation_and_reject_stale_completions() {
    let cfg = ElasticVmmConfig {
        enabled: true,
        prefix_floor: 0.10,
        min_dwell_ms: 5_000,
        idle_evict_ms: 60_000,
        ..Default::default()
    };
    let (mut coord, mut pool) = make_coordinator(2, 6, 65_536, cfg);
    let gate = coord.register_sidecar(lfm3_slot_spec(1, "lfm3", 2)).unwrap();
    let t0 = Instant::now();

    // 1. Cold -> Waking (gen=1).
    let gen1 = coord.begin_wake(1, &mut pool, t0).unwrap();
    assert_eq!(gen1, 1);
    assert_eq!(coord.residency_generation(1), Some(1));
    assert_eq!(gate.phase(), GatePhase::Waking);

    // Waking H2D chunk / reinit_persistent_state guard succeeds at gen1, inference rejected.
    let chunk_guard = gate.try_enter(gen1, LaunchKind::Waking).unwrap();
    assert!(gate.try_enter(gen1, LaunchKind::Inference).is_err());
    drop(chunk_guard);

    // 2. Urgent primary KV interrupts Waking -> Evicting!
    let evict = coord.evict_sidecar(1, &mut pool, true, t0).unwrap();
    let gen2 = match evict {
        EvictOutcome::Reclaimed { new_generation, .. } => new_generation,
        other => panic!("expected Reclaimed, got {other:?}"),
    };
    assert!(gen2 > gen1, "interrupted Waking -> Evicting MUST bump residency_generation");
    assert_eq!(coord.sidecar_state(1), Some(&SidecarSlotState::Cold));

    // Stale H2D chunk & stale UploadComplete from gen1 MUST be rejected cleanly!
    assert!(gate.try_enter(gen1, LaunchKind::Waking).is_err());
    let disp = coord
        .complete_wake(1, gen1, Ok(()), &mut pool, t0)
        .unwrap();
    assert_eq!(
        disp,
        WakeCompletionDisposition::StaleIgnored {
            expected: gen2,
            got: gen1
        }
    );
    assert_eq!(coord.sidecar_state(1), Some(&SidecarSlotState::Cold));

    // 3. Second wake -> Resident (gen3 > gen2).
    let gen3 = coord.begin_wake(1, &mut pool, t0).unwrap();
    assert!(gen3 > gen2);
    let disp3 = coord
        .complete_wake(1, gen3, Ok(()), &mut pool, t0)
        .unwrap();
    assert_eq!(
        disp3,
        WakeCompletionDisposition::PromotedResident { generation: gen3 }
    );
    assert_eq!(gate.phase(), GatePhase::Resident);
    // Steady-state inference succeeds at gen3; waking H2D rejected!
    let inf = gate.try_enter(gen3, LaunchKind::Inference).unwrap();
    assert!(gate.try_enter(gen3, LaunchKind::Waking).is_err());
    drop(inf);

    // 4. Min-dwell protects non-urgent eviction at t0 + 1s.
    assert_eq!(
        coord
            .evict_sidecar(1, &mut pool, false, t0 + Duration::from_secs(1))
            .unwrap(),
        EvictOutcome::ProtectedByMinDwell
    );

    // 5. Idle/LRU eviction past idle_evict_ms (t0 + 61s) MUST ALSO bump residency_generation!
    let idle_outcomes = coord
        .poll_idle_evicts(&mut pool, t0 + Duration::from_secs(61))
        .unwrap();
    assert_eq!(idle_outcomes.len(), 1);
    let gen4 = match idle_outcomes[0].1 {
        EvictOutcome::Reclaimed { new_generation, .. } => new_generation,
        ref other => panic!("expected Reclaimed on idle evict, got {other:?}"),
    };
    assert!(gen4 > gen3, "idle/LRU eviction MUST bump residency_generation");
    assert!(gate.try_enter(gen3, LaunchKind::Inference).is_err());
    assert_eq!(pool.free(), pool.capacity());
}

#[test]
fn launch_gate_drain_timeout_and_stream_fence_timeout_unmap_nothing_and_quarantine_slabs() {
    let cfg = ElasticVmmConfig {
        enabled: true,
        prefix_floor: 0.10,
        ..Default::default()
    };

    // Case A: LaunchGate drain timeout (wedged active guard during Waking H2D / Inference).
    {
        let (mut coord, mut pool) = make_coordinator(2, 6, 65_536, cfg);
        let cap_before = pool.capacity();
        let gate = coord.register_sidecar(lfm3_slot_spec(1, "lfm3", 2)).unwrap();
        let t0 = Instant::now();
        let gen = coord.begin_wake(1, &mut pool, t0).unwrap();
        let _wedged_guard = gate.try_enter(gen, LaunchKind::Waking).unwrap();
        coord.driver_mut().backend_mut().clear_faults_and_counts();

        let outcome = coord.evict_sidecar(1, &mut pool, true, t0).unwrap();
        assert!(matches!(
            outcome,
            EvictOutcome::FaultedAndQuarantined {
                quarantined_slabs: 2,
                ..
            }
        ));
        // CRITICAL: ZERO VMM unmaps and ZERO stream fences occurred while active > 0!
        assert!(
            coord.driver().backend().trace.is_empty(),
            "drain timeout MUST unmap NOTHING, saw {:?}",
            coord.driver().backend().trace
        );
        assert!(coord.fence_mut().calls.is_empty());
        assert_eq!(gate.phase(), GatePhase::Faulted);
        // Slabs permanently quarantined out of BOTH pool.capacity() AND lent_reclaimable_halves()!
        assert!(pool.capacity() < cap_before);
        assert_eq!(coord.lent_reclaimable_halves(), [0, 0]);
        assert!(coord.quarantined_pages_halves()[0] > 0);
        assert_eq!(pool.capacity() + coord.quarantined_pages_halves()[0], cap_before);
    }

    // Case B: Bounded stream fence timeout (active == 0, but GPU stream wedged).
    {
        let (mut coord, mut pool) = make_coordinator(2, 6, 65_536, cfg);
        let cap_before = pool.capacity();
        let gate = coord.register_sidecar(lfm3_slot_spec(1, "lfm3", 2)).unwrap();
        let t0 = Instant::now();
        let gen = coord.begin_wake(1, &mut pool, t0).unwrap();
        coord.complete_wake(1, gen, Ok(()), &mut pool, t0).unwrap();
        coord.fence_mut().result = BoundedFenceResult::TimedOut;
        coord.driver_mut().backend_mut().clear_faults_and_counts();

        let outcome = coord.evict_sidecar(1, &mut pool, true, t0).unwrap();
        assert!(matches!(
            outcome,
            EvictOutcome::FaultedAndQuarantined {
                quarantined_slabs: 2,
                ..
            }
        ));
        // CRITICAL: ZERO VMM unmaps occurred when bounded stream fence timed out!
        assert!(
            !coord
                .driver()
                .backend()
                .trace
                .iter()
                .any(|(step, _)| *step == VmmStep::UnmapSidecar),
            "fence timeout MUST unmap NOTHING"
        );
        assert_eq!(gate.phase(), GatePhase::Faulted);
        assert_eq!(pool.capacity() + coord.quarantined_pages_halves()[0], cap_before);
        assert_eq!(coord.lent_reclaimable_halves(), [0, 0]);
    }
}

#[test]
fn sidecar_wake_channel_works_both_when_scheduler_is_busy_and_when_idle() {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap();
    let (tx, mut rx) = sidecar_wake_channel();

    // Busy mode: non-blocking try_drain() retrieves wake request, upload completion, and idle tick!
    let wake_rx = tx.request_wake(1).unwrap();
    tx.notify_upload_complete(1, 1, Ok(())).unwrap();
    let tick_now = Instant::now();
    tx.notify_idle_evict_tick(tick_now).unwrap();

    let drained = rx.try_drain();
    assert_eq!(drained.len(), 3);
    match drained.into_iter().next().unwrap() {
        SidecarWakeEvent::WakeRequest { slot_id, reply } => {
            assert_eq!(slot_id, 1);
            reply.send(Ok(42)).unwrap();
        }
        other => panic!("expected WakeRequest, got {other:?}"),
    }
    assert_eq!(rt.block_on(wake_rx).unwrap(), Ok(42));

    // Idle mode: async select wakes immediately when primary scheduler is parked idle!
    let tx_clone = tx.clone();
    let awakened = rt.block_on(async move {
        let producer = tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(10)).await;
            let _ = tx_clone.request_wake(7);
        });
        let ev = tokio::time::timeout(Duration::from_secs(1), rx.recv())
            .await
            .expect("idle scheduler must wake promptly")
            .expect("channel open");
        producer.await.unwrap();
        matches!(ev, SidecarWakeEvent::WakeRequest { slot_id: 7, .. })
    });
    assert!(awakened);
}

#[test]
fn reconcile_checked_sub_conservation_across_cold_waking_resident_quarantined_and_underflow_fail_closed() {
    let _lock = reconcile::test_remote_arena_lock();
    let dev = 91i32; // dedicated synthetic device id for test isolation
    let total = 96_000 * MIB;
    let primary_weights = 40_000 * MIB;
    let primary_kv_slabs = 40_000 * MIB;
    let primary_ws = 1_000 * MIB;
    let primary_graph_reserve = 2_000 * MIB;
    let primary_graph_resident = 1_000 * MIB;
    let padding = 100 * MIB;
    let dummy_zero = 16 * MIB;

    let sidecar_static_total = 128 * MIB; // 122 MiB graph + 6 MiB static workspace constants
    let sidecar_graph_reserve = 122 * MIB;
    let sidecar_graph_resident = 122 * MIB;

    // Exact physical GPU usage stays CONSTANT across Cold <-> Waking <-> Resident <-> Quarantined:
    // primary_non_kv + primary_physical_kv_slabs + dummy_zero (16 MiB) + sidecar static_graph_and_const!
    let physical_used = primary_weights
        + primary_ws
        + primary_graph_resident
        + primary_kv_slabs
        + dummy_zero
        + sidecar_static_total;
    let physical_free = total - physical_used;

    let primary_breakdown = DeviceBreakdown {
        device: "rtx0".into(),
        cap_bytes: total,
        weights_bytes: primary_weights,
        workspace_bytes: primary_ws,
        reserve: vec![
            ReserveComponent {
                name: "graph reserve".into(),
                bytes: primary_graph_reserve,
            },
            ReserveComponent {
                name: "release padding".into(),
                bytes: padding,
            },
        ],
        reserve_overridden: false,
        kv_bytes: primary_kv_slabs,
        other_bytes: 0,
    };
    let inputs = json!({
        "device.rtx0": primary_breakdown,
        "memory_reconciliation_provenance": {
            "devices": [{"device": dev}]
        }
    });
    let expect = QualificationExpectation {
        rtx_ranks: 1,
        spark_ranks: 0,
        media_spark_ranks: BTreeSet::new(),
        sidecar_spark_ranks: BTreeSet::new(),
        expected_spark_sessions: None,
        malformed_provenance: Vec::new(),
        require_first_request: false,
        spark_interval_bound_bytes: None,
        enforce_spark_delta_vs_measured: false,
    };

    // Test ALL 4 lifecycle states: Cold, Waking, Resident, Quarantined!
    let states = [
        ("Cold", 0, 0, 0, 0, 0, primary_kv_slabs),
        ("Waking", 1_745 * MIB, 792 * MIB, 180 * MIB, 19 * MIB, 0, primary_kv_slabs - 2_736 * MIB),
        ("Resident", 1_745 * MIB, 792 * MIB, 180 * MIB, 19 * MIB, 0, primary_kv_slabs - 2_736 * MIB),
        ("Quarantined", 0, 0, 0, 0, 2_736 * MIB, primary_kv_slabs - 2_736 * MIB),
    ];

    for (label, bw, bkv, bws, slack, quar, expected_active_kv) in states {
        let guard = record_sidecar_owners(SidecarOwnerAccounting {
            sidecar: "lfm3-elastic-test".into(),
            device: dev,
            graphs_bytes: sidecar_graph_reserve,
            graphs_resident_bytes: Some((sidecar_graph_resident, sidecar_graph_resident)),
            other_bytes: 0,
            pool_tokens: 131_072,
            served_context: 131_072,
            elastic_vmm: true,
            borrowed_weights_bytes: bw,
            borrowed_kv_bytes: bkv,
            borrowed_workspace_bytes: bws,
            slab_rounding_slack_bytes: slack,
            quarantined_slab_bytes: quar,
            static_graph_and_const_bytes: sidecar_static_total,
            dummy_zero_slab_bytes: dummy_zero,
            host_weights_mirror_bytes: 1_792 * MIB,
            ..Default::default()
        })
        .unwrap();

        let mut snapshot = json!({
            "schema_version": 1,
            "ready": null,
            "first_request": null,
            "qualification": null
        });
        let _ = reconcile::capture_and_qualify_with(
            &mut snapshot,
            "ready",
            &inputs,
            &BTreeMap::new(),
            &|d| Ok((d == dev).then_some((physical_free as usize, total as usize, 0))),
            &|d, _| (d == dev).then_some((primary_graph_resident, primary_graph_resident)),
        );
        let report = reconcile::qualify_snapshot(&snapshot, &expect).unwrap();
        assert!(
            report.passed,
            "state={label} must pass qualification with 0 drift: {:?}",
            report.violations
        );
        let row = &snapshot["ready"]["devices"][0];
        assert_eq!(row["delta_vs_measured"].as_i64(), Some(0), "state={label}");
        assert_eq!(row["owners"]["other_bytes"].as_u64(), Some(0), "state={label}");
        assert_eq!(
            row["elastic_vmm_conservation"]["conserved"].as_bool(),
            Some(true),
            "state={label}"
        );
        assert_eq!(
            row["elastic_vmm_conservation"]["primary_active_kv_bytes"].as_u64(),
            Some(expected_active_kv),
            "state={label}"
        );
        // Host mirror snapshot reports sidecar/<id>/host-weights in Space::Pinned.
        let host_mirrors = sidecar_host_mirrors_snapshot();
        assert_eq!(host_mirrors["total_bytes"].as_u64(), Some(1_792 * MIB));
        let sc_snap = sidecar_owners_snapshot("lfm3-elastic-test");
        assert_eq!(sc_snap["host_weights_mirror_bytes"].as_u64(), Some(1_792 * MIB));
        drop(guard);
    }

    // Negative test: Underflow (`sum_borrowed_all > primary_physical_kv_slabs`) MUST NOT saturate
    // to 0 — MUST fail qualification loudly!
    let bad_guard = record_sidecar_owners(SidecarOwnerAccounting {
        sidecar: "lfm3-underflow".into(),
        device: dev,
        elastic_vmm: true,
        borrowed_weights_bytes: primary_kv_slabs + 16 * MIB,
        static_graph_and_const_bytes: sidecar_static_total,
        graphs_bytes: sidecar_graph_reserve,
        graphs_resident_bytes: Some((sidecar_graph_resident, sidecar_graph_resident)),
        dummy_zero_slab_bytes: dummy_zero,
        ..Default::default()
    })
    .unwrap();
    let mut bad_snapshot = json!({
        "schema_version": 1,
        "ready": null,
        "first_request": null,
        "qualification": null
    });
    let _ = reconcile::capture_and_qualify_with(
        &mut bad_snapshot,
        "ready",
        &inputs,
        &BTreeMap::new(),
        &|d| Ok((d == dev).then_some((physical_free as usize, total as usize, 0))),
        &|d, _| (d == dev).then_some((primary_graph_resident, primary_graph_resident)),
    );
    let bad_report = reconcile::qualify_snapshot(&bad_snapshot, &expect).unwrap_err();
    assert!(
        bad_report
            .to_string()
            .contains("conservation underflow"),
        "expected loud checked_sub underflow failure, got: {bad_report}"
    );
    assert_eq!(
        bad_snapshot["ready"]["devices"][0]["elastic_vmm_conservation"]["conserved"],
        json!(false)
    );
    drop(bad_guard);
}

#[test]
fn host_mirror_budget_admits_pinned_sidecar_weights_before_primary_prefix_cache() {
    let layout = FamilyLayout {
        open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
        page_rows: 256,
        pages: 4096,
        page_bytes: 1_048_576,
        mark_bytes: 0,
        draft_bytes: 0,
        rule: cuteafd_core::prefix::ReuseRule::EXACT,
        mark_store: Default::default(),
        page_owners: PageOwners::Uniform,
        draft_page_bytes: 0,
    };
    let mirrors = vec![
        SidecarHostMirror { sidecar_id: "lfm3".into(), bytes: 1_792 * MIB },
        SidecarHostMirror { sidecar_id: "qwen3-asr".into(), bytes: 1_925 * MIB },
        SidecarHostMirror { sidecar_id: "qwen3-tts".into(), bytes: 2_580 * MIB },
    ];
    let total_mirrors = (1_792 + 1_925 + 2_580) * MIB; // ~6.15 GiB
    let memory = HostMemory {
        total: 64 * GIB,
        available: 48 * GIB,
    };
    let (prefix_bytes, admitted_mirrors) = resolve_bytes_with_sidecar_mirrors(
        layout,
        None,
        8,
        65_536,
        256 * MIB,
        memory,
        &mirrors,
        0,
    )
    .unwrap();
    assert_eq!(admitted_mirrors, total_mirrors);
    assert!(prefix_bytes > 0);

    // Admit together in HostLayout and verify named `sidecar/<id>/host-weights` entries!
    let host_layout = admit_with_sidecar_mirrors_for_memory(
        memory,
        vec![],
        prefix_bytes,
        &mirrors,
        0,
        0,
    )
    .unwrap();
    assert_eq!(host_layout.shortfall_bytes, 0);
    for m in &mirrors {
        let item = host_layout
            .items
            .iter()
            .find(|item| item.group == m.owner())
            .expect("sidecar host mirror must be explicitly admitted by name");
        assert_eq!(item.bytes, m.bytes);
    }
    let stats = sidecar_host_mirrors_stats_json(&mirrors);
    assert_eq!(stats["total_bytes"].as_u64(), Some(total_mirrors));
    assert_eq!(stats["owners"].as_array().unwrap().len(), 3);

    // Insufficient host RAM fails closed BEFORE sizing prefix cache!
    let tight = HostMemory {
        total: 16 * GIB,
        available: 5 * GIB,
    };
    assert!(resolve_bytes_with_sidecar_mirrors(
        layout,
        None,
        8,
        65_536,
        256 * MIB,
        tight,
        &mirrors,
        0,
    )
    .is_err());
}

#[test]
fn deterministic_bounded_shutdown_reclaims_clean_sidecars_and_never_hangs_on_wedged_thread() {
    let cfg = ElasticVmmConfig {
        enabled: true,
        prefix_floor: 0.10,
        ..Default::default()
    };

    // 1. Clean shutdown: 2 resident sidecar threads stop, join, fence, reclaim, destroy pool!
    {
        let (mut coord, mut pool) = make_coordinator(2, 6, 65_536, cfg);
        let gate1 = coord.register_sidecar(lfm3_slot_spec(1, "lfm3", 2)).unwrap();
        let gate2 = coord.register_sidecar(lfm3_slot_spec(2, "asr", 2)).unwrap();
        let t0 = Instant::now();
        let g1 = coord.begin_wake(1, &mut pool, t0).unwrap();
        coord.complete_wake(1, g1, Ok(()), &mut pool, t0).unwrap();
        let g2 = coord.begin_wake(2, &mut pool, t0).unwrap();
        coord.complete_wake(2, g2, Ok(()), &mut pool, t0).unwrap();

        let make_clean_worker = |slot_id: u32, gate: Arc<cuteafd_engine::elastic::LaunchGate>| {
            let stop = Arc::new(AtomicBool::new(false));
            let stop_tx = Arc::clone(&stop);
            BoundedSidecarThread::spawn(
                slot_id,
                move || stop_tx.store(true, Ordering::SeqCst),
                move || {
                    while !stop.load(Ordering::SeqCst) {
                        if let Ok(_g) = gate.try_enter(1, LaunchKind::Inference) {
                            std::thread::sleep(Duration::from_millis(2));
                        } else {
                            std::thread::sleep(Duration::from_millis(2));
                        }
                    }
                },
            )
        };
        let destroy_calls = Arc::clone(&coord.driver().backend().destroy_calls);
        let abandoned_flag = Arc::clone(&coord.driver().backend().abandoned_flag);
        let workers = vec![make_clean_worker(1, gate1), make_clean_worker(2, gate2)];
        let report = deterministic_bounded_shutdown(
            &mut coord,
            &mut pool,
            workers,
            Duration::from_millis(100),
            Duration::from_millis(500),
            || Ok(()),
        );
        assert_eq!(report.joined_sidecars, vec![1, 2]);
        assert!(report.unjoined_sidecars.is_empty());
        assert_eq!(report.reclaimed_sidecars, vec![1, 2]);
        assert_eq!(report.quarantined_slabs, 0);
        assert!(report.pool_destroyed);
        assert!(!report.primary_fail_stopped);
        assert!(coord.driver().backend().destroyed);
        assert!(!coord.driver().is_abandoned());
        assert_eq!(pool.free(), pool.capacity());
        drop(coord);
        assert_eq!(
            destroy_calls.load(Ordering::SeqCst),
            1,
            "clean shutdown must destroy pool exactly once (and not double-destroy on drop)"
        );
        assert!(!abandoned_flag.load(Ordering::SeqCst));
    }

    // 2. Deliberately wedged sidecar thread: shutdown MUST complete within bounded timeout,
    // NEVER hang, reclaim the healthy sidecar, quarantine the wedged sidecar's slabs without
    // unmapping its sidecar_va live, and NOT destroy the pool underneath the wedged thread!
    {
        let (mut coord, mut pool) = make_coordinator(2, 6, 65_536, cfg);
        let cap_before = pool.capacity();
        let gate_healthy = coord.register_sidecar(lfm3_slot_spec(1, "lfm3", 2)).unwrap();
        let gate_wedged = coord.register_sidecar(lfm3_slot_spec(2, "wedged", 2)).unwrap();
        let t0 = Instant::now();
        let g1 = coord.begin_wake(1, &mut pool, t0).unwrap();
        coord.complete_wake(1, g1, Ok(()), &mut pool, t0).unwrap();
        let g2 = coord.begin_wake(2, &mut pool, t0).unwrap();
        coord.complete_wake(2, g2, Ok(()), &mut pool, t0).unwrap();

        let stop_healthy = Arc::new(AtomicBool::new(false));
        let sh_tx = Arc::clone(&stop_healthy);
        let healthy_worker = BoundedSidecarThread::spawn(
            1,
            move || sh_tx.store(true, Ordering::SeqCst),
            move || {
                while !stop_healthy.load(Ordering::SeqCst) {
                    let _ = gate_healthy.try_enter(g1, LaunchKind::Inference);
                    std::thread::sleep(Duration::from_millis(2));
                }
            },
        );

        // Wedged worker holds a LaunchGuard and ignores stop until the test releases `unwedge`
        // AFTER shutdown has already returned cleanly!
        let unwedge = Arc::new((Mutex::new(false), Condvar::new()));
        let unwedge_worker = Arc::clone(&unwedge);
        let wedged_started = Arc::new(AtomicBool::new(false));
        let ws_clone = Arc::clone(&wedged_started);
        let wedged_worker = BoundedSidecarThread::spawn(
            2,
            || { /* deliberately ignores stop signal! */ },
            move || {
                let _held_guard = gate_wedged.try_enter(g2, LaunchKind::Inference).unwrap();
                ws_clone.store(true, Ordering::SeqCst);
                let (mu, cv) = &*unwedge_worker;
                let mut done = mu.lock().unwrap();
                while !*done {
                    done = cv.wait(done).unwrap();
                }
            },
        );
        while !wedged_started.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }

        let destroy_calls = Arc::clone(&coord.driver().backend().destroy_calls);
        let abandoned_flag = Arc::clone(&coord.driver().backend().abandoned_flag);
        let report = deterministic_bounded_shutdown(
            &mut coord,
            &mut pool,
            vec![healthy_worker, wedged_worker],
            Duration::from_millis(30),
            Duration::from_millis(60),
            || Ok(()),
        );
        assert!(
            report.elapsed < Duration::from_secs(1),
            "bounded shutdown MUST NOT hang on wedged sidecar thread (took {:?})",
            report.elapsed
        );
        assert_eq!(report.joined_sidecars, vec![1]);
        assert_eq!(report.unjoined_sidecars, vec![2]);
        assert_eq!(report.reclaimed_sidecars, vec![1]);
        assert_eq!(report.quarantined_slabs, 2);
        assert!(
            !report.pool_destroyed,
            "must NOT destroy ElasticVmmPool underneath an unjoined live thread"
        );
        assert!(!report.primary_fail_stopped);
        assert!(coord.driver().is_abandoned());
        assert!(pool.capacity() < cap_before);

        // Dropping the coordinator after skipped destroy MUST STILL never invoke destroy_pool()!
        drop(coord);
        assert_eq!(
            destroy_calls.load(Ordering::SeqCst),
            0,
            "dropping coordinator after unjoined-thread shutdown must NOT invoke destroy_pool()"
        );
        assert!(abandoned_flag.load(Ordering::SeqCst));

        // Clean up the background test thread so the test process exits tidily.
        let (mu, cv) = &*unwedge;
        *mu.lock().unwrap() = true;
        cv.notify_all();
    }
}

#[test]
fn end_to_end_coordinator_prefix_cache_priority_reclaim_multi_sidecar_conservation_and_fail_stop() {
    use cuteafd_engine::prefix::{
        BoxError, MarkSlot, MarkStore, PrefixCache, PrefixConfig, PrefixError, PrefixFamily,
        ReuseRule, TailCopy,
    };
    use cuteafd_hostcache::copy::{DeviceRange, StubCopyEngine};
    use std::cell::RefCell;
    use std::rc::Rc;

    struct DummyFamily {
        pages: usize,
    }
    struct DummyPlacement {
        pages: Vec<u32>,
    }
    impl PrefixFamily for DummyFamily {
        type Placement = DummyPlacement;
        fn layout(&self) -> FamilyLayout {
            FamilyLayout {
                open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
                page_rows: 64,
                pages: self.pages,
                page_bytes: 65_536,
                mark_bytes: 0,
                draft_bytes: 0,
                rule: ReuseRule::EXACT,
                mark_store: MarkStore::Arena,
                page_owners: PageOwners::Uniform,
                draft_page_bytes: 0,
            }
        }
        fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
            cuteafd_engine::prefix::FamilyKvTierSpec::test_only("test_elastic_vmm", 64, false, false, false)
        }
        fn pages<'p>(&self, placement: &'p Self::Placement) -> &'p [u32] {
            &placement.pages
        }
        fn commit_point(&self, _: &Self::Placement) -> usize {
            0
        }
        fn capture(&self, _: MarkSlot, _: &Self::Placement, _: usize) -> Result<(), BoxError> {
            Ok(())
        }
        fn restore(&self, _: Option<MarkSlot>, _: &mut Self::Placement, _: usize) -> Result<(), BoxError> {
            Ok(())
        }
        fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> {
            Ok(())
        }
        fn drain(&self) -> Result<(), BoxError> {
            Ok(())
        }
        fn page_segments(&self, _: u32) -> Vec<DeviceRange> {
            Vec::new()
        }
        fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> {
            Vec::new()
        }
    }

    let cfg = ElasticVmmConfig {
        enabled: true,
        prefix_floor: 0.05,
        min_dwell_ms: 5_000,
        ..Default::default()
    };
    // 4 planes x 3 slabs x 16 MiB = 192 MiB total KV; 768 pages total (256 pages/slab group).
    let (coord, _unused_pool) = make_coordinator(4, 3, 65_536, cfg);
    let coord = Rc::new(RefCell::new(coord));
    let mut llm_spec = lfm3_slot_spec(1, "lfm3-e2e", 2);
    llm_spec.priority = SidecarPriority::ActiveLlm;
    let mut voice_spec = lfm3_slot_spec(2, "asr-e2e", 2);
    voice_spec.priority = SidecarPriority::VoiceRealtime;
    coord.borrow_mut().register_sidecar(llm_spec).unwrap();
    coord.borrow_mut().register_sidecar(voice_spec).unwrap();

    let family = DummyFamily { pages: 768 };
    let mut cache: PrefixCache<StubCopyEngine> = PrefixCache::new(
        family.layout(),
        PrefixConfig {
            entries: 4,
            mark_slots: 0,
            keep_logits: false,
            min_tokens: 64,
        },
        None,
    )
    .unwrap();
    cache.set_reclaimer(Some(Box::new(Rc::clone(&coord))));

    // Wake BOTH helpers — they share slab group 2 (2 slabs each = all 4 planes of group 2)!
    let t0 = Instant::now();
    cache.with_pool_and_reclaimer(|pool, _| {
        let mut c = coord.borrow_mut();
        let g1 = c.begin_wake(1, pool, t0).unwrap();
        c.complete_wake(1, g1, Ok(()), pool, t0).unwrap();
        c.set_active_requests(1, 1, t0).unwrap();
        let g2 = c.begin_wake(2, pool, t0).unwrap();
        c.complete_wake(2, g2, Ok(()), pool, t0).unwrap();
        c.set_active_requests(2, 1, t0).unwrap();
        // Poison both sidecars' mapped slabs with 0xFF!
        c.driver_mut().backend_mut().write_sidecar_payload(1, 0xFF).unwrap();
        c.driver_mut().backend_mut().write_sidecar_payload(2, 0xFF).unwrap();
    });
    assert_eq!(cache.pool().withheld_halves(), [256, 0]);
    assert_eq!(cache.target_room().total(), 768);

    // Check multi-sidecar checked conservation on reconcile with BOTH sidecars resident simultaneously!
    {
        let _lock = reconcile::test_remote_arena_lock();
        let mut a1 = coord.borrow().sidecar_accounting(1).unwrap();
        let mut a2 = coord.borrow().sidecar_accounting(2).unwrap();
        a1.device = 92;
        a2.device = 92;
        let _g1 = record_sidecar_owners(a1).unwrap();
        let _g2 = record_sidecar_owners(a2).unwrap();

        let total = 16 * GIB;
        let primary_kv_slabs = coord.borrow().slab_map().total_physical_kv_bytes(); // 192 MiB
        let dummy = MIN_SLAB_BYTES as u64; // 16 MiB deduplicated ONCE across both sidecars!
        let static_both = 2 * 128 * MIB;
        let used = primary_kv_slabs + dummy + static_both;
        let inputs = json!({
            "device.rtx0": DeviceBreakdown {
                device: "rtx0".into(),
                cap_bytes: total,
                weights_bytes: 0,
                workspace_bytes: 0,
                reserve: vec![ReserveComponent { name: "release padding".into(), bytes: 100 * MIB }],
                reserve_overridden: false,
                kv_bytes: primary_kv_slabs,
                other_bytes: 0,
            },
            "memory_reconciliation_provenance": { "devices": [{"device": 92}] }
        });
        let mut snap = json!({"schema_version": 1, "ready": null, "first_request": null, "qualification": null});
        let _ = reconcile::capture_and_qualify_with(
            &mut snap,
            "ready",
            &inputs,
            &BTreeMap::new(),
            &|d| Ok((d == 92).then_some(((total - used) as usize, total as usize, 0))),
            &|_, _| None,
        );
        let row = &snap["ready"]["devices"][0];
        assert_eq!(row["delta_vs_measured"].as_i64(), Some(0));
        assert_eq!(row["elastic_vmm_conservation"]["conserved"], json!(true));
        assert_eq!(row["elastic_vmm_conservation"]["dummy_zero_slab_bytes"].as_u64(), Some(dummy));
        assert_eq!(
            row["elastic_vmm_conservation"]["primary_active_kv_bytes"].as_u64(),
            Some(primary_kv_slabs - 4 * (MIN_SLAB_BYTES as u64))
        );
    }

    // Urgent PrefixCache allocation needing all 768 pages preempts ActiveLlm (slot 1) FIRST,
    // then VoiceRealtime (slot 2) to free group 2, zero-scrubbing all 0xFF poison before return!
    let admitted = cache
        .admit_cold(&family, 768 * 64, 768 * 64, |pages| DummyPlacement { pages })
        .unwrap();
    assert_eq!(admitted.placement.pages.len(), 768);
    assert_eq!(coord.borrow().sidecar_state(1), Some(&SidecarSlotState::Cold));
    assert_eq!(coord.borrow().sidecar_state(2), Some(&SidecarSlotState::Cold));
    for plane in 0..4u32 {
        let slab = cuteafd_ffi::elastic_vmm::SlabId { plane, slab: 2 };
        assert_eq!(
            coord.borrow().driver().backend().read_kv_va(slab).unwrap(),
            [0u8; 64],
            "reclaimed slab must be zero-scrubbed before PrefixCache allocation"
        );
    }
    cache.release(&family, &admitted.placement.pages).unwrap();

    // Finally prove fatal VA-hole fail-stop propagates cleanly through PrefixCache::make_room_for!
    cache.with_pool_and_reclaimer(|pool, _| {
        let mut c = coord.borrow_mut();
        let g1 = c.begin_wake(1, pool, t0).unwrap();
        c.complete_wake(1, g1, Ok(()), pool, t0).unwrap();
        c.driver_mut().backend_mut().clear_faults_and_counts();
        c.driver_mut().backend_mut().inject_fault(VmmStep::ZeroScrubSync, 1);
        c.driver_mut().backend_mut().inject_fault(VmmStep::MapDummy, 1);
    });
    let err = cache
        .admit_cold(&family, 768 * 64, 768 * 64, |pages| DummyPlacement { pages })
        .err()
        .expect("fatal VA hole during reclaim must fail-stop");
    assert!(
        matches!(err, PrefixError::ElasticVmmFailStop(_)),
        "expected PrefixError::ElasticVmmFailStop, got {err:?}"
    );
    assert!(coord.borrow().is_primary_fail_stopped());
}

#[test]
fn retryable_lend_failure_leaves_slot_cold_and_subsequent_wake_succeeds() {
    let cfg = ElasticVmmConfig {
        enabled: true,
        prefix_floor: 0.10,
        ..Default::default()
    };
    let (mut coord, mut pool) = make_coordinator(2, 6, 65_536, cfg);
    let cap_before = pool.capacity();
    let gate = coord.register_sidecar(lfm3_slot_spec(1, "lfm3", 2)).unwrap();
    let t0 = Instant::now();

    // 1. Pre-op FenceFailed and clean mid-lend rollback (MapSidecar nth=2) both quarantine 0 slabs
    // and leave the driver slot unfaulted -> slot MUST stay Cold with gate unfaulted!
    for (step, nth) in [(VmmStep::Fence, 1), (VmmStep::MapSidecar, 2)] {
        coord.driver_mut().backend_mut().clear_faults_and_counts();
        coord.driver_mut().backend_mut().inject_fault(step, nth);
        let err = coord.begin_wake(1, &mut pool, t0).unwrap_err();
        assert!(
            matches!(
                err,
                CoordinatorError::Wake(SidecarWakeError::TransientLendFailed { slot_id: 1, .. })
            ),
            "step={step:?} should return retryable TransientLendFailed, got {err:?}"
        );
        assert_eq!(coord.sidecar_state(1), Some(&SidecarSlotState::Cold));
        assert_eq!(gate.phase(), GatePhase::Closed);
        assert_eq!(pool.capacity(), cap_before);
        assert_eq!(coord.quarantined_pages_halves(), [0, 0]);
    }

    // 2. Subsequent wake without faults succeeds cleanly!
    coord.driver_mut().backend_mut().clear_faults_and_counts();
    let gen = coord.begin_wake(1, &mut pool, t0).unwrap();
    let disp = coord.complete_wake(1, gen, Ok(()), &mut pool, t0).unwrap();
    assert_eq!(
        disp,
        WakeCompletionDisposition::PromotedResident { generation: gen }
    );
    assert_eq!(gate.phase(), GatePhase::Resident);
    coord.evict_sidecar(1, &mut pool, true, t0).unwrap();
    assert_eq!(coord.sidecar_state(1), Some(&SidecarSlotState::Cold));

    // 3. Rollback failure that faults the driver slot & quarantines slabs (UnmapSidecar failure
    // during AccessSidecar rollback) MUST permanently fault the slot and gate!
    coord.driver_mut().backend_mut().clear_faults_and_counts();
    coord
        .driver_mut()
        .backend_mut()
        .inject_fault(VmmStep::AccessSidecar, 1);
    coord
        .driver_mut()
        .backend_mut()
        .inject_fault(VmmStep::UnmapSidecar, 1);
    let err = coord.begin_wake(1, &mut pool, t0).unwrap_err();
    assert!(
        matches!(
            err,
            CoordinatorError::Wake(SidecarWakeError::Faulted { slot_id: 1, .. })
        ),
        "rollback unmap failure must permanently fault slot, got {err:?}"
    );
    assert!(matches!(
        coord.sidecar_state(1),
        Some(SidecarSlotState::Faulted { .. })
    ));
    assert_eq!(gate.phase(), GatePhase::Faulted);
    assert!(pool.capacity() < cap_before);
    assert!(coord.quarantined_pages_halves()[0] > 0);
}

#[test]
fn active_requests_set_during_waking_survive_promotion_and_prevent_idle_eviction() {
    let cfg = ElasticVmmConfig {
        enabled: true,
        prefix_floor: 0.10,
        min_dwell_ms: 500,
        idle_evict_ms: 1_000,
        ..Default::default()
    };
    let (mut coord, mut pool) = make_coordinator(2, 6, 65_536, cfg);
    coord.register_sidecar(lfm3_slot_spec(1, "lfm3", 2)).unwrap();
    let t0 = Instant::now();

    let gen = coord.begin_wake(1, &mut pool, t0).unwrap();
    // Queue 2 active requests while the sidecar is still Waking.
    coord.set_active_requests(1, 2, t0).unwrap();
    coord.complete_wake(1, gen, Ok(()), &mut pool, t0).unwrap();

    match coord.sidecar_state(1) {
        Some(SidecarSlotState::Resident {
            active_requests, ..
        }) => assert_eq!(*active_requests, 2),
        other => panic!("expected Resident with active_requests=2, got {other:?}"),
    }

    // Must NOT be evicted as idle even past idle_evict_ms or by reclaim_idle_for!
    let t_later = t0 + Duration::from_secs(5);
    assert!(coord.poll_idle_evicts(&mut pool, t_later).unwrap().is_empty());
    let need = cuteafd_engine::prefix::Need([pool.capacity(), 0]);
    assert_eq!(coord.reclaim_idle_for(&mut pool, need).unwrap(), 0);
    assert!(matches!(
        coord.sidecar_state(1),
        Some(SidecarSlotState::Resident { .. })
    ));

    // Once active_requests drops to 0, repeated quiescent polls (`set_active_requests(1, 0, t_poll)`)
    // MUST NOT reset `last_active_at`, so idle eviction fires once `idle_evict_ms` elapses.
    coord.set_active_requests(1, 0, t_later).unwrap();
    for step_ms in [250u64, 500, 750] {
        let t_poll = t_later + Duration::from_millis(step_ms);
        coord.set_active_requests(1, 0, t_poll).unwrap();
        assert!(
            coord.poll_idle_evicts(&mut pool, t_poll).unwrap().is_empty(),
            "should not evict before idle_evict_ms at +{step_ms}ms"
        );
    }
    let t_evict = t_later + Duration::from_millis(1_100);
    coord.set_active_requests(1, 0, t_evict).unwrap();
    let outcomes = coord.poll_idle_evicts(&mut pool, t_evict).unwrap();
    assert_eq!(outcomes.len(), 1);
    assert_eq!(coord.sidecar_state(1), Some(&SidecarSlotState::Cold));
}

#[test]
fn reconcile_mixed_static_and_elastic_sidecars_preserves_static_kv_and_conserves_exact_bytes() {
    let _lock = reconcile::test_remote_arena_lock();
    let dev = 93i32;
    let total = 96_000 * MIB;
    let primary_weights = 40_000 * MIB;
    let primary_kv_slabs = 30_000 * MIB;
    let primary_ws = 1_000 * MIB;
    let primary_graph_reserve = 2_000 * MIB;
    let primary_graph_resident = 1_000 * MIB;
    let padding = 100 * MIB;
    let dummy_zero = 16 * MIB;

    // Track 1 static LFM3 sidecar sharing the device alongside an elastic VMM sidecar!
    let static_weights = 1_745 * MIB;
    let static_kv = 792 * MIB;
    let static_ws = 180 * MIB;
    let static_graph_reserve = 256 * MIB;
    let static_graph_resident = 122 * MIB;

    let elastic_static_total = 128 * MIB;
    let elastic_graph_reserve = 122 * MIB;
    let elastic_graph_resident = 122 * MIB;

    let physical_used = primary_weights
        + primary_ws
        + primary_graph_resident
        + primary_kv_slabs
        + dummy_zero
        + elastic_static_total
        + static_weights
        + static_kv
        + static_ws
        + static_graph_resident;
    let physical_free = total - physical_used;

    let primary_breakdown = DeviceBreakdown {
        device: "rtx0".into(),
        cap_bytes: total,
        weights_bytes: primary_weights,
        workspace_bytes: primary_ws,
        reserve: vec![
            ReserveComponent {
                name: "graph reserve".into(),
                bytes: primary_graph_reserve,
            },
            ReserveComponent {
                name: "release padding".into(),
                bytes: padding,
            },
        ],
        reserve_overridden: false,
        kv_bytes: primary_kv_slabs,
        other_bytes: 0,
    };
    let inputs = json!({
        "device.rtx0": primary_breakdown,
        "memory_reconciliation_provenance": { "devices": [{"device": dev}] }
    });
    let expect = QualificationExpectation {
        rtx_ranks: 1,
        spark_ranks: 0,
        media_spark_ranks: BTreeSet::new(),
        sidecar_spark_ranks: BTreeSet::new(),
        expected_spark_sessions: None,
        malformed_provenance: Vec::new(),
        require_first_request: false,
        spark_interval_bound_bytes: None,
        enforce_spark_delta_vs_measured: false,
    };

    let _static_guard = record_sidecar_owners(SidecarOwnerAccounting {
        sidecar: "lfm3-static".into(),
        device: dev,
        weights_bytes: static_weights,
        kv_bytes: static_kv,
        workspace_bytes: static_ws,
        graphs_bytes: static_graph_reserve,
        graphs_resident_bytes: Some((static_graph_resident, static_graph_resident)),
        other_bytes: 0,
        pool_tokens: 131_072,
        served_context: 131_072,
        elastic_vmm: false,
        ..Default::default()
    })
    .unwrap();

    for (label, bw, bkv, bws, slack, quar) in [
        ("Cold", 0, 0, 0, 0, 0),
        ("Resident", 1_024 * MIB, 512 * MIB, 256 * MIB, 256 * MIB, 0),
        ("Quarantined", 0, 0, 0, 0, 2_048 * MIB),
    ] {
        let _elastic_guard = record_sidecar_owners(SidecarOwnerAccounting {
            sidecar: "asr-elastic".into(),
            device: dev,
            graphs_bytes: elastic_graph_reserve,
            graphs_resident_bytes: Some((elastic_graph_resident, elastic_graph_resident)),
            other_bytes: 0,
            elastic_vmm: true,
            borrowed_weights_bytes: bw,
            borrowed_kv_bytes: bkv,
            borrowed_workspace_bytes: bws,
            slab_rounding_slack_bytes: slack,
            quarantined_slab_bytes: quar,
            static_graph_and_const_bytes: elastic_static_total,
            dummy_zero_slab_bytes: dummy_zero,
            ..Default::default()
        })
        .unwrap();

        let mut snap = json!({
            "schema_version": 1,
            "ready": null,
            "first_request": null,
            "qualification": null
        });
        let _ = reconcile::capture_and_qualify_with(
            &mut snap,
            "ready",
            &inputs,
            &BTreeMap::new(),
            &|d| Ok((d == dev).then_some((physical_free as usize, total as usize, 0))),
            &|d, _| (d == dev).then_some((primary_graph_resident, primary_graph_resident)),
        );
        let report = reconcile::qualify_snapshot(&snap, &expect).unwrap();
        assert!(
            report.passed,
            "mixed static + elastic state={label} failed qualification: {:?}",
            report.violations
        );
        let row = &snap["ready"]["devices"][0];
        assert_eq!(row["delta_vs_measured"].as_i64(), Some(0), "state={label}");
        assert_eq!(row["elastic_vmm_conservation"]["conserved"], json!(true), "state={label}");
        let expected_effective_kv =
            (primary_kv_slabs - bw - bws) + dummy_zero + static_kv;
        assert_eq!(
            row["owners"]["kv_bytes"].as_u64(),
            Some(expected_effective_kv),
            "static sidecar KV bytes must be preserved alongside elastic KV accounting (state={label})"
        );
    }
}

#[test]
fn shutdown_skips_pool_destroy_when_any_slot_pre_faulted_or_primary_fail_stopped() {
    let cfg = ElasticVmmConfig {
        enabled: true,
        prefix_floor: 0.10,
        ..Default::default()
    };

    // Case A: Pre-shutdown Faulted slot (with a cleanly joined worker thread!) MUST skip
    // destroy_pool() so shutdown never hangs in cudaDeviceSynchronize() or unmaps quarantined slabs.
    {
        let (mut coord, mut pool) = make_coordinator(2, 6, 65_536, cfg);
        coord.register_sidecar(lfm3_slot_spec(1, "lfm3", 2)).unwrap();
        let t0 = Instant::now();
        let gen = coord.begin_wake(1, &mut pool, t0).unwrap();
        coord.complete_wake(1, gen, Ok(()), &mut pool, t0).unwrap();
        // Fault the slot BEFORE shutdown via bounded fence timeout (unmapped NOTHING).
        coord.fence_mut().result = BoundedFenceResult::TimedOut;
        let evict = coord.evict_sidecar(1, &mut pool, true, t0).unwrap();
        assert!(matches!(evict, EvictOutcome::FaultedAndQuarantined { .. }));

        // Worker thread exits cleanly and joins during shutdown!
        let stop = Arc::new(AtomicBool::new(false));
        let stop_tx = Arc::clone(&stop);
        let worker = BoundedSidecarThread::spawn(
            1,
            move || stop_tx.store(true, Ordering::SeqCst),
            move || {
                while !stop.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(1));
                }
            },
        );

        let destroy_calls = Arc::clone(&coord.driver().backend().destroy_calls);
        let abandoned_flag = Arc::clone(&coord.driver().backend().abandoned_flag);
        let report = deterministic_bounded_shutdown(
            &mut coord,
            &mut pool,
            vec![worker],
            Duration::from_millis(50),
            Duration::from_millis(200),
            || Ok(()),
        );
        assert_eq!(report.joined_sidecars, vec![1]);
        assert!(report.unjoined_sidecars.is_empty());
        assert!(!report.primary_fail_stopped);
        assert!(
            !report.pool_destroyed,
            "pre-shutdown Faulted slot must skip destroy_pool() even when worker thread joined"
        );
        assert!(!coord.driver().backend().destroyed);
        assert!(coord.driver().is_abandoned());
        drop(coord);
        assert_eq!(
            destroy_calls.load(Ordering::SeqCst),
            0,
            "dropping coordinator after pre-Faulted shutdown must NOT invoke destroy_pool()"
        );
        assert!(abandoned_flag.load(Ordering::SeqCst));
    }

    // Case B: primary_fail_stopped == true MUST skip destroy_pool() even with joined threads!
    {
        let (mut coord, mut pool) = make_coordinator(2, 6, 65_536, cfg);
        coord.register_sidecar(lfm3_slot_spec(1, "lfm3", 2)).unwrap();
        let t0 = Instant::now();
        let gen = coord.begin_wake(1, &mut pool, t0).unwrap();
        coord.complete_wake(1, gen, Ok(()), &mut pool, t0).unwrap();
        // Trigger PrimaryFailStop on reclaim before shutdown.
        coord.driver_mut().backend_mut().clear_faults_and_counts();
        coord
            .driver_mut()
            .backend_mut()
            .inject_fault(VmmStep::ZeroScrubSync, 1);
        coord
            .driver_mut()
            .backend_mut()
            .inject_fault(VmmStep::MapDummy, 1);
        let err = coord.evict_sidecar(1, &mut pool, true, t0).unwrap_err();
        assert!(matches!(err, CoordinatorError::PrimaryFailStop(_)));
        assert!(coord.is_primary_fail_stopped());

        let destroy_calls = Arc::clone(&coord.driver().backend().destroy_calls);
        let abandoned_flag = Arc::clone(&coord.driver().backend().abandoned_flag);
        let report = deterministic_bounded_shutdown(
            &mut coord,
            &mut pool,
            vec![],
            Duration::from_millis(50),
            Duration::from_millis(200),
            || Ok(()),
        );
        assert!(report.unjoined_sidecars.is_empty());
        assert!(report.primary_fail_stopped);
        assert!(
            !report.pool_destroyed,
            "primary_fail_stopped must skip destroy_pool()"
        );
        assert!(!coord.driver().backend().destroyed);
        assert!(coord.driver().is_abandoned());
        drop(coord);
        assert_eq!(
            destroy_calls.load(Ordering::SeqCst),
            0,
            "dropping coordinator after PrimaryFailStop shutdown must NOT invoke destroy_pool()"
        );
        assert!(abandoned_flag.load(Ordering::SeqCst));
    }

    // Case C: Slot faulting during shutdown Step 4 (fence timeout on a joined sidecar) skips destroy.
    {
        let (mut coord, mut pool) = make_coordinator(2, 6, 65_536, cfg);
        coord.register_sidecar(lfm3_slot_spec(1, "lfm3", 2)).unwrap();
        let t0 = Instant::now();
        let gen = coord.begin_wake(1, &mut pool, t0).unwrap();
        coord.complete_wake(1, gen, Ok(()), &mut pool, t0).unwrap();
        coord.fence_mut().result = BoundedFenceResult::TimedOut;

        let destroy_calls = Arc::clone(&coord.driver().backend().destroy_calls);
        let abandoned_flag = Arc::clone(&coord.driver().backend().abandoned_flag);
        let report = deterministic_bounded_shutdown(
            &mut coord,
            &mut pool,
            vec![],
            Duration::from_millis(50),
            Duration::from_millis(200),
            || Ok(()),
        );
        assert!(report.unjoined_sidecars.is_empty());
        assert_eq!(report.quarantined_slabs, 2);
        assert!(
            !report.pool_destroyed,
            "quarantined slabs during shutdown must skip destroy_pool()"
        );
        assert!(!coord.driver().backend().destroyed);
        assert!(coord.driver().is_abandoned());
        drop(coord);
        assert_eq!(
            destroy_calls.load(Ordering::SeqCst),
            0,
            "dropping coordinator after quarantined-slabs shutdown must NOT invoke destroy_pool()"
        );
        assert!(abandoned_flag.load(Ordering::SeqCst));
    }

    // Case D: Failed primary stream synchronization skips destroy AND disarms Drop.
    {
        let (mut coord, mut pool) = make_coordinator(2, 6, 65_536, cfg);
        coord.register_sidecar(lfm3_slot_spec(1, "lfm3", 2)).unwrap();
        let t0 = Instant::now();
        let gen = coord.begin_wake(1, &mut pool, t0).unwrap();
        coord.complete_wake(1, gen, Ok(()), &mut pool, t0).unwrap();

        let destroy_calls = Arc::clone(&coord.driver().backend().destroy_calls);
        let abandoned_flag = Arc::clone(&coord.driver().backend().abandoned_flag);
        let report = deterministic_bounded_shutdown(
            &mut coord,
            &mut pool,
            vec![],
            Duration::from_millis(50),
            Duration::from_millis(200),
            || Err("primary stream sync failed".into()),
        );
        assert!(!report.pool_destroyed);
        assert_eq!(report.quarantined_slabs, 2);
        assert!(!coord.driver().backend().destroyed);
        assert!(coord.driver().is_abandoned());
        drop(coord);
        assert_eq!(
            destroy_calls.load(Ordering::SeqCst),
            0,
            "dropping coordinator after primary-sync-failure shutdown must NOT invoke destroy_pool()"
        );
        assert!(abandoned_flag.load(Ordering::SeqCst));
    }
}

#[test]
fn cli_cpu_guard_admits_only_qwen4_and_qwen4_moe_and_refuses_wsl_spark_and_small_slabs() {
    use super::guards::{validate_elastic_vmm_cli_cpu, StartupGuardError};

    let cfg_off = ElasticVmmConfig::default();
    for fam in ["qwen4", "qwen4_moe", "mimo_v2", "glm5", "glm5_flash", "hy4_flash", "deepseek_v41", "lfm3"] {
        assert!(
            validate_elastic_vmm_cli_cpu(&cfg_off, fam, HostCachePlacementMode::Spark, "Linux microsoft-WSL2").is_ok(),
            "ELASTIC_VMM=off must impose zero restrictions on {fam}"
        );
    }

    let cfg_on = ElasticVmmConfig {
        enabled: true,
        ..Default::default()
    };
    let linux = "Linux version 6.8.0-generic";
    assert!(validate_elastic_vmm_cli_cpu(&cfg_on, "qwen4", HostCachePlacementMode::Auto, linux).is_ok());
    assert!(validate_elastic_vmm_cli_cpu(&cfg_on, "qwen4_moe", HostCachePlacementMode::Local, linux).is_ok());

    for disallowed in ["mimo_v2", "glm5", "glm5_flash", "hy4_flash", "deepseek_v41", "deepseek_v4", "lfm3", "kimi_k3"] {
        let err = validate_elastic_vmm_cli_cpu(&cfg_on, disallowed, HostCachePlacementMode::Auto, linux).unwrap_err();
        assert!(
            matches!(err, StartupGuardError::FamilyNotAllowlisted { .. }),
            "expected FamilyNotAllowlisted for {disallowed}, got {err:?}"
        );
    }

    let empty_err = validate_elastic_vmm_cli_cpu(
        &cfg_on,
        "qwen4",
        HostCachePlacementMode::Auto,
        "  \n\t ",
    )
    .unwrap_err();
    assert!(matches!(empty_err, StartupGuardError::UnverifiableHostKernel));

    let wsl_err = validate_elastic_vmm_cli_cpu(
        &cfg_on,
        "qwen4",
        HostCachePlacementMode::Auto,
        "Linux version 5.15.153.1-microsoft-standard-WSL2",
    )
    .unwrap_err();
    assert!(matches!(wsl_err, StartupGuardError::WslUnsupported { .. }));

    let spark_err = validate_elastic_vmm_cli_cpu(
        &cfg_on,
        "qwen4_moe",
        HostCachePlacementMode::Spark,
        linux,
    )
    .unwrap_err();
    assert!(matches!(spark_err, StartupGuardError::SparkRdmaUnsupported));

    let small_slab = ElasticVmmConfig {
        enabled: true,
        slab_mib: 2,
        ..Default::default()
    };
    let slab_err = validate_elastic_vmm_cli_cpu(&small_slab, "qwen4", HostCachePlacementMode::Auto, linux).unwrap_err();
    assert!(matches!(slab_err, StartupGuardError::Config(_)));
}

#[test]
fn live_sidecar_owner_updates_preserve_exact_zero_residual_conservation_across_cold_resident_cold() {
    use crate::shared::memory_report::reconcile::{
        capture_and_qualify_with, record_sidecar_owners, update_sidecar_owners,
        SidecarOwnerAccounting,
    };
    use cuteafd_core::memory_policy::DeviceBreakdown;
    use serde_json::json;
    use std::collections::BTreeMap;

    let device = 97i32;
    let mib = 1u64 << 20;
    let primary_weights = 22_000 * mib;
    let primary_kv_slabs = 16_384 * mib; // 1024 * 16 MiB
    let dummy = 16 * mib;
    let sidecar_graph_reserve = 122 * mib;
    let total = 96_000 * mib;

    let owners = DeviceBreakdown {
        device: "rtx0".into(),
        cap_bytes: total,
        weights_bytes: primary_weights,
        workspace_bytes: 0,
        reserve: vec![],
        reserve_overridden: false,
        kv_bytes: primary_kv_slabs,
        other_bytes: 0,
    };
    let inputs = json!({
        "device.rtx0": owners,
        "memory_reconciliation_provenance": { "devices": [{ "device": device }] }
    });

    // Cold -> Resident -> Cold updates in place without dropping the guard.
    // Keep host_weights_mirror_bytes=0 here so parallel tests querying global
    // `sidecar_host_mirrors_snapshot()` observe deterministic totals.
    let cold = SidecarOwnerAccounting {
        sidecar: "lfm3-live-update-test".into(),
        device,
        graphs_bytes: sidecar_graph_reserve,
        graphs_resident_bytes: Some((0, 0)),
        graph_namespace: None,
        other_bytes: 0,
        pool_tokens: 131_072,
        served_context: 131_072,
        elastic_vmm: true,
        static_graph_and_const_bytes: sidecar_graph_reserve,
        dummy_zero_slab_bytes: dummy,
        host_weights_mirror_bytes: 0,
        ..Default::default()
    };
    let guard = record_sidecar_owners(cold.clone()).unwrap();

    // Physical VRAM used is IDENTICAL in Cold and Resident (borrowed slabs come from primary_kv_slabs)!
    let physical_used = primary_weights + primary_kv_slabs + dummy;
    let check_reconcile = |expected_borrowed: u64| {
        let mut snap = json!({"schema_version": 1, "ready": null, "first_request": null, "qualification": null});
        let _ = capture_and_qualify_with(
            &mut snap,
            "ready",
            &inputs,
            &BTreeMap::new(),
            &|d| Ok((d == device).then_some(((total - physical_used) as usize, total as usize, 0))),
            &|_, _| None,
        );
        let row = &snap["ready"]["devices"][0];
        assert_eq!(row["delta_vs_measured"].as_i64(), Some(0));
        assert_eq!(row["owners"]["other_bytes"].as_u64(), Some(0));
        assert_eq!(row["elastic_vmm_conservation"]["conserved"], json!(true));
        assert_eq!(
            row["elastic_vmm_conservation"]["primary_active_kv_bytes"].as_u64(),
            Some(primary_kv_slabs - expected_borrowed)
        );
    };

    check_reconcile(0);

    let resident = SidecarOwnerAccounting {
        borrowed_weights_bytes: 1_745 * mib,
        borrowed_kv_bytes: 792 * mib,
        borrowed_workspace_bytes: 180 * mib,
        slab_rounding_slack_bytes: 3 * mib,
        ..cold.clone()
    };
    update_sidecar_owners(&guard, resident).unwrap();
    check_reconcile(2_720 * mib);

    update_sidecar_owners(&guard, cold).unwrap();
    check_reconcile(0);
    drop(guard);
}

#[test]
fn priority_arbitration_voice_preempts_lfm3_and_coexists_with_zero_deadlock() {
    use crate::shared::elastic_vmm::{
        ELASTIC_SLOT_ASR, ELASTIC_SLOT_LFM3, ELASTIC_SLOT_TTS,
    };

    let cfg = ElasticVmmConfig {
        enabled: true,
        prefix_floor: 0.05,
        min_dwell_ms: 5_000,
        ..Default::default()
    };
    // 2 planes x 3 slabs = 6 slabs total; slab 0 pinned -> 4 lendable slabs across groups 1 & 2.
    // Give each sidecar a 2-slab slot, and artificially occupy group 1 on the primary pool so only
    // 1 sidecar (group 2, 2 slabs) can be resident at a time — forcing full priority arbitration!
    let (mut coord, mut pool) = make_coordinator(2, 3, 65_536, cfg);
    // Reserve slab group 1's pages on primary so only group 2 (2 slabs) is free for sidecars.
    let group1_pages = coord.slab_map().pages_in_group(1);
    let held_pages = pool.alloc(group1_pages.len()).unwrap();
    assert_eq!(held_pages.len(), group1_pages.len());

    let mut lfm3 = lfm3_slot_spec(ELASTIC_SLOT_LFM3, "lfm3", 2);
    lfm3.priority = SidecarPriority::ActiveLlm;
    let mut asr = lfm3_slot_spec(ELASTIC_SLOT_ASR, "asr", 2);
    asr.priority = SidecarPriority::VoiceRealtime;
    asr.static_graph_and_const_bytes = 0;
    asr.graphs_bytes = 0;
    asr.graphs_resident_bytes = Some((0, 0));
    let mut tts = lfm3_slot_spec(ELASTIC_SLOT_TTS, "tts", 2);
    tts.priority = SidecarPriority::VoiceRealtime;
    tts.static_graph_and_const_bytes = 0;
    tts.graphs_bytes = 0;
    tts.graphs_resident_bytes = Some((0, 0));

    let _g_lfm3 = coord.register_sidecar(lfm3).unwrap();
    let _g_asr = coord.register_sidecar(asr).unwrap();
    let _g_tts = coord.register_sidecar(tts).unwrap();

    let t0 = Instant::now();

    // 1. Wake LFM3 and mark it ACTIVE inside min_dwell_ms.
    let gen_lfm3 = coord.begin_wake(ELASTIC_SLOT_LFM3, &mut pool, t0).unwrap();
    coord
        .complete_wake(ELASTIC_SLOT_LFM3, gen_lfm3, Ok(()), &mut pool, t0)
        .unwrap();
    coord.set_active_requests(ELASTIC_SLOT_LFM3, 1, t0).unwrap();

    // 2. VoiceRealtime ASR wakes on tight pool -> MUST preempt active LFM3!
    let evicted = coord
        .evict_one_sidecar_for_wake(ELASTIC_SLOT_ASR, &mut pool, t0)
        .unwrap();
    assert_eq!(evicted.as_ref().map(|(id, active, _)| (*id, *active)), Some((ELASTIC_SLOT_LFM3, true)));
    assert_eq!(
        coord.sidecar_state(ELASTIC_SLOT_LFM3),
        Some(&SidecarSlotState::Cold)
    );
    let gen_asr = coord.begin_wake(ELASTIC_SLOT_ASR, &mut pool, t0).unwrap();
    coord
        .complete_wake(ELASTIC_SLOT_ASR, gen_asr, Ok(()), &mut pool, t0)
        .unwrap();
    coord.set_active_requests(ELASTIC_SLOT_ASR, 1, t0).unwrap();

    // 3. While ASR is ACTIVE VoiceRealtime:
    //    - ActiveLlm LFM3 MUST NOT preempt active ASR!
    assert_eq!(
        coord
            .evict_one_sidecar_for_wake(ELASTIC_SLOT_LFM3, &mut pool, t0)
            .unwrap(),
        None
    );
    //    - Equal-priority TTS MUST NOT preempt active ASR either (prevents voice thrashing)!
    assert_eq!(
        coord
            .evict_one_sidecar_for_wake(ELASTIC_SLOT_TTS, &mut pool, t0)
            .unwrap(),
        None
    );

    // 4. Once ASR finishes its utterance (idle Resident inside min_dwell_ms):
    //    - Lower-priority LFM3 STILL respects min_dwell_ms!
    coord.set_active_requests(ELASTIC_SLOT_ASR, 0, t0).unwrap();
    assert_eq!(
        coord
            .evict_one_sidecar_for_wake(ELASTIC_SLOT_LFM3, &mut pool, t0 + Duration::from_secs(1))
            .unwrap(),
        None
    );
    //    - Equal-priority VoiceRealtime TTS cleanly takes over idle ASR for voice turn handoff!
    let handoff = coord
        .evict_one_sidecar_for_wake(ELASTIC_SLOT_TTS, &mut pool, t0 + Duration::from_secs(1))
        .unwrap();
    assert_eq!(handoff.as_ref().map(|(id, active, _)| (*id, *active)), Some((ELASTIC_SLOT_ASR, false)));
    assert_eq!(
        coord.sidecar_state(ELASTIC_SLOT_ASR),
        Some(&SidecarSlotState::Cold)
    );
    let gen_tts = coord
        .begin_wake(ELASTIC_SLOT_TTS, &mut pool, t0 + Duration::from_secs(1))
        .unwrap();
    coord
        .complete_wake(
            ELASTIC_SLOT_TTS,
            gen_tts,
            Ok(()),
            &mut pool,
            t0 + Duration::from_secs(1),
        )
        .unwrap();

    // 5. After min_dwell_ms elapses while TTS is idle, LFM3 can reclaim idle TTS cleanly!
    let t_after_dwell = t0 + Duration::from_secs(10);
    let reclaimed = coord
        .evict_one_sidecar_for_wake(ELASTIC_SLOT_LFM3, &mut pool, t_after_dwell)
        .unwrap();
    assert_eq!(reclaimed.as_ref().map(|(id, active, _)| (*id, *active)), Some((ELASTIC_SLOT_TTS, false)));
    assert_eq!(
        coord.sidecar_state(ELASTIC_SLOT_TTS),
        Some(&SidecarSlotState::Cold)
    );

    // 6. Reload LFM3 -> verify zero-scrubbed reclaim & clean wake!
    let gen_lfm3_2 = coord
        .begin_wake(ELASTIC_SLOT_LFM3, &mut pool, t_after_dwell)
        .unwrap();
    assert!(gen_lfm3_2 > gen_lfm3);
    coord
        .complete_wake(ELASTIC_SLOT_LFM3, gen_lfm3_2, Ok(()), &mut pool, t_after_dwell)
        .unwrap();
    let _ = pool.release(&held_pages);
}

#[test]
fn audio_asr_and_tts_reconcile_conservation_and_host_ram_budget_admission() {
    use crate::shared::elastic_vmm::{ELASTIC_SLOT_ASR, ELASTIC_SLOT_LFM3, ELASTIC_SLOT_TTS};
    use crate::shared::memory_report::reconcile::{
        capture_and_qualify_with, record_sidecar_owners, sidecar_owners_snapshot,
        update_sidecar_owners,
    };
    use crate::shared::prefix::budget::{
        admit_with_sidecar_mirrors_for_memory, resolve_bytes_with_sidecar_mirrors,
        sidecar_host_mirrors_stats_json, HostMemory, SidecarHostMirror,
    };
    use cuteafd_core::memory_policy::DeviceBreakdown;
    use cuteafd_engine::prefix::FamilyLayout;
    use serde_json::json;
    use std::collections::BTreeMap;

    let _lock = reconcile::test_remote_arena_lock();
    let device = 98i32;
    let mib = 1u64 << 20;
    let gib = 1u64 << 30;
    let primary_weights = 22_000 * mib;
    let primary_kv_slabs = 48_000 * mib; // 3000 * 16 MiB
    let dummy = 16 * mib;
    let lfm3_graphs = 122 * mib;
    let total = 96_000 * mib;

    let owners = DeviceBreakdown {
        device: "rtx0".into(),
        cap_bytes: total,
        weights_bytes: primary_weights,
        workspace_bytes: 0,
        reserve: vec![],
        reserve_overridden: false,
        kv_bytes: primary_kv_slabs,
        other_bytes: 0,
    };
    let inputs = json!({
        "device.rtx0": owners,
        "memory_reconciliation_provenance": { "devices": [{ "device": device }] }
    });

    // Exact realistic ASR (156*16 MiB) + TTS (170*16 MiB) + LFM3 (170*16 MiB) slots!
    let asr_cold = SidecarOwnerAccounting {
        sidecar: "asr".into(),
        device,
        graphs_bytes: 0,
        graphs_resident_bytes: Some((0, 0)),
        other_bytes: 0,
        pool_tokens: 8_192,
        served_context: 8_192,
        elastic_vmm: true,
        static_graph_and_const_bytes: 0,
        dummy_zero_slab_bytes: dummy,
        host_weights_mirror_bytes: 1_564_852_480,
        ..Default::default()
    };
    let tts_cold = SidecarOwnerAccounting {
        sidecar: "tts".into(),
        device,
        graphs_bytes: 0,
        graphs_resident_bytes: Some((0, 0)),
        other_bytes: 0,
        pool_tokens: 4_096,
        served_context: 4_096,
        elastic_vmm: true,
        static_graph_and_const_bytes: 0,
        dummy_zero_slab_bytes: dummy,
        host_weights_mirror_bytes: 2_268_872_960,
        ..Default::default()
    };
    let lfm3_cold = SidecarOwnerAccounting {
        sidecar: "lfm3".into(),
        device,
        graphs_bytes: lfm3_graphs,
        graphs_resident_bytes: Some((0, 0)),
        other_bytes: 0,
        pool_tokens: 131_072,
        served_context: 131_072,
        elastic_vmm: true,
        static_graph_and_const_bytes: lfm3_graphs,
        dummy_zero_slab_bytes: dummy,
        host_weights_mirror_bytes: 1_745 * mib,
        ..Default::default()
    };

    let g_asr = record_sidecar_owners(asr_cold.clone()).unwrap();
    let g_tts = record_sidecar_owners(tts_cold.clone()).unwrap();
    let g_lfm3 = record_sidecar_owners(lfm3_cold.clone()).unwrap();

    // Physical VRAM used is IDENTICAL across Cold -> Resident -> Cold!
    let physical_used = primary_weights + primary_kv_slabs + dummy;
    let check_state = |expected_borrowed: u64, expected_quarantined: u64| {
        let mut snap =
            json!({"schema_version": 1, "ready": null, "first_request": null, "qualification": null});
        let _ = capture_and_qualify_with(
            &mut snap,
            "ready",
            &inputs,
            &BTreeMap::new(),
            &|d| Ok((d == device).then_some(((total - physical_used) as usize, total as usize, 0))),
            &|_, _| None,
        );
        let row = &snap["ready"]["devices"][0];
        assert_eq!(row["delta_vs_measured"].as_i64(), Some(0));
        assert_eq!(row["owners"]["other_bytes"].as_u64(), Some(0));
        assert_eq!(row["elastic_vmm_conservation"]["conserved"], json!(true));
        assert_eq!(
            row["elastic_vmm_conservation"]["dummy_zero_slab_bytes"].as_u64(),
            Some(dummy),
            "dummy_zero_slab_bytes must be counted ONCE across all 3 elastic sidecars"
        );
        assert_eq!(
            row["elastic_vmm_conservation"]["primary_active_kv_bytes"].as_u64(),
            Some(primary_kv_slabs - expected_borrowed - expected_quarantined)
        );
    };

    // 1. All 3 Cold -> 0 B borrowed VRAM!
    check_state(0, 0);
    assert_eq!(
        sidecar_owners_snapshot("asr")["host_owner"]["owner"],
        json!("sidecar/asr/host-weights")
    );
    assert_eq!(
        sidecar_owners_snapshot("tts")["host_owner"]["owner"],
        json!("sidecar/tts/host-weights")
    );

    // 2. All 3 Resident concurrently (exact ASR + TTS + LFM3 slab sums)!
    let asr_res = SidecarOwnerAccounting {
        borrowed_weights_bytes: 1_564_852_480,
        borrowed_kv_bytes: 939_524_096,
        borrowed_workspace_bytes: 99_793_664,
        slab_rounding_slack_bytes: 13_075_456,
        ..asr_cold.clone()
    };
    let tts_res = SidecarOwnerAccounting {
        borrowed_weights_bytes: 2_268_872_960,
        borrowed_kv_bytes: 474_284_032,
        borrowed_workspace_bytes: 102_811_648,
        slab_rounding_slack_bytes: 6_158_080,
        ..tts_cold.clone()
    };
    let lfm3_res = SidecarOwnerAccounting {
        borrowed_weights_bytes: 1_745 * mib,
        borrowed_kv_bytes: 792 * mib,
        borrowed_workspace_bytes: 180 * mib,
        slab_rounding_slack_bytes: 3 * mib,
        ..lfm3_cold.clone()
    };
    update_sidecar_owners(&g_asr, asr_res).unwrap();
    update_sidecar_owners(&g_tts, tts_res).unwrap();
    update_sidecar_owners(&g_lfm3, lfm3_res).unwrap();
    let expected_all3 = 2_617_245_696u64 + 2_852_126_720u64 + (2_720 * mib);
    check_state(expected_all3, 0);

    // 3. Evict ASR & TTS back to Cold while LFM3 stays Resident -> exact reclaim!
    update_sidecar_owners(&g_asr, asr_cold.clone()).unwrap();
    update_sidecar_owners(&g_tts, tts_cold.clone()).unwrap();
    check_state(2_720 * mib, 0);

    // 4. Quarantine TTS -> conservation still holds with quarantined_slab_bytes!
    let tts_quar = SidecarOwnerAccounting {
        quarantined_slab_bytes: 2_852_126_720,
        ..tts_cold.clone()
    };
    update_sidecar_owners(&g_tts, tts_quar).unwrap();
    check_state(2_720 * mib, 2_852_126_720);

    drop(g_asr);
    drop(g_tts);
    drop(g_lfm3);

    // 5. Verify pinned host RAM admission admits sidecar/{lfm3,asr,tts}/host-weights
    //    BEFORE primary host prefix cache and exposes exact owner rows!
    let _ = (ELASTIC_SLOT_LFM3, ELASTIC_SLOT_ASR, ELASTIC_SLOT_TTS);
    let mirrors = vec![
        SidecarHostMirror {
            sidecar_id: "lfm3".into(),
            bytes: 1_745 * mib,
        },
        SidecarHostMirror {
            sidecar_id: "asr".into(),
            bytes: 1_564_852_480,
        },
        SidecarHostMirror {
            sidecar_id: "tts".into(),
            bytes: 2_268_872_960,
        },
    ];
    let stats_json = sidecar_host_mirrors_stats_json(&mirrors);
    assert_eq!(stats_json["space"], json!("pinned"));
    let owners_arr = stats_json["owners"].as_array().unwrap();
    assert_eq!(owners_arr[0]["owner"], json!("sidecar/lfm3/host-weights"));
    assert_eq!(owners_arr[1]["owner"], json!("sidecar/asr/host-weights"));
    assert_eq!(owners_arr[2]["owner"], json!("sidecar/tts/host-weights"));

    let layout = FamilyLayout {
        open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
        page_rows: 64,
        pages: 4096,
        page_bytes: mib as usize,
        mark_bytes: mib as usize,
        draft_bytes: 0,
        rule: cuteafd_core::prefix::ReuseRule::EXACT,
        mark_store: Default::default(),
        page_owners: Default::default(),
        draft_page_bytes: 0,
    };
    let host_mem = HostMemory {
        total: 128 * gib,
        available: 96 * gib,
    };
    let (prefix_bytes, total_mirrors) =
        resolve_bytes_with_sidecar_mirrors(layout, None, 8, 65_536, 512 * mib, host_mem, &mirrors, 0)
            .unwrap();
    assert_eq!(total_mirrors, 1_745 * mib + 1_564_852_480 + 2_268_872_960);
    assert!(prefix_bytes > 0);
    let admitted_host = admit_with_sidecar_mirrors_for_memory(
        host_mem,
        vec![],
        prefix_bytes,
        &mirrors,
        0,
        0,
    )
    .unwrap();
    assert_eq!(admitted_host.shortfall_bytes, 0);
    let item_names: Vec<&str> = admitted_host.items.iter().map(|i| i.group.as_str()).collect();
    assert!(item_names.contains(&"sidecar/asr/host-weights"));
    assert!(item_names.contains(&"sidecar/tts/host-weights"));
    assert!(item_names.contains(&"sidecar/lfm3/host-weights"));
}

#[test]
fn delayed_promotion_timeout_then_retry_reuses_staged_generation_without_reupload() {
    use crate::shared::elastic_vmm::{
        sidecar_wake_channel, ElasticStageError, ElasticVoiceWakeController, SidecarWakeEvent,
        ELASTIC_SLOT_ASR, ELASTIC_SLOT_TTS,
    };
    use cuteafd_engine::elastic::LaunchGate;
    use std::sync::atomic::{AtomicU64, AtomicUsize};

    // Case A: Coordinator promotes `gen = 1` AFTER Call #1 times out waiting for promotion.
    // Call #2 must reuse `staged_generation == Some(1)` (even via wake-channel `Ok(1)` path)
    // WITHOUT re-running `stage_fn` (`Waking`-only upload) against a `Resident` gate!
    {
        let gate = Arc::new(LaunchGate::new());
        let (wake_tx, mut wake_rx) = sidecar_wake_channel();
        let active = Arc::new(AtomicUsize::new(0));
        let seq = Arc::new(AtomicU64::new(0));
        let admit = Arc::new(Mutex::new(()));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_notify = Arc::new(tokio::sync::Notify::new());

        let controller = ElasticVoiceWakeController::new(
            ELASTIC_SLOT_ASR,
            "asr",
            Arc::clone(&gate),
            wake_tx,
            50, // short stage_timeout_ms for fast deterministic timeout
            active,
            seq,
            admit,
            stop_flag,
            stop_notify,
        )
        .unwrap();

        let (upload_received_tx, upload_received_rx) = std::sync::mpsc::channel::<u64>();
        let (allow_promote_tx, allow_promote_rx) = std::sync::mpsc::channel::<()>();
        let (allow_evict_tx, allow_evict_rx) = std::sync::mpsc::channel::<()>();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let coord_gate = Arc::clone(&gate);

        let coord_thread = std::thread::spawn(move || {
            // 1. Grant gen=1 in Waking phase, receive UploadComplete(1, Ok), delay promotion!
            let mut gen1_granted = false;
            let mut upload1_seen = false;
            while !upload1_seen {
                for ev in wake_rx.try_drain() {
                    match ev {
                        SidecarWakeEvent::WakeRequest { slot_id, reply } => {
                            assert_eq!(slot_id, ELASTIC_SLOT_ASR);
                            assert!(!gen1_granted);
                            coord_gate.open_for_waking(1);
                            gen1_granted = true;
                            let _ = reply.send(Ok(1));
                        }
                        SidecarWakeEvent::UploadComplete {
                            slot_id,
                            generation,
                            outcome,
                        } => {
                            assert_eq!(slot_id, ELASTIC_SLOT_ASR);
                            assert_eq!(generation, 1);
                            assert!(outcome.is_ok());
                            upload1_seen = true;
                            let _ = upload_received_tx.send(generation);
                        }
                        SidecarWakeEvent::Shutdown { .. } => return,
                        SidecarWakeEvent::IdleEvictTick { .. } => {}
                    }
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            // Wait until main thread confirms Call #1 timed out, THEN promote gen=1 -> Resident!
            allow_promote_rx.recv().unwrap();
            coord_gate.promote_to_resident(1).unwrap();
            let _ = done_tx.send(());

            // Wait until main thread triggers eviction & fresh wake gen=3.
            allow_evict_rx.recv().unwrap();
            let next_gen = coord_gate.close_and_drain(Duration::from_millis(50)).unwrap();
            assert!(next_gen >= 2);
            let _ = done_tx.send(());

            let gen3 = next_gen + 1;
            let mut promoted3 = false;
            while !promoted3 {
                for ev in wake_rx.try_drain() {
                    match ev {
                        SidecarWakeEvent::WakeRequest { reply, .. } => {
                            coord_gate.open_for_waking(gen3);
                            let _ = reply.send(Ok(gen3));
                        }
                        SidecarWakeEvent::UploadComplete {
                            generation,
                            outcome,
                            ..
                        } => {
                            assert_eq!(generation, gen3);
                            assert!(outcome.is_ok());
                            coord_gate.promote_to_resident(gen3).unwrap();
                            promoted3 = true;
                        }
                        SidecarWakeEvent::Shutdown { .. } => return,
                        SidecarWakeEvent::IdleEvictTick { .. } => {}
                    }
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        });

        let uploads = AtomicUsize::new(0);
        // Call #1 uploads cleanly under Waking(1) and publishes UploadComplete(1, Ok),
        // then times out waiting for delayed promotion.
        let r1 = controller.ensure_resident_with(|wake_gen, _deadline| {
            assert_eq!(wake_gen, 1);
            // Prove stage_fn strictly requires LaunchKind::Waking (would fail against Resident!).
            let _g = gate
                .try_enter(wake_gen, LaunchKind::Waking)
                .map_err(|e| anyhow::anyhow!("stage requires Waking: {e}"))?;
            uploads.fetch_add(1, Ordering::SeqCst);
            Ok(())
        });
        assert!(
            matches!(r1, Err(ElasticStageError::BusyTimeout(_))),
            "expected BusyTimeout while promotion is delayed, got {r1:?}"
        );
        assert_eq!(upload_received_rx.recv().unwrap(), 1);
        assert_eq!(uploads.load(Ordering::SeqCst), 1);

        // Now coordinator finishes delayed promotion of gen = 1 -> Resident.
        allow_promote_tx.send(()).unwrap();
        done_rx.recv().unwrap();

        // Call #2 retries WITHOUT eviction -> MUST succeed immediately with ZERO re-upload!
        let r2 = controller.ensure_resident_with(|_wake_gen, _deadline| {
            uploads.fetch_add(1, Ordering::SeqCst);
            anyhow::bail!("must NOT re-upload against already-staged Resident generation")
        });
        assert_eq!(r2, Ok(1));
        assert_eq!(uploads.load(Ordering::SeqCst), 1);
        assert!(controller.enter_inference(1).is_ok());

        // Now actually evict (gen bumped) -> Call #3 MUST re-upload cleanly for the new gen!
        allow_evict_tx.send(()).unwrap();
        done_rx.recv().unwrap();
        let r3 = controller.ensure_resident_with(|wake_gen, _deadline| {
            assert!(wake_gen >= 3);
            let _g = gate
                .try_enter(wake_gen, LaunchKind::Waking)
                .map_err(|e| anyhow::anyhow!("re-stage requires Waking: {e}"))?;
            uploads.fetch_add(1, Ordering::SeqCst);
            Ok(())
        });
        assert!(matches!(r3, Ok(g) if g >= 3), "{r3:?}");
        assert_eq!(uploads.load(Ordering::SeqCst), 2);
        coord_thread.join().unwrap();
    }

    // Case B: Call #2 arrives while `UploadComplete(1, Ok)` is STILL pending and coordinator
    // replies `Ok(1)` on `WakeRequest` (matching `coordinator.rs:394`) and promotes mid-retry!
    // Call #2 must NOT re-run `stage_fn` against `Waking` or `Resident` and must observe `Ok(1)`.
    {
        let gate = Arc::new(LaunchGate::new());
        let (wake_tx, mut wake_rx) = sidecar_wake_channel();
        let controller = ElasticVoiceWakeController::new(
            ELASTIC_SLOT_TTS,
            "tts",
            Arc::clone(&gate),
            wake_tx,
            80,
            Arc::new(AtomicUsize::new(0)),
            Arc::new(AtomicU64::new(0)),
            Arc::new(Mutex::new(())),
            Arc::new(AtomicBool::new(false)),
            Arc::new(tokio::sync::Notify::new()),
        )
        .unwrap();

        let coord_gate = Arc::clone(&gate);
        let coord_thread = std::thread::spawn(move || {
            let mut wake_requests = 0usize;
            let mut upload_count = 0usize;
            while wake_requests < 2 {
                for ev in wake_rx.try_drain() {
                    match ev {
                        SidecarWakeEvent::WakeRequest { reply, .. } => {
                            wake_requests += 1;
                            if wake_requests == 1 {
                                coord_gate.open_for_waking(1);
                                let _ = reply.send(Ok(1));
                            } else {
                                // Simulate coordinator.rs:394 returning Ok(1) for Resident/Waking,
                                // then promoting gen=1 cleanly!
                                coord_gate.promote_to_resident(1).unwrap();
                                let _ = reply.send(Ok(1));
                            }
                        }
                        SidecarWakeEvent::UploadComplete { outcome, .. } => {
                            assert!(outcome.is_ok());
                            upload_count += 1;
                        }
                        SidecarWakeEvent::Shutdown { .. } => return,
                        SidecarWakeEvent::IdleEvictTick { .. } => {}
                    }
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(upload_count, 1, "must NOT publish duplicate UploadComplete");
        });

        let uploads = AtomicUsize::new(0);
        let r1 = controller.ensure_resident_with(|wake_gen, _deadline| {
            let _g = gate
                .try_enter(wake_gen, LaunchKind::Waking)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            uploads.fetch_add(1, Ordering::SeqCst);
            Ok(())
        });
        assert!(matches!(r1, Err(ElasticStageError::BusyTimeout(_))));
        assert_eq!(uploads.load(Ordering::SeqCst), 1);

        // Call #2 arrives while gate is still Waking (misses top fast-path), sends WakeRequest,
        // coordinator promotes gen=1 -> Resident and replies Ok(1) (`coordinator.rs:394`).
        // Controller MUST NOT invoke `stage_fn` against Resident!
        let r2 = controller.ensure_resident_with(|_wake_gen, _deadline| {
            uploads.fetch_add(1, Ordering::SeqCst);
            anyhow::bail!("must NOT re-upload when coordinator already promoted staged gen=1")
        });
        assert_eq!(r2, Ok(1));
        assert_eq!(uploads.load(Ordering::SeqCst), 1);
        coord_thread.join().unwrap();
    }
}

#[test]
fn equal_priority_wake_rechecks_live_active_and_never_cancels_racing_voice_request() {
    use crate::shared::elastic_vmm::{
        ActiveRequestGuard, ELASTIC_SLOT_ASR, ELASTIC_SLOT_TTS,
    };
    use std::sync::atomic::{AtomicU64, AtomicUsize};

    let cfg = ElasticVmmConfig {
        enabled: true,
        prefix_floor: 0.05,
        min_dwell_ms: 5_000,
        idle_evict_ms: 1_000,
        ..Default::default()
    };
    // 2 planes x 3 slabs = 6 slabs; slab 0 pinned, group 1 held by primary -> only 1 sidecar fits!
    let (mut coord, mut pool) = make_coordinator(2, 3, 65_536, cfg);
    let group1_pages = coord.slab_map().pages_in_group(1);
    let held_pages = pool.alloc(group1_pages.len()).unwrap();

    let mut asr = lfm3_slot_spec(ELASTIC_SLOT_ASR, "asr", 2);
    asr.priority = SidecarPriority::VoiceRealtime;
    asr.static_graph_and_const_bytes = 0;
    asr.graphs_bytes = 0;
    asr.graphs_resident_bytes = Some((0, 0));
    let mut tts = lfm3_slot_spec(ELASTIC_SLOT_TTS, "tts", 2);
    tts.priority = SidecarPriority::VoiceRealtime;
    tts.static_graph_and_const_bytes = 0;
    tts.graphs_bytes = 0;
    tts.graphs_resident_bytes = Some((0, 0));

    let asr_gate = coord.register_sidecar(asr).unwrap();
    let _tts_gate = coord.register_sidecar(tts).unwrap();

    let asr_active = Arc::new(AtomicUsize::new(0));
    let asr_seq = Arc::new(AtomicU64::new(0));
    let asr_admit_lock = Arc::new(Mutex::new(()));
    coord
        .attach_live_activity(
            ELASTIC_SLOT_ASR,
            Arc::clone(&asr_active),
            Arc::clone(&asr_admit_lock),
        )
        .unwrap();

    let tts_active = Arc::new(AtomicUsize::new(0));
    let tts_admit_lock = Arc::new(Mutex::new(()));
    coord
        .attach_live_activity(
            ELASTIC_SLOT_TTS,
            Arc::clone(&tts_active),
            Arc::clone(&tts_admit_lock),
        )
        .unwrap();

    let t0 = Instant::now();
    // 1. Wake ASR to Resident and sample cached active_requests = 0 (like poll_events does).
    let gen_asr = coord.begin_wake(ELASTIC_SLOT_ASR, &mut pool, t0).unwrap();
    coord
        .complete_wake(ELASTIC_SLOT_ASR, gen_asr, Ok(()), &mut pool, t0)
        .unwrap();
    coord.set_active_requests(ELASTIC_SLOT_ASR, 0, t0).unwrap();

    // 2. Deterministic race: an equal-priority ASR voice request enters AFTER coordinator
    //    sampled active_requests = 0 and BEFORE victim selection — WITHOUT re-syncing cache!
    let racing_guard = ActiveRequestGuard::enter_locked(&asr_active, &asr_seq, &asr_admit_lock);
    assert_eq!(asr_active.load(Ordering::SeqCst), 1);

    // Equal-priority TTS wake MUST recheck live active under admission_lock and MUST NOT cancel ASR!
    assert_eq!(
        coord
            .evict_one_sidecar_for_wake(ELASTIC_SLOT_TTS, &mut pool, t0 + Duration::from_secs(10))
            .unwrap(),
        None,
        "equal-priority wake must NEVER cancel a voice request that entered between sampling and victim selection"
    );
    assert!(matches!(
        coord.sidecar_state(ELASTIC_SLOT_ASR),
        Some(SidecarSlotState::Resident { generation, .. }) if *generation == gen_asr
    ));
    assert_eq!(asr_gate.phase(), GatePhase::Resident);
    assert_eq!(asr_gate.generation(), gen_asr);
    assert!(
        asr_gate.try_enter(gen_asr, LaunchKind::Inference).is_ok(),
        "racing ASR request must still be able to enter LaunchGate cleanly"
    );

    // Idle sweep and idle-only primary reclaim must ALSO skip the racing active ASR request!
    assert!(coord
        .poll_idle_evicts(&mut pool, t0 + Duration::from_secs(600))
        .unwrap()
        .is_empty());
    let need = cuteafd_engine::prefix::Need([pool.capacity(), 0]);
    assert_eq!(coord.reclaim_idle_for(&mut pool, need).unwrap(), 0);
    assert_eq!(asr_gate.phase(), GatePhase::Resident);

    // 3. Once the racing ASR request finishes and drops its guard, equal-priority TTS handoff succeeds!
    drop(racing_guard);
    assert_eq!(asr_active.load(Ordering::SeqCst), 0);
    coord
        .set_active_requests(ELASTIC_SLOT_ASR, 0, t0 + Duration::from_secs(1))
        .unwrap();
    let evicted = coord
        .evict_one_sidecar_for_wake(ELASTIC_SLOT_TTS, &mut pool, t0 + Duration::from_secs(1))
        .unwrap();
    assert_eq!(
        evicted.as_ref().map(|(id, active, _)| (*id, *active)),
        Some((ELASTIC_SLOT_ASR, false))
    );
    assert_eq!(
        coord.sidecar_state(ELASTIC_SLOT_ASR),
        Some(&SidecarSlotState::Cold)
    );
    assert!(asr_gate.generation() > gen_asr);

    let _ = pool.release(&held_pages);
}

#[test]
fn pre_primary_cublas_elastic_plan_suppresses_duplicate_eager_blas_reserve() {
    use crate::shared::elastic_vmm::{
        device_has_pre_primary_cublas, install_elastic_sidecar_plans, ElasticSidecarPlan,
        ELASTIC_SLOT_LFM3, ELASTIC_SLOT_TTS,
    };

    let _lock = reconcile::test_remote_arena_lock();
    let dev = 94i32;
    assert!(!device_has_pre_primary_cublas(dev));

    // LFM3-only plan (pure CuTe, pre_primary_cublas_initialized = false) leaves device false.
    let lfm3_plan = ElasticSidecarPlan {
        slot_id: ELASTIC_SLOT_LFM3,
        sidecar_id: "lfm3".into(),
        priority: SidecarPriority::ActiveLlm,
        device: dev,
        spec: lfm3_slot_spec(ELASTIC_SLOT_LFM3, "lfm3", 2),
        host_mirror: SidecarHostMirror {
            sidecar_id: "lfm3".into(),
            bytes: 64 * MIB,
        },
        pre_primary_cublas_initialized: false,
        spawn: Box::new(|_| anyhow::bail!("unused in test")),
    };
    {
        let _guard = install_elastic_sidecar_plans(vec![lfm3_plan]);
        assert!(!device_has_pre_primary_cublas(dev));
    }

    // TTS/ASR plan (pre_primary_cublas_initialized = true) marks `dev` as already having
    // cuBLAS initialized before primary baseline, and clears cleanly on guard drop!
    let tts_plan = ElasticSidecarPlan {
        slot_id: ELASTIC_SLOT_TTS,
        sidecar_id: "tts".into(),
        priority: SidecarPriority::VoiceRealtime,
        device: dev,
        spec: lfm3_slot_spec(ELASTIC_SLOT_TTS, "tts", 2),
        host_mirror: SidecarHostMirror {
            sidecar_id: "tts".into(),
            bytes: 64 * MIB,
        },
        pre_primary_cublas_initialized: true,
        spawn: Box::new(|_| anyhow::bail!("unused in test")),
    };
    {
        let _guard = install_elastic_sidecar_plans(vec![tts_plan]);
        assert!(device_has_pre_primary_cublas(dev));
        assert!(!device_has_pre_primary_cublas(dev + 1));
    }
    assert!(
        !device_has_pre_primary_cublas(dev),
        "ElasticSidecarPlanGuard::drop must clear pre_primary_cublas device set"
    );
}

