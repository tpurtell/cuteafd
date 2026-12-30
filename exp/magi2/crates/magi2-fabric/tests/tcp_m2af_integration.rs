//! Real Loopback Multi-Task TCP `M2AF` Integration Tests (`magi2-fabric` <-> 6 live `magi2-sparkd`
//! worker sockets over `127.0.0.1:0`!):
//! 1. Full-width `head_dim = 512` `4+12` step across 2 RTX origins × 6 live TCP Spark workers
//!    verifying exact 64B `M2AF` headers + 16B `0xA5` trailers on real OS TCP sockets, concurrent
//!    fanout, depth-3 slot rotation, and bitwise equality against single-rank CPU oracle.
//! 2. Full 40-layer (`4 mm_layers + 36 MoE layers`) `4+12` denoising step over 6 live localhost
//!    TCP Spark workers + `CudaP2pUlyssesTransport` FP8 wire codec (>1.9× P2P byte compression!)
//!    + live TCP `M2AT` Spark-distributed attention offload!
//! 3. Mid-flight session cancellation (`M2AC CancelSession`) -> fail-closed rejection with zero hangs.
//! 4. Clean graceful shutdown & thread teardown across all 6 live worker servers.

use magi2_core::extent_plan::DeviceRank;
use magi2_core::oracle_math::f32_to_bf16_rne;
use magi2_core::quant_attn::AttentionPrecision;
use magi2_dit::attention::{AttentionCall, BidirectionalAttentionExecutor, ReferenceCpuAttentionExecutor, SinkMode};
use magi2_dit::engine::{DenoiseRequest, Magi2DitEngine};
use magi2_dit::moe::{MoEExecutor, ReferenceCpuMoEExecutor, ReferenceExpertWeights, ReferenceLayerMoE};
use magi2_dit::ode::DenoiseScheduleKind;
use magi2_dit::sequence::SequenceBuildSpec;
use magi2_dit::DitGeometry;
use magi2_fabric::{
    ClusterTopology, ExecutionPlan, FabricTransport, MockComputeSparkHandler,
    NetworkFabricTransport, NetworkedSparkAttentionExecutor, NetworkedSparkMoEExecutor,
    P2pTransportMode,
};
use magi2_transport::{M2afSparkHandler, TcpM2afWorkerServer, WorkerServerStats};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

struct RunningSparkCluster {
    endpoints: BTreeMap<u8, String>,
    shutdown: Arc<AtomicBool>,
    stats: BTreeMap<u8, Arc<WorkerServerStats>>,
    threads: Vec<JoinHandle<()>>,
}

impl RunningSparkCluster {
    fn spawn_6_workers(
        plan: &ExecutionPlan,
        reference: Arc<ReferenceCpuMoEExecutor>,
    ) -> Self {
        let shutdown = Arc::new(AtomicBool::new(false));
        let mut endpoints = BTreeMap::new();
        let mut stats = BTreeMap::new();
        let mut threads = Vec::new();

        for s in 0..plan.topology.spark_count {
            let rank = DeviceRank::Spark(s);
            let owned_heads = plan.moe_assignment.rank_heads[&rank].clone();
            let attn_q = plan
                .attn_assignment
                .rank_q_heads
                .get(&rank)
                .cloned()
                .unwrap_or_default();
            let attn_kv = plan
                .attn_assignment
                .rank_kv_heads
                .get(&rank)
                .cloned()
                .unwrap_or_default();
            let handler: Arc<dyn M2afSparkHandler> = Arc::new(MockComputeSparkHandler::new(
                s,
                plan.topology.spark_count,
                owned_heads,
                attn_q,
                attn_kv,
                Arc::clone(&reference),
            ));
            let server = TcpM2afWorkerServer::bind("127.0.0.1:0", handler)
                .expect("bind ephemeral localhost spark worker");
            let addr = server.local_addr().to_string();
            let st = server.stats();
            let stop = Arc::clone(&shutdown);
            let handle = thread::spawn(move || {
                server.serve_until(stop).expect("spark worker clean serve");
            });
            endpoints.insert(s, addr);
            stats.insert(s, st);
            threads.push(handle);
        }

        Self {
            endpoints,
            shutdown,
            stats,
            threads,
        }
    }

    fn shutdown_and_join(self) {
        self.shutdown.store(true, Ordering::Release);
        for h in self.threads {
            h.join().expect("spark worker thread joined cleanly");
        }
    }
}

#[test]
fn loopback_6_sparkd_workers_full_512_m2af_4plus12_exact_framing_concurrency_cancel_teardown() {
    // 1. Build full-width head_dim=512 16-head MoE layer weights
    let mut layers = BTreeMap::new();
    layers.insert(
        2u16,
        ReferenceLayerMoE {
            router_weight: (0..(16 * 2 * 512))
                .map(|i| ((i as f32) * 0.013).sin() * 0.05)
                .collect(),
            router_bias: vec![0.02f32; 16 * 2],
            experts: ReferenceExpertWeights::DenseF32 {
                gate_up: vec![vec![vec![0.015f32; 2 * 4 * 512]; 2]; 16],
                down: vec![vec![vec![0.015f32; 512 * 4]; 2]; 16],
            },
        },
    );
    let ref_moe = Arc::new(ReferenceCpuMoEExecutor {
        num_heads: 16,
        head_dim: 512,
        experts_per_head: 2,
        expert_inter: 4,
        top_k: 2,
        route_scale: 5.16,
        layers,
    });

    // 2. Plan 4+12 (2x RTX + 6 Sparks, wave_cap=4 across 12 rows -> 3 balanced waves!)
    let mut topo = ClusterTopology::rtx2_spark6_4plus12(AttentionPrecision::Fp8E4m3, 0);
    topo.wave_cap = 4;
    let plan = ExecutionPlan::build_full_magi2(topo, 12).unwrap();

    // 3. Spawn 6 real localhost TCP `magi2-sparkd` servers!
    let cluster = RunningSparkCluster::spawn_6_workers(&plan, Arc::clone(&ref_moe));

    // 4. Connect coordinator `NetworkFabricTransport` over live localhost TCP sockets to all 6 Sparks
    let transport = Arc::new(
        NetworkFabricTransport::connect_tcp(P2pTransportMode::StagedWireLoopback, &cluster.endpoints)
            .expect("coordinator connect to 6 sparkd sockets"),
    );

    // Ping every Spark worker over M2AC and verify static 2-head ownership masks!
    for s in 0..6u8 {
        let info = transport.spark_clients[&s].ping().unwrap();
        assert_eq!(info.rank, s);
        assert_eq!(info.world, 6);
        assert_eq!(info.owned_heads.len(), 2);
        assert_eq!(
            info.head_mask,
            plan.moe_assignment.head_mask_for(DeviceRank::Spark(s))
        );
    }

    let moe_exec = NetworkedSparkMoEExecutor::new(
        plan.clone(),
        Arc::clone(&transport),
        Some(Arc::clone(&ref_moe)),
        7701,
        0xCAFE_1605,
        42,
    );

    let split: Vec<u16> = (0..(12 * 16 * 512))
        .map(|i| f32_to_bf16_rne(((i as f32) * 0.019).sin() * 0.7))
        .collect();

    // Execute across 2 RTX origins x 6 live TCP Sparks x 3 balanced waves!
    let got = moe_exec.execute_layer(2, &split, 12, 16, 512, 4).unwrap();
    let expected = ref_moe.execute_layer(2, &split, 12, 16, 512, 4).unwrap();
    assert_eq!(got, expected, "live TCP 4+12 M2AF output must match oracle bitwise!");

    let tel = transport.telemetry();
    // 3 waves x 2 RTX origins x 6 Sparks = 36 round-trip M2AF exchanges = 72 verified 64B M2AF frames!
    assert_eq!(tel.m2af_verified_frames, 72);
    assert!(tel.depth3_slot_counts.iter().all(|&c| c > 0), "all 3 depth-3 slots must rotate");
    assert!(tel.p2p_moe_packets > 0, "4+12 RTX local heads must exchange via P2P");
    for s in 0..6u8 {
        assert_eq!(
            cluster.stats[&s].m2af_strict_frames_served.load(Ordering::Relaxed),
            6, // 3 waves x 2 RTX origins
            "spark{s} must serve 6 strict 64B M2AF frames"
        );
    }

    // 5. Verify FP8 Ulysses SP2 P2P wire compression > 1.9x over CudaP2pUlyssesTransport
    let attn_exec = NetworkedSparkAttentionExecutor::new(
        plan,
        Arc::clone(&transport),
        SinkMode::OnlineFused,
    );
    let q = vec![f32_to_bf16_rne(0.25); 32 * 64 * 128];
    let k = vec![f32_to_bf16_rne(0.15); 32 * 8 * 128];
    let v = vec![f32_to_bf16_rne(0.10); 32 * 8 * 128];
    let sinks = vec![0.0f32; 64];
    let attn_out = attn_exec
        .run_bidirectional_gqa(&AttentionCall {
            q_seq_bf16: &q,
            k_seq_bf16: &k,
            v_seq_bf16: &v,
            sinks_f32: &sinks,
            total_rows: 32,
            valid_rows: 32,
            num_heads_q: 64,
            num_heads_kv: 8,
            head_dim: 128,
            kv_cache_k_bf16: None,
            kv_cache_v_bf16: None,
            kv_cache_rows: 0,
            precision: AttentionPrecision::Fp8E4m3,
        })
        .unwrap();
    assert_eq!(attn_out.len(), q.len());
    let tel2 = transport.telemetry();
    let fp8_ratio = tel2.p2p_attn_raw_bf16_bytes as f64 / tel2.p2p_attn_wire_bytes as f64;
    assert!(
        fp8_ratio > 1.90,
        "FP8 Ulysses SP2 P2P wire codec must cut bytes >1.9x, got {fp8_ratio:.3}x"
    );

    // 6. Test mid-flight cancellation via M2AC CancelSession -> fail-closed rejection!
    transport
        .cancel_session_all(7701, "operator DELETE /v1/videos/job-1")
        .unwrap();
    let cancelled_res = moe_exec.execute_layer(2, &split, 12, 16, 512, 4);
    assert!(
        cancelled_res.is_err(),
        "cancelled session 7701 must fail closed across Spark workers"
    );

    // 7. Drop clients and cleanly shut down all 6 live worker server threads!
    drop(moe_exec);
    drop(attn_exec);
    drop(transport);
    cluster.shutdown_and_join();
}

#[test]
fn loopback_6_sparkd_workers_full_40_layer_4plus12_denoise_step_with_spark_attn_offload() {
    let geom = DitGeometry {
        num_layers: 40,
        hidden_size: 32,
        num_stream: 4,
        num_heads_q: 16,
        num_heads_kv: 8,
        head_dim: 16,
        rope_dim: 8,
        intermediate_size: 32,
        video_in_channels: 8,
        audio_in_channels: 12,
        text_in_channels: 16,
        num_modalities: 3,
        mm_layers: vec![0, 1, 38, 39],
        num_moe_heads: 16,
        moe_head_dim: 8,
        experts_per_head: 4,
        top_k: 2,
        route_scale: 5.16,
        expert_intermediate_size: 8,
        shared_intermediate_size: 8,
        modality_intermediate_size: 8,
        mm_mlp_chunk_rows: 4,
        moe_wave_cap: 4,
    };
    let (engine, ref_moe) = Magi2DitEngine::build_deterministic_test_engine(geom.clone()).unwrap();
    let ref_moe = Arc::new(ref_moe);

    let req = DenoiseRequest {
        seq_spec: SequenceBuildSpec {
            video_t: 2,
            video_h: 1,
            video_w: 2,
            audio_len: 2,
            text_len: 3,
            fps: 12.5,
            sp_world_size: 2,
            ref_standalone_audios: vec![],
            ref_images: vec![],
            ref_videos: vec![],
        },
        text_embeds_f32: vec![0.2f32; 3 * geom.text_in_channels],
        ref_features_f32: vec![],
        steps: 1,
        video_shift: 7.0,
        audio_shift: 3.0,
        seed: 1605,
        schedule: DenoiseScheduleKind::FlowEuler,
        guidance_scale: 1.0,
        uncond_text_embeds_f32: None,
        attention_precision: AttentionPrecision::Bf16,
        first_frame_f32: None,
        video_edit: None,
        audio_edit: None,
        initial_noise_override: None,
    };

    // Baseline single-rank CPU oracle
    let baseline = engine
        .denoise(
            &req,
            &ReferenceCpuAttentionExecutor {
                sink_mode: SinkMode::OnlineFused,
            },
            ref_moe.as_ref(),
            |_, _| true,
        )
        .unwrap();

    // 4+12 with 8 Spark-offloaded attention Q heads (4 KV groups on Sparks 0..3 via live M2AT!)
    let mut topo = ClusterTopology::rtx2_spark6_4plus12(AttentionPrecision::Bf16, 8);
    topo.wave_cap = 4;
    let plan = ExecutionPlan::build(topo, 9, 16, 8, 16, 16).unwrap();

    let cluster = RunningSparkCluster::spawn_6_workers(&plan, Arc::clone(&ref_moe));
    let transport = Arc::new(
        NetworkFabricTransport::connect_tcp(P2pTransportMode::StagedWireLoopback, &cluster.endpoints)
            .unwrap(),
    );
    let attn_exec = NetworkedSparkAttentionExecutor::new(
        plan.clone(),
        Arc::clone(&transport),
        SinkMode::OnlineFused,
    );
    let moe_exec = NetworkedSparkMoEExecutor::new(
        plan,
        Arc::clone(&transport),
        Some(Arc::clone(&ref_moe)),
        8802,
        0xBEEF_4012,
        99,
    );

    let res = engine.denoise(&req, &attn_exec, &moe_exec, |_, _| true).unwrap();
    // BITWISE IDENTICAL to single-rank oracle across all 40 layers (4 mm + 36 MoE) over 6 live TCP sockets!
    assert_eq!(res.video_latents_f32, baseline.video_latents_f32);
    assert_eq!(res.audio_latents_f32, baseline.audio_latents_f32);

    let tel = transport.telemetry();
    assert!(tel.p2p_attn_packets > 0);
    assert!(tel.rdma_attn_packets > 0, "M2AT Spark attention offload must execute over TCP");
    assert!(tel.rdma_moe_frames > 0, "36 MoE layers must execute across 6 live TCP Spark workers");
    for s in 0..6u8 {
        assert!(
            cluster.stats[&s].m2ax_frames_served.load(Ordering::Relaxed) >= 36,
            "spark{s} must serve all 36 MoE layers"
        );
    }
    for s in 0..4u8 {
        assert_eq!(
            cluster.stats[&s].m2at_attn_frames_served.load(Ordering::Relaxed),
            40,
            "spark{s} must serve M2AT attention across all 40 layers"
        );
    }

    drop(moe_exec);
    drop(attn_exec);
    drop(transport);
    cluster.shutdown_and_join();
}

#[test]
fn loopback_6_sparkd_workers_overlapped_vs_serialized_40_layer_bitwise_identical_and_packed_bridge() {
    use magi2_dit::cuda_dit::CudaClusterFabricCallbacks;
    use magi2_fabric::NetworkedCudaFabricBridge;

    // 1. 40-layer (4 mm_layers + 36 MoE layers) bitwise comparison: overlapped RTX+6xSpark MoE
    //    vs serialized RTX->6xSpark MoE vs single-rank CPU oracle!
    let geom = DitGeometry {
        num_layers: 40,
        hidden_size: 32,
        num_stream: 4,
        num_heads_q: 16,
        num_heads_kv: 8,
        head_dim: 16,
        rope_dim: 8,
        intermediate_size: 32,
        video_in_channels: 8,
        audio_in_channels: 12,
        text_in_channels: 16,
        num_modalities: 3,
        mm_layers: vec![0, 1, 38, 39],
        num_moe_heads: 16,
        moe_head_dim: 8,
        experts_per_head: 4,
        top_k: 2,
        route_scale: 5.16,
        expert_intermediate_size: 8,
        shared_intermediate_size: 8,
        modality_intermediate_size: 8,
        mm_mlp_chunk_rows: 4,
        moe_wave_cap: 4,
    };
    let (engine, ref_moe) = Magi2DitEngine::build_deterministic_test_engine(geom.clone()).unwrap();
    let ref_moe = Arc::new(ref_moe);

    let req = DenoiseRequest {
        seq_spec: SequenceBuildSpec {
            video_t: 2,
            video_h: 1,
            video_w: 2,
            audio_len: 2,
            text_len: 3,
            fps: 12.5,
            sp_world_size: 2,
            ref_standalone_audios: vec![],
            ref_images: vec![],
            ref_videos: vec![],
        },
        text_embeds_f32: vec![0.17f32; 3 * geom.text_in_channels],
        ref_features_f32: vec![],
        steps: 1,
        video_shift: 7.0,
        audio_shift: 3.0,
        seed: 2026,
        schedule: DenoiseScheduleKind::FlowEuler,
        guidance_scale: 1.0,
        uncond_text_embeds_f32: None,
        attention_precision: AttentionPrecision::Bf16,
        first_frame_f32: None,
        video_edit: None,
        audio_edit: None,
        initial_noise_override: None,
    };

    let mut topo = ClusterTopology::rtx2_spark6_4plus12(AttentionPrecision::Bf16, 0);
    topo.wave_cap = 4;
    let plan = ExecutionPlan::build(topo, 9, 16, 8, 16, 16).unwrap();

    let cluster = RunningSparkCluster::spawn_6_workers(&plan, Arc::clone(&ref_moe));
    let transport = Arc::new(
        NetworkFabricTransport::connect_tcp(P2pTransportMode::StagedWireLoopback, &cluster.endpoints)
            .unwrap(),
    );
    let attn_exec = ReferenceCpuAttentionExecutor {
        sink_mode: SinkMode::OnlineFused,
    };

    let moe_serialized = NetworkedSparkMoEExecutor::new(
        plan.clone(),
        Arc::clone(&transport),
        Some(Arc::clone(&ref_moe)),
        9101,
        0x5E51_0001,
        1,
    )
    .with_overlap_local_and_remote(false);

    let moe_overlapped = NetworkedSparkMoEExecutor::new(
        plan,
        Arc::clone(&transport),
        Some(Arc::clone(&ref_moe)),
        9102,
        0x5E51_0002,
        2,
    );
    assert!(moe_overlapped.overlap_local_and_remote);

    let res_oracle = engine
        .denoise(&req, &attn_exec, ref_moe.as_ref(), |_, _| true)
        .unwrap();
    let res_serial = engine
        .denoise(&req, &attn_exec, &moe_serialized, |_, _| true)
        .unwrap();
    let res_overlap = engine
        .denoise(&req, &attn_exec, &moe_overlapped, |_, _| true)
        .unwrap();

    // Exact bitwise equality across all 40 layers!
    assert_eq!(res_overlap.video_latents_f32, res_serial.video_latents_f32);
    assert_eq!(res_overlap.audio_latents_f32, res_serial.audio_latents_f32);
    assert_eq!(res_overlap.video_latents_f32, res_oracle.video_latents_f32);
    assert_eq!(res_overlap.audio_latents_f32, res_oracle.audio_latents_f32);

    drop(moe_serialized);
    drop(moe_overlapped);
    drop(transport);
    cluster.shutdown_and_join();

    // 2. Verify `NetworkedCudaFabricBridge::dispatch_remote_moe_wave_packed` (12 remote heads
    //    `0xFFF0` at full `head_dim = 512`) matches `dispatch_remote_moe_wave` bitwise!
    let mut layers512 = BTreeMap::new();
    layers512.insert(
        2u16,
        ReferenceLayerMoE {
            router_weight: (0..(16 * 2 * 512))
                .map(|i| ((i as f32) * 0.017).cos() * 0.04)
                .collect(),
            router_bias: vec![0.01f32; 16 * 2],
            experts: ReferenceExpertWeights::DenseF32 {
                gate_up: vec![vec![vec![0.012f32; 2 * 4 * 512]; 2]; 16],
                down: vec![vec![vec![0.012f32; 512 * 4]; 2]; 16],
            },
        },
    );
    let ref512 = Arc::new(ReferenceCpuMoEExecutor {
        num_heads: 16,
        head_dim: 512,
        experts_per_head: 2,
        expert_inter: 4,
        top_k: 2,
        route_scale: 5.16,
        layers: layers512,
    });
    let topo512 = ClusterTopology::rtx2_spark6_4plus12(AttentionPrecision::Bf16, 0);
    let plan512 = ExecutionPlan::build_full_magi2(topo512, 8).unwrap();
    let cluster512 = RunningSparkCluster::spawn_6_workers(&plan512, Arc::clone(&ref512));
    let transport512 = Arc::new(
        NetworkFabricTransport::connect_tcp(
            P2pTransportMode::StagedWireLoopback,
            &cluster512.endpoints,
        )
        .unwrap(),
    );
    let bridge = NetworkedCudaFabricBridge::new(
        plan512,
        Arc::clone(&transport512),
        0,
        9201,
        0xABCD_1234,
        7,
    );

    let rows = 6usize;
    let full_in: Vec<u16> = (0..(rows * 16 * 512))
        .map(|i| f32_to_bf16_rne(((i as f32) * 0.011).sin() * 0.6))
        .collect();
    let mut full_out = vec![0u16; full_in.len()];
    bridge
        .dispatch_remote_moe_wave(0, 2, 0, rows as u32, &full_in, &mut full_out)
        .unwrap();

    let remote_mask: u16 = 0xFFF0; // heads 4..15 (12 Spark heads)
    let mut packed_in = vec![0u16; rows * 12 * 512];
    for r in 0..rows {
        for lh in 0..12usize {
            let gh = lh + 4;
            let s = (r * 16 + gh) * 512;
            let d = (r * 12 + lh) * 512;
            packed_in[d..d + 512].copy_from_slice(&full_in[s..s + 512]);
        }
    }
    let mut packed_out = vec![0u16; packed_in.len()];
    bridge
        .dispatch_remote_moe_wave_packed(
            0,
            2,
            0,
            rows as u32,
            remote_mask,
            &packed_in,
            &mut packed_out,
        )
        .unwrap();

    for r in 0..rows {
        for lh in 0..12usize {
            let gh = lh + 4;
            let exp = &full_out[(r * 16 + gh) * 512..(r * 16 + gh + 1) * 512];
            let got = &packed_out[(r * 12 + lh) * 512..(r * 12 + lh + 1) * 512];
            assert_eq!(got, exp, "packed vs full remote MoE wave mismatch at row={r} head={gh}");
        }
    }

    drop(bridge);
    drop(transport512);
    cluster512.shutdown_and_join();
}
