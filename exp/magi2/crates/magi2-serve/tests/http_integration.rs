//! Comprehensive HTTP integration tests for `magi2-serve`:
//! 1. Fail-closed `ProductionMagi2Backend` (HTTP 503 when weights / M2CP / GPU absent; zero silent fallbacks).
//! 2. `POST /v1/videos` (T2V & I2V, JSON + `multipart/form-data`, `540p`/`720p`, `12.5`/`25` fps,
//!    `attention_precision`, `schedule`, multi-chunk KV cache, async progress + ETA, streaming MP4).
//! 3. `POST /v1/videos/edits` (native masked `StreamEdit`, temporal & spatial masks, bit-for-bit
//!    preservation of unmasked video & audio latents, strict HTTP 400 validation).
//! 4. Bounded job queue backpressure (`429 Too Many Requests`) and clean mid-flight cancellation (`DELETE`).
//! 5. End-to-end streaming MP4 produced by a live `M2CP` v1 companion UNIX socket server.

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use http_body_util::BodyExt;
use magi2_core::quant_attn::AttentionPrecision;
use magi2_fabric::ClusterTopology;
use magi2_serve::m2cp::{
    encode_m2cp_frame, read_m2cp_frame, M2cpDecodeRequest, M2cpDecodeResponse, KIND_DECODE,
    KIND_PING, KIND_REPLY_FLAG,
};
use magi2_serve::{
    build_router, AppState, HealthResponse, MockFabricServeBackend, ProductionMagi2Backend,
    ServeConfig, VideoDeleteResponse, VideoJobResponse, VideoJobStatus, VideoListResponse,
};
use serde_json::json;
use std::io::Write;
use std::os::unix::net::UnixListener;
use std::sync::Arc;
use std::time::Duration;
use tower::ServiceExt;

async fn send_json(
    router: &axum::Router,
    method: Method,
    uri: &str,
    payload: Option<serde_json::Value>,
) -> (StatusCode, bytes::Bytes, axum::http::HeaderMap) {
    let mut builder = Request::builder().method(method).uri(uri);
    let body = if let Some(val) = payload {
        builder = builder.header(header::CONTENT_TYPE, "application/json");
        Body::from(serde_json::to_vec(&val).unwrap())
    } else {
        Body::empty()
    };
    let resp = router.clone().oneshot(builder.body(body).unwrap()).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, bytes, headers)
}

async fn poll_until_terminal(router: &axum::Router, id: &str) -> VideoJobResponse {
    for _ in 0..1500 {
        let (st, bytes, _) = send_json(router, Method::GET, &format!("/v1/videos/{id}"), None).await;
        assert_eq!(st, StatusCode::OK);
        let job: VideoJobResponse = serde_json::from_slice(&bytes).unwrap();
        if matches!(
            job.status,
            VideoJobStatus::Completed | VideoJobStatus::Failed | VideoJobStatus::Cancelled
        ) {
            return job;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("job {id} did not reach terminal state in time");
}

#[tokio::test]
async fn production_backend_fails_closed_when_weights_m2cp_or_gpu_absent() {
    let tmp = tempfile::tempdir().unwrap();
    let topo = ClusterTopology::rtx2_spark6_4plus12(AttentionPrecision::Fp8E4m3, 0);
    let backend = Arc::new(ProductionMagi2Backend::new(
        Some(tmp.path().join("nonexistent-weights")),
        None,
        false,
        topo,
    ));
    let state = AppState::new(
        ServeConfig {
            storage_dir: tmp.path().join("store"),
            max_queued_jobs: 4,
            default_attention_precision: AttentionPrecision::Fp8E4m3,
        },
        backend,
    );
    let router = build_router(state);

    let (st, body, _) = send_json(&router, Method::GET, "/healthz", None).await;
    assert_eq!(st, StatusCode::OK);
    let health: HealthResponse = serde_json::from_slice(&body).unwrap();
    assert!(!health.ready);
    assert!(health.detail.unwrap().contains("does not exist"));

    // POST /v1/videos MUST fail closed with 503 Service Unavailable (zero silent fallback!)
    let (st_v, _, _) = send_json(
        &router,
        Method::POST,
        "/v1/videos",
        Some(json!({ "prompt": "a train crossing snowy mountains" })),
    )
    .await;
    assert_eq!(st_v, StatusCode::SERVICE_UNAVAILABLE);

    // POST /v1/videos/edits MUST also fail closed with 503 Service Unavailable!
    let (st_e, _, _) = send_json(
        &router,
        Method::POST,
        "/v1/videos/edits",
        Some(json!({
            "prompt": "change sky to sunset",
            "video_noise_mask": 0.5
        })),
    )
    .await;
    assert_eq!(st_e, StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn post_videos_t2v_i2v_multipart_progress_and_mp4_streaming() {
    let tmp = tempfile::tempdir().unwrap();
    let topo = ClusterTopology::rtx2_spark6_4plus12(AttentionPrecision::Fp8E4m3, 8);
    let backend = Arc::new(MockFabricServeBackend::new(topo, None));
    let state = AppState::new(
        ServeConfig {
            storage_dir: tmp.path().join("store"),
            max_queued_jobs: 8,
            default_attention_precision: AttentionPrecision::Fp8E4m3,
        },
        backend,
    );
    let router = build_router(state);

    // 1. JSON T2V with 720p @ 12.5fps, FP8 attention, UniPC schedule, 2 autoregressive chunks!
    let (st, body, _) = send_json(
        &router,
        Method::POST,
        "/v1/videos",
        Some(json!({
            "prompt": "cinematic neon rain over Tokyo alley",
            "resolution": "720p",
            "aspect_ratio": "16:9",
            "fps": 12.5,
            "seconds": 4.0,
            "steps": 2,
            "seed": 123,
            "guidance_scale": 1.5,
            "schedule": "flow_unipc",
            "attention_precision": "fp8_e4m3",
            "chunks": 2
        })),
    )
    .await;
    assert_eq!(st, StatusCode::ACCEPTED);
    let created: VideoJobResponse = serde_json::from_slice(&body).unwrap();
    assert_eq!(created.status, VideoJobStatus::Queued);
    assert_eq!(created.size, "1280x720");
    assert_eq!(created.attention_precision, AttentionPrecision::Fp8E4m3);

    let done = poll_until_terminal(&router, &created.id).await;
    assert_eq!(done.status, VideoJobStatus::Completed, "err={:?}", done.error);
    assert_eq!(done.progress, 100);
    assert_eq!(done.current_step, 4); // 2 steps x 2 chunks
    assert!(done.output_bytes.unwrap() > 24);

    // Stream MP4 content
    let (st_c, mp4_bytes, headers) = send_json(
        &router,
        Method::GET,
        &format!("/v1/videos/{}/content", created.id),
        None,
    )
    .await;
    assert_eq!(st_c, StatusCode::OK);
    assert_eq!(headers.get(header::CONTENT_TYPE).unwrap(), "video/mp4");
    assert_eq!(&mp4_bytes[4..8], b"ftyp");

    // 2. Multipart I2V upload with 540p @ 25fps + NVFP4 attention precision!
    let boundary = "----Magi2TestBoundary77";
    let mut mp_body = Vec::new();
    for (k, v) in [
        ("prompt", "ocean waves shimmering at dawn"),
        ("resolution", "540p"),
        ("fps", "25"),
        ("steps", "2"),
        ("attention_precision", "nvfp4"),
    ] {
        mp_body.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n")
                .as_bytes(),
        );
    }
    mp_body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"input_reference\"; filename=\"frame0.png\"\r\nContent-Type: image/png\r\n\r\n"
        )
        .as_bytes(),
    );
    mp_body.extend_from_slice(b"\x89PNG\r\n\x1a\nMOCKPNG");
    mp_body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

    let req = Request::builder()
        .method(Method::POST)
        .uri("/v1/videos")
        .header(
            header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(Body::from(mp_body))
        .unwrap();
    let resp = router.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::ACCEPTED);
    let i2v_created: VideoJobResponse =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(i2v_created.size, "896x512");
    assert_eq!(i2v_created.attention_precision, AttentionPrecision::Nvfp4);
    let i2v_done = poll_until_terminal(&router, &i2v_created.id).await;
    assert_eq!(i2v_done.status, VideoJobStatus::Completed);

    // GET /v1/videos lists both jobs
    let (st_l, list_bytes, _) = send_json(&router, Method::GET, "/v1/videos", None).await;
    assert_eq!(st_l, StatusCode::OK);
    let list: VideoListResponse = serde_json::from_slice(&list_bytes).unwrap();
    assert_eq!(list.data.len(), 2);
}

#[tokio::test]
async fn post_videos_edits_native_stream_edit_preserves_unmasked_latents_bitwise() {
    let tmp = tempfile::tempdir().unwrap();
    let topo = ClusterTopology::rtx1_spark6_0plus16(AttentionPrecision::Bf16, 4);
    let backend = Arc::new(MockFabricServeBackend::new(topo, None));
    let state = AppState::new(
        ServeConfig {
            storage_dir: tmp.path().join("store"),
            max_queued_jobs: 4,
            default_attention_precision: AttentionPrecision::Bf16,
        },
        backend,
    );
    let router = build_router(state);

    // 1. Reject invalid boolean / out-of-range masks and first_frame+mask conflict with HTTP 400!
    let (st_bad1, _, _) = send_json(
        &router,
        Method::POST,
        "/v1/videos/edits",
        Some(json!({ "prompt": "edit", "video_noise_mask": [true, false] })),
    )
    .await;
    assert_eq!(st_bad1, StatusCode::BAD_REQUEST);

    let (st_bad2, _, _) = send_json(
        &router,
        Method::POST,
        "/v1/videos/edits",
        Some(json!({ "prompt": "edit", "video_noise_mask": 1.2 })),
    )
    .await;
    assert_eq!(st_bad2, StatusCode::BAD_REQUEST);

    let (st_bad3, _, _) = send_json(
        &router,
        Method::POST,
        "/v1/videos/edits",
        Some(json!({
            "prompt": "edit",
            "first_frame_path": "/tmp/f0.png",
            "video_noise_mask": 0.5
        })),
    )
    .await;
    assert_eq!(st_bad3, StatusCode::BAD_REQUEST);

    // 2. Valid temporal & spatial latent mask (latent_t=2, latent_h=2, latent_w=2 -> 8 video tokens, 4 audio tokens)
    //    Mix r=0.0 (preserved bit-for-bit!), r=0.5 (partial), r=1.0 (full generation)
    let (st, body, _) = send_json(
        &router,
        Method::POST,
        "/v1/videos/edits",
        Some(json!({
            "prompt": "replace jacket color with crimson velvet",
            "resolution": "540p",
            "fps": 25.0,
            "steps": 3,
            "seed": 77,
            "attention_precision": "fp8_e4m3",
            "video_noise_mask": {
                "noise": [
                    [[0.0, 0.0], [0.5, 1.0]],
                    [[0.0, 1.0], [1.0, 0.0]]
                ],
                "alpha": [
                    [[0.0, 0.0], [0.5, 1.0]],
                    [[0.0, 1.0], [1.0, 0.0]]
                ]
            },
            "audio_noise_mask": [0.0, 1.0, 0.25, 0.0],
            "edit_feather_px": 4
        })),
    )
    .await;
    assert_eq!(st, StatusCode::ACCEPTED);
    let created: VideoJobResponse = serde_json::from_slice(&body).unwrap();
    assert_eq!(created.kind, "edit");

    let done = poll_until_terminal(&router, &created.id).await;
    assert_eq!(done.status, VideoJobStatus::Completed, "err={:?}", done.error);
    let summary = done.stream_edit_summary.expect("must report StreamEdit summary");
    assert_eq!(summary.video_preserved_tokens, 4);
    assert_eq!(summary.video_generated_tokens, 3);
    assert_eq!(summary.video_partial_tokens, 1);
    assert_eq!(summary.audio_preserved_tokens, 2);
    assert_eq!(summary.audio_generated_tokens, 1);
    assert_eq!(summary.audio_partial_tokens, 1);
    assert!(summary.unmasked_video_bitwise_exact);
    assert!(summary.unmasked_audio_bitwise_exact);
}

#[tokio::test]
async fn bounded_job_queue_enforces_429_and_delete_cancels_inflight_job_cleanly() {
    let tmp = tempfile::tempdir().unwrap();
    let topo = ClusterTopology::rtx2_spark6_4plus12(AttentionPrecision::Bf16, 0);
    // Slow step delay so we deterministically observe in-progress ETA, queue backpressure, and cancellation!
    let backend = Arc::new(MockFabricServeBackend::new(topo, None).with_step_delay_ms(60));
    let state = AppState::new(
        ServeConfig {
            storage_dir: tmp.path().join("store"),
            max_queued_jobs: 1,
            default_attention_precision: AttentionPrecision::Bf16,
        },
        backend,
    );
    let router = build_router(state);

    let (st1, b1, _) = send_json(
        &router,
        Method::POST,
        "/v1/videos",
        Some(json!({ "prompt": "slow job 1", "steps": 6 })),
    )
    .await;
    assert_eq!(st1, StatusCode::ACCEPTED);
    let job1: VideoJobResponse = serde_json::from_slice(&b1).unwrap();

    // Second job MUST be rejected immediately with 429 Too Many Requests!
    let (st2, _, _) = send_json(
        &router,
        Method::POST,
        "/v1/videos",
        Some(json!({ "prompt": "overflow job 2", "steps": 2 })),
    )
    .await;
    assert_eq!(st2, StatusCode::TOO_MANY_REQUESTS);

    // Content before completion MUST return 409 Conflict
    let (st_early, _, _) = send_json(
        &router,
        Method::GET,
        &format!("/v1/videos/{}/content", job1.id),
        None,
    )
    .await;
    assert_eq!(st_early, StatusCode::CONFLICT);

    // Wait briefly for job1 to advance >= 1 step so ETA is populated, then DELETE to cancel cleanly!
    tokio::time::sleep(Duration::from_millis(90)).await;
    let (st_del, del_bytes, _) = send_json(
        &router,
        Method::DELETE,
        &format!("/v1/videos/{}", job1.id),
        None,
    )
    .await;
    assert_eq!(st_del, StatusCode::OK);
    let del: VideoDeleteResponse = serde_json::from_slice(&del_bytes).unwrap();
    assert!(del.deleted && del.cancelled);

    let final_j1 = poll_until_terminal(&router, &job1.id).await;
    assert_eq!(final_j1.status, VideoJobStatus::Cancelled);

    // Content after cancellation MUST return 410 Gone
    let (st_gone, _, _) = send_json(
        &router,
        Method::GET,
        &format!("/v1/videos/{}/content", job1.id),
        None,
    )
    .await;
    assert_eq!(st_gone, StatusCode::GONE);
}

#[tokio::test]
async fn streaming_mp4_from_live_m2cp_companion_over_unix_socket() {
    let tmp = tempfile::tempdir().unwrap();
    let sock_path = tmp.path().join("m2cp_test.sock");
    let listener = UnixListener::bind(&sock_path).unwrap();

    // Spawn an in-process M2CP v1 server mimicking `magi2-companion` KIND_PING + KIND_DECODE!
    let expected_mp4 = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isommp41M2CP_COMPANION_STREAM_OK".to_vec();
    let mp4_for_srv = expected_mp4.clone();
    let srv_handle = std::thread::spawn(move || {
        for _ in 0..2 {
            let (mut stream, _) = listener.accept().unwrap();
            let (kind, json_bytes, _payload) = read_m2cp_frame(&mut stream).unwrap();
            match kind {
                KIND_PING => {
                    let rep = serde_json::to_vec(&json!({"status": "ok", "mock": true})).unwrap();
                    let frame = encode_m2cp_frame(KIND_PING | KIND_REPLY_FLAG, &rep, &[]).unwrap();
                    stream.write_all(&frame).unwrap();
                }
                KIND_DECODE => {
                    let dec: M2cpDecodeRequest = serde_json::from_slice(&json_bytes).unwrap();
                    std::fs::write(&dec.output_mp4_path, &mp4_for_srv).unwrap();
                    let rep = M2cpDecodeResponse {
                        output_mp4_path: dec.output_mp4_path,
                        decoded_frames: 5,
                        output_frames: 5,
                        duration_s: 0.4,
                        bytes_written: mp4_for_srv.len() as u64,
                    };
                    let rep_bytes = serde_json::to_vec(&rep).unwrap();
                    let frame =
                        encode_m2cp_frame(KIND_DECODE | KIND_REPLY_FLAG, &rep_bytes, &[]).unwrap();
                    stream.write_all(&frame).unwrap();
                }
                other => panic!("unexpected M2CP kind {other}"),
            }
        }
    });

    let ep = format!("unix://{}", sock_path.display());
    let topo = ClusterTopology::rtx2_spark6_4plus12(AttentionPrecision::Fp8E4m3, 0);
    let backend = Arc::new(MockFabricServeBackend::new(topo, Some(ep)));
    let state = AppState::new(
        ServeConfig {
            storage_dir: tmp.path().join("store"),
            max_queued_jobs: 4,
            default_attention_precision: AttentionPrecision::Fp8E4m3,
        },
        backend,
    );
    let router = build_router(state);

    let (st, b, _) = send_json(
        &router,
        Method::POST,
        "/v1/videos",
        Some(json!({ "prompt": "companion mux test", "steps": 1 })),
    )
    .await;
    assert_eq!(st, StatusCode::ACCEPTED);
    let created: VideoJobResponse = serde_json::from_slice(&b).unwrap();
    let done = poll_until_terminal(&router, &created.id).await;
    assert_eq!(done.status, VideoJobStatus::Completed, "err={:?}", done.error);

    let (st_c, body_c, headers_c) = send_json(
        &router,
        Method::GET,
        &format!("/v1/videos/{}/content", created.id),
        None,
    )
    .await;
    assert_eq!(st_c, StatusCode::OK);
    assert_eq!(headers_c.get(header::CONTENT_TYPE).unwrap(), "video/mp4");
    assert_eq!(body_c.as_ref(), expected_mp4.as_slice());

    srv_handle.join().unwrap();
}

#[tokio::test]
async fn production_cuda_backend_preflight_fails_closed_cleanly() {
    let tmp = tempfile::tempdir().unwrap();
    let topo = ClusterTopology::rtx2_spark6_4plus12(AttentionPrecision::Fp8E4m3, 0);
    let backend = Arc::new(ProductionMagi2Backend::with_cuda_backend(
        tmp.path().join("missing-checkpoint"),
        tmp.path().join("missing-programs"),
        None,
        vec![0, 1],
        (0..6).map(|s| format!("127.0.0.1:{}", 9100 + s)).collect(),
        topo,
        120,
    ));
    let state = AppState::new(
        ServeConfig {
            storage_dir: tmp.path().join("store"),
            max_queued_jobs: 4,
            default_attention_precision: AttentionPrecision::Fp8E4m3,
        },
        backend,
    );
    let router = build_router(state);

    let (st, body, _) = send_json(&router, Method::GET, "/healthz", None).await;
    assert_eq!(st, StatusCode::OK);
    let health: HealthResponse = serde_json::from_slice(&body).unwrap();
    assert_eq!(health.backend, "production_magi2_cuda_afd");
    assert!(!health.ready);
    assert!(health.detail.unwrap().contains("CudaMagi2Backend preflight failed"));

    let (st_post, _, _) = send_json(
        &router,
        Method::POST,
        "/v1/videos",
        Some(json!({ "prompt": "fail closed check" })),
    )
    .await;
    assert_eq!(st_post, StatusCode::SERVICE_UNAVAILABLE);
}
