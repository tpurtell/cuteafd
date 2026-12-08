//! The runner end to end against a fake engine behind the real OpenAI router:
//! a share run over loopback completes, exports render, and other clients get
//! 503 + Retry-After while it runs.
//!
//! Its own binary: `ready()` seals the process-wide `context::loopback()`
//! (`src/context.rs`: `listen: OnceLock<SocketAddr>`, set once by `seal()`), and the
//! runner drives the run started here at that sealed address (`src/runner.rs`).
#[path = "all/common/mod.rs"] mod common;
use common::fast_gated_engine;
use cuteafd_api::openai::{auth::ApiKey, router_with_console, ConsoleHub, NativeLimits, NativeRequest};
use cuteafd_bench::report::RunStatus;
use cuteafd_bench::store::Store;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn share_run_completes_and_locks_out_other_clients() {
    let dir = tempfile::tempdir().unwrap();
    // This fake engine has no checkpoint/reference. Make that explicit so
    // the quick fidelity panel refuses locally instead of downloading a real
    // dataset or depending on a host's persisted fidelity cache.
    cuteafd_bench::context::set(cuteafd_bench::context::ServerContext {
        snapshot: Some(dir.path().join("no-engine-snapshot")),
        ..Default::default()
    });
    let (queue, receive) = mpsc::channel::<NativeRequest>(16);
    let release = fast_gated_engine(receive);
    let router = router_with_console(queue, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
        Duration::from_secs(5), ConsoleHub::disabled());
    let bench = cuteafd_bench::Bench::new(Store::open(dir.path()).unwrap());
    bench.set_api_key(ApiKey::new("integration-test-key").unwrap());
    let app = common::with_fake_token_count(cuteafd_bench::http::mount(router, bench.clone()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    cuteafd_bench::ready(&listener);
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        axum::serve(listener, app.into_make_service_with_connect_info::<std::net::SocketAddr>()).tcp_nodelay(true).await.unwrap();
    });
    let base2 = base.clone();
    let outcome = tokio::task::spawn_blocking(move || {
        let agent = ureq::agent();
        let started: Value = agent.post(&format!("{base2}/v1/bench/runs")).set("Authorization", "Bearer integration-test-key").send_json(json!({"profile": "share", "fabric": false}))
            .unwrap().into_json().unwrap();
        let id = started["id"].as_str().unwrap().to_string();
        // A second run is refused while one is active.
        let busy = agent.post(&format!("{base2}/v1/bench/runs")).set("Authorization", "Bearer integration-test-key").send_json(json!({"profile": "share", "fabric": false}));
        assert!(matches!(busy, Err(ureq::Error::Status(409, _))));
        // Other clients are locked out with Retry-After.
        let chat = agent.post(&format!("{base2}/v1/chat/completions")).set("Authorization", "Bearer integration-test-key").send_json(json!({
            "model": "deepseek-ai/DeepSeek-V4.1-Flash", "messages": [{"role": "user", "content": "hi"}]}));
        match chat {
            Err(ureq::Error::Status(503, response)) => assert!(response.header("retry-after").is_some()),
            other => panic!("expected 503, got {:?}", other.map(|r| r.status())),
        }
        // Status says what runs.
        let status: Value = agent.get(&format!("{base2}/v1/bench/status")).set("Authorization", "Bearer integration-test-key").call().unwrap().into_json().unwrap();
        assert_eq!(status["active"]["id"], id.as_str());
        // Release the fake engine only after checking the active-run lockout;
        // asserting timing based on synthetic per-token sleeps is unnecessary.
        release.send(()).unwrap();
        // Completion is the contract. The fake engine has many timed
        // requests; under parallel gates a fixed 600 polls can expire while
        // they are still making progress. Keep a finite hang guard.
        let deadline = Instant::now() + Duration::from_secs(180);
        loop {
            let report: Value = agent.get(&format!("{base2}/v1/bench/runs/{id}")).set("Authorization", "Bearer integration-test-key").call().unwrap().into_json().unwrap();
            if !matches!(report["status"].as_str(), Some("running")) {
                return (id, report);
            }
            assert!(Instant::now() < deadline, "the run did not finish");
            std::thread::sleep(Duration::from_millis(10));
        }
    }).await.unwrap();
    let (id, report) = outcome;
    assert_eq!(report["status"], "done", "{report:#}");
    assert_eq!(report["prompt_content"], "realistic-v1");
    let mut historical = report.clone();
    historical.as_object_mut().unwrap().remove("prompt_content");
    let historical: cuteafd_bench::report::Report = serde_json::from_value(historical).unwrap();
    assert!(historical.prompt_content.is_none());
    let report: cuteafd_bench::report::Report = serde_json::from_value(report).unwrap();
    assert_eq!(report.status, RunStatus::Done);
    let baseline = report.baseline.as_ref().expect("baseline");
    assert_eq!(baseline.card.decode.len(), 3);
    assert!(baseline.card.decode.iter().all(|d| d.tok_s > 0.0), "{:?}", baseline.card.decode);
    assert_eq!(baseline.card.concurrency.iter().map(|point| point.width).collect::<Vec<_>>(), vec![1, 4, 8]);
    let code = baseline.card.decode_of("code").unwrap();
    let c1 = baseline.card.concurrent_at(1).unwrap();
    assert!((c1.aggregate_tok_s - code.tok_s).abs() < 1e-9);
    assert_eq!(c1.runs[0].timing, code.runs[0]);
    assert_eq!(c1.per_stream_median_tok_s, code.tok_s);
    let prefill = baseline.card.prefill.as_ref().unwrap();
    assert_eq!(prefill.requested_tokens, 8192);
    assert_eq!(prefill.prompt_tokens, 8192);
    let tail = baseline.card.prefill_tail.as_ref().unwrap();
    assert_eq!(tail.requested_tokens, 8296);
    assert_eq!(tail.prompt_tokens, 8296);
    assert_eq!(tail.shape.as_ref().unwrap(), &cuteafd_bench::report::PrefillShape {
        unit_rows: 2752, full_units: 3, tail_rows: 40,
    });
    assert_eq!(baseline.quality.checks.len(), 5, "{:?}", baseline.quality.checks);
    // Exports of the stored run, and the lock lifted.
    let base3 = base.clone();
    tokio::task::spawn_blocking(move || {
        let agent = ureq::agent();
        for file in ["report.svg", "card.svg", "panel-baseline.svg", "report.json", "card.png"] {
            let response = agent.get(&format!("{base3}/v1/bench/runs/{id}/{file}")).set("Authorization", "Bearer integration-test-key").call().unwrap();
            assert_eq!(response.status(), 200, "{file}");
        }
        // The lock lifts once the progress ticker has joined, shortly after the stored status turns done.
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            let status: Value = agent.get(&format!("{base3}/v1/bench/status")).set("Authorization", "Bearer integration-test-key").call().unwrap().into_json().unwrap();
            if status["active"].is_null() { break; }
            assert!(Instant::now() < deadline, "the run stayed active");
            std::thread::sleep(Duration::from_millis(10));
        }
        let runs: Value = agent.get(&format!("{base3}/v1/bench/runs")).set("Authorization", "Bearer integration-test-key").call().unwrap().into_json().unwrap();
        assert_eq!(runs["runs"].as_array().unwrap().len(), 1);
    }).await.unwrap();
}
