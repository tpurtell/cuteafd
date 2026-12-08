//! The benchmark console-text override: a run allows token text on the
//! in-process console for as long as it holds the server (the lockout makes
//! the run's own synthetic prompts the only requests served) and clears it
//! when the run finishes or is cancelled.
//!
//! Its own binary: `ready()` seals the process-wide `context::loopback()`
//! (`src/context.rs`: `listen: OnceLock<SocketAddr>`, set once by `seal()`), and the
//! runner drives the run started here at that sealed address (`src/runner.rs`).
#[path = "all/common/mod.rs"] mod common;
use common::fast_rearmable_gated_engine;
use cuteafd_api::openai::{auth::ApiKey, router_with_console, ConsoleHub, NativeLimits, NativeRequest};
use cuteafd_bench::store::Store;
use serde_json::{json, Value};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;


/// True within `timeout` once `done` holds.
fn wait_until(timeout: Duration, mut done: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if done() { return true; }
        std::thread::sleep(Duration::from_millis(5));
    }
    done()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn runs_allow_console_text_and_clear_it_on_finish_and_cancel() {
    let (queue, receive) = mpsc::channel::<NativeRequest>(16);
    let (first_arrived, release_first, arm) = fast_rearmable_gated_engine(receive);
    // The server as launched without --console-text: text off by default.
    let hub = ConsoleHub::new(false);
    let router = router_with_console(queue, NativeLimits::default(), Arc::new(Mutex::new(Value::Null)),
        Duration::from_secs(5), hub.clone());
    let dir = tempfile::tempdir().unwrap();
    let bench = cuteafd_bench::Bench::new(Store::open(dir.path()).unwrap());
    bench.set_console(hub.clone());
    bench.set_api_key(ApiKey::new("integration-test-key").unwrap());
    let app = common::with_fake_token_count(cuteafd_bench::http::mount(router, bench.clone()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    cuteafd_bench::ready(&listener);
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        axum::serve(listener, app.into_make_service_with_connect_info::<std::net::SocketAddr>()).tcp_nodelay(true).await.unwrap();
    });
    tokio::task::spawn_blocking(move || {
        let agent = ureq::agent();
        let status = |id: &str| -> Value {
            agent.get(&format!("{base}/v1/bench/runs/{id}")).set("Authorization", "Bearer integration-test-key").call().unwrap().into_json().unwrap()
        };
        let start = || -> String {
            let started: Value = agent.post(&format!("{base}/v1/bench/runs")).set("Authorization", "Bearer integration-test-key").send_json(json!({"panels": ["structured"], "baseline": false}))
                .unwrap().into_json().unwrap();
            let id = started["id"].as_str().unwrap().to_string();
            let report = status(&id);
            assert_eq!(report["id"], id, "an accepted run must be visible immediately, without retries");
            id
        };
        // A run that is cancelled: text is allowed while it holds the server
        // and cleared once the cancel lands.
        arm.store(true, Ordering::SeqCst);
        let id = start();
        first_arrived.recv_timeout(Duration::from_secs(300)).unwrap();
        assert!(hub.text_enabled(), "a run must allow console text");
        agent.post(&format!("{base}/v1/bench/runs/{id}/cancel")).set("Authorization", "Bearer integration-test-key").call().unwrap();
        let _ = release_first.send(());
        assert!(wait_until(Duration::from_secs(300), || !hub.text_enabled()), "text stayed on after cancel");
        let report = status(&id);
        assert_eq!(report["status"], "cancelled", "{report:#}");
        // The server lock lifts after the text is cleared; a new run is Busy until it does.
        let idle = wait_until(Duration::from_secs(300), || {
            let server: Value = agent.get(&format!("{base}/v1/bench/status")).set("Authorization", "Bearer integration-test-key").call().unwrap().into_json().unwrap();
            server["active"].is_null()
        });
        assert!(idle, "the cancelled run stayed active");
        // A run that finishes clears it the same way.
        // Its first request is held too, so the run is provably still in flight
        // when text is checked, then released to finish.
        arm.store(true, Ordering::SeqCst);
        let id = start();
        first_arrived.recv_timeout(Duration::from_secs(300)).unwrap();
        assert!(hub.text_enabled(), "a run must allow console text");
        let _ = release_first.send(());
        let finished = wait_until(Duration::from_secs(300), || {
            !matches!(status(&id)["status"].as_str(), Some("running"))
        });
        assert!(finished, "the run did not finish");
        let report = status(&id);
        assert_eq!(report["status"], "done", "{report:#}");
        assert!(wait_until(Duration::from_secs(300), || !hub.text_enabled()),
            "text stayed on after the run finished");
    }).await.unwrap();
}
