//! Shared fixtures for the bench integration tests: a fake engine behind the
//! real OpenAI router that streams 2 ms tokens and answers benchmark probes
//! with fake rows.
use cuteafd_api::openai::{InferenceChunk, InferenceFinishReason, NativeRequest, PromptUsage};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;

/// Count the same character-tokenized, thinking-off single-user template as the fake
/// worker. Use the checked-in renderer fixture rather than guessing its overhead.
pub fn with_fake_token_count(router: axum::Router) -> axum::Router {
    async fn count(axum::Json(body): axum::Json<serde_json::Value>) -> axum::Json<serde_json::Value> {
        static OVERHEAD: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-api/tests/fixtures/v41-encoding/deepseek-v4.1-flash.json")).unwrap();
        let case = fixture["cases"].as_array().unwrap().iter().find(|case| {
            case["request"]["messages"].as_array().is_some_and(|messages| messages.len() == 1
                && messages[0]["role"] == "user" && messages[0]["content"] == "hello")
                && case["request"]["thinking"]["type"] == "disabled"
        }).expect("single-user thinking-off template fixture");
            case["prompt"].as_str().unwrap().chars().count() - "hello".chars().count()
        });
        assert_eq!(body["messages"].as_array().unwrap().len(), 1);
        assert_eq!(body["thinking"]["type"], "disabled");
        let overhead = *OVERHEAD;
        axum::Json(serde_json::json!({"input_tokens": overhead + body["messages"][0]["content"].as_str().unwrap().chars().count(),
            "exact_token_count": true}))
    }
    // Stands in for the server's exact chat count, which needs a tokenizer
    // snapshot these routers do not load.
    axum::Router::new().route("/v1/bench/count_tokens", axum::routing::post(count)).fallback_service(router)
}

/// A worker that streams 2 ms tokens and honours probes with fake rows.
#[allow(dead_code)]
pub fn fake_engine(receive: mpsc::Receiver<NativeRequest>) {
    fake_engine_with_timing(receive, Duration::from_millis(2), 48, None, None);
}

/// Fast worker with zero per-token sleep for tests that exercise request ordering,
/// console-text toggling, or sweep hooks rather than synthetic token pacing.
#[allow(dead_code)]
pub fn fast_engine(receive: mpsc::Receiver<NativeRequest>) {
    fake_engine_with_timing(receive, Duration::ZERO, 8, None, None);
}

/// The runner contract needs completion and report data, not a fake token
/// speed curve. A first-request gate establishes the active-run premise
/// deterministically; subsequent tokens need no per-token sleep. Other tests
/// continue using fake_engine() and its timed stream.
#[allow(dead_code)]
pub fn fast_gated_engine(receive: mpsc::Receiver<NativeRequest>) -> std::sync::mpsc::Sender<()> {
    let (release, first_request) = std::sync::mpsc::channel();
    fake_engine_with_timing(receive, Duration::ZERO, 8, Some(first_request), None);
    release
}

/// Like [`fast_gated_engine`], plus a signal sent as soon as the first request
/// reaches the worker so shutdown/cancel tests can fire deterministically with no sleep.
#[allow(dead_code)]
pub fn fast_signalled_gated_engine(
    receive: mpsc::Receiver<NativeRequest>,
) -> (std::sync::mpsc::Receiver<()>, std::sync::mpsc::Sender<()>) {
    let (arrived_tx, arrived_rx) = std::sync::mpsc::channel();
    let (release_tx, first_request) = std::sync::mpsc::channel();
    fake_engine_with_timing(receive, Duration::ZERO, 8, Some(first_request), Some(arrived_tx));
    (arrived_rx, release_tx)
}

/// A fast worker whose next request is held on demand: `arm.store(true)` before a run
/// starts holds that run's first request (signalled on the returned receiver) until a
/// unit is sent on the returned sender. Every run can then be observed in flight with
/// no timing assumption, however long the test thread is descheduled.
#[allow(dead_code)]
pub fn fast_rearmable_gated_engine(
    mut receive: mpsc::Receiver<NativeRequest>,
) -> (std::sync::mpsc::Receiver<()>, std::sync::mpsc::Sender<()>, Arc<AtomicBool>) {
    let (arrived_tx, arrived_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let arm = Arc::new(AtomicBool::new(false));
    let (inner_tx, inner_rx) = mpsc::channel::<NativeRequest>(16);
    fake_engine_with_timing(inner_rx, Duration::ZERO, 8, None, None);
    let armed = arm.clone();
    std::thread::spawn(move || {
        while let Some(job) = receive.blocking_recv() {
            if armed.swap(false, Ordering::SeqCst) {
                let _ = arrived_tx.send(());
                // Dropping the test sender on panic also releases the worker.
                if release_rx.recv().is_err() { return; }
            }
            if inner_tx.blocking_send(job).is_err() { return; }
        }
    });
    (arrived_rx, release_tx, arm)
}

fn fake_engine_with_timing(
    mut receive: mpsc::Receiver<NativeRequest>,
    token_delay: Duration,
    max_fake_tokens: usize,
    mut first_request: Option<std::sync::mpsc::Receiver<()>>,
    mut first_arrived: Option<std::sync::mpsc::Sender<()>>,
) {
    cuteafd_bench::context::set_resolved("prefill-units", "2752");
    std::thread::spawn(move || {
        while let Some(job) = receive.blocking_recv() {
            if let Some(arrived) = first_arrived.take() {
                let _ = arrived.send(());
            }
            if let Some(gate) = first_request.take() {
                // Dropping the test sender on panic also releases the worker.
                if gate.recv().is_err() { return; }
            }
            std::thread::spawn(move || {
                let ids: Vec<u32> = job.probe.as_ref().and_then(|p| p.spec.prompt_ids.clone())
                    .unwrap_or_else(|| job.prompt.chars().map(u32::from).collect());
                if let Some(probe) = &job.probe {
                    probe.admitted("fake", &ids, 0);
                }
                let _ = job.events.send(Ok(InferenceChunk::Ready { system_fingerprint: None,
                    prompt_usage: PromptUsage { prompt_tokens: ids.len(), prompt_cache_hit_tokens: 0 } }));
                if let Some(probe) = &job.probe {
                    let logits: Vec<f32> = (0..64).map(|v| ((v * 31 + ids.len()) % 17) as f32).collect();
                    if let Some(from) = probe.scoring() {
                        for p in from..ids.len() {
                            probe.row(p, &logits);
                        }
                        let _ = job.events.send(Ok(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length }));
                        return;
                    }
                    if probe.spec.record_first {
                        probe.row(ids.len(), &logits);
                    }
                }
                for i in 0..job.max_tokens.min(max_fake_tokens) {
                    if !token_delay.is_zero() { std::thread::sleep(token_delay); }
                    if let Some(probe) = &job.probe {
                        probe.token(7 + i as u32);
                    }
                    if job.events.send(Ok(InferenceChunk::Text { content: "a ".into(), content_tokens: 1 })).is_err() {
                        return;
                    }
                }
                let _ = job.events.send(Ok(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length }));
            });
        }
    });
}
